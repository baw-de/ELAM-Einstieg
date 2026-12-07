# !/usr/bin/env python.
# -*- coding: utf-8 -*-
"""

Name: 
    Apply_ELAM_LSTM (Fish Behavior Simulation)

Purpose:
    To simulate individual fish movement trajectories within a 2D hydraulic 
    environment. The code integrates Eulerian flow data (CFD) with a Lagrangian 
    agent-based approach, using a pre-trained Long Short-Term Memory (LSTM) 
    neural network to predict fish swimming responses to local velocity 
    and turbulence (k).

Parameters
----------
- Flow Field Data: DDES (Delayed Detached Eddy Simulation) snapshots in .csv 
  or .parquet format containing spatial coordinates, velocity (U, V), and turbulence (k).
- Boundary Geometry: ESRI Shapefiles (.shp) defining physical constraints 
  and the valid simulation zone.
- Initial Positions: A behavior CSV containing starting (x, y) coordinates 
  derived from experimental observations.
- Normalization Constants: Mean and standard deviation values used to scale 
  hydraulic inputs for the LSTM model.
- LSTM Model: A JIT-compiled PyTorch model (.pt) representing the learned 
  behavioral rules.

Returns
-------
- Trajectory data: CSV with positions, swimming velocities and flow velocities per agent.
- Visualization: static map of the simulated tracks.


License
-------
This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.

Author: Abbas El Hachem
Institution: Bundesanstalt für Wasserbau | BAW
Copyright: (c) 2025, Bundesanstalt für Wasserbau | BAW
"""
__version__ = 0.1
__last_update__ = '07.12.2026'

# %% define imports
import os
import glob
import time
import timeit
import random
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
import torch
from scipy.spatial import KDTree, distance as dst
from shapely.geometry import Point, Polygon, LineString

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm


# Settings
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# --- Simulation constants ---
DT = 1 / 19                         # time step in s
XY_SCHLITZ = np.array((5, 1.2))     # entrance slit (target)
MAX_STEPS = 800                     # maximum number of simulated time steps
WALL_X_MIN, WALL_X_MAX = 5.7, 5.72  # fish stop swimming in this strip ...
WALL_Y_MAX = 1.1                    # ... if y is below this value
RUN_NAME = 'uvUk'

# Check if a GPU is available, and if so, use it; otherwise, use the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
# --------------------------------------------------------------------------
# Geometry and flow field helpers
# --------------------------------------------------------------------------
def read_geom_shp(path_geo_shp):
    """Reads a shapefile and returns the boundary coordinates and a shapely polygon."""
    with shapefile.Reader(path_geo_shp) as shape_reader:
        valid_shape = None
        for shp in shape_reader.shapes():
            if shp.shapeType != shapefile.NULL:
                valid_shape = shp
                break
        if valid_shape is None:
            raise ValueError("The shapefile contains only NULL geometries.")
        poly = valid_shape.__geo_interface__

    coords = poly["coordinates"][0]
    bounds_poly_x = [c[0] for c in coords]
    bounds_poly_y = [c[1] for c in coords]
    polygon_feature = Polygon(zip(bounds_poly_x, bounds_poly_y))
    return bounds_poly_x, bounds_poly_y, polygon_feature



def read_2d_flow_field(path_flow_field):
    """


    Returns
    -------
    dataframe of 2d flow field.

    """
    in_df_flow_field = pd.read_csv(
        path_flow_field, sep=',', index_col=None, engine='c')
    # create a tree from CFD coordinates
    xy_points = np.c_[in_df_flow_field.loc[:, 'Points:0'],
                      in_df_flow_field.loc[:, 'Points:1']]
    xy_grid_tree = KDTree(xy_points)

    return in_df_flow_field, xy_grid_tree


def find_nearest_cfd_cell(xy_grid_cfd, xy_grid_fish, k=1):
    dist_grid, id_nearest_cfd_grid = xy_grid_cfd.query(
        xy_grid_fish, k=k)
    
    return id_nearest_cfd_grid


def update_pos(xy0, us1, uf1, timestep=1/19):
    """
    update position

    Parameters
    ----------
    xy0 : x or y first position
        in m.
    us1 : uswim or vswim
        in m/s
    uf1 : uflow or vflow
        m/x

    Returns
    -------
    new x or y postion in m

    """
    return xy0 + (us1 + uf1)*(timestep)

def check_point_in_poly(xf, yf, poly_shape):
    return poly_shape.contains(Point(xf, yf))

def find_nearest_cfd_cell(xy_grid_cfd, xy_grid_fish, k=1):
    _, id_nearest_cfd_grid = xy_grid_cfd.query(xy_grid_fish, k=k)
    return id_nearest_cfd_grid


def fish_crosses_poly(xf_old, yf_old, xf_new, yf_new, poly_shape):
    fish_line_str = LineString(
        [Point(xf_old, yf_old), Point(xf_new, yf_new)])
    return poly_shape.crosses(fish_line_str)

#% 
def get_input(xy_fish, in_df_flow_field, xy_grid_tree, start_u, start_v):
    """
    Builds the raw (unnormalized) LSTM input for all agents:
    [U:0, U:1, |U|, k, u_swim(t-1), v_swim(t-1)]
    """
    id_nearest_cfd_grid = find_nearest_cfd_cell(xy_grid_tree, xy_fish)
    cfd_vals = in_df_flow_field.iloc[id_nearest_cfd_grid.ravel(), :]

    u_flow = cfd_vals.loc[:, 'U:0'].values
    v_flow = cfd_vals.loc[:, 'U:1'].values
    U_mag = np.sqrt(u_flow ** 2 + v_flow ** 2)
    k = cfd_vals.loc[:, 'k'].values + cfd_vals.loc[:, 'resolvedTKE'].values

    data_array = np.zeros(shape=(len(xy_fish), 6))
    data_array[:, 0] = u_flow
    data_array[:, 1] = v_flow
    data_array[:, 2] = U_mag
    data_array[:, 3] = k
    data_array[:, 4] = start_u
    data_array[:, 5] = start_v
    return data_array

def prune_hidden_state(model, keep_idx):
    """
    Removes the LSTM states of agents that left the simulation zone.
    Without this, the state batch size no longer matches the number of agents.
    """
    idx = torch.as_tensor(keep_idx, dtype=torch.long, device=model.hidden_state.device)
    model.hidden_state = model.hidden_state[:, idx, :].contiguous()
    model.cell_state = model.cell_state[:, idx, :].contiguous()




# Plotting
# --------------------------------------------------------------------------
def plot_static_tracks(df_xtracks, df_ytracks, in_df_flow_field,
                       bounds_poly_x, bounds_poly_y, out_path, run_name):
    """Static map of simulated tracks over the background flow speed."""
    logging.info('Plotting static tracks')
    plt.ioff()
    fig = plt.figure(figsize=(7, 5), dpi=400)
    ax = fig.add_subplot(111)

    cmap = plt.get_cmap('Grays')
    new_cmap = LinearSegmentedColormap.from_list(
        "custom_grays", cmap(np.linspace(0.15, 0.99, 256)))
    bounds = [0, 0.2, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2.0]
    norm = BoundaryNorm(bounds, new_cmap.N)

    im = ax.scatter(
        in_df_flow_field.loc[:, 'Points:0'].astype(float),
        in_df_flow_field.loc[:, 'Points:1'].astype(float),
        c=np.sqrt(in_df_flow_field.loc[:, 'UMean:0'].astype(float) ** 2 +
                  in_df_flow_field.loc[:, 'UMean:1'].astype(float) ** 2),
        cmap=new_cmap, marker=',', s=0.6, alpha=0.99, norm=norm)

    n_pass = 0
    for _id in df_xtracks.columns:
        xplot = df_xtracks[_id].dropna().values
        yplot = df_ytracks[_id].dropna().values
        if len(xplot) <= 10:
            continue

        if min(xplot[-2:]) < 5.8 and min(yplot[-2:]) > 1 and max(yplot[-2:]) < 1.2:
            # Tracks that reach the slit area are extended towards the slit
            n_pass += 1
            new_x, new_y = list(xplot), list(yplot)
            for _ in range(2):
                dx = 5. - float(new_x[-1])
                dy = 1.15 - float(new_y[-1])
                distance = np.sqrt(dx ** 2 + dy ** 2)
                step_size = 0.05
                new_x.append(new_x[-1] + (dx / distance) * step_size)
                new_y.append(new_y[-1] + (dy / distance) * step_size)
            xplot, yplot = np.array(new_x), np.array(new_y)
        elif min(yplot) > 0.5 and max(xplot) > 6 and max(yplot) < 1.5:
            pass
        elif max(yplot) > 1.5:
            xplot, yplot = xplot[:-1], yplot[:-1]
        else:
            continue

        ax.plot(xplot, yplot, alpha=0.85, linewidth=0.5, markersize=0.4, marker='.')

    ax.plot(bounds_poly_x, bounds_poly_y, color='k', alpha=0.7)
    cbar = plt.colorbar(im, ticks=bounds, pad=0.02, shrink=0.5, orientation='vertical')
    cbar.solids.set_alpha(1)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label(r'Average flow velocity [m s$^{-1}$]', size=8)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_xlim([5.3, 10])
    ax.set_ylim([0, 2.5])
    ax.grid(alpha=0.5)
    ax.set_aspect('equal')

    logging.info(f"Tracks counted as passing: {n_pass}")
    out_file = out_path / f'tracks_{run_name}_static.png'
    plt.savefig(out_file, bbox_inches='tight')
    plt.close('all')
    logging.info(f"Saved static plot to {out_file}")


# Main
# --------------------------------------------------------------------------
def main():
    # --- Paths ---
    main_proj_path = Path(r"")
    out_path = main_proj_path / "results_test"
    out_path.mkdir(parents=True, exist_ok=True)

    path_shp = main_proj_path / "data" / "Geometry" / "Rhinne_2D_Einstieg.shp"
    path_shp_sim = main_proj_path / "data" / "Geometry" / "simulation_poly.shp"
    path_df_flow_field = main_proj_path / "data" / "2D_cut_0.265_DDES.csv"
    path_ddes = main_proj_path / "data" / "DDES_fields"
    path_norm = main_proj_path / "data" / "norm_ELAM_input.csv"
    path_obsv_tracks = main_proj_path / "data" / "Tracks_Versuche_A_mit_CFD.csv"
    model_path = main_proj_path / "results" / "lstm_seq_model__uvUk.pt"

    for p in [path_shp, path_shp_sim, path_df_flow_field, path_ddes,
              path_norm, path_obsv_tracks, model_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required input not found: {p}")

    logging.info(f"**** Started on {time.asctime()} ****")
    start_timer = timeit.default_timer()
    logging.info(f"Device: {device}")
    set_seed(0)

    # --- Initial agent positions from observations ---
    data_df_obsv = pd.read_csv(path_obsv_tracks, sep=';', index_col=0)
    xy_current = np.array([
        data_df_obsv.iloc[np.where(data_df_obsv.id == _id)[0][0], :]
        .loc[['x', 'y']].values.flatten().astype(float)
        for _id in data_df_obsv.id.unique()])
    num_agents = len(xy_current)

    # --- Normalization constants (rows must match the 6 LSTM inputs) ---
    norm_df = pd.read_csv(path_norm, sep=';', index_col=0)
    norm_vals = norm_df.loc[['UMean:0', 'UMean:1', 'U_mag', 'kMean', 'u_swim', 'v_swim'], :]
    in_mean = norm_vals.loc[:, 'mean'].values
    in_std = norm_vals.loc[:, 'std'].values
    swim_mean = norm_vals.loc[['u_swim', 'v_swim'], 'mean'].values
    swim_std = norm_vals.loc[['u_swim', 'v_swim'], 'std'].values

    # --- Model (evaluation mode: no dropout) ---
    model = torch.jit.load(model_path, map_location=device)
    model.eval()

    # --- Geometry and static flow field ---
    bounds_poly_x, bounds_poly_y, _ = read_geom_shp(path_shp)
    _, _, polygon_feature_sim = read_geom_shp(path_shp_sim)
    in_df_flow_field_static, _ = read_2d_flow_field(path_df_flow_field)

    # --- DDES time steps: the sequence is repeated once, as in the original runs ---
    ddes_files = sorted(p.name for p in path_ddes.glob('*.gzip'))
    logging.info(f"Found {len(ddes_files)} DDES files.")
    flow_sequence = ddes_files + ddes_files
    n_steps = min(MAX_STEPS, len(flow_sequence))

    # --- Output tables (rows = time steps, columns = agents) ---
    agent_names = [f'fish_id_{i}' for i in range(num_agents)]

    def empty_table():
        return pd.DataFrame(index=range(MAX_STEPS + 1), columns=agent_names, data=np.nan)

    df_x, df_y = empty_table(), empty_table()
    df_uflow, df_vflow = empty_table(), empty_table()
    df_uswim, df_vswim = empty_table(), empty_table()

    df_x.iloc[0, :] = xy_current[:, 0]
    df_y.iloc[0, :] = xy_current[:, 1]

    # Initial swimming velocities (random start values, as in the original runs)
    start_u = np.array([random.uniform(-2., 0.) for _ in range(num_agents)])
    start_v = np.array([random.uniform(0., 2.) for _ in range(num_agents)])

    ix_cols = np.array(agent_names)   # labels of agents that are still active

    # --- Simulation loop ---
    with torch.no_grad():
        for ix in range(1, n_steps):
            if len(ix_cols) <= 1:
                logging.info("Stopping: fewer than two active agents.")
                break

            flow_file = path_ddes / flow_sequence[ix]
            if not flow_file.exists():
                logging.info(f"Stopping: flow file not found: {flow_file.name}")
                break

            logging.info(f"Step {ix}, active agents: {len(ix_cols)}")
            in_df_flow_field = pd.read_parquet(flow_file)
            xy_grid_tree = KDTree(np.c_[in_df_flow_field.loc[:, 'Points:0'],
                                        in_df_flow_field.loc[:, 'Points:1']])

            # --- Model input (raw, then standardized) ---
            raw_input = get_input(xy_current, in_df_flow_field, xy_grid_tree,
                                  start_u, start_v)
            model_input = torch.tensor((raw_input - in_mean) / in_std,
                                       dtype=torch.float32, device=device)

            # --- Predict swimming velocity ---
            # The state is reset only on the first step; later steps continue
            # the state of the active agents.
            output, _ = model(model_input.unsqueeze(1), reset_hidden=(ix == 1))
            output = output.squeeze(1).cpu().numpy()
            output = output * swim_std + swim_mean
            u_swim, v_swim = output[:, 0].copy(), output[:, 1].copy()

            # --- Previous positions and flow velocities ---
            x_prev = df_x.loc[ix - 1, ix_cols].values.astype(float)
            y_prev = df_y.loc[ix - 1, ix_cols].values.astype(float)
            u_flow = raw_input[:, 0]
            v_flow = raw_input[:, 1]

            # --- Wall rule: no horizontal swimming in the strip next to the wall ---
            wall_mask = ((x_prev >= WALL_X_MIN) & (x_prev <= WALL_X_MAX)
                         & (y_prev < WALL_Y_MAX))
            u_swim[wall_mask] = 0.0

            # --- New positions ---
            new_x = update_pos(x_prev, u_swim, u_flow, DT)
            new_y = update_pos(y_prev, v_swim, v_flow, DT)

            df_x.loc[ix, ix_cols] = new_x
            df_y.loc[ix, ix_cols] = new_y
            df_uswim.loc[ix - 1, ix_cols] = u_swim
            df_vswim.loc[ix - 1, ix_cols] = v_swim
            df_uflow.loc[ix - 1, ix_cols] = u_flow
            df_vflow.loc[ix - 1, ix_cols] = v_flow

            # --- Remove agents that leave the simulation zone ---
            keep = np.array([polygon_feature_sim.contains(Point(xf, yf))
                             for xf, yf in zip(new_x, new_y)], dtype=bool)

            if not keep.all():
                prune_hidden_state(model, np.where(keep)[0])

            ix_cols = ix_cols[keep]
            xy_current = np.stack([new_x[keep], new_y[keep]], axis=1)
            start_u = u_swim[keep]
            start_v = v_swim[keep]

    # --- Post-processing: plot and export ---
    logging.info("Simulation finished. Saving results.")
    plot_static_tracks(df_x, df_y, in_df_flow_field_static,
                       bounds_poly_x, bounds_poly_y, out_path, RUN_NAME)

    def melt_variable(df, var_name):
        return df.reset_index().melt(id_vars='index', var_name='fish_id', value_name=var_name)

    try:
        tables = [
            melt_variable(df_x.dropna(how='all', axis=0), 'x'),
            melt_variable(df_y.dropna(how='all', axis=0), 'y'),
            melt_variable(df_uswim.dropna(how='all', axis=0), 'u_swim'),
            melt_variable(df_vswim.dropna(how='all', axis=0), 'v_swim'),
            melt_variable(df_uflow.dropna(how='all', axis=0), 'u_flow'),
            melt_variable(df_vflow.dropna(how='all', axis=0), 'v_flow'),
        ]
        track_data = tables[0]
        for t in tables[1:]:
            track_data = track_data.merge(t, on=['index', 'fish_id'])
        track_data = track_data.rename(columns={'index': 'time'})

        csv_out = out_path / f'sim_tracks_{RUN_NAME}.csv'
        track_data.to_csv(csv_out, sep=';')
        logging.info(f"Saved tracks CSV to {csv_out}")
    except Exception as e:
        logging.error(f"Failed during CSV export: {e}")

    logging.info(f"Finished. Runtime: {timeit.default_timer() - start_timer:.2f}s")


if __name__ == '__main__':
    main()

