# !/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Name: Apply_ELAM_LSTM (Fish Behavior Simulation, NetCDF input)

Purpose: To simulate individual fish movement trajectories within a 2D hydraulic
environment. The code combines Eulerian flow data (CFD, DDES snapshots) with a
Lagrangian agent-based approach, using a pre-trained LSTM network to predict the
fish swimming response to local velocity and turbulence (k).

Parameters
----------
- CFD flow fields: one NetCDF file (read with xarray) with all CFD time steps.
  Expected layout (names are set in the CONFIGURATION block):
    dimensions : file (one entry per CFD time step), point (one entry per CFD cell),
                 component (stored quantities)
    coordinates: Points_0, Points_1 with dims (point,)  -> static grid
                 component labels, e.g. U_0, U_1, U_2, kTotal
    data       : one variable with dims (file, point, component)
- Boundary geometry: ESRI shapefiles defining the channel and the simulation zone.
- Initial positions: observed start positions (x, y) from the experiment.
- Normalization constants: mean and std used to scale the LSTM inputs and outputs.
- LSTM model: a JIT-compiled PyTorch model (.pt) trained with Train_ELAM_LSTM.py.

Returns
-------
- Trajectory data: CSV with positions, swimming velocities and flow velocities per agent.
- Visualization: static map of the simulated tracks.

License
-------
This program is free software: you can redistribute it and/or modify it under the terms
of the GNU General Public License as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later version. See the LICENSE file
in the repository root.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

Author: Abbas El Hachem
Institution: Bundesanstalt für Wasserbau | BAW
Copyright: (c) 2026, Bundesanstalt für Wasserbau | BAW
"""

__version__ = 0.1

# %% define imports
import os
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
import xarray as xr
from scipy.spatial import KDTree
from shapely.geometry import Point, Polygon
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# ==========================================================================
# CONFIGURATION
# ==========================================================================
# --- Simulation constants ---
DT = 1 / 19                         # time step in s
MAX_STEPS = 800                     # maximum number of simulated time steps
WALL_X_MIN, WALL_X_MAX = 5.7, 5.72  # fish stop swimming in this strip ...
WALL_Y_MAX = 1.1                    # ... if y is below this value
RUN_NAME = 'uvUk'
N_CYCLES = 2                        # the CFD time steps are run this many times in sequence

# --- CFD NetCDF layout (names as they appear in the file) ---
FILE_DIM = 'file'                   # one entry per CFD time step
POINT_DIM = 'point'                 # one entry per CFD cell
COMPONENT_DIM = 'component'         # labels of the stored quantities
VAR_X = 'Points_0'                  # grid coordinates, dims (point,)
VAR_Y = 'Points_1'
DATA_VAR = 'fields'                # data variable with dims (file, point, component); None = detect automatically
COMP_UX = 'U_0'                     # component labels (values of the component coordinate)
COMP_UY = 'U_1'
COMP_K = 'kTotal'                   # total turbulent kinetic energy (already includes resolved part)

# --- Normalization constants (mean and std of the LSTM inputs and outputs) ---
# Order of the 6 LSTM inputs: UMean:0, UMean:1, U_mag, kMean, u_swim, v_swim.
# The last two rows are the outputs (u_swim, v_swim).
NORM_ORDER = ['UMean:0', 'UMean:1', 'U_mag', 'kMean', 'u_swim', 'v_swim']
NORM_VALUES = {
    'UMean:0': (-0.013331868234716842, 0.22513856390122164),
    'UMean:1': (0.03935798207227059, 0.06764743943813228),
    'U_mag': (0.12160745503043793, 0.2054311694034994),
    'kMean': (0.004780271186110695, 0.01053750858793175),
    'u_swim': (0.0526461416805979, 0.23799343995875546),
    'v_swim': (-0.0243603765250498, 0.17109609932747838),
}
# Set to a path (e.g. "data/norm_ELAM_input.csv") to read the constants from a file
# instead of using NORM_VALUES. Set to None to use the hard-coded values above.
NORM_FILE = None

# Check if a GPU is available, and if so, use it; otherwise, use the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------
# Geometry and CFD helpers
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


def decode_label(label):
    return label.decode() if isinstance(label, bytes) else str(label)


def find_data_var(ds):
    """Returns the name of the data variable with dims (file, point, component)."""
    if DATA_VAR is not None:
        if DATA_VAR not in ds:
            raise KeyError(f"Variable '{DATA_VAR}' not found in the NetCDF file.")
        return DATA_VAR
    wanted = {FILE_DIM, POINT_DIM, COMPONENT_DIM}
    found = [name for name in ds.data_vars if wanted <= set(ds[name].dims)]
    if len(found) != 1:
        raise KeyError(
            f"Expected exactly one variable with dims {sorted(wanted)}, found {found}. "
            f"Set DATA_VAR in the configuration.")
    return found[0]


def load_cfd_netcdf(path_cfd):
    """
    Opens the NetCDF file with all CFD time steps and builds one KD-tree.
    The grid is the same for every time step, so the tree is built once.
    Returns: dataset, name of the data variable, component labels, KD-tree, number of time steps.
    """
    ds = xr.open_dataset(path_cfd)

    for name in [VAR_X, VAR_Y, COMPONENT_DIM]:
        if name not in ds:
            raise KeyError(f"'{name}' not found in {Path(path_cfd).name}")
    if FILE_DIM not in ds.sizes:
        raise KeyError(f"Dimension '{FILE_DIM}' not found in {Path(path_cfd).name}")
    if FILE_DIM in ds[VAR_X].dims:
        raise ValueError("Grid coordinates must not depend on time in this script.")

    data_name = find_data_var(ds)
    labels = [decode_label(c) for c in ds[COMPONENT_DIM].values]
    for comp in [COMP_UX, COMP_UY, COMP_K]:
        if comp not in labels:
            raise KeyError(f"Component '{comp}' not found. Available: {labels}")

    xy_points = np.c_[np.asarray(ds[VAR_X].values, dtype=float),
                      np.asarray(ds[VAR_Y].values, dtype=float)]
    n_time = int(ds.sizes[FILE_DIM])
    return ds, data_name, labels, KDTree(xy_points), n_time


def load_normalization(path_norm=None):
    """
    Returns the mean and std of the 6 LSTM inputs (in NORM_ORDER).
    Uses NORM_VALUES unless a normalization file path is given.
    """
    if path_norm is None:
        mean = np.array([NORM_VALUES[r][0] for r in NORM_ORDER], dtype=float)
        std = np.array([NORM_VALUES[r][1] for r in NORM_ORDER], dtype=float)
        logging.info("Normalization: hard-coded values (NORM_VALUES)")
    else:
        norm_df = pd.read_csv(path_norm, sep=';', index_col=0)
        missing = [r for r in NORM_ORDER if r not in norm_df.index]
        if missing:
            raise KeyError(f"Rows missing in {Path(path_norm).name}: {missing}")
        norm_rows = norm_df.loc[NORM_ORDER, :]
        mean = norm_rows['mean'].values.astype(float)
        std = norm_rows['std'].values.astype(float)
        logging.info(f"Normalization: read from {path_norm}")
    return mean, std


def read_time_step(ds, data_name, labels, t):
    """
    Reads the flow quantities of one CFD time step (file index t).
    The time step is read once; the columns are selected by component label.
    """
    block = np.asarray(
        ds[data_name].isel({FILE_DIM: t}).transpose(POINT_DIM, COMPONENT_DIM).values,
        dtype=float)

    def column(comp):
        return block[:, labels.index(comp)]

    return {'U:0': column(COMP_UX), 'U:1': column(COMP_UY), 'k': column(COMP_K)}


def read_background(ds, data_name, labels):
    """Grid coordinates and flow speed of the first CFD time step (index 0)."""
    x = np.asarray(ds[VAR_X].values, dtype=float)
    y = np.asarray(ds[VAR_Y].values, dtype=float)
    flow = read_time_step(ds, data_name, labels, 0)
    return x, y, np.sqrt(flow['U:0'] ** 2 + flow['U:1'] ** 2)


def find_nearest_cfd_cell(xy_grid_cfd, xy_grid_fish, k=1):
    _, id_nearest_cfd_grid = xy_grid_cfd.query(xy_grid_fish, k=k)
    return id_nearest_cfd_grid


def update_pos(xy0, us1, uf1, timestep=DT):
    """New position = old position + (swimming velocity + flow velocity) * time step."""
    return xy0 + (us1 + uf1) * timestep


def get_input(xy_fish, flow, xy_grid_tree, start_u, start_v):
    """
    Builds the raw (unnormalized) LSTM input for all agents:
    [U:0, U:1, |U|, k, u_swim(t-1), v_swim(t-1)]
    """
    ids = find_nearest_cfd_cell(xy_grid_tree, xy_fish).ravel()
    u_flow = flow['U:0'][ids]
    v_flow = flow['U:1'][ids]
    U_mag = np.sqrt(u_flow ** 2 + v_flow ** 2)
    k = flow['k'][ids]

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


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_static_tracks(df_xtracks, df_ytracks, bg_x, bg_y, bg_speed,
                       bounds_poly_x, bounds_poly_y, out_path, run_name):
    """Static map of simulated tracks over the first CFD time step (flow speed)."""
    logging.info('Plotting static tracks')
    plt.ioff()
    fig = plt.figure(figsize=(7, 5), dpi=400)
    ax = fig.add_subplot(111)

    cmap = plt.get_cmap('Grays')
    new_cmap = LinearSegmentedColormap.from_list(
        "custom_grays", cmap(np.linspace(0.15, 0.99, 256)))
    bounds = [0, 0.2, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2.0]
    norm = BoundaryNorm(bounds, new_cmap.N)

    im = ax.scatter(bg_x, bg_y, c=bg_speed, cmap=new_cmap,
                    marker=',', s=0.6, alpha=0.99, norm=norm)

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


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    # --- Paths ---
    main_proj_path = Path(r"")
    out_path = main_proj_path / "results_test"
    out_path.mkdir(parents=True, exist_ok=True)

    path_shp = main_proj_path / "data" / "Geometry" / "Rhinne_2D_Einstieg.shp"
    path_shp_sim = main_proj_path / "data" / "Geometry" / "simulation_poly.shp"
    path_cfd = main_proj_path / "data" / "cfd_flow_fields.nc"
    path_obsv_tracks = main_proj_path / "data" / "Tracks_Versuche_A_mit_CFD.csv"
    model_path = main_proj_path / "results" / "lstm_seq_model_uvUk.pt"
    path_norm = Path(NORM_FILE) if NORM_FILE is not None else None

    for p in [path_shp, path_shp_sim, path_cfd, path_obsv_tracks, model_path] + (
            [path_norm] if path_norm is not None else []):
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

    # --- Normalization constants (6 LSTM inputs; the last two are the outputs) ---
    in_mean, in_std = load_normalization(path_norm)
    swim_mean, swim_std = in_mean[4:], in_std[4:]

    # --- Model (evaluation mode: no dropout) ---
    model = torch.jit.load(model_path, map_location=device)
    model.eval()

    # --- Geometry ---
    bounds_poly_x, bounds_poly_y, _ = read_geom_shp(path_shp)
    _, _, polygon_feature_sim = read_geom_shp(path_shp_sim)

    # --- CFD time steps from the NetCDF file ---
    ds, data_name, labels, xy_grid_tree, n_time = load_cfd_netcdf(path_cfd)
    bg_x, bg_y, bg_speed = read_background(ds, data_name, labels)
    logging.info(f"CFD file: {n_time} time steps, {len(bg_x)} grid points.")

    # The CFD sequence is run N_CYCLES times, as in the original runs.
    n_steps = min(MAX_STEPS, n_time * N_CYCLES)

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

            t_idx = ix % n_time           # CFD time index for this simulation step
            logging.info(f"Step {ix} (CFD time index {t_idx}), active agents: {len(ix_cols)}")
            flow = read_time_step(ds, data_name, labels, t_idx)

            # --- Model input (raw, then standardized) ---
            raw_input = get_input(xy_current, flow, xy_grid_tree, start_u, start_v)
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

    ds.close()

    # --- Post-processing: plot and export ---
    logging.info("Simulation finished. Saving results.")
    plot_static_tracks(df_x, df_y, bg_x, bg_y, bg_speed,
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

