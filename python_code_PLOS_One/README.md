# ELAM-LSTM: Fish Movement Prediction

This repository contains the implementation of ELAM-LSTM, a deep learning model that predicts the fish swimming velocity components ($$u_{swim}$$, $$v_{swim}$$) from flow field features and historical movement data. The model was developed at the Bundesanstalt für Wasserbau (BAW).

## Overview

### Train_ELAM_LSTM.py

Trains the LSTM on observed fish tracks, combined with CFD flow data.

- **Custom LSTM architecture:** The hidden and cell states are carried forward within each track and reset at the start of every track.
- **Chunked training (truncated BPTT):** Each track is processed in chunks of 20 time steps, which keeps memory use bounded.
- **Inputs:** $$U_x$$, $$U_y$$, $$|U|$$ and TKE from the CFD flow field, plus the previous swimming velocity.
- **Outputs:** $$u_{swim}$$ and $$v_{swim}$$ in standardized units.
- **Regularization and scheduling:** Dropout, gradient clipping (max norm 1.0), early stopping (patience 5) and learning-rate reduction on plateau.
- **Evaluation:** MSE, MAE, $$R^2$$, Spearman and Pearson correlations for the training, validation and test sets.

### Apply_ELAM_LSTM_netcdf.py

Applies the trained model to simulate agent tracks in the CFD flow field.

- **Environment (CFD):** The flow field is read from a single NetCDF file (via xarray) that contains all DDES time steps. A KD-tree is built once from the grid, and each agent looks up the nearest CFD cell at its position.
- **Agent (LSTM):** The fish's swimming decision is the trained LSTM model, saved as a TorchScript file (`.pt`). It takes the local flow velocity, the turbulent kinetic energy and the agent's previous swimming vector as inputs, and predicts $$u_{swim}$$ and $$v_{swim}$$.
- **Position update:**

$$
x_{t+1} = x_t + (u_{swim} + u_{flow}) \cdot \Delta t, \qquad y_{t+1} = y_t + (v_{swim} + v_{flow}) \cdot \Delta t
$$

  with $$\Delta t = 1/19$$ s.
- **Boundaries:** Agents that leave the simulation polygon are removed. Their LSTM states are removed at the same time, so the model keeps running for the remaining agents.
- **Wall rule:** Agents with $$x$$ between 5.7 and 5.72 and $$y$$ below 1.1 do not swim horizontally.

## Project Structure
```
python_code_PLOS_One/
├── Train_ELAM_LSTM.py      # Training script
├── Apply_ELAM_LSTM_netcdf.py  # Agent simulation script
├── requirements.txt        # Python dependencies
├── data/                   # Input data (not included, see below)
│   ├── Tracks_Versuche_A_mit_CFD.csv
│   ├── norm_ELAM_input.csv         # optional, see Normalization
│   ├── cfd_flow_fields.nc          # CFD time steps (Apply only)
│   └── Geometry/
│       ├── Rhinne_2D_Einstieg.shp
│       └── simulation_poly.shp
└── results/                # Trained model and training outputs
```

## Input Data

**Training** (`data/Tracks_Versuche_A_mit_CFD.csv`): a semicolon-separated table with one row per fish position and time step. It has the columns `id`, `x`, `y`, `U:0`, `U:1`, `U`, `TKE`, `u_swim` and `v_swim`, where `id` identifies the track.

**Simulation** (`data/cfd_flow_fields.nc`): a NetCDF file that contains all CFD time steps. The expected layout is:

- Dimensions `file` (one entry per time step), `point` (one entry per CFD cell) and `component` (the stored quantities).
- Coordinates `Points_0` and `Points_1` with dimension `point`. The grid must be the same for all time steps.
- Component labels `U_0`, `U_1`, `U_2` and `kTotal`. `kTotal` is the total turbulent kinetic energy, including the resolved part.
- One data variable (`fields`) with dimensions `(file, point, component)`.

The names are set in the configuration block at the top of `Apply_ELAM_LSTM_netcdf.py` and can be changed there.

**Geometry:** the channel boundary (`Rhinne_2D_Einstieg.shp`) and the simulation polygon (`simulation_poly.shp`), both as ESRI shapefiles.

## Normalization

The LSTM inputs and outputs are standardized with a mean and a standard deviation. The apply script uses the values in `NORM_VALUES` at the top of the file:

- `NORM_FILE = None` (default): use the hard-coded values.
- `NORM_FILE = "data/norm_ELAM_input.csv"`: read the constants from a semicolon-separated file with the index column holding the rows `UMean:0`, `UMean:1`, `U_mag`, `kMean`, `u_swim` and `v_swim`, and the columns `mean` and `std`.

The values must match the standardization used when the model was trained.

## Usage

**1. Train the model**
```bash
python python_code_PLOS_One/Train_ELAM_LSTM.py
```

This creates the `results/` folder and writes:

- `results/lstm_seq_model__uvUk.pt`: the trained model (TorchScript).
- `results/metrics_train_test_lstm_seq_uvUk_*.csv`: the evaluation metrics.
- `results/Loss_Curve_*.png`, `results/U_uv_train_test_*.png` and `results/U_uv_test_*.png`: the training curves and scatter plots.

**2. Simulate the agent tracks**

Check that the `NORM_FILE` setting and the input paths match your data, then run:
```bash
python python_code_PLOS_One/Apply_ELAM_LSTM_netcdf.py
```

This writes to `results_test/`:

- `sim_tracks_uvUk.csv`: one row per agent and time step, with the columns `time`, `fish_id`, `x`, `y`, `u_swim`, `v_swim`, `u_flow` and `v_flow` (separated by semicolons).
- `tracks_uvUk_static.png`: a map of the simulated tracks over the flow speed of the first CFD time step.

The simulation runs for at most 800 steps. The CFD time steps are run twice in sequence by default (`N_CYCLES = 2`).

## Requirements

Install the Python dependencies with:
```bash
pip install -r requirements.txt
```

The following packages are used:

- `torch` (PyTorch)
- `numpy`
- `pandas`
- `xarray` and `netCDF4` (or `h5netcdf`) to read the NetCDF flow fields
- `scipy` (KDTree and correlation statistics)
- `scikit-learn` (evaluation metrics)
- `shapely` and `pyshp` (geometry handling)
- `matplotlib` and `tqdm` (plots and progress bars)

A CUDA-capable GPU is optional. Both scripts use the GPU when one is available and fall back to the CPU otherwise.

## License

This project is licensed under the GNU General Public License v3.0. See the `LICENSE` file, or https://www.gnu.org/licenses/gpl-3.0.html.

Author: Abbas El Hachem
Institution: Bundesanstalt für Wasserbau | BAW
Copyright: (c) 2026, Bundesanstalt für Wasserbau | BAW

