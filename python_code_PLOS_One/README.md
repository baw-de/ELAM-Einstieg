# ELAM-LSTM: Fish Movement Prediction

This repository contains the implementation of **ELAM-LSTM**, a deep learning model designed to predict fish swimming components ($u_{swim}$, $v_{swim}$) based on flow field features and historical movement data.

## Overview
### TRAIN_ELAM_LSTM.py

The model uses a Long Short-Term Memory (LSTM) network to process sequential data from fish tracks. It includes:
* **Custom LSTM Architecture:** Manages persistent hidden/cell states for continuous track prediction.
* **Physics-Informed Data:** Integrates Computational Fluid Dynamics (CFD) flow field data.
* **Robust Training:** Implements early stopping, learning rate scheduling, and dropout for regularization.

### Apply_ELAM_LSTM.py
The trained model is applied to generate agent tracks:
* **The Environment (CFD):** The simulation utilizes **DDES (Delayed Detached Eddy Simulation)** flow fields. The script reads these fields (stored as `.csv` or `.parquet`) and builds a **KDTree** for every time step. This allows the agents to "sense" the hydraulic conditions at their exact spatial coordinates efficiently.

* **The Agent (LSTM)**: Instead of hard-coded rules, the fish's "decision" is a pre-trained **LSTM model** (`.pt` file). 
- **Inputs:** Local $U, V, U_{mag}$, $k$ (turbulence), and the agent's previous swimming vector.
- **Output:** A predicted "swim vector" ($u_{swim}, v_{swim}$).

* **. Integration**: The position of each agent is updated using the formula:
$$xy_{t+1} = xy_t + (V_{swim} + V_{flow}) \times \Delta t$$


---
## Project Structure

```text
├── Train_ELAM_LSTM.py   # Main training script
├── Apply_ELAM_LSTM.py   # Main running script
├── requirements.txt     # Python dependencies
└── results/             # Output directory (automatically created)

## Requirements

The following Python packages are required:
* `torch` (PyTorch)
* `numpy`
* `pandas`
* `scipy` (for KDTree)
* `shapely` & `pyshp` (for geometry handling)
* `matplotlib` & `bokeh` (for visualization)
* `imageio` & `tqdm` (for GIF generation and progress bars)

---

## License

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
Copyright: (c) 2026, Bundesanstalt für Wasserbau | BAW
www.baw.de
"""
