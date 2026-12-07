# !/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ELAM-LSTM: Fish Movement Prediction using LSTM
This script trains an LSTM model to predict fish swimming behavior (u_swim, v_swim)
based on flow field features and historical movement data.

It includes:
- Data loading and preprocessing (standardization).
- Custom LSTM model definition with persistent state management.
- Chunked truncated backpropagation through time (TBPTT) over full track sequences.
- Training loop with Early Stopping and Learning Rate Scheduling.
- Evaluation metrics (MSE, MAE, R2, Spearman, Pearson) for train, validation and test sets.
- Plotting of results (scatter plots and loss curves).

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
Copyright: (c) 2026, Bundesanstalt für Wasserbau | BAW
"""

__version__ = 0.1
__last_update__ = '07.12.2026'

# %% define imports
import time
import timeit
import random
import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr as spr
from scipy.stats import pearsonr as prs
from torch.optim.lr_scheduler import ReduceLROnPlateau

# --- Reproducibility Setup ---
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print('Device selected:', device)

# --------------------------------------------------------------------------
# --- Utility Functions ---
# --------------------------------------------------------------------------

def standardize_data(data: np.ndarray):
    """
    Standardizes the data based on its mean and standard deviation.
    
    Parameters:
    ----------
    data : np.ndarray or pd.DataFrame
        The input data to be standardized.
    
    Returns:
    -------
    standardized_data : np.ndarray
        Standardized data (mean=0, std=1).
    mean : np.ndarray
        Mean values of the input data for each feature.
    std : np.ndarray
        Standard deviation values of the input data for each feature.
    """
    mean = np.mean(data, axis=0)  # Calculate mean for each feature
    std = np.std(data, axis=0)    # Calculate std for each feature
    
    # Standardize the data
    standardized_data = (data - mean) / std
    
    return standardized_data, mean, std


def inverse_standardize_data(standardized_data: np.ndarray,
                             mean: np.ndarray, std: np.ndarray):
    """
    Inverse standardizes the data using the provided mean and standard deviation.
    
    Parameters:
    ----------
    standardized_data : np.ndarray
        The data that was standardized (mean=0, std=1).
    mean : np.ndarray
        Mean values of the original data.
    std : np.ndarray
        Standard deviation values of the original data.
    
    Returns:
    -------
    original_data : np.ndarray
        The inverse-standardized data, back to its original scale.
    """
    # Inverse standardize the data
    standardized_data_df = pd.DataFrame(
        index=range(len(standardized_data)),
        data=standardized_data,
        columns=std.index)
    original_data = (standardized_data_df * std) + mean
    
    return original_data.values


def velocity_magnitude(uv):
    """Magnitude of a (N, 2) array of velocity components."""
    return np.sqrt(uv[:, 0] ** 2 + uv[:, 1] ** 2)
    
# --------------------------------------------------------------------------
# Sequence building, training and evaluation (chunked TBPTT)
# --------------------------------------------------------------------------
def build_track_io(seq_df, out_df, track_id):
    """
    Builds (input_seq, target_seq) arrays for one track.

    seq_df and out_df have their 'id' column as the last column.
    Input at time t: features(t) + swimming velocity(t).
    Target at time t: swimming velocity(t+1).
    """
    idx_track = np.where(seq_df['id'] == track_id)[0]
    if len(idx_track) < 2:
        return None  # not enough time steps to form an input/target pair

    track_feats = seq_df.iloc[idx_track, :-1].values
    track_out = out_df.iloc[idx_track, :-1].values

    input_seq = np.concatenate([track_feats[:-1], track_out[:-1]], axis=1)
    target_seq = track_out[1:]

    return input_seq.astype(np.float32), target_seq.astype(np.float32)

def run_epoch(model, criterion, optimizer, track_ids, seq_df, out_df,
              chunk_size, device, train=True, collect_predictions=False):
    """
    Runs one epoch (training or evaluation) over a set of tracks.

    Each track is processed in chunks of `chunk_size` steps (TBPTT). The hidden
    state is reset at the start of every track and carried across its chunks.

    Returns the average loss, and if collect_predictions is True also the
    concatenated predictions and targets (standardized units).
    """
    model.train() if train else model.eval()

    total_loss = 0.0
    total_steps = 0
    preds_all, tgts_all = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for _id in tqdm.tqdm(track_ids):
            built = build_track_io(seq_df, out_df, _id)
            if built is None:
                continue
            input_seq, target_seq = built
            T = input_seq.shape[0]
            track_preds = []

            for start in range(0, T, chunk_size):
                end = min(start + chunk_size, T)
                reset = (start == 0)

                src = torch.tensor(input_seq[start:end]).unsqueeze(0).to(device)  # (1, L, F)
                tgt = torch.tensor(target_seq[start:end]).unsqueeze(0).to(device)  # (1, L, 2)

                if train:
                    optimizer.zero_grad()

                pred, _ = model(src, reset_hidden=reset)
                loss = criterion(pred, tgt)

                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    model.hidden_state = model.hidden_state.detach()
                    model.cell_state = model.cell_state.detach()

                total_loss += loss.item() * (end - start)
                total_steps += (end - start)

                if collect_predictions:
                    track_preds.append(pred.detach().cpu().numpy()[0])

            if collect_predictions:
                preds_all.append(np.concatenate(track_preds, axis=0))
                tgts_all.append(target_seq)

    avg_loss = total_loss / max(total_steps, 1)

    if collect_predictions:
        return avg_loss, np.concatenate(preds_all, axis=0), np.concatenate(tgts_all, axis=0)
    return avg_loss


def compute_metrics(y_true, y_pred, prefix):
    """
    Computes all reported metrics for (N, 2) arrays in physical units.
    Note: sklearn expects (y_true, y_pred) in that order.
    """
    U_true = velocity_magnitude(y_true)
    U_pred = velocity_magnitude(y_pred)
    return {
        f'mse_x_{prefix}': mean_squared_error(y_true[:, 0], y_pred[:, 0]),
        f'mse_y_{prefix}': mean_squared_error(y_true[:, 1], y_pred[:, 1]),
        f'r2_x_{prefix}': r2_score(y_true[:, 0], y_pred[:, 0]),
        f'r2_y_{prefix}': r2_score(y_true[:, 1], y_pred[:, 1]),
        f'r2_xy_{prefix}': r2_score(y_true.ravel(), y_pred.ravel()),
        f'r2_U_{prefix}': r2_score(U_true, U_pred),
        f'mse_{prefix}': mean_squared_error(y_true.ravel(), y_pred.ravel()),
        f'mae_{prefix}': mean_absolute_error(y_true.ravel(), y_pred.ravel()),
        f'mse_u_{prefix}': mean_squared_error(U_true, U_pred),
        f'spr_{prefix}': spr(y_true.ravel(), y_pred.ravel())[0],
        f'prs_{prefix}': prs(y_true.ravel(), y_pred.ravel())[0],
    }


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def _style_axis(ax, lim):
    ax.vlines(0, ymin=-lim, ymax=lim, color='k', alpha=0.2)
    ax.hlines(0, xmin=-lim, xmax=lim, color='k', alpha=0.2)
    ax.plot([-lim, lim], [-lim, lim], alpha=0.35, color='k', linestyle='-.')
    ax.set_xlim([-lim, lim])
    ax.set_ylim([-lim, lim])
    ax.grid(alpha=0.5)


def _scatter_panel(ax, obs, sim, r2, title, color, xlabel, ylabel):
    lim = np.round(max(np.abs(obs).max(), np.abs(sim).max()) + 0.05, 1)
    _style_axis(ax, lim)
    ax.scatter(obs, sim, alpha=0.65, marker='o', edgecolor='k', facecolor=color)
    ax.text(0.05, 0.95, f'{title} - $R^{{2}} = {r2:.2f}$',
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)


def plot_loss_curve(train_losses, val_losses, out_path, save_acr):
    """Plots training and validation loss over epochs."""
    plt.ioff()
    plt.figure(figsize=(8, 5), dpi=300)

    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, label='Training Loss', color='#377eb8', linewidth=2)
    if val_losses:
        plt.plot(epochs, val_losses, label='Validation Loss', color='#e41a1c',
                 linewidth=2, linestyle='--')

    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Model Training Loss Curve', fontsize=14)
    plt.grid(alpha=0.5, linestyle=':')
    plt.legend(fontsize=12)
    plt.tight_layout()

    out_file = Path(out_path) / f'Loss_Curve{save_acr}.png'
    plt.savefig(out_file, bbox_inches='tight')
    plt.close()
    print(f"Loss curve saved to: {out_file}")


def plot_train_and_test_results(train_true, train_pred, r2_x_train, r2_y_train,
                                test_true, test_pred, r2_x_test, r2_y_test,
                                out_path, save_acr=""):
    """2x2 figure: rows = train / test, columns = u_swim / v_swim."""
    print('Plotting train and test results')
    c1 = '#377eb8'  # blue
    c2 = '#e41a1c'  # red

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(6, 6), dpi=300)

    u_lbl = (r'Observed $u_{swim}$ ($m\cdot s^{-1}$)', r'Simulated $u_{swim}$ ($m\cdot s^{-1}$)')
    v_lbl = (r'Observed $v_{swim}$ ($m\cdot s^{-1}$)', r'Simulated $v_{swim}$ ($m\cdot s^{-1}$)')

    _scatter_panel(ax1, train_true[:, 0], train_pred[:, 0], r2_x_train,
                   '(A) Train', c1, *u_lbl)
    _scatter_panel(ax2, train_true[:, 1], train_pred[:, 1], r2_y_train,
                   '(B) Train', c2, *v_lbl)
    _scatter_panel(ax3, test_true[:, 0], test_pred[:, 0], r2_x_test,
                   '(C) Test', c1, *u_lbl)
    _scatter_panel(ax4, test_true[:, 1], test_pred[:, 1], r2_y_test,
                   '(D) Test', c2, *v_lbl)

    plt.tight_layout()
    out_file = Path(out_path) / f'U_uv_train_test{save_acr}.png'
    plt.savefig(out_file, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {out_file}")


def plot_test_results(test_true, test_pred, r2_x_test, r2_y_test,
                      out_path, save_acr=""):
    """1x2 figure with the test set only."""
    print('Plotting test results')
    c1 = '#377eb8'  # blue
    c2 = '#e41a1c'  # red

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3), dpi=300)

    _scatter_panel(ax1, test_true[:, 0], test_pred[:, 0], r2_x_test, '(A) Test', c1,
                   r'Observed $u_{swim}$ ($m\cdot s^{-1}$)',
                   r'Simulated $u_{swim}$ ($m\cdot s^{-1}$)')
    _scatter_panel(ax2, test_true[:, 1], test_pred[:, 1], r2_y_test, '(B) Test', c2,
                   r'Observed $v_{swim}$ ($m\cdot s^{-1}$)',
                   r'Simulated $v_{swim}$ ($m\cdot s^{-1}$)')

    plt.tight_layout()
    out_file = Path(out_path) / f'U_uv_test{save_acr}.png'
    plt.savefig(out_file, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {out_file}")

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class FishTrackLSTM(nn.Module):
    def __init__(self, input_size, output_size,
                 hidden_size=128, num_layers=2, dropout=0.1):
        super(FishTrackLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

        self.hidden_state = None
        self.cell_state = None

    def forward(self, src: torch.Tensor, reset_hidden: bool = False):
        """
        src: (batch_size, seq_len, input_size)

        The previous (hidden, cell) state is passed into the LSTM on every call,
        so the recurrence persists within a track. Pass reset_hidden=True at the
        start of each track to re-initialize the state with zeros.
        """
        batch_size, seq_len, _ = src.shape

        if reset_hidden or self.hidden_state is None:
            self.hidden_state = torch.zeros(
                self.num_layers, batch_size, self.hidden_size, device=src.device)
            self.cell_state = torch.zeros(
                self.num_layers, batch_size, self.hidden_size, device=src.device)

        out, (self.hidden_state, self.cell_state) = self.lstm(
            src, (self.hidden_state, self.cell_state))

        out = self.dropout(out)
        out = self.fc1(out)
        out = self.dropout(out)
        out = self.fc2(out)

        return out, (self.hidden_state, self.cell_state)


class EarlyStopping:
    def __init__(self, patience=5, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.best_loss = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, epoch=None):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"Early stopping triggered at epoch {epoch}")


if __name__ == '__main__':

    print('**** Started on %s ****\n' % time.asctime())
    START = timeit.default_timer()  # to get the runtime of the program
    
    # --- Path Definition ---
    main_proj_path = Path(r"")
    
    # Define data directories
    data_path = main_proj_path / "data"
    out_path = main_proj_path / "results"
    out_path.mkdir(parents=True, exist_ok=True)
    
    path_tracks = (data_path / r"Tracks_Versuche_A_mit_CFD.csv")

    # --- Data Loading ---
    print(f"Loading data from: {data_path}")
    if not path_tracks.exists():
        raise FileNotFoundError(f"Track file not found at {path_tracks}. Please check README for data setup.")


    # --- Hyperparameters no need to change---
    hidden_size = 300
    train_size = 0.8 # 80 % train, remaining 20 % split equally into val / test
    output_size = 2  # Number of outputs (u_swim, v_swim)
    num_epochs = 30
    learning_rate = 0.0001
    dropout_prob = 0.4
    num_layers = 2
    chunk_size = 20           # TBPTT window length in time steps
    
    # input features to use (along uswim, vswim t-1)
    wanted_cols_np = [
                    #'UMean:0', 
                    #'UMean:1',
                    #'U_mag',
                    #'TKE_Mean',
                    'U:0', 
                    'U:1',
                    'U',
                    'TKE',                   
                      ]
    # ouotput features to predict (without id at t)
    wanted_cols_out = ['id', 'u_swim', 'v_swim']
    
    # Number of input features
    input_size = len(wanted_cols_np) 
    
    input_var = 'uvUk'
    save_acr = '_%s' % input_var
    print(f"Features: {wanted_cols_np}, Targets: {wanted_cols_out}")
    
     # --- Data files to process (one run per file) ---
    data_files = ["Tracks_Versuche_A_mit_CFD.csv"]

    for data_file in data_files:

        path_tracks = data_path / data_file
        if not path_tracks.exists():
            raise FileNotFoundError(
                f"Track file not found at {path_tracks}. Please check README for data setup.")

        save_acr = '_%s_%s' % (input_var, Path(data_file).stem)
        print(f"Loading data from: {path_tracks}")
        print(f"Features: {wanted_cols_np}, Targets: {wanted_cols_out}")

        df_features_nonan = pd.read_csv(path_tracks, index_col=0, sep=';')
        print('Track flow data description:\n', df_features_nonan.describe())
        print('Columns:', list(df_features_nonan.columns))

        ix_wanted_cols = [np.where(df_features_nonan.columns == _i)[0][0]
                          for _i in wanted_cols_np]
        data_df_out = df_features_nonan.loc[:, wanted_cols_out]
        track_ids = df_features_nonan.loc[:, 'id']

        # --- Train / Val / Test split by track ---
        unique_track_ids = np.unique(track_ids)
        numb_train_tracks = round(len(unique_track_ids) * train_size)

        track_ids_train = unique_track_ids[:numb_train_tracks]
        track_ids_val_test = unique_track_ids[numb_train_tracks:]
        numb_val_tracks = round(len(track_ids_val_test) * 0.5)
        track_ids_val = track_ids_val_test[:numb_val_tracks]
        track_ids_test = track_ids_val_test[numb_val_tracks:]

        idx_train_tracks = np.concatenate(
            [np.where(df_features_nonan.iloc[:, 0] == _id)[0] for _id in track_ids_train])
        idx_val_tracks = np.concatenate(
            [np.where(df_features_nonan.iloc[:, 0] == _id)[0] for _id in track_ids_val])
        idx_test_tracks = np.concatenate(
            [np.where(df_features_nonan.iloc[:, 0] == _id)[0] for _id in track_ids_test])

        id_col = np.where(df_features_nonan.columns == 'id')[0]

        # --- Input normalization (id appended as last column) ---
        normalized_input_features, mean_input, std_input = standardize_data(
            data=df_features_nonan.iloc[:, ix_wanted_cols])

        train_sequences = normalized_input_features.iloc[idx_train_tracks, :].copy()
        val_sequences = normalized_input_features.iloc[idx_val_tracks, :].copy()
        test_sequences = normalized_input_features.iloc[idx_test_tracks, :].copy()

        train_sequences.loc[:, 'id'] = df_features_nonan.iloc[idx_train_tracks, id_col[0]]
        val_sequences.loc[:, 'id'] = df_features_nonan.iloc[idx_val_tracks, id_col[0]]
        test_sequences.loc[:, 'id'] = df_features_nonan.iloc[idx_test_tracks, id_col[0]]

        # --- Output normalization (id appended as last column) ---
        normalized_output_features, mean_output, std_output = standardize_data(
            data=data_df_out.iloc[:, 1:])

        train_labels = normalized_output_features.iloc[idx_train_tracks, :].copy()
        val_labels = normalized_output_features.iloc[idx_val_tracks, :].copy()
        test_labels = normalized_output_features.iloc[idx_test_tracks, :].copy()

        train_labels.loc[:, 'id'] = df_features_nonan.iloc[idx_train_tracks, id_col[0]]
        val_labels.loc[:, 'id'] = df_features_nonan.iloc[idx_val_tracks, id_col[0]]
        test_labels.loc[:, 'id'] = df_features_nonan.iloc[idx_test_tracks, id_col[0]]

        # --- Model / optimizer ---
        model = FishTrackLSTM(input_size + output_size, output_size,
                              hidden_size=hidden_size, num_layers=num_layers,
                              dropout=dropout_prob).to(device)

        # Initialize forget-gate bias to 3 (keeps memory open early in training)
        model.lstm.bias_hh_l0.data[hidden_size:2 * hidden_size] = 3

        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
        criterion = nn.MSELoss()
        early_stopping = EarlyStopping(patience=5, verbose=True)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print('Total number of trainable parameters:', n_params)

        # --- Training ---
        train_loss_list = []
        val_loss_list = []

        for epoch in range(num_epochs):
            print(f'Epoch [{epoch + 1}/{num_epochs}]')

            epoch_train_loss = run_epoch(
                model, criterion, optimizer, track_ids_train,
                train_sequences, train_labels, chunk_size, device, train=True)
            epoch_val_loss = run_epoch(
                model, criterion, optimizer, track_ids_val,
                val_sequences, val_labels, chunk_size, device, train=False)

            train_loss_list.append(epoch_train_loss)
            val_loss_list.append(epoch_val_loss)

            print(f'Training Loss: {epoch_train_loss:.4f}, '
                  f'Validation Loss: {epoch_val_loss:.4f}')

            early_stopping(epoch_val_loss, epoch)
            scheduler.step(epoch_val_loss)

            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break

        print('---------- DONE Training ----------')

        # --- Save model ---
        model.to("cpu")
        scripted_model = torch.jit.script(model)
        save_path_model = out_path / (r'lstm_seq_model%s.pt' % save_acr)
        scripted_model.save(save_path_model)
        print(f"Model saved to {save_path_model}")

        # --- Predictions on all sets (standardized units) ---
        model.to(device)
        _, train_pred_n, train_true_n = run_epoch(
            model, criterion, optimizer, track_ids_train,
            train_sequences, train_labels, chunk_size, device,
            train=False, collect_predictions=True)
        _, val_pred_n, val_true_n = run_epoch(
            model, criterion, optimizer, track_ids_val,
            val_sequences, val_labels, chunk_size, device,
            train=False, collect_predictions=True)
        _, test_pred_n, test_true_n = run_epoch(
            model, criterion, optimizer, track_ids_test,
            test_sequences, test_labels, chunk_size, device,
            train=False, collect_predictions=True)

        # --- Back to physical units ---
        train_pred = inverse_standardize_data(train_pred_n, mean_output, std_output)
        train_true = inverse_standardize_data(train_true_n, mean_output, std_output)
        val_pred = inverse_standardize_data(val_pred_n, mean_output, std_output)
        val_true = inverse_standardize_data(val_true_n, mean_output, std_output)
        test_pred = inverse_standardize_data(test_pred_n, mean_output, std_output)
        test_true = inverse_standardize_data(test_true_n, mean_output, std_output)

        # --- Metrics ---
        metrics = {}
        metrics.update(compute_metrics(train_true, train_pred, 'train'))
        metrics.update(compute_metrics(val_true, val_pred, 'val'))
        metrics.update(compute_metrics(test_true, test_pred, 'test'))

        print("\n--- Metrics [cm/s] ---")
        print(f"Train MSE: {100 * metrics['mse_train']:.2f}  MAE: {100 * metrics['mae_train']:.2f}")
        print(f"Val   MSE: {100 * metrics['mse_val']:.2f}  MAE: {100 * metrics['mae_val']:.2f}")
        print(f"Test  MSE: {100 * metrics['mse_test']:.2f}  MAE: {100 * metrics['mae_test']:.2f}")
        print(f"Test R2 (u, v, xy, |U|): {metrics['r2_x_test']:.3f}, {metrics['r2_y_test']:.3f}, "
              f"{metrics['r2_xy_test']:.3f}, {metrics['r2_U_test']:.3f}")

        df_metrics = pd.DataFrame.from_dict(metrics, orient='index', columns=['metric'])
        metrics_file = out_path / (r'metrics_train_test_lstm_seq%s.csv' % save_acr)
        df_metrics.to_csv(metrics_file, float_format='%0.4f')
        print(f"Metrics saved to {metrics_file}")

        # --- Plots ---
        plot_loss_curve(train_loss_list, val_loss_list, out_path, save_acr)

        plot_train_and_test_results(
            train_true=train_true, train_pred=train_pred,
            r2_x_train=metrics['r2_x_train'], r2_y_train=metrics['r2_y_train'],
            test_true=test_true, test_pred=test_pred,
            r2_x_test=metrics['r2_x_test'], r2_y_test=metrics['r2_y_test'],
            out_path=out_path, save_acr=save_acr)

        plot_test_results(
            test_true=test_true, test_pred=test_pred,
            r2_x_test=metrics['r2_x_test'], r2_y_test=metrics['r2_y_test'],
            out_path=out_path, save_acr=save_acr)

        print('Total runtime: %0.2f s' % (timeit.default_timer() - START))
        print(f"Done! Results saved in {out_path}")
    
