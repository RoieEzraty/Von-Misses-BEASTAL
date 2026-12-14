from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MaxNLocator

plt.rcParams["pdf.fonttype"] = 42


# -----------------
# IMPORT
# -----------------
def read_M_and_t(M_file, t_file):
    M_mat = np.loadtxt(M_file, delimiter=",")
    t_mat = np.loadtxt(t_file, delimiter=",")
    if M_mat.shape != t_mat.shape:
        raise ValueError(f"Success and training-time matrices must have the same shape; got {M_mat.shape} and {t_mat.shape}.")
    return M_mat, t_mat


def import_phase_diagrams(csv_path: str | Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Input: exact CSV path. Outputs: {binary initial state: (n_a, n_f) final-state grid}, As [m], fs [Hz]."""
    rows = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=str, ndmin=2)
    As, fs = np.unique(rows[:, 1].astype(float)), np.unique(rows[:, 2].astype(float))
    phase_diagrams = {str(state): np.empty((As.size, fs.size), dtype=int) for state in np.unique(rows[:, 0])}
    for state, amplitude, frequency, final_state in rows:
        phase_diagrams[state][np.searchsorted(As, float(amplitude)), np.searchsorted(fs, float(frequency))] = int(final_state)
    return phase_diagrams, As, fs


# -----------------
# EXPORT
# ----------------
def export_phase_diagrams(phase_diagrams: dict[str, np.ndarray], As: np.ndarray, fs: np.ndarray, csv_path: str | Path) -> Path:
    """Inputs: state grids (n_a, n_f), As [m], fs [Hz], exact CSV path. Output: new CSV path; existing files are preserved."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [(state, amplitude, frequency, grid[i, j]) for state, grid in phase_diagrams.items() for i, amplitude in enumerate(As) for j, frequency in enumerate(fs)]
    with csv_path.open("x", encoding="utf-8", newline="") as csv_file:
        np.savetxt(csv_file, np.asarray(rows, dtype=object), delimiter=",", fmt=("%s", "%.18e", "%.18e", "%d"), header="initial_state,amplitude_m,frequency_hz,final_state", comments="")
    return csv_path


def export_importants_single_run(u_dyn: ArrayLike, delta_dyn: ArrayLike, F_dyn: ArrayLike, timepoints: ArrayLike, impulse_dyn: ArrayLike,
                                 initial_state: str, final_state: str, output_dir: str | Path = "single_run_exports") -> Path:
    """Export the main time-dependent quantities from one impulse simulation to CSV."""
    timepoints_arr = np.asarray(timepoints, dtype=float)
    impulse_arr = np.asarray(impulse_dyn, dtype=float)
    if timepoints_arr.ndim != 1 or impulse_arr.shape != timepoints_arr.shape:
        raise ValueError("timepoints and impulse_dyn must be one-dimensional arrays with the same shape.")

    named_dynamics = (("u", "m", u_dyn), ("delta", "m", delta_dyn), ("F", "N", F_dyn))
    matrices, column_names = [timepoints_arr[:, None], impulse_arr[:, None]], ["time_s", "impulse_m"]
    for quantity, unit, values in named_dynamics:
        matrix = np.asarray(values, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix[:, None]
        if matrix.ndim != 2 or matrix.shape[0] != timepoints_arr.size:
            raise ValueError(f"{quantity}_dyn must have one row per timepoint; got shape {matrix.shape}.")
        matrices.append(matrix)
        column_names.extend(f"{quantity}_{index}_{unit}" for index in range(1, matrix.shape[1] + 1))

    if not initial_state or not final_state or any(bit not in "01" for bit in initial_state + final_state):
        raise ValueError("initial_state and final_state must be nonempty binary strings.")
    export_dir = Path(output_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    export_path = export_dir / f"single_impulse_initial_{initial_state}_final_{final_state}.csv"
    np.savetxt(export_path, np.column_stack(matrices), delimiter=",", header=",".join(column_names), comments="")
    return export_path
