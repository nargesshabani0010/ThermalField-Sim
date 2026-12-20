from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from src.sparse_solver import build_laplacian_2d


def solve_transient_heat(
    n: int = 20,
    alpha: float = 0.01,
    t_span: Tuple[float, float] = (0.0, 20.0),
    n_eval: int = 50,
    top_temp: float = 100.0,
    bottom_temp: float = 0.0,
    left_temp: float = 0.0,
    right_temp: float = 0.0,
    initial_temp: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Solve the 2D transient heat equation dT/dt = alpha * Laplacian(T)
    on a unit square [0, 1] x [0, 1] using the Method of Lines and solve_ivp.
    """
    h = 1.0 / (n + 1)
    A = build_laplacian_2d(n)

    # Boundary contribution vector
    b = np.zeros((n, n), dtype=float)
    b[0, :] += top_temp
    b[-1, :] += bottom_temp
    b[:, 0] += left_temp
    b[:, -1] += right_temp
    b_flat = b.ravel()

    coeff = alpha / (h**2)

    def heat_ode(_t: float, u: np.ndarray) -> np.ndarray:
        return coeff * (-A @ u + b_flat)

    u0 = np.full(n * n, initial_temp, dtype=float)
    t_eval = np.linspace(t_span[0], t_span[1], n_eval)

    sol = solve_ivp(heat_ode, t_span, u0, t_eval=t_eval, method="RK45")
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    # Reconstruct full (n + 2) x (n + 2) grids for each evaluated timestamp
    frames = np.zeros((len(sol.t), n + 2, n + 2), dtype=float)
    frames[:, 0, :] = top_temp
    frames[:, -1, :] = bottom_temp
    frames[:, :, 0] = left_temp
    frames[:, :, -1] = right_temp
    frames[:, 1:-1, 1:-1] = sol.y.T.reshape((-1, n, n))

    return {"t": sol.t, "frames": frames}


if __name__ == "__main__":
    result = solve_transient_heat(n=20, alpha=0.01, t_span=(0.0, 20.0), n_eval=50)
    times = result["t"]
    frames = result["frames"]

    # Plot 4 snapshots over time
    snapshot_indices = [1, 5, 15, len(times) - 1]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    for ax, idx in zip(axes, snapshot_indices):
        im = ax.imshow(frames[idx], cmap="hot", vmin=0, vmax=100, origin="upper")
        ax.set_title(f"t = {times[idx]:.2f} s")
        ax.axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Temperature (°C)")
    fig.suptitle("2D Transient Heat Diffusion (Method of Lines + solve_ivp)")
    plt.show()