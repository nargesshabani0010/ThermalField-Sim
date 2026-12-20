from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import interpolate, linalg

from src.sparse_solver import solve_steady_state_heat


def compress_field_svd(
    grid: np.ndarray, rank_k: int
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compress a 2D temperature field using truncated Singular Value Decomposition (SVD)
    by retaining only the top `rank_k` singular values.
    """
    U, s, VT = linalg.svd(grid, full_matrices=False)
    k = min(rank_k, len(s))

    reconstructed = (U[:, :k] * s[:k]) @ VT[:k, :]

    rel_error = float(
        np.linalg.norm(grid - reconstructed, ord="fro")
        / np.linalg.norm(grid, ord="fro")
    )
    energy_retained = float(np.sum(s[:k] ** 2) / np.sum(s**2))

    m, n = grid.shape
    original_elements = m * n
    compressed_elements = k * (m + n + 1)
    compression_ratio = float(original_elements / compressed_elements)

    metrics = {
        "rank_k": k,
        "relative_error_pct": rel_error * 100.0,
        "energy_retained_pct": energy_retained * 100.0,
        "compression_ratio": compression_ratio,
    }
    return reconstructed, metrics


def compare_sensor_interpolators(
    y_coords: np.ndarray,
    true_profile: np.ndarray,
    num_sensors: int = 7,
) -> Dict[str, object]:
    """
    Sample a 1D temperature profile at sparse sensor locations and compare
    Linear, CubicSpline, PCHIP, and Krogh polynomial interpolation methods.
    """
    sensor_idx = np.linspace(0, len(y_coords) - 1, num_sensors, dtype=int)
    y_sensors = y_coords[sensor_idx]
    t_sensors = true_profile[sensor_idx]

    methods = {
        "Linear (interp1d)": interpolate.interp1d(y_sensors, t_sensors, kind="linear")(
            y_coords
        ),
        "CubicSpline": interpolate.CubicSpline(y_sensors, t_sensors)(y_coords),
        "PCHIP": interpolate.PchipInterpolator(y_sensors, t_sensors)(y_coords),
        "Krogh Polynomial": interpolate.KroghInterpolator(y_sensors, t_sensors)(
            y_coords
        ),
    }

    rmse_scores = {
        name: float(np.sqrt(np.mean((pred - true_profile) ** 2)))
        for name, pred in methods.items()
    }

    return {
        "y_sensors": y_sensors,
        "t_sensors": t_sensors,
        "predictions": methods,
        "rmse": rmse_scores,
    }


if __name__ == "__main__":
    grid, _ = solve_steady_state_heat(n=50, top_temp=100.0)

    # 1. Evaluate SVD compression across ranks
    ranks = [1, 2, 3, 5, 8, 12]
    errors = []
    energies = []

    print("SVD Compression Results (52x52 Temperature Field):")
    for k in ranks:
        _, stats = compress_field_svd(grid, rank_k=k)
        errors.append(stats["relative_error_pct"])
        energies.append(stats["energy_retained_pct"])
        print(
            f"  Rank k={k:2d} | Relative Error: {stats['relative_error_pct']:6.3f}% | "
            f"Energy: {stats['energy_retained_pct']:7.3f}% | "
            f"Compression: {stats['compression_ratio']:.2f}x"
        )

    # 2. Evaluate sensor interpolation along vertical centerline
    y_coords = np.linspace(0.0, 1.0, grid.shape[0])
    center_profile = grid[:, grid.shape[1] // 2]
    interp_res = compare_sensor_interpolators(y_coords, center_profile, num_sensors=7)

    print("\nSensor Interpolation RMSE (7 Sensors along Centerline):")
    for name, score in interp_res["rmse"].items():
        print(f"  {name:18s}: RMSE = {score:.4f} °C")

    # 3. Plot both analyses side by side
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(ranks, errors, marker="o", color="crimson", linewidth=2)
    axes[0].set_title("SVD Compression: Relative Error vs. Rank k")
    axes[0].set_xlabel("Rank k (Singular Values Kept)")
    axes[0].set_ylabel("Relative Frobenius Error (%)")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(y_coords, center_profile, "k-", linewidth=2.5, label="True Profile")
    for name, pred in interp_res["predictions"].items():
        axes[1].plot(y_coords, pred, "--", label=name)
    axes[1].scatter(
        interp_res["y_sensors"],
        interp_res["t_sensors"],
        color="red",
        zorder=5,
        label="Sensors (n=7)",
    )
    axes[1].set_title("Temperature Profile Reconstruction from Sparse Sensors")
    axes[1].set_xlabel("Normalized Position y")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()