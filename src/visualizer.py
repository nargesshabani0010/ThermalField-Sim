import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from src.field_analytics import compute_heat_flux
from src.sparse_solver import solve_steady_state_heat
from src.svd_interpolation import compress_field_svd


def plot_contour_and_flux(
    grid: np.ndarray, save_path: Optional[str] = None
) -> None:
    """
    Plot 2D isotherm contours overlaid with normalized heat flux vectors (quiver).
    """
    # Flip vertically so row 0 corresponds to y=0 (bottom) and row -1 to y=1 (top)
    grid_xy = np.flipud(grid)
    ny, nx = grid_xy.shape
    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)

    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y)

    qx, qy, q_mag = compute_heat_flux(grid_xy, dx, dy)

    fig, ax = plt.subplots(figsize=(7, 6))
    cf = ax.contourf(X, Y, grid_xy, levels=20, cmap="inferno")
    ax.contour(X, Y, grid_xy, levels=10, colors="white", linewidths=0.6, alpha=0.6)
    fig.colorbar(cf, ax=ax, label="Temperature (°C)")

    # Subsample interior points for clean quiver arrows
    step = max(1, nx // 14)
    sl = slice(3, -3, step)
    mag_safe = np.where(q_mag[sl, sl] == 0, 1.0, q_mag[sl, sl])

    ax.quiver(
        X[sl, sl],
        Y[sl, sl],
        qx[sl, sl] / mag_safe,
        qy[sl, sl] / mag_safe,
        color="cyan",
        scale=22,
        width=0.004,
    )

    ax.set_title("2D Isotherms & Heat Flux Direction Field (q = -k ∇T)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_surface_with_tangent(save_path: Optional[str] = None) -> None:
    """
    Plot the benchmark analytical thermal surface T(x, y) = 50 - 10(x^3 + y^3 - 3xy),
    highlighting its critical points and the tangent plane at (0.5, 0.5).
    """
    x = np.linspace(-0.4, 1.4, 120)
    y = np.linspace(-0.4, 1.4, 120)
    X, Y = np.meshgrid(x, y)
    Z = 50.0 - 10.0 * (X**3 + Y**3 - 3.0 * X * Y)

    # Tangent plane at (0.5, 0.5): T=55, Tx=7.5, Ty=7.5
    x0, y0, z0 = 0.5, 0.5, 55.0
    xt = np.linspace(0.1, 0.9, 30)
    yt = np.linspace(0.1, 0.9, 30)
    Xt, Yt = np.meshgrid(xt, yt)
    Zt = z0 + 7.5 * (Xt - x0) + 7.5 * (Yt - y0)

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.75, edgecolor="none")
    ax.plot_surface(Xt, Yt, Zt, color="orange", alpha=0.55)

    # Mark tangent point, saddle point (0,0), and hotspot (1,1)
    ax.scatter([x0], [y0], [z0], color="red", s=60, label="Tangent Point (0.5, 0.5)")
    ax.scatter([0.0], [0.0], [50.0], color="blue", s=60, label="Saddle Point (0, 0)")
    ax.scatter([1.0], [1.0], [60.0], color="magenta", s=60, label="Hotspot (1, 1)")

    ax.set_title("Analytical Thermal Surface, Critical Points & Tangent Plane")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Temperature (°C)")
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_svd_comparison(grid: np.ndarray, save_path: Optional[str] = None) -> None:
    """
    Save a side-by-side comparison of the original temperature field and
    its rank-3 and rank-8 SVD compressed reconstructions.
    """
    rec_k3, stats_k3 = compress_field_svd(grid, rank_k=3)
    rec_k8, stats_k8 = compress_field_svd(grid, rank_k=8)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    panels = [
        (grid, "Original Field (52×52)"),
        (
            rec_k3,
            f"SVD Rank-3 (Err: {stats_k3['relative_error_pct']:.2f}%, {stats_k3['compression_ratio']:.1f}x)",
        ),
        (
            rec_k8,
            f"SVD Rank-8 (Err: {stats_k8['relative_error_pct']:.2f}%, {stats_k8['compression_ratio']:.1f}x)",
        ),
    ]

    for ax, (data, title) in zip(axes, panels):
        im = ax.imshow(data, cmap="inferno", vmin=0, vmax=100, origin="upper")
        ax.set_title(title)
        ax.axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Temperature (°C)")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show_interactive_plotly_surface(
    grid: np.ndarray, save_html: Optional[str] = None
) -> None:
    """
    Generate an interactive 3D temperature surface using Plotly.
    """
    grid_xy = np.flipud(grid)
    ny, nx = grid_xy.shape
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y)

    fig = go.Figure(
        data=[
            go.Surface(
                x=X,
                y=Y,
                z=grid_xy,
                colorscale="Inferno",
                colorbar={"title": "Temp (°C)"},
            )
        ]
    )
    fig.update_layout(
        title="Interactive 3D Steady-State Temperature Surface",
        scene={
            "xaxis_title": "x",
            "yaxis_title": "y",
            "zaxis_title": "Temperature (°C)",
        },
        width=850,
        height=650,
    )

    if save_html:
        fig.write_html(save_html)
    fig.show()


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    temp_grid, _ = solve_steady_state_heat(n=50, top_temp=100.0)

    plot_contour_and_flux(temp_grid, save_path="assets/contour_flux.png")
    plot_surface_with_tangent(save_path="assets/surface_tangent.png")
    plot_svd_comparison(temp_grid, save_path="assets/svd_comparison.png")
    print("Static figures saved to assets/ directory.")

    show_interactive_plotly_surface(
        temp_grid, save_html="assets/interactive_surface.html"
    )