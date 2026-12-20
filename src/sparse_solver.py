import time
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def build_laplacian_2d(n: int) -> sp.csr_array:
    """
    Build the 2D discrete Laplacian matrix for an n x n interior grid
    using a 5-point finite difference stencil in CSR sparse format.
    """
    main_diag = 4.0 * np.ones(n)
    off_diag = -1.0 * np.ones(n - 1)

    # 1D tridiagonal block
    T = sp.diags_array([off_diag, main_diag, off_diag], offsets=[-1, 0, 1], format="csr")
    I = sp.eye_array(n, format="csr")

    # 2D Laplacian via Kronecker sum: A = (I kron T) + (T kron I)
    A = sp.kron(I, T, format="csr") + sp.kron(T, I, format="csr")
    return A


def solve_steady_state_heat(
    n: int,
    top_temp: float = 100.0,
    bottom_temp: float = 0.0,
    left_temp: float = 0.0,
    right_temp: float = 0.0,
) -> Tuple[np.ndarray, sp.csr_array]:
    """
    Solve the 2D steady-state heat equation (Laplace equation) on a square plate.

    Returns:
        grid: (n + 2) x (n + 2) temperature array including boundaries.
        A: Sparse coefficient matrix in CSR format.
    """
    A = build_laplacian_2d(n)
    b = np.zeros((n, n), dtype=float)

    # Apply Dirichlet boundary conditions to the right-hand side
    b[0, :] += top_temp
    b[-1, :] += bottom_temp
    b[:, 0] += left_temp
    b[:, -1] += right_temp

    # Solve sparse linear system
    t_interior = spsolve(A, b.ravel()).reshape((n, n))

    # Assemble full grid including boundaries
    grid = np.zeros((n + 2, n + 2), dtype=float)
    grid[0, :] = top_temp
    grid[-1, :] = bottom_temp
    grid[:, 0] = left_temp
    grid[:, -1] = right_temp
    grid[1:-1, 1:-1] = t_interior

    return grid, A


def benchmark_dense_vs_sparse(n: int = 40) -> Dict[str, float]:
    """
    Compare memory usage and solve time between Dense (scipy.linalg.solve)
    and Sparse (scipy.sparse.linalg.spsolve) solvers for an n x n interior grid.
    """
    A_sparse = build_laplacian_2d(n)
    b = np.ones(n * n, dtype=float)

    # Sparse memory and timing
    sparse_bytes = (
        A_sparse.data.nbytes + A_sparse.indices.nbytes + A_sparse.indptr.nbytes
    )
    t0 = time.perf_counter()
    x_sparse = spsolve(A_sparse, b)
    sparse_time = time.perf_counter() - t0

    # Dense memory and timing
    A_dense = A_sparse.toarray()
    dense_bytes = A_dense.nbytes
    t0 = time.perf_counter()
    x_dense = la.solve(A_dense, b)
    dense_time = time.perf_counter() - t0

    assert np.allclose(x_sparse, x_dense), "Sparse and dense solutions do not match!"

    return {
        "matrix_size": n * n,
        "dense_memory_mb": dense_bytes / (1024**2),
        "sparse_memory_mb": sparse_bytes / (1024**2),
        "memory_reduction_pct": (1 - sparse_bytes / dense_bytes) * 100,
        "dense_time_sec": dense_time,
        "sparse_time_sec": sparse_time,
        "speedup": dense_time / sparse_time,
    }


if __name__ == "__main__":
    # 1. Run benchmark
    stats = benchmark_dense_vs_sparse(n=40)
    print(f"System size: {stats['matrix_size']} x {stats['matrix_size']}")
    print(f"Dense Memory : {stats['dense_memory_mb']:.2f} MB")
    print(f"Sparse Memory: {stats['sparse_memory_mb']:.4f} MB")
    print(f"Memory Saved : {stats['memory_reduction_pct']:.2f}%")
    print(f"Dense Time   : {stats['dense_time_sec']:.4f} s")
    print(f"Sparse Time  : {stats['sparse_time_sec']:.4f} s")
    print(f"Speedup      : {stats['speedup']:.1f}x")

    # 2. Solve and visualize sparsity pattern + heatmap
    temp_grid, A_mat = solve_steady_state_heat(n=50, top_temp=100.0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].spy(A_mat[:200, :200], markersize=2)
    axes[0].set_title("Sparsity Pattern of 2D Laplacian (Top-Left 200x200)")

    im = axes[1].imshow(temp_grid, cmap="hot", origin="upper")
    axes[1].set_title("Steady-State 2D Temperature Distribution")
    fig.colorbar(im, ax=axes[1], label="Temperature (°C)")

    plt.tight_layout()
    plt.show()