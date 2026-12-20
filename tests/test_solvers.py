import unittest

import numpy as np
from scipy.sparse.linalg import spsolve

from src.field_analytics import (
    compute_thermal_energy,
    find_isotherm_location,
    symbolic_hessian_analysis,
)
from src.sparse_solver import (
    benchmark_dense_vs_sparse,
    build_laplacian_2d,
    solve_steady_state_heat,
)
from src.svd_interpolation import compress_field_svd
from src.transient_ode import solve_transient_heat


class TestThermalFieldSim(unittest.TestCase):
    def test_second_order_spatial_convergence(self):
        """
        Verify O(h^2) convergence of the 5-point discrete Laplacian using the
        Method of Manufactured Solutions:
            T_exact(x, y) = sin(pi * x) * sin(pi * y)
            -Laplacian(T_exact) = 2 * pi^2 * sin(pi * x) * sin(pi * y)
        """
        grid_sizes = [15, 31, 63]  # h = 1/16, 1/32, 1/64
        errors = []

        for n in grid_sizes:
            h = 1.0 / (n + 1)
            coords = np.linspace(h, 1.0 - h, n)
            X, Y = np.meshgrid(coords, coords)

            u_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
            rhs = (h**2) * (2.0 * (np.pi**2) * u_exact)

            A = build_laplacian_2d(n)
            u_num = spsolve(A, rhs.ravel()).reshape((n, n))

            max_err = float(np.max(np.abs(u_num - u_exact)))
            errors.append(max_err)

        order_1 = np.log2(errors[0] / errors[1])
        order_2 = np.log2(errors[1] / errors[2])

        self.assertGreater(order_1, 1.98)
        self.assertLess(order_1, 2.02)
        self.assertGreater(order_2, 1.98)
        self.assertLess(order_2, 2.02)

    def test_dense_vs_sparse_equivalence_and_memory(self):
        stats = benchmark_dense_vs_sparse(n=15)
        self.assertGreater(stats["memory_reduction_pct"], 90.0)

    def test_transient_converges_to_steady_state(self):
        n = 10
        steady_grid, _ = solve_steady_state_heat(n=n, top_temp=100.0)
        transient = solve_transient_heat(
            n=n, alpha=0.05, t_span=(0.0, 10.0), n_eval=10, top_temp=100.0
        )
        final_frame = transient["frames"][-1]
        max_diff = float(np.max(np.abs(final_frame - steady_grid)))
        self.assertLess(max_diff, 0.05)

    def test_isotherm_root_finders_agree(self):
        grid, _ = solve_steady_state_heat(n=30, top_temp=100.0)
        y_coords = np.linspace(0.0, 1.0, grid.shape[0])
        center_profile = grid[:, grid.shape[1] // 2]

        iso = find_isotherm_location(y_coords, center_profile, target_temp=50.0)
        self.assertLess(iso["diff"], 1e-8)

    def test_thermal_energy_integration(self):
        grid, _ = solve_steady_state_heat(n=30, top_temp=100.0)
        dx = dy = 1.0 / (grid.shape[0] - 1)
        energy = compute_thermal_energy(grid, dx, dy)
        # Symmetry of 100°C on one edge and 0°C on three edges gives mean temp = 25°C
        self.assertAlmostEqual(energy["simpson"], 25.0, delta=0.5)

    def test_symbolic_hessian_classification(self):
        sym = symbolic_hessian_analysis()
        classifications = {
            cp["point"]: cp["classification"] for cp in sym["critical_points"]
        }
        self.assertEqual(classifications[(0.0, 0.0)], "Saddle Point")
        self.assertEqual(classifications[(1.0, 1.0)], "Local Maximum (Hotspot)")

    def test_svd_compression_accuracy(self):
        grid, _ = solve_steady_state_heat(n=20, top_temp=100.0)
        _, full_stats = compress_field_svd(grid, rank_k=grid.shape[0])
        self.assertLess(full_stats["relative_error_pct"], 1e-10)

        _, low_rank_stats = compress_field_svd(grid, rank_k=5)
        self.assertLess(low_rank_stats["relative_error_pct"], 5.0)
        self.assertGreater(low_rank_stats["compression_ratio"], 2.0)


if __name__ == "__main__":
    unittest.main()