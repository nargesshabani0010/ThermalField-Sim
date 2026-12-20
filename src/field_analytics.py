from typing import Callable, Dict, List, Tuple

import numpy as np
import sympy as sp
from scipy import integrate, interpolate, optimize

from src.sparse_solver import solve_steady_state_heat


def compute_heat_flux(
    grid: np.ndarray, dx: float, dy: float, k: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 2D heat flux vector q = -k * grad(T) using central differences (np.gradient).

    Returns:
        qx, qy: Heat flux components along x (columns) and y (rows).
        magnitude: Euclidean norm of the heat flux vector at each grid point.
    """
    dT_dy, dT_dx = np.gradient(grid, dy, dx)
    qx = -k * dT_dx
    qy = -k * dT_dy
    magnitude = np.hypot(qx, qy)
    return qx, qy, magnitude


def compare_derivative_schemes(
    f: Callable[[float], float],
    df_exact: Callable[[float], float],
    x0: float,
    h_values: List[float],
) -> List[Dict[str, float]]:
    """
    Compare forward, backward, and central finite-difference errors across step sizes h.
    """
    exact = df_exact(x0)
    results = []
    for h in h_values:
        fwd = (f(x0 + h) - f(x0)) / h
        bwd = (f(x0) - f(x0 - h)) / h
        cnt = (f(x0 + h) - f(x0 - h)) / (2.0 * h)
        results.append(
            {
                "h": h,
                "forward_err": abs(fwd - exact),
                "backward_err": abs(bwd - exact),
                "central_err": abs(cnt - exact),
            }
        )
    return results


def compute_thermal_energy(grid: np.ndarray, dx: float, dy: float) -> Dict[str, float]:
    """
    Compute total 2D thermal integral over the plate using Trapezoid and Simpson rules.
    """
    y_coords = np.arange(grid.shape[0]) * dy
    x_coords = np.arange(grid.shape[1]) * dx

    trap_x = integrate.trapezoid(grid, x=x_coords, axis=1)
    energy_trapezoid = float(integrate.trapezoid(trap_x, x=y_coords))

    simp_x = integrate.simpson(grid, x=x_coords, axis=1)
    energy_simpson = float(integrate.simpson(simp_x, x=y_coords))

    return {
        "trapezoid": energy_trapezoid,
        "simpson": energy_simpson,
        "abs_diff": abs(energy_trapezoid - energy_simpson),
    }


def find_isotherm_location(
    y_coords: np.ndarray, temp_profile: np.ndarray, target_temp: float
) -> Dict[str, float]:
    """
    Find the exact y-coordinate where temperature equals target_temp
    using CubicSpline interpolation with Brentq and Newton root-finders.
    """
    spline = interpolate.CubicSpline(y_coords, temp_profile)
    d_spline = spline.derivative()

    def target_func(y: float) -> float:
        return float(spline(y) - target_temp)

    def target_deriv(y: float) -> float:
        return float(d_spline(y))

    root_brentq = optimize.brentq(target_func, y_coords[0], y_coords[-1])
    closest_idx = int(np.argmin(np.abs(temp_profile - target_temp)))
    x0 = float(y_coords[closest_idx])
    root_newton = optimize.newton(target_func, x0=x0, fprime=target_deriv)

    return {
        "brentq_y": float(root_brentq),
        "newton_y": float(root_newton),
        "diff": abs(float(root_brentq) - float(root_newton)),
    }


def symbolic_hessian_analysis(
    direction: Tuple[float, float] = (3.0, 4.0), eval_point: Tuple[float, float] = (0.5, 0.5)
) -> Dict[str, object]:
    """
    Perform symbolic gradient, Hessian classification of critical points,
    and directional derivative analysis on a 2D benchmark thermal surface:
        T(x, y) = 50 - 10 * (x^3 + y^3 - 3*x*y)
    """
    x, y = sp.symbols("x y", real=True)
    T = 50 - 10 * (x**3 + y**3 - 3 * x * y)

    Tx = sp.diff(T, x)
    Ty = sp.diff(T, y)
    H = sp.hessian(T, (x, y))

    # Find and classify real critical points
    raw_points = sp.solve([Tx, Ty], (x, y), dict=True)
    critical_points = []
    for pt in raw_points:
        if all(val.is_real for val in pt.values()):
            H_pt = H.subs(pt)
            det_H = float(H_pt.det())
            Txx = float(H_pt[0, 0])

            if det_H < 0:
                kind = "Saddle Point"
            elif det_H > 0 and Txx < 0:
                kind = "Local Maximum (Hotspot)"
            elif det_H > 0 and Txx > 0:
                kind = "Local Minimum (Cold Spot)"
            else:
                kind = "Inconclusive"

            critical_points.append(
                {
                    "point": (float(pt[x]), float(pt[y])),
                    "T_value": float(T.subs(pt)),
                    "det_H": det_H,
                    "classification": kind,
                }
            )

    # Directional derivative at eval_point along direction vector
    grad_vec = np.array(
        [
            float(Tx.subs({x: eval_point[0], y: eval_point[1]})),
            float(Ty.subs({x: eval_point[0], y: eval_point[1]})),
        ]
    )
    u = np.array(direction, dtype=float)
    u_unit = u / np.linalg.norm(u)
    dir_deriv = float(np.dot(grad_vec, u_unit))

    return {
        "expression": str(T),
        "critical_points": critical_points,
        "eval_point": eval_point,
        "gradient_at_point": grad_vec,
        "directional_derivative": dir_deriv,
    }


if __name__ == "__main__":
    # 1. Solve steady-state plate on [0, 1] x [0, 1]
    n = 50
    grid, _ = solve_steady_state_heat(n=n, top_temp=100.0)
    dx = dy = 1.0 / (n + 1)

    # 2. Heat flux analysis
    qx, qy, q_mag = compute_heat_flux(grid, dx, dy)
    print(f"Max Heat Flux Magnitude: {q_mag.max():.2f}")

    # 3. Numerical integration (total thermal energy)
    energy = compute_thermal_energy(grid, dx, dy)
    print(
        f"Total Energy -> Trapezoid: {energy['trapezoid']:.6f}, "
        f"Simpson: {energy['simpson']:.6f}"
    )

    # 4. Root finding for 50°C isotherm along vertical centerline
    y_coords = np.linspace(0.0, 1.0, grid.shape[0])
    center_profile = grid[:, grid.shape[1] // 2]
    iso = find_isotherm_location(y_coords, center_profile, target_temp=50.0)
    print(
        f"50°C Isotherm on Centerline -> Brentq: y={iso['brentq_y']:.6f}, "
        f"Newton: y={iso['newton_y']:.6f}"
    )

    # 5. Finite difference error comparison on sin(x) at x=1.0
    print("\nFinite Difference Error Comparison on sin(x) at x=1.0:")
    fd_errors = compare_derivative_schemes(np.sin, np.cos, 1.0, [1e-1, 1e-2, 1e-3, 1e-4])
    for row in fd_errors:
        print(
            f"  h={row['h']:.0e} | Forward: {row['forward_err']:.2e} | "
            f"Backward: {row['backward_err']:.2e} | Central: {row['central_err']:.2e}"
        )

    # 6. Symbolic Hessian & directional derivative
    sym = symbolic_hessian_analysis()
    print(f"\nSymbolic Surface: T(x, y) = {sym['expression']}")
    for cp in sym["critical_points"]:
        print(
            f"  Critical Point {cp['point']}: T={cp['T_value']:.1f}, "
            f"det(H)={cp['det_H']:.1f} -> {cp['classification']}"
        )
    print(
        f"  Directional Derivative at {sym['eval_point']}: {sym['directional_derivative']:.4f}"
    )