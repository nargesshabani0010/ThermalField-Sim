# ThermalField-Sim

A modular scientific computing engine in Python for **2D Heat Diffusion Simulation**, **Sparse Linear Algebra Benchmarking**, **Multivariable Field Analytics**, and **SVD-Based Data Compression**.

Built with **NumPy**, **SciPy**, **SymPy**, **Matplotlib**, and **Plotly**.

---

## Mathematical Formulation

### 1. Steady-State Heat Equation (Elliptic PDE)
On a unit square plate $\Omega = [0, 1]^2$ with Dirichlet boundary conditions, steady-state temperature $T(x, y)$ satisfies Laplace's equation:
$$\nabla^2 T = \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} = 0$$

Discretizing on an $N \times N$ interior grid with spacing $h = \frac{1}{N+1}$ via a 5-point finite-difference stencil yields a sparse linear system:
$$A \mathbf{t} = \mathbf{b}, \quad A = (I_N \otimes T_N) + (T_N \otimes I_N)$$
where $A \in \mathbb{R}^{N^2 \times N^2}$ is stored in Compressed Sparse Row (**CSR**) format.

### 2. Transient Heat Diffusion (Method of Lines)
The time-dependent heat equation is semi-discretized into a coupled system of ODEs:
$$\frac{d\mathbf{t}}{dt} = \frac{\alpha}{h^2}(-A\mathbf{t} + \mathbf{b})$$
and integrated in time using `scipy.integrate.solve_ivp` (`RK45`).

---

## Key Features & Modules

| Module | Core Capabilities | Key Tools |
| :--- | :--- | :--- |
| `src/sparse_solver.py` | 2D CSR Laplacian assembly, steady-state solver, Dense vs. Sparse memory & runtime benchmark | `scipy.sparse`, `spsolve`, `scipy.linalg.solve` |
| `src/transient_ode.py` | Time-evolution simulation of heat diffusion from initial state to equilibrium | `scipy.integrate.solve_ivp` |
| `src/field_analytics.py` | Heat flux ($\mathbf{q} = -k\nabla T$), finite-difference error comparison, 2D thermal energy integration, isotherm root-finding, symbolic Hessian & directional derivative | `np.gradient`, `trapezoid`, `simpson`, `brentq`, `newton`, `SymPy` |
| `src/svd_interpolation.py` | Low-rank SVD compression of 2D fields & sensor profile reconstruction | `scipy.linalg.svd`, `CubicSpline`, `PchipInterpolator`, `KroghInterpolator` |
| `src/visualizer.py` | Isotherm contours + flux quiver fields, 3D surface with tangent plane, interactive 3D HTML visualization | `Matplotlib`, `Plotly` |
| `tests/test_solvers.py` | Automated numerical verification including $O(h^2)$ convergence proof | `unittest` |

---

## Visual Highlights

### 2D Isotherms & Heat Flux Vector Field
![Isotherms and Heat Flux](assets/contour_flux.png)

### SVD Low-Rank Compression
![SVD Compression Comparison](assets/svd_comparison.png)

### Analytical Surface, Critical Points & Tangent Plane
![3D Surface and Tangent Plane](assets/surface_tangent.png)

---

## Numerical Verification

The spatial solver is verified using the **Method of Manufactured Solutions** with $T_{\text{exact}}(x, y) = \sin(\pi x)\sin(\pi y)$ on grids $N \in \{15, 31, 63\}$. Refining the mesh step size $h$ by a factor of $2$ reduces the maximum error by a factor of $4$, confirming **second-order accuracy $O(h^2)$**.

---

## Quick Start

1. **Clone the repository**
   ```bash
   git clone [https://github.com/nargesshabani0010/ThermalField-Sim.git](https://github.com/nargesshabani0010/ThermalField-Sim.git)
   cd ThermalField-Sim