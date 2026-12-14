# pdaslib: a small library of doubly-constrained problems

Doubly-constrained (bilateral) variational problems, primal-dual a posteriori strategy.

`pdaslib` solves variational problems whose unknown is constrained from both sides, from below and from above. It uses nonconforming finite elements and primal-dual active-set (semismooth Newton) solvers, and it computes primal-dual a posteriori error estimators that drive adaptive mesh refinement. It is built on [FEniCSx (dolfinx)](https://fenicsproject.org).

Each problem has its own class. The tools shared by all problems are in separate modules: interpolation operators, marking and prolongation for adaptivity, and output.

## Implemented problems

| Problem | Class | Discretization |
| --- | --- | --- |
| Double obstacle problem for the Poisson equation | `pdaslib.DoubleObstaclePoisson` | CR / DG0 primal, RT dual |

More doubly-constrained problems will be added.

## Double obstacle problem for the Poisson equation

Given a bounded domain $\Omega \subset \mathbb{R}^d$ ($d = 2, 3$), a body force $f$, Dirichlet data $u_D$ and obstacles $\chi \le \xi$, find $u$ in

$$K = \lbrace v \in H^1(\Omega) : v = u_D \text{ on } \partial\Omega,\ \chi \le v \le \xi \text{ in } \Omega \rbrace$$

minimizing $I(v) = \tfrac12 \int_\Omega |\nabla v|^2 \thinspace dx - \int_\Omega f v \thinspace dx$. Equivalently, find $u$ and a Lagrange multiplier $\lambda$ with

$$-\Delta u + \lambda = f \text{ in } \Omega, \qquad \lambda \le 0 \text{ where } u = \chi, \quad \lambda \ge 0 \text{ where } u = \xi, \quad \lambda = 0 \text{ where } \chi < u < \xi.$$

`DoubleObstaclePoisson` provides:

- **Primal solve:** Crouzeix-Raviart (CR) for $u$ and DG0 for $\lambda$. The discrete complementarity system is solved with a two-sided primal-dual active-set (semismooth Newton) method, which can be warm-started from a given active set. Linear systems are solved with MUMPS.
- **Dual solve:** the flux $z_h$ in lowest-order Raviart-Thomas, recovered from $(u_h, \lambda_h)$ with the Marini formula.
- **A posteriori estimation:** cell-wise gap estimator $\eta_{\text{gap}}^2$, optionally with a flux correction, the primal and dual energies $I$ and $D$, and primal-dual errors $\rho^2$, both discrete and continuous, for problems with known solutions.

Meshes of triangles (2D) and tetrahedra (3D) are supported. The solver runs in serial.

## Shared tools

These modules are not tied to a particular problem:

- **Interpolation:** CR and RT quasi-interpolants (facet averages), node averaging (Oswald interpolation) of CR functions to continuous P1 with Dirichlet data imposed at boundary vertices, and clipping to the constraints.
- **Adaptivity:** Dörfler marking, and prolongation of per-cell data (such as an active set) to a refined mesh.
- **Output:** VTU files, including a writer that keeps CR/RT discontinuities visible in ParaView.

## Installation

dolfinx and PETSc are easiest to install from conda-forge. The conda-forge PETSc build includes MUMPS. Then install `pdaslib` into the same environment:

```bash
conda create -n fenicsx-env -c conda-forge fenics-dolfinx
conda activate fenicsx-env
pip install -e .
```

The code has been tested with dolfinx 0.11.

## Usage and examples

The scripts in the `tests/` folder show how to use the library. Each one builds a problem, solves it and evaluates the estimators. The adaptive variants also run the full solve, estimate, mark and refine loop. The scripts are convergence studies in 2D and 3D, with and without known exact solutions. The prefix of each file names the problem: `P` for the double obstacle problem for the Poisson equation, with other problems getting their own letters as they are added. Files without a suffix (`P01`, `P02`, …) use uniform refinement. The `b` and `c` variants are adaptive, with different estimators or solver options. See [tests/README.md](tests/README.md) for a description of each example. Run one with, for example:

```bash
python tests/P01_convergence.py
```

Tables are printed to the terminal. CSV files and per-step VTU files are written to `tests/output/`.

## Package layout

| Module | Contents |
| --- | --- |
| `pdaslib.poisson` | `DoubleObstaclePoisson`, for the double obstacle problem for the Poisson equation: primal and dual solvers, energies, estimators, primal-dual errors |
| `pdaslib.interpolation` | CR and RT quasi-interpolants, node averaging to P1, clipping to the constraints |
| `pdaslib.marking` | Dörfler marking, prolongation of cell-wise data to refined meshes |
| `pdaslib.graphics` | VTU output, including a cell-wise discontinuous writer for CR/RT fields |

## License

MIT. See [LICENSE](LICENSE).
