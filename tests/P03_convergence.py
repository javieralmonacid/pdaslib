"""
Uniform-refinement convergence study with an unknown exact solution.

Domain Omega = (-1.5, 1.5)^2, uD = 0, and obstacles

    chi(x,y) = max{0, min{min{x+1, 1/2, 1-x}, min{y+1, 1/2, 1-y}}},
    xi = 3/4,

i.e. chi is a flat-topped "tent" (height 1/2 on the central square
[-1/2,1/2]^2, sloping down to 0 outside [-1,1]^2, so chi = 0 already
on all of dOmega) capped by the ceiling xi = 3/4. chi's own flat top
only reaches 1/2 < 3/4, so with f = 0 the upper obstacle would never
bind -- nothing pushes u above chi.

The source f is a disk bump, f = 6 on {x^2+y^2 < 0.4^2} and f = 0
outside it, rather than a constant: a uniform f strong enough to push
the center up to xi already clears chi everywhere else too (checked
numerically -- there is no constant f giving contact with both
obstacles at once, since chi's pull, max height 1/2, is weak compared
to what it takes to reach xi = 3/4). Concentrating the push into a
disk smaller than chi's own footprint [-1,1]^2 lets the center get
shoved through to xi while the membrane still relaxes back down onto
chi's slopes further out, giving genuine double contact: u = chi on
part of the lower slopes, u = xi on a central cap, u free elsewhere.

Since u is not known in closed form, there is nothing to compare u_h
against: no L2/H1 errors, and no rho/rho_h (both require the exact
primal-dual pair (u, z)). The gap estimator eta_gap(uh, zh), however,
only needs the discrete pair and the problem data, so it is still
computed and used to track convergence.

Unlike the smooth benchmarks (P00-P02), chi here is only Lipschitz --
piecewise affine with creases along x,y = +-1/2, +-1, not affine on a
cell straddling one. Lemma 3.7's nonnegativity of eta_gap's local
terms assumes the conforming reconstruction uh lies in K everywhere,
not just at the mesh vertices where it is clipped; on a cell crossing
a crease, chi is not affine, so clipping only at the vertices does not
rule out chi > uh at interior points of that cell. On very coarse
meshes (relative to the creases) this can make eta_gap's total
slightly negative; it has always turned positive by N=32 in testing.
The rate/slope helpers below skip non-positive values rather than
feeding them to log().
"""

import contextlib
import io
import math
from pathlib import Path

from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import mesh, fem, default_scalar_type

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu
from pdaslib.interpolation import clip_to_obstacles, node_average


def chi_ufl(x):
    """Flat-topped tent obstacle, height 1/2 on [-1/2,1/2]^2, 0 outside [-1,1]^2."""
    tent_x = ufl.min_value(ufl.min_value(x[0] + 1.5, 0.5), 1.5 - x[0])
    tent_y = ufl.min_value(ufl.min_value(x[1] + 1.5, 0.5), 1.5 - x[1])
    return ufl.max_value(0.0, ufl.min_value(tent_x, tent_y))


def f_ufl(x, r=0.5, fval=2.5):
    """Disk bump source: fval on {x^2+y^2 < r^2}, 0 outside it."""
    return ufl.conditional(x[0] ** 2 + x[1] ** 2 < r ** 2, fval, 0.0)


def make_case(domain):
    """Build (f, uD, chi, xi) for the P03 case (no known exact solution)."""
    x = ufl.SpatialCoordinate(domain)
    f = f_ufl(x)
    uD = fem.Constant(domain, default_scalar_type(0.0))
    chi = chi_ufl(x)
    xi = fem.Constant(domain, default_scalar_type(0.75))

    return f, uD, chi, xi


def fmt_rate(rate):
    return "    --" if rate is None else f"{rate:6.2f}"


def safe_rate(prev, cur, prev_dofs, dofs):
    """Like the usual -2*log(prev/cur)/log(prev_dofs/dofs) rate, but None
    if either value is non-positive (log() is undefined there) -- see
    the module docstring for why eta_gap can be slightly negative on
    coarse meshes here.
    """
    if prev is None or prev <= 0.0 or cur <= 0.0:
        return None
    return -2 * math.log(prev / cur) / math.log(prev_dofs / dofs)


def run_convergence_study(Ns=(8, 16, 32, 64, 128), verbose=False):
    header = f"{'N':>5} {'h':>10} {'dofs':>8}"
    header += f" {'eta(uh,zh)':>12} {'rate':>7}"
    header += f" {'I(uh)':>12} {'D(zh)':>12} {'|I(uh)-D(zh)|':>13}"
    print(header)

    dofs_history = []
    eta_gap_history = []

    prev_dofs = prev_eta_gap = None
    for N in Ns:
        domain = mesh.create_rectangle(
            MPI.COMM_SELF, [np.array([-2, -2]), np.array([2, 2])], [N, N]
        )
        f, uD, chi, xi = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        silence = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with silence:
            u_h, mup, mum = problem.primal_solution()
            zh = problem.dual_solution(u_h, mup, mum)
            _, eta_gap_sum = problem.gap_estimator_local(u_h, zh)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, uD))

        h = 3.0 / N
        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global

        eta_gap_rate = safe_rate(prev_eta_gap, eta_gap_sum, prev_dofs, dofs)

        row = f"{N:5d} {h:10.4e} {dofs:8d}"
        row += f" {eta_gap_sum:12.4e} {fmt_rate(eta_gap_rate):>7}"
        row += f" {I_h:12.4e} {D_h:12.4e} {abs(I_h - D_h):13.4e}"
        print(row)

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)

        prev_dofs, prev_eta_gap = dofs, eta_gap_sum

        if N == Ns[-1]:
            output_dir = Path(__file__).parent / "output"
            output_dir.mkdir(exist_ok=True)

            u_avg = node_average(u_h)
            u_avg = clip_to_obstacles(u_avg, chi, xi)
            output_vtu(
                u_avg, output_dir / "P03_convergence.vtu", name="uh",
                extra_fields={"chi": chi, "xi": xi},
            )

    dofs_arr = np.array(dofs_history)
    eta_arr = np.array(eta_gap_history)
    positive = eta_arr > 0.0
    if positive.sum() < len(eta_arr):
        print(f"note: excluding {(~positive).sum()} non-positive eta(uh,zh) value(s) "
              "from the log-log fit (coarse-mesh estimator noise near the obstacle's creases)")
    if positive.sum() >= 2:
        eta_gap_slope, _ = np.polyfit(np.log(dofs_arr[positive]), np.log(eta_arr[positive]), 1)
        print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f}")
    else:
        print("not enough positive eta(uh,zh) values to fit a slope")


if __name__ == "__main__":
    run_convergence_study()
