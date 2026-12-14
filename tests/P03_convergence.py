"""
Uniform-refinement convergence study with an unknown exact solution.

Domain Omega = (-2, 2)^2, uD = 0, and obstacles

    chi(x,y) = max{0, min{min{x+3/2, 1/2, 3/2-x}, min{y+3/2, 1/2, 3/2-y}}},
    xi = 3/4,

i.e. chi is a flat-topped "tent" (height 1/2 on the central square
[-1,1]^2, sloping down to 0 outside [-3/2,3/2]^2, so chi = 0 already
on all of dOmega) capped by the ceiling xi = 3/4. chi's own flat top
only reaches 1/2 < 3/4, so with f = 0 the upper obstacle would never
bind -- nothing pushes u above chi.

The source f is a disk bump, f = 5/2 on {x^2+y^2 < (1/2)^2} and f = 0
outside it, rather than a constant: a uniform f strong enough to push
the center up to xi already clears chi everywhere else too (checked
numerically -- there is no constant f giving contact with both
obstacles at once, since chi's pull, max height 1/2, is weak compared
to what it takes to reach xi = 3/4). Concentrating the push into a
disk smaller than chi's own footprint [-3/2,3/2]^2 lets the center get
shoved through to xi while the membrane still relaxes back down onto
chi's slopes further out, giving genuine double contact: u = chi on
part of the lower slopes, u = xi on a central cap, u free elsewhere.

Since u is not known in closed form, there is nothing to compare u_h
against: no L2/H1 errors, and no rho/rho_h (both require the exact
primal-dual pair (u, z)). The gap estimator eta_gap(uh, zh), however,
only needs the discrete pair and the problem data, so it is still
computed and used to track convergence.

Unlike the smooth benchmarks (P00-P02), chi here is only Lipschitz --
piecewise affine with creases along x,y = +-1, +-3/2, not affine on a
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

import contextlib  # noqa: I001
import csv
import io
import math
from pathlib import Path

from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import mesh, fem, default_scalar_type

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu_discontinuous
from pdaslib.interpolation import node_average


def chi_ufl(x):
    """Flat-topped tent obstacle, height 1/2 on [-1,1]^2, 0 outside [-3/2,3/2]^2."""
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
    return f"{'--':>5}" if rate is None else f"{rate:5.2f}"


def write_csv(path, records):
    """Write the convergence table (list of dicts, one per row) to `path`
    at full precision; rates that are not defined are left empty."""
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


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
    # (label, is_rate) for each column after n (iteration number, from 1) and dofs -- only quantities
    # that need no exact solution (no u/z errors, rho_h, rho or I(u))
    columns = [
        ("eta", False), ("rate", True),
        ("eta1", False), ("rate", True),
        ("eta2", False), ("rate", True),
        ("eta_corr", False), ("rate", True),
        ("eta1_corr", False), ("rate", True),
        ("eta2_corr", False), ("rate", True),
        ("I(uh)", False),
        ("D(zh)", False),
        ("|I-D|", False),
    ]
    header = f"{'n':>5} {'dofs':>8} {'newton':>6}" + "".join(
        f" {label:>5}" if is_rate else f" {label:>11}" for label, is_rate in columns
    )
    print(header)

    dofs_history = []
    eta_gap_history = []
    eta_corrected_history = []
    records = []

    # previous values of the quantities whose rate is reported
    prev = dict.fromkeys(["eta", "eta1", "eta2", "eta_corrected", "eta1_corrected", "eta2_corrected"])
    prev_dofs = None
    for step, N in enumerate(Ns):
        domain = mesh.create_rectangle(
            MPI.COMM_SELF, [np.array([-2, -2]), np.array([2, 2])], [N, N]
        )
        f, uD, chi, xi = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        silence = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with silence:
            u_h, mup, mum = problem.primal_solution()
            zh = problem.dual_solution(u_h, mup, mum)
            eta1_local, eta2_local = problem.gap_estimator_terms_local(u_h, zh)
            eta1c_local, eta2c_local = problem.gap_estimator_terms_local(u_h, zh, flux_correction=True)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, uD))

        eta1, eta2 = np.sum(eta1_local), np.sum(eta2_local)
        eta_gap_sum = eta1 + eta2
        eta1_corrected, eta2_corrected = np.sum(eta1c_local), np.sum(eta2c_local)
        eta_corrected = eta1_corrected + eta2_corrected
        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global

        cur = {"eta": eta_gap_sum, "eta1": eta1, "eta2": eta2,
               "eta_corrected": eta_corrected, "eta1_corrected": eta1_corrected,
               "eta2_corrected": eta2_corrected}
        rate = {k: safe_rate(prev[k], v, prev_dofs, dofs) for k, v in cur.items()}

        row = f"{step + 1:5d} {dofs:8d} {problem.newton_iterations:6d}"
        for k in ["eta", "eta1", "eta2", "eta_corrected", "eta1_corrected", "eta2_corrected"]:
            row += f" {cur[k]:11.4e} {fmt_rate(rate[k])}"
        row += f" {I_h:11.4e} {D_h:11.4e} {abs(I_h - D_h):11.4e}"
        print(row)
        records.append({
            "n": step + 1, "dofs": dofs, "newton_its": problem.newton_iterations,
            "eta": eta_gap_sum, "eta_rate": rate["eta"],
            "eta1": eta1, "eta1_rate": rate["eta1"],
            "eta2": eta2, "eta2_rate": rate["eta2"],
            "eta_corrected": eta_corrected, "eta_corrected_rate": rate["eta_corrected"],
            "eta1_corrected": eta1_corrected, "eta1_corrected_rate": rate["eta1_corrected"],
            "eta2_corrected": eta2_corrected, "eta2_corrected_rate": rate["eta2_corrected"],
            "I_uh": I_h,
            "D_zh": D_h,
            "I_minus_D": abs(I_h - D_h),
        })

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)
        eta_corrected_history.append(eta_corrected)

        prev, prev_dofs = cur, dofs

        # Per-step VTU: u is the raw CR solution (its jumps are visible),
        # u_avg its node-averaged (continuous P1) version
        lam_h = fem.Function(problem.L0)
        lam_h.x.array[:] = mup.x.array - mum.x.array
        vtu_dir = Path(__file__).parent / "output" / "P03_vtu"
        vtu_dir.mkdir(parents=True, exist_ok=True)
        output_vtu_discontinuous(
            vtu_dir / f"P03_{step + 1:02d}.vtu", domain,
            point_fields={"u": u_h, "u_avg": node_average(u_h, uD), "chi": chi, "xi": xi, "z": zh},
            cell_fields={"lambda": lam_h},
        )

    csv_path = Path(__file__).parent / "output" / "P03_convergence.csv"
    write_csv(csv_path, records)
    print(f"table written to {csv_path}")

    dofs_arr = np.array(dofs_history)
    for name, history in [("eta", eta_gap_history), ("eta_corrected", eta_corrected_history)]:
        eta_arr = np.array(history)
        positive = eta_arr > 0.0
        if positive.sum() < len(eta_arr):
            print(f"note: excluding {(~positive).sum()} non-positive {name}(uh,zh) value(s) "
                  "from the log-log fit (coarse-mesh estimator noise near the obstacle's creases)")
        if positive.sum() >= 2:
            slope, _ = np.polyfit(np.log(dofs_arr[positive]), np.log(eta_arr[positive]), 1)
            print(f"log-log fitted slope of {name}(uh,zh) vs dofs: {slope:.4f}")
        else:
            print(f"not enough positive {name}(uh,zh) values to fit a slope")


if __name__ == "__main__":
    run_convergence_study()
