"""
Uniform-refinement convergence study for a 3D bilateral problem with an
unknown exact solution.

Domain Omega = (0, 1)^3 (tetrahedral meshes), uD = 0, piecewise
constant source

    f(x,y,z) = +10 if y > 1/2,   -10 if y < 1/2,

and obstacles

    chi(x,y,z) = -z psi(x,y),    xi(x,y,z) = +z psi(x,y),

where psi(x,y) = dist((x,y), d[0,1]^2) = min{x, 1-x, y, 1-y} is the 2D
distance from (x,y) to the boundary of the unit square (a pyramid, 0
on the square's boundary, up to 1/2 at its center). Both obstacles
vanish on the lateral faces x = 0, 1, y = 0, 1 and on the bottom face
z = 0, where they pinch u to 0, and open up linearly in z towards the
top face z = 1. uD = 0 is compatible with K: chi = xi = 0 on the
lateral and bottom faces, and chi <= 0 <= xi on the top one. The
source pushes u up against xi on the half y > 1/2 and down against
chi on the half y < 1/2, so both obstacles are active.

For even N the plane y = 1/2 is a mesh plane, so f is constant on
every cell; then int_T f (x - x_T) dx = 0 and the flux correction
(DoubleObstaclePoisson.flux_correction_rh) vanishes, so eta and
eta_corrected coincide.

Since u is not known in closed form, there is nothing to compare u_h
against: no L2/H1 errors, and no rho/rho_h (both require the exact
primal-dual pair (u, z)). The gap estimator eta_gap(uh, zh), however,
only needs the discrete pair and the problem data, so it is still
computed and used to track convergence.

Rates are taken with respect to h ~ dofs^(-1/3) (3D), so the printed
rates are comparable to the 2D examples' (~2 for squared quantities
at the optimal rate).

As in P03/P04, the obstacles are only Lipschitz: psi has creases along
the planes x = y and x = 1-y, so chi and xi are not affine on a cell
straddling one, and clipping the conforming reconstruction of uh at
the mesh vertices does not rule out uh leaving [chi, xi] inside such a
cell. On coarse meshes this can make eta_gap's total slightly
negative, so the rate/slope helpers below skip non-positive values
rather than feeding them to log().
"""

import contextlib  # noqa: I001
import csv
import io
import math
import time
from pathlib import Path

from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import mesh, fem, default_scalar_type

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu_discontinuous
from pdaslib.interpolation import node_average

# Spatial dimension, for the rates (h ~ dofs^(-1/DIM))
DIM = 3


def psi_ufl(x):
    """2D distance from (x, y) to the boundary of the unit square."""
    return ufl.min_value(ufl.min_value(x[0], 1.0 - x[0]), ufl.min_value(x[1], 1.0 - x[1]))


def make_case(domain, f_value=10.0):
    """Build (f, uD, chi, xi) for the P06 case (no known exact solution):
    f = +f_value for y > 1/2 and -f_value for y < 1/2."""
    x = ufl.SpatialCoordinate(domain)
    psi = psi_ufl(x)
    f = ufl.conditional(x[1] > 0.5, f_value, -f_value)
    uD = fem.Constant(domain, default_scalar_type(0.0))
    chi = -x[2] * psi
    xi = x[2] * psi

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
    """Rate w.r.t. h ~ dofs^(-1/DIM), i.e. -DIM*log(prev/cur)/log(prev_dofs/dofs);
    None on the first mesh or if either value is non-positive (log() is
    undefined there) -- see the module docstring for why eta_gap can be
    slightly negative on coarse meshes here.
    """
    if prev is None or prev <= 0.0 or cur <= 0.0:
        return None
    return -DIM * math.log(prev / cur) / math.log(prev_dofs / dofs)


def run_convergence_study(Ns=(4, 8, 16, 32), write_vtu=True, verbose=False):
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
    ) + f" {'time':>8}"
    print(header)

    dofs_history = []
    eta_gap_history = []
    eta_corrected_history = []
    records = []

    # previous values of the quantities whose rate is reported
    prev = dict.fromkeys(["eta", "eta1", "eta2", "eta_corrected", "eta1_corrected", "eta2_corrected"])
    prev_dofs = None
    for step, N in enumerate(Ns):
        t_start = time.perf_counter()
        domain = mesh.create_unit_cube(MPI.COMM_SELF, N, N, N)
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

        # Per-step VTU: u is the raw CR solution (its jumps are visible),
        # u_avg its node-averaged (continuous P1) version
        lam_h = fem.Function(problem.L0)
        lam_h.x.array[:] = mup.x.array - mum.x.array
        if write_vtu:
            vtu_dir = Path(__file__).parent / "output" / "P06_vtu"
            vtu_dir.mkdir(parents=True, exist_ok=True)
            output_vtu_discontinuous(
                vtu_dir / f"P06_{step + 1:02d}.vtu", domain,
                point_fields={"u": u_h, "u_avg": node_average(u_h, uD), "chi": chi, "xi": xi, "z": zh},
                cell_fields={"lambda": lam_h},
            )
        elapsed = time.perf_counter() - t_start

        row = f"{step + 1:5d} {dofs:8d} {problem.newton_iterations:6d}"
        for k in ["eta", "eta1", "eta2", "eta_corrected", "eta1_corrected", "eta2_corrected"]:
            row += f" {cur[k]:11.4e} {fmt_rate(rate[k])}"
        row += f" {I_h:11.4e} {D_h:11.4e} {abs(I_h - D_h):11.4e} {elapsed:7.1f}s"
        print(row, flush=True)
        records.append({
            "n": step + 1, "N": N, "dofs": dofs, "newton_its": problem.newton_iterations,
            "eta": eta_gap_sum, "eta_rate": rate["eta"],
            "eta1": eta1, "eta1_rate": rate["eta1"],
            "eta2": eta2, "eta2_rate": rate["eta2"],
            "eta_corrected": eta_corrected, "eta_corrected_rate": rate["eta_corrected"],
            "eta1_corrected": eta1_corrected, "eta1_corrected_rate": rate["eta1_corrected"],
            "eta2_corrected": eta2_corrected, "eta2_corrected_rate": rate["eta2_corrected"],
            "I_uh": I_h,
            "D_zh": D_h,
            "I_minus_D": abs(I_h - D_h),
            "lower_contact_cells": int(np.sum(lam_h.x.array < 0.0)),
            "upper_contact_cells": int(np.sum(lam_h.x.array > 0.0)),
        })

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)
        eta_corrected_history.append(eta_corrected)

        prev, prev_dofs = cur, dofs

    csv_path = Path(__file__).parent / "output" / "P06_convergence.csv"
    write_csv(csv_path, records)
    print(f"table written to {csv_path}")

    print(f"rates are w.r.t. h ~ dofs^(-1/{DIM}); a fitted slope s vs dofs is a rate of -{DIM}*s in h.")
    dofs_arr = np.array(dofs_history)
    for name, history in [("eta", eta_gap_history), ("eta_corrected", eta_corrected_history)]:
        eta_arr = np.array(history)
        positive = eta_arr > 0.0
        if positive.sum() < len(eta_arr):
            print(f"note: excluding {(~positive).sum()} non-positive {name}(uh,zh) value(s) "
                  "from the log-log fit (coarse-mesh estimator noise near the obstacles' creases)")
        if positive.sum() >= 2:
            slope, _ = np.polyfit(np.log(dofs_arr[positive]), np.log(eta_arr[positive]), 1)
            print(f"log-log fitted slope of {name}(uh,zh) vs dofs: {slope:.4f} "
                  f"(rate {-DIM * slope:.2f} in h)")
        else:
            print(f"not enough positive {name}(uh,zh) values to fit a slope")


if __name__ == "__main__":
    run_convergence_study()
