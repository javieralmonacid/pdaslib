"""
Adaptive counterpart of P06_convergence.py.

Same data (3D bilateral problem with unknown exact solution on the
unit cube: f = +10 for y > 1/2 and -10 for y < 1/2, uD = 0, obstacles
chi = -z psi(x,y), xi = +z psi(x,y) -- see P06_convergence.py's
docstring) and the same solver (DoubleObstaclePoisson), but instead of
a sequence of uniformly refined meshes, an AFEM loop:

    solve -> evaluate eta_gap_T (gap_estimator_terms_local) -> Doerfler-mark
    (pdaslib.marking.mark_dorfler, theta=0.5) -> refine all edges of the
    marked cells with dolfinx.mesh.refine (Plaza conforming closure) ->
    repeat.

This is the marking and refinement strategy of the 2D b scripts (e.g.
P04b_convergence.py), with one change for 3D: the edges of the marked
cells are collected through the cell-to-edge connectivity (tdim -> 1).
The 2D scripts use cell-to-facet (tdim -> tdim-1), which is the same
thing in 2D but would pass face indices as edges in 3D.

As in P06_convergence.py, u is not known in closed form, so there are
no L2/H1 errors and no rho/rho_h -- only the gap estimator eta_gap(uh,
zh), which needs no exact solution, is tracked. Rates are taken w.r.t.
h_eff ~ dofs^(-1/3), the mesh size of a uniform 3D mesh with the same
number of dofs, so they are comparable to P06_convergence.py's.
"""

import contextlib  # noqa: I001
import io
import time
from pathlib import Path

from mpi4py import MPI
import numpy as np
from dolfinx import fem, mesh

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu_discontinuous
from pdaslib.interpolation import node_average
from pdaslib.marking import mark_dorfler

from P06_convergence import DIM, fmt_rate, make_case, safe_rate, write_csv


def mark_and_refine(domain, eta_local, theta):
    """Doerfler-mark cells by sqrt(eta_local) and refine all their edges."""
    marker = np.sqrt(np.maximum(eta_local, 0.0))
    marked_cells = mark_dorfler(marker, theta, domain.comm)

    # edges (dim 1) of the marked cells -- not facets, which in 3D are faces
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim, 1)
    c2e = domain.topology.connectivity(tdim, 1)
    marked_edges = np.unique(
        np.concatenate([c2e.links(cell) for cell in marked_cells])
    ).astype(np.int32)

    refined_domain, _, _ = mesh.refine(domain, edges=marked_edges)
    return refined_domain, len(marked_cells)


def run_adaptive_convergence_study(N0=4, num_refinements=10, theta=0.5, write_vtu=True, verbose=False):
    # (label, is_rate) for each column after n (iteration number, from 1) and dofs -- only quantities
    # that need no exact solution (no u/z errors, rho_h, rho or I(u))
    columns = [
        ("eta", False), ("rate", True),
        ("eta1", False), ("rate", True),
        ("eta2", False), ("rate", True),
        ("I(uh)", False),
        ("D(zh)", False),
        ("|I-D|", False),
    ]
    header = f"{'n':>5} {'dofs':>8} {'newton':>6}" + "".join(
        f" {label:>5}" if is_rate else f" {label:>11}" for label, is_rate in columns
    ) + f" {'marked':>8} {'time':>8}"
    print(header)

    domain = mesh.create_unit_cube(MPI.COMM_SELF, N0, N0, N0)

    dofs_history = []
    eta_gap_history = []
    records = []

    # previous values of the quantities whose rate is reported
    prev = dict.fromkeys(["eta", "eta1", "eta2"])
    prev_dofs = None
    for it in range(num_refinements + 1):
        t_start = time.perf_counter()
        f, uD, chi, xi = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        silence = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with silence:
            u_h, mup, mum = problem.primal_solution()
            zh = problem.dual_solution(u_h, mup, mum)
            eta1_local, eta2_local = problem.gap_estimator_terms_local(u_h, zh)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, uD))

        eta_local = eta1_local + eta2_local
        eta1, eta2 = np.sum(eta1_local), np.sum(eta2_local)
        eta_gap_sum = eta1 + eta2
        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global
        num_cells = domain.topology.index_map(domain.topology.dim).size_global

        cur = {"eta": eta_gap_sum, "eta1": eta1, "eta2": eta2}
        rate = {k: safe_rate(prev[k], v, prev_dofs, dofs) for k, v in cur.items()}

        # Per-step VTU: u is the raw CR solution (its jumps are visible),
        # u_avg its node-averaged (continuous P1) version
        lam_h = fem.Function(problem.L0)
        lam_h.x.array[:] = mup.x.array - mum.x.array
        if write_vtu:
            vtu_dir = Path(__file__).parent / "output" / "P06b_vtu"
            vtu_dir.mkdir(parents=True, exist_ok=True)
            output_vtu_discontinuous(
                vtu_dir / f"P06b_{it + 1:02d}.vtu", domain,
                point_fields={"u": u_h, "u_avg": node_average(u_h, uD), "chi": chi, "xi": xi, "z": zh},
                cell_fields={"lambda": lam_h},
            )

        num_marked = None
        if it < num_refinements:
            domain, num_marked = mark_and_refine(domain, eta_local, theta)
        elapsed = time.perf_counter() - t_start

        row = f"{it + 1:5d} {dofs:8d} {problem.newton_iterations:6d}"
        for k in ["eta", "eta1", "eta2"]:
            row += f" {cur[k]:11.4e} {fmt_rate(rate[k])}"
        row += f" {I_h:11.4e} {D_h:11.4e} {abs(I_h - D_h):11.4e}"
        row += f" {'--' if num_marked is None else num_marked:>8} {elapsed:7.1f}s"
        print(row, flush=True)
        records.append({
            "n": it + 1, "dofs": dofs, "cells": num_cells, "newton_its": problem.newton_iterations,
            "eta": eta_gap_sum, "eta_rate": rate["eta"],
            "eta1": eta1, "eta1_rate": rate["eta1"],
            "eta2": eta2, "eta2_rate": rate["eta2"],
            "I_uh": I_h,
            "D_zh": D_h,
            "I_minus_D": abs(I_h - D_h),
            "lower_contact_cells": int(np.sum(lam_h.x.array < 0.0)),
            "upper_contact_cells": int(np.sum(lam_h.x.array > 0.0)),
            "marked_cells": num_marked,
        })

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)

        prev, prev_dofs = cur, dofs

    csv_path = Path(__file__).parent / "output" / "P06b_convergence.csv"
    write_csv(csv_path, records)
    print(f"table written to {csv_path}")

    print(f"rates are w.r.t. h_eff ~ dofs^(-1/{DIM}); a fitted slope s vs dofs is a rate of -{DIM}*s in h.")
    n_fit = 5
    dofs_arr = np.array(dofs_history[-n_fit:])
    eta_arr = np.array(eta_gap_history[-n_fit:])
    print(f"note: log-log fitted slope of eta(uh,zh) uses only the last "
          f"{len(dofs_arr)} data point(s) (out of {len(dofs_history)} total)")

    positive = eta_arr > 0.0
    if positive.sum() < len(eta_arr):
        print(f"note: excluding {(~positive).sum()} non-positive eta(uh,zh) value(s) "
              "from the log-log fit (coarse-mesh estimator noise near the obstacles' creases)")
    if positive.sum() >= 2:
        eta_gap_slope, _ = np.polyfit(np.log(dofs_arr[positive]), np.log(eta_arr[positive]), 1)
        print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f} "
              f"(rate {-DIM * eta_gap_slope:.2f} in h_eff)")
    else:
        print("not enough positive eta(uh,zh) values to fit a slope")


if __name__ == "__main__":
    run_adaptive_convergence_study()
