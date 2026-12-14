"""
P06b with a warm-started semismooth Newton solve on every mesh.

Same data (3D bilateral problem with unknown exact solution on the
unit cube, see P06_convergence.py's docstring), estimator and AFEM loop
as P06b_convergence.py:

    solve -> evaluate eta_gap_T (gap_estimator_terms_local) -> Doerfler-mark
    (theta=0.5) -> refine all edges of the marked cells -> repeat,

except that DoubleObstaclePoisson.primal_solution no longer starts every
mesh from u = 0, lam = 0. Instead:

  1. the final active/inactive partition of the previous mesh
     (problem.active_set: -1 lower-active, +1 upper-active, 0 inactive,
     one entry per cell) is prolongated to the refined mesh, each child
     cell inheriting its parent's label (pdaslib.marking.prolong_cellwise,
     using the parent-cell map returned by dolfinx.mesh.refine), and used
     as the first Newton step's partition (initial_active=...);
  2. the iteration stops as soon as the partition repeats
     (stop_on_active_set=True), which saves the last, redundant linear
     solve that the increment-based criterion alone needs.

The contact sets change little between consecutive adaptive meshes, so
the warm-started iteration should need only a few solves per mesh; the
first mesh has no predecessor and is solved from a cold start (but still
with stop_on_active_set).

Compared to P06b, the table also reports the time spent in
primal_solution alone ("t_solve") next to the whole step's ("time"),
and how many cells changed label between the prolongated initial
partition and the final one ("changed"). The CSV is rewritten after
every step, so an interrupted run keeps the rows computed so far.

Passing warm_start=False solves every mesh from a cold start with the
default stopping criterion, reproducing P06b's Newton iteration counts,
for comparison (written to P06c_convergence_cold.csv).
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
from pdaslib.marking import mark_dorfler, prolong_cellwise

from P06_convergence import DIM, fmt_rate, make_case, safe_rate, write_csv


def mark_and_refine(domain, eta_local, theta):
    """Doerfler-mark cells by sqrt(eta_local) and refine all their edges.
    Same as P06b's, but also returns the parent-cell map of the refinement."""
    marker = np.sqrt(np.maximum(eta_local, 0.0))
    marked_cells = mark_dorfler(marker, theta, domain.comm)

    # edges (dim 1) of the marked cells -- not facets, which in 3D are faces
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim, 1)
    c2e = domain.topology.connectivity(tdim, 1)
    marked_edges = np.unique(
        np.concatenate([c2e.links(cell) for cell in marked_cells])
    ).astype(np.int32)

    refined_domain, parent_cell, _ = mesh.refine(
        domain, edges=marked_edges, option=mesh.RefinementOption.parent_cell
    )
    return refined_domain, parent_cell, len(marked_cells)


def run_adaptive_convergence_study(N0=4, num_refinements=5, theta=0.5, warm_start=True,
                                   write_vtu=True, verbose=False):
    columns = [
        ("eta", False), ("rate", True),
        ("eta1", False), ("rate", True),
        ("eta2", False), ("rate", True),
        ("I(uh)", False),
        ("D(zh)", False),
        ("|I-D|", False),
    ]
    header = f"{'n':>5} {'dofs':>8} {'newton':>6} {'changed':>8}" + "".join(
        f" {label:>5}" if is_rate else f" {label:>11}" for label, is_rate in columns
    ) + f" {'marked':>8} {'t_solve':>8} {'time':>8}"
    print(f"warm start: {'on' if warm_start else 'off (cold start, as in P06b)'}")
    print(header)

    suffix = "" if warm_start else "_cold"
    csv_path = Path(__file__).parent / "output" / f"P06c_convergence{suffix}.csv"

    domain = mesh.create_unit_cube(MPI.COMM_SELF, N0, N0, N0)
    initial_active = None

    dofs_history = []
    eta_gap_history = []
    records = []

    prev = dict.fromkeys(["eta", "eta1", "eta2"])
    prev_dofs = None
    for it in range(num_refinements + 1):
        t_start = time.perf_counter()
        f, uD, chi, xi = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        silence = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with silence:
            t_solve_start = time.perf_counter()
            u_h, mup, mum = problem.primal_solution(
                initial_active=initial_active, stop_on_active_set=warm_start
            )
            t_solve = time.perf_counter() - t_solve_start
            zh = problem.dual_solution(u_h, mup, mum)
            eta1_local, eta2_local = problem.gap_estimator_terms_local(u_h, zh)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, uD))

        # cells whose label differs between the prolongated guess and the solution
        changed = None if initial_active is None else int(np.sum(initial_active != problem.active_set))

        eta_local = eta1_local + eta2_local
        eta1, eta2 = np.sum(eta1_local), np.sum(eta2_local)
        eta_gap_sum = eta1 + eta2
        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global
        num_cells = domain.topology.index_map(domain.topology.dim).size_global

        cur = {"eta": eta_gap_sum, "eta1": eta1, "eta2": eta2}
        rate = {k: safe_rate(prev[k], v, prev_dofs, dofs) for k, v in cur.items()}

        lam_h = fem.Function(problem.L0)
        lam_h.x.array[:] = mup.x.array - mum.x.array
        if write_vtu:
            vtu_dir = Path(__file__).parent / "output" / f"P06c{suffix}_vtu"
            vtu_dir.mkdir(parents=True, exist_ok=True)
            output_vtu_discontinuous(
                vtu_dir / f"P06c{suffix}_{it + 1:02d}.vtu", domain,
                point_fields={"u": u_h, "u_avg": node_average(u_h, uD), "chi": chi, "xi": xi, "z": zh},
                cell_fields={"lambda": lam_h},
            )

        num_marked = None
        if it < num_refinements:
            final_active = problem.active_set
            domain, parent_cell, num_marked = mark_and_refine(domain, eta_local, theta)
            initial_active = prolong_cellwise(final_active, domain, parent_cell) if warm_start else None
        elapsed = time.perf_counter() - t_start

        row = f"{it + 1:5d} {dofs:8d} {problem.newton_iterations:6d} {'--' if changed is None else changed:>8}"
        for k in ["eta", "eta1", "eta2"]:
            row += f" {cur[k]:11.4e} {fmt_rate(rate[k])}"
        row += f" {I_h:11.4e} {D_h:11.4e} {abs(I_h - D_h):11.4e}"
        row += f" {'--' if num_marked is None else num_marked:>8} {t_solve:7.1f}s {elapsed:7.1f}s"
        print(row, flush=True)
        records.append({
            "n": it + 1, "dofs": dofs, "cells": num_cells,
            "newton_its": problem.newton_iterations, "newton_converged": problem.newton_converged,
            "active_set_changed_cells": changed,
            "eta": eta_gap_sum, "eta_rate": rate["eta"],
            "eta1": eta1, "eta1_rate": rate["eta1"],
            "eta2": eta2, "eta2_rate": rate["eta2"],
            "I_uh": I_h,
            "D_zh": D_h,
            "I_minus_D": abs(I_h - D_h),
            "lower_contact_cells": int(np.sum(lam_h.x.array < 0.0)),
            "upper_contact_cells": int(np.sum(lam_h.x.array > 0.0)),
            "marked_cells": num_marked,
            "t_solve": t_solve,
            "t_step": elapsed,
        })
        # rewritten every step so an interrupted run keeps what it computed
        write_csv(csv_path, records)

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)

        prev, prev_dofs = cur, dofs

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
