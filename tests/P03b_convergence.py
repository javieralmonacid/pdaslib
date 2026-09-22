"""
Adaptive counterpart of P03_convergence.py.

Same data (unknown exact solution, a disk-bump source f pushing the
center up against the ceiling xi = 3/4 while the membrane relaxes
back down onto the tent obstacle chi further out -- see
P03_convergence.py's docstring) and the same solver
(DoubleObstaclePoisson), but instead of a sequence of uniformly
refined meshes, an AFEM loop:

    solve -> evaluate eta_gap_T (gap_estimator_local) -> Doerfler-mark
    (pdaslib.marking.mark_dorfler, theta=0.5) -> refine the marked cells'
    edges with dolfinx.mesh.refine (Plaza-Carey conforming closure) ->
    repeat.

As in P03_convergence.py, u is not known in closed form, so there are
no L2/H1 errors and no rho/rho_h -- only the gap estimator eta_gap(uh,
zh), which needs no exact solution, is tracked.
"""

import contextlib
import io
from pathlib import Path

from mpi4py import MPI
import numpy as np
from dolfinx import mesh

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu
from pdaslib.interpolation import clip_to_obstacles, node_average
from pdaslib.marking import mark_dorfler

from P03_convergence import make_case, safe_rate


def fmt_rate(rate):
    return "    --" if rate is None else f"{rate:6.2f}"


def mark_and_refine(domain, eta_local, theta):
    """Doerfler-mark cells by sqrt(eta_local) and refine their edges."""
    marker = np.sqrt(np.maximum(eta_local, 0.0))
    marked_cells = mark_dorfler(marker, theta, domain.comm)

    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(tdim, fdim)
    c2f = domain.topology.connectivity(tdim, fdim)
    marked_facets = np.unique(
        np.concatenate([c2f.links(cell) for cell in marked_cells])
    ).astype(np.int32)

    refined_domain, _, _ = mesh.refine(domain, edges=marked_facets)
    return refined_domain


def run_adaptive_convergence_study(N0=8, num_refinements=19, theta=0.5, verbose=False):
    header = f"{'it':>5} {'cells':>8} {'dofs':>8}"
    header += f" {'eta(uh,zh)':>12} {'rate':>7}"
    header += f" {'I(uh)':>12} {'D(zh)':>12} {'|I(uh)-D(zh)|':>13}"
    print(header)

    domain = mesh.create_rectangle(
        MPI.COMM_SELF, [np.array([-2, -2]), np.array([2, 2])], [N0, N0]
    )

    dofs_history = []
    eta_gap_history = []

    prev_dofs = prev_eta_gap = None
    for it in range(num_refinements + 1):
        f, uD, chi, xi = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        silence = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with silence:
            u_h, mup, mum = problem.primal_solution()
            zh = problem.dual_solution(u_h, mup, mum)
            eta_local, eta_gap_sum = problem.gap_estimator_local(u_h, zh)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, uD))

        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global
        num_cells = domain.topology.index_map(domain.topology.dim).size_global

        eta_gap_rate = safe_rate(prev_eta_gap, eta_gap_sum, prev_dofs, dofs)

        row = f"{it:5d} {num_cells:8d} {dofs:8d}"
        row += f" {eta_gap_sum:12.4e} {fmt_rate(eta_gap_rate):>7}"
        row += f" {I_h:12.4e} {D_h:12.4e} {abs(I_h - D_h):13.4e}"
        print(row)

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)

        prev_dofs, prev_eta_gap = dofs, eta_gap_sum

        if it < num_refinements:
            domain = mark_and_refine(domain, eta_local, theta)
        else:
            output_dir = Path(__file__).parent / "output"
            output_dir.mkdir(exist_ok=True)

            u_avg = node_average(u_h)
            u_avg = clip_to_obstacles(u_avg, chi, xi)
            output_vtu(
                u_avg, output_dir / "P03b_convergence.vtu", name="uh",
                extra_fields={"chi": chi, "xi": xi},
            )

    n_fit = 10
    dofs_arr = np.array(dofs_history[-n_fit:])
    eta_arr = np.array(eta_gap_history[-n_fit:])
    print(f"note: log-log fitted slope of eta(uh,zh) uses only the last "
          f"{len(dofs_arr)} data point(s) (out of {len(dofs_history)} total)")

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
    run_adaptive_convergence_study()
