"""
Adaptive counterpart of P05_convergence.py, using the flux-corrected
gap estimator (flux_correction=True, see
DoubleObstaclePoisson.flux_correction_rh) both for reporting and for
Doerfler marking. Otherwise identical to P05b_convergence.py.

Same manufactured double-obstacle solution on the L-shape (corner
singularity r^(2/3) sin(2 theta/3), not in H2 -- see
P05_convergence.py's docstring) and the same solver
(DoubleObstaclePoisson), but instead of a sequence of uniformly refined
meshes, we start from one coarse mesh and drive an AFEM loop:

    solve -> evaluate eta_gap_T (gap_estimator_local, flux_correction=True) -> Doerfler-mark
    (pdaslib.marking.mark_dorfler, theta=0.5) -> refine the marked cells'
    edges with dolfinx.mesh.refine (Plaza-Carey conforming closure) ->
    repeat.

Since the mesh is no longer uniform, there is no single h to rate
against; errors are instead rated against dofs**-1/2, the effective
mesh size h_eff of a uniform mesh with the same number of dofs -- so
the printed rates are directly comparable to the ones in
P05_convergence.py (~4/3 there, limited by the corner; ~2 for the
squared errors e(u), e(z) under optimal adaptivity).
"""

import contextlib  # noqa: I001
import io
from pathlib import Path

from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import mesh, fem

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu_discontinuous
from pdaslib.interpolation import node_average
from pdaslib.marking import mark_dorfler

from P05_convergence import (
    conv_rate, create_lshape, error_norms, exact_primal_energy, fmt_rate, make_case, write_csv,
)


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


def run_adaptive_convergence_study(N0=8, num_refinements=33, theta=0.5, verbose=False):
    # (label, is_rate) for each column after n (iteration number, from 1) and dofs
    columns = [
        ("e(u)", False), ("rate", True),
        ("e(z)", False), ("rate", True),
        ("rho_h", False), ("rate", True),
        ("eta", False), ("rate", True),
        ("eta1", False), ("rate", True),
        ("eta2", False), ("rate", True),
        ("I(uh)", False),
        ("D(zh)", False),
        ("I(u)", False),
        ("|I-D|", False),
        ("rho", False),
        ("rho/eta", False),
    ]
    header = f"{'n':>5} {'dofs':>8} {'newton':>6}" + "".join(
        f" {label:>5}" if is_rate else f" {label:>11}" for label, is_rate in columns
    )

    domain = create_lshape(N0)

    dofs_history = []
    eta_gap_history = []
    records = []
    rows = []  # printed after the loop, once I(u) is known

    # previous values of the quantities whose rate is reported
    prev = dict.fromkeys(["e_u", "e_z", "rho_h", "eta", "eta1", "eta2"])
    prev_dofs = None
    for it in range(num_refinements + 1):
        f, uD, chi, xi, u_exact = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        z_exact = ufl.grad(u_exact)

        silence = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with silence:
            u_h, mup, mum = problem.primal_solution()
            zh = problem.dual_solution(u_h, mup, mum)
            rho_h, _, _ = problem.primal_dual_error_h(u_exact, u_h, z_exact, zh)
            rho, _, _ = problem.primal_dual_error(u_exact, u_h, z_exact, zh)
            eta1_local, eta2_local = problem.gap_estimator_terms_local(u_h, zh, flux_correction=True)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, u_exact))

        eta_local = eta1_local + eta2_local
        eta1, eta2 = np.sum(eta1_local), np.sum(eta2_local)
        eta_gap_sum = eta1 + eta2
        e_u, e_z = error_norms(domain, u_h, u_exact, zh, z_exact)
        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global

        cur = {"e_u": e_u, "e_z": e_z,
               "rho_h": rho_h, "eta": eta_gap_sum, "eta1": eta1, "eta2": eta2}
        rate = {k: conv_rate(prev[k], v, prev_dofs, dofs) for k, v in cur.items()}

        row = f"{it + 1:5d} {dofs:8d} {problem.newton_iterations:6d}"
        for k in ["e_u", "e_z", "rho_h", "eta", "eta1", "eta2"]:
            row += f" {cur[k]:11.4e} {fmt_rate(rate[k])}"
        row += f" {I_h:11.4e} {D_h:11.4e}"
        row_tail = f" {abs(I_h - D_h):11.4e} {rho:11.4e} {rho / eta_gap_sum:11.4f}"
        rows.append((row, row_tail))
        records.append({
            "n": it + 1, "dofs": dofs, "newton_its": problem.newton_iterations,
            "e_u": e_u, "e_u_rate": rate["e_u"],
            "e_z": e_z, "e_z_rate": rate["e_z"],
            "rho_h": rho_h, "rho_h_rate": rate["rho_h"],
            "eta": eta_gap_sum, "eta_rate": rate["eta"],
            "eta1": eta1, "eta1_rate": rate["eta1"],
            "eta2": eta2, "eta2_rate": rate["eta2"],
            "I_uh": I_h,
            "D_zh": D_h,
            "I_u": None,  # filled in after the loop
            "I_minus_D": abs(I_h - D_h),
            "rho": rho,
            "rho_over_eta": rho / eta_gap_sum,
        })

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)

        prev, prev_dofs = cur, dofs

        # Per-step VTU: u is the raw CR solution (its jumps are visible),
        # u_avg its node-averaged (continuous P1) version
        lam_h = fem.Function(problem.L0)
        lam_h.x.array[:] = mup.x.array - mum.x.array
        vtu_dir = Path(__file__).parent / "output" / "P05c_vtu"
        vtu_dir.mkdir(parents=True, exist_ok=True)
        output_vtu_discontinuous(
            vtu_dir / f"P05c_{it + 1:02d}.vtu", domain,
            point_fields={"u": u_h, "u_avg": node_average(u_h, uD), "chi": chi, "xi": xi, "z": zh},
            cell_fields={"lambda": lam_h},
        )

        if it < num_refinements:
            domain = mark_and_refine(domain, eta_local, theta)

    # I(u) of the exact solution (closed form up to 1D quadrature)
    I_exact = exact_primal_energy()
    for record in records:
        record["I_u"] = I_exact

    print(header)
    for row, row_tail in rows:
        print(row + f" {I_exact:11.4e}" + row_tail)

    csv_path = Path(__file__).parent / "output" / "P05c_convergence.csv"
    write_csv(csv_path, records)
    print(f"table written to {csv_path}")

    print("expected asymptotic rates (vs. h_eff = dofs^-1/2): "
          "e(u) ~ 2.00, e(z) ~ 2.00, rho_h^2 ~ 2.00.")

    eta_gap_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_gap_history), 1)
    print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f}")


if __name__ == "__main__":
    run_adaptive_convergence_study()
