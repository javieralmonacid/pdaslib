"""
Adaptive counterpart of P01_convergence.py.

Same manufactured double-obstacle solution and the same solver
(DoubleObstaclePoisson), but instead of a sequence of uniformly refined
meshes, we start from one coarse mesh and drive an AFEM loop:

    solve -> evaluate eta_gap_T (gap_estimator_local) -> Doerfler-mark
    (pdaslib.marking.mark_dorfler, theta=0.5) -> refine the marked cells'
    edges with dolfinx.mesh.refine (Plaza-Carey conforming closure) ->
    repeat.

Since the mesh is no longer uniform, there is no single h to rate
against; errors are instead rated against dofs**-1/2, the effective
mesh size h_eff of a uniform mesh with the same number of dofs -- so
the printed rates are directly comparable to the ones in
P01_convergence.py (~2 for L2, ~1 for H1 under optimal adaptivity).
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
from pdaslib.marking import mark_dorfler
from dolfinx.mesh import mark_maximum


def exact_solution_ufl(x):
    x0 = x[0]
    return ufl.conditional(
        x0 < 0.25, 0.0,
        ufl.conditional(
            x0 < 0.5, (4 * x0 - 1) ** 4,
            ufl.conditional(
                x0 < 0.75, -(4 * x0 - 3) ** 4 + 2,
                2.0,
            ),
        ),
    )


def make_case(domain):
    """Build (f, uD, chi, xi, u_exact) for the P00 manufactured solution."""
    x = ufl.SpatialCoordinate(domain)
    u_exact = exact_solution_ufl(x)

    f = -ufl.div(ufl.grad(u_exact))
    uD = u_exact  # valid everywhere, so it is also correct on the boundary
    chi = fem.Constant(domain, default_scalar_type(0.0))
    xi = fem.Constant(domain, default_scalar_type(2.0))

    return f, uD, chi, xi, u_exact


def error_norms(domain, u_h, u_exact):
    """L2 norm and broken-H1 seminorm of u_h - u_exact."""
    dx = ufl.dx(metadata={"quadrature_degree": 8})
    diff = u_h - u_exact
    l2_local = fem.assemble_scalar(fem.form(ufl.inner(diff, diff) * dx))
    h1_local = fem.assemble_scalar(
        fem.form(ufl.inner(ufl.grad(diff), ufl.grad(diff)) * dx)
    )
    comm = domain.comm
    l2 = math.sqrt(comm.allreduce(l2_local, op=MPI.SUM))
    h1 = math.sqrt(comm.allreduce(h1_local, op=MPI.SUM))
    return l2, h1


def fmt_rate(rate):
    return "    --" if rate is None else f"{rate:6.2f}"


def safe_rate(prev, cur):
    """log2(prev/cur), or None if a rate can't meaningfully be formed.

    The rhoI and rhomD constituent terms aren't sign-definite (only their
    sum, rho_total^2, is guaranteed >= 0), so guard against non-positive
    values rather than feeding them to log2.
    """
    if prev is None or prev <= 0.0 or cur <= 0.0:
        return None
    return math.log2(prev / cur)


RHO_TERMS = ("rho_tot^2", "rhoI", "rhomD")


def mark_and_refine(domain, eta_local, theta):
    """Doerfler-mark cells by sqrt(eta_local) and refine their edges."""
    marker = np.sqrt(np.maximum(eta_local, 0.0))
    marked_cells = mark_dorfler(marker, theta, domain.comm)
    #marked_cells = mark_maximum(marker, theta, domain.comm)

    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(tdim, fdim)
    c2f = domain.topology.connectivity(tdim, fdim)
    marked_facets = np.unique(
        np.concatenate([c2f.links(cell) for cell in marked_cells])
    ).astype(np.int32)

    refined_domain, _, _ = mesh.refine(domain, edges=marked_facets)
    return refined_domain


def run_adaptive_convergence_study(N0=8, num_refinements=8, theta=0.5, verbose=False):
    header = f"{'it':>5} {'cells':>8} {'dofs':>8} " \
             f"{'L2 err':>12} {'rate':>7} {'H1 err':>12} {'rate':>7}"
    for name in RHO_TERMS:
        header += f" {name:>12} {'rate':>7}"
    header += f" {'eta_gap^2':>12}"
    header += f" {'rho_tot_cont':>12}"
    header += f" {'gap/rhocont':>12}"
    print(header)

    domain = mesh.create_unit_square(MPI.COMM_SELF, N0, N0)

    prev_l2 = prev_h1 = prev_h_eff = None
    prev_terms = (None,) * len(RHO_TERMS)
    for it in range(num_refinements + 1):
        f, uD, chi, xi, u_exact = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        z_exact = ufl.grad(u_exact)

        if verbose:
            u_h, mup, mum = problem.primal_solution()
            zh = problem.dual_solution(u_h, mup, mum)
            terms = problem.primal_dual_error_squared(u_exact, u_h, z_exact, zh)
            terms_cont = problem.primal_dual_error_squared_cont(u_exact, u_h, z_exact, zh)
            eta_local = problem.gap_estimator_local(u_h, zh)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                u_h, mup, mum = problem.primal_solution()
                zh = problem.dual_solution(u_h, mup, mum)
                terms = problem.primal_dual_error_squared(u_exact, u_h, z_exact, zh)
                terms_cont = problem.primal_dual_error_squared_cont(u_exact, u_h, z_exact, zh)
                eta_local = problem.gap_estimator_local(u_h, zh)

        rho_tot_cont = float(terms_cont[0])
        eta_gap_sum = float(np.sum(eta_local))
        l2, h1 = error_norms(domain, u_h, u_exact)
        dofs = u_h.function_space.dofmap.index_map.size_global
        num_cells = domain.topology.index_map(domain.topology.dim).size_global
        h_eff = 1.0 / math.sqrt(dofs)

        l2_rate = safe_rate(prev_l2, l2)
        h1_rate = safe_rate(prev_h1, h1)
        term_rates = [safe_rate(p, t) for p, t in zip(prev_terms, terms)]
        # Rates above are log2(err_prev/err_cur); rescale from "per
        # refinement step" to the h_eff = dofs**-1/2 convention used in
        # P01_convergence.py, so they read on the same ~2 / ~1 scale.
        h_rate = math.log2(prev_h_eff / h_eff) if it > 0 else None
        if h_rate:
            l2_rate = l2_rate / h_rate if l2_rate is not None else None
            h1_rate = h1_rate / h_rate if h1_rate is not None else None
            term_rates = [r / h_rate if r is not None else None for r in term_rates]

        row = f"{it:5d} {num_cells:8d} {dofs:8d} " \
              f"{l2:12.4e} {fmt_rate(l2_rate):>7} " \
              f"{h1:12.4e} {fmt_rate(h1_rate):>7}"
        for t, r in zip(terms, term_rates):
            row += f" {t:12.4e} {fmt_rate(r):>7}"
        row += f" {eta_gap_sum:12.4e}"
        row += f" {rho_tot_cont:12.4e}"
        cont_efficiency = eta_gap_sum / rho_tot_cont if rho_tot_cont != 0.0 else float("nan")
        row += f" {cont_efficiency:12.2f}"
        print(row)

        prev_l2, prev_h1, prev_terms, prev_h_eff = l2, h1, terms, h_eff

        if it < num_refinements:
            domain = mark_and_refine(domain, eta_local, theta)
        else:
            output_dir = Path(__file__).parent / "output"
            output_dir.mkdir(exist_ok=True)

            u_avg = node_average(u_h)
            u_avg = clip_to_obstacles(u_avg, chi, xi)
            output_vtu(u_avg, output_dir / "P01b_convergence.vtu", name="uh")

    print("expected asymptotic rates (vs. h_eff = dofs^-1/2): "
          "L2 ~ 2.00, H1 (broken seminorm) ~ 1.00, "
          "rho_tot^2 ~ 2.00 (rhoI and rhomD should sum to it).")


if __name__ == "__main__":
    run_adaptive_convergence_study()
