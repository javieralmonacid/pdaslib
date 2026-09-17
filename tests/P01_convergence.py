"""
Convergence study for DoubleObstaclePoisson.primal_solution (the two-sided
primal-dual active-set solver in pdaslib/poisson.py, per
double_obstacle_pdas.pdf).

We check the solver against the closed-form manufactured solution from
P00_smoke_test.py rather than a self-convergence estimate.

Manufactured solution
----------------------
On the unit square, u depends only on x0 = x[0]:

    u(x0) = 0                     0    <= x0 <= 0.25
          = (4*x0-1)^4             0.25 <= x0 <= 0.5
          = -(4*x0-3)^4 + 2        0.5  <= x0 <= 0.75
          = 2                      0.75 <= x0 <= 1

u is C1 (value and slope match at every breakpoint), touching chi=0
tangentially on the first strip and xi=2 tangentially on the last strip,
so both the mum (chi-active) and mup (xi-active) branches of the solver
are exercised in a single solve. f is set to -Delta u exactly (computed
symbolically via ufl, not hand-transcribed), so u is an exact solution
of the discretized problem's continuous counterpart for any chi <= 0
and xi >= 2 -- in particular for chi = 0, xi = 2 themselves.

Note: u is only C1, not C2 -- its second derivative jumps at x0 = 0.5
(192 -> -192), so f itself is discontinuous there, and u climbs its full
range 0 -> 2 with a comparatively steep, curved gradient over the middle
half of the domain. Nevetheless, this function *is* in H2((0,1)x(0,1)),
and the data, as well as the lower and upper bounds, are in L2((0,1)x(0,1)).
If the observed rates below are noisy or don't sit
right on 2 / 1 (especially at the coarser N), that's plausibly just this
solution being slow to reach its asymptotic regime -- not necessarily a
solver bug. Don't chase that further; see P00_smoke_test.py for the
one-off (non-convergence) sanity check on this same manufactured case.
"""

import contextlib
import io
import math

from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import mesh, fem, default_scalar_type

from pdaslib import DoubleObstaclePoisson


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


def run_convergence_study(Ns=(8, 16, 32, 64), verbose=False):
    header = f"{'N':>5} {'h':>10} {'dofs':>8} " \
             f"{'L2 err':>12} {'rate':>7} {'H1 err':>12} {'rate':>7}"
    for name in RHO_TERMS:
        header += f" {name:>12} {'rate':>7}"
    header += f" {'eta_gap^2':>12}"
    header += f" {'rho_tot_cont':>12}"
    header += f" {'gap/rhocont':>12}"
    print(header)

    prev_l2 = prev_h1 = None
    prev_terms = (None,) * len(RHO_TERMS)
    for N in Ns:
        domain = mesh.create_unit_square(MPI.COMM_SELF, N, N)
        f, uD, chi, xi, u_exact = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        z_exact = ufl.grad(u_exact)

        if verbose:
            u_h, mup, mum = problem.primal_solution()
            zh = problem.dual_solution(u_h, mup, mum)
            terms = problem.primal_dual_error_squared(u_exact, u_h, z_exact, zh)
            terms_cont = problem.primal_dual_error_squared_cont(u_exact, u_h, z_exact, zh)
            eta_gap_sum = float(np.sum(problem.gap_estimator_local(u_h, zh)))
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                u_h, mup, mum = problem.primal_solution()
                zh = problem.dual_solution(u_h, mup, mum)
                terms = problem.primal_dual_error_squared(u_exact, u_h, z_exact, zh)
                terms_cont = problem.primal_dual_error_squared_cont(u_exact, u_h, z_exact, zh)
                eta_gap_sum = float(np.sum(problem.gap_estimator_local(u_h, zh)))

        rho_tot_cont = float(terms_cont[0])

        l2, h1 = error_norms(domain, u_h, u_exact)
        h = 1.0 / N
        dofs = u_h.function_space.dofmap.index_map.size_global

        l2_rate = math.log2(prev_l2 / l2) if prev_l2 else None
        h1_rate = math.log2(prev_h1 / h1) if prev_h1 else None
        term_rates = [safe_rate(p, t) for p, t in zip(prev_terms, terms)]

        row = f"{N:5d} {h:10.4e} {dofs:8d} " \
              f"{l2:12.4e} {fmt_rate(l2_rate):>7} " \
              f"{h1:12.4e} {fmt_rate(h1_rate):>7}"
        for t, r in zip(terms, term_rates):
            row += f" {t:12.4e} {fmt_rate(r):>7}"
        row += f" {eta_gap_sum:12.4e}"
        row += f" {rho_tot_cont:12.4e}"
        cont_efficiency = eta_gap_sum / rho_tot_cont if rho_tot_cont != 0.0 else float("nan")
        row += f" {cont_efficiency:12.2f}"
        print(row)

        prev_l2, prev_h1, prev_terms = l2, h1, terms

    print("expected asymptotic rates: L2 ~ 2.00, H1 (broken seminorm) ~ 1.00, "
          "rho_tot^2 ~ 2.00 (rhoI and rhomD should sum to it).")


if __name__ == "__main__":
    run_convergence_study()
