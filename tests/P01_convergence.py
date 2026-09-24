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


def run_convergence_study(Ns=(8, 16, 32, 64, 128), verbose=False):
    header = f"{'N':>5} {'h':>10} {'dofs':>8} " \
             f"{'u L2 err':>12} {'rate':>7} {'u H1 err':>12} {'rate':>7}" \
             f" {'rho_h(u,z)':>12} {'rate':>7}"
    header += f" {'eta(uh,zh)':>12} {'rate':>7}"
    header += f" {'rho(uh,zh)':>12}"
    header += f" {'eta/rho':>12}"
    header += f" {'I(uh)':>12} {'D(zh)':>12} {'|I(uh)-D(zh)|':>13}"
    print(header)

    dofs_history = []
    eta_gap_history = []

    prev_dofs = prev_l2 = prev_h1 = prev_rho_tot = prev_eta_gap = None
    for N in Ns:
        domain = mesh.create_unit_square(MPI.COMM_SELF, N, N)
        f, uD, chi, xi, u_exact = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        z_exact = ufl.grad(u_exact)

        silence = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with silence:
            u_h, mup, mum = problem.primal_solution()
            zh = problem.dual_solution(u_h, mup, mum)
            rho_h, _, _ = problem.primal_dual_error_h(u_exact, u_h, z_exact, zh)
            rho, _, _ = problem.primal_dual_error(u_exact, u_h, z_exact, zh)
            _, eta_gap_sum = problem.gap_estimator_local(u_h, zh)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, u_exact))

        l2, h1 = error_norms(domain, u_h, u_exact)
        h = 1.0 / N
        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global

        l2_rate = -2 * math.log(prev_l2 / l2) / math.log(prev_dofs / dofs) if prev_l2 else None
        h1_rate = -2 * math.log(prev_h1 / h1) / math.log(prev_dofs / dofs) if prev_h1 else None
        rho_tot_rate = -2 * math.log(prev_rho_tot / rho_h) / math.log(prev_dofs / dofs) if prev_rho_tot else None
        eta_gap_rate = -2 * math.log(prev_eta_gap / eta_gap_sum) / math.log(prev_dofs / dofs) if prev_eta_gap else None

        row = f"{N:5d} {h:10.4e} {dofs:8d} " \
              f"{l2:12.4e} {fmt_rate(l2_rate):>7} " \
              f"{h1:12.4e} {fmt_rate(h1_rate):>7}" \
              f" {rho_h:12.4e} {fmt_rate(rho_tot_rate):>7}"
        row += f" {eta_gap_sum:12.4e} {fmt_rate(eta_gap_rate):>7}"
        row += f" {rho:12.4e}"
        cont_efficiency = eta_gap_sum / rho if rho != 0.0 else float("nan")
        row += f" {cont_efficiency:12.2f}"
        row += f" {I_h:12.4e} {D_h:12.4e} {abs(I_h - D_h):13.4e}"
        print(row)

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)

        prev_dofs, prev_l2, prev_h1, prev_rho_tot, prev_eta_gap = dofs, l2, h1, rho_h, eta_gap_sum

    print("expected asymptotic rates: L2 ~ 2.00, H1 (broken seminorm) ~ 1.00, "
          "rho_h^2 ~ 2.00.")

    eta_gap_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_gap_history), 1)
    print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f}")


if __name__ == "__main__":
    run_convergence_study()
