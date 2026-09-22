"""
Adaptive counterpart of P02_convergence.py.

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
P02_convergence.py (~2 for L2, ~1 for H1 under optimal adaptivity).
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
    return ufl.sin(ufl.pi * x[0]) * ufl.cos(ufl.pi * x[1])


def indicator_ball_ufl(x, a, r):
    """Indicator function of the closed ball of radius r centered at a."""
    dist2 = sum((x[i] - a[i]) ** 2 for i in range(len(a)))
    return ufl.conditional(dist2 <= r ** 2, 1.0, 0.0)


def dist_to_ball_sq_ufl(x, a, r):
    """[max{0, |x-a| - r}]^2, squared distance to the closed ball centered at a of radius r."""
    dist = ufl.sqrt(sum((x[i] - a[i]) ** 2 for i in range(len(a))))
    return ufl.max_value(0.0, dist - r) ** 2


def make_case(domain,
              a1=(-0.5, -0.5),
              r1=0.3,
              g1=5,
              a2=(0.5, 0.5),
              r2=0.3,
              g2=5):
    """Build (f, uD, chi, xi, u_exact)."""
    x = ufl.SpatialCoordinate(domain)
    u_exact = exact_solution_ufl(x)
    lam = -g1 * indicator_ball_ufl(x, a1, r1) + g2 * indicator_ball_ufl(x, a2, r2)
    f = -ufl.div(ufl.grad(u_exact)) + lam
    uD = u_exact  # valid everywhere, so it is also correct on the boundary
    psi1 = dist_to_ball_sq_ufl(x, a1, r1)
    psi2 = dist_to_ball_sq_ufl(x, a2, r2)

    chi = u_exact - psi1
    xi = u_exact + psi2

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


def run_adaptive_convergence_study(N0=8, num_refinements=15, theta=0.5, verbose=False):
    header = f"{'it':>5} {'cells':>8} {'dofs':>8} " \
             f"{'u L2 err':>12} {'rate':>7} {'u H1 err':>12} {'rate':>7}" \
             f" {'rho_h(u,z)':>12} {'rate':>7}"
    header += f" {'eta(uh,zh)':>12} {'rate':>7}"
    header += f" {'rho(uh,zh)':>12}"
    header += f" {'eta/rho':>12}"
    header += f" {'I(uh)':>12} {'D(zh)':>12} {'|I(uh)-D(zh)|':>13}"
    print(header)

    domain = mesh.create_rectangle(
        MPI.COMM_SELF, [np.array([-1.0, -1.0]), np.array([1.0, 1.0])], [N0, N0]
    )

    dofs_history = []
    eta_gap_history = []

    prev_dofs = prev_l2 = prev_h1 = prev_rho_h = prev_eta_gap = None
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
            eta_local, eta_gap_sum = problem.gap_estimator_local(u_h, zh)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, u_exact))

        l2, h1 = error_norms(domain, u_h, u_exact)
        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global
        num_cells = domain.topology.index_map(domain.topology.dim).size_global

        l2_rate = -2 * math.log(prev_l2 / l2) / math.log(prev_dofs / dofs) if prev_l2 else None
        h1_rate = -2 * math.log(prev_h1 / h1) / math.log(prev_dofs / dofs) if prev_h1 else None
        rho_tot_rate = -2 * math.log(prev_rho_h / rho_h) / math.log(prev_dofs / dofs) if prev_rho_h else None
        eta_gap_rate = -2 * math.log(prev_eta_gap / eta_gap_sum) / math.log(prev_dofs / dofs) if prev_eta_gap else None

        row = f"{it:5d} {num_cells:8d} {dofs:8d} " \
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

        prev_dofs, prev_l2, prev_h1, prev_rho_h, prev_eta_gap = dofs, l2, h1, rho_h, eta_gap_sum

        if it < num_refinements:
            domain = mark_and_refine(domain, eta_local, theta)
        else:
            output_dir = Path(__file__).parent / "output"
            output_dir.mkdir(exist_ok=True)

            u_avg = node_average(u_h)
            u_avg = clip_to_obstacles(u_avg, chi, xi)
            output_vtu(
                u_avg, output_dir / "P02b_convergence.vtu", name="uh",
                extra_fields={"chi": chi, "xi": xi},
            )

    print("expected asymptotic rates (vs. h_eff = dofs^-1/2): "
          "L2 ~ 2.00, H1 (broken seminorm) ~ 1.00, "
          "rho_h^2 ~ 2.00.")

    eta_gap_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_gap_history), 1)
    print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f}")


if __name__ == "__main__":
    run_adaptive_convergence_study()
