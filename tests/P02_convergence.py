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
              a1=(-0.5,-0.5), 
              r1=0.3, 
              g1=5, 
              a2=(0.5,0.5), 
              r2=0.3, 
              g2=5):
    """Build (f, uD, chi, xi, u_exact)."""
    x = ufl.SpatialCoordinate(domain)
    u_exact = exact_solution_ufl(x)
    lam = -g1 * indicator_ball_ufl(x, a1, r1) + g2*indicator_ball_ufl(x, a2, r2)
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
        domain = mesh.create_rectangle(
            MPI.COMM_SELF, [np.array([-1.0, -1.0]), np.array([1.0, 1.0])], [N, N]
        )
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
        h = 2.0 / N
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

        if N == Ns[-1]:
            output_dir = Path(__file__).parent / "output"
            output_dir.mkdir(exist_ok=True)

            u_avg = node_average(u_h)
            u_avg = clip_to_obstacles(u_avg, chi, xi)
            output_vtu(
                u_avg, output_dir / "P02_convergence.vtu", name="uh",
                extra_fields={"chi": chi, "xi": xi},
            )

    print("expected asymptotic rates: L2 ~ 2.00, H1 (broken seminorm) ~ 1.00, "
          "rho_h^2 ~ 2.00.")

    eta_gap_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_gap_history), 1)
    print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f}")


if __name__ == "__main__":
    run_convergence_study()
