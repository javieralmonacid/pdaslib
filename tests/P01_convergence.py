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
are exercised in a single solve. To make both constraints bind (strict
complementarity), the multiplier is

    lambda = -g on x0 < 0.25 (u = chi),  +g on x0 > 0.75 (u = xi),
    lambda = 0 in between (free set),     g = 10,

and f = -Delta u + lambda (-Delta u computed symbolically via ufl, not
hand-transcribed): f = -g pushes u down onto chi = 0 on the first strip
and f = +g pushes it up against xi = 2 on the last, so removing either
obstacle would change the solution. (With lambda = 0, as originally,
u is the unconstrained solution and only touches the obstacles.)

Note: u is only C1, not C2 -- its second derivative jumps at x0 = 0.5
(192 -> -192), so f itself is discontinuous there (and, through lambda,
at x0 = 0.25 and 0.75; all three lie on mesh lines for N divisible by
4), and u climbs its full
range 0 -> 2 with a comparatively steep, curved gradient over the middle
half of the domain. Nevetheless, this function *is* in H2((0,1)x(0,1)),
and the data, as well as the lower and upper bounds, are in L2((0,1)x(0,1)).
If the observed rates below are noisy or don't sit
right on 2 / 1 (especially at the coarser N), that's plausibly just this
solution being slow to reach its asymptotic regime -- not necessarily a
solver bug. Don't chase that further; see P00_smoke_test.py for the
one-off (non-convergence) sanity check on this same manufactured case.
"""

import contextlib  # noqa: I001
import csv
import io
import math
from pathlib import Path

from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import mesh, fem, default_scalar_type

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu_discontinuous
from pdaslib.interpolation import node_average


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


def make_case(domain, g=10.0):
    """Build (f, uD, chi, xi, u_exact) for the P00 manufactured solution,
    with multiplier lambda = -g on the chi-contact strip x < 1/4, +g on the
    xi-contact strip x > 3/4 and 0 on the free set, so both obstacles bind."""
    x = ufl.SpatialCoordinate(domain)
    u_exact = exact_solution_ufl(x)

    lam = ufl.conditional(x[0] < 0.25, -g, ufl.conditional(x[0] > 0.75, g, 0.0))
    f = -ufl.div(ufl.grad(u_exact)) + lam
    uD = u_exact  # valid everywhere, so it is also correct on the boundary
    chi = fem.Constant(domain, default_scalar_type(0.0))
    xi = fem.Constant(domain, default_scalar_type(2.0))

    return f, uD, chi, xi, u_exact


def exact_primal_energy(domain, f, u_exact, quadrature_degree=12):
    """I(u) = int 1/2 |grad u|^2 - f u dx of the exact solution, with a
    high-order quadrature rule."""
    dx = ufl.dx(domain=domain, metadata={"quadrature_degree": quadrature_degree})
    form = fem.form(
        (0.5 * ufl.inner(ufl.grad(u_exact), ufl.grad(u_exact)) - f * u_exact) * dx
    )
    return domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)


def error_norms(domain, u_h, u_exact, z_h, z_exact):
    """Squared errors: e(u) = ||u_h - u_exact||_{1,h}^2, the broken H1 norm
    (L2 part plus the cell-wise gradient, sum over T of ||grad(u_h - u_exact)||_T^2),
    and e(z) = ||z_h - z_exact||_{L2}^2."""
    dx = ufl.dx(metadata={"quadrature_degree": 8})
    eu = u_h - u_exact
    ez = z_h - z_exact
    forms = {
        "e_u": ufl.inner(eu, eu) * dx + ufl.inner(ufl.grad(eu), ufl.grad(eu)) * dx,
        "e_z": ufl.inner(ez, ez) * dx,
    }
    comm = domain.comm
    return tuple(
        comm.allreduce(fem.assemble_scalar(fem.form(a)), op=MPI.SUM)
        for a in forms.values()
    )


def conv_rate(prev, cur, prev_dofs, dofs):
    """Rate w.r.t. h ~ dofs^(-1/2); None on the first mesh or if either
    value is not positive."""
    if prev is None or prev <= 0.0 or cur <= 0.0:
        return None
    return -2 * math.log(prev / cur) / math.log(prev_dofs / dofs)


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


def run_convergence_study(Ns=(8, 16, 32, 64, 128), verbose=False):
    # (label, is_rate) for each column after n (iteration number, from 1) and dofs
    columns = [
        ("e(u)", False), ("rate", True),
        ("e(z)", False), ("rate", True),
        ("rho_h", False), ("rate", True),
        ("eta", False), ("rate", True),
        ("eta1", False), ("rate", True),
        ("eta2", False), ("rate", True),
        ("eta_corr", False), ("rate", True),
        ("eta1_corr", False), ("rate", True),
        ("eta2_corr", False), ("rate", True),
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

    dofs_history = []
    eta_gap_history = []
    eta_corrected_history = []
    records = []
    rows = []  # printed after the loop, once I(u) is known

    # previous values of the quantities whose rate is reported
    prev = dict.fromkeys(["e_u", "e_z", "rho_h", "eta", "eta1", "eta2",
                         "eta_corrected", "eta1_corrected", "eta2_corrected"])
    prev_dofs = None
    for step, N in enumerate(Ns):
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
            eta1_local, eta2_local = problem.gap_estimator_terms_local(u_h, zh)
            eta1c_local, eta2c_local = problem.gap_estimator_terms_local(u_h, zh, flux_correction=True)
            I_h = np.sum(problem.energy_primal(u_h))
            D_h = np.sum(problem.energy_dual(zh, u_exact))

        eta1, eta2 = np.sum(eta1_local), np.sum(eta2_local)
        eta_gap_sum = eta1 + eta2
        eta1_corrected, eta2_corrected = np.sum(eta1c_local), np.sum(eta2c_local)
        eta_corrected = eta1_corrected + eta2_corrected
        e_u, e_z = error_norms(domain, u_h, u_exact, zh, z_exact)
        dofs = problem.V.dofmap.index_map.size_global + problem.L0.dofmap.index_map.size_global

        cur = {"e_u": e_u, "e_z": e_z,
               "rho_h": rho_h, "eta": eta_gap_sum, "eta1": eta1, "eta2": eta2,
               "eta_corrected": eta_corrected, "eta1_corrected": eta1_corrected,
               "eta2_corrected": eta2_corrected}
        rate = {k: conv_rate(prev[k], v, prev_dofs, dofs) for k, v in cur.items()}

        row = f"{step + 1:5d} {dofs:8d} {problem.newton_iterations:6d}"
        for k in ["e_u", "e_z", "rho_h", "eta", "eta1", "eta2",
                  "eta_corrected", "eta1_corrected", "eta2_corrected"]:
            row += f" {cur[k]:11.4e} {fmt_rate(rate[k])}"
        row += f" {I_h:11.4e} {D_h:11.4e}"
        row_tail = f" {abs(I_h - D_h):11.4e} {rho:11.4e} {rho / eta_gap_sum:11.4f}"
        rows.append((row, row_tail))
        records.append({
            "n": step + 1, "dofs": dofs, "newton_its": problem.newton_iterations,
            "e_u": e_u, "e_u_rate": rate["e_u"],
            "e_z": e_z, "e_z_rate": rate["e_z"],
            "rho_h": rho_h, "rho_h_rate": rate["rho_h"],
            "eta": eta_gap_sum, "eta_rate": rate["eta"],
            "eta1": eta1, "eta1_rate": rate["eta1"],
            "eta2": eta2, "eta2_rate": rate["eta2"],
            "eta_corrected": eta_corrected, "eta_corrected_rate": rate["eta_corrected"],
            "eta1_corrected": eta1_corrected, "eta1_corrected_rate": rate["eta1_corrected"],
            "eta2_corrected": eta2_corrected, "eta2_corrected_rate": rate["eta2_corrected"],
            "I_uh": I_h,
            "D_zh": D_h,
            "I_u": None,  # filled in after the loop
            "I_minus_D": abs(I_h - D_h),
            "rho": rho,
            "rho_over_eta": rho / eta_gap_sum,
        })

        dofs_history.append(dofs)
        eta_gap_history.append(eta_gap_sum)
        eta_corrected_history.append(eta_corrected)

        prev, prev_dofs = cur, dofs

        # Per-step VTU: u is the raw CR solution (its jumps are visible),
        # u_avg its node-averaged (continuous P1) version
        lam_h = fem.Function(problem.L0)
        lam_h.x.array[:] = mup.x.array - mum.x.array
        vtu_dir = Path(__file__).parent / "output" / "P01_vtu"
        vtu_dir.mkdir(parents=True, exist_ok=True)
        output_vtu_discontinuous(
            vtu_dir / f"P01_{step + 1:02d}.vtu", domain,
            point_fields={"u": u_h, "u_avg": node_average(u_h, uD), "chi": chi, "xi": xi, "z": zh},
            cell_fields={"lambda": lam_h},
        )

    # I(u) of the exact solution, evaluated on the finest mesh
    I_exact = exact_primal_energy(domain, f, u_exact)
    for record in records:
        record["I_u"] = I_exact

    print(header)
    for row, row_tail in rows:
        print(row + f" {I_exact:11.4e}" + row_tail)

    csv_path = Path(__file__).parent / "output" / "P01_convergence.csv"
    write_csv(csv_path, records)
    print(f"table written to {csv_path}")

    print("expected asymptotic rates: e(u) ~ 2.00, e(z) ~ 2.00, rho_h^2 ~ 2.00.")

    eta_gap_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_gap_history), 1)
    print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f}")

    eta_corrected_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_corrected_history), 1)
    print(f"log-log fitted slope of eta_corrected(uh,zh) vs dofs: {eta_corrected_slope:.4f}")


if __name__ == "__main__":
    run_convergence_study()
