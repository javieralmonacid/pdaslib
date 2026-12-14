"""
Adaptive counterpart of P02_convergence.py, using the flux-corrected
gap estimator (flux_correction=True, see
DoubleObstaclePoisson.flux_correction_rh) both for reporting and for
Doerfler marking. Otherwise identical to P02b_convergence.py.

Same manufactured double-obstacle solution and the same solver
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
P02_convergence.py (~2 for the squared errors e(u), e(z) under optimal adaptivity).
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
    """Rate w.r.t. h_eff ~ dofs^(-1/2); None on the first mesh or if
    either value is not positive."""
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


def run_adaptive_convergence_study(N0=8, num_refinements=19, theta=0.5, verbose=False):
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

    domain = mesh.create_rectangle(
        MPI.COMM_SELF, [np.array([-1.0, -1.0]), np.array([1.0, 1.0])], [N0, N0]
    )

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
        vtu_dir = Path(__file__).parent / "output" / "P02c_vtu"
        vtu_dir.mkdir(parents=True, exist_ok=True)
        output_vtu_discontinuous(
            vtu_dir / f"P02c_{it + 1:02d}.vtu", domain,
            point_fields={"u": u_h, "u_avg": node_average(u_h, uD), "chi": chi, "xi": xi, "z": zh},
            cell_fields={"lambda": lam_h},
        )

        if it < num_refinements:
            domain = mark_and_refine(domain, eta_local, theta)

    # I(u) of the exact solution, evaluated on the finest mesh
    I_exact = exact_primal_energy(domain, f, u_exact)
    for record in records:
        record["I_u"] = I_exact

    print(header)
    for row, row_tail in rows:
        print(row + f" {I_exact:11.4e}" + row_tail)

    csv_path = Path(__file__).parent / "output" / "P02c_convergence.csv"
    write_csv(csv_path, records)
    print(f"table written to {csv_path}")

    print("expected asymptotic rates (vs. h_eff = dofs^-1/2): "
          "e(u) ~ 2.00, e(z) ~ 2.00, rho_h^2 ~ 2.00.")

    eta_gap_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_gap_history), 1)
    print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f}")


if __name__ == "__main__":
    run_adaptive_convergence_study()
