"""
Uniform-refinement convergence study with a known, non-H2 exact solution.

Domain: the L-shape Omega = (-1,1)^2 \\ [0,1) x (-1,0], re-entrant corner
at the origin. Exact solution: the corner singularity

    u = r^(2/3) sin(2 theta / 3),   theta in (0, 3 pi/2),

which is harmonic in Omega and lies in H^(1+s)(Omega) for every s < 2/3,
but not in H^2 (its second derivatives grow like r^(-4/3)). The dual
solution z = grad u ~ r^(-1/3) is in H^s, still in L2.

Obstacles and multiplier follow P02_convergence.py: on two disjoint balls
B1, B2 away from the corner,

    lambda = -g1 on B1 (lower contact), +g2 on B2 (upper contact), 0 elsewhere,
    chi = u - dist(x, B1)^2,   xi = u + dist(x, B2)^2,

so chi <= u <= xi, u = chi exactly on B1 and u = xi exactly on B2, and
lambda has the right sign on each contact set. Since u is harmonic,
f = -Delta u + lambda = lambda (piecewise constant), and uD = u on the
boundary (u vanishes on the two edges meeting at the corner).

The corner singularity limits uniform refinement: the squared errors
e(u), e(z) and rho_h^2 should converge at rate ~4/3 (vs. h), instead of
the optimal 2 seen in P02; adaptive refinement (P05b, P05c) should
recover 2.

The PDAS solve uses c_factor = 100 (c = c_factor / p_min**2 in
DoubleObstaclePoisson.primal_solution) instead of the default 10: with
10 (or 1), at N = 128 on the L-shape the Newton increment settles into
a cycle at ~3e5 and never converges (P02's smooth data on this L-shaped
mesh does the same, while on the square it converges). 100, 1e3 and 1e4
all converge in 83 iterations to the same solution; 1/p_min-type
choices (1, 10, 100 / p_min) cycle already at N = 64.
"""

import contextlib  # noqa: I001
import csv
import io
import math
from pathlib import Path

from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import mesh, fem

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu_discontinuous
from pdaslib.interpolation import node_average


def create_lshape(N):
    """L-shape (-1,1)^2 minus the fourth quadrant [0,1) x (-1,0]: the
    cells of an N x N mesh of (-1,1)^2 (N even, so cell edges lie on
    x = 0 and y = 0) that are not in that quadrant."""
    square = mesh.create_rectangle(
        MPI.COMM_SELF, [np.array([-1.0, -1.0]), np.array([1.0, 1.0])], [N, N]
    )
    tdim = square.topology.dim
    cells = np.arange(square.topology.index_map(tdim).size_local, dtype=np.int32)
    mid = mesh.compute_midpoints(square, tdim, cells)
    keep = cells[~((mid[:, 0] > 0.0) & (mid[:, 1] < 0.0))]
    return mesh.create_submesh(square, tdim, keep)[0]


def exact_solution_ufl(x):
    """r^(2/3) sin(2 theta/3), theta in (-pi/4, 7pi/4] (see theta_ufl)."""
    r23 = (x[0] ** 2 + x[1] ** 2) ** (1.0 / 3.0)
    return r23 * ufl.sin(2.0 * theta_ufl(x) / 3.0)


def theta_ufl(x):
    """Polar angle with its branch cut on the ray theta = -pi/4, through the
    middle of the removed quadrant: atan2 of (x,y) rotated by -3pi/4, plus
    3pi/4. A cut on a boundary edge instead (e.g. atan2(-y,-x) + pi, cut on
    y = 0, x > 0) flips u's sign there whenever rounding makes y = -1e-17
    on that edge, as happens for mesh vertices with N = 96."""
    return 3.0 * ufl.pi / 4.0 + ufl.atan2(-x[0] - x[1], x[1] - x[0])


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
    # u is harmonic, so f = -Delta u + lam = lam; not computed symbolically,
    # since the r^(-4/3) second derivatives would only cancel up to roundoff
    f = lam
    uD = u_exact  # valid everywhere, so it is also correct on the boundary
    psi1 = dist_to_ball_sq_ufl(x, a1, r1)
    psi2 = dist_to_ball_sq_ufl(x, a2, r2)

    chi = u_exact - psi1
    xi = u_exact + psi2

    return f, uD, chi, xi, u_exact


def exact_primal_energy(a1=(-0.5, -0.5), r1=0.3, g1=5, a2=(0.5, 0.5), r2=0.3, g2=5, n_gauss=64):
    """I(u) = int 1/2 |grad u|^2 - f u dx of the exact solution, to
    machine precision. Quadrature on a mesh is unreliable here (corner
    singularity in grad u, f discontinuous across the ball boundaries),
    but u is harmonic, so

      int |grad u|^2 = int_{dOmega} u du/dn ds   (Green; u = 0 on the two
                       edges at the corner, so only the four outer edges,
                       where u is smooth, contribute -- Gauss-Legendre),
      int_B u = |B| u(a)                          (mean-value property),

    and f = lam = -g1 on B1, +g2 on B2. Ball defaults match make_case."""
    def theta(x, y):
        # same branch cut as theta_ufl
        return 3.0 * np.pi / 4.0 + np.arctan2(-x - y, y - x)

    def u(x, y):
        return (x ** 2 + y ** 2) ** (1.0 / 3.0) * np.sin(2.0 * theta(x, y) / 3.0)

    def grad_u(x, y):
        # (2/3) r^(-1/3) (-sin(theta/3), cos(theta/3))
        c = 2.0 / 3.0 * (x ** 2 + y ** 2) ** (-1.0 / 6.0)
        t = theta(x, y)
        return -c * np.sin(t / 3.0), c * np.cos(t / 3.0)

    t, w = np.polynomial.legendre.leggauss(n_gauss)
    # outer edges: (start, end, outward normal)
    edges = [
        ((1.0, 0.0), (1.0, 1.0), (1.0, 0.0)),
        ((1.0, 1.0), (-1.0, 1.0), (0.0, 1.0)),
        ((-1.0, 1.0), (-1.0, -1.0), (-1.0, 0.0)),
        ((-1.0, -1.0), (0.0, -1.0), (0.0, -1.0)),
    ]
    dirichlet = 0.0
    for (xa, ya), (xb, yb), (nx, ny) in edges:
        x = xa + (xb - xa) * (t + 1.0) / 2.0
        y = ya + (yb - ya) * (t + 1.0) / 2.0
        ux, uy = grad_u(x, y)
        length = math.hypot(xb - xa, yb - ya)
        dirichlet += length / 2.0 * np.sum(w * u(x, y) * (ux * nx + uy * ny))

    load = -g1 * math.pi * r1 ** 2 * u(*a1) + g2 * math.pi * r2 ** 2 * u(*a2)
    return 0.5 * dirichlet - load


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
        domain = create_lshape(N)
        f, uD, chi, xi, u_exact = make_case(domain)
        problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)

        z_exact = ufl.grad(u_exact)

        silence = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with silence:
            u_h, mup, mum = problem.primal_solution(c_factor=100.0)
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
        vtu_dir = Path(__file__).parent / "output" / "P05_vtu"
        vtu_dir.mkdir(parents=True, exist_ok=True)
        output_vtu_discontinuous(
            vtu_dir / f"P05_{step + 1:02d}.vtu", domain,
            point_fields={"u": u_h, "u_avg": node_average(u_h, uD), "chi": chi, "xi": xi, "z": zh},
            cell_fields={"lambda": lam_h},
        )

    # I(u) of the exact solution (closed form up to 1D quadrature)
    I_exact = exact_primal_energy()
    for record in records:
        record["I_u"] = I_exact

    print(header)
    for row, row_tail in rows:
        print(row + f" {I_exact:11.4e}" + row_tail)

    csv_path = Path(__file__).parent / "output" / "P05_convergence.csv"
    write_csv(csv_path, records)
    print(f"table written to {csv_path}")

    print("expected asymptotic rates (corner singularity, uniform refinement): "
          "e(u) ~ 1.33, e(z) ~ 1.33, rho_h^2 ~ 1.33.")

    eta_gap_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_gap_history), 1)
    print(f"log-log fitted slope of eta(uh,zh) vs dofs: {eta_gap_slope:.4f}")

    eta_corrected_slope, _ = np.polyfit(np.log(dofs_history), np.log(eta_corrected_history), 1)
    print(f"log-log fitted slope of eta_corrected(uh,zh) vs dofs: {eta_corrected_slope:.4f}")


if __name__ == "__main__":
    run_convergence_study()
