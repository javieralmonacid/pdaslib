from pathlib import Path

import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

from pdaslib import DoubleObstaclePoisson
from pdaslib.graphics import output_vtu

domain = mesh.create_unit_square(MPI.COMM_SELF, 16, 16)

# u(x,y) = 0                    on (0, 0.25) x (0,1)
#        = (4x-1)^4             on (0.25, 0.5) x (0,1)
#        = -(4x-3)^4 + 2        on (0.5, 0.75) x (0,1)
#        = 2                    on (0.75, 1) x (0,1)
# C1 across the three breakpoints, touching chi=0 on the first strip and
# xi=2 on the last strip (tangentially, so the multiplier vanishes there).
x = ufl.SpatialCoordinate(domain)
x0 = x[0]
u_expr = ufl.conditional(
    x0 < 0.25, 0.0,
    ufl.conditional(
        x0 < 0.5, (4 * x0 - 1) ** 4,
        ufl.conditional(
            x0 < 0.75, -(4 * x0 - 3) ** 4 + 2,
            2.0,
        ),
    ),
)

f = -ufl.div(ufl.grad(u_expr))  # body force
uD = u_expr                     # Dirichlet boundary data
chi = fem.Constant(domain, default_scalar_type(0.0))  # lower obstacle
xi = fem.Constant(domain, default_scalar_type(2.0))   # upper obstacle

problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)
u, mup, mum = problem.primal_solution()

print("u range:", u.x.array.min(), u.x.array.max())
print("mup range (upper multiplier, >= 0):", mup.x.array.min(), mup.x.array.max())
print("mum range (lower multiplier, >= 0):", mum.x.array.min(), mum.x.array.max())

sigma = problem.dual_solution(u, mup, mum)
print("dual solution dofs:", sigma.x.array.shape)

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_vtu(u, output_dir / "P00_smoke_test.vtu", name="u")
