from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

from pdaslib import DoubleObstaclePoisson

domain = mesh.create_unit_square(MPI.COMM_SELF, 16, 16)

f = fem.Constant(domain, default_scalar_type(-6.0))    # body force
uD = fem.Constant(domain, default_scalar_type(0.0))     # Dirichlet boundary data
chi = fem.Constant(domain, default_scalar_type(-0.1))   # lower obstacle
xi = fem.Constant(domain, default_scalar_type(0.05))    # upper obstacle

problem = DoubleObstaclePoisson(domain, "CR", f, uD, chi, xi)
u, mup, mum = problem.primal_solution()

print("u range:", u.x.array.min(), u.x.array.max())
print("mup range (upper multiplier, >= 0):", mup.x.array.min(), mup.x.array.max())
print("mum range (lower multiplier, >= 0):", mum.x.array.min(), mum.x.array.max())

sigma = problem.dual_solution(u, mup, mum)
print("dual solution dofs:", sigma.x.array.shape)
