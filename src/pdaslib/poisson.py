"""
    This module implements primal-dual solvers and estimators for the
    double obstacle problem.

    Given a bounded domain Omega, body force f, Dirichlet data uD on the
    boundary, and obstacles chi <= xi (componentwise), the double 
    (bilateral) obstacle problem for the Poisson equation asks for u in 
    the constraint set

        K = { v : v = uD on the boundary, chi <= v <= xi in Omega }

    solving, equivalently:

    (i) the constrained minimization problem

            u = argmin_{v in K}  (1/2) * integral_Omega |grad v|^2 dx
                                    - integral_Omega f * v dx,

    (ii) the variational inequality

            u in K,
            integral_Omega grad(u) . grad(v - u) dx
                >= integral_Omega f * (v - u) dx   for all v in K,

    (iii) or, introducing a Lagrange multiplier lambda for the combined
    two-sided constraint, the strong-form complementarity system

            -Delta u + lambda = f   in Omega,   u = uD on the boundary,

            lambda <= 0   where u = chi,
            lambda >= 0   where u = xi,
            lambda = 0    where chi < u < xi.

    Discretizing (iii) (Crouzeix-Raviart for u, DG0 for lambda) yields
    exactly the finite-dimensional complementarity system

        A U + Lambda = B,   Z- <= U <= Z+,   (sign conditions on Lambda)

    The function `primal_solution` below is the two-sided
    primal-dual active-set / semismooth Newton method solving it (the
    double-obstacle extension of Hintermueller-Ito-Kunisch's PDAS
    method), and `dual_solution` recovers the flux (dual) variable from
    (u, lambda) via the Marini formula.
"""

import basix.ufl
import dolfinx.cpp.mesh as cpp_mesh
import numpy as np
import scipy.sparse as sp
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, assemble_matrix
from scipy.sparse.linalg import spsolve


def project(v, target_space):
    """L2 projection of UFL expression `v` onto `target_space` 
    (no built-in project() in dolfinx).
    """
    w = ufl.TrialFunction(target_space)
    q = ufl.TestFunction(target_space)
    a = ufl.inner(w, q) * ufl.dx
    L = ufl.inner(v, q) * ufl.dx
    problem = LinearProblem(a, L, bcs=[], petsc_options_prefix="pdaslib_project_")
    return problem.solve()

class DoubleObstaclePoisson:
    def __init__(self, _mesh, element, f, uD, chi, xi):
        self.mesh = _mesh
        self.element = element
        self.f = f
        self.uD = uD
        self.chi = chi
        self.xi = xi

    def dual_solution(self, u, mup, mum):
        """Marini formula to compute the dual solution"""
        gdim = self.mesh.geometry.dim
        x = ufl.SpatialCoordinate(self.mesh)

        L0d = fem.functionspace(self.mesh, ("DG", 0, (gdim,)))
        L1d = fem.functionspace(self.mesh, ("DG", 1, (gdim,)))
        L0  = fem.functionspace(self.mesh, ("DG", 0))
        Phid = project(x, L0d)
        fh = project(self.f, L0)
        lam = mup - mum

        #return project(ufl.grad(u) + (lam - fh) / gdim * (x - Phid), L1d)
        return ufl.grad(u) + (lam - fh) / gdim * (x - Phid)

    def primal_solution(self):
        """Primal-dual active-set / semismooth Newton solve of the double
        obstacle problem chi <= u <= xi on Crouzeix-Raviart/DG0.

        Each Newton step partitions the DG0 dofs into three sets using
        the Karkkainen-Kunisch-Tarvainen (2003) NCP characterization:

            lower-active: lam + c*(u - chi) < 0   -> pin u = chi, solve for lam
            upper-active: lam + c*(u - xi)  > 0   -> pin u = xi,  solve for lam
            inactive:     otherwise                -> lam = 0, solve PDE for u

        which collapses to the original single-obstacle active/inactive
        split as xi -> +infinity.
        """
        if self.element not in ("CR", "Crouzeix-Raviart", "Crouzeix Raviart"):
            raise NotImplementedError(f"element '{self.element}' not supported")

        cell_name = self.mesh.topology.cell_name()
        V = fem.functionspace(self.mesh, basix.ufl.element("CR", cell_name, 1))
        L0 = fem.functionspace(self.mesh, ("DG", 0))
        dim_V = V.dofmap.index_map.size_global
        dim_L0 = L0.dofmap.index_map.size_global
        print(f"Total number of dofs: {dim_V + dim_L0}")

        tdim = self.mesh.topology.dim
        fdim = tdim - 1
        self.mesh.topology.create_connectivity(fdim, tdim)
        boundary_facets = mesh.exterior_facet_indices(self.mesh.topology)
        dNodes = fem.locate_dofs_topological(V, fdim, boundary_facets)
        Nodes = np.arange(dim_V)
        fNodes = np.setdiff1d(Nodes, dNodes)
        num_fNodes = len(fNodes)

        num_cells_local = self.mesh.topology.index_map(tdim).size_local
        hmin = cpp_mesh.h(self.mesh._cpp_object, tdim, np.arange(num_cells_local)).min()

        # Data vectors: obstacles and boundary data interpolated onto CR
        # dofs (facet midpoints), body force L2-projected onto DG0.
        chi_h = fem.Function(V)
        chi_h.interpolate(fem.Expression(self.chi, V.element.interpolation_points))
        tchi = chi_h.x.array.copy()

        xi_h = fem.Function(V)
        xi_h.interpolate(fem.Expression(self.xi, V.element.interpolation_points))
        txi = xi_h.x.array.copy()

        f_h = project(self.f, L0)
        tf = f_h.x.array.copy()

        uD_h = fem.Function(V)
        uD_h.interpolate(fem.Expression(self.uD, V.element.interpolation_points))
        tuD = np.zeros(dim_V)
        tuD[dNodes] = uD_h.x.array[dNodes]

        # Assembler (no bcs applied here; the Dirichlet data is instead
        # lifted into the right-hand side after)
        def assemble_csr(a):
            A = assemble_matrix(fem.form(a))
            A.assemble()
            ai, aj, av = A.getValuesCSR()
            return sp.csr_matrix((av, aj, ai), shape=A.getSize())

        uh, vh = ufl.TrialFunction(V), ufl.TestFunction(V)
        ph = ufl.TrialFunction(L0)

        # Stiffness matrix
        s = ufl.inner(ufl.grad(uh), ufl.grad(vh)) * ufl.dx
        S_sparse = assemble_csr(s)
        S_fNodes = S_sparse.toarray()[np.ix_(fNodes, fNodes)]

        # L0-CR mass matrix (exact via midpoint quadrature)
        p = ufl.inner(ph, vh) * ufl.dx
        P_sparse = assemble_csr(p)
        P_fNodes = P_sparse.toarray()[fNodes, :]

        # Cells all of whose edges lie on the Dirichlet boundary have a
        # DG0 dof with zero mass against every free CR dof; drop those
        # columns or the reduced system below is singular.
        col_mass = np.sum(np.abs(P_fNodes), axis=0)
        L0CR = np.where(col_mass >= 1e-11)[0]
        L0CRc = np.where(col_mass < 1e-11)[0]
        dim_L0CR = L0CR.size
        print("dim_L0CRc =", L0CRc.size)

        P_sparse = sp.csr_matrix(P_sparse.toarray()[:, L0CR])
        P_fNodes = P_sparse.toarray()[fNodes, :]
        P_T_sparse = P_sparse.transpose()
        P_T_fNodes = P_fNodes.transpose()

        tf_r = np.delete(tf, L0CRc)
        tb = P_sparse.dot(tf_r) - S_sparse.dot(tuD)
        tz_chi = P_T_sparse.dot(tchi - tuD)
        tz_xi = P_T_sparse.dot(txi - tuD)

        # Semismooth Newton / primal-dual active-set iteration
        tu_old = np.zeros(dim_V)
        tu_new = np.zeros(dim_V)
        tlam = np.zeros(dim_L0CR)
        eps_stop = min(1e-8, hmin**2)
        norm_corr = 1.0
        p_min = P_fNodes[P_fNodes > 0].min()
        # Unlike the single obstacle case, the algorithm below is not 
        # monotone. The value of c below may ensure the algorithm
        # does not get stuck. in the while loop. Further testing is
        # needed.
        c = 10.0 / p_min**2
        while norm_corr > eps_stop:
            proj_u = P_T_sparse.dot(tu_old)
            lower_active = (tlam + c * (proj_u - tz_chi) < 0.0).astype(float)
            upper_active = (tlam + c * (proj_u - tz_xi) > 0.0).astype(float)
            active = lower_active + upper_active
            inactive = 1.0 - active

            I_inactive = sp.spdiags(inactive, 0, dim_L0CR, dim_L0CR)
            I_active = sp.spdiags(active, 0, dim_L0CR, dim_L0CR)
            P_T_active = I_active.dot(P_T_fNodes)
            A_sparse = sp.bmat([[S_fNodes, P_fNodes], [P_T_active, I_inactive]], format="csr")
            b = np.hstack([tb[fNodes], tz_chi * lower_active + tz_xi * upper_active])

            x = spsolve(A_sparse, b)
            tu_new[fNodes] = x[:num_fNodes]
            tlam = x[num_fNodes:]

            norm_corr = np.sqrt(S_sparse.dot(tu_new - tu_old).dot(tu_new - tu_old))
            print(norm_corr)
            tu_old = np.copy(tu_new)

        u_out = fem.Function(V)
        u_out.x.array[:] = tu_new + tuD

        lam = fem.Function(L0)
        lam.x.array[:] = np.insert(tlam, L0CRc, 0.0)

        mup, mum = fem.Function(L0), fem.Function(L0)
        mup.x.array[:] = np.maximum(lam.x.array, 0.0)
        mum.x.array[:] = np.maximum(-lam.x.array, 0.0)

        return u_out, mup, mum

    def gap_estimator_local(self, uh, zh):
        """Computes the estimator eta_{gap,h}^2 locally,
        returns an array with the value in each cell.
        """
        gdim = self.mesh.geometry.dim

        # First term
        L0 = fem.functionspace(self.mesh, ("DG", 0))
        wh = ufl.TestFunction(L0)
        L0d = fem.functionspace(self.mesh, ("DG", 0, (gdim,)))
        zh_p = project(zh, L0d)
        grad_uh = ufl.grad(uh)
        eta1 = fem.assemble_vector(
            fem.form(0.5 * ufl.inner(grad_uh - zh_p, grad_uh - zh_p) * wh * ufl.dx(domain=self.mesh))
        ).array.copy()

        # Second term
        cell_name = self.mesh.topology.cell_name()
        V = fem.functionspace(self.mesh, basix.ufl.element("CR", cell_name, 1))
        chi_h = fem.Function(V)
        chi_h.interpolate(fem.Expression(self.chi, V.element.interpolation_points))
        chi_hp = project(chi_h, L0)
        xi_h = fem.Function(V)
        xi_h.interpolate(fem.Expression(self.xi, V.element.interpolation_points))
        xi_hp = project(xi_h, L0)

        qh = project(ufl.div(zh) + self.f, L0)
        uh_p = project(uh, L0)

        etah = fem.Function(L0)
        etah.x.array[:] = np.where(qh.x.array >= 0.0, xi_hp.x.array, chi_hp.x.array)

        eta2 = fem.assemble_vector(
            fem.form(qh * (etah - uh_p) * wh * ufl.dx(domain=self.mesh))
        ).array.copy()

        return eta1 + eta2

    def primal_dual_error_squared(self, u, uh, z, zh):
        """Implements rho_{total,h}^2
        """
        # FE spaces
        cell_name = self.mesh.topology.cell_name()
        V = fem.functionspace(self.mesh, basix.ufl.element("CR", cell_name, 1))
        Q = fem.functionspace(self.mesh, basix.ufl.element("RT", cell_name, 1))
        u_p = project(u, V)
        z_p = project(z, Q)

        L0 = fem.functionspace(self.mesh, ("DG", 0))
        wh = ufl.TestFunction(L0)
        fh = project(self.f, L0)

        rhoI_1 = fem.assemble_vector(
            fem.form(0.5 * ufl.inner(ufl.grad(u_p - uh), ufl.grad(u_p-uh)) * wh * ufl.dx(domain=self.mesh))
        ).array.copy()
        print("Computer rhoI_1")

        udiff_p = project(uh - u_p, L0)
        rhoI_2 = fem.assemble_vector(
            fem.form(ufl.inner(ufl.div(zh) + fh, udiff_p) * wh * ufl.dx(domain=self.mesh))
        ).array.copy()
        print("Computer rhoI_2")

        gdim = self.mesh.geometry.dim
        L0d = fem.functionspace(self.mesh, ("DG", 0, (gdim,)))
        zdiff_p = project(z_p - zh, L0d)
        rhomD_1 = fem.assemble_vector(
            fem.form(0.5 * ufl.inner(zdiff_p, zdiff_p) * wh * ufl.dx(domain=self.mesh))
        ).array.copy()
        print("Computer rhomD_1")

        chi_h = fem.Function(V)
        chi_h.interpolate(fem.Expression(self.chi, V.element.interpolation_points))
        chi_hp = project(chi_h, L0)
        xi_h = fem.Function(V)
        xi_h.interpolate(fem.Expression(self.xi, V.element.interpolation_points))
        xi_hp = project(xi_h, L0)
        qh = project(ufl.div(z_p) + self.f, L0)
        etah = fem.Function(L0)
        etah.x.array[:] = np.where(qh.x.array >= 0.0, xi_hp.x.array, chi_hp.x.array)
        uh_p = project(uh, L0)
        rhomD_2 = fem.assemble_vector(
            fem.form(ufl.inner(qh, etah - uh_p) * wh * ufl.dx(domain=self.mesh))
        ).array.copy()
        print("Computer rhomD_1")

        print(np.linalg.norm(rhoI_1))
        print(np.linalg.norm(rhoI_2))
        print(np.linalg.norm(rhomD_1))
        print(np.linalg.norm(rhomD_2))

        rho_total_squared = np.sum(rhoI_1 + rhoI_2 + rhomD_1 + rhomD_2)

        return rho_total_squared
