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

import warnings

import basix.ufl # noqa: I001
import dolfinx.cpp.mesh as cpp_mesh
import numpy as np
import scipy.sparse as sp
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, assemble_matrix
from petsc4py import PETSc

from pdaslib.interpolation import (
    QUADRATURE_METADATA, clip_to_obstacles, cr_interpolant, node_average, rt_interpolant,
)


def project(v, target_space):
    """L2 projection of UFL expression `v` onto `target_space` 
    (no built-in project() in dolfinx).
    """
    w = ufl.TrialFunction(target_space)
    q = ufl.TestFunction(target_space)
    a = ufl.inner(w, q) * ufl.dx(metadata=QUADRATURE_METADATA)
    L = ufl.inner(v, q) * ufl.dx(metadata=QUADRATURE_METADATA)
    problem = LinearProblem(a, L, bcs=[], petsc_options_prefix="pdaslib_project_")
    return problem.solve()


def solve_mumps(A, b):
    """Solves the sparse system A x = b (A a scipy sparse matrix, b a numpy
    array) with MUMPS's direct LU factorization, through PETSc (serial).
    Raises a RuntimeError if the factorization or solve fails (e.g. A is
    singular).
    """
    A = sp.csr_matrix(A)
    A.sort_indices()
    A_petsc = PETSc.Mat().createAIJ(
        size=A.shape,
        csr=(A.indptr.astype(PETSc.IntType), A.indices.astype(PETSc.IntType), A.data),
        comm=PETSc.COMM_SELF,
    )
    A_petsc.assemble()

    ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    ksp.setOperators(A_petsc)
    ksp.setType("preonly")
    pc = ksp.getPC()
    pc.setType("lu")
    pc.setFactorSolverType("mumps")

    b_petsc = A_petsc.createVecLeft()
    b_petsc.array[:] = b
    x_petsc = A_petsc.createVecRight()
    try:
        ksp.solve(b_petsc, x_petsc)
        reason = ksp.getConvergedReason()
        if reason < 0:
            raise RuntimeError(f"MUMPS solve failed (KSP converged reason {reason})")
        return x_petsc.array.copy()
    finally:
        for obj in (ksp, A_petsc, b_petsc, x_petsc):
            obj.destroy()


class DoubleObstaclePoisson:
    def __init__(self, _mesh, element, f, uD, chi, xi):
        if element not in ("CR", "Crouzeix-Raviart", "Crouzeix Raviart"):
            raise NotImplementedError(f"element '{element}' not supported")

        self.mesh = _mesh
        self.element = element
        self.f = f
        self.uD = uD
        self.chi = chi
        self.xi = xi

        self.gdim = _mesh.geometry.dim
        cell_name = _mesh.topology.cell_name()

        # Function spaces reused across primal_solution/dual_solution and
        # the estimators, built once since the mesh is fixed for the life
        # of the object.
        self.V = fem.functionspace(_mesh, basix.ufl.element("CR", cell_name, 1))
        self.Q = fem.functionspace(_mesh, basix.ufl.element("RT", cell_name, 1))
        self.Q2 = fem.functionspace(_mesh, basix.ufl.element("RT", cell_name, 2))
        self.L0 = fem.functionspace(_mesh, ("DG", 0))
        self.L0d = fem.functionspace(_mesh, ("DG", 0, (self.gdim,)))

        # Obstacles and Dirichlet data interpolated onto CR dofs (facet
        # averages, i.e. Pi^{cr}_h -- eq. 2.3), plus their DG0
        # projections, needed repeatedly by primal_solution and the
        # estimators.
        self.chi_h = cr_interpolant(chi, self.V)
        self.xi_h = cr_interpolant(xi, self.V)
        self.uD_h = cr_interpolant(uD, self.V)

        self.chi_hp = project(self.chi_h, self.L0)
        self.xi_hp = project(self.xi_h, self.L0)
        self.f_h = project(f, self.L0)

    def _obstacle_selector(self, qh):
        """Returns the DG0 function equal to xi (projected) where qh >= 0
        and chi (projected) where qh < 0, as used by the gap estimator and
        the primal-dual error indicator.
        """
        etah = fem.Function(self.L0)
        etah.x.array[:] = np.where(qh.x.array >= 0.0, self.xi_hp.x.array, self.chi_hp.x.array)
        return etah

    def _obstacle_selector_continuous(self, qh):
        """UFL-expression counterpart of `_obstacle_selector`: returns xi(x)
        where qh(x) >= 0 and chi(x) where qh(x) < 0, using the continuous
        obstacles (not their FE projections). `qh` may be any UFL
        expression; the result is itself a UFL expression, meant to be used
        directly inside a form -- it is evaluated pointwise at quadrature
        nodes, so it needs no projection onto a function space.
        """
        return ufl.conditional(qh >= 0, self.xi, self.chi)

    def flux_correction_rh(self):
        r"""Cellwise flux correction rh in RT_1 (basix degree 2, one order
        above self.Q), defined on each cell T by

            rh . n = 0 on every facet of T   (all facet DOFs zero),
            \int_T rh dx = \int_T f(x) (x - x_T) dx,

        where x_T is the barycenter of T. Since rh is an interior bubble,
        it is H(div)-conforming globally.

        The interior DOFs of basix's RT element are moments against
        orthonormal constants on the reference cell, mapped by the
        contravariant Piola transform, so they are not \int_T rh . e_i dx
        directly. Instead, on each cell we solve the d x d (d = tdim)
        system M c = b with M_ia = \int_T phi_a . e_i dx, phi_a the
        interior basis functions, and b_i = \int_T f (x - x_T)_i dx.
        """
        Q2 = self.Q2
        tdim = self.mesh.topology.dim
        num_cells = self.mesh.topology.index_map(tdim).size_local
        vh = ufl.TestFunction(self.L0d)

        # Global indices of the interior (cell) DOFs, one row per cell
        interior = Q2.dofmap.dof_layout.entity_dofs(tdim, 0)
        dofs = Q2.dofmap.list[:num_cells][:, interior]

        # M[T, i, a] = \int_T phi_a . e_i dx
        M = np.empty((num_cells, self.gdim, len(interior)))
        phi = fem.Function(Q2)
        for a in range(len(interior)):
            phi.x.array[:] = 0.0
            phi.x.array[dofs[:, a]] = 1.0
            M[:, :, a] = fem.assemble_vector(
                fem.form(ufl.inner(phi, vh) * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
            ).array.reshape(-1, self.gdim)[:num_cells]

        # Barycenters (DG0 interpolation evaluates at the cell midpoint)
        x = ufl.SpatialCoordinate(self.mesh)
        x_T = fem.Function(self.L0d)
        x_T.interpolate(lambda y: y[:self.gdim])

        # b[T, i] = \int_T f (x - x_T)_i dx
        b = fem.assemble_vector(
            fem.form(self.f * ufl.inner(x - x_T, vh) * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.reshape(-1, self.gdim)[:num_cells]

        rh = fem.Function(Q2)
        rh.x.array[dofs] = np.linalg.solve(M, b[:, :, None])[:, :, 0]
        rh.x.scatter_forward()

        return rh

    def dual_solution(self, u, mup, mum):
        """Marini formula to compute the dual solution"""
        x = ufl.SpatialCoordinate(self.mesh)
        Phid = project(x, self.L0d)
        lam = mup - mum

        return project(ufl.grad(u) + (lam - self.f_h) / self.gdim * (x - Phid), self.Q)

    def primal_solution(self, c_factor=10.0, max_iter=150, initial_active=None, stop_on_active_set=False):
        """Primal-dual active-set / semismooth Newton solve of the double
        obstacle problem chi <= u <= xi on Crouzeix-Raviart/DG0.

        Each Newton step partitions the DG0 dofs into three sets using
        the Karkkainen-Kunisch-Tarvainen (2003) NCP characterization:

            lower-active: lam + c*(u - chi) < 0   -> pin u = chi, solve for lam
            upper-active: lam + c*(u - xi)  > 0   -> pin u = xi,  solve for lam
            inactive:     otherwise                -> lam = 0, solve PDE for u

        which collapses to the original single-obstacle active/inactive
        split as xi -> +infinity.

        c = c_factor / p_min**2, p_min the smallest entry of the L0-CR
        mass matrix. If the iteration cycles instead of converging (e.g.
        P05 on the L-shape at N = 128 with the default 10), a larger
        c_factor can fix it (there, 100 converges).

        The iteration stops after max_iter Newton steps even if the
        increment has not dropped below the tolerance; in that case a
        RuntimeWarning is issued and the last iterate is returned.

        Warm start (both options off by default, which reproduces the
        cold-start iteration exactly):

        initial_active - optional integer array of length dim(L0), one
            entry per cell: -1 lower-active, +1 upper-active, 0
            inactive. If given, the first Newton step uses this
            partition instead of the one predicted from u = 0, lam = 0.
            In an adaptive loop, pass the previous mesh's
            self.active_set prolongated to the refined mesh
            (pdaslib.marking.prolong_cellwise).
        stop_on_active_set - if True, also stop as soon as the predicted
            partition equals the one used in the previous step. The
            linear system would then be the same one already solved, so
            its solution is the current iterate and the extra solve is
            skipped (finite termination of the primal-dual active-set
            method).

        The number of Newton iterations taken (= number of linear
        solves) is stored in self.newton_iterations, whether the
        iteration converged in self.newton_converged, and the final
        partition (in the initial_active format) in self.active_set.
        """
        V = self.V
        L0 = self.L0
        dim_V = V.dofmap.index_map.size_global
        dim_L0 = L0.dofmap.index_map.size_global
        print("\nComputing primal solution to obstacle problem...\n")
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
        # dofs (facet midpoints), body force L2-projected onto DG0 --
        # precomputed in __init__ since they don't change between calls.
        tchi = self.chi_h.x.array.copy()
        txi = self.xi_h.x.array.copy()
        tf = self.f_h.x.array.copy()

        tuD = np.zeros(dim_V)
        tuD[dNodes] = self.uD_h.x.array[dNodes]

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
        s = ufl.inner(ufl.grad(uh), ufl.grad(vh)) * ufl.dx(metadata=QUADRATURE_METADATA)
        S_sparse = assemble_csr(s)
        S_fNodes = S_sparse[fNodes, :][:, fNodes]

        # L0-CR mass matrix (exact via midpoint quadrature)
        p = ufl.inner(ph, vh) * ufl.dx(metadata=QUADRATURE_METADATA)
        P_sparse = assemble_csr(p)
        P_fNodes = P_sparse[fNodes, :]

        # Cells all of whose edges lie on the Dirichlet boundary have a
        # DG0 dof with zero mass against every free CR dof; drop those
        # columns or the reduced system below is singular.
        col_mass = np.asarray(np.abs(P_fNodes).sum(axis=0)).ravel()
        L0CR = np.where(col_mass >= 1e-11)[0]
        L0CRc = np.where(col_mass < 1e-11)[0]
        dim_L0CR = L0CR.size
        if L0CRc.size == 0:
            print("dim_L0CRc = 0: no cell has all its edges on the Dirichlet boundary")
        else:
            print(f"dim_L0CRc = {L0CRc.size}: dropping {L0CRc.size} fully-Dirichlet-boundary cell(s) "
                  "to keep the reduced system non-singular")

        P_sparse = P_sparse[:, L0CR]
        P_fNodes = P_sparse[fNodes, :]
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
        norm_inc = 1.0 # Norm of the Newton increment dx = x_{k+1}-x_k
        p_min = P_fNodes.data[P_fNodes.data > 0].min()
        iter = 1
        # Unlike the single obstacle case, the algorithm below is not 
        # monotone. The value of c below may ensure the algorithm
        # does not get stuck. in the while loop. Further testing is
        # needed.
        c = c_factor / p_min**2

        if initial_active is not None:
            initial_active = np.delete(np.asarray(initial_active), L0CRc)
            if initial_active.shape != (dim_L0CR,):
                raise ValueError(f"initial_active must have one entry per cell ({dim_L0}), "
                                 f"got {np.asarray(initial_active).shape}")
        prev_lower = prev_upper = None
        active_set_unchanged = False

        print(f"\n{'iter':>6} {'norm_inc':>14}")
        while norm_inc > eps_stop and iter <= max_iter:
            if iter == 1 and initial_active is not None:
                lower_active = (initial_active < 0).astype(float)
                upper_active = (initial_active > 0).astype(float)
            else:
                proj_u = P_T_sparse.dot(tu_old)
                lower_active = (tlam + c * (proj_u - tz_chi) < 0.0).astype(float)
                upper_active = (tlam + c * (proj_u - tz_xi) > 0.0).astype(float)

            if (stop_on_active_set and prev_lower is not None
                    and np.array_equal(lower_active, prev_lower)
                    and np.array_equal(upper_active, prev_upper)):
                active_set_unchanged = True
                print(f"{'':>6} active set unchanged, stopping")
                break
            prev_lower, prev_upper = lower_active, upper_active

            active = lower_active + upper_active
            inactive = 1.0 - active

            I_inactive = sp.spdiags(inactive, 0, dim_L0CR, dim_L0CR)
            I_active = sp.spdiags(active, 0, dim_L0CR, dim_L0CR)
            P_T_active = I_active.dot(P_T_fNodes)
            A_sparse = sp.bmat([[S_fNodes, P_fNodes], [P_T_active, I_inactive]], format="csr")
            b = np.hstack([tb[fNodes], tz_chi * lower_active + tz_xi * upper_active])

            # Solve the linear system (MUMPS direct LU, via PETSc)
            x = solve_mumps(A_sparse, b)
            tu_new[fNodes] = x[:num_fNodes]
            tlam = x[num_fNodes:]

            # Compute the norm of the Newton increment
            # and display it in table format
            norm_inc = np.sqrt(S_sparse.dot(tu_new - tu_old).dot(tu_new - tu_old))
            print(f"{iter:>6} {norm_inc:>14.6e}")
            tu_old = np.copy(tu_new)
            iter += 1

        u_out = fem.Function(V)
        u_out.x.array[:] = tu_new + tuD

        lam = fem.Function(L0)
        lam.x.array[:] = np.insert(tlam, L0CRc, 0.0)

        mup, mum = fem.Function(L0), fem.Function(L0)
        mup.x.array[:] = np.maximum(lam.x.array, 0.0)
        mum.x.array[:] = np.maximum(-lam.x.array, 0.0)

        # iter was incremented once past the last iteration
        self.newton_iterations = iter - 1
        self.newton_converged = bool(norm_inc <= eps_stop or active_set_unchanged)

        # Partition used for the returned iterate, one entry per L0 cell
        active_set = (prev_upper - prev_lower).astype(np.int8)
        self.active_set = np.insert(active_set, L0CRc - np.arange(L0CRc.size), 0)

        if self.newton_converged:
            print(f"\nPrimal solution computed in {self.newton_iterations} Newton iterations.\n")
        else:
            warnings.warn(
                f"Semismooth Newton did not converge in max_iter = {max_iter} iterations "
                f"(norm_inc = {norm_inc:.3e} > eps_stop = {eps_stop:.3e}); returning the last "
                "iterate. Consider increasing c_factor.",
                RuntimeWarning,
                stacklevel=2,
            )

        return u_out, mup, mum

    def energy_primal(self, uh):
        r"""Evaluates the continuous energy I(v), for v \in K.
        """
        # Post-process uh for conformity
        uh = node_average(uh, self.uD)

        # Ensure that uh lives in K
        uh = clip_to_obstacles(uh, self.chi, self.xi)

        grad_uh = ufl.grad(uh)
        L0 = self.L0
        wh = ufl.TestFunction(L0)
        I1 = fem.assemble_vector(
            fem.form(0.5 * ufl.inner(grad_uh, grad_uh) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()
        I2 = fem.assemble_vector(
            fem.form(-ufl.inner(self.f, uh) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()

        return I1 + I2

    def energy_dual(self, zh, uD):
        r"""Evaluates the continuous energy D(y) for y \in H(div;\Omega)
        """
        L0 = self.L0
        wh = ufl.TestFunction(L0)
        n = ufl.FacetNormal(self.mesh)
        
        D1 = fem.assemble_vector(
            fem.form(-0.5 * ufl.inner(zh, zh) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()

        qh = ufl.div(zh) + self.f
        etah = self._obstacle_selector_continuous(qh)

        D2 = fem.assemble_vector(
            fem.form(ufl.inner(-qh, etah) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()

        D3 = fem.assemble_vector(
            fem.form(uD * ufl.inner(zh, n) * wh * ufl.ds(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()

        return D1 + D2 + D3

    def gap_estimator_local(self, uh, zh, flux_correction=False):
        r"""Evaluates the continuous estimator eta_{gap}^2.

        Although this estimator can be evaluated at any
            uh \in K \subset H^1(\Omega), zh \in H(div; Omega),
        the a posteriori error estimator requires uh and zh to be
        the discrete solution pair. For this reason, uh is
        postprocessed and clipped, to ensure uh \in K. 
        The function returns an array with the local (per cell)
        evaluation.
        """
        eta1, eta2 = self.gap_estimator_terms_local(uh, zh, flux_correction)

        # Complete estimator
        eta_local = eta1 + eta2

        return eta_local, np.sum(eta_local)

    def gap_estimator_terms_local(self, uh, zh, flux_correction=False):
        r"""Per-cell evaluation of the two terms of eta_{gap}^2,

            eta1 = (1/2) ||grad(uh) - zh||^2_T,
            eta2 = (div(zh) + f, eta - uh)_T,

        returned separately (eta_{gap}^2 = eta1 + eta2). uh is
        post-processed and clipped as in `gap_estimator_local`.
        """
        L0 = self.L0
        wh = ufl.TestFunction(L0)

        # Post-process uh for conformity
        uh = node_average(uh, self.uD)

        # Ensure that uh lives in K
        uh = clip_to_obstacles(uh, self.chi, self.xi)

        if not flux_correction:
            # First term
            grad_uh = ufl.grad(uh)
            eta1 = fem.assemble_vector(
                fem.form(0.5 * ufl.inner(grad_uh - zh, grad_uh - zh) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
            ).array.copy()

            # Second term
            qh = ufl.div(zh) + self.f
            etah = self._obstacle_selector_continuous(qh)

            eta2 = fem.assemble_vector(
                fem.form(qh * (etah - uh) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
            ).array.copy()
        else:
            # Compute correction
            rh = self.flux_correction_rh()

            # First term
            grad_uh = ufl.grad(uh)
            eta1 = fem.assemble_vector(
                fem.form(0.5 * ufl.inner(grad_uh - zh - rh, grad_uh - zh - rh) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
            ).array.copy()

            # Second term
            qh = ufl.div(zh + rh) + self.f
            etah = self._obstacle_selector_continuous(qh)

            eta2 = fem.assemble_vector(
                fem.form(qh * (etah - uh) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
            ).array.copy()

        return eta1, eta2

    def primal_dual_error_h(self, u, uh, z, zh):
        r"""Computes the discrete primal-dual error using CR/RT projections.

        Let (u,z) and (uh,zh) be the exact and discrete solution pairs. This
        function evaluates:

            \rho_{total,h}^2(\Pi_h^{cr} u, \Pi_h^{rt} z)
                = rho_{I,h}^2 + rho_{-D,h}^2
                = I_h^{cr}(\Pi_h^{cr} u) - I_h^{cr}(uh)
                + D_h^{rt}(zh) - D_h^{rt}(\Pi_h^{rt} z).
        
        It returns rho_{total,h}^2, rho_{I,h}^2, and rho_{-D,h}^2.
        All three terms should be positive. Furthermore:
            rho_{total,h}^2 = rho_{I,h}^2 + rho_{-D,h}^2.
        """
        L0 = self.L0
        uint = cr_interpolant(u, self.V)
        zint = rt_interpolant(z, self.Q)

        wh = ufl.TestFunction(L0)

        #----------------------------------------------
        # rho^2_I terms
        rhoI_1 = fem.assemble_vector(
            fem.form(0.5 * ufl.inner(ufl.grad(uint - uh), ufl.grad(uint-uh)) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()

        udiff_p = project(uh - uint, L0)
        rhoI_2 = fem.assemble_vector(
            fem.form(ufl.inner(ufl.div(zh) + self.f_h, udiff_p) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()
        #----------------------------------------------

        #----------------------------------------------
        # rho^2_{-D} terms
        zdiff_p = project(zint - zh, self.L0d)
        rhomD_1 = fem.assemble_vector(
            fem.form(0.5 * ufl.inner(zdiff_p, zdiff_p) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()

        # Below we use the RT identity div(\Pi_h^{rt} z) = \Pi_h(div(z))
        # to simplify the computation of qh
        qh = project(ufl.div(z) + self.f, L0)
        etah = self._obstacle_selector(qh)
        uh_p = project(uh, L0)
        rhomD_2 = fem.assemble_vector(
            fem.form(ufl.inner(qh, etah - uh_p) * wh * ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA))
        ).array.copy()
        #----------------------------------------------

        rho_I_squared = np.sum(rhoI_1 + rhoI_2)
        rho_mD_squared = np.sum(rhomD_1 + rhomD_2)
        rho_total_squared = rho_I_squared + rho_mD_squared
        
        return rho_total_squared, rho_I_squared, rho_mD_squared

    def primal_dual_error(self, u, uh, z, zh):
        """Continuous counterpart of `primal_dual_error_h`: same
        rho_{total}^2 = rho_I^2 + rho_{-D}^2 decomposition, but evaluated
        directly against the continuous pair (u, z) rather than their FE
        projections onto V/Q.
        """
        uh = node_average(uh, self.uD)
        uh = clip_to_obstacles(uh, self.chi, self.xi)

        dx = ufl.dx(domain=self.mesh, metadata=QUADRATURE_METADATA)

        rho_I_squared = fem.assemble_scalar(
            fem.form(
                0.5 * ufl.inner(ufl.grad(uh - u), ufl.grad(uh - u)) * dx
                + ufl.inner(ufl.div(z) + self.f, u - uh) * dx
            )
        )

        qh = ufl.div(zh) + self.f
        etah = self._obstacle_selector_continuous(qh)
        rho_mD_squared = fem.assemble_scalar(
            fem.form(
                0.5 * ufl.inner(zh - z, zh - z) * dx
                + ufl.inner(qh, etah - u) * dx
            )
        )

        rho_total_squared = rho_I_squared + rho_mD_squared

        return rho_total_squared, rho_I_squared, rho_mD_squared
        