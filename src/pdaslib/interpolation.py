"""
    This module implements the node-averaging (Oswald-type) interpolation
    operator that maps a Crouzeix-Raviart function into the continuous
    P1 (Lagrange) space on the same mesh.

    A Crouzeix-Raviart function is affine on every cell, with degrees of
    freedom at facet midpoints (edge midpoints in 2D, face centroids in
    3D); it is continuous only there, not at the mesh vertices. Writing
    the affine polynomial on a d-simplex in barycentric coordinates shows
    that, given its d+1 facet values c_0, ..., c_d (c_i living on the
    facet opposite vertex i), the polynomial takes the value

        a_i = sum_k c_k - d * c_i

    at vertex i (the facet-i centroid has barycentric coordinate 1/d at
    every vertex but vertex i, where it is 0).

    node_average sets the P1 nodal value at each mesh vertex to the
    average of a_i over all cells sharing that vertex -- the classical
    averaging operator used to post-process nonconforming
    (Crouzeix-Raviart) solutions into a conforming approximation.
"""

import basix
import numpy as np
import ufl
from dolfinx import fem, mesh

# Quadrature degree used by every integral in pdaslib. Fixed rather than
# left to UFL's per-form estimate, so that quantities compared against
# each other (e.g. eta_gap vs rho) are integrated with the same rule.
QUADRATURE_DEGREE = 6
QUADRATURE_METADATA = {"quadrature_degree": QUADRATURE_DEGREE}


def cr_interpolant(v, V):
    r"""Canonical Crouzeix-Raviart quasi-interpolant Pi^{cr}_h v.

    Returns the degree-1 CR fem.Function whose value at each facet dof
    is the facet average <v>_S := |S|^{-1} int_S v ds, matching the
    definition

        Pi^{cr}_h v := sum_S <v>_S phi_S

    used throughout the paper. This is *not* the same operator as
    calling `fem.Function.interpolate` on a CR space: basix implements
    that as point evaluation at the facet midpoint, which agrees with
    the facet average only when v is affine along the facet.

    `v` may be any UFL expression of the spatial coordinate (e.g. an
    obstacle or a Dirichlet datum) on the mesh underlying `V`.

    Facet averages are computed by assembling against test functions on
    a facet submesh (whose cells are exactly the mesh's facets), rather
    than against the CR basis itself, since <v>_S generally needs
    genuine facet quadrature -- there is no way to isolate a single
    facet's average from a CR-basis-weighted integral without solving a
    (dense, in the interior) system first.
    """
    domain = V.mesh
    tdim = domain.topology.dim
    fdim = tdim - 1

    domain.topology.create_connectivity(fdim, tdim)
    domain.topology.create_connectivity(tdim, fdim)
    num_facets = domain.topology.index_map(fdim).size_local
    facets = np.arange(num_facets, dtype=np.int32)

    facet_mesh, facet_emap = mesh.create_submesh(domain, fdim, facets)[:2]
    Vbar = fem.functionspace(facet_mesh, ("Discontinuous Lagrange", 0))
    wh = ufl.TestFunction(Vbar)

    # Facet integral of v, and of 1 (i.e. the facet measure), against
    # the facet-submesh DG0 test function -- exterior facets need no
    # restriction, interior ones need a one-sided restriction on both
    # v (defined via the parent mesh) and wh (defined on the facet
    # submesh) for the form compiler, even though v is single-valued.
    L = v * wh * ufl.ds(domain=domain, metadata=QUADRATURE_METADATA) + v("+") * wh("+") * ufl.dS(domain=domain, metadata=QUADRATURE_METADATA)
    b = fem.assemble_vector(fem.form(L, entity_maps=[facet_emap]))
    Lm = 1.0 * wh * ufl.ds(domain=domain, metadata=QUADRATURE_METADATA) + 1.0 * wh("+") * ufl.dS(domain=domain, metadata=QUADRATURE_METADATA)
    bm = fem.assemble_vector(fem.form(Lm, entity_maps=[facet_emap]))
    facet_avg = b.array / bm.array

    # Map facet-submesh dof -> global facet index -> CR dof. The facet
    # submesh was built from `facets = arange(num_facets)`, so submesh
    # cell i is exactly global facet i; and CR local dof i sits on the
    # facet opposite local vertex i, the same local numbering the mesh
    # topology uses for cell-facet connectivity (as in `node_average`).
    c2f = domain.topology.connectivity(tdim, fdim)
    num_cells = domain.topology.index_map(tdim).size_local
    c2f_array = c2f.array.reshape(num_cells, tdim + 1)
    submesh_dofs = Vbar.dofmap.list[:, 0]
    cr_dofs = V.dofmap.list

    vh = fem.Function(V)
    vh.x.array[cr_dofs.ravel()] = facet_avg[submesh_dofs[c2f_array.ravel()]]
    return vh


def rt_interpolant(y, Q):
    r"""Canonical Raviart-Thomas quasi-interpolant Pi^{rt}_h y.

    Returns the degree-1 (lowest-order) RT fem.Function

        Pi^{rt}_h y := sum_S <y.n_S>_S psi_S

    with <y.n_S>_S := |S|^{-1} int_S y.n_S ds the facet-normal average,
    matching the paper's definition.

    Unlike the CR case, basix's own `interpolate` on the RT space
    already implements this operator: its dof functionals are genuine
    facet-normal moments int_S y.n_S ds (not point evaluations), and
    the average-vs-integral normalization is exactly cancelled by the
    corresponding rescaling of the dual basis, so the two conventions
    represent the same function. This wrapper exists so call sites
    name the operator they mean and don't reach for the generic L2
    projection `project(y, Q)` instead, which does *not* satisfy the
    commuting property div(Pi^{rt}_h y) = Pi_h(div y) (eq. 2.7) that
    the div-based dual quantities in `poisson.py` rely on.
    """
    yh = fem.Function(Q)
    yh.interpolate(fem.Expression(y, Q.element.interpolation_points))
    return yh


def node_average(uh, uD=None):
    """Node-averaging interpolant of a Crouzeix-Raviart function.

    Given a degree-1 Crouzeix-Raviart fem.Function `uh`, returns a
    fem.Function in the continuous Lagrange P1 space on the same mesh
    whose value at each vertex is the average, over all cells sharing
    that vertex, of the affine extension of uh|_cell to the vertex.

    The average does not preserve Dirichlet data: at a boundary vertex
    it mixes in interior CR dofs. If `uD` is given (a UFL expression of
    the spatial coordinate, *not* a discrete CR function, which has no
    single value at a vertex), the boundary vertex values are instead
    set to uD evaluated there, so the result equals uD exactly at every
    boundary vertex (and its P1 interpolant along the boundary).
    """
    V_cr = uh.function_space
    basix_element = V_cr.element.basix_element
    if basix_element.family != basix.ElementFamily.CR or basix_element.degree != 1:
        raise NotImplementedError("node_average only supports degree-1 Crouzeix-Raviart input")

    domain = V_cr.mesh
    d = domain.topology.dim

    V_p1 = fem.functionspace(domain, ("Lagrange", 1))

    # Local dof i of V_cr sits on the facet opposite local vertex i, and
    # local dof i of V_p1 sits at local vertex i -- both dofmaps share the
    # mesh's local cell-vertex numbering, so the two local index sets line
    # up cell by cell without needing the vertex indices themselves.
    cr_dofs = V_cr.dofmap.list
    p1_dofs = V_p1.dofmap.list

    c = uh.x.array[cr_dofs]
    a = c.sum(axis=1, keepdims=True) - d * c

    num_dofs_p1 = V_p1.dofmap.index_map.size_local + V_p1.dofmap.index_map.num_ghosts
    total = np.zeros(num_dofs_p1)
    count = np.zeros(num_dofs_p1)
    np.add.at(total, p1_dofs.ravel(), a.ravel())
    np.add.at(count, p1_dofs.ravel(), 1.0)

    u_avg = fem.Function(V_p1)
    u_avg.x.array[:] = total / count

    if uD is not None:
        fdim = d - 1
        domain.topology.create_connectivity(fdim, d)
        boundary_facets = mesh.exterior_facet_indices(domain.topology)
        bdofs = fem.locate_dofs_topological(V_p1, fdim, boundary_facets)

        # P1 interpolation points are the cell vertices, so this is
        # point evaluation of uD at each mesh vertex.
        uD_p1 = fem.Function(V_p1)
        uD_p1.interpolate(fem.Expression(uD, V_p1.element.interpolation_points))
        u_avg.x.array[bdofs] = uD_p1.x.array[bdofs]
        u_avg.x.scatter_forward()

    return u_avg


def clip_to_obstacles(uh, chi, xi):
    """Pointwise clip `uh` into the box constraint [chi, xi].

    Returns a new fem.Function, in the same space as `uh`, equal at every
    dof to min(max(uh, chi), xi). `chi` and `xi` may be any UFL expression
    (e.g. a fem.Constant or a function of the spatial coordinate); they
    are interpolated onto uh's function space before the comparison.

    Useful after node_average: averaging a Crouzeix-Raviart solution onto
    continuous P1 does not preserve chi <= uh <= xi in general, so this
    restores admissibility.
    """
    V = uh.function_space

    chi_h = fem.Function(V)
    chi_h.interpolate(fem.Expression(chi, V.element.interpolation_points))
    xi_h = fem.Function(V)
    xi_h.interpolate(fem.Expression(xi, V.element.interpolation_points))

    clipped = fem.Function(V)
    clipped.x.array[:] = np.minimum(np.maximum(uh.x.array, chi_h.x.array), xi_h.x.array)

    return clipped
