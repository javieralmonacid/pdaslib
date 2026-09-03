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
from dolfinx import fem


def node_average(uh):
    """Node-averaging interpolant of a Crouzeix-Raviart function.

    Given a degree-1 Crouzeix-Raviart fem.Function `uh`, returns a
    fem.Function in the continuous Lagrange P1 space on the same mesh
    whose value at each vertex is the average, over all cells sharing
    that vertex, of the affine extension of uh|_cell to the vertex.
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
