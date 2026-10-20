"""Lightweight VTK export for visualizing pdaslib fields in ParaView.

dolfinx's own dolfinx.io.VTKFile writes a .pvd plus a directory of
per-write, per-process .vtu files -- more than is wanted for a one-off
plot of a single field on a single (serial, COMM_SELF) mesh. output_vtu
instead writes exactly one .vtu file, via meshio.
"""

import meshio
import numpy as np
from dolfinx import fem

from pdaslib.poisson import project

_MESHIO_CELL_TYPE = {
    "triangle": "triangle",
    "tetrahedron": "tetra",
}


def output_vtu(uh, filename, name=None, extra_fields=None):
    """Write the scalar field `uh` to a single .vtu file for ParaView.

    uh is L2-projected onto continuous piecewise-linear (CG1) Lagrange
    elements first: Crouzeix-Raviart functions (dofs at facet midpoints,
    only weakly continuous across cells) aren't vertex-based, so they
    can't be written as vtu point data directly.

    extra_fields, if given, is a dict mapping field name to any UFL
    expression (e.g. a fem.Function, fem.Constant, or a function of the
    spatial coordinate); each is interpolated onto CG1 and included as
    additional point data alongside `uh`.
    """
    domain = uh.function_space.mesh
    cell_name = domain.topology.cell_name()
    if cell_name not in _MESHIO_CELL_TYPE:
        raise NotImplementedError(f"cell type '{cell_name}' not supported")

    P1 = fem.functionspace(domain, ("Lagrange", 1))
    u_p1 = project(uh, P1)

    points = P1.tabulate_dof_coordinates()
    cells = P1.dofmap.list
    field_name = name if name is not None else uh.name

    point_data = {field_name: u_p1.x.array}
    for extra_name, expr in (extra_fields or {}).items():
        expr_p1 = fem.Function(P1)
        expr_p1.interpolate(fem.Expression(expr, P1.element.interpolation_points))
        point_data[extra_name] = expr_p1.x.array

    mesh_io = meshio.Mesh(
        points,
        [(_MESHIO_CELL_TYPE[cell_name], cells)],
        point_data=point_data,
    )
    meshio.write(filename, mesh_io)


def output_vtu_discontinuous(filename, domain, point_fields=None, cell_fields=None):
    """Write fields to a single .vtu file on a cell-wise discontinuous mesh.

    Every cell gets its own copy of its vertices, so piecewise-linear
    fields that jump across facets (Crouzeix-Raviart, Raviart-Thomas, ...)
    are written exactly, with their discontinuities visible in ParaView.

    point_fields maps a name to a scalar or vector UFL expression (e.g. a
    fem.Function, fem.Constant, or a function of the spatial coordinate);
    each is interpolated cell by cell onto discontinuous piecewise-linear
    (DG1) elements. Vectors are padded to 3 components for ParaView.

    cell_fields maps a name to a cell-wise constant (DG0) fem.Function,
    written as cell data.
    """
    cell_name = domain.topology.cell_name()
    if cell_name not in _MESHIO_CELL_TYPE:
        raise NotImplementedError(f"cell type '{cell_name}' not supported")

    DG1 = fem.functionspace(domain, ("DG", 1))
    points = DG1.tabulate_dof_coordinates()
    cells = DG1.dofmap.list

    def interpolate_dg1(expr):
        expr_dg1 = fem.Function(DG1)
        expr_dg1.interpolate(fem.Expression(expr, DG1.element.interpolation_points))
        return expr_dg1.x.array.copy()

    point_data = {}
    for name, expr in (point_fields or {}).items():
        shape = expr.ufl_shape
        if shape == ():
            point_data[name] = interpolate_dg1(expr)
        else:
            components = [interpolate_dg1(expr[i]) for i in range(shape[0])]
            components += [np.zeros_like(components[0])] * (3 - len(components))
            point_data[name] = np.column_stack(components)

    # Cell i of the meshio mesh is cell i of `domain` (rows of the DG1 dofmap)
    cell_data = {}
    for name, func in (cell_fields or {}).items():
        cell_dofs = func.function_space.dofmap.list[:, 0]
        cell_data[name] = [func.x.array[cell_dofs]]

    mesh_io = meshio.Mesh(
        points,
        [(_MESHIO_CELL_TYPE[cell_name], cells)],
        point_data=point_data,
        cell_data=cell_data,
    )
    meshio.write(filename, mesh_io)
