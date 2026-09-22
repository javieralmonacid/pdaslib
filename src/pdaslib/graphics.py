"""Lightweight VTK export for visualizing pdaslib fields in ParaView.

dolfinx's own dolfinx.io.VTKFile writes a .pvd plus a directory of
per-write, per-process .vtu files -- more than is wanted for a one-off
plot of a single field on a single (serial, COMM_SELF) mesh. output_vtu
instead writes exactly one .vtu file, via meshio.
"""

import meshio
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
