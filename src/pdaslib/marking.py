"""
    This module implements the Doerfler (bulk-chasing) marking strategy
    for adaptive mesh refinement.

    mark_dorfler follows the same call signature and return convention as
    dolfinx.mesh.mark_maximum(marker, theta, comm) -- an array of
    nonnegative cell-wise indicators, a marking parameter in (0, 1], and
    an MPI communicator, returning the int32 indices of the marked cells
    -- so the two strategies are interchangeable at the call site.
"""

import numpy as np
from mpi4py import MPI


def mark_dorfler(marker, theta, comm):
    """Doerfler (bulk-chasing) marking strategy.

    Given nonnegative cell-wise error indicators eta_T = marker[T],
    returns the indices of the smallest set of cells carrying a
    theta-fraction of the total, i.e. the smallest set `marked` with

        sum_{T in marked} eta_T^2 >= theta^2 * sum_T eta_T^2,

    obtained greedily by marking cells in decreasing order of eta_T until
    the bound is reached.

    Arguments:
    marker - array of nonnegative cell-wise error indicators (eta_T)
    theta  - marking parameter in (0, 1]
    comm   - MPI communicator, used to make the total sum of squares
             (and hence the marking bound) consistent across processes;
             matches mark_maximum's signature. Selection itself is
             computed from the process-local `marker` values, exactly
             as mark_maximum thresholds process-locally against a
             globally reduced value.

    Returns:
    marked - int32 array of marked (process-local) cell indices
    """
    marker = np.asarray(marker)

    local_sum_squares = np.sum(marker**2)
    total_sum_squares = comm.allreduce(local_sum_squares, op=MPI.SUM)
    bound_squared = theta**2 * total_sum_squares

    permutation = np.argsort(-marker)
    cumulative_squared = np.cumsum(marker[permutation] ** 2)
    num_marked = np.searchsorted(cumulative_squared, bound_squared) + 1
    num_marked = min(num_marked, marker.size)

    return np.sort(permutation[:num_marked]).astype(np.int32)


def prolong_cellwise(values, refined_mesh, parent_cell):
    """Prolongates cell-wise data (e.g. a DG0 coefficient array, or
    DoubleObstaclePoisson.active_set) from a mesh to its refinement by
    copying each parent cell's value to all of its children.

    Arguments:
    values       - array with one entry per cell of the coarse mesh
    refined_mesh - the mesh returned by dolfinx.mesh.refine
    parent_cell  - the parent-cell array returned alongside it

    Returns:
    array with one entry per (process-local) cell of refined_mesh

    dolfinx reorders the cells of the refined mesh after creating it,
    while parent_cell is indexed by the pre-reordering cell index; the
    refined mesh's original_cell_index maps one to the other, so
    values[parent_cell] alone would assign values to the wrong cells.
    """
    tdim = refined_mesh.topology.dim
    num_cells = refined_mesh.topology.index_map(tdim).size_local
    original = np.asarray(refined_mesh.topology.original_cell_index)[:num_cells]
    return np.asarray(values)[np.asarray(parent_cell)[original]]
