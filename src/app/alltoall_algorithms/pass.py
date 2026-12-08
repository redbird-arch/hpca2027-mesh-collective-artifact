"""Insertion-ordered deterministic P2P AllToAll.

Every ordered source/destination pair owns one independent shard carrying
``ceil(data_bits / participants**2)`` bits.  Pairs are appended to the task
graph by decreasing path length, with source and destination IDs providing
stable ties.

On a healthy mesh every task leaves ``path=None``, so common lowering uses one
ordinary XY-routed P2P.  On a 4x4 mesh with one failed physical link or one
failed node, Pass uses explicit solver-certified deterministic mesh rules.
The rules are classified by rotation/reflection into four physical-link and
three node classes.  A logical pair may be split into rational route chunks,
but no solver, graph search, or fault-routing fallback is used at runtime.

Unlike ``direct.py``, Pass does not assign packet priorities: every task keeps
``order=0`` and has no dependencies.  Explicit fault paths force bypass so
each route chunk remains one cut-through P2P.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Mapping, Sequence


file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, "../"))
sys.path.append(os.path.join(file_path, "../../"))

from description import TaskGraph
from topology.mesh2d import Mesh2D
from alltoall_algorithms.faults import (
    UnsupportedTopologyError,
    alive_nodes,
    independent_failed_edges,
    validate_single_fault,
)
from alltoall_algorithms.model import Pair, alltoall_pair_bits


Edge = tuple[int, int]
NodePath = tuple[int, ...]
RuleChunk = tuple[int, int, NodePath]


@dataclass(frozen=True)
class PassPath:
    """One rational part of a logical ordered-pair transfer."""

    fraction: Fraction
    edges: tuple[Edge, ...]


_CANONICAL_REPRESENTATIVES: dict[str, tuple[str, int | tuple[int, int]]] = {
    "link_boundary_outer": ("link", (0, 1)),
    "link_boundary_middle": ("link", (1, 2)),
    "link_interior_outer": ("link", (4, 5)),
    "link_interior_middle": ("link", (5, 6)),
    "node_corner": ("node", 0),
    "node_boundary": ("node", 1),
    "node_interior": ("node", 5),
}


def _node(row: int, col: int) -> int:
    return row * 4 + col


def _coordinate(node: int) -> tuple[int, int]:
    return divmod(node, 4)


def _segment(src: int, dst: int) -> NodePath:
    src_row, src_col = _coordinate(src)
    dst_row, dst_col = _coordinate(dst)
    if src_row == dst_row:
        step = 1 if dst_col > src_col else -1
        return tuple(
            _node(src_row, col)
            for col in range(src_col, dst_col + step, step)
        )
    if src_col == dst_col:
        step = 1 if dst_row > src_row else -1
        return tuple(
            _node(row, src_col)
            for row in range(src_row, dst_row + step, step)
        )
    raise ValueError(f"non-axis-aligned segment {src}->{dst}")


def _join(points: Sequence[int]) -> NodePath:
    path: list[int] = []
    for src, dst in zip(points, points[1:]):
        segment = _segment(src, dst)
        path.extend(segment if not path else segment[1:])
    return tuple(path)


def _xy_path(src: int, dst: int) -> NodePath:
    src_row, _src_col = _coordinate(src)
    _dst_row, dst_col = _coordinate(dst)
    return _join((src, _node(src_row, dst_col), dst))


def _row_path(src: int, dst: int, row: int) -> NodePath:
    _src_row, src_col = _coordinate(src)
    _dst_row, dst_col = _coordinate(dst)
    return _join(
        (
            src,
            _node(row, src_col),
            _node(row, dst_col),
            dst,
        )
    )


def _path_edges(path: Sequence[int]) -> tuple[Edge, ...]:
    return tuple(zip(path, path[1:]))


def _fault_class(mesh: Mesh2D) -> str:
    if mesh.failed_nodes:
        failed = next(iter(mesh.failed_nodes))
        row, col = mesh.idx_to_coord(failed)
        row_boundary = row in (0, mesh.rows - 1)
        col_boundary = col in (0, mesh.cols - 1)
        if row_boundary and col_boundary:
            return "node_corner"
        if row_boundary or col_boundary:
            return "node_boundary"
        return "node_interior"

    failed_edges = independent_failed_edges(mesh)
    if len(failed_edges) != 1:
        raise UnsupportedTopologyError(
            "Pass requires exactly one failed physical link"
        )
    src, dst = next(iter(failed_edges))
    src_row, src_col = mesh.idx_to_coord(src)
    dst_row, dst_col = mesh.idx_to_coord(dst)
    if src_row == dst_row:
        line_index = src_row
        cut_index = min(src_col, dst_col)
        line_extent = mesh.rows
        cut_extent = mesh.cols - 1
    else:
        line_index = src_col
        cut_index = min(src_row, dst_row)
        line_extent = mesh.cols
        cut_extent = mesh.rows - 1
    line_kind = (
        "boundary"
        if line_index in (0, line_extent - 1)
        else "interior"
    )
    cut_kind = (
        "outer"
        if cut_index in (0, cut_extent - 1)
        else "middle"
    )
    return f"link_{line_kind}_{cut_kind}"


def _symmetry_maps(
    mesh: Mesh2D,
    fault_class: str,
) -> tuple[dict[int, int], dict[int, int]]:
    """Map one actual 4x4 fault to its canonical representative."""
    representative_kind, representative = _CANONICAL_REPRESENTATIVES[
        fault_class
    ]

    transforms = (
        lambda row, col: (row, col),
        lambda row, col: (row, 3 - col),
        lambda row, col: (3 - row, col),
        lambda row, col: (3 - row, 3 - col),
        lambda row, col: (col, row),
        lambda row, col: (col, 3 - row),
        lambda row, col: (3 - col, row),
        lambda row, col: (3 - col, 3 - row),
    )

    if representative_kind == "node":
        actual_fault: int | frozenset[int] = next(iter(mesh.failed_nodes))
        canonical_fault: int | frozenset[int] = int(representative)
    else:
        actual_fault = frozenset(next(iter(independent_failed_edges(mesh))))
        canonical_fault = frozenset(representative)

    for transform in transforms:
        forward = {}
        for node in range(16):
            row, col = mesh.idx_to_coord(node)
            mapped_row, mapped_col = transform(row, col)
            forward[node] = _node(mapped_row, mapped_col)
        mapped_fault = (
            forward[actual_fault]
            if isinstance(actual_fault, int)
            else frozenset(forward[node] for node in actual_fault)
        )
        if mapped_fault == canonical_fault:
            inverse = {canonical: actual for actual, canonical in forward.items()}
            return forward, inverse
    raise AssertionError(
        f"no 4x4 symmetry maps {actual_fault} to {canonical_fault}"
    )


def _middle_link_rules(
    failed_edge: tuple[int, int],
    nodes: Sequence[int],
) -> dict[Pair, tuple[RuleChunk, ...]]:
    """Equal-split traffic whose canonical XY path uses a middle-cut fault."""
    failed = frozenset(failed_edge)
    failed_row = _coordinate(failed_edge[0])[0]
    alternate_rows = tuple(row for row in range(4) if row != failed_row)
    result = {}
    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            xy = _xy_path(src, dst)
            if any(
                frozenset(edge) == failed
                for edge in zip(xy, xy[1:])
            ):
                result[src, dst] = tuple(
                    (1, len(alternate_rows), _row_path(src, dst, row))
                    for row in alternate_rows
                )
    return result


# The non-middle canonical transformations below are compact offline
# certificates generated by pass_solver_validate.py.  Every omitted pair uses
# canonical XY.  Each entry is ``(numerator, denominator, node_path)``.
_CANONICAL_RULE_OVERRIDES: dict[
    str,
    dict[Pair, tuple[RuleChunk, ...]],
] = {
    "link_boundary_outer": {
        (0, 1): ((1, 1, (0, 4, 5, 1)),),
        (0, 2): ((1, 1, (0, 4, 5, 6, 2)),),
        (0, 3): ((1, 1, (0, 4, 5, 6, 7, 3)),),
        (0, 5): ((1, 1, (0, 4, 5)),),
        (0, 6): ((1, 1, (0, 4, 5, 6)),),
        (0, 7): ((1, 1, (0, 4, 5, 6, 7)),),
        (0, 9): ((1, 1, (0, 4, 8, 9)),),
        (0, 10): ((1, 1, (0, 4, 8, 9, 10)),),
        (0, 11): ((1, 1, (0, 4, 8, 9, 10, 11)),),
        (0, 13): ((1, 1, (0, 4, 8, 12, 13)),),
        (0, 14): ((1, 1, (0, 4, 8, 12, 13, 14)),),
        (0, 15): ((1, 1, (0, 4, 8, 12, 13, 14, 15)),),
        (1, 0): ((1, 1, (1, 5, 4, 0)),),
        (1, 4): ((1, 1, (1, 5, 4)),),
        (1, 8): ((1, 1, (1, 5, 9, 8)),),
        (1, 12): ((1, 1, (1, 5, 9, 13, 12)),),
        (2, 0): ((1, 1, (2, 6, 5, 4, 0)),),
        (2, 4): ((1, 1, (2, 1, 5, 4)),),
        (2, 8): ((1, 1, (2, 1, 5, 9, 8)),),
        (2, 12): ((1, 1, (2, 6, 10, 14, 13, 12)),),
        (3, 0): ((1, 1, (3, 7, 6, 5, 4, 0)),),
        (3, 4): ((1, 1, (3, 2, 1, 5, 4)),),
        (3, 8): ((1, 1, (3, 7, 11, 10, 9, 8)),),
        (3, 12): ((1, 1, (3, 7, 11, 15, 14, 13, 12)),),
        (4, 2): ((1, 1, (4, 5, 1, 2)),),
        (4, 3): ((1, 1, (4, 5, 1, 2, 3)),),
        (4, 9): ((1, 1, (4, 8, 9)),),
        (4, 13): ((1, 1, (4, 8, 12, 13)),),
        (5, 2): ((1, 1, (5, 1, 2)),),
        (5, 3): ((1, 1, (5, 1, 2, 3)),),
        (6, 1): ((1, 1, (6, 2, 1)),),
        (6, 8): ((1, 1, (6, 10, 9, 8)),),
        (7, 12): ((1, 1, (7, 6, 5, 9, 13, 12)),),
        (9, 2): ((1, 1, (9, 5, 1, 2)),),
        (9, 3): ((1, 1, (9, 5, 1, 2, 3)),),
        (10, 1): ((1, 1, (10, 6, 2, 1)),),
        (11, 1): ((1, 1, (11, 7, 3, 2, 1)),),
        (12, 3): ((1, 1, (12, 13, 9, 5, 1, 2, 3)),),
        (13, 2): ((1, 1, (13, 9, 5, 1, 2)),),
        (14, 1): ((1, 1, (14, 10, 6, 2, 1)),),
        (15, 1): ((1, 1, (15, 11, 7, 3, 2, 1)),),
    },
    "link_interior_outer": {
        (0, 6): ((1, 1, (0, 1, 5, 6)),),
        (0, 7): ((1, 1, (0, 1, 5, 6, 7)),),
        (0, 9): ((1, 1, (0, 4, 8, 9)),),
        (0, 13): ((1, 1, (0, 4, 8, 12, 13)),),
        (1, 7): ((1, 1, (1, 5, 6, 7)),),
        (1, 10): ((1, 1, (1, 5, 6, 10)),),
        (2, 8): ((1, 1, (2, 6, 10, 9, 8)),),
        (2, 12): ((1, 1, (2, 6, 10, 14, 13, 12)),),
        (4, 1): ((1, 1, (4, 0, 1)),),
        (4, 2): ((1, 1, (4, 0, 1, 2)),),
        (4, 3): ((1, 1, (4, 0, 1, 2, 3)),),
        (4, 5): ((1, 1, (4, 0, 1, 5)),),
        (4, 6): ((1, 1, (4, 0, 1, 2, 6)),),
        (4, 7): ((1, 1, (4, 0, 1, 2, 3, 7)),),
        (4, 9): ((1, 1, (4, 8, 9)),),
        (4, 10): ((1, 1, (4, 8, 9, 10)),),
        (4, 11): ((1, 1, (4, 8, 9, 10, 11)),),
        (4, 13): ((1, 1, (4, 8, 12, 13)),),
        (4, 14): ((1, 1, (4, 8, 12, 13, 14)),),
        (4, 15): ((1, 1, (4, 8, 12, 13, 14, 15)),),
        (5, 0): ((1, 1, (5, 1, 0)),),
        (5, 4): ((1, 1, (5, 1, 0, 4)),),
        (5, 8): ((1, 1, (5, 9, 8)),),
        (5, 12): ((1, 1, (5, 9, 13, 12)),),
        (6, 0): ((1, 1, (6, 5, 1, 0)),),
        (6, 4): ((1, 1, (6, 2, 1, 0, 4)),),
        (6, 8): ((1, 1, (6, 5, 9, 8)),),
        (6, 12): ((1, 1, (6, 5, 9, 13, 12)),),
        (7, 0): ((1, 1, (7, 6, 5, 1, 0)),),
        (7, 4): ((1, 1, (7, 3, 2, 1, 0, 4)),),
        (7, 8): ((1, 1, (7, 11, 10, 9, 8)),),
        (7, 12): ((1, 1, (7, 11, 15, 14, 13, 12)),),
        (9, 6): ((1, 1, (9, 5, 6)),),
        (9, 7): ((1, 1, (9, 5, 6, 7)),),
        (10, 5): ((1, 1, (10, 6, 5)),),
        (11, 5): ((1, 1, (11, 7, 6, 5)),),
        (12, 7): ((1, 1, (12, 13, 9, 5, 6, 7)),),
        (13, 6): ((1, 1, (13, 9, 5, 6)),),
        (14, 5): ((1, 1, (14, 10, 6, 5)),),
        (15, 5): ((1, 1, (15, 11, 7, 6, 5)),),
    },
    "node_corner": {
        (1, 4): ((1, 1, (1, 5, 4)),),
        (1, 8): ((1, 1, (1, 5, 4, 8)),),
        (1, 12): ((1, 1, (1, 5, 9, 13, 12)),),
        (2, 4): ((1, 1, (2, 1, 5, 4)),),
        (2, 8): ((1, 1, (2, 6, 5, 4, 8)),),
        (2, 12): ((1, 1, (2, 6, 10, 14, 13, 12)),),
        (3, 4): ((1, 1, (3, 7, 6, 5, 4)),),
        (3, 8): ((1, 1, (3, 2, 1, 5, 9, 8)),),
        (3, 12): ((1, 1, (3, 7, 11, 15, 14, 13, 12)),),
        (4, 2): ((1, 1, (4, 5, 1, 2)),),
        (4, 3): ((1, 1, (4, 5, 1, 2, 3)),),
        (4, 9): ((1, 1, (4, 8, 9)),),
        (4, 11): ((1, 1, (4, 8, 9, 10, 11)),),
        (4, 13): ((1, 1, (4, 8, 12, 13)),),
        (4, 14): ((1, 1, (4, 8, 12, 13, 14)),),
        (5, 2): ((1, 1, (5, 1, 2)),),
        (6, 1): ((1, 1, (6, 2, 1)),),
        (7, 1): ((1, 1, (7, 3, 2, 1)),),
        (8, 1): ((1, 1, (8, 4, 5, 1)),),
        (8, 2): ((1, 1, (8, 4, 5, 6, 2)),),
        (8, 7): ((1, 1, (8, 4, 5, 6, 7)),),
        (9, 2): ((1, 1, (9, 5, 1, 2)),),
        (12, 1): ((1, 1, (12, 8, 4, 5, 1)),),
        (12, 3): ((1, 1, (12, 8, 4, 5, 6, 7, 3)),),
        (12, 5): ((1, 1, (12, 8, 4, 5)),),
        (13, 2): ((1, 1, (13, 9, 5, 1, 2)),),
        (13, 3): ((1, 1, (13, 9, 5, 1, 2, 3)),),
        (14, 1): ((1, 1, (14, 10, 6, 2, 1)),),
        (15, 1): ((1, 1, (15, 11, 7, 3, 2, 1)),),
    },
    "node_boundary": {
        (0, 2): (
            (1, 3, (0, 4, 5, 6, 2)),
            (1, 3, (0, 4, 8, 9, 10, 6, 2)),
            (1, 3, (0, 4, 8, 12, 13, 14, 10, 6, 2)),
        ),
        (0, 3): ((1, 1, (0, 4, 5, 6, 7, 3)),),
        (0, 5): ((1, 1, (0, 4, 5)),),
        (0, 6): ((1, 1, (0, 4, 5, 6)),),
        (0, 7): (
            (1, 3, (0, 4, 5, 6, 7)),
            (1, 3, (0, 4, 8, 9, 10, 11, 7)),
            (1, 3, (0, 4, 8, 12, 13, 14, 15, 11, 7)),
        ),
        (0, 9): ((1, 1, (0, 4, 5, 9)),),
        (0, 10): ((1, 1, (0, 4, 8, 9, 10)),),
        (0, 11): ((1, 1, (0, 4, 8, 9, 10, 11)),),
        (0, 13): ((1, 1, (0, 4, 5, 9, 13)),),
        (0, 14): ((1, 1, (0, 4, 8, 12, 13, 14)),),
        (0, 15): ((1, 1, (0, 4, 8, 12, 13, 14, 15)),),
        (2, 0): (
            (1, 3, (2, 6, 5, 4, 0)),
            (2, 3, (2, 6, 10, 9, 8, 4, 0)),
        ),
        (2, 4): ((1, 1, (2, 6, 5, 4)),),
        (2, 5): (
            (1, 3, (2, 6, 5)),
            (2, 3, (2, 6, 10, 14, 13, 9, 5)),
        ),
        (2, 8): ((1, 1, (2, 6, 10, 9, 8)),),
        (2, 9): ((1, 1, (2, 6, 10, 9)),),
        (2, 12): ((1, 1, (2, 6, 10, 14, 13, 12)),),
        (2, 13): ((1, 1, (2, 6, 10, 14, 13)),),
        (3, 0): ((1, 1, (3, 7, 6, 5, 4, 0)),),
        (3, 4): ((1, 1, (3, 7, 6, 5, 4)),),
        (3, 5): ((1, 1, (3, 7, 6, 5)),),
        (3, 8): ((1, 1, (3, 7, 11, 10, 9, 8)),),
        (3, 9): ((1, 1, (3, 2, 6, 10, 9)),),
        (3, 12): ((1, 1, (3, 7, 11, 15, 14, 13, 12)),),
        (3, 13): (
            (2, 3, (3, 7, 11, 15, 14, 13)),
            (1, 3, (3, 2, 6, 10, 14, 13)),
        ),
    },
    "node_interior": {
        (0, 9): ((1, 1, (0, 4, 8, 9)),),
        (0, 11): (
            (1, 3, (0, 1, 2, 3, 7, 11)),
            (2, 3, (0, 4, 8, 9, 10, 11)),
        ),
        (0, 13): ((1, 1, (0, 4, 8, 12, 13)),),
        (0, 15): (
            (1, 3, (0, 1, 2, 3, 7, 11, 15)),
            (2, 3, (0, 4, 8, 12, 13, 14, 15)),
        ),
        (1, 9): ((1, 1, (1, 0, 4, 8, 9)),),
        (1, 13): ((1, 1, (1, 0, 4, 8, 12, 13)),),
        (2, 9): ((1, 1, (2, 6, 10, 9)),),
        (2, 12): (
            (1, 3, (2, 1, 0, 4, 8, 12)),
            (2, 3, (2, 6, 10, 14, 13, 12)),
        ),
        (2, 13): ((1, 1, (2, 6, 10, 14, 13)),),
        (3, 8): ((1, 1, (3, 7, 11, 10, 9, 8)),),
        (3, 9): ((1, 1, (3, 7, 11, 10, 9)),),
        (3, 12): ((1, 1, (3, 7, 11, 15, 14, 13, 12)),),
        (3, 13): ((1, 1, (3, 7, 11, 15, 14, 13)),),
        (4, 1): ((1, 1, (4, 0, 1)),),
        (4, 2): ((1, 1, (4, 0, 1, 2)),),
        (4, 3): ((1, 1, (4, 0, 1, 2, 3)),),
        (4, 6): ((1, 1, (4, 0, 1, 2, 6)),),
        (4, 7): ((1, 1, (4, 0, 1, 2, 3, 7)),),
        (4, 9): ((1, 1, (4, 8, 9)),),
        (4, 10): ((1, 1, (4, 8, 9, 10)),),
        (4, 11): ((1, 1, (4, 8, 9, 10, 11)),),
        (4, 13): ((1, 1, (4, 8, 9, 13)),),
        (4, 14): ((1, 1, (4, 8, 12, 13, 14)),),
        (4, 15): ((1, 1, (4, 8, 12, 13, 14, 15)),),
        (6, 0): ((1, 1, (6, 2, 1, 0)),),
        (6, 1): ((1, 1, (6, 2, 1)),),
        (6, 4): ((1, 1, (6, 2, 1, 0, 4)),),
        (6, 8): ((1, 1, (6, 10, 9, 8)),),
        (6, 9): ((1, 1, (6, 10, 9)),),
        (6, 12): ((1, 1, (6, 10, 9, 8, 12)),),
        (6, 13): ((1, 1, (6, 10, 14, 13)),),
        (7, 0): ((1, 1, (7, 3, 2, 1, 0)),),
        (7, 1): ((1, 1, (7, 6, 2, 1)),),
        (7, 4): ((1, 1, (7, 3, 2, 1, 0, 4)),),
        (7, 8): ((1, 1, (7, 11, 10, 9, 8)),),
        (7, 9): ((1, 1, (7, 11, 10, 9)),),
        (7, 12): ((1, 1, (7, 11, 15, 14, 13, 12)),),
        (7, 13): ((1, 1, (7, 11, 15, 14, 13)),),
        (8, 1): ((1, 1, (8, 4, 0, 1)),),
        (9, 1): ((1, 1, (9, 8, 4, 0, 1)),),
        (10, 0): (
            (2, 3, (10, 9, 8, 4, 0)),
            (1, 3, (10, 6, 2, 1, 0)),
        ),
        (10, 1): ((1, 1, (10, 6, 2, 1)),),
        (11, 0): ((1, 1, (11, 7, 3, 2, 1, 0)),),
        (11, 1): (
            (2, 3, (11, 7, 3, 2, 1)),
            (1, 3, (11, 10, 6, 2, 1)),
        ),
        (12, 1): ((1, 1, (12, 8, 4, 0, 1)),),
        (13, 1): ((1, 1, (13, 12, 8, 4, 0, 1)),),
        (14, 1): ((1, 1, (14, 10, 6, 2, 1)),),
        (15, 1): ((1, 1, (15, 11, 7, 3, 2, 1)),),
    },
}


def _canonical_rules(
    fault_class: str,
) -> tuple[
    str,
    int | tuple[int, int],
    Mapping[Pair, tuple[RuleChunk, ...]],
]:
    kind, representative = _CANONICAL_REPRESENTATIVES[fault_class]
    if fault_class in {
        "link_boundary_middle",
        "link_interior_middle",
    }:
        assert kind == "link" and isinstance(representative, tuple)
        rules = _middle_link_rules(representative, tuple(range(16)))
    else:
        rules = _CANONICAL_RULE_OVERRIDES[fault_class]
    return kind, representative, rules


def pass_paths(mesh: Mesh2D) -> dict[Pair, tuple[PassPath, ...]]:
    """Return explicit solver-certified routes for one 4x4 single fault."""
    validate_single_fault(mesh)
    if not mesh.has_faults:
        raise ValueError("pass_paths is only needed for a faulted mesh")
    if (mesh.rows, mesh.cols) != (4, 4):
        raise UnsupportedTopologyError(
            "fault-aware Pass rules are currently proven only for a 4x4 mesh"
        )

    fault_class = _fault_class(mesh)
    _kind, _representative, overrides = _canonical_rules(fault_class)
    forward, inverse = _symmetry_maps(mesh, fault_class)
    actual_nodes = alive_nodes(mesh)
    routes = {}
    for actual_src in actual_nodes:
        for actual_dst in actual_nodes:
            if actual_src == actual_dst:
                continue
            canonical_pair = (
                forward[actual_src],
                forward[actual_dst],
            )
            chunks = overrides.get(canonical_pair)
            if chunks is None:
                chunks = ((1, 1, _xy_path(*canonical_pair)),)

            paths = []
            fraction_sum = Fraction(0)
            for numerator, denominator, canonical_path in chunks:
                fraction = Fraction(numerator, denominator)
                actual_path = tuple(
                    inverse[node] for node in canonical_path
                )
                edges = _path_edges(actual_path)
                if not edges or edges[0][0] != actual_src:
                    raise AssertionError(
                        f"invalid Pass path root for {actual_src}->{actual_dst}"
                    )
                if edges[-1][1] != actual_dst:
                    raise AssertionError(
                        f"invalid Pass path destination for "
                        f"{actual_src}->{actual_dst}"
                    )
                for edge in edges:
                    if mesh.get_link(*edge) is None:
                        raise AssertionError(
                            f"Pass {fault_class} rule uses failed edge {edge}"
                        )
                paths.append(PassPath(fraction=fraction, edges=edges))
                fraction_sum += fraction
            if fraction_sum != 1:
                raise AssertionError(
                    f"Pass fractions for {actual_src}->{actual_dst} "
                    f"sum to {fraction_sum}"
                )
            routes[actual_src, actual_dst] = tuple(paths)
    return routes


def pass_fractional_link_loads(
    mesh: Mesh2D,
    paths: Mapping[Pair, Sequence[PassPath]] | None = None,
) -> dict[int, Fraction]:
    """Return normalized rational load on every live directed link."""
    if paths is None:
        paths = pass_paths(mesh)
    loads = {
        link_id: Fraction(0)
        for link_id in mesh.alive_link_ids()
    }
    for chunks in paths.values():
        for chunk in chunks:
            for edge in chunk.edges:
                link_id = mesh.get_link(*edge)
                if link_id is None:
                    raise AssertionError(f"Pass path lost live edge {edge}")
                loads[link_id] += chunk.fraction
    return loads


def pass_pair_order(mesh: Mesh2D) -> tuple[Pair, ...]:
    """Return every ordered pair in deterministic longest-path-first order."""
    nodes = alive_nodes(mesh)
    if mesh.has_faults:
        paths = pass_paths(mesh)
        distances = {
            pair: max(len(path.edges) for path in chunks)
            for pair, chunks in paths.items()
        }
    else:
        distances = {
            (src, dst): mesh.manhattan_distance_by_idx(src, dst)
            for src in nodes
            for dst in nodes
            if src != dst
        }
    return tuple(
        sorted(
            distances,
            key=lambda pair: (
                -distances[pair],
                pair[0],
                pair[1],
            ),
        )
    )


def alltoall_pass(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """Build default-order P2Ps using healthy XY or certified fault paths."""
    participants = len(alive_nodes(mesh))
    if participants <= 0:
        raise ValueError("Pass AllToAll requires at least one participant")

    graph = TaskGraph(mesh)
    if participants == 1:
        if verbose:
            print("  pass: one participant, no P2P tasks")
        return graph

    pair_bits = alltoall_pair_bits(data_bits, participants)
    ordered_pairs = pass_pair_order(mesh)
    if not mesh.has_faults:
        for generation_index, (src, dst) in enumerate(ordered_pairs):
            distance = mesh.manhattan_distance_by_idx(src, dst)
            graph.p2p(
                src,
                dst,
                pair_bits,
                routing="xy",
                name=(
                    f"pass_s{src}_d{dst}_distance{distance}_"
                    f"generation{generation_index}"
                ),
            )
    else:
        paths = pass_paths(mesh)
        route_chunks = []
        for src, dst in ordered_pairs:
            chunks = paths[src, dst]
            exact_bits = [
                pair_bits * chunk.fraction
                for chunk in chunks
            ]
            chunk_bits = [int(bits) for bits in exact_bits]
            remainder = pair_bits - sum(chunk_bits)
            remainder_order = sorted(
                range(len(chunks)),
                key=lambda index: (
                    -(exact_bits[index] - chunk_bits[index]),
                    index,
                ),
            )
            for index in remainder_order[:remainder]:
                chunk_bits[index] += 1
            for chunk_index, (chunk, bits) in enumerate(
                zip(chunks, chunk_bits)
            ):
                if bits == 0:
                    continue
                route_chunks.append(
                    (
                        -len(chunk.edges),
                        src,
                        dst,
                        chunk_index,
                        chunk,
                        bits,
                    )
                )
        route_chunks.sort(key=lambda item: item[:4])
        for generation_index, (
            negative_distance,
            src,
            dst,
            chunk_index,
            chunk,
            bits,
        ) in enumerate(route_chunks):
            graph.p2p(
                src,
                dst,
                bits,
                path=list(chunk.edges),
                routing="xy",
                bypass=True,
                order=0,
                deps=(),
                name=(
                    f"pass_s{src}_d{dst}_chunk{chunk_index}_"
                    f"distance{-negative_distance}_"
                    f"generation{generation_index}"
                ),
            )

    if verbose:
        if mesh.has_faults:
            paths = pass_paths(mesh)
            max_distance = max(
                (
                    len(path.edges)
                    for chunks in paths.values()
                    for path in chunks
                ),
                default=0,
            )
            route_count = sum(len(chunks) for chunks in paths.values())
            route_description = (
                f"routes={route_count}, class={_fault_class(mesh)}, "
                "explicit-bypass"
            )
        else:
            max_distance = max(
                (
                    mesh.manhattan_distance_by_idx(src, dst)
                    for src, dst in ordered_pairs
                ),
                default=0,
            )
            route_description = "implicit-XY"
        print(
            f"  pass: pairs={len(ordered_pairs)}/"
            f"{participants * (participants - 1)}, "
            f"pair={pair_bits} bits, max_distance={max_distance}, "
            f"generation=longest-path-first, order=0, {route_description}"
        )
    return graph


__all__ = [
    "PassPath",
    "alltoall_pass",
    "pass_fractional_link_loads",
    "pass_pair_order",
    "pass_paths",
]
