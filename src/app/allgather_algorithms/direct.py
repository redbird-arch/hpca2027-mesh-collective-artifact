"""Direct multicast AllGather for a complete rectangular 2D mesh.

Every node owns one AllGather shard and splits it losslessly between two
multicasts: the first part uses an XY tree and the second uses a YX tree.
Sources whose farthest destination is more hops away are inserted first;
equal-length broadcasts are ordered by source node ID.

The source multicasts have no dependencies on one another.  Dependencies
needed to forward a shard part through its multicast tree are added by the
TaskGraph lowering step.  Passing ``split_xy_yx=False`` retains the original
single full-shard XY multicast as an explicit opt-out.
"""

from __future__ import annotations

import math
import os
import sys


file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(file_path, "../../app/"))
sys.path.insert(0, os.path.join(file_path, "../topology/"))

from mesh2d import Mesh2D  # noqa: E402
from description import TaskGraph  # noqa: E402
from description.routing import xy_tree  # noqa: E402


def _validate_inputs(mesh: Mesh2D, data_bits: int) -> None:
    if mesh.rows <= 0 or mesh.cols <= 0:
        raise ValueError(
            f"Direct requires positive mesh dimensions, got "
            f"{mesh.rows}x{mesh.cols}"
        )
    if data_bits <= 0:
        raise ValueError(f"data_bits must be positive, got {data_bits}")
    if getattr(mesh, "has_faults", False):
        raise ValueError("Direct currently supports complete 2D meshes only")


def _max_xy_distance(mesh: Mesh2D, source: int) -> int:
    source_row, source_col = mesh.idx_to_coord(source)
    return max(
        abs(source_row - row) + abs(source_col - col)
        for row in range(mesh.rows)
        for col in range(mesh.cols)
    )


def direct_source_order(mesh: Mesh2D) -> tuple[int, ...]:
    """Return sources in longest-broadcast-first generation order."""
    if mesh.rows <= 0 or mesh.cols <= 0:
        raise ValueError(
            f"Direct requires positive mesh dimensions, got "
            f"{mesh.rows}x{mesh.cols}"
        )
    if getattr(mesh, "has_faults", False):
        raise ValueError("Direct currently supports complete 2D meshes only")

    return tuple(
        sorted(
            range(mesh.num_cards),
            key=lambda source: (-_max_xy_distance(mesh, source), source),
        )
    )


def _yx_path(
    mesh: Mesh2D,
    source: int,
    destination: int,
) -> list[tuple[int, int]]:
    """Return a vertical-first, horizontal-second path as card edges."""
    if source == destination:
        return []

    row, col = mesh.idx_to_coord(source)
    destination_row, destination_col = mesh.idx_to_coord(destination)
    edges: list[tuple[int, int]] = []

    while row != destination_row:
        next_row = row + (1 if destination_row > row else -1)
        current = mesh.coord_to_idx(row, col)
        next_node = mesh.coord_to_idx(next_row, col)
        edges.append((current, next_node))
        row = next_row

    while col != destination_col:
        next_col = col + (1 if destination_col > col else -1)
        current = mesh.coord_to_idx(row, col)
        next_node = mesh.coord_to_idx(row, next_col)
        edges.append((current, next_node))
        col = next_col

    return edges


def _yx_tree(
    mesh: Mesh2D,
    source: int,
    destinations: list[int],
) -> list[tuple[int, int]]:
    """Return the deterministic union of YX paths from ``source``."""
    tree: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for destination in destinations:
        for edge in _yx_path(mesh, source, destination):
            if edge not in seen:
                seen.add(edge)
                tree.append(edge)
    return tree


def _validate_broadcast_tree(
    mesh: Mesh2D,
    source: int,
    tree: list[tuple[int, int]],
    routing: str,
) -> None:
    expected_edges = mesh.num_cards - 1
    if len(tree) != expected_edges or len(set(tree)) != expected_edges:
        raise ValueError(
            f"Direct source {source} {routing} tree must contain "
            f"{expected_edges} "
            f"unique edges, got {len(tree)}"
        )

    children: dict[int, list[int]] = {}
    parent_count: dict[int, int] = {}
    for src, dst in tree:
        if mesh.get_link(src, dst) is None:
            raise ValueError(
                f"Direct source {source} {routing} tree uses non-mesh link "
                f"{src}->{dst}"
            )
        children.setdefault(src, []).append(dst)
        parent_count[dst] = parent_count.get(dst, 0) + 1

    expected_children = set(range(mesh.num_cards)) - {source}
    if set(parent_count) != expected_children:
        raise ValueError(
            f"Direct source {source} {routing} tree does not cover every "
            f"destination"
        )
    duplicate_parents = sorted(
        node for node, count in parent_count.items() if count != 1
    )
    if duplicate_parents:
        raise ValueError(
            f"Direct source {source} {routing} tree has invalid parent "
            f"counts for "
            f"{duplicate_parents}"
        )

    reached = {source}
    frontier = [source]
    while frontier:
        node = frontier.pop()
        for child in children.get(node, ()):
            if child not in reached:
                reached.add(child)
                frontier.append(child)
    if reached != set(range(mesh.num_cards)):
        missing = sorted(set(range(mesh.num_cards)) - reached)
        raise ValueError(
            f"Direct source {source} {routing} tree cannot reach nodes "
            f"{missing}"
        )


def allgather_direct(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
    split_xy_yx: bool = True,
) -> TaskGraph:
    """Build dependency-free direct multicasts for every source node.

    By default, an XY multicast carries ``ceil(shard/2)`` bits and, when
    non-empty, a YX multicast carries ``floor(shard/2)`` bits.  Set
    ``split_xy_yx=False`` to emit one full-shard XY multicast instead.
    """
    _validate_inputs(mesh, data_bits)
    graph = TaskGraph(mesh)

    if mesh.num_cards == 1:
        if verbose:
            print("Direct: 1x1 mesh, no communication tasks")
        return graph

    per_node_bits = math.ceil(data_bits / mesh.num_cards)
    source_order = direct_source_order(mesh)

    for source in source_order:
        destinations = [
            node for node in range(mesh.num_cards) if node != source
        ]
        max_hops = _max_xy_distance(mesh, source)
        if split_xy_yx:
            routes = (
                ("xy", math.ceil(per_node_bits / 2), xy_tree),
                ("yx", per_node_bits // 2, _yx_tree),
            )
        else:
            routes = (("xy", per_node_bits, xy_tree),)

        for routing, part_bits, tree_builder in routes:
            if part_bits == 0:
                continue
            tree = tree_builder(mesh, source, destinations)
            _validate_broadcast_tree(mesh, source, tree, routing.upper())
            graph.multicast(
                src=source,
                dsts=destinations,
                bits=part_bits,
                tree=tree,
                # The explicit tree determines the actual route.  TaskGraph's
                # routing field remains "xy" because it is only consulted
                # when no explicit tree is supplied.
                routing="xy",
                bypass=True,
                deps=(),
                name=(
                    f"direct_{routing}_source_{source}_"
                    f"max_hops_{max_hops}"
                ),
            )

    if verbose:
        print(
            f"Direct: {mesh.rows}x{mesh.cols}, "
            f"{len(graph.tasks)} multicast tasks "
            f"({'split XY/YX' if split_xy_yx else 'XY'}), "
            f"{per_node_bits} bits/source, source order={list(source_order)}"
        )

    return graph


__all__ = ["allgather_direct", "direct_source_order"]
