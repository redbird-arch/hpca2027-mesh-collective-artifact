"""Longest-route-first direct P2P AllToAll.

Every surviving source sends one destination-specific shard directly to every
other surviving destination.  A transfer carries
``ceil(data_bits / participants**2)`` bits and follows one explicit
deterministic XY route (or the existing deterministic single-fault detour).

Packets are ranked by decreasing physical route length, then by source and
destination ID.  The rank is encoded in the task ``order`` so longer packets
win local link arbitration without adding dependencies between independent
P2P transfers.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence


file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, "../"))
sys.path.append(os.path.join(file_path, "../../"))

from description import TaskGraph
from topology.mesh2d import Mesh2D
from alltoall_algorithms.faults import (
    alive_nodes,
    fault_aware_edges,
    validate_single_fault,
)
from alltoall_algorithms.model import Pair, alltoall_pair_bits


Edge = tuple[int, int]


def direct_paths(mesh: Mesh2D) -> dict[Pair, list[Edge]]:
    """Return the explicit route used by every ordered survivor pair."""
    validate_single_fault(mesh)
    nodes = alive_nodes(mesh)
    return {
        (src, dst): fault_aware_edges(mesh, src, dst)
        for src in nodes
        for dst in nodes
        if src != dst
    }


def direct_pair_order(
    paths: Mapping[Pair, Sequence[Edge]],
) -> tuple[Pair, ...]:
    """Return pairs in deterministic longest-route-first priority order."""
    return tuple(
        sorted(paths, key=lambda pair: (-len(paths[pair]), pair[0], pair[1]))
    )


def alltoall_direct(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """Build one independent, bypass-enabled P2P task per ordered pair."""
    nodes = alive_nodes(mesh)
    participants = len(nodes)
    if participants <= 0:
        raise ValueError("Direct AllToAll requires a surviving participant")

    graph = TaskGraph(mesh)
    if participants == 1:
        if verbose:
            print("  direct: one participant, no P2P tasks")
        return graph

    pair_bits = alltoall_pair_bits(data_bits, participants)
    paths = direct_paths(mesh)
    ordered_pairs = direct_pair_order(paths)

    for priority, pair in enumerate(ordered_pairs):
        src, dst = pair
        path = paths[pair]
        graph.p2p(
            src,
            dst,
            pair_bits,
            path=list(path),
            routing="xy",
            bypass=True,
            order=priority,
            deps=(),
            name=(
                f"direct_s{src}_d{dst}_"
                f"distance{len(path)}_priority{priority}"
            ),
        )

    if verbose:
        max_distance = max((len(path) for path in paths.values()), default=0)
        print(
            f"  direct: pairs={len(ordered_pairs)}/{participants * (participants - 1)}, "
            f"pair={pair_bits} bits, max_distance={max_distance}, "
            "priority=longest-route-first"
        )

    return graph


__all__ = [
    "alltoall_direct",
    "direct_pair_order",
    "direct_paths",
]
