"""Native BALD AllGather (``build/libbald_backtrack``) producing the same
``BaldScheduleResult`` as ``allgather_algorithms.bald``."""

from __future__ import annotations

import math
from typing import Dict, List

from alltoall_algorithms.bald_native import route_allgather_native
from topology.mesh2d import Mesh2D


def build_bald_allgather_schedule_native(
    mesh: Mesh2D,
    data_bits: int,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    backtrack_iterations: int = 0,
    backtrack_seed: int = 123,
):
    from allgather_algorithms import bald as bald_py

    if data_bits <= 0:
        raise ValueError(f"data_bits must be > 0, got {data_bits}")
    alive = mesh.alive_card_ids()
    if len(alive) < 2:
        raise ValueError("BALD AllGather requires at least two surviving mesh nodes")
    chunk_bits = max(1, math.ceil(data_bits / len(alive)))
    raw_edges, stats, stats_info, link_id_by_pair = route_allgather_native(
        mesh, chunk_bits, alpha=alpha, beta=beta, gamma=gamma,
        backtrack_iterations=backtrack_iterations, backtrack_seed=backtrack_seed,
    )
    edges: List[bald_py._TreeEdge] = []
    for step, (tag, parent, child, depth) in enumerate(raw_edges):
        link = (parent, child)
        edges.append(bald_py._TreeEdge(
            tag=tag, source=tag, parent=parent, child=child, link=link,
            link_id=link_id_by_pair[link], depth=depth, alloc_step=step,
        ))
    trees: Dict[int, Dict[int, List[int]]] = bald_py._trees_from_edges(edges)
    bald_py._validate_allgather_trees(mesh, trees)
    scheduled_edges = bald_py._schedule_tree_edges(edges)
    return bald_py.BaldScheduleResult(
        chunk_bits=chunk_bits,
        max_link_count=int(stats.max_count),
        total_link_load=float(stats.total_load),
        trees=trees,
        scheduled_edges=scheduled_edges,
        backtrack_stats=stats_info,
    )
