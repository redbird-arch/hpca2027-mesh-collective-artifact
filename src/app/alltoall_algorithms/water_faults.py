"""Cached offline routes for the Water planner.

Four deterministic source trees provide complete routes on the selected live
component. Two trees prefer short routes; two penalize previously used tree
edges to expose alternative internal corridors. There is no graph search in
the per-matrix allocation loop and at most four retained routes per pair.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import heapq
import time
from typing import Mapping

from topology.mesh2d import Mesh2D

Edge = tuple[int, int]
Path = tuple[Edge, ...]
Pair = tuple[int, int]


@dataclass(frozen=True)
class FaultRoutes:
    rows: int
    cols: int
    participants: tuple[int, ...]
    excluded_nodes: tuple[int, ...]
    edges: tuple[Edge, ...]
    paths: Mapping[Pair, tuple[Path, ...]]
    moves: Mapping[Pair, tuple[tuple[Path, frozenset[Edge], frozenset[Edge]], ...]]
    build_us: float


def fault_key(mesh: Mesh2D) -> tuple:
    # Actual live resources, including node-induced failures, define identity.
    return (mesh.rows, mesh.cols, tuple(mesh.alive_card_ids()),
            tuple(sorted((link.src_card, link.dst_card) for link in mesh.alive_links())))


def prepare_fault_routes(mesh: Mesh2D) -> tuple[FaultRoutes, bool]:
    """Return offline data and whether this configuration was already cached."""
    before = _prepare.cache_info().hits
    context = _prepare(*fault_key(mesh))
    return context, _prepare.cache_info().hits > before


def clear_fault_route_cache() -> None:
    _prepare.cache_clear()


def participant_mesh(mesh: Mesh2D, context: FaultRoutes) -> Mesh2D:
    """Demand normalization view; retains the physical mesh's node IDs."""
    if not context.excluded_nodes:
        return mesh
    from alltoall_algorithms.faults import independent_failed_edges
    return Mesh2D(
        mesh.rows, mesh.cols, mesh.link_latency, mesh.link_bandwidth,
        mesh.latency_hidden, mesh.compute_resources_per_card,
        mesh.memory_nodes_per_card,
        failed_nodes=set(mesh.failed_nodes) | set(context.excluded_nodes),
        failed_edges=independent_failed_edges(mesh),
    )


def _tree(src, adjacency, cols, usage, mode):
    distance = {src: 0}
    previous = {src: src}
    queue = [(0, 0, src)]
    serial = 0
    while queue:
        cost, _, node = heapq.heappop(queue)
        if distance[node] != cost:
            continue
        neighbors = sorted(adjacency[node], key=lambda v: (
            (node // cols == v // cols) == (mode % 2 == 1), v))
        for neighbor in neighbors:
            edge = min(node, neighbor), max(node, neighbor)
            weight = 1 + (3 * usage[edge] if mode >= 2 else 0)
            candidate = cost + weight
            if candidate >= distance.get(neighbor, float("inf")):
                continue
            distance[neighbor] = candidate
            previous[neighbor] = node
            serial += 1
            heapq.heappush(queue, (candidate, serial, neighbor))
    return previous


def _tree_path(previous, src, dst):
    reverse = []
    node = dst
    while node != src:
        parent = previous[node]
        reverse.append((parent, node))
        node = parent
    return tuple(reversed(reverse))


def _dimension_path(src, dst, cols, edges, horizontal_first):
    node = src
    path = []
    for horizontal in (horizontal_first, not horizontal_first):
        while (node % cols != dst % cols) if horizontal else (node // cols != dst // cols):
            step = (1 if dst % cols > node % cols else -1) if horizontal else (
                cols if dst // cols > node // cols else -cols)
            neighbor = node + step
            if (node, neighbor) not in edges:
                return None
            path.append((node, neighbor))
            node = neighbor
    return tuple(path)


@lru_cache(maxsize=16)
def _prepare(rows, cols, nodes, edges):
    started = time.perf_counter_ns()
    adjacency = {node: [] for node in nodes}
    for src, dst in edges:
        adjacency[src].append(dst)
    remaining = set(nodes)
    components = []
    while remaining:
        component = {min(remaining)}
        pending = list(component)
        for node in pending:
            for neighbor in adjacency[node]:
                if neighbor not in component:
                    component.add(neighbor)
                    pending.append(neighbor)
        remaining -= component
        components.append(tuple(sorted(component)))
    if not components:
        raise ValueError("Water requires at least one surviving participant")
    participants = min(components, key=lambda c: (-len(c), c))
    selected = frozenset(participants)
    excluded = tuple(node for node in nodes if node not in selected)
    edges = tuple(edge for edge in edges if edge[0] in selected and edge[1] in selected)
    edge_set = frozenset(edges)
    paths = {}
    moves = {}
    for src in participants:
        usage = Counter()
        trees = []
        for mode in range(4):
            previous = _tree(src, adjacency, cols, usage, mode)
            trees.append(previous)
            usage.update((min(u, v), max(u, v)) for v, u in previous.items() if u != v)
        for dst in participants:
            if src == dst:
                continue
            primary = _dimension_path(src, dst, cols, edge_set, True)
            if primary is None:
                primary = _tree_path(trees[0], src, dst)
            candidates = {_tree_path(tree, src, dst) for tree in trees}
            yx = _dimension_path(src, dst, cols, edge_set, False)
            if yx:
                candidates.add(yx)
            candidates.discard(primary)
            chosen = [primary]
            occupied = Counter(primary)
            while candidates and len(chosen) < 4:
                path = min(candidates, key=lambda p: (
                    sum(occupied[e] for e in p), len(p), p))
                candidates.remove(path)
                chosen.append(path)
                occupied.update(path)
            paths[src, dst] = tuple(chosen)
            primary_edges = frozenset(primary)
            moves[src, dst] = tuple(
                (path, primary_edges - frozenset(path), frozenset(path) - primary_edges)
                for path in chosen[1:]
            )
    return FaultRoutes(rows, cols, participants, excluded, edges, paths, moves,
                       (time.perf_counter_ns() - started) / 1000)
