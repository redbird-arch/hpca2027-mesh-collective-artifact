"""Dependency-aware BALD AllToAll.

This is a self-contained AllToAll adaptation of the BALD allocator.  It does
not import the AllGather implementation because the collective semantics are
different: an AllToAll source owns one distinct shard for every destination,
so a source multicast tree cannot represent its traffic.

Every ordered survivor pair therefore owns one BALD path state.  All states
are expanded together, one physical hop per sweep.  A state may use only a
live edge that advances along a shortest path to its destination, and ties are
broken using the current global directed-link pressure.  Longer unfinished
paths are expanded first.

The resulting path is emitted as explicit store-and-forward one-hop tasks.
Each hop depends on the preceding hop of the same destination-specific shard,
and operations sharing a directed link are explicitly serialized.  Backend
arbitration therefore cannot violate the BALD dependency schedule.
"""

from __future__ import annotations

import heapq
import math
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Set, Tuple


_FILE_DIR = os.path.dirname(os.path.realpath(__file__))
_APP_DIR = os.path.normpath(os.path.join(_FILE_DIR, "../"))
if _APP_DIR not in sys.path:
    sys.path.append(_APP_DIR)

from description import TaskGraph
from topology.mesh2d import Mesh2D
from alltoall_algorithms.alltoallv import DemandKey, prepare_demands
from alltoall_algorithms.faults import alive_nodes
from alltoall_algorithms.model import Pair, alltoall_pair_bits
from alltoall_algorithms.bald_backtrack import (
    BacktrackAdapter, DEFAULT_SEED, iterate_backtracking,
)


Node = int
LinkKey = Tuple[Node, Node]


@dataclass(frozen=True)
class _EdgeProfile:
    src: Node
    dst: Node
    link_id: int
    transfer_time: float


@dataclass
class _MeshProfile:
    nodes: Tuple[Node, ...]
    adjacency: Dict[Node, Tuple[_EdgeProfile, ...]]
    distances: Dict[Node, Dict[Node, float]]
    next_hops_to: Dict[Node, Dict[Node, Tuple[Node, ...]]]
    edge_by_pair: Dict[LinkKey, _EdgeProfile]


@dataclass(frozen=True)
class BaldPathEdge:
    """One physical hop of one destination-specific AllToAll shard."""

    tag: int
    source: Node
    destination: Node
    parent: Node
    child: Node
    link: LinkKey
    link_id: int
    depth: int
    alloc_step: int


@dataclass
class _PathState:
    tag: int
    source: Node
    destination: Node
    workload_bits: int
    edge_transfer_time: float
    current: Node
    path_nodes: Set[Node]
    path_edges: List[BaldPathEdge] = field(default_factory=list)
    path_cost: float = 0.0


@dataclass(frozen=True)
class _Candidate:
    priority: Tuple[float, int, int, float, int]
    edge: _EdgeProfile


@dataclass(frozen=True)
class BaldScheduledEdge:
    """One BALD hop and its dependency-respecting logical slot."""

    edge: BaldPathEdge
    slot: int


@dataclass(frozen=True)
class BaldScheduleResult:
    """Allocated AllToAll paths and their per-hop schedule."""

    pair_bits: int | None
    pair_workloads: Dict[Pair, int]
    max_link_count: int
    max_link_load: float
    total_link_load: float
    paths: Dict[Pair, Tuple[LinkKey, ...]]
    scheduled_edges: Tuple[BaldScheduledEdge, ...]
    backtrack_stats: Dict[str, object] | None = None

    @property
    def makespan_slots(self) -> int:
        if not self.scheduled_edges:
            return 0
        return max(item.slot for item in self.scheduled_edges) + 1


def _transfer_time(mesh: Mesh2D, workload_bits: int) -> float:
    if mesh.link_bandwidth <= 0:
        raise ValueError(
            f"mesh link_bandwidth must be positive, "
            f"got {mesh.link_bandwidth}"
        )
    return (
        math.ceil(max(1, int(workload_bits)) / mesh.link_bandwidth)
        + mesh.link_latency
    )


def _dijkstra_distances(
    adjacency: Dict[Node, Tuple[_EdgeProfile, ...]],
    source: Node,
) -> Dict[Node, float]:
    distances = {node: math.inf for node in adjacency}
    distances[source] = 0.0
    heap: List[Tuple[float, Node]] = [(0.0, source)]

    while heap:
        current_distance, node = heapq.heappop(heap)
        if current_distance > distances[node]:
            continue
        for edge in adjacency[node]:
            candidate = current_distance + edge.transfer_time
            if candidate < distances[edge.dst]:
                distances[edge.dst] = candidate
                heapq.heappush(heap, (candidate, edge.dst))
    return distances


def _profile_mesh(mesh: Mesh2D, workload_bits: int) -> _MeshProfile:
    nodes = tuple(alive_nodes(mesh))
    node_set = set(nodes)
    transfer_time = _transfer_time(mesh, workload_bits)
    adjacency_lists: Dict[Node, List[_EdgeProfile]] = {
        node: [] for node in nodes
    }
    edge_by_pair: Dict[LinkKey, _EdgeProfile] = {}

    for link in sorted(mesh.alive_links(), key=lambda item: item.link_id):
        if link.src_card not in node_set or link.dst_card not in node_set:
            continue
        edge = _EdgeProfile(
            src=link.src_card,
            dst=link.dst_card,
            link_id=link.link_id,
            transfer_time=transfer_time,
        )
        adjacency_lists[edge.src].append(edge)
        edge_by_pair[edge.src, edge.dst] = edge

    adjacency = {
        node: tuple(
            sorted(
                adjacency_lists[node],
                key=lambda edge: (edge.dst, edge.link_id),
            )
        )
        for node in nodes
    }
    distances = {
        source: _dijkstra_distances(adjacency, source)
        for source in nodes
    }
    next_hops_to: Dict[Node, Dict[Node, Tuple[Node, ...]]] = {
        source: {} for source in nodes
    }
    for source in nodes:
        for destination in nodes:
            if source == destination:
                continue
            distance = distances[source][destination]
            if math.isinf(distance):
                continue
            next_hops_to[source][destination] = tuple(
                edge.dst
                for edge in adjacency[source]
                if (
                    edge.transfer_time
                    + distances[edge.dst][destination]
                    == distance
                )
            )

    return _MeshProfile(
        nodes=nodes,
        adjacency=adjacency,
        distances=distances,
        next_hops_to=next_hops_to,
        edge_by_pair=edge_by_pair,
    )


class BaldAllToAllAllocator:
    """Allocate one load-aware shortest path per ordered survivor pair."""

    def __init__(
        self,
        mesh: Mesh2D,
        workload_bits: int | Mapping[Pair, int],
    ):
        self.mesh = mesh
        nodes = tuple(alive_nodes(mesh))
        node_set = set(nodes)
        if isinstance(workload_bits, int):
            if workload_bits <= 0:
                raise ValueError(
                    f"workload_bits must be positive, got {workload_bits}"
                )
            self.workload_bits: int | None = workload_bits
            self.pair_workloads = {
                (source, destination): workload_bits
                for source in nodes
                for destination in nodes
                if source != destination
            }
        else:
            self.workload_bits = None
            self.pair_workloads: Dict[Pair, int] = {}
            for raw_pair, raw_bits in workload_bits.items():
                source, destination = raw_pair
                bits = int(raw_bits)
                if source == destination:
                    raise ValueError("BALD demand endpoints must differ")
                if source not in node_set or destination not in node_set:
                    raise ValueError(
                        f"BALD demand {source}->{destination} "
                        "uses an unavailable node"
                    )
                if bits <= 0:
                    raise ValueError(
                        "BALD pair workloads must be positive"
                    )
                pair = int(source), int(destination)
                self.pair_workloads[pair] = (
                    self.pair_workloads.get(pair, 0) + bits
                )
            self.pair_workloads = dict(sorted(self.pair_workloads.items()))
            if not self.pair_workloads:
                raise ValueError("BALD requires at least one positive pair")

        profile_workload = max(self.pair_workloads.values(), default=1)
        self.profile = _profile_mesh(mesh, profile_workload)
        self.link_loads: Dict[LinkKey, float] = {
            link: 0.0 for link in self.profile.edge_by_pair
        }
        self.link_counts: Dict[LinkKey, int] = {
            link: 0 for link in self.profile.edge_by_pair
        }
        self.link_bits: Dict[LinkKey, int] = {
            link: 0 for link in self.profile.edge_by_pair
        }
        self.last_path_edges: List[BaldPathEdge] = []
        self.paths_by_pair: Dict[Pair, List[BaldPathEdge]] = {}
        self.alloc_step = 0
        self.backtrack_stats: Dict[str, object] | None = None

    def allocate(
        self,
        *,
        alpha: float = 100.0,
        beta: float = 1.0,
        gamma: float = 100.0,
        long_first: bool = True,
        backtrack_iterations: int = 0,
        backtrack_seed: int = DEFAULT_SEED,
        backtrack_acceptance: str = "busybarn",
    ) -> Dict[Pair, Tuple[LinkKey, ...]]:
        """Allocate all paths with stable BALD pressure tie-breaking.

        ``backtrack_iterations > 0`` additionally runs the BusyBarn
        backtracking refinement with the reference weights (1, 100, 1).
        """
        pairs = tuple(self.pair_workloads)
        for pair in pairs:
            if math.isinf(self.profile.distances[pair[0]][pair[1]]):
                raise RuntimeError(
                    f"BALD destination {pair[1]} is unreachable "
                    f"from source {pair[0]}"
                )
        for link in self.link_loads:
            self.link_loads[link] = 0.0
            self.link_counts[link] = 0
            self.link_bits[link] = 0
        self.paths_by_pair = {}
        self.alloc_step = 0
        self.tag_of_pair = {pair: tag for tag, pair in enumerate(pairs)}
        self._route(pairs, alpha=alpha, beta=beta, gamma=gamma, long_first=long_first)
        if backtrack_iterations > 0:
            adapter = _AllToAllBacktrackAdapter(self)
            self.backtrack_stats = iterate_backtracking(
                adapter, len(self.profile.nodes), backtrack_iterations, seed=backtrack_seed,
                acceptance=backtrack_acceptance,
            )
        return self._finalize(pairs)

    def _finalize(self, pairs) -> Dict[Pair, Tuple[LinkKey, ...]]:
        # Keep the greedy sweep order for the per-hop scheduler: edges sorted
        # by their allocation step (re-routed pairs were appended after the
        # greedy pass), then renumbered densely. With zero accepted moves
        # this reproduces the plain BALD schedule exactly.
        ordered = sorted(
            (edge for pair in pairs for edge in self.paths_by_pair[pair]),
            key=lambda edge: (edge.alloc_step, edge.tag, edge.depth),
        )
        renumbered: Dict[Pair, List[BaldPathEdge]] = {pair: [] for pair in pairs}
        for step, edge in enumerate(ordered):
            pair = (edge.source, edge.destination)
            renumbered[pair].append(BaldPathEdge(
                tag=edge.tag, source=edge.source, destination=edge.destination,
                parent=edge.parent, child=edge.child, link=edge.link,
                link_id=edge.link_id, depth=len(renumbered[pair]) + 1, alloc_step=step,
            ))
        self.paths_by_pair = renumbered
        self.last_path_edges = sorted(
            (edge for edges in renumbered.values() for edge in edges),
            key=lambda edge: edge.alloc_step,
        )
        paths = {
            pair: tuple(edge.link for edge in self.paths_by_pair[pair])
            for pair in pairs
        }
        _validate_paths(self.mesh, paths, expected_pairs=set(pairs))
        return paths

    def _route(
        self,
        pairs,
        *,
        alpha: float,
        beta: float,
        gamma: float,
        long_first: bool,
    ) -> None:
        """Route ``pairs`` on top of the current link ledgers."""
        states = [
            _PathState(
                tag=self.tag_of_pair[source, destination],
                source=source,
                destination=destination,
                workload_bits=self.pair_workloads[source, destination],
                edge_transfer_time=_transfer_time(
                    self.mesh,
                    self.pair_workloads[source, destination],
                ),
                current=source,
                path_nodes={source},
            )
            for (source, destination) in pairs
        ]
        active = list(states)
        alloc_step = self.alloc_step

        while active:
            active.sort(
                key=lambda state: (
                    (
                        -self.profile.distances[state.current][
                            state.destination
                        ]
                        if long_first
                        else self.profile.distances[state.current][
                            state.destination
                        ]
                    ),
                    -state.workload_bits,
                    state.tag,
                )
            )
            next_active: List[_PathState] = []
            for state in active:
                candidate = self._choose_candidate(
                    state,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                )
                edge = candidate.edge
                path_edge = BaldPathEdge(
                    tag=state.tag,
                    source=state.source,
                    destination=state.destination,
                    parent=edge.src,
                    child=edge.dst,
                    link=(edge.src, edge.dst),
                    link_id=edge.link_id,
                    depth=len(state.path_edges) + 1,
                    alloc_step=alloc_step,
                )
                alloc_step += 1
                state.path_edges.append(path_edge)
                state.path_nodes.add(edge.dst)
                state.current = edge.dst
                state.path_cost += state.edge_transfer_time
                self.link_loads[path_edge.link] += (
                    state.edge_transfer_time
                )
                self.link_counts[path_edge.link] += 1
                self.link_bits[path_edge.link] += state.workload_bits
                if state.current != state.destination:
                    next_active.append(state)
            active = next_active

        self.alloc_step = alloc_step
        for state in states:
            self.paths_by_pair[state.source, state.destination] = list(state.path_edges)

    def _choose_candidate(
        self,
        state: _PathState,
        *,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> _Candidate:
        next_hops = self.profile.next_hops_to[state.current].get(
            state.destination, ()
        )
        candidates: List[_Candidate] = []
        for neighbor in next_hops:
            if neighbor in state.path_nodes:
                continue
            edge = self.profile.edge_by_pair[state.current, neighbor]
            remaining_distance = self.profile.distances[neighbor][
                state.destination
            ]
            priority_value = (
                alpha * state.path_cost
                + beta * self.link_loads[state.current, neighbor]
                + gamma * remaining_distance
            )
            candidates.append(
                _Candidate(
                    priority=(
                        priority_value,
                        self.link_counts[state.current, neighbor],
                        0 if neighbor == state.destination else 1,
                        remaining_distance,
                        neighbor,
                    ),
                    edge=edge,
                )
            )
        if not candidates:
            raise RuntimeError(
                f"BALD cannot advance {state.source}->{state.destination} "
                f"from node {state.current}"
            )
        return min(candidates, key=lambda candidate: candidate.priority)

    def is_unique_shortest(self, pair: Pair) -> bool:
        """True when the pair has exactly one shortest path (reference ``fixed_paths``)."""
        source, destination = pair
        cache = getattr(self, "_unique_cache", None)
        if cache is None:
            cache = self._unique_cache = {}
        if pair in cache:
            return cache[pair]
        counts: Dict[Node, int] = {source: 1}
        # Shortest-path DAG counting over profile.next_hops_to (acyclic).
        order = sorted(self.profile.nodes, key=lambda node: self.profile.distances[source][node])
        for node in order:
            if node not in counts:
                continue
            for neighbor in self.profile.next_hops_to[node].get(destination, ()):
                counts[neighbor] = counts.get(neighbor, 0) + counts[node]
        cache[pair] = counts.get(destination, 0) == 1
        return cache[pair]

    def remove_pair(self, pair: Pair) -> None:
        edges = self.paths_by_pair.pop(pair)
        bits = self.pair_workloads[pair]
        time = _transfer_time(self.mesh, bits)
        for edge in edges:
            self.link_loads[edge.link] -= time
            self.link_counts[edge.link] -= 1
            self.link_bits[edge.link] -= bits


class _AllToAllBacktrackAdapter(BacktrackAdapter):
    """Expose BaldAllToAllAllocator state to the shared backtracking loop."""

    def __init__(self, allocator: "BaldAllToAllAllocator") -> None:
        self.allocator = allocator
        self.link_order = tuple(sorted(allocator.link_loads))
        # Reference metric is link count; weighted AllToAllV uses bits.
        self.weighted = len(set(allocator.pair_workloads.values())) > 1

    def metric(self):
        return self.allocator.link_bits if self.weighted else self.allocator.link_counts

    def tags(self):
        # Canonical (allocation) order restricted to currently routed pairs.
        routed = self.allocator.paths_by_pair
        return [pair for pair in self.allocator.pair_workloads if pair in routed]

    def uses(self, tag, link):
        return any(edge.link == link for edge in self.allocator.paths_by_pair.get(tag, ()))

    def is_fixed(self, tag):
        return self.allocator.is_unique_shortest(tag)

    def remove(self, tag):
        self.allocator.remove_pair(tag)

    def reroute(self, tags):
        self.allocator._route(tuple(tags), alpha=1.0, beta=100.0, gamma=1.0, long_first=False)

    def snapshot(self):
        a = self.allocator
        return (dict(a.link_loads), dict(a.link_counts), dict(a.link_bits),
                {pair: list(edges) for pair, edges in a.paths_by_pair.items()}, a.alloc_step)

    def restore(self, snapshot):
        a = self.allocator
        loads, counts, bits, paths, step = snapshot
        a.link_loads.update(loads); a.link_counts.update(counts); a.link_bits.update(bits)
        a.paths_by_pair = {pair: list(edges) for pair, edges in paths.items()}
        a.alloc_step = step

    def route_signature(self, tag):
        return tuple(edge.link for edge in self.allocator.paths_by_pair[tag])



def _validate_paths(
    mesh: Mesh2D,
    paths: Dict[Pair, Sequence[LinkKey]],
    *,
    expected_pairs: Set[Pair] | None = None,
) -> None:
    if expected_pairs is None:
        nodes = alive_nodes(mesh)
        expected = {
            (source, destination)
            for source in nodes
            for destination in nodes
            if source != destination
        }
    else:
        expected = set(expected_pairs)
    if set(paths) != expected:
        missing = sorted(expected - set(paths))
        extra = sorted(set(paths) - expected)
        raise ValueError(
            f"BALD path set mismatch; missing={missing[:5]}, "
            f"extra={extra[:5]}"
        )

    for pair, path in paths.items():
        source, destination = pair
        current = source
        visited = {source}
        for edge in path:
            if edge[0] != current:
                raise ValueError(
                    f"BALD path {source}->{destination} is discontinuous "
                    f"at {edge}"
                )
            if mesh.get_link(*edge) is None:
                raise ValueError(
                    f"BALD path {source}->{destination} uses dead edge {edge}"
                )
            current = edge[1]
            if current in visited:
                raise ValueError(
                    f"BALD path {source}->{destination} has a cycle "
                    f"at {current}"
                )
            visited.add(current)
        if current != destination:
            raise ValueError(
                f"BALD path {source}->{destination} ends at {current}"
            )


def _edge_sort_key(
    edge: BaldPathEdge,
) -> Tuple[int, int, int, int, int]:
    return (
        edge.alloc_step,
        edge.depth,
        edge.tag,
        edge.parent,
        edge.child,
    )


def _path_prerequisites(
    edges: Sequence[BaldPathEdge],
) -> Dict[BaldPathEdge, Set[BaldPathEdge]]:
    prerequisites: Dict[BaldPathEdge, Set[BaldPathEdge]] = {
        edge: set() for edge in edges
    }
    edge_by_tag_depth = {
        (edge.tag, edge.depth): edge for edge in edges
    }
    for edge in edges:
        if edge.depth == 1:
            continue
        previous = edge_by_tag_depth.get((edge.tag, edge.depth - 1))
        if previous is None:
            raise ValueError(
                f"BALD tag {edge.tag} is missing hop {edge.depth - 1}"
            )
        prerequisites[edge].add(previous)
    return prerequisites


def _schedule_path_edges(
    path_edges: Iterable[BaldPathEdge],
    pair_workloads: Mapping[Pair, int] | None = None,
) -> Tuple[BaldScheduledEdge, ...]:
    def schedule_key(edge: BaldPathEdge):
        workload_priority = (
            -pair_workloads[edge.source, edge.destination]
            if pair_workloads is not None
            else 0
        )
        return workload_priority, *_edge_sort_key(edge)

    edges = sorted(path_edges, key=schedule_key)
    if not edges:
        return ()

    prerequisites = _path_prerequisites(edges)
    remaining_prerequisites = {
        edge: set(values) for edge, values in prerequisites.items()
    }
    successors: Dict[BaldPathEdge, List[BaldPathEdge]] = {
        edge: [] for edge in edges
    }
    for edge, values in prerequisites.items():
        for prerequisite in values:
            successors[prerequisite].append(edge)

    ready = [
        edge for edge in edges if not remaining_prerequisites[edge]
    ]
    scheduled: List[BaldScheduledEdge] = []
    remaining = len(edges)
    slot = 0
    while remaining:
        ready.sort(key=schedule_key)
        used_links: Set[LinkKey] = set()
        waiting: List[BaldPathEdge] = []
        scheduled_this_slot: List[BaldPathEdge] = []
        for edge in ready:
            if edge.link in used_links:
                waiting.append(edge)
                continue
            scheduled.append(BaldScheduledEdge(edge=edge, slot=slot))
            scheduled_this_slot.append(edge)
            used_links.add(edge.link)
            remaining -= 1
        if not scheduled_this_slot:
            raise RuntimeError("BALD link scheduler made no progress")

        ready = waiting
        for edge in scheduled_this_slot:
            for successor in successors[edge]:
                remaining_prerequisites[successor].remove(edge)
                if not remaining_prerequisites[successor]:
                    ready.append(successor)
        slot += 1
    return tuple(scheduled)


def build_bald_alltoall_schedule(
    mesh: Mesh2D,
    data_bits: int,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    *,
    demands: Mapping[DemandKey, int] | None = None,
    volume_scale_bits: int = 1,
    backtrack_iterations: int = 0,
    backtrack_seed: int = DEFAULT_SEED,
    backtrack_acceptance: str = "busybarn",
) -> BaldScheduleResult:
    """Allocate and schedule uniform AllToAll or weighted AllToAllV paths."""
    nodes = alive_nodes(mesh)
    if not nodes:
        raise ValueError("BALD AllToAll requires a surviving participant")
    if demands is None:
        pair_bits: int | None = alltoall_pair_bits(data_bits, len(nodes))
        pair_workloads = {
            (source, destination): pair_bits
            for source in nodes
            for destination in nodes
            if source != destination
        }
    else:
        pair_bits = None
        pair_workloads = prepare_demands(
            mesh,
            demands,
            volume_scale_bits=volume_scale_bits,
        ).bits

    if not pair_workloads:
        return BaldScheduleResult(
            pair_bits=pair_bits,
            pair_workloads={},
            max_link_count=0,
            max_link_load=0.0,
            total_link_load=0.0,
            paths={},
            scheduled_edges=(),
        )

    allocator = BaldAllToAllAllocator(mesh, pair_workloads)
    paths = allocator.allocate(
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        long_first=True,
        backtrack_iterations=backtrack_iterations,
        backtrack_seed=backtrack_seed,
        backtrack_acceptance=backtrack_acceptance,
    )
    scheduled_edges = _schedule_path_edges(
        allocator.last_path_edges,
        pair_workloads,
    )
    return BaldScheduleResult(
        pair_bits=pair_bits,
        pair_workloads=dict(pair_workloads),
        max_link_count=max(allocator.link_counts.values(), default=0),
        max_link_load=max(allocator.link_loads.values(), default=0.0),
        total_link_load=sum(allocator.link_loads.values()),
        paths=paths,
        scheduled_edges=scheduled_edges,
        backtrack_stats=allocator.backtrack_stats,
    )


def _build_task_graph(
    mesh: Mesh2D,
    schedule: BaldScheduleResult,
    *,
    pieces: int = 1,
) -> TaskGraph:
    """Emit the per-hop schedule; ``pieces > 1`` cuts every hop task into that
    many pipelined pieces (piece j of a hop waits for piece j of the previous
    hop and for piece j-1 on the same link), keeping the slot order."""
    graph = TaskGraph(mesh)
    edges = [item.edge for item in schedule.scheduled_edges]
    prerequisites = _path_prerequisites(edges)
    task_by_edge: Dict[BaldPathEdge, int] = {}
    last_link_task: Dict[LinkKey, int] = {}
    if pieces > 1:
        return _build_pipelined_task_graph(graph, schedule, prerequisites, pieces)

    for scheduled in sorted(
        schedule.scheduled_edges,
        key=lambda item: (
            item.slot,
            item.edge.alloc_step,
            item.edge.tag,
            item.edge.depth,
        ),
    ):
        edge = scheduled.edge
        deps = {
            task_by_edge[prerequisite]
            for prerequisite in prerequisites[edge]
        }
        same_link_dependency = last_link_task.get(edge.link)
        if same_link_dependency is not None:
            deps.add(same_link_dependency)

        task_id = graph.p2p(
            edge.parent,
            edge.child,
            schedule.pair_workloads[edge.source, edge.destination],
            path=[edge.link],
            routing="xy",
            bypass=False,
            deps=deps,
            order=scheduled.slot,
            start_cycle=0,
            name=(
                f"bald_s{edge.source}_d{edge.destination}_"
                f"tag{edge.tag}_hop{edge.depth}_"
                f"{edge.parent}to{edge.child}_slot{scheduled.slot}"
            ),
        )
        task_by_edge[edge] = task_id
        last_link_task[edge.link] = task_id
    return graph


def _build_pipelined_task_graph(graph, schedule, prerequisites, pieces: int) -> TaskGraph:
    from alltoall_algorithms.faults import alive_nodes
    from alltoall_algorithms.model import pipeline_pieces
    mesh = graph.topology
    n_nodes = len(alive_nodes(mesh))
    task_by_edge: Dict[BaldPathEdge, List[int]] = {}
    last_link_task: Dict[LinkKey, int] = {}
    for scheduled in sorted(
        schedule.scheduled_edges,
        key=lambda item: (item.slot, item.edge.alloc_step, item.edge.tag, item.edge.depth),
    ):
        edge = scheduled.edge
        workload = schedule.pair_workloads[edge.source, edge.destination]
        count = max(1, min(pieces, workload, pipeline_pieces(n_nodes, workload, mesh.link_latency, mesh.link_bandwidth)))
        base, extra = divmod(workload, count)
        ids: List[int] = []
        for piece in range(count):
            deps = {task_by_edge[prerequisite][piece] for prerequisite in prerequisites[edge]}
            previous = ids[-1] if ids else last_link_task.get(edge.link)
            if previous is not None:
                deps.add(previous)
            ids.append(graph.p2p(
                edge.parent, edge.child, base + (1 if piece < extra else 0),
                path=[edge.link], routing="xy", bypass=False, deps=deps, order=scheduled.slot, start_cycle=0,
                name=(f"bald_s{edge.source}_d{edge.destination}_tag{edge.tag}_hop{edge.depth}_"
                      f"{edge.parent}to{edge.child}_slot{scheduled.slot}_piece{piece}"),
            ))
        task_by_edge[edge] = ids
        last_link_task[edge.link] = ids[-1]
    return graph


def alltoall_bald(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
    *,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    demands: Mapping[DemandKey, int] | None = None,
    volume_scale_bits: int = 1,
    backtrack_iterations: int = 0,
    backtrack_seed: int = DEFAULT_SEED,
    implementation: str = "python",
    backtrack_acceptance: str = "busybarn",
    pieces: int = 1,
) -> TaskGraph:
    """Build dependency-explicit BALD AllToAll or AllToAllV tasks.

    ``implementation="cpp"`` routes (and backtracks) in the native library
    ``build/libbald_backtrack``; it must produce the same paths as Python.
    ``backtrack_acceptance`` selects the backtracking acceptance rule (see
    ``bald_backtrack.iterate_backtracking``); ``pieces`` cuts every hop task
    into pipelined pieces (``-1`` = ``model.pipeline_pieces`` default).
    """
    if pieces < 0:
        from alltoall_algorithms.faults import alive_nodes
        from alltoall_algorithms.model import pipeline_pieces
        pieces = pipeline_pieces(len(alive_nodes(mesh)))
    if implementation not in {"python", "cpp"}:
        raise ValueError(f"unknown BALD implementation {implementation!r}")
    if implementation == "cpp":
        from alltoall_algorithms.bald_native import build_bald_alltoall_schedule_native
        schedule = build_bald_alltoall_schedule_native(
            mesh, data_bits, alpha=alpha, beta=beta, gamma=gamma,
            demands=demands, volume_scale_bits=volume_scale_bits,
            backtrack_iterations=backtrack_iterations, backtrack_seed=backtrack_seed,
            backtrack_acceptance=backtrack_acceptance,
        )
    else:
        schedule = build_bald_alltoall_schedule(
          mesh,
          data_bits,
          alpha=alpha,
          beta=beta,
          gamma=gamma,
          demands=demands,
          volume_scale_bits=volume_scale_bits,
          backtrack_iterations=backtrack_iterations,
          backtrack_seed=backtrack_seed,
          backtrack_acceptance=backtrack_acceptance,
        )
    graph = _build_task_graph(mesh, schedule, pieces=pieces)
    graph.bald_backtrack_stats = schedule.backtrack_stats
    if verbose:
        workload_description = (
            f"pair={schedule.pair_bits} bits"
            if schedule.pair_bits is not None
            else (
                f"volume={sum(schedule.pair_workloads.values())} bits, "
                f"pair_range={min(schedule.pair_workloads.values())}-"
                f"{max(schedule.pair_workloads.values())} bits"
            )
        )
        print(
            f"  bald: pairs={len(schedule.paths)}/"
            f"{len(schedule.pair_workloads)}, "
            f"{workload_description}, "
            f"per_hop_tasks={len(graph.tasks)}, pieces={pieces}, "
            f"slots={schedule.makespan_slots}, "
            f"max_directed_link_count={schedule.max_link_count}, "
            f"max_directed_link_load={schedule.max_link_load:g}, "
            "allocation=longest-remaining-first, dependencies=per-hop+link"
            + (f", backtrack={schedule.backtrack_stats}" if schedule.backtrack_stats else "")
        )
    return graph


__all__ = [
    "BaldAllToAllAllocator",
    "BaldPathEdge",
    "BaldScheduleResult",
    "BaldScheduledEdge",
    "alltoall_bald",
    "build_bald_alltoall_schedule",
]
