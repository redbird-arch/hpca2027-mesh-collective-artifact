"""
BALD-style load-aware AllGather.

The allocator profiles the mesh and builds multicast trees with a load-aware
Dijkstra-style rule. A positive ``backtrack_iterations`` enables backtracking.

For AllGather, each source owns one chunk and multicasts it to every other
node.  The BALD allocator chooses one spanning tree per source, then a simple
dependency-aware link scheduler converts the trees into explicit one-hop IR
tasks.
"""

import heapq
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

from mesh2d import Mesh2D
from description import TaskGraph
from alltoall_algorithms.bald_backtrack import (
    BacktrackAdapter, DEFAULT_SEED, iterate_backtracking,
)


Node = int
LinkKey = Tuple[int, int]
CommPair = Tuple[int, int, Set[int], int]


@dataclass(frozen=True)
class _EdgeProfile:
    src: Node
    dst: Node
    link_id: int
    transfer_time: float


@dataclass
class _MeshProfile:
    nodes: List[Node]
    adjacency: Dict[Node, List[_EdgeProfile]]
    link_id_by_pair: Dict[LinkKey, int]
    transfer_time_by_pair: Dict[LinkKey, float]
    distances: Dict[Node, Dict[Node, float]]
    # next_hops_to[src][dst] = set of out-neighbors v of src such that
    # (src, v) lies on a shortest src->dst path. Used to constrain BALD
    # candidates to edges that provably progress toward a remaining target.
    next_hops_to: Dict[Node, Dict[Node, Set[Node]]]


@dataclass(frozen=True)
class _TreeEdge:
    tag: int
    source: Node
    parent: Node
    child: Node
    link: LinkKey
    link_id: int
    depth: int
    alloc_step: int
    op: str = "ag"


@dataclass
class _TaskState:
    tag: int
    source: Node
    original_targets: Set[Node]
    remaining_targets: Set[Node]
    workload_bits: int
    edge_transfer_time: float
    tree_nodes: Set[Node]
    branch_nodes: Set[Node]
    children: Dict[Node, List[Node]] = field(default_factory=dict)
    parent: Dict[Node, Node] = field(default_factory=dict)
    node_cost: Dict[Node, float] = field(default_factory=dict)
    depth: Dict[Node, int] = field(default_factory=dict)
    edges: List[_TreeEdge] = field(default_factory=list)


@dataclass(frozen=True)
class _Candidate:
    priority: Tuple[float, int, int, float, float, int, int]
    parent: Node
    child: Node
    edge: _EdgeProfile


@dataclass(frozen=True)
class _ScheduledEdge:
    edge: _TreeEdge
    slot: int


@dataclass(frozen=True)
class BaldScheduleResult:
    chunk_bits: int
    max_link_count: int
    total_link_load: float
    trees: Dict[int, Dict[int, List[int]]]
    scheduled_edges: List[_ScheduledEdge]
    backtrack_stats: Optional[Dict[str, object]] = None

    @property
    def makespan_slots(self) -> int:
        if not self.scheduled_edges:
            return 0
        return max(item.slot for item in self.scheduled_edges) + 1


class BaldMeshAllocator:
    """
    Load-aware multicast tree allocator for a MeshSim Mesh2D.

    The allocator accepts a list of multicast communication pairs of the form

        [comm_tag, source_node, set(target_nodes), workload_bits]

    and returns ``(max_link_count, total_link_load, tree_dict, comm_pair_dict)``.
    Tree dictionaries use plain integer nodes:

        {comm_tag: {parent_node: [child_node, ...]}}
    """

    def __init__(self, mesh: Mesh2D, profile_bits: int):
        if len(mesh.alive_card_ids()) < 2:
            raise ValueError("BALD AllGather requires at least two surviving mesh nodes")
        self.mesh = mesh
        self.profile_bits = max(1, int(profile_bits))
        self.profile = _profile_mesh(mesh, self.profile_bits)
        self.link_loads_dict: Dict[LinkKey, float] = {
            link: 0.0 for link in self.profile.link_id_by_pair
        }
        self.link_loads_count: Dict[LinkKey, int] = {
            link: 0 for link in self.profile.link_id_by_pair
        }
        self.last_tree_edges: List[_TreeEdge] = []

    def record_dijkstra_multicast_path(
        self,
        comm_pairs: Sequence[Sequence[object]],
        alpha: float = 100.0,
        beta: float = 1.0,
        gamma: float = 100.0,
        long_first: bool = True,
        deterministic: bool = True,
        initial_link_loads: Optional[Dict[LinkKey, float]] = None,
        initial_link_counts: Optional[Dict[LinkKey, int]] = None,
    ) -> Tuple[int, float, Dict[int, Dict[int, List[int]]], Dict[int, List[object]]]:
        """
        Allocate multicast trees without backtracking.

        The candidate edge score is

            alpha * cumulative_tree_cost_to_branch
          + beta  * current_global_link_load
          + gamma * distance_from_candidate_to_remaining_targets

        ``long_first`` controls whether tasks with larger remaining distance
        get expanded first at each sweep.  ``deterministic`` keeps stable
        source/tag/link tie-breaking for reproducible traces.
        """
        del deterministic  # Stable ordering is always used in this version.

        self.link_loads_dict = {link: 0.0 for link in self.profile.link_id_by_pair}
        self.link_loads_count = {link: 0 for link in self.profile.link_id_by_pair}
        if initial_link_loads:
            for link, load in initial_link_loads.items():
                if link not in self.link_loads_dict:
                    raise ValueError(f"initial load uses non-mesh link {link}")
                self.link_loads_dict[link] = float(load)
        if initial_link_counts:
            for link, count in initial_link_counts.items():
                if link not in self.link_loads_count:
                    raise ValueError(f"initial count uses non-mesh link {link}")
                self.link_loads_count[link] = int(count)
        self.last_tree_edges = []

        states = [
            self._init_task_state(comm_pair)
            for comm_pair in sorted(comm_pairs, key=lambda cp: int(cp[0]))
        ]
        active = list(states)
        alloc_step = 0

        while active:
            if long_first:
                active.sort(
                    key=lambda state: (-self._task_remaining_cost(state), state.tag)
                )
            else:
                active.sort(
                    key=lambda state: (self._task_remaining_cost(state), state.tag)
                )

            made_progress = False
            for state in list(active):
                if not state.remaining_targets:
                    active.remove(state)
                    continue

                candidate = self._choose_candidate(
                    state,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                )
                if candidate is None:
                    raise RuntimeError(
                        f"cannot extend multicast tag={state.tag} from "
                        f"source={state.source}; remaining={sorted(state.remaining_targets)}"
                    )

                edge = self._add_candidate(state, candidate, alloc_step)
                self.last_tree_edges.append(edge)
                alloc_step += 1
                made_progress = True

                if not state.remaining_targets:
                    active.remove(state)

            if not made_progress:
                raise RuntimeError("BALD allocator made no progress")

        tree_dict = {
            state.tag: {
                parent: sorted(children)
                for parent, children in sorted(state.children.items())
                if children
            }
            for state in states
        }
        comm_pair_dict = {
            state.tag: [
                state.tag,
                state.source,
                set(state.original_targets),
                state.workload_bits,
            ]
            for state in states
        }
        max_link_count = max(self.link_loads_count.values(), default=0)
        total_link_load = sum(self.link_loads_dict.values())
        self.last_tree_edges = [
            edge
            for state in states
            for edge in state.edges
        ]
        return max_link_count, total_link_load, tree_dict, comm_pair_dict

    def _init_task_state(self, comm_pair: Sequence[object]) -> _TaskState:
        if len(comm_pair) < 4:
            raise ValueError(
                "comm_pair must be [tag, source, targets_set, workload_bits]"
            )

        tag = int(comm_pair[0])
        source = int(comm_pair[1])
        targets = {int(t) for t in comm_pair[2]}
        workload_bits = max(1, int(comm_pair[3]))

        node_set = set(self.profile.nodes)
        if source not in node_set:
            raise ValueError(f"source {source} is not in the mesh")
        unknown_targets = targets - node_set
        if unknown_targets:
            raise ValueError(f"targets outside mesh: {sorted(unknown_targets)}")
        if source in targets:
            targets.remove(source)
        if not targets:
            raise ValueError(f"multicast tag={tag} has no targets")

        for target in targets:
            if math.isinf(self.profile.distances[source][target]):
                raise RuntimeError(f"target {target} is unreachable from {source}")

        return _TaskState(
            tag=tag,
            source=source,
            original_targets=set(targets),
            remaining_targets=set(targets),
            workload_bits=workload_bits,
            edge_transfer_time=_transfer_time(self.mesh, workload_bits),
            tree_nodes={source},
            branch_nodes={source},
            children={source: []},
            node_cost={source: 0.0},
            depth={source: 0},
        )

    def _task_remaining_cost(self, state: _TaskState) -> float:
        if not state.remaining_targets:
            return 0.0
        costs = []
        for target in state.remaining_targets:
            best = min(
                self.profile.distances[branch][target]
                for branch in state.branch_nodes
            )
            costs.append(best)
        return max(costs) if costs else 0.0

    def _choose_candidate(
        self,
        state: _TaskState,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> Optional[_Candidate]:
        # Restrict candidates to (branch -> v) edges that lie on a shortest
        # path from `branch` to at least one remaining target. This guarantees
        # every chosen edge progresses toward some target, so no orphan
        # branches arise and no post-hoc Steiner prune is needed.
        best: Optional[_Candidate] = None
        edge_by_pair: Dict[Tuple[Node, Node], _EdgeProfile] = {}
        candidates: Dict[Tuple[Node, Node], float] = {}

        for branch in sorted(state.branch_nodes):
            for edge in self.profile.adjacency[branch]:
                edge_by_pair[(branch, edge.dst)] = edge

            for target in state.remaining_targets:
                for v in self.profile.next_hops_to[branch].get(target, ()):
                    if v in state.tree_nodes:
                        continue
                    neighbor_distance = self.profile.distances[v][target]
                    existing = candidates.get((branch, v))
                    if existing is None or neighbor_distance < existing:
                        candidates[(branch, v)] = neighbor_distance

        for (branch, neighbor), neighbor_distance in candidates.items():
            link = (branch, neighbor)
            tree_cost = state.node_cost[branch]
            priority_value = (
                alpha * tree_cost
                + beta * self.link_loads_dict[link]
                + gamma * neighbor_distance
            )
            priority = (
                priority_value,
                self.link_loads_count[link],
                0 if neighbor in state.remaining_targets else 1,
                neighbor_distance,
                tree_cost,
                branch,
                neighbor,
            )
            candidate = _Candidate(
                priority=priority,
                parent=branch,
                child=neighbor,
                edge=edge_by_pair[(branch, neighbor)],
            )
            if best is None or candidate.priority < best.priority:
                best = candidate

        return best

    def _add_candidate(
        self,
        state: _TaskState,
        candidate: _Candidate,
        alloc_step: int,
    ) -> _TreeEdge:
        parent = candidate.parent
        child = candidate.child
        link = (parent, child)

        state.children.setdefault(parent, []).append(child)
        state.children.setdefault(child, [])
        state.parent[child] = parent
        state.tree_nodes.add(child)
        state.remaining_targets.discard(child)
        state.node_cost[child] = state.node_cost[parent] + state.edge_transfer_time
        state.depth[child] = state.depth[parent] + 1

        self.link_loads_dict[link] += state.edge_transfer_time
        self.link_loads_count[link] += 1

        self._refresh_all_branches(state)

        tree_edge = _TreeEdge(
            tag=state.tag,
            source=state.source,
            parent=parent,
            child=child,
            link=link,
            link_id=candidate.edge.link_id,
            depth=state.depth[child],
            alloc_step=alloc_step,
        )
        state.edges.append(tree_edge)
        return tree_edge

    def _refresh_branch(self, state: _TaskState, node: Node) -> None:
        has_unvisited_neighbor = any(
            edge.dst not in state.tree_nodes
            for edge in self.profile.adjacency[node]
        )
        if has_unvisited_neighbor:
            state.branch_nodes.add(node)
        else:
            state.branch_nodes.discard(node)

    def _refresh_all_branches(self, state: _TaskState) -> None:
        state.branch_nodes = set()
        for node in state.tree_nodes:
            self._refresh_branch(state, node)

def _profile_mesh(mesh: Mesh2D, workload_bits: int) -> _MeshProfile:
    transfer_time = _transfer_time(mesh, workload_bits)
    # Build the profile over the surviving subgraph only: alive cards and
    # alive links. Dijkstra then naturally routes around failed components.
    nodes = mesh.alive_card_ids()
    node_set = set(nodes)
    adjacency: Dict[Node, List[_EdgeProfile]] = {node: [] for node in nodes}
    link_id_by_pair: Dict[LinkKey, int] = {}
    transfer_time_by_pair: Dict[LinkKey, float] = {}

    for link in sorted(mesh.alive_links(), key=lambda item: item.link_id):
        if link.src_card not in node_set or link.dst_card not in node_set:
            continue
        key = (link.src_card, link.dst_card)
        edge = _EdgeProfile(
            src=link.src_card,
            dst=link.dst_card,
            link_id=link.link_id,
            transfer_time=transfer_time,
        )
        adjacency[link.src_card].append(edge)
        link_id_by_pair[key] = link.link_id
        transfer_time_by_pair[key] = transfer_time

    for node in nodes:
        adjacency[node].sort(key=lambda edge: (edge.dst, edge.link_id))

    profile = _MeshProfile(
        nodes=nodes,
        adjacency=adjacency,
        link_id_by_pair=link_id_by_pair,
        transfer_time_by_pair=transfer_time_by_pair,
        distances={},
        next_hops_to={},
    )
    profile.distances = {
        source: _dijkstra_distances(profile, source)
        for source in nodes
    }
    profile.next_hops_to = _compute_next_hops(profile)
    return profile


def _compute_next_hops(
    profile: _MeshProfile,
) -> Dict[Node, Dict[Node, Set[Node]]]:
    next_hops: Dict[Node, Dict[Node, Set[Node]]] = {src: {} for src in profile.nodes}
    for src in profile.nodes:
        for dst in profile.nodes:
            if src == dst:
                continue
            target_dist = profile.distances[src][dst]
            if math.isinf(target_dist):
                continue
            hops: Set[Node] = set()
            for edge in profile.adjacency[src]:
                if edge.transfer_time + profile.distances[edge.dst][dst] == target_dist:
                    hops.add(edge.dst)
            next_hops[src][dst] = hops
    return next_hops


def _transfer_time(mesh: Mesh2D, workload_bits: int) -> float:
    if mesh.link_bandwidth <= 0:
        raise ValueError(f"mesh link_bandwidth must be > 0, got {mesh.link_bandwidth}")
    return math.ceil(max(1, int(workload_bits)) / mesh.link_bandwidth) + mesh.link_latency


def _dijkstra_distances(profile: _MeshProfile, source: Node) -> Dict[Node, float]:
    distances = {node: math.inf for node in profile.nodes}
    distances[source] = 0.0
    heap: List[Tuple[float, Node]] = [(0.0, source)]

    while heap:
        current_dist, node = heapq.heappop(heap)
        if current_dist > distances[node]:
            continue
        for edge in profile.adjacency[node]:
            candidate = current_dist + edge.transfer_time
            if candidate < distances[edge.dst]:
                distances[edge.dst] = candidate
                heapq.heappush(heap, (candidate, edge.dst))

    return distances


def _edge_sort_key(edge: _TreeEdge) -> Tuple[int, int, int, int, int, int]:
    # AG goes shallow-first (smaller depth first); RS goes deep-first (leaves up).
    depth_key = edge.depth if edge.op == "ag" else -edge.depth
    return (
        edge.alloc_step,
        depth_key,
        edge.tag,
        edge.parent,
        edge.child,
        edge.link_id,
    )


def _build_edge_prerequisites(
    tree_edges: Sequence[_TreeEdge],
) -> Dict[_TreeEdge, Set[_TreeEdge]]:
    prereqs: Dict[_TreeEdge, Set[_TreeEdge]] = {edge: set() for edge in tree_edges}
    ag_edge_by_child: Dict[Tuple[int, Node], _TreeEdge] = {}
    rs_edges_by_parent: Dict[Tuple[int, Node], List[_TreeEdge]] = {}

    for edge in tree_edges:
        if edge.op == "ag":
            ag_edge_by_child[(edge.tag, edge.child)] = edge
        elif edge.op == "rs":
            rs_edges_by_parent.setdefault((edge.tag, edge.parent), []).append(edge)
        else:
            raise ValueError(f"unknown tree edge op {edge.op!r}")

    for edge in tree_edges:
        if edge.op == "ag":
            if edge.parent != edge.source:
                parent_edge = ag_edge_by_child.get((edge.tag, edge.parent))
                if parent_edge is None:
                    raise ValueError(
                        f"AG edge {edge.parent}->{edge.child} for tag={edge.tag} "
                        "has no parent-delivery edge"
                    )
                prereqs[edge].add(parent_edge)
        else:
            for child_edge in rs_edges_by_parent.get((edge.tag, edge.child), []):
                prereqs[edge].add(child_edge)

    return prereqs


def _schedule_tree_edges(tree_edges: Iterable[_TreeEdge]) -> List[_ScheduledEdge]:
    """Schedule AG/RS tree edges with dependency and directed-link constraints."""
    edges = sorted(list(tree_edges), key=_edge_sort_key)
    if not edges:
        return []

    prereqs = _build_edge_prerequisites(edges)
    remaining_prereqs: Dict[_TreeEdge, Set[_TreeEdge]] = {
        edge: set(edge_prereqs)
        for edge, edge_prereqs in prereqs.items()
    }
    successors: Dict[_TreeEdge, List[_TreeEdge]] = {edge: [] for edge in edges}
    for edge, edge_prereqs in prereqs.items():
        for prereq in edge_prereqs:
            successors[prereq].append(edge)

    ready = [edge for edge in edges if not remaining_prereqs[edge]]
    scheduled: List[_ScheduledEdge] = []
    remaining = len(edges)
    slot = 0

    while remaining > 0:
        ready.sort(key=_edge_sort_key)
        used_links: Set[LinkKey] = set()
        waiting: List[_TreeEdge] = []
        scheduled_this_slot: List[_TreeEdge] = []

        for edge in ready:
            if edge.link in used_links:
                waiting.append(edge)
                continue
            scheduled.append(_ScheduledEdge(edge=edge, slot=slot))
            scheduled_this_slot.append(edge)
            used_links.add(edge.link)
            remaining -= 1

        if not scheduled_this_slot:
            raise RuntimeError("link scheduler made no progress")

        ready = waiting
        for edge in scheduled_this_slot:
            for successor in successors[edge]:
                remaining_prereqs[successor].remove(edge)
                if not remaining_prereqs[successor]:
                    ready.append(successor)

        slot += 1

    return scheduled


def _build_task_graph(
    mesh: Mesh2D,
    scheduled_edges: Sequence[_ScheduledEdge],
    workload_bits: int,
    start_time: int,
    order: int,
) -> TaskGraph:
    graph = TaskGraph(mesh)
    edge_prereqs = _build_edge_prerequisites([item.edge for item in scheduled_edges])
    task_by_edge: Dict[_TreeEdge, int] = {}
    last_link_task: Dict[LinkKey, int] = {}

    for scheduled in sorted(
        scheduled_edges,
        key=lambda item: (
            item.slot,
            0 if item.edge.op == "ag" else 1,
            item.edge.alloc_step,
            item.edge.tag,
            item.edge.parent,
            item.edge.child,
        ),
    ):
        edge = scheduled.edge
        deps: Set[int] = set()

        for prereq_edge in sorted(edge_prereqs[edge], key=_edge_sort_key):
            dep = task_by_edge.get(prereq_edge)
            if dep is None:
                raise RuntimeError(
                    f"missing prerequisite task for {edge.op} tag={edge.tag}, "
                    f"{edge.parent}->{edge.child}"
                )
            deps.add(dep)

        same_link_dep = last_link_task.get(edge.link)
        if same_link_dep is not None:
            deps.add(same_link_dep)

        link_src, link_dst = edge.link
        task_id = graph.p2p(
            link_src,
            link_dst,
            workload_bits,
            path=[edge.link],
            bypass=False,
            deps=deps,
            order=order + scheduled.slot,
            start_cycle=start_time,
            name=(
                f"bald_{edge.op}_root{edge.source}_"
                f"{link_src}to{link_dst}_slot{scheduled.slot}"
            ),
        )
        task_by_edge[edge] = task_id
        last_link_task[edge.link] = task_id

    return graph


def _validate_allgather_trees(
    mesh: Mesh2D,
    trees: Dict[int, Dict[int, List[int]]],
) -> None:
    nodes = set(mesh.alive_card_ids())
    for root in nodes:
        if root not in trees:
            raise ValueError(f"missing tree for root {root}")

        visited = {root}
        stack = [root]
        edge_count = 0
        while stack:
            parent = stack.pop()
            for child in trees[root].get(parent, []):
                if mesh.get_link(parent, child) is None:
                    raise ValueError(f"tree {root} uses non-mesh link {(parent, child)}")
                if child in visited:
                    raise ValueError(f"tree {root} has a cycle at node {child}")
                visited.add(child)
                stack.append(child)
                edge_count += 1

        if visited != nodes:
            raise ValueError(
                f"tree {root} is not spanning; missing {sorted(nodes - visited)}"
            )
        if edge_count != len(nodes) - 1:
            raise ValueError(
                f"tree {root} has {edge_count} edges, expected {len(nodes) - 1}"
            )


def _allgather_comm_pairs(mesh: Mesh2D, chunk_bits: int) -> List[List[object]]:
    nodes = mesh.alive_card_ids()
    return [
        [source, source, set(nodes) - {source}, chunk_bits]
        for source in nodes
    ]


class _AllGatherBacktrackAdapter(BacktrackAdapter):
    """Expose BaldMeshAllocator multicast trees to the shared backtracking loop."""

    def __init__(self, allocator: "BaldMeshAllocator", comm_pairs: Sequence[Sequence[object]],
                 edges: Sequence[_TreeEdge]) -> None:
        self.allocator = allocator
        self.comm_pairs = {int(pair[0]): pair for pair in comm_pairs}
        self.link_order = tuple(sorted(allocator.link_loads_dict))
        self.edges_by_tag: Dict[int, List[_TreeEdge]] = {tag: [] for tag in self.comm_pairs}
        for edge in edges:
            self.edges_by_tag[edge.tag].append(edge)
        self.transfer_time = _transfer_time(allocator.mesh, allocator.profile_bits)
        # Re-routed trees are appended after every existing step so the
        # per-hop scheduler keeps the greedy sweep order for untouched trees.
        self.next_step = max((edge.alloc_step for edge in edges), default=-1) + 1

    def metric(self):
        return self.allocator.link_loads_count

    def tags(self):
        return list(self.comm_pairs)

    def uses(self, tag, link):
        return any(edge.link == link for edge in self.edges_by_tag[tag])

    def remove(self, tag):
        for edge in self.edges_by_tag[tag]:
            self.allocator.link_loads_dict[edge.link] -= self.transfer_time
            self.allocator.link_loads_count[edge.link] -= 1
        self.edges_by_tag[tag] = []

    def reroute(self, tags):
        subset = [self.comm_pairs[tag] for tag in tags]
        self.allocator.record_dijkstra_multicast_path(
            subset, alpha=1.0, beta=100.0, gamma=1.0, long_first=False, deterministic=True,
            initial_link_loads=dict(self.allocator.link_loads_dict),
            initial_link_counts=dict(self.allocator.link_loads_count),
        )
        for tag in tags:
            self.edges_by_tag[tag] = []
        for edge in self.allocator.last_tree_edges:
            self.edges_by_tag[edge.tag].append(_TreeEdge(
                tag=edge.tag, source=edge.source, parent=edge.parent, child=edge.child,
                link=edge.link, link_id=edge.link_id, depth=edge.depth,
                alloc_step=self.next_step + edge.alloc_step, op=edge.op))
        self.next_step += len(self.allocator.last_tree_edges)

    def snapshot(self):
        a = self.allocator
        return (dict(a.link_loads_dict), dict(a.link_loads_count),
                {tag: list(edges) for tag, edges in self.edges_by_tag.items()}, self.next_step)

    def restore(self, snapshot):
        loads, counts, edges, next_step = snapshot
        self.allocator.link_loads_dict.update(loads)
        self.allocator.link_loads_count.update(counts)
        self.edges_by_tag = {tag: list(value) for tag, value in edges.items()}
        self.next_step = next_step

    def route_signature(self, tag):
        return frozenset(edge.link for edge in self.edges_by_tag[tag])

    def finalize(self) -> List[_TreeEdge]:
        """Edges in allocation-step order, renumbered densely."""
        ordered = sorted((edge for edges in self.edges_by_tag.values() for edge in edges),
                         key=lambda e: (e.alloc_step, e.tag, e.depth))
        return [_TreeEdge(tag=edge.tag, source=edge.source, parent=edge.parent,
                          child=edge.child, link=edge.link, link_id=edge.link_id,
                          depth=edge.depth, alloc_step=step, op=edge.op)
                for step, edge in enumerate(ordered)]


def _trees_from_edges(edges: Sequence[_TreeEdge]) -> Dict[int, Dict[int, List[int]]]:
    trees: Dict[int, Dict[int, List[int]]] = {}
    for edge in edges:
        trees.setdefault(edge.tag, {}).setdefault(edge.parent, []).append(edge.child)
    return {tag: {parent: sorted(children) for parent, children in sorted(tree.items())}
            for tag, tree in trees.items()}


def _allocate_bald_allgather(
    mesh: Mesh2D,
    chunk_bits: int,
    alpha: float,
    beta: float,
    gamma: float,
    initial_link_loads: Optional[Dict[LinkKey, float]] = None,
    initial_link_counts: Optional[Dict[LinkKey, int]] = None,
    backtrack_iterations: int = 0,
    backtrack_seed: int = DEFAULT_SEED,
    backtrack_stats: Optional[Dict[str, object]] = None,
) -> Tuple[int, float, Dict[int, Dict[int, List[int]]], List[_TreeEdge]]:
    allocator = BaldMeshAllocator(mesh, profile_bits=chunk_bits)
    comm_pairs = _allgather_comm_pairs(mesh, chunk_bits)
    max_load, total_load, trees, _comm_pair_dict = allocator.record_dijkstra_multicast_path(
        comm_pairs,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        long_first=True,
        deterministic=True,
        initial_link_loads=initial_link_loads,
        initial_link_counts=initial_link_counts,
    )
    edges = allocator.last_tree_edges
    if backtrack_iterations > 0:
        adapter = _AllGatherBacktrackAdapter(allocator, comm_pairs, edges)
        stats = iterate_backtracking(adapter, len(allocator.profile.nodes),
                                     backtrack_iterations, seed=backtrack_seed)
        if backtrack_stats is not None:
            backtrack_stats.update(stats)
        edges = adapter.finalize()
        trees = _trees_from_edges(edges)
        max_load = max(allocator.link_loads_count.values(), default=0)
        total_load = sum(allocator.link_loads_dict.values())
    _validate_allgather_trees(mesh, trees)
    return max_load, total_load, trees, edges


def _edge_load_dicts(
    mesh: Mesh2D,
    edges: Sequence[_TreeEdge],
    workload_bits: int,
) -> Tuple[Dict[LinkKey, float], Dict[LinkKey, int]]:
    loads: Dict[LinkKey, float] = {
        (link.src_card, link.dst_card): 0.0 for link in mesh.links
    }
    counts: Dict[LinkKey, int] = {
        (link.src_card, link.dst_card): 0 for link in mesh.links
    }
    transfer_time = _transfer_time(mesh, workload_bits)
    for edge in edges:
        if edge.link not in loads:
            raise ValueError(f"edge uses non-mesh link {edge.link}")
        loads[edge.link] += transfer_time
        counts[edge.link] += 1
    return loads, counts


def _reverse_ag_edges(mesh: Mesh2D, ag_edges: Sequence[_TreeEdge]) -> List[_TreeEdge]:
    rs_edges: List[_TreeEdge] = []
    for edge in ag_edges:
        if edge.op != "ag":
            raise ValueError(f"cannot reverse non-AG edge {edge}")
        reverse_link = (edge.child, edge.parent)
        reverse_link_id = mesh.get_link(reverse_link[0], reverse_link[1])
        if reverse_link_id is None:
            raise ValueError(f"reverse link {reverse_link} is not in the mesh")
        rs_edges.append(
            _TreeEdge(
                tag=edge.tag,
                source=edge.source,
                parent=edge.parent,
                child=edge.child,
                link=reverse_link,
                link_id=reverse_link_id,
                depth=edge.depth,
                alloc_step=edge.alloc_step,
                op="rs",
            )
        )
    return rs_edges


def _validate_reversed_rs_edges(
    ag_edges: Sequence[_TreeEdge],
    rs_edges: Sequence[_TreeEdge],
) -> None:
    expected = {
        (edge.tag, edge.source, edge.parent, edge.child, (edge.child, edge.parent))
        for edge in ag_edges
    }
    actual = {
        (edge.tag, edge.source, edge.parent, edge.child, edge.link)
        for edge in rs_edges
    }
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"RS is not the exact reverse of AG; missing={missing[:5]}, "
            f"extra={extra[:5]}"
        )


def build_bald_allgather_schedule(
    mesh: Mesh2D,
    data_bits: int,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    backtrack_iterations: int = 0,
    backtrack_seed: int = DEFAULT_SEED,
) -> BaldScheduleResult:
    """Allocate and schedule BALD AllGather trees without creating events."""
    if data_bits <= 0:
        raise ValueError(f"data_bits must be > 0, got {data_bits}")

    # AllGather runs over the surviving cards only.
    chunk_bits = max(1, math.ceil(data_bits / len(mesh.alive_card_ids())))
    stats: Dict[str, object] = {}
    max_load, total_load, trees, ag_edges = _allocate_bald_allgather(
        mesh,
        chunk_bits,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        backtrack_iterations=backtrack_iterations,
        backtrack_seed=backtrack_seed,
        backtrack_stats=stats,
    )
    scheduled_edges = _schedule_tree_edges(ag_edges)

    return BaldScheduleResult(
        chunk_bits=chunk_bits,
        max_link_count=max_load,
        total_link_load=total_load,
        trees=trees,
        scheduled_edges=scheduled_edges,
        backtrack_stats=stats or None,
    )


def build_bald_ar_schedule(
    mesh: Mesh2D,
    data_bits: int,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    refine_iters: int = 1,
) -> BaldScheduleResult:
    """Build a combined AG + reversed-RS schedule.

    The low-complexity refinement is:

        AG0 = BALD()
        RS0 = reverse(AG0)
        AG1 = BALD(initial_load=RS0)
        RS1 = reverse(AG1)

    ``refine_iters`` controls how many AG reallocations use the previous
    reversed-RS load as background pressure.  The final RS is always the
    exact reverse of the final AG.
    """
    if data_bits <= 0:
        raise ValueError(f"data_bits must be > 0, got {data_bits}")
    if refine_iters < 0:
        raise ValueError(f"refine_iters must be >= 0, got {refine_iters}")

    chunk_bits = max(1, math.ceil(data_bits / mesh.num_cards))
    _max_load, _total_load, trees, ag_edges = _allocate_bald_allgather(
        mesh,
        chunk_bits,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )

    for _ in range(refine_iters):
        rs_seed_edges = _reverse_ag_edges(mesh, ag_edges)
        initial_loads, initial_counts = _edge_load_dicts(
            mesh,
            rs_seed_edges,
            chunk_bits,
        )
        _max_load, _total_load, trees, ag_edges = _allocate_bald_allgather(
            mesh,
            chunk_bits,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            initial_link_loads=initial_loads,
            initial_link_counts=initial_counts,
        )

    rs_edges = _reverse_ag_edges(mesh, ag_edges)
    _validate_reversed_rs_edges(ag_edges, rs_edges)
    combined_edges = list(ag_edges) + rs_edges
    scheduled_edges = _schedule_tree_edges(combined_edges)
    loads, counts = _edge_load_dicts(mesh, combined_edges, chunk_bits)

    return BaldScheduleResult(
        chunk_bits=chunk_bits,
        max_link_count=max(counts.values(), default=0),
        total_link_load=sum(loads.values()),
        trees=trees,
        scheduled_edges=scheduled_edges,
    )


def _source_color(source: int, num_sources: int) -> str:
    if num_sources <= 0:
        return "#cccccc"
    hue = (source * 360.0 / num_sources + 17.0) % 360.0
    return f"hsl({hue:.1f}, 58%, 72%)"


def _escape_svg_text(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def visualize_bald_schedule(
    mesh: Mesh2D,
    scheduled_edges: Sequence[_ScheduledEdge],
    output_path: str,
    title: Optional[str] = None,
) -> None:
    """Render a BALD schedule as an SVG grid: x = slot, y = directed link."""
    links = [
        (link.src_card, link.dst_card)
        for link in sorted(mesh.links, key=lambda item: item.link_id)
    ]
    schedule: Dict[LinkKey, Dict[int, _TreeEdge]] = {link: {} for link in links}
    for item in scheduled_edges:
        edge = item.edge
        slots = schedule.setdefault(edge.link, {})
        if item.slot in slots:
            raise ValueError(
                f"two BALD edges scheduled on link {edge.link} at slot {item.slot}"
            )
        slots[item.slot] = edge

    total_slots = 0
    for slots in schedule.values():
        if slots:
            total_slots = max(total_slots, max(slots.keys()) + 1)

    text_color = "#263238"
    grid_color = "#d9dee3"
    cell_w, cell_h = 32, 24
    margin_l, margin_t, margin_b = 86, 64, 72

    grid_w = total_slots * cell_w
    grid_h = len(links) * cell_h
    svg_w = max(520, margin_l + grid_w + 24)
    svg_h = margin_t + grid_h + margin_b
    plot_title = title or f"BALD AllGather {mesh.rows}x{mesh.cols}"

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}" font-family="sans-serif" font-size="11">'
    )
    parts.append(
        '<defs>'
        '<pattern id="rs_hatch" patternUnits="userSpaceOnUse" '
        'width="6" height="6" patternTransform="rotate(45)">'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="#263238" '
        'stroke-width="1.1" stroke-opacity="0.45"/>'
        '</pattern>'
        '</defs>'
    )
    parts.append(f'<rect width="{svg_w}" height="{svg_h}" fill="white"/>')
    parts.append(
        f'<text x="{margin_l}" y="22" fill="{text_color}" '
        f'font-size="14" font-weight="700">{_escape_svg_text(plot_title)}</text>'
    )
    parts.append(
        f'<text x="{margin_l}" y="38" fill="{text_color}" fill-opacity="0.72">'
        f'slots={total_slots}, links={len(links)}, cells show op/source/depth</text>'
    )

    for t in range(total_slots):
        cx = margin_l + t * cell_w + cell_w / 2
        parts.append(
            f'<text x="{cx}" y="{margin_t - 8}" text-anchor="middle" '
            f'fill="{text_color}">{t}</text>'
        )

    for row, link in enumerate(links):
        cy = margin_t + row * cell_h + cell_h / 2 + 4
        parts.append(
            f'<text x="{margin_l - 6}" y="{cy}" text-anchor="end" '
            f'fill="{text_color}">{link[0]}-&gt;{link[1]}</text>'
        )

    for row in range(len(links) + 1):
        y = margin_t + row * cell_h
        parts.append(
            f'<line x1="{margin_l}" y1="{y}" x2="{margin_l + grid_w}" y2="{y}" '
            f'stroke="{grid_color}" stroke-width="1"/>'
        )
    for t in range(total_slots + 1):
        x = margin_l + t * cell_w
        parts.append(
            f'<line x1="{x}" y1="{margin_t}" x2="{x}" y2="{margin_t + grid_h}" '
            f'stroke="{grid_color}" stroke-width="1"/>'
        )

    for row, link in enumerate(links):
        for slot, edge in schedule.get(link, {}).items():
            x = margin_l + slot * cell_w
            y = margin_t + row * cell_h
            color = _source_color(edge.source, mesh.num_cards)
            tooltip = (
                f"slot {slot}: {edge.op.upper()} root {edge.source}, "
                f"logical {edge.parent}->{edge.child}, "
                f"link {edge.link[0]}->{edge.link[1]}, depth {edge.depth}, "
                f"alloc_step {edge.alloc_step}"
            )
            parts.append(
                f'<rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" '
                f'height="{cell_h - 2}" fill="{color}" rx="3" ry="3">'
                f'<title>{_escape_svg_text(tooltip)}</title></rect>'
            )
            if edge.op == "rs":
                parts.append(
                    f'<rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" '
                    f'height="{cell_h - 2}" fill="url(#rs_hatch)" '
                    f'rx="3" ry="3"/>'
                )
            parts.append(
                f'<text x="{x + cell_w / 2}" y="{y + 11}" text-anchor="middle" '
                f'fill="{text_color}" font-weight="700" font-size="10">'
                f'{edge.source}</text>'
            )
            parts.append(
                f'<text x="{x + cell_w / 2}" y="{y + 21}" text-anchor="middle" '
                f'fill="{text_color}" fill-opacity="0.65" font-size="8">'
                f'{edge.op[0]}{edge.depth}</text>'
            )

    legend_y = margin_t + grid_h + 20
    parts.append(
        f'<rect x="{margin_l}" y="{legend_y - 12}" width="32" height="24" '
        f'fill="{_source_color(0, mesh.num_cards)}" stroke="{grid_color}" '
        f'rx="3" ry="3"/>'
    )
    parts.append(
        f'<text x="{margin_l + 16}" y="{legend_y - 1}" text-anchor="middle" '
        f'fill="{text_color}" font-weight="700" font-size="10">src</text>'
    )
    parts.append(
        f'<text x="{margin_l + 16}" y="{legend_y + 9}" text-anchor="middle" '
        f'fill="{text_color}" fill-opacity="0.65" font-size="8">d#</text>'
    )
    parts.append(
        f'<text x="{margin_l + 44}" y="{legend_y}" fill="{text_color}">'
        f'color and top label = source/root; bottom label = a-depth or r-depth'
        f'</text>'
    )
    hatch_x = margin_l + 380
    parts.append(
        f'<rect x="{hatch_x}" y="{legend_y - 12}" width="32" height="24" '
        f'fill="#eeeeee" stroke="{grid_color}" rx="3" ry="3"/>'
    )
    parts.append(
        f'<rect x="{hatch_x}" y="{legend_y - 12}" width="32" height="24" '
        f'fill="url(#rs_hatch)" rx="3" ry="3"/>'
    )
    parts.append(
        f'<text x="{hatch_x + 42}" y="{legend_y}" fill="{text_color}">'
        f'hatch = RS</text>'
    )

    parts.append("</svg>")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(parts))


def save_bald_schedule_svg(
    mesh: Mesh2D,
    data_bits: int,
    output_path: Optional[str] = None,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
) -> str:
    """Build the BALD schedule and save its SVG visualization."""
    result = build_bald_allgather_schedule(
        mesh,
        data_bits,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    if output_path is None:
        output_dir = os.path.join(os.path.dirname(__file__), "pic")
        output_path = os.path.join(
            output_dir,
            f"{mesh.rows}x{mesh.cols}_bald_schedule.svg",
        )
    title = (
        f"BALD AllGather {mesh.rows}x{mesh.cols}: "
        f"chunk={result.chunk_bits} bits, "
        f"max_link_count={result.max_link_count}, "
        f"makespan={result.makespan_slots}"
    )
    visualize_bald_schedule(
        mesh,
        result.scheduled_edges,
        output_path=output_path,
        title=title,
    )
    return output_path


def save_bald_ar_schedule_svg(
    mesh: Mesh2D,
    data_bits: int,
    output_path: Optional[str] = None,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    refine_iters: int = 1,
) -> str:
    """Build the combined BALD AG+RS schedule and save its SVG visualization."""
    result = build_bald_ar_schedule(
        mesh,
        data_bits,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        refine_iters=refine_iters,
    )
    if output_path is None:
        output_dir = os.path.join(os.path.dirname(__file__), "pic")
        output_path = os.path.join(
            output_dir,
            f"{mesh.rows}x{mesh.cols}_bald_ar_schedule.svg",
        )
    title = (
        f"BALD AG+RS {mesh.rows}x{mesh.cols}: "
        f"chunk={result.chunk_bits} bits, "
        f"max_link_count={result.max_link_count}, "
        f"makespan={result.makespan_slots}, refine={refine_iters}"
    )
    visualize_bald_schedule(
        mesh,
        result.scheduled_edges,
        output_path=output_path,
        title=title,
    )
    return output_path


def allgather_bald(
    mesh: Mesh2D,
    data_bits: int,
    start_time: int = 0,
    order: int = 0,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    verbose: bool = False,
    backtrack_iterations: int = 0,
    backtrack_seed: int = DEFAULT_SEED,
    implementation: str = "python",
) -> TaskGraph:
    """
    BALD-style AllGather on a 2D mesh.

    Builds one multicast tree per source.  Each tree carries the source's
    ``ceil(data_bits / N)`` chunk to all other nodes.  ``backtrack_iterations``
    enables the BusyBarn backtracking refinement; ``implementation="cpp"``
    runs the allocator in ``build/libbald_backtrack`` (same routes as Python).
    """
    if implementation not in {"python", "cpp"}:
        raise ValueError(f"unknown BALD implementation {implementation!r}")
    if implementation == "cpp":
        from allgather_algorithms.bald_native import build_bald_allgather_schedule_native
        result = build_bald_allgather_schedule_native(
            mesh, data_bits, alpha=alpha, beta=beta, gamma=gamma,
            backtrack_iterations=backtrack_iterations, backtrack_seed=backtrack_seed,
        )
    else:
        result = build_bald_allgather_schedule(
            mesh,
            data_bits,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            backtrack_iterations=backtrack_iterations,
            backtrack_seed=backtrack_seed,
        )
    graph = _build_task_graph(
        mesh,
        result.scheduled_edges,
        workload_bits=result.chunk_bits,
        start_time=start_time,
        order=order,
    )

    if verbose:
        n_alive = len(mesh.alive_card_ids())
        fault_note = (f", faults: {len(mesh.failed_nodes)} nodes / "
                      f"{len(mesh.failed_links)} links") if mesh.has_faults else ""
        print(
            f"  bald: {mesh.rows}x{mesh.cols}, trees={n_alive}{fault_note}, "
            f"chunk={result.chunk_bits} bits, "
            f"max_link_count={result.max_link_count}, "
            f"total_load={result.total_link_load:.1f}, "
            f"makespan={result.makespan_slots} slots, "
            f"tasks={len(graph.tasks)}"
            + (f", backtrack={result.backtrack_stats}" if result.backtrack_stats else "")
        )
    graph.bald_backtrack_stats = result.backtrack_stats

    return graph


def allreduce_bald_ar(
    mesh: Mesh2D,
    data_bits: int,
    start_time: int = 0,
    order: int = 0,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    refine_iters: int = 1,
    verbose: bool = False,
) -> TaskGraph:
    """BALD combined AllGather + reversed ReduceScatter as an IR task graph."""
    result = build_bald_ar_schedule(
        mesh,
        data_bits,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        refine_iters=refine_iters,
    )
    graph = _build_task_graph(
        mesh,
        result.scheduled_edges,
        workload_bits=result.chunk_bits,
        start_time=start_time,
        order=order,
    )

    if verbose:
        ag_count = sum(1 for item in result.scheduled_edges if item.edge.op == "ag")
        rs_count = sum(1 for item in result.scheduled_edges if item.edge.op == "rs")
        print(
            f"  bald-ar: {mesh.rows}x{mesh.cols}, trees={mesh.num_cards}, "
            f"chunk={result.chunk_bits} bits, max_link_count={result.max_link_count}, "
            f"total_load={result.total_link_load:.1f}, "
            f"makespan={result.makespan_slots} slots, "
            f"ag_edges={ag_count}, rs_edges={rs_count}, tasks={len(graph.tasks)}"
        )

    return graph


if __name__ == "__main__":
    import argparse

    def _parse_shape(value: str) -> Tuple[int, int]:
        try:
            rows_s, cols_s = value.lower().split("x", 1)
            rows, cols = int(rows_s), int(cols_s)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "mesh shape must look like 4x4 or 5x9"
            ) from exc
        if rows <= 0 or cols <= 0:
            raise argparse.ArgumentTypeError("mesh dimensions must be positive")
        return rows, cols

    parser = argparse.ArgumentParser(
        description="BALD AllGather validation and SVG viewer"
    )
    parser.add_argument(
        "--mode",
        choices=("ag", "ar"),
        default="ag",
        help="Visualize/generate AG only or combined AG+RS (default: ag).",
    )
    parser.add_argument(
        "--mesh",
        type=_parse_shape,
        default=None,
        help="Only run one mesh shape, for example 4x4.",
    )
    parser.add_argument(
        "--data-kb",
        type=float,
        default=1.0,
        help="Total AllGather data size in KB per node (default: 1.0).",
    )
    parser.add_argument(
        "--svg",
        action="store_true",
        help="Save BALD schedule SVG(s) to app/allgather_algorithms/pic/.",
    )
    parser.add_argument(
        "--refine-iters",
        type=int,
        default=1,
        help="AG reallocations using reversed-RS background load in AR mode.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="SVG output path. Only valid with --svg and --mesh.",
    )
    args = parser.parse_args()

    if args.output and not (args.svg and args.mesh):
        parser.error("--output requires --svg and --mesh")

    cases = [args.mesh] if args.mesh else [(2, 2), (3, 3), (3, 4), (4, 4)]
    data_bits = max(1, int(args.data_kb * 1024 * 8))

    for rows, cols in cases:
        mesh = Mesh2D(rows, cols, 1.0, 1024.0)
        if args.mode == "ag":
            graph = allgather_bald(
                mesh,
                data_bits=data_bits,
                verbose=True,
            )
            expected = mesh.num_cards * (mesh.num_cards - 1)
            generated = len(graph.tasks)
        else:
            graph = allreduce_bald_ar(
                mesh,
                data_bits=data_bits,
                refine_iters=args.refine_iters,
                verbose=True,
            )
            expected = 2 * mesh.num_cards * (mesh.num_cards - 1)
            generated = len(graph.tasks)
        if generated != expected:
            raise AssertionError(
                f"{rows}x{cols}: expected {expected} items, got {generated}"
            )
        print(f"    generated={generated} tasks")
        if args.svg:
            out_path = args.output if args.output else None
            if args.mode == "ag":
                svg_path = save_bald_schedule_svg(
                    mesh,
                    data_bits,
                    output_path=out_path,
                )
            else:
                svg_path = save_bald_ar_schedule_svg(
                    mesh,
                    data_bits,
                    output_path=out_path,
                    refine_iters=args.refine_iters,
                )
            print(f"    svg={svg_path}")
