"""Wheel on connected surviving meshes: blocks, cycles, and ordered ears.

Faults are removed in one batch. An iterative low-link traversal decomposes
vertices into biconnected blocks (bridges are two-vertex blocks). Each cyclic
block has a root cycle and open ears: paths with new internal vertices and
two distinct existing endpoints. Blocks meet at articulation vertices.

For each source and orientation, open one edge of the root cycle and one
edge per ear, then compose the local trees across the block tree. This gives
one spanning broadcast tree per source/half, even for cycle-line-cycle and
branching supports. Every selected edge is physical and live. No Hamiltonian
search, backtracking, optimizer, or removal of healthy participants is used.

The general schedule terminates on every connected survivor graph. Its
makespan is measured, not assumed to equal the healthy Wheel N-1 bound.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import heapq
from typing import Sequence

from description import TaskGraph

Edge = tuple[int, int]


class DisconnectedWheelError(ValueError):
    """Global AllGather cannot span disconnected surviving participants."""


@dataclass(frozen=True)
class WheelEar:
    path: tuple[int, ...]


@dataclass(frozen=True)
class WheelBlock:
    nodes: tuple[int, ...]
    edges: tuple[Edge, ...]
    cycle: tuple[int, ...] = ()
    ears: tuple[WheelEar, ...] = ()

    @property
    def is_bridge(self) -> bool:
        return len(self.nodes) == 2


@dataclass(frozen=True)
class WheelMultiFaultStructure:
    nodes: tuple[int, ...]
    edges: tuple[Edge, ...]
    blocks: tuple[WheelBlock, ...]
    articulation_points: tuple[int, ...]


def _edge(a: int, b: int) -> Edge:
    return (min(a, b), max(a, b))


def _adjacency(nodes, edges) -> dict[int, tuple[int, ...]]:
    adjacency = {node: [] for node in nodes}
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    return {node: tuple(sorted(neighbors)) for node, neighbors in adjacency.items()}


def _live_graph(mesh):
    nodes = tuple(mesh.alive_card_ids())
    if not nodes:
        raise ValueError("Wheel requires at least one surviving participant")
    edges = []
    for a in nodes:
        row, col = divmod(a, mesh.cols)
        neighbors = []
        if col + 1 < mesh.cols:
            neighbors.append(a + 1)
        if row + 1 < mesh.rows:
            neighbors.append(a + mesh.cols)
        for b in neighbors:
            if mesh.get_link(a, b) is not None and mesh.get_link(b, a) is not None:
                edges.append((a, b))
    edges = tuple(sorted(edges))
    return nodes, edges, _adjacency(nodes, edges)


def _biconnected_blocks(nodes, adjacency) -> list[tuple[Edge, ...]]:
    """Iterative Tarjan edge-stack decomposition; no recursion depth limit."""
    root = nodes[0]
    discovery = {root: 0}
    low = {root: 0}
    parent = {root: None}
    edge_stack: list[Edge] = []
    stack = [(root, iter(adjacency[root]))]
    blocks = []
    while stack:
        node, neighbors = stack[-1]
        neighbor = next(neighbors, None)
        if neighbor is not None:
            if neighbor == parent[node]:
                continue
            if neighbor not in discovery:
                parent[neighbor] = node
                discovery[neighbor] = low[neighbor] = len(discovery)
                edge_stack.append(_edge(node, neighbor))
                stack.append((neighbor, iter(adjacency[neighbor])))
            elif discovery[neighbor] < discovery[node]:
                low[node] = min(low[node], discovery[neighbor])
                edge_stack.append(_edge(node, neighbor))
            continue
        stack.pop()
        ancestor = parent[node]
        if ancestor is None:
            continue
        low[ancestor] = min(low[ancestor], low[node])
        if low[node] >= discovery[ancestor]:
            boundary = _edge(ancestor, node)
            component = []
            while edge_stack:
                edge = edge_stack.pop()
                component.append(edge)
                if edge == boundary:
                    break
            blocks.append(tuple(sorted(component)))
    if len(discovery) != len(nodes):
        raise DisconnectedWheelError(
            f"Wheel surviving graph is disconnected: {len(discovery)} of {len(nodes)} "
            "participants reachable; no healthy participants were discarded"
        )
    return sorted(blocks)


def _canonical_cycle(cycle: Sequence[int]) -> tuple[int, ...]:
    start = cycle.index(min(cycle))
    forward = tuple(cycle[start:]) + tuple(cycle[:start])
    return min(forward, (forward[0], *reversed(forward[1:])))


def _root_cycle(nodes, adjacency, cols: int) -> tuple[int, ...]:
    """Choose the longest fundamental cycle from four fixed geometric DFSes.

    This is a bounded, deterministic candidate set, not longest-cycle search.
    Each DFS examines each edge once; ties use canonical node order.
    """
    best: tuple[int, ...] = ()
    for offsets in ((1, cols, -1, -cols), (cols, 1, -cols, -1),
                    (-1, -cols, 1, cols), (-cols, -1, cols, 1)):
        rank = {offset: index for index, offset in enumerate(offsets)}
        ordered = {node: sorted(adjacency[node], key=lambda v: (rank.get(v - node, 4), v))
                   for node in nodes}
        start = nodes[0]
        path = [start]
        active = {start: 0}
        seen = {start}
        stack = [(start, iter(ordered[start]))]
        while stack:
            node, neighbors = stack[-1]
            neighbor = next(neighbors, None)
            if neighbor is None:
                stack.pop()
                active.pop(node)
                path.pop()
            elif neighbor not in seen:
                seen.add(neighbor)
                active[neighbor] = len(path)
                path.append(neighbor)
                stack.append((neighbor, iter(ordered[neighbor])))
            elif neighbor in active and active[neighbor] < len(path) - 2:
                candidate = _canonical_cycle(path[active[neighbor]:])
                if (-len(candidate), candidate) < (-len(best), best):
                    best = candidate
    if not best:
        raise RuntimeError("cyclic Wheel block has no root cycle")
    return best


def _open_ears(nodes, adjacency, cycle) -> tuple[WheelEar, ...]:
    """Add deterministic paths between distinct support vertices.

    In a biconnected block each nonempty outside component has at least two
    distinct support neighbors. A BFS through outside vertices therefore
    produces an ear. Each iteration adds vertices, proving termination.
    """
    support = set(cycle)
    ears = []
    while len(support) < len(nodes):
        candidates = []
        for attach in sorted(support):
            for first in adjacency[attach]:
                if first in support:
                    continue
                parent = {first: attach}
                queue = deque([first])
                found = None
                while queue and found is None:
                    node = queue.popleft()
                    for neighbor in adjacency[node]:
                        if neighbor in support:
                            if neighbor != attach:
                                path = [neighbor, node]
                                while path[-1] != attach:
                                    path.append(parent[path[-1]])
                                found = tuple(reversed(path))
                                break
                        elif neighbor not in parent:
                            parent[neighbor] = node
                            queue.append(neighbor)
                if found is not None:
                    candidates.append(min(found, tuple(reversed(found))))
        if not candidates:
            raise RuntimeError("biconnected Wheel block cannot attach an open ear")
        # Prefer covering more vertices among these bounded shortest-path candidates.
        path = min(candidates, key=lambda candidate: (-len(candidate), candidate))
        ears.append(WheelEar(path))
        support.update(path[1:-1])
    return tuple(ears)


def build_multifault_wheel_structure(mesh) -> WheelMultiFaultStructure:
    nodes, edges, adjacency = _live_graph(mesh)
    blocks = []
    memberships = defaultdict(int)
    for block_edges in _biconnected_blocks(nodes, adjacency):
        block_nodes = tuple(sorted({node for edge in block_edges for node in edge}))
        for node in block_nodes:
            memberships[node] += 1
        if len(block_nodes) == 2:
            blocks.append(WheelBlock(block_nodes, block_edges))
        else:
            local = _adjacency(block_nodes, block_edges)
            cycle = _root_cycle(block_nodes, local, mesh.cols)
            ears = _open_ears(block_nodes, local, cycle)
            blocks.append(WheelBlock(block_nodes, block_edges, cycle, ears))
    return WheelMultiFaultStructure(
        nodes, edges, tuple(blocks),
        tuple(sorted(node for node, count in memberships.items() if count > 1)),
    )


def _block_tree(block: WheelBlock, root: int, reverse: bool) -> tuple[Edge, ...]:
    """Open one edge per cycle/ear; local trees compose through articulations."""
    if block.is_bridge:
        return block.edges
    paths = [tuple(reversed(ear.path)) if reverse else ear.path for ear in block.ears]
    owner = {node: index for index, path in enumerate(paths) for node in path[1:-1]}
    removed = set()
    owner_chain = set()
    anchor = root
    while anchor in owner:
        index = owner[anchor]
        owner_chain.add(index)
        path = paths[index]
        position = path.index(anchor)
        removed.add(_edge(path[position], path[position + 1]))
        anchor = path[0]
    ring = block.cycle
    position = ring.index(anchor)
    removed.add(_edge(anchor, ring[(position + (1 if reverse else -1)) % len(ring)]))
    tree = {_edge(a, b) for a, b in zip(ring, (*ring[1:], ring[0]))} - removed
    included = set(ring)
    for index, path in enumerate(paths):
        if index not in owner_chain:
            adjacency = _adjacency(included, tree)
            distances = {root if root in included else anchor: 0}
            queue = deque(distances)
            while queue:
                node = queue.popleft()
                for neighbor in adjacency[node]:
                    if neighbor not in distances:
                        distances[neighbor] = distances[node] + 1
                        queue.append(neighbor)
            # Earlier arrival determines entry; orientation resolves equal distances.
            if distances[path[0]] <= distances[path[-1]]:
                removed.add(_edge(path[-2], path[-1]))
            else:
                removed.add(_edge(path[0], path[1]))
        tree.update(_edge(a, b) for a, b in zip(path, path[1:])
                    if _edge(a, b) not in removed)
        included.update(path[1:-1])
    if len(tree) != len(block.nodes) - 1:
        raise RuntimeError("Wheel block did not produce a tree")
    return tuple(sorted(tree))


def _broadcast_trees(structure):
    memberships = defaultdict(list)
    for index, block in enumerate(structure.blocks):
        for node in block.nodes:
            memberships[node].append(index)
    cache = {}
    for root in structure.nodes:
        for half, reverse in (("cw", False), ("ccw", True)):
            visited = set()
            queue = deque([(index, root) for index in memberships[root]])
            edges = set()
            while queue:
                index, entry = queue.popleft()
                if index in visited:
                    continue
                visited.add(index)
                key = (index, entry, reverse)
                if key not in cache:
                    cache[key] = _block_tree(structure.blocks[index], entry, reverse)
                edges.update(cache[key])
                for node in structure.blocks[index].nodes:
                    queue.extend((other, node) for other in memberships[node] if other not in visited)
            if len(edges) != len(structure.nodes) - 1:
                raise RuntimeError("composed Wheel support is not a spanning tree")
            yield root, half, edges


def _schedule_transfers(transfers, *, root_order=None) -> int:
    """Finite ready-queue list scheduling; children start in a later slot.

    Only ready transfers compete on a directed link. Every nonempty ready
    queue serves once per slot, so a finite acyclic graph always completes.
    Unlike specialized healthy schedules, there is no prescribed N-1 limit.
    """
    tails = [1] * len(transfers)
    for index in range(len(transfers) - 1, -1, -1):
        if transfers[index].children:
            tails[index] += max(tails[child] for child in transfers[index].children)
    remaining = [len(transfer.deps) for transfer in transfers]
    ready = defaultdict(list)

    def enqueue(index):
        transfer = transfers[index]
        rank = root_order[transfer.root] if root_order is not None else transfer.root
        heapq.heappush(ready[(transfer.src, transfer.dst)],
                       (-tails[index], rank, transfer.half, index))

    for index, count in enumerate(remaining):
        if count == 0:
            enqueue(index)
    completed = 0
    slot = 0
    while ready:
        selected = [heapq.heappop(ready[edge])[-1] for edge in sorted(ready)]
        ready = defaultdict(list, {edge: queue for edge, queue in ready.items() if queue})
        for index in selected:
            transfers[index].slot = slot
            for child in transfers[index].children:
                remaining[child] -= 1
                if remaining[child] == 0:
                    enqueue(child)
        completed += len(selected)
        slot += 1
    if completed != len(transfers):
        raise RuntimeError("Wheel transfer dependency cycle")
    return slot


def allgather_wheel_multifault(mesh, data_bits: int, start_time: int = 0,
                              order: int = 0, verbose: bool = False) -> TaskGraph:
    if data_bits <= 0:
        raise ValueError("data_bits must be positive")
    structure = build_multifault_wheel_structure(mesh)
    return _schedule_wheel_structure(mesh, structure, data_bits, start_time, order, verbose)


def _schedule_wheel_structure(mesh, structure, data_bits, start_time=0, order=0,
                              verbose=False, mode="multifault", tree_emitter=None):
    """Common broadcast/list scheduler; topology construction is separate."""
    from allgather_algorithms.wheel import _WheelScheduleBuilder, _append_rooted_tree_transfers

    if data_bits <= 0:
        raise ValueError("data_bits must be positive")
    n = len(structure.nodes)
    per_node = (data_bits + n - 1) // n
    sizes = {"cw": (per_node + 1) // 2, "ccw": per_node // 2}
    transfers = []
    emit_tree = tree_emitter or _append_rooted_tree_transfers
    if all(block.is_bridge for block in structure.blocks):
        # No cycle offers orientation diversity: one full-shard tree avoids
        # paying two startups for identical half-shard routes.
        trees = ((root, "full", set(structure.edges)) for root in structure.nodes)
        sizes["full"] = per_node
    else:
        trees = _broadcast_trees(structure)
    for root, half, edges in trees:
        if sizes[half]:
            emit_tree(transfers, set(structure.nodes), edges, root, half, mode)
    rounds = _schedule_transfers(transfers)
    builder = _WheelScheduleBuilder(mesh, start_time=start_time, order=order)
    task_ids = {}
    for index in sorted(range(len(transfers)), key=lambda i: (transfers[i].slot, i)):
        transfer = transfers[index]
        task_ids[index] = builder.send(
            transfer.src, transfer.dst, sizes[transfer.half],
            deps=(task_ids[dep] for dep in transfer.deps), order_offset=transfer.slot,
            name=f"wheel_{mode}_{transfer.half}_src{transfer.root}_"
                 f"slot{transfer.slot}_{transfer.src}to{transfer.dst}",
        )
    graph = builder.graph
    graph.wheel_structure = structure
    graph.wheel_rounds = rounds
    graph.wheel_mode = mode
    if verbose:
        print(f"Wheel: {mode} survivors={n}, blocks={len(structure.blocks)}, "
              f"bridges={sum(block.is_bridge for block in structure.blocks)}, "
              f"ears={sum(len(block.ears) for block in structure.blocks)}, "
              f"rounds={rounds}, tasks={len(graph.tasks)}")
    return graph
