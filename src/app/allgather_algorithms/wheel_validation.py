"""Independent source/half-aware validation of emitted Wheel task graphs.

Unlike union-graph reachability, this checks that each send causally follows
receipt of that same shard at its sender. It also checks live physical hops,
complete shard coverage, DAG acyclicity, and serialization of each link.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import heapq
import math
import re

from description.tasks import P2P

_IDENTITY = re.compile(r"_(cw|ccw|full)_src(\d+)_")
_CHUNK = re.compile(r"_chunk(\d+)of(\d+)_")


@dataclass(frozen=True)
class WheelValidation:
    survivors: int
    tasks: int
    makespan_ns: float
    max_link_bits: int
    dependency_depth: int
    cut_lower_bound_ns: float
    packet_lower_bound_ns: float | None = None


def _cut_bound(mesh, nodes, shard_bits):
    """Bandwidth-only lower bound from node, straight, and bridge cuts.

    This is a sampled bandwidth bound in general. For uniform non-wrapping
    2D grid subgraphs, singleton and bridge cuts attain the exact bandwidth
    bound (an extremal grid vertex has degree <= 2). It is not an exact
    finite-message makespan or latency bound. The bridge oracle here uses
    edge-deletion BFS independently of the geometric Wheel constructor.
    """
    edges = []
    for a in nodes:
        for b in nodes:
            if a < b and mesh.get_link(a, b) is not None:
                edges.append((a, b))
    cuts = [{node} for node in nodes]
    cuts += [{node for node in nodes if node // mesh.cols < row}
             for row in range(1, mesh.rows)]
    cuts += [{node for node in nodes if node % mesh.cols < col}
             for col in range(1, mesh.cols)]
    adjacency = defaultdict(list)
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    # Independent edge-deletion BFS identifies bridge cuts without calling
    # either Wheel constructor or the DFS connectivity analyzer.
    for a, b in edges:
        seen = {a}
        queue = deque([a])
        while queue:
            node = queue.popleft()
            for neighbor in adjacency[node]:
                if (min(node, neighbor), max(node, neighbor)) == (a, b):
                    continue
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        if len(seen) != len(nodes):
            cuts.append(seen)
    bound = 0.0
    for cut in cuts:
        if not cut or len(cut) == len(nodes):
            continue
        capacity = sum((a in cut) != (b in cut) for a, b in edges)
        if capacity == 0:
            raise ValueError("disconnected participant set in Wheel validation")
        bound = max(bound, shard_bits * max(len(cut), len(nodes) - len(cut))
                    / (capacity * mesh.link_bandwidth))
    return bound


def _packet_bound(mesh, nodes, per_node, cut_bound, line_mode):
    """Independent physical oracle: delete edges and measure BFS distances."""
    if len(nodes) == 1:
        return 0.0
    sizes = [per_node] if line_mode else [s for s in ((per_node + 1) // 2, per_node // 2) if s]
    factor = cut_bound * mesh.link_bandwidth / per_node
    slots = math.ceil(factor * len(sizes) - 1e-9)
    if line_mode and factor < len(nodes) - 1 - 1e-9:
        adjacency = {v: sorted(w for w in nodes if mesh.get_link(v, w) is not None) for v in nodes}
        for u in sorted(nodes):
            for v in adjacency[u]:
                if u >= v:
                    continue
                def distances(root):
                    found, queue = {root: 0}, deque([root])
                    while queue:
                        a = queue.popleft()
                        for b in adjacency[a]:
                            if {a, b} == {u, v} or b in found:
                                continue
                            found[b] = found[a] + 1
                            queue.append(b)
                    return found
                left = distances(u)
                if len(left) < len(nodes):
                    right = distances(v)
                    slots = max(slots, len(right) + max(left.values()), len(left) + max(right.values()))
    minimum_duration = math.ceil(min(sizes) / mesh.link_bandwidth) + mesh.link_latency
    return max(cut_bound, slots * minimum_duration)


def validate_wheel_graph(graph, data_bits: int) -> WheelValidation:
    """Validate actual tasks, without trusting the constructor's structures.

    Existing Wheel task names encode the source and half. The verifier checks
    their declared volume against the API payload and follows dependency
    ancestors, so emission order alone cannot make an invalid graph pass.
    """
    mesh = graph.topology
    nodes = set(mesh.alive_card_ids())
    if data_bits <= 0 or not nodes:
        raise ValueError("Wheel validation requires positive payload and survivors")
    if mesh.link_bandwidth <= 0 or mesh.link_latency < 0:
        raise ValueError("invalid link timing")
    tasks = graph.tasks
    by_id = {task.task_id: task for task in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("duplicate task IDs")
    children = defaultdict(list)
    remaining = {}
    ready = []
    identity = {}
    counts = {}
    source_halves = defaultdict(set)
    per_node = (data_bits + len(nodes) - 1) // len(nodes)
    sizes = {"full": per_node, "cw": (per_node + 1) // 2, "ccw": per_node // 2}
    cut_bound = _cut_bound(mesh, nodes, per_node)
    natural = getattr(graph, 'wheel_mode', None) == 'natural'
    line_mode = len(nodes) == 1 or cut_bound * mesh.link_bandwidth / per_node > (len(nodes) - 1) / 2 + 1e-9
    packet_bound = _packet_bound(mesh, nodes, per_node, cut_bound, line_mode) if natural else None
    link_bits = defaultdict(int)
    for task in tasks:
        if not isinstance(task, P2P):
            raise ValueError("Wheel graph contains a non-P2P task")
        match = _IDENTITY.search(task.name)
        if match is None:
            raise ValueError(f"task {task.task_id} has no source/half identity")
        half, root_text = match.groups()
        root = int(root_text)
        if root not in nodes or task.src not in nodes or task.dst not in nodes:
            raise ValueError("Wheel task uses a failed participant")
        chunk_match = _CHUNK.search(task.name)
        if natural:
            if chunk_match:
                raise ValueError('natural Wheel does not subdivide source chunks')
            if (half == 'full') != line_mode:
                raise ValueError('natural Wheel requires one full line chunk or two cyclic halves')
        chunk, count = map(int, chunk_match.groups()) if chunk_match else (0, 1)
        if count < 1 or not 0 <= chunk < count or count > sizes[half]:
            raise ValueError('invalid Wheel chunk identity')
        if counts.setdefault((root, half), count) != count:
            raise ValueError('inconsistent Wheel chunk count')
        source_halves[root].add(half)
        quotient, remainder = divmod(sizes[half], count)
        if task.bits != quotient + (chunk < remainder) or task.bits <= 0:
            raise ValueError("Wheel task has an incorrect shard size")
        if task.bypass is not False or task.path != [(task.src, task.dst)]:
            raise ValueError("Wheel task is not an explicit store-and-forward hop")
        if mesh.get_link(task.src, task.dst) is None:
            raise ValueError("Wheel task uses a failed or absent link")
        if any(dep not in by_id for dep in task.deps):
            raise ValueError("Wheel task has an unknown dependency")
        identity[task.task_id] = (root, half, chunk)
        remaining[task.task_id] = len(task.deps)
        for dep in task.deps:
            children[dep].append(task.task_id)
        if not task.deps:
            heapq.heappush(ready, task.task_id)
        link_bits[(task.src, task.dst)] += task.bits
    completed = set()
    arrivals = {}
    coverage = defaultdict(int)
    previous_link = {}
    end = {}
    depth = {}

    def depends_on(task, predecessor):
        # Emitted Wheel tasks explicitly name their producer and previous
        # link task. Keep an independent ancestry fallback for other valid
        # DAGs, without allocating quadratic all-ancestor bit sets.
        if predecessor in task.deps:
            return True
        pending, seen = list(task.deps), set()
        while pending:
            dep = pending.pop()
            if dep == predecessor:
                return True
            if dep not in seen:
                seen.add(dep)
                pending.extend(by_id[dep].deps)
        return False

    while ready:
        task_id = heapq.heappop(ready)
        task = by_id[task_id]
        completed.add(task_id)
        root, half, chunk = identity[task_id]
        if task.src != root:
            producer = arrivals.get((root, half, chunk, task.src))
            if producer is None or not depends_on(task, producer):
                raise ValueError(f"task {task_id} forwards shard {root}/{half} before receipt")
        token = (root, half, chunk, task.dst)
        if task.dst == root or token in arrivals:
            raise ValueError("Wheel redundantly delivers a source half")
        arrivals[token] = task_id
        coverage[(root, half, task.dst)] |= 1 << chunk
        edge = (task.src, task.dst)
        predecessor = previous_link.get(edge)
        if predecessor is not None and not depends_on(task, predecessor):
            raise ValueError("Wheel directed-link service is not serialized")
        previous_link[edge] = task_id
        duration = math.ceil(task.bits / mesh.link_bandwidth) + mesh.link_latency
        end[task_id] = max(task.start_cycle, max((end[d] for d in task.deps), default=0)) + duration
        depth[task_id] = 1 + max((depth[d] for d in task.deps), default=0)
        for child in children[task_id]:
            remaining[child] -= 1
            if not remaining[child]:
                heapq.heappush(ready, child)
    if len(completed) != len(tasks):
        raise ValueError("Wheel task dependency cycle")
    for root in nodes:
        halves = source_halves[root]
        expected = {'full'} if 'full' in halves else {h for h in ('cw', 'ccw') if sizes[h]}
        if len(nodes) > 1 and halves != expected:
            raise ValueError(f'missing shard or mixed full/half representation for source {root}')
        for destination in nodes - {root}:
            for half in expected:
                count = counts.get((root, half), 1)
                if coverage[(root, half, destination)] != (1 << count) - 1:
                    raise ValueError(f"missing shard {root}/{half} at survivor {destination}")
    return WheelValidation(len(nodes), len(tasks), max(end.values(), default=0),
                           max(link_bits.values(), default=0), max(depth.values(), default=0),
                           cut_bound, packet_bound)


def wheel_graph_signature(graph):
    return tuple((t.task_id, t.src, t.dst, t.bits, tuple(sorted(t.deps)),
                  t.order, t.start_cycle, t.name) for t in graph.tasks)
