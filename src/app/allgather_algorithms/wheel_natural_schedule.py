"""Natural Wheel schedules: two cyclic halves or one full line chunk.

Construction follows explicit cycle/ear parents and leaf elimination on the
block incidence tree. It does not search the physical graph with BFS/DFS.
The bandwidth certificate is for uniform full-duplex non-wrapping 2D grids;
it separates optimal link traffic from finite-packet completion time.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import heapq
import math

from allgather_algorithms.wheel_multifault import _schedule_transfers


@dataclass(frozen=True)
class WheelBandwidth:
    regime: str
    cut_nodes: tuple[int, ...]
    cut_edges: tuple[tuple[int, int], ...]
    cut_bound_bits: float
    cut_bound_ns: float
    max_link_bits: int
    traffic_gap_bits: float
    traffic_optimal: bool
    chunks_per_source: int
    link_load_slots: int
    scheduling_gap_slots: int
    makespan_ns: float
    completion_ratio: float
    tree_rule: str
    construction_order: str
    packet_bound_slots: int
    packet_bound_ns: float
    completion_gap_ns: float
    completion_optimal: bool


def _leaf_parents(adjacency, root):
    """Orient a known tree toward root by repeatedly removing other leaves."""
    degree = {n: len(v) for n, v in adjacency.items()}
    leaves = [n for n in adjacency if n != root and degree[n] == 1]
    heapq.heapify(leaves)
    removed, parent, order = set(), {root: None}, []
    while leaves:
        node = heapq.heappop(leaves)
        remaining = [v for v in adjacency[node] if v not in removed]
        if len(remaining) != 1:
            raise RuntimeError('block incidence graph is not a tree')
        following = remaining[0]
        parent[node] = following
        order.append(node)
        removed.add(node)
        degree[following] -= 1
        if following != root and degree[following] == 1:
            heapq.heappush(leaves, following)
    if len(parent) != len(adjacency):
        raise RuntimeError('block incidence tree is disconnected or cyclic')
    return parent, order


def _incidence(structure):
    # Real vertices and block vertices occupy different tuple namespaces.
    adjacency = {(0, n): [] for n in structure.nodes}
    for i, block in enumerate(structure.blocks):
        key = (1, i)
        adjacency[key] = [(0, n) for n in block.nodes]
        for n in block.nodes:
            adjacency[0, n].append(key)
    return adjacency


def _bridge_sides(structure):
    nodes = structure.nodes
    incidence = _incidence(structure)
    parents, order = _leaf_parents(incidence, (0, nodes[0]))
    descendants = {key: ({key[1]} if key[0] == 0 else set()) for key in incidence}
    cuts = []
    for key in order:
        if key[0] == 1 and structure.blocks[key[1]].is_bridge:
            a = tuple(sorted(descendants[key]))
            b = tuple(n for n in nodes if n not in descendants[key])
            cuts.append((structure.blocks[key[1]].edges[0], a, b))
        descendants[parents[key]].update(descendants[key])
    return cuts


def bandwidth_cut(structure):
    """Exact *bandwidth-only* uniform-grid cut, not a finite-time optimum."""
    nodes = structure.nodes
    if len(nodes) == 1:
        return 'singleton', (), (), 0.0
    candidates = [(max(len(a), len(b)), min(a, b), (edge,))
                  for edge, a, b in _bridge_sides(structure)]
    if candidates:
        volume, side, edges = min(candidates, key=lambda item: (-item[0], item[1], item[2]))
        return 'bridge', side, edges, float(volume)
    # An extremal vertex has degree <= 2; without bridges its degree is 2.
    degrees = Counter(n for edge in structure.edges for n in edge)
    node = min(n for n in nodes if degrees[n] == 2)
    edges = tuple(e for e in structure.edges if node in e)
    return 'two-link', (node,), edges, (len(nodes) - 1) / 2


def packet_bound_slots(structure, nonempty_chunks):
    """Physical lower bound for intact equal-duration packets.

    For a bridge into A, all |B|*K packets must cross, and the final packet
    must still reach the farthest vertex of A. Thus T >= |B|*K + ecc_A(entry).
    Distances use arithmetic metric closure, not BFS/DFS or selected routes.
    A bound match proves optimality; a gap does not prove suboptimality.
    """
    n = len(structure.nodes)
    _, _, _, factor = bandwidth_cut(structure)
    result = math.ceil(factor * nonempty_chunks)
    cuts = _bridge_sides(structure)
    if not cuts or factor == n - 1:
        return result
    # Usually a physical leaf already proves N-1 full slots. Only bridges
    # between cyclic regions need the stronger distance-aware certificate.
    nodes = structure.nodes
    index = {v: i for i, v in enumerate(nodes)}
    distance = [[0 if i == j else n for j in range(n)] for i in range(n)]
    for a, b in structure.edges:
        distance[index[a]][index[b]] = distance[index[b]][index[a]] = 1
    for k in range(n):
        via = distance[k]
        for row in distance:
            before = row[k]
            if before < n:
                for j in range(n):
                    row[j] = min(row[j], before + via[j])
    for (u, v), a, b in cuts:
        entry_a, entry_b = (u, v) if u in a else (v, u)
        radius_a = max(distance[index[entry_a]][index[w]] for w in a)
        radius_b = max(distance[index[entry_b]][index[w]] for w in b)
        result = max(result, len(b) * nonempty_chunks + radius_a,
                     len(a) * nonempty_chunks + radius_b)
    return result


def oriented_block_parents(block, root, reverse=False, injection=False):
    """Open directed ears without choosing different directions per source.

    A source inside a->...->b continues toward b; open the edge BEFORE
    the source and continue its owning-ear chain from b. Other ears always
    enter at a and open their final edge into b. Reverse all arcs for ccw.
    """
    if block.is_bridge:
        return {n: root for n in block.nodes if n != root}
    ring = tuple(reversed(block.cycle)) if reverse else block.cycle
    paths = [tuple(reversed(e.path)) if reverse else e.path for e in block.ears]
    owner = {n: i for i, path in enumerate(paths) for n in path[1:-1]}
    removed, chain, anchor = set(), set(), root
    while anchor in owner:
        i = owner[anchor]
        chain.add(i)
        path = paths[i]
        position = path.index(anchor)
        if injection:
            # Original single-fault Wheel: line-source data first travels
            # toward its orientation's entry; ring sources tap the line in
            # the other direction. Validate its global load before use.
            removed.add((anchor, path[position + 1]))
            anchor = path[0]
        else:
            removed.add((path[position - 1], anchor))
            anchor = path[-1]
    position = ring.index(anchor)
    removed.add((ring[position - 1], anchor))
    arcs = list(zip(ring, (*ring[1:], ring[0])))
    for i, path in enumerate(paths):
        if i not in chain:
            removed.add((path[-2], path[-1]))
        arcs.extend(zip(path, path[1:]))
    if injection:
        # The opened support is an explicit undirected tree. Leaf removal
        # supplies its parent pointers; no physical route search is needed.
        adjacency = {n: [] for n in block.nodes}
        opened = {tuple(sorted(e)) for e in removed}
        for a, b in arcs:
            if tuple(sorted((a, b))) not in opened:
                adjacency[a].append(b)
                adjacency[b].append(a)
        parents, _ = _leaf_parents(adjacency, root)
        del parents[root]
        return parents
    parents = {}
    for a, b in arcs:
        if (a, b) not in removed:
            if b in parents or b == root:
                raise RuntimeError('oriented Wheel tree has duplicate incoming arcs')
            parents[b] = a
    if set(parents) != set(block.nodes) - {root}:
        raise RuntimeError('oriented Wheel tree misses vertices')
    return parents


def broadcast_parents(structure, injection=False):
    incidence = _incidence(structure)
    cache = {}
    for root in structure.nodes:
        toward_root, _ = _leaf_parents(incidence, (0, root))
        for half, reverse in (('cw', False), ('ccw', True)):
            parents = {}
            for i, block in enumerate(structure.blocks):
                entry = toward_root[1, i][1]
                key = (i, entry, reverse)
                if key not in cache:
                    cache[key] = oriented_block_parents(block, entry, reverse, injection)
                local = cache[key]
                if set(local) & set(parents):
                    raise RuntimeError('two blocks assign the same incoming arc')
                parents.update(local)
            if set(parents) != set(structure.nodes) - {root}:
                raise RuntimeError('composed Wheel parent map misses vertices')
            yield root, half, parents


def _nested_points(block):
    """Leaf point ears joining a ring vertex to an earlier ring-to-ring line."""
    ring = set(block.cycle)
    owner = {v: ear.path for ear in block.ears for v in ear.path[1:-1]}
    attachments = {v for ear in block.ears for v in (ear.path[0], ear.path[-1])}
    result = []
    for ear in block.ears:
        if len(ear.path) != 3:
            continue
        a, point, b = ear.path
        if point in attachments:
            continue
        for line_node, ring_node, reverse in ((a, b, False), (b, a, True)):
            line = owner.get(line_node)
            if ring_node in ring and line and line[0] in ring and line[-1] in ring:
                result.append((point, line_node, ring_node, reverse, line))
    return tuple(result)


def _connector_parents(block, root, points, prefer_reverse):
    """Pair the two halves at a point-to-line/cycle junction.

    A point's line-injected half branches toward both sides of the line;
    its ring-injected half enters the line from both ring terminals, meeting
    beside the attachment. Other sources give the point one half through
    each connector. The preferred half uses the nearer connector in its
    existing parent tree, and the other half uses the opposite connector.
    """
    parents = {reverse: oriented_block_parents(block, root, reverse, injection=True)
               for reverse in (False, True)}
    for point, line_node, _, reverse, line in points:
        if root != point:
            continue
        path = tuple(reversed(line)) if reverse else line
        at = path.index(line_node)
        # The injected half already follows path[at] back to path[0].
        # Also serve the other internal vertices now, without waiting for
        # a complete ring traversal to return through path[-1].
        for j in range(at + 1, len(path) - 1):
            parents[reverse][path[j]] = path[j - 1]
        # The other half reaches both ring terminals. Cut the line just
        # after the attachment so it covers the two sides in reverse.
        for j in range(1, len(path) - 1):
            parents[not reverse][path[j]] = path[j - 1] if j <= at else path[j + 1]

    def depth(tree, vertex):
        # Follow already constructed parent pointers; no physical route search.
        count = 0
        while vertex in tree:
            vertex = tree[vertex]
            count += 1
            if count > len(tree):
                raise RuntimeError('cycle in connector parent tree')
        return count

    for point, line_node, ring_node, _, _ in points:
        if root == point:
            continue
        preferred = parents[prefer_reverse]
        entry = min((line_node, ring_node), key=lambda v: (depth(preferred, v), v))
        preferred[point] = entry
        parents[not prefer_reverse][point] = ring_node if entry == line_node else line_node
    return parents


def connector_broadcast_parents(structure, prefer_reverse=True):
    """Compose the local nested-point rule with the existing block tree."""
    incidence, cache = _incidence(structure), {}
    points = [_nested_points(block) for block in structure.blocks]
    for root in structure.nodes:
        toward_root, _ = _leaf_parents(incidence, (0, root))
        pair = {False: {}, True: {}}
        for i, block in enumerate(structure.blocks):
            entry = toward_root[1, i][1]
            if (i, entry) not in cache:
                cache[i, entry] = _connector_parents(block, entry, points[i], prefer_reverse)
            for reverse in (False, True):
                pair[reverse].update(cache[i, entry][reverse])
        for half, reverse in (('cw', False), ('ccw', True)):
            yield root, half, pair[reverse]


def _paired_line_parents(block, root, prefer_reverse):
    """Extend the point rule to arbitrary nested two-connector lines.

    Track one entry per half while removing ears in reverse construction
    order. An entry inside a removed line moves to that half's endpoint.
    After orienting the base cycle, restore the lines in construction order:

    * Neither entry inside: feed the entire line in opposite directions.
      The preferred half uses the nearer endpoint in its existing tree.
    * Both entries inside: each half injects toward its own endpoint; its
      remaining segment is supplied from the other endpoint via the support.
    * One entry inside: that half branches along both sides of the line,
      injecting into the support through its endpoint. The other half enters
      from both endpoints, with an opening immediately after the entry.

    The entries are bookkeeping vertices, not new sources or subchunks.
    Each restored tree is rooted at its recorded entry. Within a cyclic
    block, the two trees never use the same directed edge for this source.
    Each directed edge therefore carries at most N-1 equal halves across
    all N sources in bridge-free mode. Completion
    still needs a separate schedule/bound check. No physical route search,
    recursive graph traversal, or repair-sequence backtracking is used.
    """
    if block.is_bridge:
        return [{v: root for v in block.nodes if v != root} for _ in (0, 1)]
    entries = [root, root]
    frames = []
    for ear in reversed(block.ears):
        path = ear.path
        internal = set(path[1:-1])
        inside = tuple(entry in internal for entry in entries)
        frames.append((path, tuple(entries), inside))
        for half in (0, 1):
            if inside[half]:
                entries[half] = path[0] if half == 0 else path[-1]

    parents = []
    for half in (0, 1):
        ring = block.cycle if half == 0 else tuple(reversed(block.cycle))
        parents.append({b: a for a, b in zip(ring, (*ring[1:], ring[0]))
                        if b != entries[half]})

    def depth(tree, vertex):
        count = 0
        while vertex in tree:
            vertex = tree[vertex]
            count += 1
            if count > len(tree):
                raise RuntimeError('cycle in paired line parent tree')
        return count

    for path, entries, inside in reversed(frames):
        if not any(inside):
            a, b = path[0], path[-1]
            entry = min((a, b), key=lambda v: (depth(parents[prefer_reverse], v), v))
            directed = path if entry == a else tuple(reversed(path))
            for j in range(1, len(directed) - 1):
                parents[prefer_reverse][directed[j]] = directed[j - 1]
                parents[not prefer_reverse][directed[j]] = directed[j + 1]
        elif all(inside):
            for half in (0, 1):
                directed = path if half == 0 else tuple(reversed(path))
                at = directed.index(entries[half])
                parents[half][directed[0]] = directed[1]
                for j in range(1, len(directed) - 1):
                    if j != at:
                        parents[half][directed[j]] = directed[j + 1]
        else:
            half = inside.index(True)
            directed = path if half == 0 else tuple(reversed(path))
            at = directed.index(entries[half])
            parents[half][directed[0]] = directed[1]
            for j in range(1, len(directed) - 1):
                if j != at:
                    parents[half][directed[j]] = directed[j + 1] if j < at else directed[j - 1]
                parents[1 - half][directed[j]] = directed[j - 1] if j <= at else directed[j + 1]
    return parents


def line_connector_broadcast_parents(structure, prefer_reverse=True):
    """Compose paired line routing through the existing block incidence tree."""
    incidence, cache = _incidence(structure), {}
    for root in structure.nodes:
        toward_root, _ = _leaf_parents(incidence, (0, root))
        pair = [{}, {}]
        for i, block in enumerate(structure.blocks):
            entry = toward_root[1, i][1]
            if (i, entry) not in cache:
                cache[i, entry] = _paired_line_parents(block, entry, prefer_reverse)
            for half in (0, 1):
                pair[half].update(cache[i, entry][half])
        for half, label in ((0, 'cw'), (1, 'ccw')):
            yield root, label, pair[half]


def _opened_block_edges(block, entry=None, reverse=False):
    if block.is_bridge:
        return set(block.edges)
    ring = tuple(reversed(block.cycle)) if reverse else block.cycle
    paths = [tuple(reversed(e.path)) if reverse else e.path for e in block.ears]
    if entry is None:
        cut = (ring[-1], ring[0])
    else:
        owner = {v: path[0] for path in paths for v in path[1:-1]}
        anchor = entry
        while anchor in owner:
            anchor = owner[anchor]
        start = ring.index(anchor)
        offset = (start + len(ring) // 2) % len(ring)
        cut = (ring[offset], ring[(offset + 1) % len(ring)])
    edges = {tuple(sorted((a, b))) for a, b in zip(ring, (*ring[1:], ring[0]))}
    edges.remove(tuple(sorted(cut)))
    for path in paths:
        edges.update(tuple(sorted(e)) for e in zip(path[:-2], path[1:-1]))
    return edges


def full_broadcast_parents(structure, balanced=False, reverse=False):
    """Original one-connector full-chunk rule, with optional local branching.

    The fixed opened support is a tree: every directed link can send its
    source-side chunks continuously from slot zero, giving N-1 full slots.
    The balanced candidate opens local cycles opposite their entry and may
    exploit surviving links to finish sooner than that line/tree fallback.
    """
    if not balanced:
        adjacency = {v: [] for v in structure.nodes}
        for block in structure.blocks:
            for a, b in sorted(_opened_block_edges(block)):
                adjacency[a].append(b)
                adjacency[b].append(a)
        for root in structure.nodes:
            parents, _ = _leaf_parents(adjacency, root)
            del parents[root]
            yield root, 'full', parents
        return
    incidence, cache = _incidence(structure), {}
    for root in structure.nodes:
        toward_root, _ = _leaf_parents(incidence, (0, root))
        parents = {}
        for i, block in enumerate(structure.blocks):
            entry = toward_root[1, i][1]
            key = (i, entry)
            if key not in cache:
                adjacency = {v: [] for v in block.nodes}
                for a, b in sorted(_opened_block_edges(block, entry, reverse)):
                    adjacency[a].append(b)
                    adjacency[b].append(a)
                local, _ = _leaf_parents(adjacency, entry)
                del local[entry]
                cache[key] = local
            parents.update(cache[key])
        yield root, 'full', parents


def _emit_parents(transfers, parents, root, half):
    """Topologically emit explicit parent pointers, without route discovery."""
    from allgather_algorithms.wheel import _append_transfer
    children = defaultdict(list)
    for node, parent in parents.items():
        children[parent].append(node)
    ready, arrivals = [root], {root: None}
    emitted = set()
    while ready:
        node = heapq.heappop(ready)
        if node in emitted:
            raise RuntimeError('cycle in explicit Wheel parent map')
        emitted.add(node)
        for child in sorted(children[node]):
            arrivals[child] = _append_transfer(transfers, node, child, root, half,
                                               'natural', arrivals[node])
            heapq.heappush(ready, child)
    if emitted != set(parents) | {root}:
        raise RuntimeError('cycle or disconnected explicit Wheel parent map')


def _completion(transfers, sizes, slots, bandwidth, latency):
    ends, links = {}, {}
    for i in sorted(range(len(transfers)), key=lambda i: (slots[i], i)):
        task = transfers[i]
        ready = max((ends[d] for d in task.deps), default=0)
        link = (task.src, task.dst)
        duration = math.ceil(sizes[task.half] / bandwidth) + latency
        ends[i] = max(ready, links.get(link, 0)) + duration
        links[link] = ends[i]
    return max(ends.values(), default=0)


def _plan_transfers(mesh, transfers, sizes, root_order=None):
    _schedule_transfers(transfers, root_order=root_order)
    return _evaluate_plan(mesh, transfers, sizes)


def _evaluate_plan(mesh, transfers, sizes):
    slots = [t.slot for t in transfers]
    load, streams = Counter(), Counter()
    for t in transfers:
        load[t.src, t.dst] += sizes[t.half]
        streams[t.src, t.dst] += 1
    duration = _completion(transfers, sizes, slots, mesh.link_bandwidth, mesh.link_latency)
    return duration, slots, load, max(streams.values(), default=0)


def _ready_full_plan(mesh, structure, sizes, rotate=False):
    """Compile full-chunk forwarding on the existing undirected Wheel support.

    Unlike opening each cycle into a fixed tree, both line/ear connectors
    remain available. Each slot sends an already received source chunk to
    a neighbor that lacks it. Reserve receptions before committing the slot
    so two incoming links cannot deliver the same chunk. This is an offline
    deterministic schedule, not runtime adaptive routing or BFS/DFS.

    The support is connected. If any source is missing somewhere, an edge
    crosses from a holder to a nonholder, so some new reception occurs.
    There are exactly N*(N-1) receptions; no chunk is split or delivered twice.
    This proves termination and delivery, not optimal completion time.
    """
    from allgather_algorithms.wheel import _append_transfer
    nodes = structure.nodes
    n = len(nodes)
    index = {v: i for i, v in enumerate(nodes)}
    edges = set()
    for block in structure.blocks:
        if block.is_bridge:
            edges.update(block.edges)
        else:
            edges.update(tuple(sorted(e)) for e in zip(block.cycle, (*block.cycle[1:], block.cycle[0])))
            for ear in block.ears:
                edges.update(tuple(sorted(e)) for e in zip(ear.path, ear.path[1:]))
    arcs = sorted(edges | {(b, a) for a, b in edges})
    known = {v: 1 << index[v] for v in nodes}
    arrivals = {(v, v): None for v in nodes}
    complete = (1 << n) - 1
    transfers, slot = [], 0
    while any(mask != complete for mask in known.values()):
        pending = {v: 0 for v in nodes}
        sends = []
        for a, b in arcs:
            available = known[a] & ~(known[b] | pending[b])
            if not available:
                continue
            # Two fixed source orders: ascending, or cyclic from the receiver.
            preferred = available >> index[b] << index[b] if rotate else available
            eligible = preferred or available
            bit = eligible & -eligible
            root = nodes[bit.bit_length() - 1]
            pending[b] |= bit
            sends.append((root, a, b))
        if not sends:
            raise RuntimeError('full-chunk forwarding stalled on connected support')
        for root, a, b in sends:
            i = _append_transfer(transfers, a, b, root, 'full', 'natural', arrivals[a, root])
            transfers[i].slot = slot
            arrivals[b, root] = i
        for v in nodes:
            known[v] |= pending[v]
        slot += 1
    duration, slots, loads, congestion = _evaluate_plan(mesh, transfers, sizes)
    return duration, slots, loads, congestion, transfers, 'line-ready-rotate' if rotate else 'line-ready-root'


def _best_plan(mesh, structure, sizes, line_mode, root_order=None):
    rules = [('line-tree', full_broadcast_parents(structure))] if line_mode else [
        ('consistent', broadcast_parents(structure))]
    if line_mode and any(not b.is_bridge for b in structure.blocks):
        rules += [('line-balanced', full_broadcast_parents(structure, True)),
                  ('line-balanced-reverse', full_broadcast_parents(structure, True, True))]
    elif not line_mode and any(b.ears for b in structure.blocks):
        rules += [('single-fault-injection', broadcast_parents(structure, injection=True))]
    best = None
    for label, trees in rules:
        transfers = []
        for root, half, parents in trees:
            if sizes[half]:
                _emit_parents(transfers, parents, root, half)
        loads = Counter()
        for t in transfers:
            loads[t.src, t.dst] += sizes[t.half]
        if best is not None and not line_mode and max(loads.values(), default=0) > max(best[2].values(), default=0):
            continue
        duration, slots, loads, congestion = _plan_transfers(mesh, transfers, sizes, root_order)
        candidate = duration, slots, loads, congestion, transfers, label
        if best is None or (duration, max(loads.values(), default=0)) < (best[0], max(best[2].values(), default=0)):
            best = candidate
    return best


def schedule_natural_wheel(mesh, structure, data_bits, start_time=0, order=0,
                           verbose=False):
    from allgather_algorithms.wheel import _WheelScheduleBuilder
    from allgather_algorithms.wheel_natural import natural_wheel_variants
    if mesh.link_bandwidth <= 0 or mesh.link_latency < 0:
        raise ValueError('invalid natural Wheel link timing')
    n = len(structure.nodes)
    shard = (data_bits + n - 1) // n
    regime, cut_nodes, cut_edges, factor = bandwidth_cut(structure)
    line_mode = regime != 'two-link'
    sizes = dict(full=shard) if line_mode else dict(cw=(shard + 1) // 2, ccw=shard // 2)
    chunks = 1 if line_mode else 2
    active = [size for size in sizes.values() if size]
    lower_slots = packet_bound_slots(structure, len(active))
    minimum_duration = math.ceil(min(active) / mesh.link_bandwidth) + mesh.link_latency
    bound_bits = factor * shard
    bound_ns = bound_bits / mesh.link_bandwidth
    packet_bound_ns = max(bound_ns, lower_slots * minimum_duration)
    best = _best_plan(mesh, structure, sizes, line_mode)
    original = structure
    geometries = [(original, None)]
    # Most geometries already attain the bound. When they do not, evaluate
    # the same natural rules in other grid orientations, stopping on a proof.
    if best[0] > packet_bound_ns and n > 1:
        for candidate_structure, root_order in natural_wheel_variants(mesh, original):
            geometries.append((candidate_structure, root_order))
            candidate = _best_plan(mesh, candidate_structure, sizes, line_mode, root_order)
            if (candidate[0], max(candidate[2].values(), default=0)) < (best[0], max(best[2].values(), default=0)):
                best, structure = candidate, candidate_structure
            if best[0] == packet_bound_ns:
                break
    if not line_mode and best[0] > packet_bound_ns:
        for candidate_structure, root_order in geometries:
            if not any(_nested_points(block) for block in candidate_structure.blocks):
                continue
            for prefer_reverse in (True, False):
                transfers = []
                for root, half, parents in connector_broadcast_parents(candidate_structure, prefer_reverse):
                    if sizes[half]:
                        _emit_parents(transfers, parents, root, half)
                loads = Counter()
                for transfer in transfers:
                    loads[transfer.src, transfer.dst] += sizes[transfer.half]
                # This local repair is not a universal traffic theorem for
                # composed blocks. Retain the existing measured load bound.
                if max(loads.values(), default=0) > max(best[2].values(), default=0):
                    continue
                duration, slots, loads, congestion = _plan_transfers(mesh, transfers, sizes, root_order)
                label = 'nested-point-ccw-first' if prefer_reverse else 'nested-point-cw-first'
                candidate = duration, slots, loads, congestion, transfers, label
                if (duration, max(loads.values(), default=0)) < (best[0], max(best[2].values(), default=0)):
                    best, structure = candidate, candidate_structure
                if best[0] == packet_bound_ns:
                    break
            if best[0] == packet_bound_ns:
                break
    if not line_mode and best[0] > packet_bound_ns:
        for candidate_structure, root_order in geometries:
            if not any(block.ears for block in candidate_structure.blocks):
                continue
            for prefer_reverse in (True, False):
                transfers = []
                for root, half, parents in line_connector_broadcast_parents(candidate_structure, prefer_reverse):
                    if sizes[half]:
                        _emit_parents(transfers, parents, root, half)
                loads = Counter()
                for transfer in transfers:
                    loads[transfer.src, transfer.dst] += sizes[transfer.half]
                # Preserve the measured traffic ceiling, including unequal
                # integer halves and articulation-block composition.
                if max(loads.values(), default=0) > max(best[2].values(), default=0):
                    continue
                duration, slots, loads, congestion = _plan_transfers(mesh, transfers, sizes, root_order)
                label = 'nested-line-ccw-first' if prefer_reverse else 'nested-line-cw-first'
                candidate = duration, slots, loads, congestion, transfers, label
                if (duration, max(loads.values(), default=0)) < (best[0], max(best[2].values(), default=0)):
                    best, structure = candidate, candidate_structure
                if best[0] == packet_bound_ns:
                    break
            if best[0] == packet_bound_ns:
                break
    # A bridge does not require discarding the cyclic links inside its sides.
    # Try intact full-chunk forwarding only after fixed-tree plans miss the
    # physical bound. Keep the certificate and cyclic two-half policy intact.
    if line_mode and best[0] > packet_bound_ns:
        for candidate_structure in (original, structure):
            for rotate in (False, True):
                candidate = _ready_full_plan(mesh, candidate_structure, sizes, rotate)
                if (candidate[0], max(candidate[2].values(), default=0)) < (best[0], max(best[2].values(), default=0)):
                    best, structure = candidate, candidate_structure
                if best[0] == packet_bound_ns:
                    break
            if best[0] == packet_bound_ns:
                break
    duration, slots, load, link_load_slots, transfers, tree_rule = best
    if duration + 1e-9 < packet_bound_ns:
        raise RuntimeError('natural Wheel completion violated the physical packet bound')
    builder = _WheelScheduleBuilder(mesh, start_time=start_time, order=order)
    ids = {}
    for i in sorted(range(len(transfers)), key=lambda i: (slots[i], i)):
        transfer, slot = transfers[i], slots[i]
        ids[i] = builder.send(
            transfer.src, transfer.dst, sizes[transfer.half],
            deps=(ids[d] for d in transfer.deps), order_offset=slot,
            name=f'wheel_natural_{transfer.half}_src{transfer.root}_slot{slot}_{transfer.src}to{transfer.dst}',
        )
    graph = builder.graph
    maximum_bits = max(load.values(), default=0)
    gap = maximum_bits - bound_bits
    # Two equal cyclic halves still certify the exact fluid link load. Full
    # line chunks can have larger load when physical cyclic links survive.
    if not line_mode and shard % 2 == 0 and gap != 0:
        raise RuntimeError(f'natural Wheel violated its bandwidth certificate: {gap} bits')
    rounds = max(slots, default=-1) + 1
    graph.wheel_bandwidth = WheelBandwidth(
        regime=regime, cut_nodes=cut_nodes, cut_edges=cut_edges,
        cut_bound_bits=bound_bits, cut_bound_ns=bound_ns, max_link_bits=maximum_bits,
        traffic_gap_bits=gap, traffic_optimal=gap == 0, chunks_per_source=chunks,
        link_load_slots=link_load_slots, scheduling_gap_slots=rounds - link_load_slots,
        makespan_ns=start_time + duration, completion_ratio=duration / bound_ns if bound_ns else 1.0,
        tree_rule=tree_rule, construction_order=structure.construction_order,
        packet_bound_slots=lower_slots, packet_bound_ns=packet_bound_ns,
        completion_gap_ns=duration - packet_bound_ns, completion_optimal=duration == packet_bound_ns,
    )
    graph.wheel_structure = structure
    graph.wheel_rounds = rounds
    graph.wheel_mode = 'natural'
    if verbose:
        print(f'Wheel natural: participants={n}, regime={regime}, chunks_per_source={chunks}, '
              f'packet_bound_ns={packet_bound_ns:g}, completion_ns={duration:g}, '
              f'completion_optimal={duration == packet_bound_ns}')
    return graph
