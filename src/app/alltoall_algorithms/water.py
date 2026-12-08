"""Water schedules for uniform AllToAll and weighted AllToAllV on healthy or faulted meshes.

Each demand starts on XY or the primary cached fault route. The planner computes a
load bound from node ports and mesh cuts. For a demand more than 2% above the bound,
it selects up to ceil(volume / bound) directed-edge-disjoint routes. Each alternative
gets an equal integer share and the primary keeps the remainder.

On overloaded links, the planner tries moving whole route volumes, largest first.
A move must leave each newly used link below the relieved link's pre-move load.
For links still more than 2% above the bound, it applies the largest eligible
partial or whole move toward the bound. Available routes and a per-link visit
limit can leave residual overload. The planner tries routes no longer than the
primary before admitting detours.

A single store-and-forward pass schedules the chunks. Priority combines volume
times remaining hops with the largest unfed load on a downstream link. Ties go
to the earliest ready time, then the chunk index. Healthy uniform AllToAll lists
demands by increasing route length. The C++ implementation is in
``src/meshsim/engine/water.cpp``.
"""

from __future__ import annotations

import heapq
import time
from typing import Mapping

from description import TaskGraph
from topology.mesh2d import Mesh2D
from alltoall_algorithms.model import alltoall_pair_bits

Edge = tuple[int, int]
DemandKey = tuple[int, int]


def _is_uniform(mesh: Mesh2D, demands: Mapping[DemandKey, int]) -> int:
    """Return the common volume when ``demands`` is the full uniform matrix of a healthy mesh, else 0."""
    if mesh.has_faults:
        return 0
    n = mesh.rows * mesh.cols
    if len(demands) != n * (n - 1):
        return 0
    it = iter(demands.values())
    first = next(it, 0)
    if first <= 0:
        return 0
    for value in it:
        if value != first:
            return 0
    return first


def _uniform_demands(mesh: Mesh2D, volume: int) -> dict[DemandKey, int]:
    """Every ordered pair of a healthy mesh, shortest route first, then source, then destination."""
    cols = mesh.cols
    nodes = range(mesh.rows * cols)

    def hops(pair: DemandKey) -> int:
        s, d = pair
        return abs(s // cols - d // cols) + abs(s % cols - d % cols)

    pairs = sorted(((s, d) for s in nodes for d in nodes if s != d), key=lambda pair: (hops(pair), pair))
    return {pair: volume for pair in pairs}


# ---------------------------------------------------------------------------
# Planner: bottleneck-directed splitting
# ---------------------------------------------------------------------------

def _xy_path(cols: int, src: int, dst: int) -> tuple[Edge, ...]:
    edges = []
    node = src
    dc = dst % cols
    step = 1 if dc > node % cols else -1
    while node % cols != dc:
        edges.append((node, node + step))
        node += step
    step = cols if dst > node else -cols
    while node != dst:
        edges.append((node, node + step))
        node += step
    return tuple(edges)


def _via(cols: int, waypoints) -> tuple[Edge, ...] | None:
    """Join straight segments through ``waypoints``; None when the walk revisits a node."""
    nodes = [waypoints[0]]
    for target in waypoints[1:]:
        node = nodes[-1]
        if target == node:
            continue
        if target // cols == node // cols:
            step = 1 if target > node else -1
        else:
            step = cols if target > node else -cols
        while node != target:
            node += step
            nodes.append(node)
    if len(nodes) != len(set(nodes)):
        return None
    return tuple(zip(nodes, nodes[1:]))


def _healthy_alternatives(rows: int, cols: int, src: int, dst: int, primary: tuple[Edge, ...]) -> list[tuple[Edge, ...]]:
    """Closed-form detours: one relay row (Y-X-Y) or one relay column (X-Y-X), shortest first."""
    sr, sc = divmod(src, cols)
    dr, dc = divmod(dst, cols)
    seen = {primary}
    out = []
    for row in range(rows):
        path = _via(cols, (src, row * cols + sc, row * cols + dc, dst))
        if path is not None and path not in seen:
            seen.add(path)
            out.append(path)
    for col in range(cols):
        path = _via(cols, (src, sr * cols + col, dr * cols + col, dst))
        if path is not None and path not in seen:
            seen.add(path)
            out.append(path)
    out.sort(key=len)
    return out


def _cut_bound(rows: int, cols: int, demands: Mapping[DemandKey, int], loads: Mapping[Edge, int]) -> int:
    """Largest of the node-degree bounds and the straight row/column cut bounds (per directed link)."""
    out_total: dict[int, int] = {}
    in_total: dict[int, int] = {}
    east = [0] * (cols + 1); west = [0] * (cols + 1)          # difference arrays over boundaries
    south = [0] * (rows + 1); north = [0] * (rows + 1)
    for (src, dst), volume in demands.items():
        out_total[src] = out_total.get(src, 0) + volume
        in_total[dst] = in_total.get(dst, 0) + volume
        sr, sc = divmod(src, cols)
        dr, dc = divmod(dst, cols)
        if sc < dc:
            east[sc + 1] += volume; east[dc + 1] -= volume
        elif dc < sc:
            west[dc + 1] += volume; west[sc + 1] -= volume
        if sr < dr:
            south[sr + 1] += volume; south[dr + 1] -= volume
        elif dr < sr:
            north[dr + 1] += volume; north[sr + 1] -= volume
    out_degree: dict[int, int] = {}
    in_degree: dict[int, int] = {}
    cut_e = [0] * (cols + 1); cut_w = [0] * (cols + 1); cut_s = [0] * (rows + 1); cut_n = [0] * (rows + 1)
    for u, v in loads:
        out_degree[u] = out_degree.get(u, 0) + 1
        in_degree[v] = in_degree.get(v, 0) + 1
        if cols > 1 and v == u + 1:                          # one column: every link is vertical
            cut_e[v % cols] += 1
        elif cols > 1 and v == u - 1:
            cut_w[u % cols] += 1
        elif v > u:
            cut_s[v // cols] += 1
        else:
            cut_n[u // cols] += 1
    bound = 0
    for node, total in out_total.items():
        bound = max(bound, -(-total // out_degree[node]))
    for node, total in in_total.items():
        bound = max(bound, -(-total // in_degree[node]))
    for diff, count, size in ((east, cut_e, cols), (west, cut_w, cols), (south, cut_s, rows), (north, cut_n, rows)):
        crossing = 0
        for boundary in range(1, size):
            crossing += diff[boundary]
            if count[boundary]:
                bound = max(bound, -(-crossing // count[boundary]))
    return bound


BUDGET = 8                                                   # times one link may be taken as the peak in one pour

TOLERANCE = 50                                               # links within bound / 50 (2%) of the bound are not split


def plan(mesh: Mesh2D, demands: Mapping[DemandKey, int]):
    """Route ``demands`` (bits between live participants).

    Returns ``(chunks, loads, bound, initial_peak)`` with ``chunks`` a list of
    ``(src, dst, volume, path, index)``."""
    rows, cols = mesh.rows, mesh.cols
    routes = None
    if mesh.has_faults:
        from alltoall_algorithms.water_faults import prepare_fault_routes
        routes = prepare_fault_routes(mesh)[0]
        loads: dict[Edge, int] = dict.fromkeys(routes.edges, 0)
    else:
        loads = {}
        for node in range(rows * cols):
            if node % cols + 1 < cols:
                loads[(node, node + 1)] = 0; loads[(node + 1, node)] = 0
            if node + cols < rows * cols:
                loads[(node, node + cols)] = 0; loads[(node + cols, node)] = 0

    pairs = list(demands)
    paths: list[list] = []                                   # per pair: candidate routes, primary first
    volumes: list[list[int]] = []                            # per pair: volume on each candidate route
    crossing: dict[Edge, list] = {}                          # link -> [(pair index, route index)] that carried volume
    for index, (src, dst) in enumerate(pairs):
        volume = demands[src, dst]
        primary = routes.paths[src, dst][0] if routes is not None else _xy_path(cols, src, dst)
        paths.append([primary])
        volumes.append([volume])
        for edge in primary:
            loads[edge] += volume
            crossing.setdefault(edge, []).append((index, 0))
    initial_peak = max(loads.values(), default=0)
    bound = _cut_bound(rows, cols, demands, loads)
    soft = bound + bound // TOLERANCE

    short: dict[int, int] = {}                               # pair -> number of candidates no longer than the primary
    moves: dict[tuple[int, int, int], tuple] = {}
    listed = {(index, 0) for index in range(len(pairs))}     # (pair, route) present in ``crossing``

    def reach(index: int, detours: bool) -> int:
        """Number of candidate routes of the pair on offer (the alternatives are built on first use)."""
        count = short.get(index)
        if count is None:
            candidates = paths[index]
            src, dst = pairs[index]
            extra = sorted(routes.paths[src, dst][1:] if routes is not None else
                           _healthy_alternatives(rows, cols, src, dst, candidates[0]), key=len)
            count = short[index] = 1 + sum(1 for path in extra if len(path) <= len(candidates[0]))
            candidates.extend(extra)
            volumes[index].extend([0] * len(extra))
        return len(paths[index]) if detours else count

    def difference(index: int, current: int, other: int):
        move = moves.get((index, current, other))
        if move is None:
            here, there = frozenset(paths[index][current]), frozenset(paths[index][other])
            move = moves[(index, current, other)] = (tuple(here - there), tuple(there - here))
        return move

    # 0. distribute oversized flows across available directed-edge-disjoint routes
    if bound > 0:
        for index in range(len(pairs)):
            volume = volumes[index][0]
            if volume <= soft:
                continue
            parts = -(-volume // bound)
            reach(index, True)
            chosen, used = [0], set(paths[index][0])
            for other in range(1, len(paths[index])):
                if len(chosen) == parts:
                    break
                if used.isdisjoint(paths[index][other]):
                    chosen.append(other)
                    used.update(paths[index][other])
            share = volume // len(chosen)
            for other in chosen[1:]:
                for e in paths[index][0]:
                    loads[e] -= share
                for e in paths[index][other]:
                    loads[e] += share
                    crossing.setdefault(e, []).append((index, other))
                listed.add((index, other))
                volumes[index][other] += share
                volumes[index][0] -= share

    def pour(detours: bool, split: bool, limit: int, target: int) -> None:
        """Relieve links above ``limit``. Partial moves aim for ``target``."""
        heap = [(-load, edge) for edge, load in loads.items() if load > limit]
        heapq.heapify(heap)
        visits: dict[Edge, int] = {}
        applied = 0
        stuck: dict[Edge, int] = {}

        def apply(index: int, current: int, other: int, amount: int) -> None:
            removed, added = difference(index, current, other)
            for e in removed:
                loads[e] -= amount
            for e in added:
                loads[e] += amount
                if loads[e] > limit:
                    heapq.heappush(heap, (-loads[e], e))
            if (index, other) not in listed:
                listed.add((index, other))
                for e in paths[index][other]:
                    crossing.setdefault(e, []).append((index, other))
            volumes[index][other] += amount
            volumes[index][current] -= amount

        while heap:
            negative, edge = heapq.heappop(heap)
            level = loads[edge]
            if level <= limit:
                continue
            if -negative != level:
                heapq.heappush(heap, (-level, edge))
                continue
            seen = visits.get(edge, 0)
            if seen >= BUDGET:
                continue
            visits[edge] = seen + 1
            progress = False
            if not split:
                # whole flows, largest first: the flow leaves the link for the first route it fits on
                for index, current in sorted(crossing[edge], key=lambda e: (-volumes[e[0]][e[1]], e)):
                    volume = volumes[index][current]
                    if volume <= 0:
                        continue
                    for other in range(reach(index, detours)):
                        if other == current:
                            continue
                        removed, added = difference(index, current, other)
                        if not added or edge not in removed:
                            continue
                        if max(loads[e] for e in added) + volume >= loads[edge]:
                            continue
                        apply(index, current, other, volume)
                        progress = True
                        break
                    if loads[edge] <= limit:
                        break
            else:
                # move the largest eligible volume until the target is reached or no move fits
                while loads[edge] > target:
                    best = None
                    for index, current in crossing[edge]:
                        volume = volumes[index][current]
                        if volume <= 0:
                            continue
                        for other in range(reach(index, detours)):
                            if other == current:
                                continue
                            removed, added = difference(index, current, other)
                            if not added or edge not in removed:
                                continue
                            highest = max(loads[e] for e in added)
                            room = target - highest if highest < target else (loads[edge] - highest) // 2
                            amount = min(volume, loads[edge] - target, room)
                            if amount <= 0:
                                continue
                            fresh = amount < volume and volumes[index][other] == 0       # the move adds a chunk
                            key = (amount, not fresh, -index, -current, -other)
                            if best is None or key > best:
                                best = key
                    if best is None:
                        break
                    apply(-best[2], -best[3], -best[4], best[0])
                    progress = True
            if progress:
                applied += 1
                if loads[edge] > limit:
                    heapq.heappush(heap, (-loads[edge], edge))
            else:
                stuck[edge] = applied                        # no flow of this link can move right now
            if not heap:                                     # look again at stuck links if loads changed since
                for e, mark in list(stuck.items()):
                    del stuck[e]
                    if mark != applied and loads[e] > limit:
                        heapq.heappush(heap, (-loads[e], e))

    for detours in (False, True):
        if any(load > bound for load in loads.values()):
            pour(detours, False, bound, bound)               # 1. whole flows, towards the bound
        if not any(load > soft for load in loads.values()):
            break
        pour(detours, True, soft, bound)                     # 2. relieve links above the tolerance toward the bound
        if not any(load > soft for load in loads.values()):
            break

    chunks = []
    for index, (src, dst) in enumerate(pairs):
        k = 0
        for route, volume in zip(paths[index], volumes[index]):
            if volume > 0:
                chunks.append((src, dst, volume, route, k))
                k += 1
    return chunks, loads, bound, initial_peak


def _schedule(chunks, loads):
    """One forward event-driven pass with one priority rule; a hop lasts ``volume``.

    A free link starts the waiting chunk with the most work ahead of it after
    this link: volume x (hops after this one), plus the largest amount of load
    that a later link of its route still has to carry and that is neither
    queued at that link nor on its way to it.  Ties go to the chunk that became
    ready first, then to the lower chunk index.  The value is computed when
    the chunk joins the queue; before the head of the queue starts it is
    computed again, and the queue is re-ordered if it has changed.

    Returns ``(ops, makespan)``, ``ops`` in start order: ``(start, chunk index, hop, u, v)``."""
    hop = [0] * len(chunks)
    queues: dict[Edge, list] = {}
    free: dict[Edge, int] = {}
    residual = dict(loads)                                   # load not yet started on the link
    pending: dict[Edge, int] = {}                            # volume queued at the link or on its way to it
    events = []                                              # (time, 0, chunk, None) arrival | (time, 1, 0, link) dispatch
    for index, chunk in enumerate(chunks):
        first = chunk[3][0]
        pending[first] = pending.get(first, 0) + chunk[2]
        events.append((0, 0, index, None))
    ops = []
    makespan = 0
    push, pop = heapq.heappush, heapq.heappop

    def priority(index: int, now: int) -> int:
        _s, _d, volume, path, _k = chunks[index]
        h = hop[index]
        extra = 0
        for j in range(h + 1, len(path)):
            e = path[j]
            value = residual[e] - pending.get(e, 0)
            busy = free.get(e, 0) - now
            if busy > 0:
                value -= busy
            if value > extra:
                extra = value
        return volume * (len(path) - h - 1) + extra

    while events:
        now, kind, index, link = pop(events)
        if kind == 0:
            link = chunks[index][3][hop[index]]
            queue = queues.get(link)
            if queue is None:
                queue = queues[link] = []
                free[link] = 0
            push(queue, (-priority(index, now), now, index, now))            # (priority, ready, chunk, evaluated at)
            if free[link] <= now:
                push(events, (now, 1, 0, link))
        else:
            queue = queues[link]
            if not queue or free[link] > now:
                continue
            while queue[0][3] != now:                                        # refresh the head until it is current
                _p, ready, index, _t = queue[0]
                heapq.heapreplace(queue, (-priority(index, now), ready, index, now))
            index = pop(queue)[2]
            _s, _d, volume, path, _k = chunks[index]
            h = hop[index]
            end = now + volume
            free[link] = end
            residual[link] -= volume
            pending[link] -= volume
            ops.append((now, index, h, link[0], link[1]))
            hop[index] = h + 1
            if h + 1 < len(path):
                nxt = path[h + 1]
                pending[nxt] = pending.get(nxt, 0) + volume
                push(events, (end, 0, index, None))
            elif end > makespan:
                makespan = end
            push(events, (end, 1, 0, link))
    return ops, makespan


# ---------------------------------------------------------------------------
# C++ core (build/libwater, ``make water_cpp``): the same plan and schedule, compiled
# ---------------------------------------------------------------------------

_LIB = None
_LIB_TRIED = False
_FAULT_TABLES: dict[int, tuple] = {}


def _library():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    import ctypes, os, sys
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build")
    path = os.path.join(root, "libwater.dylib" if sys.platform == "darwin" else "libwater.so")
    if os.path.isfile(path):
        lib = ctypes.CDLL(path)
        ints, longs = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)
        lib.water_run.restype = ctypes.c_void_p
        lib.water_run.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ints, ints, longs,
                                     ctypes.c_int32, ints, ints, ints, ints, ints]
        lib.water_summary.argtypes = [ctypes.c_void_p, longs]
        lib.water_copy.argtypes = [ctypes.c_void_p, ints, ints, longs, longs, ints, ints, ints, ints]
        lib.water_free.argtypes = [ctypes.c_void_p]
        _LIB = lib
    return _LIB


def _fault_table(routes):
    """Flat copy of the cached fault routes for the C++ core (built once per fault configuration)."""
    import ctypes
    table = _FAULT_TABLES.get(id(routes))
    if table is None:
        index = {}
        pair_offset = [0]
        route_offset = [0]
        nodes: list[int] = []
        for pair, candidates in routes.paths.items():
            index[pair] = len(index)
            for path in candidates:
                nodes.append(path[0][0])
                nodes.extend(v for _u, v in path)
                route_offset.append(len(nodes))
            pair_offset.append(len(route_offset) - 1)
        edges = [node for edge in routes.edges for node in edge]
        array = lambda values: (ctypes.c_int32 * max(1, len(values)))(*values)
        table = _FAULT_TABLES[id(routes)] = (routes, index, len(routes.edges), array(edges), array(pair_offset),
                                             array(route_offset), array(nodes))
    return table


def _native_plan_schedule(mesh: Mesh2D, demands: Mapping[DemandKey, int]):
    """C++ twin of ``plan`` + ``_schedule``; None when the library is not built.

    Returns ``(chunks, ops, bound, initial_peak, peak, makespan)``; chunk paths are not copied back."""
    lib = _library()
    if lib is None:
        return None
    import ctypes
    pairs = list(demands)
    count = len(pairs)
    ints = ctypes.c_int32 * max(1, count)
    src = ints(*[pair[0] for pair in pairs])
    dst = ints(*[pair[1] for pair in pairs])
    volume = (ctypes.c_int64 * max(1, count))(*demands.values())
    if mesh.has_faults:
        from alltoall_algorithms.water_faults import prepare_fault_routes
        _routes, index, edge_count, edges, pair_offset, route_offset, nodes = _fault_table(prepare_fault_routes(mesh)[0])
        handle = lib.water_run(mesh.rows, mesh.cols, count, src, dst, volume, edge_count, edges,
                                  ints(*[index[pair] for pair in pairs]), pair_offset, route_offset, nodes)
    else:
        handle = lib.water_run(mesh.rows, mesh.cols, count, src, dst, volume, 0, None, None, None, None, None)
    try:
        summary = (ctypes.c_int64 * 6)()
        lib.water_summary(handle, summary)
        bound, initial_peak, peak, makespan, chunk_count, op_count = summary
        c_pair = (ctypes.c_int32 * max(1, chunk_count))(); c_rank = (ctypes.c_int32 * max(1, chunk_count))()
        c_volume = (ctypes.c_int64 * max(1, chunk_count))()
        o_start = (ctypes.c_int64 * max(1, op_count))()
        o_chunk = (ctypes.c_int32 * max(1, op_count))(); o_hop = (ctypes.c_int32 * max(1, op_count))()
        o_u = (ctypes.c_int32 * max(1, op_count))(); o_v = (ctypes.c_int32 * max(1, op_count))()
        lib.water_copy(handle, c_pair, c_rank, c_volume, o_start, o_chunk, o_hop, o_u, o_v)
    finally:
        lib.water_free(handle)
    chunks = [(*pairs[i], v, None, k) for i, v, k in zip(c_pair[:chunk_count], c_volume[:chunk_count], c_rank[:chunk_count])]
    ops = list(zip(o_start[:op_count], o_chunk[:op_count], o_hop[:op_count], o_u[:op_count], o_v[:op_count]))
    return chunks, ops, bound, initial_peak, peak, makespan


def _emit_chunks(mesh: Mesh2D, chunks, ops, scale: int) -> TaskGraph:
    graph = TaskGraph(mesh)
    p2p = graph.p2p
    chunk_tail: dict[int, int] = {}
    link_tail: dict[Edge, int] = {}
    for start, index, h, u, v in ops:
        src, dst, volume, _path, k = chunks[index]
        link = (u, v)
        a = chunk_tail.get(index)
        b = link_tail.get(link)
        deps = (() if b is None else (b,)) if a is None else ((a,) if b is None or b == a else (a, b))
        tid = p2p(u, v, volume * scale, path=[link], routing="xy", bypass=False, deps=deps,
                  name=f"water_s{src}_d{dst}_chunk{k}_start{start}_hop{h}_{u}to{v}")
        chunk_tail[index] = tid
        link_tail[link] = tid
    return graph


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

def alltoall_water(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
    *,
    demands: Mapping[DemandKey, int] | None = None,
    volume_scale_bits: int = 1,
    implementation: str = "auto",
) -> TaskGraph:
    """Build the Water task graph.

    ``implementation``: "auto" uses the C++ core when it is built, "cpp" requires it, "python"
    runs the reference code in this file.

    Without ``demands`` the collective is the uniform AllToAll of ``data_bits``
    per node; with ``demands`` (already in units of ``volume_scale_bits`` bits)
    it is an AllToAllV."""
    started = time.perf_counter_ns()
    participants = None
    if mesh.has_faults:
        from alltoall_algorithms.water_faults import prepare_fault_routes
        participants = set(prepare_fault_routes(mesh)[0].participants)
    if demands is None:
        nodes = sorted(participants) if participants is not None else list(range(mesh.rows * mesh.cols))
        if len(nodes) <= 1:
            return TaskGraph(mesh)
        volume = alltoall_pair_bits(data_bits, len(nodes))
        routed = {(s, d): volume for s in nodes for d in nodes if s != d}
        scale = 1
        uniform = 0 if mesh.has_faults else volume
    else:
        scale = volume_scale_bits
        routed = {}
        for (s, d), volume in demands.items():
            if volume > 0 and s != d and (participants is None or (s in participants and d in participants)):
                routed[(s, d)] = volume
        uniform = _is_uniform(mesh, demands)
    if uniform:                                              # uniform AllToAll on a healthy mesh
        routed = _uniform_demands(mesh, uniform)
    native = _native_plan_schedule(mesh, routed) if implementation != "python" else None
    if native is None:
        if implementation == "cpp":
            raise RuntimeError("water: build/libwater is missing; run `make water_cpp`")
        chunks, loads, bound, initial_peak = plan(mesh, routed)
        planned = time.perf_counter_ns()
        ops, makespan = _schedule(chunks, loads)
        peak = max(loads.values(), default=0)
    else:
        chunks, ops, bound, initial_peak, peak, makespan = native
        planned = time.perf_counter_ns()
    scheduled = time.perf_counter_ns()
    graph = _emit_chunks(mesh, chunks, ops, scale)
    graph.water_mode = "uniform" if uniform else "alltoallv"
    graph.water_bound = bound
    graph.water_peak = peak
    graph.water_makespan = makespan
    graph.water_splits = len(chunks) - len(routed)
    if verbose:      # loads in bits
        done = time.perf_counter_ns()
        print(f"  water: mode={graph.water_mode} chunks={len(chunks)} demands={len(routed)} splits={len(chunks) - len(routed)} "
              f"load={initial_peak * scale}->{peak * scale} bound={bound * scale} makespan={makespan * scale} tasks={len(graph.tasks)} "
              f"core={'python' if native is None else 'cpp'} "
              f"plan={(planned - started) / 1e3:.1f}us schedule={(scheduled - planned) / 1e3:.1f}us "
              f"emit={(done - scheduled) / 1e3:.1f}us")
    return graph


__all__ = ["alltoall_water"]
