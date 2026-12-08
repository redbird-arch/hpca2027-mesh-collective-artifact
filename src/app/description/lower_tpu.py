"""Lower a per-hop TaskGraph to rounds of neighbour transfers for the TPU executor.

The TPU ICI routes multi-hop traffic itself, so only neighbour-to-neighbour
transfers are faithful to a schedule. Every task must therefore be a one-hop
store-and-forward P2P (``path`` of length one between adjacent live cards,
``bypass`` not True): Wheel, Wave, 2DLine, BALD, BALD-BT and per-hop fast
Water all emit such graphs.

Rounds are the ASAP levels of the dependency DAG: a task is in round
``1 + max(round of its dependencies)``. Within a round, each card sends one
buffer per link direction (``+x``/``-x``/``+y``/``-y``); tasks of the same
card and direction are concatenated in ``order``/id order, which is what the
link would do anyway. The executor runs rounds in lockstep (round r+1 starts
when every transfer of round r is complete), which matches how MeshSim executes
slot-ordered per-hop schedules up to pipelining across rounds. The lockstep
prediction (sum over rounds of the slowest link) is reported next to MeshSim's
event-driven makespan so the two can be compared on the hardware numbers.

Byte counts are ``ceil(bits/8)`` rounded up to ``byte_align`` (128 B, one
TPU lane tile) so every transfer has a hardware-friendly size.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from description.tasks import P2P

DIRECTIONS = ("+x", "-x", "+y", "-y")


def _direction(rows: int, cols: int, u: int, v: int) -> str:
    ur, uc = divmod(u, cols)
    vr, vc = divmod(v, cols)
    if ur == vr and vc == uc + 1:
        return "+x"
    if ur == vr and vc == uc - 1:
        return "-x"
    if uc == vc and vr == ur + 1:
        return "+y"
    if uc == vc and vr == ur - 1:
        return "-y"
    raise ValueError(f"task {u}->{v} is not a mesh neighbour hop")


def _is_neighbour_hop(mesh, alive, task) -> bool:
    if task.bypass is True or task.path is None or len(task.path) != 1:
        return False
    (u, v), = task.path
    return u == task.src and v == task.dst and u in alive and v in alive and mesh.get_link(u, v) is not None


def lower_tpu(graph, *, byte_align: int = 128, name: str = "", mode: str = "auto",
              rounds: str = "asap", quota_bytes: int | None = None, pieces: int = 16, min_quota: int = 1 << 20) -> dict:
    """``mode``: ``neighbour`` (one-hop store-and-forward tasks, rounds of
    link-direction transfers), ``hardware`` (any P2P becomes one transfer that
    the ICI routes; rounds are decomposed into permutations by the executor),
    or ``auto`` (neighbour when every task is a neighbour hop).

    ``rounds``: ``asap`` (dependency levels, see the module docstring) or
    ``balanced`` (see :func:`balanced_rounds`: every transfer is cut into pieces
    of at most ``quota_bytes`` and each link direction carries at most that
    many bytes per round, so the lockstep executor is not charged for uneven
    rounds).  ``quota_bytes`` defaults to the busiest directed link's load over
    ``pieces``, at least ``min_quota``.  The schedule then carries ``pieces``
    (the executed one-hop pieces with their dependencies, for a matching
    simulator prediction via :func:`pieced_graph`)."""
    mesh = graph.topology
    rows, cols = mesh.rows, mesh.cols
    alive = set(mesh.alive_card_ids())
    tasks = list(graph.tasks)
    for task in tasks:
        if not isinstance(task, P2P):
            raise ValueError(f"TPU lowering supports P2P tasks only, got {type(task).__name__}")
        if task.bits <= 0:
            raise ValueError(f"task {task.name!r} carries no data")
    if mode == "auto":
        mode = "neighbour" if all(_is_neighbour_hop(mesh, alive, t) for t in tasks) else "hardware"
    if mode == "hardware":
        return _lower_hardware(graph, tasks, alive, byte_align=byte_align, name=name)
    by_id = {}
    for task in tasks:
        if not _is_neighbour_hop(mesh, alive, task):
            raise ValueError(f"task {task.name!r} is not a one-hop store-and-forward transfer on a live link")
        by_id[task.task_id] = task
    piece_list = None
    if rounds == "balanced":
        rounds_, piece_list, quota = balanced_rounds(tasks, by_id, byte_align=byte_align, quota_bytes=quota_bytes,
                                                     pieces=pieces, min_quota=min_quota)
        n_rounds = len(rounds_)
        rounds = [defaultdict(lambda: defaultdict(list)) for _ in range(n_rounds)]
        for r, placed in enumerate(rounds_):
            for pid, u, v, nbytes in placed:
                rounds[r][_direction(rows, cols, u, v)][u].append((pid, nbytes))
    else:
        level = {}
        for task in tasks:  # TaskGraph tasks are in topological order
            deps = [d for d in task.deps if d in by_id]
            level[task.task_id] = 1 + max((level[d] for d in deps), default=-1)
        n_rounds = max(level.values(), default=-1) + 1
        rounds = [defaultdict(lambda: defaultdict(list)) for _ in range(n_rounds)]
        for task in sorted(tasks, key=lambda t: (t.order or 0, t.task_id)):
            (u, v), = task.path
            nbytes = math.ceil(task.bits / 8)
            nbytes = (nbytes + byte_align - 1) // byte_align * byte_align
            rounds[level[task.task_id]][_direction(rows, cols, u, v)][u].append((task.task_id, nbytes))
    out_rounds = []
    total = max_round = 0
    for r in rounds:
        entry = {}
        round_bytes = 0
        for d in DIRECTIONS:
            if d not in r:
                continue
            entry[d] = [[card, sum(b for _, b in items), [t for t, _ in items]] for card, items in sorted(r[d].items())]
            round_bytes = max(round_bytes, max(sum(b for _, b in items) for items in r[d].values()))
            total += sum(sum(b for _, b in items) for items in r[d].values())
        out_rounds.append(entry)
        max_round += round_bytes
    groups = sum(len({(d, bytes_) for d, cards in r.items() for _, bytes_, _ in cards}) for r in out_rounds)
    out = dict(
        name=name, mode="neighbour",
        mesh=dict(rows=rows, cols=cols, failed_nodes=sorted(mesh.failed_nodes),
                  failed_links=sorted(mesh.failed_links)),
        byte_align=byte_align,
        tasks=len(tasks),
        rounds=out_rounds,
        stats=dict(rounds=n_rounds, total_bytes=total, lockstep_bytes=max_round, ppermute_groups=groups),
    )
    if piece_list is not None:
        out["lowering"] = "balanced"
        out["quota_bytes"] = quota
        out["pieces"] = piece_list
        out["stats"]["pieces"] = len(piece_list)
    return out


def balanced_rounds(tasks, by_id, *, byte_align: int, quota_bytes: int | None, pieces: int, min_quota: int):
    """Cut every one-hop task into pieces of at most ``quota`` bytes and list-schedule
    the pieces into rounds in which every directed link carries at most ``quota``
    bytes.

    Piece ``j`` of a task depends on piece ``j`` of each of the task's dependencies
    (or their last piece when they have fewer: a hop forwards a piece as soon as
    that piece has arrived) and on piece ``j-1`` of the same task (pieces of one
    task leave in order).  Ready pieces are placed longest-remaining-path first.
    Returns ``(rounds, pieces, quota)`` with ``rounds[r] = [(piece_id, u, v, bytes)]``
    and ``pieces = [dict(id, task, index, src, dst, bytes, deps)]`` in placement
    order (a topological order)."""
    size = {}
    link_load = defaultdict(int)
    for t in tasks:
        nbytes = (math.ceil(t.bits / 8) + byte_align - 1) // byte_align * byte_align
        size[t.task_id] = nbytes
        link_load[t.path[0]] += nbytes
    quota = quota_bytes or max(min_quota, -(-max(link_load.values()) // pieces))
    quota = (quota + byte_align - 1) // byte_align * byte_align
    # longest downstream path in bytes (critical-path priority)
    succ = defaultdict(list)
    for t in tasks:
        for d in t.deps:
            if d in by_id:
                succ[d].append(t.task_id)
    tail = {}
    for t in reversed(tasks):
        tail[t.task_id] = size[t.task_id] + max((tail[s] for s in succ[t.task_id]), default=0)
    # pieces
    piece_ids = {}
    piece_list = []
    for t in tasks:
        n = -(-size[t.task_id] // quota)
        ids = []
        for j in range(n):
            nbytes = min(quota, size[t.task_id] - j * quota)
            nbytes = (nbytes + byte_align - 1) // byte_align * byte_align
            pid = len(piece_list)
            deps = []
            for d in t.deps:
                if d in piece_ids:
                    dep_pieces = piece_ids[d]
                    deps.append(dep_pieces[min(j, len(dep_pieces) - 1)])
            if j > 0:
                deps.append(ids[-1])
            piece_list.append(dict(id=pid, task=t.task_id, index=j, src=t.path[0][0], dst=t.path[0][1], bytes=nbytes, deps=deps,
                                   prio=(-(tail[t.task_id] - j * quota), t.order or 0, t.task_id, j)))
            ids.append(pid)
        piece_ids[t.task_id] = ids
    remaining = {p["id"]: len(p["deps"]) for p in piece_list}
    successors = defaultdict(list)
    for p in piece_list:
        for d in p["deps"]:
            successors[d].append(p["id"])
    ready = sorted((p["prio"], p["id"]) for p in piece_list if remaining[p["id"]] == 0)
    rounds_out = []
    placed_order = []
    while ready:
        load = defaultdict(int)
        placed = []
        rest = []
        for prio, pid in ready:
            p = piece_list[pid]
            link = (p["src"], p["dst"])
            if load[link] + p["bytes"] <= quota:
                load[link] += p["bytes"]
                placed.append((pid, p["src"], p["dst"], p["bytes"]))
            else:
                rest.append((prio, pid))
        if not placed:
            raise ValueError("balanced lowering: a piece exceeds the link quota")
        rounds_out.append(placed)
        placed_order.extend(pid for pid, *_ in placed)
        newly = []
        for pid, *_ in placed:
            for s in successors[pid]:
                remaining[s] -= 1
                if remaining[s] == 0:
                    newly.append((piece_list[s]["prio"], s))
        ready = sorted(rest + newly)
    if len(placed_order) != len(piece_list):
        raise ValueError("balanced lowering: dependency cycle among pieces")
    ordered = [dict((k, v) for k, v in piece_list[pid].items() if k != "prio") for pid in placed_order]
    return rounds_out, ordered, quota


def pieced_graph(graph, schedule: dict):
    """TaskGraph of the pieces a balanced lowering executes (one P2P per piece with
    the piece dependencies), for a simulator prediction of exactly what runs."""
    from description import TaskGraph
    out = TaskGraph(graph.topology)
    task_of = {}
    for p in schedule["pieces"]:
        task_of[p["id"]] = out.p2p(p["src"], p["dst"], p["bytes"] * 8, deps={task_of[d] for d in p["deps"]},
                                   name=f"piece{p['id']}_t{p['task']}_{p['index']}")
    return out


def _lower_hardware(graph, tasks, alive, *, byte_align: int, name: str) -> dict:
    """One transfer per P2P task (explicit multi-hop path or implicit routing);
    the ICI routes it. Cut-through chains of legacy event emissions must be
    merged into single tasks before lowering (see make_schedules.build_baseline)."""
    mesh = graph.topology
    items = [dict(task_id=t.task_id, src=t.src, dst=t.dst, bits=t.bits, deps=set(t.deps), order=t.order, name=t.name)
             for t in tasks]
    level = {}
    for it in items:  # topological order is preserved from the graph
        it["deps"] = {d for d in it["deps"] if d in level}
        level[it["task_id"]] = 1 + max((level[d] for d in it["deps"]), default=-1)
    n_rounds = max(level.values(), default=-1) + 1
    rounds = [[] for _ in range(n_rounds)]
    total = 0
    for it in sorted(items, key=lambda i: (i["order"] or 0, i["task_id"])):
        if it["src"] not in alive or it["dst"] not in alive:
            raise ValueError(f"transfer {it['name']!r} uses a failed card")
        nbytes = (math.ceil(it["bits"] / 8) + byte_align - 1) // byte_align * byte_align
        rounds[level[it["task_id"]]].append([it["src"], it["dst"], nbytes])
        total += nbytes
    # Executor ops per round: greedy decomposition into permutations.
    groups = 0
    lockstep = 0
    for r in rounds:
        perms = permutation_groups(r)
        groups += len(perms)
        lockstep += sum(max(b for _, _, b in g) for g in perms)
    return dict(
        name=name, mode="hardware",
        mesh=dict(rows=mesh.rows, cols=mesh.cols, failed_nodes=sorted(mesh.failed_nodes),
                  failed_links=sorted(mesh.failed_links)),
        byte_align=byte_align, tasks=len(tasks), transfers=len(items),
        rounds=rounds,
        stats=dict(rounds=n_rounds, total_bytes=total, lockstep_bytes=lockstep, ppermute_groups=groups),
    )


def permutation_groups(transfers):
    """Split [src, dst, bytes] transfers of one round into permutations
    (distinct sources and distinct destinations per group), largest first,
    so that each group is one ``ppermute``."""
    groups = []
    for src, dst, nbytes in sorted(transfers, key=lambda t: (-t[2], t[0], t[1])):
        for g in groups:
            if all(s != src and d != dst for s, d, _ in g):
                g.append([src, dst, nbytes]); break
        else:
            groups.append([[src, dst, nbytes]])
    return groups


def lockstep_makespan_ns(schedule: dict, latency_ns: float, bandwidth_gbps: float) -> float:
    """Sum over rounds of the slowest link transfer (latency + bytes*8/bandwidth)."""
    total = 0.0
    for r in schedule["rounds"]:
        worst = 0.0
        if schedule.get("mode") == "hardware":
            # one op per permutation group, sequential groups within the round
            for g in permutation_groups(r):
                worst += max(latency_ns + nbytes * 8 / bandwidth_gbps for _, _, nbytes in g)
        else:
            for cards in r.values():
                for _, nbytes, _ in cards:
                    worst = max(worst, latency_ns + nbytes * 8 / bandwidth_gbps)
        total += worst
    return total


def hop_counts(schedule: dict, failed_links=None) -> dict:
    """Shortest live-path hop count for every (src, dst) pair of a hardware-mode
    schedule (BFS on the mesh minus failed nodes/links; the ICI routes
    dimension-ordered, which is shortest on a healthy mesh)."""
    from collections import deque
    m = schedule["mesh"]
    rows, cols = m["rows"], m["cols"]
    dead = set(m.get("failed_nodes", []))
    links = m.get("failed_links", []) if failed_links is None else failed_links
    if any(isinstance(e, int) for e in links):
        raise ValueError("schedule stores failed links as link ids; pass the (u, v) pairs from the manifest as failed_links")
    dead_links = {tuple(sorted(e)) for e in links}
    def neighbours(u):
        r, c = divmod(u, cols)
        for v in (u - cols if r > 0 else None, u + cols if r + 1 < rows else None,
                  u - 1 if c > 0 else None, u + 1 if c + 1 < cols else None):
            if v is not None and v not in dead and tuple(sorted((u, v))) not in dead_links:
                yield v
    hops = {}
    for src in {t[0] for r in schedule["rounds"] for t in r}:
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in neighbours(u):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for r in schedule["rounds"]:
            for s_, d_, _ in r:
                if s_ == src:
                    hops[(s_, d_)] = dist[d_]
    return hops


def hardware_makespan_ns(schedule: dict, issue_ns: float, hop_ns: float, bandwidth_gbps: float, failed_links=None) -> float:
    """Prediction for ICI-routed transfers: per permutation group one issue cost
    plus, for its slowest transfer, hop_ns per hop and the serialisation time
    (cut-through: the hops add latency only). Groups of a round are sequential."""
    hops = hop_counts(schedule, failed_links)
    total = 0.0
    for r in schedule["rounds"]:
        for g in permutation_groups(r):
            total += issue_ns + max(hops[(s, d)] * hop_ns + nbytes * 8 / bandwidth_gbps for s, d, nbytes in g)
    return total


def write_schedule(schedule: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schedule, separators=(",", ":")))


__all__ = ["lower_tpu", "balanced_rounds", "pieced_graph", "lockstep_makespan_ns", "hardware_makespan_ns", "hop_counts", "write_schedule", "permutation_groups", "DIRECTIONS"]
