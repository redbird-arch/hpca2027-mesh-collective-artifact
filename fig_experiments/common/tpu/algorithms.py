"""The algorithms of the TPU experiments and their parameters.

Scheduled methods are lowered to one-hop transfers that the executor runs round by round;
hardware-routed baselines issue source-to-destination transfers and let the interconnect
route them.  ``routed`` turns such a baseline into one-hop transfers along the simulator's
routes.  Only the methods drawn in Figs. 22 and 23 are listed.
"""
from __future__ import annotations

# Scheduled methods (one-hop transfers).
SCHEDULED = {
    "wheel":        ("allgather",),
    "tacos":        ("allgather",),
    "multitree":    ("allgather",),
    "bald":         ("allgather", "alltoall", "alltoallv"),
    "water":        ("alltoall", "alltoallv"),
}
# Hardware-routed baselines (the interconnect routes every multi-hop transfer).
BASELINES = {
    "mpiring":     ("allgather",),
    "twodring":    ("allgather",),
    "tidalmesh":   ("allgather",),
    "at_mpiring":  ("alltoall",),
    "v_mpiring":   ("alltoallv",),
    "v_pairwise4": ("alltoallv",),
}


def scheduling(method: str) -> str:
    return "hardware" if method in BASELINES else "per-hop"


def routed(graph, mesh):
    """The same transfers as chains of one-hop transfers along the routes the simulator uses
    (around failed links), so that a baseline runs through the executor of the scheduled
    methods and keeps off the failed links."""
    from description import TaskGraph
    from description.lower_meshsim import _resolve_p2p_edges
    out = TaskGraph(mesh)
    last = {}
    for task in graph.tasks:
        edges = list(task.path) if task.path is not None else _resolve_p2p_edges(mesh, task.src, task.dst)
        deps = {last[d] for d in task.deps}
        for u, v in edges:
            deps = {out.p2p(u, v, task.bits, path=[(u, v)], order=task.order, deps=deps, name=task.name)}
        last[task.task_id], = deps
    return out


def _water(mesh, demands, volume_scale_bits):
    from alltoall_algorithms.water import alltoall_water
    return alltoall_water(mesh, 0, demands=demands, volume_scale_bits=volume_scale_bits)


def build(collective: str, method: str, mesh, data_bits: int, demands):
    """TaskGraph of one case (demands: AllToAllV pair demands in bytes, else None)."""
    if collective not in (SCHEDULED.get(method) or BASELINES[method]):
        raise ValueError(f"{method} is not a {collective} method")
    if method in BASELINES:
        return _build_baseline(collective, method, mesh, data_bits, demands)
    if collective == "allgather":
        if method == "wheel":
            from allgather_algorithms.wheel import allgather_wheel
            return allgather_wheel(mesh, data_bits)
        if method == "tacos":
            from allgather_algorithms.tacos import allgather_tacos
            return allgather_tacos(mesh, data_bits)
        if method == "multitree":
            from allgather_algorithms.multitree import allgather_multitree
            return allgather_multitree(mesh, data_bits)
        from allgather_algorithms.bald import allgather_bald
        return allgather_bald(mesh, data_bits)
    if method == "water":
        if demands is None:   # uniform AllToAll as a demand matrix: every surviving pair carries the same amount
            from alltoall_algorithms.model import alltoall_pair_bits
            nodes = mesh.alive_card_ids()
            pair = alltoall_pair_bits(data_bits, len(nodes))
            return _water(mesh, {(s, d): pair for s in nodes for d in nodes if s != d}, 1)
        return _water(mesh, demands, 8)
    from alltoall_algorithms.bald import alltoall_bald
    if demands is None:
        return alltoall_bald(mesh, data_bits)
    return alltoall_bald(mesh, 0, demands=demands, volume_scale_bits=8)


def _build_baseline(collective: str, method: str, mesh, data_bits: int, demands):
    from alltoall_algorithms.alltoall_runner import METHODS as AT_METHODS
    from allgather_algorithms.allgather_runner import METHODS as AG_METHODS
    if collective == "allgather":
        return AG_METHODS[method](mesh, data_bits)
    name = method.split("_", 1)[1] if method.startswith(("at_", "v_")) else method
    fn = AT_METHODS[name]
    result = fn(mesh, data_bits) if demands is None else fn(mesh, 0, demands=demands, volume_scale_bits=8)
    if isinstance(result, tuple):   # event API: merge cut-through chains (same bypass_id) into one transfer
        result = _events_to_transfers(result[0], mesh)
    return result


def _events_to_transfers(events, mesh):
    """Per-link events -> TaskGraph with one P2P per packet.

    Events sharing a nonzero ``bypass_id`` are the hops of one cut-through packet; they become
    a single transfer from the first hop's source to the last hop's destination (the
    interconnect routes it).  Dependencies on other packets are kept, dependencies inside a
    packet dropped."""
    from description import TaskGraph
    chains = {}
    singles = []
    for e in sorted(events, key=lambda e: e.event_id):
        if e.bypass_id:
            chains.setdefault(e.bypass_id, []).append(e)
        else:
            singles.append([e])
    packets = list(chains.values()) + singles
    packet_of = {}
    for pid, chain in enumerate(packets):
        for e in chain:
            packet_of[e.event_id] = pid
    deps_of = {}
    for pid, chain in enumerate(packets):
        deps_of[pid] = {packet_of[d] for e in chain for d in e.dependencies if d in packet_of and packet_of[d] != pid}
    graph = TaskGraph(mesh)
    task_of = {}
    remaining = set(range(len(packets)))
    while remaining:
        ready = sorted(pid for pid in remaining if deps_of[pid] <= set(task_of))
        if not ready:
            raise ValueError("events have a dependency cycle")
        for pid in ready:
            chain = packets[pid]
            src = mesh.get_link_endpoints(chain[0].location)[0]
            dst = mesh.get_link_endpoints(chain[-1].location)[1]
            task_of[pid] = graph.p2p(src, dst, chain[0].workload, order=chain[0].order,
                                     deps={task_of[d] for d in deps_of[pid]},
                                     name=f"legacy_packet_{chain[0].bypass_id or chain[0].event_id}_{src}to{dst}_hops{len(chain)}")
            remaining.discard(pid)
    return graph
