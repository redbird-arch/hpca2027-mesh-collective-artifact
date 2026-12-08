from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .routing import xy_path, wfr_nested_path
from .tasks import Compute, Multicast, P2P, TaskLike, Wait


def _resolve_p2p_edges(mesh, src: int, dst: int) -> list[tuple[int, int]]:
    """Implicit P2P route used to pick BookSim NI slots: fault-tolerant nested
    WFR when the mesh has faults (so first/last edges are alive links), plain
    XY otherwise. BookSim itself routes the src_ni->dst_ni packet via cmesh."""
    if getattr(mesh, "has_faults", False):
        edges = wfr_nested_path(mesh, src, dst, max_sandwiches=3)
        if edges is None:
            raise ValueError(f"no fault-tolerant route from {src} to {dst}")
        return edges
    return xy_path(mesh, src, dst)


_DIR_TO_SLOT = {
    "NORTH": 0,
    "SOUTH": 1,
    "EAST": 2,
    "WEST": 3,
}


@dataclass
class LoweredTask:
    root_ids: set[int]
    completion_ids: set[int]


@dataclass
class _Packet:
    event_id: int
    cycle: int
    src_ni: int
    dst: str
    size: int
    deps: set[int]

    def to_trace_line(self) -> str:
        parts = [
            str(self.event_id),
            str(self.cycle),
            str(self.src_ni),
            self.dst,
            str(self.size),
        ]
        deps = sorted(dep for dep in self.deps if dep != self.event_id)
        if deps:
            parts.extend(str(dep) for dep in deps)
        return " ".join(parts)


class _State:
    def __init__(self) -> None:
        self.next_event_id = 0
        self.packets: list[_Packet] = []
        self.completions: dict[int, set[int]] = {}

    def event_id(self) -> int:
        event_id = self.next_event_id
        self.next_event_id += 1
        return event_id


def write_trace(
    tasks: Iterable[TaskLike],
    mesh,
    filepath: str | Path,
    *,
    flit_width: int,
    multicast_in_network: bool = True,
    topology: str = "cmesh",
    tensor_power_tops: float = 256.0,
    vector_power_tops: float = 8.0,
    max_packet_flits: int | None = None,
    online_routing: bool = False,
) -> None:
    if flit_width <= 0:
        raise ValueError(f"flit_width must be positive, got {flit_width}")
    topology = _check_topology(topology)
    task_list = list(tasks)
    packets = lower_tasks(
        task_list,
        mesh,
        flit_width=flit_width,
        multicast_in_network=multicast_in_network,
        topology=topology,
        tensor_power_tops=tensor_power_tops,
        vector_power_tops=vector_power_tops,
        max_packet_flits=max_packet_flits,
        online_routing=online_routing,
    )
    lines = _header(task_list, mesh, flit_width, multicast_in_network, topology, max_packet_flits)
    lines.extend(packet.to_trace_line() for packet in sorted(packets, key=lambda p: p.event_id))

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def lower_tasks(
    tasks: Iterable[TaskLike],
    mesh,
    *,
    flit_width: int,
    multicast_in_network: bool = True,
    topology: str = "cmesh",
    tensor_power_tops: float = 256.0,
    vector_power_tops: float = 8.0,
    max_packet_flits: int | None = None,
    online_routing: bool = False,
) -> list[_Packet]:
    if flit_width <= 0:
        raise ValueError(f"flit_width must be positive, got {flit_width}")
    if max_packet_flits is not None and max_packet_flits <= 0:
        raise ValueError(
            f"max_packet_flits must be positive, got {max_packet_flits}"
        )
    topology = _check_topology(topology)
    if online_routing and topology != "mesh":
        raise ValueError("online routing requires plain mesh endpoint NIs")
    state = _State()
    for task in tasks:
        deps = _incoming_deps(task, state.completions)
        if isinstance(task, P2P):
            lowered = _lower_p2p(
                task,
                mesh,
                deps,
                state,
                flit_width=flit_width,
                topology=topology,
                max_packet_flits=max_packet_flits,
                online_routing=online_routing,
            )
        elif isinstance(task, Multicast):
            lowered = _lower_multicast(
                task,
                mesh,
                deps,
                state,
                flit_width=flit_width,
                multicast_in_network=multicast_in_network,
                topology=topology,
                max_packet_flits=max_packet_flits,
            )
        elif isinstance(task, Compute):
            # Convert ops -> cycles using the matching per-kind power, mirroring
            # the MeshSim path. BookSim WAIT then represents the card being busy
            # for that many cycles. release_bits / store_bits are ignored
            # (BookSim has no memory model).
            kind = task.kind.lower()
            power_tops = tensor_power_tops if kind == "tensor" else vector_power_tops
            cycles = _ops_to_cycles(task.ops, power_tops)
            lowered = _lower_wait_like(
                task.task_id, task.card, None, cycles, deps, state, mesh, topology,
                start_cycle=task.start_cycle,
            )
        elif isinstance(task, Wait):
            lowered = _lower_wait_like(
                task.task_id, task.card, task.link, task.cycles, deps, state, mesh, topology,
                start_cycle=task.start_cycle,
            )
        else:
            raise TypeError(f"unsupported task type {type(task).__name__}")
        state.completions[task.task_id] = lowered.completion_ids
    return state.packets


def _lower_p2p(
    task: P2P,
    mesh,
    incoming_deps: set[int],
    state: _State,
    *,
    flit_width: int,
    topology: str,
    max_packet_flits: int | None,
    online_routing: bool = False,
) -> LoweredTask:
    if online_routing and task.path is None and topology == "mesh":
        # A plain mesh has one NI per router. Online adaptive routing must not
        # be rejected by an unrelated offline WFR path finder.
        event_ids = _append_packet_segments(
            state, cycle=task.start_cycle, src_ni=task.src, dst=str(task.dst),
            total_flits=_ceil_flits(task.bits, flit_width), deps=incoming_deps,
            max_packet_flits=max_packet_flits,
        )
        return LoweredTask(root_ids=event_ids, completion_ids=event_ids)
    edges = list(task.path) if task.path is not None else _resolve_p2p_edges(mesh, task.src, task.dst)
    if task.path is None:
        first_src, first_dst = edges[0]
        last_src, last_dst = edges[-1]
        event_ids = _append_packet_segments(
            state,
            cycle=task.start_cycle,
            src_ni=_node_for_edge_source(mesh, first_src, first_dst, topology),
            dst=str(_node_for_edge_dest(mesh, last_src, last_dst, topology)),
            total_flits=_ceil_flits(task.bits, flit_width),
            deps=incoming_deps,
            max_packet_flits=max_packet_flits,
        )
        return LoweredTask(root_ids=event_ids, completion_ids=event_ids)

    root_ids: set[int] = set()
    prev_ids: set[int] | None = None
    for idx, (src, dst) in enumerate(edges):
        deps = set(incoming_deps if idx == 0 else prev_ids or ())
        event_ids = _append_packet_segments(
            state,
            cycle=task.start_cycle,
            src_ni=_node_for_edge_source(mesh, src, dst, topology),
            dst=str(_node_for_edge_dest(mesh, src, dst, topology)),
            total_flits=_ceil_flits(task.bits, flit_width),
            deps=deps,
            max_packet_flits=max_packet_flits,
        )
        if idx == 0:
            root_ids.update(event_ids)
        prev_ids = event_ids

    if prev_ids is None:
        raise ValueError(f"task {task.task_id}: P2P produced no packets")
    return LoweredTask(root_ids=root_ids, completion_ids=prev_ids)


def _lower_multicast(
    task: Multicast,
    mesh,
    incoming_deps: set[int],
    state: _State,
    *,
    flit_width: int,
    multicast_in_network: bool,
    topology: str,
    max_packet_flits: int | None,
) -> LoweredTask:
    if task.tree is None and multicast_in_network:
        dsts = ",".join(str(node_of(mesh, dst, 0, topology)) for dst in task.dsts if dst != task.src)
        if not dsts:
            raise ValueError(f"task {task.task_id}: native multicast has no destinations")
        event_ids = _append_packet_segments(
            state,
            cycle=task.start_cycle,
            src_ni=node_of(mesh, task.src, 0, topology),
            dst=dsts,
            total_flits=_ceil_flits(task.bits, flit_width),
            deps=set(incoming_deps),
            max_packet_flits=max_packet_flits,
        )
        return LoweredTask(root_ids=event_ids, completion_ids=event_ids)

    if task.tree is None:
        completion_ids: set[int] = set()
        root_ids: set[int] = set()
        for dst in task.dsts:
            if dst == task.src:
                continue
            p2p = P2P(
                task_id=task.task_id,
                deps=set(),
                start_cycle=task.start_cycle,
                src=task.src,
                dst=dst,
                bits=task.bits,
                routing=task.routing,
            )
            lowered = _lower_p2p(
                p2p,
                mesh,
                incoming_deps,
                state,
                flit_width=flit_width,
                topology=topology,
                max_packet_flits=max_packet_flits,
            )
            root_ids.update(lowered.root_ids)
            completion_ids.update(lowered.completion_ids)
        if not completion_ids:
            raise ValueError(f"task {task.task_id}: multicast fan-out produced no packets")
        return LoweredTask(root_ids=root_ids, completion_ids=completion_ids)

    return _lower_tree_edges(
        task_id=task.task_id,
        src=task.src,
        edges=list(task.tree),
        bits=task.bits,
        mesh=mesh,
        incoming_deps=incoming_deps,
        state=state,
        flit_width=flit_width,
        topology=topology,
        start_cycle=task.start_cycle,
        max_packet_flits=max_packet_flits,
    )


def _lower_tree_edges(
    *,
    task_id: int,
    src: int,
    edges: list[tuple[int, int]],
    bits: int,
    mesh,
    incoming_deps: set[int],
    state: _State,
    flit_width: int,
    topology: str,
    start_cycle: int,
    max_packet_flits: int | None,
) -> LoweredTask:
    children = _children_by_src(edges)
    ordered_edges = _tree_order(src, children)
    if len(ordered_edges) != len(edges):
        raise ValueError(f"task {task_id}: multicast tree is disconnected or cyclic")

    root_ids: set[int] = set()
    events_by_edge: dict[tuple[int, int], set[int]] = {}
    events_delivering_card: dict[int, set[int]] = {}

    for edge_src, edge_dst in ordered_edges:
        parent_events = events_delivering_card.get(edge_src)
        deps = set(incoming_deps if edge_src == src else parent_events or ())
        event_ids = _append_packet_segments(
            state,
            cycle=start_cycle,
            src_ni=_node_for_edge_source(mesh, edge_src, edge_dst, topology),
            dst=str(_node_for_edge_dest(mesh, edge_src, edge_dst, topology)),
            total_flits=_ceil_flits(bits, flit_width),
            deps=deps,
            max_packet_flits=max_packet_flits,
        )
        events_by_edge[(edge_src, edge_dst)] = event_ids
        events_delivering_card[edge_dst] = event_ids
        if edge_src == src:
            root_ids.update(event_ids)

    leaf_cards = {dst for _, dst in ordered_edges if dst not in children}
    completion_ids = {
        event_id
        for edge in ordered_edges
        if edge[1] in leaf_cards
        for event_id in events_by_edge[edge]
    }
    if not completion_ids:
        raise ValueError(f"task {task_id}: multicast tree produced no completion packets")
    return LoweredTask(root_ids=root_ids, completion_ids=completion_ids)


def _append_packet_segments(
    state: _State,
    *,
    cycle: int,
    src_ni: int,
    dst: str,
    total_flits: int,
    deps: Iterable[int],
    max_packet_flits: int | None,
) -> set[int]:
    """Append one logical transfer as a single message event.

    The trace is message-level: BookSim's trace manager cuts the message into
    packets of at most ``max_packet_flits`` flits (``# packet_flits=N`` in the
    header) as it injects them, so the trace and the simulator's dependency
    bookkeeping stay proportional to the number of transfers, not packets.
    The event completes when the last packet retires, so downstream tasks
    wait for the full logical transfer.
    """
    event_id = state.event_id()
    state.packets.append(_Packet(
        event_id=event_id,
        cycle=cycle,
        src_ni=src_ni,
        dst=dst,
        size=total_flits,
        deps=set(deps),
    ))
    return {event_id}


def _lower_wait_like(
    task_id: int,
    card: int | None,
    link: int | None,
    cycles: int,
    incoming_deps: set[int],
    state: _State,
    mesh,
    topology: str,
    *,
    start_cycle: int = 0,
) -> LoweredTask:
    if cycles <= 0:
        raise ValueError(f"task {task_id}: WAIT duration must be positive")
    if link is not None:
        src_ni = link
    elif card is not None:
        # BookSim ignores per-card slots; always use slot 0.
        src_ni = node_of(mesh, card, 0, topology)
    else:
        raise ValueError(
            f"task {task_id}: WAIT needs either a card or a link target"
        )
    event_id = state.event_id()
    packet = _Packet(
        event_id=event_id,
        cycle=start_cycle,
        src_ni=src_ni,
        dst="WAIT",
        size=cycles,
        deps=set(incoming_deps),
    )
    state.packets.append(packet)
    return LoweredTask(root_ids={event_id}, completion_ids={event_id})


def _ops_to_cycles(ops: int, power_tops: float) -> int:
    """Convert ops to cycles using ceiling division. Mirrors lower_meshsim."""
    ops_per_ns = int(power_tops * 1000)
    if ops_per_ns <= 0:
        raise ValueError(f"power_tops must be positive, got {power_tops}")
    return (ops + ops_per_ns - 1) // ops_per_ns


def ni_of(mesh, card_idx: int, slot: int) -> int:
    row, col = mesh.idx_to_coord(card_idx)
    port_y = slot // 2
    port_x = slot % 2
    gy = 2 * row + port_y
    gx = 2 * col + port_x
    return gy * (2 * mesh.cols) + gx


def node_of(mesh, card_idx: int, slot: int, topology: str = "cmesh") -> int:
    topology = _check_topology(topology)
    if topology == "mesh":
        return card_idx
    return ni_of(mesh, card_idx, slot)


def _node_for_edge_source(mesh, src: int, dst: int, topology: str) -> int:
    return node_of(mesh, src, _slot_for_edge(mesh, src, dst), topology)


def _node_for_edge_dest(mesh, src: int, dst: int, topology: str) -> int:
    return node_of(mesh, dst, _slot_for_edge(mesh, src, dst), topology)


def _slot_for_edge(mesh, src: int, dst: int) -> int:
    link_id = mesh.get_link(src, dst)
    if link_id is None:
        raise ValueError(f"no mesh link for edge ({src}, {dst})")
    link = mesh.get_link_info(link_id)
    if link is None:
        raise ValueError(f"no mesh link info for edge ({src}, {dst})")
    return _DIR_TO_SLOT[link.direction.name]


def _ceil_flits(bits: int, flit_width: int) -> int:
    return max(1, math.ceil(bits / flit_width))


def _check_topology(topology: str) -> str:
    topology = topology.lower()
    if topology not in {"cmesh", "mesh"}:
        raise ValueError(f"unsupported BookSim topology {topology!r}")
    return topology


def _incoming_deps(task: TaskLike, completions: dict[int, set[int]]) -> set[int]:
    deps: set[int] = set()
    for task_id in sorted(task.deps):
        try:
            deps.update(completions[task_id])
        except KeyError as exc:
            raise ValueError(
                f"task {task.task_id}: dependency task {task_id} has not been lowered"
            ) from exc
    return deps


def _children_by_src(edges: list[tuple[int, int]]) -> dict[int, list[int]]:
    children: dict[int, list[int]] = defaultdict(list)
    seen_child: set[int] = set()
    for src, dst in edges:
        if dst in seen_child:
            raise ValueError(f"multicast tree has multiple parents for card {dst}")
        seen_child.add(dst)
        children[src].append(dst)
    return children


def _tree_order(src: int, children: dict[int, list[int]]) -> list[tuple[int, int]]:
    ordered_edges: list[tuple[int, int]] = []
    queue: deque[int] = deque([src])
    while queue:
        parent = queue.popleft()
        for child in children.get(parent, []):
            ordered_edges.append((parent, child))
            queue.append(child)
    return ordered_edges


def _header(
    tasks: list[TaskLike],
    mesh,
    flit_width: int,
    multicast_in_network: bool,
    topology: str,
    max_packet_flits: int | None = None,
) -> list[str]:
    return [
        f"# topology: {topology} rows={mesh.rows} cols={mesh.cols} "
        f"flit_width={flit_width} multicast_in_network={int(multicast_in_network)}",
        f"# packet_flits={max_packet_flits or 0}  (message-level trace: the simulator cuts each "
        "message into packets of at most this many flits; 0 = one packet per message)",
        "# format:",
        "#   unicast message:  <id> <cycle> <src_ni> <dst_ni> <flits> [deps...]",
        "#   multicast message: <id> <cycle> <src_ni> <dst1,dst2,...> <flits> [deps...]",
        "#   wait event:        <id> <cycle> <ni> WAIT <cycles> [deps...]",
        "",
    ]
