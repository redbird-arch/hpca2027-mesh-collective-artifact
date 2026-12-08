from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from event import CommunicationEvent, EventType, GenericComputeEvent, MulticastEvent

from .routing import xy_path, xy_tree, wfr_nested_path, wfr_tree
from .tasks import Compute, Multicast, P2P, TaskLike, Wait


@dataclass
class LoweredTask:
    root_ids: set[int]
    completion_ids: set[int]


def _resolve_p2p_edges(mesh, src: int, dst: int) -> list[tuple[int, int]]:
    """Implicit P2P route: fault-tolerant nested Wild-First (sandwich) routing
    when the mesh has faults (routes around failed nodes/links, matching the
    BookSim lowering and wfr_nested_cmesh), plain XY DOR otherwise."""
    if getattr(mesh, "has_faults", False):
        edges = wfr_nested_path(mesh, src, dst, max_sandwiches=3)
        if edges is None:
            raise ValueError(f"no fault-tolerant route from {src} to {dst}")
        return edges
    return xy_path(mesh, src, dst)


def _resolve_tree_edges(mesh, src: int, dsts) -> list[tuple[int, int]]:
    """Implicit multicast tree: fault-tolerant WFR union when faulted, else XY."""
    if getattr(mesh, "has_faults", False):
        return wfr_tree(mesh, src, dsts)
    return xy_tree(mesh, src, dsts)


class _State:
    def __init__(self) -> None:
        self.next_event_id = 0
        self.next_bypass_id = 1
        self.events: list[GenericComputeEvent | CommunicationEvent | MulticastEvent] = []
        self.completions: dict[int, set[int]] = {}

    def event_id(self) -> int:
        event_id = self.next_event_id
        self.next_event_id += 1
        return event_id

    def reserve_event_ids(self, count: int) -> int:
        if count <= 0:
            raise ValueError(f"cannot reserve {count} event ids")
        event_id = self.next_event_id
        self.next_event_id += count
        return event_id

    def bypass_id(self) -> int:
        bypass_id = self.next_bypass_id
        self.next_bypass_id += 1
        return bypass_id


def lower_tasks(
    tasks: Iterable[TaskLike],
    mesh,
    *,
    tensor_power_tops: float = 256.0,
    vector_power_tops: float = 8.0,
) -> list[GenericComputeEvent | CommunicationEvent | MulticastEvent]:
    state = _State()
    for task in tasks:
        deps = _incoming_deps(task, state.completions)
        if isinstance(task, P2P):
            lowered = _lower_p2p(task, mesh, deps, state)
        elif isinstance(task, Multicast):
            lowered = _lower_multicast(task, mesh, deps, state)
        elif isinstance(task, Compute):
            lowered = _lower_compute(
                task, deps, state,
                tensor_power_tops=tensor_power_tops,
                vector_power_tops=vector_power_tops,
                mesh=mesh,
            )
        elif isinstance(task, Wait):
            lowered = _lower_wait(
                task, deps, state,
                mesh=mesh,
            )
        else:
            raise TypeError(f"unsupported task type {type(task).__name__}")
        state.completions[task.task_id] = lowered.completion_ids
    return state.events


def write_trace(
    tasks: Iterable[TaskLike],
    mesh,
    filepath: str | Path,
    *,
    tensor_power_tops: float = 256.0,
    vector_power_tops: float = 8.0,
) -> None:
    task_list = list(tasks)
    events = lower_tasks(
        task_list,
        mesh,
        tensor_power_tops=tensor_power_tops,
        vector_power_tops=vector_power_tops,
    )
    lines = _header(task_list, mesh)
    lines.extend(event.to_trace_line() for event in sorted(events, key=lambda e: e.event_id))

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _lower_p2p(
    task: P2P,
    mesh,
    incoming_deps: set[int],
    state: _State,
) -> LoweredTask:
    edges = list(task.path) if task.path is not None else _resolve_p2p_edges(mesh, task.src, task.dst)
    use_bypass = task.path is None if task.bypass is None else task.bypass
    bypass_id = (
        state.bypass_id()
        if use_bypass
        else 0
    )
    root_ids: set[int] = set()
    prev_id: int | None = None

    for idx, (src, dst) in enumerate(edges):
        event_id = state.event_id()
        link_id = _link_id(mesh, src, dst)
        deps = set(incoming_deps if idx == 0 else {prev_id})
        event = CommunicationEvent(
            event_id=event_id,
            location=link_id,
            start_time=task.start_cycle,
            workload=task.bits,
            dependencies=deps,
            order=task.order,
            bypass_id=bypass_id,
            released_bits=task.release_bits if idx == 0 else 0,
            stored_bits=task.store_bits if idx == len(edges) - 1 else 0,
        )
        state.events.append(event)
        if idx == 0:
            root_ids.add(event_id)
        prev_id = event_id

    if prev_id is None:
        raise ValueError(f"task {task.task_id}: P2P produced no events")
    return LoweredTask(root_ids=root_ids, completion_ids={prev_id})


def _lower_multicast(
    task: Multicast,
    mesh,
    incoming_deps: set[int],
    state: _State,
) -> LoweredTask:
    # Resolve bypass: None auto-picks based on tree presence (True for routing,
    # False for explicit tree). Explicit True/False overrides.
    use_bypass = task.tree is None if task.bypass is None else task.bypass

    if task.tree is None and use_bypass:
        return _lower_multicast_macro(task, mesh, incoming_deps, state)

    # bypass=False on a routed multicast falls through to per-edge XY tree
    # expansion so we get consistent store-and-forward semantics.
    edges = list(task.tree) if task.tree is not None else _resolve_tree_edges(mesh, task.src, task.dsts)
    return _lower_tree_edges(
        task_id=task.task_id,
        src=task.src,
        bits=task.bits,
        edges=edges,
        mesh=mesh,
        incoming_deps=incoming_deps,
        state=state,
        bypass_id=state.bypass_id() if use_bypass else 0,
        release_bits=task.release_bits,
        store_bits=task.store_bits,
        order=task.order,
        start_cycle=task.start_cycle,
    )


def _lower_multicast_macro(
    task: Multicast,
    mesh,
    incoming_deps: set[int],
    state: _State,
) -> LoweredTask:
    edges = _resolve_tree_edges(mesh, task.src, task.dsts)
    children = _children_by_src(edges)
    ordered_edges = _tree_order(task.src, children)
    if len(ordered_edges) != len(edges):
        raise ValueError(f"task {task.task_id}: multicast tree is disconnected or cyclic")
    if not ordered_edges:
        raise ValueError(f"task {task.task_id}: multicast produced no completion events")

    first_event_id = state.reserve_event_ids(len(ordered_edges))
    root_ids = {first_event_id}
    completion_ids = {first_event_id}

    event = MulticastEvent(
        event_id=first_event_id,
        src=task.src,
        dsts=list(task.dsts),
        start_time=task.start_cycle,
        workload=task.bits,
        dependencies=set(incoming_deps),
        order=task.order,
        bypass_id=state.bypass_id(),
        released_bits=task.release_bits,
        stored_bits=task.store_bits,
    )
    state.events.append(event)
    return LoweredTask(root_ids=root_ids, completion_ids=completion_ids)


def _lower_tree_edges(
    *,
    task_id: int,
    src: int,
    bits: int,
    edges: list[tuple[int, int]],
    mesh,
    incoming_deps: set[int],
    state: _State,
    bypass_id: int,
    release_bits: int,
    store_bits: int,
    order: int,
    start_cycle: int,
) -> LoweredTask:
    children = _children_by_src(edges)
    ordered_edges = _tree_order(src, children)
    if len(ordered_edges) != len(edges):
        raise ValueError(f"task {task_id}: multicast tree is disconnected or cyclic")

    event_by_edge: dict[tuple[int, int], int] = {}
    event_delivering_card: dict[int, int] = {}
    root_ids: set[int] = set()
    release_applied = False

    for edge in ordered_edges:
        edge_src, edge_dst = edge
        event_id = state.event_id()
        parent_event = event_delivering_card.get(edge_src)
        deps = set(incoming_deps if edge_src == src else {parent_event})
        deps.discard(None)

        edge_released = 0
        if edge_src == src and not release_applied:
            edge_released = release_bits
            release_applied = True

        event = CommunicationEvent(
            event_id=event_id,
            location=_link_id(mesh, edge_src, edge_dst),
            start_time=start_cycle,
            workload=bits,
            dependencies=deps,
            order=order,
            bypass_id=bypass_id,
            released_bits=edge_released,
            stored_bits=store_bits,
        )
        state.events.append(event)
        event_by_edge[edge] = event_id
        event_delivering_card[edge_dst] = event_id
        if edge_src == src:
            root_ids.add(event_id)

    leaf_cards = {dst for _, dst in ordered_edges if dst not in children}
    completion_ids = {
        event_by_edge[edge]
        for edge in ordered_edges
        if edge[1] in leaf_cards
    }
    if not completion_ids:
        raise ValueError(f"task {task_id}: multicast produced no completion events")
    return LoweredTask(root_ids=root_ids, completion_ids=completion_ids)


def _lower_compute(
    task: Compute,
    incoming_deps: set[int],
    state: _State,
    *,
    tensor_power_tops: float,
    vector_power_tops: float,
    mesh,
) -> LoweredTask:
    kind = task.kind.lower()
    if kind == "tensor":
        power_tops = tensor_power_tops
    elif kind == "vector":
        power_tops = vector_power_tops
    else:
        raise ValueError(f"task {task.task_id}: unsupported compute kind {task.kind!r}")

    location = _compute_resource_id(mesh, task.card, task.slot)
    release_memory_node = (
        _memory_node_id(mesh, task.card, task.release_memory_slot)
        if task.release_bits > 0 else None
    )
    store_memory_node = (
        _memory_node_id(mesh, task.card, task.store_memory_slot)
        if task.store_bits > 0 else None
    )

    event_id = state.event_id()
    event = GenericComputeEvent(
        event_id=event_id,
        location=location,
        start_time=task.start_cycle,
        cycles=_ops_to_cycles(task.ops, power_tops),
        dependencies=set(incoming_deps),
        order=task.order,
        released_bits=task.release_bits,
        stored_bits=task.store_bits,
        release_memory_node=release_memory_node,
        store_memory_node=store_memory_node,
    )
    state.events.append(event)
    return LoweredTask(root_ids={event_id}, completion_ids={event_id})


def _lower_wait(
    task: Wait,
    incoming_deps: set[int],
    state: _State,
    *,
    mesh,
) -> LoweredTask:
    if task.link is not None:
        location = task.link
        release_memory_node = None
        store_memory_node = None
    else:
        location = _compute_resource_id(mesh, task.card, task.slot)
        release_memory_node = (
            _memory_node_id(mesh, task.card, task.release_memory_slot)
            if task.release_bits > 0 else None
        )
        store_memory_node = (
            _memory_node_id(mesh, task.card, task.store_memory_slot)
            if task.store_bits > 0 else None
        )

    event_id = state.event_id()
    event = GenericComputeEvent(
        event_id=event_id,
        location=location,
        start_time=task.start_cycle,
        cycles=task.cycles,
        dependencies=set(incoming_deps),
        order=task.order,
        released_bits=task.release_bits,
        stored_bits=task.store_bits,
        release_memory_node=release_memory_node,
        store_memory_node=store_memory_node,
        kind=EventType.WAIT,
    )
    state.events.append(event)
    return LoweredTask(root_ids={event_id}, completion_ids={event_id})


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


def _ops_to_cycles(ops: int, power_tops: float) -> int:
    ops_per_ns = int(power_tops * 1000)
    if ops_per_ns <= 0:
        raise ValueError(f"power_tops must be positive, got {power_tops}")
    return (ops + ops_per_ns - 1) // ops_per_ns


def _compute_resource_id(mesh, card: int, slot: int) -> int:
    if not hasattr(mesh, "compute_resource"):
        raise TypeError(
            "topology has no `compute_resource(card, slot)` method; "
            "cannot resolve Compute/Wait target"
        )
    return mesh.compute_resource(card, slot)


def _memory_node_id(mesh, card: int, slot: int) -> int:
    if not hasattr(mesh, "memory_node"):
        raise TypeError(
            "topology has no `memory_node(card, slot)` method; "
            "cannot resolve memory node for release/store"
        )
    return mesh.memory_node(card, slot)


def _link_id(mesh, src: int, dst: int) -> int:
    link_id = mesh.get_link(src, dst)
    if link_id is None:
        raise ValueError(f"no mesh link for edge ({src}, {dst})")
    return link_id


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


def _header(tasks: list[TaskLike], mesh) -> list[str]:
    topo_parts = [f"mesh2d rows={mesh.rows} cols={mesh.cols}"]
    for attr in ("compute_resources_per_card", "memory_nodes_per_card"):
        if hasattr(mesh, attr):
            topo_parts.append(f"{attr}={getattr(mesh, attr)}")
    return [
        "# topology: " + " ".join(topo_parts),
        "# format:",
        "#   communication (type=0): 0 <id> <link_id> <start_time> <bits> <deps> <order> <bypass_id> <released_bits> <stored_bits>",
        "#   compute       (type=1): 1 <id> <compute_resource> <start_time> <cycles> <deps> <order> <released_bits> <stored_bits> [<release_mem_node> <store_mem_node>]",
        "#   wait          (type=2): 2 <id> <location>         <start_time> <cycles> <deps> <order> <released_bits> <stored_bits> [<release_mem_node> <store_mem_node>]",
        "#   multicast    (type=3): 3 <first_id> <src_card> <start_time> <bits> <deps> <order> <bypass_id> <released_bits> <stored_bits> <dst1,dst2,...>",
        "",
    ]
