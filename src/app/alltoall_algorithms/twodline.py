"""Deterministic per-hop two-dimensional line AllToAll.

Every ordered source/destination payload is split into XY and YX halves.  The
first dimension retains coarse aggregation:

* XY sends one ``rows * xy_half_bits`` bundle per destination column.
* YX sends one ``cols * yx_half_bits`` bundle per destination row.

At the turn, the bundle is split into destination-sized grains.  Each turned
grain depends only on the bundle containing that grain.

Every physical hop is an independent store-and-forward P2P task.  A
deterministic one-dimensional wave schedules those hops: every directed link
sends a locally available packet in each wave slot, preferring the packet
with the farthest remaining destination.  The generated dependencies encode
both data readiness and the exact order on every directed physical link, so
neither MeshSim nor BookSim chooses the algorithmic order at runtime.

On horizontal links, native XY bundles form the first wave and turned YX
grains form the second.  On vertical links, native YX bundles form the first
wave and turned XY grains form the second.  Consequently, a rectangular mesh
keeps the longer (bottleneck) dimension busy while the shorter dimension
prepares the grains that will turn onto it.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, "../"))
sys.path.append(os.path.join(file_path, "../../"))

from topology.mesh2d import Mesh2D
from description import TaskGraph
from alltoall_algorithms.model import alltoall_pair_bits


Edge = tuple[int, int]


@dataclass(frozen=True)
class _WavePacket:
    start: int
    destination: int
    key: tuple[int, ...]


@dataclass(frozen=True)
class _WaveOperation:
    slot: int
    packet_index: int
    hop_index: int
    src_pos: int
    dst_pos: int


def _wave_operations(
    length: int,
    packets: list[_WavePacket],
) -> list[_WaveOperation]:
    """Schedule equal-sized packets on a bidirectional store-and-forward line.

    Arrivals from slot ``t`` become eligible in slot ``t + 1``.  Each
    directed edge independently selects the ready packet with:

    1. the longest remaining distance;
    2. the longest original distance;
    3. the deterministic packet key.

    A link can serve a locally available packet in slot zero while more distant
    packets travel toward it.
    """
    if length <= 0:
        raise ValueError(f"line length must be positive, got {length}")
    for packet in packets:
        if not (0 <= packet.start < length):
            raise ValueError(f"packet start {packet.start} outside line")
        if not (0 <= packet.destination < length):
            raise ValueError(
                f"packet destination {packet.destination} outside line"
            )
        if packet.start == packet.destination:
            raise ValueError("wave packet must traverse at least one hop")

    positions = [packet.start for packet in packets]
    hop_indices = [0 for _ in packets]
    unfinished = len(packets)
    slot = 0
    operations: list[_WaveOperation] = []

    while unfinished:
        candidates: dict[tuple[int, int], list[int]] = {}
        for packet_index, packet in enumerate(packets):
            position = positions[packet_index]
            if position == packet.destination:
                continue
            step = 1 if packet.destination > position else -1
            edge = (position, position + step)
            candidates.setdefault(edge, []).append(packet_index)

        if not candidates:
            raise AssertionError("wave scheduler stalled with unfinished packets")

        chosen: list[tuple[Edge, int]] = []
        for edge, packet_indices in candidates.items():
            packet_index = min(
                packet_indices,
                key=lambda index: (
                    -abs(packets[index].destination - positions[index]),
                    -abs(
                        packets[index].destination
                        - packets[index].start
                    ),
                    packets[index].key,
                ),
            )
            chosen.append((edge, packet_index))

        # Updates are synchronous: a packet cannot consume two links in one
        # store-and-forward wave slot.
        for (src_pos, dst_pos), packet_index in sorted(
            chosen,
            key=lambda item: (
                item[0][0],
                item[0][1],
                packets[item[1]].key,
            ),
        ):
            operations.append(
                _WaveOperation(
                    slot=slot,
                    packet_index=packet_index,
                    hop_index=hop_indices[packet_index],
                    src_pos=src_pos,
                    dst_pos=dst_pos,
                )
            )
            positions[packet_index] = dst_pos
            hop_indices[packet_index] += 1
            if dst_pos == packets[packet_index].destination:
                unfinished -= 1
        slot += 1

    return operations


def _emit_wave(
    graph: TaskGraph,
    line_nodes: list[int],
    packets: list[_WavePacket],
    bits: int,
    *,
    release_deps: dict[int, int],
    link_tails: dict[Edge, int],
    name_for_packet,
) -> tuple[dict[int, int], int]:
    """Emit a positional wave and return packet completion task IDs."""
    packet_tails: dict[int, int] = {}
    max_slot = -1
    for operation in _wave_operations(len(line_nodes), packets):
        packet_index = operation.packet_index
        src = line_nodes[operation.src_pos]
        dst = line_nodes[operation.dst_pos]
        edge = (src, dst)

        deps: set[int] = set()
        previous_hop = packet_tails.get(packet_index)
        if previous_hop is not None:
            deps.add(previous_hop)
        elif packet_index in release_deps:
            deps.add(release_deps[packet_index])
        previous_on_link = link_tails.get(edge)
        if previous_on_link is not None:
            deps.add(previous_on_link)

        task_id = graph.p2p(
            src,
            dst,
            bits,
            path=[edge],
            bypass=False,
            deps=deps,
            order=operation.slot,
            start_cycle=0,
            name=(
                f"{name_for_packet(packet_index)}_slot{operation.slot}_"
                f"hop{operation.hop_index}_{src}to{dst}"
            ),
        )
        packet_tails[packet_index] = task_id
        link_tails[edge] = task_id
        max_slot = max(max_slot, operation.slot)

    if len(packet_tails) != len(packets):
        raise AssertionError("not every wave packet received a completion task")
    return packet_tails, max_slot + 1


def _emit_first_stage(
    graph: TaskGraph,
    mesh: Mesh2D,
    *,
    orientation: str,
    half_bits: int,
    link_tails: dict[Edge, int],
) -> tuple[dict[tuple[int, int], int], int]:
    """Emit coarse first-dimension bundles as independent per-hop waves."""
    completions: dict[tuple[int, int], int] = {}
    if half_bits <= 0:
        return completions, 0

    if orientation == "xy":
        bundle_bits = mesh.rows * half_bits
        lines = [
            [mesh.coord_to_idx(row, col) for col in range(mesh.cols)]
            for row in range(mesh.rows)
        ]
    elif orientation == "yx":
        bundle_bits = mesh.cols * half_bits
        lines = [
            [mesh.coord_to_idx(row, col) for row in range(mesh.rows)]
            for col in range(mesh.cols)
        ]
    else:
        raise ValueError(f"unknown orientation {orientation!r}")

    max_slots = 0
    for line_index, nodes in enumerate(lines):
        packets = [
            _WavePacket(src_pos, turn_pos, (src_pos, turn_pos))
            for src_pos in range(len(nodes))
            for turn_pos in range(len(nodes))
            if src_pos != turn_pos
        ]
        if not packets:
            continue

        tails, slots = _emit_wave(
            graph,
            nodes,
            packets,
            bundle_bits,
            release_deps={},
            link_tails=link_tails,
            name_for_packet=lambda packet_index, li=line_index, ps=packets: (
                f"twodline_{orientation}_first_line{li}_"
                f"s{nodes[ps[packet_index].start]}_"
                f"t{nodes[ps[packet_index].destination]}"
            ),
        )
        max_slots = max(max_slots, slots)
        for packet_index, task_id in tails.items():
            packet = packets[packet_index]
            completions[
                (nodes[packet.start], nodes[packet.destination])
            ] = task_id

    return completions, max_slots


@dataclass(frozen=True)
class _TurnedGrain:
    orientation: str
    src: int
    dst: int
    turn: int
    line_index: int
    start_pos: int
    destination_pos: int
    bits: int
    release_dep: int | None


def _xy_turned_grains(
    mesh: Mesh2D,
    half_bits: int,
    bundle_completions: dict[tuple[int, int], int],
) -> list[_TurnedGrain]:
    if half_bits <= 0 or mesh.rows <= 1:
        return []

    grains: list[_TurnedGrain] = []
    for src in mesh.card_ids:
        src_row, src_col = mesh.idx_to_coord(src)
        for dst in mesh.card_ids:
            if src == dst:
                continue
            dst_row, dst_col = mesh.idx_to_coord(dst)
            if src_row == dst_row:
                continue
            turn = mesh.coord_to_idx(src_row, dst_col)
            grains.append(
                _TurnedGrain(
                    orientation="xy",
                    src=src,
                    dst=dst,
                    turn=turn,
                    line_index=dst_col,
                    start_pos=src_row,
                    destination_pos=dst_row,
                    bits=half_bits,
                    release_dep=bundle_completions.get((src, turn)),
                )
            )
    return grains


def _yx_turned_grains(
    mesh: Mesh2D,
    half_bits: int,
    bundle_completions: dict[tuple[int, int], int],
) -> list[_TurnedGrain]:
    if half_bits <= 0 or mesh.cols <= 1:
        return []

    grains: list[_TurnedGrain] = []
    for src in mesh.card_ids:
        src_row, src_col = mesh.idx_to_coord(src)
        for dst in mesh.card_ids:
            if src == dst:
                continue
            dst_row, dst_col = mesh.idx_to_coord(dst)
            if src_col == dst_col:
                continue
            turn = mesh.coord_to_idx(dst_row, src_col)
            grains.append(
                _TurnedGrain(
                    orientation="yx",
                    src=src,
                    dst=dst,
                    turn=turn,
                    line_index=dst_row,
                    start_pos=src_col,
                    destination_pos=dst_col,
                    bits=half_bits,
                    release_dep=bundle_completions.get((src, turn)),
                )
            )
    return grains


def _emit_turned_stage(
    graph: TaskGraph,
    mesh: Mesh2D,
    grains: list[_TurnedGrain],
    *,
    link_tails: dict[Edge, int],
) -> int:
    """Emit fine second-dimension grains as release-aware per-hop waves."""
    if not grains:
        return 0

    orientation = grains[0].orientation
    line_count = mesh.cols if orientation == "xy" else mesh.rows
    max_slots = 0
    for line_index in range(line_count):
        line_grains = sorted(
            (grain for grain in grains if grain.line_index == line_index),
            key=lambda grain: (grain.src, grain.dst),
        )
        if not line_grains:
            continue

        if orientation == "xy":
            nodes = [
                mesh.coord_to_idx(row, line_index)
                for row in range(mesh.rows)
            ]
        else:
            nodes = [
                mesh.coord_to_idx(line_index, col)
                for col in range(mesh.cols)
            ]
        packets = [
            _WavePacket(
                grain.start_pos,
                grain.destination_pos,
                (grain.src, grain.dst),
            )
            for grain in line_grains
        ]
        release_deps = {
            packet_index: grain.release_dep
            for packet_index, grain in enumerate(line_grains)
            if grain.release_dep is not None
        }
        _tails, slots = _emit_wave(
            graph,
            nodes,
            packets,
            line_grains[0].bits,
            release_deps=release_deps,
            link_tails=link_tails,
            name_for_packet=lambda packet_index, gs=line_grains: (
                f"twodline_{orientation}_second_"
                f"s{gs[packet_index].src}_d{gs[packet_index].dst}_"
                f"t{gs[packet_index].turn}"
            ),
        )
        max_slots = max(max_slots, slots)
    return max_slots


def alltoall_twodline(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    if mesh.has_faults:
        raise RuntimeError(
            "twodline has no defined single-fault row/column aggregation "
            "repair; use a fault-capable method such as water or teccl"
        )
    rows, cols = mesh.rows, mesh.cols
    participants = rows * cols
    graph = TaskGraph(mesh)
    if participants <= 1:
        return graph

    pair_bits = alltoall_pair_bits(data_bits, participants)
    xy_half_bits = (pair_bits + 1) // 2
    yx_half_bits = pair_bits // 2

    link_tails: dict[Edge, int] = {}
    xy_completions, xy_first_slots = _emit_first_stage(
        graph,
        mesh,
        orientation="xy",
        half_bits=xy_half_bits,
        link_tails=link_tails,
    )
    yx_completions, yx_first_slots = _emit_first_stage(
        graph,
        mesh,
        orientation="yx",
        half_bits=yx_half_bits,
        link_tails=link_tails,
    )

    # These phases use the opposite dimensions.  The existing link tails make
    # XY-second follow YX-first vertically and YX-second follow XY-first
    # horizontally, while each grain's own bundle dependency controls release.
    xy_second_slots = _emit_turned_stage(
        graph,
        mesh,
        _xy_turned_grains(mesh, xy_half_bits, xy_completions),
        link_tails=link_tails,
    )
    yx_second_slots = _emit_turned_stage(
        graph,
        mesh,
        _yx_turned_grains(mesh, yx_half_bits, yx_completions),
        link_tails=link_tails,
    )

    if verbose:
        horizontal_units = rows * ((cols * cols) // 4)
        vertical_units = cols * ((rows * rows) // 4)
        bottleneck = (
            "horizontal"
            if horizontal_units > vertical_units
            else "vertical"
            if vertical_units > horizontal_units
            else "both"
        )
        link_bits: dict[Edge, int] = {}
        link_tasks: dict[Edge, int] = {}
        link_service_ns: dict[Edge, int] = {}
        for task in graph.tasks:
            edge = task.path[0]
            link_bits[edge] = link_bits.get(edge, 0) + task.bits
            link_tasks[edge] = link_tasks.get(edge, 0) + 1
            link_service_ns[edge] = (
                link_service_ns.get(edge, 0)
                + math.ceil(task.bits / mesh.link_bandwidth)
                + math.ceil(mesh.link_latency)
            )
        critical_edge = max(
            link_service_ns,
            key=lambda edge: (
                link_service_ns[edge],
                link_bits[edge],
                edge,
            ),
        )
        print(
            f"  twodline: pair={pair_bits} bits, "
            f"xy_half={xy_half_bits}, yx_half={yx_half_bits}, "
            f"xy_bundle={rows * xy_half_bits}, "
            f"yx_bundle={cols * yx_half_bits}, "
            f"first_wave_slots=(xy={xy_first_slots},yx={yx_first_slots}), "
            f"second_wave_slots=(xy={xy_second_slots},yx={yx_second_slots}), "
            f"middle_units=(horizontal={horizontal_units},"
            f"vertical={vertical_units}), bottleneck={bottleneck}, "
            f"critical_link={critical_edge[0]}->{critical_edge[1]}, "
            f"critical_bits={link_bits[critical_edge]}, "
            f"critical_tasks={link_tasks[critical_edge]}, "
            f"meshsim_link_service={link_service_ns[critical_edge]} ns, "
            f"strict_link_chains={len(link_tails)}, tasks={len(graph.tasks)}"
        )
    return graph
