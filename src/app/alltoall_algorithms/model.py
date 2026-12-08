"""Shared AllToAll data model and schedule validation.

``data_bits`` is the aggregate data size of the collective.  For a mesh with
``P`` participating cards, every ordered source/destination transfer carries
``ceil(data_bits / P**2)`` bits.

The slot lower bound is the maximum number of fixed-XY transfers using any
directed physical link.  On a complete rectangular mesh this maximum occurs
on a directed middle link.
"""

from __future__ import annotations

import math
import random
import heapq
import time
from dataclasses import dataclass
from typing import Mapping, Sequence


Pair = tuple[int, int]


class IncompleteScheduleError(RuntimeError):
    """Raised when an AllToAll constructor omits one or more transfers."""


@dataclass(frozen=True)
class ScheduleReport:
    participants: int
    expected_pairs: int
    scheduled_pairs: int
    lower_bound_slots: int
    makespan_slots: int
    optimality_gap: int

    @property
    def complete(self) -> bool:
        return self.scheduled_pairs == self.expected_pairs

    @property
    def optimal(self) -> bool:
        return self.complete and self.optimality_gap == 0


def alltoall_pair_bits(data_bits: int, participants: int) -> int:
    if data_bits <= 0:
        raise ValueError(f"data_bits must be positive, got {data_bits}")
    if participants <= 0:
        raise ValueError(f"participants must be positive, got {participants}")
    return math.ceil(data_bits / (participants * participants))


PIECE_BDP_FACTOR = 16   # a piece must carry at least this many bandwidth-delay products
BISECT_BDP_FACTOR = 4   # a bisected half-chunk must carry at least this many bandwidth-delay products


def pipeline_pieces(nodes: int, chunk_bits: int | None = None, latency_ns: float | None = None,
                    bandwidth_gbps: float | None = None) -> int:
    """Default number of pipelined pieces per hop task for store-and-forward
    emission (Water per-hop and BALD-BT): more pieces on small meshes, where
    the pipeline fill of whole-chunk hops dominates, fewer on large ones to
    bound the task count.  With the chunk size and the link parameters, the
    count is capped so that every piece carries at least ``PIECE_BDP_FACTOR``
    bandwidth-delay products (latency x bandwidth): pieces that are small
    against the per-hop latency only add latency."""
    base = 16 if nodes <= 16 else 8 if nodes <= 64 else 4
    if chunk_bits is None or not latency_ns or not bandwidth_gbps:
        return base
    bdp_bits = latency_ns * bandwidth_gbps          # Gbit/s x ns = bits
    cap = int(chunk_bits // max(1.0, PIECE_BDP_FACTOR * bdp_bits))
    return max(1, min(base, cap))


def middle_link_load(rows: int, cols: int) -> tuple[int, int, int]:
    """Return ``(vertical, horizontal, maximum)`` directed-link workloads."""
    if rows <= 0 or cols <= 0:
        raise ValueError(f"invalid mesh shape {rows}x{cols}")
    vertical = math.ceil(rows / 2) * (rows // 2) * cols
    horizontal = math.ceil(cols / 2) * (cols // 2) * rows
    return vertical, horizontal, max(vertical, horizontal)


def alltoall_time_lower_bound(
    rows: int,
    cols: int,
    pair_bits: int,
    bandwidth_gbps: float,
    link_latency_ns: float,
) -> float:
    """Return the capacity/dilation lower bound in nanoseconds.

    Independent AllToAll packets pipeline across a busy link, so link latency
    is not multiplied by the number of packets using that link. The capacity
    bound serializes the middle-link workload and pays one link latency. The
    dilation bound covers one packet traversing the mesh diameter.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"invalid mesh shape {rows}x{cols}")
    if pair_bits <= 0:
        raise ValueError(f"pair_bits must be positive, got {pair_bits}")
    if bandwidth_gbps <= 0:
        raise ValueError(
            f"bandwidth_gbps must be positive, got {bandwidth_gbps}"
        )
    if link_latency_ns < 0:
        raise ValueError(
            f"link_latency_ns must be nonnegative, got {link_latency_ns}"
        )
    if rows * cols <= 1:
        return 0.0

    _vertical, _horizontal, congestion = middle_link_load(rows, cols)
    serialization_ns = math.ceil(pair_bits / bandwidth_gbps)
    capacity_bound = congestion * serialization_ns + link_latency_ns
    diameter = rows + cols - 2
    dilation_bound = serialization_ns + diameter * link_latency_ns
    return max(capacity_bound, dilation_bound)


def xy_link_workload(mesh) -> dict[int, int]:
    from alltoall_algorithms.faults import fault_aware_link_path

    workload = {lid: 0 for lid in mesh.alive_link_ids()}
    nodes = list(mesh.alive_card_ids())
    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            for lid in fault_aware_link_path(mesh, src, dst):
                workload[lid] += 1
    return workload


def xy_slot_lower_bound(mesh) -> int:
    """Calculate the bound from actual XY paths, then check the mesh formula."""
    actual = max(xy_link_workload(mesh).values(), default=0)
    if not getattr(mesh, "has_faults", False):
        _vertical, _horizontal, formula = middle_link_load(
            mesh.rows, mesh.cols
        )
        if actual != formula:
            raise AssertionError(
                f"middle-link formula mismatch for {mesh.rows}x{mesh.cols}: "
                f"paths={actual}, formula={formula}"
            )
    return actual


def expected_pairs(mesh) -> set[Pair]:
    nodes = list(mesh.alive_card_ids())
    return {(src, dst) for src in nodes for dst in nodes if src != dst}


def path_slot_lower_bound(
    paths: Mapping[Pair, Sequence[int]],
) -> int:
    """Maximum directed-link workload of one explicit route per pair."""
    workload: dict[int, int] = {}
    for path in paths.values():
        for link_id in path:
            workload[link_id] = workload.get(link_id, 0) + 1
    return max(workload.values(), default=0)


def alltoall_path_time_lower_bound(
    paths: Mapping[Pair, Sequence[int]],
    pair_bits: int,
    bandwidth_gbps: float,
    link_latency_ns: float,
) -> float:
    """Capacity/dilation bound for an explicit fault-aware path set."""
    if pair_bits <= 0:
        raise ValueError(f"pair_bits must be positive, got {pair_bits}")
    if bandwidth_gbps <= 0:
        raise ValueError(
            f"bandwidth_gbps must be positive, got {bandwidth_gbps}"
        )
    if link_latency_ns < 0:
        raise ValueError(
            f"link_latency_ns must be nonnegative, got {link_latency_ns}"
        )
    if not paths:
        return 0.0
    serialization_ns = math.ceil(pair_bits / bandwidth_gbps)
    capacity = (
        path_slot_lower_bound(paths) * serialization_ns
        + link_latency_ns
    )
    dilation = (
        serialization_ns
        + max((len(path) for path in paths.values()), default=0)
        * link_latency_ns
    )
    return max(capacity, dilation)


def color_paths_at_congestion_bound(
    paths: Mapping[Pair, Sequence[int]],
    lower_bound: int,
    *,
    attempts: int = 64,
    time_limit_seconds: float | None = None,
) -> dict[Pair, int] | None:
    """Color whole directed paths using at most ``lower_bound`` slots.

    This is deterministic multi-start DSATUR. A returned mapping is a
    certificate: paths sharing any directed link always have different slots.
    ``None`` means the heuristic did not find a coloring; it is not a proof
    that no such coloring exists.
    """
    pairs = sorted(paths)
    if not pairs:
        return {}
    by_link: dict[int, list[int]] = {}
    for vertex, pair in enumerate(pairs):
        for link_id in paths[pair]:
            by_link.setdefault(link_id, []).append(vertex)

    adjacency: list[set[int]] = [set() for _ in pairs]
    for vertices in by_link.values():
        vertex_set = set(vertices)
        for vertex in vertices:
            adjacency[vertex].update(vertex_set)
    for vertex in range(len(pairs)):
        adjacency[vertex].discard(vertex)

    deadline = (
        time.monotonic() + time_limit_seconds
        if time_limit_seconds is not None
        else None
    )
    for seed in range(attempts):
        if deadline is not None and time.monotonic() >= deadline:
            return None
        rng = random.Random(seed)
        colors = [-1] * len(pairs)
        saturation: list[set[int]] = [set() for _ in pairs]
        uncolored_count = len(pairs)
        versions = [0] * len(pairs)
        tie_break = (
            [float(vertex) for vertex in range(len(pairs))]
            if seed == 0
            else [rng.random() for _ in pairs]
        )
        priority = [
            (
                0,
                -len(adjacency[vertex]),
                tie_break[vertex],
                vertex,
                0,
            )
            for vertex in range(len(pairs))
        ]
        heapq.heapify(priority)

        while uncolored_count:
            if (
                deadline is not None
                and uncolored_count % 64 == 0
                and time.monotonic() >= deadline
            ):
                return None
            while priority:
                _neg_sat, _neg_degree, _tie, vertex, version = (
                    heapq.heappop(priority)
                )
                if colors[vertex] < 0 and version == versions[vertex]:
                    break
            else:
                raise AssertionError("DSATUR priority queue became empty")

            available = [
                color for color in range(lower_bound)
                if color not in saturation[vertex]
            ]
            if not available:
                break
            uncolored_neighbors = [
                neighbor for neighbor in adjacency[vertex]
                if colors[neighbor] < 0
            ]
            already_blocked = [0] * lower_bound
            for neighbor in uncolored_neighbors:
                for color in saturation[neighbor]:
                    already_blocked[color] += 1
            neighbor_count = len(uncolored_neighbors)
            scored = [
                (
                    neighbor_count - already_blocked[color],
                    0.0 if seed == 0 else rng.random(),
                    color,
                )
                for color in available
            ]
            color = min(scored)[2]
            colors[vertex] = color
            uncolored_count -= 1
            for neighbor in adjacency[vertex]:
                if (
                    colors[neighbor] < 0
                    and color not in saturation[neighbor]
                ):
                    saturation[neighbor].add(color)
                    versions[neighbor] += 1
                    heapq.heappush(
                        priority,
                        (
                            -len(saturation[neighbor]),
                            -len(adjacency[neighbor]),
                            tie_break[neighbor],
                            neighbor,
                            versions[neighbor],
                        ),
                    )
        if not uncolored_count:
            return {
                pair: colors[vertex]
                for vertex, pair in enumerate(pairs)
            }
    return None


def validate_hop_schedule(
    mesh,
    pair_slots: Mapping[Pair, Sequence[int]],
    paths: Mapping[Pair, Sequence[int]],
    *,
    require_optimal: bool = False,
) -> ScheduleReport:
    """Validate a per-hop schedule with strictly increasing hop slots."""
    expected = expected_pairs(mesh)
    actual = set(pair_slots)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        pieces = []
        if missing:
            pieces.append(f"missing {len(missing)} pair(s), first={missing[:8]}")
        if extra:
            pieces.append(f"unexpected {len(extra)} pair(s), first={extra[:8]}")
        raise IncompleteScheduleError("; ".join(pieces))

    occupied: dict[tuple[int, int], Pair] = {}
    max_slot = -1
    for pair in sorted(expected):
        path = list(paths[pair])
        slots = list(pair_slots[pair])
        if not path:
            raise ValueError(f"pair {pair} has an empty path")
        if len(path) != len(slots):
            raise ValueError(
                f"pair {pair}: {len(path)} hops but {len(slots)} slots"
            )
        if any(slot < 0 for slot in slots):
            raise ValueError(f"pair {pair} has a negative slot: {slots}")
        if any(a >= b for a, b in zip(slots, slots[1:])):
            raise ValueError(
                f"pair {pair} does not have strictly increasing hop slots: {slots}"
            )
        for lid, slot in zip(path, slots):
            key = (lid, slot)
            if key in occupied:
                raise ValueError(
                    f"directed link {lid} slot {slot} is shared by "
                    f"{occupied[key]} and {pair}"
                )
            occupied[key] = pair
            max_slot = max(max_slot, slot)

    lower_bound = path_slot_lower_bound(paths)
    makespan = max_slot + 1 if expected else 0
    report = ScheduleReport(
        participants=len(mesh.alive_card_ids()),
        expected_pairs=len(expected),
        scheduled_pairs=len(actual),
        lower_bound_slots=lower_bound,
        makespan_slots=makespan,
        optimality_gap=makespan - lower_bound,
    )
    if makespan < lower_bound:
        raise AssertionError(
            f"invalid makespan {makespan}, below link lower bound {lower_bound}"
        )
    if require_optimal and not report.optimal:
        raise RuntimeError(
            f"schedule is complete but not optimal: makespan={makespan}, "
            f"directed-link bound={lower_bound}, gap={report.optimality_gap}"
        )
    return report


def validate_path_slot_schedule(
    mesh,
    pair_slots: Mapping[Pair, int],
    paths: Mapping[Pair, Sequence[int]],
    *,
    require_optimal: bool = False,
) -> ScheduleReport:
    """Validate a whole-path schedule where every path uses one common slot."""
    expected = expected_pairs(mesh)
    actual = set(pair_slots)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise IncompleteScheduleError(
            f"missing={missing[:8]} ({len(missing)}), "
            f"extra={extra[:8]} ({len(extra)})"
        )

    occupied: dict[tuple[int, int], Pair] = {}
    max_slot = -1
    for pair in sorted(expected):
        slot = pair_slots[pair]
        if slot < 0:
            raise ValueError(f"pair {pair} has negative slot {slot}")
        for lid in paths[pair]:
            key = (lid, slot)
            if key in occupied:
                raise ValueError(
                    f"directed link {lid} slot {slot} is shared by "
                    f"{occupied[key]} and {pair}"
                )
            occupied[key] = pair
        max_slot = max(max_slot, slot)

    lower_bound = path_slot_lower_bound(paths)
    makespan = max_slot + 1 if expected else 0
    report = ScheduleReport(
        participants=len(mesh.alive_card_ids()),
        expected_pairs=len(expected),
        scheduled_pairs=len(actual),
        lower_bound_slots=lower_bound,
        makespan_slots=makespan,
        optimality_gap=makespan - lower_bound,
    )
    if require_optimal and not report.optimal:
        raise RuntimeError(
            f"whole-path schedule is not optimal: makespan={makespan}, "
            f"directed-link bound={lower_bound}, gap={report.optimality_gap}"
        )
    return report
