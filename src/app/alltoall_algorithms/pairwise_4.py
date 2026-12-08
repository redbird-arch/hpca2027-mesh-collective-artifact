"""Four-round synchronized Pairwise AllToAll.

This is the Collective-Synthesizer ``pairwise.cpp`` schedule with a coarser
global synchronization interval.  Power-of-two collectives retain its XOR
round and insertion order.  Other sizes use equivalent round-robin pairings.
All sizes retain reference dimension-order/store-and-forward behavior and
deterministic per-link reservations.  The global barrier is inserted after
each group of four rounds instead of after every round.
"""

import math
import os
import sys
from collections.abc import Mapping
from typing import List, Tuple

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, "../"))
sys.path.append(os.path.join(file_path, "../../"))

from topology.mesh2d import Mesh2D
from app.event import CommunicationEvent, Event
from alltoall_algorithms.alltoallv import DemandKey, prepare_demands
from alltoall_algorithms.faults import alive_nodes, fault_aware_link_path
from alltoall_algorithms.mpipairwise import _generate_pairwise_schedule


SYNCHRONIZATION_ROUNDS = 4


def _generate_pairwise4_schedule(
    participant_count: int,
) -> List[List[Tuple[int, int]]]:
    """Return pairwise rounds for any positive participant count.

    Power-of-two sizes retain the reference XOR schedule exactly.  Other
    sizes use the circle-method round-robin schedule.  An odd-sized
    collective adds one dummy rank, giving every real rank one bye and
    covering every ordered real-rank pair exactly once.
    """
    if participant_count <= 1:
        return []
    if (participant_count & (participant_count - 1)) == 0:
        return _generate_pairwise_schedule(participant_count)

    dummy_rank = None
    rotation: list[int | None] = list(range(participant_count))
    if participant_count % 2:
        rotation.append(dummy_rank)
    round_count = len(rotation) - 1
    schedule: List[List[Tuple[int, int]]] = []

    for _round_index in range(round_count):
        pairs: list[tuple[int, int]] = []
        for index in range(len(rotation) // 2):
            left = rotation[index]
            right = rotation[-1 - index]
            if left is None or right is None:
                continue
            low, high = sorted((left, right))
            pairs.append((low, high))
        pairs.sort()

        transfers: List[Tuple[int, int]] = []
        for low, high in pairs:
            transfers.append((low, high))
            transfers.append((high, low))
        schedule.append(transfers)

        # Keep rank 0 fixed and rotate every other real/dummy rank.
        rotation = [rotation[0], rotation[-1], *rotation[1:-1]]

    return schedule


def alltoall_pairwise4(
    mesh: Mesh2D,
    data_bits: int,
    start_event_id: int = 0,
    start_time: int = 0,
    order: int = 0,
    bypass_id: int = 0,
    *,
    demands: Mapping[DemandKey, int] | None = None,
    volume_scale_bits: int = 1,
) -> Tuple[List[Event], int, int, int]:
    """Emit Pairwise with one global barrier per four rounds."""
    nodes = alive_nodes(mesh)
    participant_count = len(nodes)
    if participant_count <= 1:
        return [], start_event_id, order, bypass_id + 1
    pair_workloads = None
    if demands is None:
        per_transfer = math.ceil(
            data_bits / (participant_count * participant_count)
        )
    else:
        pair_workloads = prepare_demands(
            mesh,
            demands,
            volume_scale_bits=volume_scale_bits,
        ).bits
        per_transfer = 0

    schedule = _generate_pairwise4_schedule(participant_count)
    events: List[Event] = []
    event_id = start_event_id
    next_bypass_id = bypass_id + 1
    previous_group_terminals: List[int] = []

    for group_start in range(0, len(schedule), SYNCHRONIZATION_ROUNDS):
        group = schedule[group_start:group_start + SYNCHRONIZATION_ROUNDS]
        group_terminals: List[int] = []
        # Keep reservations across all four rounds.  This preserves the
        # reference transfer-insertion order on each contended physical link
        # while independent links and rounds remain free to overlap.
        last_event_by_link: dict[int, int] = {}

        for group_round, transfers in enumerate(group):
            round_index = group_start + group_round
            for dense_src, dense_dst in transfers:
                src, dst = nodes[dense_src], nodes[dense_dst]
                workload = (
                    per_transfer
                    if pair_workloads is None
                    else pair_workloads.get((src, dst), 0)
                )
                if workload <= 0:
                    continue

                path = fault_aware_link_path(
                    mesh,
                    src,
                    dst,
                    preferred_order="YX",
                )
                previous_hop = None
                for hop_index, link_id in enumerate(path):
                    event = CommunicationEvent(
                        event_id=event_id,
                        location=link_id,
                        start_time=start_time,
                        workload=workload,
                        order=order + round_index,
                        bypass_id=next_bypass_id,
                    )
                    if hop_index == 0:
                        event.add_dependencies(previous_group_terminals)
                    else:
                        event.add_dependency(previous_hop)
                    if link_id in last_event_by_link:
                        event.add_dependency(last_event_by_link[link_id])
                    events.append(event)
                    previous_hop = event_id
                    last_event_by_link[link_id] = event_id
                    event_id += 1
                    # One bypass group per hop retains store-and-forward
                    # timing in the event-based trace.
                    next_bypass_id += 1

                if previous_hop is not None:
                    group_terminals.append(previous_hop)

        # The next group waits for every transfer in this group, including a
        # slow transfer from an earlier round that may outlive a later round.
        previous_group_terminals = group_terminals

    return (
        events,
        event_id,
        order + len(schedule),
        next_bypass_id,
    )
