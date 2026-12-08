"""
MPI Pairwise AllToAll

XOR direct-exchange schedule matching the Collective-Synthesizer reference
baseline.  In step k, logical rank r exchanges its blocks with ``r XOR k``.
The schedule takes N-1 steps and is defined only for a power-of-two number of
participating ranks.
"""

import os
import sys
import math
from collections.abc import Mapping
from typing import List, Tuple

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../'))
sys.path.append(os.path.join(file_path, '../../'))

from topology.mesh2d import Mesh2D
from app.event import CommunicationEvent, Event
from alltoall_algorithms.faults import (
    alive_nodes,
    fault_aware_link_path,
)
from alltoall_algorithms.alltoallv import DemandKey, prepare_demands


def _generate_pairwise_schedule(N: int) -> List[List[Tuple[int, int]]]:
    """Return reference-ordered directed sends for every XOR round."""
    if N <= 1:
        return []
    if N & (N - 1):
        raise ValueError(
            "MPI Pairwise XOR exchange requires a power-of-two number "
            f"of participating ranks, got {N}"
        )

    schedule: List[List[Tuple[int, int]]] = []
    for xor_distance in range(1, N):
        transfers: List[Tuple[int, int]] = []
        for rank in range(N):
            partner = rank ^ xor_distance
            if rank < partner:
                # Match pairwise.cpp insertion order: lower-to-partner first,
                # followed immediately by the reverse-direction transfer.
                transfers.append((rank, partner))
                transfers.append((partner, rank))
        schedule.append(transfers)
    return schedule


def alltoall_mpipairwise(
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
    """
    XOR Pairwise AllToAll on a 2D mesh.

    Args:
        mesh: Mesh2D topology
        data_bits: Aggregate uniform-collective data in bits. Ignored when
                   ``demands`` is provided.
        start_event_id: First event ID
        start_time: Earliest start_time (ns)
        order: Base event order
        bypass_id: Base bypass_id
        demands: Optional sparse/weighted AllToAllV demand mapping.
        volume_scale_bits: Bits represented by one demand-volume unit.

    Returns:
        (events, next_event_id, next_order, next_bypass_id)
    """
    nodes = alive_nodes(mesh)
    N = len(nodes)
    if N <= 1:
        return [], start_event_id, order, bypass_id + 1
    if N & (N - 1):
        raise ValueError(
            "MPI Pairwise XOR exchange requires a power-of-two number "
            f"of participating ranks, got {N}"
        )

    pair_workloads = None
    if demands is None:
        per_transfer = math.ceil(data_bits / (N * N))
    else:
        pair_workloads = prepare_demands(
            mesh,
            demands,
            volume_scale_bits=volume_scale_bits,
        ).bits
        per_transfer = 0

    schedule = _generate_pairwise_schedule(N)
    events: List[Event] = []
    eid = start_event_id
    bp = bypass_id + 1
    previous_round_terminals: List[int] = []

    for t, transfers in enumerate(schedule):
        round_terminals: List[int] = []
        last_event_by_link: dict[int, int] = {}
        for dense_src, dense_dst in transfers:
            src, dst = nodes[dense_src], nodes[dense_dst]
            workload = (
                per_transfer
                if pair_workloads is None
                else pair_workloads.get((src, dst), 0)
            )
            if workload <= 0:
                continue
            # The reference baseline traverses the last mesh dimension first.
            # For MeshSim's row-major 4x8 view of reference shape [8, 4], that is
            # vertical (Y) followed by horizontal (X).
            path = fault_aware_link_path(
                mesh, src, dst, preferred_order="YX"
            )
            prev_hop = None
            for hop_idx, link_id in enumerate(path):
                evt = CommunicationEvent(
                    event_id=eid, location=link_id,
                    start_time=start_time, workload=workload,
                    order=order + t, bypass_id=bp)
                if hop_idx == 0:
                    # pairwise.cpp advances to round k+1 only after every
                    # transfer in round k has completed.  MeshSim's ``order`` is
                    # local to a resource and is not a global round barrier,
                    # so express that barrier explicitly on each first hop.
                    evt.add_dependencies(previous_round_terminals)
                else:
                    evt.add_dependency(prev_hop)
                # pairwise.cpp visits complete transfers in insertion order
                # and reserves each traversed link at the earliest time
                # allowed by the preceding hop and that link's prior
                # reservation.  A per-link dependency preserves that exact
                # head-of-line order in MeshSim even when an earlier transfer
                # has not reached the link yet.
                if link_id in last_event_by_link:
                    evt.add_dependency(last_event_by_link[link_id])
                events.append(evt)
                prev_hop = eid
                last_event_by_link[link_id] = eid
                eid += 1
                # A distinct bypass group per hop keeps store-and-forward
                # dependency timing while retaining nonzero transfer IDs for
                # trace introspection.
                bp += 1
            if prev_hop is not None:
                round_terminals.append(prev_hop)
        previous_round_terminals = round_terminals

    return events, eid, order + len(schedule), bp
