"""
MPI Ring AllToAll

The surviving ranks form the logical ring 0→1→2→...→N-1→0.
Each source initially packs its N-1 remote-destination blocks in ring order.
In every step, each rank sends its current packet to its next logical
neighbor, consumes the first block received from its previous neighbor, and
forwards the remaining blocks in the following step.

The packet therefore contains N-step blocks at step ``step``.  A forwarding
dependency ensures that a rank cannot send step k+1 until its packet from
step k has arrived.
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


def alltoall_mpiring(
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
    Ring AllToAll on a 2D mesh.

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

    events: List[Event] = []
    eid = start_event_id
    bp = bypass_id + 1
    previous_incoming_tail = {}

    for step in range(1, N):
        next_incoming_tail = {}
        for dense_src in range(N):
            src = nodes[dense_src]
            dense_dst = (dense_src + 1) % N
            dst = nodes[dense_dst]
            if pair_workloads is None:
                packet_bits = (N - step) * per_transfer
            else:
                origin_dense = (dense_src - step + 1) % N
                origin = nodes[origin_dense]
                packet_bits = sum(
                    pair_workloads.get(
                        (origin, nodes[(origin_dense + offset) % N]),
                        0,
                    )
                    for offset in range(step, N)
                )
            if packet_bits <= 0:
                continue
            path = fault_aware_link_path(mesh, src, dst)

            prev_hop = None
            for hop_idx, link_id in enumerate(path):
                evt = CommunicationEvent(
                    event_id=eid, location=link_id,
                    start_time=start_time, workload=packet_bits,
                    order=order + step - 1, bypass_id=bp)
                if hop_idx == 0 and dense_src in previous_incoming_tail:
                    evt.add_dependency(previous_incoming_tail[dense_src])
                elif hop_idx > 0:
                    evt.add_dependency(prev_hop)
                events.append(evt)
                prev_hop = eid
                eid += 1
            next_incoming_tail[dense_dst] = prev_hop
            bp += 1
        previous_incoming_tail = next_incoming_tail

    return events, eid, order + N - 1, bp
