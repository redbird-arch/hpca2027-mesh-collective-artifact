"""
Direct Route AllToAll

Every node sends data_bits/N² to every other node directly via XY
routing. No scheduling — all N*(N-1) transfers issued simultaneously.

Supports two modes:
  bypass (default): each src→dst transfer is a bypass cut-through chain.
  perhop: each hop is a separate event with no bypass (store-and-forward).
"""

import os
import sys
import math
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


def alltoall_route(
    mesh: Mesh2D,
    data_bits: int,
    start_event_id: int = 0,
    start_time: int = 0,
    order: int = 0,
    bypass_id: int = 0,
    mode: str = "bypass",
) -> Tuple[List[Event], int, int, int]:
    """
    Direct XY-route AllToAll.

    Args:
        mesh: Mesh2D topology
        data_bits: Aggregate collective data (bits)
        start_event_id: First event ID
        start_time: Earliest start_time (ns)
        order: Base event order
        bypass_id: Base bypass_id
        mode: "bypass" for cut-through chains, "perhop" for per-hop events

    Returns:
        (events, next_event_id, next_order, next_bypass_id)
    """
    nodes = alive_nodes(mesh)
    N = len(nodes)
    per_transfer = math.ceil(data_bits / (N * N))

    events: List[Event] = []
    eid = start_event_id
    bp = bypass_id + 1

    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue

            path = fault_aware_link_path(mesh, src, dst)
            if not path:
                continue

            if mode == "bypass":
                prev_hop = None
                for hop_idx, link_id in enumerate(path):
                    evt = CommunicationEvent(
                        event_id=eid, location=link_id,
                        start_time=start_time, workload=per_transfer,
                        order=order, bypass_id=bp)
                    if hop_idx > 0:
                        evt.add_dependency(prev_hop)
                    events.append(evt)
                    prev_hop = eid
                    eid += 1
                bp += 1

            else:  # perhop
                prev_hop = None
                for hop_idx, link_id in enumerate(path):
                    evt = CommunicationEvent(
                        event_id=eid, location=link_id,
                        start_time=start_time, workload=per_transfer,
                        order=order + hop_idx, bypass_id=0)
                    if hop_idx > 0:
                        evt.add_dependency(prev_hop)
                    events.append(evt)
                    prev_hop = eid
                    eid += 1

    return events, eid, order, bp
