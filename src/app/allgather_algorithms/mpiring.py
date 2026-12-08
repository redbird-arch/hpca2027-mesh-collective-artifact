"""Logical unidirectional MPI-ring AllGather expressed in the IR.

The algorithm is topology-shape agnostic: ranks are ordered by surviving card
id and each round forwards every chunk to the next logical rank. Physical
routing is left to ``TaskGraph`` lowering. MeshSim expands each route-mode P2P
into link events, while BookSim emits one end-to-end packet.

Fault handling: the ring is built over the SURVIVING cards
(``mesh.alive_card_ids()``), so AllGather runs over ``N_alive`` ranks with
``per_node = ceil(data_bits / N_alive)``. A logical hop that skips a failed
node becomes a multi-hop route; the fault-tolerant (nested Wild-First /
sandwich) lowering routes it around the failed nodes and links. Supports both
failed links and failed nodes.
"""

import os
import sys
import math

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

from mesh2d import Mesh2D
from description import TaskGraph


def allgather_mpiring(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """
    Build a logical unidirectional MPI-ring AllGather task graph.

    Args:
        mesh:            Mesh2D topology.
        data_bits:       Total AllGather data size in bits.
        verbose:         If True, print ring stats.

    Returns:
        TaskGraph containing route-mode P2P tasks.
    """
    # Ring over the surviving cards only (identity on a fault-free mesh).
    ring = mesh.alive_card_ids()
    K = len(ring)

    if verbose:
        n_total = mesh.rows * mesh.cols
        note = f" (of {n_total}; {n_total - K} failed)" if K != n_total else ""
        print(f"  mpiring: logical_ring_size={K}{note}")

    per_node_bits = math.ceil(data_bits / K)
    graph = TaskGraph(mesh)

    # delivered[(root_pos, ring_pos)] = task_id of the hop that brought
    # ring[root_pos]'s chunk to ring[ring_pos]. Used to wire round k+1
    # dependencies.
    delivered: dict[tuple[int, int], int] = {}

    num_rounds = K - 1

    for k in range(num_rounds):
        for root_pos in range(K):
            # At round k, root_pos's chunk has reached ring position
            # (root_pos + k) % K and gets forwarded one step clockwise.
            src_pos = (root_pos + k) % K
            dst_pos = (root_pos + k + 1) % K
            src = ring[src_pos]
            dst = ring[dst_pos]

            deps = ()
            if k > 0:
                deps = (delivered[(root_pos, src_pos)],)

            task_id = graph.p2p(
                src,
                dst,
                per_node_bits,
                deps=deps,
                name=f"mpiring_chunk{root_pos}_round{k}",
            )
            delivered[(root_pos, dst_pos)] = task_id

    return graph
