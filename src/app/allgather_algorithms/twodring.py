"""2D bidirectional ring AllGather expressed in the IR.

The algorithm splits each rank's chunk into two halves:

* Half XY first circulates inside each row, then circulates the aggregated
  row data inside each column.
* Half YX first circulates inside each column, then circulates the aggregated
  column data inside each row.

Each logical transfer is emitted as a route-mode ``TaskGraph.p2p`` task.
Physical routing is left to the IR lowering, matching ``mpiring.py``.
"""

import math
import os
import sys

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

from mesh2d import Mesh2D
from description import TaskGraph


DepMap = dict[int, tuple[int, ...]]


def _ring_phase(
    graph: TaskGraph,
    ring_nodes: list[int],
    bits: int,
    *,
    phase_deps: DepMap | None = None,
    name: str,
) -> DepMap:
    """Append a 1D ring AllGather phase and return per-node completion deps."""
    phase_deps = phase_deps or {}
    K = len(ring_nodes)

    if bits <= 0 or K <= 1:
        return {node: tuple(phase_deps.get(node, ())) for node in ring_nodes}

    delivered: dict[tuple[int, int], int] = {}
    arrivals: dict[int, list[int]] = {node: [] for node in ring_nodes}

    for round_idx in range(K - 1):
        for root_pos in range(K):
            src_pos = (root_pos + round_idx) % K
            dst_pos = (root_pos + round_idx + 1) % K
            src = ring_nodes[src_pos]
            dst = ring_nodes[dst_pos]

            if round_idx == 0:
                deps = phase_deps.get(src, ())
            else:
                deps = (delivered[(root_pos, src_pos)],)

            task_id = graph.p2p(
                src,
                dst,
                bits,
                deps=deps,
                name=(
                    f"{name}_root{ring_nodes[root_pos]}"
                    f"_round{round_idx}_{src}to{dst}"
                ),
            )
            delivered[(root_pos, dst_pos)] = task_id
            arrivals[dst].append(task_id)

    # A later phase that uses a node's aggregated data must wait for every
    # chunk delivered to that node during this ring phase.
    return {node: tuple(arrivals[node]) for node in ring_nodes}


def allgather_twodring(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """Build a 2D bidirectional ring AllGather task graph.

    Args:
        mesh: Mesh2D topology.
        data_bits: Total AllGather data size in bits.
        verbose: If True, print split and phase stats.

    Returns:
        TaskGraph containing route-mode P2P tasks.
    """
    R, C = mesh.rows, mesh.cols
    N = R * C
    per_node_bits = math.ceil(data_bits / N)
    xy_bits = math.ceil(per_node_bits / 2)
    yx_bits = per_node_bits - xy_bits

    if verbose:
        print(
            "  twodring: "
            f"rows={R}, cols={C}, per_node={per_node_bits} bits, "
            f"xy_half={xy_bits} bits, yx_half={yx_bits} bits"
        )

    graph = TaskGraph(mesh)

    # Half A: row rings, then column rings with aggregated row data.
    row_xy_completion: DepMap = {}
    for r in range(R):
        row_nodes = [mesh.coord_to_idx(r, c) for c in range(C)]
        row_xy_completion.update(
            _ring_phase(
                graph,
                row_nodes,
                xy_bits,
                name=f"twodring_xy_row{r}",
            )
        )

    col_xy_bits = C * xy_bits
    for c in range(C):
        col_nodes = [mesh.coord_to_idx(r, c) for r in range(R)]
        col_deps = {
            node: row_xy_completion.get(node, ())
            for node in col_nodes
        }
        _ring_phase(
            graph,
            col_nodes,
            col_xy_bits,
            phase_deps=col_deps,
            name=f"twodring_xy_col{c}",
        )

    # Half B: column rings, then row rings with aggregated column data.
    col_yx_completion: DepMap = {}
    for c in range(C):
        col_nodes = [mesh.coord_to_idx(r, c) for r in range(R)]
        col_yx_completion.update(
            _ring_phase(
                graph,
                col_nodes,
                yx_bits,
                name=f"twodring_yx_col{c}",
            )
        )

    row_yx_bits = R * yx_bits
    for r in range(R):
        row_nodes = [mesh.coord_to_idx(r, c) for c in range(C)]
        row_deps = {
            node: col_yx_completion.get(node, ())
            for node in row_nodes
        }
        _ring_phase(
            graph,
            row_nodes,
            row_yx_bits,
            phase_deps=row_deps,
            name=f"twodring_yx_row{r}",
        )

    return graph
