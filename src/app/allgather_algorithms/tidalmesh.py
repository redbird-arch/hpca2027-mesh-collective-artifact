"""2D tidal mesh AllGather expressed in the IR.

The algorithm splits each rank's chunk into two halves and runs a
bidirectional tidal-line AllGather on each mesh dimension. Half XY uses
row lines first and column lines second. Half YX uses column lines first
and row lines second.

Every transfer is between adjacent cards on a mesh line, so it is emitted
as an explicit one-hop ``TaskGraph.p2p`` task with ``path=[(src, dst)]``.
"""

import math
import os
import sys

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

from mesh2d import Mesh2D
from description import TaskGraph


Deps = tuple[int, ...]
DepMap = dict[int, Deps]


def _deps(dep: int | None) -> tuple[int, ...]:
    return () if dep is None else (dep,)


def _add_link_p2p(
    graph: TaskGraph,
    src: int,
    dst: int,
    bits: int,
    *,
    deps=(),
    order: int = 0,
    name: str = "",
) -> int | None:
    """Add one adjacent-link P2P task, preserving legacy store-and-forward."""
    if bits <= 0:
        return None
    return graph.p2p(
        src,
        dst,
        bits,
        path=[(src, dst)],
        deps=deps,
        order=order,
        name=name,
    )


def _tidal_line_phase(
    graph: TaskGraph,
    line_nodes: list[int],
    bits: int,
    *,
    order_base: int,
    phase_deps: DepMap | None = None,
    name: str,
) -> DepMap:
    """Append one bidirectional tidal-line phase.

    Returns every delivery to each node. A later dimension that sends the
    node's aggregated line data must wait for all of these arrivals, not just
    one directional chain.
    """
    phase_deps = phase_deps or {}
    K = len(line_nodes)
    if bits <= 0 or K <= 1:
        return {}

    delivered_to: dict[tuple[int, int], int] = {}
    arrivals: dict[int, list[int]] = {node: [] for node in line_nodes}

    for t in range(K - 1):
        for n in range(K):
            src = line_nodes[n]

            # Right transfer: node n sends data from origin n-t to n+1.
            if n + 1 < K and n - t >= 0:
                origin_pos = n - t
                dst = line_nodes[n + 1]
                deps = (
                    phase_deps.get(src, ())
                    if t == 0
                    else _deps(delivered_to.get((origin_pos, n)))
                )
                task_id = _add_link_p2p(
                    graph,
                    src,
                    dst,
                    bits,
                    deps=deps,
                    order=order_base + t,
                    name=f"{name}_right_origin{line_nodes[origin_pos]}_t{t}_{src}to{dst}",
                )
                if task_id is not None:
                    delivered_to[(origin_pos, n + 1)] = task_id
                    arrivals[dst].append(task_id)

            # Left transfer: node n sends data from origin n+t to n-1.
            if n - 1 >= 0 and n + t < K:
                origin_pos = n + t
                dst = line_nodes[n - 1]
                deps = (
                    phase_deps.get(src, ())
                    if t == 0
                    else _deps(delivered_to.get((origin_pos, n)))
                )
                task_id = _add_link_p2p(
                    graph,
                    src,
                    dst,
                    bits,
                    deps=deps,
                    order=order_base + t,
                    name=f"{name}_left_origin{line_nodes[origin_pos]}_t{t}_{src}to{dst}",
                )
                if task_id is not None:
                    delivered_to[(origin_pos, n - 1)] = task_id
                    arrivals[dst].append(task_id)

    return {node: tuple(task_ids) for node, task_ids in arrivals.items()}


def allgather_tidalmesh(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """Build a 2D tidal mesh AllGather task graph.

    Args:
        mesh: Mesh2D topology.
        data_bits: Total AllGather data size in bits.
        verbose: If True, print split and phase stats.

    Returns:
        TaskGraph containing explicit one-hop P2P tasks.
    """
    R, C = mesh.rows, mesh.cols
    N = R * C

    per_node_bits = math.ceil(data_bits / N)
    xy_bits = math.ceil(per_node_bits / 2)
    yx_bits = per_node_bits - xy_bits

    if verbose:
        print(f"  tidalmesh: {R}x{C}, xy_bits={xy_bits}, yx_bits={yx_bits}")

    graph = TaskGraph(mesh)

    # Order layout to avoid collisions on shared links:
    #   Horizontal links: half A phase 1 (order 0..C-2),
    #                     half B phase 2 (order C-1..2C-3)
    #   Vertical links:   half B phase 1 (order 0..R-2),
    #                     half A phase 2 (order R-1..2R-3)
    order_p1_horiz = 0
    order_p2_horiz = C - 1
    order_p1_vert = 0
    order_p2_vert = R - 1

    # Half A: X-dim tidal (phase 1) -> Y-dim tidal (phase 2).
    phase1a_completion: DepMap = {}
    for r in range(R):
        row_nodes = [mesh.coord_to_idx(r, c) for c in range(C)]
        phase1a_completion.update(
            _tidal_line_phase(
                graph,
                row_nodes,
                xy_bits,
                order_base=order_p1_horiz,
                name=f"tidalmesh_xy_row{r}",
            )
        )

    phase2a_bits = C * xy_bits
    for c in range(C):
        col_nodes = [mesh.coord_to_idx(r, c) for r in range(R)]
        col_deps = {
            node: phase1a_completion[node]
            for node in col_nodes
            if node in phase1a_completion
        }
        _tidal_line_phase(
            graph,
            col_nodes,
            phase2a_bits,
            order_base=order_p2_vert,
            phase_deps=col_deps,
            name=f"tidalmesh_xy_col{c}",
        )

    # Half B: Y-dim tidal (phase 1) -> X-dim tidal (phase 2).
    phase1b_completion: DepMap = {}
    for c in range(C):
        col_nodes = [mesh.coord_to_idx(r, c) for r in range(R)]
        phase1b_completion.update(
            _tidal_line_phase(
                graph,
                col_nodes,
                yx_bits,
                order_base=order_p1_vert,
                name=f"tidalmesh_yx_col{c}",
            )
        )

    phase2b_bits = R * yx_bits
    for r in range(R):
        row_nodes = [mesh.coord_to_idx(r, c) for c in range(C)]
        row_deps = {
            node: phase1b_completion[node]
            for node in row_nodes
            if node in phase1b_completion
        }
        _tidal_line_phase(
            graph,
            row_nodes,
            phase2b_bits,
            order_base=order_p2_horiz,
            phase_deps=row_deps,
            name=f"tidalmesh_yx_row{r}",
        )

    return graph
