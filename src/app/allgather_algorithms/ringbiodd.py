"""
Bidirectional Hamiltonian Ring AllGather

Finds a Hamiltonian cycle on the 2D mesh and runs a bidirectional ring
AllGather where data flows clockwise and counter-clockwise simultaneously.

Even node count (R*C even):
    Hamiltonian cycle visits all N nodes. N-1 timesteps.

Odd node count (R and C both odd):
    N=R*C is odd. A Hamiltonian cycle on a bipartite graph needs even
    node count, so one node is excluded from the ring. Cycle visits N-1
    nodes. N-2 timesteps run on the ring. The excluded node participates
    through direct neighbor relays, matching the legacy generator.

Each ring edge is a single mesh link between adjacent nodes. Both
directed links of each edge are used simultaneously (clockwise +
counter-clockwise), achieving full link utilization with no endpoint
bottleneck (unlike a line).
"""

import os
import sys
import math
from typing import List, Tuple, Dict, Optional

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

from mesh2d import Mesh2D
from description import TaskGraph


# ----------------------------------------------------------------
# Hamiltonian cycle finding
# ----------------------------------------------------------------

def _build_serpentine_even_rows(R: int, C: int) -> List[int]:
    """
    Hamiltonian cycle on RxC grid where R is even, R≥2, C≥2.

    Column 0 serves as the return spine:
      - Row 0: left to right (cols 0..C-1)
      - Rows 1..R-1: snake through cols 1..C-1
        (odd rows go left, even rows go right)
      - Column 0: up from row R-1 to row 1

    Last interior row (R-1) is always odd (since R is even), so it
    ends at col 1, adjacent to the column-0 spine.
    """
    cycle = []

    # Top row: right
    for c in range(C):
        cycle.append(c)

    # Rows 1..R-1: snake through columns 1..C-1
    for r in range(1, R):
        if r % 2 == 1:
            for c in range(C - 1, 0, -1):
                cycle.append(r * C + c)
        else:
            for c in range(1, C):
                cycle.append(r * C + c)

    # Column 0: up from R-1 to 1
    for r in range(R - 1, 0, -1):
        cycle.append(r * C)

    return cycle


def _serpentine_cycle(R: int, C: int) -> List[int]:
    """
    Construct a Hamiltonian cycle on an RxC grid in O(N) time.
    Requires R*C to be even and both R,C ≥ 2.
    """
    if R % 2 == 0:
        return _build_serpentine_even_rows(R, C)
    else:
        # R odd implies C even (since R*C is even).
        # Build on transposed grid (CxR, C is even), then convert.
        transposed = _build_serpentine_even_rows(C, R)
        return [(idx % R) * C + (idx // R) for idx in transposed]


def _build_odd_odd_cycle(R: int, C: int) -> Tuple[List[int], int]:
    """
    Hamiltonian cycle on RC-1 nodes of an RxC grid where both R,C are odd (≥3).

    Construction:
      1. Serpentine on rows 0..R-2 (R-1 rows, even) using col 0 as spine.
      2. Last interior row (R-2, odd index → goes left) is stitched with
         row R-1: for each pair of columns, detour down into row R-1 and
         back up, adding C-1 nodes from the bottom row (cols 1..C-1).
      3. Excluded node: (R-1)*C  (bottom-left corner, col 0 of last row).

    Returns:
        (cycle, excluded_node)
    """
    cycle: List[int] = []

    # Row 0: right
    for c in range(C):
        cycle.append(c)

    # Rows 1..R-3: normal snake through cols 1..C-1
    for r in range(1, R - 2):
        if r % 2 == 1:  # left
            for c in range(C - 1, 0, -1):
                cycle.append(r * C + c)
        else:  # right
            for c in range(1, C):
                cycle.append(r * C + c)

    # Row R-2 (odd index, goes left) stitched with row R-1.
    # Zigzag: even positions go down, odd positions come back up.
    r_last = R - 2
    for i, c in enumerate(range(C - 1, 0, -1)):
        if i % 2 == 0:  # down into row R-1
            cycle.append(r_last * C + c)
            cycle.append((R - 1) * C + c)
        else:  # up from row R-1
            cycle.append((R - 1) * C + c)
            cycle.append(r_last * C + c)

    # Col 0 spine: up from R-2 to 1
    for r in range(R - 2, 0, -1):
        cycle.append(r * C)

    excluded = (R - 1) * C  # bottom-left corner
    return cycle, excluded


def _find_spiral_ring_odd(R: int, C: int) -> Tuple[List[int], int]:
    """
    For an odd square mesh (R==C, R odd), find a Hamiltonian cycle on
    N-1 nodes excluding the center, using the spiral method from
    ring_odd_bi_example.py.

    Returns:
        (ring, excluded_node)
    """
    n = R  # square
    center = (n * ((n - 1) // 2)) + ((n - 1) // 2)

    ring = []
    y = (n - 1) // 2
    x = (n - 1) // 2 - 1
    ring.append(n * y + x)
    y -= 1
    ring.append(n * y + x)
    x += 1
    ring.append(n * y + x)
    x += 1
    ring.append(n * y + x)
    y += 1
    ring.append(n * y + x)
    y += 1
    ring.append(n * y + x)
    x -= 1
    ring.append(n * y + x)
    x -= 1
    ring.append(n * y + x)

    while x > 0:
        x -= 1
        const = x
        if y < (n - 1) // 2:
            while y != const:
                ring.append(n * y + x)
                y -= 1
            while x != (n - 1 - const):
                ring.append(n * y + x)
                x += 1
            while y != (n - 1 - const):
                ring.append(n * y + x)
                y += 1
            while x != const:
                ring.append(n * y + x)
                x -= 1
            while y != (n - 1) // 2:
                ring.append(n * y + x)
                y -= 1
            y += 1
        else:
            while y != (n - 1 - const):
                ring.append(n * y + x)
                y += 1
            while x != (n - 1 - const):
                ring.append(n * y + x)
                x += 1
            while y != const:
                ring.append(n * y + x)
                y -= 1
            while x != const:
                ring.append(n * y + x)
                x -= 1
            while y != (n - 1) // 2:
                ring.append(n * y + x)
                y += 1
            y -= 1

    y = (n - 1) // 2
    while len(ring) < n * n - 1:
        ring.append(n * y + x)
        x += 1

    return ring, center


def _get_ring(mesh: Mesh2D) -> Tuple[List[int], Optional[int]]:
    """
    Get a Hamiltonian cycle for the mesh.

    Returns:
        (ring, excluded_node)
        excluded_node is None for even node count. For square odd meshes this
        is the center; for rectangular odd meshes it is the construction's
        excluded corner.
    """
    R, C = mesh.rows, mesh.cols
    N = R * C

    if N % 2 == 0:
        # Even: O(N) serpentine Hamiltonian cycle on all nodes
        ring = _serpentine_cycle(R, C)
        return ring, None
    else:
        # Odd: exclude one node, cycle on N-1
        if R == C:
            ring, center = _find_spiral_ring_odd(R, C)
        else:
            ring, center = _build_odd_odd_cycle(R, C)
        # Verify it's a valid cycle
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            if mesh.get_link(a, b) is None:
                raise RuntimeError(
                    f"Spiral ring has non-adjacent pair {a}->{b}"
                )
        return ring, center


# ----------------------------------------------------------------
# IR task generation
# ----------------------------------------------------------------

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


def allgather_ringbiodd(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """
    Build a bidirectional Hamiltonian ring AllGather task graph.

    Args:
        mesh: Mesh2D topology
        data_bits: Total AllGather data size (bits)
        verbose: Print ring stats

    Returns:
        TaskGraph containing explicit one-hop P2P tasks.
    """
    R, C = mesh.rows, mesh.cols
    N = R * C

    ring, excluded = _get_ring(mesh)
    K = len(ring)  # K = N (even) or N-1 (odd)

    if verbose:
        print(f"  ringbiodd: ring_size={K}, excluded={excluded}")

    # Per-ring-node data, split into 2 halves
    # Ring has K nodes; data split among K (not N)
    per_node_bits = math.ceil(data_bits / K)
    cw_bits = math.ceil(per_node_bits / 2)   # clockwise
    ccw_bits = per_node_bits - cw_bits        # counter-clockwise

    graph = TaskGraph(mesh)

    # delivered_cw[(root_pos, ring_pos)] = task_id (clockwise delivery)
    # delivered_ccw[(root_pos, ring_pos)] = task_id (counter-clockwise)
    delivered_cw: Dict[Tuple[int, int], int] = {}
    delivered_ccw: Dict[Tuple[int, int], int] = {}

    num_timesteps = K - 1

    for t in range(num_timesteps):
        for root_pos in range(K):
            # Clockwise: node at (root_pos + t) sends to (root_pos + t + 1)
            src_pos = (root_pos + t) % K
            dst_pos = (root_pos + t + 1) % K
            src = ring[src_pos]
            dst = ring[dst_pos]

            dep = None
            if t > 0:
                dep = delivered_cw.get((root_pos, src_pos))
            task_id = _add_link_p2p(
                graph,
                src,
                dst,
                cw_bits,
                deps=_deps(dep),
                order=t,
                name=f"ringbiodd_cw_root{ring[root_pos]}_round{t}_{src}to{dst}",
            )
            if task_id is not None:
                delivered_cw[(root_pos, dst_pos)] = task_id

            # Counter-clockwise: node at (root_pos - t) sends to (root_pos - t - 1)
            src_pos_r = (root_pos - t) % K
            dst_pos_r = (root_pos - t - 1) % K
            src_r = ring[src_pos_r]
            dst_r = ring[dst_pos_r]

            dep_r = None
            if t > 0:
                dep_r = delivered_ccw.get((root_pos, src_pos_r))
            task_id_r = _add_link_p2p(
                graph,
                src_r,
                dst_r,
                ccw_bits,
                deps=_deps(dep_r),
                order=t,
                name=f"ringbiodd_ccw_root{ring[root_pos]}_round{t}_{src_r}to{dst_r}",
            )
            if task_id_r is not None:
                delivered_ccw[(root_pos, dst_pos_r)] = task_id_r

    # Handle excluded node (odd case), preserving legacy relay semantics.
    if excluded is not None:
        excluded_node = excluded
        # Find excluded node's neighbors that are in the ring.
        ring_set = set(ring)
        ring_pos_by_node = {node: pos for pos, node in enumerate(ring)}
        excluded_neighbors = []
        cr, cc = mesh.idx_to_coord(excluded_node)
        for nr, nc in mesh.get_neighbors(cr, cc):
            nb = mesh.coord_to_idx(nr, nc)
            if nb in ring_set:
                excluded_neighbors.append(nb)

        if len(excluded_neighbors) < 2:
            raise RuntimeError("Excluded node has fewer than 2 ring neighbors")

        num_relay = len(excluded_neighbors)

        # Distribute relay across ALL excluded-node neighbors round-robin.
        # Each (root_pos, direction) relay is assigned to a neighbor.
        # 2*K total relays (K cw + K ccw), spread across num_relay links.
        relay_idx = 0
        for root_pos in range(K):
            # CW half
            nb_i = relay_idx % num_relay
            nb = excluded_neighbors[nb_i]
            relay_pos = ring_pos_by_node[nb]
            dep_cw = delivered_cw.get((root_pos, relay_pos))
            _add_link_p2p(
                graph,
                nb,
                excluded_node,
                cw_bits,
                deps=_deps(dep_cw),
                order=num_timesteps + relay_idx // num_relay,
                name=(
                    f"ringbiodd_relay_cw_root{ring[root_pos]}_"
                    f"{nb}to{excluded_node}"
                ),
            )
            relay_idx += 1

            # CCW half
            nb_i = relay_idx % num_relay
            nb = excluded_neighbors[nb_i]
            relay_pos_r = ring_pos_by_node[nb]
            dep_ccw = delivered_ccw.get((root_pos, relay_pos_r))
            _add_link_p2p(
                graph,
                nb,
                excluded_node,
                ccw_bits,
                deps=_deps(dep_ccw),
                order=num_timesteps + relay_idx // num_relay,
                name=(
                    f"ringbiodd_relay_ccw_root{ring[root_pos]}_"
                    f"{nb}to{excluded_node}"
                ),
            )
            relay_idx += 1

        # Excluded node's own data to the ring via all neighbors.
        for i, nb in enumerate(excluded_neighbors):
            chunk = cw_bits if i % 2 == 0 else ccw_bits
            _add_link_p2p(
                graph,
                excluded_node,
                nb,
                chunk,
                order=0,
                name=f"ringbiodd_excluded_{excluded_node}to{nb}",
            )

    return graph
