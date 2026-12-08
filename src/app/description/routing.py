from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable
from itertools import product


def xy_path(mesh, src: int, dst: int) -> list[tuple[int, int]]:
    """Return XY card-to-card edges from src to dst."""
    if src == dst:
        return []
    _require_card(mesh, src)
    _require_card(mesh, dst)

    edges: list[tuple[int, int]] = []
    row, col = mesh.idx_to_coord(src)
    dst_row, dst_col = mesh.idx_to_coord(dst)

    while col != dst_col:
        next_col = col + (1 if dst_col > col else -1)
        nxt = mesh.coord_to_idx(row, next_col)
        edges.append((mesh.coord_to_idx(row, col), nxt))
        col = next_col

    while row != dst_row:
        next_row = row + (1 if dst_row > row else -1)
        nxt = mesh.coord_to_idx(next_row, col)
        edges.append((mesh.coord_to_idx(row, col), nxt))
        row = next_row

    return edges


def xy_tree(mesh, src: int, dsts: Iterable[int]) -> list[tuple[int, int]]:
    """Return a deterministic XY-DOR spanning tree as card-to-card edges."""
    _require_card(mesh, src)
    ordered_edges: OrderedDict[tuple[int, int], None] = OrderedDict()

    for dst in dsts:
        _require_card(mesh, dst)
        if dst == src:
            continue
        for edge in xy_path(mesh, src, dst):
            ordered_edges.setdefault(edge, None)

    return list(ordered_edges.keys())


def _require_card(mesh, card: int) -> None:
    if hasattr(mesh, "is_valid_idx") and not mesh.is_valid_idx(card):
        raise ValueError(f"invalid card id {card}")


# ----------------------------------------------------------------
# Fault-tolerant Wild-First Routing (WFR / "sandwich" routing)
#
# Port of src/topology/sandwich.py adapted to MeshSim's Mesh2D (card-index +
# (row, col) coordinates). Dimension convention matches xy_path / the C++
# xyRoute: "X" is the column axis (horizontal), "Y" is the row axis
# (vertical). On a fault-free mesh, wfr_path returns the same edges as
# xy_path; with failed links/nodes it takes at most one wild hop per
# dimension to sandwich the fault (yXY avoids X-link faults, xYX avoids
# Y-link faults), per NSDI'24 libtpunet section 4.2.
#
# Node faults need no special handling here: a failed node induces failure of
# all its incident links (Mesh2D fault model), so avoiding failed links also
# avoids routing through a dead node. Callers route only between alive cards.
# ----------------------------------------------------------------


def _link_available(mesh, u: int, v: int) -> bool:
    """True if u->v is an adjacent, alive directed link (fault-aware)."""
    return mesh.are_neighbors(u, v)


def _step_toward(mesh, cur: int, dst: int, dim: str) -> int | None:
    r, c = mesh.idx_to_coord(cur)
    dr, dc = mesh.idx_to_coord(dst)
    if dim == "X":
        if c == dc:
            return None
        return mesh.coord_to_idx(r, c + (1 if dc > c else -1))
    if dim == "Y":
        if r == dr:
            return None
        return mesh.coord_to_idx(r + (1 if dr > r else -1), c)
    raise ValueError(f"unknown dimension {dim!r}; use 'X' or 'Y'")


def _step_in_dim(mesh, cur: int, dim: str, sign: int) -> int | None:
    r, c = mesh.idx_to_coord(cur)
    if dim == "X":
        nc = c + sign
        return mesh.coord_to_idx(r, nc) if 0 <= nc < mesh.cols else None
    if dim == "Y":
        nr = r + sign
        return mesh.coord_to_idx(nr, c) if 0 <= nr < mesh.rows else None
    raise ValueError(f"unknown dimension {dim!r}; use 'X' or 'Y'")


def _dor_edges(mesh, src: int, dst: int, order: str):
    """DOR card-edge list for ``order`` ("XY"/"YX"); None if it crosses a
    failed/absent link."""
    cur = src
    edges: list[tuple[int, int]] = []
    for dim in order:
        while True:
            nxt = _step_toward(mesh, cur, dst, dim)
            if nxt is None:
                break
            if not _link_available(mesh, cur, nxt):
                return None
            edges.append((cur, nxt))
            cur = nxt
    return edges if cur == dst else None


def _first_dor_failure_dim(mesh, src: int, dst: int, order: str) -> str | None:
    """Return the dimension of the first failed edge on a DOR route."""
    cur = src
    for dim in order:
        while True:
            nxt = _step_toward(mesh, cur, dst, dim)
            if nxt is None:
                break
            if not _link_available(mesh, cur, nxt):
                return dim
            cur = nxt
    return None


def _split_wfr_algorithm(algorithm: str) -> tuple[list[str], str]:
    """"yXY" -> (["Y"], "XY"); "xYX" -> (["X"], "YX"); "XY" -> ([], "XY")."""
    i = 0
    wild_dims: list[str] = []
    while i < len(algorithm) and algorithm[i].islower():
        wild_dims.append(algorithm[i].upper())
        i += 1
    suffix = algorithm[i:]
    if suffix not in ("XY", "YX"):
        raise ValueError(f"bad WFR algorithm {algorithm!r}")
    return wild_dims, suffix


def _wfr_candidates(mesh, src: int, dst: int, algorithm: str):
    """Yield valid card-edge paths for one WFR algorithm (both wild-hop signs)."""
    wild_dims, dor_order = _split_wfr_algorithm(algorithm)
    sign_choices = [()] if not wild_dims else product((1, -1), repeat=len(wild_dims))
    for signs in sign_choices:
        cur = src
        prefix: list[tuple[int, int]] = []
        ok = True
        for dim, sign in zip(wild_dims, signs):
            nxt = _step_in_dim(mesh, cur, dim, sign)
            if nxt is None or not _link_available(mesh, cur, nxt):
                ok = False
                break
            prefix.append((cur, nxt))
            cur = nxt
        if not ok:
            continue
        rest = _dor_edges(mesh, cur, dst, dor_order)
        if rest is None:
            continue
        yield prefix + rest


def _opposite_dim(dim: str) -> str:
    if dim == "X":
        return "Y"
    if dim == "Y":
        return "X"
    raise ValueError(f"unknown dimension {dim!r}; use 'X' or 'Y'")


def _toward_signs(mesh, cur: int, dst: int, dim: str) -> tuple[int, int]:
    r, c = mesh.idx_to_coord(cur)
    dr, dc = mesh.idx_to_coord(dst)
    if dim == "X":
        if dc < c:
            return (-1, 1)
        return (1, -1)
    if dim == "Y":
        if dr < r:
            return (-1, 1)
        return (1, -1)
    raise ValueError(f"unknown dimension {dim!r}; use 'X' or 'Y'")


def _nested_sandwich_candidate(
    mesh,
    src: int,
    dst: int,
    order: str,
    max_sandwiches: int,
    avoid_used_nodes: bool,
) -> list[tuple[int, int]] | None:
    """On-demand nested sandwich route for one initial DOR order.

    Each recursive segment first tries the whole DOR segment. If that segment
    contains a failed X edge, the segment is retried as Y-then-XY. If it
    contains a failed Y edge, the segment is retried as X-then-YX. Used
    nodes/edges are rejected so later sandwiches do not fold back onto the
    already-passed path.
    """

    def can_use_edge(
        edge: tuple[int, int],
        used_nodes: frozenset[int],
        used_edges: frozenset[tuple[int, int]],
    ) -> bool:
        u, v = edge
        if edge in used_edges:
            return False
        if avoid_used_nodes and v != dst and v in used_nodes:
            return False
        return _link_available(mesh, u, v)

    def dor_segment(
        start: int,
        target: int,
        route_order: str,
        used_nodes: frozenset[int],
        used_edges: frozenset[tuple[int, int]],
    ) -> tuple[list[tuple[int, int]] | None, str | None]:
        cur = start
        edges: list[tuple[int, int]] = []
        local_nodes = used_nodes
        local_edges = used_edges

        for dim in route_order:
            while True:
                nxt = _step_toward(mesh, cur, target, dim)
                if nxt is None:
                    break
                edge = (cur, nxt)
                if not can_use_edge(edge, local_nodes, local_edges):
                    return None, dim
                edges.append(edge)
                local_nodes = local_nodes | frozenset((nxt,))
                local_edges = local_edges | frozenset((edge,))
                cur = nxt

        return (edges, None) if cur == target else (None, None)

    def expand_prefixes(
        start: int,
        dim: str,
        signs: tuple[int, int],
        used_nodes: frozenset[int],
        used_edges: frozenset[tuple[int, int]],
    ):
        for sign in signs:
            cur = start
            prefix: list[tuple[int, int]] = []
            local_nodes = used_nodes
            local_edges = used_edges

            while True:
                nxt = _step_in_dim(mesh, cur, dim, sign)
                if nxt is None:
                    break
                edge = (cur, nxt)
                if not can_use_edge(edge, local_nodes, local_edges):
                    break
                prefix.append(edge)
                local_nodes = local_nodes | frozenset((nxt,))
                local_edges = local_edges | frozenset((edge,))
                yield list(prefix), nxt, local_nodes, local_edges
                if nxt == dst:
                    break
                cur = nxt

    def dfs(
        cur: int,
        cur_order: str,
        remaining: int,
        used_nodes: frozenset[int],
        used_edges: frozenset[tuple[int, int]],
    ) -> list[tuple[int, int]] | None:
        if cur == dst:
            return []

        edges, failed_dim = dor_segment(cur, dst, cur_order, used_nodes, used_edges)
        if edges is not None:
            return edges
        if failed_dim is None or remaining <= 0:
            return None

        other = _opposite_dim(failed_dim)
        next_order = failed_dim + other

        for prefix, prefix_dst, next_nodes, next_edges in expand_prefixes(
            cur,
            other,
            _toward_signs(mesh, cur, dst, other),
            used_nodes,
            used_edges,
        ):
            rest = dfs(prefix_dst, next_order, remaining - 1, next_nodes, next_edges)
            if rest is not None:
                return prefix + rest

        # If the normal opposite-dimension lane cannot be used, move away in
        # the blocked dimension and retry the same segment shape.
        same_dim_signs = tuple(reversed(_toward_signs(mesh, cur, dst, failed_dim)))
        for prefix, prefix_dst, next_nodes, next_edges in expand_prefixes(
            cur,
            failed_dim,
            same_dim_signs,
            used_nodes,
            used_edges,
        ):
            rest = dfs(prefix_dst, cur_order, remaining - 1, next_nodes, next_edges)
            if rest is not None:
                return prefix + rest

        return None

    return dfs(src, order, max_sandwiches, frozenset((src,)), frozenset())


def _bfs_edges(mesh, src: int, dst: int):
    """Shortest path over all alive links (fallback for arbitrary faults)."""
    parent: dict[int, int | None] = {src: None}
    queue = deque([src])
    while queue:
        u = queue.popleft()
        if u == dst:
            break
        r, c = mesh.idx_to_coord(u)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= nr < mesh.rows and 0 <= nc < mesh.cols):
                continue
            v = mesh.coord_to_idx(nr, nc)
            if v in parent or not _link_available(mesh, u, v):
                continue
            parent[v] = u
            queue.append(v)
    if dst not in parent:
        return None
    nodes: list[int] = []
    cur: int | None = dst
    while cur is not None:
        nodes.append(cur)
        cur = parent[cur]
    nodes.reverse()
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]


def wfr_nested_path(
    mesh,
    src: int,
    dst: int,
    preferred_order: str = "XY",
    max_sandwiches: int = 2,
    avoid_used_nodes: bool = True,
) -> list[tuple[int, int]] | None:
    """Pure nested sandwich route as card-to-card edges.

    This is an experimental extension for multi-failure cases. Each recursive
    segment first tries its full DOR path. If that segment has a failed edge in
    dimension D, the segment is retried using a wild prefix in the opposite
    dimension, then a D-first suffix. No BFS or general graph search is used.
    """
    _require_card(mesh, src)
    _require_card(mesh, dst)
    if max_sandwiches < 0:
        raise ValueError("max_sandwiches must be non-negative")
    if src == dst:
        return []

    preferred_order = preferred_order.upper()
    if preferred_order == "XY":
        orders = ("XY", "YX")
    elif preferred_order == "YX":
        orders = ("YX", "XY")
    else:
        raise ValueError("preferred_order must be 'XY' or 'YX'")

    for order in orders:
        edges = _nested_sandwich_candidate(
            mesh,
            src,
            dst,
            order,
            max_sandwiches,
            avoid_used_nodes,
        )
        if edges is None:
            continue
        return edges

    return None


def wfr_path(
    mesh,
    src: int,
    dst: int,
    preferred_order: str = "XY",
    use_bfs_fallback: bool = False,
) -> list[tuple[int, int]] | None:
    """Fault-tolerant Wild-First (sandwich) route as card-to-card edges.

    Tries the preferred DOR order first. If its first failed edge is in X,
    tries yXY before the remaining pure candidates; if it is in Y, tries xYX
    first. Optional BFS fallback is disabled by default because it is not pure
    sandwich routing. Returns ``None`` if no pure WFR route exists.
    """
    _require_card(mesh, src)
    _require_card(mesh, dst)
    if src == dst:
        return []
    preferred_order = preferred_order.upper()
    if preferred_order == "XY":
        alternate_order = "YX"
    elif preferred_order == "YX":
        alternate_order = "XY"
    else:
        raise ValueError("preferred_order must be 'XY' or 'YX'")

    failed_dim = _first_dor_failure_dim(mesh, src, dst, preferred_order)
    if failed_dim == "X":
        algorithms = (preferred_order, "yXY", "xYX", alternate_order)
    elif failed_dim == "Y":
        algorithms = (preferred_order, "xYX", "yXY", alternate_order)
    else:
        algorithms = (preferred_order,)

    for alg in algorithms:
        candidates = list(_wfr_candidates(mesh, src, dst, alg))
        if candidates:
            return min(candidates, key=len)

    if use_bfs_fallback:
        return _bfs_edges(mesh, src, dst)
    return None


def wfr_tree(mesh, src: int, dsts: Iterable[int]) -> list[tuple[int, int]]:
    """Fault-tolerant multicast tree = union of WFR paths to each dst,
    deterministically ordered (the fault-aware analogue of xy_tree)."""
    _require_card(mesh, src)
    ordered_edges: OrderedDict[tuple[int, int], None] = OrderedDict()
    for dst in dsts:
        _require_card(mesh, dst)
        if dst == src:
            continue
        edges = wfr_path(mesh, src, dst)
        if edges is None:
            raise ValueError(f"no fault-tolerant route from {src} to {dst}")
        for edge in edges:
            ordered_edges.setdefault(edge, None)
    return list(ordered_edges.keys())
