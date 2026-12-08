"""Explicit Wheel rules for a complete rectangular 2D mesh.

The healthy-mesh construction uses four steps:

1. Peel the mesh into concentric perimeter cycles.
2. Merge adjacent cycles with a two-edge square splice.
3. Keep a final center point or line as one complete two-terminal path.
4. Attach that path to the merged root ring through its two endpoints.

The accompanying AllGather implements the same rule in exactly ``N - 1``
half-chunk transfer rounds.  Every source shard is split into clockwise and
counterclockwise parts.  For a line-to-ring structure, each orientation has
one entry attachment: line data enters the ring there while ring-origin data
passes into the line there.  A line-origin part may branch from the other
attachment only across the portion not covered during injection.  All flows
are pipelined together.

For a mesh with exactly one failed bidirectional physical link, the same
construction first relocates cycle splices and inner-path attachments.  A
failed edge inside the innermost line splits it into two independent
point/line-to-ring ears.  An outer-cycle cut that explicitly invokes the line
rule is folded into one deterministic Hamiltonian line and scheduled with a
farthest-tail-first pipeline.

For exactly one failed node, its incident links disappear with it.  For an
outer-cycle failure, the damaged boundary row/column is excluded, the
remaining rectangle builds a normal Wheel, and the surviving boundary
segments become sibling line-to-ring paths.  Inner-cycle failures use a
two-square slice through the next layer when possible; otherwise the damaged
cycle opens into an ordered ear.  A failed innermost line is split into
independent ears.  Boundary degree-one pieces use the one-connector
line-to-line rule. Single-link repair enumerates local splice alternatives.
For arbitrary fault counts, wheel_multifault composes biconnected cycle/ear
blocks and bridges without backtracking or removing healthy participants.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import os
import sys
from typing import Iterable, Literal, Sequence


file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(file_path, "../../app/"))
sys.path.insert(0, os.path.join(file_path, "../topology/"))

from mesh2d import Mesh2D  # noqa: E402
from description import TaskGraph  # noqa: E402


Edge = tuple[int, int]
LayerKind = Literal["cycle", "line", "point"]
FaultRuleKind = Literal["wheel", "line"]


@dataclass(frozen=True)
class WheelLayer:
    """One concentric mesh layer, ordered clockwise or along its line."""

    depth: int
    kind: LayerKind
    nodes: tuple[int, ...]


@dataclass(frozen=True)
class WheelSplice:
    """The square operation that merges two adjacent cycle layers."""

    outer_depth: int
    outer_edge: Edge
    inner_edge: Edge
    cross_edges: tuple[Edge, Edge]


@dataclass(frozen=True)
class WheelLineToRing:
    """A complete point/line path connected to two existing support nodes."""

    attach_a: int
    nodes: tuple[int, ...]
    attach_b: int

    @property
    def path(self) -> tuple[int, ...]:
        return (self.attach_a, *self.nodes, self.attach_b)


@dataclass(frozen=True)
class WheelStructure:
    """The complete healthy-mesh Wheel structure."""

    layers: tuple[WheelLayer, ...]
    ring: tuple[int, ...]
    splices: tuple[WheelSplice, ...]
    inner_paths: tuple[WheelLineToRing, ...] = ()

    @property
    def inner_path(self) -> WheelLineToRing | None:
        """Compatibility view for the ordinary zero/one-inner-path Wheel."""
        return self.inner_paths[0] if len(self.inner_paths) == 1 else None


@dataclass(frozen=True)
class WheelSingleFaultStructure:
    """The deterministic Wheel repair selected for one physical-link fault."""

    failed_edge: Edge
    fault_kind: str
    kind: FaultRuleKind
    repair: str
    wheel: WheelStructure | None = None
    line: tuple[int, ...] = ()


@dataclass(frozen=True)
class WheelTail:
    """A line joined to existing support by one bidirectional connector."""

    attach: int
    nodes: tuple[int, ...]

    @property
    def path(self) -> tuple[int, ...]:
        return (self.attach, *self.nodes)


@dataclass(frozen=True)
class WheelNodeFaultStructure:
    """Root ring and its ordered two- and one-terminal attachments.

    An ear's internal nodes are new, while both endpoints must already belong
    to the root ring or to an earlier ear.  A tail similarly has one existing
    attachment.  This is the explicit open-ear form of the Wheel rules.
    """

    failed_node: int
    fault_kind: str
    repair: str
    root_ring: tuple[int, ...] = ()
    ears: tuple[WheelLineToRing, ...] = ()
    tails: tuple[WheelTail, ...] = ()
    root_line: tuple[int, ...] = ()
    line: tuple[int, ...] = ()

    @property
    def kind(self) -> str:
        if self.root_line:
            return "line_to_line"
        return "line" if self.line else "wheel"


@dataclass(frozen=True)
class WheelFaultConnectivity:
    """Deterministic bridge analysis after batch-removing mesh faults."""

    alive_nodes: tuple[int, ...]
    complete_edge_count: int
    removed_edges: tuple[Edge, ...]
    healthy_edge_count: int
    degrees: tuple[tuple[int, int], ...]
    low_degree_nodes: tuple[int, ...]
    connected_components: tuple[tuple[int, ...], ...]
    bridges: tuple[Edge, ...]
    bridge_free_components: tuple[tuple[int, ...], ...]
    bridge_tree_edges: tuple[tuple[int, int, Edge], ...]

    @property
    def minimum_degree(self) -> int:
        return min((degree for _, degree in self.degrees), default=0)

    @property
    def connected(self) -> bool:
        return bool(self.alive_nodes) and len(self.connected_components) == 1

    @property
    def is_two_edge_connected(self) -> bool:
        return (
            self.connected
            and not self.low_degree_nodes
            and not self.bridges
        )


def _node(row: int, col: int, cols: int) -> int:
    return row * cols + col


def _edge(node_a: int, node_b: int) -> Edge:
    return (
        (node_a, node_b)
        if node_a < node_b
        else (node_b, node_a)
    )


def analyze_faulted_mesh_connectivity(mesh: Mesh2D) -> WheelFaultConnectivity:
    """Analyze bridges after subtracting all faults from a complete mesh.

    A physical neighbor connection is one undirected edge because Mesh2D
    faults both directed links together.  The implementation generates the
    complete rectangular edge list, removes the canonical failed edges in one
    batch, and runs one iterative low-link DFS on the remaining sparse graph.
    It is deterministic and runs in O(V + E + F) time.
    """
    alive_nodes = tuple(mesh.alive_card_ids())
    alive_set = set(alive_nodes)

    # Generate each complete physical connection once.  Row-major generation
    # also gives a stable result without sorting the full edge list.
    complete_edges: list[Edge] = []
    for row in range(mesh.rows):
        for col in range(mesh.cols):
            node_id = _node(row, col, mesh.cols)
            if col + 1 < mesh.cols:
                complete_edges.append((node_id, node_id + 1))
            if row + 1 < mesh.rows:
                complete_edges.append((node_id, node_id + mesh.cols))

    # Mesh2D records the two failed directed links separately.  Collapse them
    # back into one canonical physical edge before applying the batch removal.
    failed_edges: set[Edge] = set()
    for link_id in mesh.failed_links:
        link = mesh.get_link_info(link_id)
        if link is not None:
            failed_edges.add(_edge(link.src_card, link.dst_card))

    adjacency: list[list[int]] = [[] for _ in range(mesh.num_cards)]
    healthy_edges: list[Edge] = []
    removed_edges: list[Edge] = []
    for node_a, node_b in complete_edges:
        edge = (node_a, node_b)
        if (
            node_a not in alive_set
            or node_b not in alive_set
            or edge in failed_edges
        ):
            removed_edges.append(edge)
            continue
        healthy_edges.append(edge)
        adjacency[node_a].append(node_b)
        adjacency[node_b].append(node_a)

    # Grid degree is at most four, so these tiny sorts cheaply guarantee a
    # canonical DFS even if edge-generation details change later.
    for node_id in alive_nodes:
        adjacency[node_id].sort()

    degrees = tuple(
        (node_id, len(adjacency[node_id]))
        for node_id in alive_nodes
    )
    low_degree_nodes = tuple(
        node_id for node_id, degree in degrees if degree < 2
    )

    # Iterative Tarjan low-link traversal.  Using an explicit stack avoids the
    # recursion limit on large meshes while preserving ordinary DFS semantics.
    discovery = [-1] * mesh.num_cards
    low = [-1] * mesh.num_cards
    parent = [-1] * mesh.num_cards
    timestamp = 0
    bridges: list[Edge] = []
    connected_components: list[tuple[int, ...]] = []

    for start in alive_nodes:
        if discovery[start] != -1:
            continue
        discovery[start] = low[start] = timestamp
        timestamp += 1
        component = [start]
        stack: list[tuple[int, int]] = [(start, 0)]

        while stack:
            node_id, neighbor_index = stack[-1]
            if neighbor_index < len(adjacency[node_id]):
                neighbor = adjacency[node_id][neighbor_index]
                stack[-1] = (node_id, neighbor_index + 1)
                if discovery[neighbor] == -1:
                    parent[neighbor] = node_id
                    discovery[neighbor] = low[neighbor] = timestamp
                    timestamp += 1
                    component.append(neighbor)
                    stack.append((neighbor, 0))
                elif neighbor != parent[node_id]:
                    low[node_id] = min(
                        low[node_id],
                        discovery[neighbor],
                    )
                continue

            stack.pop()
            parent_id = parent[node_id]
            if parent_id != -1:
                if low[node_id] > discovery[parent_id]:
                    bridges.append(_edge(parent_id, node_id))
                low[parent_id] = min(low[parent_id], low[node_id])

        connected_components.append(tuple(sorted(component)))

    connected_components.sort(key=lambda nodes: nodes[0])
    bridge_set = set(bridges)

    # Contract every non-bridge edge with a disjoint-set forest.  This obtains
    # all maximal bridge-free components without a second graph traversal.
    dsu_parent = list(range(mesh.num_cards))
    dsu_size = [1] * mesh.num_cards

    def find(node_id: int) -> int:
        while dsu_parent[node_id] != node_id:
            dsu_parent[node_id] = dsu_parent[dsu_parent[node_id]]
            node_id = dsu_parent[node_id]
        return node_id

    def union(node_a: int, node_b: int) -> None:
        root_a = find(node_a)
        root_b = find(node_b)
        if root_a == root_b:
            return
        if (
            dsu_size[root_a] < dsu_size[root_b]
            or (
                dsu_size[root_a] == dsu_size[root_b]
                and root_a > root_b
            )
        ):
            root_a, root_b = root_b, root_a
        dsu_parent[root_b] = root_a
        dsu_size[root_a] += dsu_size[root_b]

    for node_a, node_b in healthy_edges:
        if (node_a, node_b) not in bridge_set:
            union(node_a, node_b)

    nodes_by_root: dict[int, list[int]] = defaultdict(list)
    for node_id in alive_nodes:
        nodes_by_root[find(node_id)].append(node_id)
    bridge_free_components = tuple(
        sorted(
            (tuple(nodes) for nodes in nodes_by_root.values()),
            key=lambda nodes: nodes[0],
        )
    )
    component_by_node = {
        node_id: component_id
        for component_id, nodes in enumerate(bridge_free_components)
        for node_id in nodes
    }
    bridge_tree_edges = tuple(
        sorted(
            (
                min(component_by_node[node_a], component_by_node[node_b]),
                max(component_by_node[node_a], component_by_node[node_b]),
                (node_a, node_b),
            )
            for node_a, node_b in bridge_set
        )
    )

    return WheelFaultConnectivity(
        alive_nodes=alive_nodes,
        complete_edge_count=len(complete_edges),
        removed_edges=tuple(removed_edges),
        healthy_edge_count=len(healthy_edges),
        degrees=degrees,
        low_degree_nodes=low_degree_nodes,
        connected_components=tuple(connected_components),
        bridges=tuple(sorted(bridge_set)),
        bridge_free_components=bridge_free_components,
        bridge_tree_edges=bridge_tree_edges,
    )


def _is_healthy_edge(mesh: Mesh2D, node_a: int, node_b: int) -> bool:
    return (
        mesh.get_link(node_a, node_b) is not None
        and mesh.get_link(node_b, node_a) is not None
    )


def build_wheel_layers(mesh: Mesh2D) -> tuple[WheelLayer, ...]:
    """Peel a complete mesh into cycles plus an optional final point/line."""
    _validate_mesh_shape(mesh)
    layers: list[WheelLayer] = []
    depth = 0

    while True:
        top = left = depth
        bottom = mesh.rows - 1 - depth
        right = mesh.cols - 1 - depth
        height = bottom - top + 1
        width = right - left + 1
        if height <= 0 or width <= 0:
            break

        if height == 1 and width == 1:
            layers.append(
                WheelLayer(
                    depth=depth,
                    kind="point",
                    nodes=(_node(top, left, mesh.cols),),
                )
            )
            break

        if height == 1:
            layers.append(
                WheelLayer(
                    depth=depth,
                    kind="line",
                    nodes=tuple(
                        _node(top, col, mesh.cols)
                        for col in range(left, right + 1)
                    ),
                )
            )
            break

        if width == 1:
            layers.append(
                WheelLayer(
                    depth=depth,
                    kind="line",
                    nodes=tuple(
                        _node(row, left, mesh.cols)
                        for row in range(top, bottom + 1)
                    ),
                )
            )
            break

        perimeter: list[int] = []
        perimeter.extend(
            _node(top, col, mesh.cols)
            for col in range(left, right + 1)
        )
        perimeter.extend(
            _node(row, right, mesh.cols)
            for row in range(top + 1, bottom)
        )
        perimeter.extend(
            _node(bottom, col, mesh.cols)
            for col in range(right, left - 1, -1)
        )
        perimeter.extend(
            _node(row, left, mesh.cols)
            for row in range(bottom - 1, top, -1)
        )
        layers.append(
            WheelLayer(
                depth=depth,
                kind="cycle",
                nodes=tuple(perimeter),
            )
        )
        depth += 1

    if not layers or layers[0].kind != "cycle":
        raise ValueError(
            "Wheel rules require a genuine 2D mesh with an outer cycle"
        )
    return tuple(layers)


def _add_cycle_edges(edges: set[Edge], nodes: Sequence[int]) -> None:
    for index, node_id in enumerate(nodes):
        edges.add(_edge(node_id, nodes[(index + 1) % len(nodes)]))


def _splice_candidates(
    mesh: Mesh2D,
    outer_depth: int,
) -> tuple[WheelSplice, ...]:
    """Enumerate every physical 2x2 square between two cycle layers."""
    top = left = outer_depth
    bottom = mesh.rows - 1 - outer_depth
    right = mesh.cols - 1 - outer_depth
    candidates: list[WheelSplice] = []

    # Horizontal cycle edges on the top and bottom sides.
    for col in range(left + 1, right - 1):
        candidates.append(
            WheelSplice(
                outer_depth=outer_depth,
                outer_edge=_edge(
                    _node(top, col, mesh.cols),
                    _node(top, col + 1, mesh.cols),
                ),
                inner_edge=_edge(
                    _node(top + 1, col, mesh.cols),
                    _node(top + 1, col + 1, mesh.cols),
                ),
                cross_edges=(
                    _edge(
                        _node(top, col, mesh.cols),
                        _node(top + 1, col, mesh.cols),
                    ),
                    _edge(
                        _node(top, col + 1, mesh.cols),
                        _node(top + 1, col + 1, mesh.cols),
                    ),
                ),
            )
        )
        candidates.append(
            WheelSplice(
                outer_depth=outer_depth,
                outer_edge=_edge(
                    _node(bottom, col, mesh.cols),
                    _node(bottom, col + 1, mesh.cols),
                ),
                inner_edge=_edge(
                    _node(bottom - 1, col, mesh.cols),
                    _node(bottom - 1, col + 1, mesh.cols),
                ),
                cross_edges=(
                    _edge(
                        _node(bottom, col, mesh.cols),
                        _node(bottom - 1, col, mesh.cols),
                    ),
                    _edge(
                        _node(bottom, col + 1, mesh.cols),
                        _node(bottom - 1, col + 1, mesh.cols),
                    ),
                ),
            )
        )

    # Vertical cycle edges on the left and right sides.
    for row in range(top + 1, bottom - 1):
        candidates.append(
            WheelSplice(
                outer_depth=outer_depth,
                outer_edge=_edge(
                    _node(row, left, mesh.cols),
                    _node(row + 1, left, mesh.cols),
                ),
                inner_edge=_edge(
                    _node(row, left + 1, mesh.cols),
                    _node(row + 1, left + 1, mesh.cols),
                ),
                cross_edges=(
                    _edge(
                        _node(row, left, mesh.cols),
                        _node(row, left + 1, mesh.cols),
                    ),
                    _edge(
                        _node(row + 1, left, mesh.cols),
                        _node(row + 1, left + 1, mesh.cols),
                    ),
                ),
            )
        )
        candidates.append(
            WheelSplice(
                outer_depth=outer_depth,
                outer_edge=_edge(
                    _node(row, right, mesh.cols),
                    _node(row + 1, right, mesh.cols),
                ),
                inner_edge=_edge(
                    _node(row, right - 1, mesh.cols),
                    _node(row + 1, right - 1, mesh.cols),
                ),
                cross_edges=(
                    _edge(
                        _node(row, right, mesh.cols),
                        _node(row, right - 1, mesh.cols),
                    ),
                    _edge(
                        _node(row + 1, right, mesh.cols),
                        _node(row + 1, right - 1, mesh.cols),
                    ),
                ),
            )
        )

    return tuple(candidates)


def _choose_splice(
    mesh: Mesh2D,
    outer_depth: int,
    ring_edges: set[Edge],
) -> WheelSplice:
    """Choose the first square that really joins the two current cycles."""
    for splice in _splice_candidates(mesh, outer_depth):
        if (
            splice.outer_edge in ring_edges
            and splice.inner_edge in ring_edges
            and all(_is_healthy_edge(mesh, *edge) for edge in splice.cross_edges)
        ):
            return splice
    raise ValueError(
        f"no square splice connects cycle depths {outer_depth} and "
        f"{outer_depth + 1}"
    )


def _trace_ring(edges: set[Edge]) -> tuple[int, ...]:
    adjacency: dict[int, list[int]] = defaultdict(list)
    for node_a, node_b in edges:
        adjacency[node_a].append(node_b)
        adjacency[node_b].append(node_a)

    invalid = {
        node_id: tuple(sorted(neighbors))
        for node_id, neighbors in adjacency.items()
        if len(neighbors) != 2
    }
    if invalid:
        raise ValueError(f"spliced Wheel ring is not 2-regular: {invalid}")

    start = min(adjacency)
    ring = [start]
    previous: int | None = None
    current = start
    while True:
        neighbors = sorted(adjacency[current])
        next_node = (
            neighbors[0]
            if neighbors[0] != previous
            else neighbors[1]
        )
        if next_node == start:
            if len(ring) != len(adjacency):
                raise ValueError("spliced Wheel ring closes before covering its cycles")
            return tuple(ring)
        if next_node in ring:
            raise ValueError(f"spliced Wheel ring repeats node {next_node}")
        ring.append(next_node)
        previous, current = current, next_node


def _build_inner_path(
    mesh: Mesh2D,
    final_layer: WheelLayer,
    ring: Sequence[int],
) -> WheelLineToRing:
    nodes = final_layer.nodes
    first_row, first_col = mesh.idx_to_coord(nodes[0])
    last_row, last_col = mesh.idx_to_coord(nodes[-1])

    if final_layer.kind == "point":
        attach_a = mesh.coord_to_idx(first_row, first_col - 1)
        attach_b = mesh.coord_to_idx(first_row, first_col + 1)
    elif first_row == last_row:
        attach_a = mesh.coord_to_idx(first_row, first_col - 1)
        attach_b = mesh.coord_to_idx(last_row, last_col + 1)
    else:
        attach_a = mesh.coord_to_idx(first_row - 1, first_col)
        attach_b = mesh.coord_to_idx(last_row + 1, last_col)

    inner_path = WheelLineToRing(
        attach_a=attach_a,
        nodes=nodes,
        attach_b=attach_b,
    )
    if attach_a not in ring or attach_b not in ring:
        raise ValueError("inner line terminals do not attach to the root ring")
    for src, dst in zip(inner_path.path, inner_path.path[1:]):
        if not _is_healthy_edge(mesh, src, dst):
            raise ValueError(f"inner line-to-ring path uses absent edge {src}<->{dst}")
    return inner_path


def build_wheel_structure(mesh: Mesh2D) -> WheelStructure:
    """Build cycles, splice them into a loop, and attach one inner path."""
    _validate_complete_mesh(mesh)
    layers = build_wheel_layers(mesh)
    ring_edges: set[Edge] = set()
    cycle_layers = [layer for layer in layers if layer.kind == "cycle"]
    for layer in cycle_layers:
        _add_cycle_edges(ring_edges, layer.nodes)

    splices: list[WheelSplice] = []
    for outer, inner in zip(cycle_layers, cycle_layers[1:]):
        if inner.depth != outer.depth + 1:
            raise ValueError("Wheel cycle layers must be adjacent")
        splice = _choose_splice(mesh, outer.depth, ring_edges)
        ring_edges.remove(splice.outer_edge)
        ring_edges.remove(splice.inner_edge)
        ring_edges.update(splice.cross_edges)
        splices.append(splice)

    ring = _trace_ring(ring_edges)
    inner_path = None
    final_layer = layers[-1]
    if final_layer.kind in ("line", "point"):
        inner_path = _build_inner_path(mesh, final_layer, ring)

    covered = set(ring)
    if inner_path is not None:
        covered.update(inner_path.nodes)
    expected = set(range(mesh.num_cards))
    if covered != expected:
        raise ValueError(
            "Wheel structure does not cover the complete mesh; "
            f"missing={sorted(expected - covered)}"
        )

    for src, dst in zip(ring, (*ring[1:], ring[0])):
        if not _is_healthy_edge(mesh, src, dst):
            raise ValueError(f"root ring uses absent edge {src}<->{dst}")

    return WheelStructure(
        layers=layers,
        ring=ring,
        splices=tuple(splices),
        inner_paths=() if inner_path is None else (inner_path,),
    )


def _single_failed_edge(mesh: Mesh2D) -> Edge:
    if mesh.failed_nodes:
        raise ValueError(
            "single-fault Wheel rules support failed physical links only"
        )
    failed_edges: set[Edge] = set()
    for link_id in mesh.failed_links:
        link = mesh.get_link_info(link_id)
        if link is not None:
            failed_edges.add(_edge(link.src_card, link.dst_card))
    if len(failed_edges) != 1:
        raise ValueError(
            "single-fault Wheel rules require exactly one failed "
            f"bidirectional physical link, got {len(failed_edges)}"
        )
    return next(iter(failed_edges))


def _structure_edges(structure: WheelStructure) -> set[Edge]:
    edges = {
        _edge(src, dst)
        for src, dst in zip(
            structure.ring,
            (*structure.ring[1:], structure.ring[0]),
        )
    }
    for inner_path in structure.inner_paths:
        edges.update(
            _edge(src, dst)
            for src, dst in zip(
                inner_path.path,
                inner_path.path[1:],
            )
        )
    return edges


def _classify_single_fault(
    mesh: Mesh2D,
    failed_edge: Edge,
    layers: Sequence[WheelLayer],
) -> str:
    """Classify the fault relative to the deterministic healthy Wheel."""
    complete_mesh = Mesh2D(mesh.rows, mesh.cols)
    baseline = build_wheel_structure(complete_mesh)
    if failed_edge not in _structure_edges(baseline):
        return "unused"

    if failed_edge in {
        edge for splice in baseline.splices for edge in splice.cross_edges
    }:
        return "slice"

    final_layer = layers[-1]
    if baseline.inner_path is not None:
        inner_edges = tuple(
            _edge(src, dst)
            for src, dst in zip(
                baseline.inner_path.path,
                baseline.inner_path.path[1:],
            )
        )
        if failed_edge in inner_edges:
            if final_layer.kind == "point":
                return "point_spoke"
            path = baseline.inner_path.path
            if failed_edge in {
                _edge(src, dst)
                for src, dst in zip(path[1:-2], path[2:-1])
            }:
                return "inner_line"
            return "inner_attachment"

    cycle_edges: set[Edge] = set()
    for layer in layers:
        if layer.kind == "cycle":
            _add_cycle_edges(cycle_edges, layer.nodes)
    if failed_edge in cycle_edges:
        return "cycle"
    return "used_cross_layer"


def _choose_fault_inner_path(
    mesh: Mesh2D,
    final_layer: WheelLayer,
    ring: Sequence[int],
) -> WheelLineToRing | None:
    """Choose two healthy ring attachments for a center point or line."""
    nodes = final_layer.nodes
    for src, dst in zip(nodes, nodes[1:]):
        if not _is_healthy_edge(mesh, src, dst):
            return None

    ring_set = set(ring)

    def healthy_ring_neighbors(node_id: int) -> tuple[int, ...]:
        return tuple(
            ring_node
            for ring_node in sorted(ring_set)
            if _is_healthy_edge(mesh, node_id, ring_node)
        )

    left_candidates = healthy_ring_neighbors(nodes[0])
    right_candidates = healthy_ring_neighbors(nodes[-1])
    candidates = [
        WheelLineToRing(attach_a, nodes, attach_b)
        for attach_a in left_candidates
        for attach_b in right_candidates
        if attach_a != attach_b
    ]
    if not candidates:
        return None

    # Preserve the healthy rule whenever its two preferred spokes survive.
    try:
        preferred = _build_inner_path(
            Mesh2D(mesh.rows, mesh.cols),
            final_layer,
            ring,
        )
        preferred_pair = (preferred.attach_a, preferred.attach_b)
    except ValueError:
        preferred_pair = (-1, -1)

    return min(
        candidates,
        key=lambda candidate: (
            (candidate.attach_a, candidate.attach_b) != preferred_pair,
            candidate.attach_a,
            candidate.attach_b,
        ),
    )


def _search_repaired_wheel(
    mesh: Mesh2D,
    layers: tuple[WheelLayer, ...],
    failed_edge: Edge,
) -> WheelStructure | None:
    """Backtrack over local square slices until a healthy Wheel is found."""
    cycle_layers = tuple(
        layer for layer in layers if layer.kind == "cycle"
    )
    initial_edges: set[Edge] = set()
    for layer in cycle_layers:
        _add_cycle_edges(initial_edges, layer.nodes)

    def search(
        pair_index: int,
        ring_edges: set[Edge],
        splices: tuple[WheelSplice, ...],
    ) -> WheelStructure | None:
        if pair_index == len(cycle_layers) - 1:
            try:
                ring = _trace_ring(ring_edges)
            except ValueError:
                return None
            if any(
                not _is_healthy_edge(mesh, src, dst)
                for src, dst in zip(ring, (*ring[1:], ring[0]))
            ):
                return None

            inner_path = None
            final_layer = layers[-1]
            if final_layer.kind in ("line", "point"):
                inner_path = _choose_fault_inner_path(
                    mesh,
                    final_layer,
                    ring,
                )
                if inner_path is None:
                    return None
            return WheelStructure(
                layers=layers,
                ring=ring,
                splices=splices,
                inner_paths=() if inner_path is None else (inner_path,),
            )

        outer = cycle_layers[pair_index]
        inner = cycle_layers[pair_index + 1]
        candidates = list(_splice_candidates(mesh, outer.depth))
        # Try a slice that directly removes the failed cycle edge first, while
        # retaining the original deterministic order within each group.
        candidates.sort(
            key=lambda splice: failed_edge not in (
                splice.outer_edge,
                splice.inner_edge,
            )
        )
        for splice in candidates:
            if (
                splice.outer_edge not in ring_edges
                or splice.inner_edge not in ring_edges
                or not all(
                    _is_healthy_edge(mesh, *edge)
                    for edge in splice.cross_edges
                )
            ):
                continue
            next_edges = set(ring_edges)
            next_edges.remove(splice.outer_edge)
            next_edges.remove(splice.inner_edge)
            next_edges.update(splice.cross_edges)
            result = search(
                pair_index + 1,
                next_edges,
                (*splices, splice),
            )
            if result is not None:
                return result
        return None

    return search(0, initial_edges, ())


def _serpentine_line_candidates(mesh: Mesh2D) -> tuple[tuple[int, ...], ...]:
    """Return canonical row- and column-slice Hamiltonian mesh lines."""
    candidates: list[tuple[int, ...]] = []

    for reverse_rows in (False, True):
        row_order = list(range(mesh.rows))
        if reverse_rows:
            row_order.reverse()
        for first_left_to_right in (True, False):
            line: list[int] = []
            for position, row in enumerate(row_order):
                cols = list(range(mesh.cols))
                left_to_right = first_left_to_right == (position % 2 == 0)
                if not left_to_right:
                    cols.reverse()
                line.extend(_node(row, col, mesh.cols) for col in cols)
            candidates.append(tuple(line))

    for reverse_cols in (False, True):
        col_order = list(range(mesh.cols))
        if reverse_cols:
            col_order.reverse()
        for first_top_to_bottom in (True, False):
            line = []
            for position, col in enumerate(col_order):
                rows = list(range(mesh.rows))
                top_to_bottom = first_top_to_bottom == (position % 2 == 0)
                if not top_to_bottom:
                    rows.reverse()
                line.extend(_node(row, col, mesh.cols) for row in rows)
            candidates.append(tuple(line))

    unique: list[tuple[int, ...]] = []
    seen_edge_sets: set[frozenset[Edge]] = set()
    for line in candidates:
        edge_set = frozenset(
            _edge(src, dst) for src, dst in zip(line, line[1:])
        )
        if edge_set not in seen_edge_sets:
            seen_edge_sets.add(edge_set)
            unique.append(line)
    return tuple(unique)


def _choose_fault_line(mesh: Mesh2D) -> tuple[int, ...]:
    for line in _serpentine_line_candidates(mesh):
        if all(
            _is_healthy_edge(mesh, src, dst)
            for src, dst in zip(line, line[1:])
        ):
            return line
    raise ValueError(
        "single-link fault could not be folded into a Hamiltonian mesh line"
    )


def _split_failed_inner_line(
    mesh: Mesh2D,
    baseline: WheelStructure,
    failed_edge: Edge,
) -> WheelStructure:
    """Split one broken innermost line into independent two-terminal ears."""
    if len(baseline.inner_paths) != 1:
        raise ValueError(
            "inner-line repair requires exactly one healthy innermost path"
        )
    original = baseline.inner_paths[0]
    nodes = original.nodes
    break_positions = [
        position
        for position, (src, dst) in enumerate(zip(nodes, nodes[1:]))
        if _edge(src, dst) == failed_edge
    ]
    if len(break_positions) != 1:
        raise ValueError(
            f"failed edge {failed_edge} does not split the innermost line"
        )

    break_position = break_positions[0]
    components = (
        nodes[:break_position + 1],
        nodes[break_position + 1:],
    )
    ring_set = set(baseline.ring)
    inner_paths: list[WheelLineToRing] = []
    for component in components:
        first_candidates = tuple(
            ring_node
            for ring_node in sorted(ring_set)
            if _is_healthy_edge(mesh, component[0], ring_node)
        )
        last_candidates = tuple(
            ring_node
            for ring_node in sorted(ring_set)
            if _is_healthy_edge(mesh, component[-1], ring_node)
        )
        candidate_pairs = tuple(
            (attach_a, attach_b)
            for attach_a in first_candidates
            for attach_b in last_candidates
            if attach_a != attach_b
        )
        if not candidate_pairs:
            kind = "point" if len(component) == 1 else "line"
            raise ValueError(
                f"broken inner {kind} {list(component)} has no two healthy "
                "root-ring attachments"
            )
        attach_a, attach_b = min(candidate_pairs)
        inner_path = WheelLineToRing(attach_a, component, attach_b)
        if any(
            not _is_healthy_edge(mesh, src, dst)
            for src, dst in zip(inner_path.path, inner_path.path[1:])
        ):
            raise ValueError(
                f"broken inner component uses an unhealthy edge: "
                f"{list(inner_path.path)}"
            )
        inner_paths.append(inner_path)

    covered = set(baseline.ring)
    for inner_path in inner_paths:
        overlap = covered.intersection(inner_path.nodes)
        if overlap:
            raise ValueError(
                f"split inner paths overlap existing support: "
                f"{sorted(overlap)}"
            )
        covered.update(inner_path.nodes)
    if covered != set(mesh.alive_card_ids()):
        raise ValueError(
            "split inner paths do not cover every healthy node"
        )

    return WheelStructure(
        layers=baseline.layers,
        ring=baseline.ring,
        splices=baseline.splices,
        inner_paths=tuple(inner_paths),
    )


def build_single_fault_wheel_structure(
    mesh: Mesh2D,
) -> WheelSingleFaultStructure:
    """Repair exactly one failed physical link as a Wheel or one open line."""
    _validate_mesh_shape(mesh)
    failed_edge = _single_failed_edge(mesh)
    layers = build_wheel_layers(mesh)
    fault_kind = _classify_single_fault(mesh, failed_edge, layers)
    if fault_kind == "inner_line":
        baseline = build_wheel_structure(Mesh2D(mesh.rows, mesh.cols))
        repaired_wheel = _split_failed_inner_line(
            mesh,
            baseline,
            failed_edge,
        )
        component_rules = tuple(
            "point_to_ring" if len(path.nodes) == 1 else "line_to_ring"
            for path in repaired_wheel.inner_paths
        )
        return WheelSingleFaultStructure(
            failed_edge=failed_edge,
            fault_kind=fault_kind,
            kind="wheel",
            repair="split_inner_line_to_" + "_and_".join(component_rules),
            wheel=repaired_wheel,
        )

    repaired_wheel = _search_repaired_wheel(mesh, layers, failed_edge)
    if repaired_wheel is not None:
        baseline = build_wheel_structure(Mesh2D(mesh.rows, mesh.cols))
        repair = (
            "unchanged"
            if _structure_edges(repaired_wheel) == _structure_edges(baseline)
            else "relocated_slice_or_attachment"
        )
        return WheelSingleFaultStructure(
            failed_edge=failed_edge,
            fault_kind=fault_kind,
            kind="wheel",
            repair=repair,
            wheel=repaired_wheel,
        )

    return WheelSingleFaultStructure(
        failed_edge=failed_edge,
        fault_kind=fault_kind,
        kind="line",
        repair="opened_and_spliced_to_line",
        line=_choose_fault_line(mesh),
    )


def _single_failed_node(mesh: Mesh2D) -> int:
    if len(mesh.failed_nodes) != 1:
        raise ValueError(
            "single-node Wheel rules require exactly one failed node, "
            f"got {len(mesh.failed_nodes)}"
        )
    failed_node = next(iter(mesh.failed_nodes))
    extra_failed_edges: set[Edge] = set()
    for link_id in mesh.failed_links:
        link = mesh.get_link_info(link_id)
        if (
            link is not None
            and failed_node not in (link.src_card, link.dst_card)
        ):
            extra_failed_edges.add(_edge(link.src_card, link.dst_card))
    if extra_failed_edges:
        raise ValueError(
            "single-node Wheel rules do not also support independent failed "
            f"links: {sorted(extra_failed_edges)}"
        )
    return failed_node


def _corner_nodes(mesh: Mesh2D) -> tuple[int, ...]:
    return tuple(sorted({
        _node(0, 0, mesh.cols),
        _node(0, mesh.cols - 1, mesh.cols),
        _node(mesh.rows - 1, 0, mesh.cols),
        _node(mesh.rows - 1, mesh.cols - 1, mesh.cols),
    }))


def _clone_with_failed_nodes(
    mesh: Mesh2D,
    failed_nodes: Iterable[int],
) -> Mesh2D:
    """Create the Wheel-local effective topology for corner promotion."""
    return Mesh2D(
        mesh.rows,
        mesh.cols,
        mesh.link_latency,
        mesh.link_bandwidth,
        mesh.latency_hidden,
        mesh.compute_resources_per_card,
        mesh.memory_nodes_per_card,
        failed_nodes=failed_nodes,
    )


def _resolve_corner_fault_promotion(
    mesh: Mesh2D,
) -> tuple[Mesh2D, int | None, tuple[int, ...]]:
    """Optionally convert a corner-related fault into effective node faults.

    The returned primary node is non-None only for the corner-neighbor case,
    where the original failed node and its adjacent corner(s) must be handled
    as one damaged boundary strip.
    """
    corners = set(_corner_nodes(mesh))
    if mesh.failed_nodes:
        primary_node = _single_failed_node(mesh)
        # A corner failure already has its own Wheel repair.  In a 2x2 mesh a
        # corner is also adjacent to other corners, but that does not make it
        # a corner-neighbor fault for this option.
        if primary_node in corners:
            return mesh, None, ()
        primary_row, primary_col = mesh.idx_to_coord(primary_node)
        promoted = tuple(
            corner
            for corner in sorted(corners)
            if sum(
                abs(a - b)
                for a, b in zip(
                    (primary_row, primary_col),
                    mesh.idx_to_coord(corner),
                )
            ) == 1
        )
        if not promoted:
            return mesh, None, ()
        effective = _clone_with_failed_nodes(
            mesh,
            {primary_node, *promoted},
        )
        return effective, primary_node, promoted

    if mesh.has_faults:
        failed_edge = _single_failed_edge(mesh)
        corner_endpoints = tuple(
            node_id for node_id in failed_edge if node_id in corners
        )
        if not corner_endpoints:
            return mesh, None, ()
        # A normal rectangular-mesh corner edge has one corner endpoint.  The
        # 2x2 exception has two; choosing the lower ID keeps a connected line.
        promoted_corner = min(corner_endpoints)
        effective = _clone_with_failed_nodes(mesh, (promoted_corner,))
        return effective, None, (promoted_corner,)

    return mesh, None, ()


def _failed_node_kind(
    mesh: Mesh2D,
    failed_node: int,
    outer_cycle: Sequence[int],
) -> str:
    if failed_node not in outer_cycle:
        return "inner"
    row, col = mesh.idx_to_coord(failed_node)
    if row in (0, mesh.rows - 1) and col in (0, mesh.cols - 1):
        return "corner"
    corners = {
        _node(0, 0, mesh.cols),
        _node(0, mesh.cols - 1, mesh.cols),
        _node(mesh.rows - 1, 0, mesh.cols),
        _node(mesh.rows - 1, mesh.cols - 1, mesh.cols),
    }
    position = outer_cycle.index(failed_node)
    if (
        outer_cycle[(position - 1) % len(outer_cycle)] in corners
        or outer_cycle[(position + 1) % len(outer_cycle)] in corners
    ):
        return "corner_neighbor"
    return "outer"


def _validate_node_fault_structure(
    mesh: Mesh2D,
    structure: WheelNodeFaultStructure,
) -> None:
    alive = set(mesh.alive_card_ids())
    if structure.failed_node in alive:
        raise ValueError("failed node is unexpectedly alive")

    if structure.root_line:
        content_nodes = set(structure.root_line)
        for tail in structure.tails:
            if content_nodes & set(tail.nodes):
                raise ValueError("line-to-line paths repeat a content node")
            content_nodes.update(tail.nodes)
        if structure.ears:
            raise ValueError("line-to-line structure cannot contain ring ears")
        if content_nodes != alive:
            raise ValueError(
                "line-to-line structure does not cover every alive node; "
                f"missing={sorted(alive - content_nodes)}"
            )
        paths = (
            structure.root_line,
            *(tail.path for tail in structure.tails),
        )
    elif structure.line:
        if set(structure.line) != alive or len(structure.line) != len(alive):
            raise ValueError("node-fault line does not cover every alive node")
        paths = (structure.line,)
    else:
        content_nodes = set(structure.root_ring)
        for ear in structure.ears:
            if (
                ear.attach_a not in content_nodes
                or ear.attach_b not in content_nodes
            ):
                raise ValueError(
                    "node-fault ear endpoints must belong to the root ring "
                    "or an earlier ear"
                )
            if content_nodes & set(ear.nodes):
                raise ValueError("node-fault ears repeat a content node")
            content_nodes.update(ear.nodes)
        for tail in structure.tails:
            if tail.attach not in content_nodes:
                raise ValueError(
                    "node-fault tail must attach to existing Wheel support"
                )
            if content_nodes & set(tail.nodes):
                raise ValueError("node-fault tails repeat a content node")
            content_nodes.update(tail.nodes)
        if content_nodes != alive:
            raise ValueError(
                "node-fault Wheel does not cover every alive node; "
                f"missing={sorted(alive - content_nodes)}"
            )
        paths = (
            (*structure.root_ring, structure.root_ring[0]),
            *(ear.path for ear in structure.ears),
            *(tail.path for tail in structure.tails),
        )

    for path in paths:
        for src, dst in zip(path, path[1:]):
            if not _is_healthy_edge(mesh, src, dst):
                raise ValueError(
                    f"node-fault Wheel uses failed/absent edge {src}<->{dst}"
                )


def _build_thin_line_to_line_structure(
    mesh: Mesh2D,
    failed_node: int,
    fault_kind: str,
) -> WheelNodeFaultStructure:
    """Use one connector per surviving segment in a 2xN or Nx2 mesh."""
    failed_row, failed_col = mesh.idx_to_coord(failed_node)
    tails: list[WheelTail] = []

    if mesh.rows == 2:
        main_row = 1 - failed_row
        root_line = tuple(
            _node(main_row, col, mesh.cols) for col in range(mesh.cols)
        )
        left = tuple(
            _node(failed_row, col, mesh.cols)
            for col in range(failed_col - 1, -1, -1)
            if mesh.is_alive(_node(failed_row, col, mesh.cols))
        )
        right = tuple(
            _node(failed_row, col, mesh.cols)
            for col in range(failed_col + 1, mesh.cols)
            if mesh.is_alive(_node(failed_row, col, mesh.cols))
        )
        if left:
            tails.append(
                WheelTail(
                    _node(main_row, failed_col - 1, mesh.cols),
                    left,
                )
            )
        if right:
            tails.append(
                WheelTail(
                    _node(main_row, failed_col + 1, mesh.cols),
                    right,
                )
            )
    else:
        main_col = 1 - failed_col
        root_line = tuple(
            _node(row, main_col, mesh.cols) for row in range(mesh.rows)
        )
        above = tuple(
            _node(row, failed_col, mesh.cols)
            for row in range(failed_row - 1, -1, -1)
            if mesh.is_alive(_node(row, failed_col, mesh.cols))
        )
        below = tuple(
            _node(row, failed_col, mesh.cols)
            for row in range(failed_row + 1, mesh.rows)
            if mesh.is_alive(_node(row, failed_col, mesh.cols))
        )
        if above:
            tails.append(
                WheelTail(
                    _node(failed_row - 1, main_col, mesh.cols),
                    above,
                )
            )
        if below:
            tails.append(
                WheelTail(
                    _node(failed_row + 1, main_col, mesh.cols),
                    below,
                )
            )

    structure = WheelNodeFaultStructure(
        failed_node=failed_node,
        fault_kind=fault_kind,
        repair="one_connector_line_to_line",
        root_line=root_line,
        tails=tuple(tails),
    )
    _validate_node_fault_structure(mesh, structure)
    return structure


def _boundary_strip_side(
    mesh: Mesh2D,
    failed_node: int,
    fault_kind: str,
) -> str:
    row, col = mesh.idx_to_coord(failed_node)
    if row == 0:
        return "top"
    if row == mesh.rows - 1:
        return "bottom"
    if col == 0:
        return "left"
    if col == mesh.cols - 1:
        return "right"
    raise ValueError(
        f"node {failed_node} is not on the outermost cycle"
    )


def _build_boundary_strip_structure(
    mesh: Mesh2D,
    failed_node: int,
    fault_kind: str,
) -> WheelNodeFaultStructure:
    """Build a complete inner Wheel and attach surviving boundary lines."""
    side = _boundary_strip_side(mesh, failed_node, fault_kind)
    if side in ("top", "bottom"):
        core_rows, core_cols = mesh.rows - 1, mesh.cols

        def map_node(local_node: int) -> int:
            row, col = divmod(local_node, core_cols)
            global_row = row + 1 if side == "top" else row
            return _node(global_row, col, mesh.cols)

        strip_row = 0 if side == "top" else mesh.rows - 1
        inward_row = 1 if side == "top" else mesh.rows - 2
        strip = tuple(
            _node(strip_row, col, mesh.cols) for col in range(mesh.cols)
        )

        def inward(node_id: int) -> int:
            _, col = mesh.idx_to_coord(node_id)
            return _node(inward_row, col, mesh.cols)
    else:
        core_rows, core_cols = mesh.rows, mesh.cols - 1

        def map_node(local_node: int) -> int:
            row, col = divmod(local_node, core_cols)
            global_col = col + 1 if side == "left" else col
            return _node(row, global_col, mesh.cols)

        strip_col = 0 if side == "left" else mesh.cols - 1
        inward_col = 1 if side == "left" else mesh.cols - 2
        strip = tuple(
            _node(row, strip_col, mesh.cols) for row in range(mesh.rows)
        )

        def inward(node_id: int) -> int:
            row, _ = mesh.idx_to_coord(node_id)
            return _node(row, inward_col, mesh.cols)

    core = build_wheel_structure(Mesh2D(core_rows, core_cols))
    root_ring = tuple(map_node(node_id) for node_id in core.ring)
    ears: list[WheelLineToRing] = []
    if core.inner_path is not None:
        ears.append(
            WheelLineToRing(
                map_node(core.inner_path.attach_a),
                tuple(map_node(node_id) for node_id in core.inner_path.nodes),
                map_node(core.inner_path.attach_b),
            )
        )

    segments: list[tuple[int, ...]] = []
    current_segment: list[int] = []
    for node_id in strip:
        if mesh.is_alive(node_id):
            current_segment.append(node_id)
        elif current_segment:
            segments.append(tuple(current_segment))
            current_segment = []
    if current_segment:
        segments.append(tuple(current_segment))
    tails: list[WheelTail] = []
    for segment in segments:
        if len(segment) >= 2:
            ears.append(
                WheelLineToRing(
                    inward(segment[0]),
                    tuple(segment),
                    inward(segment[-1]),
                )
            )
        elif segment:
            tails.append(WheelTail(inward(segment[0]), tuple(segment)))

    structure = WheelNodeFaultStructure(
        failed_node=failed_node,
        fault_kind=fault_kind,
        repair=(
            "wheel_core_with_boundary_line_to_ring"
            if fault_kind == "corner"
            else (
                "wheel_core_with_line_to_line_segments"
                if fault_kind == "corner_neighbor"
                else "wheel_core_with_two_boundary_line_to_ring_paths"
            )
        ),
        root_ring=root_ring,
        ears=tuple(ears),
        tails=tuple(tails),
    )
    _validate_node_fault_structure(mesh, structure)
    return structure


def _merge_node_fault_cycles(
    mesh: Mesh2D,
    cycle_layers: Sequence[WheelLayer],
    edge_overrides: dict[int, set[Edge]] | None = None,
) -> tuple[int, ...]:
    """Merge explicit healthy/repaired cycle edges into one root ring."""
    if not cycle_layers:
        raise ValueError("a node-fault Wheel needs at least one root cycle")
    overrides = edge_overrides or {}
    ring_edges: set[Edge] = set()
    for layer in cycle_layers:
        if layer.depth in overrides:
            ring_edges.update(overrides[layer.depth])
        else:
            _add_cycle_edges(ring_edges, layer.nodes)

    for outer, inner in zip(cycle_layers, cycle_layers[1:]):
        splice = _choose_splice(mesh, outer.depth, ring_edges)
        ring_edges.remove(splice.outer_edge)
        ring_edges.remove(splice.inner_edge)
        ring_edges.update(splice.cross_edges)
    return _trace_ring(ring_edges)


def _complete_layer_attachment(
    mesh: Mesh2D,
    parent_depth: int,
    layer: WheelLayer,
    support: set[int],
) -> WheelLineToRing:
    """Attach one untouched inner layer as an ordered open ear."""
    if layer.kind == "cycle":
        for splice in _splice_candidates(mesh, parent_depth):
            if not all(
                _is_healthy_edge(mesh, *edge)
                for edge in splice.cross_edges
            ):
                continue
            inner_a, inner_b = splice.inner_edge
            if inner_a not in layer.nodes or inner_b not in layer.nodes:
                continue
            cross_by_inner: dict[int, int] = {}
            for node_a, node_b in splice.cross_edges:
                if node_a in (inner_a, inner_b):
                    cross_by_inner[node_a] = node_b
                elif node_b in (inner_a, inner_b):
                    cross_by_inner[node_b] = node_a
            if set(cross_by_inner) != {inner_a, inner_b}:
                continue
            attach_a = cross_by_inner[inner_a]
            attach_b = cross_by_inner[inner_b]
            if attach_a not in support or attach_b not in support:
                continue

            position_a = layer.nodes.index(inner_a)
            position_b = layer.nodes.index(inner_b)
            if (position_a + 1) % len(layer.nodes) == position_b:
                step = -1
            elif (position_b + 1) % len(layer.nodes) == position_a:
                step = 1
            else:
                continue
            path_nodes = tuple(
                layer.nodes[(position_a + step * offset) % len(layer.nodes)]
                for offset in range(len(layer.nodes))
            )
            if path_nodes[-1] != inner_b:
                continue
            return WheelLineToRing(attach_a, path_nodes, attach_b)
        raise ValueError(
            f"no deterministic ear attaches cycle depth {layer.depth}"
        )

    first_candidates = list(_parent_layer_neighbors(
        mesh,
        layer.nodes[0],
        support,
    ))
    last_candidates = list(_parent_layer_neighbors(
        mesh,
        layer.nodes[-1],
        support,
    ))
    first_row, first_col = mesh.idx_to_coord(layer.nodes[0])
    last_row, last_col = mesh.idx_to_coord(layer.nodes[-1])
    if layer.kind == "line":
        if first_row == last_row:
            preferred_a = mesh.coord_to_idx(first_row, first_col - 1)
            preferred_b = mesh.coord_to_idx(last_row, last_col + 1)
        else:
            preferred_a = mesh.coord_to_idx(first_row - 1, first_col)
            preferred_b = mesh.coord_to_idx(last_row + 1, last_col)
        if preferred_a in first_candidates:
            first_candidates.remove(preferred_a)
            first_candidates.insert(0, preferred_a)
        if preferred_b in last_candidates:
            last_candidates.remove(preferred_b)
            last_candidates.insert(0, preferred_b)
    if layer.kind == "point":
        first_candidates = list(_parent_layer_neighbors(
            mesh,
            layer.nodes[0],
            support,
        ))
        last_candidates = first_candidates
    for attach_a in first_candidates:
        for attach_b in last_candidates:
            if attach_a != attach_b:
                return WheelLineToRing(
                    attach_a,
                    layer.nodes,
                    attach_b,
                )
    raise ValueError(
        f"inner {layer.kind} depth {layer.depth} does not attach to "
        "existing Wheel support"
    )


def _parent_layer_neighbors(
    mesh: Mesh2D,
    node_id: int,
    parent_nodes: set[int],
) -> tuple[int, ...]:
    row, col = mesh.idx_to_coord(node_id)
    candidates: list[int] = []
    for other_row, other_col in (
        (row - 1, col),
        (row, col - 1),
        (row, col + 1),
        (row + 1, col),
    ):
        if not (0 <= other_row < mesh.rows and 0 <= other_col < mesh.cols):
            continue
        candidate = mesh.coord_to_idx(other_row, other_col)
        if candidate in parent_nodes and _is_healthy_edge(
            mesh,
            node_id,
            candidate,
        ):
            candidates.append(candidate)
    return tuple(sorted(candidates))


def _open_failed_cycle_as_ear(
    mesh: Mesh2D,
    layer: WheelLayer,
    failed_node: int,
    parent_layer: WheelLayer,
    support: set[int],
) -> WheelLineToRing:
    """Open a damaged inner cycle and attach its endpoints outward."""
    position = layer.nodes.index(failed_node)
    path_nodes = tuple(
        layer.nodes[(position + offset) % len(layer.nodes)]
        for offset in range(1, len(layer.nodes))
    )
    parent_nodes = set(parent_layer.nodes)
    first_candidates = _parent_layer_neighbors(
        mesh,
        path_nodes[0],
        parent_nodes,
    )
    last_candidates = _parent_layer_neighbors(
        mesh,
        path_nodes[-1],
        parent_nodes,
    )
    for attach_a in first_candidates:
        for attach_b in last_candidates:
            if (
                attach_a != attach_b
                and attach_a in support
                and attach_b in support
            ):
                return WheelLineToRing(attach_a, path_nodes, attach_b)
    raise ValueError(
        f"damaged cycle depth {layer.depth} cannot attach outward"
    )


def _trace_open_wheel_path(
    edges: set[Edge],
    start: int,
    end: int,
) -> tuple[int, ...]:
    """Trace one explicit degree-two path between its fixed endpoints."""
    adjacency: dict[int, list[int]] = defaultdict(list)
    for node_a, node_b in edges:
        adjacency[node_a].append(node_b)
        adjacency[node_b].append(node_a)
    invalid = {
        node_id: len(neighbors)
        for node_id, neighbors in adjacency.items()
        if len(neighbors) != (1 if node_id in (start, end) else 2)
    }
    if invalid:
        raise ValueError(
            f"spliced inner Wheel is not one open path: {invalid}"
        )

    path = [start]
    previous: int | None = None
    current = start
    while current != end:
        candidates = [
            neighbor
            for neighbor in sorted(adjacency[current])
            if neighbor != previous
        ]
        if len(candidates) != 1:
            raise ValueError("spliced inner Wheel path branches")
        next_node = candidates[0]
        if next_node in path:
            raise ValueError("spliced inner Wheel path repeats a node")
        path.append(next_node)
        previous, current = current, next_node
    if len(path) != len(adjacency):
        raise ValueError("spliced inner Wheel path misses an inner cycle")
    return tuple(path)


def _absorb_inner_cycles_into_open_path(
    mesh: Mesh2D,
    path_nodes: Sequence[int],
    cycle_layers: Sequence[WheelLayer],
) -> tuple[int, ...]:
    """Splice every deeper cycle into a path without moving its endpoints."""
    start = path_nodes[0]
    end = path_nodes[-1]
    path_edges = {
        _edge(src, dst) for src, dst in zip(path_nodes, path_nodes[1:])
    }
    covered = set(path_nodes)

    for layer in cycle_layers:
        cycle_edges: set[Edge] = set()
        _add_cycle_edges(cycle_edges, layer.nodes)
        selected: WheelSplice | None = None
        for splice in _splice_candidates(mesh, layer.depth - 1):
            if (
                splice.outer_edge in path_edges
                and splice.inner_edge in cycle_edges
                and all(
                    _is_healthy_edge(mesh, *edge)
                    for edge in splice.cross_edges
                )
            ):
                selected = splice
                break
        if selected is None:
            raise ValueError(
                f"no square slice absorbs inner cycle depth {layer.depth}"
            )

        path_edges.update(cycle_edges)
        path_edges.remove(selected.outer_edge)
        path_edges.remove(selected.inner_edge)
        path_edges.update(selected.cross_edges)
        covered.update(layer.nodes)
        merged_path = _trace_open_wheel_path(path_edges, start, end)
        if set(merged_path) != covered:
            raise ValueError(
                f"inner cycle depth {layer.depth} was not fully absorbed"
            )

    return _trace_open_wheel_path(path_edges, start, end)


def _inward_triplet(
    mesh: Mesh2D,
    layer: WheelLayer,
    failed_node: int,
) -> tuple[int, int, int] | None:
    """Return the three-node inner detour for a non-corner cycle node."""
    row, col = mesh.idx_to_coord(failed_node)
    top = left = layer.depth
    bottom = mesh.rows - 1 - layer.depth
    right = mesh.cols - 1 - layer.depth
    if row in (top, bottom) and col in (left, right):
        return None
    if row == top:
        delta = (1, 0)
    elif col == right:
        delta = (0, -1)
    elif row == bottom:
        delta = (-1, 0)
    elif col == left:
        delta = (0, 1)
    else:
        return None

    position = layer.nodes.index(failed_node)
    result: list[int] = []
    for node_id in (
        layer.nodes[(position - 1) % len(layer.nodes)],
        failed_node,
        layer.nodes[(position + 1) % len(layer.nodes)],
    ):
        node_row, node_col = mesh.idx_to_coord(node_id)
        inner_row = node_row + delta[0]
        inner_col = node_col + delta[1]
        if not (0 <= inner_row < mesh.rows and 0 <= inner_col < mesh.cols):
            return None
        result.append(mesh.coord_to_idx(inner_row, inner_col))
    return tuple(result)  # type: ignore[return-value]


def _build_layered_node_fault_structure(
    mesh: Mesh2D,
    failed_node: int,
    fault_kind: str,
    layers: Sequence[WheelLayer],
) -> WheelNodeFaultStructure:
    """Apply two-slice and split-line rules to a non-boundary-strip fault."""
    failed_layer_index = next(
        index
        for index, layer in enumerate(layers)
        if failed_node in layer.nodes
    )
    failed_layer = layers[failed_layer_index]
    cycle_layers = [layer for layer in layers if layer.kind == "cycle"]
    ears: list[WheelLineToRing] = []

    if failed_layer.kind in ("line", "point"):
        root_ring = _merge_node_fault_cycles(mesh, cycle_layers)
        support = set(root_ring)
        if failed_layer.kind == "line":
            position = failed_layer.nodes.index(failed_node)
            segments = (
                failed_layer.nodes[:position],
                failed_layer.nodes[position + 1:],
            )
            for segment in segments:
                if not segment:
                    continue
                first_candidates = list(_parent_layer_neighbors(
                    mesh,
                    segment[0],
                    support,
                ))
                last_candidates = list(_parent_layer_neighbors(
                    mesh,
                    segment[-1],
                    support,
                ))
                first_row, first_col = mesh.idx_to_coord(
                    failed_layer.nodes[0]
                )
                last_row, last_col = mesh.idx_to_coord(
                    failed_layer.nodes[-1]
                )
                if segment[0] == failed_layer.nodes[0]:
                    preferred_a = (
                        mesh.coord_to_idx(first_row, first_col - 1)
                        if first_row == last_row
                        else mesh.coord_to_idx(first_row - 1, first_col)
                    )
                    if preferred_a in first_candidates:
                        first_candidates.remove(preferred_a)
                        first_candidates.insert(0, preferred_a)
                if segment[-1] == failed_layer.nodes[-1]:
                    preferred_b = (
                        mesh.coord_to_idx(last_row, last_col + 1)
                        if first_row == last_row
                        else mesh.coord_to_idx(last_row + 1, last_col)
                    )
                    if preferred_b in last_candidates:
                        last_candidates.remove(preferred_b)
                        last_candidates.insert(0, preferred_b)
                attachment_pair = next(
                    (
                        (attach_a, attach_b)
                        for attach_a in first_candidates
                        for attach_b in last_candidates
                        if attach_a != attach_b
                    ),
                    None,
                )
                if attachment_pair is None:
                    raise ValueError(
                        "split innermost line segment cannot attach twice"
                    )
                ears.append(
                    WheelLineToRing(
                        attachment_pair[0],
                        tuple(segment),
                        attachment_pair[1],
                    )
                )
                support.update(segment)
        structure = WheelNodeFaultStructure(
            failed_node=failed_node,
            fault_kind=fault_kind,
            repair="split_innermost_line_to_ring",
            root_ring=root_ring,
            ears=tuple(ears),
        )
        _validate_node_fault_structure(mesh, structure)
        return structure

    deeper_layer = (
        layers[failed_layer_index + 1]
        if failed_layer_index + 1 < len(layers)
        else None
    )
    triplet = _inward_triplet(mesh, failed_layer, failed_node)
    can_two_slice = (
        deeper_layer is not None
        and triplet is not None
        and all(node_id in deeper_layer.nodes for node_id in triplet)
        and all(mesh.is_alive(node_id) for node_id in triplet)
    )

    if not can_two_slice:
        parent_cycles = cycle_layers[:failed_layer_index]
        root_ring = _merge_node_fault_cycles(mesh, parent_cycles)
        support = set(root_ring)
        opened_ear = _open_failed_cycle_as_ear(
            mesh,
            failed_layer,
            failed_node,
            layers[failed_layer_index - 1],
            support,
        )
        deeper_cycles: list[WheelLayer] = []
        next_layer_index = failed_layer_index + 1
        while (
            next_layer_index < len(layers)
            and layers[next_layer_index].kind == "cycle"
        ):
            deeper_cycles.append(layers[next_layer_index])
            next_layer_index += 1
        merged_nodes = _absorb_inner_cycles_into_open_path(
            mesh,
            opened_ear.nodes,
            deeper_cycles,
        )
        ear = WheelLineToRing(
            opened_ear.attach_a,
            merged_nodes,
            opened_ear.attach_b,
        )
        ears.append(ear)
        support.update(ear.nodes)
        for layer in layers[next_layer_index:]:
            ear = _complete_layer_attachment(
                mesh,
                layer.depth - 1,
                layer,
                support,
            )
            ears.append(ear)
            support.update(ear.nodes)
        structure = WheelNodeFaultStructure(
            failed_node=failed_node,
            fault_kind=fault_kind,
            repair="opened_cycle_absorbed_inner_cycles_to_ring",
            root_ring=root_ring,
            ears=tuple(ears),
        )
        _validate_node_fault_structure(mesh, structure)
        return structure

    assert deeper_layer is not None and triplet is not None
    position = failed_layer.nodes.index(failed_node)
    previous_node = failed_layer.nodes[(position - 1) % len(failed_layer.nodes)]
    next_node = failed_layer.nodes[(position + 1) % len(failed_layer.nodes)]
    repaired_edges: set[Edge] = set()
    _add_cycle_edges(repaired_edges, failed_layer.nodes)
    repaired_edges.remove(_edge(previous_node, failed_node))
    repaired_edges.remove(_edge(failed_node, next_node))
    for src, dst in zip(
        (previous_node, *triplet),
        (*triplet, next_node),
    ):
        repaired_edges.add(_edge(src, dst))

    merged_cycles = cycle_layers[:failed_layer_index + 1]
    root_ring = _merge_node_fault_cycles(
        mesh,
        merged_cycles,
        {failed_layer.depth: repaired_edges},
    )
    support = set(root_ring)

    if deeper_layer.kind == "cycle":
        inner_positions = [deeper_layer.nodes.index(node_id) for node_id in triplet]
        if all(
            inner_positions[index + 1]
            == (inner_positions[index] + 1) % len(deeper_layer.nodes)
            for index in range(2)
        ):
            step = 1
        elif all(
            inner_positions[index + 1]
            == (inner_positions[index] - 1) % len(deeper_layer.nodes)
            for index in range(2)
        ):
            step = -1
        else:
            raise ValueError("two-slice inner triplet is not consecutive")
        remaining = tuple(
            deeper_layer.nodes[(inner_positions[2] + step * offset) % len(deeper_layer.nodes)]
            for offset in range(1, len(deeper_layer.nodes) - 2)
        )
        first_attachments = _parent_layer_neighbors(
            mesh,
            remaining[0],
            set(failed_layer.nodes) & support,
        )
        last_attachments = _parent_layer_neighbors(
            mesh,
            remaining[-1],
            set(failed_layer.nodes) & support,
        )
        attachment_pair = next(
            (
                (attach_a, attach_b)
                for attach_a in first_attachments
                for attach_b in last_attachments
                if attach_a != attach_b
            ),
            None,
        )
        if attachment_pair is None:
            raise ValueError("two-slice cycle remainder cannot attach outward")
        ear = WheelLineToRing(
            attachment_pair[0],
            remaining,
            attachment_pair[1],
        )
        ears.append(ear)
        support.update(ear.nodes)
    else:
        positions = sorted(deeper_layer.nodes.index(node_id) for node_id in triplet)
        low, high = positions[0], positions[-1]
        full_attachment = _complete_layer_attachment(
            mesh,
            failed_layer.depth,
            deeper_layer,
            support,
        )
        if low:
            ear = WheelLineToRing(
                full_attachment.attach_a,
                deeper_layer.nodes[:low],
                deeper_layer.nodes[low],
            )
            ears.append(ear)
            support.update(ear.nodes)
        if high + 1 < len(deeper_layer.nodes):
            ear = WheelLineToRing(
                deeper_layer.nodes[high],
                deeper_layer.nodes[high + 1:],
                full_attachment.attach_b,
            )
            ears.append(ear)
            support.update(ear.nodes)

    for layer in layers[failed_layer_index + 2:]:
        ear = _complete_layer_attachment(
            mesh,
            layer.depth - 1,
            layer,
            support,
        )
        ears.append(ear)
        support.update(ear.nodes)

    structure = WheelNodeFaultStructure(
        failed_node=failed_node,
        fault_kind=fault_kind,
        repair="two_slice_with_ordered_line_to_ring_paths",
        root_ring=root_ring,
        ears=tuple(ears),
    )
    _validate_node_fault_structure(mesh, structure)
    return structure


def build_single_node_wheel_structure(
    mesh: Mesh2D,
) -> WheelNodeFaultStructure:
    """Apply deterministic one-node Wheel slices and path attachments."""
    _validate_mesh_shape(mesh)
    failed_node = _single_failed_node(mesh)
    if not analyze_faulted_mesh_connectivity(mesh).connected:
        raise ValueError("single failed node disconnects the surviving mesh")

    layers = build_wheel_layers(mesh)
    outer_cycle = layers[0].nodes
    fault_kind = _failed_node_kind(mesh, failed_node, outer_cycle)

    if mesh.rows == 2 or mesh.cols == 2:
        return _build_thin_line_to_line_structure(
            mesh,
            failed_node,
            fault_kind,
        )
    if fault_kind in ("corner", "corner_neighbor", "outer"):
        return _build_boundary_strip_structure(
            mesh,
            failed_node,
            fault_kind,
        )
    return _build_layered_node_fault_structure(
        mesh,
        failed_node,
        fault_kind,
        layers,
    )


def _build_promoted_corner_neighbor_structure(
    mesh: Mesh2D,
    primary_node: int,
) -> WheelNodeFaultStructure:
    """Build the recognized primary-neighbor plus promoted-corner pattern."""
    _validate_mesh_shape(mesh)
    if primary_node not in mesh.failed_nodes or len(mesh.failed_nodes) < 2:
        raise ValueError("invalid promoted corner-neighbor fault pattern")
    if not analyze_faulted_mesh_connectivity(mesh).connected:
        raise ValueError("promoted corner fault disconnects the surviving mesh")
    outer_cycle = build_wheel_layers(mesh)[0].nodes
    fault_kind = _failed_node_kind(mesh, primary_node, outer_cycle)
    if fault_kind != "corner_neighbor":
        raise ValueError(
            f"node {primary_node} is not a corner neighbor"
        )
    if mesh.rows == 2 or mesh.cols == 2:
        return _build_thin_line_to_line_structure(
            mesh,
            primary_node,
            fault_kind,
        )
    return _build_boundary_strip_structure(
        mesh,
        primary_node,
        fault_kind,
    )


class _WheelScheduleBuilder:
    """Small dependency-aware one-hop task builder used by both cases."""

    def __init__(
        self,
        mesh: Mesh2D,
        *,
        start_time: int,
        order: int,
    ) -> None:
        self.graph = TaskGraph(mesh)
        self.start_time = start_time
        self.order = order
        self.last_link_task: dict[tuple[int, int], int] = {}

    def send(
        self,
        src: int,
        dst: int,
        bits: int,
        *,
        deps: Iterable[int] = (),
        order_offset: int = 0,
        name: str,
    ) -> int:
        dependency_set = set(deps)
        previous_link_task = self.last_link_task.get((src, dst))
        if previous_link_task is not None:
            dependency_set.add(previous_link_task)
        task_id = self.graph.p2p(
            src,
            dst,
            bits,
            path=[(src, dst)],
            bypass=False,
            deps=dependency_set,
            order=self.order + order_offset,
            start_cycle=self.start_time,
            name=name,
        )
        self.last_link_task[(src, dst)] = task_id
        return task_id


def _split_shard(per_node_bits: int) -> tuple[int, int]:
    return math.ceil(per_node_bits / 2), per_node_bits // 2


@dataclass
class _RuleTransfer:
    """One half-chunk hop before it is lowered into a TaskGraph."""

    src: int
    dst: int
    root: int
    half: str
    stage: str
    deps: set[int]
    children: list[int]
    slot: int | None = None


def _append_transfer(
    transfers: list[_RuleTransfer],
    src: int,
    dst: int,
    root: int,
    half: str,
    stage: str,
    dependency: int | None,
) -> int:
    transfer_id = len(transfers)
    deps = set() if dependency is None else {dependency}
    transfers.append(
        _RuleTransfer(
            src=src,
            dst=dst,
            root=root,
            half=half,
            stage=stage,
            deps=deps,
            children=[],
        )
    )
    if dependency is not None:
        transfers[dependency].children.append(transfer_id)
    return transfer_id


def _append_path(
    transfers: list[_RuleTransfer],
    nodes: Sequence[int],
    root: int,
    half: str,
    stage: str,
    dependency: int | None = None,
) -> tuple[list[int], int | None]:
    transfer_ids: list[int] = []
    for src, dst in zip(nodes, nodes[1:]):
        dependency = _append_transfer(
            transfers,
            src,
            dst,
            root,
            half,
            stage,
            dependency,
        )
        transfer_ids.append(dependency)
    return transfer_ids, dependency


def _ring_path(
    ring: Sequence[int],
    start: int,
    direction: int,
) -> tuple[int, ...]:
    start_position = ring.index(start)
    return tuple(
        ring[(start_position + direction * step) % len(ring)]
        for step in range(len(ring))
    )


def _arrival_transfer(
    transfers: Sequence[_RuleTransfer],
    transfer_ids: Sequence[int],
    destination: int,
) -> int:
    for transfer_id in transfer_ids:
        if transfers[transfer_id].dst == destination:
            return transfer_id
    raise RuntimeError(f"path never reaches required node {destination}")


def _build_line_to_ring_transfers(
    structure: WheelStructure,
    active_halves: Sequence[str],
) -> list[_RuleTransfer]:
    """Build the two orientation-aware line-to-ring broadcast trees.

    Let the complete attachment path be ``A-L1-...-Lm-B``.  Clockwise
    line data moves toward A and anticlockwise line data moves toward B.
    Ring roots enter the line at the attachment owned by their orientation.

    A line root has already covered the nodes between itself and its entry
    attachment.  When it reaches the other attachment through the ring, it
    therefore covers only the still-missing portion on the other side of the
    source.  This is the part that prevents a complete, redundant line relay.
    Every resulting half-chunk tree has exactly N-1 edges.
    """
    if len(structure.inner_paths) != 1:
        raise ValueError(
            "ordinary line-to-ring transfers require exactly one inner path"
        )
    attachment = structure.inner_paths[0]

    ring = structure.ring
    complete_path = attachment.path
    inner_nodes = attachment.nodes
    attach_a = attachment.attach_a
    attach_b = attachment.attach_b
    transfers: list[_RuleTransfer] = []

    for half, direction, entry, opposite in (
        ("cw", 1, attach_a, attach_b),
        ("ccw", -1, attach_b, attach_a),
    ):
        if half not in active_halves:
            continue

        # Ring sources circulate in their normal orientation.  As soon as a
        # source is present at this orientation's attachment, it branches
        # into the line without stopping its ring progress.
        line_from_entry = (
            complete_path[:-1]
            if half == "cw"
            else tuple(reversed(complete_path[1:]))
        )
        for root in ring:
            ring_nodes = _ring_path(ring, root, direction)
            ring_ids, _ = _append_path(
                transfers,
                ring_nodes,
                root,
                half,
                "ring",
            )
            entry_dependency = (
                None
                if root == entry
                else _arrival_transfer(
                    transfers,
                    ring_ids,
                    entry,
                )
            )
            _append_path(
                transfers,
                line_from_entry,
                root,
                half,
                "line_tap",
                entry_dependency,
            )

        # Line sources enter through the attachment for this orientation.
        # Their ring path branches at the other attachment and covers only
        # the portion of the line not visited by the injection path.
        for source_position, root in enumerate(inner_nodes, start=1):
            if half == "cw":
                injection_path = tuple(
                    reversed(complete_path[:source_position + 1])
                )
                missing_line_path = tuple(
                    reversed(complete_path[source_position + 1:])
                )
            else:
                injection_path = complete_path[source_position:]
                missing_line_path = complete_path[:source_position]

            _, injection_dependency = _append_path(
                transfers,
                injection_path,
                root,
                half,
                "line_in",
            )
            ring_ids, _ = _append_path(
                transfers,
                _ring_path(ring, entry, direction),
                root,
                half,
                "ring",
                injection_dependency,
            )
            opposite_dependency = _arrival_transfer(
                transfers,
                ring_ids,
                opposite,
            )
            _append_path(
                transfers,
                missing_line_path,
                root,
                half,
                "line_return",
                opposite_dependency,
            )

    return transfers


def _schedule_rule_transfers(
    transfers: list[_RuleTransfer],
    round_count: int,
) -> None:
    """List-schedule the broadcast trees in at most ``round_count`` slots.

    Transfers on a directed link are mutually exclusive.  Transfers ending
    in the longest remaining dependency chain are selected first; for this
    Wheel ear structure that produces the exact N-1 pipeline while retaining
    explicit per-chunk dependencies.
    """
    tail_length = [1] * len(transfers)
    for transfer_id in range(len(transfers) - 1, -1, -1):
        children = transfers[transfer_id].children
        if children:
            tail_length[transfer_id] = 1 + max(
                tail_length[child] for child in children
            )

    by_link: dict[tuple[int, int], list[int]] = defaultdict(list)
    for transfer_id, transfer in enumerate(transfers):
        by_link[(transfer.src, transfer.dst)].append(transfer_id)

    completed: set[int] = set()
    for slot in range(round_count):
        selected: list[int] = []
        for transfer_ids in by_link.values():
            ready = [
                transfer_id
                for transfer_id in transfer_ids
                if transfer_id not in completed
                and transfers[transfer_id].deps <= completed
            ]
            if not ready:
                continue
            selected.append(
                max(
                    ready,
                    key=lambda transfer_id: (
                        tail_length[transfer_id],
                        -transfers[transfer_id].root,
                        transfers[transfer_id].half,
                    ),
                )
            )

        # A transfer selected in this slot becomes available only in the next
        # slot.  Applying all completions together preserves that boundary.
        for transfer_id in selected:
            transfers[transfer_id].slot = slot
        completed.update(selected)

    if len(completed) != len(transfers):
        unfinished = len(transfers) - len(completed)
        raise RuntimeError(
            f"Wheel schedule exceeds {round_count} rounds; "
            f"{unfinished} transfers remain"
        )


def _build_cycle_allgather(
    mesh: Mesh2D,
    structure: WheelStructure,
    data_bits: int,
    start_time: int,
    order: int,
) -> TaskGraph:
    ring = structure.ring
    node_count = len(ring)
    if set(ring) != set(mesh.alive_card_ids()):
        raise ValueError("Wheel ring must contain every alive node exactly once")
    per_node_bits = math.ceil(data_bits / node_count)
    clockwise_bits, counter_bits = _split_shard(per_node_bits)
    builder = _WheelScheduleBuilder(mesh, start_time=start_time, order=order)

    for half, direction, bits in (
        ("cw", 1, clockwise_bits),
        ("ccw", -1, counter_bits),
    ):
        if bits == 0:
            continue
        ready: dict[tuple[int, int], int | None] = {
            (root, root_position): None
            for root_position, root in enumerate(ring)
        }
        for hop in range(node_count - 1):
            for root_position, root in enumerate(ring):
                src_position = (root_position + direction * hop) % node_count
                dst_position = (src_position + direction) % node_count
                src = ring[src_position]
                dst = ring[dst_position]
                dependency = ready[(root, src_position)]
                task_id = builder.send(
                    src,
                    dst,
                    bits,
                    deps=() if dependency is None else (dependency,),
                    order_offset=hop,
                    name=(
                        f"wheel_ring_{half}_src{root}_"
                        f"hop{hop}_{src}to{dst}"
                    ),
                )
                ready[(root, dst_position)] = task_id

    return builder.graph


def _build_line_to_ring_allgather(
    mesh: Mesh2D,
    structure: WheelStructure,
    data_bits: int,
    start_time: int,
    order: int,
) -> TaskGraph:
    alive_count = len(mesh.alive_card_ids())
    per_node_bits = math.ceil(data_bits / alive_count)
    clockwise_bits, counter_bits = _split_shard(per_node_bits)
    bits_by_half = {
        "cw": clockwise_bits,
        "ccw": counter_bits,
    }
    active_halves = tuple(
        half for half, bits in bits_by_half.items() if bits > 0
    )
    transfers = _build_line_to_ring_transfers(
        structure,
        active_halves,
    )
    _schedule_rule_transfers(transfers, alive_count - 1)

    builder = _WheelScheduleBuilder(mesh, start_time=start_time, order=order)

    task_by_transfer: dict[int, int] = {}
    scheduled = sorted(
        enumerate(transfers),
        key=lambda item: (
            item[1].slot if item[1].slot is not None else -1,
            item[0],
        ),
    )
    for transfer_id, transfer in scheduled:
        if transfer.slot is None:
            raise RuntimeError(f"transfer {transfer_id} was not scheduled")
        missing = transfer.deps - task_by_transfer.keys()
        if missing:
            raise RuntimeError(
                f"transfer {transfer_id} has unscheduled dependencies "
                f"{sorted(missing)}"
            )
        task_id = builder.send(
            transfer.src,
            transfer.dst,
            bits_by_half[transfer.half],
            deps=(
                task_by_transfer[dependency]
                for dependency in transfer.deps
            ),
            order_offset=transfer.slot,
            name=(
                f"wheel_{transfer.stage}_{transfer.half}_"
                f"src{transfer.root}_slot{transfer.slot}_"
                f"{transfer.src}to{transfer.dst}"
            ),
        )
        task_by_transfer[transfer_id] = task_id

    return builder.graph


def _ordered_ear_support_edges(
    structure: WheelNodeFaultStructure,
) -> set[Edge]:
    edges = {
        _edge(src, dst)
        for src, dst in zip(
            structure.root_ring,
            (*structure.root_ring[1:], structure.root_ring[0]),
        )
    }
    for ear in structure.ears:
        edges.update(
            _edge(src, dst)
            for src, dst in zip(ear.path, ear.path[1:])
        )
    return edges


def _oriented_ear_tree_edges(
    structure: WheelNodeFaultStructure,
    root: int,
    half: str,
) -> set[Edge]:
    """Select the exact Wheel broadcast tree for one root/orientation.

    A top-level ear follows the ordinary bidirectional line-to-ring rule.  If
    the source is inside an ear, that ear and every owner ear above it are
    opened immediately after the source/entry position, and the opening then
    propagates to the root ring.

    A nested ear is different: it is a point-line-ring (or line-line-ring)
    tap.  Its chunk uses whichever attachment receives that chunk first in
    the already-built parent tree.  Consequently a connector such as
    ``17->24`` carries both inward ring chunks and outward line chunks; it is
    not reserved for chunks bearing one global half label.  This is what
    keeps both directions pipelined without redundant broadcasts.
    """
    reverse = half == "ccw"
    owner = {
        node_id: ear_index
        for ear_index, ear in enumerate(structure.ears)
        for node_id in ear.nodes
    }
    removed: set[Edge] = set()
    owner_chain: set[int] = set()
    anchor = root
    while anchor in owner:
        ear_index = owner[anchor]
        owner_chain.add(ear_index)
        path = structure.ears[ear_index].path
        if reverse:
            path = tuple(reversed(path))
        position = path.index(anchor)
        if position + 1 >= len(path):
            raise ValueError("ear source anchor has no orientation exit")
        removed.add(_edge(path[position], path[position + 1]))
        anchor = path[0]

    ring = structure.root_ring
    ring_position = ring.index(anchor)
    predecessor = (
        ring[(ring_position + 1) % len(ring)]
        if reverse
        else ring[(ring_position - 1) % len(ring)]
    )
    removed.add(_edge(predecessor, anchor))

    support_edges = _ordered_ear_support_edges(structure)
    included_nodes = set(structure.root_ring)
    root_ring_nodes = set(structure.root_ring)
    for ear_index, ear in enumerate(structure.ears):
        if ear_index in owner_chain:
            included_nodes.update(ear.nodes)
            continue

        path = ear.path if not reverse else tuple(reversed(ear.path))
        is_nested = (
            ear.attach_a not in root_ring_nodes
            or ear.attach_b not in root_ring_nodes
        )
        if not is_nested:
            removed.add(_edge(path[-2], path[-1]))
            included_nodes.update(ear.nodes)
            continue

        # Earlier ears plus the opened root ring are already a tree.  A stack
        # walk therefore obtains exact rule-path lengths without discovering
        # or repairing any mesh path.  For an owner in a later ear, its final
        # root-ring anchor is the common arrival origin in this parent tree.
        parent_edges = {
            edge
            for edge in support_edges - removed
            if edge[0] in included_nodes and edge[1] in included_nodes
        }
        distance_root = root if root in included_nodes else anchor
        adjacency: dict[int, list[int]] = {
            node_id: [] for node_id in included_nodes
        }
        for node_a, node_b in parent_edges:
            adjacency[node_a].append(node_b)
            adjacency[node_b].append(node_a)
        distances = {distance_root: 0}
        stack = [distance_root]
        while stack:
            node_id = stack.pop()
            for neighbor in adjacency[node_id]:
                if neighbor in distances:
                    continue
                distances[neighbor] = distances[node_id] + 1
                stack.append(neighbor)
        if ear.attach_a not in distances or ear.attach_b not in distances:
            raise ValueError(
                "nested Wheel ear attachments are not in its parent tree"
            )

        if distances[ear.attach_a] <= distances[ear.attach_b]:
            # Keep attach_a <-> first node; open the other endpoint.
            removed.add(_edge(ear.nodes[-1], ear.attach_b))
        else:
            # Keep last node <-> attach_b; open the first endpoint.
            removed.add(_edge(ear.attach_a, ear.nodes[0]))
        included_nodes.update(ear.nodes)

    tree_edges = support_edges - removed
    expected_nodes = len(structure.root_ring) + sum(
        len(ear.nodes) for ear in structure.ears
    )
    if len(tree_edges) != expected_nodes - 1:
        raise ValueError(
            "ordered-ear Wheel did not produce a spanning-tree edge count"
        )
    return tree_edges


def _append_rooted_tree_transfers(
    transfers: list[_RuleTransfer],
    nodes: set[int],
    edges: set[Edge],
    root: int,
    half: str,
    stage: str,
) -> None:
    """Expand an explicit Wheel tree without searching the mesh topology."""
    adjacency = {node_id: [] for node_id in nodes}
    for node_a, node_b in sorted(edges):
        adjacency[node_a].append(node_b)
        adjacency[node_b].append(node_a)
    for neighbors in adjacency.values():
        neighbors.sort(reverse=True)

    parent: dict[int, int | None] = {root: None}
    dependency_by_node: dict[int, int | None] = {root: None}
    stack = [root]
    while stack:
        node_id = stack.pop()
        for neighbor in adjacency[node_id]:
            if neighbor in parent:
                continue
            parent[neighbor] = node_id
            dependency = dependency_by_node[node_id]
            transfer_id = _append_transfer(
                transfers,
                node_id,
                neighbor,
                root,
                half,
                stage,
                dependency,
            )
            dependency_by_node[neighbor] = transfer_id
            stack.append(neighbor)
    if set(parent) != nodes:
        raise ValueError(
            "explicit Wheel support tree does not cover all content nodes"
        )


def _build_ordered_ear_allgather(
    mesh: Mesh2D,
    structure: WheelNodeFaultStructure,
    data_bits: int,
    start_time: int,
    order: int,
) -> TaskGraph:
    """Run both Wheel orientations over any ordered collection of ears."""
    alive = set(mesh.alive_card_ids())
    per_node_bits = math.ceil(data_bits / len(alive))
    clockwise_bits, counter_bits = _split_shard(per_node_bits)
    bits_by_half = {"cw": clockwise_bits, "ccw": counter_bits}
    # A split line can sometimes use more than one healthy pair of radial
    # attachments.  Keep the canonical geometry first, then relocate one ear
    # at a time to another deterministic healthy pair.  This is precisely the
    # "change the slice" rule; it does not discover paths in the mesh.
    attachment_structures = [structure]
    prior_support = set(structure.root_ring)
    for ear_index, ear in enumerate(structure.ears):
        first_candidates = _parent_layer_neighbors(
            mesh,
            ear.nodes[0],
            prior_support,
        )
        last_candidates = _parent_layer_neighbors(
            mesh,
            ear.nodes[-1],
            prior_support,
        )
        for attach_a in first_candidates:
            for attach_b in last_candidates:
                if (
                    attach_a == attach_b
                    or (attach_a, attach_b)
                    == (ear.attach_a, ear.attach_b)
                ):
                    continue
                relocated_ears = list(structure.ears)
                relocated_ears[ear_index] = WheelLineToRing(
                    attach_a,
                    ear.nodes,
                    attach_b,
                )
                attachment_structures.append(
                    WheelNodeFaultStructure(
                        failed_node=structure.failed_node,
                        fault_kind=structure.fault_kind,
                        repair=structure.repair,
                        root_ring=structure.root_ring,
                        ears=tuple(relocated_ears),
                        tails=structure.tails,
                        root_line=structure.root_line,
                        line=structure.line,
                    )
                )
        prior_support.update(ear.nodes)

    transfers: list[_RuleTransfer] | None = None
    last_error: RuntimeError | None = None
    for attachment_structure in attachment_structures:
        # Reversing an ear only exchanges which endpoint owns each
        # orientation.  Try the canonical orientation and then one reversal
        # at a time before trying the next slice placement.
        orientation_masks = [0]
        orientation_masks.extend(
            1 << index for index in range(len(structure.ears))
        )
        if structure.ears:
            orientation_masks.append((1 << len(structure.ears)) - 1)
        orientation_masks = list(dict.fromkeys(orientation_masks))
        for orientation_mask in orientation_masks:
            oriented_ears = tuple(
                WheelLineToRing(
                    ear.attach_b,
                    tuple(reversed(ear.nodes)),
                    ear.attach_a,
                )
                if orientation_mask & (1 << ear_index)
                else ear
                for ear_index, ear in enumerate(
                    attachment_structure.ears
                )
            )
            oriented_structure = WheelNodeFaultStructure(
                failed_node=structure.failed_node,
                fault_kind=structure.fault_kind,
                repair=structure.repair,
                root_ring=structure.root_ring,
                ears=oriented_ears,
                tails=structure.tails,
                root_line=structure.root_line,
                line=structure.line,
            )
            candidate_transfers: list[_RuleTransfer] = []
            for half in ("cw", "ccw"):
                if bits_by_half[half] == 0:
                    continue
                for root in sorted(alive):
                    _append_rooted_tree_transfers(
                        candidate_transfers,
                        alive,
                        _oriented_ear_tree_edges(
                            oriented_structure,
                            root,
                            half,
                        ),
                        root,
                        half,
                        "ordered_ear",
                    )
            try:
                _schedule_rule_transfers(
                    candidate_transfers,
                    len(alive) - 1,
                )
            except RuntimeError as error:
                last_error = error
                continue
            transfers = candidate_transfers
            break
        if transfers is not None:
            break
    if transfers is None:
        assert last_error is not None
        raise last_error
    builder = _WheelScheduleBuilder(mesh, start_time=start_time, order=order)
    task_by_transfer: dict[int, int] = {}
    for transfer_id, transfer in sorted(
        enumerate(transfers),
        key=lambda item: (
            item[1].slot if item[1].slot is not None else -1,
            item[0],
        ),
    ):
        if transfer.slot is None:
            raise RuntimeError(
                f"ordered-ear transfer {transfer_id} was not scheduled"
            )
        task_by_transfer[transfer_id] = builder.send(
            transfer.src,
            transfer.dst,
            bits_by_half[transfer.half],
            deps=(
                task_by_transfer[dependency]
                for dependency in transfer.deps
            ),
            order_offset=transfer.slot,
            name=(
                f"wheel_ordered_ear_{transfer.half}_src{transfer.root}_"
                f"slot{transfer.slot}_{transfer.src}to{transfer.dst}"
            ),
        )
    return builder.graph


def _build_support_tree_allgather(
    mesh: Mesh2D,
    structure: WheelNodeFaultStructure,
    data_bits: int,
    start_time: int,
    order: int,
) -> TaskGraph:
    """Use the one-connector full-shard rule when degree-one tails exist."""
    if not structure.tails:
        raise ValueError(
            "one-connector line-to-line scheduling requires a degree-one tail"
        )
    alive = set(mesh.alive_card_ids())
    edges = _ordered_ear_support_edges(structure)
    ring = structure.root_ring
    edges.remove(_edge(ring[-1], ring[0]))
    for ear in structure.ears:
        edges.remove(_edge(ear.path[-2], ear.path[-1]))
    for tail in structure.tails:
        edges.update(
            _edge(src, dst)
            for src, dst in zip(tail.path, tail.path[1:])
        )
    if len(edges) != len(alive) - 1:
        raise ValueError("one-connector Wheel support is not a tree")

    transfers: list[_RuleTransfer] = []
    for root in sorted(alive):
        _append_rooted_tree_transfers(
            transfers,
            alive,
            edges,
            root,
            "full",
            "one_connector",
        )
    _schedule_rule_transfers(transfers, len(alive) - 1)
    per_node_bits = math.ceil(data_bits / len(alive))
    builder = _WheelScheduleBuilder(mesh, start_time=start_time, order=order)
    task_by_transfer: dict[int, int] = {}
    for transfer_id, transfer in sorted(
        enumerate(transfers),
        key=lambda item: (
            item[1].slot if item[1].slot is not None else -1,
            item[0],
        ),
    ):
        if transfer.slot is None:
            raise RuntimeError(
                f"one-connector transfer {transfer_id} was not scheduled"
            )
        task_by_transfer[transfer_id] = builder.send(
            transfer.src,
            transfer.dst,
            per_node_bits,
            deps=(
                task_by_transfer[dependency]
                for dependency in transfer.deps
            ),
            order_offset=transfer.slot,
            name=(
                f"wheel_one_connector_full_src{transfer.root}_"
                f"slot{transfer.slot}_{transfer.src}to{transfer.dst}"
            ),
        )
    return builder.graph


def _build_line_to_line_allgather(
    mesh: Mesh2D,
    structure: WheelNodeFaultStructure,
    data_bits: int,
    start_time: int,
    order: int,
) -> TaskGraph:
    """Optimal full-chunk AllGather on explicitly joined mesh lines.

    The support is not discovered as a graph.  Every source moves directly
    along its containing line toward the root line, fans left and right on the
    root line, and then enters each other attached line through that line's
    single bidirectional connector.
    """
    alive = tuple(mesh.alive_card_ids())
    root_line = structure.root_line
    root_positions = {
        node_id: position for position, node_id in enumerate(root_line)
    }
    tail_by_node = {
        node_id: (tail_index, position)
        for tail_index, tail in enumerate(structure.tails)
        for position, node_id in enumerate(tail.nodes, start=1)
    }

    def append_and_record(
        transfers: list[_RuleTransfer],
        arrival: dict[int, int | None],
        path: Sequence[int],
        root: int,
        dependency: int | None,
    ) -> None:
        transfer_ids, _ = _append_path(
            transfers,
            path,
            root,
            "full",
            "line_to_line",
            dependency,
        )
        for transfer_id in transfer_ids:
            arrival[transfers[transfer_id].dst] = transfer_id

    transfers: list[_RuleTransfer] = []
    for root in alive:
        arrival: dict[int, int | None] = {root: None}
        own_tail_index: int | None = None

        if root in root_positions:
            root_position = root_positions[root]
            append_and_record(
                transfers,
                arrival,
                tuple(reversed(root_line[:root_position + 1])),
                root,
                None,
            )
            append_and_record(
                transfers,
                arrival,
                root_line[root_position:],
                root,
                None,
            )
        else:
            own_tail_index, source_position = tail_by_node[root]
            own_path = structure.tails[own_tail_index].path
            append_and_record(
                transfers,
                arrival,
                tuple(reversed(own_path[:source_position + 1])),
                root,
                None,
            )
            append_and_record(
                transfers,
                arrival,
                own_path[source_position:],
                root,
                None,
            )
            attach = own_path[0]
            attach_position = root_positions[attach]
            attach_dependency = arrival[attach]
            append_and_record(
                transfers,
                arrival,
                tuple(reversed(root_line[:attach_position + 1])),
                root,
                attach_dependency,
            )
            append_and_record(
                transfers,
                arrival,
                root_line[attach_position:],
                root,
                attach_dependency,
            )

        for tail_index, tail in enumerate(structure.tails):
            if tail_index == own_tail_index:
                continue
            append_and_record(
                transfers,
                arrival,
                tail.path,
                root,
                arrival[tail.attach],
            )

        if set(arrival) != set(alive):
            raise ValueError(
                "explicit line-to-line rule did not cover alive nodes; "
                f"missing={sorted(set(alive) - set(arrival))}"
            )

    _schedule_rule_transfers(transfers, len(alive) - 1)
    per_node_bits = math.ceil(data_bits / len(alive))
    builder = _WheelScheduleBuilder(mesh, start_time=start_time, order=order)
    task_by_transfer: dict[int, int] = {}
    for transfer_id, transfer in sorted(
        enumerate(transfers),
        key=lambda item: (
            item[1].slot if item[1].slot is not None else -1,
            item[0],
        ),
    ):
        if transfer.slot is None:
            raise RuntimeError(
                f"line-to-line transfer {transfer_id} was not scheduled"
            )
        task_by_transfer[transfer_id] = builder.send(
            transfer.src,
            transfer.dst,
            per_node_bits,
            deps=(
                task_by_transfer[dependency]
                for dependency in transfer.deps
            ),
            order_offset=transfer.slot,
            name=(
                f"wheel_line_to_line_full_src{transfer.root}_"
                f"slot{transfer.slot}_{transfer.src}to{transfer.dst}"
            ),
        )
    return builder.graph


def _build_full_line_allgather(
    mesh: Mesh2D,
    line: Sequence[int],
    data_bits: int,
    start_time: int,
    order: int,
) -> TaskGraph:
    """AllGather on one open mesh line using farthest-tail-first scheduling."""
    alive = set(mesh.alive_card_ids())
    if len(line) != len(alive) or set(line) != alive:
        raise ValueError(
            "fault-repaired Wheel line must cover every alive node once"
        )
    for src, dst in zip(line, line[1:]):
        if not _is_healthy_edge(mesh, src, dst):
            raise ValueError(f"fault-repaired Wheel line uses {src}<->{dst}")

    transfers: list[_RuleTransfer] = []
    for root_position, root in enumerate(line):
        # The two branches are independent.  Their longest remaining tails
        # determine priority when several ready chunks contend for one link.
        _append_path(
            transfers,
            tuple(reversed(line[:root_position + 1])),
            root,
            "full",
            "line",
        )
        _append_path(
            transfers,
            line[root_position:],
            root,
            "full",
            "line",
        )

    _schedule_rule_transfers(transfers, len(line) - 1)
    per_node_bits = math.ceil(data_bits / len(line))
    builder = _WheelScheduleBuilder(mesh, start_time=start_time, order=order)
    task_by_transfer: dict[int, int] = {}
    for transfer_id, transfer in sorted(
        enumerate(transfers),
        key=lambda item: (
            item[1].slot if item[1].slot is not None else -1,
            item[0],
        ),
    ):
        if transfer.slot is None:
            raise RuntimeError(f"line transfer {transfer_id} was not scheduled")
        task_id = builder.send(
            transfer.src,
            transfer.dst,
            per_node_bits,
            deps=(
                task_by_transfer[dependency]
                for dependency in transfer.deps
            ),
            order_offset=transfer.slot,
            name=(
                f"wheel_line_full_src{transfer.root}_"
                f"slot{transfer.slot}_{transfer.src}to{transfer.dst}"
            ),
        )
        task_by_transfer[transfer_id] = task_id
    return builder.graph


def _allgather_wheel_specialized(
    mesh: Mesh2D,
    data_bits: int,
    start_event_id: int = 0,
    start_time: int = 0,
    order: int = 0,
    bypass_id: int = 0,
    verbose: bool = False,
    promote_corner_fault: bool = False,
) -> TaskGraph:
    """Build a healthy, one-link-fault, or one-node-fault Wheel AllGather.

    ``promote_corner_fault`` is a Wheel-local topology option.  For a failed
    corner link it removes the incident corner; for a failed corner-neighbor
    node it also removes every adjacent corner.  The total AllGather payload
    is then redistributed over the resulting effective alive-node set.
    """
    # TaskGraph assigns task IDs and manages bypass behavior.
    del start_event_id, bypass_id
    if data_bits <= 0:
        raise ValueError(f"data_bits must be positive, got {data_bits}")
    promoted_primary = None
    promoted_corners: tuple[int, ...] = ()
    if promote_corner_fault:
        mesh, promoted_primary, promoted_corners = (
            _resolve_corner_fault_promotion(mesh)
        )
    fault_structure = None
    if mesh.failed_nodes:
        if promoted_primary is None:
            node_structure = build_single_node_wheel_structure(mesh)
        else:
            node_structure = _build_promoted_corner_neighbor_structure(
                mesh,
                promoted_primary,
            )
        if node_structure.kind == "line_to_line":
            graph = _build_line_to_line_allgather(
                mesh,
                node_structure,
                data_bits,
                start_time,
                order,
            )
        elif node_structure.kind == "line":
            graph = _build_full_line_allgather(
                mesh,
                node_structure.line,
                data_bits,
                start_time,
                order,
            )
        elif node_structure.tails:
            graph = _build_support_tree_allgather(
                mesh,
                node_structure,
                data_bits,
                start_time,
                order,
            )
        elif node_structure.ears:
            graph = _build_ordered_ear_allgather(
                mesh,
                node_structure,
                data_bits,
                start_time,
                order,
            )
        else:
            graph = _build_cycle_allgather(
                mesh,
                WheelStructure(
                    layers=(),
                    ring=node_structure.root_ring,
                    splices=(),
                    inner_paths=(),
                ),
                data_bits,
                start_time,
                order,
            )
        if verbose:
            print(
                f"Wheel: failed_node={node_structure.failed_node}, "
                f"fault_kind={node_structure.fault_kind}, "
                f"kind={node_structure.kind}, repair={node_structure.repair}, "
                f"root_ring={len(node_structure.root_ring)}, "
                f"ears={len(node_structure.ears)}, "
                f"line_to_lines={len(node_structure.tails)}, "
                f"promoted_corners={list(promoted_corners)}, "
                f"tasks={len(graph.tasks)}"
            )
        return graph
    if mesh.has_faults:
        fault_structure = build_single_fault_wheel_structure(mesh)
        structure = fault_structure.wheel
        if fault_structure.kind == "line":
            graph = _build_full_line_allgather(
                mesh,
                fault_structure.line,
                data_bits,
                start_time,
                order,
            )
            if verbose:
                print(
                    f"Wheel: one_fault={fault_structure.failed_edge}, "
                    f"fault_kind={fault_structure.fault_kind}, kind=line, "
                    f"repair={fault_structure.repair}, "
                    f"line={list(fault_structure.line)}, "
                    f"tasks={len(graph.tasks)}"
                )
            return graph
        if structure is None:
            raise RuntimeError("fault Wheel repair selected no structure")
    else:
        structure = build_wheel_structure(mesh)

    if not structure.inner_paths:
        graph = _build_cycle_allgather(
            mesh,
            structure,
            data_bits,
            start_time,
            order,
        )
    elif len(structure.inner_paths) == 1:
        graph = _build_line_to_ring_allgather(
            mesh,
            structure,
            data_bits,
            start_time,
            order,
        )
    else:
        graph = _build_ordered_ear_allgather(
            mesh,
            WheelNodeFaultStructure(
                failed_node=-1,
                fault_kind=(
                    "inner_line"
                    if fault_structure is not None
                    else "multiple_inner_paths"
                ),
                repair=(
                    "split_inner_line"
                    if fault_structure is not None
                    else "multiple_inner_paths"
                ),
                root_ring=structure.ring,
                ears=structure.inner_paths,
            ),
            data_bits,
            start_time,
            order,
        )

    if verbose:
        layer_summary = [
            f"{layer.kind}:{len(layer.nodes)}"
            for layer in structure.layers
        ]
        inner_summary = [
            list(inner_path.path)
            for inner_path in structure.inner_paths
        ]
        print(
            f"Wheel: "
            f"one_fault={None if fault_structure is None else fault_structure.failed_edge}, "
            f"repair={None if fault_structure is None else fault_structure.repair}, "
            f"layers={layer_summary}, ring={len(structure.ring)}, "
            f"splices={len(structure.splices)}, inner_path={inner_summary}, "
            f"tasks={len(graph.tasks)}"
        )
    return graph



def allgather_wheel(
    mesh: Mesh2D,
    data_bits: int,
    start_event_id: int = 0,
    start_time: int = 0,
    order: int = 0,
    bypass_id: int = 0,
    verbose: bool = False,
    promote_corner_fault: bool = False,
    force_general: bool = False,
) -> TaskGraph:
    """AllGather over every surviving participant, with arbitrary fault count.

    Preserve specialized healthy/single-fault schedules where applicable.
    Multiple independent faults use deterministic block/cycle/ear composition.
    A disconnected survivor graph is rejected; healthy nodes are never
    removed unless the caller explicitly selects corner promotion.
    ``force_general`` is useful for validating the general construction.
    """
    from allgather_algorithms.wheel_multifault import (
        DisconnectedWheelError, allgather_wheel_multifault,
    )

    if data_bits <= 0:
        raise ValueError(f"data_bits must be positive, got {data_bits}")
    info = analyze_faulted_mesh_connectivity(mesh)
    if not info.alive_nodes:
        raise ValueError("Wheel requires at least one surviving participant")
    if not info.connected:
        raise DisconnectedWheelError("Wheel surviving graph is disconnected")
    independent_edges = {
        _edge(link.src_card, link.dst_card)
        for link_id in mesh.failed_links
        if (link := mesh.get_link_info(link_id)) is not None
        and link.src_card not in mesh.failed_nodes
        and link.dst_card not in mesh.failed_nodes
    }
    fault_count = len(mesh.failed_nodes) + len(independent_edges)
    if promote_corner_fault and (fault_count > 1 or force_general):
        raise ValueError("corner promotion is a specialized single-fault policy only")
    if force_general or fault_count > 1 or len(info.alive_nodes) < 2 or min(mesh.rows, mesh.cols) < 2:
        return allgather_wheel_multifault(mesh, data_bits, start_time, order, verbose)
    try:
        graph = _allgather_wheel_specialized(
            mesh, data_bits, start_event_id, start_time, order, bypass_id,
            verbose, promote_corner_fault,
        )
        graph.wheel_mode = "specialized"
        return graph
    except (ValueError, RuntimeError) as error:
        # Some connected single-fault meshes require the general construction.
        if promote_corner_fault or not mesh.has_faults:
            raise
        graph = allgather_wheel_multifault(mesh, data_bits, start_time, order, verbose)
        graph.wheel_specialized_failure = str(error)
        if verbose:
            print(f"Wheel: general construction after specialized failure: {error}")
        return graph


def _validate_mesh_shape(mesh: Mesh2D) -> None:
    if mesh.rows < 2 or mesh.cols < 2:
        raise ValueError(
            f"Wheel rules require at least a 2x2 mesh, got "
            f"{mesh.rows}x{mesh.cols}"
        )


def _validate_complete_mesh(mesh: Mesh2D) -> None:
    _validate_mesh_shape(mesh)
    if getattr(mesh, "has_faults", False):
        raise ValueError(
            "build_wheel_structure supports complete 2D meshes only"
        )


__all__ = [
    "WheelLayer",
    "WheelSplice",
    "WheelLineToRing",
    "WheelStructure",
    "WheelSingleFaultStructure",
    "WheelTail",
    "WheelNodeFaultStructure",
    "WheelFaultConnectivity",
    "analyze_faulted_mesh_connectivity",
    "build_wheel_layers",
    "build_wheel_structure",
    "build_single_fault_wheel_structure",
    "build_single_node_wheel_structure",
    "allgather_wheel",
]
