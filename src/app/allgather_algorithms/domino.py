"""Road-streaming Domino AllGather for a complete rectangular 2D mesh.

Every source shard is split into two lossless parts. A non-center source can
inject inward and outward at the same time because dependencies track fragment
readiness rather than global phases. The innermost road distributes each
fragment to every center node, after which only missing fragments propagate
outward road by road.

All communication tasks are explicit one-hop P2Ps. Opposite directions are
independent physical resources: using ``a->b`` never creates an algorithmic
dependency on ``b->a``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import sys


file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(file_path, "../../app/"))
sys.path.insert(0, os.path.join(file_path, "../topology/"))

from mesh2d import Mesh2D  # noqa: E402
from description import TaskGraph  # noqa: E402


@dataclass(frozen=True)
class _RoadTopology:
    roads: dict[int, tuple[int, ...]]
    node_to_road: dict[int, int]
    inward_neighbors: dict[int, tuple[int, ...]]
    outward_neighbors: dict[int, tuple[int, ...]]
    center_nodes: tuple[int, ...]
    center_adjacency: dict[int, tuple[int, ...]]
    physical_edges: frozenset[tuple[int, int]]


@dataclass(frozen=True)
class _DominoEvent:
    event_id: int
    src: int
    dst: int
    source: int
    part_index: int
    chunk_id: int
    bits: int
    dependencies: tuple[int, ...]
    phase: str


def _distance_to_interval(value: int, start: int, end: int) -> int:
    if value < start:
        return start - value
    if value > end:
        return value - end
    return 0


def _build_road_topology(mesh: Mesh2D) -> _RoadTopology:
    if mesh.rows <= 0 or mesh.cols <= 0:
        raise ValueError(
            f"Domino requires positive mesh dimensions, got "
            f"{mesh.rows}x{mesh.cols}"
        )
    if getattr(mesh, "has_faults", False):
        raise ValueError(
            "Domino currently supports complete 2D meshes only"
        )

    row_start = (mesh.rows - 1) // 2
    row_end = mesh.rows // 2
    col_start = (mesh.cols - 1) // 2
    col_end = mesh.cols // 2

    roads_mutable: dict[int, list[int]] = {}
    node_to_road: dict[int, int] = {}
    for row in range(mesh.rows):
        row_distance = _distance_to_interval(row, row_start, row_end)
        for col in range(mesh.cols):
            col_distance = _distance_to_interval(col, col_start, col_end)
            node = mesh.coord_to_idx(row, col)
            road = row_distance + col_distance
            roads_mutable.setdefault(road, []).append(node)
            node_to_road[node] = road

    roads = {
        road: tuple(sorted(nodes))
        for road, nodes in sorted(roads_mutable.items())
    }
    all_nodes = tuple(sorted(node_to_road))
    center_nodes = roads[0]
    if len(center_nodes) not in (1, 2, 4):
        raise ValueError(
            f"Domino center must contain 1, 2, or 4 nodes, got "
            f"{center_nodes}"
        )

    inward_mutable: dict[int, list[int]] = {
        node: [] for node in all_nodes
    }
    outward_mutable: dict[int, list[int]] = {
        node: [] for node in all_nodes
    }
    center_mutable: dict[int, list[int]] = {
        node: [] for node in center_nodes
    }
    physical_edges: set[tuple[int, int]] = set()

    def add_physical_edge(node_a: int, node_b: int) -> None:
        physical_edges.add((node_a, node_b))
        physical_edges.add((node_b, node_a))

        road_a = node_to_road[node_a]
        road_b = node_to_road[node_b]
        if road_a == road_b == 0:
            center_mutable[node_a].append(node_b)
            center_mutable[node_b].append(node_a)
        elif road_a == road_b + 1:
            inward_mutable[node_a].append(node_b)
            outward_mutable[node_b].append(node_a)
        elif road_b == road_a + 1:
            inward_mutable[node_b].append(node_a)
            outward_mutable[node_a].append(node_b)
        elif road_a != road_b:
            raise ValueError(
                f"adjacent nodes {node_a} and {node_b} skip roads "
                f"{road_a} and {road_b}"
            )

    for row in range(mesh.rows):
        for col in range(mesh.cols):
            node = mesh.coord_to_idx(row, col)
            if col + 1 < mesh.cols:
                add_physical_edge(node, mesh.coord_to_idx(row, col + 1))
            if row + 1 < mesh.rows:
                add_physical_edge(node, mesh.coord_to_idx(row + 1, col))

    inward_neighbors = {
        node: tuple(sorted(neighbors))
        for node, neighbors in inward_mutable.items()
    }
    outward_neighbors = {
        node: tuple(sorted(neighbors))
        for node, neighbors in outward_mutable.items()
    }
    center_adjacency = {
        node: tuple(sorted(neighbors))
        for node, neighbors in center_mutable.items()
    }

    if len(center_nodes) == 2:
        for node in center_nodes:
            if len(center_adjacency[node]) != 1:
                raise ValueError(
                    f"two-node center node {node} must have one center "
                    f"neighbor, got {center_adjacency[node]}"
                )
    elif len(center_nodes) == 4:
        for node in center_nodes:
            if len(center_adjacency[node]) != 2:
                raise ValueError(
                    f"2x2 center node {node} must have two center "
                    f"neighbors, got {center_adjacency[node]}"
                )

    return _RoadTopology(
        roads=roads,
        node_to_road=node_to_road,
        inward_neighbors=inward_neighbors,
        outward_neighbors=outward_neighbors,
        center_nodes=center_nodes,
        center_adjacency=center_adjacency,
        physical_edges=frozenset(physical_edges),
    )


def _split_per_node_bits(per_node_bits: int) -> tuple[int, int]:
    return (
        math.ceil(per_node_bits / 2),
        per_node_bits // 2,
    )


def build_domino_schedule(
    mesh: Mesh2D,
    data_bits: int,
) -> list[_DominoEvent]:
    """Build Domino events before lowering them to a ``TaskGraph``."""
    if data_bits <= 0:
        raise ValueError(f"data_bits must be positive, got {data_bits}")

    topology = _build_road_topology(mesh)
    all_nodes = tuple(sorted(topology.node_to_road))
    node_count = len(all_nodes)
    per_node_bits = math.ceil(data_bits / node_count)
    part_bits = _split_per_node_bits(per_node_bits)
    active_parts = tuple(
        part_index
        for part_index, bits in enumerate(part_bits)
        if bits > 0
    )

    events: list[_DominoEvent] = []
    max_road = max(topology.roads)
    source_order = [
        source
        for road in range(max_road, -1, -1)
        for source in topology.roads[road]
    ]

    for source in source_order:
        # ready[node][part] is None for source-owned data and otherwise the
        # event that delivered this exact part to the node.
        ready: dict[int, dict[int, int | None]] = {
            node: {} for node in all_nodes
        }
        for part_index in active_parts:
            ready[source][part_index] = None

        def emit(
            src: int,
            dst: int,
            part_index: int,
            phase: str,
        ) -> int | None:
            if (src, dst) not in topology.physical_edges:
                raise ValueError(
                    f"Domino event uses non-mesh link {src}->{dst}"
                )
            if part_index not in ready[src]:
                raise ValueError(
                    f"node {src} does not own source {source} part "
                    f"{part_index}"
                )
            if part_index in ready[dst]:
                return None

            dependency = ready[src][part_index]
            dependencies = () if dependency is None else (dependency,)
            event_id = len(events)
            events.append(
                _DominoEvent(
                    event_id=event_id,
                    src=src,
                    dst=dst,
                    source=source,
                    part_index=part_index,
                    chunk_id=2 * source + part_index,
                    bits=part_bits[part_index],
                    dependencies=dependencies,
                    phase=phase,
                )
            )
            ready[dst][part_index] = event_id
            return event_id

        source_road = topology.node_to_road[source]

        # A non-center source injects through both directions immediately.
        # Reverse physical directions never share algorithmic dependencies.
        if source_road > 0:
            for dst in topology.outward_neighbors[source]:
                for part_index in active_parts:
                    emit(source, dst, part_index, "source_outward")

        center_entry: dict[int, int] = {}
        for part_index in active_parts:
            current = source
            while topology.node_to_road[current] > 0:
                neighbors = topology.inward_neighbors[current]
                if not neighbors:
                    raise ValueError(
                        f"node {current} has no inward neighbor"
                    )
                dst = neighbors[part_index % len(neighbors)]
                emit(current, dst, part_index, "inward")
                current = dst
            center_entry[part_index] = current

        entry_nodes = set(center_entry.values())
        if len(entry_nodes) != 1:
            raise ValueError(
                f"source {source} parts reached different center nodes: "
                f"{center_entry}"
            )
        entry = entry_nodes.pop()

        if len(topology.center_nodes) == 2:
            other = topology.center_adjacency[entry][0]
            for part_index in active_parts:
                emit(entry, other, part_index, "center")
        elif len(topology.center_nodes) == 4:
            neighbors = topology.center_adjacency[entry]
            opposite_candidates = (
                set(topology.center_nodes) - {entry} - set(neighbors)
            )
            if len(opposite_candidates) != 1:
                raise ValueError(
                    f"center node {entry} has no unique opposite corner"
                )
            opposite = opposite_candidates.pop()

            if active_parts == (0, 1):
                # Split A->B->D and A->C->D.
                emit(entry, neighbors[0], 0, "center_split")
                emit(entry, neighbors[1], 1, "center_split")
                emit(neighbors[0], opposite, 0, "center_split")
                emit(neighbors[1], opposite, 1, "center_split")

                # Complete B and C through independent reverse directions.
                emit(opposite, neighbors[1], 0, "center_complete")
                emit(opposite, neighbors[0], 1, "center_complete")
            else:
                # A one-bit source has only part 0; use a three-edge path that
                # still delivers the bit exactly once to every center node.
                part_index = active_parts[0]
                emit(entry, neighbors[0], part_index, "center_single")
                emit(
                    neighbors[0],
                    opposite,
                    part_index,
                    "center_single",
                )
                emit(
                    opposite,
                    neighbors[1],
                    part_index,
                    "center_single",
                )

        for center in topology.center_nodes:
            missing = set(active_parts) - ready[center].keys()
            if missing:
                raise ValueError(
                    f"center node {center} is missing source {source} "
                    f"parts {sorted(missing)}"
                )

        # Expand from the complete center one road at a time. Data already
        # present from source-outward or inward streaming is not resent.
        for road in range(1, max_road + 1):
            for dst in topology.roads[road]:
                missing_parts = [
                    part_index
                    for part_index in active_parts
                    if part_index not in ready[dst]
                ]
                parents = topology.inward_neighbors[dst]
                if missing_parts and not parents:
                    raise ValueError(
                        f"node {dst} has no inward broadcast parent"
                    )

                for part_index in missing_parts:
                    candidates = [
                        parent
                        for parent in parents
                        if part_index in ready[parent]
                    ]
                    if not candidates:
                        raise ValueError(
                            f"no ready parent can deliver source {source} "
                            f"part {part_index} to node {dst}"
                        )
                    parent = candidates[part_index % len(candidates)]
                    emit(parent, dst, part_index, "outward")

        for node in all_nodes:
            missing = set(active_parts) - ready[node].keys()
            if missing:
                raise ValueError(
                    f"node {node} is missing source {source} parts "
                    f"{sorted(missing)}"
                )

    expected_traffic = node_count * (node_count - 1) * per_node_bits
    actual_traffic = sum(event.bits for event in events)
    if actual_traffic != expected_traffic:
        raise ValueError(
            f"Domino emitted {actual_traffic} bit-hops, expected "
            f"minimum-traffic count {expected_traffic}"
        )

    return events


def allgather_domino(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """Build a complete-mesh Domino AllGather ``TaskGraph``."""
    events = build_domino_schedule(mesh, data_bits)
    graph = TaskGraph(mesh)

    for event in events:
        graph.p2p(
            event.src,
            event.dst,
            event.bits,
            path=[(event.src, event.dst)],
            bypass=False,
            deps=event.dependencies,
            name=(
                f"domino_{event.phase}_source{event.source}_"
                f"part{event.part_index}_chunk{event.chunk_id}_"
                f"{event.src}to{event.dst}"
            ),
            task_id=event.event_id,
        )

    if verbose:
        node_count = mesh.rows * mesh.cols
        per_node_bits = math.ceil(data_bits / node_count)
        part_0, part_1 = _split_per_node_bits(per_node_bits)
        print(
            f"  domino: {mesh.rows}x{mesh.cols}, "
            f"per_node={per_node_bits} bits, parts={part_0}+{part_1}, "
            f"tasks={len(graph.tasks)}, "
            f"bit_hops={sum(event.bits for event in events)}"
        )

    return graph
