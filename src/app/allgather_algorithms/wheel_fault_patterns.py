"""Rectangular fault patterns and explicit Wheel participant selection."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from allgather_algorithms.wheel_multifault import DisconnectedWheelError, _live_graph
from allgather_algorithms.wheel_geometry import edge_components


class NoWheelParticipantsError(ValueError):
    """No healthy node remains to participate in the collective."""


@dataclass(frozen=True)
class WheelParticipants:
    policy: str
    physical_failed_nodes: tuple[int, ...]
    physical_failed_edges: tuple[tuple[int, int], ...]
    excluded_nodes: tuple[int, ...]
    participants: tuple[int, ...]
    components: tuple[tuple[int, ...], ...]


def bfs_components(nodes, adjacency):
    """Components ordered by decreasing size, then lexicographic node IDs."""
    remaining = set(nodes)
    components = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        found = [start]
        queue = deque([start])
        while queue:
            for neighbor in adjacency[queue.popleft()]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    found.append(neighbor)
                    queue.append(neighbor)
        components.append(tuple(sorted(found)))
    return tuple(sorted(components, key=lambda c: (-len(c), c)))


def select_wheel_participants(mesh, policy="largest"):
    """Return a separate execution mesh, keeping physical faults in metadata.

    Its unavailable nodes include excluded healthy components. Node/link IDs
    and mesh geometry are unchanged; the caller's physical mesh is untouched.
    The API payload is the total over the selected participants.
    """
    if policy not in ("largest", "strict"):
        raise ValueError("component policy must be 'largest' or 'strict'")
    previous = getattr(mesh, "wheel_selection", None)
    if previous is not None and previous.policy == policy:
        return mesh, previous
    physical = getattr(mesh, "wheel_physical_mesh", mesh)
    if not physical.alive_card_ids():
        raise NoWheelParticipantsError("Wheel has no surviving participants")
    nodes, edges, _ = _live_graph(physical)
    components = edge_components(nodes, edges)
    if policy == "strict" and len(components) > 1:
        raise DisconnectedWheelError("Wheel surviving graph is disconnected under strict policy")
    participants = components[0]
    excluded = tuple(sorted(set(nodes) - set(participants)))
    physical_edges = tuple(sorted({
        tuple(sorted((link.src_card, link.dst_card)))
        for link_id in physical.failed_links
        if (link := physical.get_link_info(link_id)) is not None
        and link.src_card not in physical.failed_nodes
        and link.dst_card not in physical.failed_nodes
    }))
    selection = WheelParticipants(policy, tuple(sorted(physical.failed_nodes)),
                                  physical_edges, excluded, participants, components)
    execution = type(physical)(
        physical.rows, physical.cols, link_latency=physical.link_latency,
        link_bandwidth=physical.link_bandwidth, latency_hidden=physical.latency_hidden,
        compute_resources_per_card=physical.compute_resources_per_card,
        memory_nodes_per_card=physical.memory_nodes_per_card,
        failed_nodes=set(physical.failed_nodes) | set(excluded), failed_edges=physical_edges,
    )
    execution.wheel_selection = selection
    execution.wheel_physical_mesh = physical
    return execution, selection


def rectangle_faults(rows, cols, rectangle, mode="nodes"):
    """Expand (top row, left column, height, width), with zero-based origins.

    nodes: fail every contained node (Mesh2D removes all incident links).
    internal-links: fail exactly links with both endpoints in the rectangle.
    """
    if mode not in ("nodes", "internal-links"):
        raise ValueError("rectangle mode must be 'nodes' or 'internal-links'")
    if len(rectangle) != 4 or any(type(v) is not int for v in rectangle):
        raise ValueError("rectangle requires four integers: row,col,height,width")
    top, left, height, width = rectangle
    if (top < 0 or left < 0 or height <= 0 or width <= 0
            or top + height > rows or left + width > cols):
        raise ValueError(f"rectangle {tuple(rectangle)} is outside the {rows}x{cols} mesh")
    nodes = {r * cols + c for r in range(top, top + height)
             for c in range(left, left + width)}
    if mode == "nodes":
        return tuple(sorted(nodes)), ()
    edges = []
    for node in sorted(nodes):
        r, c = divmod(node, cols)
        if c + 1 < left + width:
            edges.append((node, node + 1))
        if r + 1 < top + height:
            edges.append((node, node + cols))
    return (), tuple(sorted(edges))


def parse_fault_rectangle(value):
    try:
        parts = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise ValueError("rectangle requires row,col,height,width") from error
    if len(parts) != 4:
        raise ValueError("rectangle requires row,col,height,width")
    return parts
