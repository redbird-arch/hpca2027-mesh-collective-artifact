"""
MeshSim Mesh Topology Helper

This module provides a Python class for working with 2D mesh topologies,
matching the MeshSim C++ Mesh2DTopology component ID layout.
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Tuple, Optional, Dict


class Direction(Enum):
    """Direction in 2D mesh."""
    NORTH = 0
    SOUTH = 1
    WEST = 2
    EAST = 3


@dataclass
class Link:
    """Represents a link in the mesh."""
    link_id: int
    src_card: int
    dst_card: int
    src_coord: Tuple[int, int]  # (row, col)
    dst_coord: Tuple[int, int]  # (row, col)
    direction: Direction

    def __hash__(self) -> int:
        return hash(self.link_id)


class Mesh2D:
    """
    2D Mesh topology helper class.

    Component ID layout (matching MeshSim C++ backend):
    - Cards: 0 to (rows * cols - 1), row-major order
    - Links: (rows * cols) to end, bidirectional between neighbors
    - Compute resources: after links, grouped by card
    - Memory nodes: after compute resources, grouped by card

    Example (2x3 mesh):
        Cards:
            [0] [1] [2]
            [3] [4] [5]

        Links (bidirectional):
            0 <-> 1 (links 6, 7)
            1 <-> 2 (links 8, 9)
            3 <-> 4 (links 10, 11)
            4 <-> 5 (links 12, 13)
            0 <-> 3 (links 14, 15)
            1 <-> 4 (links 16, 17)
            2 <-> 5 (links 18, 19)
    """

    @classmethod
    def from_config(cls, cfg_path: str) -> "Mesh2D":
        """
        Create Mesh2D from a .cfg file.

        Args:
            cfg_path: Path to the configuration file

        Returns:
            Mesh2D instance with rows/cols and link parameters from config
        """
        config = {}
        with open(cfg_path, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip comments and empty lines
                if not line or line.startswith('#'):
                    continue
                if '=' in line:
                    key, value = line.split('=', 1)
                    config[key.strip()] = value.strip()

        rows = int(config.get('mesh_rows', 2))
        cols = int(config.get('mesh_cols', 2))
        link_latency = float(config.get('link_latency', 1.0))
        link_bandwidth = float(config.get('link_bandwidth', 1024.0))
        latency_hidden_str = config.get('latency_hidden', 'false').lower()
        latency_hidden = latency_hidden_str in ('true', '1', 'yes')
        compute_resources_per_card = int(config.get('compute_resources_per_card', 1))
        memory_nodes_per_card = int(config.get('memory_nodes_per_card', 1))
        failed_nodes = parse_failed_nodes(config.get('failed_nodes', ''))
        failed_edges = parse_failed_edges(config.get('failed_edges', ''))

        return cls(
            rows,
            cols,
            link_latency,
            link_bandwidth,
            latency_hidden,
            compute_resources_per_card,
            memory_nodes_per_card,
            failed_nodes=failed_nodes,
            failed_edges=failed_edges,
        )

    def __init__(
        self,
        rows: int,
        cols: int,
        link_latency: float = 1.0,
        link_bandwidth: float = 1024.0,
        latency_hidden: bool = False,
        compute_resources_per_card: int = 1,
        memory_nodes_per_card: int = 1,
        failed_nodes: Optional[Iterable[int]] = None,
        failed_edges: Optional[Iterable[Tuple[int, int]]] = None,
    ):
        """
        Initialize mesh topology.

        Args:
            rows: Number of rows
            cols: Number of columns
            link_latency: Link latency in nanoseconds (default 1.0)
            link_bandwidth: Link bandwidth in Gbps (default 1024.0)
            latency_hidden: Whether latency hiding is enabled (default False)
            failed_nodes: Card IDs that are unavailable. A failed node holds no
                shard, routes nothing, and all of its incident links are
                treated as failed (induced). The full ID layout is preserved
                (failures only mark components dead) so link/card IDs still
                match the MeshSim C++ backend.
            failed_edges: Undirected card pairs ``(a, b)`` whose physical link
                is cut. Both directed links a->b and b->a are marked failed.
        """
        self.rows = rows
        self.cols = cols
        self.num_cards = rows * cols
        self.link_latency = link_latency
        self.link_bandwidth = link_bandwidth
        self.latency_hidden = latency_hidden
        self.compute_resources_per_card = compute_resources_per_card
        self.memory_nodes_per_card = memory_nodes_per_card

        self.diameter = (rows - 1) + (cols - 1)

        # Build link mapping
        self._links: Dict[int, Link] = {}
        self._link_by_endpoints: Dict[Tuple[int, int], int] = {}  # (src, dst) -> link_id
        self._link_by_coord_dir: Dict[Tuple[int, int, Direction], int] = {}  # (row, col, dir) -> link_id

        self._build_links()
        self._init_faults(failed_nodes, failed_edges)
        self.compute_resource_base = self.num_cards + self.num_links
        self.memory_node_base = (
            self.compute_resource_base
            + self.num_cards * self.compute_resources_per_card
        )
        self.num_compute_resources = self.num_cards * self.compute_resources_per_card
        self.num_memory_nodes = self.num_cards * self.memory_nodes_per_card

    def _build_links(self) -> None:
        """Build link ID mapping matching MeshSim C++ layout.

        C++ creates links per-cell in order: EAST, WEST, SOUTH, NORTH.
        We must match this exact order for link IDs to align.
        """
        link_id = self.num_cards  # Links start after cards

        # Per-cell link creation (matching C++ mesh2d.hpp order)
        for r in range(self.rows):
            for c in range(self.cols):
                src_idx = self.coord_to_idx(r, c)

                # EAST link (to right neighbor) - created first
                if c + 1 < self.cols:
                    dst_idx = self.coord_to_idx(r, c + 1)

                    # EAST link (src -> dst)
                    self._links[link_id] = Link(
                        link_id=link_id,
                        src_card=src_idx,
                        dst_card=dst_idx,
                        src_coord=(r, c),
                        dst_coord=(r, c + 1),
                        direction=Direction.EAST
                    )
                    self._link_by_endpoints[(src_idx, dst_idx)] = link_id
                    self._link_by_coord_dir[(r, c, Direction.EAST)] = link_id
                    link_id += 1

                    # WEST link (dst -> src)
                    self._links[link_id] = Link(
                        link_id=link_id,
                        src_card=dst_idx,
                        dst_card=src_idx,
                        src_coord=(r, c + 1),
                        dst_coord=(r, c),
                        direction=Direction.WEST
                    )
                    self._link_by_endpoints[(dst_idx, src_idx)] = link_id
                    self._link_by_coord_dir[(r, c + 1, Direction.WEST)] = link_id
                    link_id += 1

                # SOUTH link (to bottom neighbor) - created second
                if r + 1 < self.rows:
                    dst_idx = self.coord_to_idx(r + 1, c)

                    # SOUTH link (src -> dst)
                    self._links[link_id] = Link(
                        link_id=link_id,
                        src_card=src_idx,
                        dst_card=dst_idx,
                        src_coord=(r, c),
                        dst_coord=(r + 1, c),
                        direction=Direction.SOUTH
                    )
                    self._link_by_endpoints[(src_idx, dst_idx)] = link_id
                    self._link_by_coord_dir[(r, c, Direction.SOUTH)] = link_id
                    link_id += 1

                    # NORTH link (dst -> src)
                    self._links[link_id] = Link(
                        link_id=link_id,
                        src_card=dst_idx,
                        dst_card=src_idx,
                        src_coord=(r + 1, c),
                        dst_coord=(r, c),
                        direction=Direction.NORTH
                    )
                    self._link_by_endpoints[(dst_idx, src_idx)] = link_id
                    self._link_by_coord_dir[(r + 1, c, Direction.NORTH)] = link_id
                    link_id += 1

        self.num_links = link_id - self.num_cards

    # ============================================================
    # Fault Model
    # ============================================================

    def _init_faults(
        self,
        failed_nodes: Optional[Iterable[int]],
        failed_edges: Optional[Iterable[Tuple[int, int]]],
    ) -> None:
        """Resolve the fault specification into failed-node/link ID sets.

        Failures only mark components dead; the ID layout built by
        ``_build_links`` is left untouched so IDs stay aligned with the MeshSim
        C++ backend. A failed node induces failure of all its incident links.
        """
        self.failed_nodes: set = set()
        for node in (failed_nodes or ()):
            if not self.is_valid_idx(node):
                raise ValueError(f"failed_nodes: invalid card id {node}")
            self.failed_nodes.add(node)

        self.failed_links: set = set()  # directed link IDs

        # Explicit edge cuts: fail both directed links of the pair.
        for a, b in (failed_edges or ()):
            if not (self.is_valid_idx(a) and self.is_valid_idx(b)):
                raise ValueError(f"failed_edges: invalid card pair ({a}, {b})")
            matched = False
            for s, d in ((a, b), (b, a)):
                lid = self._link_by_endpoints.get((s, d))
                if lid is not None:
                    self.failed_links.add(lid)
                    matched = True
            if not matched:
                raise ValueError(
                    f"failed_edges: ({a}, {b}) is not an adjacent mesh edge"
                )

        # Induced: every directed link touching a failed node is failed.
        if self.failed_nodes:
            for lid, link in self._links.items():
                if link.src_card in self.failed_nodes or link.dst_card in self.failed_nodes:
                    self.failed_links.add(lid)

    @property
    def has_faults(self) -> bool:
        return bool(self.failed_nodes) or bool(self.failed_links)

    def is_alive(self, card: int) -> bool:
        """True if the card exists and has not failed."""
        return self.is_valid_idx(card) and card not in self.failed_nodes

    def is_link_alive(self, link_id: int) -> bool:
        """True if the link exists and has not failed."""
        return link_id in self._links and link_id not in self.failed_links

    def alive_card_ids(self) -> List[int]:
        """Card IDs that have not failed, ascending."""
        if not self.failed_nodes:
            return list(range(self.num_cards))
        return [c for c in range(self.num_cards) if c not in self.failed_nodes]

    def alive_links(self) -> List[Link]:
        """Link objects that are alive (link up and both endpoints alive)."""
        return [
            link for lid, link in self._links.items()
            if lid not in self.failed_links
        ]

    def alive_link_ids(self) -> List[int]:
        """Link IDs that are alive."""
        return [lid for lid in self._links if lid not in self.failed_links]

    def is_connected(self) -> bool:
        """True if the surviving subgraph (alive cards + alive links) is
        connected. AllGather is only well-defined when this holds."""
        alive = self.alive_card_ids()
        if len(alive) <= 1:
            return True
        adj: Dict[int, List[int]] = {c: [] for c in alive}
        for link in self.alive_links():
            if link.src_card in adj and link.dst_card in adj:
                adj[link.src_card].append(link.dst_card)
        start = alive[0]
        seen = {start}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return len(seen) == len(alive)

    # ============================================================
    # Card/Node Methods
    # ============================================================

    @property
    def card_ids(self) -> List[int]:
        """Get all card IDs."""
        return list(range(self.num_cards))

    @property
    def node_ids(self) -> List[int]:
        """Alias for card_ids."""
        return self.card_ids

    def coord_to_idx(self, row: int, col: int) -> int:
        """Convert (row, col) to flat index."""
        return row * self.cols + col

    def idx_to_coord(self, idx: int) -> Tuple[int, int]:
        """Convert flat index to (row, col)."""
        return (idx // self.cols, idx % self.cols)

    def idx_to_row(self, idx: int) -> int:
        """Get row from flat index."""
        return idx // self.cols

    def idx_to_col(self, idx: int) -> int:
        """Get column from flat index."""
        return idx % self.cols

    def is_valid_idx(self, idx: int) -> bool:
        """Check if flat index is valid."""
        return 0 <= idx < self.num_cards

    def is_valid_coord(self, row: int, col: int) -> bool:
        """Check if coordinate is valid."""
        return 0 <= row < self.rows and 0 <= col < self.cols

    def get_card(self, row: int, col: int) -> int:
        """Get card ID at position."""
        return self.coord_to_idx(row, col)

    def compute_resource(self, card: int, slot: int = 0) -> int:
        """Get compute-resource ID for card and local slot."""
        if not self.is_valid_idx(card):
            raise ValueError(f"invalid card id {card}")
        if not 0 <= slot < self.compute_resources_per_card:
            raise ValueError(f"invalid compute resource slot {slot}")
        return self.compute_resource_base + card * self.compute_resources_per_card + slot

    def memory_node(self, card: int, slot: int = 0) -> int:
        """Get memory-node ID for card and local slot."""
        if not self.is_valid_idx(card):
            raise ValueError(f"invalid card id {card}")
        if not 0 <= slot < self.memory_nodes_per_card:
            raise ValueError(f"invalid memory node slot {slot}")
        return self.memory_node_base + card * self.memory_nodes_per_card + slot

    @property
    def compute_resource_ids(self) -> List[int]:
        """Get all compute-resource IDs."""
        return list(range(self.compute_resource_base, self.compute_resource_base + self.num_compute_resources))

    @property
    def memory_node_ids(self) -> List[int]:
        """Get all memory-node IDs."""
        return list(range(self.memory_node_base, self.memory_node_base + self.num_memory_nodes))

    def get_all_coords(self) -> List[Tuple[int, int]]:
        """Get all (row, col) coordinates."""
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    # ============================================================
    # Link Methods
    # ============================================================

    @property
    def link_ids(self) -> List[int]:
        """Get all link IDs."""
        return list(self._links.keys())

    @property
    def links(self) -> List[Link]:
        """Get all Link objects."""
        return list(self._links.values())

    def get_link(self, src_idx: int, dst_idx: int) -> Optional[int]:
        """Get link ID between two adjacent cards (None if absent or failed)."""
        lid = self._link_by_endpoints.get((src_idx, dst_idx))
        if lid is not None and lid in self.failed_links:
            return None
        return lid

    def get_link_by_coord(self, row: int, col: int, direction: Direction) -> Optional[int]:
        """Get link ID from position and direction."""
        return self._link_by_coord_dir.get((row, col, direction))

    def get_link_info(self, link_id: int) -> Optional[Link]:
        """Get Link object by ID."""
        return self._links.get(link_id)

    def has_link(self, row: int, col: int, direction: Direction) -> bool:
        """Check if link exists from position in direction."""
        return (row, col, direction) in self._link_by_coord_dir

    def get_link_endpoints(self, link_id: int) -> Optional[Tuple[int, int]]:
        """Get (src_card, dst_card) for a link."""
        link = self._links.get(link_id)
        if link:
            return (link.src_card, link.dst_card)
        return None

    # ============================================================
    # Neighbor Methods
    # ============================================================

    def get_neighbor(self, row: int, col: int, direction: Direction) -> Optional[Tuple[int, int]]:
        """Get neighbor coordinate in direction, or None if out of bounds."""
        dr, dc = {
            Direction.NORTH: (-1, 0),
            Direction.SOUTH: (1, 0),
            Direction.WEST: (0, -1),
            Direction.EAST: (0, 1),
        }[direction]

        nr, nc = row + dr, col + dc
        if self.is_valid_coord(nr, nc):
            return (nr, nc)
        return None

    def get_neighbor_idx(self, idx: int, direction: Direction) -> Optional[int]:
        """Get neighbor index in direction, or None if out of bounds."""
        row, col = self.idx_to_coord(idx)
        neighbor = self.get_neighbor(row, col, direction)
        if neighbor:
            return self.coord_to_idx(*neighbor)
        return None

    def get_neighbors(self, row: int, col: int) -> List[Tuple[int, int]]:
        """Get all valid neighbor coordinates."""
        neighbors = []
        for direction in Direction:
            n = self.get_neighbor(row, col, direction)
            if n:
                neighbors.append(n)
        return neighbors

    def get_neighbor_count(self, row: int, col: int) -> int:
        """Get number of neighbors (2 for corner, 3 for edge, 4 for interior)."""
        return len(self.get_neighbors(row, col))

    def are_neighbors(self, idx1: int, idx2: int) -> bool:
        """Check if two cards are adjacent via an alive link."""
        lid = self._link_by_endpoints.get((idx1, idx2))
        if lid is None:
            return False
        return lid not in self.failed_links

    # ============================================================
    # Distance & Position Methods
    # ============================================================

    def manhattan_distance(self, r1: int, c1: int, r2: int, c2: int) -> int:
        """Calculate Manhattan distance between two positions."""
        return abs(r1 - r2) + abs(c1 - c2)

    def manhattan_distance_by_idx(self, idx1: int, idx2: int) -> int:
        """Calculate Manhattan distance between two card indices."""
        r1, c1 = self.idx_to_coord(idx1)
        r2, c2 = self.idx_to_coord(idx2)
        return self.manhattan_distance(r1, c1, r2, c2)

    def weighted_manhattan_distance_by_idx(
        self,
        src_idx: int,
        dst_idx: int,
        link_usage: Dict[int, int],
        routing: str = "XY"
    ) -> int:
        """
        Calculate weighted distance based on link contention.

        Sums the usage count for each link in the path. Paths through
        heavily congested links get higher weighted distance.

        Args:
            src_idx: Source card index
            dst_idx: Destination card index
            link_usage: Dict mapping link_id -> usage count
            routing: Routing algorithm ("XY" or "YX")

        Returns:
            Sum of link_usage[link_id] for each link in the path
        """
        if routing.upper() == "XY":
            path = self.xy_route(src_idx, dst_idx)
        elif routing.upper() == "YX":
            path = self.yx_route(src_idx, dst_idx)
        else:
            raise ValueError(f"Unsupported routing: {routing}")

        return sum(link_usage.get(link_id, 1) for link_id in path)

    def is_edge(self, row: int, col: int) -> bool:
        """Check if position is on the boundary."""
        return row == 0 or row == self.rows - 1 or col == 0 or col == self.cols - 1

    def is_corner(self, row: int, col: int) -> bool:
        """Check if position is a corner."""
        return (row in (0, self.rows - 1)) and (col in (0, self.cols - 1))

    # ============================================================
    # Routing Methods
    # ============================================================

    def xy_route(self, src_idx: int, dst_idx: int) -> List[int]:
        """
        Get XY routing path (link IDs) from source to destination.
        Routes horizontally (X/column) first, then vertically (Y/row).

        Returns:
            List of link IDs forming the path
        """
        if src_idx == dst_idx:
            return []

        path = []
        sr, sc = self.idx_to_coord(src_idx)
        dr, dc = self.idx_to_coord(dst_idx)

        # Horizontal first (X direction)
        while sc != dc:
            direction = Direction.EAST if dc > sc else Direction.WEST
            link_id = self.get_link_by_coord(sr, sc, direction)
            if link_id is not None:
                path.append(link_id)
            sc += 1 if dc > sc else -1

        # Vertical second (Y direction)
        while sr != dr:
            direction = Direction.SOUTH if dr > sr else Direction.NORTH
            link_id = self.get_link_by_coord(sr, sc, direction)
            if link_id is not None:
                path.append(link_id)
            sr += 1 if dr > sr else -1

        return path

    def yx_route(self, src_idx: int, dst_idx: int) -> List[int]:
        """
        Get YX routing path (link IDs) from source to destination.
        Routes vertically (Y/row) first, then horizontally (X/column).

        Returns:
            List of link IDs forming the path
        """
        if src_idx == dst_idx:
            return []

        path = []
        sr, sc = self.idx_to_coord(src_idx)
        dr, dc = self.idx_to_coord(dst_idx)

        # Vertical first (Y direction)
        while sr != dr:
            direction = Direction.SOUTH if dr > sr else Direction.NORTH
            link_id = self.get_link_by_coord(sr, sc, direction)
            if link_id is not None:
                path.append(link_id)
            sr += 1 if dr > sr else -1

        # Horizontal second (X direction)
        while sc != dc:
            direction = Direction.EAST if dc > sc else Direction.WEST
            link_id = self.get_link_by_coord(sr, sc, direction)
            if link_id is not None:
                path.append(link_id)
            sc += 1 if dc > sc else -1

        return path

    # ============================================================
    # Display Methods
    # ============================================================

    def __repr__(self) -> str:
        return f"Mesh2D(rows={self.rows}, cols={self.cols}, cards={self.num_cards}, links={self.num_links})"

    def print_topology(self) -> None:
        """Print ASCII representation of the mesh topology."""
        print(f"Mesh2D Topology: {self.rows}x{self.cols}")
        print(f"Cards: 0-{self.num_cards - 1}")
        print(f"Links: {self.num_cards}-{self.num_cards + self.num_links - 1}")
        print()

        for r in range(self.rows):
            # Card row
            row_str = ""
            for c in range(self.cols):
                card_id = self.coord_to_idx(r, c)
                row_str += f"[{card_id:2d}]"
                if c < self.cols - 1:
                    east_link = self.get_link_by_coord(r, c, Direction.EAST)
                    west_link = self.get_link_by_coord(r, c + 1, Direction.WEST)
                    row_str += f"<{east_link}/{west_link}>"
            print(row_str)

            # Vertical links row
            if r < self.rows - 1:
                link_str = ""
                for c in range(self.cols):
                    south_link = self.get_link_by_coord(r, c, Direction.SOUTH)
                    north_link = self.get_link_by_coord(r + 1, c, Direction.NORTH)
                    link_str += f" {south_link}/{north_link} "
                    if c < self.cols - 1:
                        link_str += "       "
                print(link_str)

    def get_topology_string(self) -> str:
        """Get ASCII representation as string."""
        import io
        import sys
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        self.print_topology()
        sys.stdout = old_stdout
        return buffer.getvalue()


# ============================================================
# Utility Functions
# ============================================================

def opposite_direction(direction: Direction) -> Direction:
    """Get opposite direction."""
    return {
        Direction.NORTH: Direction.SOUTH,
        Direction.SOUTH: Direction.NORTH,
        Direction.WEST: Direction.EAST,
        Direction.EAST: Direction.WEST,
    }[direction]


def parse_failed_nodes(spec: str) -> List[int]:
    """Parse a failed-node spec like ``"4,7,12"`` into a list of card IDs."""
    if not spec:
        return []
    return [int(tok) for tok in spec.replace(';', ',').split(',') if tok.strip()]


def parse_failed_edges(spec: str) -> List[Tuple[int, int]]:
    """Parse a failed-edge spec like ``"0-1,5-6"`` into card pairs.

    Each edge is two card IDs joined by ``-``; edges are comma/semicolon
    separated. Each pair denotes a bidirectional physical link cut.
    """
    if not spec:
        return []
    edges: List[Tuple[int, int]] = []
    for tok in spec.replace(';', ',').split(','):
        tok = tok.strip()
        if not tok:
            continue
        a, _, b = tok.partition('-')
        edges.append((int(a), int(b)))
    return edges


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    # Create a 4x4 mesh
    mesh = Mesh2D(4, 4)

    print("=== Mesh2D Example ===")
    print(mesh)
    print()

    # Print topology
    mesh.print_topology()
    print()

    # Card operations
    print("=== Card Operations ===")
    print(f"All card IDs: {mesh.card_ids}")
    print(f"Card at (1, 2): {mesh.get_card(1, 2)}")
    print(f"Coord of card 6: {mesh.idx_to_coord(6)}")
    print()

    # Link operations
    print("=== Link Operations ===")
    print(f"Total links: {mesh.num_links}")
    print(f"Link from card 0 to card 1: {mesh.get_link(0, 1)}")
    print(f"Link from card 1 to card 0: {mesh.get_link(1, 0)}")
    link_info = mesh.get_link_info(mesh.get_link(0, 1))
    print(f"Link info: {link_info}")
    print()

    # Neighbor operations
    print("=== Neighbor Operations ===")
    print(f"Neighbors of (1, 1): {mesh.get_neighbors(1, 1)}")
    print(f"Neighbor count at corner (0, 0): {mesh.get_neighbor_count(0, 0)}")
    print(f"Neighbor count at edge (0, 1): {mesh.get_neighbor_count(0, 1)}")
    print(f"Neighbor count at center (1, 1): {mesh.get_neighbor_count(1, 1)}")
    print()

    # Routing
    print("=== Routing ===")
    src, dst = 0, 15  # Corner to corner
    xy_path = mesh.xy_route(src, dst)
    yx_path = mesh.yx_route(src, dst)
    print(f"XY route from {src} to {dst}: {xy_path}")
    print(f"YX route from {src} to {dst}: {yx_path}")
    print(f"Manhattan distance: {mesh.manhattan_distance_by_idx(src, dst)}")
