"""Grid connectivity from edge unions and fixed-turn face walks.

There is no breadth/depth-first search here. A face walk follows the unique
successor of a directed grid edge, including bridges and repeated vertices.
"""
from __future__ import annotations

from collections import defaultdict


class EdgeUnion:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        root = item
        while root != self.parent[root]:
            root = self.parent[root]
        while item != root:
            following = self.parent[item]
            self.parent[item] = root
            item = following
        return root

    def merge(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def edge_components(nodes, edges):
    """Label connected components by merging endpoints of every live edge."""
    union = EdgeUnion(nodes)
    for a, b in edges:
        union.merge(a, b)
    groups = defaultdict(list)
    for node in sorted(union.parent):
        groups[union.find(node)].append(node)
    return tuple(sorted((tuple(v) for v in groups.values()), key=lambda c: (-len(c), c)))


def face_walks(nodes, edges, cols):
    """Return all boundary walks; the closing vertex is implicit.

    Unlike seed-cycle enumeration, do not discard nonsimple boundaries:
    both sides of a bridge and repeated articulation vertices are useful.
    Disconnected components may contribute separate outer boundary walks.
    """
    adjacency = {n: [] for n in nodes}
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)

    def direction(a, b):
        ra, ca = divmod(a, cols)
        rb, cb = divmod(b, cols)
        return {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}[rb - ra, cb - ca]

    successor = {}
    for b, neighbors in adjacency.items():
        around = sorted(neighbors, key=lambda a: direction(b, a))
        for i, a in enumerate(around):
            successor[a, b] = (b, around[i - 1])
    visited = set()
    walks = []
    for initial in sorted(successor):
        if initial in visited:
            continue
        current, walk = initial, []
        while current not in visited:
            visited.add(current)
            walk.append(current[0])
            current = successor[current]
        if current != initial:
            raise RuntimeError('face successor permutation failed to close')
        walks.append(tuple(walk))
    return tuple(walks)


def geometric_blocks(nodes, edges, cols):
    """Group edges of facial cycles into vertex-biconnected blocks.

    Split repeated-vertex boundary walks into simple cycles. Union edges
    within each cycle; cycles sharing an edge belong to the same block.
    Facial cycles generate the plane graph's cycle space, so the resulting
    groups are its cycle-matroid components: cyclic blocks and singleton
    bridges. A two-edge out-and-back excursion is not a cycle.
    """
    union = EdgeUnion(edges)
    for walk in face_walks(nodes, edges, cols):
        chain, positions = [], {}
        for node in (*walk, walk[0]):
            if node in positions:
                offset = positions[node]
                cycle = chain[offset:]
                if len(cycle) >= 3:
                    links = [tuple(sorted((a, b))) for a, b in zip(cycle, (*cycle[1:], node))]
                    for link in links[1:]:
                        union.merge(links[0], link)
                for removed in chain[offset + 1:]:
                    del positions[removed]
                del chain[offset + 1:]
            else:
                positions[node] = len(chain)
                chain.append(node)
    groups = defaultdict(list)
    for edge in sorted(edges):
        groups[union.find(edge)].append(edge)
    return tuple(sorted(tuple(group) for group in groups.values()))


def boundary_connector(nodes, edges, support, cols):
    """Extract an ear from a face segment between distinct support vertices.

    Remove support-to-support edges. In the plane embedding, the connected
    existing support lies in one face of each uncovered component. Its
    attachment contacts therefore share that boundary. Biconnectivity gives
    at least two distinct contacts. Walking between consecutive contacts and
    erasing closed excursions yields a simple open ear, with no path search.
    """
    remaining = tuple(e for e in edges if not set(e) <= support)
    candidates = []
    for walk in face_walks(nodes, remaining, cols):
        contacts = [i for i, node in enumerate(walk) if node in support]
        if not contacts:
            continue
        for i, start in enumerate(contacts):
            end = contacts[(i + 1) % len(contacts)]
            if end <= start:
                end += len(walk)
            raw = [walk[j % len(walk)] for j in range(start, end + 1)]
            if raw[0] == raw[-1] or len(raw) < 3:
                continue
            path, positions = [], {}
            for node in raw:
                if node in positions:
                    offset = positions[node]
                    for removed in path[offset + 1:]:
                        del positions[removed]
                    del path[offset + 1:]
                else:
                    positions[node] = len(path)
                    path.append(node)
            path = min(tuple(path), tuple(reversed(path)))
            if len(path) >= 3:
                candidates.append(path)
    if not candidates:
        raise RuntimeError('cyclic block has uncovered vertices but no boundary ear')
    return min(candidates, key=lambda p: (-len(p), p))
