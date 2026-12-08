"""A shared, immutable fault manifest; node IDs are row * cols + col."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Topology:
    rows: int
    cols: int
    failed_nodes: frozenset[int] = frozenset()
    failed_links: frozenset[tuple[int, int]] = frozenset()
    component_policy: str = "largest"

    def __post_init__(self):
        if self.rows < 1 or self.cols < 1:
            raise ValueError("mesh dimensions must be positive")
        n = self.rows * self.cols
        nodes = frozenset(self.failed_nodes)
        edges = frozenset(tuple(sorted(e)) for e in self.failed_links)
        if any(v < 0 or v >= n for v in nodes):
            raise ValueError("failed node outside the mesh")
        for a, b in edges:
            if not (0 <= a < n and 0 <= b < n) or sum(abs(x-y) for x, y in zip(divmod(a, self.cols), divmod(b, self.cols))) != 1:
                raise ValueError(f"invalid mesh link: {a}-{b}")
        if self.component_policy not in ("largest", "strict"):
            raise ValueError("component policy must be largest or strict")
        object.__setattr__(self, "failed_nodes", nodes)
        object.__setattr__(self, "failed_links", edges)

    def full_adjacency(self):
        adj = {v: [] for v in range(self.rows*self.cols) if v not in self.failed_nodes}
        for u in adj:
            r, c = divmod(u, self.cols)
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                y, x = r+dr, c+dc
                v = y*self.cols+x
                if 0 <= y < self.rows and 0 <= x < self.cols and v in adj and tuple(sorted((u, v))) not in self.failed_links:
                    adj[u].append(v)
        return adj

    def components(self):
        adj = self.full_adjacency()
        remaining = set(adj)
        result = []
        while remaining:
            root = min(remaining)
            seen = {root}
            todo = [root]
            while todo:
                for v in adj[todo.pop()]:
                    if v not in seen:
                        seen.add(v)
                        todo.append(v)
            remaining -= seen
            result.append(tuple(sorted(seen)))
        return sorted(result, key=lambda c: (-len(c), c))

    @property
    def participants(self):
        components = self.components()
        if not components:
            raise ValueError("no surviving participants")
        if self.component_policy == "strict" and len(components) != 1:
            raise ValueError("surviving topology is disconnected")
        return components[0]

    @property
    def adjacency(self):
        all_adj = self.full_adjacency()
        return {v: all_adj[v] for v in self.participants}

    def port(self, u, v):
        # KNCube: +x, -x, +y (down in row-major diagrams), -y.
        d = v-u
        if d == 1 and u//self.cols == v//self.cols:
            return 0
        if d == -1 and u//self.cols == v//self.cols:
            return 1
        if d == self.cols:
            return 2
        if d == -self.cols:
            return 3
        raise ValueError(f"not adjacent: {u}, {v}")

    def manifest(self):
        return {"rows": self.rows, "cols": self.cols,
                "failed_nodes": sorted(self.failed_nodes),
                "failed_links": sorted(self.failed_links),
                "component_policy": self.component_policy,
                "components": self.components(), "participants": self.participants,
                "dropped_healthy_nodes": sorted(set(self.full_adjacency()) - set(self.participants))}


def distances(adj, destination):
    result = {destination: 0}
    queue = deque([destination])
    while queue:
        v = queue.popleft()
        for u in adj[v]:
            if u not in result:
                result[u] = result[v]+1
                queue.append(u)
    return result


def rectangle_faults(rows, cols, rectangle, kind):
    """Rectangle is top,left,height,width; links have both endpoints inside."""
    top, left, height, width = rectangle
    if min(top, left) < 0 or min(height, width) < 1 or top+height > rows or left+width > cols:
        raise ValueError("rectangle lies outside the mesh or is empty")
    region = {r*cols+c for r in range(top, top+height) for c in range(left, left+width)}
    if kind == "nodes":
        return region, set()
    if kind != "links":
        raise ValueError("rectangle kind must be nodes or links")
    adj = Topology(rows, cols).adjacency
    return set(), {(u, v) for u in region for v in adj[u] if u < v and v in region}
