"""FATE, NOCS 2015, Sections 4--5: traffic-aware bidirectional turn placement.

The paper's enabling rules prune a backtracking search. Every result is checked
against the *global* channel-dependency graph and all-pair reachability; local
face rules alone are not a deadlock proof on meshes containing faults.
"""
from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations
import random

from .tables import ConfigurationLimit, UnsupportedTopology, acyclic, channel_routes


def turn(a, b, c):
    return min(a, c), b, max(a, c)


class Fate:
    def __init__(self, topology, demands=None, seed=1, search_limit=100000):
        self.topology = topology
        self.adj = topology.adjacency
        self.channels = {i: (u, v, -1) for i, (u, v) in enumerate((u, v) for u in self.adj for v in self.adj[u])}
        self.edge_id = {(u, v): i for i, (u, v, _) in self.channels.items()}
        self.turns = {turn(a, b, c) for b in self.adj for a, c in combinations(self.adj[b], 2) if self.corner(a, b, c)}
        self.faces = self.face_turns()
        self.demands = demands if demands is not None else {(u, v): 1 for u in self.adj for v in self.adj if u != v}
        if any(u not in self.adj or v not in self.adj or w < 0 for (u, v), w in self.demands.items()):
            raise ValueError("FATE traffic weights must be nonnegative and use surviving participants")
        self.rng = random.Random(seed)
        self.search_limit = search_limit
        self.visits = 0
        self.backtracks = 0
        self.restarts = 0
        self.rule_counts = [0]*5
        self.history = set()
        self.decisions = []
        self.by_node = defaultdict(set)
        for t in self.turns:
            self.by_node[t[1]].add(t)
        self.related = {t: self.related_turns(t) for t in self.turns}

    def xy(self, v):
        r, c = divmod(v, self.topology.cols)
        return c, r

    def corner(self, a, b, c):
        ax, ay = self.xy(a)
        bx, by = self.xy(b)
        cx, cy = self.xy(c)
        return (ax-bx)*(cy-by) != (ay-by)*(cx-bx)

    def face_turns(self):
        """Planar half-edge walks merge square faces across failed edges."""
        # Bridges make face walks traverse dangling branches out and back.
        # Such excursions are not channel-dependency cycles (U-turns are
        # forbidden). Remove bridge darts from the embedding, not from routes.
        discovered, low, parent, bridges = {}, {}, {}, set()
        for root in self.adj:
            if root in discovered:
                continue
            discovered[root] = low[root] = len(discovered)
            parent[root] = None
            stack = [(root, iter(self.adj[root]))]
            while stack:
                u, neighbors = stack[-1]
                v = next(neighbors, None)
                if v is None:
                    stack.pop()
                    par = parent[u]
                    if par is not None:
                        low[par] = min(low[par], low[u])
                        if low[u] > discovered[par]:
                            bridges.add(tuple(sorted((u, par))))
                elif v != parent[u]:
                    if v in discovered:
                        low[u] = min(low[u], discovered[v])
                    else:
                        parent[v] = u
                        discovered[v] = low[v] = len(discovered)
                        stack.append((v, iter(self.adj[v])))
        # Clockwise order in screen coordinates: E,S,W,N.
        rank = {0: 0, 2: 1, 1: 2, 3: 3}
        order = {u: sorted((v for v in ns if tuple(sorted((u,v))) not in bridges),
                          key=lambda v: rank[self.topology.port(u, v)]) for u, ns in self.adj.items()}
        seen, faces = set(), []
        for u in order:
            for v in order[u]:
                if (u, v) in seen:
                    continue
                walk, a, b = [], u, v
                while (a, b) not in seen:
                    seen.add((a, b))
                    walk.append(a)
                    ns = order[b]
                    c = ns[(ns.index(a)-1) % len(ns)]
                    a, b = b, c
                area = sum(self.xy(a)[0]*self.xy(b)[1]-self.xy(a)[1]*self.xy(b)[0] for a, b in zip(walk, walk[1:]+walk[:1]))
                if area <= 0:
                    continue
                corners = {turn(walk[i-1], b, walk[(i+1) % len(walk)]) for i, b in enumerate(walk)
                           if walk[i-1] != walk[(i+1) % len(walk)] and self.corner(walk[i-1], b, walk[(i+1) % len(walk)])}
                if corners:
                    faces.append((tuple(walk), frozenset(corners)))
        return faces

    def related_turns(self, t):
        a, b, c = t
        result = set()
        bx, by = self.xy(b)
        # Rule 3: other endpoint, opposite side of each link.
        for neighbor, other in ((a, c), (c, a)):
            nx, ny = self.xy(neighbor)
            ox, oy = self.xy(other)
            side = (nx-bx)*(oy-by)-(ny-by)*(ox-bx)
            for d in self.adj[neighbor]:
                dx, dy = self.xy(d)
                if side*((nx-bx)*(dy-by)-(ny-by)*(dx-bx)) < 0:
                    result.add(turn(b, neighbor, d))
        return result & self.turns

    def successors(self, disabled, enabled=None):
        result = {}
        for s, (a, b, _) in self.channels.items():
            result[s] = [self.edge_id[b, c] for c in self.adj[b] if c != a and turn(a, b, c) not in disabled
                         and (enabled is None or not self.corner(a, b, c) or turn(a, b, c) in enabled)]
        return result

    def enable_rules(self, disabled, enabled, chosen, owner=None):
        enabled = set(enabled)
        additions = [set() for _ in range(5)]
        # Rule 1: assign a mutual turn to one face, not both (Section 4.1).
        assigned = [self.faces[owner]] if owner is not None else [f for f in self.faces if chosen in f[1]]
        if assigned:
            additions[0] |= set(min(assigned, key=lambda f: (len(f[0]), f[0]))[1])-disabled
        additions[1] |= self.by_node[chosen[1]]-{chosen}
        additions[2] |= self.related[chosen]
        for s in additions[:3]:
            enabled |= s
        # Rule 4: only intact unit-square faces and adjacent intact faces.
        changed = True
        unit = [f for f in self.faces if len(f[0]) == 4]
        while changed:
            changed = False
            for walk, corners in unit:
                undecided = corners-enabled-disabled
                if corners & disabled or len(undecided) != 2:
                    continue
                t, q = sorted(undecided)
                tedges = {tuple(sorted((t[0], t[1]))), tuple(sorted((t[1], t[2])))}
                qedges = {tuple(sorted((q[0], q[1]))), tuple(sorted((q[1], q[2])))}
                common = tedges & qedges
                for a, b in common:
                    if not any(a in w and b in w and cs != corners for w, cs in unit):
                        continue
                    extra = (self.related[t] | self.related[q])-corners
                    if extra-enabled:
                        additions[3] |= extra
                        enabled |= extra
                        changed = True
        # Rule 5: opposite outside corners of intact rectangular cycles,
        # including rectangles larger than one cell (Figure 3b).
        a, b, c = chosen
        bx, by = self.xy(b)
        ax, ay = self.xy(a)
        cx, cy = self.xy(c)
        dx = (ax-bx)+(cx-bx)
        dy = (ay-by)+(cy-by)
        for d in self.adj:
            x, y = self.xy(d)
            if (x-bx)*dx >= 0 or (y-by)*dy >= 0:
                continue
            left, right = sorted((x, bx))
            top, bottom = sorted((y, by))
            perimeter = [(yy*self.topology.cols+xx, yy*self.topology.cols+xx+1) for yy in (top, bottom) for xx in range(left, right)]
            perimeter += [(yy*self.topology.cols+xx, (yy+1)*self.topology.cols+xx) for xx in (left, right) for yy in range(top, bottom)]
            if not all(v in self.adj.get(u, ()) for u, v in perimeter):
                continue
            outside = [v for v in self.adj[d] if (self.xy(v)[0]-x)*dx < 0 or (self.xy(v)[1]-y)*dy < 0]
            for e, f in combinations(outside, 2):
                if self.corner(e, d, f):
                    additions[4].add(turn(e, d, f))
        enabled |= additions[4]
        for i, s in enumerate(additions):
            self.rule_counts[i] += len(s)
        return frozenset(enabled)

    def loads(self, disabled):
        """Section 5.1: shortest legal path-prefix diversity per hop, weighted
        by each demand; input load divided among permissible output channels."""
        succ = self.successors(disabled)
        reverse = {s: [] for s in succ}
        for s, ts in succ.items():
            for t in ts:
                reverse[t].append(s)
        by_dst = defaultdict(list)
        for (src, dst), weight in self.demands.items():
            if src != dst and weight:
                by_dst[dst].append((src, weight))
        links, turns = defaultdict(float), defaultdict(float)
        for dst, traffic in by_dst.items():
            dist = {s: 0 for s, (_, v, _) in self.channels.items() if v == dst}
            queue = deque(dist)
            while queue:
                s = queue.popleft()
                for t in reverse[s]:
                    if t not in dist:
                        dist[t] = dist[s]+1
                        queue.append(t)
            for src, weight in traffic:
                starts = [self.edge_id[src, v] for v in self.adj[src] if self.edge_id[src, v] in dist]
                if not starts:
                    return None
                shortest = min(dist[s] for s in starts)
                layer = {s: 1 for s in starts if dist[s] == shortest}
                for _ in range(shortest+1):
                    total = sum(layer.values())
                    nxt = defaultdict(int)
                    for s, count in layer.items():
                        load = weight*count/total
                        a, b, _ = self.channels[s]
                        links[a, b] += load
                        options = [t for t in succ[s] if dist.get(t, -100) == dist[s]-1] if b != dst else []
                        for t in options:
                            c = self.channels[t][1]
                            turns[turn(a, b, c)] += load/len(options)
                            nxt[t] += count
                    layer = nxt
        return links, turns

    def search(self, disabled=frozenset(), enabled=frozenset(), resolved=frozenset()):
        self.visits += 1
        if self.visits > self.search_limit:
            raise ConfigurationLimit(f"FATE search budget exceeded ({self.search_limit} states)")
        key = disabled, enabled, resolved
        if key in self.history or disabled & enabled:
            return None
        self.history.add(key)
        if not acyclic(self.successors(disabled, enabled)):
            return None
        try:
            current = channel_routes(self.topology, self.channels, self.successors(disabled))
        except UnsupportedTopology:
            return None
        if acyclic(self.successors(disabled)):
            return disabled, current
        load = self.loads(disabled)
        if load is None:
            return None
        links, weights = load
        undecided = self.turns-disabled-enabled
        unresolved = [i for i,f in enumerate(self.faces) if i not in resolved and f[1] & undecided]
        owner = None
        if unresolved:
            owner = max(unresolved, key=lambda i: (sum(weights[t] for t in self.faces[i][1]), tuple(-x for x in self.faces[i][0])))
            face = self.faces[owner]
            candidates = face[1] & undecided
            walk = face[0]
            scored_links = {e for a,b in zip(walk,walk[1:]+walk[:1]) for e in ((a,b),(b,a))}
        else:
            candidates = undecided
            scored_links = set(links)
        scored = []
        for t in sorted(candidates):
            new_load = self.loads(disabled | {t})
            if new_load is not None:
                scored.append((max((new_load[0][e] for e in scored_links), default=0), self.rng.random(), t))
        for _, _, t in sorted(scored):
            new_enabled = self.enable_rules(disabled | {t}, enabled, t, owner)
            self.decisions.append(t)
            result = self.search(disabled | {t}, new_enabled, resolved | ({owner} if owner is not None else set()))
            if result is not None:
                return result
            self.decisions.pop()
            self.backtracks += 1
            if self.backtracks and self.backtracks % 1000 == 0:
                # Figure 6 / Section 5.3 random restart; never silently switch
                # to another routing algorithm when FATE cannot configure.
                raise _Restart()
        return None

    def build(self):
        while True:
            try:
                result = self.search()
                break
            except _Restart:
                self.restarts += 1
                self.history.clear()
                self.decisions.clear()
        if result is None:
            raise UnsupportedTopology("FATE enabling-rule search exhausted without a connected, acyclic configuration")
        disabled, table = result
        table.metadata = {"algorithm": "fate", "disabled_turns": sorted(disabled),
                          "decisions": list(self.decisions), "faces": [w for w, _ in self.faces],
                          "search_states": self.visits, "backtracks": self.backtracks,
                          "random_restarts": self.restarts, "rule_enable_counts": self.rule_counts,
                          "all_pairs_reachable": True, "channel_dependency_acyclic": True,
                          "tie_break": "seeded", "load_estimator": "per-hop shortest legal prefix diversity"}
        return table


class _Restart(Exception):
    pass


def build(topology, demands=None, seed=1, search_limit=100000):
    return Fate(topology, demands, seed, search_limit).build()
