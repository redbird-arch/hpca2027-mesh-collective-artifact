"""Common channel-state reachability compiler, independent of simulated load."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path


class UnsupportedTopology(ValueError):
    """The published restrictions cannot serve the requested participant set."""


class ConfigurationLimit(RuntimeError):
    """A configuration search exhausted its budget; feasibility is unknown."""


@dataclass
class RoutingTable:
    # key=(router, previous channel state, destination)
    # candidate=(next router, next channel state, required VC; -1 means any)
    routes: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    drain_cycle: list = field(default_factory=list)

    def write(self, topology, path):
        lines = ["ADAPTIVE_V1", f"N {topology.rows*topology.cols}"]
        for u, neighbors in topology.adjacency.items():
            for v in neighbors:
                lines.append(f"E {u} {v}")
        for (u, state, dst), options in sorted(self.routes.items()):
            for v, next_state, vc in options:
                lines.append(f"R {u} {state} {dst} {topology.port(u, v)} {next_state} {vc}")
        if self.drain_cycle:
            for (a, b), (_, c) in zip(self.drain_cycle, self.drain_cycle[1:]+self.drain_cycle[:1]):
                lines.append(f"D {b} {topology.port(b, a)} {topology.port(b, c)}")
        Path(path).write_text("\n".join(lines)+"\n")


def channel_routes(topology, channels, successors, *, minimal=True):
    """Compile legal channel paths. All-pair reachability is mandatory.

    channels[state]=(source,destination,VC). Exact channel states prevent the
    incorrect (router,destination)-only memoization in the supplied SF-FT demo.
    """
    incoming = {v: [] for v in topology.participants}
    outgoing = {v: [] for v in topology.participants}
    reverse = {s: [] for s in channels}
    for s, (u, v, _) in channels.items():
        incoming[v].append(s)
        outgoing[u].append(s)
    for s, options in successors.items():
        for t in options:
            reverse[t].append(s)
    table = RoutingTable()
    unreachable = []
    for dst in topology.participants:
        distance = {s: 0 for s in incoming[dst]}
        queue = deque(distance)
        while queue:
            s = queue.popleft()
            for t in reverse[s]:
                if t not in distance:
                    distance[t] = distance[s]+1
                    queue.append(t)
        for u in topology.participants:
            if u == dst:
                continue
            for state in [-1]+incoming[u]:
                options = outgoing[u] if state == -1 else successors[state]
                viable = [t for t in options if t in distance]
                if not viable:
                    if state == -1:
                        unreachable.append((u, dst))
                    continue
                best = min(distance[t] for t in viable)
                table.routes[u, state, dst] = [
                    (channels[t][1], t, channels[t][2]) for t in viable
                    if not minimal or distance[t] == best]
    if unreachable:
        raise UnsupportedTopology(f"routing restrictions disconnect {len(unreachable)} ordered pairs; first: {unreachable[:8]}")
    return table


def acyclic(successors):
    indegree = {s: 0 for s in successors}
    for options in successors.values():
        for t in options:
            indegree[t] += 1
    queue = deque(s for s, d in indegree.items() if d == 0)
    count = 0
    while queue:
        s = queue.popleft()
        count += 1
        for t in successors[s]:
            indegree[t] -= 1
            if indegree[t] == 0:
                queue.append(t)
    return count == len(successors)
