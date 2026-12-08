"""Offline routes for SWAP (MICRO 2019) and DRAIN (HPCA 2020)."""
from .tables import RoutingTable
from .topology import distances


def shortest_routes(topology):
    table = RoutingTable()
    adj = topology.adjacency
    for dst in adj:
        hops = distances(adj, dst)
        for u in adj:
            if u != dst:
                table.routes[u, -1, dst] = [(v, -1, -1) for v in adj[u] if hops[v] == hops[u]-1]
    return table


def drain_cycle(topology):
    """Euler tour of bidirectional physical links = cycle through CDG vertices.

    This is an explicitly documented replacement for the paper's exponential
    elementary-cycle search. The resulting required turn-table invariant is
    identical: every directed physical link appears exactly once, U-turns legal.
    """
    adj = {u: list(reversed(sorted(v))) for u, v in topology.adjacency.items()}
    stack = [min(adj)]
    walk = []
    while stack:
        u = stack[-1]
        if adj[u]:
            stack.append(adj[u].pop())
        else:
            walk.append(stack.pop())
    walk.reverse()
    cycle = list(zip(walk, walk[1:]))
    expected = {(u, v) for u, ns in topology.adjacency.items() for v in ns}
    if set(cycle) != expected or len(cycle) != len(expected):
        raise AssertionError("DRAIN tour does not cover each directed link once")
    return cycle


def build(topology, mode):
    table = shortest_routes(topology)
    table.metadata = {"algorithm": mode, "normal_routes": "shortest surviving paths",
                      "recovery": "synchronized adjacent packet exchange" if mode == "swap" else "escape VC rotation"}
    if mode == "drain":
        table.drain_cycle = drain_cycle(topology)
        table.metadata["cycle_builder"] = "Euler tour (equivalent turn-table invariant; differs from paper search)"
    return table
