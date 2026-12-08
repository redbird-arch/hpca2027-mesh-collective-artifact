"""SF-FT (ICCE-Taiwan 2024), Figures 1--3.

Two channel classes, strict lexicographic rank growth, and full reachability.
Link removal and clipped mesh-boundary rings are explicit mesh extensions.
No extra healthy participant is silently discarded to construct a rectangle.
"""
from __future__ import annotations

from .tables import UnsupportedTopology, acyclic, channel_routes


def regions(topology):
    boxes = [(*divmod(v, topology.cols), *divmod(v, topology.cols)) for v in sorted(topology.failed_nodes)]
    # Merge overlapping/touching interiors until rectangular closure stabilizes.
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            if changed:
                break
            for j in range(i+1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] <= b[2]+1 and b[0] <= a[2]+1 and a[1] <= b[3]+1 and b[1] <= a[3]+1:
                    boxes[i] = (min(a[0],b[0]), min(a[1],b[1]), max(a[2],b[2]), max(a[3],b[3]))
                    boxes.pop(j)
                    changed = True
                    break
    return sorted(boxes)


def channel_ranks(topology):
    adj = topology.adjacency
    boxes = regions(topology)
    unused = {r*topology.cols+c for top,left,bottom,right in boxes for r in range(top,bottom+1) for c in range(left,right+1)} & set(adj)
    if unused:
        raise UnsupportedTopology(f"SF-FT rectangular closure would exclude healthy participants {sorted(unused)}; use a separately matched participant experiment")
    ranks = {}
    kinds = {}
    n = max(topology.rows, topology.cols)
    for u in adj:
        row, x = divmod(u, topology.cols)
        y = topology.rows-1-row  # paper coordinates increase northward
        for v in adj[u]:
            p = topology.port(u,v)
            ordinary = {0:(3,y,0,x), 1:(3,y,0,n-x), 2:(1,n-x,1,n-y), 3:(3,y,1,y)}[p]
            for vc in (0,1):
                ranks[u,v,vc] = ordinary
                kinds[u,v,vc] = "ordinary"
    extensions = []
    if topology.failed_links:
        extensions.append("failed directed channel pairs removed before reachability")
    for top,left,bottom,right in boxes:
        rt, rl, rb, rr = top-1,left-1,bottom+1,right+1
        yl = topology.rows-1-rb
        if rt < 0 or rl < 0 or rb >= topology.rows or rr >= topology.cols:
            extensions.append("mesh boundary clips a faulty ring; reachability verified explicitly")
        for u in adj:
            row,x = divmod(u,topology.cols)
            y = topology.rows-1-row
            for v in adj[u]:
                vr,vx = divmod(v,topology.cols)
                p = topology.port(u,v)
                is_r = ((row==rb and vr==rb and rl <= vx < x <= rr) or
                        (x==rl and vx==rl and rt <= vr < row <= rb) or
                        (row==rt and vr==rt and rl <= x < vx <= rr) or
                        (x==rr and vx==rr and rt <= row < vr <= rb))
                is_l = ((row==rt and vr==rt and rl <= vx < x <= rr) or
                        (x==rl and vx==rl and rt <= row < vr <= rb))
                assignments = []
                if is_r:
                    assignments.append((0, {0:(3,yl,2,x),1:(3,yl,0,n-x),2:(3,yl,3,n-y),3:(3,yl,1,y)}[p], "R"))
                if is_l:
                    # Figure 2b points WEST, not east as in some descriptions.
                    assignments.append((1, {1:(1,n-x,2,n-x),2:(1,n-x,1,n-y)}[p], "L"))
                for vc,rank,kind in assignments:
                    if kinds[u,v,vc] != "ordinary" and ranks[u,v,vc] != rank:
                        raise UnsupportedTopology(f"SF-FT overlapping faulty rings assign conflicting ranks on {(u,v,vc)}")
                    ranks[u,v,vc], kinds[u,v,vc] = rank,kind
    return ranks, boxes, sorted(set(extensions))


def build(topology):
    ranks, boxes, extensions = channel_ranks(topology)
    channels = dict(enumerate(sorted(ranks)))
    outgoing = {v: [] for v in topology.participants}
    for s,(u,v,vc) in channels.items():
        outgoing[u].append(s)
    successors = {s: [t for t in outgoing[v] if ranks[channels[t]] > ranks[u,v,vc]]
                  for s,(u,v,vc) in channels.items()}
    assert acyclic(successors)
    # All reachable increasing-rank choices remain adaptive, including detours.
    table = channel_routes(topology, channels, successors, minimal=False)
    table.metadata = {"algorithm":"sfft", "regions":boxes, "unused_healthy_nodes":[],
                      "extensions":extensions, "all_pairs_reachable":True,
                      "channel_dependency_acyclic":True,
                      "congestion_selector":"available whole-packet credits (not specified in the short paper)",
                      "channel_ranks":[[s,*channels[s],*ranks[channels[s]]] for s in channels]}
    return table
