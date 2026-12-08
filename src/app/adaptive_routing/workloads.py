"""Collective DAGs independent of routing; all sizes are integer bits."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path


def make_mesh(topology, bandwidth=128, latency=1):
    from topology.mesh2d import Mesh2D
    excluded = set(range(topology.rows*topology.cols))-set(topology.participants)
    return Mesh2D(topology.rows,topology.cols,latency,bandwidth,
                  failed_nodes=sorted(excluded),failed_edges=sorted(topology.failed_links))


def build(mesh, collective, method, data_bits, demands=None):
    from description import TaskGraph
    graph = TaskGraph(mesh)
    nodes = mesh.alive_card_ids()
    n = len(nodes)
    if not nodes:
        raise ValueError("no surviving participants")
    if method == "wheel_natural":
        if collective != "allgather":
            raise ValueError("wheel_natural is an AllGather method")
        from allgather_algorithms.wheel_natural import allgather_wheel_natural
        return allgather_wheel_natural(mesh,data_bits)
    if method == "water":
        if collective not in ("alltoall","alltoallv"):
            raise ValueError("water is an AllToAll/AllToAllV method")
        from alltoall_algorithms.water import alltoall_water
        return alltoall_water(mesh,data_bits,demands=demands)
    if collective == "allgather":
        shard=(data_bits+n-1)//n
        if method not in ("ring","tree","direct"):
            raise ValueError("AllGather method must be ring, tree, direct, or wheel_natural")
        for s,src in enumerate(nodes):
            if method=="direct":
                for dst in nodes:
                    if src!=dst: graph.p2p(src,dst,shard,name=f"shard_{src}")
            elif method=="ring":
                previous=None
                for k in range(1,n):
                    u,v=nodes[(s+k-1)%n],nodes[(s+k)%n]
                    previous=graph.p2p(u,v,shard,deps=() if previous is None else (previous,),name=f"shard_{src}_hop_{k}")
            else:
                # Binomial broadcast per source, with receive-before-forward DAG.
                received={0:None}
                stride=1
                while stride<n:
                    for i in range(min(stride,n-stride)):
                        deps=() if received[i] is None else (received[i],)
                        received[i+stride]=graph.p2p(nodes[(s+i)%n],nodes[(s+i+stride)%n],shard,deps=deps,name=f"shard_{src}_tree_{i+stride}")
                    stride*=2
    else:
        if method not in ("direct","pairwise"):
            raise ValueError("AllToAll method must be direct, pairwise, or water")
        if demands is None:
            pair=(data_bits+n*n-1)//(n*n)
            demands={(u,v):pair for u in nodes for v in nodes if u!=v}
        previous=[]
        for offset in range(1,n):
            current=[]
            for i,src in enumerate(nodes):
                dst=nodes[(i+offset)%n]
                bits=demands.get((src,dst),0)
                if bits:
                    current.append(graph.p2p(src,dst,bits,deps=previous if method=="pairwise" else (),name=f"pair_{src}_{dst}"))
            if method=="pairwise": previous=current or previous
    return graph


def traffic_weights(graph, flit_width=None):
    from description.tasks import P2P
    weights=defaultdict(int)
    for task in graph.tasks:
        if isinstance(task,P2P):
            volume=task.bits if flit_width is None else (task.bits+flit_width-1)//flit_width
            if task.path is None:
                weights[task.src,task.dst]+=volume
            else:
                for edge in task.path: weights[edge]+=volume
    return dict(weights)


def save_graph(graph,path):
    Path(path).write_text(json.dumps([{"type":type(t).__name__,**asdict(t),"deps":sorted(t.deps)} for t in graph.tasks],indent=2)+"\n")


def load_graph(mesh,path):
    from description import TaskGraph
    from description.tasks import P2P,Wait,Compute
    graph=TaskGraph(mesh)
    kinds={"P2P":P2P,"Wait":Wait,"Compute":Compute}
    for record in json.loads(Path(path).read_text()):
        record=dict(record)
        kind=record.pop("type")
        if kind not in kinds: raise ValueError(f"unsupported task type {kind}; expand multicast before comparison")
        record["deps"]=set(record.get("deps",[]))
        if record.get("path") is not None: record["path"]=[tuple(e) for e in record["path"]]
        task=kinds[kind](**record)
        if not isinstance(task.task_id,int) or task.task_id<0: raise ValueError("task ID must be a nonnegative integer")
        if task.start_cycle<0: raise ValueError("task release cycle must be nonnegative")
        if isinstance(task,P2P):
            if not isinstance(task.bits,int) or task.bits<=0: raise ValueError("P2P bits must be a positive integer")
            graph._check_card(task.src); graph._check_card(task.dst)
            if task.src==task.dst: raise ValueError("P2P endpoints must differ")
            if task.path is not None: graph._check_path(task.path,src=task.src,dst=task.dst)
        if isinstance(task,Wait) and task.cycles<0: raise ValueError("negative wait duration")
        if task.task_id in graph._by_id: raise ValueError("duplicate task ID")
        if not task.deps <= set(graph._by_id): raise ValueError("tasks must be topologically ordered")
        graph._add(task)
        graph._next_id=max(graph._next_id,task.task_id+1)
    return graph
