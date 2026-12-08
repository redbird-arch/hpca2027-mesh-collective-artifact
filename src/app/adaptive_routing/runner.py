"""Run routing-only path schedules in MeshSim, or packet routing in BookSim/VCT.

python3 -m app.adaptive_routing.runner --collective allgather --routing fate \
    --mesh-rows 4 --mesh-cols 4 --method ring --data-kb 4 --output-dir output/fate
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/"app") not in sys.path: sys.path.insert(0,str(ROOT/"app"))

from .topology import Topology,rectangle_faults
from .tables import ConfigurationLimit,UnsupportedTopology
from . import fate,sfft,recovery,workloads
from alltoall_algorithms.faults import UnsupportedTopologyError as CollectiveUnsupportedTopology


def parser(default_collective=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collective",choices=("allgather","alltoall","alltoallv"),default=default_collective or "allgather")
    p.add_argument("--method",default=None,help="ring/tree/direct (AllGather), direct/pairwise (AllToAll[V]), wheel_natural/water")
    p.add_argument("--routing",choices=("fate","sfft","swap","drain","scheduled"),required=True)
    p.add_argument("--mesh-rows",type=int,required=True)
    p.add_argument("--mesh-cols",type=int,required=True)
    p.add_argument("--failed-nodes",default="")
    p.add_argument("--failed-links",default="")
    p.add_argument("--fault-rect",action="append",default=[],help="top,left,height,width; repeatable")
    p.add_argument("--region-mode",choices=("nodes","internal-links"),default="nodes")
    p.add_argument("--random-node-faults",type=int,default=0)
    p.add_argument("--random-link-faults",type=int,default=0)
    p.add_argument("--fault-seed",type=int,default=1)
    p.add_argument("--component-policy",choices=("largest","strict"),default="largest")
    sizes=p.add_mutually_exclusive_group()
    sizes.add_argument("--data-kb",type=float)
    sizes.add_argument("--data-mb",type=float)
    sizes.add_argument("--data-gb",type=float)
    sizes.add_argument("--alltoallv-csv")
    sizes.add_argument("--alltoallv-json")
    p.add_argument("--alltoallv-volume-unit",choices=("bits","bytes"),default="bits")
    p.add_argument("--tasks-json",help="Saved common TaskGraph, including explicit paths and dependencies")
    p.add_argument("--bandwidth",type=float,default=128,help="Gbps")
    p.add_argument("--frequency",type=float,default=1,help="GHz")
    p.add_argument("--latency-cycles",type=int,default=1,help="MeshSim: link latency; packet backends: router pipeline cycles")
    p.add_argument("--link-latency-cycles",type=int,default=1)
    p.add_argument("--num-vcs",type=int,default=2)
    p.add_argument("--vc-buf-size",type=int,default=8)
    p.add_argument("--packet-flits",type=int,default=8,help="Transport packet size; does not change Wheel logical chunks")
    p.add_argument("--selector",choices=("load","credit","random"),default=None,
                   help="Default: load for MeshSim path planning, credit for packet backends")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--drain-epoch",type=int,default=65536)
    p.add_argument("--drain-full-every",type=int,default=1024)
    p.add_argument("--swap-period",type=int,default=1024)
    p.add_argument("--fate-search-limit",type=int,default=100000)
    p.add_argument("--max-cycles",type=int,default=10000000)
    p.add_argument("--timeout-seconds",type=float,default=600)
    p.add_argument("--record-events",action="store_true")
    p.add_argument("--disable-recovery",action="store_true",help="SWAP/DRAIN ablation only; may deadlock")
    p.add_argument("--backend",choices=("booksim","meshsim","meshsim-vct"),default="meshsim")
    p.add_argument("--meshsim-bin",default=str(ROOT/"build/trace_demo"))
    p.add_argument("--meshsim-vct-bin",default=str(ROOT/"build/meshsim_adaptive"))
    p.add_argument("--num-threads",type=int,default=1,help="Original MeshSim engine threads")
    p.add_argument("--latency-hidden",action="store_true",help="Original MeshSim link latency overlap")
    p.add_argument("--booksim-bin",default=str(ROOT/"third_party/booksim/src/booksim"))
    p.add_argument("--output-dir",type=Path,default=ROOT/"output/adaptive_routing/run")
    p.add_argument("--only-trace",action="store_true")
    return p


def compile_table(topology,mode,demands=None,seed=1,search_limit=100000,*,routing_only=False):
    if mode=="fate": return fate.build(topology,demands,seed,search_limit)
    if mode=="sfft": return sfft.build(topology)
    if mode in ("swap","drain"):
        if not routing_only:
            return recovery.build(topology,mode)
        table=recovery.shortest_routes(topology)
        table.metadata={"algorithm":mode,"routing":"shortest surviving paths",
                        "canonical_path_policy":"swap-drain-shared-shortest",
                        "scope":"normal forwarding only; no SWAP exchanges or DRAIN rotations"}
        return table
    if mode=="scheduled":
        table=recovery.shortest_routes(topology)
        table.metadata={"algorithm":"scheduled","routing":"explicit adjacent-hop collective DAG"}
        return table
    raise ValueError(f"unknown routing {mode}")


def build_topology(args):
    from topology.mesh2d import parse_failed_nodes,parse_failed_edges
    nodes=set(parse_failed_nodes(args.failed_nodes)); links=set(parse_failed_edges(args.failed_links))
    for spec in args.fault_rect:
        rectangle=tuple(int(x) for x in spec.split(","))
        if len(rectangle)!=4: raise ValueError("rectangle requires four integers")
        ns,es=rectangle_faults(args.mesh_rows,args.mesh_cols,rectangle,"nodes" if args.region_mode=="nodes" else "links")
        nodes.update(ns); links.update(es)
    base=Topology(args.mesh_rows,args.mesh_cols)
    rng=random.Random(args.fault_seed)
    nodes.update(rng.sample(sorted(set(base.participants)-nodes),args.random_node_faults))
    physical={(u,v) for u,ns in base.adjacency.items() for v in ns if u<v}
    links.update(rng.sample(sorted(physical-{tuple(sorted(e)) for e in links}),args.random_link_faults))
    return Topology(args.mesh_rows,args.mesh_cols,frozenset(nodes),frozenset(links),args.component_policy)


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")


def run(args):
    started=time.perf_counter()
    routing_only=args.backend=="meshsim"
    if args.selector is None:
        args.selector="load" if routing_only else "credit"
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    # Reusing a directory must not leave a previous successful run's trace or
    # telemetry beside a new unsupported/prepared result. Preserve input files.
    inputs={Path(p).resolve() for p in (args.tasks_json,args.alltoallv_csv,args.alltoallv_json) if p}
    for name in ("result.json","faults.json","tasks.json","traffic.json","routing.json",
                 "routing.table","workload.trace","run.cfg","network.json","events.jsonl","simulator.log",
                 "routed_tasks.json","route_schedule.json"):
        target=out/name
        if target.resolve() not in inputs and (target.is_file() or target.is_symlink()):
            target.unlink()
    for name in ("event_trace.csv","events_detailed.csv","component_logs.csv",
                 "capacity_usage.csv","dependency_graph.dot","event_report.txt"):
        target=out/"simulation"/name
        if target.resolve() not in inputs and target.is_file():
            target.unlink()
    result={"status":"preparing","backend":"meshsim-link" if routing_only else args.backend+"-adaptive-vct","routing":args.routing,
            "collective":args.collective,"seed":args.seed,"selector":args.selector,
            "recovery_enabled":False if routing_only else not args.disable_recovery,
            "routing_scope":"routing-only" if routing_only else "packet-routing-and-recovery"}
    try:
        if args.frequency<=0 or args.bandwidth<=0: raise ValueError("bandwidth/frequency must be positive")
        if min(args.max_cycles,args.timeout_seconds)<=0:
            raise ValueError("simulation limits must be positive")
        if not 0<=args.seed<=4294967295: raise ValueError("seed must fit an unsigned 32-bit integer")
        if routing_only:
            if args.selector=="credit": raise ValueError("MeshSim has no buffer credits; use --selector load, or schedule_paths with a credit_provider")
            if args.latency_cycles<0 or args.num_threads<1: raise ValueError("MeshSim needs nonnegative latency and positive thread count")
        else:
            if args.selector=="load": raise ValueError("packet backends use --selector credit or random")
            if min(args.packet_flits,args.vc_buf_size,args.num_vcs,args.latency_cycles,args.link_latency_cycles)<1:
                raise ValueError("packet/buffer/VC and latency parameters must be positive")
            if args.packet_flits>args.vc_buf_size: raise ValueError("VCT requires packet-flits <= vc-buf-size")
            if min(args.drain_epoch,args.drain_full_every,args.swap_period)<=0:
                raise ValueError("recovery intervals must be positive")
            bound=2*(5*args.num_vcs+args.latency_cycles+args.link_latency_cycles)+args.packet_flits
            if args.routing=="swap" and args.swap_period<bound:
                raise ValueError(f"swap-period must be at least {bound} (paper livelock bound)")
            if args.routing=="sfft" and args.num_vcs!=2: raise ValueError("SF-FT needs exactly two channel classes")
        topology=build_topology(args)
        manifest=topology.manifest(); write_json(out/"faults.json",manifest)
        result["topology"]=manifest
        width=round(args.bandwidth/args.frequency)
        if width<1 and not routing_only: raise ValueError("link width rounds to zero")
        mesh=workloads.make_mesh(topology,args.bandwidth,args.latency_cycles/args.frequency)
        collective=args.collective
        demands=None
        data_kb=args.data_gb*1024*1024 if args.data_gb is not None else args.data_mb*1024 if args.data_mb is not None else args.data_kb if args.data_kb is not None else 4
        data_bits=round(data_kb*8192)
        if args.alltoallv_csv or args.alltoallv_json:
            if collective=="allgather": raise ValueError("AllToAllV demand file used with AllGather")
            from alltoall_algorithms.alltoallv import load_demands,prepare_demands
            prepared=prepare_demands(mesh,load_demands(matrix_csv=args.alltoallv_csv,demands_json=args.alltoallv_json),volume_scale_bits=8 if args.alltoallv_volume_unit=="bytes" else 1,allow_empty=True)
            demands=prepared.bits; collective="alltoallv"; data_bits=prepared.routed_total_bits
            result["demand_accounting"]={k:getattr(prepared,k) for k in ("input_total_bits","routed_total_bits","dropped_local_bits","dropped_unavailable_bits")}
        elif collective=="alltoallv" and not args.tasks_json: raise ValueError("AllToAllV requires a CSV or JSON demand file")
        if data_bits<=0 and demands is None: raise ValueError("data size must be positive")
        method=args.method or ("ring" if collective=="allgather" else "direct")
        method={"mpiring":"ring","mpipairwise":"pairwise"}.get(method,method)
        result.update(collective=collective,method=method,requested_data_bits=data_bits)
        t=time.perf_counter()
        graph=workloads.load_graph(mesh,args.tasks_json) if args.tasks_json else workloads.build(mesh,collective,method,data_bits,demands)
        result["collective_planning_seconds"]=time.perf_counter()-t
        from description.tasks import P2P
        live=set(topology.participants)
        for task in graph.tasks:
            if isinstance(task,P2P):
                if task.src not in live or task.dst not in live: raise ValueError("task uses an unavailable participant")
                if task.path is not None and any(v not in topology.adjacency.get(u,()) for u,v in task.path):
                    raise ValueError("task path uses a failed/non-mesh edge")
                if args.routing=="scheduled" and task.path is None and task.dst not in topology.adjacency[task.src]:
                    raise ValueError("scheduled requires explicit paths or adjacent-hop tasks")
        workloads.save_graph(graph,out/"tasks.json")
        weights=workloads.traffic_weights(graph)
        write_json(out/"traffic.json",[{"src":u,"dst":v,"bits":bits} for (u,v),bits in sorted(weights.items())])
        result["traffic_sha256"]=hashlib.sha256((out/"traffic.json").read_bytes()).hexdigest()
        result["tasks_sha256"]=hashlib.sha256((out/"tasks.json").read_bytes()).hexdigest()
        result["logical_tasks"]=len(graph.tasks)
        n=len(topology.participants)
        result["delivered_bits"]=None if args.tasks_json else ((data_bits+n-1)//n*n*(n-1) if collective=="allgather" else sum(demands.values()) if demands is not None else (data_bits+n*n-1)//(n*n)*n*(n-1))
        if hasattr(graph,"wheel_bandwidth"):
            result["wheel_logical_chunks_per_source"]=graph.wheel_bandwidth.chunks_per_source
            result["wheel_certificate_scope"]="original Wheel schedule model" if routing_only else "original Wheel schedule model; not an adaptive VCT optimality claim"
        result["logical_send_bits"]=sum(weights.values())
        result["has_explicit_paths"]=any(isinstance(t,P2P) and t.path is not None for t in graph.tasks)
        t=time.perf_counter()
        table=compile_table(topology,args.routing,workloads.traffic_weights(graph,None if routing_only else width),args.seed,args.fate_search_limit,routing_only=routing_only)
        table.metadata["traffic_weight_unit"]="bits" if routing_only else "flits"
        result["routing_setup_seconds"]=time.perf_counter()-t
        table.write(topology,out/"routing.table"); write_json(out/"routing.json",table.metadata)
        result["routing_details"]=table.metadata
        if args.backend == "meshsim":
            from .meshsim import execute
            execute(args,graph,mesh,topology,table,result,out)
        elif args.backend == "meshsim-vct":
            from .meshsim_vct import execute
            execute(args,graph,mesh,width,result,out)
        else:
            from description.lower_booksim import write_trace,lower_tasks
            write_trace(graph.tasks,mesh,out/"workload.trace",flit_width=width,topology="mesh",multicast_in_network=False,max_packet_flits=args.packet_flits,online_routing=True)
            packets=lower_tasks(graph.tasks,mesh,flit_width=width,topology="mesh",multicast_in_network=False,max_packet_flits=args.packet_flits,online_routing=True)
            result["transport_messages"]=len(packets)
            result["transport_packets"]=sum(-(-p.size//args.packet_flits) for p in packets if not p.dst.startswith("WAIT"))
            result["transport_injected_flits"]=sum(p.size for p in packets if not p.dst.startswith("WAIT"))
            from description.config import booksim_config
            cfg=booksim_config(ROOT/"input/cfg/booksim/mesh_default.cfg",out,"run.cfg",
                topology="mesh",k_sizes=[args.mesh_cols,args.mesh_rows],n=2,router="adaptive_vct",
                routing_function="dor",routing_delay=1,multicast_enabled=0,injection_ports=1,
                num_vcs=args.num_vcs,vc_buf_size=args.vc_buf_size,wait_for_tail_credit=1,
                channel_width=width,sim_type="trace",trace_file=str(out/"workload.trace"),
                seed=args.seed,adaptive_algorithm=args.routing,adaptive_selector=args.selector,
                adaptive_table=str(out/"routing.table"),adaptive_stats=str(out/"network.json"),
                adaptive_events=str(out/"events.jsonl") if args.record_events else "none",
                adaptive_packet_flits=args.packet_flits,adaptive_router_latency=args.latency_cycles,
                adaptive_link_latency=args.link_latency_cycles,adaptive_epoch=args.drain_epoch,
                adaptive_full_every=args.drain_full_every,adaptive_swap_period=args.swap_period,
                adaptive_max_cycles=args.max_cycles,adaptive_recovery=not args.disable_recovery,sim_power=0)
            result["resources"]={"flit_bits":width,"vcs_per_input":args.num_vcs,"flits_per_vc":args.vc_buf_size,
                "packet_flits":args.packet_flits,"router_cycles":args.latency_cycles,"link_cycles":args.link_latency_cycles,
                "NI_ports":1,"frequency_GHz":args.frequency,"drain_epoch":args.drain_epoch,
                "drain_full_every":args.drain_full_every,"swap_period_requested":args.swap_period,
                "swap_period_effective":max(args.packet_flits+3*args.link_latency_cycles+3,(args.swap_period+args.mesh_rows*args.mesh_cols-1)//(args.mesh_rows*args.mesh_cols))*args.mesh_rows*args.mesh_cols}
            result["config"]=str(cfg)
            result["status"]="prepared"
            if not args.only_trace and not packets:
                result.update(status="complete", makespan_cycles=0, makespan_ns=0,
                              delivered_Gbps=0, simulator_wall_seconds=0,
                              simulation_skipped_reason="empty communication DAG",
                              network={"routers":[],"cycles":0})
            elif not args.only_trace:
                t=time.perf_counter()
                with (out/"simulator.log").open("w") as log:
                    process=subprocess.run([str(Path(args.booksim_bin).resolve()),str(cfg)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout_seconds)
                result["simulator_wall_seconds"]=time.perf_counter()-t
                log=(out/"simulator.log").read_text()
                match=re.search(r"Trace completion time = (\d+) cycles",log)
                retired=re.search(r"Events retired:\s+(\d+)",log)
                if process.returncode not in (0,255) or not match:
                    result["status"]="timeout" if "cycle limit reached" in log else "simulation_error"
                    result["error"]=log[-2000:]
                elif packets and (not retired or int(retired[1])!=len(packets)):
                    result["status"]="simulation_error"; result["error"]="not every trace event retired"
                else:
                    cycles=int(match[1]); result.update(status="complete",makespan_cycles=cycles,makespan_ns=cycles/args.frequency)
                    result["delivered_Gbps"]=None if result["delivered_bits"] is None else result["delivered_bits"]*args.frequency/cycles if cycles else 0
                    for key,pattern in (("average_packet_latency_cycles",r"Packet latency average = ([\d.eE+-]+)"),("average_hops",r"Hops average = ([\d.eE+-]+)")):
                        m=re.search(pattern,log)
                        if m: result[key]=float(m[1])
                if (out/"network.json").exists(): result["network"]=json.loads((out/"network.json").read_text())
    except ConfigurationLimit as error:
        result.update(status="configuration_limit",error=str(error))
    except (UnsupportedTopology,CollectiveUnsupportedTopology) as error:
        result.update(status="unsupported",error=str(error))
    except subprocess.TimeoutExpired:
        result.update(status="timeout",error="wall-clock timeout; no claim of proven deadlock")
    except (ValueError,OSError) as error:
        result.update(status="invalid",error=str(error))
    result["total_wall_seconds"]=time.perf_counter()-started
    write_json(out/"result.json",result)
    return result


def main(argv=None,default_collective=None):
    args=parser(default_collective).parse_args(argv)
    result=run(args)
    print(json.dumps({k:result[k] for k in ("status","routing","collective","method","makespan_cycles","error") if k in result}))
    print(f"Results: {args.output_dir.resolve()/'result.json'}")
    return 0 if result["status"] in ("prepared","complete") else 2


if __name__=="__main__":
    raise SystemExit(main())
