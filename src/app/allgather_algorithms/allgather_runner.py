"""
AllGather Runner
================

Runs AllGather collective communication algorithms on a 2D mesh topology
and drives either the MeshSim discrete-event simulator or BookSim2 cycle-
accurate NoC simulator.

Traces, BookSim cfgs, and logs are stored locally under
    app/allgather_algorithms/{traces,cfg,logs}

Available Methods
-----------------
  mpiring      — 1D logical unidirectional ring (MPI-style), emitted through
                 app.description TaskGraph route-mode P2P tasks.
  twodring     — 2D bidirectional ring. Splits data into XY and YX halves;
                 phase 1 row/col ring, phase 2 col/row ring, emitted through
                 app.description TaskGraph route-mode P2P tasks.
  multitree    — N spanning trees with alternating round-robin construction.
                 Each tree carries ceil(data/N) bits, emitted through
                 TaskGraph explicit one-hop P2P tasks.
  tidalmesh    — 2D tidal (bidirectional) line within each dimension.
                 Order offsets prevent contention between phases. Emitted
                 through TaskGraph explicit one-hop P2P tasks.
  tacos        — External TACOS synthesiser (third_party/tacos/). Generates
                 near-optimal per-hop schedules (--collectives-count,
                 --num-runs), emitted through TaskGraph explicit one-hop
                 P2P tasks.
  teccl        — External TE-CCL MILP solver; per-hop flows emitted through
                 TaskGraph explicit one-hop P2P tasks.
  ringbiodd    — Hamiltonian-cycle bidirectional ring. Even mesh: all N nodes.
                 Odd mesh: exclude one node, K=N-1 ring nodes, and relay the
                 excluded node through neighbors. Emitted through TaskGraph
                 explicit one-hop P2P tasks.
  fourlines    — 4 zigzag Hamiltonian paths (2 row-first + 2 col-first).
                 Proportional data split x/y = (R-1)/(C-1).
                 Prefix-suffix greedy scheduling for optimal BN-link packing.
                 Emitted through TaskGraph explicit one-hop P2P tasks.
  bald         — Load-aware Dijkstra multicast tree allocation. One tree per
                 source, followed by dependency-aware link scheduling.
                 Emitted through TaskGraph explicit one-hop P2P tasks.
  wheel        — Concentric rectangular rings with square splice.
                 Cycle layers form a root ring; a final point/line is one
                 two-port path attached to that ring.
                 Emitted through TaskGraph explicit one-hop P2P tasks.
  domino       — Manhattan-distance roads funnel one/two shard fragments to
                 the central node set as dependency-linked one-hop tasks. All
                 nodes inject together; each arriving part streams immediately
                 through 1x1, pair, or split 2x2 center and domain flows.
  direct       — Lossless, dependency-free XY/YX half multicasts per source.
                 Use --direct-xy-only for the original full-shard XY mode.
                 Longer broadcasts are generated first.
  wave         — Formula-based 2D mesh AllGather (allgather_stream).
                 Two classes A(XY) / B(YX) with asymmetric chunk counts.
                 Zero-gap interleaving. Makespan = (m-1)(n-1)(mn-1) slots.
                 Emitted through TaskGraph explicit one-hop P2P tasks.

Unified Link Parameters
-----------------------
  --bandwidth      (Gbps)  Physical link bandwidth (default: 1024.0)
  --frequency      (GHz)   Clock frequency (default: 1.0)
  --latency-cycles          Per-hop router latency in cycles (default: 1)

  Mapping to backends:
    MeshSim     link_bandwidth = bandwidth (Gbps)
             link_latency   = latency_cycles / frequency (ns)
    BookSim  channel_width  = bandwidth / frequency (bits/cycle)
             routing_delay  = latency_cycles

Optimal Boundary (MeshSim)
-----------------------
  For an RxC mesh (N = R*C) with total AllGather data D bits:
    per_node  = ceil(D / N)
    t_half    = ceil(ceil(per_node / 2) / bandwidth) + latency
    optimal   = (N - 1) * t_half

  The wheel algorithm matches this bound exactly on square meshes.

Examples
--------
  # Basic AllGather with mpiring on 4x4, 64 KB, MeshSim backend
  python app/allgather_algorithms/allgather_runner.py \
      --method mpiring --mesh-rows 4 --mesh-cols 4 --data-kb 64

  # Bidirectional 2D ring on 3x3, 256 KB, BookSim2
  python app/allgather_algorithms/allgather_runner.py \
      --method twodring --mesh-rows 3 --mesh-cols 3 --data-kb 256 \
      --backend booksim

  # Wheel algorithm on 5x5, custom link params
  python app/allgather_algorithms/allgather_runner.py \
      --method wheel --mesh-rows 5 --mesh-cols 5 --data-kb 128 \
      --bandwidth 512 --frequency 2.0 --latency-cycles 2

  # TACOS synthesiser with tuning parameters
  python app/allgather_algorithms/allgather_runner.py \
      --method tacos --mesh-rows 4 --mesh-cols 4 --data-kb 256 \
      --collectives-count 4 --num-runs 10

  # BookSim2 with custom injection ports and binary path
  python app/allgather_algorithms/allgather_runner.py \
      --method multitree --mesh-rows 4 --mesh-cols 4 --data-kb 64 \
      --backend booksim --injection-ports 8 \
      --booksim-bin third_party/booksim/src/booksim

  # Rectangle mesh, fourlines with proportional split
  python app/allgather_algorithms/allgather_runner.py \
      --method fourlines --mesh-rows 3 --mesh-cols 4 --data-kb 512

  # Custom output directories
  python app/allgather_algorithms/allgather_runner.py \
      --method tidalmesh --mesh-rows 4 --mesh-cols 4 --data-kb 64 \
      --trace-dir /tmp/traces --cfg-dir /tmp/cfg --log-dir /tmp/logs

  # Single-threaded MeshSim for deterministic debugging
  python app/allgather_algorithms/allgather_runner.py \
      --method ringbiodd --mesh-rows 3 --mesh-cols 3 --data-kb 256 \
      --num-threads 1

  # Two-stage workflow: emit artifacts first, simulate later
  python app/allgather_algorithms/allgather_runner.py \
      --method mpiring --mesh-rows 4 --mesh-cols 4 --data-kb 64 --only-trace
  python app/allgather_algorithms/allgather_runner.py \
      --method mpiring --mesh-rows 4 --mesh-cols 4 --data-kb 64 --only-sim

Stage Selection
---------------
  --only-trace   Run the algorithm and emit trace + cfg (+ script for IR-native
                 methods); skip the simulator.
  --only-sim     Skip the algorithm and emission; run the simulator on artifacts
                 already on disk under the canonical paths.

  The flags are mutually exclusive. Default (neither) runs both stages.
  --only-sim reads the saved trace, configuration, and task script. Missing
  artifacts raise FileNotFoundError.

Output
------
  Log file: logs/allgather_{method}_{backend}_{RxC}_{bw}_{lat}_{size}kb.txt
  Trace:    traces/allgather_{method}_{backend}_{RxC}_{bw}_{lat}_{size}kb.trace

  MeshSim output includes:
    sim_time (ns)  — simulated AllGather completion time
    wall (ms)      — wall-clock simulation time
    optimal bound  — theoretical lower bound for comparison

  BookSim output includes:
    cycles         — total simulation cycles
    sim_time (ns)  — cycles / frequency
    avg_lat        — average packet latency
    wall (ms)      — wall-clock simulation time
"""

import os
import sys
import re
import time
import argparse
import subprocess

_FILE_DIR = os.path.dirname(os.path.realpath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_FILE_DIR, '../../'))

sys.path.append(os.path.join(_FILE_DIR, '../topology/'))
sys.path.append(os.path.join(_FILE_DIR, '../../app/'))

from typing import Dict, Tuple
from mesh2d import Mesh2D, parse_failed_nodes, parse_failed_edges
from event import kb_to_bits, export_multitask_trace
from description import TaskGraph
from allgather_algorithms.faults import (
    ensure_method_supports, UnsupportedTopologyError,
    verify_no_dead_usage, verify_allgather_reachable,
)
from allgather_algorithms.mpiring import allgather_mpiring
from allgather_algorithms.twodring import allgather_twodring
from allgather_algorithms.ringbiodd import allgather_ringbiodd
from allgather_algorithms.multitree import allgather_multitree
from allgather_algorithms.tidalmesh import allgather_tidalmesh
from allgather_algorithms.tacos import allgather_tacos
from allgather_algorithms.fourlines import allgather_fourlines
from allgather_algorithms.bald import allgather_bald
from allgather_algorithms.wheel import allgather_wheel
from allgather_algorithms.wheel_natural import allgather_wheel_natural
from allgather_algorithms.wheel_fault_patterns import (
    parse_fault_rectangle, rectangle_faults, select_wheel_participants,
)
from allgather_algorithms.domino import allgather_domino
from allgather_algorithms.direct import allgather_direct
from allgather_algorithms.wave import allgather_wave


BOOKSIM_BIN_DEFAULT = os.path.normpath(
    os.path.join(_PROJECT_ROOT, 'third_party/booksim/src/booksim')
)


def _load_teccl():
    from allgather_algorithms.teccl import allgather_teccl
    return allgather_teccl


IR_NATIVE_METHODS = {
    'mpiring',
    'twodring',
    'ringbiodd',
    'multitree',
    'tidalmesh',
    'tacos',
    'teccl',
    'fourlines',
    'bald',
    'wheel',
    'wheel_natural',
    'domino',
    'direct',
    'wave',
}

LAZY_METHODS = {'teccl'}

# Load TE-CCL on demand so other methods can run without its solver dependencies.
METHODS: dict[str, object] = {
    'mpiring': allgather_mpiring,
    'twodring': allgather_twodring,
    'multitree': allgather_multitree,
    'tidalmesh': allgather_tidalmesh,
    'tacos': allgather_tacos,
    'ringbiodd': allgather_ringbiodd,
    'fourlines': allgather_fourlines,
    'bald': allgather_bald,
    'wheel': allgather_wheel,
    'wheel_natural': allgather_wheel_natural,
    'domino': allgather_domino,
    'direct': allgather_direct,
    'wave': allgather_wave,
    'teccl': _load_teccl,
}

# Local output directories
TRACE_DIR = os.path.join(_FILE_DIR, 'traces')
CFG_DIR = os.path.join(_FILE_DIR, 'cfg')
LOG_DIR = os.path.join(_FILE_DIR, 'logs')
SCRIPT_DIR = os.path.join(_FILE_DIR, 'scripts')


def write_booksim_cfg(
    mesh_rows: int,
    mesh_cols: int,
    filepath: str,
    channel_width: int,
    routing_delay: int,
    injection_ports: int = 1,
    num_vcs: int = 4,
    vc_buf_size: int = 318,
) -> str:
    """
    Generate a BookSim2 config for a cmesh topology.

    Uses concentrated mesh (c=4) so each MeshSim card maps to a BookSim router
    with 4 independent NI endpoints (one per direction). Rectangular meshes
    use the same four-endpoint mapping. The default `injection_ports=1`
    allows parallel injection through those endpoints.
    """
    lines = [
        "// BookSim2 config (auto-generated by allgather_runner.py)",
        "topology = cmesh;",
        "n = 2;",
        "c = 4;",
        f"x = {mesh_cols};",
        f"y = {mesh_rows};",
        "xr = 2;",
        "yr = 2;",
        "",
        "routing_function = dor_no_express;",
        "",
        f"channel_width = {channel_width};",
        f"injection_ports = {injection_ports};",
        "",
        f"num_vcs = {num_vcs};",
        f"vc_buf_size = {vc_buf_size};",
        "vc_allocator = islip;",
        "sw_allocator = islip;",
        "alloc_iters = 1;",
        "",
        "wait_for_tail_credit = 0;",
        "",
        f"routing_delay = {routing_delay};",
        "vc_alloc_delay = 1;",
        "sw_alloc_delay = 1;",
        "st_prepare_delay = 0;",
        "st_final_delay = 1;",
        "credit_delay = 0;",
        "",
        "input_speedup = 1;",
        "output_speedup = 1;",
    ]

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return filepath


def run_meshsim(
    trace_path: str,
    cfg_path: str,
    log_path: str,
    mesh_overrides: Dict[str, str],
    algo_time_ms: float = 0.0,
) -> Tuple[str, float, float]:
    """Run MeshSim trace_demo and extract sim_time (ns) + wall (ms)."""
    cmd = ["./build/trace_demo", trace_path, "--config", cfg_path]
    for k, v in mesh_overrides.items():
        cmd.extend([k, v])

    result = subprocess.run(
        cmd, capture_output=True, text=True, cwd=_PROJECT_ROOT
    )
    output = result.stdout + result.stderr

    sim_time = 0.0
    m = re.search(r'Time:\s*([\d.]+)\s*ns', output)
    if m:
        sim_time = float(m.group(1))

    wall_time = 0.0
    m = re.search(r'Wall:\s*([\d.]+)\s*ms', output)
    if m:
        wall_time = float(m.group(1))

    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    with open(log_path, 'w') as f:
        f.write(f"Config: {cfg_path}\n")
        f.write(f"Trace: {trace_path}\n")
        f.write(f"Overrides: {mesh_overrides}\n")
        f.write(f"Algo time: {algo_time_ms:.2f} ms\n")
        f.write(f"Sim time: {sim_time} ns\n")
        f.write(f"Wall: {wall_time:.2f} ms\n")
        if result.returncode != 0:
            f.write(f"Exit code: {result.returncode}\n")
        f.write("\n--- Full Output ---\n")
        f.write(output)

    return log_path, sim_time, wall_time


def run_booksim_simulation(
    trace_path: str,
    booksim_cfg: str,
    log_dir: str,
    booksim_bin: str = BOOKSIM_BIN_DEFAULT,
) -> Tuple[str, int, float, float]:
    """Run BookSim2 and extract cycle count, average latency, and wall time."""
    trace_name = os.path.splitext(os.path.basename(trace_path))[0]
    log_path = os.path.join(log_dir, f"{trace_name}_booksim.log")
    cmd = [booksim_bin, booksim_cfg, trace_path]

    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    wall_time = (time.time() - t0) * 1000.0
    output = result.stdout + result.stderr

    sim_cycles = 0
    m = re.search(r'Time taken is (\d+) cycles', output)
    if m:
        sim_cycles = int(m.group(1))

    avg_latency = 0.0
    m = re.search(r'Packet latency average = ([\d.]+)', output)
    if m:
        avg_latency = float(m.group(1))

    os.makedirs(log_dir, exist_ok=True)
    with open(log_path, 'w') as f:
        f.write(f"Config: {booksim_cfg}\n")
        f.write(f"Trace: {trace_path}\n")
        f.write(f"Sim cycles: {sim_cycles}\n")
        f.write(f"Avg packet latency: {avg_latency}\n")
        f.write(f"Wall time: {wall_time:.2f} ms\n")
        if result.returncode != 0:
            f.write(f"Exit code: {result.returncode}\n")
        f.write("\n--- Full Output ---\n")
        f.write(output)

    return log_path, sim_cycles, avg_latency, wall_time


def booksim_faulty_ports(mesh) -> list:
    """Translate the mesh's failed directed links into cmesh (router, port)
    output-port faults for BookSim's fault-tolerant WFR routing.

    cmesh router id == MeshSim card id; inter-router output ports are
    ``gC + dir`` with gC = c = 4 and dir {+X:0, -X:1, +Y:2, -Y:3}
    (+X=EAST/inc col, +Y=SOUTH/inc row). Returns a flat [router, port, ...]
    list consumed by the BookSim ``faulty_ports`` config key.
    """
    GC = 4  # cmesh concentration (c = 4)
    pairs: list = []
    for lid in sorted(mesh.failed_links):
        link = mesh.get_link_info(lid)
        if link is None:
            continue
        rs, cs = mesh.idx_to_coord(link.src_card)
        rd, cd = mesh.idx_to_coord(link.dst_card)
        if cd == cs + 1:
            port = GC + 0   # +X
        elif cd == cs - 1:
            port = GC + 1   # -X
        elif rd == rs + 1:
            port = GC + 2   # +Y
        elif rd == rs - 1:
            port = GC + 3   # -Y
        else:
            continue
        pairs.extend([link.src_card, port])
    return pairs


def main():
    program_t0 = time.perf_counter()
    parser = argparse.ArgumentParser(
        description='AllGather on 2D mesh, MeshSim or BookSim2'
    )
    # Method
    parser.add_argument('--method', choices=list(METHODS.keys()), default='mpiring',
                        help=f'Algorithm: {list(METHODS.keys())} (default: mpiring)')
    parser.add_argument('--routing', choices=['fate', 'sfft', 'swap', 'drain', 'scheduled'],
                        help='Opt in to the shared adaptive MeshSim/BookSim runner; use --routing fate --help for its options.')
    # Mesh
    parser.add_argument('--mesh-rows', type=int, required=True,
                        help='Mesh rows')
    parser.add_argument('--mesh-cols', type=int, required=True,
                        help='Mesh cols')
    # Fault model (irregular topology)
    parser.add_argument('--failed-nodes', default='',
                        help='Failed card IDs, e.g. "4,7". A failed node holds '
                             'no shard and all its links are cut. AllGather then '
                             'runs over the surviving cards only. Not all methods '
                             'support faults (see --method).')
    parser.add_argument('--failed-links', default='',
                        help='Failed links as bidirectional card pairs, e.g. '
                             '"0-1,5-6" (the physical cable a<->b is cut).')
    parser.add_argument('--fault-rect', action='append', default=[],
                        help='Zero-based row,col,height,width; repeat to combine rectangles.')
    parser.add_argument('--region-mode', choices=['nodes', 'internal-links'], default='nodes',
                        help='Fail all contained nodes, or links with both endpoints inside.')
    parser.add_argument('--component-policy', choices=['largest', 'strict'], default=None,
                        help='wheel_natural only: largest component (default) or reject disconnection.')
    parser.add_argument('--require-optimal', action='store_true',
                        help='wheel_natural only: require certified optimal completion before emitting a trace.')
    # Link parameters (unified)
    parser.add_argument('--bandwidth', type=float, default=1024.0,
                        help='Link bandwidth in Gbps (default: 1024.0)')
    parser.add_argument('--frequency', type=float, default=1.0,
                        help='Clock frequency in GHz (default: 1.0)')
    parser.add_argument('--latency-cycles', type=int, default=1,
                        help='Per-hop router latency in cycles (default: 1)')
    # Workload
    size_group = parser.add_mutually_exclusive_group()
    size_group.add_argument('--data-kb', type=float, default=None,
                            help='Total AllGather data size in KB')
    size_group.add_argument('--data-mb', type=float, default=None,
                            help='Total AllGather data size in MB')
    size_group.add_argument('--data-gb', type=float, default=None,
                            help='Total AllGather data size in GB')
    parser.add_argument('--direct-xy-only', action='store_true',
                        help='Direct only: disable the default XY/YX split and '
                             'use one full-shard XY multicast per source')
    parser.add_argument('--wave-chunk-ratio', default=None, metavar='A:B',
                        help='Wave only: split every message into A row-first and B '
                             'column-first chunks instead of the exact gcd-reduced '
                             'counts (default). Use wave_ratio.py to select or '
                             'verify a ratio.')
    # TACOS
    parser.add_argument('--collectives-count', type=int, default=3,
                        help='TACOS initial chunks per NPU (default: 3)')
    parser.add_argument('--num-runs', type=int, default=5,
                        help='TACOS synthesis attempts, best kept (default: 5)')
    parser.add_argument('--teccl-time-limit-hrs', type=float, default=None,
                        help='TECCL Gurobi solver time limit in hours for '
                             '--method teccl (default: no limit)')
    parser.add_argument('--teccl-threads', type=int, default=0,
                        help='TECCL Gurobi worker-thread cap '
                             '(0 = Gurobi default)')
    # Backend
    parser.add_argument('--backend', choices=['meshsim', 'booksim'], default='meshsim',
                        help='Simulator backend (default: meshsim)')
    parser.add_argument('--latency-hidden', action='store_true',
                        help="Latency hiding: on one link the latency of a transfer overlaps the previous transfer.")
    parser.add_argument('--num-threads', type=int, default=8,
                        help='MeshSim simulation threads (default: 8)')
    parser.add_argument('--bald-iterations', type=int, default=0,
                        help='BALD backtracking rounds (BusyBarn iter_worse_tasks); '
                             '0 = greedy only, 1000 = paper setting')
    parser.add_argument('--bald-seed', type=int, default=123,
                        help='PRNG seed for BALD backtracking (default 123)')
    parser.add_argument('--bald-implementation', choices=('python', 'cpp'), default='python',
                        help='BALD routing implementation (cpp uses build/libbald_backtrack)')
    parser.add_argument('--injection-ports', type=int, default=1,
                        help='BookSim2 injection ports per NI (default: 1; '
                             'cmesh c=4 already provides per-card parallelism)')
    parser.add_argument('--booksim-bin', default=BOOKSIM_BIN_DEFAULT,
                        help='Path to BookSim2 binary')
    # Output
    parser.add_argument('--config', default=None,
                        help='MeshSim base config file (default: input/cfg/mesh2d_2x2.cfg)')
    parser.add_argument('--trace-dir', default=TRACE_DIR)
    parser.add_argument('--cfg-dir', default=CFG_DIR)
    parser.add_argument('--log-dir', default=LOG_DIR)
    parser.add_argument('--script-dir', default=SCRIPT_DIR)
    # Stage selection (mutually exclusive)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--only-trace', action='store_true',
                       help='Emit trace+cfg(+script); skip simulator.')
    stage.add_argument('--only-sim', action='store_true',
                       help='Skip algorithm; run simulator on existing trace+cfg(+script).')

    args = parser.parse_args()

    # Derived link params
    channel_width = int(round(args.bandwidth / args.frequency))
    link_latency_ns = args.latency_cycles / args.frequency
    link_bandwidth_gbps = args.bandwidth

    if channel_width <= 0:
        print(f"Error: channel_width={channel_width} must be > 0")
        sys.exit(1)

    os.makedirs(args.trace_dir, exist_ok=True)
    os.makedirs(args.cfg_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.script_dir, exist_ok=True)

    failed_nodes = parse_failed_nodes(args.failed_nodes)
    failed_edges = parse_failed_edges(args.failed_links)
    try:
        for spec in args.fault_rect:
            region_nodes, region_edges = rectangle_faults(
                args.mesh_rows, args.mesh_cols, parse_fault_rectangle(spec), args.region_mode)
            failed_nodes.extend(region_nodes)
            failed_edges.extend(region_edges)
    except ValueError as exc:
        parser.error(str(exc))
    failed_nodes = sorted(set(failed_nodes))
    failed_edges = sorted({tuple(sorted(edge)) for edge in failed_edges})
    mesh = Mesh2D(
        args.mesh_rows, args.mesh_cols,
        link_latency_ns, link_bandwidth_gbps,
        failed_nodes=failed_nodes,
        failed_edges=failed_edges,
    )

    algorithm = args.method
    selection = None
    selection_time_ms = 0.0
    if args.component_policy is not None and algorithm != 'wheel_natural':
        parser.error('--component-policy applies to wheel_natural')
    if args.require_optimal and algorithm != 'wheel_natural':
        parser.error('--require-optimal applies to wheel_natural')
    if algorithm == 'wheel_natural':
        selection_start = time.perf_counter()
        try:
            mesh, selection = select_wheel_participants(mesh, args.component_policy or 'largest')
        except ValueError as exc:
            parser.error(str(exc))
        selection_time_ms = (time.perf_counter() - selection_start) * 1000.0
    if not mesh.alive_card_ids():
        parser.error('no surviving participants')

    # Fault validation: reject unsupported method/topology combos early and
    # require the surviving subgraph to be connected (else AllGather is
    # impossible). Both are no-ops on a fault-free mesh.
    if mesh.has_faults:
        try:
            ensure_method_supports(algorithm, mesh)
        except UnsupportedTopologyError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        if not mesh.is_connected():
            print("Error: surviving subgraph is disconnected; AllGather is "
                  "impossible. Reduce the failed nodes/links.")
            sys.exit(1)

    method_func = METHODS[algorithm]
    if algorithm in LAZY_METHODS:
        method_func = method_func()

    # Resolve data size to KB, then to bits.
    if args.data_gb is not None:
        data_kb = args.data_gb * 1024 * 1024
    elif args.data_mb is not None:
        data_kb = args.data_mb * 1024
    elif args.data_kb is not None:
        data_kb = args.data_kb
    else:
        data_kb = 64.0  # default
    data_bits = kb_to_bits(data_kb)

    print(f"=== AllGather {algorithm}: {mesh.rows}x{mesh.cols}, "
          f"data={data_kb} KB total, backend={args.backend} ===")
    print(f"  bandwidth={args.bandwidth} Gbps @ {args.frequency} GHz "
          f"-> channel_width={channel_width} bits/cycle")
    print(f"  latency_cycles={args.latency_cycles} "
          f"-> link_latency={link_latency_ns} ns (MeshSim)")

    # Healthy half-shard reference. Faults may create bridges or degree-one
    # participants, so this expression is not an attainable faulted optimum.
    import math as _math
    R, C = mesh.rows, mesh.cols
    N = len(mesh.alive_card_ids())
    if mesh.has_faults:
        print(f"  faults: {len(failed_nodes)} physically failed node(s), "
              f"{len(mesh.failed_links)} unavailable directed link(s) in execution mesh; "
              f"N_alive={N} of {R * C}")
    if selection is not None:
        print(f"  component_policy={selection.policy}, "
              f"excluded_healthy={list(selection.excluded_nodes)}, participants={N}")
    if args.fault_rect:
        print(f"  rectangular_faults={args.fault_rect}, region_mode={args.region_mode}")
    per_node = _math.ceil(data_bits / N)
    t_half = _math.ceil(_math.ceil(per_node / 2) / mesh.link_bandwidth) + mesh.link_latency
    optimal_bound = (N - 1) * t_half
    bound_label = ("healthy_half_shard_reference"
                   if algorithm == 'wheel_natural' or (algorithm == 'wheel' and mesh.has_faults)
                   else "optimal")
    print(f"  per_node={per_node} bits, t_half={t_half} ns, "
          f"{bound_label}=(N-1)*t_half={(N-1)}*{t_half}={optimal_bound:.0f} ns")

    # Canonical naming: allgather_{algorithm}_{backend}_{shape}_{bw}_{lat}_{size}kb
    is_ir_native = algorithm in IR_NATIVE_METHODS
    fault_tag = (
        f"_fn{len(failed_nodes)}fl{len(failed_edges)}" if mesh.has_faults else ""
    )
    if algorithm == 'wheel_natural' or args.fault_rect:
        import hashlib
        import json
        fault_key = json.dumps([failed_nodes, failed_edges,
                                selection.policy if selection else 'strict', 'wheel-original-chunks-certified'])
        fault_tag += '_case' + hashlib.sha256(fault_key.encode()).hexdigest()[:10]
    artifact_algorithm = (
        'directxy'
        if algorithm == 'direct' and args.direct_xy_only
        else (
            f"bald_bt{args.bald_iterations}"
            + ('' if args.bald_implementation == 'python' else f"_{args.bald_implementation}")
            if algorithm == 'bald' and args.bald_iterations > 0
            else algorithm
        )
    )
    base_name = (
        f"allgather_{artifact_algorithm}_{args.backend}_"
        f"{mesh.rows}x{mesh.cols}_"
        f"{int(args.bandwidth)}_{args.latency_cycles}_"
        f"{int(data_kb)}kb{fault_tag}"
    )
    trace_path = os.path.join(args.trace_dir, f"{base_name}.trace")
    script_path = os.path.join(args.script_dir, f"run_{base_name}.sh")
    log_path = os.path.join(args.log_dir, f"{base_name}.txt")

    if args.backend == 'meshsim':
        base_cfg = args.config or os.path.join(
            _PROJECT_ROOT, 'input/cfg/mesh2d_2x2.cfg')
        if is_ir_native:
            cfg_path = os.path.join(args.cfg_dir, f"{base_name}.cfg")
            mesh_overrides = {}
        else:
            cfg_path = base_cfg
            mesh_overrides = {
                'topology': 'mesh2d',
                'mesh_rows': str(args.mesh_rows),
                'mesh_cols': str(args.mesh_cols),
                'link_bandwidth': str(link_bandwidth_gbps),
                'link_latency': str(link_latency_ns),
                'num_threads': str(args.num_threads),
            }
    else:  # booksim
        if is_ir_native:
            cfg_path = os.path.join(args.cfg_dir, f"{base_name}.cfg")
        else:
            cfg_path = os.path.join(
                args.cfg_dir,
                f"booksim_{mesh.rows}x{mesh.cols}_"
                f"cw{channel_width}_rd{args.latency_cycles}.cfg"
            )

    # Stage 1: algorithm + emission (skip under --only-sim)
    graph = None
    events = None
    algo_time_ms = 0.0
    if not args.only_sim:
        _algo_t0 = time.perf_counter()
        if algorithm == 'tacos':
            graph = method_func(
                mesh, data_bits,
                collectives_count=args.collectives_count,
                num_runs=args.num_runs,
                verbose=True)
        elif algorithm == 'teccl':
            graph = method_func(
                mesh, data_bits, verbose=True,
                num_chunks=1, num_epochs=N * 4,
                time_limit_hrs=(args.teccl_time_limit_hrs
                                if args.teccl_time_limit_hrs is not None else 0.0),
                teccl_no_time_limit=(args.teccl_time_limit_hrs is None),
                teccl_threads=args.teccl_threads,
            )
        elif algorithm == 'direct':
            graph = method_func(
                mesh, data_bits, verbose=True,
                split_xy_yx=not args.direct_xy_only,
            )
        elif algorithm == 'wave':
            graph = method_func(
                mesh,
                data_bits,
                verbose=True,
                booksim_channel_width=(
                    channel_width if args.backend == 'booksim' else None
                ),
                chunk_ratio=(
                    tuple(int(x) for x in args.wave_chunk_ratio.split(':'))
                    if args.wave_chunk_ratio else None
                ),
            )
        elif algorithm == 'wheel_natural':
            graph = method_func(mesh, data_bits, verbose=True,
                                component_policy=args.component_policy or 'largest',
                                require_optimal=args.require_optimal)
        elif algorithm == 'bald':
            graph = method_func(mesh, data_bits, verbose=True,
                                backtrack_iterations=args.bald_iterations,
                                backtrack_seed=args.bald_seed,
                                implementation=args.bald_implementation)
        elif is_ir_native:
            graph = method_func(mesh, data_bits, verbose=True)
        else:
            events, _, _, _ = method_func(mesh, data_bits)
        if graph is not None and not isinstance(graph, TaskGraph):
            raise TypeError(
                f"method {algorithm!r} returned {type(graph).__name__}, expected TaskGraph"
            )
        algo_time_ms = (time.perf_counter() - _algo_t0) * 1000.0 + selection_time_ms
        if graph is not None:
            print(
                f"  generated {len(graph.tasks)} tasks  "
                f"(algo = {algo_time_ms:.6f} ms)"
            )
        else:
            print(
                f"  generated {len(events)} events  "
                f"(algo = {algo_time_ms:.6f} ms)"
            )

        if algorithm in ('wheel', 'wheel_natural') and graph is not None:
            from allgather_algorithms.wheel_validation import validate_wheel_graph
            checked = validate_wheel_graph(graph, data_bits)
            print(f"  Wheel shard/dependency validation: OK ({checked.survivors} survivors)")
            if mesh.has_faults and not hasattr(graph, 'wheel_bandwidth'):
                print(f"  Wheel sampled-cut bandwidth lower bound: {checked.cut_lower_bound_ns:.1f} ns")
            if hasattr(graph, 'wheel_bandwidth'):
                certificate = graph.wheel_bandwidth
                print(f"  Wheel exact grid cut: {certificate.regime}, edges={certificate.cut_edges}, "
                      f"bound={certificate.cut_bound_ns:.1f} ns")
                print(f"  Wheel traffic gap: {certificate.traffic_gap_bits:g} bits; "
                      f"completion/fluid-bound={certificate.completion_ratio:.6f}; chunks/source={certificate.chunks_per_source}; "
                      f"packet_bound={certificate.packet_bound_ns:g} ns; completion_optimal={certificate.completion_optimal}")
        if selection is not None and graph is not None:
            from dataclasses import asdict
            import json
            participant_path = os.path.join(args.log_dir, f"{base_name}_participants.json")
            record = dict(asdict(selection), rows=mesh.rows, cols=mesh.cols,
                          rectangles=[parse_fault_rectangle(r) for r in args.fault_rect],
                          region_mode=args.region_mode, total_bits=data_bits,
                          per_participant_bits=per_node)
            if hasattr(graph, 'wheel_bandwidth'):
                record['bandwidth'] = asdict(graph.wheel_bandwidth)
            with open(participant_path, 'w') as handle:
                json.dump(record, handle, indent=2)
                handle.write('\n')
            print(f"  participants: {participant_path}")

        # Fault verification: the schedule must not touch any dead component,
        # and every survivor's shard must be able to reach all survivors.
        if mesh.has_faults and graph is not None:
            dead = verify_no_dead_usage(graph, mesh)
            if dead:
                print(f"Error: schedule uses {len(dead)} dead component(s):")
                for v in dead[:10]:
                    print(f"    - {v}")
                sys.exit(1)
            unreach = verify_allgather_reachable(graph, mesh)
            if unreach:
                print(f"Error: AllGather incomplete on the survivor graph:")
                for v in unreach[:10]:
                    print(f"    - {v}")
                sys.exit(1)
            print(f"  fault check: OK (no dead usage; all {len(mesh.alive_card_ids())} "
                  f"survivors reachable)")

        # Emit trace + cfg (+ script for IR-native)
        if args.backend == 'meshsim':
            if graph is not None:
                graph.to_meshsim(
                    trace_path,
                    cfg_path,
                    script_path,
                    config=base_cfg,
                    binary="./build/trace_demo",
                    topology="mesh2d",
                    mesh_rows=args.mesh_rows,
                    mesh_cols=args.mesh_cols,
                    link_bandwidth=link_bandwidth_gbps,
                    link_latency=link_latency_ns,
                    num_threads=args.num_threads,
                )
            else:
                export_multitask_trace([(base_name, events)], trace_path)
        else:  # booksim
            if graph is not None:
                # Route around failed ports with the recursive sandwich router.
                booksim_overrides = {}
                if mesh.has_faults:
                    booksim_overrides['routing_function'] = 'wfr_nested'
                    # Each hop can use the full traffic-class VC range.
                    booksim_overrides['num_vcs'] = 8
                    fp = booksim_faulty_ports(mesh)
                    if fp:
                        booksim_overrides['faulty_ports'] = fp
                graph.to_booksim(
                    trace_path,
                    cfg_path,
                    script_path,
                    config=os.path.join(
                        _PROJECT_ROOT, 'input/cfg/booksim/cmesh_default.cfg'),
                    flit_width=channel_width,
                    topology="cmesh",
                    binary=args.booksim_bin,
                    output_log=log_path,
                    routing_delay=args.latency_cycles,
                    injection_ports=args.injection_ports,
                    max_packet_flits=(65536 if algorithm == 'wave' else None),
                    **booksim_overrides,
                )
            else:
                from communication.booksim_trace import export_booksim_trace

                export_booksim_trace(events, mesh, trace_path, flit_width=channel_width)
                write_booksim_cfg(
                    mesh.rows, mesh.cols, cfg_path,
                    channel_width=channel_width,
                    routing_delay=args.latency_cycles,
                    injection_ports=args.injection_ports,
                )
        print(f"  trace: {trace_path}")
        print(f"  cfg:   {cfg_path}")
        if is_ir_native:
            print(f"  script:{script_path}")

    # Stage 2: simulator (skip under --only-trace)
    if args.only_trace:
        program_time_ms = (time.perf_counter() - program_t0) * 1000.0
        timing_path = os.path.join(
            args.log_dir,
            f"{base_name}_trace_timing.txt",
        )
        with open(timing_path, 'w') as f:
            f.write(f"Algo time: {algo_time_ms:.2f} ms\n")
            f.write(f"Program time: {program_time_ms:.2f} ms\n")
        print(f"  program_time = {program_time_ms:.2f} ms")
        print(f"  timing: {timing_path}")
        return

    # Under --only-sim, the emission stage was skipped — required artifacts must exist.
    if args.only_sim:
        for label, p in (('trace', trace_path), ('cfg', cfg_path)):
            if not os.path.exists(p):
                raise FileNotFoundError(f"--only-sim: {label} not found: {p}")
        if is_ir_native and not os.path.exists(script_path):
            raise FileNotFoundError(f"--only-sim: script not found: {script_path}")

    if args.backend == 'meshsim':
        if args.latency_hidden:
            mesh_overrides = dict(mesh_overrides, latency_hidden='true')
        log_path, sim_time, wall_time = run_meshsim(
            trace_path, cfg_path, log_path, mesh_overrides,
            algo_time_ms=algo_time_ms,
        )
        program_time_ms = (time.perf_counter() - program_t0) * 1000.0
        with open(log_path, 'a') as f:
            f.write(f"\nProgram time: {program_time_ms:.2f} ms\n")
        print(f"  sim_time = {sim_time:.1f} ns   wall = {wall_time:.2f} ms "
              f"program = {program_time_ms:.2f} ms")
        print(f"  log: {log_path}")
    else:
        tmp_log, sim_cycles, avg_lat, wall_time = run_booksim_simulation(
            trace_path, cfg_path, args.log_dir, args.booksim_bin,
        )
        os.makedirs(args.log_dir, exist_ok=True)
        if os.path.abspath(tmp_log) != os.path.abspath(log_path):
            os.replace(tmp_log, log_path)
        with open(log_path, 'r') as f:
            _existing = f.read()
        program_time_ms = (time.perf_counter() - program_t0) * 1000.0
        with open(log_path, 'w') as f:
            f.write(f"Algo time: {algo_time_ms:.2f} ms\n")
            f.write(f"Program time: {program_time_ms:.2f} ms\n")
            f.write(_existing)
        sim_time_ns = sim_cycles / args.frequency
        print(f"  cycles = {sim_cycles}  (= {sim_time_ns:.1f} ns @ "
              f"{args.frequency} GHz)   avg_lat = {avg_lat:.1f}   "
              f"wall = {wall_time:.2f} ms   "
              f"program = {program_time_ms:.2f} ms")
        print(f"  log: {log_path}")


if __name__ == "__main__":
    # Online routing uses the shared MeshSim/BookSim runner for both collectives.
    if any(arg == "--routing" or arg.startswith("--routing=") for arg in sys.argv[1:]):
        from adaptive_routing.runner import main as adaptive_main
        raise SystemExit(adaptive_main(default_collective="allgather"))
    main()
