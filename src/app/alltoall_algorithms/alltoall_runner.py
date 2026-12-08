"""Unified AllToAll algorithm runner for MeshSim and BookSim."""

from __future__ import annotations

import argparse
import importlib
import os
import re
import subprocess
import sys
import time

_FILE_DIR = os.path.dirname(os.path.realpath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_FILE_DIR, "../../"))
sys.path.append(os.path.join(_FILE_DIR, "../"))
sys.path.append(_PROJECT_ROOT)

from topology.mesh2d import (
    Mesh2D,
    parse_failed_edges,
    parse_failed_nodes,
)
from description import TaskGraph
from description.config import meshsim_config
from event import kb_to_bits, export_multitask_trace
from alltoall_algorithms.alltoallv import (
    PreparedDemands,
    load_demands,
    prepare_demands,
)
from alltoall_algorithms.bald import alltoall_bald
from alltoall_algorithms.calendar import alltoall_calendar
from alltoall_algorithms.direct import alltoall_direct
from alltoall_algorithms.key import alltoall_key
pass_module = importlib.import_module("alltoall_algorithms.pass")
alltoall_pass = pass_module.alltoall_pass
pass_fractional_link_loads = pass_module.pass_fractional_link_loads
pass_paths = pass_module.pass_paths
from alltoall_algorithms.model import (
    alltoall_pair_bits,
    alltoall_path_time_lower_bound,
    alltoall_time_lower_bound,
    middle_link_load,
    path_slot_lower_bound,
)
from alltoall_algorithms.faults import (
    UnsupportedTopologyError,
    all_pair_link_paths,
    ensure_method_supports,
    fault_tag,
    independent_failed_edges,
    verify_events_no_dead_usage,
    verify_graph_no_dead_usage,
)
from alltoall_algorithms.mpipairwise import alltoall_mpipairwise
from alltoall_algorithms.pairwise_4 import alltoall_pairwise4
from alltoall_algorithms.mpiring import alltoall_mpiring
from alltoall_algorithms.river import alltoall_river
from alltoall_algorithms.route import alltoall_route
from alltoall_algorithms.twodline import alltoall_twodline
from alltoall_algorithms.water import alltoall_water
BOOKSIM_BIN_DEFAULT = os.path.join(
    _PROJECT_ROOT, "third_party/booksim/src/booksim"
)


def _load_teccl():
    from alltoall_algorithms.teccl import alltoall_teccl
    return alltoall_teccl


METHODS: dict[str, object] = {
    "mpipairwise": alltoall_mpipairwise,
    "pairwise4": alltoall_pairwise4,
    "mpiring": alltoall_mpiring,
    "route_bypass": alltoall_route,
    "route_perhop": alltoall_route,
    "bald": alltoall_bald,
    "twodline": alltoall_twodline,
    "calendar": alltoall_calendar,
    "direct": alltoall_direct,
    "key": alltoall_key,
    "water": alltoall_water,
    "pass": alltoall_pass,
    "river": alltoall_river,
    "teccl": _load_teccl,
}
IR_NATIVE_METHODS = {
    "bald", "twodline", "calendar", "direct", "key", "water",
    "pass", "river",
    "teccl"
}
LAZY_METHODS = {"teccl"}
ALLTOALLV_METHODS = {
    "mpipairwise", "pairwise4", "mpiring", "bald", "water",
    "teccl",
}

TRACE_DIR = os.path.join(_FILE_DIR, "traces")
CFG_DIR = os.path.join(_FILE_DIR, "cfg")
LOG_DIR = os.path.join(_FILE_DIR, "logs")
SCRIPT_DIR = os.path.join(_FILE_DIR, "scripts")


def _legacy_events_to_task_graph(events, mesh: Mesh2D) -> TaskGraph:
    """Adapt legacy one-link communication events to the common task IR.

    This keeps event IDs and dependencies intact, while allowing both legacy
    and IR-native algorithms to use the same tested BookSim cmesh lowering.
    """
    graph = TaskGraph(mesh)
    for event in sorted(events, key=lambda item: item.event_id):
        endpoints = mesh.get_link_endpoints(event.location)
        if endpoints is None:
            raise ValueError(
                f"event {event.event_id} references unknown link {event.location}"
            )
        src, dst = endpoints
        graph.p2p(
            src,
            dst,
            event.workload,
            path=[(src, dst)],
            bypass=event.bypass_id != 0,
            release_bits=event.released_bits,
            store_bits=event.stored_bits,
            order=event.order,
            start_cycle=event.start_time,
            deps=event.dependencies,
            name=f"legacy_event_{event.event_id}",
            task_id=event.event_id,
        )
    return graph


def _run_booksim_simulation(
    trace_path: str,
    cfg_path: str,
    log_dir: str,
    booksim_bin: str,
) -> tuple[str, int, float, float]:
    trace_name = os.path.splitext(os.path.basename(trace_path))[0]
    log_path = os.path.join(log_dir, trace_name + "_booksim.log")
    started = time.perf_counter()
    result = subprocess.run(
        [booksim_bin, cfg_path, trace_path],
        capture_output=True,
        text=True,
    )
    wall_ms = (time.perf_counter() - started) * 1000.0
    output = result.stdout + result.stderr
    cycles_match = re.search(r"Time taken is (\d+) cycles", output)
    latency_match = re.search(
        r"Packet latency average = ([\d.]+)", output
    )
    cycles = int(cycles_match.group(1)) if cycles_match else 0
    latency = float(latency_match.group(1)) if latency_match else 0.0
    os.makedirs(log_dir, exist_ok=True)
    with open(log_path, "w") as handle:
        handle.write(f"Config: {cfg_path}\nTrace: {trace_path}\n")
        handle.write(f"Sim cycles: {cycles}\n")
        handle.write(f"Avg packet latency: {latency}\n")
        handle.write(f"Wall time: {wall_ms:.2f} ms\n")
        handle.write(f"Exit code: {result.returncode}\n")
        handle.write("\n--- Full Output ---\n" + output)
    # This vendored BookSim returns -1 (reported as 255 by the shell) when
    # Simulate() succeeds. Treat the completion marker as authoritative.
    if result.returncode != 0 and cycles_match is None:
        raise RuntimeError(
            f"BookSim failed with exit code {result.returncode}; see {log_path}"
        )
    return log_path, cycles, latency, wall_ms


def _run_meshsim(
    trace_path: str,
    cfg_path: str,
    log_path: str,
    *,
    overrides: dict[str, object],
    algo_time_ms: float,
) -> tuple[float, float]:
    command = ["./build/trace_demo", trace_path, "--config", cfg_path]
    for key, value in overrides.items():
        command.extend([key, str(value)])
    started = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    process_wall_ms = (time.perf_counter() - started) * 1000.0
    output = result.stdout + result.stderr
    time_match = re.search(r"Time:\s*([\d.]+)\s*ns", output)
    wall_match = re.search(r"Wall:\s*([\d.]+)\s*ms", output)
    sim_time = float(time_match.group(1)) if time_match else 0.0
    simulator_wall = (
        float(wall_match.group(1)) if wall_match else process_wall_ms
    )
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    with open(log_path, "w") as handle:
        handle.write(f"Config: {cfg_path}\nTrace: {trace_path}\n")
        handle.write(f"Overrides: {overrides}\n")
        handle.write(f"Algo time: {algo_time_ms:.2f} ms\n")
        handle.write(f"Sim time: {sim_time} ns\n")
        handle.write(f"Wall: {simulator_wall:.2f} ms\n")
        handle.write(f"Process wall: {process_wall_ms:.2f} ms\n")
        handle.write(f"Exit code: {result.returncode}\n")
        handle.write("\n--- Full Output ---\n" + output)
    if result.returncode != 0:
        raise RuntimeError(
            f"MeshSim failed with exit code {result.returncode}; see {log_path}"
        )
    return sim_time, simulator_wall


def _data_kb(args: argparse.Namespace) -> float:
    if args.data_gb is not None:
        return args.data_gb * 1024 * 1024
    if args.data_mb is not None:
        return args.data_mb * 1024
    return args.data_kb if args.data_kb is not None else 64.0


def _safe_size_name(data_kb: float) -> str:
    if float(data_kb).is_integer():
        return f"{int(data_kb)}kb"
    return f"{data_kb:g}kb".replace(".", "p")


def _safe_traffic_name(
    filename: str,
    unit: str,
    minimum_data_mb: float = 0.0,
) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    minimum_tag = (
        f"_min{minimum_data_mb:g}mb".replace(".", "p")
        if minimum_data_mb > 0
        else ""
    )
    return f"{safe_stem or 'demands'}_{unit}{minimum_tag}"


def _method(args: argparse.Namespace):
    method = METHODS[args.method]
    return method() if args.method in LAZY_METHODS else method


def _validate_injection_ports(backend: str, injection_ports: int) -> None:
    if injection_ports <= 0:
        raise ValueError("injection ports must be positive")
    if backend == "booksim" and injection_ports != 1:
        raise ValueError(
            "the vendored BookSim cmesh supports exactly one injection port "
            "per NI; c=4 already provides four concentrated NIs per router"
        )


def _pieces(value: str) -> int:
    return -1 if value == "auto" else int(value)


def main() -> None:
    program_started = time.perf_counter()
    parser = argparse.ArgumentParser(description="AllToAll on a 2D mesh")
    parser.add_argument("--method", choices=sorted(METHODS), default="mpipairwise")
    parser.add_argument('--routing', choices=['fate', 'sfft', 'swap', 'drain', 'scheduled'],
                        help='Opt in to the shared adaptive MeshSim/BookSim runner; use --routing fate --help for its options.')
    parser.add_argument("--mesh-rows", type=int, required=True)
    parser.add_argument("--mesh-cols", type=int, required=True)
    parser.add_argument("--bandwidth", type=float, default=1024.0)
    parser.add_argument("--frequency", type=float, default=1.0)
    parser.add_argument("--latency-cycles", type=int, default=1)
    parser.add_argument(
        "--failed-nodes",
        default="",
        help="Exactly one failed card ID, e.g. '13'.",
    )
    parser.add_argument(
        "--failed-links",
        default="",
        help="Exactly one failed physical edge, e.g. '12-13'.",
    )
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--data-kb", type=float)
    sizes.add_argument("--data-mb", type=float)
    sizes.add_argument("--data-gb", type=float)
    sizes.add_argument(
        "--alltoallv-csv",
        help=(
            "Source_card,destination_card_* integer volume matrix for "
            "MPI Pairwise, Pairwise4, MPI Ring, BALD, Water, or "
            "TECCL AllToAllV."
        ),
    )
    sizes.add_argument(
        "--alltoallv-json",
        help=(
            "Sparse/list integer volume input for MPI Pairwise, Pairwise4, "
            "MPI Ring, BALD, Water, or TECCL AllToAllV."
        ),
    )
    parser.add_argument(
        "--alltoallv-volume-unit",
        choices=("bits", "bytes"),
        default="bits",
        help="Interpret each AllToAllV input volume as bits or bytes.",
    )
    parser.add_argument(
        "--alltoallv-min-data-mb",
        type=float,
        default=0.0,
        help=(
            "Scale positive nonlocal AllToAllV demands proportionally to "
            "this aggregate MiB total when the input is smaller (default: 0)."
        ),
    )
    parser.add_argument("--backend", choices=["meshsim", "booksim"], default="meshsim")
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--latency-hidden", action="store_true",
                        help="Latency hiding: on one link the latency of a transfer overlaps the previous transfer.")
    parser.add_argument(
        "--bald-iterations", type=int, default=0,
        help=("BALD backtracking rounds (BusyBarn iter_worse_tasks); "
              "0 = greedy BALD only, 1000 = paper setting."),
    )
    parser.add_argument(
        "--bald-seed", type=int, default=123,
        help="PRNG seed for BALD backtracking (default 123).",
    )
    parser.add_argument(
        "--bald-pieces", type=_pieces, default=1,
        help=("cut every BALD hop task into this many pipelined pieces "
              "(1 = whole-pair store-and-forward; auto = 16/8/4 pieces for <=16/<=64/more nodes)."),
    )
    parser.add_argument(
        "--bald-acceptance", choices=("busybarn", "lexicographic"), default="busybarn",
        help=("BALD backtracking acceptance rule: busybarn = the reference rule (lower maximum "
              "link metric, or equal maximum on fewer links); lexicographic = the descending "
              "sorted link-metric vector must decrease."),
    )
    parser.add_argument(
        "--bald-implementation", choices=("python", "cpp"), default="python",
        help="BALD routing implementation (cpp uses build/libbald_backtrack).",
    )
    parser.add_argument(
        "--injection-ports",
        type=int,
        default=1,
        help=(
            "BookSim injection ports per NI (default: 1; the vendored cmesh "
            "requires exactly 1)"
        ),
    )
    parser.add_argument("--booksim-bin", default=BOOKSIM_BIN_DEFAULT)
    parser.add_argument("--config")
    parser.add_argument("--trace-dir", default=TRACE_DIR)
    parser.add_argument("--cfg-dir", default=CFG_DIR)
    parser.add_argument("--log-dir", default=LOG_DIR)
    parser.add_argument("--script-dir", default=SCRIPT_DIR)
    parser.add_argument("--solver-artifact-dir")
    parser.add_argument("--teccl-time-limit-hrs", type=float)
    parser.add_argument("--teccl-solution-limit", type=int, default=1)
    parser.add_argument(
        "--teccl-threads", type=int, default=0,
        help="TECCL Gurobi worker-thread cap (0 = Gurobi default)",
    )
    optimality = parser.add_mutually_exclusive_group()
    optimality.add_argument(
        "--require-optimal",
        dest="require_optimal",
        action="store_true",
        default=True,
        help="Reject a River schedule above the middle-link bound (default).",
    )
    optimality.add_argument(
        "--allow-nonoptimal",
        dest="require_optimal",
        action="store_false",
        help="Allow River's best complete schedule when bound coloring fails.",
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--only-trace", action="store_true")
    stage.add_argument("--only-sim", action="store_true")
    args = parser.parse_args()

    if args.mesh_rows <= 0 or args.mesh_cols <= 0:
        parser.error("mesh dimensions must be positive")
    if args.frequency <= 0 or args.bandwidth <= 0:
        parser.error("frequency and bandwidth must be positive")
    if args.alltoallv_min_data_mb < 0:
        parser.error("--alltoallv-min-data-mb must be nonnegative")
    alltoallv_input = args.alltoallv_csv or args.alltoallv_json
    if (
        alltoallv_input is not None
        and args.method not in ALLTOALLV_METHODS
    ):
        parser.error(
            "--alltoallv-csv/--alltoallv-json support methods: "
            + ", ".join(sorted(ALLTOALLV_METHODS))
        )
    if alltoallv_input is None and args.alltoallv_min_data_mb:
        parser.error("--alltoallv-min-data-mb requires an AllToAllV input")
    try:
        _validate_injection_ports(args.backend, args.injection_ports)
    except ValueError as exc:
        parser.error(str(exc))

    for directory in (
        args.trace_dir,
        args.cfg_dir,
        args.log_dir,
        args.script_dir,
    ):
        os.makedirs(directory, exist_ok=True)

    channel_width = int(round(args.bandwidth / args.frequency))
    latency_ns = args.latency_cycles / args.frequency
    failed_nodes = parse_failed_nodes(args.failed_nodes)
    failed_edges = parse_failed_edges(args.failed_links)
    mesh = Mesh2D(
        args.mesh_rows,
        args.mesh_cols,
        latency_ns,
        args.bandwidth,
        failed_nodes=failed_nodes,
        failed_edges=failed_edges,
    )
    water_context = None
    demand_mesh = mesh
    if mesh.has_faults and args.method == "water":
        from alltoall_algorithms.water_faults import prepare_fault_routes, participant_mesh
        try:
            water_context, _ = prepare_fault_routes(mesh)
            demand_mesh = participant_mesh(mesh, water_context)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"  offline Water routes: {water_context.build_us:.3f} us; "
              f"participants={list(water_context.participants)}; "
              f"excluded_live_nodes={list(water_context.excluded_nodes)}")
    if mesh.has_faults:
        try:
            ensure_method_supports(args.method, mesh)
        except UnsupportedTopologyError as exc:
            parser.error(str(exc))
        if args.method != "water" and not mesh.is_connected():
            parser.error(
                "surviving topology is disconnected; AllToAll is impossible"
            )

    participants = len(demand_mesh.alive_card_ids())
    if participants <= 0:
        parser.error("AllToAll requires at least one surviving participant")
    if (
        args.method == "mpipairwise"
        and not args.only_sim
        and participants > 1
        and participants & (participants - 1)
    ):
        parser.error(
            f"{args.method} XOR exchange requires a power-of-two number "
            f"of participating ranks, got {participants}"
        )
    alltoallv_demands = None
    prepared_demands: PreparedDemands | None = None
    raw_alltoallv_demands = None
    volume_scale_bits = (
        8 if args.alltoallv_volume_unit == "bytes" else 1
    )
    if alltoallv_input is not None:
        try:
            raw_alltoallv_demands = load_demands(
                matrix_csv=args.alltoallv_csv,
                demands_json=args.alltoallv_json,
            )
            prepared_demands = prepare_demands(
                demand_mesh,
                raw_alltoallv_demands,
                volume_scale_bits=volume_scale_bits,
                min_total_bits=round(
                    args.alltoallv_min_data_mb * 1024 * 1024 * 8
                ),
                allow_empty=args.method == "water",
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        alltoallv_demands = prepared_demands.bits
        volume_scale_bits = 1
        data_bits = prepared_demands.routed_total_bits
        data_kb = data_bits / 8 / 1024
        pair_bits = None
        vertical = horizontal = None
        optimal_slots = optimal_time = None
        pass_fault_bound = False
    else:
        data_kb = _data_kb(args)
        data_bits = kb_to_bits(data_kb)
        pair_bits = alltoall_pair_bits(data_bits, participants)
        reference_paths = all_pair_link_paths(mesh)
        pass_fault_bound = mesh.has_faults and args.method == "pass"
        if pass_fault_bound:
            vertical = horizontal = None
            optimal_slots = max(
                pass_fractional_link_loads(mesh, pass_paths(mesh)).values(),
                default=0,
            )
            optimal_time = (
                float(optimal_slots) * pair_bits / mesh.link_bandwidth
                + mesh.link_latency
            )
        elif mesh.has_faults:
            vertical = horizontal = None
            optimal_slots = path_slot_lower_bound(reference_paths)
            optimal_time = alltoall_path_time_lower_bound(
                reference_paths,
                pair_bits,
                mesh.link_bandwidth,
                mesh.link_latency,
            )
        else:
            vertical, horizontal, optimal_slots = middle_link_load(
                mesh.rows, mesh.cols
            )
            optimal_time = alltoall_time_lower_bound(
                mesh.rows,
                mesh.cols,
                pair_bits,
                mesh.link_bandwidth,
                mesh.link_latency,
            )

    collective_name = "AllToAllV" if alltoallv_input is not None else "AllToAll"
    print(
        f"=== {collective_name} {args.method}: {mesh.rows}x{mesh.cols}, "
        f"aggregate_data={data_kb:g} KB, backend={args.backend} ==="
    )
    if alltoallv_input is not None:
        assert alltoallv_demands is not None
        assert raw_alltoallv_demands is not None
        assert prepared_demands is not None
        print(
            f"  demand_file={alltoallv_input}, "
            f"entries={len(alltoallv_demands)}, "
            f"input_volume={sum(raw_alltoallv_demands.values())} "
            f"{args.alltoallv_volume_unit}, "
            f"routed_volume={prepared_demands.routed_total_bits} bits, "
            f"dropped_local={prepared_demands.dropped_local_bits} bits, "
            "dropped_unavailable="
            f"{prepared_demands.dropped_unavailable_bits} bits"
        )
        if prepared_demands.was_scaled:
            print(
                f"  scaled routed AllToAllV volume from "
                f"{prepared_demands.scaled_from_bits} to "
                f"{prepared_demands.routed_total_bits} bits "
                f"(factor={float(prepared_demands.scale):.6g})"
            )
        if mesh.has_faults:
            print(
                f"  faults: failed_nodes={sorted(mesh.failed_nodes)}, "
                f"failed_physical_links={args.failed_links or '-'}, "
                f"P_alive={participants}/{mesh.num_cards}"
            )
        print(
            "  weighted demands are normalized before method-specific "
            "planning; no uniform middle-link bound is assumed"
        )
    elif mesh.has_faults:
        print(
            f"  faults: failed_nodes={sorted(mesh.failed_nodes)}, "
            f"failed_physical_links={args.failed_links or '-'}, "
            f"P_alive={participants}/{mesh.num_cards}"
        )
        bound_kind = (
            "optimal_fractional"
            if pass_fault_bound
            else "selected_route"
        )
        print(
            f"  pair={pair_bits} bits (=ceil(D/{participants}^2)), "
            f"{bound_kind}_congestion={optimal_slots}, "
            f"{bound_kind}_time_bound={optimal_time:.0f} ns"
        )
    else:
        assert pair_bits is not None
        print(
            f"  pair={pair_bits} bits (=ceil(D/{participants}^2)), "
            f"middle_vertical={vertical}, middle_horizontal={horizontal}, "
            f"optimal_slots={optimal_slots}, "
            f"time_lower_bound={optimal_time:.0f} ns"
        )

    is_ir = args.method in IR_NATIVE_METHODS
    traffic_name = (
        _safe_traffic_name(
            alltoallv_input,
            args.alltoallv_volume_unit,
            args.alltoallv_min_data_mb,
        )
        if alltoallv_input is not None
        else _safe_size_name(data_kb)
    )
    collective_slug = (
        "alltoallv" if alltoallv_input is not None else "alltoall"
    )
    method_slug = (
        f"bald_bt{args.bald_iterations}"
        + ("" if args.bald_implementation == "python" else f"_{args.bald_implementation}")
        if args.method == "bald" and args.bald_iterations > 0
        else args.method
    )
    base_name = (
        f"{collective_slug}_{method_slug}_{args.backend}_{mesh.rows}x{mesh.cols}_"
        f"bw{args.bandwidth:g}_f{args.frequency:g}_"
        f"lat{args.latency_cycles}_ip{args.injection_ports}_"
        f"t{args.num_threads}_{traffic_name}{fault_tag(mesh)}"
    )
    trace_path = os.path.join(args.trace_dir, base_name + ".trace")
    cfg_path = os.path.join(args.cfg_dir, base_name + ".cfg")
    script_path = os.path.join(args.script_dir, "run_" + base_name + ".sh")
    log_path = os.path.join(args.log_dir, base_name + ".txt")
    solver_dir = args.solver_artifact_dir or os.path.join(
        args.script_dir, base_name + "_solver"
    )

    graph: TaskGraph | None = None
    events = None
    algo_time_ms = 0.0
    if not args.only_sim:
        started = time.perf_counter()
        method = _method(args)
        if args.method == "route_bypass":
            events, _, _, _ = method(mesh, data_bits, mode="bypass")
        elif args.method == "route_perhop":
            events, _, _, _ = method(mesh, data_bits, mode="perhop")
        elif args.method == "river":
            graph = method(
                mesh,
                data_bits,
                verbose=True,
                require_optimal=args.require_optimal,
            )
        elif args.method == "twodline":
            graph = method(mesh, data_bits, verbose=True)
        elif args.method == "calendar":
            graph = method(mesh, data_bits, verbose=True)
        elif args.method == "water":
            graph = method(
                mesh,
                data_bits,
                verbose=True,
                demands=alltoallv_demands,
                volume_scale_bits=volume_scale_bits,
            )
        elif args.method == "bald":
            graph = method(
                mesh,
                data_bits,
                verbose=True,
                demands=alltoallv_demands,
                volume_scale_bits=volume_scale_bits,
                backtrack_iterations=args.bald_iterations,
                backtrack_seed=args.bald_seed,
                implementation=args.bald_implementation,
                backtrack_acceptance=args.bald_acceptance,
                pieces=args.bald_pieces,
            )
        elif args.method in {"direct", "key", "pass"}:
            graph = method(mesh, data_bits, verbose=True)
        elif args.method == "teccl":
            graph = method(
                mesh,
                data_bits,
                verbose=True,
                num_chunks=1,
                num_epochs=-1,
                time_limit_hrs=args.teccl_time_limit_hrs,
                solution_limit=args.teccl_solution_limit,
                teccl_threads=args.teccl_threads,
                artifact_dir=solver_dir,
                demands=alltoallv_demands,
                demands_prepared=alltoallv_demands is not None,
            )
        else:
            if alltoallv_input is not None:
                events, _, _, _ = method(
                    mesh,
                    data_bits,
                    demands=alltoallv_demands,
                    volume_scale_bits=volume_scale_bits,
                )
            else:
                events, _, _, _ = method(mesh, data_bits)
        wall_algo_time_ms = (time.perf_counter() - started) * 1000.0
        algo_time_ms = wall_algo_time_ms
        if graph is not None and not isinstance(graph, TaskGraph):
            raise TypeError(
                f"{args.method} returned {type(graph).__name__}, expected TaskGraph"
            )
        count = len(graph.tasks) if graph is not None else len(events)
        unit = "tasks" if graph is not None else "events"
        print(f"  generated {count} {unit} (algorithm={algo_time_ms:.2f} ms)")

        if mesh.has_faults:
            violations = (
                verify_graph_no_dead_usage(graph, mesh)
                if graph is not None
                else verify_events_no_dead_usage(events, mesh)
            )
            if violations:
                details = "\n".join(
                    f"    - {violation}" for violation in violations[:10]
                )
                raise RuntimeError(
                    f"fault validation found {len(violations)} "
                    f"violation(s):\n{details}"
                )
            print(
                f"  fault check: OK ({participants} survivors, "
                "no failed component usage)"
            )

        if args.backend == "meshsim":
            base_cfg = args.config or os.path.join(
                _PROJECT_ROOT, "input/cfg/mesh2d_2x2.cfg"
            )
            if graph is not None:
                graph.to_meshsim(
                    trace_path,
                    cfg_path,
                    script_path,
                    config=base_cfg,
                    binary="./build/trace_demo",
                    topology="mesh2d",
                    mesh_rows=mesh.rows,
                    mesh_cols=mesh.cols,
                    link_bandwidth=args.bandwidth,
                    link_latency=latency_ns,
                    num_threads=args.num_threads,
                )
            else:
                export_multitask_trace([(base_name, events)], trace_path)
                meshsim_config(
                    base=base_cfg,
                    directory=args.cfg_dir,
                    name=os.path.basename(cfg_path),
                    topology="mesh2d",
                    mesh_rows=mesh.rows,
                    mesh_cols=mesh.cols,
                    link_bandwidth=args.bandwidth,
                    link_latency=latency_ns,
                    num_threads=args.num_threads,
                )
        else:
            if graph is not None:
                graph.to_booksim(
                    trace_path,
                    cfg_path,
                    script_path,
                    config=(
                        args.config
                        or os.path.join(
                            _PROJECT_ROOT,
                            "input/cfg/booksim/cmesh_default.cfg",
                        )
                    ),
                    flit_width=channel_width,
                    topology="cmesh",
                    binary=args.booksim_bin,
                    output_log=log_path,
                    routing_delay=args.latency_cycles,
                    injection_ports=args.injection_ports,
                )
            else:
                legacy_graph = _legacy_events_to_task_graph(events, mesh)
                legacy_graph.to_booksim(
                    trace_path,
                    cfg_path,
                    script_path,
                    config=(
                        args.config
                        or os.path.join(
                            _PROJECT_ROOT,
                            "input/cfg/booksim/cmesh_default.cfg",
                        )
                    ),
                    flit_width=channel_width,
                    topology="cmesh",
                    binary=args.booksim_bin,
                    output_log=log_path,
                    routing_delay=args.latency_cycles,
                    injection_ports=args.injection_ports,
                )

        timing_path = os.path.join(
            args.log_dir, base_name + "_algorithm_time.txt"
        )
        with open(timing_path, "w") as handle:
            handle.write(f"Algorithm time: {algo_time_ms:.6f} ms\n")
            handle.write(f"Method: {args.method}\n")
            handle.write(f"Trace: {trace_path}\n")
        print(f"  trace: {trace_path}")
        print(f"  cfg:   {cfg_path}")

    if args.only_trace:
        return

    required = [trace_path, cfg_path]
    if is_ir:
        required.append(script_path)
    for path in required:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"simulation artifact not found: {path}")

    if args.backend == "meshsim":
        sim_time, wall = _run_meshsim(
            trace_path,
            cfg_path,
            log_path,
            overrides={"latency_hidden": "true"} if args.latency_hidden else {},
            algo_time_ms=algo_time_ms,
        )
        program_time_ms = (time.perf_counter() - program_started) * 1000.0
        with open(log_path, "a") as handle:
            handle.write(f"\nProgram time: {program_time_ms:.2f} ms\n")
        print(
            f"  sim_time={sim_time:.1f} ns, wall={wall:.2f} ms, "
            f"program={program_time_ms:.2f} ms"
        )
    else:
        tmp_log, cycles, avg_latency, wall = _run_booksim_simulation(
            trace_path, cfg_path, args.log_dir, args.booksim_bin
        )
        sim_time = cycles / args.frequency
        if os.path.abspath(tmp_log) != os.path.abspath(log_path):
            os.replace(tmp_log, log_path)
        with open(log_path) as handle:
            existing = handle.read()
        program_time_ms = (time.perf_counter() - program_started) * 1000.0
        with open(log_path, "w") as handle:
            handle.write(f"Algo time: {algo_time_ms:.2f} ms\n")
            handle.write(f"Program time: {program_time_ms:.2f} ms\n")
            handle.write(existing)
        print(
            f"  cycles={cycles}, sim_time={sim_time:.1f} ns, "
            f"avg_lat={avg_latency:.1f}, wall={wall:.2f} ms, "
            f"program={program_time_ms:.2f} ms"
        )
    if alltoallv_input is not None and sim_time > 0:
        effective_bandwidth_gb_s = data_bits / 8 / sim_time
        with open(log_path, "a") as handle:
            handle.write(
                "\nAllToAllV routed volume: "
                f"{data_bits} bits\n"
                "AllToAllV effective bandwidth: "
                f"{effective_bandwidth_gb_s:.9f} GB/s\n"
            )
        print(
            f"  routed_bandwidth={effective_bandwidth_gb_s:.3f} GB/s "
            f"({data_bits} delivered bits)"
        )
    print(f"  log: {log_path}")


if __name__ == "__main__":
    # Online routing uses the shared MeshSim/BookSim runner for both collectives.
    if any(arg == "--routing" or arg.startswith("--routing=") for arg in sys.argv[1:]):
        from adaptive_routing.runner import main as adaptive_main
        raise SystemExit(adaptive_main(default_collective="alltoall"))
    main()
