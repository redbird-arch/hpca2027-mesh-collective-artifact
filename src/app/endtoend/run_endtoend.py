#!/usr/bin/env python3
"""Prepare, execute, and summarize the Qwen end-to-end experiments.

Computation is analytical and communication is always measured by MeshSim.  The
runner is deliberately resumable: ``prepare`` writes a case manifest, ``run``
executes missing manifest rows, and ``summarize`` assembles only complete bars.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "app"))

from endtoend.model import (  # noqa: E402
    Hardware,
    dense_layer_compute,
    load_json,
    load_trace_case,
    matrix_bytes,
    matrix_volume,
    moe_layer_compute,
    transpose,
    write_meshsim_matrix,
)


DEFAULT_CONFIG = APP_ROOT / "configs" / "default.json"
DENSE_COLLECTIVES_PER_LAYER = 2   # AllGathers (and ReduceScatters) per transformer layer under TP + SP

ANALYTIC_FIELDS = [
    "kind", "model", "phase", "batch_size", "layer", "sample_index",
    "construction", "source_trace", "global_sequences", "global_tokens",
    "sequence_length", "context_length", "activation_bytes",
    "attention_compute_ns", "mlp_compute_ns", "attention_router_compute_ns",
    "expert_compute_ns", "max_source_tokens", "max_destination_assignments",
    "local_traffic_bytes", "remote_traffic_bytes",
]

CASE_FIELDS = [
    "case_id", "kind", "model", "phase", "batch_size", "layer",
    "collective", "method", "fault", "failed_link", "data_bytes",
    "effective_mesh", "effective_devices", "effective_parallel_degree",
    "topology_policy", "drained_dimension", "drained_index",
    "traffic_csv", "command_json",
]

COMM_FIELDS = [
    "case_id", "status", "sim_time_ns", "process_wall_ms", "returncode",
    "peak_rss_mb", "error_tail",
]

SUMMARY_FIELDS = [
    "kind", "model", "phase", "batch_size", "fault", "method",
    "failed_link",
    "effective_mesh", "effective_devices", "effective_parallel_degree",
    "topology_policy", "drained_dimension", "drained_index",
    "attention_compute_ns", "mlp_compute_ns", "attention_router_compute_ns",
    "expert_compute_ns", "allgather_ns", "reducescatter_ns",
    "dispatch_alltoallv_ns", "combine_alltoallv_ns", "compute_ns",
    "communication_ns", "total_ns", "speedup_vs_bald",
]


def parse_csv_set(value: str | None, cast=str) -> set:
    if not value:
        return set()
    return {cast(item.strip()) for item in value.split(",") if item.strip()}


def write_csv(path: Path, fields: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def resolve_repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_experiment(path: Path, args: argparse.Namespace) -> tuple[dict, dict, dict]:
    config = load_json(path)
    if args.bandwidth_GBps is not None:
        config["mesh"]["link_bandwidth_GBps"] = args.bandwidth_GBps
    if args.latency_ns is not None:
        config["mesh"]["link_latency_ns"] = args.latency_ns
    if args.compute_utilization is not None:
        config["accelerator"]["compute_utilization"] = args.compute_utilization
    if args.num_threads is not None:
        config["execution"]["num_threads"] = args.num_threads

    config_dir = path.parent
    dense_model_path = Path(config["dense"]["model"])
    moe_model_path = Path(config["moe"]["model"])
    if not dense_model_path.is_absolute():
        dense_model_path = config_dir.parent / dense_model_path
    if not moe_model_path.is_absolute():
        moe_model_path = config_dir.parent / moe_model_path
    return config, load_json(dense_model_path), load_json(moe_model_path)


def selected_values(config: dict, args: argparse.Namespace) -> tuple[set[str], set[str], dict[str, list[int]], set[str]]:
    kinds = parse_csv_set(args.kinds) or {"dense", "moe"}
    phases = parse_csv_set(args.phases) or {"prefill", "decode"}
    faults = parse_csv_set(args.faults) or {"healthy", "failed"}
    invalid = kinds - {"dense", "moe"}
    if invalid:
        raise ValueError(f"unknown kinds: {sorted(invalid)}")
    if phases - {"prefill", "decode"}:
        raise ValueError(f"unknown phases: {sorted(phases)}")
    if faults - {"healthy", "failed"}:
        raise ValueError(f"unknown faults: {sorted(faults)}")
    override_batches = sorted(parse_csv_set(args.batches, int))
    batches = {
        phase: (
            override_batches
            if override_batches
            else list(config["workload"][f"{phase}_batches"])
        )
        for phase in phases
    }
    return kinds, phases, batches, faults


def ordered_members(selected: set[str], preferred: tuple[str, ...]) -> list[str]:
    """Return selected values in an explicit experiment order."""
    return [value for value in preferred if value in selected]


def compact_mesh_for_failed_stripe(
    rows: int,
    cols: int,
    failed_link: str,
) -> dict[str, int | str]:
    """Compact away the row/column containing one failed physical link."""
    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", failed_link)
    if match is None:
        raise ValueError(f"expected one failed link 'u-v', got {failed_link!r}")
    first, second = (int(value) for value in match.groups())
    node_count = rows * cols
    if not (0 <= first < node_count and 0 <= second < node_count):
        raise ValueError(
            f"failed link {first}-{second} is outside a {rows}x{cols} mesh"
        )
    first_row, first_col = divmod(first, cols)
    second_row, second_col = divmod(second, cols)
    if first_row == second_row and abs(first_col - second_col) == 1:
        if rows <= 1:
            raise ValueError("cannot drain the only mesh row")
        return {
            "rows": rows - 1,
            "cols": cols,
            "drained_dimension": "row",
            "drained_index": first_row,
        }
    if first_col == second_col and abs(first_row - second_row) == 1:
        if cols <= 1:
            raise ValueError("cannot drain the only mesh column")
        return {
            "rows": rows,
            "cols": cols - 1,
            "drained_dimension": "column",
            "drained_index": first_col,
        }
    raise ValueError(
        f"failed link {first}-{second} is not one adjacent mesh edge on {rows}x{cols}"
    )


def method_topology(config: dict, kind: str, method: str, fault: str) -> dict:
    """Resolve the physical/logical mesh used by one end-to-end method."""
    mesh = config["mesh"]
    rows, cols = int(mesh["rows"]), int(mesh["cols"])
    base_degree = int(config["dense"]["tp_degree"] if kind == "dense" else config["moe"]["ep_degree"])
    result = {
        "rows": rows,
        "cols": cols,
        "effective_devices": rows * cols,
        "effective_parallel_degree": base_degree,
        "topology_policy": "intact" if fault == "healthy" else "retain_mesh_fault_routing",
        "drained_dimension": "",
        "drained_index": "",
        "pass_failed_link": fault == "failed",
    }
    if fault != "failed":
        return result
    policy = config.get(kind, {}).get("fault_policy_by_method", {}).get(method)
    if policy is None:
        return result
    if policy != "drain_failed_stripe":
        raise ValueError(f"unknown fault policy {policy!r} for {kind}/{method}")
    compact = compact_mesh_for_failed_stripe(rows, cols, str(mesh["failed_link"]))
    result.update(compact)
    result.update({
        "effective_devices": int(compact["rows"]) * int(compact["cols"]),
        "effective_parallel_degree": int(compact["rows"]) * int(compact["cols"]),
        "topology_policy": policy,
        "pass_failed_link": False,
    })
    return result


def runner_method_args(config: dict, method: str, collective: str = "alltoallv") -> list[str]:
    """Translate an end-to-end method label into runner ``--method`` flags.

    ``bald_bt`` is BALD with the BusyBarn backtracking refinement.
    """
    execution = config["execution"]
    if method == "bald_bt":
        return ["--method", "bald",
                "--bald-iterations", str(int(execution.get("bald_iterations", 1000))),
                "--bald-seed", str(int(execution.get("bald_seed", 123))),
                "--bald-implementation", str(execution.get("bald_implementation", "cpp"))] + (
                ["--bald-acceptance", str(execution.get("bald_acceptance", "busybarn")),
                 "--bald-pieces", str(execution.get("bald_pieces", 1))] if collective != "allgather" else [])
    return ["--method", method]


def common_runner_args(
    config: dict,
    output: Path,
    fault: str,
    topology: dict | None = None,
) -> list[str]:
    mesh = config["mesh"]
    execution = config["execution"]
    topology = topology or method_topology(config, "dense", "", fault)
    args = [
        "--mesh-rows", str(topology["rows"]),
        "--mesh-cols", str(topology["cols"]),
        # Algorithm runners consume Gbit/s; the experiment config uses GB/s.
        "--bandwidth", str(float(mesh["link_bandwidth_GBps"]) * 8.0),
        "--frequency", "1.0",
        "--latency-cycles", str(int(mesh["link_latency_ns"])),
        "--backend", str(execution["backend"]),
        "--num-threads", str(int(execution["num_threads"])),
        "--trace-dir", str(output / "artifacts" / "traces"),
        "--cfg-dir", str(output / "artifacts" / "cfg"),
        "--log-dir", str(output / "artifacts" / "logs"),
        "--script-dir", str(output / "artifacts" / "scripts"),
    ]
    if fault == "failed" and topology["pass_failed_link"]:
        args.extend(["--failed-links", str(mesh["failed_link"])])
    if mesh.get("latency_hidden"):
        args.append("--latency-hidden")
    return args


def prepare(args: argparse.Namespace, config: dict, dense_model: dict, moe_model: dict, output: Path) -> None:
    kinds, phases, batches, faults = selected_values(config, args)
    workload = config["workload"]
    trace_root = resolve_repo_path(workload["trace_root"])
    sample = int(workload["sample_index"])
    hardware = Hardware(
        float(config["accelerator"]["peak_bf16_tflops"]),
        float(config["accelerator"]["compute_utilization"]),
    )
    selected_layers = sorted(parse_csv_set(args.layers, int))
    method_filter = parse_csv_set(args.methods)
    analytic_rows: list[dict] = []
    cases: list[dict] = []
    trace_cache: dict[tuple[str, int, int], object] = {}

    def trace(phase: str, batch: int, layer: int):
        key = (phase, batch, layer)
        if key not in trace_cache:
            trace_cache[key] = load_trace_case(
                trace_root,
                phase,
                batch,
                layer,
                sample,
                prefill_base_batch=int(workload["prefill_base_batch"]),
                decode_base_batch=int(workload["decode_base_batch"]),
                native_decode_batches=workload["native_decode_batches"],
                top_k=int(moe_model["num_experts_per_tok"]),
            )
        return trace_cache[key]

    if "dense" in kinds:
        tp = int(config["dense"]["tp_degree"])
        layers = int(dense_model["num_hidden_layers"])
        methods = [m for m in config["dense"]["methods"] if not method_filter or m in method_filter]
        for phase in sorted(phases):
            for batch in batches[phase]:
                workload_case = trace(phase, batch, 1)
                compute = dense_layer_compute(dense_model, workload_case, hardware, tp)
                activation_bytes = round(
                    workload_case.global_tokens
                    * int(dense_model["hidden_size"])
                    * int(config["accelerator"]["dtype_bytes"])
                )
                analytic_rows.append({
                    "kind": "dense",
                    "model": "Qwen3-32B",
                    "phase": phase,
                    "batch_size": batch,
                    "layer": 0,
                    "sample_index": sample,
                    "construction": workload_case.construction,
                    "source_trace": os.path.relpath(workload_case.source_path, REPO_ROOT.parent),
                    "global_sequences": workload_case.global_sequences,
                    "global_tokens": workload_case.global_tokens,
                    "sequence_length": workload_case.sequence_length,
                    "context_length": workload_case.context_length,
                    "activation_bytes": activation_bytes,
                    "attention_compute_ns": compute["attention_compute_ns"] * layers,
                    "mlp_compute_ns": compute["mlp_compute_ns"] * layers,
                    "attention_router_compute_ns": 0,
                    "expert_compute_ns": 0,
                    "max_source_tokens": 0,
                    "max_destination_assignments": 0,
                    "local_traffic_bytes": 0,
                    "remote_traffic_bytes": 0,
                })
                for fault in ordered_members(faults, ("healthy", "failed")):
                    for method in methods:
                        topology = method_topology(config, "dense", method, fault)
                        case_id = f"dense_{phase}_bs{batch}_{fault}_{method}_allgather"
                        command = [
                            sys.executable,
                            str(REPO_ROOT / "app/allgather_algorithms/allgather_runner.py"),
                            *runner_method_args(config, method, "allgather"),
                            "--data-kb", f"{activation_bytes / 1024.0:.12g}",
                            *common_runner_args(config, output, fault, topology),
                        ]
                        cases.append({
                            "case_id": case_id,
                            "kind": "dense",
                            "model": "Qwen3-32B",
                            "phase": phase,
                            "batch_size": batch,
                            "layer": 0,
                            "collective": "allgather",
                            "method": method,
                            "fault": fault,
                            "failed_link": config["mesh"]["failed_link"] if fault == "failed" else "",
                            "data_bytes": activation_bytes,
                            "effective_mesh": f"{topology['rows']}x{topology['cols']}",
                            "effective_devices": topology["effective_devices"],
                            "effective_parallel_degree": topology["effective_parallel_degree"],
                            "topology_policy": topology["topology_policy"],
                            "drained_dimension": topology["drained_dimension"],
                            "drained_index": topology["drained_index"],
                            "traffic_csv": "",
                            "command_json": json.dumps(command),
                        })

    if "moe" in kinds:
        payload = int(config["moe"]["payload_bytes_per_assignment"])
        model_layers = int(moe_model["num_hidden_layers"])
        layers = selected_layers or list(range(1, model_layers + 1))
        if any(layer < 1 or layer > model_layers for layer in layers):
            raise ValueError(f"MoE layers must be in [1, {model_layers}]")
        methods = [m for m in config["moe"]["methods"] if not method_filter or m in method_filter]
        for phase in sorted(phases):
            for batch in batches[phase]:
                for layer in layers:
                    workload_case = trace(phase, batch, layer)
                    compute = moe_layer_compute(moe_model, workload_case, hardware)
                    dispatch = matrix_bytes(workload_case.assignment_matrix_32, payload)
                    combine = transpose(dispatch)
                    traffic_dir = output / "traffic" / phase / f"bs{batch}"
                    dispatch_path = traffic_dir / f"layer{layer:02d}_dispatch.csv"
                    combine_path = traffic_dir / f"layer{layer:02d}_combine.csv"
                    write_meshsim_matrix(dispatch_path, dispatch)
                    write_meshsim_matrix(combine_path, combine)
                    total_bytes, local_bytes, remote_bytes = matrix_volume(dispatch)
                    analytic_rows.append({
                        "kind": "moe",
                        "model": "Qwen3-30B-A3B",
                        "phase": phase,
                        "batch_size": batch,
                        "layer": layer,
                        "sample_index": sample,
                        "construction": workload_case.construction,
                        "source_trace": os.path.relpath(workload_case.source_path, REPO_ROOT.parent),
                        "global_sequences": workload_case.global_sequences,
                        "global_tokens": workload_case.global_tokens,
                        "sequence_length": workload_case.sequence_length,
                        "context_length": workload_case.context_length,
                        "activation_bytes": total_bytes,
                        "attention_compute_ns": 0,
                        "mlp_compute_ns": 0,
                        "attention_router_compute_ns": compute["attention_router_compute_ns"],
                        "expert_compute_ns": compute["expert_compute_ns"],
                        "max_source_tokens": compute["max_source_tokens"],
                        "max_destination_assignments": compute["max_destination_assignments"],
                        "local_traffic_bytes": local_bytes,
                        "remote_traffic_bytes": remote_bytes,
                    })
                    for collective, traffic_path in (
                        ("dispatch", dispatch_path), ("combine", combine_path)
                    ):
                        for fault in ordered_members(faults, ("healthy", "failed")):
                            for method in methods:
                                topology = method_topology(config, "moe", method, fault)
                                case_id = (
                                    f"moe_{phase}_bs{batch}_l{layer:02d}_{fault}_"
                                    f"{method}_{collective}"
                                )
                                command = [
                                    sys.executable,
                                    str(REPO_ROOT / "app/alltoall_algorithms/alltoall_runner.py"),
                                    *runner_method_args(config, method),
                                    "--alltoallv-csv", str(traffic_path),
                                    "--alltoallv-volume-unit", "bytes",
                                    *common_runner_args(config, output, fault, topology),
                                ]
                                cases.append({
                                    "case_id": case_id,
                                    "kind": "moe",
                                    "model": "Qwen3-30B-A3B",
                                    "phase": phase,
                                    "batch_size": batch,
                                    "layer": layer,
                                    "collective": collective,
                                    "method": method,
                                    "fault": fault,
                                    "failed_link": config["mesh"]["failed_link"] if fault == "failed" else "",
                                    "data_bytes": remote_bytes,
                                    "effective_mesh": f"{topology['rows']}x{topology['cols']}",
                                    "effective_devices": topology["effective_devices"],
                                    "effective_parallel_degree": topology["effective_parallel_degree"],
                                    "topology_policy": topology["topology_policy"],
                                    "drained_dimension": topology["drained_dimension"],
                                    "drained_index": topology["drained_index"],
                                    "traffic_csv": str(traffic_path.relative_to(output)),
                                    "command_json": json.dumps(command),
                                })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "analytic.csv", ANALYTIC_FIELDS, analytic_rows)
    write_csv(output / "cases.csv", CASE_FIELDS, cases)
    resolved = dict(config)
    resolved["derived"] = {
        "effective_bf16_tflops": hardware.effective_tflops,
        "bandwidth_Gbps_passed_to_meshsim": float(config["mesh"]["link_bandwidth_GBps"]) * 8.0,
        "dense_kv_replication_note": (
            "Four-way KV replication is an idealized zero-cost layout assumption; "
            "logical attention FLOPs are divided by the method's effective TP and "
            "no extra collective is added. TIDAMesh drains the failed-link row or "
            "column and therefore uses TP=24 on the current 3x8 fallback."
        ),
        "dense_model_layers": int(dense_model["num_hidden_layers"]),
        "moe_model_layers": int(moe_model["num_hidden_layers"]),
        "prepared_analytic_rows": len(analytic_rows),
        "prepared_communication_cases": len(cases),
    }
    (output / "resolved_config.json").write_text(json.dumps(resolved, indent=2) + "\n")
    print(f"Prepared {len(analytic_rows)} analytical rows and {len(cases)} MeshSim cases in {output}")


def run_cases(args: argparse.Namespace, output: Path) -> None:
    cases = read_csv(output / "cases.csv")
    if not cases:
        raise FileNotFoundError(f"no prepared cases at {output / 'cases.csv'}")
    existing_rows = read_csv(output / "communication.csv")
    complete = {row["case_id"] for row in existing_rows if row["status"] == "ok"}
    results = {row["case_id"]: row for row in existing_rows}
    selected_ids = parse_csv_set(args.case_ids)
    memory_limit_gb = args.memory_limit_gb
    case_timeout_seconds = args.case_timeout_seconds
    if memory_limit_gb is None or case_timeout_seconds is None:
        resolved = load_json(output / "resolved_config.json")
        execution = resolved["execution"]
        if memory_limit_gb is None:
            memory_limit_gb = float(execution.get("memory_limit_gb", 4.0))
        if case_timeout_seconds is None:
            case_timeout_seconds = int(execution.get("case_timeout_seconds", 600))
    memory_limit_bytes = int(float(memory_limit_gb) * 1024**3)

    def process_group_rss_bytes(process_group: int) -> int:
        """Return resident bytes for a runner and every child in its process group."""
        result = subprocess.run(
            ["ps", "-axo", "pgid=,rss="],
            capture_output=True,
            text=True,
            check=False,
        )
        total_kib = 0
        for line in result.stdout.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) == process_group:
                total_kib += int(fields[1])
        return total_kib * 1024

    def terminate_group(process: subprocess.Popen) -> None:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def execute_case(command: list[str]) -> tuple[str, int, bool, bool, int]:
        """Run one isolated case with a wall timeout and process-tree RSS cap."""
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            env=child_environment,
        )
        deadline = time.monotonic() + case_timeout_seconds
        peak_rss_bytes = 0
        timed_out = False
        memory_exceeded = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                terminate_group(process)
                break
            try:
                stdout, stderr = process.communicate(timeout=min(0.25, remaining))
                return stdout + stderr, int(process.returncode), False, False, peak_rss_bytes
            except subprocess.TimeoutExpired:
                rss_bytes = process_group_rss_bytes(process.pid)
                peak_rss_bytes = max(peak_rss_bytes, rss_bytes)
                if rss_bytes > memory_limit_bytes:
                    memory_exceeded = True
                    terminate_group(process)
                    break
        stdout, stderr = process.communicate()
        return (
            stdout + stderr,
            124 if timed_out else 137,
            timed_out,
            memory_exceeded,
            peak_rss_bytes,
        )

    child_environment = os.environ.copy()
    child_environment.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    selected = []
    for case in cases:
        case_id = case["case_id"]
        if selected_ids and case_id not in selected_ids:
            continue
        if args.resume and case_id in complete:
            continue
        if args.max_cases is not None and len(selected) >= args.max_cases:
            break
        selected.append(case)

    # Resource limits (setup/limits.env): at most AE_CORES cases at once, on AE_CORES cores, and the
    # memory limits of the running cases sum to at most AE_MEM_GB.  Every case is single-threaded.
    cores = int(os.environ.get("AE_CORES", "1"))
    workers = max(1, min(cores, int(float(os.environ.get("AE_MEM_GB", memory_limit_gb)) // float(memory_limit_gb))))
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:cores]))

    def measure(case: dict) -> dict:
        case_id = case["case_id"]
        command = json.loads(case["command_json"])
        # cases run side by side: each one gets its own working directories
        for position, word in enumerate(command[:-1]):
            if word in ("--trace-dir", "--cfg-dir", "--log-dir", "--script-dir"):
                command[position + 1] = str(Path(command[position + 1]) / case_id)
        started = time.perf_counter()
        try:
            output_text, returncode, timed_out, memory_exceeded, peak_rss_bytes = execute_case(command)
        except (OSError, subprocess.SubprocessError) as error:
            output_text = f"runner launch error: {type(error).__name__}: {error}"
            returncode = 125
            timed_out = False
            memory_exceeded = False
            peak_rss_bytes = 0
        wall_ms = (time.perf_counter() - started) * 1000.0
        for trace in (output / "artifacts" / "traces" / case_id).glob("*"):   # traces are large and not read again
            trace.unlink()
        match = re.search(r"sim_time\s*=\s*([0-9.]+)\s*ns", output_text)
        sim_time = float(match.group(1)) if match else 0.0
        status = (
            "ok" if returncode == 0 and sim_time > 0
            else "timeout" if timed_out
            else "memory_limit" if memory_exceeded
            else "failed"
        )
        return {
            "case_id": case_id,
            "status": status,
            "sim_time_ns": sim_time,
            "process_wall_ms": wall_ms,
            "returncode": returncode,
            "peak_rss_mb": peak_rss_bytes / 1024**2,
            "error_tail": " | ".join(output_text.strip().splitlines()[-8:]) if status != "ok" else "",
        }

    from concurrent.futures import ThreadPoolExecutor

    count = 0
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(measure, selected):          # results arrive in manifest order
            results[row["case_id"]] = row
            count += 1
            if row["status"] != "ok":
                failures += 1
                print(f"[{count}] {row['case_id']}: {row['status']} (exit={row['returncode']})", flush=True)
                if args.fail_fast:
                    raise RuntimeError(row["error_tail"])
            elif count % 200 == 0 or count == len(selected):
                print(f"[{count}/{len(selected)}] cases done", flush=True)
                write_csv(output / "communication.csv", COMM_FIELDS, results.values())
    write_csv(output / "communication.csv", COMM_FIELDS, results.values())
    if failures:
        print(f"{failures} case(s) did not complete; they are recorded with their status", flush=True)
    print(f"Executed {count} case(s); results: {output / 'communication.csv'}")


def summarize(output: Path) -> None:
    analytic = read_csv(output / "analytic.csv")
    cases = read_csv(output / "cases.csv")
    comm = {
        row["case_id"]: float(row["sim_time_ns"])
        for row in read_csv(output / "communication.csv")
        if row["status"] == "ok"
    }
    resolved = load_json(output / "resolved_config.json")
    dense_layers = int(resolved["derived"]["dense_model_layers"])
    dense_base_tp = int(resolved["dense"]["tp_degree"])
    analytic_groups: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for row in analytic:
        analytic_groups[(row["kind"], row["phase"], int(row["batch_size"]))].append(row)
    case_groups: dict[tuple[str, str, int, str, str], list[dict]] = defaultdict(list)
    for row in cases:
        key = (
            row["kind"], row["phase"], int(row["batch_size"]),
            row["fault"], row["method"],
        )
        case_groups[key].append(row)

    rows: list[dict] = []
    for key, group_cases in sorted(case_groups.items()):
        kind, phase, batch, fault, method = key
        if any(case["case_id"] not in comm for case in group_cases):
            continue
        compute_rows = analytic_groups[(kind, phase, batch)]
        if not compute_rows:
            continue
        representative = group_cases[0]
        effective_parallel_degree = int(representative["effective_parallel_degree"])
        compute_scale = (
            dense_base_tp / effective_parallel_degree if kind == "dense" else 1.0
        )
        base = {
            "kind": kind,
            "model": representative["model"],
            "phase": phase,
            "batch_size": batch,
            "fault": fault,
            "method": method,
            "failed_link": representative["failed_link"],
            "effective_mesh": representative["effective_mesh"],
            "effective_devices": representative["effective_devices"],
            "effective_parallel_degree": effective_parallel_degree,
            "topology_policy": representative["topology_policy"],
            "drained_dimension": representative["drained_dimension"],
            "drained_index": representative["drained_index"],
            "attention_compute_ns": compute_scale * sum(float(row["attention_compute_ns"] or 0) for row in compute_rows),
            "mlp_compute_ns": compute_scale * sum(float(row["mlp_compute_ns"] or 0) for row in compute_rows),
            "attention_router_compute_ns": sum(float(row["attention_router_compute_ns"] or 0) for row in compute_rows),
            "expert_compute_ns": sum(float(row["expert_compute_ns"] or 0) for row in compute_rows),
            "allgather_ns": 0.0,
            "reducescatter_ns": 0.0,
            "dispatch_alltoallv_ns": 0.0,
            "combine_alltoallv_ns": 0.0,
        }
        if kind == "dense":
            # Megatron sequence parallelism: every layer has an AllGather before the
            # attention block and one before the MLP, each followed by a ReduceScatter
            # of the same activation (ReduceScatter is charged the AllGather time).
            value = comm[group_cases[0]["case_id"]] * dense_layers * DENSE_COLLECTIVES_PER_LAYER
            base["allgather_ns"] = value
            base["reducescatter_ns"] = value
        else:
            for case in group_cases:
                field = (
                    "dispatch_alltoallv_ns"
                    if case["collective"] == "dispatch"
                    else "combine_alltoallv_ns"
                )
                base[field] += comm[case["case_id"]]
        compute_ns = sum(base[field] for field in (
            "attention_compute_ns", "mlp_compute_ns",
            "attention_router_compute_ns", "expert_compute_ns",
        ))
        communication_ns = sum(base[field] for field in (
            "allgather_ns", "reducescatter_ns",
            "dispatch_alltoallv_ns", "combine_alltoallv_ns",
        ))
        base["compute_ns"] = compute_ns
        base["communication_ns"] = communication_ns
        base["total_ns"] = compute_ns + communication_ns
        base["speedup_vs_bald"] = ""
        rows.append(base)

    baselines = {
        (row["kind"], row["phase"], row["batch_size"], row["fault"]): row["total_ns"]
        for row in rows if row["method"] == "bald"
    }
    for row in rows:
        baseline = baselines.get((row["kind"], row["phase"], row["batch_size"], row["fault"]))
        if baseline and row["total_ns"]:
            row["speedup_vs_bald"] = baseline / row["total_ns"]
    write_csv(output / "summary.csv", SUMMARY_FIELDS, rows)
    missing = len(case_groups) - len(rows)
    print(f"Wrote {len(rows)} complete end-to-end bars to {output / 'summary.csv'}")
    if missing:
        print(f"Skipped {missing} incomplete method/fault/batch group(s)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=REPO_ROOT.parent / "results" / "fig20_21_endtoend")
    parser.add_argument("--stage", choices=("prepare", "run", "summarize", "all"), default="prepare")
    parser.add_argument("--kinds", help="dense,moe (default: both)")
    parser.add_argument("--phases", help="prefill,decode (default: both)")
    parser.add_argument("--batches", help="optional comma-separated override")
    parser.add_argument("--layers", help="optional MoE layer list, e.g. 1,12,48")
    parser.add_argument("--faults", help="healthy,failed (default: both)")
    parser.add_argument("--methods", help="optional method filter")
    parser.add_argument("--bandwidth-GBps", dest="bandwidth_GBps", type=float)
    parser.add_argument("--latency-ns", type=int)
    parser.add_argument("--compute-utilization", type=float)
    parser.add_argument("--num-threads", type=int)
    parser.add_argument("--memory-limit-gb", type=float)
    parser.add_argument("--case-timeout-seconds", type=int)
    parser.add_argument("--case-ids", help="run only these exact manifest case IDs")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    output = args.output.resolve()
    config, dense_model, moe_model = load_experiment(config_path, args)
    if not 0 < float(config["accelerator"]["compute_utilization"]) <= 1:
        raise ValueError("compute utilization must be in (0, 1]")
    if args.stage in {"prepare", "all"}:
        prepare(args, config, dense_model, moe_model, output)
    if args.stage in {"run", "all"}:
        run_cases(args, output)
    if args.stage in {"summarize", "all"}:
        summarize(output)


if __name__ == "__main__":
    main()
