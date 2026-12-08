#!/usr/bin/env python3
"""Fig. 19: schedule-construction time and achieved fraction of the bound on a 4x4 mesh.

Every method is run once as a warm-up and then ``--repetitions`` times; the median scheduling
time is reported.  The runs are sequential and each is pinned to one core, so run this figure
while nothing else is running.  Communication times are deterministic; scheduling times are
wall-clock measurements and vary with the machine.

TE-CCL needs Gurobi with a licence that allows full-size models.  Without it the TE-CCL runs
fail, the other methods are unaffected, and the figure marks TE-CCL as N/A.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae  # noqa: E402

ROOT = ae.SRC
APP = ae.APP
sys.path.insert(0, str(APP))

from alltoall_algorithms.model import (  # noqa: E402
    alltoall_pair_bits,
    alltoall_time_lower_bound,
)
from alltoall_algorithms.water import _cut_bound  # noqa: E402


DEFAULT_SOURCE = ae.DATA / "olmoe_alltoallv_4x8/olmoe_decode_bs4096_layer05_dispatch.csv"
DEFAULT_OUTPUT = ae.RESULTS / "fig19_scheduling_cost"
AG_RUNNER = ROOT / "app/allgather_algorithms/allgather_runner.py"
AT_RUNNER = ROOT / "app/alltoall_algorithms/alltoall_runner.py"

ALGORITHM_RE = re.compile(r"(?:algorithm|algo)\s*=\s*([0-9.]+)\s*ms")
SIM_TIME_RE = re.compile(r"sim_time\s*=\s*([0-9.]+)\s*ns")

RAW_FIELDS = (
    "collective", "method", "repetition", "measured", "status",
    "scheduling_time_us", "communication_time_ns", "peak_rss_kib",
    "elapsed_seconds", "return_code", "command", "stdout_file",
)
SUMMARY_FIELDS = (
    "collective", "method", "status", "scheduling_time_us",
    "repetitions", "peak_rss_kib", "communication_time_ns",
    "bound_time_ns", "bound_efficiency", "mesh", "aggregate_bytes",
    "bandwidth_gb_s", "latency_ns", "workload",
)


@dataclass(frozen=True)
class MethodCase:
    collective: str
    method: str


@dataclass(frozen=True)
class ProcessResult:
    status: str
    return_code: int
    peak_rss_kib: int
    elapsed_seconds: float
    stdout: str


CASES = (
    MethodCase("allgather", "wave"),
    MethodCase("allgather", "wheel"),
    MethodCase("allgather", "bald"),
    MethodCase("allgather", "bald_bt"),
    MethodCase("allgather", "teccl"),
    MethodCase("alltoall", "twodline"),
    MethodCase("alltoall", "water"),
    MethodCase("alltoall", "bald"),
    MethodCase("alltoall", "bald_bt"),
    MethodCase("alltoall", "teccl"),
    MethodCase("alltoallv", "water"),
    MethodCase("alltoallv", "bald"),
    MethodCase("alltoallv", "bald_bt"),
    MethodCase("alltoallv", "teccl"),
)

# Runner method names and extra flags behind the cost-figure method labels.
# bald_bt     BALD + 1000 backtracking rounds, native implementation
AT_ONLY_FLAGS = ("--bald-acceptance", "--bald-pieces")
RUNNER_METHOD = {
    "bald": ("bald", ["--bald-implementation", "cpp"]),   # greedy BALD through the native library (no backtracking)
    "bald_bt": ("bald", ["--bald-iterations", "1000", "--bald-seed", "123",
                         "--bald-implementation", "cpp", "--bald-acceptance", "lexicographic",
                         "--bald-pieces", "1"]),
}


def _atomic_tsv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_matrix(path: Path) -> list[list[int]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    matrix = [[int(value) for value in row[1:]] for row in rows[1:]]
    if len(matrix) != 32 or any(len(row) != 32 for row in matrix):
        raise ValueError(f"expected a 32x32 matrix in {path}")
    return matrix


def _write_uniform_workload(destination: Path) -> Path:
    """Write uniform AllToAll as the equivalent AllToAllV demand matrix.

    Each ordered pair carries ``alltoall_pair_bits`` so the matrix reproduces
    exactly the workload the ``--data-gb 1`` methods transport.
    """
    pair_bytes = alltoall_pair_bits(1024**3 * 8, 16) // 8
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["source_card"]
            + [f"destination_card_{node}" for node in range(16)]
        )
        for src in range(16):
            writer.writerow(
                [src] + [0 if src == dst else pair_bytes for dst in range(16)]
            )
    return destination


def _workload_label(source: Path) -> str:
    match = re.fullmatch(
        r"olmoe_(\w+?)_bs(\d+)_layer(\d+)_dispatch", source.stem
    )
    if match is None:
        return f"{source.stem}, folded 4x8->4x4, four levels"
    phase, batch, layer = match.groups()
    return (
        f"OLMoE {phase} BS{batch} layer {int(layer)}, "
        "folded 4x8->4x4, four levels"
    )


def _fold_quantize_workload(source: Path, destination: Path) -> tuple[int, dict]:
    original = _read_matrix(source)
    folded = [[0] * 16 for _ in range(16)]
    for src in range(32):
        folded_src = (src // 8) * 4 + (src % 8) // 2
        for dst in range(32):
            folded_dst = (dst // 8) * 4 + (dst % 8) // 2
            folded[folded_src][folded_dst] += original[src][dst]
    for node in range(16):
        folded[node][node] = 0

    ordered_pairs = sorted(
        (
            (folded[src][dst], src, dst)
            for src in range(16)
            for dst in range(16)
            if src != dst
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    level_by_pair: dict[tuple[int, int], int] = {}
    for rank, (_volume, src, dst) in enumerate(ordered_pairs):
        level_by_pair[(src, dst)] = min(4, rank * 4 // len(ordered_pairs) + 1)
    level_sum = sum(level_by_pair.values())
    target_bytes = 1024**3
    unit_bytes = round(target_bytes / level_sum)
    quantized = [[0] * 16 for _ in range(16)]
    for (src, dst), level in level_by_pair.items():
        quantized[src][dst] = level * unit_bytes

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["source_card"]
            + [f"destination_card_{node}" for node in range(16)]
        )
        for src, row in enumerate(quantized):
            writer.writerow([src, *row])
    temporary.replace(destination)
    demands = {
        (src, dst): quantized[src][dst]
        for src in range(16)
        for dst in range(16)
        if src != dst and quantized[src][dst] > 0
    }
    return sum(demands.values()), demands


_tree_rss_kib = ae._tree_rss_kib


def _terminate(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _run_process(
    command: list[str],
    stdout_file: Path,
    *,
    timeout_seconds: float,
    memory_limit_kib: int,
    pin_core: int | None = None,
) -> ProcessResult:
    stdout_file.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONPATH": str(APP),
        }
    )
    started = time.monotonic()
    peak_rss = 0
    status = "failed"
    with stdout_file.open("w", encoding="utf-8") as output:
        output.write("Command: " + shlex.join(command) + "\n\n")
        output.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        if pin_core is not None:
            os.sched_setaffinity(process.pid, {pin_core})
        while process.poll() is None:
            peak_rss = max(peak_rss, _tree_rss_kib(process.pid))
            elapsed = time.monotonic() - started
            if peak_rss >= memory_limit_kib:
                status = "memory_limit"
                _terminate(process)
                break
            if elapsed >= timeout_seconds:
                status = "timeout"
                _terminate(process)
                break
            time.sleep(0.2)
        return_code = process.wait()
        peak_rss = max(peak_rss, _tree_rss_kib(process.pid))
        if status not in {"memory_limit", "timeout"}:
            status = "completed" if return_code == 0 else "failed"
    stdout = stdout_file.read_text(encoding="utf-8", errors="replace")
    return ProcessResult(
        status=status,
        return_code=return_code,
        peak_rss_kib=peak_rss,
        elapsed_seconds=time.monotonic() - started,
        stdout=stdout,
    )


def _case_command(
    case: MethodCase,
    repetition_dir: Path,
    workload_csv: Path,
    uniform_csv: Path,
    args: argparse.Namespace,
) -> list[str]:
    runner = AG_RUNNER if case.collective == "allgather" else AT_RUNNER
    runner_method, extra_flags = RUNNER_METHOD.get(case.method, (case.method, []))
    if case.collective == "allgather":
        # The AllGather runner has no acceptance/pieces flags (its BALD-BT is unchanged).
        extra_flags = [f for i, f in enumerate(extra_flags)
                       if f not in AT_ONLY_FLAGS and (i == 0 or extra_flags[i - 1] not in AT_ONLY_FLAGS)]
    command = [
        str(args.python), str(runner), "--method", runner_method,
        "--mesh-rows", "4", "--mesh-cols", "4",
        "--bandwidth", str(args.bandwidth_gbps),
        "--frequency", "1.0",
        "--latency-cycles", str(args.latency_ns),
        "--backend", "meshsim", "--num-threads", "1",
        *(["--latency-hidden"] if ae.LATENCY_HIDDEN else []),
        "--trace-dir", str(repetition_dir / "traces"),
        "--cfg-dir", str(repetition_dir / "cfg"),
        "--log-dir", str(repetition_dir / "results"),
        "--script-dir", str(repetition_dir / "scripts"),
    ]
    # Water takes the uniform AllToAll as the equivalent uniform AllToAllV CSV.
    if case.collective == "alltoallv":
        demand_csv: Path | None = workload_csv
    elif case.collective == "alltoall" and runner_method == "water":
        demand_csv = uniform_csv
    else:
        demand_csv = None
    if demand_csv is not None:
        command.extend(
            [
                "--alltoallv-csv", str(demand_csv),
                "--alltoallv-volume-unit", "bytes",
            ]
        )
    else:
        command.extend(["--data-gb", "1"])
    if case.method == "teccl":
        command.extend(
            [
                "--teccl-threads", str(args.teccl_threads),
                "--teccl-time-limit-hrs",
                str(args.teccl_solver_seconds / 3600.0),
            ]
        )
    command.extend(extra_flags)
    return command


def _parse_metric(pattern: re.Pattern[str], text: str) -> float | None:
    match = pattern.search(text)
    return float(match.group(1)) if match else None


def _bound_times(
    aggregate_bytes: int,
    demands: dict[tuple[int, int], int],
    bandwidth_gbps: float,
    latency_ns: float,
) -> dict[str, float]:
    nodes = 16
    data_bits = 1024**3 * 8
    allgather = (
        data_bits * (nodes - 1) / (nodes * 2 * bandwidth_gbps)
        + latency_ns
    )
    pair_bits = alltoall_pair_bits(data_bits, nodes)
    alltoall = alltoall_time_lower_bound(
        4, 4, pair_bits, bandwidth_gbps, latency_ns
    )
    # cut bound of the Water planner: node bounds and straight row/column cuts, in bytes per link
    links = [(u, v) for u in range(16) for v in (u - 4, u - 1, u + 1, u + 4)
             if 0 <= v < 16 and (abs(u - v) == 4 or u // 4 == v // 4)]
    bound_bytes = _cut_bound(4, 4, demands, dict.fromkeys(links, 0))
    alltoallv = bound_bytes * 8 / bandwidth_gbps + latency_ns
    print(f"AllToAllV bound: {bound_bytes} bytes per link")
    if aggregate_bytes != sum(demands.values()):
        raise AssertionError("AllToAllV aggregate volume changed")
    return {
        "allgather": allgather,
        "alltoall": alltoall,
        "alltoallv": alltoallv,
    }


def run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    workload_csv = output_dir / f"{args.source.stem}_folded_4x4.csv"
    uniform_csv = _write_uniform_workload(
        output_dir / "uniform_alltoall_4x4.csv"
    )
    aggregate_bytes, demands = _fold_quantize_workload(
        args.source.resolve(), workload_csv
    )
    bounds = _bound_times(
        aggregate_bytes, demands, args.bandwidth_gbps, args.latency_ns
    )
    selected_cases = tuple(
        case
        for case in CASES
        if args.only_case is None
        or f"{case.collective}:{case.method}" == args.only_case
    )
    raw_path = output_dir / "raw_results.tsv"
    raw_rows: list[dict] = []
    if args.resume and raw_path.is_file():
        with raw_path.open(newline="", encoding="utf-8") as handle:
            raw_rows = list(csv.DictReader(handle, delimiter="\t"))
        selected_keys = {
            (case.collective, case.method) for case in selected_cases
        }
        raw_rows = [
            row
            for row in raw_rows
            if (row["collective"], row["method"]) not in selected_keys
            and not (
                row["collective"] == "alltoallv"
                and row["method"] == "water"
            )
        ]
    teccl_deadline: float | None = None

    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:ae.CORES]))
    for case in selected_cases:
        measured_repetitions = 1 if case.method == "teccl" else args.repetitions
        repetitions = (
            [(0, False)]
            if case.method == "teccl"
            else [(0, False)] + [(index, True) for index in range(1, measured_repetitions + 1)]
        )
        print(f"[{case.collective}/{case.method}] starting")
        for repetition, measured in repetitions:
            if case.method == "teccl":
                if teccl_deadline is None:
                    teccl_deadline = time.monotonic() + args.teccl_global_seconds
                remaining = teccl_deadline - time.monotonic()
                if remaining <= 0:
                    result = ProcessResult(
                        "global_timeout", -1, 0, 0.0, "TECCL global deadline reached"
                    )
                    command: list[str] = []
                    stdout_file = output_dir / "logs" / case.collective / case.method / "run.log"
                else:
                    repetition_dir = output_dir / "artifacts" / case.collective / case.method / "run"
                    stdout_file = output_dir / "logs" / case.collective / case.method / "run.log"
                    command = _case_command(
                        case, repetition_dir, workload_csv, uniform_csv, args
                    )
                    result = _run_process(
                        command,
                        stdout_file,
                        timeout_seconds=min(args.teccl_external_seconds, remaining),
                        memory_limit_kib=args.memory_limit_kib,
                    )
                measured = True
            else:
                label = "warmup" if not measured else f"rep_{repetition:02d}"
                repetition_dir = output_dir / "artifacts" / case.collective / case.method / label
                stdout_file = output_dir / "logs" / case.collective / case.method / f"{label}.log"
                command = _case_command(
                    case, repetition_dir, workload_csv, uniform_csv, args
                )
                result = _run_process(
                    command,
                    stdout_file,
                    timeout_seconds=args.regular_timeout_seconds,
                    memory_limit_kib=args.memory_limit_kib,
                    pin_core=min(os.sched_getaffinity(0)),
                )

            scheduling_ms = _parse_metric(ALGORITHM_RE, result.stdout)
            communication_ns = _parse_metric(SIM_TIME_RE, result.stdout)
            status = result.status
            if status == "completed" and (
                scheduling_ms is None or communication_ns is None
            ):
                status = "incomplete"
            raw_rows.append(
                {
                    "collective": case.collective,
                    "method": case.method,
                    "repetition": repetition,
                    "measured": int(measured),
                    "status": status,
                    "scheduling_time_us": (
                        f"{scheduling_ms * 1000:.6f}" if scheduling_ms is not None else ""
                    ),
                    "communication_time_ns": (
                        f"{communication_ns:.6f}" if communication_ns is not None else ""
                    ),
                    "peak_rss_kib": result.peak_rss_kib,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "return_code": result.return_code,
                    "command": shlex.join(command),
                    "stdout_file": stdout_file,
                }
            )
            _atomic_tsv(raw_path, RAW_FIELDS, raw_rows)
            print(
                f"[{case.collective}/{case.method}] "
                f"{'measured' if measured else 'warmup'} {repetition}: "
                f"{status}, wall={result.elapsed_seconds:.2f}s, "
                f"peak={result.peak_rss_kib / 1024:.1f} MiB"
            )

    summaries: list[dict] = []
    for case in CASES:
        selected = [
            row for row in raw_rows
            if row["collective"] == case.collective
            and row["method"] == case.method
            and str(row["measured"]) == "1"
        ]
        complete = [row for row in selected if row["status"] == "completed"]
        scheduling = [float(row["scheduling_time_us"]) for row in complete]
        communication = [float(row["communication_time_ns"]) for row in complete]
        bound = bounds[case.collective]
        median_communication = statistics.median(communication) if communication else None
        status = "completed" if len(complete) == len(selected) and selected else (
            selected[-1]["status"] if selected else "not_run"
        )
        summaries.append(
            {
                "collective": case.collective,
                "method": case.method,
                "status": status,
                "scheduling_time_us": (
                    f"{statistics.median(scheduling):.6f}" if scheduling else ""
                ),
                "repetitions": len(complete),
                "peak_rss_kib": max((int(row["peak_rss_kib"]) for row in selected), default=0),
                "communication_time_ns": (
                    f"{median_communication:.6f}" if median_communication is not None else ""
                ),
                "bound_time_ns": f"{bound:.6f}",
                "bound_efficiency": (
                    f"{bound / median_communication:.9f}"
                    if median_communication else ""
                ),
                "mesh": "4x4",
                "aggregate_bytes": aggregate_bytes if case.collective == "alltoallv" else 1024**3,
                "bandwidth_gb_s": args.bandwidth_gbps / 8,
                "latency_ns": args.latency_ns,
                "workload": (
                    _workload_label(args.source)
                    if case.collective == "alltoallv" else "uniform 1 GiB"
                ),
            }
        )
    summary_path = output_dir / "scheduling_overhead_4x4.tsv"
    _atomic_tsv(summary_path, SUMMARY_FIELDS, summaries)
    print(f"Saved {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--bandwidth-gbps", type=float, default=1792.0)
    parser.add_argument("--latency-ns", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--smoke", action="store_true", help="one repetition per method")
    parser.add_argument("--teccl-threads", type=int, default=4)
    parser.add_argument("--teccl-solver-seconds", type=float, default=300.0)
    parser.add_argument("--teccl-external-seconds", type=float, default=360.0)
    parser.add_argument("--teccl-global-seconds", type=float, default=1200.0)
    parser.add_argument("--regular-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--memory-limit-kib", type=int, default=8 * 1024 * 1024)
    parser.add_argument(
        "--only-case",
        choices=tuple(f"{case.collective}:{case.method}" for case in CASES),
        help="run only one collective:method case",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="preserve unselected raw measurements and replace selected cases",
    )
    args = parser.parse_args()
    if args.smoke:
        args.repetitions = 1
    if not args.source.is_file():
        parser.error(f"source matrix not found: {args.source}")
    if not 1 <= args.teccl_threads <= 4:
        parser.error("--teccl-threads must be between 1 and 4")
    return args


if __name__ == "__main__":
    run(parse_args())
