"""Shared experiment driver for the figure scripts.

Every figure describes its experiment as a list of ``Job`` objects (one collective, one
method, one mesh, one workload, one fault pattern) and calls ``run``.  ``run`` executes one
runner process per job inside the resource limits of ``setup/limits.env`` and writes, under
``results/<name>/``:

    artifacts/<job>/        runner output of the job (stdout.log, results/*.txt)
    manifests/all.tsv       one row per job, read by the plotting code
    results.json            deterministic outcome of every job (completion time, volume)
    timings.json            wall-clock data (construction time, elapsed time, peak memory)

Resource limits
    CPU     the driver pins itself (and therefore every child) to AE_CORES cores and never
            runs more than AE_CORES jobs at once; every simulator run is single-threaded.
    memory  each job declares a limit; a job is admitted only while the limits of the
            running jobs sum to at most AE_MEM_GB, and a job whose process tree exceeds
            its own limit is stopped and recorded as ``memory_limit``.

All experiments are deterministic: fixed seeds, single-threaded simulation, results keyed
by job and written in sorted order.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
APP = SRC / "app"
DATA = ROOT / "data"
RESULTS = Path(os.environ.get("AE_RESULTS", ROOT / "results")).resolve()
AG_RUNNER = APP / "allgather_algorithms/allgather_runner.py"
AT_RUNNER = APP / "alltoall_algorithms/alltoall_runner.py"

# Link model of the simulated mesh used by every communication figure: 224 GB/s, 2 ns.
BANDWIDTH_GBPS = 1792.0
LATENCY_HIDDEN = False     # on one link the latency of a transfer overlaps the previous transfer
FREQUENCY_GHZ = 1.0
LATENCY_CYCLES = 2
GIB = 1024 ** 3


def _limits() -> dict[str, str]:
    values = {}
    path = ROOT / "setup/limits.env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    values.update({k: v for k, v in os.environ.items() if k.startswith("AE_")})
    return values


_L = _limits()
CORES = int(_L.get("AE_CORES", 20))
MEM_GB = float(_L.get("AE_MEM_GB", 60))
CPUS = sorted(os.sched_getaffinity(0))[:CORES] if hasattr(os, "sched_getaffinity") else list(range(CORES))

# ---------------------------------------------------------------------------------------
# Methods.  Figure name -> runner method and options.
# ---------------------------------------------------------------------------------------
BALD_BT_AG = ("bald", ["--bald-iterations", "1000", "--bald-seed", "123", "--bald-implementation", "cpp"])
BALD_BT_AT = ("bald", ["--bald-iterations", "1000", "--bald-seed", "123", "--bald-implementation", "cpp",
                       "--bald-acceptance", "lexicographic", "--bald-pieces", "1"])
AG_OPTIONS = ["--collectives-count", "3", "--num-runs", "5"]


def runner_method(collective: str, method: str) -> tuple[str, list[str]]:
    if method == "wheel_multifault":         # Wheel on arbitrary fault sets (largest component)
        return "wheel_natural", ["--component-policy", "largest"]
    if method == "bald_bt":
        return BALD_BT_AG if collective == "allgather" else BALD_BT_AT
    return method, []


@dataclass
class Job:
    collective: str                 # allgather | alltoall | alltoallv
    method: str                     # figure method name
    rows: int
    cols: int
    case_id: str                    # e.g. mesh_5x7, fault_node_3, shape_4x6, links2_0
    case_class: str = ""            # healthy | fault | fault_baseline | shape | ...
    data: str = "1gb"               # aggregate volume of a uniform collective (64kb ... 2gb)
    matrix: Path | None = None      # AllToAllV demand matrix (bytes)
    failed_nodes: list = field(default_factory=list)
    failed_links: list = field(default_factory=list)
    mem_gb: float = 4.0
    timeout_s: float = 3 * 3600
    extra: list = field(default_factory=list)
    volume_unit: str = "bytes"
    tag: str = ""                   # extra key component (e.g. the matrix name)
    runner: str = ""                # runner method when it differs from the figure name
    series: bool | None = None      # True: kept out of manifests/all.tsv (read through results_data)

    def __post_init__(self):
        if self.series is None:
            self.series = self.method in ("bald_bt", "water")

    @property
    def mesh(self) -> str:
        return f"{self.rows}x{self.cols}"

    @property
    def key(self) -> str:
        parts = [self.collective, self.method, self.mesh, self.tag or self.data, self.case_id]
        return "_".join(p for p in parts if p)


def data_kb(text: str) -> float:
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(kb|mb|gb)", text.lower())
    return float(m[1]) * {"kb": 1, "mb": 1024, "gb": 1024 * 1024}[m[2]]


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


_matrix_lock = threading.Lock()     # jobs of one figure share matrices and are prepared in threads


def uniform_matrix(directory: Path, nodes: int, total_bytes: int, failed_nodes=()) -> Path:
    with _matrix_lock:
        return _uniform_matrix(directory, nodes, total_bytes, failed_nodes)


def _uniform_matrix(directory: Path, nodes: int, total_bytes: int, failed_nodes=()) -> Path:
    """Uniform AllToAll written as a demand matrix (Water takes its workload in this form).

    Same convention as the other methods' ``--data-*`` option: the aggregate volume is shared
    by the surviving nodes, so every surviving pair carries ceil(total bits / survivors^2) bits."""
    sys.path.insert(0, str(APP))
    from alltoall_algorithms.model import alltoall_pair_bits
    failed = set(failed_nodes)
    suffix = "".join(f"_x{n}" for n in sorted(failed))
    path = directory / f"uniform_{nodes}_{total_bytes}{suffix}_bits.csv"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        pair = alltoall_pair_bits(total_bytes * 8, nodes - len(failed))
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source_card"] + [f"destination_card_{d}" for d in range(nodes)])
            for s in range(nodes):
                writer.writerow([s] + [0 if s == d or s in failed or d in failed else pair for d in range(nodes)])
        tmp.replace(path)
    return path


def command(job: Job, out: Path, matrices: Path) -> list[str]:
    method, extra = runner_method(job.collective, job.runner or job.method)
    runner = AG_RUNNER if job.collective == "allgather" else AT_RUNNER
    cmd = [sys.executable, str(runner), "--method", method, "--mesh-rows", str(job.rows), "--mesh-cols", str(job.cols),
           "--bandwidth", str(BANDWIDTH_GBPS), "--frequency", str(FREQUENCY_GHZ), "--latency-cycles", str(LATENCY_CYCLES),
           "--backend", "meshsim", "--num-threads", "1", "--injection-ports", "1",
           "--trace-dir", str(out / "traces"), "--cfg-dir", str(out / "cfg"),
           "--script-dir", str(out / "scripts"), "--log-dir", str(out / "results")]
    kb = data_kb(job.data)
    if job.collective == "allgather":
        cmd += ["--data-kb", _number(kb)] + AG_OPTIONS
    elif job.matrix is not None:
        cmd += ["--alltoallv-csv", str(job.matrix), "--alltoallv-volume-unit", job.volume_unit]
    elif method == "water":
        nodes = job.rows * job.cols
        cmd += ["--alltoallv-csv", str(uniform_matrix(matrices, nodes, int(kb * 1024), job.failed_nodes)), "--alltoallv-volume-unit", "bits"]
    else:
        cmd += ["--data-kb", _number(kb)]
    if job.failed_nodes:
        cmd += ["--failed-nodes", ",".join(map(str, job.failed_nodes))]
    if job.failed_links:
        cmd += ["--failed-links", ",".join(f"{u}-{v}" for u, v in job.failed_links)]
    if LATENCY_HIDDEN:
        cmd.append("--latency-hidden")
    return cmd + extra + list(job.extra)


# ---------------------------------------------------------------------------------------
# Supervised execution
# ---------------------------------------------------------------------------------------
def _tree_rss_kib(root: int) -> int:
    parents, rss = {}, {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as handle:
                text = handle.read()
            fields = text[text.rindex(")") + 2:].split()
            parents[int(entry)] = int(fields[1])
            rss[int(entry)] = int(fields[21]) * (os.sysconf("SC_PAGE_SIZE") // 1024)
        except (OSError, ValueError):
            continue
    children: dict[int, list[int]] = {}
    for pid, parent in parents.items():
        children.setdefault(parent, []).append(pid)
    total, stack = 0, [root]
    while stack:
        pid = stack.pop()
        total += rss.get(pid, 0)
        stack.extend(children.get(pid, ()))
    return total


def _terminate(process: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            continue


def supervise(cmd: list[str], log: Path, *, mem_gb: float, timeout_s: float, cpus: list[int] | None = None,
              env: dict | None = None) -> dict:
    """Run one command; stop it when its process tree exceeds ``mem_gb`` or ``timeout_s``."""
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "NUMEXPR_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": "0",
                        "LC_ALL": "C", "PYTHONPATH": str(APP)})
    environment.update(env or {})
    limit_kib = int(mem_gb * 1024 * 1024)
    started = time.monotonic()
    peak, status = 0, "failed"
    with log.open("w") as output:
        process = subprocess.Popen(cmd, cwd=SRC, env=environment, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True,
                                   preexec_fn=(lambda: os.sched_setaffinity(0, cpus)) if cpus else None)
        while process.poll() is None:
            peak = max(peak, _tree_rss_kib(process.pid))
            if peak >= limit_kib:
                status = "memory_limit"; _terminate(process); break
            if time.monotonic() - started >= timeout_s:
                status = "timeout"; _terminate(process); break
            time.sleep(0.25)
        code = process.wait()
    if status == "failed" and code == 0:
        status = "completed"
    return dict(status=status, return_code=code, peak_rss_mib=peak / 1024, elapsed_s=time.monotonic() - started,
                stdout=log.read_text(errors="replace"))


class Admission:
    """Admit a job while running jobs <= CORES and the sum of their memory limits <= MEM_GB."""

    def __init__(self, cores: int = CORES, mem_gb: float = MEM_GB):
        self.cores, self.mem_gb = cores, mem_gb
        self.running, self.used = 0, 0.0
        self.cond = threading.Condition()

    def __call__(self, mem_gb: float):
        admission = self

        class _Slot:
            def __enter__(self):
                with admission.cond:
                    while admission.running >= admission.cores or (admission.running and admission.used + mem_gb > admission.mem_gb):
                        admission.cond.wait()
                    admission.running += 1; admission.used += mem_gb

            def __exit__(self, *exc):
                with admission.cond:
                    admission.running -= 1; admission.used -= mem_gb
                    admission.cond.notify_all()
        return _Slot()


RE_SIM = re.compile(r"sim_time\s*=\s*([0-9.]+)\s*ns")
RE_ALGO = re.compile(r"\(algo(?:rithm)?\s*[=:]\s*([0-9.]+)\s*ms\)")
RE_ROUTED = re.compile(r"routed_bandwidth=([0-9.]+) GB/s \((\d+) delivered bits\)")
RE_TASKS = re.compile(r"generated\s+(\d+)\s+tasks")
RE_BOUND = re.compile(r"water: .*? bound=(\d+) ")       # cut bound of an AllToAllV plan (bits)
MANIFEST_COLUMNS = ["index", "class", "case_id", "case_class", "fault_type", "method", "mesh", "failed_nodes",
                    "failed_links", "data", "bandwidth", "frequency", "latency", "backend", "job_script", "artifact_dir"]


def _pin() -> None:
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, CPUS)


def run(name: str, jobs: list[Job], *, workers: int | None = None, keep_traces: bool = False) -> dict:
    """Execute ``jobs`` (skipping the ones already completed) and write the result files."""
    _pin()
    out = RESULTS / name
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    keys = [job.key for job in jobs]
    assert len(set(keys)) == len(keys), "duplicate job keys"
    results_path, timings_path = out / "results.json", out / "timings.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}
    results = {k: v for k, v in results.items() if k in set(keys)}      # forget jobs that are no longer part of the figure
    timings = {k: v for k, v in timings.items() if k in set(keys)}
    fresh = "--fresh" in sys.argv[1:]          # rerun everything instead of resuming
    todo = [job for job in jobs if fresh or results.get(job.key, {}).get("status") != "completed"]
    print(f"[{name}] {len(jobs)} jobs, {len(todo)} to run, limits: {CORES} cores, {MEM_GB:g} GB", flush=True)
    lock = threading.Lock()
    admit = Admission(min(CORES, workers or CORES), MEM_GB)
    done = [0]
    started_all = time.monotonic()

    def save() -> None:
        results_path.write_text(json.dumps({k: results[k] for k in sorted(results)}, indent=1) + "\n")
        timings_path.write_text(json.dumps({k: timings[k] for k in sorted(timings)}, indent=1) + "\n")

    def execute(job: Job) -> None:
        artifact = out / "artifacts" / job.key
        with admit(job.mem_gb):
            cmd = command(job, artifact, out / "matrices")
            proc = supervise(cmd, artifact / "stdout.log", mem_gb=job.mem_gb, timeout_s=job.timeout_s)
        text = proc["stdout"]
        sim = RE_SIM.search(text)
        routed = RE_ROUTED.search(text)
        algo = RE_ALGO.search(text)
        tasks = RE_TASKS.search(text)
        status = proc["status"] if proc["status"] != "completed" or sim else "failed"
        record = dict(suite=name, collective=job.collective, rows=job.rows, cols=job.cols, mesh=job.mesh,
                      pattern=job.case_id, kind=job.case_class, case_id=job.case_id, case_class=job.case_class,
                      data=job.data, matrix=job.matrix.name if job.matrix else None, tag=job.tag,
                      failed_nodes=job.failed_nodes, failed_links=[list(l) for l in job.failed_links],
                      method=job.method, status=status,
                      sim_time_ns=float(sim[1]) if sim else None,
                      routed_bits=int(routed[2]) if routed else None,
                      tasks=int(tasks[1]) if tasks else None)
        bound = RE_BOUND.search(text)
        if bound:
            record["bound_bits"] = int(bound[1])
        if sim:
            # uniform collectives are credited with their aggregate volume, matrices with what was routed
            volume = record["routed_bits"] / 8 if (routed and job.matrix is not None) else data_kb(job.data) * 1024
            record["volume_bytes"] = volume
            record["bandwidth_GBps"] = volume / float(sim[1])          # bytes per ns = GB/s
        if status != "completed":
            record["error_tail"] = text[-800:]
        if not keep_traces:
            for path in (artifact / "traces").glob("*"):
                path.unlink()
        with lock:
            results[job.key] = record
            timings[job.key] = dict(algorithm_ms=float(algo[1]) if algo else None, elapsed_s=round(proc["elapsed_s"], 3),
                                    peak_rss_mib=round(proc["peak_rss_mib"], 1), command=shlex.join(cmd))
            done[0] += 1
            save()
            print(f"[{name} {done[0]}/{len(todo)}] {job.key}: {status} sim={record['sim_time_ns']} ns "
                  f"{proc['elapsed_s']:.0f}s {proc['peak_rss_mib']:.0f}MiB", flush=True)

    peak_total = [0]

    def watch() -> None:                       # memory of the driver and every running job together
        while not finished.is_set():
            peak_total[0] = max(peak_total[0], _tree_rss_kib(os.getpid()))
            finished.wait(0.5)

    finished = threading.Event()
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()

    # heaviest jobs first so that large memory reservations are not starved
    threads = []
    for job in sorted(todo, key=lambda j: (-j.mem_gb, j.key)):
        thread = threading.Thread(target=execute, args=(job,), daemon=True)
        threads.append(thread)
    active: list[threading.Thread] = []
    for thread in threads:
        while sum(t.is_alive() for t in active) >= 2 * CORES:
            time.sleep(0.05)
        thread.start(); active.append(thread)
    for thread in threads:
        thread.join()

    # manifest in the layout read by the plotting parsers
    with (out / "manifests/all.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        for index, job in enumerate([j for j in jobs if not j.series], 1):
            fault = "node" if job.failed_nodes else "link" if job.failed_links else "healthy"
            writer.writerow([index, "light", job.case_id, job.case_class, fault, job.method, job.mesh,
                             ",".join(map(str, job.failed_nodes)),
                             ",".join(f"{u}-{v}" for u, v in job.failed_links),
                             job.data, f"{BANDWIDTH_GBPS:g}", FREQUENCY_GHZ, LATENCY_CYCLES, "meshsim", "",
                             os.path.relpath(out / "artifacts" / job.key, out / "manifests")])
    save()
    bad = [k for k in keys if results.get(k, {}).get("status") != "completed"]
    finished.set(); watcher.join()
    print(f"[{name}] finished in {time.monotonic() - started_all:.0f}s, peak memory {peak_total[0] / 1024 / 1024:.1f} GB: "
          f"{len(keys) - len(bad)} completed, {len(bad)} not completed", flush=True)
    for key in bad:
        print(f"   {key}: {results.get(key, {}).get('status')}", flush=True)
    return results


# ---------------------------------------------------------------------------------------
# Case catalogues shared by several figures
# ---------------------------------------------------------------------------------------
SIZES = ["64kb", "128kb", "256kb", "512kb", "1mb", "2mb", "4mb", "8mb", "16mb", "32mb", "64mb", "128mb",
         "256mb", "512mb", "1gb", "2gb"]


def mesh_links(rows: int, cols: int) -> list[tuple[int, int]]:
    links = []
    for r in range(rows):
        for c in range(cols):
            node = r * cols + c
            if c + 1 < cols:
                links.append((node, node + 1))
            if r + 1 < rows:
                links.append((node, node + cols))
    return links


def single_faults(rows: int, cols: int):
    """(case_id, case_class, failed_nodes, failed_links): fault-free, every node, every link."""
    out = [(f"fault_healthy_{rows}x{cols}", "fault_baseline", [], [])]
    out += [(f"fault_node_{n}", "fault", [n], []) for n in range(rows * cols)]
    out += [(f"fault_link_{u}_{v}", "fault", [], [(u, v)]) for u, v in mesh_links(rows, cols)]
    return out


def multi_faults(rows: int, cols: int):
    """(case_id, kind, failed_nodes, failed_links): fault-free, then five placements each of two
    failed links, two failed non-adjacent nodes, and a failed 2x2 block (corners and centre).
    Placements are drawn with fixed seeds."""
    import random
    links, nodes = mesh_links(rows, cols), list(range(rows * cols))
    out = [("healthy", "healthy", [], [])]
    for i in range(5):
        a, b = random.Random(1000 + i).sample(links, 2)
        out.append((f"links2_{i}", "links2", [], [a, b]))
    for i in range(5):
        rng = random.Random(2000 + i)
        while True:
            a, b = rng.sample(nodes, 2)
            if abs(a // cols - b // cols) + abs(a % cols - b % cols) > 1:
                break
        out.append((f"nodes2_{i}", "nodes2", [a, b], []))
    corners = [(0, 0), (0, cols - 2), (rows - 2, 0), (rows - 2, cols - 2), ((rows - 2) // 2, (cols - 2) // 2)]
    for i, (r, c) in enumerate(corners):
        out.append((f"cluster_{i}", "cluster", [(r + dr) * cols + c + dc for dr in (0, 1) for dc in (0, 1)], []))
    return out


LARGE_AG = [(7, 12), (8, 16), (16, 16), (8, 32), (16, 32)]
LARGE_AT = [(7, 12), (8, 16), (16, 16)]


# Reduced row-first:column-first chunk ratios limit Wave task-graph memory on these
# two shapes. All other shapes use the exact counts from the Wave construction.
WAVE_CHUNK_RATIO = {(8, 32): "5:4", (16, 32): "15:14"}


def wave_options(rows: int, cols: int, method: str) -> list:
    ratio = WAVE_CHUNK_RATIO.get((rows, cols)) if method == "wave" else None
    return ["--wave-chunk-ratio", ratio] if ratio else []


def large_mem_gb(rows: int, cols: int, method: str = "") -> float:
    """Memory limit of one job on a large shape.  Wave is the heavy one: its task graph needs 2 GB on
    7x12, 8 GB on 8x16 and, with the reduced chunk ratio, 17 GB on 16x32."""
    if method == "wave":
        return {(7, 12): 6.0, (8, 32): 6.0, (16, 32): 24.0}.get((rows, cols), 16.0)
    if method == "pairwise4" and rows * cols >= 256:        # 5.7 GB on 16x16
        return 12.0
    return 4.0


def smoke() -> bool:
    return "--smoke" in sys.argv[1:]
