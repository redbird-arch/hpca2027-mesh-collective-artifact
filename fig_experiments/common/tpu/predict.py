"""Shared pieces of the schedule generators: paths, the calibrated TPU link model, lowering
to executor rounds and the three predictions of a schedule.

Link model (calibrated once with point-to-point transfers on a TPU v5e slice):

* scheduled (one-hop) transfers: 326.3 Gbit/s per link direction and 8.9 us per transfer;
* hardware-routed transfers: the same bandwidth, 1.773 us per hop and 7.127 us per round.

Predictions of one case:

* ``meshsim_ns``      link-level simulator (``src/build/trace_demo``) with the one-hop model;
* ``hw_model_ns``  hardware-routed baselines only: simulator with the per-hop latency plus
                   one issue cost per round;
* ``booksim_ns``   router-level simulator (BookSim, 1 cycle = 1 ns).
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
APP = SRC / "app"
DATA = ROOT / "data"
RESULTS = Path(os.environ.get("AE_RESULTS", ROOT / "results")).resolve() / "tpu"
BOOKSIM = SRC / "third_party/booksim/src/booksim"
for _p in (APP, APP / "topology", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from topology.mesh2d import Mesh2D  # noqa: E402
from description.lower_tpu import lower_tpu, lockstep_makespan_ns, write_schedule, pieced_graph  # noqa: E402
from description.config import meshsim_config  # noqa: E402
from description.lower_meshsim import write_trace, lower_tasks  # noqa: E402
from algorithms import build, routed, scheduling  # noqa: E402

BANDWIDTH_GBPS = 326.3
LATENCY_NS = 8900.0
HW_HOP_LATENCY_NS = 1773.0
HW_ISSUE_NS = 7127.0
ROWS, COLS = 4, 4
OLMOE = DATA / "olmoe_alltoallv_4x8"


def mesh_for(failed_links, latency_ns: float = LATENCY_NS) -> Mesh2D:
    return Mesh2D(ROWS, COLS, link_bandwidth=BANDWIDTH_GBPS, link_latency=latency_ns,
                  failed_edges=[tuple(e) for e in failed_links] or None)


def fold_matrix(path: Path, rows: int = ROWS, cols: int = COLS) -> dict:
    """Fold a 4x8 demand matrix (bytes) onto a smaller mesh by summing card groups."""
    with path.open(newline="") as handle:
        table = [[int(v) for v in row[1:]] for row in list(csv.reader(handle))[1:]]
    fr, fc = 4 // rows, 8 // cols

    def fold(card):
        r, c = divmod(card, 8)
        return (r // fr) * cols + c // fc
    demands = {}
    for s in range(32):
        for d in range(32):
            fs, fd = fold(s), fold(d)
            if fs != fd and table[s][d]:
                demands[fs, fd] = demands.get((fs, fd), 0) + table[s][d]
    return demands


def meshsim_makespan(graph, mesh: Mesh2D, latency_ns: float, workdir: Path) -> int:
    """Makespan (ns) of the task graph in the link-level simulator, one thread."""
    workdir.mkdir(parents=True, exist_ok=True)
    write_trace(graph.tasks, mesh, workdir / "workload.trace")
    expected = len(lower_tasks(graph.tasks, mesh))
    cfg = meshsim_config(SRC / "input/cfg/mesh2d_example.cfg", workdir, "run.cfg", mesh_rows=mesh.rows, mesh_cols=mesh.cols,
                      link_latency=latency_ns, link_bandwidth=BANDWIDTH_GBPS, num_threads=1, verbose=False,
                      latency_hidden=False, max_simulation_time=10 ** 13, output_dir=str(workdir / "sim"))
    out = subprocess.run([str(SRC / "build/trace_demo"), str(workdir / "workload.trace"), "--config", str(cfg)],
                         capture_output=True, text=True, cwd=SRC)
    m = re.search(r"Completed:\s*(\d+)/(\d+),\s*Time:\s*(\d+)\s*ns", out.stdout + out.stderr)
    if not m or int(m[1]) != expected:
        raise RuntimeError(f"simulation failed: {(out.stdout + out.stderr)[-500:]}")
    shutil.rmtree(workdir)
    return int(m[3])


def lower(graph, name: str, method: str, per_hop: bool = False) -> dict:
    """Executor rounds of a task graph.

    Hardware-routed baselines run as they are.  For scheduled methods (and baselines given
    as one-hop transfers, ``per_hop``) the executor picks, with the same rule for every
    method, the round formation with the smallest predicted lockstep time:
    as-soon-as-possible rounds, or balanced rounds of 16, 32 or 64 equal pieces per transfer."""
    schedule = lower_tpu(graph, name=name, rounds="asap")
    if scheduling(method) == "hardware" and not per_hop:
        return schedule
    candidates = [schedule] + [lower_tpu(graph, name=name, rounds="balanced", pieces=p) for p in (16, 32, 64)]
    return min(candidates, key=lambda sc: lockstep_makespan_ns(sc, LATENCY_NS, BANDWIDTH_GBPS))


def make_case(out: Path, name: str, collective: str, method: str, failed_links, data_bits: int, demands, meta: dict,
              per_hop: bool = False) -> dict:
    """Build, lower, write and predict one case; returns its manifest record.  ``per_hop``: a
    hardware-routed baseline is run as one-hop transfers along the simulator's routes."""
    mesh = mesh_for(failed_links)
    graph = build(collective, method, mesh, data_bits, demands)
    per_hop = per_hop and scheduling(method) == "hardware"
    if per_hop:
        graph = routed(graph, mesh)
    schedule = lower(graph, name, method, per_hop)
    write_schedule(schedule, out / f"{name}.json")
    record = dict(name=name, collective=collective, method=method, status="ok", schedule=f"{name}.json",
                  mode=schedule.get("mode", "neighbour"), scheduling="per-hop" if per_hop else scheduling(method),
                  per_hop=per_hop,
                  failed_nodes=[], failed_links=[list(e) for e in failed_links],
                  tasks=schedule["tasks"], rounds=schedule["stats"]["rounds"], total_bytes=schedule["stats"]["total_bytes"],
                  lockstep_ns=lockstep_makespan_ns(schedule, LATENCY_NS, BANDWIDTH_GBPS),
                  volume_bytes=data_bits // 8 if demands is None else sum(demands.values()),
                  lowering=schedule.get("lowering", "asap"), **meta)
    work = Path(tempfile.mkdtemp(prefix="tpu_sched_"))
    record["meshsim_ns"] = meshsim_makespan(graph, mesh, LATENCY_NS, work / "plan")
    if record["lowering"] == "balanced":       # the executed pieces, simulated as such
        record["pieces"] = schedule["stats"]["pieces"]
        record["meshsim_plan_ns"] = record["meshsim_ns"]
        record["meshsim_ns"] = meshsim_makespan(pieced_graph(graph, schedule), mesh, LATENCY_NS, work / "pieces")
    if record["mode"] == "hardware":
        hw_mesh = mesh_for(failed_links, HW_HOP_LATENCY_NS)
        hw_graph = build(collective, method, hw_mesh, data_bits, demands)
        record["meshsim_hw_ns"] = meshsim_makespan(hw_graph, hw_mesh, HW_HOP_LATENCY_NS, work / "hw")
        record["hw_model_ns"] = record["meshsim_hw_ns"] + record["rounds"] * HW_ISSUE_NS
    shutil.rmtree(work, ignore_errors=True)
    return record


def predicted_ns(case: dict):
    """The link-model prediction drawn in the figures: hardware model for hardware-routed baselines."""
    return case.get("hw_model_ns") if case.get("mode") == "hardware" else case.get("meshsim_ns")


def booksim_makespan(case: dict, schedule_dir: Path, demands, data_bits: int, work: Path) -> float:
    """Makespan (ns) of the case in BookSim: channel width = bandwidth in bits per 1 ns cycle;
    half the one-hop latency per router (a hop crosses the source and the destination router)."""
    from alltoall_algorithms.alltoall_runner import _run_booksim_simulation
    if not BOOKSIM.exists():
        raise SystemExit(f"BookSim is not built ({BOOKSIM}); run: make -C src booksim")
    mesh = mesh_for(case["failed_links"])
    graph = build(case["collective"], case["method"], mesh, data_bits, demands)
    if case.get("per_hop"):
        graph = routed(graph, mesh)
    if case.get("lowering") == "balanced":
        graph = pieced_graph(graph, json.loads((schedule_dir / case["schedule"]).read_text()))
    for sub in ("traces", "cfg", "scripts", "logs"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    name = case["name"]
    trace, cfg = work / "traces" / f"{name}.trace", work / "cfg" / f"{name}.cfg"
    graph.to_booksim(str(trace), str(cfg), str(work / "scripts" / f"{name}.sh"),
                     config=str(SRC / "input/cfg/booksim/cmesh_default.cfg"),
                     flit_width=int(round(BANDWIDTH_GBPS)), topology="cmesh", binary=str(BOOKSIM),
                     output_log=str(work / "logs" / f"{name}.txt"),
                     routing_delay=max(1, int(round(LATENCY_NS)) // 2), injection_ports=1)
    _log, cycles, _latency, _wall_ms = _run_booksim_simulation(str(trace), str(cfg), str(work / "logs"), str(BOOKSIM))
    trace.unlink(missing_ok=True)
    return float(cycles)


def write_manifest(path: Path, cases: list, **extra) -> None:
    path.write_text(json.dumps(dict(mesh=f"{ROWS}x{COLS}", link=dict(bandwidth_gbps=BANDWIDTH_GBPS, latency_ns=LATENCY_NS),
                                    hw_model=dict(hop_latency_ns=HW_HOP_LATENCY_NS, issue_ns=HW_ISSUE_NS),
                                    cases=cases, **extra), indent=1))


def max_card_bytes(schedule: dict) -> int:
    """Largest number of bytes one card sends or receives within a single round."""
    worst = 0
    for r in schedule["rounds"]:
        sent, received = {}, {}
        if schedule.get("mode") == "hardware":
            for src, dst, nbytes in r:
                sent[src] = sent.get(src, 0) + nbytes
                received[dst] = received.get(dst, 0) + nbytes
        else:
            for cards in r.values():
                for card, nbytes, _ in cards:
                    sent[card] = sent.get(card, 0) + nbytes
        worst = max([worst, *sent.values(), *received.values()])
    return worst
