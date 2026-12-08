#!/usr/bin/env python3
"""Fig. 22, step 1 (no TPU needed): schedules and predictions for the 4x4 slice with two
failed links (9-10 and 10-14: the first of the two-link placements of Fig. 12, drawn for this
mesh, that leaves every card at least two links).

Cases: AllGather and AllToAll at 128 MB and 1 GB, AllToAllV with the two OLMoE dispatch
matrices (prefill batch 16 and decode batch 1024, layer 1, folded from 4x8 onto 4x4).
Methods: Wheel / Water, BALD, Ring and Pairwise.  Ring and Pairwise have multi-hop transfers;
as in the simulator figures these follow the routes around the failed links, here as one-hop
transfers through the same executor as the other methods.

For every case: the executor schedule (``<name>.json``), the link-level prediction and the
BookSim prediction, all listed in ``manifest.json``.  The adaptive-routing baselines (FATE, SWAP; three seeds) exist
in BookSim only and go to ``adaptive_manifest.json``.  The script resumes: finished cases
and predictions are kept.

    python fig_experiments/fig22_tpu_validation/make_schedules.py [--jobs 4] [--skip-booksim] [--skip-adaptive]

Output: ``results/tpu/fig22/schedules/4x4/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common/tpu"))
import predict  # noqa: E402

PATTERN = "links2"
FAILED_LINKS = [(9, 10), (10, 14)]
SIZES_KB = (131072, 1048576)
MATRICES = (("prefill", 16), ("decode", 1024))
LAYER = 1
METHODS = {
    "allgather": ("wheel", "bald", "mpiring"),
    "alltoall": ("water", "bald", "at_mpiring"),
    "alltoallv": ("water", "bald", "v_mpiring", "v_pairwise4"),
}
ADAPTIVE_TEMPLATE = {"allgather": "tree", "alltoall": "direct", "alltoallv": "direct"}   # binomial tree / direct demands
ADAPTIVE_ROUTINGS = ("fate", "swap")
ADAPTIVE_SEEDS = (1, 2, 3)
ADAPTIVE_FREQUENCY_GHZ = 0.0625        # coarse flits (16 ns cycles) for the adaptive BookSim runs
OUT = predict.RESULTS / "fig22/schedules/4x4"
WORK = predict.RESULTS / "fig22/work"


def matrix_path(phase: str, batch: int) -> Path:
    return predict.OLMOE / f"olmoe_{phase}_bs{batch}_layer{LAYER:02d}_dispatch.csv"


def plan():
    """(name, collective, method, data_bits, matrix, meta) in a fixed order."""
    for collective in ("allgather", "alltoall"):
        for kb in SIZES_KB:
            for method in METHODS[collective]:
                yield f"{collective}_{PATTERN}_{method}_{kb}kb", collective, method, kb * 8192, None, dict(pattern=PATTERN, size_kb=kb)
    for phase, batch in MATRICES:
        for method in METHODS["alltoallv"]:
            yield (f"alltoallv_{PATTERN}_{method}_{phase}_bs{batch}_l{LAYER}", "alltoallv", method, 0, matrix_path(phase, batch),
                   dict(pattern=PATTERN, phase=phase, batch=batch, layer=LAYER))


def inputs_of(case: dict):
    if case["collective"] == "alltoallv":
        return predict.fold_matrix(matrix_path(case["phase"], case["batch"])), 0
    return None, case["size_kb"] * 8192


def folded_csv(phase: str, batch: int) -> Path:
    demands = predict.fold_matrix(matrix_path(phase, batch))
    n = predict.ROWS * predict.COLS
    out = WORK / "matrices" / f"olmoe_{phase}_bs{batch}_layer{LAYER:02d}_4x4.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["source_card"] + [f"destination_card_{d}" for d in range(n)])
        for s in range(n):
            w.writerow([s] + [demands.get((s, d), 0) for d in range(n)])
    return out


def adaptive_jobs(done: dict):
    """One BookSim run per (workload, routing, seed); the 27 GB prefill matrix is left out
    (the adaptive runs of it do not finish in reasonable time)."""
    links = ",".join(f"{u}-{v}" for u, v in FAILED_LINKS)
    workloads = [(c, dict(size_kb=kb), ["--data-kb", str(kb)]) for c in ("allgather", "alltoall") for kb in SIZES_KB]
    workloads.append(("alltoallv", dict(size_kb=None, phase="decode", batch=1024, layer=LAYER),
                      ["--alltoallv-csv", str(folded_csv("decode", 1024)), "--alltoallv-volume-unit", "bytes"]))
    for collective, meta, workload_args in workloads:
        tag = f"{meta['size_kb']}kb" if meta["size_kb"] else f"{meta['phase']}_bs{meta['batch']}_l{meta['layer']}"
        for routing in ADAPTIVE_ROUTINGS:
            for seed in ADAPTIVE_SEEDS:
                name = f"{collective}_{PATTERN}_{routing}_{ADAPTIVE_TEMPLATE[collective]}_{tag}_s{seed}"
                if done.get(name, {}).get("status") == "complete":
                    continue
                cmd = [sys.executable, "-m", "app.adaptive_routing.runner", "--backend", "booksim",
                       "--booksim-bin", str(predict.BOOKSIM), "--collective", collective,
                       "--method", ADAPTIVE_TEMPLATE[collective], "--routing", routing,
                       "--mesh-rows", str(predict.ROWS), "--mesh-cols", str(predict.COLS),
                       "--bandwidth", str(predict.BANDWIDTH_GBPS), "--frequency", str(ADAPTIVE_FREQUENCY_GHZ),
                       "--latency-cycles", str(max(1, round(predict.HW_HOP_LATENCY_NS * ADAPTIVE_FREQUENCY_GHZ))),
                       "--max-cycles", "1000000000", "--timeout-seconds", "7200", "--seed", str(seed),
                       "--failed-links", links, "--output-dir", str(WORK / "adaptive" / name)] + workload_args
                row = dict(name=name, collective=collective, pattern=PATTERN, routing=routing,
                           template=ADAPTIVE_TEMPLATE[collective], seed=seed, phase=None, batch=None, layer=None,
                           failed_links=[list(e) for e in FAILED_LINKS], status="driver_error")
                row.update(meta)
                yield name, cmd, row


def run_adaptive(job):
    name, cmd, row = job
    proc = subprocess.run(cmd, cwd=predict.SRC, capture_output=True, text=True)
    result = WORK / "adaptive" / name / "result.json"
    if result.exists():
        r = json.loads(result.read_text())
        row.update(status=r.get("status"), makespan_ns=r.get("makespan_ns"), makespan_cycles=r.get("makespan_cycles"),
                   error=(r.get("error") or "")[-200:] or None)
    else:
        row["error"] = (proc.stderr or proc.stdout)[-300:]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4, help="BookSim runs in parallel (each is one thread; the largest need several GB)")
    ap.add_argument("--skip-booksim", action="store_true", help="schedules and link-level predictions only")
    ap.add_argument("--skip-adaptive", action="store_true", help="no adaptive-routing baselines")
    ap.add_argument("--booksim-max-gb", type=float, help="skip the BookSim prediction of cases that move more than this")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    cases = json.loads(manifest_path.read_text())["cases"] if manifest_path.exists() else []
    known = {c["name"] for c in cases}

    def save():
        predict.write_manifest(manifest_path, cases, pattern=PATTERN)

    todo = list(plan())
    for index, (name, collective, method, data_bits, matrix, meta) in enumerate(todo, 1):
        if name in known:
            continue
        demands = predict.fold_matrix(matrix) if matrix is not None else None
        record = predict.make_case(OUT, name, collective, method, FAILED_LINKS, data_bits, demands, meta, per_hop=True)
        cases.append(record); save()
        print(f"[{index}/{len(todo)}] {name}: {record['rounds']} rounds ({record['lowering']}), "
              f"predicted {predict.predicted_ns(record) / 1e6:.3f} ms", flush=True)

    if not args.skip_booksim:
        pending = [c for c in cases if "booksim_ns" not in c
                   and not (args.booksim_max_gb and c["volume_bytes"] > args.booksim_max_gb * 1024 ** 3)]
        pending.sort(key=lambda c: c["volume_bytes"])
        print(f"BookSim: {len(pending)} predictions to run, {args.jobs} at a time", flush=True)

        def one(case):
            demands, data_bits = inputs_of(case)
            return case, predict.booksim_makespan(case, OUT, demands, data_bits, WORK / "booksim")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for case, ns in pool.map(one, pending):
                case["booksim_ns"] = ns; save()
                print(f"  {case['name']}: BookSim {ns / 1e6:.3f} ms (link model {predict.predicted_ns(case) / 1e6:.3f} ms)", flush=True)

    if not args.skip_adaptive:
        adaptive_path = OUT / "adaptive_manifest.json"
        results = json.loads(adaptive_path.read_text()) if adaptive_path.exists() else {}
        jobs = list(adaptive_jobs(results))
        print(f"adaptive routing: {len(jobs)} BookSim runs to do", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for row in pool.map(run_adaptive, jobs):
                results[row["name"]] = row
                adaptive_path.write_text(json.dumps(dict(sorted(results.items())), indent=1))
                print(f"  {row['name']}: {row['status']} {(row.get('makespan_ns') or 0) / 1e6:.3f} ms", flush=True)
    print(f"manifest: {manifest_path} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
