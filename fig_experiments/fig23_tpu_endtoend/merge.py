#!/usr/bin/env python3
"""Fig. 23, last step before plotting: measured and modelled end-to-end step time per method.

Inputs: the layer specification and the schedule manifest of ``make_schedules.py`` and
the operator bench of ``session.sh`` (``layer_bench.json``).

Measured  = (compute of one layer on the busiest chip + the measured collectives of one
            layer) x layers.
Modelled  = (FLOPs / (50% x 197 TFLOP/s) + the predicted collectives of one layer) x layers;
            the prediction is the link-level simulation of the executed schedule or, for
            hardware-routed baselines, the hardware model.  No compute/communication overlap.
Dense (tensor parallel): attention + MLP + 2 AllGather + 2 ReduceScatter per layer; the
ReduceScatter is the mirrored AllGather schedule and takes the AllGather time.
MoE (expert parallel): attention + router + experts + dispatch + combine AllToAllV per layer.
Speedup = BALD total / method total within a workload.

    python fig_experiments/fig23_tpu_endtoend/merge.py [--spec FILE] [--schedules FILE] [--measured DIR] [--out FILE]

Defaults: ``results/tpu/fig23/{layer_spec_4x4.json, schedules/e2e_4x4/manifest.json, measured}``
and ``results/tpu/fig23/e2e.csv``.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG = Path(os.environ.get("AE_RESULTS", ROOT / "results")).resolve() / "tpu/fig23"
PEAK_TFLOPS = 197.0                # TPU v5e, bf16
UTILIZATION = 0.5
DENSE_COLLECTIVES_PER_LAYER = 2    # AllGathers (and as many ReduceScatters) per layer
FIELDS = ("pattern", "model", "phase", "batch", "method", "layers", "meas_compute_ms", "meas_comm_ms", "meas_total_ms",
          "model_compute_ms", "model_comm_ms", "model_total_ms", "meas_speedup_vs_bald", "model_speedup_vs_bald")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", type=Path, default=FIG / "layer_spec_4x4.json")
    ap.add_argument("--schedules", type=Path, default=FIG / "schedules/e2e_4x4/manifest.json")
    ap.add_argument("--measured", type=Path, default=FIG / "measured")
    ap.add_argument("--out", type=Path, default=FIG / "e2e.csv")
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    benches = sorted(p for p in glob.glob(str(args.measured / "**" / "4x4" / "layer_bench.json"), recursive=True) if "/smoke/" not in p)
    if not benches:
        raise SystemExit(f"no layer_bench.json under {args.measured}: run the session (session.sh) on the slice and unpack its archive")
    bench = json.loads(Path(benches[0]).read_text())
    groups = {}          # (pattern, model, phase, batch) -> collective stage -> method -> manifest case
    for c in json.loads(args.schedules.read_text())["cases"]:
        if c.get("status") != "ok":
            continue
        stage = c["name"].split(f"_bs{c['batch']}_", 1)[1].split("_", 1)[0]       # allgather | dispatch | combine
        groups.setdefault((c["pattern"], c["model"], c["phase"], c["batch"]), {}).setdefault(stage, {})[c["method"]] = c
    rows = []
    for (pattern, model_name, phase, batch), stages in groups.items():
        model = spec["models"][model_name]
        layers, dense = model["layers"], model["kind"] == "dense"
        comp = bench.get(f"compute_{model_name}_{phase}_bs{batch}")
        if not comp or comp.get("status") != "ok":
            print(f"no compute measurement for {model_name} {phase} b{batch}: skipped")
            continue
        if dense:
            meas_c = comp["attention_us"] + comp["mlp_us"]; flops = comp["attention_flops"] + comp["mlp_flops"]
            multiplier = 2 * DENSE_COLLECTIVES_PER_LAYER
        else:
            meas_c = comp["attention_us"] + comp["router_us"] + comp["experts_us"]; flops = comp["attention_router_flops"] + comp["expert_flops"]
            multiplier = 1
        model_c = flops / (UTILIZATION * PEAK_TFLOPS * 1e12) * 1e6
        methods = [m for m in next(iter(stages.values())) if all(m in by_method for by_method in stages.values())]
        group_rows = {}
        for method in methods:
            cases = [by_method[method] for by_method in stages.values()]
            if not all(bench.get("comm_" + c["name"], {}).get("status") == "ok" for c in cases):
                print(f"no measurement for {model_name} {phase} b{batch} {pattern} {method}: skipped")
                continue
            meas_k = multiplier * sum(bench["comm_" + c["name"]]["median_us"] for c in cases)
            model_k = multiplier * sum((c.get("hw_model_ns") if c.get("mode") == "hardware" else c["meshsim_ns"]) / 1e3 for c in cases)
            group_rows[method] = dict(pattern=pattern, model=model_name, phase=phase, batch=batch, method=method, layers=layers,
                                      meas_compute_ms=meas_c * layers / 1e3, meas_comm_ms=meas_k * layers / 1e3,
                                      meas_total_ms=(meas_c + meas_k) * layers / 1e3,
                                      model_compute_ms=model_c * layers / 1e3, model_comm_ms=model_k * layers / 1e3,
                                      model_total_ms=(model_c + model_k) * layers / 1e3)
        base = group_rows.get("bald")
        for r in group_rows.values():
            r["meas_speedup_vs_bald"] = base["meas_total_ms"] / r["meas_total_ms"] if base else float("nan")
            r["model_speedup_vs_bald"] = base["model_total_ms"] / r["model_total_ms"] if base else float("nan")
        rows.extend(group_rows.values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
