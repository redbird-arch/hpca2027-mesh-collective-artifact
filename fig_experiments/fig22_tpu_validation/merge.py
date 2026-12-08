#!/usr/bin/env python3
"""Fig. 22, last step before plotting: one table with the three times of every case.

Joins the predictions of ``make_schedules.py`` (``manifest.json``: link-level model or,
for hardware-routed baselines, the hardware model; BookSim) with the TPU measurements of
``session.sh`` (``summary.json``, median time per execution), and adds the
adaptive-routing baselines (best of the seeds; BookSim only).

    python fig_experiments/fig22_tpu_validation/merge.py [--schedules DIR] [--measured DIR] [--out FILE]

Defaults: ``results/tpu/fig22/schedules/4x4``, ``results/tpu/fig22/measured`` and
``results/tpu/fig22/table.csv``.  Without measurements the TPU column stays empty.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG = Path(os.environ.get("AE_RESULTS", ROOT / "results")).resolve() / "tpu/fig22"
FIELDS = ("collective", "pattern", "workload", "method", "kind", "link_model_ms", "booksim_ms", "tpu_ms")


def workload(c: dict) -> str:
    return str(c["size_kb"]) if c.get("size_kb") else f"{c.get('phase')}_bs{c.get('batch')}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schedules", type=Path, default=FIG / "schedules/4x4")
    ap.add_argument("--measured", type=Path, default=FIG / "measured")
    ap.add_argument("--out", type=Path, default=FIG / "table.csv")
    args = ap.parse_args()
    summaries = sorted(glob.glob(str(args.measured / "**" / "ppermute" / "4x4" / "summary.json"), recursive=True))
    tpu = json.loads(Path(summaries[0]).read_text()) if summaries else {}
    if not tpu:
        print(f"no TPU measurements under {args.measured}: the TPU column stays empty")
    rows = []
    for c in json.loads((args.schedules / "manifest.json").read_text())["cases"]:
        if c.get("status") != "ok":
            continue
        hardware = c.get("mode") == "hardware"
        model_ns = c.get("hw_model_ns") if hardware else c.get("meshsim_ns")
        measured_us = tpu.get(c["name"], {}).get("median_us")
        rows.append(dict(collective=c["collective"], pattern=c["pattern"], workload=workload(c), method=c["method"],
                         kind="hardware" if hardware else "scheduled",
                         link_model_ms=model_ns / 1e6 if model_ns else "",
                         booksim_ms=c["booksim_ns"] / 1e6 if c.get("booksim_ns") else "",
                         tpu_ms=measured_us / 1e3 if measured_us else ""))
    adaptive_path = args.schedules / "adaptive_manifest.json"
    best = {}
    if adaptive_path.exists():
        for r in json.loads(adaptive_path.read_text()).values():
            if r.get("status") != "complete":
                continue
            key = (r["collective"], r["pattern"], workload(r), r["routing"])
            best[key] = min(best.get(key, float("inf")), r["makespan_ns"] / 1e6)
    for (collective, pattern, load, routing), ms in sorted(best.items()):
        rows.append(dict(collective=collective, pattern=pattern, workload=load, method=routing, kind="adaptive",
                         link_model_ms="", booksim_ms=ms, tpu_ms=""))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows, {sum(1 for r in rows if r['tpu_ms'] != '')} with a TPU measurement)")


if __name__ == "__main__":
    main()
