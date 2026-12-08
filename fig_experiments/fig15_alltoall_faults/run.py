#!/usr/bin/env python3
"""Fig. 15: AllToAll of 1 GB on a 5x7 mesh under every single node failure, every single
link failure, and five placements each of two failed links, two failed nodes and a failed
2x2 block."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae

ROWS, COLS = 5, 7
METHODS = ["pairwise4", "mpiring", "bald", "bald_bt", "water"]

jobs = []
singles = ae.single_faults(ROWS, COLS)
multis = ae.multi_faults(ROWS, COLS)
if ae.smoke():
    singles = singles[:3] + singles[-2:]
    multis = [m for m in multis if m[0] in ("healthy", "links2_0", "nodes2_0", "cluster_0")]
for case_id, case_class, nodes, links in singles:
    methods = [m for m in METHODS if not (case_class == "fault_baseline" and m in ("bald_bt", "water"))]
    jobs += [ae.Job("alltoall", m, ROWS, COLS, case_id, case_class, failed_nodes=nodes, failed_links=links) for m in methods]
for case_id, kind, nodes, links in multis:
    jobs += [ae.Job("alltoall", m, ROWS, COLS, case_id, kind, failed_nodes=nodes, failed_links=links, series=True) for m in METHODS]
ae.run("fig15_alltoall_faults", jobs)
