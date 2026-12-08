#!/usr/bin/env python3
"""Fig. 12: AllGather of 1 GB on a 5x9 mesh under every single node failure, every single
link failure, and five placements each of two failed links, two failed nodes and a failed
2x2 block."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae

ROWS, COLS = 5, 9
NODE_METHODS = ["mpiring", "multitree", "tacos", "bald", "wheel", "bald_bt"]
LINK_METHODS = NODE_METHODS + ["twodring"]            # the 2D ring is defined for link failures only
MULTI_METHODS = ["mpiring", "multitree", "tacos", "bald", "bald_bt", "wheel"]

jobs = []
singles = ae.single_faults(ROWS, COLS)
multis = ae.multi_faults(ROWS, COLS)
if ae.smoke():
    singles = singles[:1] + singles[1:3] + singles[-2:]
    multis = [m for m in multis if m[0] in ("healthy", "links2_0", "nodes2_0", "cluster_0")]
for case_id, case_class, nodes, links in singles:
    methods = [m for m in (NODE_METHODS if nodes else LINK_METHODS) if not (case_class == "fault_baseline" and m == "bald_bt")]
    jobs += [ae.Job("allgather", m, ROWS, COLS, case_id, case_class, failed_nodes=nodes, failed_links=links) for m in methods]
for case_id, kind, nodes, links in multis:
    for m in MULTI_METHODS:
        jobs.append(ae.Job("allgather", m, ROWS, COLS, case_id, kind, failed_nodes=nodes, failed_links=links,
                           runner="wheel_multifault" if m == "wheel" else "", series=True))
ae.run("fig12_allgather_faults", jobs)
