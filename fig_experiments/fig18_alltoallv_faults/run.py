#!/usr/bin/env python3
"""Fig. 18: AllToAllV (OLMoE prefill, batch 16, layer 1) on a 4x8 mesh under every single node
failure, every single link failure, and five placements each of two failed links, two failed
nodes and a failed 2x2 block."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae

ROWS, COLS = 4, 8
MATRIX = ae.DATA / "olmoe_alltoallv_4x8/olmoe_prefill_bs16_layer01_dispatch.csv"
METHODS = ["pairwise4", "mpiring", "bald", "bald_bt", "water"]

cases = [(f"node_{n}", "node", [n], []) for n in range(ROWS * COLS)]
cases += [(f"link_{u}_{v}", "link", [], [(u, v)]) for u, v in ae.mesh_links(ROWS, COLS)]
multis = ae.multi_faults(ROWS, COLS)
if ae.smoke():
    cases = cases[:2] + cases[-2:]
    multis = [m for m in multis if m[0] in ("healthy", "links2_0", "nodes2_0", "cluster_0")]
jobs = [ae.Job("alltoallv", m, ROWS, COLS, case_id, kind, matrix=MATRIX, tag="prefill_bs16_l01",
               failed_nodes=nodes, failed_links=links, series=True)
        for case_id, kind, nodes, links in multis + cases for m in METHODS]
ae.run("fig18_alltoallv_faults", jobs)
