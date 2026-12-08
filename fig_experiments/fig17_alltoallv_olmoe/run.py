#!/usr/bin/env python3
"""Fig. 17: AllToAllV on a 4x8 mesh for the 32 OLMoE expert-dispatch matrices
(16 MoE layers; prefill at batch 16 and decode at batch 1024)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae

BATCH = {"prefill": 16, "decode": 1024}
METHODS = ["pairwise4", "mpiring", "bald", "bald_bt", "water"]
layers = [1, 9] if ae.smoke() else range(1, 17)
jobs = []
for phase, batch in BATCH.items():
    for layer in layers:
        matrix = ae.DATA / f"olmoe_alltoallv_4x8/olmoe_{phase}_bs{batch}_layer{layer:02d}_dispatch.csv"
        jobs += [ae.Job("alltoallv", m, 4, 8, f"{phase}_{layer}", "olmoe", matrix=matrix, tag=f"bs{batch}", series=True)
                 for m in METHODS]
ae.run("fig17_alltoallv_olmoe", jobs)
