#!/usr/bin/env python3
"""Fig. 16: AllToAll of 1 GB on every mesh from 2x2 to 10x10 and on three large meshes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae

METHODS = ["pairwise4", "mpiring", "twodline", "bald", "water"]
shapes = [(r, c) for r in range(2, 11) for c in range(2, 11)]
large = ae.LARGE_AT
if ae.smoke():
    shapes, large = [(2, 2), (3, 4), (5, 5)], [(7, 12)]
jobs = [ae.Job("alltoall", m, r, c, f"shape_{r}x{c}", "shape") for r, c in shapes for m in METHODS]
jobs += [ae.Job("alltoall", m, r, c, "healthy", "large", mem_gb=ae.large_mem_gb(r, c, m), timeout_s=6 * 3600, series=True)
         for r, c in large for m in METHODS]
ae.run("fig16_alltoall_shapes", jobs)
