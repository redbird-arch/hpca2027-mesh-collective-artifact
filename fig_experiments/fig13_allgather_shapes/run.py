#!/usr/bin/env python3
"""Fig. 13: AllGather of 1 GB on every mesh from 2x2 to 10x10 and on five large meshes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae

METHODS = ["mpiring", "twodring", "ringbiodd", "multitree", "tidalmesh", "tacos", "bald", "wave", "wheel"]
shapes = [(r, c) for r in range(2, 11) for c in range(2, 11)]
large = ae.LARGE_AG
if ae.smoke():
    shapes, large = [(2, 2), (3, 4), (5, 5)], [(7, 12)]
jobs = [ae.Job("allgather", m, r, c, f"shape_{r}x{c}", "shape") for r, c in shapes for m in METHODS]
jobs += [ae.Job("allgather", m, r, c, "healthy", "large", mem_gb=ae.large_mem_gb(r, c, m), timeout_s=6 * 3600, series=True,
                extra=ae.wave_options(r, c, m))
         for r, c in large for m in METHODS]
ae.run("fig13_allgather_shapes", jobs)
