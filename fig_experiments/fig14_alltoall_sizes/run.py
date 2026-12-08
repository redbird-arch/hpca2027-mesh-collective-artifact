#!/usr/bin/env python3
"""Fig. 14: fault-free AllToAll on a 5x7 mesh, aggregate volume 64 KB to 2 GB."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae

METHODS = ["pairwise4", "mpiring", "twodline", "bald", "bald_bt", "water"]
sizes = ["64kb", "64mb", "1gb"] if ae.smoke() else ae.SIZES
jobs = [ae.Job("alltoall", method, 5, 7, "mesh_5x7", "healthy", data=size) for method in METHODS for size in sizes]
ae.run("fig14_alltoall_sizes", jobs)
