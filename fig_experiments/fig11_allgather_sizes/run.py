#!/usr/bin/env python3
"""Fig. 11: fault-free AllGather on a 5x9 mesh, aggregate volume 64 KB to 2 GB."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ae

METHODS = ["mpiring", "twodring", "ringbiodd", "multitree", "tidalmesh", "tacos", "bald", "bald_bt", "wave", "wheel"]
sizes = ["64kb", "64mb", "1gb"] if ae.smoke() else ae.SIZES
jobs = [ae.Job("allgather", method, 5, 9, "mesh_5x9", "healthy", data=size) for method in METHODS for size in sizes]
ae.run("fig11_allgather_sizes", jobs)
