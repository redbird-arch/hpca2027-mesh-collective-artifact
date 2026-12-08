"""Topology bounds on the effective bandwidth of a 1 GiB collective (224 GB/s links, 2 ns)."""
import importlib.util
import sys

import ae

sys.path.insert(0, str(ae.APP))
DATA_BYTES = ae.GIB


def bound_gbps(collective: str, rows: int, cols: int) -> float:
    if collective == "allgather":
        spec = importlib.util.spec_from_file_location("ag_bound", ae.APP / "allgather_algorithms/synthetic_pic.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.compute_optimal_bandwidth_gb_s(DATA_BYTES // 1024, rows, cols, ae.BANDWIDTH_GBPS, ae.LATENCY_CYCLES / ae.FREQUENCY_GHZ)
    from alltoall_algorithms.model import alltoall_pair_bits, alltoall_time_lower_bound
    pair_bits = alltoall_pair_bits(DATA_BYTES * 8, rows * cols)
    return DATA_BYTES / alltoall_time_lower_bound(rows, cols, pair_bits, ae.BANDWIDTH_GBPS, ae.LATENCY_CYCLES / ae.FREQUENCY_GHZ)
