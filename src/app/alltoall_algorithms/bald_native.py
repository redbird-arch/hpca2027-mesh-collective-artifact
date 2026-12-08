"""ctypes bridge for the native BALD allocator (``build/libbald_backtrack``).

The C++ code mirrors the Python allocators operation for operation (same
sweep order, priority tuples, xorshift64* stream and acceptance rule), so
``implementation="cpp"`` must yield exactly the paths that
``implementation="python"`` yields. ``solver_time_us`` is measured inside C
after the arrays crossed the language boundary; the wrapper time includes
array marshalling and schedule reconstruction.
"""

from __future__ import annotations

import ctypes

ACCEPTANCE_NAMES = ("busybarn", "lexicographic")
import os
import sys
import time
from collections.abc import Mapping
from typing import Dict, List, Tuple

from topology.mesh2d import Mesh2D

LinkKey = Tuple[int, int]

_LIBRARY: ctypes.CDLL | None = None
_STATUS = {
    0: "ok", 1: "bad input", 2: "unreachable destination",
    3: "output capacity exceeded", 4: "allocator made no progress",
}


class LinkC(ctypes.Structure):
    _fields_ = [("src", ctypes.c_int32), ("dst", ctypes.c_int32), ("link_id", ctypes.c_int32)]


class PairC(ctypes.Structure):
    _fields_ = [("src", ctypes.c_int32), ("dst", ctypes.c_int32), ("bits", ctypes.c_int64)]


class EdgeC(ctypes.Structure):
    _fields_ = [("tag", ctypes.c_int32), ("parent", ctypes.c_int32),
                ("child", ctypes.c_int32), ("depth", ctypes.c_int32)]


class StatsC(ctypes.Structure):
    _fields_ = [
        ("iterations", ctypes.c_int32), ("rounds", ctypes.c_int32),
        ("accepted", ctypes.c_int32), ("rejected", ctypes.c_int32),
        ("initial_max", ctypes.c_int64), ("final_max", ctypes.c_int64),
        ("final_max_links", ctypes.c_int32), ("seed", ctypes.c_uint64), ("acceptance", ctypes.c_int32),
        ("max_count", ctypes.c_int64), ("max_load", ctypes.c_double),
        ("total_load", ctypes.c_double), ("solver_time_us", ctypes.c_double),
    ]


def library_path() -> str:
    extension = ".dylib" if sys.platform == "darwin" else ".so"
    return os.path.normpath(os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "../../build/libbald_backtrack" + extension,
    ))


def native_available() -> bool:
    return os.path.isfile(library_path())


def load_library() -> ctypes.CDLL:
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    path = library_path()
    if not os.path.isfile(path):
        raise RuntimeError(f"native BALD library is missing: {path}; run `make bald_cpp`")
    library = ctypes.CDLL(path)
    common = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.POINTER(LinkC),
    ]
    tail = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32,
        ctypes.POINTER(EdgeC), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(StatsC),
    ]
    library.bald_alltoall_route.argtypes = (
        common + [ctypes.c_int32, ctypes.POINTER(PairC), ctypes.c_double, ctypes.c_double] + tail
    )
    library.bald_alltoall_route.restype = ctypes.c_int32
    library.bald_allgather_route.argtypes = (
        common + [ctypes.c_int64, ctypes.c_double, ctypes.c_double] + tail
    )
    library.bald_allgather_route.restype = ctypes.c_int32
    _LIBRARY = library
    return library


def mesh_arrays(mesh: Mesh2D):
    """Alive nodes (ascending) and alive directed links in link_id order."""
    nodes = list(mesh.alive_card_ids())
    node_set = set(nodes)
    links: List[Tuple[int, int, int]] = []
    for link in sorted(mesh.alive_links(), key=lambda item: item.link_id):
        if link.src_card in node_set and link.dst_card in node_set:
            links.append((link.src_card, link.dst_card, link.link_id))
    node_array = (ctypes.c_int32 * len(nodes))(*nodes)
    link_array = (LinkC * len(links))(*[LinkC(*item) for item in links])
    link_id_by_pair = {(src, dst): link_id for src, dst, link_id in links}
    return nodes, node_array, links, link_array, link_id_by_pair


def stats_dict(stats: StatsC, iterations: int, wrapper_time_us: float) -> Dict[str, object] | None:
    if iterations <= 0:
        return None
    return dict(
        iterations=int(stats.iterations), rounds=int(stats.rounds),
        accepted=int(stats.accepted), rejected=int(stats.rejected),
        initial_max=int(stats.initial_max), final_max=int(stats.final_max),
        final_max_links=int(stats.final_max_links), seed=int(stats.seed), acceptance=ACCEPTANCE_NAMES[int(stats.acceptance)],
        implementation="cpp", solver_time_us=float(stats.solver_time_us),
        wrapper_time_us=float(wrapper_time_us),
    )


def route_alltoall_native(
    mesh: Mesh2D,
    pair_workloads: Mapping[Tuple[int, int], int],
    *,
    alpha: float, beta: float, gamma: float,
    backtrack_iterations: int, backtrack_seed: int,
    backtrack_acceptance: str = "busybarn",
):
    """Return (edges, stats) where edges are (pair_index, parent, child, depth)."""
    from alltoall_algorithms.bald_backtrack import ACCEPTANCE_RULES
    acceptance_code = ACCEPTANCE_RULES.index(backtrack_acceptance)
    library = load_library()
    started = time.perf_counter()
    nodes, node_array, links, link_array, link_id_by_pair = mesh_arrays(mesh)
    pairs = sorted(pair_workloads.items())
    pair_array = (PairC * len(pairs))(*[PairC(src, dst, int(bits)) for (src, dst), bits in pairs])
    capacity = len(pairs) * max(1, len(nodes))
    edges = (EdgeC * capacity)()
    count = ctypes.c_int32(0)
    stats = StatsC()
    status = library.bald_alltoall_route(
        len(nodes), node_array, len(links), link_array,
        len(pairs), pair_array, float(mesh.link_bandwidth), float(mesh.link_latency),
        float(alpha), float(beta), float(gamma),
        int(backtrack_iterations), int(backtrack_seed) & ((1 << 64) - 1), acceptance_code,
        edges, capacity, ctypes.byref(count), ctypes.byref(stats),
    )
    if status != 0:
        raise RuntimeError(f"native BALD AllToAll failed: {_STATUS.get(status, status)}")
    result = [(edges[i].tag, edges[i].parent, edges[i].child, edges[i].depth) for i in range(count.value)]
    wrapper_us = (time.perf_counter() - started) * 1e6
    return pairs, result, stats, stats_dict(stats, backtrack_iterations, wrapper_us), link_id_by_pair


def route_allgather_native(
    mesh: Mesh2D,
    chunk_bits: int,
    *,
    alpha: float, beta: float, gamma: float,
    backtrack_iterations: int, backtrack_seed: int,
):
    """Return (edges, stats) where edges are (tag=source, parent, child, depth)."""
    library = load_library()
    started = time.perf_counter()
    nodes, node_array, links, link_array, link_id_by_pair = mesh_arrays(mesh)
    capacity = len(nodes) * max(1, len(nodes) - 1)
    edges = (EdgeC * capacity)()
    count = ctypes.c_int32(0)
    stats = StatsC()
    status = library.bald_allgather_route(
        len(nodes), node_array, len(links), link_array,
        int(chunk_bits), float(mesh.link_bandwidth), float(mesh.link_latency),
        float(alpha), float(beta), float(gamma),
        int(backtrack_iterations), int(backtrack_seed) & ((1 << 64) - 1), 0,
        edges, capacity, ctypes.byref(count), ctypes.byref(stats),
    )
    if status != 0:
        raise RuntimeError(f"native BALD AllGather failed: {_STATUS.get(status, status)}")
    result = [(edges[i].tag, edges[i].parent, edges[i].child, edges[i].depth) for i in range(count.value)]
    wrapper_us = (time.perf_counter() - started) * 1e6
    return result, stats, stats_dict(stats, backtrack_iterations, wrapper_us), link_id_by_pair


def build_bald_alltoall_schedule_native(
    mesh: Mesh2D,
    data_bits: int,
    alpha: float = 100.0,
    beta: float = 1.0,
    gamma: float = 100.0,
    *,
    demands=None,
    volume_scale_bits: int = 1,
    backtrack_iterations: int = 0,
    backtrack_seed: int = 123,
    backtrack_acceptance: str = "busybarn",
):
    """Native twin of ``bald.build_bald_alltoall_schedule``."""
    from alltoall_algorithms import bald as bald_py
    from alltoall_algorithms.alltoallv import prepare_demands
    from alltoall_algorithms.faults import alive_nodes
    from alltoall_algorithms.model import alltoall_pair_bits

    nodes = alive_nodes(mesh)
    if not nodes:
        raise ValueError("BALD AllToAll requires a surviving participant")
    if demands is None:
        pair_bits = alltoall_pair_bits(data_bits, len(nodes))
        pair_workloads = {
            (source, destination): pair_bits
            for source in nodes for destination in nodes if source != destination
        }
    else:
        pair_bits = None
        pair_workloads = prepare_demands(mesh, demands, volume_scale_bits=volume_scale_bits).bits
    if not pair_workloads:
        return bald_py.BaldScheduleResult(
            pair_bits=pair_bits, pair_workloads={}, max_link_count=0, max_link_load=0.0,
            total_link_load=0.0, paths={}, scheduled_edges=(),
        )
    pairs, raw_edges, stats, stats_info, link_id_by_pair = route_alltoall_native(
        mesh, pair_workloads, alpha=alpha, beta=beta, gamma=gamma,
        backtrack_iterations=backtrack_iterations, backtrack_seed=backtrack_seed,
        backtrack_acceptance=backtrack_acceptance,
    )
    pair_workloads = dict(pairs)
    edges: List[bald_py.BaldPathEdge] = []
    paths: Dict[Tuple[int, int], List[LinkKey]] = {pair: [] for pair, _ in pairs}
    for step, (tag, parent, child, depth) in enumerate(raw_edges):
        source, destination = pairs[tag][0]
        link = (parent, child)
        edges.append(bald_py.BaldPathEdge(
            tag=tag, source=source, destination=destination, parent=parent, child=child,
            link=link, link_id=link_id_by_pair[link], depth=depth, alloc_step=step,
        ))
        paths[source, destination].append(link)
    path_tuples = {pair: tuple(links) for pair, links in paths.items()}
    bald_py._validate_paths(mesh, path_tuples, expected_pairs=set(path_tuples))
    scheduled_edges = bald_py._schedule_path_edges(edges, pair_workloads)
    return bald_py.BaldScheduleResult(
        pair_bits=pair_bits,
        pair_workloads=pair_workloads,
        max_link_count=int(stats.max_count),
        max_link_load=float(stats.max_load),
        total_link_load=float(stats.total_load),
        paths=path_tuples,
        scheduled_edges=scheduled_edges,
        backtrack_stats=stats_info,
    )
