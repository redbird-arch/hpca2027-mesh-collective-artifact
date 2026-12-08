"""
TACOS AllGather

Uses the TACOS (Topology-Aware Collective Algorithm Synthesizer) to
synthesize an optimized AllGather schedule for a 2D mesh, then converts
the schedule into IR tasks.

TACOS models the mesh topology and uses a time-expanded network with
random matching to find near-optimal link-conflict-free schedules.
All transfers are between adjacent nodes (single-hop).

The synthesis is non-deterministic; multiple runs are performed and
the best (shortest collective time) is used.
"""

import os
import sys
import math
import subprocess
import tempfile
from typing import List, Tuple, Dict

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

_PROJECT_ROOT = os.path.normpath(os.path.join(file_path, '../../'))
TACOS_BIN = os.path.join(_PROJECT_ROOT, 'build', 'tacos_cli')

from mesh2d import Mesh2D
from description import TaskGraph
from allgather_algorithms.faults import SurvivorView


def _run_tacos(
    width: int,
    height: int,
    bandwidth_gibs: float,
    latency_us: float,
    collectives_count: int,
    chunk_size_bytes: int,
    num_runs: int = 5,
    survivor_file: str = "",
) -> Tuple[float, List[Tuple[int, int, int, int]]]:
    """
    Call tacos_cli and parse the schedule.

    When ``survivor_file`` is given (faulted mesh), tacos_cli builds the
    topology from that dense survivor edge list instead of a full mesh; the
    returned src/dest are then dense survivor indices.

    Returns:
        (collective_time_us, [(timestep, src, dest, chunk), ...])
    """
    cmd = [
        TACOS_BIN,
        str(width), str(height),
        str(bandwidth_gibs), str(latency_us),
        str(collectives_count), str(chunk_size_bytes),
        str(num_runs),
    ]
    if survivor_file:
        cmd.append(survivor_file)

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"tacos_cli failed (exit {result.returncode}):\n{result.stderr}"
        )

    schedule = []
    collective_time = 0.0

    for line in result.stdout.strip().split('\n'):
        parts = line.split('\t')
        if parts[0] == 'SCHEDULE':
            timestep = int(parts[1])
            src = int(parts[2])
            dest = int(parts[3])
            chunk = int(parts[4])
            schedule.append((timestep, src, dest, chunk))
        elif parts[0] == 'RESULT':
            collective_time = float(parts[1])

    return collective_time, schedule


def allgather_tacos(
    mesh: Mesh2D,
    data_bits: int,
    collectives_count: int = 3,
    num_runs: int = 5,
    verbose: bool = False,
) -> TaskGraph:
    """
    Build a TACOS-synthesized AllGather task graph on a 2D mesh.

    Args:
        mesh: Mesh2D topology
        data_bits: Total AllGather data size (bits)
        collectives_count: Number of initial chunks per NPU for TACOS
        num_runs: Synthesis attempts (best is kept)
        verbose: Print TACOS stats

    Returns:
        TaskGraph containing explicit one-hop P2P tasks.
    """
    R, C = mesh.rows, mesh.cols

    # AllGather runs over the surviving cards only. The TACOS schedule works
    # in the dense 0..N_alive-1 survivor space; we map indices back to real
    # card IDs on emit. On a fault-free mesh the view is the identity.
    view = SurvivorView(mesh)
    N = view.n_alive

    # Convert to TACOS units
    # TACOS bandwidth: GiB/s, TACOS latency: us
    # MeshSim bandwidth: Gbps (bits/ns), MeshSim latency: ns
    # 1 GiB/s = 8.589934592 Gbps
    bandwidth_gibs = mesh.link_bandwidth / 8.589934592
    latency_us = mesh.link_latency / 1000.0  # ns -> us

    # data_bits = total AllGather data
    # per_node = ceil(data_bits / N_alive)
    # Each NPU has collectivesCount chunks: chunk = ceil(per_node / collectivesCount)
    # TACOS chunkSize = outputBufferSize / (N * collectivesCount) = per_node / collectivesCount
    per_node_bits = math.ceil(data_bits / N)
    chunk_bits = math.ceil(per_node_bits / collectives_count)
    chunk_size_bytes = math.ceil(chunk_bits / 8)
    if chunk_size_bytes < 1:
        chunk_size_bytes = 1

    # On a faulted mesh, hand tacos_cli the surviving subgraph as a dense
    # directed edge list so it synthesizes over survivors only.
    survivor_file = ""
    tmp_path = None
    if mesh.has_faults:
        fd, tmp_path = tempfile.mkstemp(prefix="tacos_surv_", suffix=".txt")
        with os.fdopen(fd, "w") as f:
            f.write(f"{view.n_alive}\n")
            for s, d in view.edges_dense:
                f.write(f"{s} {d}\n")
        survivor_file = tmp_path

    try:
        collective_time, schedule = _run_tacos(
            C, R, bandwidth_gibs, latency_us,
            collectives_count, chunk_size_bytes, num_runs,
            survivor_file=survivor_file,
        )
    finally:
        if tmp_path is not None:
            os.unlink(tmp_path)

    if verbose:
        num_timesteps = max(t for t, _, _, _ in schedule) + 1 if schedule else 0
        fault_note = (f", faults: {len(mesh.failed_nodes)} nodes / "
                      f"{len(mesh.failed_links)} links") if mesh.has_faults else ""
        print(f"  tacos: N_alive={N}{fault_note}, {collectives_count} collectives, "
              f"{num_timesteps} timesteps, {len(schedule)} transfers, "
              f"collective_time={collective_time:.2f} us")

    graph = TaskGraph(mesh)

    # Build tasks from the per-hop TACOS schedule.
    # Track delivery: delivered[(chunk, node)] = task_id  (real card IDs)
    delivered: Dict[Tuple[int, int], int] = {}

    # Sort by timestep for correct dependency resolution
    schedule.sort(key=lambda x: x[0])

    for timestep, src, dest, chunk in schedule:
        rsrc, rdest = view.to_real(src), view.to_real(dest)
        if not mesh.are_neighbors(rsrc, rdest):
            raise ValueError(
                f"TACOS transfer {rsrc}->{rdest} not an adjacent link in mesh"
            )

        # Dependency: if src is not the original owner of this chunk,
        # it must have received it from a prior transfer
        dep = delivered.get((chunk, rsrc))
        deps = () if dep is None else (dep,)

        task_id = graph.p2p(
            rsrc,
            rdest,
            chunk_bits,
            path=[(rsrc, rdest)],
            deps=deps,
            order=timestep,
            name=f"tacos_chunk{chunk}_t{timestep}_{rsrc}to{rdest}",
        )
        delivered[(chunk, rdest)] = task_id

    return graph
