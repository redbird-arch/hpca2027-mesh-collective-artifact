"""
TE-CCL AllGather
================

Wrapper for TE-CCL (Traffic Engineering-based Collective Communication
solver) to generate AllGather schedules on 2D mesh topologies.

TE-CCL models AllGather as a multi-commodity flow problem and solves
a MILP via Gurobi. The solver outputs per-epoch flows: which chunk
travels on which link at which epoch.

Requires: Gurobi license + TE-CCL in MeshSim/third_party/teccl/
"""

import os
import sys
import math
import copy
from typing import List, Tuple, Dict
from collections import defaultdict

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

_PROJECT_ROOT = os.path.normpath(os.path.join(file_path, '../../'))
_TECCL_ROOT = os.path.join(_PROJECT_ROOT, 'third_party', 'teccl')
sys.path.insert(0, _TECCL_ROOT)

from mesh2d import Mesh2D
from description import TaskGraph
from allgather_algorithms.faults import SurvivorView

from teccl.input_data import (
    TopologyParams, GurobiParams, InstanceParams, UserInputParams,
    Collective, EpochType, ObjectiveType, SolutionMethod,
)
from teccl.topologies.topology import Topology
from teccl.solvers.allgather import AllGatherFormulation


# ----------------------------------------------------------------
# Build TE-CCL topology from MeshSim Mesh2D
# ----------------------------------------------------------------

class _MeshTopologyFromMeshSim(Topology):
    """TE-CCL Topology built from the surviving subgraph of a MeshSim Mesh2D.

    Supports irregular (faulted) meshes: the topology is built over the
    dense ``0..N_alive-1`` survivor index space (``SurvivorView``), with
    capacity/alpha set only for surviving links. On a fault-free mesh the
    survivor view is the identity, so behaviour is unchanged.
    """

    def __init__(self, view: SurvivorView, chunk_size_gb: float, alpha_sec: float = 0.0):
        self._view = view
        self._chunk_size_gb = chunk_size_gb
        self._alpha_sec = alpha_sec
        topo_params = TopologyParams(
            name="MeshSim_Mesh",
            chassis=1,
            chunk_size=chunk_size_gb,
            alpha=(alpha_sec, 0),
            side_length=max(view.mesh.rows, view.mesh.cols),
        )
        super().__init__(topo_params)

    def construct_topology(self, topo_input: TopologyParams):
        view = self._view
        N = view.n_alive
        self.node_per_chassis = N

        # capacity[i][j] = chunks/sec = bandwidth_GBps / chunk_size_GB.
        # bandwidth: Gbps -> GB/s = Gbps / 8. Built in dense survivor space.
        bw_gbs = view.mesh.link_bandwidth / 8.0
        speed = bw_gbs / self._chunk_size_gb

        self.capacity = [[0.0] * N for _ in range(N)]
        self.alpha = [[-1.0] * N for _ in range(N)]

        for i, j in view.edges_dense:
            self.capacity[i][j] = speed
            self.alpha[i][j] = self._alpha_sec

    def set_switch_indicies(self) -> None:
        super().set_switch_indicies()


def _teccl_schedule_to_graph(
    mesh: Mesh2D,
    view: SurvivorView,
    flows: list,
    bits_per_chunk: int,
) -> TaskGraph:
    """Convert TE-CCL flows [(s, i, j, c, k), ...] (dense survivor indices)
    to IR P2P tasks over real mesh card IDs."""
    graph = TaskGraph(mesh)

    # Group by (source, chunk) for dependency chains; remap to real IDs.
    chunk_flows: Dict[Tuple[int, int], List] = defaultdict(list)
    for s, i, j, c, k in flows:
        ri, rj = view.to_real(i), view.to_real(j)
        chunk_flows[(s, c)].append((k, ri, rj))

    for key in chunk_flows:
        chunk_flows[key].sort()

    last_arrival: Dict[Tuple[int, int, int], int] = {}

    for (s, c), hops in chunk_flows.items():
        for k, ri, rj in hops:
            if not mesh.are_neighbors(ri, rj):
                continue

            dep_key = (s, c, ri)
            deps = ()
            if dep_key in last_arrival:
                deps = (last_arrival[dep_key],)

            task_id = graph.p2p(
                ri,
                rj,
                bits_per_chunk,
                path=[(ri, rj)],
                deps=deps,
                order=k,
                name=f"teccl_src{s}_chunk{c}_epoch{k}_{ri}to{rj}",
            )
            last_arrival[(s, c, rj)] = task_id

    return graph


# ----------------------------------------------------------------
# Public API
# ----------------------------------------------------------------

def allgather_teccl(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
    num_chunks: int = 1,
    num_epochs: int = -1,
    time_limit_hrs: float = 0.1,
    teccl_no_time_limit: bool = False,
    teccl_threads: int = 0,
) -> TaskGraph:
    R, C = mesh.rows, mesh.cols

    # AllGather runs over the surviving cards only.
    view = SurvivorView(mesh)
    N = view.n_alive

    per_node_bits = math.ceil(data_bits / N)
    bits_per_chunk = math.ceil(per_node_bits / num_chunks)
    chunk_size_gb = bits_per_chunk / (8 * 1e9)  # bits -> GB

    # Alpha in seconds
    alpha_sec = mesh.link_latency * 1e-9

    if verbose:
        bw_gbs = mesh.link_bandwidth / 8.0
        speed = bw_gbs / chunk_size_gb
        epoch_dur = 1.0 / speed
        fault_note = (f", faults: {len(mesh.failed_nodes)} nodes / "
                      f"{len(mesh.failed_links)} links") if mesh.has_faults else ""
        print(f"  teccl: {R}x{C}, N_alive={N}{fault_note}, num_chunks={num_chunks}, "
              f"chunk={bits_per_chunk} bits ({chunk_size_gb:.2e} GB), "
              f"speed={speed:.2e} chunks/s, epoch~{epoch_dur:.2e} s")

    # Build topology over the survivor subgraph
    topo = _MeshTopologyFromMeshSim(view, chunk_size_gb, alpha_sec)

    # Build user input
    user_input = UserInputParams()
    user_input.topology = TopologyParams(
        name="MeshSim_Mesh", chassis=1, chunk_size=chunk_size_gb,
        alpha=(alpha_sec, 0), side_length=max(R, C),
    )
    # NOTE: output_flag is hard-coded to 0 regardless of MeshSim's `verbose`.
    # Setting output_flag=1 triggers the vendored TECCL's encode_problem()
    # to call model.setParam("LogFile", "Logs/...log") with a RELATIVE path,
    # which raises gurobipy.GurobiError "Unable to write file" whenever the
    # current cwd has no writable ./Logs directory. MeshSim's `verbose` is
    # meant to gate Python-level progress prints only — it should not
    # drive Gurobi's internal log-file writing.
    user_input.gurobi = GurobiParams(
        time_limit=None if teccl_no_time_limit else time_limit_hrs,
        output_flag=0,
        solution_limit=1,
        threads=teccl_threads,
    )
    user_input.instance = InstanceParams(
        collective=Collective.ALLGATHER,
        num_chunks=num_chunks,
        epoch_type=EpochType.FASTEST_LINK,
        num_epochs=num_epochs,
        objective_type=ObjectiveType.PAPER,
        solution_method=SolutionMethod.ONE_SHOT,
    )

    # Create solver directly
    solver = AllGatherFormulation(user_input, topo)

    if verbose:
        print(f"  teccl: epoch_duration={solver.epoch_duration:.2e}, "
              f"num_epochs={solver.num_epochs}")

    # Solve
    result = solver.encode_problem()

    flows, info = solver.get_schedule()

    if not flows:
        print(f"  teccl: WARNING — no solution found (status={result})")
        return TaskGraph(mesh)

    epochs_req = solver.find_demand_satisfied_k() + 1
    if verbose:
        print(f"  teccl: {len(flows)} flows, {epochs_req} epochs needed, "
              f"finish_time={epochs_req * solver.epoch_duration:.2e} s")

    graph = _teccl_schedule_to_graph(mesh, view, flows, bits_per_chunk)

    if verbose:
        print(f"  teccl: {len(graph.tasks)} IR tasks")

    return graph
