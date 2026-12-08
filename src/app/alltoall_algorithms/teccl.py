"""TECCL-backed AllToAll expressed through the common task IR."""

from __future__ import annotations

import copy
import math
import os
import sys
from collections import defaultdict
from collections.abc import Mapping
from typing import Optional

import numpy as np

file_path = os.path.dirname(os.path.realpath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(file_path, "../../"))
_TECCL_ROOT = os.path.join(_PROJECT_ROOT, "third_party", "teccl")
sys.path.insert(0, _TECCL_ROOT)
sys.path.append(os.path.join(file_path, "../"))
sys.path.append(_PROJECT_ROOT)

from topology.mesh2d import Mesh2D
from description import TaskGraph
from collective_algorithms import DenseTopologyView
from collective_algorithms.solver_runtime import solver_working_directory
from collective_algorithms.teccl_common import MeshTopologyFromMeshSim
from alltoall_algorithms.alltoallv import PreparedDemands, prepare_demands
from alltoall_algorithms.faults import fault_aware_link_path
from alltoall_algorithms.model import alltoall_pair_bits, middle_link_load

from teccl.input_data import (
    Collective,
    EpochType,
    GurobiParams,
    InstanceParams,
    ObjectiveType,
    SolutionMethod,
    TopologyParams,
    UserInputParams,
)
from teccl.solvers.alltoall import AlltoAllFormulation


DemandKey = tuple[int, int]


def _prepare_weighted_demands(
    mesh: Mesh2D,
    demands: Mapping[DemandKey, int],
    *,
    volume_scale_bits: int,
    demands_prepared: bool,
) -> tuple[PreparedDemands, int, dict[DemandKey, int]]:
    """Return normalized bits, their exact GCD unit, and integer unit counts."""
    prepared = prepare_demands(
        mesh,
        demands,
        volume_scale_bits=1 if demands_prepared else volume_scale_bits,
    )
    unit_bits = math.gcd(*prepared.bits.values())
    if unit_bits <= 0:
        raise AssertionError("TECCL AllToAllV demand unit must be positive")
    units = {
        pair: bits // unit_bits for pair, bits in prepared.bits.items()
    }
    if any(
        units[pair] * unit_bits != bits
        for pair, bits in prepared.bits.items()
    ):
        raise AssertionError("TECCL demand GCD did not preserve exact volumes")
    return prepared, unit_bits, units


def _weighted_demand_tensor(
    view: DenseTopologyView,
    demand_units: Mapping[DemandKey, int],
    num_chunks: int,
) -> np.ndarray:
    """Build TECCL's destination-indexed tensor from sparse weighted pairs."""
    participants = view.n_alive
    tensor = np.zeros(
        (participants, participants, participants * num_chunks),
        dtype=np.int64,
    )
    for (real_src, real_dst), units in sorted(demand_units.items()):
        dense_src = view.to_dense(real_src)
        dense_dst = view.to_dense(real_dst)
        quotient, remainder = divmod(units, num_chunks)
        for chunk_index in range(num_chunks):
            chunk_units = quotient + (chunk_index < remainder)
            if chunk_units:
                chunk = dense_dst + chunk_index * participants
                tensor[dense_src][dense_dst][chunk] = chunk_units
    if int(tensor.sum()) != sum(demand_units.values()):
        raise AssertionError("TECCL weighted tensor changed total demand")
    return tensor


def _weighted_path_congestion(
    mesh: Mesh2D,
    demand_units: Mapping[DemandKey, int],
) -> tuple[int, int]:
    """Return fixed-route unit congestion and active-demand dilation."""
    link_load: dict[int, int] = defaultdict(int)
    dilation = 0
    for (src, dst), units in demand_units.items():
        path = fault_aware_link_path(mesh, src, dst)
        dilation = max(dilation, len(path))
        for link_id in path:
            link_load[link_id] += units
    return max(link_load.values(), default=0), dilation


def _validate_weighted_flows(
    flows: list,
    demand_tensor: np.ndarray,
    participants: int,
    *,
    tolerance: float = 1e-4,
) -> None:
    """Check source/destination net flow against every weighted chunk."""
    balance: dict[tuple[int, int, int], float] = defaultdict(float)
    for entry in flows:
        if len(entry) != 6:
            raise ValueError("weighted TECCL flow is missing its volume")
        source, src, dst, chunk, volume, _epoch = entry
        balance[source, chunk, src] += float(volume)
        balance[source, chunk, dst] -= float(volume)

    for source in range(participants):
        for destination in range(participants):
            for chunk in range(demand_tensor.shape[2]):
                demand = float(demand_tensor[source, destination, chunk])
                if demand == 0:
                    continue
                for node in range(participants):
                    expected = (
                        demand if node == source
                        else -demand if node == destination
                        else 0.0
                    )
                    actual = balance[source, chunk, node]
                    if abs(actual - expected) > tolerance:
                        raise RuntimeError(
                            "TECCL weighted flow mismatch for "
                            f"source={source}, destination={destination}, "
                            f"chunk={chunk}, node={node}: "
                            f"actual={actual}, expected={expected}"
                        )


def _teccl_schedule_to_graph(
    mesh: Mesh2D,
    view: DenseTopologyView,
    flows: list,
    bits_per_unit: int,
) -> TaskGraph:
    graph = TaskGraph(mesh)
    chunk_flows: dict[
        tuple[int, int], list[tuple[int, int, int, float]]
    ] = (
        defaultdict(list)
    )
    for entry in flows:
        if len(entry) == 6:
            source, src, dst, chunk, volume, epoch = entry
        else:
            source, src, dst, chunk, epoch = entry
            volume = 1.0
        if volume < 1e-6:
            continue
        chunk_flows[(source, chunk)].append(
            (epoch, view.to_real(src), view.to_real(dst), float(volume))
        )

    last_arrival: dict[tuple[int, int, int], int] = {}
    for (source, chunk), hops in sorted(chunk_flows.items()):
        for epoch, src, dst, volume in sorted(hops):
            if not mesh.are_neighbors(src, dst):
                raise ValueError(
                    f"TECCL emitted non-adjacent hop {src}->{dst}"
                )
            transfer_bits = int(round(volume * bits_per_unit))
            if transfer_bits <= 0:
                continue
            deps = ()
            key = (source, chunk, src)
            if key in last_arrival:
                deps = (last_arrival[key],)
            task_id = graph.p2p(
                src,
                dst,
                transfer_bits,
                path=[(src, dst)],
                deps=deps,
                order=epoch,
                name=(
                    f"teccl_source{source}_chunk{chunk}_"
                    f"epoch{epoch}_{src}to{dst}_{transfer_bits}bits"
                ),
            )
            last_arrival[(source, chunk, dst)] = task_id
    return graph


def _teccl_aggregate_schedule_to_graph(
    mesh: Mesh2D,
    view: DenseTopologyView,
    flows: list,
    bits_per_unit: int,
) -> TaskGraph:
    """Emit the weighted LP's link/epoch schedule without lossy path recovery.

    Vendored TECCL models AllToAll flows by source and consumes fractional
    volumes at each destination.  Its optional per-chunk path reconstruction
    cannot reliably assign a source's split flow back to weighted destination
    chunks.  The link/epoch variables are the actual optimized schedule, so
    aggregate them per directed link and place a barrier between epochs.
    """
    by_epoch_link: dict[tuple[int, int, int], float] = defaultdict(float)
    for _source, src, dst, volume, epoch in flows:
        if volume > 1e-9:
            by_epoch_link[(epoch, src, dst)] += float(volume)

    graph = TaskGraph(mesh)
    previous_epoch: tuple[int, ...] = ()
    epochs = sorted({key[0] for key in by_epoch_link})
    for epoch in epochs:
        current_epoch: list[int] = []
        for (_epoch, dense_src, dense_dst), volume in sorted(
            by_epoch_link.items()
        ):
            if _epoch != epoch:
                continue
            src, dst = view.to_real(dense_src), view.to_real(dense_dst)
            transfer_bits = int(round(volume * bits_per_unit))
            if transfer_bits <= 0:
                continue
            current_epoch.append(
                graph.p2p(
                    src,
                    dst,
                    transfer_bits,
                    path=[(src, dst)],
                    deps=previous_epoch,
                    order=epoch,
                    name=(
                        f"teccl_weighted_epoch{epoch}_{src}to{dst}_"
                        f"{transfer_bits}bits"
                    ),
                )
            )
        previous_epoch = tuple(current_epoch)
    return graph


def alltoall_teccl(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
    *,
    num_chunks: int = 1,
    num_epochs: int = -1,
    time_limit_hrs: Optional[float] = None,
    solution_limit: Optional[int] = 1,
    teccl_threads: int = 0,
    artifact_dir: Optional[str] = None,
    demands: Mapping[DemandKey, int] | None = None,
    volume_scale_bits: int = 1,
    demands_prepared: bool = False,
) -> TaskGraph:
    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be positive, got {num_chunks}")

    view = DenseTopologyView(mesh)
    participants = view.n_alive
    prepared: PreparedDemands | None = None
    demand_units: dict[DemandKey, int] | None = None
    if demands is None:
        per_pair_bits = alltoall_pair_bits(data_bits, participants)
        bits_per_unit = math.ceil(per_pair_bits / num_chunks)
    else:
        prepared, bits_per_unit, demand_units = _prepare_weighted_demands(
            mesh,
            demands,
            volume_scale_bits=volume_scale_bits,
            demands_prepared=demands_prepared,
        )
    chunk_size_gb = bits_per_unit / (8 * 1e9)
    alpha_sec = mesh.link_latency * 1e-9

    if verbose:
        print(
            f"  teccl_a2a: {mesh.rows}x{mesh.cols}, "
            f"N_alive={participants}, num_chunks={num_chunks}, "
            f"unit={bits_per_unit} bits, "
            f"traffic={'AllToAllV' if demands is not None else 'AllToAll'}"
        )

    topology = MeshTopologyFromMeshSim(view, chunk_size_gb, alpha_sec)
    if num_epochs == -1:
        diameter = topology.get_max_hop_distance()
        epoch_duration = topology.epoch_duration_fast_link
        if alpha_sec > 0:
            epoch_duration = max(
                epoch_duration,
                alpha_sec / InstanceParams.alpha_epoch_duration_ratio_max,
            )
        alpha_ratio = alpha_sec / epoch_duration
        alpha_epochs = (
            math.ceil(alpha_ratio)
            if alpha_ratio > InstanceParams.alpha_threshold
            else 0
        )
        if demand_units is not None:
            congestion, diameter = _weighted_path_congestion(
                mesh, demand_units
            )
        elif mesh.has_faults:
            # A deliberately conservative bound when regular mesh cuts no
            # longer describe the active topology.
            congestion = participants * (participants - 1)
        else:
            _vertical, _horizontal, congestion = middle_link_load(
                mesh.rows, mesh.cols
            )
        congestion_epochs = (
            congestion if demand_units is not None
            else congestion * num_chunks
        )
        num_epochs = congestion_epochs + diameter * (1 + alpha_epochs)
        if verbose:
            print(
                f"  teccl_a2a: auto num_epochs={num_epochs} "
                f"(congestion={congestion_epochs}, "
                f"diameter={diameter}, alpha_epochs={alpha_epochs})"
            )

    user_input = UserInputParams()
    user_input.topology = TopologyParams(
        name="MeshSim_Mesh",
        chassis=1,
        chunk_size=chunk_size_gb,
        alpha=(alpha_sec, 0),
        side_length=max(mesh.rows, mesh.cols),
    )
    user_input.gurobi = GurobiParams(
        time_limit=time_limit_hrs,
        # Vendored TECCL writes a relative Logs/... file when this is 1.
        output_flag=0,
        solution_limit=solution_limit,
        threads=teccl_threads,
    )
    user_input.instance = InstanceParams(
        collective=Collective.ALLTOALL,
        num_chunks=num_chunks,
        epoch_type=EpochType.FASTEST_LINK,
        num_epochs=num_epochs,
        objective_type=ObjectiveType.PAPER,
        solution_method=SolutionMethod.ONE_SHOT,
    )

    solver_input = copy.deepcopy(user_input)
    # The AllToAll formulation expects the globally expanded chunk count.
    solver_input.instance.num_chunks = num_chunks * participants
    solver = AlltoAllFormulation(solver_input, topology)
    demand_tensor: np.ndarray | None = None
    if demand_units is not None:
        demand_tensor = _weighted_demand_tensor(
            view, demand_units, num_chunks
        )
        solver.demand = demand_tensor

    with solver_working_directory(artifact_dir):
        result = solver.encode_problem()
        if demand_tensor is not None and solver.model.SolCount > 0:
            raw_flows, _consumed = solver.get_flows_and_consumes()
            final_epoch = solver.find_demand_satisfied_k()
            flows = [flow for flow in raw_flows if flow[-1] <= final_epoch]
            info = {"3-Epochs_Required": final_epoch + 1}
        else:
            flows, info = solver.get_schedule()

    if not flows:
        raise RuntimeError(f"TECCL found no AllToAll solution (status={result})")
    graph = (
        _teccl_aggregate_schedule_to_graph(
            mesh, view, flows, bits_per_unit
        )
        if demand_tensor is not None
        else _teccl_schedule_to_graph(mesh, view, flows, bits_per_unit)
    )
    if not graph.tasks:
        raise RuntimeError("TECCL returned flows but no valid AllToAll tasks")

    if verbose:
        epochs = info.get("3-Epochs_Required", "?")
        print(
            f"  teccl_a2a: flows={len(flows)}, epochs={epochs}, "
            f"tasks={len(graph.tasks)}"
        )
    graph.teccl_weighted = demands is not None
    graph.teccl_demand_unit_bits = bits_per_unit
    graph.teccl_routed_bits = (
        prepared.routed_total_bits if prepared is not None else data_bits
    )
    return graph
