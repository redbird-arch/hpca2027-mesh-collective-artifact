"""Collective-neutral TECCL topology adapter."""

from __future__ import annotations

from teccl.input_data import TopologyParams
from teccl.topologies.topology import Topology


class MeshTopologyFromMeshSim(Topology):
    def __init__(self, view, chunk_size_gb: float, alpha_sec: float = 0.0):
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
        count = self._view.n_alive
        self.node_per_chassis = count
        bandwidth_gbytes = self._view.mesh.link_bandwidth / 8.0
        speed = bandwidth_gbytes / self._chunk_size_gb
        self.capacity = [[0.0] * count for _ in range(count)]
        self.alpha = [[-1.0] * count for _ in range(count)]
        for src, dst in self._view.edges_dense:
            self.capacity[src][dst] = speed
            self.alpha[src][dst] = self._alpha_sec

    def set_switch_indicies(self) -> None:
        super().set_switch_indicies()

