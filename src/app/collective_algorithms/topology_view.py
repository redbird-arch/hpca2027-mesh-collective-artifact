"""Dense view of the surviving nodes and links of a MeshSim topology."""

from __future__ import annotations


class DenseTopologyView:
    def __init__(self, mesh) -> None:
        alive = (
            mesh.alive_card_ids()
            if hasattr(mesh, "alive_card_ids")
            else list(mesh.card_ids)
        )
        self.mesh = mesh
        self.dense_to_real = list(alive)
        self.n_alive = len(self.dense_to_real)
        self.real_to_dense = {
            real: dense for dense, real in enumerate(self.dense_to_real)
        }

        self.edges_real: list[tuple[int, int]] = []
        links = mesh.alive_links() if hasattr(mesh, "alive_links") else mesh.links
        for link in links:
            src, dst = link.src_card, link.dst_card
            if src in self.real_to_dense and dst in self.real_to_dense:
                self.edges_real.append((src, dst))
        self.edges_dense = [
            (self.real_to_dense[src], self.real_to_dense[dst])
            for src, dst in self.edges_real
        ]

    def to_real(self, dense_idx: int) -> int:
        return self.dense_to_real[dense_idx]

    def to_dense(self, real_idx: int) -> int:
        return self.real_to_dense[real_idx]

