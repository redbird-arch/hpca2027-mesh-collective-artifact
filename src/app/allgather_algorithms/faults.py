"""
Fault-tolerance utilities for AllGather on irregular meshes
===========================================================

When a mesh has failed nodes and/or failed links (see ``Mesh2D`` fault
model), the AllGather collective runs over the *surviving* cards only:

    N_alive  = number of alive cards
    per_node = ceil(data_bits / N_alive)

and the generated schedule must never place an event on a failed node or a
failed link (faults are realised entirely algorithm-side; the simulator
backends are untouched and simply carry zero traffic on dead components).

This module provides:

  * ``SurvivorView``  — a compact relabeling of the alive cards to a dense
    ``0..N_alive-1`` index space plus the surviving adjacency. Solver-backed
    methods work in this dense space and translate node
    indices back to real card IDs when emitting tasks.
  * ``FAULT_CAPABILITIES`` / ``ensure_method_supports`` — which methods can
    run on an irregular topology, with a clear error otherwise.
  * ``verify_no_dead_usage`` / ``verify_allgather_reachable`` — static
    checks over an emitted ``TaskGraph``.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from typing import Dict, List, Tuple

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

from description.tasks import Compute, Multicast, P2P, Wait  # noqa: E402
from description.routing import wfr_nested_path, wfr_tree  # noqa: E402


class UnsupportedTopologyError(Exception):
    """Raised when a method cannot run on the requested (irregular) topology."""


# Which methods support faults, and which kinds. A method absent from this
# table supports neither (it is rejected as soon as any fault is present).
FAULT_CAPABILITIES: Dict[str, Dict[str, bool]] = {
    # General-graph solvers: build their topology from the surviving
    # adjacency, so they handle both node and link faults natively.
    'teccl': {'nodes': True, 'links': True},
    # tacos: tacos_cli builds the surviving subgraph from a dense edge list.
    'tacos': {'nodes': True, 'links': True},
    # bald: its Dijkstra and load calculations run over the surviving subgraph.
    'bald': {'nodes': True, 'links': True},
    # mpiring: rings over the SURVIVING cards (ring-over-survivors) and routes
    # each logical hop implicitly; the nested WFR lowering routes around failed
    # nodes (a dead node's incident links are all failed) and links.
    'mpiring': {'nodes': True, 'links': True},
    # multitree: builds one spanning tree per surviving card over the survivor
    # subgraph (alive cards + alive links). Every tree edge is a live one-hop
    # link by construction, so it never needs WFR routing.
    'multitree': {'nodes': True, 'links': True},
    # twodring: routes implicitly so the lowering dodges link cuts, but its
    # row and column rings require every card to participate.
    'twodring': {'nodes': False, 'links': True},
    # wheel: specialized healthy/single-fault rules plus deterministic
    # block/cycle/ear composition for arbitrary connected faulted meshes.
    'wheel': {'nodes': True, 'links': True},
    'wheel_natural': {'nodes': True, 'links': True},
}


def ensure_method_supports(method: str, mesh) -> None:
    """Raise ``UnsupportedTopologyError`` if ``method`` cannot run on ``mesh``.

    A no-op when the mesh has no faults (every method runs on a full mesh).
    """
    if not getattr(mesh, 'has_faults', False):
        return
    caps = FAULT_CAPABILITIES.get(method, {'nodes': False, 'links': False})
    needs_nodes = bool(getattr(mesh, 'failed_nodes', None))
    needs_links = bool(getattr(mesh, 'failed_links', None))
    missing = []
    if needs_nodes and not caps.get('nodes', False):
        missing.append('failed nodes')
    if needs_links and not caps.get('links', False):
        missing.append('failed links')
    if missing:
        supported = ', '.join(sorted(FAULT_CAPABILITIES)) or '(none)'
        raise UnsupportedTopologyError(
            f"method {method!r} does not support {' and '.join(missing)}; "
            f"methods with fault support: {supported}"
        )


class SurvivorView:
    """Dense relabeling of a faulted mesh's surviving cards and links.

    ``dense_to_real[i]`` is the real card ID of dense index ``i``;
    ``real_to_dense[r]`` is the inverse. ``edges_dense`` / ``edges_real`` are
    the surviving directed adjacency in each space.
    """

    def __init__(self, mesh) -> None:
        self.mesh = mesh
        self.dense_to_real: List[int] = mesh.alive_card_ids()
        self.n_alive: int = len(self.dense_to_real)
        self.real_to_dense: Dict[int, int] = {
            real: i for i, real in enumerate(self.dense_to_real)
        }

        self.edges_real: List[Tuple[int, int]] = []
        for link in mesh.alive_links():
            s, d = link.src_card, link.dst_card
            if s in self.real_to_dense and d in self.real_to_dense:
                self.edges_real.append((s, d))
        self.edges_dense: List[Tuple[int, int]] = [
            (self.real_to_dense[s], self.real_to_dense[d])
            for s, d in self.edges_real
        ]

    def to_real(self, dense_idx: int) -> int:
        return self.dense_to_real[dense_idx]

    def to_dense(self, real_idx: int) -> int:
        return self.real_to_dense[real_idx]


# ----------------------------------------------------------------
# Static validators over an emitted TaskGraph
# ----------------------------------------------------------------

def _task_card_hops(task, mesh) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Return (cards_touched, directed_edges) for a task.

    Resolves an implicit (``path``/``tree`` = None) route exactly as the
    lowering layer does — fault-tolerant WFR when the mesh has faults — so the
    dead-usage check sees the links that will actually be emitted.
    """
    cards: List[int] = []
    edges: List[Tuple[int, int]] = []
    if isinstance(task, P2P):
        cards += [task.src, task.dst]
        if task.path is not None:
            edges += list(task.path)
        else:
            routed = wfr_nested_path(mesh, task.src, task.dst, max_sandwiches=3)
            edges += routed if routed is not None else []
    elif isinstance(task, Multicast):
        cards.append(task.src)
        cards += list(task.dsts)
        if task.tree is not None:
            edges += list(task.tree)
        else:
            edges += wfr_tree(mesh, task.src, task.dsts)
    elif isinstance(task, (Compute, Wait)):
        if getattr(task, 'card', None) is not None:
            cards.append(task.card)
    return cards, edges


def verify_no_dead_usage(graph, mesh) -> List[str]:
    """Return a list of violations where a task touches a failed node/link.

    Empty list == the schedule respects the fault model. This is the core
    requirement: the algorithm must not emit any event on a dead component.
    """
    violations: List[str] = []
    for task in graph.tasks:
        cards, edges = _task_card_hops(task, mesh)
        label = f"task {task.task_id} ({getattr(task, 'name', '') or type(task).__name__})"
        for card in cards:
            if not mesh.is_alive(card):
                violations.append(f"{label}: uses failed node {card}")
        for u, v in edges:
            if not mesh.is_alive(u) or not mesh.is_alive(v):
                violations.append(f"{label}: hop {u}->{v} touches a failed node")
            elif mesh.get_link(u, v) is None:
                violations.append(f"{label}: hop {u}->{v} uses a failed/absent link")
    return violations


def verify_allgather_reachable(graph, mesh) -> List[str]:
    """Necessary completeness check: in the union of all task edges, every
    alive card must reach every other alive card (each shard's origin must be
    able to reach all survivors). Returns a list of violations; empty == ok.

    This is necessary but not by itself sufficient (it does not track which
    specific shard each task carries); pair it with ``verify_no_dead_usage``.
    """
    alive = set(mesh.alive_card_ids())
    adj: Dict[int, List[int]] = {c: [] for c in alive}
    for task in graph.tasks:
        if isinstance(task, P2P):
            if task.src in adj and task.dst in alive:
                adj[task.src].append(task.dst)
        elif isinstance(task, Multicast):
            for dst in task.dsts:
                if task.src in adj and dst in alive:
                    adj[task.src].append(dst)

    violations: List[str] = []
    for origin in sorted(alive):
        seen = {origin}
        queue = deque([origin])
        while queue:
            node = queue.popleft()
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        missing = alive - seen
        if missing:
            violations.append(
                f"shard from card {origin} cannot reach {len(missing)} "
                f"survivor(s): {sorted(missing)[:8]}"
            )
    return violations
