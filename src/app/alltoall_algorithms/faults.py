"""Single-fault utilities for AllToAll on a 2D mesh.

AllToAll runs over surviving cards only.  The aggregate collective size is
unchanged, so with ``P`` survivors every ordered source/destination pair owns
``ceil(data_bits / P**2)`` bits.

Fault routes use deterministic nested sandwich routing.  This is a structural
single-fault mesh detour: it first tries the requested dimension order and
adds bounded wild prefixes only when the direct dimension-order path crosses
the failed link or failed node.  There is no general-graph fallback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from description.routing import wfr_nested_path
from description.tasks import P2P


Pair = tuple[int, int]
Edge = tuple[int, int]


class UnsupportedTopologyError(RuntimeError):
    """Raised when an algorithm has no defined rule for the requested fault."""


FAULT_CAPABILITIES: dict[str, dict[str, bool]] = {
    "mpipairwise": {"nodes": True, "links": True},
    "pairwise4": {"nodes": True, "links": True},
    "mpiring": {"nodes": True, "links": True},
    "route_bypass": {"nodes": True, "links": True},
    "route_perhop": {"nodes": True, "links": True},
    "bald": {"nodes": True, "links": True},
    "calendar": {"nodes": True, "links": True},
    "direct": {"nodes": True, "links": True},
    "key": {"nodes": True, "links": True},
    "water": {"nodes": True, "links": True},
    # Pass supports a single link or node fault on a 4x4 mesh.
    "pass": {"nodes": True, "links": True},
    "river": {"nodes": True, "links": True},
    "teccl": {"nodes": True, "links": True},
    # The healthy Twodline algorithm aggregates complete rows/columns before
    # turning. A missing card or edge breaks that invariant.
    "twodline": {"nodes": False, "links": False},
}


def alive_nodes(mesh) -> list[int]:
    return list(mesh.alive_card_ids())


def _canonical_failed_edges(mesh) -> set[Edge]:
    edges: set[Edge] = set()
    for link_id in mesh.failed_links:
        link = mesh.get_link_info(link_id)
        if link is None:
            continue
        edges.add(tuple(sorted((link.src_card, link.dst_card))))
    return edges


def independent_failed_edges(mesh) -> set[Edge]:
    """Return failed physical edges not induced by failed nodes."""
    return {
        edge for edge in _canonical_failed_edges(mesh)
        if not any(node in mesh.failed_nodes for node in edge)
    }


def validate_single_fault(mesh) -> None:
    """Accept a healthy mesh, one failed node, or one failed physical link."""
    if not mesh.has_faults:
        return
    if len(mesh.failed_nodes) > 1:
        raise UnsupportedTopologyError(
            "AllToAll currently supports exactly one failed node"
        )
    extra_edges = independent_failed_edges(mesh)
    if mesh.failed_nodes:
        if extra_edges:
            raise UnsupportedTopologyError(
                "a failed node cannot be combined with an independent "
                f"failed link: {sorted(extra_edges)}"
            )
        return
    if len(extra_edges) != 1:
        raise UnsupportedTopologyError(
            "AllToAll currently supports exactly one failed bidirectional "
            f"physical link, got {len(extra_edges)}"
        )


def fault_tag(mesh) -> str:
    if not mesh.has_faults:
        return ""
    nodes = "_fn" + "-".join(map(str, sorted(mesh.failed_nodes))) if mesh.failed_nodes else ""
    edges = sorted(independent_failed_edges(mesh))
    links = "_fl" + "_".join(f"{u}-{v}" for u, v in edges) if edges else ""
    tag = nodes + links
    if len(tag) > 80:
        import hashlib
        return "_faults" + hashlib.sha256(tag.encode()).hexdigest()[:16]
    return tag


def ensure_method_supports(method: str, mesh) -> None:
    # water and bald construct routes on any surviving topology; mpiring, pairwise4 and
    # mpipairwise route implicitly and the nested sandwich lowering detours around any set
    # of failed links or nodes, so the single-fault rule only applies to the structural methods.
    if method not in {"water", "bald", "mpiring", "pairwise4", "mpipairwise"}:
        validate_single_fault(mesh)
    if not mesh.has_faults:
        return
    capabilities = FAULT_CAPABILITIES.get(
        method, {"nodes": False, "links": False}
    )
    missing = []
    if mesh.failed_nodes and not capabilities["nodes"]:
        missing.append("failed nodes")
    if independent_failed_edges(mesh) and not capabilities["links"]:
        missing.append("failed links")
    if missing:
        raise UnsupportedTopologyError(
            f"method {method!r} does not support {' and '.join(missing)}"
        )


def fault_aware_edges(
    mesh,
    src: int,
    dst: int,
    *,
    preferred_order: str = "XY",
) -> list[Edge]:
    """Return a deterministic live one-hop edge path for one ordered pair."""
    if src == dst:
        return []
    if not mesh.is_alive(src) or not mesh.is_alive(dst):
        raise ValueError(f"route endpoint is failed: {src}->{dst}")
    edges = wfr_nested_path(
        mesh,
        src,
        dst,
        preferred_order=preferred_order,
        max_sandwiches=3,
        avoid_used_nodes=True,
    )
    if edges is None:
        raise UnsupportedTopologyError(
            f"single-fault rules found no {preferred_order} detour "
            f"from {src} to {dst}"
        )
    for edge in edges:
        if mesh.get_link(*edge) is None:
            raise AssertionError(f"fault route uses failed edge {edge}")
    return edges


def fault_aware_link_path(
    mesh,
    src: int,
    dst: int,
    *,
    preferred_order: str = "XY",
) -> list[int]:
    link_ids = []
    for edge in fault_aware_edges(
        mesh, src, dst, preferred_order=preferred_order
    ):
        link_id = mesh.get_link(*edge)
        if link_id is None:
            raise AssertionError(f"fault route lost live edge {edge}")
        link_ids.append(link_id)
    return link_ids


def all_pair_link_paths(
    mesh,
    *,
    preferred_order: str = "XY",
) -> dict[Pair, list[int]]:
    nodes = alive_nodes(mesh)
    return {
        (src, dst): fault_aware_link_path(
            mesh, src, dst, preferred_order=preferred_order
        )
        for src in nodes
        for dst in nodes
        if src != dst
    }


def verify_pair_paths(
    mesh,
    paths: Mapping[Pair, Sequence[int]],
) -> list[str]:
    """Return completeness or dead-component violations for pair paths."""
    nodes = alive_nodes(mesh)
    expected = {
        (src, dst) for src in nodes for dst in nodes if src != dst
    }
    actual = set(paths)
    violations = []
    missing = expected - actual
    extra = actual - expected
    if missing:
        violations.append(
            f"missing {len(missing)} survivor pair(s): {sorted(missing)[:8]}"
        )
    if extra:
        violations.append(
            f"unexpected {len(extra)} pair(s): {sorted(extra)[:8]}"
        )
    for pair in sorted(expected & actual):
        if not paths[pair]:
            violations.append(f"pair {pair} has an empty physical path")
            continue
        current = pair[0]
        for link_id in paths[pair]:
            if not mesh.is_link_alive(link_id):
                violations.append(
                    f"pair {pair} uses failed/absent link {link_id}"
                )
                break
            endpoints = mesh.get_link_endpoints(link_id)
            if endpoints is None or endpoints[0] != current:
                violations.append(
                    f"pair {pair} has a discontinuous path at link {link_id}"
                )
                break
            current = endpoints[1]
        if current != pair[1]:
            violations.append(
                f"pair {pair} terminates at {current}, not {pair[1]}"
            )
    return violations


def verify_graph_no_dead_usage(graph, mesh) -> list[str]:
    """Return violations where an emitted task touches a failed component."""
    violations = []
    for task in graph.tasks:
        if not isinstance(task, P2P):
            continue
        label = f"task {task.task_id} ({task.name})"
        if not mesh.is_alive(task.src) or not mesh.is_alive(task.dst):
            violations.append(
                f"{label}: failed endpoint {task.src}->{task.dst}"
            )
        if task.path is None:
            violations.append(f"{label}: implicit path under a fault")
            continue
        for src, dst in task.path:
            if mesh.get_link(src, dst) is None:
                violations.append(
                    f"{label}: failed/absent edge {src}->{dst}"
                )
    return violations


def verify_events_no_dead_usage(events, mesh) -> list[str]:
    violations = []
    for event in events:
        if not mesh.is_link_alive(event.location):
            violations.append(
                f"event {event.event_id} uses failed link {event.location}"
            )
    return violations
