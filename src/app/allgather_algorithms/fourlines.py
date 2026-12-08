"""Four-Lines AllGather.

The scheduler in ``fourzigzags.py`` constructs the task graph as follows.

  - standalone AllGather chunks use the Four-Lines split
    row-family : col-family = (R - 1) : (C - 1)
  - AllGather is scheduled with the backward-view greedy rule, so corner
    input bottleneck links have no bubbles
  - scheduled hops are converted into explicit one-hop IR P2P tasks

The event dependencies enforce both propagation-chain order and same-link
serialization in the scheduled slot order.
"""

import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

from mesh2d import Mesh2D
from description import TaskGraph
from allgather_algorithms.fourzigzags import (
    build_fourzigzags_events,
    build_standalone_chunks,
    build_2dmesh_links,
    schedule_standalone_collective_events,
    schedule_total_timeslots,
    validate_standalone_bottlenecks,
)


Owner = Tuple[str, str, int, int, int]
Schedule = Dict[Tuple[int, int], Dict[int, Owner]]


@dataclass
class _ScheduledHop:
    """A scheduled logical hop before conversion to an IR P2P task."""
    owner: Owner
    link: Tuple[int, int]
    link_id: int
    slot: int
    task_id: int = -1


def _bits_per_fourlines_chunk(rows: int, cols: int, data_bits: int) -> int:
    """Return the per-hop workload for one Four-Lines logical chunk."""
    chunks = build_standalone_chunks(rows, cols)
    total_chunks_per_node = sum(chunks.values())
    num_nodes = rows * cols
    return max(1, math.ceil(data_bits / (num_nodes * total_chunks_per_node)))


def _scheduled_hops_from_schedule(
    mesh: Mesh2D,
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    schedule: Schedule,
) -> List[_ScheduledHop]:
    """Flatten a fourzigzags schedule and verify chain/link consistency."""
    expected_chains: Dict[Tuple[str, str, int, int], List[Tuple[int, int]]] = {}
    for (op_tag, name, chunk_idx), sublists in events_dict.items():
        for chain_idx, chain in enumerate(sublists):
            expected_chains[(op_tag, name, chunk_idx, chain_idx)] = chain

    by_chain: Dict[Tuple[str, str, int, int], List[Tuple[int, Tuple[int, int], Owner]]] = {}
    hops: List[_ScheduledHop] = []

    for link, slots in schedule.items():
        link_id = mesh.get_link(link[0], link[1])
        if link_id is None:
            raise ValueError(f"schedule contains non-mesh link {link}")

        for slot, owner in slots.items():
            op_tag, name, chunk_idx, chain_idx, _src_node = owner
            chain_key = (op_tag, name, chunk_idx, chain_idx)
            by_chain.setdefault(chain_key, []).append((slot, link, owner))
            hops.append(_ScheduledHop(owner=owner, link=link, link_id=link_id, slot=slot))

    for chain_key, expected in expected_chains.items():
        actual = [
            link
            for _slot, link, _owner in sorted(by_chain.get(chain_key, []))
        ]
        if actual != expected:
            raise ValueError(
                f"scheduled chain {chain_key} does not match expected path: "
                f"expected {expected}, got {actual}"
            )

    return sorted(hops, key=lambda h: (h.slot, h.link_id, h.owner))


def _build_task_graph(
    mesh: Mesh2D,
    scheduled_hops: List[_ScheduledHop],
    workload_bits: int,
    *,
    order_base: int = 0,
) -> TaskGraph:
    """Convert scheduled logical hops into explicit one-hop IR P2P tasks."""
    graph = TaskGraph(mesh)

    for hop in scheduled_hops:
        src, dst = hop.link
        op_tag, name, chunk_idx, chain_idx, _src_node = hop.owner
        hop.task_id = graph.p2p(
            src,
            dst,
            workload_bits,
            path=[(src, dst)],
            order=order_base + hop.slot,
            name=(
                f"fourlines_{op_tag}_{name}_chunk{chunk_idx}_"
                f"chain{chain_idx}_slot{hop.slot}_{src}to{dst}"
            ),
        )

    # Propagation dependencies: each chain hop waits for its previous hop.
    chain_hops: Dict[Tuple[str, str, int, int], List[_ScheduledHop]] = {}
    for hop in scheduled_hops:
        op_tag, name, chunk_idx, chain_idx, _src_node = hop.owner
        chain_hops.setdefault((op_tag, name, chunk_idx, chain_idx), []).append(hop)

    for hops in chain_hops.values():
        ordered = sorted(hops, key=lambda h: h.slot)
        for prev, curr in zip(ordered, ordered[1:]):
            graph.add_dep(curr.task_id, prev.task_id)

    # Link dependencies: each directed link follows the scheduled slot order.
    link_hops: Dict[int, List[_ScheduledHop]] = {}
    for hop in scheduled_hops:
        link_hops.setdefault(hop.link_id, []).append(hop)

    for hops in link_hops.values():
        ordered = sorted(hops, key=lambda h: (h.slot, h.task_id))
        for prev, curr in zip(ordered, ordered[1:]):
            graph.add_dep(curr.task_id, prev.task_id)

    return graph


def allgather_fourlines(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """Build a Four-Lines AllGather task graph."""
    rows, cols = mesh.rows, mesh.cols
    if rows < 2 or cols < 2:
        raise ValueError(
            f"Four-Lines AllGather requires rows>=2 and cols>=2, got {rows}x{cols}"
        )

    events_dict = build_fourzigzags_events(
        rows,
        cols,
        op="allgather",
        chunk_strategy="standalone",
    )
    links = build_2dmesh_links(rows, cols)
    schedule = schedule_standalone_collective_events(events_dict, links)

    report = validate_standalone_bottlenecks(
        rows,
        cols,
        "allgather",
        events_dict,
        schedule,
    )
    if not report["ok"]:
        raise ValueError(
            "fourzigzags AG schedule failed validation: "
            f"total_ts={report['total_ts']}, expected_ts={report['expected_ts']}, "
            f"bubbled_links={len(report['bubbled_links'])}, "
            f"chain_errors={len(report['chain_errors'])}"
        )

    scheduled_hops = _scheduled_hops_from_schedule(mesh, events_dict, schedule)
    workload_bits = _bits_per_fourlines_chunk(rows, cols, data_bits)
    graph = _build_task_graph(mesh, scheduled_hops, workload_bits)

    if verbose:
        chunks = build_standalone_chunks(rows, cols)
        makespan = schedule_total_timeslots(schedule)
        print(
            f"  fourlines: {rows}x{cols}, chunks={chunks}, "
            f"chunk={workload_bits} bits, makespan={makespan} slots, "
            f"tasks={len(graph.tasks)}"
        )

    return graph


if __name__ == "__main__":
    mesh = Mesh2D(4, 4, 1.0, 1024.0)
    graph = allgather_fourlines(
        mesh,
        data_bits=1024 * 8,
        verbose=True,
    )
    print(f"generated={len(graph.tasks)}")
