"""Calendar AllToAll with explicit per-hop store-and-forward slots.

Every ordered source/destination pair follows XY routing.  The calendar is
built one physical hop at a time: a packet received in slot ``t`` can use its
next link in slot ``t + 1``, and a directed link carries at most one packet in
each slot.

The generated task graph encodes both constraints explicitly.  Every hop
depends on the preceding hop of the same packet and on the preceding calendar
entry on the same directed link.  Consequently, neither MeshSim nor BookSim is
asked to choose the packet order at runtime.
"""

from __future__ import annotations

import os
import sys
import math
from collections import defaultdict
from typing import List, Tuple, Dict

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../'))
sys.path.append(os.path.join(file_path, '../../'))

# This file is named `calendar.py`. When run directly, its directory lands at
# sys.path[0] and shadows the stdlib `calendar` module that matplotlib pulls
# in transitively (via dateutil). Drop our own dir from sys.path so the
# stdlib one wins.
for _p in ('', file_path):
    while _p in sys.path:
        sys.path.remove(_p)

from topology.mesh2d import Mesh2D, Direction
from description import TaskGraph
from alltoall_algorithms.model import (
    alltoall_pair_bits,
    validate_hop_schedule,
    xy_slot_lower_bound,
)
from alltoall_algorithms.faults import (
    alive_nodes,
    fault_aware_link_path,
)

Pair = Tuple[int, int]


def _packet_rank(pair: Pair, seed: int) -> int:
    """Return a stable integer permutation key for a packet and seed."""
    mask = (1 << 64) - 1
    value = (
        (pair[0] + 1) * 0x9E3779B185EBCA87
        ^ (pair[1] + 1) * 0xC2B2AE3D27D4EB4F
        ^ (seed + 1) * 0x165667B19E3779F9
    ) & mask
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & mask
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def _greedy_hop_slots(
    paths: Dict[Pair, List[int]],
    *,
    reverse: bool,
    priority: str,
    seed: int,
) -> Dict[Pair, List[int]]:
    """Build one deterministic store-and-forward candidate.

    Scheduling from both ends and trying a small fixed set of priority orders
    avoids making the public algorithm dependent on backend arbitration.  The
    candidate search is deterministic: ``seed`` selects one stable integer
    permutation of the ordered packet pairs.
    """
    routed_paths = {
        pair: list(reversed(path)) if reverse else list(path)
        for pair, path in paths.items()
    }
    next_hop = {pair: 0 for pair in routed_paths}
    scheduled = {pair: [] for pair in routed_paths}
    unfinished = len(routed_paths)
    slot = 0

    random_rank = {
        pair: _packet_rank(pair, seed)
        for pair in sorted(routed_paths)
    }

    while unfinished:
        candidates: Dict[int, List[Pair]] = defaultdict(list)
        for pair, path in routed_paths.items():
            hop = next_hop[pair]
            if hop < len(path):
                candidates[path[hop]].append(pair)

        if not candidates:
            raise AssertionError(
                "Calendar stalled with unfinished XY packets"
            )

        chosen: List[Pair] = []
        for pairs in candidates.values():
            def key(pair: Pair):
                remaining = len(routed_paths[pair]) - next_hop[pair]
                total = len(routed_paths[pair])
                if priority == "far":
                    return (-remaining, -total, pair)
                if priority == "far_random":
                    return (-remaining, random_rank[pair], pair)
                if priority == "random_far":
                    return (random_rank[pair], -remaining, pair)
                if priority == "long":
                    return (-total, -remaining, pair)
                raise ValueError(
                    f"unknown Calendar priority {priority!r}"
                )

            chosen.append(min(pairs, key=key))

        # Updates are synchronous.  A packet selected on its current link does
        # not become a candidate for its next link until the following slot.
        for pair in sorted(chosen):
            scheduled[pair].append(slot)
            next_hop[pair] += 1
            if next_hop[pair] == len(routed_paths[pair]):
                unfinished -= 1
        slot += 1

    if not reverse:
        return scheduled

    # The reverse candidate was scheduled destination-to-source.  Reflect its
    # slots around the candidate makespan and restore the original hop order.
    return {
        pair: [slot - 1 - value for value in reversed(slots)]
        for pair, slots in scheduled.items()
    }


def _exact_nowait_hop_slots(
    mesh: Mesh2D,
    paths: Dict[Pair, List[int]],
    *,
    max_search_nodes: int = 200_000,
) -> Dict[Pair, List[int]] | None:
    """Find a congestion-bound no-wait calendar with forward checking.

    A no-wait packet occupies slot ``start + hop``.  Two packets therefore
    conflict only when one particular difference between their start slots
    places them on the same directed link at the same time.  The resulting
    finite-domain constraint problem is much smaller than assigning every hop
    independently.

    The exact search is used only for small meshes by the caller.  ``None``
    means that the bounded search did not find a no-wait schedule; it does not
    prove that a more general per-hop schedule is infeasible.
    """
    if not paths:
        return {}

    pairs = sorted(paths)
    pair_index = {pair: index for index, pair in enumerate(pairs)}
    horizon = xy_slot_lower_bound(mesh)
    by_link: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for pair, path in paths.items():
        for hop, link_id in enumerate(path):
            by_link[link_id].append((pair_index[pair], hop))

    # relations[p][q] contains every forbidden value of start_q - start_p.
    relations: List[Dict[int, set[int]]] = [
        defaultdict(set) for _ in pairs
    ]
    for operations in by_link.values():
        for left in range(len(operations)):
            packet, hop = operations[left]
            for right in range(left + 1, len(operations)):
                other, other_hop = operations[right]
                relations[packet][other].add(hop - other_hop)
                relations[other][packet].add(other_hop - hop)
    adjacency = [
        [
            (neighbor, tuple(sorted(differences)))
            for neighbor, differences in neighbors.items()
        ]
        for neighbors in relations
    ]

    domains = []
    for pair in pairs:
        domain_size = horizon - len(paths[pair]) + 1
        if domain_size <= 0:
            return None
        domains.append((1 << domain_size) - 1)

    assigned = [-1] * len(pairs)
    remaining = len(pairs)
    search_nodes = 0
    exhausted = False
    baseline = _greedy_hop_slots(
        paths,
        reverse=False,
        priority="far",
        seed=0,
    )
    preferred = [baseline[pair][0] for pair in pairs]

    def search() -> bool:
        nonlocal remaining, search_nodes, exhausted
        if exhausted:
            return False
        search_nodes += 1
        if search_nodes > max_search_nodes:
            exhausted = True
            return False
        if remaining == 0:
            return True

        selected = -1
        selected_key = None
        for variable, value in enumerate(assigned):
            if value >= 0:
                continue
            key = (
                domains[variable].bit_count(),
                -len(adjacency[variable]),
                variable,
            )
            if selected_key is None or key < selected_key:
                selected = variable
                selected_key = key
                if key[0] == 1:
                    break

        values = []
        mask = domains[selected]
        while mask:
            bit = mask & -mask
            values.append(bit.bit_length() - 1)
            mask ^= bit
        values.sort(
            key=lambda value: (
                abs(value - preferred[selected]),
                value,
            )
        )

        old_selected_domain = domains[selected]
        for value in values:
            changed = []
            valid = True
            assigned[selected] = value
            domains[selected] = 1 << value
            remaining -= 1

            for neighbor, differences in adjacency[selected]:
                if assigned[neighbor] >= 0:
                    if any(
                        assigned[neighbor] == value + difference
                        for difference in differences
                    ):
                        valid = False
                        break
                    continue

                old_domain = domains[neighbor]
                new_domain = old_domain
                for difference in differences:
                    forbidden = value + difference
                    if forbidden >= 0:
                        new_domain &= ~(1 << forbidden)
                if new_domain != old_domain:
                    changed.append((neighbor, old_domain))
                    domains[neighbor] = new_domain
                    if not new_domain:
                        valid = False
                        break

            if valid and search():
                return True

            for neighbor, old_domain in reversed(changed):
                domains[neighbor] = old_domain
            remaining += 1
            assigned[selected] = -1
            domains[selected] = old_selected_domain
        return False

    if not search():
        return None
    return {
        pair: [
            assigned[pair_index[pair]] + hop
            for hop in range(len(path))
        ]
        for pair, path in paths.items()
    }


def _select_hop_slots(
    mesh: Mesh2D,
    paths: Dict[Pair, List[int]],
) -> Dict[Pair, List[int]]:
    """Choose the shortest candidate from a bounded deterministic search."""
    if not paths:
        return {}

    if len(alive_nodes(mesh)) <= 20:
        exact = _exact_nowait_hop_slots(mesh, paths)
        if exact is not None:
            validate_hop_schedule(
                mesh,
                exact,
                paths,
                require_optimal=True,
            )
            return exact

    configurations = [
        (False, "far", 0),
        (False, "long", 0),
        (False, "random_far", 0),
        (True, "far", 0),
        (True, "long", 0),
        (True, "random_far", 0),
    ]
    forward_seed_count = 16 if len(alive_nodes(mesh)) <= 49 else 8
    configurations.extend(
        (False, "far_random", seed)
        for seed in range(forward_seed_count)
    )
    configurations.extend(
        (True, "far_random", seed) for seed in range(4)
    )

    best_slots: Dict[Pair, List[int]] | None = None
    best_key: tuple[int, int] | None = None
    lower_bound = xy_slot_lower_bound(mesh)
    for candidate_index, (reverse, priority, seed) in enumerate(
        configurations
    ):
        candidate = _greedy_hop_slots(
            paths,
            reverse=reverse,
            priority=priority,
            seed=seed,
        )
        makespan = max(
            (slot for slots in candidate.values() for slot in slots),
            default=-1,
        ) + 1
        candidate_key = (makespan, candidate_index)
        if best_key is None or candidate_key < best_key:
            best_key = candidate_key
            best_slots = candidate
        if makespan == lower_bound:
            break

    if best_slots is None:
        raise AssertionError("Calendar candidate search produced no schedule")
    return best_slots


def _compute_calendar_schedule(
    mesh: Mesh2D,
) -> Tuple[Dict[Pair, List[int]],
           Dict[Pair, List[int]],
           Dict[int, Dict[int, Pair]],
           int]:
    """
    Compute a deterministic per-hop calendar schedule on ``mesh``.

    Returns:
        pair_slots:    {(src, dst): [slot per hop]}
        src_dst_paths: {(src, dst): [link_id per hop]}
        link_slot:     {link_id: {slot: (src, dst)}}
        total_slots:   schedule makespan
    """
    nodes = alive_nodes(mesh)
    src_dst_paths: Dict[Pair, List[int]] = {}

    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            path = fault_aware_link_path(mesh, src, dst)
            src_dst_paths[(src, dst)] = path
    pair_slots = _select_hop_slots(mesh, src_dst_paths)
    link_slot: Dict[int, Dict[int, Pair]] = defaultdict(dict)
    for pair, path in src_dst_paths.items():
        for link_id, slot in zip(path, pair_slots[pair]):
            if slot in link_slot[link_id]:
                raise AssertionError(
                    f"Calendar conflict on link {link_id}, slot {slot}"
                )
            link_slot[link_id][slot] = pair

    report = validate_hop_schedule(mesh, pair_slots, src_dst_paths)
    return pair_slots, src_dst_paths, link_slot, report.makespan_slots


def alltoall_calendar(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    pair_slots, paths, _link_slot, total_slots = \
        _compute_calendar_schedule(mesh)
    pair_bits = alltoall_pair_bits(data_bits, len(alive_nodes(mesh)))
    graph = TaskGraph(mesh)
    operations = sorted(
        (
            (slot, pair, hop, link_id)
            for pair, path in paths.items()
            for hop, (link_id, slot) in enumerate(
                zip(path, pair_slots[pair])
            )
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    packet_tails: Dict[Pair, int] = {}
    link_tails: Dict[int, int] = {}
    for slot, pair, hop, link_id in operations:
        endpoints = mesh.get_link_endpoints(link_id)
        if endpoints is None:
            raise ValueError(f"Calendar path uses unknown link {link_id}")
        hop_src, hop_dst = endpoints
        deps = set()
        if pair in packet_tails:
            deps.add(packet_tails[pair])
        if link_id in link_tails:
            deps.add(link_tails[link_id])
        task_id = graph.p2p(
            hop_src,
            hop_dst,
            pair_bits,
            path=[(hop_src, hop_dst)],
            routing="xy",
            bypass=False,
            deps=deps,
            order=slot,
            start_cycle=0,
            name=(
                f"calendar_{pair[0]}_{pair[1]}_slot{slot}_"
                f"hop{hop}_{hop_src}to{hop_dst}"
            ),
        )
        packet_tails[pair] = task_id
        link_tails[link_id] = task_id

    if verbose:
        lower_bound = xy_slot_lower_bound(mesh)
        print(
            f"  calendar: pairs={len(pair_slots)}, "
            f"per_hop_tasks={len(graph.tasks)}, slots={total_slots}, "
            f"directed_link_bound={lower_bound}, "
            f"gap={total_slots - lower_bound}"
        )
    return graph


def draw_calendar_schedule(
    mesh: Mesh2D,
    out_dir: str,
    file_prefix: str = "calendar",
) -> List[str]:
    """
    Draw one PDF per scheduling slot of the calendar AllToAll on `mesh`.

    For each slot t, the figure shows the full mesh with all links in gray
    and the links active in slot t highlighted and labeled "src->dst".

    Args:
        mesh:        Mesh2D to schedule on
        out_dir:     Directory for the PDFs (created if missing)
        file_prefix: PDF filename prefix; files become
                     "{prefix}_{rows}x{cols}_T{t}.pdf"

    Returns:
        List of written file paths in slot order.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    pair_slots, src_dst_paths, link_slot, total_slots = \
        _compute_calendar_schedule(mesh)

    os.makedirs(out_dir, exist_ok=True)

    # Card layout: row r -> y (top down), col c -> x.
    def card_xy(idx: int) -> Tuple[float, float]:
        r, c = mesh.idx_to_coord(idx)
        return float(c), float(mesh.rows - 1 - r)

    # For each link, the parallel offset (perp to its direction) so that
    # the two opposite-direction links between a pair of cards do not
    # overlap.
    OFFSET = 0.07

    def link_arrow_xy(lid: int) -> Tuple[float, float, float, float]:
        link = mesh._links[lid]
        sx, sy = card_xy(link.src_card)
        tx, ty = card_xy(link.dst_card)
        if link.direction == Direction.EAST:
            sy += OFFSET; ty += OFFSET
        elif link.direction == Direction.WEST:
            sy -= OFFSET; ty -= OFFSET
        elif link.direction == Direction.NORTH:
            sx += OFFSET; tx += OFFSET
        elif link.direction == Direction.SOUTH:
            sx -= OFFSET; tx -= OFFSET
        # Shrink endpoints so arrows don't overlap card boxes.
        SHRINK = 0.22
        dx, dy = tx - sx, ty - sy
        norm = math.hypot(dx, dy) or 1.0
        ux, uy = dx / norm, dy / norm
        return (sx + ux * SHRINK, sy + uy * SHRINK,
                tx - ux * SHRINK, ty - uy * SHRINK)

    written: List[str] = []
    for t in range(total_slots):
        active = {lid: slots[t] for lid, slots in link_slot.items()
                  if t in slots}

        fig_w = max(4.0, mesh.cols * 1.6 + 1.0)
        fig_h = max(3.0, mesh.rows * 1.6 + 1.0)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        # Cards
        for idx in mesh.card_ids:
            x, y = card_xy(idx)
            ax.add_patch(Rectangle(
                (x - 0.18, y - 0.18), 0.36, 0.36,
                facecolor="#f0f0f0", edgecolor="black", linewidth=1.2,
                zorder=2))
            ax.text(x, y, str(idx), ha="center", va="center",
                    fontsize=10, fontweight="bold", zorder=3)

        # All links (gray background)
        for lid, link in mesh._links.items():
            sx, sy, tx, ty = link_arrow_xy(lid)
            ax.add_patch(FancyArrowPatch(
                (sx, sy), (tx, ty),
                arrowstyle="-|>", mutation_scale=8,
                color="#cccccc", linewidth=0.8, zorder=1))

        # Active links (highlighted + labeled)
        for lid, (src, dst) in active.items():
            sx, sy, tx, ty = link_arrow_xy(lid)
            ax.add_patch(FancyArrowPatch(
                (sx, sy), (tx, ty),
                arrowstyle="-|>", mutation_scale=14,
                color="#d62728", linewidth=2.2, zorder=4))
            mx, my = (sx + tx) / 2.0, (sy + ty) / 2.0
            ax.text(mx, my, f"{src}->{dst}",
                    ha="center", va="center", fontsize=7,
                    color="#222222",
                    bbox=dict(facecolor="white", edgecolor="none",
                              pad=0.8, alpha=0.85),
                    zorder=5)

        ax.set_xlim(-0.7, mesh.cols - 0.3)
        ax.set_ylim(-0.7, mesh.rows - 0.3)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(
            f"Calendar AllToAll  {mesh.rows}x{mesh.cols}  "
            f"slot {t}/{total_slots-1}",
            fontsize=11)

        out_path = os.path.join(
            out_dir, f"{file_prefix}_{mesh.rows}x{mesh.cols}_T{t}.pdf")
        fig.tight_layout()
        fig.savefig(out_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        written.append(out_path)

    return written


if __name__ == "__main__":
    here = os.path.dirname(os.path.realpath(__file__))

    for rows, cols in [(1, 5), (3, 3)]:
        mesh = Mesh2D(rows, cols)
        print(f"=== Mesh {rows}x{cols} ===")
        print(mesh)

        graph = alltoall_calendar(mesh, data_bits=1024 * 512, verbose=True)
        print(f"tasks: {len(graph.tasks)}")

        out_dir = os.path.join(here, "pic", f"calendar_{rows}x{cols}")
        files = draw_calendar_schedule(mesh, out_dir=out_dir)
        print(f"wrote {len(files)} PDFs to {out_dir}")
        for p in files:
            print("  " + os.path.relpath(p, here))
