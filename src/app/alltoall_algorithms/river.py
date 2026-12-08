"""
River AllToAll schedule allocator.

This module is intentionally backend-free. It schedules whole P2P transfers
for an AllToAll collective and visualizes the resulting link occupancy.

Scheduling unit:
  - one src->dst P2P transfer
  - the transfer uses its full XY path in one timestep

Hard constraint:
  - a directed link can be occupied by at most one P2P in a timestep

The allocator is bottleneck-link first, similar in spirit to calendar.py, but
it does not split a P2P into per-hop events. It picks the most demanded
remaining link, places full P2Ps that use it into available timesteps, then
fills each timestep with other full P2Ps whose full paths fit.
"""

from __future__ import annotations

import argparse
import colorsys
import html
import os
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


_FILE_DIR = os.path.dirname(os.path.realpath(__file__))
_APP_DIR = os.path.normpath(os.path.join(_FILE_DIR, "../"))
if _APP_DIR not in sys.path:
    sys.path.append(_APP_DIR)

from topology.mesh2d import Mesh2D
from description import TaskGraph
from alltoall_algorithms.model import (
    alltoall_pair_bits,
    color_paths_at_congestion_bound,
    validate_path_slot_schedule,
)
from alltoall_algorithms.faults import (
    alive_nodes,
    fault_aware_link_path,
)


Pair = Tuple[int, int]
Link = Tuple[int, int]


@dataclass(frozen=True)
class RiverTransfer:
    """One whole-P2P AllToAll transfer assigned to a timestep."""

    src: int
    dst: int
    path: Tuple[int, ...]


@dataclass
class RiverSchedule:
    """Allocated whole-transfer schedule plus derived link-occupancy data."""

    mesh: Mesh2D
    slots: List[List[RiverTransfer]]
    link_id_to_edge: Dict[int, Link]
    slot_link_usage: List[Counter]
    slot_link_transfers: List[Dict[int, List[RiverTransfer]]]
    lower_bound: int
    initial_link_demand: Counter

    @property
    def num_cards(self) -> int:
        return len(alive_nodes(self.mesh))

    @property
    def total_transfers(self) -> int:
        return sum(len(slot) for slot in self.slots)

    @property
    def total_timesteps(self) -> int:
        return len(self.slots)

    @property
    def alltoall_transfer_count(self) -> int:
        return self.num_cards * (self.num_cards - 1)

    def links(self) -> List[Link]:
        return [self.link_id_to_edge[lid] for lid in sorted(self.link_id_to_edge)]

    def max_link_pressure(self) -> int:
        """Maximum number of P2Ps occupying a link cell.

        For the bottleneck-link allocator this should be 1 when the schedule is
        valid, because link occupancy is a hard constraint.
        """
        return max(
            (max(usage.values(), default=0) for usage in self.slot_link_usage),
            default=0,
        )

    def bottleneck_links(self) -> List[int]:
        if self.lower_bound <= 0:
            return []
        return sorted(
            lid for lid, demand in self.initial_link_demand.items()
            if demand == self.lower_bound
        )

    def link_bubbles(self, link_id: int) -> int:
        used = sum(1 for usage in self.slot_link_usage if usage.get(link_id, 0))
        return self.total_timesteps - used

    def link_internal_gaps(self, link_id: int) -> int:
        used_slots = [
            t for t, usage in enumerate(self.slot_link_usage)
            if usage.get(link_id, 0)
        ]
        if len(used_slots) <= 1:
            return 0
        first, last = used_slots[0], used_slots[-1]
        return sum(
            1 for t in range(first, last + 1)
            if not self.slot_link_usage[t].get(link_id, 0)
        )

    def summary_lines(self, *, busiest: int = 10) -> List[str]:
        slot_sizes = [len(slot) for slot in self.slots]
        lines = [
            f"River AllToAll schedule: {self.mesh.rows}x{self.mesh.cols}",
            f"cards: {self.num_cards}",
            f"transfers: {self.total_transfers}/{self.alltoall_transfer_count}",
            f"timesteps: {self.total_timesteps}",
            f"link lower bound: {self.lower_bound}",
            (
                "slot fill: "
                f"min={min(slot_sizes, default=0)} "
                f"max={max(slot_sizes, default=0)} "
                f"avg={_avg(slot_sizes):.2f}"
            ),
            f"max same-timestep link occupancy: {self.max_link_pressure()}",
        ]

        bottlenecks = self.bottleneck_links()
        if bottlenecks:
            lines.append("bottleneck links:")
            for lid in bottlenecks[:busiest]:
                edge = self.link_id_to_edge[lid]
                lines.append(
                    f"  {edge[0]}->{edge[1]} demand={self.initial_link_demand[lid]} "
                    f"bubbles={self.link_bubbles(lid)} "
                    f"internal_gaps={self.link_internal_gaps(lid)}"
                )
            if len(bottlenecks) > busiest:
                lines.append(f"  ... {len(bottlenecks) - busiest} more")

        link_fill = []
        for lid, demand in self.initial_link_demand.items():
            link_fill.append((self.link_bubbles(lid), -demand, lid))
        link_fill.sort()
        if link_fill:
            lines.append("best-filled demanded links:")
            for bubbles, neg_demand, lid in link_fill[:busiest]:
                edge = self.link_id_to_edge[lid]
                lines.append(
                    f"  {edge[0]}->{edge[1]} demand={-neg_demand} "
                    f"bubbles={bubbles} internal_gaps={self.link_internal_gaps(lid)}"
                )
        return lines


def compute_river_schedule(
    mesh: Mesh2D,
    *,
    fill_slots: bool = True,
) -> RiverSchedule:
    """Compute a bottleneck-link-first whole-P2P AllToAll schedule."""
    nodes = alive_nodes(mesh)
    if len(nodes) <= 1:
        return _build_schedule(mesh, [])

    paths, link_id_to_edge = _build_transfer_paths(mesh, nodes)
    initial_link_demand = _remaining_link_usage(paths.keys(), paths)
    lower_bound = max(initial_link_demand.values(), default=0)

    candidates = [
        _build_schedule(
            mesh,
            _allocate_pair_slots(
                paths,
                fill_slots=False,
            ),
            paths=paths,
            link_id_to_edge=link_id_to_edge,
            lower_bound=lower_bound,
            initial_link_demand=initial_link_demand,
        )
    ]
    if fill_slots:
        candidates.append(
            _build_schedule(
                mesh,
                _allocate_pair_slots(
                    paths,
                    fill_slots=True,
                ),
                paths=paths,
                link_id_to_edge=link_id_to_edge,
                lower_bound=lower_bound,
                initial_link_demand=initial_link_demand,
            )
        )
        dsatur_slots = _allocate_dsat_slots(paths, lower_bound)
        if dsatur_slots is not None:
            candidates.append(
                _build_schedule(
                    mesh,
                    dsatur_slots,
                    paths=paths,
                    link_id_to_edge=link_id_to_edge,
                    lower_bound=lower_bound,
                    initial_link_demand=initial_link_demand,
                )
            )
    return min(candidates, key=_schedule_score)


def alltoall_river(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
    *,
    require_optimal: bool = True,
) -> TaskGraph:
    """Build River as a backend-independent AllToAll ``TaskGraph``.

    River assigns one slot to an entire fixed-XY path.  The explicit path is
    emitted with MeshSim bypass enabled so its cut-through semantics match the
    allocator; BookSim receives one routed packet per task.
    """
    schedule = compute_river_schedule(mesh)
    pair_slots: Dict[Pair, int] = {}
    paths: Dict[Pair, Tuple[int, ...]] = {}
    for slot, transfers in enumerate(schedule.slots):
        for transfer in transfers:
            pair = (transfer.src, transfer.dst)
            pair_slots[pair] = slot
            paths[pair] = transfer.path

    report = validate_path_slot_schedule(
        mesh,
        pair_slots,
        paths,
        require_optimal=require_optimal,
    )
    pair_bits = alltoall_pair_bits(data_bits, len(alive_nodes(mesh)))
    graph = TaskGraph(mesh)

    for slot, transfers in enumerate(schedule.slots):
        for transfer in transfers:
            edge_path = []
            for lid in transfer.path:
                endpoints = mesh.get_link_endpoints(lid)
                if endpoints is None:
                    raise ValueError(f"River path references unknown link {lid}")
                edge_path.append(endpoints)
            graph.p2p(
                transfer.src,
                transfer.dst,
                pair_bits,
                path=edge_path,
                bypass=True,
                order=slot,
                start_cycle=slot,
                name=f"river_{transfer.src}_{transfer.dst}",
            )

    if verbose:
        print(
            f"  river: pairs={report.scheduled_pairs}/{report.expected_pairs}, "
            f"slots={report.makespan_slots}, "
            f"directed_link_bound={report.lower_bound_slots}, "
            f"gap={report.optimality_gap}"
        )
    return graph


def _allocate_pair_slots(
    paths: Dict[Pair, Tuple[int, ...]],
    *,
    fill_slots: bool,
) -> List[List[Pair]]:
    """Allocate pairs into timesteps using bottleneck-link-first passes."""

    remaining: Set[Pair] = set(paths)
    slots: List[List[Pair]] = []
    occupied_links: List[Set[int]] = []

    while remaining:
        before = len(remaining)
        remaining_link_usage = _remaining_link_usage(remaining, paths)
        bottleneck_links = sorted(
            remaining_link_usage,
            key=lambda lid: (-remaining_link_usage[lid], lid),
        )

        for link_id in bottleneck_links:
            candidates = [
                pair for pair in remaining
                if link_id in paths[pair]
            ]
            candidates.sort(
                key=lambda pair: _pair_priority(pair, paths, remaining_link_usage)
            )

            for pair in candidates:
                if pair not in remaining:
                    continue
                timestep = _best_timestep_for_pair(
                    pair,
                    paths,
                    occupied_links,
                    preferred_link=link_id,
                )
                if timestep is None:
                    timestep = _new_timestep(slots, occupied_links)
                _place_pair(pair, timestep, paths, remaining, slots, occupied_links)
                if fill_slots:
                    _fill_timestep(
                        timestep,
                        remaining,
                        paths,
                        slots,
                        occupied_links,
                    )

            # Recompute bottlenecks after fully draining one current
            # bottleneck view. This keeps the next pass aligned with the
            # current remaining traffic instead of stale priorities.
            break

        if len(remaining) == before:
            pair = min(
                remaining,
                key=lambda p: _pair_priority(p, paths, remaining_link_usage),
            )
            timestep = _best_timestep_for_pair(
                pair,
                paths,
                occupied_links,
                preferred_link=None,
            )
            if timestep is None:
                timestep = _new_timestep(slots, occupied_links)
            _place_pair(pair, timestep, paths, remaining, slots, occupied_links)

    return slots


def _allocate_dsat_slots(
    paths: Dict[Pair, Tuple[int, ...]],
    lower_bound: int,
    *,
    attempts: int = 64,
) -> Optional[List[List[Pair]]]:
    """Color whole XY paths with the directed-link congestion bound.

    Whole-path River scheduling is a path-conflict graph coloring problem.
    Deterministic multi-start DSATUR with a least-constraining color choice
    removes the avoidable one-slot gaps left by the original allocator (for
    example 5x5) while preserving River's atomic path-slot rule.
    """
    pair_colors = color_paths_at_congestion_bound(
        paths,
        lower_bound,
        attempts=attempts,
        time_limit_seconds=30.0,
    )
    if pair_colors is None:
        return None
    slots: List[List[Pair]] = [[] for _ in range(lower_bound)]
    for pair, color in pair_colors.items():
        slots[color].append(pair)
    return slots


def visualize_schedule(
    schedule: RiverSchedule,
    output_path: str,
    *,
    cell_w: int = 34,
    cell_h: int = 24,
) -> None:
    """Render an SVG grid: x = timestep, y = directed link.

    Occupied cells are colored by P2P source card. Empty cells remain pale, so
    bottleneck bubbles/gaps are easy to see.
    """
    links = sorted(schedule.link_id_to_edge.items())
    total_ts = schedule.total_timesteps

    show_legend = schedule.num_cards <= 32
    legend_rows = (schedule.num_cards + 7) // 8 if show_legend else 1
    margin_l = 92
    margin_t = 34
    margin_b = 72 + legend_rows * 20
    grid_w = total_ts * cell_w
    grid_h = len(links) * cell_h
    svg_w = margin_l + grid_w + 24
    svg_h = margin_t + grid_h + margin_b

    text_color = "#263238"
    grid_color = "#d9dee3"
    empty_color = "#f8fafc"

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" '
        f'height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" '
        'font-family="sans-serif" font-size="11">'
    )
    parts.append(f'<rect width="{svg_w}" height="{svg_h}" fill="white"/>')

    for t in range(total_ts):
        cx = margin_l + t * cell_w + cell_w / 2
        parts.append(
            f'<text x="{cx}" y="{margin_t - 10}" text-anchor="middle" '
            f'fill="{text_color}">{t}</text>'
        )

    for r, (_lid, (src, dst)) in enumerate(links):
        cy = margin_t + r * cell_h + cell_h / 2 + 4
        parts.append(
            f'<text x="{margin_l - 8}" y="{cy}" text-anchor="end" '
            f'fill="{text_color}">{src}-&gt;{dst}</text>'
        )

    for r in range(len(links) + 1):
        y = margin_t + r * cell_h
        parts.append(
            f'<line x1="{margin_l}" y1="{y}" x2="{margin_l + grid_w}" y2="{y}" '
            f'stroke="{grid_color}" stroke-width="1"/>'
        )
    for t in range(total_ts + 1):
        x = margin_l + t * cell_w
        parts.append(
            f'<line x1="{x}" y1="{margin_t}" x2="{x}" y2="{margin_t + grid_h}" '
            f'stroke="{grid_color}" stroke-width="1"/>'
        )

    for r, (lid, _edge) in enumerate(links):
        y = margin_t + r * cell_h
        for t in range(total_ts):
            x = margin_l + t * cell_w
            transfers = schedule.slot_link_transfers[t].get(lid, [])
            if not transfers:
                parts.append(
                    f'<rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" '
                    f'height="{cell_h - 2}" fill="{empty_color}" rx="3" ry="3"/>'
                )
                continue

            transfer = transfers[0]
            color = _source_color(transfer.src, schedule.num_cards)
            title = f"{transfer.src}->{transfer.dst}"
            parts.append(
                f'<rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" '
                f'height="{cell_h - 2}" fill="{color}" rx="3" ry="3">'
                f'<title>{html.escape(title)}</title></rect>'
            )
            label = f"{transfer.src}>{transfer.dst}"
            parts.append(
                f'<text x="{x + cell_w / 2}" y="{y + cell_h / 2 + 4}" '
                f'text-anchor="middle" fill="{text_color}" font-weight="700" '
                f'font-size="8">{html.escape(label)}</text>'
            )

    legend_y = margin_t + grid_h + 22
    parts.append(
        f'<text x="{margin_l}" y="{legend_y}" fill="{text_color}" '
        f'font-weight="700">River whole-P2P schedule</text>'
    )
    parts.append(
        f'<text x="{margin_l}" y="{legend_y + 17}" fill="{text_color}" '
        f'fill-opacity="0.75">color = P2P source card; cell = one whole '
        f'P2P occupying this directed link in this timestep</text>'
    )

    if show_legend:
        legend_x = margin_l
        y = legend_y + 38
        for src in range(schedule.num_cards):
            x = legend_x + (src % 8) * 64
            if src and src % 8 == 0:
                y += 20
            parts.append(
                f'<rect x="{x}" y="{y - 11}" width="14" height="14" '
                f'fill="{_source_color(src, schedule.num_cards)}" rx="2" ry="2"/>'
            )
            parts.append(
                f'<text x="{x + 20}" y="{y}" fill="{text_color}">src {src}</text>'
            )

    parts.append("</svg>")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(parts))


def save_schedule_svg(
    rows: int,
    cols: int,
    *,
    output_dir: Optional[str] = None,
    fill_slots: bool = True,
) -> str:
    mesh = Mesh2D(rows, cols)
    schedule = compute_river_schedule(mesh, fill_slots=fill_slots)
    if output_dir is None:
        output_dir = os.path.join(_FILE_DIR, "pic")
    output_path = os.path.join(output_dir, f"river_{rows}x{cols}.svg")
    visualize_schedule(schedule, output_path)
    return output_path


def _build_transfer_paths(
    mesh: Mesh2D,
    nodes: Sequence[int],
) -> Tuple[Dict[Pair, Tuple[int, ...]], Dict[int, Link]]:
    paths: Dict[Pair, Tuple[int, ...]] = {}
    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            paths[(src, dst)] = tuple(
                fault_aware_link_path(mesh, src, dst)
            )

    link_id_to_edge: Dict[int, Link] = {}
    for lid in sorted(mesh.alive_link_ids()):
        src_dst = mesh.get_link_endpoints(lid)
        if src_dst is None:
            raise ValueError(f"missing endpoints for link {lid}")
        link_id_to_edge[lid] = src_dst

    return paths, link_id_to_edge


def _remaining_link_usage(
    remaining: Iterable[Pair],
    paths: Dict[Pair, Tuple[int, ...]],
) -> Counter:
    usage: Counter = Counter()
    for pair in remaining:
        usage.update(paths[pair])
    return usage


def _pair_priority(
    pair: Pair,
    paths: Dict[Pair, Tuple[int, ...]],
    remaining_link_usage: Counter,
) -> Tuple[int, int, int, int, int]:
    src, dst = pair
    path = paths[pair]
    hot_max = max((remaining_link_usage[lid] for lid in path), default=0)
    hot_sum = sum(remaining_link_usage[lid] for lid in path)
    # Ascending sort: negative values mean "larger first".
    return (-hot_max, -hot_sum, -len(path), src, dst)


def _best_timestep_for_pair(
    pair: Pair,
    paths: Dict[Pair, Tuple[int, ...]],
    occupied_links: List[Set[int]],
    *,
    preferred_link: Optional[int],
) -> Optional[int]:
    path = set(paths[pair])
    candidates = []
    for timestep, occupied in enumerate(occupied_links):
        if path & occupied:
            continue
        # Prefer earlier placement on bottleneck passes to keep those link rows
        # compact. For general placement, choose the most-filled compatible
        # timestep first to reduce total makespan.
        if preferred_link is None:
            score = (-len(occupied), timestep)
        else:
            score = (timestep,)
        candidates.append((score, timestep))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def _new_timestep(
    slots: List[List[Pair]],
    occupied_links: List[Set[int]],
) -> int:
    slots.append([])
    occupied_links.append(set())
    return len(slots) - 1


def _place_pair(
    pair: Pair,
    timestep: int,
    paths: Dict[Pair, Tuple[int, ...]],
    remaining: Set[Pair],
    slots: List[List[Pair]],
    occupied_links: List[Set[int]],
) -> None:
    path_set = set(paths[pair])
    if path_set & occupied_links[timestep]:
        raise RuntimeError(f"internal scheduler overlap for pair {pair} at T{timestep}")
    slots[timestep].append(pair)
    occupied_links[timestep].update(path_set)
    remaining.remove(pair)


def _fill_timestep(
    timestep: int,
    remaining: Set[Pair],
    paths: Dict[Pair, Tuple[int, ...]],
    slots: List[List[Pair]],
    occupied_links: List[Set[int]],
) -> None:
    while remaining:
        remaining_link_usage = _remaining_link_usage(remaining, paths)
        candidates = [
            pair for pair in remaining
            if not (set(paths[pair]) & occupied_links[timestep])
        ]
        if not candidates:
            return
        candidates.sort(
            key=lambda pair: _fill_priority(
                pair,
                paths,
                remaining_link_usage,
                occupied_links[timestep],
            )
        )
        _place_pair(
            candidates[0],
            timestep,
            paths,
            remaining,
            slots,
            occupied_links,
        )


def _fill_priority(
    pair: Pair,
    paths: Dict[Pair, Tuple[int, ...]],
    remaining_link_usage: Counter,
    occupied: Set[int],
) -> Tuple[int, int, int, int, int, int]:
    src, dst = pair
    path = paths[pair]
    hot_max = max((remaining_link_usage[lid] for lid in path), default=0)
    hot_sum = sum(remaining_link_usage[lid] for lid in path)
    # Prefer paths that use hot links and leave fewer still-free links unused.
    free_after = len(occupied | set(path))
    return (-hot_max, -hot_sum, -len(path), -free_after, src, dst)


def _build_schedule(
    mesh: Mesh2D,
    pair_slots: List[List[Pair]],
    *,
    paths: Optional[Dict[Pair, Tuple[int, ...]]] = None,
    link_id_to_edge: Optional[Dict[int, Link]] = None,
    lower_bound: int = 0,
    initial_link_demand: Optional[Counter] = None,
) -> RiverSchedule:
    if paths is None or link_id_to_edge is None:
        paths, link_id_to_edge = _build_transfer_paths(
            mesh, alive_nodes(mesh)
        )
    if initial_link_demand is None:
        initial_link_demand = _remaining_link_usage(paths.keys(), paths)
        lower_bound = max(initial_link_demand.values(), default=0)

    slots: List[List[RiverTransfer]] = []
    slot_link_usage: List[Counter] = []
    slot_link_transfers: List[Dict[int, List[RiverTransfer]]] = []

    for pairs in pair_slots:
        transfers = [
            RiverTransfer(src=src, dst=dst, path=paths[(src, dst)])
            for src, dst in sorted(pairs)
        ]
        usage: Counter = Counter()
        by_link: Dict[int, List[RiverTransfer]] = {}
        for transfer in transfers:
            usage.update(transfer.path)
            for lid in transfer.path:
                by_link.setdefault(lid, []).append(transfer)
        for lid, count in usage.items():
            if count > 1:
                edge = link_id_to_edge[lid]
                raise RuntimeError(
                    f"link {edge[0]}->{edge[1]} is occupied {count} times "
                    "in one timestep"
                )
        slots.append(transfers)
        slot_link_usage.append(usage)
        slot_link_transfers.append(by_link)

    return RiverSchedule(
        mesh=mesh,
        slots=slots,
        link_id_to_edge=link_id_to_edge,
        slot_link_usage=slot_link_usage,
        slot_link_transfers=slot_link_transfers,
        lower_bound=lower_bound,
        initial_link_demand=initial_link_demand,
    )


def _schedule_score(schedule: RiverSchedule) -> Tuple[int, int, int, int, int]:
    bottlenecks = schedule.bottleneck_links()
    max_internal_gap = max(
        (schedule.link_internal_gaps(lid) for lid in bottlenecks),
        default=0,
    )
    total_internal_gap = sum(
        schedule.link_internal_gaps(lid) for lid in bottlenecks
    )
    max_bubbles = max(
        (schedule.link_bubbles(lid) for lid in bottlenecks),
        default=0,
    )
    total_bubbles = sum(schedule.link_bubbles(lid) for lid in bottlenecks)
    return (
        max_internal_gap,
        total_internal_gap,
        max_bubbles,
        schedule.total_timesteps,
        total_bubbles,
    )


def _source_color(src: int, num_sources: int) -> str:
    if num_sources <= 1:
        hue = 0.0
    else:
        hue = (src * 0.61803398875) % 1.0
    sat = 0.46
    val = 0.88
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def _avg(values: Sequence[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def _print_slots(schedule: RiverSchedule) -> None:
    for t, slot in enumerate(schedule.slots):
        pairs = " ".join(f"{tr.src}->{tr.dst}" for tr in slot)
        print(f"T{t:>3}: {pairs}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Allocate and visualize a backend-free River AllToAll schedule."
    )
    parser.add_argument("--mesh-rows", type=int, required=True)
    parser.add_argument("--mesh-cols", type=int, required=True)
    parser.add_argument(
        "--svg",
        default=None,
        help="Optional SVG output path for the link-occupancy grid.",
    )
    parser.add_argument(
        "--no-fill",
        action="store_true",
        help="Only place bottleneck-link P2Ps; skip same-timestep fill passes.",
    )
    parser.add_argument(
        "--print-slots",
        action="store_true",
        help="Print the src->dst transfers assigned to each timestep.",
    )
    args = parser.parse_args()

    mesh = Mesh2D(args.mesh_rows, args.mesh_cols)
    schedule = compute_river_schedule(mesh, fill_slots=not args.no_fill)

    print("\n".join(schedule.summary_lines()))
    if args.print_slots:
        _print_slots(schedule)

    if args.svg:
        visualize_schedule(schedule, args.svg)
        print(f"svg: {args.svg}")


if __name__ == "__main__":
    main()
