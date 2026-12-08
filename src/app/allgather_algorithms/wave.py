"""
Wave AllGather / ReduceScatter / AllReduce
==========================================

Formula-based 2D mesh AllGather using the allgather_stream schedule.

Two packet classes with asymmetric chunk counts:
  A0 = m*n - 2*n + 1
  B0 = m*n - 2*m + 1
  A = A0 / gcd(A0, B0)  (XY-routed: horizontal phase1, vertical phase2)
  B = B0 / gcd(A0, B0)  (YX-routed: vertical phase1, horizontal phase2)

On each link, class prefixes and suffixes interleave with zero gaps:
  Horizontal links: prefix=A1, suffix=B2
  Vertical links:   prefix=B1, suffix=A2

Makespan = (m-1)*(n-1)*(m*n-1) / gcd(A0, B0) slots — provably optimal.

ReduceScatter is derived by reversing each AG chain and mirroring slots.
AllReduce = AG (fixed) + RS (filled into AG gaps).
"""

import os
import sys
import math
import argparse
from functools import lru_cache
from typing import List, Tuple, Dict, Optional, Set
from collections import defaultdict

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

_PROJECT_ROOT = os.path.normpath(os.path.join(file_path, '../../'))

from mesh2d import Mesh2D
from event import CommunicationEvent, Event
from description import TaskGraph


def compute_A_B(rows: int, cols: int) -> Tuple[int, int]:
    """Return gcd-reduced A/B chunk counts for a rows x cols mesh."""
    if rows < 2 or cols < 2:
        raise ValueError("Require rows >= 2 and cols >= 2")
    A = cols * rows - 2 * rows + 1
    B = cols * rows - 2 * cols + 1
    g = math.gcd(A, B)
    A //= g
    B //= g
    return A, B


def add_event(
    schedule: List[dict],
    t: int,
    src: Tuple[int, int],
    dst: Tuple[int, int],
    kind: str,
    phase: int,
    idx: int,
    origin: Tuple[int, int],
) -> None:
    schedule.append({
        "t": t,
        "src": src,
        "dst": dst,
        "kind": kind,
        "phase": phase,
        "idx": idx,
        "origin": origin,
    })


@lru_cache(maxsize=None)
def _rank_x_map(col: int, cols: int, chunks: int) -> Dict[Tuple[int, int], int]:
    ordered = sorted(
        (abs(v - col), v, a)
        for v in range(cols)
        for a in range(chunks)
    )
    return {(v, a): rank for rank, (_dist, v, a) in enumerate(ordered)}


def rank_x_at_col(col: int, origin_col: int, chunk_idx: int, cols: int, chunks: int) -> int:
    """Rank A-class chunks at a phase-2 vertical edge column."""
    return _rank_x_map(col, cols, chunks)[(origin_col, chunk_idx)]


@lru_cache(maxsize=None)
def _rank_y_map(row: int, rows: int, chunks: int) -> Dict[Tuple[int, int], int]:
    ordered = sorted(
        (abs(u - row), u, b)
        for u in range(rows)
        for b in range(chunks)
    )
    return {(u, b): rank for rank, (_dist, u, b) in enumerate(ordered)}


def rank_y_at_row(row: int, origin_row: int, chunk_idx: int, rows: int, chunks: int) -> int:
    """Rank B-class chunks at a phase-2 horizontal edge row."""
    return _rank_y_map(row, rows, chunks)[(origin_row, chunk_idx)]


def generate_formula_mesh_allgather_schedule(
    n: int, m: int, chunk_ratio: Optional[Tuple[int, int]] = None,
) -> List[dict]:
    """
    Fixed-formula 2D mesh allgather schedule.

    A = XY class
    B = YX class

    Construction:
      - Horizontal edges:
          prefix  = A1
          suffix  = B2
      - Vertical edges:
          prefix  = B1
          suffix  = A2

    This construction has exact gcd-reduced makespan:
        (m-1)(n-1)(mn-1) / gcd(A0, B0)

    ``chunk_ratio`` = (A, B) replaces the exact chunk counts.  The schedule stays a
    complete, conflict-free AllGather for any positive pair (see wave_ratio.py); a
    pair that only approximates the exact ratio leaves the two link directions
    slightly unbalanced but needs far fewer chunks.
    """
    A, B = chunk_ratio or compute_A_B(n, m)
    schedule: List[dict] = []

    # ------------------------------------------------------------
    # A1: XY phase1 on horizontal edges
    # right edge (r,j)->(r,j+1)
    # time = (j-v)*A + a,  for v <= j
    # left  edge (r,j+1)->(r,j)
    # time = (v-j-1)*A + a, for v > j
    # ------------------------------------------------------------
    for r in range(n):
        # right
        for j in range(m - 1):
            for v in range(j, -1, -1):   # closer to edge first: j, j-1, ...
                block = (j - v) * A
                for a in range(A):
                    t = block + a
                    add_event(schedule, t, (r, j), (r, j + 1), "A", 1, a, (r, v))

        # left
        for j in range(m - 1):
            for v in range(j + 1, m):    # closer to edge first: j+1, j+2, ...
                block = (v - j - 1) * A
                for a in range(A):
                    t = block + a
                    add_event(schedule, t, (r, j + 1), (r, j), "A", 1, a, (r, v))

    # ------------------------------------------------------------
    # B1: YX phase1 on vertical edges
    # down edge (i,c)->(i+1,c)
    # time = (i-u)*B + b, for u <= i
    # up   edge (i+1,c)->(i,c)
    # time = (u-i-1)*B + b, for u > i
    # ------------------------------------------------------------
    for c in range(m):
        # down
        for i in range(n - 1):
            for u in range(i, -1, -1):   # closer first: i, i-1, ...
                block = (i - u) * B
                for b in range(B):
                    t = block + b
                    add_event(schedule, t, (i, c), (i + 1, c), "B", 1, b, (u, c))

        # up
        for i in range(n - 1):
            for u in range(i + 1, n):    # closer first: i+1, i+2, ...
                block = (u - i - 1) * B
                for b in range(B):
                    t = block + b
                    add_event(schedule, t, (i + 1, c), (i, c), "B", 1, b, (u, c))

    # ------------------------------------------------------------
    # A2: XY phase2 on vertical edges
    #
    # down edge (i,c)->(i+1,c):
    #   prefix = (i+1)*B
    #   then source rows u=i,i-1,...,0  (closer first)
    #   each row block has size m*A
    #   intra-row order = rank_x_at_col(c,v,a)
    #
    # up edge (i+1,c)->(i,c):
    #   prefix = (n-1-i)*B
    #   then source rows u=i+1,i+2,...,n-1
    # ------------------------------------------------------------
    for c in range(m):
        # down
        for i in range(n - 1):
            prefix = (i + 1) * B
            for u in range(i, -1, -1):
                row_block = (i - u) * (m * A)
                for v in range(m):
                    for a in range(A):
                        intra = rank_x_at_col(c, v, a, m, A)
                        t = prefix + row_block + intra
                        add_event(schedule, t, (i, c), (i + 1, c), "A", 2, a, (u, v))

        # up
        for i in range(n - 1):
            prefix = (n - 1 - i) * B
            for u in range(i + 1, n):
                row_block = (u - i - 1) * (m * A)
                for v in range(m):
                    for a in range(A):
                        intra = rank_x_at_col(c, v, a, m, A)
                        t = prefix + row_block + intra
                        add_event(schedule, t, (i + 1, c), (i, c), "A", 2, a, (u, v))

    # ------------------------------------------------------------
    # B2: YX phase2 on horizontal edges
    #
    # right edge (r,j)->(r,j+1):
    #   prefix = (j+1)*A
    #   then source cols v=j,j-1,...,0  (closer first)
    #   each col block has size n*B
    #   intra-col order = rank_y_at_row(r,u,b)
    #
    # left edge (r,j+1)->(r,j):
    #   prefix = (m-1-j)*A
    #   then source cols v=j+1,j+2,...,m-1
    # ------------------------------------------------------------
    for r in range(n):
        # right
        for j in range(m - 1):
            prefix = (j + 1) * A
            for v in range(j, -1, -1):
                col_block = (j - v) * (n * B)
                for u in range(n):
                    for b in range(B):
                        intra = rank_y_at_row(r, u, b, n, B)
                        t = prefix + col_block + intra
                        add_event(schedule, t, (r, j), (r, j + 1), "B", 2, b, (u, v))

        # left
        for j in range(m - 1):
            prefix = (m - 1 - j) * A
            for v in range(j + 1, m):
                col_block = (v - j - 1) * (n * B)
                for u in range(n):
                    for b in range(B):
                        intra = rank_y_at_row(r, u, b, n, B)
                        t = prefix + col_block + intra
                        add_event(schedule, t, (r, j + 1), (r, j), "B", 2, b, (u, v))

    schedule.sort(
        key=lambda x: (
            x["t"],
            x["src"][0], x["src"][1],
            x["dst"][0], x["dst"][1],
            x["kind"], x["phase"],
            x["origin"][0], x["origin"][1],
            x["idx"],
        )
    )
    return schedule


# ----------------------------------------------------------------
# Event metadata for plotting
# ----------------------------------------------------------------

class _EventMeta:
    __slots__ = ("kind", "phase", "idx", "origin", "slot", "link_id",
                 "predecessor_id", "dependencies")

    def __init__(self, kind: str, phase: int, idx: int,
                 origin: Tuple[int, int], slot: int, link_id: int,
                 predecessor_id: Optional[int] = None,
                 dependencies: Optional[Set[int]] = None):
        self.kind = kind
        self.phase = phase
        self.idx = idx
        self.origin = origin
        self.slot = slot
        self.link_id = link_id
        self.predecessor_id = predecessor_id
        self.dependencies = dependencies or set()


# ----------------------------------------------------------------
# Core algorithm — AllGather
# ----------------------------------------------------------------

def allgather_wave(
    mesh: Mesh2D,
    data_bits: int,
    start_event_id: int = 0,
    start_time: int = 0,
    order: int = 0,
    bypass_id: int = 0,
    verbose: bool = False,
    booksim_channel_width: int | None = None,
    chunk_ratio: Optional[Tuple[int, int]] = None,
) -> TaskGraph:
    events, _, _eid, meta = _build_wave_events(
        mesh, data_bits, start_event_id, start_time, order, verbose,
        chunk_ratio=chunk_ratio,
    )
    return _wave_events_to_graph(
        mesh,
        events,
        meta,
        booksim_channel_width=booksim_channel_width,
    )


def _wave_events_to_graph(
    mesh: Mesh2D,
    events: List[Event],
    meta: Dict[int, _EventMeta],
    *,
    booksim_channel_width: int | None = None,
) -> TaskGraph:
    """Convert wave CommunicationEvents to explicit one-hop IR P2P tasks."""
    graph = TaskGraph(mesh)
    task_by_event_id: Dict[int, int] = {}

    # Emit in formula-slot order.  BookSim keeps one FIFO per source NI; if
    # tasks are emitted chain-by-chain, a later-cycle packet at the FIFO head
    # blocks packets from other chains that have earlier release cycles.
    for event in sorted(
        events,
        key=lambda event: (meta[event.event_id].slot, event.event_id),
    ):
        endpoints = mesh.get_link_endpoints(event.location)
        if endpoints is None:
            raise ValueError(f"wave event {event.event_id} has invalid link {event.location}")
        src, dst = endpoints
        dependency_tasks = tuple(
            task_by_event_id[dep]
            for dep in sorted(event.dependencies)
            if dep in task_by_event_id
        )
        em = meta[event.event_id]
        if booksim_channel_width is None:
            release_cycle = event.start_time
        else:
            if booksim_channel_width <= 0:
                raise ValueError("booksim_channel_width must be positive")
            chunk_flits = math.ceil(event.workload / booksim_channel_width)
            release_cycle = event.start_time + em.slot * chunk_flits
        task_id = graph.p2p(
            src,
            dst,
            event.workload,
            path=[(src, dst)],
            # The formula release slot already enforces Wave's cut-through
            # availability in BookSim.  A BookSim dependency waits for the
            # *entire* predecessor packet and would incorrectly turn every
            # hop into store-and-forward, roughly doubling large-message
            # time.  MeshSim continues to use the explicit dependency chains.
            deps=(
                ()
                if booksim_channel_width is not None
                else dependency_tasks
            ),
            order=event.order,
            # ``order`` is consumed by MeshSim but is intentionally not a timing
            # field in the generic BookSim lowerer.  For BookSim, convert each
            # formula slot to one complete chunk-transmission interval;
            # otherwise all packets enter at cycle zero in chain-construction
            # order and destroy Wave's proven prefix/suffix interleave.
            start_cycle=release_cycle,
            name=(
                f"wave_{em.kind}{em.phase}_origin{em.origin[0]}x{em.origin[1]}"
                f"_idx{em.idx}_slot{em.slot}_{src}to{dst}"
            ),
        )
        task_by_event_id[event.event_id] = task_id

    return graph


def _build_wave_events(
    mesh: Mesh2D,
    data_bits: int,
    start_event_id: int = 0,
    start_time: int = 0,
    order: int = 0,
    verbose: bool = False,
    chunk_ratio: Optional[Tuple[int, int]] = None,
) -> Tuple[List[Event], list, int, Dict[int, _EventMeta]]:
    """Build events and return (events, schedule, next_eid, meta_dict)."""
    R, C = mesh.rows, mesh.cols
    N = R * C

    if R < 2 or C < 2:
        raise ValueError(f"Wave AllGather requires R>=2 and C>=2, got {R}x{C}")

    A, B = chunk_ratio or compute_A_B(R, C)
    per_node = math.ceil(data_bits / N)
    bits_per_chunk = math.ceil(per_node / (A + B))

    schedule = generate_formula_mesh_allgather_schedule(R, C, chunk_ratio)
    makespan = max(e["t"] for e in schedule) + 1 if schedule else 0

    if verbose:
        print(f"  wave: {R}x{C}, A={A}, B={B}, chunks/node={A+B}, "
              f"bits/chunk={bits_per_chunk}, makespan={makespan} slots, "
              f"{len(schedule)} hops")

    # Group by (kind, origin, idx) to build dependency chains
    chains: Dict[tuple, list] = defaultdict(list)
    for entry in schedule:
        key = (entry["kind"], tuple(entry["origin"]), entry["idx"])
        chains[key].append(entry)

    for key in chains:
        chains[key].sort(key=lambda e: e["t"])

    # Create CommunicationEvents + metadata
    # If two consecutive hops in a chain share the same formula slot t
    # (pipelined on different links), don't create a dependency between
    # them — they execute in parallel. This breaks the chain at
    # same-slot transitions, producing correct RS reversal slots.
    events: List[Event] = []
    meta: Dict[int, _EventMeta] = {}
    eid = start_event_id

    for chain_entries in chains.values():
        prev_eid = None
        prev_slot = -1
        for entry in chain_entries:
            src_r, src_c = entry["src"]
            dst_r, dst_c = entry["dst"]
            src_card = mesh.coord_to_idx(src_r, src_c)
            dst_card = mesh.coord_to_idx(dst_r, dst_c)
            link_id = mesh.get_link(src_card, dst_card)
            if link_id is None:
                raise ValueError(
                    f"wave schedule contains non-mesh hop {src_card}->{dst_card}"
                )

            slot = entry["t"]

            # Only depend on predecessor if slot strictly increased
            dep_eid = prev_eid if (prev_eid is not None and slot > prev_slot) else None
            deps = {dep_eid} if dep_eid is not None else set()

            evt = CommunicationEvent(
                event_id=eid,
                location=link_id,
                start_time=start_time,
                workload=bits_per_chunk,
                order=order + slot,
                bypass_id=0,
            )
            if dep_eid is not None:
                evt.add_dependency(dep_eid)

            events.append(evt)
            meta[eid] = _EventMeta(
                kind=entry["kind"],
                phase=entry["phase"],
                idx=entry["idx"],
                origin=tuple(entry["origin"]),
                slot=slot,
                link_id=link_id,
                predecessor_id=dep_eid,
                dependencies=deps,
            )
            prev_slot = slot
            prev_eid = eid
            eid += 1

    return events, schedule, eid, meta


# ----------------------------------------------------------------
# ReduceScatter reversal
# ----------------------------------------------------------------

def _reverse_to_reducescatter(
    mesh: Mesh2D,
    ag_meta: Dict[int, _EventMeta],
) -> Dict[int, _EventMeta]:
    """Reverse AG schedule to produce RS schedule.

    Each AG chain [e1, e2, e3] on links [A->B, B->C, C->D] at
    slots [s1, s2, s3] becomes RS chain [e3', e2', e1'] on
    links [D->C, C->B, B->A] at slots [M-s3, M-s2, M-s1].

    Returns rs_meta dict.
    """
    if not ag_meta:
        return {}

    # Build reverse link mapping
    reverse_link: Dict[int, int] = {}
    for link in mesh.links:
        rev_lid = mesh.get_link(link.dst_card, link.src_card)
        if rev_lid is not None:
            reverse_link[link.link_id] = rev_lid

    max_slot = max(m.slot for m in ag_meta.values())

    # Extract chains: find roots (no predecessor), walk successor links
    successor: Dict[int, int] = {}
    for eid, m in ag_meta.items():
        if m.predecessor_id is not None:
            successor[m.predecessor_id] = eid

    chains: List[List[int]] = []
    for eid, m in ag_meta.items():
        if m.predecessor_id is None:
            chain = [eid]
            cur = eid
            while cur in successor:
                cur = successor[cur]
                chain.append(cur)
            chains.append(chain)

    # Build RS meta with new event IDs
    rs_meta: Dict[int, _EventMeta] = {}
    next_eid = max(ag_meta.keys()) + 1

    for chain in chains:
        prev_rs_eid = None
        for orig_eid in reversed(chain):
            am = ag_meta[orig_eid]
            rs_eid = next_eid
            next_eid += 1
            rs_meta[rs_eid] = _EventMeta(
                kind=am.kind,
                phase=am.phase,
                idx=am.idx,
                origin=am.origin,
                slot=max_slot - am.slot,
                link_id=reverse_link[am.link_id],
                predecessor_id=prev_rs_eid,
                dependencies={prev_rs_eid} if prev_rs_eid is not None else set(),
            )
            prev_rs_eid = rs_eid

    return rs_meta


# ----------------------------------------------------------------
# AllReduce overlay: AG fixed, RS per-link concat
# ----------------------------------------------------------------

def _merge_ar_schedule(
    ag_meta: Dict[int, _EventMeta],
    rs_meta: Dict[int, _EventMeta],
) -> Dict[int, _EventMeta]:
    """Concatenate RS events after AG events on each link.

    For each link L, RS events (sorted by original RS slot) are
    appended contiguously at [ag_count_L, ag_count_L + rs_count_L - 1].
    Every link is gap-free by construction.

    AR makespan = max over all links of (ag_count + rs_count),
    which is the theoretical minimum.

    Cross-link chain dependencies are expressed through event
    dependency edges; the simulator handles actual timing.

    Returns ar_rs_meta with updated slots.
    """
    ag_count: Dict[int, int] = defaultdict(int)
    for m in ag_meta.values():
        ag_count[m.link_id] += 1

    rs_by_link: Dict[int, List[int]] = defaultdict(list)
    for rs_eid, rm in rs_meta.items():
        rs_by_link[rm.link_id].append(rs_eid)

    for lid in rs_by_link:
        rs_by_link[lid].sort(key=lambda eid: (rs_meta[eid].slot, eid))

    ar_rs_meta: Dict[int, _EventMeta] = {}
    for lid, rs_eids in rs_by_link.items():
        base = ag_count.get(lid, 0)
        for k, rs_eid in enumerate(rs_eids):
            rm = rs_meta[rs_eid]
            ar_rs_meta[rs_eid] = _EventMeta(
                kind=rm.kind, phase=rm.phase, idx=rm.idx,
                origin=rm.origin, slot=base + k,
                link_id=rm.link_id, predecessor_id=rm.predecessor_id,
                dependencies=rm.dependencies,
            )

    return ar_rs_meta


# ----------------------------------------------------------------
# Plotting — paper-quality Gantt chart (matches fourlines reference)
# ----------------------------------------------------------------

def _configure_matplotlib_env() -> None:
    cache_root = os.path.join(_PROJECT_ROOT, "output", ".plot_cache")
    mpl_dir = os.path.join(cache_root, "matplotlib")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


# One solid color per (kind, phase) — chosen for paper-legible contrast
# so the four traffic classes read cleanly at any zoom level.
CLASS_FILL: Dict[Tuple[str, int], str] = {
    ("A", 1): "#d4a574",  # tan     — A1 (XY horizontal)
    ("A", 2): "#8eb4d4",  # blue    — A2 (XY vertical)
    ("B", 1): "#9cc98a",  # green   — B1 (YX vertical)
    ("B", 2): "#c8a2c8",  # lavender — B2 (YX horizontal)
}
CLASS_EDGE: Dict[Tuple[str, int], str] = {
    ("A", 1): "#6f4e2a",
    ("A", 2): "#3f617f",
    ("B", 1): "#3f7a30",
    ("B", 2): "#744d74",
}
CLASS_DESC: Dict[Tuple[str, int], str] = {
    ("A", 1): "A1 (XY horizontal",
    ("A", 2): "A2 (XY vertical",
    ("B", 1): "B1 (YX vertical",
    ("B", 2): "B2 (YX horizontal",
}


def _draw_cells(
    ax, mesh: Mesh2D, meta: Dict[int, _EventMeta],
    link_to_y: Dict[int, int], font_size: int,
    hatch: Optional[str] = None,
) -> None:
    """Draw one solid rectangle per event, labelled with the origin node."""
    from matplotlib.patches import Rectangle

    C = mesh.cols
    row_height = 0.8

    for em in meta.values():
        y = link_to_y[em.link_id]
        face = CLASS_FILL.get((em.kind, em.phase), "#cccccc")
        edge = CLASS_EDGE.get((em.kind, em.phase), "#333333")

        ax.add_patch(Rectangle(
            (em.slot, y), 1, row_height,
            facecolor=face, edgecolor=edge, linewidth=1.0,
        ))

        if hatch:
            ax.add_patch(Rectangle(
                (em.slot, y), 1, row_height,
                facecolor="none", edgecolor="#555555",
                linewidth=0, hatch=hatch,
            ))

        origin_flat = em.origin[0] * C + em.origin[1]
        ax.text(
            em.slot + 0.5, y + row_height / 2,
            str(origin_flat),
            ha="center", va="center",
            fontsize=20, color="black", clip_on=True,
        )


def _setup_axes(
    ax, mesh: Mesh2D, used_link_ids: List[int],
    max_slot: int, title: str,
) -> None:
    """Paper-quality axes: monospace link labels, light grid, clean spines."""
    row_height = 0.8
    n_links = len(used_link_ids)
    y_ticks = [i + row_height / 2 for i in range(n_links)]
    y_labels = [
        # f"{lid}: {mesh._links[lid].src_card}->{mesh._links[lid].dst_card}"
        f"{mesh._links[lid].src_card}->{mesh._links[lid].dst_card}"
        for lid in used_link_ids
    ]

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=20, fontfamily='monospace')
    ax.set_xlim(0, max_slot + 1)
    ax.set_ylim(0, n_links)

    tick_step = max(1, (max_slot + 1) // 20)
    ax.set_xticks(range(0, max_slot + 2, tick_step))
    ax.tick_params(axis='x', labelsize=20)

    ax.set_xlabel("Time Slot", fontsize=24, labelpad=6)
    ax.set_ylabel("Directed Link", fontsize=24, labelpad=6)
    # ax.set_title(title, fontsize=15, pad=12)

    ax.grid(axis="x", color="#cfcfcf", linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    for i in range(n_links + 1):
        ax.hlines(i, 0, max_slot + 1,
                  color="#e6e6e6", linewidth=0.5, zorder=0)


def _add_class_legend(
    fig, ax, extra_handles=None,
):
    """Legend anchored above the axes; caller passes its handle to savefig.

    Placing it relative to the axes (not the figure) with anchor y>1 keeps it
    outside the plotting area so it can't overlap the first data row, and the
    returned handle is forwarded to savefig via bbox_extra_artists so
    bbox_inches='tight' expands the canvas to include the legend.
    """
    from matplotlib.patches import Patch

    handles = list(extra_handles or [])
    for key in (("A", 1), ("A", 2), ("B", 1), ("B", 2)):
        handles.append(Patch(
            facecolor=CLASS_FILL[key], edgecolor=CLASS_EDGE[key],
            linewidth=1.0,
            label=f"{CLASS_DESC[key]})",
        ))

    return ax.legend(
        handles=handles,
        loc="lower center", bbox_to_anchor=(0.5, 1),
        ncol=len(handles), frameon=False, fontsize=22,
        handlelength=1.8, handletextpad=0.1, columnspacing=0.3,
        borderpad=0.2,
    )


def _save_figure(fig, output_path: str, extra_artists=()) -> List[str]:
    """Save figure as PDF + PNG siblings (following synthetic_pic.py)."""
    stem, _ = os.path.splitext(output_path)
    pdf_path = stem + ".pdf"
    png_path = stem + ".png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.15,
                bbox_extra_artists=extra_artists)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.15,
                bbox_extra_artists=extra_artists)
    return [pdf_path, png_path]


def _fig_dims(max_slot: int, n_links: int) -> Tuple[float, float, int]:
    """Fixed rectangular figure size; font scales with time slots."""
    fig_width, fig_height = 15.0, 9.0
    font_size = max(20, min(20, int(200 / (max_slot + 1)) + 5))
    return fig_width, fig_height, font_size


def _plot_single(
    mesh: Mesh2D,
    meta: Dict[int, _EventMeta],
    output_path: str,
    title: str,
    hatch: Optional[str] = None,
) -> List[str]:
    """Plot an AG or RS schedule as a paper-quality Gantt chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_links = sorted(
        {m.link_id for m in meta.values()},
        key=lambda lid: (mesh._links[lid].src_card,
                         mesh._links[lid].dst_card, lid),
    )
    link_to_y = {lid: i for i, lid in enumerate(all_links)}
    max_slot = max(m.slot for m in meta.values())

    fig_width, fig_height, font_size = _fig_dims(max_slot, len(all_links))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    _draw_cells(ax, mesh, meta, link_to_y, font_size, hatch=hatch)
    _setup_axes(ax, mesh, all_links, max_slot,
                f"{title}  (makespan={max_slot + 1})")
    leg = _add_class_legend(fig, ax)

    fig.tight_layout()
    paths = _save_figure(fig, output_path, extra_artists=(leg,))
    plt.close(fig)
    return paths


def _plot_ar(
    mesh: Mesh2D,
    ag_meta: Dict[int, _EventMeta],
    ar_rs_meta: Dict[int, _EventMeta],
    output_path: str,
    title: str,
) -> List[str]:
    """Plot AR overlay: AG solid + RS hatched on the same link axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    all_links = sorted(
        {m.link_id for m in ag_meta.values()}
        | {m.link_id for m in ar_rs_meta.values()},
        key=lambda lid: (mesh._links[lid].src_card,
                         mesh._links[lid].dst_card, lid),
    )
    link_to_y = {lid: i for i, lid in enumerate(all_links)}

    ar_max_slot = max(
        max((m.slot for m in ag_meta.values()), default=0),
        max((m.slot for m in ar_rs_meta.values()), default=0),
    )
    fig_width, fig_height, font_size = _fig_dims(ar_max_slot, len(all_links))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    _draw_cells(ax, mesh, ag_meta, link_to_y, font_size)
    _draw_cells(ax, mesh, ar_rs_meta, link_to_y, font_size, hatch="//")

    _setup_axes(ax, mesh, all_links, ar_max_slot,
                f"{title}  (makespan={ar_max_slot + 1})")

    extra = [
        Patch(facecolor="#e8e8e8", edgecolor="#333333",
              linewidth=1.0, label="AllGather"),
        Patch(facecolor="#e8e8e8", edgecolor="#555555",
              linewidth=1.0, hatch="//", label="ReduceScatter"),
    ]
    leg = _add_class_legend(fig, ax, extra_handles=extra)

    fig.tight_layout()
    paths = _save_figure(fig, output_path, extra_artists=(leg,))
    plt.close(fig)
    return paths


# ----------------------------------------------------------------
# Schedule summary
# ----------------------------------------------------------------

def _print_stats(
    label: str,
    meta: Dict[int, _EventMeta],
) -> None:
    if not meta:
        print(f"  {label}: no events")
        return

    max_slot = max(m.slot for m in meta.values())
    link_loads: Dict[int, int] = defaultdict(int)
    link_slots_map: Dict[int, List[int]] = defaultdict(list)
    for m in meta.values():
        link_loads[m.link_id] += 1
        link_slots_map[m.link_id].append(m.slot)

    max_load = max(link_loads.values())
    bn_links = [lid for lid, cnt in link_loads.items() if cnt == max_load]
    total_gaps = 0
    for lid, slots in link_slots_map.items():
        s = sorted(slots)
        total_gaps += (s[-1] - s[0] + 1) - len(s)
    bn_gaps = 0
    for lid in bn_links:
        s = sorted(link_slots_map[lid])
        bn_gaps += (s[-1] - s[0] + 1) - len(s)

    tag = "OPTIMAL" if max_slot + 1 == max_load else f"+{max_slot + 1 - max_load}"
    print(f"  {label}: {len(meta)} events, makespan={max_slot + 1}, "
          f"BN_load={max_load}, BN_links={len(bn_links)}, "
          f"BN_gaps={bn_gaps}, total_gaps={total_gaps} [{tag}]")


# ----------------------------------------------------------------
# CLI
# ----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave AllGather / ReduceScatter / AllReduce schedule viewer")
    parser.add_argument("--mesh-rows", type=int, required=True)
    parser.add_argument("--mesh-cols", type=int, required=True)
    parser.add_argument("--algo", choices=["ag", "rs", "ar"], default="ag",
                        help="ag (AllGather), rs (ReduceScatter), ar (AllReduce overlay)")
    parser.add_argument("--data-kb", type=float, default=64.0)
    parser.add_argument("--bandwidth", type=float, default=1024.0)
    parser.add_argument("--latency-ns", type=float, default=1.0)
    parser.add_argument("--plot", nargs="?", const="auto",
                        help="Save PNG (optionally specify path)")
    args = parser.parse_args()

    R, C = args.mesh_rows, args.mesh_cols
    algo_names = {"ag": "AllGather", "rs": "ReduceScatter", "ar": "AllReduce"}
    algo_name = algo_names[args.algo]

    mesh = Mesh2D(R, C, link_latency=args.latency_ns, link_bandwidth=args.bandwidth)
    data_bits = int(args.data_kb * 1024 * 8)

    print(f"=== Wave {algo_name}: {R}x{C} ===")

    _, _, _, ag_meta = _build_wave_events(mesh, data_bits, verbose=True)
    rs_meta = _reverse_to_reducescatter(mesh, ag_meta)

    if args.algo == "ag":
        _print_stats("AG", ag_meta)
    elif args.algo == "rs":
        _print_stats("RS", rs_meta)
    else:
        ar_rs_meta = _merge_ar_schedule(ag_meta, rs_meta)
        _print_stats("AG (fixed)", ag_meta)
        _print_stats("RS (original)", rs_meta)

        ag_max = max(m.slot for m in ag_meta.values()) + 1
        rs_max = max(m.slot for m in rs_meta.values()) + 1
        ar_max = max(
            max(m.slot for m in ag_meta.values()),
            max(m.slot for m in ar_rs_meta.values()),
        ) + 1
        sequential = ag_max + rs_max
        print(f"  AR combined: makespan={ar_max} "
              f"(sequential AG+RS={ag_max}+{rs_max}={sequential}, "
              f"saved={sequential - ar_max})")

        # Check for gaps in the combined AR schedule
        combined_slots: Dict[int, List[int]] = defaultdict(list)
        for m in ag_meta.values():
            combined_slots[m.link_id].append(m.slot)
        for m in ar_rs_meta.values():
            combined_slots[m.link_id].append(m.slot)

        gap_links = []
        total_ar_gaps = 0
        for lid in sorted(combined_slots.keys()):
            slots = sorted(combined_slots[lid])
            span = slots[-1] - slots[0] + 1
            gaps = span - len(slots)
            if gaps > 0:
                link = mesh._links[lid]
                gap_links.append((lid, link.src_card, link.dst_card, len(slots), span, gaps))
                total_ar_gaps += gaps

        if total_ar_gaps == 0:
            print(f"  AR gaps: 0 (all links gap-free)")
        else:
            print(f"  AR gaps: {total_ar_gaps} across {len(gap_links)} links")
            for lid, src, dst, load, span, gaps in gap_links:
                print(f"    link {lid}: {src}->{dst}  load={load}  span={span}  gaps={gaps}")

    if args.plot is not None:
        _configure_matplotlib_env()
        if args.plot == "auto":
            out_path = os.path.join(
                _PROJECT_ROOT, "output",
                f"wave_{args.algo}_{R}x{C}.pdf")
        else:
            out_path = os.path.abspath(args.plot)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

        if args.algo == "ag":
            paths = _plot_single(mesh, ag_meta, out_path,
                                 f"Wave AllGather {R}x{C}")
        elif args.algo == "rs":
            paths = _plot_single(mesh, rs_meta, out_path,
                                 f"Wave ReduceScatter {R}x{C}", hatch="//")
        else:
            ar_rs_meta = _merge_ar_schedule(ag_meta, rs_meta)
            paths = _plot_ar(mesh, ag_meta, ar_rs_meta, out_path,
                             f"Wave AllReduce {R}x{C}")

        for p in paths:
            print(f"  plot: {p}")


if __name__ == "__main__":
    main()
