from __future__ import annotations

"""Self-contained deterministic fault-aware 2-D mesh All-to-All.

Supported modes:
  * no fault;
  * one failed node;
  * one failed undirected physical link.

Routing uses no LP/MILP/SAT, no BFS/Dijkstra, no arbitrary subset search,
no backtracking, and no post-hoc route repair.  Per-hop scheduling is a
one-pass deterministic store-and-forward list scheduler.
"""

import argparse
import csv
import heapq
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil
from pathlib import Path as FilePath
from typing import Callable, Iterable, Mapping, Sequence, TypeVar, Any


_FILE_DIR = os.path.dirname(os.path.realpath(__file__))
_APP_DIR = os.path.normpath(os.path.join(_FILE_DIR, "../"))
if _APP_DIR not in sys.path:
    sys.path.append(_APP_DIR)

from description import TaskGraph
from topology.mesh2d import Mesh2D
from alltoall_algorithms.faults import (
    UnsupportedTopologyError,
    alive_nodes,
    independent_failed_edges,
    validate_single_fault,
)
from alltoall_algorithms.model import alltoall_pair_bits

Edge = tuple[int, int]
DemandKey = tuple[int, int]


# ========================= link/no-fault planner =========================

Edge = tuple[int, int]
DemandKey = tuple[int, int]


@dataclass(frozen=True)
class LinkPath:
    nodes: tuple[int, ...]
    kind: str

    @property
    def edges(self) -> tuple[Edge, ...]:
        return tuple(zip(self.nodes, self.nodes[1:]))

    @property
    def hops(self) -> int:
        return len(self.nodes) - 1


@dataclass(frozen=True)
class LinkDemand:
    src: int
    dst: int
    candidates: tuple[LinkPath, ...]

    @property
    def key(self) -> DemandKey:
        return self.src, self.dst


@dataclass(frozen=True)
class LinkCut:
    nodes: frozenset[int]
    outgoing: tuple[Edge, ...]


@dataclass
class LinkPlan:
    lower_bound: int
    target: int
    max_load: int
    selected: dict[DemandKey, LinkPath]
    edge_loads: dict[Edge, int]
    kinds: dict[str, int]
    lower_bound_met: bool


class _LinkArithmeticCore:
    """Deterministic arithmetic-only single-fault AllToAll planner.

    The planner uses no LP/MILP/SAT, no subset/cut search, no graph search,
    no backtracking, and no post-hoc repair.

    Complexity is O(P * (R + C + average_path_length)), where
    P = N * (N - 1).  The monitored cut family contains only:
      * every row-prefix and column-prefix cut;
      * complements of those cuts;
      * O(1) fault-induced one-notch cuts.

    Healthy non-aligned demands choose strict XY or strict YX.  If neither is
    healthy, a local closed-form bypass around the one failed link/node is used.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        failed_link: tuple[int, int] | None = None,
        failed_node: int | None = None,
    ) -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be positive")
        if failed_link is not None and failed_node is not None:
            raise ValueError("support exactly one failed link or one failed node")

        self.rows = rows
        self.cols = cols
        self.failed_node = failed_node
        self.failed_link = tuple(sorted(failed_link)) if failed_link else None
        all_nodes = set(range(rows * cols))
        if failed_node is not None:
            if failed_node not in all_nodes:
                raise ValueError("failed node outside mesh")
            all_nodes.remove(failed_node)
        self.nodes = tuple(sorted(all_nodes))
        self.node_set = frozenset(self.nodes)

        self.directed_edges = self._build_edges()
        self.edge_set = frozenset(self.directed_edges)
        self.demands = self._build_demands()
        self.demand_by_key = {d.key: d for d in self.demands}
        self.cuts = self._build_analytic_cuts()
        self.cut_index_by_edge: dict[Edge, tuple[int, ...]] = self._edge_cut_indices()
        self.demand_cuts = self._demand_cut_indices()
        self.candidate_crossings = self._candidate_cut_crossings()

    def coord(self, node: int) -> tuple[int, int]:
        return divmod(node, self.cols)

    def node(self, row: int, col: int) -> int:
        return row * self.cols + col

    def _valid_coord(self, row: int, col: int) -> bool:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            return False
        return self.node(row, col) in self.node_set

    def _build_edges(self) -> tuple[Edge, ...]:
        edges: list[Edge] = []
        for u in self.nodes:
            r, c = self.coord(u)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not self._valid_coord(nr, nc):
                    continue
                v = self.node(nr, nc)
                if self.failed_link == tuple(sorted((u, v))):
                    continue
                edges.append((u, v))
        return tuple(sorted(edges))

    def _strict_xy(self, src: int, dst: int) -> tuple[int, ...]:
        sr, sc = self.coord(src)
        dr, dc = self.coord(dst)
        path = [src]
        if sc != dc:
            step = 1 if dc > sc else -1
            path.extend(self.node(sr, c) for c in range(sc + step, dc + step, step))
        if sr != dr:
            step = 1 if dr > sr else -1
            path.extend(self.node(r, dc) for r in range(sr + step, dr + step, step))
        return tuple(path)

    def _strict_yx(self, src: int, dst: int) -> tuple[int, ...]:
        sr, sc = self.coord(src)
        dr, dc = self.coord(dst)
        path = [src]
        if sr != dr:
            step = 1 if dr > sr else -1
            path.extend(self.node(r, sc) for r in range(sr + step, dr + step, step))
        if sc != dc:
            step = 1 if dc > sc else -1
            path.extend(self.node(dr, c) for c in range(sc + step, dc + step, step))
        return tuple(path)

    def _healthy(self, path: Sequence[int]) -> bool:
        return all((a, b) in self.edge_set for a, b in zip(path, path[1:]))

    def _replace_segment(
        self,
        path: tuple[int, ...],
        start_index: int,
        end_index: int,
        replacement: Sequence[int],
    ) -> tuple[int, ...]:
        return path[:start_index] + tuple(replacement) + path[end_index + 1 :]

    def _straight_segment_bounds(
        self, path: tuple[int, ...], edge_or_node_index: int, *, node_mode: bool
    ) -> tuple[int, int]:
        """Return maximal straight path segment containing a fault location."""
        pivot_left = edge_or_node_index - 1 if node_mode else edge_or_node_index
        pivot_right = edge_or_node_index + 1
        a = path[pivot_left]
        b = path[pivot_right]
        ar, ac = self.coord(a)
        br, bc = self.coord(b)
        horizontal = ar == br
        left = pivot_left
        while left > 0:
            r0, c0 = self.coord(path[left - 1])
            r1, c1 = self.coord(path[left])
            if (r0 == r1) != horizontal:
                break
            left -= 1
        right = pivot_right
        while right < len(path) - 1:
            r0, c0 = self.coord(path[right])
            r1, c1 = self.coord(path[right + 1])
            if (r0 == r1) != horizontal:
                break
            right += 1
        return left, right

    def _parallel_corridor(
        self,
        path: tuple[int, ...],
        leave_index: int,
        rejoin_index: int,
        offset: int,
    ) -> tuple[int, ...] | None:
        leave = path[leave_index]
        rejoin = path[rejoin_index]
        lr, lc = self.coord(leave)
        rr, rc = self.coord(rejoin)
        middle: list[int] = [leave]
        if lr == rr:  # horizontal segment, offset is a row
            bypass_row = offset
            if not self._valid_coord(bypass_row, lc):
                return None
            middle.append(self.node(bypass_row, lc))
            step = 1 if rc > lc else -1
            for c in range(lc + step, rc + step, step):
                if not self._valid_coord(bypass_row, c):
                    return None
                middle.append(self.node(bypass_row, c))
            middle.append(rejoin)
        else:  # vertical segment, offset is a column
            bypass_col = offset
            if not self._valid_coord(lr, bypass_col):
                return None
            middle.append(self.node(lr, bypass_col))
            step = 1 if rr > lr else -1
            for r in range(lr + step, rr + step, step):
                if not self._valid_coord(r, bypass_col):
                    return None
                middle.append(self.node(r, bypass_col))
            middle.append(rejoin)
        candidate = path[:leave_index] + tuple(middle) + path[rejoin_index + 1 :]
        return candidate if self._healthy(candidate) else None

    def _link_bypasses(self, path: tuple[int, ...]) -> list[tuple[int, ...]]:
        if self.failed_link is None:
            return []
        failed = self.failed_link
        index = None
        for i, (a, b) in enumerate(zip(path, path[1:])):
            if tuple(sorted((a, b))) == failed:
                index = i
                break
        if index is None:
            return []

        left, right = self._straight_segment_bounds(path, index, node_mode=False)
        a, b = path[index], path[index + 1]
        ar, ac = self.coord(a)
        br, bc = self.coord(b)
        results: list[tuple[int, ...]] = []
        leave_choices = sorted({left, index})
        rejoin_choices = sorted({index + 1, right})
        offsets = (ar - 1, ar + 1) if ar == br else (ac - 1, ac + 1)
        for offset in offsets:
            for leave in leave_choices:
                for rejoin in rejoin_choices:
                    candidate = self._parallel_corridor(path, leave, rejoin, offset)
                    if candidate is not None:
                        results.append(candidate)
        return results

    def _node_bypasses(self, path: tuple[int, ...]) -> list[tuple[int, ...]]:
        f = self.failed_node
        if f is None or f not in path:
            return []
        i = path.index(f)
        if i == 0 or i == len(path) - 1:
            return []
        prev_node, next_node = path[i - 1], path[i + 1]
        pr, pc = self.coord(prev_node)
        fr, fc = self.coord(f)
        nr, nc = self.coord(next_node)
        results: list[tuple[int, ...]] = []

        if pr != nr and pc != nc:  # path turns at failed node
            corner_r, corner_c = pr + nr - fr, pc + nc - fc
            if self._valid_coord(corner_r, corner_c):
                corner = self.node(corner_r, corner_c)
                candidate = self._replace_segment(
                    path, i - 1, i + 1, (prev_node, corner, next_node)
                )
                if self._healthy(candidate):
                    results.append(candidate)
        else:
            left, right = self._straight_segment_bounds(path, i, node_mode=True)
            leave_choices = sorted({left, i - 1})
            rejoin_choices = sorted({i + 1, right})
            offsets = (fr - 1, fr + 1) if pr == nr else (fc - 1, fc + 1)
            for offset in offsets:
                for leave in leave_choices:
                    for rejoin in rejoin_choices:
                        candidate = self._parallel_corridor(path, leave, rejoin, offset)
                        if candidate is not None:
                            results.append(candidate)
        return results

    def _detour_candidates(
        self,
        xy: tuple[int, ...],
        yx: tuple[int, ...],
    ) -> tuple[LinkPath, ...]:
        raw: list[tuple[int, ...]] = []
        for base in dict.fromkeys((xy, yx)):
            if self.failed_link is not None:
                raw.extend(self._link_bypasses(base))
            elif self.failed_node is not None:
                raw.extend(self._node_bypasses(base))

        unique = sorted(set(raw), key=lambda p: (len(p), p))
        if not unique:
            return ()
        shortest = len(unique[0])
        return tuple(LinkPath(p, "DETOUR") for p in unique if len(p) == shortest)

    def _candidates(self, src: int, dst: int) -> tuple[LinkPath, ...]:
        xy = self._strict_xy(src, dst)
        yx = self._strict_yx(src, dst)
        xy_ok, yx_ok = self._healthy(xy), self._healthy(yx)
        if xy == yx and xy_ok:
            return (LinkPath(xy, "XY/YX"),)
        result: list[LinkPath] = []
        if xy_ok:
            result.append(LinkPath(xy, "XY"))
        if yx_ok:
            result.append(LinkPath(yx, "YX"))
        if result:
            return tuple(result)
        detours = self._detour_candidates(xy, yx)
        if not detours:
            raise RuntimeError(f"no arithmetic detour for {src}->{dst}")
        return detours

    def _build_demands(self) -> tuple[LinkDemand, ...]:
        return tuple(
            LinkDemand(s, d, self._candidates(s, d))
            for s in self.nodes
            for d in self.nodes
            if s != d
        )

    def _cut_from_nodes(self, nodes: Iterable[int]) -> frozenset[int] | None:
        s = frozenset(n for n in nodes if n in self.node_set)
        if not s or s == self.node_set:
            return None
        return s

    def _analytic_cut_node_sets(self) -> set[frozenset[int]]:
        sets: set[frozenset[int]] = set()

        # Straight column and row prefix cuts.
        for c in range(1, self.cols):
            s = self._cut_from_nodes(n for n in self.nodes if self.coord(n)[1] < c)
            if s:
                sets.add(s)
        for r in range(1, self.rows):
            s = self._cut_from_nodes(n for n in self.nodes if self.coord(n)[0] < r)
            if s:
                sets.add(s)

        # Single-failed-link one-notch cuts.  A failed vertical edge permits a
        # column boundary to make one vertical tongue; a failed horizontal edge
        # analogously permits one horizontal tongue.
        if self.failed_link is not None:
            a, b = self.failed_link
            ar, ac = self.coord(a)
            br, bc = self.coord(b)
            if ac == bc:
                if ar > br:
                    ar, br = br, ar
                c, r = ac, ar
                for upper in (True, False):
                    s = self._cut_from_nodes(
                        n for n in self.nodes
                        if self.coord(n)[1] < c
                        or (
                            self.coord(n)[1] == c
                            and (
                                self.coord(n)[0] <= r
                                if upper
                                else self.coord(n)[0] >= r + 1
                            )
                        )
                    )
                    if s:
                        sets.add(s)
            else:
                if ac > bc:
                    ac, bc = bc, ac
                r, c = ar, ac
                for left in (True, False):
                    s = self._cut_from_nodes(
                        n for n in self.nodes
                        if self.coord(n)[0] < r
                        or (
                            self.coord(n)[0] == r
                            and (
                                self.coord(n)[1] <= c
                                if left
                                else self.coord(n)[1] >= c + 1
                            )
                        )
                    )
                    if s:
                        sets.add(s)

        # Single-failed-node one-notch cuts in all four orientations.
        if self.failed_node is not None:
            r, c = self.coord(self.failed_node)
            specs = (
                lambda n: self.coord(n)[1] < c
                or (self.coord(n)[1] == c and self.coord(n)[0] < r),
                lambda n: self.coord(n)[1] < c
                or (self.coord(n)[1] == c and self.coord(n)[0] > r),
                lambda n: self.coord(n)[0] < r
                or (self.coord(n)[0] == r and self.coord(n)[1] < c),
                lambda n: self.coord(n)[0] < r
                or (self.coord(n)[0] == r and self.coord(n)[1] > c),
            )
            for pred in specs:
                s = self._cut_from_nodes(n for n in self.nodes if pred(n))
                if s:
                    sets.add(s)

        # Directed complements are separate reservations.
        sets |= {self.node_set - s for s in tuple(sets)}
        return sets

    def _build_analytic_cuts(self) -> tuple[LinkCut, ...]:
        cuts: list[LinkCut] = []
        for s in sorted(self._analytic_cut_node_sets(), key=lambda x: (len(x), tuple(x))):
            outgoing = tuple(e for e in self.directed_edges if e[0] in s and e[1] not in s)
            if outgoing:
                cuts.append(LinkCut(s, outgoing))
        return tuple(cuts)

    def _edge_cut_indices(self) -> dict[Edge, tuple[int, ...]]:
        result: dict[Edge, list[int]] = {e: [] for e in self.directed_edges}
        for i, cut in enumerate(self.cuts):
            for e in cut.outgoing:
                result[e].append(i)
        return {e: tuple(v) for e, v in result.items()}

    def _demand_cut_indices(self) -> dict[DemandKey, tuple[int, ...]]:
        return {
            d.key: tuple(i for i, cut in enumerate(self.cuts) if d.src in cut.nodes and d.dst not in cut.nodes)
            for d in self.demands
        }

    def _candidate_cut_crossings(self) -> dict[DemandKey, tuple[tuple[tuple[int, int], ...], ...]]:
        result = {}
        for d in self.demands:
            options = []
            for p in d.candidates:
                count = Counter()
                for e in p.edges:
                    for i in self.cut_index_by_edge[e]:
                        count[i] += 1
                options.append(tuple(sorted(count.items())))
            result[d.key] = tuple(options)
        return result

    def lower_bound(self) -> int:
        n = len(self.nodes)
        return max(
            (ceil(len(c.nodes) * (n - len(c.nodes)) / len(c.outgoing)) for c in self.cuts),
            default=0,
        )

    def _priority_nodes(self) -> frozenset[int]:
        if self.failed_link is not None:
            a, b = self.failed_link
            ar, ac = self.coord(a)
            br, bc = self.coord(b)
            if ar == br:
                return frozenset(n for n in self.nodes if self.coord(n)[0] == ar)
            return frozenset(n for n in self.nodes if self.coord(n)[1] == ac)
        if self.failed_node is not None:
            r, c = self.coord(self.failed_node)
            return frozenset(
                n for n in self.nodes
                if self.coord(n)[0] == r or self.coord(n)[1] == c
            )
        return frozenset()

    def _stage(self, d: LinkDemand, priority: frozenset[int]) -> int:
        sr, sc = self.coord(d.src)
        dr, dc = self.coord(d.dst)
        if (sr == dr or sc == dc) and len(d.candidates) == 1 and d.candidates[0].kind == "XY/YX":
            return 0
        if d.src in priority:
            return 1
        return 2

    def _static_order(self) -> tuple[DemandKey, ...]:
        priority = self._priority_nodes()
        cut_pressure = [len(c.nodes) * (len(self.nodes) - len(c.nodes)) / len(c.outgoing) for c in self.cuts]

        def key(d: LinkDemand) -> tuple:
            crossed = self.demand_cuts[d.key]
            pressure = max((cut_pressure[i] for i in crossed), default=0.0)
            sr, sc = self.coord(d.src)
            dr, dc = self.coord(d.dst)
            distance = abs(sr - dr) + abs(sc - dc)
            return (
                self._stage(d, priority),
                len(d.candidates),
                -pressure,
                -distance,
                d.src,
                d.dst,
            )

        return tuple(d.key for d in sorted(self.demands, key=key))

    def solve(self, target: int | None = None) -> LinkPlan:
        bound = self.lower_bound()
        target = bound if target is None else target
        loads = {e: 0 for e in self.directed_edges}
        selected: dict[DemandKey, LinkPath] = {}

        # Incremental future reservations.
        mandatory = {e: 0 for e in self.directed_edges}
        expected = {e: 0.0 for e in self.directed_edges}
        remaining_cut_demand = [0] * len(self.cuts)
        cut_load = [0] * len(self.cuts)

        demand_mandatory: dict[DemandKey, frozenset[Edge]] = {}
        for d in self.demands:
            intersection = set(d.candidates[0].edges)
            for p in d.candidates[1:]:
                intersection.intersection_update(p.edges)
            demand_mandatory[d.key] = frozenset(intersection)
            for e in intersection:
                mandatory[e] += 1
            w = 1.0 / len(d.candidates)
            for p in d.candidates:
                for e in p.edges:
                    expected[e] += w
            for i in self.demand_cuts[d.key]:
                remaining_cut_demand[i] += 1

        for key in self._static_order():
            d = self.demand_by_key[key]

            # Remove this demand from future estimates before evaluating choices.
            for e in demand_mandatory[key]:
                mandatory[e] -= 1
            w = 1.0 / len(d.candidates)
            for p in d.candidates:
                for e in p.edges:
                    expected[e] -= w
            for i in self.demand_cuts[key]:
                remaining_cut_demand[i] -= 1

            evaluations = []
            for index, p in enumerate(d.candidates):
                edge_set = frozenset(p.edges)
                edge_overflow = max((loads[e] + 1 - target for e in p.edges), default=0)
                mandatory_overflow = max(
                    (loads[e] + int(e in edge_set) + mandatory[e] - target for e in self.directed_edges),
                    default=0,
                )

                crossing = dict(self.candidate_crossings[key][index])
                cut_overflow = 0
                min_cut_slack = float("inf")
                for i, cut in enumerate(self.cuts):
                    used = cut_load[i] + crossing.get(i, 0)
                    slack = target * len(cut.outgoing) - used - remaining_cut_demand[i]
                    min_cut_slack = min(min_cut_slack, slack)
                    cut_overflow = max(cut_overflow, -slack)

                # Arithmetic conditional-expectation score.
                projected_max = max(
                    loads[e] + expected[e] + int(e in edge_set)
                    for e in self.directed_edges
                )
                # Only sum changed-path edge pressure; fixed total expected mass
                # outside the candidate is identical between choices.
                path_pressure = sum(
                    ((loads[e] + expected[e] + 1.0) / max(1, target)) ** 8
                    for e in p.edges
                )
                actual_path_peak = max((loads[e] + 1 for e in p.edges), default=0)
                parity_preference = 0
                sr, sc = self.coord(d.src)
                dr, dc = self.coord(d.dst)
                prefer_xy = ((sr + sc + dr + dc) & 1) == 0
                if p.kind == "XY":
                    parity_preference = 0 if prefer_xy else 1
                elif p.kind == "YX":
                    parity_preference = 0 if not prefer_xy else 1
                else:
                    # Deterministically spread detours by source/destination parity.
                    parity_preference = (d.src + d.dst + index) & 1

                score = (
                    max(0, edge_overflow),
                    max(0, mandatory_overflow),
                    max(0, cut_overflow),
                    projected_max,
                    path_pressure,
                    -min_cut_slack,
                    actual_path_peak,
                    p.hops,
                    parity_preference,
                    p.nodes,
                )
                evaluations.append((score, p, crossing))

            score, chosen, crossing = min(evaluations, key=lambda item: item[0])
            selected[key] = chosen
            for e in chosen.edges:
                loads[e] += 1
            for i, count in crossing.items():
                cut_load[i] += count

        max_load = max(loads.values(), default=0)
        return LinkPlan(
            lower_bound=bound,
            target=target,
            max_load=max_load,
            selected=selected,
            edge_loads=loads,
            kinds=dict(Counter(p.kind for p in selected.values())),
            lower_bound_met=(max_load == bound),
        )



class _LinkLazyMax:
    """Maintain a deterministic maximum under sparse point updates."""

    def __init__(self, values: dict[Edge, float]) -> None:
        self.values = dict(values)
        self.heap = [(-value, edge) for edge, value in self.values.items()]
        heapq.heapify(self.heap)

    def update(self, edge: Edge, value: float) -> None:
        self.values[edge] = value
        heapq.heappush(self.heap, (-value, edge))

    def maximum(self) -> float:
        while self.heap:
            negative, edge = self.heap[0]
            if -negative == self.values[edge]:
                return -negative
            heapq.heappop(self.heap)
        return 0.0


@dataclass(frozen=True)
class _LinkTransform:
    original_rows: int
    original_cols: int
    transpose: bool = False
    reflect_rows: bool = False
    reflect_cols: bool = False

    @property
    def rows(self) -> int:
        return self.original_cols if self.transpose else self.original_rows

    @property
    def cols(self) -> int:
        return self.original_rows if self.transpose else self.original_cols

    def forward_coord(self, row: int, col: int) -> tuple[int, int]:
        if self.transpose:
            row, col = col, row
        if self.reflect_rows:
            row = self.rows - 1 - row
        if self.reflect_cols:
            col = self.cols - 1 - col
        return row, col

    def inverse_coord(self, row: int, col: int) -> tuple[int, int]:
        if self.reflect_cols:
            col = self.cols - 1 - col
        if self.reflect_rows:
            row = self.rows - 1 - row
        if self.transpose:
            row, col = col, row
        return row, col

    def forward_node(self, node: int) -> int:
        row, col = divmod(node, self.original_cols)
        row, col = self.forward_coord(row, col)
        return row * self.cols + col

    def inverse_node(self, node: int) -> int:
        row, col = divmod(node, self.cols)
        row, col = self.inverse_coord(row, col)
        return row * self.original_cols + col


class DeterministicLinkFaultPlanner:
    """Low-complexity deterministic planner for no fault or one fault.

    * No LP/MILP/SAT.
    * No graph/cut subset search.
    * No BFS/Dijkstra.
    * No backtracking and no repair.
    * The number of monitored cuts is O(rows + cols).
    * Each P2P has O(1) candidate routes.
    * Sparse peak heaps avoid scanning all links for every decision.

    A no-fault mesh uses a closed-form checkerboard XY/YX assignment.
    A single-link failure is routed in reverse-pair bundles, preserving exact
    directional symmetry.  A single-node failure is routed by one directed
    forward scan after reflecting the fault into a canonical quadrant.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        failed_link: tuple[int, int] | None = None,
        failed_node: int | None = None,
    ) -> None:
        if failed_link is not None and failed_node is not None:
            raise ValueError("support one failed link or one failed node, not both")
        self.original_rows = rows
        self.original_cols = cols
        self.original_failed_link = tuple(sorted(failed_link)) if failed_link else None
        self.original_failed_node = failed_node
        self.transform = self._canonical_transform()

        canonical_link = None
        canonical_node = None
        if self.original_failed_link is not None:
            canonical_link = tuple(
                sorted(self.transform.forward_node(n) for n in self.original_failed_link)
            )
        if self.original_failed_node is not None:
            canonical_node = self.transform.forward_node(self.original_failed_node)

        self.core = _LinkArithmeticCore(
            self.transform.rows,
            self.transform.cols,
            failed_link=canonical_link,
            failed_node=canonical_node,
        )

    def _canonical_transform(self) -> _LinkTransform:
        rows, cols = self.original_rows, self.original_cols
        if self.original_failed_link is not None:
            a, b = self.original_failed_link
            ar, ac = divmod(a, cols)
            br, bc = divmod(b, cols)
            transpose = ar == br  # normalize every failed link to vertical
            if transpose:
                nr, nc = cols, rows
                ar, ac = ac, ar
                br, bc = bc, br
            else:
                nr, nc = rows, cols
            reflect_rows = ar + br < nr - 1
            return _LinkTransform(rows, cols, transpose, reflect_rows, False)

        if self.original_failed_node is not None:
            r, c = divmod(self.original_failed_node, cols)
            corner = r in (0, rows - 1) and c in (0, cols - 1)
            transpose = (not corner) and r in (0, rows - 1)
            if transpose:
                nr, nc = cols, rows
                r, c = c, r
            else:
                nr, nc = rows, cols
            reflect_rows = r > (nr - 1) / 2
            reflect_cols = c > (nc - 1) / 2
            return _LinkTransform(rows, cols, transpose, reflect_rows, reflect_cols)

        return _LinkTransform(rows, cols)

    def _map_path_back(self, path: LinkPath) -> LinkPath:
        kind = path.kind
        if self.transform.transpose:
            if kind == "XY":
                kind = "YX"
            elif kind == "YX":
                kind = "XY"
        return LinkPath(tuple(self.transform.inverse_node(n) for n in path.nodes), kind)

    def solve(self) -> LinkPlan:
        if self.original_failed_link is None and self.original_failed_node is None:
            canonical = self._solve_no_fault()
        elif self.original_failed_link is not None:
            canonical = self._solve_link_failure()
        else:
            row, col = divmod(self.original_failed_node, self.original_cols)
            corner = row in (0, self.original_rows - 1) and col in (0, self.original_cols - 1)
            canonical = self._solve_node_failure() if corner else self._solve_node_base_fast()

        selected = {
            (self.transform.inverse_node(src), self.transform.inverse_node(dst)):
                self._map_path_back(path)
            for (src, dst), path in canonical.selected.items()
        }
        edge_loads: dict[Edge, int] = {}
        for (u, v), load in canonical.edge_loads.items():
            edge_loads[(self.transform.inverse_node(u), self.transform.inverse_node(v))] = load
        return LinkPlan(
            lower_bound=canonical.lower_bound,
            target=canonical.target,
            max_load=canonical.max_load,
            selected=selected,
            edge_loads=edge_loads,
            kinds=canonical.kinds,
            lower_bound_met=canonical.lower_bound_met,
        )

    def _solve_no_fault(self) -> LinkPlan:
        core = self.core
        loads = {e: 0 for e in core.directed_edges}
        selected: dict[DemandKey, LinkPath] = {}
        for demand in core.demands:
            if len(demand.candidates) == 1:
                chosen = demand.candidates[0]
            else:
                sr, sc = core.coord(demand.src)
                dr, dc = core.coord(demand.dst)
                prefer_xy = ((sr + sc + dr + dc) & 1) == 0
                kind = "XY" if prefer_xy else "YX"
                chosen = next(p for p in demand.candidates if p.kind == kind)
            selected[demand.key] = chosen
            for edge in chosen.edges:
                loads[edge] += 1
        max_load = max(loads.values(), default=0)
        bound = core.lower_bound()
        return LinkPlan(
            lower_bound=bound,
            target=bound,
            max_load=max_load,
            selected=selected,
            edge_loads=loads,
            kinds=dict(Counter(p.kind for p in selected.values())),
            lower_bound_met=max_load == bound,
        )

    def _future_state(self):
        core = self.core
        mandatory = {e: 0 for e in core.directed_edges}
        expected = {e: 0.0 for e in core.directed_edges}
        remaining_cut = [0] * len(core.cuts)
        return mandatory, expected, remaining_cut

    def _solve_link_failure(self) -> LinkPlan:
        core = self.core
        target = core.lower_bound()
        loads = {e: 0 for e in core.directed_edges}
        cut_load = [0] * len(core.cuts)
        mandatory, expected, remaining_cut = self._future_state()
        priority = core._priority_nodes()
        cut_pressure = [
            len(c.nodes) * (len(core.nodes) - len(c.nodes)) / len(c.outgoing)
            for c in core.cuts
        ]

        bundles = []
        for src in core.nodes:
            for dst in core.nodes:
                if src >= dst:
                    continue
                forward = core.demand_by_key[(src, dst)]
                reverse = core.demand_by_key[(dst, src)]
                options = []
                for fi, fp in enumerate(forward.candidates):
                    reverse_nodes = tuple(reversed(fp.nodes))
                    for ri, rp in enumerate(reverse.candidates):
                        if rp.nodes != reverse_nodes:
                            continue
                        crossings = Counter(dict(core.candidate_crossings[(src, dst)][fi]))
                        crossings.update(dict(core.candidate_crossings[(dst, src)][ri]))
                        options.append((fp, rp, tuple(fp.edges) + tuple(rp.edges), dict(crossings)))
                        break
                options = list({option[0].nodes: option for option in options}.values())
                if not options:
                    raise RuntimeError(f"no symmetric route bundle for {src}<->{dst}")

                sr, sc = core.coord(src)
                dr, dc = core.coord(dst)
                same_line = (sr == dr or sc == dc) and len(options) == 1
                stage = 0 if same_line else 1 if (src in priority or dst in priority) else 2
                crossed = set(core.demand_cuts[(src, dst)]) | set(core.demand_cuts[(dst, src)])
                pressure = max((cut_pressure[i] for i in crossed), default=0.0)
                distance = abs(sr - dr) + abs(sc - dc)
                detour_first = 0 if any(option[0].kind == "DETOUR" for option in options) else 1
                bundles.append((stage, detour_first, len(options), -pressure, -distance, src, dst, options))

                common = set(options[0][2])
                for option in options[1:]:
                    common.intersection_update(option[2])
                for edge in common:
                    mandatory[edge] += 1
                weight = 1.0 / len(options)
                for option in options:
                    for edge in option[2]:
                        expected[edge] += weight
                for key in ((src, dst), (dst, src)):
                    for cut_index in core.demand_cuts[key]:
                        remaining_cut[cut_index] += 1

        bundles.sort(key=lambda item: item[:7])
        selected: dict[DemandKey, LinkPath] = {}
        expected_peak = _LinkLazyMax({e: loads[e] + expected[e] for e in core.directed_edges})
        mandatory_peak = _LinkLazyMax({e: loads[e] + mandatory[e] for e in core.directed_edges})

        for _, _, _, _, _, src, dst, options in bundles:
            common = set(options[0][2])
            for option in options[1:]:
                common.intersection_update(option[2])
            for edge in common:
                mandatory[edge] -= 1
                mandatory_peak.update(edge, loads[edge] + mandatory[edge])
            weight = 1.0 / len(options)
            expected_changed: set[Edge] = set()
            for option in options:
                for edge in option[2]:
                    expected[edge] -= weight
                    expected_changed.add(edge)
            for edge in expected_changed:
                expected_peak.update(edge, loads[edge] + expected[edge])
            for key in ((src, dst), (dst, src)):
                for cut_index in core.demand_cuts[key]:
                    remaining_cut[cut_index] -= 1

            baseline_projected_peak = expected_peak.maximum()
            baseline_mandatory_peak = mandatory_peak.maximum()
            evaluated = []
            for index, option in enumerate(options):
                fp, rp, edges, crossings = option
                edge_set = frozenset(edges)
                edge_overflow = max(
                    (loads[e] + 1 - target for e in edge_set), default=0
                )
                projected_mandatory_peak = max(
                    baseline_mandatory_peak,
                    max((loads[e] + mandatory[e] + 1 for e in edge_set), default=0),
                )
                mandatory_overflow = projected_mandatory_peak - target
                cut_overflow = 0
                minimum_slack = 10**18
                for cut_index, cut in enumerate(core.cuts):
                    slack = (
                        target * len(cut.outgoing)
                        - cut_load[cut_index]
                        - crossings.get(cut_index, 0)
                        - remaining_cut[cut_index]
                    )
                    minimum_slack = min(minimum_slack, slack)
                    cut_overflow = max(cut_overflow, -slack)

                projected_global_peak = max(
                    baseline_projected_peak,
                    max((loads[e] + expected[e] + 1.0 for e in edge_set), default=0.0),
                )
                path_pressure = sum(
                    ((loads[e] + expected[e] + 1.0) / max(1, target)) ** 8
                    for e in edge_set
                )
                actual_peak = max((loads[e] + 1 for e in edge_set), default=0)
                sr, sc = core.coord(src)
                dr, dc = core.coord(dst)
                prefer_xy = ((sr + sc + dr + dc) & 1) == 0
                parity = 0 if (
                    (fp.kind == "XY" and prefer_xy)
                    or (fp.kind == "YX" and not prefer_xy)
                ) else 1
                score = (
                    max(0, edge_overflow),
                    max(0, mandatory_overflow),
                    max(0, cut_overflow),
                    path_pressure,
                    projected_global_peak,
                    -minimum_slack,
                    actual_peak,
                    fp.hops,
                    parity,
                    fp.nodes,
                )
                evaluated.append((score, option))

            _, chosen = min(evaluated, key=lambda item: item[0])
            fp, rp, edges, crossings = chosen
            selected[(src, dst)] = fp
            selected[(dst, src)] = rp
            for edge in edges:
                loads[edge] += 1
                expected_peak.update(edge, loads[edge] + expected[edge])
                mandatory_peak.update(edge, loads[edge] + mandatory[edge])
            for cut_index, count in crossings.items():
                cut_load[cut_index] += count

        max_load = max(loads.values(), default=0)
        return LinkPlan(
            lower_bound=target,
            target=target,
            max_load=max_load,
            selected=selected,
            edge_loads=loads,
            kinds=dict(Counter(p.kind for p in selected.values())),
            lower_bound_met=max_load == target,
        )

    def _solve_node_base_fast(self) -> LinkPlan:
        """The base directed policy with sparse O(log E) peak maintenance."""
        core = self.core
        target = core.lower_bound()
        loads = {e: 0 for e in core.directed_edges}
        cut_load = [0] * len(core.cuts)
        mandatory, expected, remaining_cut = self._future_state()
        demand_common: dict[DemandKey, frozenset[Edge]] = {}

        for demand in core.demands:
            common = set(demand.candidates[0].edges)
            for candidate in demand.candidates[1:]:
                common.intersection_update(candidate.edges)
            demand_common[demand.key] = frozenset(common)
            for edge in common:
                mandatory[edge] += 1
            weight = 1.0 / len(demand.candidates)
            for candidate in demand.candidates:
                for edge in candidate.edges:
                    expected[edge] += weight
            for cut_index in core.demand_cuts[demand.key]:
                remaining_cut[cut_index] += 1

        expected_peak = _LinkLazyMax({e: expected[e] for e in core.directed_edges})
        mandatory_peak = _LinkLazyMax({e: float(mandatory[e]) for e in core.directed_edges})
        selected: dict[DemandKey, LinkPath] = {}

        for key in core._static_order():
            demand = core.demand_by_key[key]
            for edge in demand_common[key]:
                mandatory[edge] -= 1
                mandatory_peak.update(edge, loads[edge] + mandatory[edge])
            weight = 1.0 / len(demand.candidates)
            expected_changed: set[Edge] = set()
            for candidate in demand.candidates:
                for edge in candidate.edges:
                    expected[edge] -= weight
                    expected_changed.add(edge)
            for edge in expected_changed:
                expected_peak.update(edge, loads[edge] + expected[edge])
            for cut_index in core.demand_cuts[key]:
                remaining_cut[cut_index] -= 1

            baseline_expected = expected_peak.maximum()
            baseline_mandatory = mandatory_peak.maximum()
            evaluated = []
            for index, candidate in enumerate(demand.candidates):
                edge_set = frozenset(candidate.edges)
                edge_overflow = max(
                    (loads[e] + 1 - target for e in edge_set), default=0
                )
                projected_mandatory = max(
                    baseline_mandatory,
                    max((loads[e] + mandatory[e] + 1 for e in edge_set), default=0),
                )
                mandatory_overflow = projected_mandatory - target
                crossings = dict(core.candidate_crossings[key][index])
                cut_overflow = 0
                minimum_slack = 10**18
                for cut_index, cut in enumerate(core.cuts):
                    slack = (
                        target * len(cut.outgoing)
                        - cut_load[cut_index]
                        - crossings.get(cut_index, 0)
                        - remaining_cut[cut_index]
                    )
                    minimum_slack = min(minimum_slack, slack)
                    cut_overflow = max(cut_overflow, -slack)

                projected_peak = max(
                    baseline_expected,
                    max((loads[e] + expected[e] + 1.0 for e in edge_set), default=0.0),
                )
                path_pressure = sum(
                    ((loads[e] + expected[e] + 1.0) / max(1, target)) ** 8
                    for e in edge_set
                )
                actual_peak = max((loads[e] + 1 for e in edge_set), default=0)
                sr, sc = core.coord(demand.src)
                dr, dc = core.coord(demand.dst)
                prefer_xy = ((sr + sc + dr + dc) & 1) == 0
                if candidate.kind == "XY":
                    parity = 0 if prefer_xy else 1
                elif candidate.kind == "YX":
                    parity = 0 if not prefer_xy else 1
                else:
                    parity = (demand.src + demand.dst + index) & 1
                score = (
                    max(0, edge_overflow),
                    max(0, mandatory_overflow),
                    max(0, cut_overflow),
                    projected_peak,
                    path_pressure,
                    -minimum_slack,
                    actual_peak,
                    candidate.hops,
                    parity,
                    candidate.nodes,
                )
                evaluated.append((score, candidate, crossings))

            _, chosen, crossings = min(evaluated, key=lambda item: item[0])
            selected[key] = chosen
            for edge in chosen.edges:
                loads[edge] += 1
                expected_peak.update(edge, loads[edge] + expected[edge])
                mandatory_peak.update(edge, loads[edge] + mandatory[edge])
            for cut_index, count in crossings.items():
                cut_load[cut_index] += count

        max_load = max(loads.values(), default=0)
        return LinkPlan(
            lower_bound=target,
            target=target,
            max_load=max_load,
            selected=selected,
            edge_loads=loads,
            kinds=dict(Counter(p.kind for p in selected.values())),
            lower_bound_met=max_load == target,
        )

    def _solve_node_failure(self) -> LinkPlan:
        core = self.core
        target = core.lower_bound()
        loads = {e: 0 for e in core.directed_edges}
        cut_load = [0] * len(core.cuts)
        mandatory, expected, remaining_cut = self._future_state()
        priority = core._priority_nodes()
        cut_pressure = [
            len(c.nodes) * (len(core.nodes) - len(c.nodes)) / len(c.outgoing)
            for c in core.cuts
        ]
        demand_common: dict[DemandKey, frozenset[Edge]] = {}

        for demand in core.demands:
            common = set(demand.candidates[0].edges)
            for candidate in demand.candidates[1:]:
                common.intersection_update(candidate.edges)
            demand_common[demand.key] = frozenset(common)
            for edge in common:
                mandatory[edge] += 1
            weight = 1.0 / len(demand.candidates)
            for candidate in demand.candidates:
                for edge in candidate.edges:
                    expected[edge] += weight
            for cut_index in core.demand_cuts[demand.key]:
                remaining_cut[cut_index] += 1

        def order_key(demand: LinkDemand):
            sr, sc = core.coord(demand.src)
            dr, dc = core.coord(demand.dst)
            same_line = (
                (sr == dr or sc == dc)
                and len(demand.candidates) == 1
                and demand.candidates[0].kind == "XY/YX"
            )
            stage = 0 if same_line else 1 if demand.src in priority else 2
            destination_priority = 0 if demand.dst in priority else 1
            pressure = max(
                (cut_pressure[i] for i in core.demand_cuts[demand.key]), default=0.0
            )
            distance = abs(sr - dr) + abs(sc - dc)
            return (
                stage,
                destination_priority,
                len(demand.candidates),
                -pressure,
                -distance,
                demand.src,
                demand.dst,
            )

        selected: dict[DemandKey, LinkPath] = {}
        expected_peak = _LinkLazyMax({e: loads[e] + expected[e] for e in core.directed_edges})
        mandatory_peak = _LinkLazyMax({e: loads[e] + mandatory[e] for e in core.directed_edges})
        for demand in sorted(core.demands, key=order_key):
            for edge in demand_common[demand.key]:
                mandatory[edge] -= 1
                mandatory_peak.update(edge, loads[edge] + mandatory[edge])
            weight = 1.0 / len(demand.candidates)
            expected_changed: set[Edge] = set()
            for candidate in demand.candidates:
                for edge in candidate.edges:
                    expected[edge] -= weight
                    expected_changed.add(edge)
            for edge in expected_changed:
                expected_peak.update(edge, loads[edge] + expected[edge])
            for cut_index in core.demand_cuts[demand.key]:
                remaining_cut[cut_index] -= 1

            baseline_projected_peak = expected_peak.maximum()
            baseline_mandatory_peak = mandatory_peak.maximum()
            evaluated = []
            for index, candidate in enumerate(demand.candidates):
                edge_set = frozenset(candidate.edges)
                edge_overflow = max(
                    (loads[e] + 1 - target for e in edge_set), default=0
                )
                projected_mandatory_peak = max(
                    baseline_mandatory_peak,
                    max((loads[e] + mandatory[e] + 1 for e in edge_set), default=0),
                )
                mandatory_overflow = projected_mandatory_peak - target
                crossings = dict(core.candidate_crossings[demand.key][index])
                cut_overflow = 0
                minimum_slack = 10**18
                for cut_index, cut in enumerate(core.cuts):
                    slack = (
                        target * len(cut.outgoing)
                        - cut_load[cut_index]
                        - crossings.get(cut_index, 0)
                        - remaining_cut[cut_index]
                    )
                    minimum_slack = min(minimum_slack, slack)
                    cut_overflow = max(cut_overflow, -slack)

                projected_global_peak = max(
                    baseline_projected_peak,
                    max((loads[e] + expected[e] + 1.0 for e in edge_set), default=0.0),
                )
                path_pressure = sum(
                    ((loads[e] + expected[e] + 1.0) / max(1, target)) ** 8
                    for e in edge_set
                )
                actual_peak = max((loads[e] + 1 for e in edge_set), default=0)
                sr, sc = core.coord(demand.src)
                dr, dc = core.coord(demand.dst)
                prefer_xy = ((sr + sc + dr + dc) & 1) == 0
                parity = 0 if (
                    (candidate.kind == "XY" and prefer_xy)
                    or (candidate.kind == "YX" and not prefer_xy)
                ) else 1
                score = (
                    max(0, edge_overflow),
                    max(0, mandatory_overflow),
                    max(0, cut_overflow),
                    path_pressure,
                    projected_global_peak,
                    -minimum_slack,
                    actual_peak,
                    candidate.hops,
                    parity,
                    candidate.nodes,
                )
                evaluated.append((score, candidate, crossings))

            _, chosen, crossings = min(evaluated, key=lambda item: item[0])
            selected[demand.key] = chosen
            for edge in chosen.edges:
                loads[edge] += 1
                expected_peak.update(edge, loads[edge] + expected[edge])
                mandatory_peak.update(edge, loads[edge] + mandatory[edge])
            for cut_index, count in crossings.items():
                cut_load[cut_index] += count

        max_load = max(loads.values(), default=0)
        return LinkPlan(
            lower_bound=target,
            target=target,
            max_load=max_load,
            selected=selected,
            edge_loads=loads,
            kinds=dict(Counter(p.kind for p in selected.values())),
            lower_bound_met=max_load == target,
        )


# ============================ node planner ==============================

Edge = tuple[int, int]
DemandKey = tuple[int, int]


@dataclass(frozen=True, slots=True)
class NodePath:
    nodes: tuple[int, ...]
    kind: str
    edges: tuple[Edge, ...]

    @classmethod
    def make(cls, nodes: Sequence[int], kind: str) -> "Path":
        values = tuple(nodes)
        return cls(values, kind, tuple(zip(values, values[1:])))

    @property
    def hops(self) -> int:
        return len(self.edges)


@dataclass(frozen=True, slots=True)
class NodeDemand:
    src: int
    dst: int
    candidates: tuple[NodePath, ...]

    @property
    def key(self) -> DemandKey:
        return self.src, self.dst


@dataclass(frozen=True, slots=True)
class NodeCapacityResource:
    """An analytic family of directed links with shared capacity B*|edges|."""

    edges: tuple[Edge, ...]


@dataclass(slots=True)
class NodePlan:
    lower_bound: int
    max_load: int
    selected: dict[DemandKey, NodePath]
    edge_loads: dict[Edge, int]
    kinds: dict[str, int]

    @property
    def lower_bound_met(self) -> bool:
        return self.max_load == self.lower_bound


class _NodeLazyMax:
    def __init__(self, values: Sequence[float]) -> None:
        self.values = list(values)
        self.heap = [(-value, index) for index, value in enumerate(values)]
        heapq.heapify(self.heap)

    def update(self, index: int, value: float) -> None:
        self.values[index] = value
        heapq.heappush(self.heap, (-value, index))

    def maximum(self) -> float:
        while self.heap:
            negative, index = self.heap[0]
            if -negative == self.values[index]:
                return -negative
            heapq.heappop(self.heap)
        return 0.0


class _NodeLazyMin:
    def __init__(self, values: Sequence[float]) -> None:
        self.values = list(values)
        self.heap = [(value, index) for index, value in enumerate(values)]
        heapq.heapify(self.heap)

    def update(self, index: int, value: float) -> None:
        self.values[index] = value
        heapq.heappush(self.heap, (value, index))

    def minimum(self) -> float:
        while self.heap:
            value, index = self.heap[0]
            if value == self.values[index]:
                return value
            heapq.heappop(self.heap)
        return float("inf")


@dataclass(frozen=True, slots=True)
class _NodeTransform:
    original_rows: int
    original_cols: int
    transpose: bool
    reflect_rows: bool
    reflect_cols: bool

    @property
    def rows(self) -> int:
        return self.original_cols if self.transpose else self.original_rows

    @property
    def cols(self) -> int:
        return self.original_rows if self.transpose else self.original_cols

    def forward_coord(self, row: int, col: int) -> tuple[int, int]:
        if self.transpose:
            row, col = col, row
        if self.reflect_rows:
            row = self.rows - 1 - row
        if self.reflect_cols:
            col = self.cols - 1 - col
        return row, col

    def inverse_coord(self, row: int, col: int) -> tuple[int, int]:
        if self.reflect_cols:
            col = self.cols - 1 - col
        if self.reflect_rows:
            row = self.rows - 1 - row
        if self.transpose:
            row, col = col, row
        return row, col

    def forward_node(self, node: int) -> int:
        row, col = divmod(node, self.original_cols)
        row, col = self.forward_coord(row, col)
        return row * self.cols + col

    def inverse_node(self, node: int) -> int:
        row, col = divmod(node, self.cols)
        row, col = self.inverse_coord(row, col)
        return row * self.original_cols + col


class DeterministicNodeFaultPlanner:
    """Arithmetic-only deterministic AllToAll planner for one failed node.

    No LP/MILP/SAT, no graph search, no subset search, no backtracking, and no
    post-hoc repair.  Each demand has strict XY/YX candidates, or a constant
    number of closed-form shortest local bypasses when both strict routes hit
    the failed node.
    """

    def __init__(self, rows: int, cols: int, failed_node: int) -> None:
        if rows <= 1 or cols <= 1:
            raise ValueError("rows and cols must both exceed one")
        if not 0 <= failed_node < rows * cols:
            raise ValueError("failed_node outside mesh")

        self.original_rows = rows
        self.original_cols = cols
        self.original_failed_node = failed_node
        self.transform = self._canonical_transform(rows, cols, failed_node)
        self.rows = self.transform.rows
        self.cols = self.transform.cols
        self.failed_node = self.transform.forward_node(failed_node)

        self.nodes = tuple(n for n in range(self.rows * self.cols) if n != self.failed_node)
        self.node_set = frozenset(self.nodes)
        self.edges = self._build_edges()
        self.edge_index = {edge: i for i, edge in enumerate(self.edges)}
        self.edge_set = frozenset(self.edges)

        self.demands = self._build_demands()
        self.demand_by_key = {d.key: d for d in self.demands}
        self.candidate_edge_indices = {
            demand.key: tuple(
                tuple(self.edge_index[edge] for edge in candidate.edges)
                for candidate in demand.candidates
            )
            for demand in self.demands
        }

        cut_resources = self._analytic_cut_edges()
        corridor_groups = self._corridor_groups()
        lane_resources = self._lane_resources(corridor_groups)
        self.resources = self._prepare_resources(cut_resources + corridor_groups + lane_resources)
        self.resource_edge_indices = tuple(
            tuple(self.edge_index[e] for e in resource.edges) for resource in self.resources
        )
        self.edge_resources = self._edge_resource_indices()
        (
            self.candidate_resource_usage,
            self.demand_min_usage,
            self.resource_totals,
        ) = self._resource_statistics()
        self.lower_bound = max(
            (
                ceil(total / len(resource.edges))
                for total, resource in zip(self.resource_totals, self.resources)
            ),
            default=0,
        )

    # ------------------------- geometry and paths -------------------------

    @staticmethod
    def _canonical_transform(rows: int, cols: int, failed_node: int) -> _NodeTransform:
        row, col = divmod(failed_node, cols)
        corner = row in (0, rows - 1) and col in (0, cols - 1)
        transpose = (not corner) and row in (0, rows - 1)
        if transpose:
            nr, nc = cols, rows
            row, col = col, row
        else:
            nr, nc = rows, cols
        return _NodeTransform(
            rows,
            cols,
            transpose,
            row > (nr - 1) / 2,
            col > (nc - 1) / 2,
        )

    def coord(self, node: int) -> tuple[int, int]:
        return divmod(node, self.cols)

    def node(self, row: int, col: int) -> int:
        return row * self.cols + col

    def _valid(self, row: int, col: int) -> bool:
        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and self.node(row, col) != self.failed_node
        )

    def _build_edges(self) -> tuple[Edge, ...]:
        result: list[Edge] = []
        for node in self.nodes:
            row, col = self.coord(node)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = row + dr, col + dc
                if self._valid(nr, nc):
                    result.append((node, self.node(nr, nc)))
        return tuple(sorted(result))

    def _xy(self, src: int, dst: int) -> tuple[int, ...]:
        sr, sc = self.coord(src)
        dr, dc = self.coord(dst)
        path = [src]
        if sc != dc:
            step = 1 if dc > sc else -1
            path.extend(self.node(sr, c) for c in range(sc + step, dc + step, step))
        if sr != dr:
            step = 1 if dr > sr else -1
            path.extend(self.node(r, dc) for r in range(sr + step, dr + step, step))
        return tuple(path)

    def _yx(self, src: int, dst: int) -> tuple[int, ...]:
        sr, sc = self.coord(src)
        dr, dc = self.coord(dst)
        path = [src]
        if sr != dr:
            step = 1 if dr > sr else -1
            path.extend(self.node(r, sc) for r in range(sr + step, dr + step, step))
        if sc != dc:
            step = 1 if dc > sc else -1
            path.extend(self.node(dr, c) for c in range(sc + step, dc + step, step))
        return tuple(path)

    def _healthy(self, path: Sequence[int]) -> bool:
        return self.failed_node not in path

    def _straight_bounds(self, path: tuple[int, ...], index: int) -> tuple[int, int]:
        prev_node, next_node = path[index - 1], path[index + 1]
        pr, pc = self.coord(prev_node)
        nr, nc = self.coord(next_node)
        horizontal = pr == nr
        left, right = index - 1, index + 1
        while left > 0:
            r0, c0 = self.coord(path[left - 1])
            r1, c1 = self.coord(path[left])
            if (r0 == r1) != horizontal:
                break
            left -= 1
        while right < len(path) - 1:
            r0, c0 = self.coord(path[right])
            r1, c1 = self.coord(path[right + 1])
            if (r0 == r1) != horizontal:
                break
            right += 1
        return left, right

    def _parallel_bypass(
        self,
        path: tuple[int, ...],
        leave_index: int,
        rejoin_index: int,
        offset: int,
    ) -> tuple[int, ...] | None:
        leave = path[leave_index]
        rejoin = path[rejoin_index]
        lr, lc = self.coord(leave)
        rr, rc = self.coord(rejoin)
        middle = [leave]
        if lr == rr:
            if not self._valid(offset, lc):
                return None
            middle.append(self.node(offset, lc))
            step = 1 if rc > lc else -1
            for col in range(lc + step, rc + step, step):
                if not self._valid(offset, col):
                    return None
                middle.append(self.node(offset, col))
            middle.append(rejoin)
        else:
            if not self._valid(lr, offset):
                return None
            middle.append(self.node(lr, offset))
            step = 1 if rr > lr else -1
            for row in range(lr + step, rr + step, step):
                if not self._valid(row, offset):
                    return None
                middle.append(self.node(row, offset))
            middle.append(rejoin)
        candidate = path[:leave_index] + tuple(middle) + path[rejoin_index + 1 :]
        return candidate if self._healthy(candidate) else None

    def _node_bypasses(self, path: tuple[int, ...]) -> list[tuple[int, ...]]:
        if self.failed_node not in path:
            return []
        index = path.index(self.failed_node)
        if index == 0 or index == len(path) - 1:
            return []

        prev_node, next_node = path[index - 1], path[index + 1]
        pr, pc = self.coord(prev_node)
        fr, fc = self.coord(self.failed_node)
        nr, nc = self.coord(next_node)
        result: list[tuple[int, ...]] = []

        if pr != nr and pc != nc:  # failed turn: use the opposite rectangle corner
            cr, cc = pr + nr - fr, pc + nc - fc
            if self._valid(cr, cc):
                corner = self.node(cr, cc)
                candidate = path[: index - 1] + (prev_node, corner, next_node) + path[index + 2 :]
                if self._healthy(candidate):
                    result.append(candidate)
            return result

        left, right = self._straight_bounds(path, index)
        leave_choices = (left, index - 1) if left != index - 1 else (left,)
        rejoin_choices = (index + 1, right) if right != index + 1 else (right,)
        offsets = (fr - 1, fr + 1) if pr == nr else (fc - 1, fc + 1)
        for offset in offsets:
            for leave in leave_choices:
                for rejoin in rejoin_choices:
                    candidate = self._parallel_bypass(path, leave, rejoin, offset)
                    if candidate is not None:
                        result.append(candidate)
        return result

    def _candidates(self, src: int, dst: int) -> tuple[NodePath, ...]:
        xy, yx = self._xy(src, dst), self._yx(src, dst)
        xy_ok, yx_ok = self._healthy(xy), self._healthy(yx)
        if xy == yx and xy_ok:
            return (NodePath.make(xy, "XY/YX"),)
        direct: list[NodePath] = []
        if xy_ok:
            direct.append(NodePath.make(xy, "XY"))
        if yx_ok:
            direct.append(NodePath.make(yx, "YX"))
        if direct:
            return tuple(direct)

        raw: set[tuple[int, ...]] = set()
        for base in dict.fromkeys((xy, yx)):
            raw.update(self._node_bypasses(base))
        if not raw:
            raise RuntimeError(f"no arithmetic bypass for {src}->{dst}")
        shortest = min(len(path) for path in raw)
        return tuple(
            NodePath.make(path, "DETOUR")
            for path in sorted(raw)
            if len(path) == shortest
        )

    def _build_demands(self) -> tuple[NodeDemand, ...]:
        return tuple(
            NodeDemand(src, dst, self._candidates(src, dst))
            for src in self.nodes
            for dst in self.nodes
            if src != dst
        )

    # -------------------------- analytic resources -----------------------

    def _outgoing(self, nodes: frozenset[int]) -> tuple[Edge, ...]:
        return tuple(edge for edge in self.edges if edge[0] in nodes and edge[1] not in nodes)

    def _analytic_cut_edges(self) -> list[tuple[Edge, ...]]:
        sets: set[frozenset[int]] = set()
        for col in range(1, self.cols):
            sets.add(frozenset(n for n in self.nodes if self.coord(n)[1] < col))
        for row in range(1, self.rows):
            sets.add(frozenset(n for n in self.nodes if self.coord(n)[0] < row))

        fr, fc = self.coord(self.failed_node)
        predicates = (
            lambda n: self.coord(n)[1] < fc
            or (self.coord(n)[1] == fc and self.coord(n)[0] < fr),
            lambda n: self.coord(n)[1] < fc
            or (self.coord(n)[1] == fc and self.coord(n)[0] > fr),
            lambda n: self.coord(n)[0] < fr
            or (self.coord(n)[0] == fr and self.coord(n)[1] < fc),
            lambda n: self.coord(n)[0] < fr
            or (self.coord(n)[0] == fr and self.coord(n)[1] > fc),
        )
        for predicate in predicates:
            values = frozenset(n for n in self.nodes if predicate(n))
            if values and values != self.node_set:
                sets.add(values)
        sets |= {self.node_set - values for values in tuple(sets)}
        ordered_sets = tuple(sorted(sets, key=lambda values: (len(values), tuple(values))))
        self.cut_node_sets = ordered_sets
        return [self._outgoing(values) for values in ordered_sets if self._outgoing(values)]

    def _corridor_groups(self) -> list[tuple[Edge, ...]]:
        fr, fc = self.coord(self.failed_node)
        groups: set[tuple[Edge, ...]] = set()

        row_masks = (
            lambda row: row < fr,
            lambda row: row > fr,
            lambda row: row <= fr,
            lambda row: row >= fr,
            lambda row: row != fr,
        )
        for boundary in range(1, self.cols):
            for mask in row_masks:
                right, left = [], []
                for row in range(self.rows):
                    if not mask(row):
                        continue
                    a, b = self.node(row, boundary - 1), self.node(row, boundary)
                    if (a, b) in self.edge_set:
                        right.append((a, b))
                        left.append((b, a))
                if right:
                    groups.add(tuple(right))
                    groups.add(tuple(left))

        col_masks = (
            lambda col: col < fc,
            lambda col: col > fc,
            lambda col: col <= fc,
            lambda col: col >= fc,
            lambda col: col != fc,
        )
        for boundary in range(1, self.rows):
            for mask in col_masks:
                down, up = [], []
                for col in range(self.cols):
                    if not mask(col):
                        continue
                    a, b = self.node(boundary - 1, col), self.node(boundary, col)
                    if (a, b) in self.edge_set:
                        down.append((a, b))
                        up.append((b, a))
                if down:
                    groups.add(tuple(down))
                    groups.add(tuple(up))
        return sorted(groups, key=lambda edges: (len(edges), edges))

    def _lane_resources(self, groups: Sequence[tuple[Edge, ...]]) -> list[tuple[Edge, ...]]:
        """Closed-form Hall resources: every contiguous interval of lanes."""
        result: set[tuple[Edge, ...]] = set()
        for lanes in groups:
            size = len(lanes)
            for begin in range(size):
                for end in range(begin + 1, size + 1):
                    result.add(lanes[begin:end])
        return sorted(result, key=lambda edges: (len(edges), edges))

    def _prepare_resources(
        self, raw_resources: Sequence[tuple[Edge, ...]]
    ) -> tuple[NodeCapacityResource, ...]:
        unique = {
            tuple(sorted(set(edges)))
            for edges in raw_resources
            if edges
        }
        return tuple(NodeCapacityResource(edges) for edges in sorted(unique, key=lambda x: (len(x), x)))

    def _edge_resource_indices(self) -> tuple[tuple[int, ...], ...]:
        mapping: list[list[int]] = [[] for _ in self.edges]
        for resource_index, resource_edges in enumerate(self.resource_edge_indices):
            for edge_index in resource_edges:
                mapping[edge_index].append(resource_index)
        return tuple(tuple(values) for values in mapping)

    def _resource_statistics(self):
        candidate_usage: dict[DemandKey, tuple[tuple[tuple[int, int], ...], ...]] = {}
        demand_min: dict[DemandKey, tuple[tuple[int, int], ...]] = {}
        totals = [0] * len(self.resources)

        for demand in self.demands:
            option_maps: list[dict[int, int]] = []
            for edge_indices in self.candidate_edge_indices[demand.key]:
                counts: dict[int, int] = {}
                for edge_index in edge_indices:
                    for resource_index in self.edge_resources[edge_index]:
                        counts[resource_index] = counts.get(resource_index, 0) + 1
                option_maps.append(counts)

            if len(option_maps) == 1:
                minimums = tuple(sorted(option_maps[0].items()))
            elif len(option_maps) == 2:
                left, right = option_maps
                minimums = tuple(
                    sorted(
                        (resource_index, min(value, right[resource_index]))
                        for resource_index, value in left.items()
                        if resource_index in right
                    )
                )
            else:
                common = set(option_maps[0])
                for option in option_maps[1:]:
                    common.intersection_update(option)
                minimums = tuple(
                    sorted(
                        (
                            resource_index,
                            min(option[resource_index] for option in option_maps),
                        )
                        for resource_index in common
                    )
                )

            for resource_index, value in minimums:
                totals[resource_index] += value
            demand_min[demand.key] = minimums
            candidate_usage[demand.key] = tuple(
                tuple(sorted(option.items())) for option in option_maps
            )

        # Resources with no mandatory template demand cannot tighten the bound.
        kept = [i for i, total in enumerate(totals) if total]
        remap = {old: new for new, old in enumerate(kept)}
        self.resources = tuple(self.resources[i] for i in kept)
        candidate_usage = {
            key: tuple(
                tuple((remap[i], value) for i, value in option if i in remap)
                for option in options
            )
            for key, options in candidate_usage.items()
        }
        demand_min = {
            key: tuple((remap[i], value) for i, value in values if i in remap)
            for key, values in demand_min.items()
        }
        totals = tuple(totals[i] for i in kept)
        return candidate_usage, demand_min, totals

    # ------------------------------- solve -------------------------------

    def _priority_nodes(self) -> frozenset[int]:
        fr, fc = self.coord(self.failed_node)
        return frozenset(
            node for node in self.nodes
            if self.coord(node)[0] == fr or self.coord(node)[1] == fc
        )

    def _order(self) -> tuple[DemandKey, ...]:
        priority = self._priority_nodes()
        cut_pressure = []
        for nodes in self.cut_node_sets:
            outgoing = self._outgoing(nodes)
            cut_pressure.append(
                len(nodes) * (len(self.nodes) - len(nodes)) / len(outgoing)
                if outgoing else 0.0
            )

        def key(demand: NodeDemand) -> tuple:
            sr, sc = self.coord(demand.src)
            dr, dc = self.coord(demand.dst)
            unique_line = (
                (sr == dr or sc == dc)
                and len(demand.candidates) == 1
                and demand.candidates[0].kind == "XY/YX"
            )
            stage = 0 if unique_line else 1 if demand.src in priority else 2
            corner = (
                self.coord(self.failed_node)[0] in (0, self.rows - 1)
                and self.coord(self.failed_node)[1] in (0, self.cols - 1)
            )
            dst_priority = 0 if (corner and demand.dst in priority) else 1
            pressure = max(
                (
                    cut_pressure[i]
                    for i, nodes in enumerate(self.cut_node_sets)
                    if demand.src in nodes and demand.dst not in nodes
                ),
                default=0.0,
            )
            distance = abs(sr - dr) + abs(sc - dc)
            return (
                stage,
                *( (dst_priority,) if corner else () ),
                len(demand.candidates),
                -pressure,
                -distance,
                demand.src,
                demand.dst,
            )

        return tuple(d.key for d in sorted(self.demands, key=key))

    def solve(self) -> NodePlan:
        target = self.lower_bound
        fr, fc = self.coord(self.failed_node)
        diagonal_relaxation = (
            self.rows == self.cols
            and 0 < fr < self.rows - 1
            and fr == fc
        )
        edge_count = len(self.edges)
        resource_count = len(self.resources)
        loads = [0] * edge_count
        mandatory = [0] * edge_count
        expected = [0.0] * edge_count
        resource_load = [0] * resource_count
        remaining_resource = list(self.resource_totals)
        common_edges: dict[DemandKey, tuple[int, ...]] = {}

        for demand in self.demands:
            options = self.candidate_edge_indices[demand.key]
            common = set(options[0])
            for edge_indices in options[1:]:
                common.intersection_update(edge_indices)
            indices = tuple(common)
            common_edges[demand.key] = indices
            for edge_index in indices:
                mandatory[edge_index] += 1
            weight = 1.0 / len(options)
            for edge_indices in options:
                for edge_index in edge_indices:
                    expected[edge_index] += weight

        expected_peak = _NodeLazyMax(expected)
        mandatory_peak = _NodeLazyMax([float(value) for value in mandatory])
        resource_slack = _NodeLazyMin([
            target * len(resource.edges) - remaining_resource[i]
            for i, resource in enumerate(self.resources)
        ])
        selected: dict[DemandKey, NodePath] = {}

        for key in self._order():
            demand = self.demand_by_key[key]
            for edge_index in common_edges[key]:
                mandatory[edge_index] -= 1
                mandatory_peak.update(edge_index, loads[edge_index] + mandatory[edge_index])

            options = self.candidate_edge_indices[key]
            weight = 1.0 / len(options)
            changed_edges: set[int] = set()
            for edge_indices in options:
                for edge_index in edge_indices:
                    expected[edge_index] -= weight
                    changed_edges.add(edge_index)
            for edge_index in changed_edges:
                expected_peak.update(edge_index, loads[edge_index] + expected[edge_index])

            for resource_index, minimum in self.demand_min_usage[key]:
                remaining_resource[resource_index] -= minimum
                resource_slack.update(
                    resource_index,
                    target * len(self.resources[resource_index].edges)
                    - resource_load[resource_index]
                    - remaining_resource[resource_index],
                )

            baseline_expected = expected_peak.maximum()
            baseline_mandatory = mandatory_peak.maximum()
            baseline_slack = resource_slack.minimum()
            evaluated = []

            for candidate_index, candidate in enumerate(demand.candidates):
                edge_indices = options[candidate_index]
                edge_overflow = max(
                    (loads[i] + 1 - target for i in edge_indices), default=0
                )
                projected_mandatory = max(
                    baseline_mandatory,
                    max((loads[i] + mandatory[i] + 1 for i in edge_indices), default=0),
                )
                mandatory_overflow = projected_mandatory - target

                usage = self.candidate_resource_usage[key][candidate_index]
                projected_slack = baseline_slack
                for resource_index, count in usage:
                    projected_slack = min(
                        projected_slack,
                        resource_slack.values[resource_index] - count,
                    )
                resource_overflow = -projected_slack

                projected_peak = max(
                    baseline_expected,
                    max((loads[i] + expected[i] + 1.0 for i in edge_indices), default=0.0),
                )
                path_pressure = sum(
                    ((loads[i] + expected[i] + 1.0) / max(1, target)) ** 8
                    for i in edge_indices
                )
                actual_peak = max((loads[i] + 1 for i in edge_indices), default=0)
                sr, sc = self.coord(demand.src)
                dr, dc = self.coord(demand.dst)
                prefer_xy = ((sr + sc + dr + dc) & 1) == 0
                if candidate.kind == "XY":
                    parity = 0 if prefer_xy else 1
                elif candidate.kind == "YX":
                    parity = 0 if not prefer_xy else 1
                else:
                    parity = (demand.src + demand.dst + candidate_index) & 1

                score = (
                    max(0, edge_overflow),
                    max(0, mandatory_overflow),
                    max(0, resource_overflow),
                    *( () if diagonal_relaxation else (projected_mandatory,) ),
                    projected_peak,
                    path_pressure,
                    -projected_slack,
                    actual_peak,
                    candidate.hops,
                    parity,
                    candidate.nodes,
                )
                evaluated.append((score, candidate, edge_indices, usage))

            _, chosen, edge_indices, usage = min(evaluated, key=lambda item: item[0])
            selected[key] = chosen
            for edge_index in edge_indices:
                loads[edge_index] += 1
                expected_peak.update(edge_index, loads[edge_index] + expected[edge_index])
                mandatory_peak.update(edge_index, loads[edge_index] + mandatory[edge_index])
            for resource_index, count in usage:
                resource_load[resource_index] += count
                resource_slack.update(
                    resource_index,
                    target * len(self.resources[resource_index].edges)
                    - resource_load[resource_index]
                    - remaining_resource[resource_index],
                )

        # Map canonical coordinates back to the caller's mesh.
        mapped: dict[DemandKey, NodePath] = {}
        mapped_loads: dict[Edge, int] = {}
        for (src, dst), path in selected.items():
            original_src = self.transform.inverse_node(src)
            original_dst = self.transform.inverse_node(dst)
            kind = path.kind
            if self.transform.transpose:
                if kind == "XY":
                    kind = "YX"
                elif kind == "YX":
                    kind = "XY"
            original_nodes = tuple(self.transform.inverse_node(node) for node in path.nodes)
            mapped[(original_src, original_dst)] = NodePath.make(original_nodes, kind)
        for edge, load in zip(self.edges, loads):
            u, v = edge
            mapped_loads[(self.transform.inverse_node(u), self.transform.inverse_node(v))] = load

        max_load = max(loads, default=0)
        return NodePlan(
            lower_bound=target,
            max_load=max_load,
            selected=mapped,
            edge_loads=mapped_loads,
            kinds=dict(Counter(path.kind for path in mapped.values())),
        )


# -------------------------- unified public model --------------------------

@dataclass(frozen=True, slots=True)
class RoutePath:
    nodes: tuple[int, ...]
    kind: str
    edges: tuple[Edge, ...]

    @classmethod
    def make(cls, nodes: Sequence[int], kind: str) -> "RoutePath":
        values = tuple(nodes)
        return cls(values, kind, tuple(zip(values, values[1:])))

    @property
    def hops(self) -> int:
        return len(self.edges)


@dataclass(slots=True)
class RoutingPlan:
    rows: int
    cols: int
    mode: str
    failed_node: int | None
    failed_link: tuple[int, int] | None
    lower_bound: int
    max_load: int
    selected: dict[DemandKey, RoutePath]
    edge_loads: dict[Edge, int]
    kinds: dict[str, int]

    @property
    def lower_bound_met(self) -> bool:
        return self.max_load == self.lower_bound


@dataclass(frozen=True, slots=True)
class HopTask:
    task_id: int
    packet: DemandKey
    hop_index: int
    edge: Edge
    slot: int
    dependencies: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class HopSchedule:
    makespan: int
    congestion: int
    dilation: int
    tasks: tuple[HopTask, ...]
    packet_tasks: Mapping[DemandKey, tuple[int, ...]]

    @property
    def optimal_for_fixed_paths(self) -> bool:
        return self.makespan == max(self.congestion, self.dilation)


@dataclass(frozen=True, slots=True)
class IntegratedResult:
    plan: RoutingPlan
    schedule: HopSchedule

    @property
    def schedule_lower_bound_met(self) -> bool:
        return self.schedule.optimal_for_fixed_paths


def _validate_fault_arguments(
    rows: int,
    cols: int,
    failed_node: int | None,
    failed_link: tuple[int, int] | None,
) -> tuple[int | None, tuple[int, int] | None]:
    if rows <= 1 or cols <= 1:
        raise ValueError("rows and cols must both exceed one")
    if failed_node is not None and failed_link is not None:
        raise ValueError("choose failed_node or failed_link, not both")
    node_count = rows * cols
    if failed_node is not None and not 0 <= failed_node < node_count:
        raise ValueError("failed_node outside mesh")
    normalized_link = None
    if failed_link is not None:
        if len(failed_link) != 2:
            raise ValueError("failed_link must contain exactly two node IDs")
        u, v = failed_link
        if not (0 <= u < node_count and 0 <= v < node_count):
            raise ValueError("failed_link endpoint outside mesh")
        ur, uc = divmod(u, cols)
        vr, vc = divmod(v, cols)
        if abs(ur - vr) + abs(uc - vc) != 1:
            raise ValueError("failed_link endpoints must be physical mesh neighbors")
        normalized_link = tuple(sorted((u, v)))
    return failed_node, normalized_link


def _convert_plan(
    rows: int,
    cols: int,
    mode: str,
    failed_node: int | None,
    failed_link: tuple[int, int] | None,
    source_plan: Any,
) -> RoutingPlan:
    selected = {
        key: RoutePath.make(path.nodes, path.kind)
        for key, path in source_plan.selected.items()
    }
    return RoutingPlan(
        rows=rows,
        cols=cols,
        mode=mode,
        failed_node=failed_node,
        failed_link=failed_link,
        lower_bound=source_plan.lower_bound,
        max_load=source_plan.max_load,
        selected=selected,
        edge_loads=dict(source_plan.edge_loads),
        kinds=dict(Counter(path.kind for path in selected.values())),
    )


def _generate_healthy_xy_routes(rows: int, cols: int) -> RoutingPlan:
    """Build the fault-free rule: one strict XY route per ordered pair."""
    selected: dict[DemandKey, RoutePath] = {}
    edge_loads: Counter[Edge] = Counter()
    participants = rows * cols

    for src in range(participants):
        src_row, src_col = divmod(src, cols)
        for dst in range(participants):
            if src == dst:
                continue
            dst_row, dst_col = divmod(dst, cols)
            nodes = [src]
            row, col = src_row, src_col
            while col != dst_col:
                col += 1 if dst_col > col else -1
                nodes.append(row * cols + col)
            while row != dst_row:
                row += 1 if dst_row > row else -1
                nodes.append(row * cols + col)

            path = RoutePath.make(nodes, "XY")
            selected[(src, dst)] = path
            edge_loads.update(path.edges)

    horizontal_bound = max(
        (
            rows * left_cols * (cols - left_cols)
            for left_cols in range(1, cols)
        ),
        default=0,
    )
    vertical_bound = max(
        (
            cols * top_rows * (rows - top_rows)
            for top_rows in range(1, rows)
        ),
        default=0,
    )
    lower_bound = max(horizontal_bound, vertical_bound)
    return RoutingPlan(
        rows=rows,
        cols=cols,
        mode="none",
        failed_node=None,
        failed_link=None,
        lower_bound=lower_bound,
        max_load=max(edge_loads.values(), default=0),
        selected=selected,
        edge_loads=dict(edge_loads),
        kinds={"XY": len(selected)},
    )


def generate_routes(
    rows: int,
    cols: int,
    *,
    failed_node: int | None = None,
    failed_link: tuple[int, int] | None = None,
) -> RoutingPlan:
    """Generate routes for no fault, one node fault, or one undirected link fault."""
    failed_node, failed_link = _validate_fault_arguments(
        rows, cols, failed_node, failed_link
    )
    if failed_node is not None:
        source = DeterministicNodeFaultPlanner(rows, cols, failed_node).solve()
        return _convert_plan(rows, cols, "node", failed_node, None, source)

    if failed_link is None:
        return _generate_healthy_xy_routes(rows, cols)

    source = DeterministicLinkFaultPlanner(
        rows,
        cols,
        failed_link=failed_link,
    ).solve()
    return _convert_plan(rows, cols, "link", None, failed_link, source)


# ----------------------------- per-hop scheduler -----------------------------

def schedule_per_hop(selected: Mapping[DemandKey, RoutePath]) -> HopSchedule:
    """Deterministic, work-conserving store-and-forward scheduler.

    Assumptions:
      * one unit-duration transmission per directed link per slot;
      * opposite link directions are independent;
      * packets advance at most one hop per slot;
      * unlimited intermediate buffering;
      * no separate node-port constraint.

    Per-link arbitration order:
      1. more remaining hops first;
      2. earlier ready time;
      3. source and destination IDs;
      4. stable packet index.
    """
    packet_items = sorted(selected.items())
    packet_count = len(packet_items)
    paths = [path.edges for _, path in packet_items]

    edge_load: dict[Edge, int] = defaultdict(int)
    for edges in paths:
        for edge in edges:
            edge_load[edge] += 1
    congestion = max(edge_load.values(), default=0)
    dilation = max((len(edges) for edges in paths), default=0)

    arrivals: dict[int, list[int]] = defaultdict(list)
    for packet_index in range(packet_count):
        arrivals[0].append(packet_index)

    next_hop = [0] * packet_count
    ready_time = [0] * packet_count
    link_queues: dict[Edge, list[tuple[tuple[int, ...], int]]] = defaultdict(list)
    active_links: set[Edge] = set()

    previous_packet_task: list[int | None] = [None] * packet_count
    previous_link_task: dict[Edge, int] = {}
    packet_task_ids: list[list[int]] = [[] for _ in range(packet_count)]
    tasks: list[HopTask] = []

    completed = 0
    slot = 0
    while completed < packet_count:
        for packet_index in arrivals.pop(slot, ()):
            hop_index = next_hop[packet_index]
            edges = paths[packet_index]
            if hop_index >= len(edges):
                completed += 1
                continue
            edge = edges[hop_index]
            remaining_hops = len(edges) - hop_index
            src, dst = packet_items[packet_index][0]
            priority = (
                -remaining_hops,
                ready_time[packet_index],
                src,
                dst,
                packet_index,
            )
            heapq.heappush(link_queues[edge], (priority, packet_index))
            active_links.add(edge)

        for edge in sorted(active_links):
            queue = link_queues[edge]
            if not queue:
                continue
            _, packet_index = heapq.heappop(queue)
            demand, _ = packet_items[packet_index]
            hop_index = next_hop[packet_index]

            deps: list[int] = []
            packet_tail = previous_packet_task[packet_index]
            link_tail = previous_link_task.get(edge)
            if packet_tail is not None:
                deps.append(packet_tail)
            if link_tail is not None and link_tail != packet_tail:
                deps.append(link_tail)

            task_id = len(tasks)
            tasks.append(HopTask(task_id, demand, hop_index, edge, slot, tuple(deps)))
            packet_task_ids[packet_index].append(task_id)
            previous_packet_task[packet_index] = task_id
            previous_link_task[edge] = task_id

            next_hop[packet_index] += 1
            if next_hop[packet_index] == len(paths[packet_index]):
                completed += 1
            else:
                ready_time[packet_index] = slot + 1
                arrivals[slot + 1].append(packet_index)

        active_links = {edge for edge in active_links if link_queues[edge]}
        slot += 1

    return HopSchedule(
        makespan=slot,
        congestion=congestion,
        dilation=dilation,
        tasks=tuple(tasks),
        packet_tasks={
            demand: tuple(packet_task_ids[i])
            for i, (demand, _) in enumerate(packet_items)
        },
    )


def schedule_plan(plan: RoutingPlan) -> HopSchedule:
    return schedule_per_hop(plan.selected)


# ------------------------------- validation --------------------------------

def validate_plan(plan: RoutingPlan) -> None:
    rows, cols = plan.rows, plan.cols
    all_nodes = set(range(rows * cols))
    healthy_nodes = all_nodes - ({plan.failed_node} if plan.failed_node is not None else set())
    expected_keys = {(s, d) for s in healthy_nodes for d in healthy_nodes if s != d}
    if set(plan.selected) != expected_keys:
        raise ValueError("route set does not cover exactly all healthy ordered pairs")

    failed_link = plan.failed_link
    recomputed: dict[Edge, int] = defaultdict(int)
    for (src, dst), path in plan.selected.items():
        if not path.nodes or path.nodes[0] != src or path.nodes[-1] != dst:
            raise ValueError(f"bad path endpoints for {src}->{dst}")
        if plan.failed_node is not None and plan.failed_node in path.nodes:
            raise ValueError(f"path {src}->{dst} uses failed node")
        for u, v in path.edges:
            ur, uc = divmod(u, cols)
            vr, vc = divmod(v, cols)
            if abs(ur - vr) + abs(uc - vc) != 1:
                raise ValueError(f"non-neighbor hop {u}->{v}")
            if failed_link is not None and tuple(sorted((u, v))) == failed_link:
                raise ValueError(f"path {src}->{dst} uses failed link {failed_link}")
            recomputed[(u, v)] += 1

    normalized_recorded = {edge: load for edge, load in plan.edge_loads.items() if load}
    if dict(recomputed) != normalized_recorded:
        raise ValueError("edge_loads do not match selected paths")
    if max(recomputed.values(), default=0) != plan.max_load:
        raise ValueError("max_load does not match selected paths")


def validate_schedule(plan: RoutingPlan, schedule: HopSchedule) -> None:
    task_by_id = {task.task_id: task for task in schedule.tasks}
    if len(task_by_id) != len(schedule.tasks):
        raise ValueError("duplicate hop task ID")

    occupied: set[tuple[int, Edge]] = set()
    link_sequence: dict[Edge, list[HopTask]] = defaultdict(list)
    total_expected_hops = 0

    for demand, path in plan.selected.items():
        ids = schedule.packet_tasks.get(demand)
        if ids is None or len(ids) != path.hops:
            raise ValueError(f"missing or malformed packet schedule for {demand}")
        total_expected_hops += path.hops
        previous: HopTask | None = None
        for hop_index, task_id in enumerate(ids):
            task = task_by_id[task_id]
            if task.packet != demand or task.hop_index != hop_index:
                raise ValueError(f"bad packet hop metadata for {demand}")
            if task.edge != path.edges[hop_index]:
                raise ValueError(f"scheduled edge does not match route for {demand}")
            if previous is not None:
                if previous.task_id not in task.dependencies:
                    raise ValueError("missing previous-packet-hop dependency")
                if task.slot <= previous.slot:
                    raise ValueError("packet advances without one-slot store-and-forward delay")
            previous = task
            key = (task.slot, task.edge)
            if key in occupied:
                raise ValueError(f"directed-link conflict at slot {task.slot}: {task.edge}")
            occupied.add(key)
            link_sequence[task.edge].append(task)

    if total_expected_hops != len(schedule.tasks):
        raise ValueError("schedule contains missing or extra hop tasks")

    for edge, tasks in link_sequence.items():
        tasks.sort(key=lambda task: task.slot)
        for previous, current in zip(tasks, tasks[1:]):
            if previous.task_id not in current.dependencies:
                raise ValueError(f"missing previous-link dependency on {edge}")
            if current.slot <= previous.slot:
                raise ValueError(f"non-increasing link schedule on {edge}")

    for task in schedule.tasks:
        for dep_id in task.dependencies:
            dep = task_by_id.get(dep_id)
            if dep is None or dep.slot >= task.slot:
                raise ValueError("dependency does not point to an earlier slot")

    congestion = max(plan.edge_loads.values(), default=0)
    dilation = max((path.hops for path in plan.selected.values()), default=0)
    makespan = max((task.slot for task in schedule.tasks), default=-1) + 1
    if congestion != schedule.congestion:
        raise ValueError("schedule congestion mismatch")
    if dilation != schedule.dilation:
        raise ValueError("schedule dilation mismatch")
    if makespan != schedule.makespan:
        raise ValueError("schedule makespan mismatch")


def plan_and_schedule(
    rows: int,
    cols: int,
    *,
    failed_node: int | None = None,
    failed_link: tuple[int, int] | None = None,
    validate: bool = True,
) -> IntegratedResult:
    plan = generate_routes(
        rows,
        cols,
        failed_node=failed_node,
        failed_link=failed_link,
    )
    schedule = schedule_plan(plan)
    result = IntegratedResult(plan, schedule)
    if validate:
        validate_plan(plan)
        validate_schedule(plan, schedule)
    return result


# --------------------------- backend/taskgraph adapter ----------------------
T = TypeVar("T")

def emit_schedule(
    schedule: HopSchedule,
    emit_hop: Callable[[HopTask, tuple[T, ...]], T],
) -> dict[int, T]:
    """Emit scheduled hops to any task graph backend.

    `emit_hop(task, backend_dependencies)` must create one backend task and
    return its backend task identifier.  The returned dictionary maps abstract
    HopTask IDs to backend task IDs.
    """
    emitted: dict[int, T] = {}
    for task in schedule.tasks:
        backend_deps = tuple(emitted[dep] for dep in task.dependencies)
        emitted[task.task_id] = emit_hop(task, backend_deps)
    return emitted


# ---------------------------- current AllToAll API ---------------------------

def _mesh_fault_arguments(
    mesh: Mesh2D,
) -> tuple[int | None, tuple[int, int] | None]:
    """Translate the common mesh fault model into Key's arithmetic model."""
    validate_single_fault(mesh)
    if mesh.failed_nodes:
        if len(mesh.failed_nodes) != 1:
            raise UnsupportedTopologyError(
                "Key supports exactly one failed node"
            )
        return next(iter(mesh.failed_nodes)), None

    failed_links = independent_failed_edges(mesh)
    if failed_links:
        if len(failed_links) != 1:
            raise UnsupportedTopologyError(
                "Key supports exactly one failed physical link"
            )
        return None, next(iter(failed_links))
    return None, None


def build_key_fault_schedule(mesh: Mesh2D) -> IntegratedResult:
    """Build and validate Key's schedule for one node or physical-link fault."""
    failed_node, failed_link = _mesh_fault_arguments(mesh)
    if failed_node is None and failed_link is None:
        raise UnsupportedTopologyError(
            "build_key_fault_schedule requires one failed node or link"
        )

    result = plan_and_schedule(
        mesh.rows,
        mesh.cols,
        failed_node=failed_node,
        failed_link=failed_link,
        validate=True,
    )

    for path in result.plan.selected.values():
        for edge in path.edges:
            if mesh.get_link(*edge) is None:
                raise AssertionError(f"Key route uses failed edge {edge}")
    return result


def _healthy_xy_graph(
    mesh: Mesh2D,
    pair_bits: int,
) -> TaskGraph:
    """Emit ordinary implicit-XY P2Ps for a fault-free mesh."""
    graph = TaskGraph(mesh)
    pairs = sorted(
        (
            (
                -mesh.manhattan_distance_by_idx(src, dst),
                src,
                dst,
            )
            for src in alive_nodes(mesh)
            for dst in alive_nodes(mesh)
            if src != dst
        )
    )
    for negative_distance, src, dst in pairs:
        graph.p2p(
            src,
            dst,
            pair_bits,
            routing="xy",
            bypass=True,
            order=0,
            deps=(),
            name=(
                f"key_xy_s{src}_d{dst}_"
                f"distance{-negative_distance}"
            ),
        )
    return graph


def alltoall_key(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """Build a healthy-XY or single-fault Key AllToAll task graph."""
    participants = len(alive_nodes(mesh))
    if participants <= 0:
        raise ValueError("Key AllToAll requires a surviving participant")
    pair_bits = alltoall_pair_bits(data_bits, participants)
    failed_node, failed_link = _mesh_fault_arguments(mesh)

    if failed_node is None and failed_link is None:
        graph = _healthy_xy_graph(mesh, pair_bits)
        if verbose:
            max_distance = max(
                (
                    mesh.manhattan_distance_by_idx(task.src, task.dst)
                    for task in graph.tasks
                ),
                default=0,
            )
            print(
                f"  key: mode=healthy-xy, pairs={len(graph.tasks)}/"
                f"{participants * (participants - 1)}, "
                f"pair={pair_bits} bits, max_distance={max_distance}, "
                "implicit-XY"
            )
        return graph

    result = build_key_fault_schedule(mesh)
    graph = TaskGraph(mesh)

    def emit_hop(
        task: HopTask,
        backend_dependencies: tuple[int, ...],
    ) -> int:
        src, dst = task.edge
        return graph.p2p(
            src,
            dst,
            pair_bits,
            path=[task.edge],
            routing="xy",
            bypass=False,
            deps=backend_dependencies,
            order=task.slot,
            start_cycle=0,
            name=(
                f"key_s{task.packet[0]}_d{task.packet[1]}_"
                f"hop{task.hop_index}_{src}to{dst}_slot{task.slot}"
            ),
        )

    emit_schedule(result.schedule, emit_hop)
    if verbose:
        fixed_path_bound = max(
            result.schedule.congestion,
            result.schedule.dilation,
        )
        print(
            f"  key: mode={result.plan.mode}, "
            f"pairs={len(result.plan.selected)}/"
            f"{participants * (participants - 1)}, "
            f"pair={pair_bits} bits, tasks={len(graph.tasks)}, "
            f"route_bound={result.plan.lower_bound}, "
            f"max_load={result.plan.max_load}, "
            f"route_gap={result.plan.max_load - result.plan.lower_bound}, "
            f"slots={result.schedule.makespan}, "
            f"fixed_path_bound={fixed_path_bound}, "
            f"schedule_gap={result.schedule.makespan - fixed_path_bound}, "
            f"dilation={result.schedule.dilation}, "
            f"kinds={dict(sorted(result.plan.kinds.items()))}"
        )
    return graph


# ---------------------------------- CSV ------------------------------------
def write_paths_csv(filename: str | FilePath, plan: RoutingPlan) -> None:
    with open(filename, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("src", "dst", "kind", "hops", "nodes"))
        for (src, dst), path in sorted(plan.selected.items()):
            writer.writerow((src, dst, path.kind, path.hops, "-".join(map(str, path.nodes))))


def write_schedule_csv(filename: str | FilePath, schedule: HopSchedule) -> None:
    with open(filename, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "task_id", "slot", "packet_src", "packet_dst", "hop_index",
            "edge_src", "edge_dst", "dependencies",
        ))
        for task in schedule.tasks:
            writer.writerow((
                task.task_id,
                task.slot,
                task.packet[0],
                task.packet[1],
                task.hop_index,
                task.edge[0],
                task.edge[1],
                "|".join(map(str, task.dependencies)),
            ))


def print_summary(result: IntegratedResult) -> None:
    plan, schedule = result.plan, result.schedule
    fault = (
        f"node={plan.failed_node}" if plan.failed_node is not None
        else f"link={plan.failed_link}" if plan.failed_link is not None
        else "none"
    )
    print(f"mesh={plan.rows}x{plan.cols} mode={plan.mode} fault={fault}")
    print(
        f"routes: demands={len(plan.selected)} lower_bound={plan.lower_bound} "
        f"max_load={plan.max_load} lower_bound_met={plan.lower_bound_met}"
    )
    print(
        f"schedule: hop_tasks={len(schedule.tasks)} congestion={schedule.congestion} "
        f"dilation={schedule.dilation} makespan={schedule.makespan} "
        f"fixed_path_lower_bound_met={schedule.optimal_for_fixed_paths}"
    )
    print(f"path_kinds={plan.kinds}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic fault-aware All-to-All routing and per-hop scheduling"
    )
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--cols", type=int, required=True)
    faults = parser.add_mutually_exclusive_group()
    faults.add_argument("--failed-node", type=int)
    faults.add_argument("--failed-link", type=int, nargs=2, metavar=("U", "V"))
    parser.add_argument("--paths-csv")
    parser.add_argument("--schedule-csv")
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--print-paths", action="store_true")
    parser.add_argument("--print-schedule", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    failed_link = tuple(args.failed_link) if args.failed_link is not None else None
    result = plan_and_schedule(
        args.rows,
        args.cols,
        failed_node=args.failed_node,
        failed_link=failed_link,
        validate=not args.no_validate,
    )
    print_summary(result)
    if args.paths_csv:
        write_paths_csv(args.paths_csv, result.plan)
        print(f"wrote paths: {args.paths_csv}")
    if args.schedule_csv:
        write_schedule_csv(args.schedule_csv, result.schedule)
        print(f"wrote schedule: {args.schedule_csv}")
    if args.print_paths:
        for demand, path in sorted(result.plan.selected.items()):
            print(f"{demand[0]}->{demand[1]} {path.kind}: {'->'.join(map(str, path.nodes))}")
    if args.print_schedule:
        for task in result.schedule.tasks:
            print(
                f"slot={task.slot} task={task.task_id} packet={task.packet[0]}->{task.packet[1]} "
                f"hop={task.hop_index} edge={task.edge[0]}->{task.edge[1]} deps={task.dependencies}"
            )


if __name__ == "__main__":
    main()


__all__ = [
    "HopSchedule",
    "HopTask",
    "IntegratedResult",
    "RoutePath",
    "RoutingPlan",
    "alltoall_key",
    "build_key_fault_schedule",
    "emit_schedule",
    "generate_routes",
    "plan_and_schedule",
    "schedule_per_hop",
    "validate_plan",
    "validate_schedule",
]
