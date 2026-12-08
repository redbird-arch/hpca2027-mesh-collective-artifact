"""BALD backtracking refinement (BusyBarn artifact ``net.iter_worse_tasks``).

After the greedy load-and-distance allocation, the reference implementation
runs ``total_iterations`` rounds. Each round backtracks ``k`` tasks whose
routes use a currently maximum-loaded link (``k`` follows a cosine schedule
from ``ceil(sqrt(N))`` down to 2), re-routes only those tasks with the
load-heavy weights ``alpha=1, beta=100, gamma=1``, and accepts the new state
only if the maximum link metric decreases or, at equal maximum, fewer links
sit at that maximum. Rejected and unchanged tasks enter a tabu deque of length
``ceil(sqrt(N))``.

This module holds the parts shared by the AllGather (multicast tree) and
AllToAll(V) (destination-specific path) allocators: a deterministic 64-bit
xorshift* generator (seed 123, as in the reference), the cosine schedule, and
the iteration loop. The native library ``build/libbald_backtrack`` implements
the same generator and loop so Python and C produce identical routes.

Deviations from the reference, recorded explicitly:
* Python's ``random`` is replaced by xorshift64* so C can reproduce it.
* The reference's 10% branch draws the link from ``tabu_candidate_list``,
  which holds task tags, not links, and therefore never matches a route; here
  the 10% branch draws a uniformly random live directed link.
* A round that cannot find ``k`` backtrackable tasks stops after a bounded
  number of attempts instead of looping forever.
* For weighted AllToAllV the acceptance metric is link bits; for uniform
  workloads it is the reference's link count.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Callable, Dict, Hashable, List, Sequence, Tuple

MASK = (1 << 64) - 1
MULT = 2685821657736338717
DEFAULT_SEED = 123
LinkKey = Tuple[int, int]


class Xorshift64Star:
    """xorshift64* with the same update in Python and C."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.state = (seed & MASK) or 1

    def next(self) -> int:
        x = self.state
        x ^= x >> 12
        x ^= (x << 25) & MASK
        x ^= x >> 27
        self.state = x
        return (x * MULT) & MASK

    def random(self) -> float:
        return (self.next() >> 11) / float(1 << 53)

    def choice(self, sequence: Sequence):
        return sequence[self.next() % len(sequence)]

    def shuffle(self, items: list) -> None:
        for index in range(len(items) - 1, 0, -1):
            other = self.next() % (index + 1)
            items[index], items[other] = items[other], items[index]


def smooth_transition(first: int, last: int, count: int) -> List[int]:
    """Cosine-eased integer schedule from ``first`` to ``last``."""
    result = []
    for index in range(count):
        t = index / (count - 1) if count > 1 else 1.0
        value = first + (last - first) * (1 - math.cos(math.pi * t)) / 2
        result.append(int(round(value)))
    return result


class BacktrackAdapter:
    """Interface the two BALD allocators implement for the shared loop."""

    link_order: Sequence[LinkKey]  # canonical directed-link order

    def metric(self) -> Dict[LinkKey, float]:
        raise NotImplementedError

    def tags(self) -> List[Hashable]:
        raise NotImplementedError

    def uses(self, tag: Hashable, link: LinkKey) -> bool:
        raise NotImplementedError

    def is_fixed(self, tag: Hashable) -> bool:
        return False

    def remove(self, tag: Hashable) -> None:
        raise NotImplementedError

    def reroute(self, tags: Sequence[Hashable]) -> None:
        raise NotImplementedError

    def snapshot(self):
        raise NotImplementedError

    def restore(self, snapshot) -> None:
        raise NotImplementedError

    def route_signature(self, tag: Hashable):
        raise NotImplementedError


def _overloaded(metric: Dict[LinkKey, float], order: Sequence[LinkKey]):
    current_max = max(metric.values()) if metric else 0
    return current_max, [link for link in order if metric[link] == current_max]


def backtrack_key_task(adapter: BacktrackAdapter, rng: Xorshift64Star,
                       tabu_forbidden: set, worst_flag: bool):
    metric = adapter.metric()
    current_max, overloaded = _overloaded(metric, adapter.link_order)
    if not overloaded:
        return None
    chosen_link = rng.choice(overloaded) if worst_flag else rng.choice(list(adapter.link_order))
    tags = list(adapter.tags())
    rng.shuffle(tags)
    for tag in tags:
        if tag in tabu_forbidden or adapter.is_fixed(tag):
            continue
        if adapter.uses(tag, chosen_link):
            adapter.remove(tag)
            return tag
    return None


ACCEPTANCE_RULES = ("busybarn", "lexicographic")


def _accept(adapter, current_max, overloaded, new_max, new_overloaded, before_metric, acceptance) -> bool:
    """``busybarn``: the reference rule (lower maximum, or equal maximum on
    fewer links).  ``lexicographic``: the descending sorted link-metric vector
    must decrease, so moves that relieve the second-busiest links are kept
    too and the refinement does not stall on a plateau."""
    if acceptance == "lexicographic":
        return sorted(adapter.metric().values(), reverse=True) < before_metric
    return new_max < current_max or (new_max == current_max and len(new_overloaded) < len(overloaded))


def iterate_backtracking(adapter: BacktrackAdapter, participants: int,
                         total_iterations: int, *, seed: int = DEFAULT_SEED,
                         acceptance: str = "busybarn") -> Dict[str, object]:
    """Run the reference refinement loop; returns a small statistics dict."""
    if acceptance not in ACCEPTANCE_RULES:
        raise ValueError(f"unknown acceptance rule {acceptance!r}")
    rng = Xorshift64Star(seed)
    root = int(math.ceil(math.sqrt(participants)))
    iteration_loops = smooth_transition(root, 2, total_iterations)
    tabu_length = root
    tabu_deque: deque = deque()
    tabu_forbidden: set = set()
    accepted = rejected = 0
    initial_max, _ = _overloaded(adapter.metric(), adapter.link_order)

    def forbid(tag) -> None:
        if len(tabu_deque) == tabu_length and tabu_deque:
            tabu_forbidden.discard(tabu_deque.popleft())
        if tag not in tabu_forbidden:
            tabu_forbidden.add(tag)
            tabu_deque.append(tag)

    rounds = 0
    for round_index in range(total_iterations):
        current_max, overloaded = _overloaded(adapter.metric(), adapter.link_order)
        if not overloaded:
            break
        snapshot = adapter.snapshot()
        before_metric = sorted(adapter.metric().values(), reverse=True) if acceptance == "lexicographic" else None
        before = {tag: adapter.route_signature(tag) for tag in adapter.tags()}
        wanted = iteration_loops[round_index]
        backtracked: List[Hashable] = []
        attempts = 0
        while len(backtracked) < wanted and attempts < 10 * wanted + 10:
            attempts += 1
            tag = backtrack_key_task(adapter, rng, tabu_forbidden, rng.random() < 0.9)
            if tag is not None:
                backtracked.append(tag)
        if not backtracked:
            break
        rounds += 1
        adapter.reroute(backtracked)
        new_max, new_overloaded = _overloaded(adapter.metric(), adapter.link_order)
        if _accept(adapter, current_max, overloaded, new_max, new_overloaded, before_metric, acceptance):
            accepted += 1
            for tag in backtracked:
                if adapter.route_signature(tag) == before[tag]:
                    forbid(tag)
        else:
            rejected += 1
            adapter.restore(snapshot)
            for tag in backtracked:
                forbid(tag)
    final_max, final_links = _overloaded(adapter.metric(), adapter.link_order)
    return dict(iterations=total_iterations, rounds=rounds, accepted=accepted, rejected=rejected,
                initial_max=initial_max, final_max=final_max, final_max_links=len(final_links), seed=seed,
                acceptance=acceptance)


__all__ = ["Xorshift64Star", "smooth_transition", "BacktrackAdapter",
           "backtrack_key_task", "iterate_backtracking", "DEFAULT_SEED"]
