from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(eq=False, kw_only=True)
class Task:
    task_id: int
    deps: set[int] = field(default_factory=set)
    name: str = ""
    release_bits: int = 0
    store_bits: int = 0
    order: int = 0
    start_cycle: int = 0


@dataclass(eq=False, kw_only=True)
class P2P(Task):
    src: int
    dst: int
    bits: int
    path: list[tuple[int, int]] | None = None
    routing: str = "xy"
    # None = auto (True when path is None, False when path is explicit).
    # True forces shared bypass_id across hops (cut-through); False forces 0 (S&F).
    # MeshSim-only; BookSim ignores.
    bypass: bool | None = None


@dataclass(eq=False, kw_only=True)
class Multicast(Task):
    src: int
    dsts: list[int]
    bits: int
    tree: list[tuple[int, int]] | None = None
    routing: str = "xy"
    # Same semantics as P2P.bypass, evaluated against `tree` presence.
    bypass: bool | None = None


@dataclass(eq=False, kw_only=True)
class Compute(Task):
    card: int
    ops: int
    kind: str = "tensor"
    slot: int = 0                       # index into the card's compute resources
    release_memory_slot: int = 0
    store_memory_slot: int = 0


@dataclass(eq=False, kw_only=True)
class Wait(Task):
    cycles: int
    card: int | None = None             # required unless `link` is set
    slot: int = 0                       # compute resource slot when `card` is set
    link: int | None = None             # alternative target; mutually exclusive with card
    release_memory_slot: int = 0
    store_memory_slot: int = 0


TaskLike = P2P | Multicast | Compute | Wait


__all__ = [
    "Task",
    "P2P",
    "Multicast",
    "Compute",
    "Wait",
    "TaskLike",
]
