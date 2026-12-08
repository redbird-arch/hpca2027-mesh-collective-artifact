"""
MeshSim Event Classes and Trace File Export

This module provides Python classes for building simulation events
and exporting them to MeshSim trace files (.trace).

Trace File Format:
    Legacy computation (type 0 or 1):
        <type> <id> <location> <start_time> <workload> <deps> <order> <released> <stored>

    Generic compute (type 1):
        1 <id> <compute_resource> <start_time> <cycles> <deps> <order> <released> <stored>

    Wait (type 2):
        2 <id> <location> <start_time> <cycles> <deps> <order> <released> <stored>

    Multicast macro (type 3):
        3 <first_id> <src_card> <start_time> <bits> <deps> <order> <bypass_id> <released> <stored> <dsts>

    Communication (type 0):
        <type> <id> <location> <start_time> <workload> <deps> <order> <bypass_id> <released> <stored>

    Fields:
        type        : 0=Communication, 1=Generic compute, 2=Wait, 3=Multicast macro
        id          : Unique event ID
        location    : Component ID (Card for legacy compute, compute resource for generic compute, Link for comm)
        start_time  : Earliest start time (ns)
        workload    : Operations (legacy compute), cycles (generic compute), or bits (comm)
        deps        : Comma-separated dependency IDs, or '-' for none
        order       : Priority (lower = higher), default 0
        bypass_id   : Bypass group ID (comm only), default 0
        released    : Memory to free (bits), default 0
        stored      : Memory to allocate (bits), default 0

    Example:
        1 0 64 0 100 - 0 0 0              # Generic compute on resource 64, 100 cycles
        0 1 16 0 8192 0 0 0 0 0           # Comm on Link 16, 1KB, depends on event 0
        3 2 0 0 8192 - 0 1 0 0 3,7        # Multicast macro from card 0
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Set, Dict, Union, Optional, Iterable
from pathlib import Path


class ComputationType(IntEnum):
    """Legacy tensor/vector kind. Used only by the legacy ComputationEvent
    emitters that haven't been migrated to the IR yet. New traces emitted via
    `app.description` use GenericComputeEvent and do not reference this."""
    TENSOR = 0
    VECTOR = 1


class EventType(IntEnum):
    """All event types for trace format."""
    COMMUNICATION = 0
    COMPUTE = 1
    WAIT = 2
    MULTICAST = 3


class DataType(IntEnum):
    """Data types with their bit widths."""
    FP64 = 64
    FP32 = 32
    TF32 = 19
    FP16 = 16
    BF16 = 16
    FP8 = 8
    INT8 = 8
    INT4 = 4


@dataclass(eq=False)
class ComputationEvent:
    """
    Legacy computation event executed on a Card.

    Attributes:
        event_id: Unique event identifier
        location: Card ID where legacy computation executes
        start_time: Earliest start time (ns)
        workload: Operations count (FLOPS)
        dependencies: Set of event IDs this event depends on
        order: Scheduling priority (lower = higher priority)
        computation_type: TENSOR (0) or VECTOR (1)
        released_bits: Memory to free on the card's default memory node (bits)
        stored_bits: Memory to allocate on the card's default memory node (bits)
    """
    event_id: int
    location: int
    start_time: int = 0
    workload: int = 0
    dependencies: Set[int] = field(default_factory=set)
    order: int = 0
    computation_type: ComputationType = ComputationType.TENSOR
    released_bits: int = 0
    stored_bits: int = 0
    release_memory_node: Optional[int] = None
    store_memory_node: Optional[int] = None

    def add_dependency(self, dep_id: int) -> 'ComputationEvent':
        """Add a dependency. Returns self for chaining."""
        self.dependencies.add(dep_id)
        return self

    def add_dependencies(self, dep_ids: Iterable[int]) -> 'ComputationEvent':
        """Add multiple dependencies. Returns self for chaining."""
        self.dependencies.update(dep_ids)
        return self

    def set_memory_delta(self, released: int, stored: int) -> 'ComputationEvent':
        """Set memory tracking. Returns self for chaining."""
        self.released_bits = released
        self.stored_bits = stored
        return self

    def to_trace_line(self) -> str:
        """Convert to trace file line format."""
        event_type = int(self.computation_type)
        deps_str = ','.join(str(d) for d in sorted(self.dependencies)) if self.dependencies else '-'

        # Format: type id location start_time workload deps order released stored
        parts = [
            str(event_type),
            str(self.event_id),
            str(self.location),
            str(self.start_time),
            str(self.workload),
            deps_str,
            str(self.order),
            str(self.released_bits),
            str(self.stored_bits),
        ]
        if self.release_memory_node is not None or self.store_memory_node is not None:
            release_node = self.release_memory_node if self.release_memory_node is not None else 2**64 - 1
            store_node = self.store_memory_node if self.store_memory_node is not None else 2**64 - 1
            parts.extend([str(release_node), str(store_node)])

        return ' '.join(parts)

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __eq__(self, other) -> bool:
        if isinstance(other, ComputationEvent):
            return self.event_id == other.event_id
        return False


@dataclass(eq=False)
class GenericComputeEvent:
    """
    Generic compute event executed on a compute resource.

    The workload is already lowered to cycles/ns. MeshSim does not interpret it as
    tensor or vector work.
    """
    event_id: int
    location: int
    start_time: int = 0
    cycles: int = 0
    dependencies: Set[int] = field(default_factory=set)
    order: int = 0
    released_bits: int = 0
    stored_bits: int = 0
    release_memory_node: Optional[int] = None
    store_memory_node: Optional[int] = None
    kind: EventType = EventType.COMPUTE   # COMPUTE (1) or WAIT (2)

    def add_dependency(self, dep_id: int) -> 'GenericComputeEvent':
        self.dependencies.add(dep_id)
        return self

    def add_dependencies(self, dep_ids: Iterable[int]) -> 'GenericComputeEvent':
        self.dependencies.update(dep_ids)
        return self

    def set_memory_delta(self, released: int, stored: int) -> 'GenericComputeEvent':
        self.released_bits = released
        self.stored_bits = stored
        return self

    def to_trace_line(self) -> str:
        deps_str = ','.join(str(d) for d in sorted(self.dependencies)) if self.dependencies else '-'
        parts = [
            str(int(self.kind)),
            str(self.event_id),
            str(self.location),
            str(self.start_time),
            str(self.cycles),
            deps_str,
            str(self.order),
            str(self.released_bits),
            str(self.stored_bits),
        ]
        if self.release_memory_node is not None or self.store_memory_node is not None:
            release_node = self.release_memory_node if self.release_memory_node is not None else 2**64 - 1
            store_node = self.store_memory_node if self.store_memory_node is not None else 2**64 - 1
            parts.extend([str(release_node), str(store_node)])
        return ' '.join(parts)

    @property
    def workload(self) -> int:
        return self.cycles

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __eq__(self, other) -> bool:
        if isinstance(other, GenericComputeEvent):
            return self.event_id == other.event_id
        return False


@dataclass(eq=False)
class MulticastEvent:
    """
    MeshSim multicast macro event.

    This is a compact trace representation only. The C++ trace parser expands
    it into per-link CommunicationEvents before simulation, preserving link
    contention and tree dependencies.
    """
    event_id: int
    src: int
    dsts: List[int]
    start_time: int = 0
    workload: int = 0
    dependencies: Set[int] = field(default_factory=set)
    order: int = 0
    bypass_id: int = 0
    released_bits: int = 0
    stored_bits: int = 0

    def to_trace_line(self) -> str:
        deps_str = ','.join(str(d) for d in sorted(self.dependencies)) if self.dependencies else '-'
        dsts_str = ','.join(str(d) for d in self.dsts if d != self.src)
        parts = [
            str(EventType.MULTICAST),
            str(self.event_id),
            str(self.src),
            str(self.start_time),
            str(self.workload),
            deps_str,
            str(self.order),
            str(self.bypass_id),
            str(self.released_bits),
            str(self.stored_bits),
            dsts_str,
        ]
        return ' '.join(parts)

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __eq__(self, other) -> bool:
        if isinstance(other, MulticastEvent):
            return self.event_id == other.event_id
        return False


@dataclass(eq=False)
class CommunicationEvent:
    """
    Communication event executed on a Link.

    Attributes:
        event_id: Unique event identifier
        location: Link ID where communication executes
        start_time: Earliest start time (ns)
        workload: Bits to transfer
        dependencies: Set of event IDs this event depends on
        order: Scheduling priority (lower = higher priority)
        bypass_id: Bypass group ID (0 = disabled)
        released_bits: Memory to free on source card (bits)
        stored_bits: Memory to allocate on destination card (bits)

    Note:
        src_card and dst_card are auto-populated from link endpoints.
        You don't need to specify them - the simulator reads them from the link.
    """
    event_id: int
    location: int
    start_time: int = 0
    workload: int = 0
    dependencies: Set[int] = field(default_factory=set)
    order: int = 0
    bypass_id: int = 0
    released_bits: int = 0
    stored_bits: int = 0
    release_memory_node: Optional[int] = None
    store_memory_node: Optional[int] = None

    def add_dependency(self, dep_id: int) -> 'CommunicationEvent':
        """Add a dependency. Returns self for chaining."""
        self.dependencies.add(dep_id)
        return self

    def add_dependencies(self, dep_ids: Iterable[int]) -> 'CommunicationEvent':
        """Add multiple dependencies. Returns self for chaining."""
        self.dependencies.update(dep_ids)
        return self

    def set_memory_delta(self, released: int, stored: int) -> 'CommunicationEvent':
        """Set memory tracking. Returns self for chaining."""
        self.released_bits = released
        self.stored_bits = stored
        return self

    def to_trace_line(self) -> str:
        """Convert to trace file line format."""
        deps_str = ','.join(str(d) for d in sorted(self.dependencies)) if self.dependencies else '-'

        # Format: type id location start_time workload deps order bypass_id released stored
        parts = [
            str(EventType.COMMUNICATION),
            str(self.event_id),
            str(self.location),
            str(self.start_time),
            str(self.workload),
            deps_str,
            str(self.order),
            str(self.bypass_id),
            str(self.released_bits),
            str(self.stored_bits),
        ]
        if self.release_memory_node is not None or self.store_memory_node is not None:
            release_node = self.release_memory_node if self.release_memory_node is not None else 2**64 - 1
            store_node = self.store_memory_node if self.store_memory_node is not None else 2**64 - 1
            parts.extend([str(release_node), str(store_node)])

        return ' '.join(parts)

    def __hash__(self) -> int:
        return hash(self.event_id)

    def __eq__(self, other) -> bool:
        if isinstance(other, CommunicationEvent):
            return self.event_id == other.event_id
        return False


# Type alias for any event
Event = Union[ComputationEvent, GenericComputeEvent, MulticastEvent, CommunicationEvent]


# ============================================================
# Workload Conversion Helpers
# ============================================================

def bytes_to_bits(n: int) -> int:
    """Convert bytes to bits."""
    return n * 8

def kb_to_bits(n: float) -> int:
    """Convert kilobytes to bits."""
    return int(n * 1024 * 8)

def mb_to_bits(n: float) -> int:
    """Convert megabytes to bits."""
    return int(n * 1024 * 1024 * 8)

def gb_to_bits(n: float) -> int:
    """Convert gigabytes to bits."""
    return int(n * 1024 * 1024 * 1024 * 8)

def flops(n: int) -> int:
    """Return n operations."""
    return n

def kflops(n: float) -> int:
    """Convert kilo-FLOPS to operations."""
    return int(n * 1e3)

def mflops(n: float) -> int:
    """Convert mega-FLOPS to operations."""
    return int(n * 1e6)

def gflops(n: float) -> int:
    """Convert giga-FLOPS to operations."""
    return int(n * 1e9)

def tflops(n: float) -> int:
    """Convert tera-FLOPS to operations."""
    return int(n * 1e12)


# ============================================================
# Operation Count Helpers
# ============================================================

def matmul_ops(M: int, N: int, K: int) -> int:
    """
    Calculate operations for matrix multiplication.

    C[M, N] = A[M, K] @ B[K, N]
    Each output element requires K multiply-adds = 2K ops
    Total: M * N * 2K = 2 * M * N * K
    """
    return 2 * M * N * K


def elementwise_ops(num_elements: int, complexity: int = 1) -> int:
    """
    Calculate operations for element-wise operation.

    Args:
        num_elements: Number of elements to process
        complexity: Operations per element (default 1)
                   Examples: add/mul=1, div=1, sqrt=1, exp=1
                   SiLU (x * sigmoid(x)) ≈ 4-5 ops

    Returns:
        Total operations
    """
    return num_elements * complexity


# ============================================================
# Trace File Export
# ============================================================

def export_to_trace(
    events: Union[List[Event], Dict[int, Event], Set[Event], Iterable[Event]],
    filepath: Union[str, Path],
    title: Optional[str] = None,
    comment: Optional[str] = None
) -> None:
    """
    Export events to a MeshSim trace file.

    Args:
        events: Collection of events (list, dict, set, or any iterable)
        filepath: Output file path (.trace)
        title: Optional title comment at top of file
        comment: Optional additional comment

    Example:
        events = [
            ComputationEvent(event_id=0, location=0, workload=gflops(1)),
            CommunicationEvent(event_id=1, location=16, workload=mb_to_bits(1),
                              dependencies={0}),
        ]
        export_to_trace(events, "output.trace", title="My Simulation")
    """
    # Convert to list if needed
    if isinstance(events, dict):
        event_list = list(events.values())
    elif isinstance(events, set):
        event_list = list(events)
    else:
        event_list = list(events)

    # Sort by event_id for consistent output
    event_list.sort(key=lambda e: e.event_id)

    # Build output lines
    lines = []

    # Header
    lines.append("# MeshSim Trace File")
    if title:
        lines.append(f"# {title}")
    if comment:
        for line in comment.split('\n'):
            lines.append(f"# {line}")
    lines.append("#")
    lines.append("# Computation: type id loc start workload deps [order] [released] [stored]")
    lines.append("# Communication: type id loc(link_id) start workload deps [order] [bypass_id] [released] [stored]")
    lines.append("")

    # Events
    for event in event_list:
        lines.append(event.to_trace_line())

    # Write file
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text('\n'.join(lines) + '\n')


def events_to_trace_string(
    events: Union[List[Event], Dict[int, Event], Set[Event], Iterable[Event]],
    title: Optional[str] = None
) -> str:
    """
    Convert events to trace file format string (without writing to file).

    Args:
        events: Collection of events
        title: Optional title comment

    Returns:
        Trace file content as string
    """
    # Convert to list if needed
    if isinstance(events, dict):
        event_list = list(events.values())
    elif isinstance(events, set):
        event_list = list(events)
    else:
        event_list = list(events)

    # Sort by event_id
    event_list.sort(key=lambda e: e.event_id)

    lines = []
    if title:
        lines.append(f"# {title}")

    for event in event_list:
        lines.append(event.to_trace_line())

    return '\n'.join(lines)


def export_multitask_trace(
    tasks: List[tuple],
    filepath: Union[str, Path],
    comment: Optional[str] = None
) -> None:
    """
    Export multiple tasks to a single MeshSim trace file with @task directives.

    Args:
        tasks: List of (task_name, events) tuples
        filepath: Output file path (.trace)
        comment: Optional header comment

    Example:
        tasks = [
            ("single_p2p", events1),
            ("chained_p2p", events2),
        ]
        export_multitask_trace(tasks, "multi_task.trace")
    """
    lines = []

    # Header
    lines.append("# MeshSim Multi-Task Trace File")
    if comment:
        for line in comment.split('\n'):
            lines.append(f"# {line}")
    lines.append("#")
    lines.append("# Format: @task <name> starts a new task section")
    lines.append("#")
    lines.append("# Computation: type id loc start workload deps [order] [released] [stored]")
    lines.append("# Communication: type id loc(link_id) start workload deps [order] [bypass_id] [released] [stored]")
    lines.append("#")
    lines.append("")

    # Each task
    for task_name, events in tasks:
        lines.append(f"@task {task_name}")

        # Convert events to list if needed
        if isinstance(events, dict):
            event_list = list(events.values())
        elif isinstance(events, set):
            event_list = list(events)
        else:
            event_list = list(events)

        # Sort by event_id
        event_list.sort(key=lambda e: e.event_id)

        for event in event_list:
            lines.append(event.to_trace_line())

        lines.append("")  # Blank line between tasks

    # Write file
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text('\n'.join(lines) + '\n')


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    # Example: Simple pipeline on a 4x4 Mesh2D topology
    # Cards: 0-15, Links: 16-63

    events = []

    # Event 0: Tensor computation on Card 0 (1 GFLOP)
    events.append(ComputationEvent(
        event_id=0,
        location=0,  # Card 0
        workload=gflops(1),
        computation_type=ComputationType.TENSOR,
        stored_bits=mb_to_bits(1),  # Allocate 1 MB result
    ))

    # Event 1: Transfer from Card 0 to Card 1 via Link 16 (1 MB)
    events.append(CommunicationEvent(
        event_id=1,
        location=16,  # Link 16 (Card 0 -> Card 1)
        workload=mb_to_bits(1),
        dependencies={0},  # Wait for computation
        released_bits=mb_to_bits(1),  # Free from Card 0
        stored_bits=mb_to_bits(1),    # Store on Card 1
    ))

    # Event 2: Vector computation on Card 1 (500 MFLOP)
    events.append(ComputationEvent(
        event_id=2,
        location=1,  # Card 1
        workload=mflops(500),
        computation_type=ComputationType.VECTOR,
        dependencies={1},  # Wait for transfer
        released_bits=mb_to_bits(1),  # Consume input
        stored_bits=kb_to_bits(512),  # Produce smaller output
    ))

    # Event 3-4: Parallel transfers with bypass
    events.append(CommunicationEvent(
        event_id=3,
        location=20,  # Link to Card 2
        workload=kb_to_bits(512),
        dependencies={2},
        bypass_id=1,  # Same bypass group
    ))
    events.append(CommunicationEvent(
        event_id=4,
        location=22,  # Link to Card 5
        workload=kb_to_bits(512),
        dependencies={2},
        bypass_id=1,  # Same bypass group
    ))

    # Using dict to store events
    event_dict = {e.event_id: e for e in events}

    # Using set
    event_set = set(events)

    # Export to trace file
    export_to_trace(events, "../input/traces/py_example.trace", title="Simple Pipeline Example")

    # Print trace content
    print("=== Generated Trace File ===")
    print(events_to_trace_string(events, title="Simple Pipeline Example"))
    print()

    # Show file was created
    print(f"Trace file written to: ../input/traces/py_example.trace")
