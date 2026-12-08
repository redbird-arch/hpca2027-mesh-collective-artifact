"""
Small task-description IR for emitting MeshSim and BookSim traces.

The IR is intentionally compact: describe P2P, multicast, compute, and wait
tasks in cycles and bits, then lower the graph to backend-specific trace text.
Task IDs are stable IR IDs; each backend lowering creates its own event IDs and
remaps task dependencies to the correct completion events.

TaskGraph performs minimal structural validation, such as positive sizes,
known dependencies, valid cards, adjacent explicit edges, and supported backend
modes. It does not do full DAG analysis, cycle detection, cost modeling, or
backend performance validation.

BookSim lowering defaults to the existing cmesh c=4 node mapping for P2P and
native route-mode multicast. Fan-out multicast remains available with
``to_booksim(..., multicast_in_network=False)``. Plain mesh lowering remains
available with ``to_booksim(..., topology="mesh")`` when needed.
"""

from .config import booksim_config, meshsim_config
from .graph import TaskGraph
from .tasks import Compute, Multicast, P2P, Task, Wait

__all__ = [
    "TaskGraph",
    "Task",
    "P2P",
    "Multicast",
    "Compute",
    "Wait",
    "meshsim_config",
    "booksim_config",
]
