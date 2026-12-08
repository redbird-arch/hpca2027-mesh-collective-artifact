"""
Multi-Tree AllGather

Builds N spanning trees (one rooted at each node) on the 2D mesh graph.
Each tree edge is a single directed mesh link (1 hop between adjacent
nodes).  Trees are scheduled across timesteps so that no two trees use
the same directed link at the same timestep.

Data is split into N equal chunks; tree i carries the chunk owned by
node i from the root to every other node.

Tree construction uses alternating round-robin allocation (adapted from
the MultiTreeAllreduce reference):
    - Round-robin across trees, each tree gets one link allocation per turn.
    - When no progress can be made, advance the timestep and replenish
      the available-link pool.
    - Guarantees conflict-free per-timestep link usage.

Dependencies (tree layers):
    Within each tree, a child-link event depends on the parent-link event
    that delivered data to the sending node.  Root edges have no dependency.
"""

import os
import sys
import math
from typing import List, Tuple, Dict, Set

file_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(file_path, '../topology/'))
sys.path.append(os.path.join(file_path, '../../app/'))

from mesh2d import Mesh2D
from description import TaskGraph


def _build_trees(mesh: Mesh2D) -> Tuple[Dict[int, list], int]:
    """
    Build N link-disjoint-per-timestep spanning trees on the mesh.

    Returns:
        trees: {root: [(child, parent, timestep), ...]}
        num_timesteps: total timesteps used
    """
    N = mesh.num_cards

    # All directed links in the mesh: (src, dst)
    all_directed_links: Set[Tuple[int, int]] = set()
    for link in mesh.links:
        all_directed_links.add((link.src_card, link.dst_card))

    # Per-tree state
    trees: Dict[int, list] = {root: [] for root in range(N)}
    tree_nodes: Dict[int, Set[int]] = {root: {root} for root in range(N)}
    completed = set()

    timestep = 0
    available: Set[Tuple[int, int]] = set(all_directed_links)

    while len(completed) < N:
        made_progress = True

        while made_progress:
            made_progress = False

            for root in range(N):
                if root in completed:
                    continue

                # Try to extend this tree by one edge
                allocated = False
                for parent in list(tree_nodes[root]):
                    if allocated:
                        break
                    # Check all mesh neighbors of parent
                    for direction in range(4):  # N, S, W, E
                        neighbor = mesh.get_neighbor_idx(parent, list(mesh._links.values())[0].direction.__class__(direction))
                        if neighbor is None:
                            continue
                        if neighbor in tree_nodes[root]:
                            continue
                        if (parent, neighbor) not in available:
                            continue
                        # Allocate this edge
                        trees[root].append((neighbor, parent, timestep))
                        tree_nodes[root].add(neighbor)
                        available.discard((parent, neighbor))
                        allocated = True
                        made_progress = True
                        break

                if len(tree_nodes[root]) == N and root not in completed:
                    completed.add(root)

        # Advance timestep, replenish links
        timestep += 1
        available = set(all_directed_links)

    return trees, timestep


def _build_trees_v2(mesh: Mesh2D) -> Tuple[Dict[int, list], int]:
    """
    Build one spanning tree per surviving card with round-robin allocation.

    Operates on the survivor subgraph: roots and tree nodes are the alive
    cards and the link pool is the alive directed links (``alive_links()``
    already excludes failed links and links incident to a failed node). Each
    tree therefore spans all ``n_alive`` survivors using only alive links, so
    every emitted edge is a live one-hop link. On a fault-free mesh this is
    identical to the full-mesh build.

    Uses mesh neighbor traversal: for each parent in the tree frontier,
    check adjacent nodes via available directed links.
    """
    Direction = type(mesh).__module__ and __import__(type(mesh).__module__, fromlist=["Direction"]).Direction   # the enum of the mesh instance

    nodes = mesh.alive_card_ids()
    n_alive = len(nodes)
    directions = [Direction.NORTH, Direction.SOUTH, Direction.WEST, Direction.EAST]

    # All alive directed links (excludes failed links and links incident to a
    # failed node).
    all_directed_links: Set[Tuple[int, int]] = set()
    for link in mesh.alive_links():
        all_directed_links.add((link.src_card, link.dst_card))

    trees: Dict[int, list] = {root: [] for root in nodes}
    tree_nodes: Dict[int, Set[int]] = {root: {root} for root in nodes}
    completed: Set[int] = set()

    timestep = 0
    available: Set[Tuple[int, int]] = set(all_directed_links)

    while len(completed) < n_alive:
        made_progress_this_timestep = True

        while made_progress_this_timestep:
            made_progress_this_timestep = False

            for root in nodes:
                if root in completed:
                    continue

                # Try to allocate one edge for this tree
                allocated = False
                for parent in list(tree_nodes[root]):
                    if allocated:
                        break
                    for d in directions:
                        neighbor = mesh.get_neighbor_idx(parent, d)
                        if neighbor is None or neighbor in tree_nodes[root]:
                            continue
                        if (parent, neighbor) not in available:
                            continue
                        trees[root].append((neighbor, parent, timestep))
                        tree_nodes[root].add(neighbor)
                        available.discard((parent, neighbor))
                        allocated = True
                        made_progress_this_timestep = True
                        break

                if len(tree_nodes[root]) == n_alive and root not in completed:
                    completed.add(root)

        timestep += 1
        available = set(all_directed_links)

    return trees, timestep


def _compute_tree_depths(trees: Dict[int, list], N: int) -> Dict[int, int]:
    """
    Compute max depth of each tree.

    Returns:
        {root: max_depth}
    """
    depths: Dict[int, int] = {}
    for root, edges in trees.items():
        node_depth = {root: 0}
        for child, parent, _ in edges:
            node_depth[child] = node_depth[parent] + 1
        depths[root] = max(node_depth.values()) if node_depth else 0
    return depths


def allgather_multitree(
    mesh: Mesh2D,
    data_bits: int,
    verbose: bool = False,
) -> TaskGraph:
    """
    Build a Multi-tree AllGather task graph on a 2D mesh.

    Builds one spanning tree per surviving card and schedules them across
    timesteps with no per-timestep link conflicts.  Each tree carries
    ceil(data_bits/N_alive) bits from its root to every other survivor.

    Fault handling: trees are built over the survivor subgraph (alive cards
    + alive links), so every tree edge is a live one-hop link and the
    schedule never touches a failed node or link. Supports both failed nodes
    and failed links; identity behavior on a fault-free mesh.

    Args:
        mesh: Mesh2D topology
        data_bits: Total AllGather data size (bits)
        verbose: Print tree construction stats

    Returns:
        TaskGraph containing explicit one-hop P2P tasks.
    """
    nodes = mesh.alive_card_ids()
    N_alive = len(nodes)
    trees, num_timesteps = _build_trees_v2(mesh)

    chunk_bits = math.ceil(data_bits / N_alive)

    if verbose:
        tree_depths = _compute_tree_depths(trees, N_alive)
        max_depth = max(tree_depths.values()) if tree_depths else 0
        n_total = mesh.num_cards
        note = f" (of {n_total}; {n_total - N_alive} failed)" if N_alive != n_total else ""
        print(f"  multitree: {N_alive} trees{note}, {num_timesteps} timesteps, "
              f"max_tree_depth={max_depth}")

    graph = TaskGraph(mesh)

    # For dependency wiring: track the event that delivers data to each
    # node within each tree.
    # delivered[root][node] = task_id of the task whose completion means
    #                         `node` has tree `root`'s chunk.
    delivered: Dict[int, Dict[int, int]] = {root: {} for root in nodes}

    # Process edges in timestep order for correct dependency resolution
    for root in nodes:
        # Sort edges by timestep so parents are processed before children
        sorted_edges = sorted(trees[root], key=lambda e: e[2])

        for child, parent, ts in sorted_edges:
            # Dependency: if parent is not root, depend on the event that
            # delivered data to parent in this tree.
            deps = ()
            if parent in delivered[root]:
                deps = (delivered[root][parent],)

            task_id = graph.p2p(
                parent,
                child,
                chunk_bits,
                path=[(parent, child)],
                deps=deps,
                order=ts,
                name=f"multitree_root{root}_t{ts}_{parent}to{child}",
            )
            delivered[root][child] = task_id

    return graph
