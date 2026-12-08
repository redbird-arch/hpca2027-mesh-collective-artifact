"""Natural-cycle Wheel for arbitrary static faults, without DFS/backtracking.

Start with concentric rectangular layers, splice intact cycles through
physical squares, and grow the ring using square/path detours. Broken layers
become paths or points. If no natural cycle survives in a cyclic block,
fixed-turn face walking supplies seeds, blocks, and connector ears. Edge
unions supply component labels. Every accepted operation adds vertices to
the support or merges pieces; there is no search over repair sequences.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

from allgather_algorithms.wheel_fault_patterns import select_wheel_participants
from allgather_algorithms.wheel_geometry import edge_components, face_walks, geometric_blocks, boundary_connector
from allgather_algorithms.wheel_multifault import (
    WheelBlock, WheelEar, WheelMultiFaultStructure, _adjacency, _canonical_cycle,
    _edge, _live_graph,
)


@dataclass(frozen=True)
class NaturalPiece:
    depth: int
    kind: str
    nodes: tuple[int, ...]


@dataclass(frozen=True)
class NaturalOperation:
    kind: str
    removed: tuple[tuple[int, int], ...] = ()
    added: tuple[tuple[int, int], ...] = ()
    path: tuple[int, ...] = ()


@dataclass(frozen=True)
class NaturalBlock(WheelBlock):
    seed_kind: str = "bridge"
    seed_cycle: tuple[int, ...] = ()
    operations: tuple[NaturalOperation, ...] = ()
    ear_kinds: tuple[str, ...] = ()


@dataclass(frozen=True)
class NaturalStructure(WheelMultiFaultStructure):
    layers: tuple[NaturalPiece, ...] = ()
    pieces: tuple[NaturalPiece, ...] = ()
    construction_order: str = 'identity'


def natural_layers(rows, cols):
    layers = []
    for depth in range((min(rows, cols) + 1) // 2):
        top = left = depth
        bottom, right = rows - depth - 1, cols - depth - 1
        if top == bottom:
            nodes = tuple(top * cols + c for c in range(left, right + 1))
        elif left == right:
            nodes = tuple(r * cols + left for r in range(top, bottom + 1))
        else:
            nodes = tuple([top * cols + c for c in range(left, right + 1)]
                          + [r * cols + right for r in range(top + 1, bottom)]
                          + [bottom * cols + c for c in range(right, left - 1, -1)]
                          + [r * cols + left for r in range(bottom - 1, top, -1)])
        kind = "cycle" if top < bottom and left < right else "point" if len(nodes) == 1 else "path"
        layers.append(NaturalPiece(depth, kind, nodes))
    return tuple(layers)


def _path_edges(path, closed=False):
    following = (*path[1:], path[0]) if closed else path[1:]
    return {_edge(a, b) for a, b in zip(path, following)}


def _trace_piece(nodes, edges, closed):
    """Follow degree-two edges; this is a path walk, not graph search."""
    nodes = set(nodes)
    if len(nodes) == 1 and not edges and not closed:
        return tuple(nodes)
    adjacency = _adjacency(nodes, edges)
    ends = [n for n in sorted(nodes) if len(adjacency[n]) == 1]
    if closed:
        if any(len(adjacency[n]) != 2 for n in nodes):
            raise RuntimeError("natural Wheel cycle is not degree two")
        start = min(nodes)
    else:
        if len(ends) != 2 or any(len(adjacency[n]) not in (1, 2) for n in nodes):
            raise RuntimeError("natural Wheel path branches")
        start = ends[0]
    path = [start]
    seen = {start}
    previous, current = None, start
    while True:
        following = [n for n in adjacency[current] if n != previous]
        if not following:
            break
        nxt = following[0]
        if closed and nxt == start:
            break
        if nxt in seen:
            raise RuntimeError("natural Wheel walk repeats a vertex")
        path.append(nxt)
        seen.add(nxt)
        previous, current = current, nxt
    if seen != nodes:
        raise RuntimeError("natural Wheel splice produced disconnected pieces")
    return _canonical_cycle(path) if closed else min(tuple(path), tuple(reversed(path)))


def split_natural_layers(layers, nodes, live_edges):
    allowed, live = set(nodes), set(live_edges)
    pieces = []
    for layer in layers:
        remaining = set(layer.nodes) & allowed
        if not remaining:
            continue
        edges = {e for e in _path_edges(layer.nodes, layer.kind == "cycle")
                 if e in live and set(e) <= remaining}
        for component in edge_components(remaining, edges):
            local = {e for e in edges if e[0] in component and e[1] in component}
            closed = len(component) > 2 and len(local) == len(component)
            path = _trace_piece(component, local, closed)
            pieces.append(NaturalPiece(layer.depth, "cycle" if closed else "point" if len(path) == 1 else "path", path))
    return tuple(sorted(pieces, key=lambda p: (p.depth, p.nodes)))


def _boundary_cycles(nodes, edges, cols):
    """Enumerate faces of the grid embedding by fixed-turn half-edge walking."""
    cycles = set()
    for walk in face_walks(nodes, edges, cols):
        if len(walk) >= 4 and len(set(walk)) == len(walk):
            cycles.add(_canonical_cycle(walk))
    if not cycles:
        raise RuntimeError("cyclic block has no simple geometric boundary")
    return tuple(sorted(cycles, key=lambda cycle: (-len(cycle), cycle)))


def _squares(mesh, live_edges):
    live = set(live_edges)
    squares = []
    for r in range(mesh.rows - 1):
        for c in range(mesh.cols - 1):
            a = r * mesh.cols + c
            b, d, e = a + 1, a + mesh.cols, a + mesh.cols + 1
            perimeter = ((_edge(a, b)), _edge(b, e), _edge(d, e), _edge(a, d))
            if set(perimeter) <= live:
                squares.append(perimeter)
    return tuple(squares)


def _square_exchange(first, second, squares):
    for square in squares:
        for offset in (0, 1):
            a, b = square[offset], square[offset + 2]
            cross = (square[(offset + 1) % 4], square[(offset + 3) % 4])
            if ((a in first and b in second) or (b in first and a in second)):
                if not set(cross) & (first | second):
                    return (a, b), cross
    return None


def _merge_cycles(cycles, squares):
    operations = []
    cycles = list(cycles)
    while True:
        found = False
        for i in range(len(cycles)):
            for j in range(i + 1, len(cycles)):
                first, second = _path_edges(cycles[i], True), _path_edges(cycles[j], True)
                exchange = _square_exchange(first, second, squares)
                if exchange is None:
                    continue
                removed, added = exchange
                nodes = set(cycles[i]) | set(cycles[j])
                merged = (first | second) - set(removed) | set(added)
                cycles[i] = _trace_piece(nodes, merged, True)
                cycles.pop(j)
                operations.append(NaturalOperation("cycle_square_merge", tuple(removed), tuple(added), cycles[i]))
                found = True
                break
            if found:
                break
        if not found:
            return cycles, operations


def _grow_ring(ring, squares, other_cycles):
    operations = []
    while True:
        ring_nodes = set(ring)
        ring_edges = _path_edges(ring, True)
        changed = False
        for cycle in other_cycles:
            if ring_nodes & set(cycle):
                continue
            edges = _path_edges(cycle, True)
            exchange = _square_exchange(ring_edges, edges, squares)
            if exchange:
                removed, added = exchange
                ring = _trace_piece(ring_nodes | set(cycle), (ring_edges | edges) - set(removed) | set(added), True)
                operations.append(NaturalOperation("cycle_square_merge", tuple(removed), tuple(added), ring))
                changed = True
                break
        if changed:
            continue
        for square in squares:
            chosen = set(square) & ring_edges
            outside = {v for e in square for v in e} - ring_nodes
            if len(chosen) == 1 and len(outside) == 2:
                added = set(square) - chosen
                ring = _trace_piece(ring_nodes | outside, (ring_edges - chosen) | added, True)
                operations.append(NaturalOperation("square_detour", tuple(sorted(chosen)), tuple(sorted(added)), ring))
                changed = True
                break
        if not changed:
            return ring, operations


def _geometric_ear(layers, nodes, edges, adjacency, support, squares):
    pieces = split_natural_layers(layers, set(nodes) - support, edges)
    cycles = [p.nodes for p in pieces if p.kind == "cycle"]
    candidates = []
    for piece in pieces:
        paths = []
        if piece.kind == "cycle":
            cycle = piece.nodes
            paths = [cycle[i:] + cycle[:i] for i in range(len(cycle))]
        else:
            path = piece.nodes
            operations = []
            for cycle in cycles:
                exchange = _square_exchange(_path_edges(path), _path_edges(cycle, True), squares)
                if exchange:
                    removed, added = exchange
                    path = _trace_piece(set(path) | set(cycle),
                                        (_path_edges(path) | _path_edges(cycle, True)) - set(removed) | set(added), False)
                    operations.append(NaturalOperation("path_cycle_square_merge", tuple(removed), tuple(added), path))
            paths = [path]
        for path in paths:
            for a in adjacency[path[0]]:
                if a not in support:
                    continue
                for b in adjacency[path[-1]]:
                    if b in support and b != a:
                        full = (a, *path, b)
                        full = min(full, tuple(reversed(full)))
                        candidates.append((full, f"natural_{piece.kind}", tuple(operations) if piece.kind != "cycle" else ()))
    return min(candidates, key=lambda item: (-len(item[0]), item[0], item[1])) if candidates else None


def _natural_block(mesh, nodes, edges, layers):
    if len(nodes) == 2:
        return NaturalBlock(nodes, edges)
    adjacency = _adjacency(nodes, edges)
    squares = _squares(mesh, edges)
    pieces = split_natural_layers(layers, nodes, edges)
    cycles, operations = _merge_cycles([p.nodes for p in pieces if p.kind == "cycle"], squares)
    seed_kind = "natural" if cycles else "boundary"
    ring = min(cycles, key=lambda c: (-len(c), c)) if cycles else _boundary_cycles(nodes, edges, mesh.cols)[0]
    seed = ring
    ring, changes = _grow_ring(ring, squares, cycles)
    operations.extend(changes)
    support = set(ring)
    ears, kinds = [], []
    while len(support) < len(nodes):
        candidate = _geometric_ear(layers, nodes, edges, adjacency, support, squares)
        if candidate is None:
            candidate = boundary_connector(nodes, edges, support, mesh.cols), 'boundary_connector', ()
        path, kind, changes = candidate
        operations.extend(changes)
        # Absorb an attached path directly when its endpoints share a ring edge.
        old = _edge(path[0], path[-1])
        if old in _path_edges(ring, True):
            ring = _trace_piece(set(ring) | set(path[1:-1]),
                                (_path_edges(ring, True) - {old}) | _path_edges(path), True)
            operations.append(NaturalOperation("path_detour", (old,), tuple(sorted(_path_edges(path))), path))
        else:
            ears.append(WheelEar(path))
            kinds.append(kind)
            operations.append(NaturalOperation(kind, path=path))
        support.update(path[1:-1])
    return NaturalBlock(nodes, edges, ring, tuple(ears), seed_kind, seed,
                        tuple(operations), tuple(kinds))


def build_natural_wheel_structure(mesh):
    """Construct a connected execution mesh; call selection first if needed."""
    nodes, edges, adjacency = _live_graph(mesh)
    if len(edge_components(nodes, edges)) != 1:
        from allgather_algorithms.wheel_multifault import DisconnectedWheelError
        raise DisconnectedWheelError("select a connected participant component before constructing Wheel")
    layers = natural_layers(mesh.rows, mesh.cols)
    blocks = []
    memberships = Counter()
    for block_edges in geometric_blocks(nodes, edges, mesh.cols):
        block_nodes = tuple(sorted({v for edge in block_edges for v in edge}))
        memberships.update(block_nodes)
        blocks.append(_natural_block(mesh, block_nodes, block_edges, layers))
    return NaturalStructure(nodes, edges, tuple(blocks),
                            tuple(sorted(v for v, n in memberships.items() if n > 1)),
                            layers, split_natural_layers(layers, nodes, edges))


def allgather_wheel_natural(mesh, data_bits, start_time=0, order=0, verbose=False,
                           component_policy="largest", require_optimal=False):
    """Use two intact halves for cyclic support, one full chunk for bridges.

    The per-source bit count is ceil(data_bits / retained participants).
    Odd bit counts give halves differing by one bit; neither is subdivided.
    require_optimal rejects a valid schedule if its physical completion-time
    lower bound is not attained. It never substitutes a looser support bound.
    """
    if data_bits <= 0:
        raise ValueError("data_bits must be positive")
    execution, selection = select_wheel_participants(mesh, component_policy)
    structure = build_natural_wheel_structure(execution)
    from allgather_algorithms.wheel_natural_schedule import schedule_natural_wheel
    graph = schedule_natural_wheel(execution, structure, data_bits, start_time,
                                  order, verbose)
    if require_optimal and not graph.wheel_bandwidth.completion_optimal:
        certificate = graph.wheel_bandwidth
        raise ValueError(f'natural Wheel completion optimality unproven: '
                         f'{certificate.makespan_ns - start_time:g} ns versus '
                         f'{certificate.packet_bound_ns:g} ns lower bound')
    graph.wheel_selection = selection
    structure = graph.wheel_structure
    if verbose:
        print(f"Wheel natural: failed_nodes={len(selection.physical_failed_nodes)}, "
              f"excluded_healthy={list(selection.excluded_nodes)}, "
              f"seeds={dict(Counter(b.seed_kind for b in structure.blocks))}, "
              f"operations={dict(Counter(op.kind for b in structure.blocks for op in b.operations))}")
    return graph


def natural_wheel_variants(mesh, original):
    """Apply the same geometric rules in the seven other grid orientations.

    Each construction is a forward-only sequence of square/ear operations.
    Map the result back to physical IDs; the rank map retains its deterministic
    source tie-breaking. No DFS, BFS, or repair-sequence backtracking is used.
    """
    from topology.mesh2d import Mesh2D
    rows, cols = mesh.rows, mesh.cols
    alive, live = set(original.nodes), set(original.edges)
    failed_edges = []
    for a in sorted(alive):
        r, c = divmod(a, cols)
        neighbors = ([a + 1] if c + 1 < cols else []) + ([a + cols] if r + 1 < rows else [])
        failed_edges.extend((a, b) for b in neighbors if b in alive and (a, b) not in live)
    for transpose in (False, True):
        for flip_rows in (False, True):
            for flip_cols in (False, True):
                if not (transpose or flip_rows or flip_cols):
                    continue
                mapping = {}
                for node in range(rows * cols):
                    r, c = divmod(node, cols)
                    r = rows - 1 - r if flip_rows else r
                    c = cols - 1 - c if flip_cols else c
                    mapping[node] = c * rows + r if transpose else r * cols + c
                inverse = {v: k for k, v in mapping.items()}
                rotated = Mesh2D(cols if transpose else rows, rows if transpose else cols,
                                 failed_nodes=[mapping[v] for v in range(rows * cols) if v not in alive],
                                 failed_edges=[(mapping[a], mapping[b]) for a, b in failed_edges])
                candidate = build_natural_wheel_structure(rotated)

                def path(values):
                    return tuple(inverse[v] for v in values)

                def edges(values):
                    return tuple(sorted(_edge(inverse[a], inverse[b]) for a, b in values))

                def piece(value):
                    return replace(value, nodes=path(value.nodes))

                blocks = []
                for block in candidate.blocks:
                    operations = tuple(replace(op, removed=edges(op.removed), added=edges(op.added),
                                               path=path(op.path)) for op in block.operations)
                    blocks.append(replace(block, nodes=tuple(sorted(path(block.nodes))), edges=edges(block.edges),
                                          cycle=path(block.cycle), seed_cycle=path(block.seed_cycle),
                                          ears=tuple(WheelEar(path(e.path)) for e in block.ears), operations=operations))
                label = f'transpose={int(transpose)},flip_rows={int(flip_rows)},flip_cols={int(flip_cols)}'
                yield replace(candidate, nodes=original.nodes, edges=original.edges, blocks=tuple(blocks),
                              articulation_points=original.articulation_points,
                              layers=tuple(map(piece, candidate.layers)), pieces=tuple(map(piece, candidate.pieces)),
                              construction_order=label), mapping
