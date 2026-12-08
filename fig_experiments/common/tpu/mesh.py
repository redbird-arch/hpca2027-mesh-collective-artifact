"""Shared helpers: the 2D device mesh, neighbour permutations, timing."""
from __future__ import annotations

import statistics
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from check_devices import device_grid

AXES = ("row", "col")

try:  # JAX >= 0.6 exposes shard_map at top level with the varying-axes check
    from jax import shard_map as _shard_map

    def shard_map(f, *, mesh, in_specs, out_specs):
        return _shard_map(f, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)
except ImportError:  # older JAX on the TPU runtime image
    from jax.experimental.shard_map import shard_map  # noqa: F401


def make_mesh(rows: int | None = None, cols: int | None = None,
              sub: tuple[int, int] | None = None, origin: tuple[int, int] = (0, 0)) -> Mesh:
    """Mesh whose (row, col) index equals the simulator's card layout (row-major).

    ``sub=(r, c)`` keeps only the r x c rectangle of the device grid whose top-left
    corner is ``origin``: a smaller mesh on a bigger slice (e.g. a 2x4 on a 4x4). Only those devices take part in the programs, and because
    the ICI routes a transfer inside the bounding box of its end points, no
    link outside the rectangle is used.
    """
    rows, cols, ordered = device_grid(rows, cols)
    import numpy as np
    grid = np.array(ordered, dtype=object).reshape(rows, cols)
    if sub is not None:
        r0, c0 = origin
        grid = grid[r0:r0 + sub[0], c0:c0 + sub[1]]
        if grid.shape != tuple(sub):
            raise SystemExit(f"sub-mesh {sub} at {origin} does not fit the {rows}x{cols} device grid")
    return Mesh(grid, AXES)


def add_mesh_args(ap) -> None:
    ap.add_argument("--rows", type=int)
    ap.add_argument("--cols", type=int)
    ap.add_argument("--sub-mesh", help="RxC rectangle of the device grid to use, e.g. 2x4 on a 4x4 slice")
    ap.add_argument("--sub-origin", default="0,0", help="row,col of the rectangle's top-left corner")


def mesh_from_args(args) -> Mesh:
    sub = tuple(int(v) for v in args.sub_mesh.split("x")) if args.sub_mesh else None
    origin = tuple(int(v) for v in args.sub_origin.split(","))
    return make_mesh(args.rows, args.cols, sub=sub, origin=origin)


def is_member(mesh: Mesh) -> bool:
    """Does this process own a device of ``mesh``? (sub-meshes leave hosts out)"""
    return any(d.process_index == jax.process_index() for d in mesh.devices.flat)


def card_of(mesh: Mesh, r: int, c: int) -> int:
    return r * mesh.shape["col"] + c


def shift_perm(mesh: Mesh, direction: str) -> list[tuple[int, int]]:
    """Neighbour permutation over flat card ids for one mesh direction.

    ``+x``/``-x`` move along columns, ``+y``/``-y`` along rows; cards on the
    border have no partner in that direction and are left out (no wrap-around:
    the slice is scheduled as a mesh even if the hardware has torus links).
    """
    rows, cols = mesh.shape["row"], mesh.shape["col"]
    perm = []
    for r in range(rows):
        for c in range(cols):
            if direction == "+x" and c + 1 < cols:
                perm.append((card_of(mesh, r, c), card_of(mesh, r, c + 1)))
            elif direction == "-x" and c > 0:
                perm.append((card_of(mesh, r, c), card_of(mesh, r, c - 1)))
            elif direction == "+y" and r + 1 < rows:
                perm.append((card_of(mesh, r, c), card_of(mesh, r + 1, c)))
            elif direction == "-y" and r > 0:
                perm.append((card_of(mesh, r, c), card_of(mesh, r - 1, c)))
    return perm


def maybe_init_distributed() -> None:
    """Multi-host slices (a 4x4 slice has several hosts) need the distributed runtime."""
    import os
    if os.environ.get("TPU_WORKER_HOSTNAMES") or os.environ.get("TPU_MULTIHOST"):
        try:
            jax.distributed.initialize()
        except (RuntimeError, ValueError) as error:  # already initialised
            print(f"jax.distributed.initialize skipped: {error}")


def sharded_rows(mesh: Mesh, x):
    """Shard the leading axis of a host-global NumPy array over all cards.

    Works on a single host and on multi-host slices (every host holds the
    whole array and contributes the shards of its own devices).
    """
    import numpy as np
    sharding = NamedSharding(mesh, P(AXES))
    x = np.asarray(x)
    if not is_member(mesh):  # a host without a device of the mesh (sub-mesh) builds an array with no addressable shard
        try:
            jax.config.update("jax_enable_empty_arrays", True)
        except Exception:  # flag absent on older/newer JAX: make_array_from_callback then needs only dtype
            pass
    return jax.make_array_from_callback(x.shape, sharding, lambda index: x[index], dtype=x.dtype)


def make_token(mesh: Mesh):
    """One int32 per card, used as the executor's dependency token."""
    import numpy as np
    return sharded_rows(mesh, np.zeros((mesh.size, 1), dtype=np.int32))


def timeit(fn, *args, warmup: int = 3, repeat: int = 10) -> dict:
    """Median/min wall time of ``fn(*args)`` including block_until_ready."""
    for _ in range(warmup):
        jax.block_until_ready(fn(*args))
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        samples.append(time.perf_counter() - start)
    return dict(median_s=statistics.median(samples), min_s=min(samples), max_s=max(samples), repeat=repeat)


def sync_all_hosts(tag: str = "end") -> None:
    """Barrier over every process of the slice. Call it before a script exits: on a
    multi-host slice the TPU driver terminates all other processes as soon as the
    controller host's process exits, and hosts outside a sub-mesh finish instantly."""
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils
        multihost_utils.sync_global_devices(tag)
