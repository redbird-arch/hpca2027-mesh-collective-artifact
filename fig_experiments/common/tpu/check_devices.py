#!/usr/bin/env python3
"""Print the TPU devices of this slice and derive the 2D mesh the schedules run on.

Run on every worker of the slice at the same time:

    python3 tpu/check_devices.py --out measured/devices.json

On a TPU each device reports physical ``coords`` (x, y, z); the row-major card id used by
the simulator (``id = y * cols + x``) is derived from them, so every script agrees on the
mapping.  On CPU (``XLA_FLAGS=--xla_force_host_platform_device_count=16``) the devices have
no coordinates and a ``rows x cols`` grid is taken from ``--rows/--cols``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax


def device_grid(rows: int | None, cols: int | None):
    devices = jax.devices()
    coords = [getattr(d, "coords", None) for d in devices]
    if all(c is not None for c in coords):
        xs = sorted({c[0] for c in coords})
        ys = sorted({c[1] for c in coords})
        cols = cols or len(xs)
        rows = rows or len(ys)
        grid = {}
        for d, c in zip(devices, coords):
            grid[(ys.index(c[1]), xs.index(c[0]))] = d
    else:
        if rows is None or cols is None or rows * cols != len(devices):
            raise SystemExit("no device coordinates: pass --rows/--cols matching the device count")
        grid = {(i // cols, i % cols): d for i, d in enumerate(devices)}
    ordered = [grid[(r, c)] for r in range(rows) for c in range(cols)]
    return rows, cols, ordered


def main() -> None:
    import os
    if os.environ.get("TPU_WORKER_HOSTNAMES") or os.environ.get("TPU_MULTIHOST"):
        try:
            jax.distributed.initialize()
        except (RuntimeError, ValueError) as error:
            print(f"jax.distributed.initialize skipped: {error}")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int)
    ap.add_argument("--cols", type=int)
    ap.add_argument("--out", type=Path, default=Path("measured/devices.json"))
    args = ap.parse_args()
    print(f"jax {jax.__version__}, backend={jax.default_backend()}, process {jax.process_index()}/{jax.process_count()}")
    for d in jax.devices():
        print(f"  {d} coords={getattr(d, 'coords', None)} core={getattr(d, 'core_on_chip', None)} host={d.process_index}")
    rows, cols, ordered = device_grid(args.rows, args.cols)
    mapping = [dict(card=i, device_id=d.id, coords=list(getattr(d, "coords", ()) or ()), host=d.process_index)
               for i, d in enumerate(ordered)]
    print(f"mesh {rows}x{cols}: card id = row * cols + col")
    for r in range(rows):
        print("  " + " ".join(f"[{r * cols + c:3d}:{ordered[r * cols + c].id:3d}]" for c in range(cols)))
    if jax.process_index() == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(rows=rows, cols=cols, jax=jax.__version__,
                                            backend=jax.default_backend(), devices=mapping), indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
