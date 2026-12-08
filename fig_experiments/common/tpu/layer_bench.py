#!/usr/bin/env python3
"""Operator bench: the layer operators and the collectives of the end-to-end workloads on a
TPU slice (Fig. 23).

Measures, per workload of the layer specification:

* compute: the per-card operators of one layer with the real shapes and the real token /
  expert-assignment counts of the traces (synthetic bf16 weights) -- attention (projections,
  scores, softmax, values, output), SwiGLU MLP (dense, tensor parallel), router and
  per-expert matmuls (MoE, expert parallel) -- on the busiest card;
* communication: every schedule of the manifest through the ppermute executor
  (``run_schedule.py``), scheduled methods and hardware-routed baselines alike.

Results: ``<results>/<mesh>/layer_bench.json``.  On a multi-host slice every host runs this
script at the same time: compute runs on the first device of the writer host (the lowest
process that owns a device of the mesh), communication on the whole mesh.

    python3 tpu/layer_bench.py --spec layer_spec_4x4.json --schedules schedules/e2e_4x4/manifest.json --results measured
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh import add_mesh_args, mesh_from_args, maybe_init_distributed, sync_all_hosts, timeit  # noqa: E402
import run_schedule  # noqa: E402

PEAK_BF16_TFLOPS = 197.0     # TPU v5e
TOKEN_CHUNK = 8192           # rows per matmul chunk (bounds activation memory)


def _timeit(fn, *args, repeat: int, warmup: int = 2) -> dict:
    return timeit(fn, *args, warmup=warmup, repeat=repeat)


# ----------------------------------------------------------------------------- compute
def attention_fn(hidden, heads, kv_heads, head_dim, seqs, seq_len, context, chunk_seqs):
    """Attention of ``seqs`` sequences of ``seq_len`` query tokens against ``context`` keys.

    Projections for the whole batch, scores/softmax/values per chunk of sequences
    (``lax.map`` keeps the score tensor bounded).  GQA: K/V heads repeated per group."""
    q_width, kv_width, groups = heads * head_dim, kv_heads * head_dim, heads // kv_heads

    @jax.jit
    def run(x, wq, wk, wv, wo):
        q = (x @ wq).reshape(seqs, seq_len, heads, head_dim)
        k = (x @ wk).reshape(seqs, seq_len, kv_heads, head_dim)
        v = (x @ wv).reshape(seqs, seq_len, kv_heads, head_dim)
        reps = max(1, -(-context // seq_len))

        def chunk(qkv):
            # keys/values of the context are materialised per chunk only (prefill: the
            # sequence itself; decode: a cached context of ``context`` tokens, synthesised
            # from the chunk's k/v by tiling), then repeated per GQA group
            qc, kc, vc = qkv
            kc = jnp.repeat(jnp.tile(kc, (1, reps, 1, 1))[:, :context], groups, axis=2)
            vc = jnp.repeat(jnp.tile(vc, (1, reps, 1, 1))[:, :context], groups, axis=2)
            s = jnp.einsum("bshd,blhd->bhsl", qc, kc) * (1.0 / math.sqrt(head_dim))
            p = jax.nn.softmax(s.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
            return jnp.einsum("bhsl,blhd->bshd", p, vc)
        n_chunks = seqs // chunk_seqs
        qc = q.reshape(n_chunks, chunk_seqs, seq_len, heads, head_dim)
        kc = k.reshape(n_chunks, chunk_seqs, seq_len, kv_heads, head_dim)
        vc = v.reshape(n_chunks, chunk_seqs, seq_len, kv_heads, head_dim)
        o = lax.map(chunk, (qc, kc, vc)).reshape(seqs * seq_len, q_width)
        return jnp.sum(o @ wo, axis=0)   # full reduction: nothing can be sliced away before the matmuls
    return run


def mlp_fn(hidden, inter, tokens):
    n_chunks = max(1, -(-tokens // TOKEN_CHUNK))     # chunks of at most TOKEN_CHUNK rows
    rows = tokens - tokens % n_chunks                # every token is computed (up to n_chunks - 1 rows)

    @jax.jit
    def run(x, wg, wu, wd):
        def chunk(xc):
            h = jax.nn.silu(xc @ wg) * (xc @ wu)
            return jnp.sum(h @ wd, axis=0)   # full down projection (a [:1] slice lets XLA skip most of it)
        xs = x[:rows].reshape(n_chunks, rows // n_chunks, hidden)
        return lax.map(chunk, xs).sum(0)
    return run


def router_fn(hidden, experts):
    @jax.jit
    def run(x, wr):
        return jnp.sum(jax.nn.softmax((x @ wr).astype(jnp.float32), axis=-1), axis=0)
    return run


def experts_fn(hidden, inter, assignments):
    """Per-expert SwiGLU matmuls with the real assignment count of every local expert."""
    @jax.jit
    def run(x, wg, wu, wd):
        acc = jnp.zeros((hidden,), jnp.float32)
        for e, a in enumerate(assignments):
            if a <= 0:
                continue
            xe = lax.dynamic_slice_in_dim(x, 0, a, axis=0) if a <= x.shape[0] else jnp.tile(x, (-(-a // x.shape[0]), 1))[:a]
            h = jax.nn.silu(xe @ wg[e]) * (xe @ wu[e])
            acc = acc + jnp.sum(h @ wd[e], axis=0).astype(jnp.float32)   # full down projection per expert
        return acc
    return run


def bf16(shape, key, scale=0.02):
    return (jax.random.normal(key, shape, jnp.float32) * scale).astype(jnp.bfloat16)


def bench_dense(model, case, repeat):
    k = jax.random.PRNGKey(0)
    hidden, inter, tp = model["hidden"], model["intermediate"], model["tp"]
    heads, kv_heads, head_dim = model["heads"] // tp, max(1, model["kv_heads"] // tp), model["head_dim"]
    tokens = case["tokens"]; context = max(1, int(round(case["context"])))
    if case["phase"] == "prefill":
        seq_len = context; seqs = max(1, tokens // seq_len)
    else:
        seq_len = 1; seqs = tokens
    chunk_seqs = next(c for c in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1) if seqs % c == 0 and c * seq_len * context * heads * 2 <= 512 << 20)
    x = bf16((seqs * seq_len, hidden), k)
    wq, wk, wv, wo = (bf16((hidden, heads * head_dim), k), bf16((hidden, kv_heads * head_dim), k),
                      bf16((hidden, kv_heads * head_dim), k), bf16((heads * head_dim, hidden), k))
    att = attention_fn(hidden, heads, kv_heads, head_dim, seqs, seq_len, context, chunk_seqs)
    t_att = _timeit(att, x, wq, wk, wv, wo, repeat=repeat)
    wg, wu, wd = bf16((hidden, inter // tp), k), bf16((hidden, inter // tp), k), bf16((inter // tp, hidden), k)
    mlp = mlp_fn(hidden, inter // tp, x.shape[0])
    t_mlp = _timeit(mlp, x, wg, wu, wd, repeat=repeat)
    return dict(attention_us=t_att["median_s"] * 1e6, mlp_us=t_mlp["median_s"] * 1e6,
                attention_flops=case["attention_flops_per_rank"], mlp_flops=case["mlp_flops_per_rank"],
                seqs=seqs, seq_len=seq_len, context=context)


def bench_moe(model, case, repeat):
    k = jax.random.PRNGKey(0)
    hidden, inter, experts_per_card = model["hidden"], model["moe_intermediate"], model["experts_per_card"]
    heads, kv_heads, head_dim = model["heads"], model["kv_heads"], model["head_dim"]
    busiest = int(np.argmax(case["card_tokens"])); tokens = max(1, int(round(case["card_tokens"][busiest])))
    assignments = case["expert_assignments"][int(np.argmax([sum(e) for e in case["expert_assignments"]]))]
    context = max(1, int(round(case["context"] or 153)))
    if case["phase"] == "prefill":
        seq_len = context; seqs = max(1, tokens // seq_len)
    else:
        seq_len = 1; seqs = tokens
    chunk_seqs = next(c for c in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1) if seqs % c == 0 and c * seq_len * context * heads * 2 <= 512 << 20)
    x = bf16((seqs * seq_len, hidden), k)
    wq, wk, wv, wo = (bf16((hidden, heads * head_dim), k), bf16((hidden, kv_heads * head_dim), k),
                      bf16((hidden, kv_heads * head_dim), k), bf16((heads * head_dim, hidden), k))
    att = attention_fn(hidden, heads, kv_heads, head_dim, seqs, seq_len, context, chunk_seqs)
    t_att = _timeit(att, x, wq, wk, wv, wo, repeat=repeat)
    wr = bf16((hidden, model["experts"]), k)
    t_router = _timeit(router_fn(hidden, model["experts"]), x, wr, repeat=repeat)
    wg = bf16((experts_per_card, hidden, inter), k); wu = bf16((experts_per_card, hidden, inter), k); wd = bf16((experts_per_card, inter, hidden), k)
    xe = bf16((max(TOKEN_CHUNK, min(max(assignments), 1 << 20)), hidden), k)
    t_exp = _timeit(experts_fn(hidden, inter, [int(a) for a in assignments]), xe, wg, wu, wd, repeat=repeat)
    total_assign = sum(assignments)
    return dict(attention_us=t_att["median_s"] * 1e6, router_us=t_router["median_s"] * 1e6, experts_us=t_exp["median_s"] * 1e6,
                attention_router_flops=(4 * tokens * hidden * (heads * head_dim + kv_heads * head_dim) + 4 * tokens * context * heads * head_dim
                                        + 5 * heads * tokens * context + 2 * tokens * hidden * model["experts"]),
                expert_flops=6.0 * total_assign * hidden * inter, tokens=tokens, assignments=total_assign, context=context)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--schedules", type=Path, help="manifest written by fig23_tpu_endtoend/make_schedules.py (default: schedules/e2e_<mesh>/manifest.json next to the spec)")
    add_mesh_args(ap)
    ap.add_argument("--models", help="comma-separated filter: qwen3_32b,qwen3_30b_a3b")
    ap.add_argument("--phases", help="comma-separated filter: prefill,decode")
    ap.add_argument("--batches", help="comma-separated batch filter")
    ap.add_argument("--methods", help="comma-separated method filter for the communication schedules")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--inner-repeat", type=int, default=5)
    ap.add_argument("--retry-failed", action="store_true", help="rerun cases recorded as failed")
    ap.add_argument("--skip-compute", action="store_true")
    ap.add_argument("--skip-comm", action="store_true")
    ap.add_argument("--max-card-gb", type=float, default=4.0)
    ap.add_argument("--grouping", choices=("direction", "exact"), default="direction", help="ppermute grouping of the executor")
    ap.add_argument("--results", type=Path, default=Path("measured"))
    args = ap.parse_args()
    maybe_init_distributed()
    mesh = mesh_from_args(args)
    spec = json.loads(args.spec.read_text())
    mesh_name = f"{mesh.shape['row']}x{mesh.shape['col']}"
    out_dir = args.results / mesh_name; out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "layer_bench.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    writer = jax.process_index() == min(d.process_index for d in mesh.devices.flat)
    models = [m for m in spec["models"] if not args.models or m in args.models.split(",")]

    def selected(case) -> bool:
        return (not args.phases or case["phase"] in args.phases.split(",")) and (not args.batches or str(case["batch"]) in args.batches.split(","))

    def save():
        if writer:
            out_path.write_text(json.dumps(results, indent=1))

    # 1. compute on the writer host's first device (the lowest process that owns a device of
    #    the mesh: on a sub-mesh that need not be process 0, and only the writer saves)
    if not args.skip_compute and writer:
        for name in models:
            model = spec["models"][name]
            for case in model["cases"]:
                key = f"compute_{name}_{case['phase']}_bs{case['batch']}"
                if (key in results and not (args.retry_failed and results[key].get("status") == "failed")) or not selected(case):
                    continue
                started = time.perf_counter()
                try:
                    r = bench_dense(model, case, args.repeat) if model["kind"] == "dense" else bench_moe(model, case, args.repeat)
                    r["status"] = "ok"
                except Exception as error:  # noqa: BLE001  (out of memory on the big prefill cases)
                    r = dict(status="failed", error=f"{type(error).__name__}: {error}"[:300])
                r["wall_s"] = time.perf_counter() - started
                results[key] = r; save()
                print(key, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k != "error"}, flush=True)
    # 2. communication: every schedule of the manifest through the ppermute executor
    man_path = args.schedules or (args.spec.parent / "schedules" / f"e2e_{spec['mesh']}" / "manifest.json")
    if not args.skip_comm and man_path.exists():
        man = json.loads(man_path.read_text())
        for c in man["cases"]:
            if c.get("status") != "ok" or (args.models and c["model"] not in args.models.split(",")) or not selected(c):
                continue
            if args.methods and c["method"] not in args.methods.split(","):
                continue
            key = f"comm_{c['name']}"
            if key in results:
                continue
            sched = json.loads((man_path.parent / c["schedule"]).read_text())
            if run_schedule.max_card_bytes(sched) / 1024 ** 3 > args.max_card_gb:
                results[key] = dict(status="skipped", reason="per-card volume above --max-card-gb"); save(); continue
            r = run_schedule.run_case(mesh, sched, args.repeat, 2, args.grouping, args.inner_repeat)
            r["status"] = "ok"; r["meshsim_ns"] = c.get("meshsim_ns"); r["hw_model_ns"] = c.get("hw_model_ns"); r["mode"] = c.get("mode")
            results[key] = r; save()
            if writer:
                print(key, f"median {r['median_us']:.1f} us (meshsim {c.get('meshsim_ns', 0) / 1e3:.1f})", flush=True)
    sync_all_hosts()
    if writer:
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
