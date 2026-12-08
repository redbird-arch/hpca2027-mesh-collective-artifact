#!/usr/bin/env python3
"""Fig. 23, step 1 (no TPU needed): the layer specification and the collective schedules of
the four end-to-end panels on the 4x4 slice.

Panels: dense (Qwen3-32B, tensor parallel) prefill batch 4 and MoE (Qwen3-30B-A3B, expert
parallel) decode batch 512 on the healthy slice; dense decode batch 32 and MoE prefill
batch 16 with link 9-10 failed.

``layer_spec_4x4.json`` holds, per workload, the real per-card token and expert-assignment
counts of the HumanEval traces folded onto the 16 cards, the activation / dispatch volumes
the collectives move and the analytical FLOP counts.  ``schedules/e2e_4x4`` holds one
executor schedule per collective and method (dense: the AllGather of the full activation;
MoE: the dispatch and the combine AllToAllV) with the link-level prediction and, for
hardware-routed baselines, the hardware model.

    python fig_experiments/fig23_tpu_endtoend/make_schedules.py

Output: ``results/tpu/fig23/``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common/tpu"))
import predict  # noqa: E402
from endtoend.model import load_json, load_trace_case, attention_flops  # noqa: E402

E2E = predict.APP / "endtoend"
MESH = f"{predict.ROWS}x{predict.COLS}"
CARDS = predict.ROWS * predict.COLS
MAX_CARD_GB = 4.0        # a card never sends or receives more than this in one round (16 GB of memory per chip)
DENSE, MOE = "qwen3_32b", "qwen3_30b_a3b"
# (fault pattern, failed links, model, phase, batch, methods)
PANELS = (
    ("healthy", [], DENSE, "prefill", 4, ("wheel", "bald", "twodring", "tidalmesh", "mpiring")),
    ("healthy", [], MOE, "decode", 512, ("water", "bald", "v_pairwise4", "v_mpiring")),
    ("link9-10", [(9, 10)], DENSE, "decode", 32, ("wheel", "bald", "tacos", "multitree", "mpiring")),
    ("link9-10", [(9, 10)], MOE, "prefill", 16, ("water", "bald", "v_pairwise4", "v_mpiring")),
)
OUT = predict.RESULTS / "fig23"


def fold_matrix(matrix, groups: int):
    """Sum an n x n matrix into groups x groups blocks of consecutive rows/columns."""
    n = len(matrix); w = n // groups
    return [[sum(matrix[s][d] for s in range(gs * w, gs * w + w) for d in range(gd * w, gd * w + w))
             for gd in range(groups)] for gs in range(groups)]


def layer_spec() -> dict:
    config = load_json(E2E / "configs/default.json")
    dense = load_json(E2E / config["dense"]["model"])
    moe = load_json(E2E / config["moe"]["model"])
    workload = config["workload"]
    trace_root = (predict.SRC / workload["trace_root"]).resolve()
    dtype_bytes = int(config["accelerator"]["dtype_bytes"])
    top_k = int(moe["num_experts_per_tok"])

    def trace(phase, batch):
        return load_trace_case(trace_root, phase, batch, 1, int(workload["sample_index"]),
                               prefill_base_batch=int(workload["prefill_base_batch"]), decode_base_batch=int(workload["decode_base_batch"]),
                               native_decode_batches=workload["native_decode_batches"], top_k=top_k)
    spec = dict(mesh=MESH, cards=CARDS, dtype_bytes=dtype_bytes, models={})

    # dense model, tensor parallel over all cards; two AllGathers + two ReduceScatters per layer
    cases = []
    for _pattern, _links, model, phase, batch, _methods in PANELS:
        if model != DENSE:
            continue
        tr = trace(phase, batch)
        tokens = tr.global_tokens
        hidden, inter = int(dense["hidden_size"]), int(dense["intermediate_size"])
        cases.append(dict(phase=phase, batch=batch, tokens=int(round(tokens)), context=tr.context_length,
                          activation_bytes=int(round(tokens * hidden * dtype_bytes)),
                          attention_flops_per_rank=attention_flops(dense, tokens, tr.context_length, parallel_degree=CARDS),
                          mlp_flops_per_rank=6.0 * tokens * hidden * inter / CARDS))
    spec["models"][DENSE] = dict(kind="dense", tp=CARDS, hidden=int(dense["hidden_size"]), heads=int(dense["num_attention_heads"]),
                                 kv_heads=int(dense["num_key_value_heads"]), head_dim=int(dense["head_dim"]),
                                 intermediate=int(dense["intermediate_size"]), layers=int(dense["num_hidden_layers"]), cases=cases)

    # MoE model, expert parallel over all cards: 128 experts, 128/cards per card; the 128-rank
    # trace matrix (source rank x expert) is folded onto the cards
    experts = int(moe["num_experts"]); per_card = experts // CARDS
    payload = int(config["moe"]["payload_bytes_per_assignment"])
    cases = []
    for _pattern, _links, model, phase, batch, _methods in PANELS:
        if model != MOE:
            continue
        tr = trace(phase, batch)
        m128 = [list(r) for r in tr.assignment_matrix_128]
        ranks = 128 // CARDS
        card_tokens = [sum(sum(m128[s]) for s in range(c * ranks, c * ranks + ranks)) / top_k for c in range(CARDS)]
        expert_assignments = [[sum(m128[s][e] for s in range(128)) for e in range(c * per_card, (c + 1) * per_card)] for c in range(CARDS)]
        dispatch = [[v * payload for v in row] for row in fold_matrix(m128, CARDS)]
        combine = [list(col) for col in zip(*dispatch)]
        cases.append(dict(phase=phase, batch=batch, layer=1, context=tr.context_length, card_tokens=card_tokens,
                          expert_assignments=expert_assignments, dispatch_bytes=dispatch, combine_bytes=combine))
    spec["models"][MOE] = dict(kind="moe", ep=CARDS, hidden=int(moe["hidden_size"]), heads=int(moe["num_attention_heads"]),
                               kv_heads=int(moe["num_key_value_heads"]), head_dim=int(moe["head_dim"]), experts=experts,
                               experts_per_card=per_card, top_k=top_k, moe_intermediate=int(moe["moe_intermediate_size"]),
                               layers=int(moe["num_hidden_layers"]), payload_bytes=payload, cases=cases)
    return spec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = layer_spec()
    (OUT / f"layer_spec_{MESH}.json").write_text(json.dumps(spec, indent=1))
    print(f"wrote {OUT / f'layer_spec_{MESH}.json'}")
    out = OUT / "schedules" / f"e2e_{MESH}"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    cases = json.loads(manifest_path.read_text())["cases"] if manifest_path.exists() else []
    known = {c["name"] for c in cases}
    plan = []
    for pattern, links, model, phase, batch, methods in PANELS:
        case = next(c for c in spec["models"][model]["cases"] if (c["phase"], c["batch"]) == (phase, batch))
        suffix = "" if pattern == "healthy" else f"_{pattern}"
        tag = f"{model}_{phase}_bs{batch}"
        meta = dict(model=model, phase=phase, batch=batch, pattern=pattern)
        if model == DENSE:
            for m in methods:
                plan.append((f"{tag}_allgather_{m}{suffix}", "allgather", m, links, case["activation_bytes"] * 8, None, meta))
        else:
            for stage in ("dispatch", "combine"):
                matrix = case[f"{stage}_bytes"]
                demands = {(s, d): matrix[s][d] for s in range(CARDS) for d in range(CARDS) if s != d and matrix[s][d] > 0}
                for m in methods:
                    plan.append((f"{tag}_{stage}_{m}{suffix}", "alltoallv", m, links, 0, demands, meta))
    for index, (name, collective, method, links, data_bits, demands, meta) in enumerate(plan, 1):
        if name in known:
            continue
        record = predict.make_case(out, name, collective, method, links, data_bits, demands, meta)
        record["card_gb"] = predict.max_card_bytes(json.loads((out / record["schedule"]).read_text())) / 1024 ** 3
        if record["card_gb"] > MAX_CARD_GB:
            record["status"] = "too_large"
        cases.append(record)
        predict.write_manifest(manifest_path, cases)
        print(f"[{index}/{len(plan)}] {name}: {record['status']}, {record['rounds']} rounds ({record['lowering']}), "
              f"predicted {predict.predicted_ns(record) / 1e6:.3f} ms", flush=True)
    print(f"manifest: {manifest_path} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
