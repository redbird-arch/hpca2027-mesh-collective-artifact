"""Analytical compute and Qwen HumanEval trace preparation.

The experiment intentionally has no compute/communication overlap.  This
module therefore reports exposed compute time directly from operation counts;
communication time is supplied separately by MeshSim.  The dense model follows
Megatron tensor + sequence parallelism: two AllGathers and two ReduceScatters
of the full activation per layer (counted in ``run_endtoend.summarize``).
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SOURCE_RANKS = 128
TARGET_RANKS = 32
SOURCE_RANKS_PER_TARGET = SOURCE_RANKS // TARGET_RANKS


@dataclass(frozen=True)
class Hardware:
    peak_bf16_tflops: float
    utilization: float

    @property
    def effective_tflops(self) -> float:
        return self.peak_bf16_tflops * self.utilization

    @property
    def flops_per_ns(self) -> float:
        # 1 TFLOP/s = 1000 FLOP/ns.
        return self.effective_tflops * 1000.0

    def time_ns(self, flops: float) -> float:
        if flops < 0:
            raise ValueError("FLOPs must be nonnegative")
        if self.flops_per_ns <= 0:
            raise ValueError("effective compute capability must be positive")
        return flops / self.flops_per_ns


@dataclass(frozen=True)
class TraceCase:
    phase: str
    batch_size: int
    layer: int
    sample_index: int
    source_path: Path
    source_batch_size: int
    scale: int
    construction: str
    assignment_matrix_128: tuple[tuple[int, ...], ...]
    assignment_matrix_32: tuple[tuple[int, ...], ...]
    sequence_length: float
    context_length: float
    global_sequences: int
    global_tokens: float

    @property
    def row_tokens_32(self) -> tuple[float, ...]:
        return tuple(sum(row) / 8.0 for row in self.assignment_matrix_32)

    @property
    def column_assignments_32(self) -> tuple[int, ...]:
        return tuple(
            sum(self.assignment_matrix_32[row][col] for row in range(TARGET_RANKS))
            for col in range(TARGET_RANKS)
        )


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def read_integer_matrix(path: Path, expected_size: int = SOURCE_RANKS) -> list[list[int]]:
    with path.open(newline="") as handle:
        matrix = [[int(value) for value in row] for row in csv.reader(handle) if row]
    if len(matrix) != expected_size:
        raise ValueError(f"{path} has {len(matrix)} rows; expected {expected_size}")
    for index, row in enumerate(matrix):
        if len(row) != expected_size:
            raise ValueError(
                f"{path} row {index} has {len(row)} columns; expected {expected_size}"
            )
        if any(value < 0 for value in row):
            raise ValueError(f"{path} contains a negative entry")
    return matrix


def scale_matrix(matrix: Iterable[Iterable[int]], factor: int) -> list[list[int]]:
    if factor <= 0:
        raise ValueError("matrix scale must be a positive integer")
    return [[int(value) * factor for value in row] for row in matrix]


def aggregate_128_to_32(matrix: list[list[int]]) -> list[list[int]]:
    """Map four adjacent source ranks and experts to each target card."""
    if len(matrix) != SOURCE_RANKS or any(len(row) != SOURCE_RANKS for row in matrix):
        raise ValueError("128-to-32 aggregation requires a 128x128 matrix")
    result = []
    width = SOURCE_RANKS_PER_TARGET
    for target_row in range(TARGET_RANKS):
        source_rows = range(target_row * width, (target_row + 1) * width)
        row = []
        for target_col in range(TARGET_RANKS):
            source_cols = range(target_col * width, (target_col + 1) * width)
            row.append(
                sum(matrix[src][dst] for src in source_rows for dst in source_cols)
            )
        result.append(row)
    if sum(map(sum, result)) != sum(map(sum, matrix)):
        raise AssertionError("128-to-32 aggregation did not preserve assignments")
    return result


def transpose(matrix: Iterable[Iterable[int]]) -> list[list[int]]:
    rows = [list(row) for row in matrix]
    return [list(row) for row in zip(*rows)]


def write_meshsim_matrix(path: Path, matrix: Iterable[Iterable[int]]) -> None:
    rows = [list(row) for row in matrix]
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError("MeshSim AllToAllV input must be a square matrix")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_card", *[f"destination_card_{i}" for i in range(len(rows))]])
        for source, row in enumerate(rows):
            writer.writerow([source, *row])


def _sample_path(root: Path, phase: str, batch: int, layer: int, sample: int) -> Path:
    prefix = phase.title()
    requested = root / f"{phase}_bs{batch}" / f"{prefix}_BS{batch}_Layer{layer}_{sample}.csv"
    if requested.is_file():
        return requested
    candidates = sorted(
        (root / f"{phase}_bs{batch}").glob(f"{prefix}_BS{batch}_Layer{layer}_*.csv"),
        key=lambda path: int(re.search(r"_(\d+)\.csv$", path.name).group(1)),
    )
    if not candidates:
        raise FileNotFoundError(
            f"no {phase} BS{batch} layer {layer} traces under {root}"
        )
    return candidates[sample % len(candidates)]


def load_trace_case(
    root: Path,
    phase: str,
    batch_size: int,
    layer: int,
    sample_index: int = 0,
    *,
    prefill_base_batch: int = 1,
    decode_base_batch: int = 8,
    native_decode_batches: Iterable[int] = (8, 32, 128, 512),
    top_k: int = 8,
) -> TraceCase:
    if phase not in {"prefill", "decode"}:
        raise ValueError(f"unknown phase {phase!r}")
    if batch_size <= 0 or layer <= 0:
        raise ValueError("batch size and layer must be positive")

    if phase == "prefill":
        source_batch = prefill_base_batch
    elif batch_size in set(native_decode_batches):
        source_batch = batch_size
    else:
        source_batch = decode_base_batch
    if batch_size % source_batch:
        raise ValueError(
            f"BS{batch_size} is not an integer multiple of source BS{source_batch}"
        )
    scale = batch_size // source_batch
    source_path = _sample_path(root, phase, source_batch, layer, sample_index)
    raw = read_integer_matrix(source_path)
    scaled = scale_matrix(raw, scale)
    merged = aggregate_128_to_32(scaled)
    total_assignments = sum(map(sum, scaled))
    global_tokens = total_assignments / float(top_k)
    global_sequences = SOURCE_RANKS * batch_size
    sequence_length = global_tokens / global_sequences

    if phase == "prefill":
        context_length = sequence_length
    else:
        prefill_path = _sample_path(
            root, "prefill", prefill_base_batch, layer, sample_index
        )
        prefill = read_integer_matrix(prefill_path)
        prefill_tokens = sum(map(sum, prefill)) / float(top_k)
        context_length = prefill_tokens / (SOURCE_RANKS * prefill_base_batch)

    construction = (
        "native" if scale == 1 else f"scaled_from_{phase}_bs{source_batch}_x{scale}"
    )
    return TraceCase(
        phase=phase,
        batch_size=batch_size,
        layer=layer,
        sample_index=sample_index,
        source_path=source_path,
        source_batch_size=source_batch,
        scale=scale,
        construction=construction,
        assignment_matrix_128=tuple(tuple(row) for row in scaled),
        assignment_matrix_32=tuple(tuple(row) for row in merged),
        sequence_length=sequence_length,
        context_length=context_length,
        global_sequences=global_sequences,
        global_tokens=global_tokens,
    )


def attention_flops(
    model: dict,
    tokens: float,
    context_length: float,
    *,
    parallel_degree: int = 1,
) -> float:
    """Q/K/V/O, score/value matmuls, and softmax FLOPs per rank.

    The dense TP=32 model assigns zero cost to KV replication.
    Equivalently, all logical attention FLOPs are ideally divided by TP even
    when the physical KV-head count is smaller than TP.
    """
    hidden = int(model["hidden_size"])
    heads = int(model["num_attention_heads"])
    kv_heads = int(model["num_key_value_heads"])
    head_dim = int(model["head_dim"])
    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    projections = (
        2.0 * tokens * hidden * (q_width + 2 * kv_width)
        + 2.0 * tokens * q_width * hidden
    )
    score_and_value = 4.0 * tokens * context_length * q_width
    softmax = 5.0 * heads * tokens * context_length
    return (projections + score_and_value + softmax) / parallel_degree


def dense_layer_compute(
    model: dict,
    trace: TraceCase,
    hardware: Hardware,
    tp_degree: int,
) -> dict[str, float]:
    tokens = trace.global_tokens
    hidden = int(model["hidden_size"])
    intermediate = int(model["intermediate_size"])
    attention = attention_flops(
        model, tokens, trace.context_length, parallel_degree=tp_degree
    )
    # Qwen's SwiGLU MLP has gate, up, and down projections.
    mlp = 6.0 * tokens * hidden * intermediate / tp_degree
    norm_residual = 10.0 * tokens * hidden / tp_degree
    attention += norm_residual / 2.0
    mlp += norm_residual / 2.0
    return {
        "attention_flops": attention,
        "mlp_flops": mlp,
        "attention_compute_ns": hardware.time_ns(attention),
        "mlp_compute_ns": hardware.time_ns(mlp),
    }


def moe_layer_compute(model: dict, trace: TraceCase, hardware: Hardware) -> dict[str, float]:
    hidden = int(model["hidden_size"])
    intermediate = int(model["moe_intermediate_size"])
    experts = int(model["num_experts"])
    max_source_tokens = max(trace.row_tokens_32)
    max_destination_assignments = max(trace.column_assignments_32)

    attention_router = attention_flops(
        model, max_source_tokens, trace.context_length
    )
    attention_router += 2.0 * max_source_tokens * hidden * experts
    attention_router += 5.0 * max_source_tokens * hidden

    # assignment count already includes top-k; do not multiply by top-k again.
    expert = 6.0 * max_destination_assignments * hidden * intermediate
    expert += 5.0 * max_source_tokens * hidden
    return {
        "max_source_tokens": max_source_tokens,
        "max_destination_assignments": float(max_destination_assignments),
        "attention_router_flops": attention_router,
        "expert_flops": expert,
        "attention_router_compute_ns": hardware.time_ns(attention_router),
        "expert_compute_ns": hardware.time_ns(expert),
    }


def matrix_bytes(
    assignment_matrix: Iterable[Iterable[int]], payload_bytes: int
) -> list[list[int]]:
    if payload_bytes <= 0:
        raise ValueError("payload bytes must be positive")
    return [[int(value) * payload_bytes for value in row] for row in assignment_matrix]


def matrix_volume(matrix: Iterable[Iterable[int]]) -> tuple[int, int, int]:
    rows = [list(row) for row in matrix]
    total = sum(map(sum, rows))
    local = sum(rows[index][index] for index in range(len(rows)))
    return total, local, total - local
