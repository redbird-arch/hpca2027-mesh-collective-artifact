"""Shared AllToAllV demand loading, normalization, and scaling."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Mapping, TypeAlias


DemandKey: TypeAlias = tuple[int, int]
FilePath: TypeAlias = str | Path


@dataclass(frozen=True)
class PreparedDemands:
    """Positive nonlocal live demands expressed in bits."""

    bits: dict[DemandKey, int]
    input_total_bits: int
    routed_total_bits: int
    dropped_local_bits: int
    dropped_unavailable_bits: int
    scaled_from_bits: int
    scale: Fraction

    @property
    def was_scaled(self) -> bool:
        return self.scale != 1


def load_demands_json(filename: FilePath) -> dict[DemandKey, int]:
    """Load sparse AllToAllV demands from a list or pair-key mapping."""
    with open(filename) as handle:
        data = json.load(handle)
    result: dict[DemandKey, int] = {}
    if isinstance(data, list):
        for item in data:
            key = int(item["src"]), int(item["dst"])
            result[key] = result.get(key, 0) + int(item["volume"])
    elif isinstance(data, dict):
        for raw_key, raw_volume in data.items():
            src, dst = str(raw_key).replace("->", ",").split(",")
            key = int(src), int(dst)
            result[key] = result.get(key, 0) + int(raw_volume)
    else:
        raise ValueError("JSON must be a list or mapping")
    return result


def load_demands_matrix_csv(filename: FilePath) -> dict[DemandKey, int]:
    """Load a ``source_card,destination_card_*`` integer matrix CSV."""
    result: dict[DemandKey, int] = {}
    with open(filename, newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError("matrix CSV is empty") from error
        if not header or header[0] != "source_card":
            raise ValueError(
                "matrix CSV first column must be named source_card"
            )
        destinations: list[int] = []
        for name in header[1:]:
            if not name.startswith("destination_card_"):
                raise ValueError(
                    "matrix CSV destination columns must be named "
                    "destination_card_<id>"
                )
            destinations.append(int(name.rsplit("_", 1)[-1]))
        if len(destinations) != len(set(destinations)):
            raise ValueError("matrix CSV has duplicate destination columns")

        seen_sources: set[int] = set()
        for row_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) - 1 != len(destinations):
                raise ValueError(
                    f"matrix CSV row {row_number} width does not match header"
                )
            src = int(row[0])
            if src in seen_sources:
                raise ValueError(
                    f"matrix CSV has duplicate source row {src}"
                )
            seen_sources.add(src)
            for dst, raw_volume in zip(destinations, row[1:]):
                volume = int(raw_volume)
                if volume:
                    result[src, dst] = volume
    return result


def load_demands(
    *,
    matrix_csv: FilePath | None = None,
    demands_json: FilePath | None = None,
) -> dict[DemandKey, int]:
    """Load exactly one supported AllToAllV file format."""
    provided = int(matrix_csv is not None) + int(demands_json is not None)
    if provided != 1:
        raise ValueError(
            "choose exactly one AllToAllV input: matrix_csv or demands_json"
        )
    if matrix_csv is not None:
        return load_demands_matrix_csv(matrix_csv)
    assert demands_json is not None
    return load_demands_json(demands_json)


def _scale_to_exact_total(
    demands: Mapping[DemandKey, int],
    target_total_bits: int,
) -> dict[DemandKey, int]:
    """Scale positive integer demands to an exact aggregate with low error."""
    current_total = sum(demands.values())
    if target_total_bits <= current_total:
        return dict(demands)
    if target_total_bits < len(demands):
        raise ValueError(
            "target total is too small to preserve every positive demand"
        )

    scaled: dict[DemandKey, int] = {}
    remainders: list[tuple[int, DemandKey]] = []
    assigned = 0
    for key in sorted(demands):
        numerator = demands[key] * target_total_bits
        quotient, remainder = divmod(numerator, current_total)
        scaled[key] = quotient
        assigned += quotient
        remainders.append((remainder, key))

    for _remainder, key in sorted(
        remainders,
        key=lambda item: (-item[0], item[1]),
    )[: target_total_bits - assigned]:
        scaled[key] += 1
    if any(volume <= 0 for volume in scaled.values()):
        raise ValueError("scaling removed a positive AllToAllV demand")
    if sum(scaled.values()) != target_total_bits:
        raise AssertionError("AllToAllV scaling did not reach the target")
    return scaled


def prepare_demands(
    mesh,
    demands: Mapping[DemandKey, int],
    *,
    volume_scale_bits: int = 1,
    min_total_bits: int = 0,
    drop_unavailable_demands: bool = True,
    allow_empty: bool = False,
) -> PreparedDemands:
    """Normalize raw volumes to positive, nonlocal, live bit demands."""
    if volume_scale_bits <= 0:
        raise ValueError("volume_scale_bits must be positive")
    if min_total_bits < 0:
        raise ValueError("min_total_bits must be nonnegative")

    live_nodes = set(mesh.alive_card_ids())
    node_count = mesh.num_cards
    normalized: dict[DemandKey, int] = {}
    input_total = 0
    local = 0
    unavailable = 0
    for raw_key, raw_volume in demands.items():
        if len(raw_key) != 2:
            raise ValueError("demand key must be (src,dst)")
        src, dst = int(raw_key[0]), int(raw_key[1])
        volume = int(raw_volume)
        if volume < 0:
            raise ValueError("demand volume must be nonnegative")
        bits = volume * volume_scale_bits
        input_total += bits
        if bits == 0:
            continue
        if not (0 <= src < node_count and 0 <= dst < node_count):
            raise ValueError(f"demand {src}->{dst} is outside the mesh")
        if src == dst:
            local += bits
            continue
        if src not in live_nodes or dst not in live_nodes:
            if drop_unavailable_demands:
                unavailable += bits
                continue
            raise ValueError(f"demand {src}->{dst} uses a failed node")
        key = src, dst
        normalized[key] = normalized.get(key, 0) + bits

    if not normalized:
        if allow_empty:
            return PreparedDemands(
                bits={}, input_total_bits=input_total, routed_total_bits=0,
                dropped_local_bits=local, dropped_unavailable_bits=unavailable,
                scaled_from_bits=0, scale=Fraction(1),
            )
        raise ValueError(
            "at least one positive nonlocal live demand is required"
        )
    normalized = dict(sorted(normalized.items()))
    before_scaling = sum(normalized.values())
    target = max(before_scaling, int(min_total_bits))
    scaled = _scale_to_exact_total(normalized, target)
    return PreparedDemands(
        bits=scaled,
        input_total_bits=input_total,
        routed_total_bits=sum(scaled.values()),
        dropped_local_bits=local,
        dropped_unavailable_bits=unavailable,
        scaled_from_bits=before_scaling,
        scale=Fraction(target, before_scaling),
    )


__all__ = [
    "DemandKey",
    "PreparedDemands",
    "load_demands",
    "load_demands_json",
    "load_demands_matrix_csv",
    "prepare_demands",
]
