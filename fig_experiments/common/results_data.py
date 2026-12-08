"""Accessors used by the plotting scripts for results that are not in ``manifests/all.tsv``.

* series methods (BALD with backtracking ``bald_bt`` and ``water``) of the size, single-fault,
  shape and OLMoE experiments: ``results/<figure>/results.json``;
* multi-fault patterns (two links, two nodes, 2x2 block): ``results/<figure>/results.json`` of
  the fault figures, records whose ``kind`` is a multi-fault kind;
* large shapes: ``results/<figure>/results.json`` of the shape figures, ``kind == "large"``.
"""
from __future__ import annotations

import json

import ae

SERIES_SOURCE = {
    "synthetic_ag": "fig11_allgather_sizes", "failure_ag": "fig12_allgather_faults", "shape_ag": "fig13_allgather_shapes",
    "synthetic_at": "fig14_alltoall_sizes", "failure_at": "fig15_alltoall_faults", "shape_at": "fig16_alltoall_shapes",
    "olmoe": "fig17_alltoallv_olmoe",
}
PATTERN_SOURCE = {"ag5x9": "fig12_allgather_faults", "at5x7": "fig15_alltoall_faults", "atv4x8": "fig18_alltoallv_faults"}
SCALABILITY_SOURCES = ("fig13_allgather_shapes", "fig16_alltoall_shapes")
DISPLAY_NAMES = {"bald_bt": "BALD-BT", "water": "Water"}
METHOD_STYLES = {"bald_bt": ("#AA4499", "p", 5.5), "water": ("#E63946", "P", 5.0)}
MULTI_FAULT_KINDS = (("links2", "Two links (2L)", "2L"), ("nodes2", "Two nodes (2N)", "2N"), ("cluster", "Clustered (C)", "C"))


def records(name: str) -> list[dict]:
    path = ae.RESULTS / name / "results.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run the experiment first (run.sh)")
    return [r for r in json.loads(path.read_text()).values() if r.get("status") == "completed"]


def _series_key(suite: str, record: dict) -> str | None:
    if suite.startswith("synthetic"):
        return repr(ae.data_kb(record['data']))
    if suite.startswith("failure"):
        case = record["case_id"]
        return case[len("fault_"):] if case.startswith(("fault_node_", "fault_link_")) else None
    if suite.startswith("shape"):
        return record["mesh"] if record["case_class"] == "shape" else None
    return record["case_id"]


def _series(suite: str, method: str, field: str) -> dict[str, float]:
    out = {}
    for record in records(SERIES_SOURCE[suite]):
        key = _series_key(suite, record)
        if record["method"] == method and key is not None and record.get(field):
            out[key] = float(record[field])
    return out


def series_bandwidth(suite: str, method: str) -> dict[str, float]:
    """{case key: effective bandwidth GB/s}.  Keys: sizes in KB, ``node_<n>`` / ``link_<u>_<v>``,
    ``<rows>x<cols>``, or ``<phase>_<layer>``."""
    return _series(suite, method, "bandwidth_GBps")


def series_makespan_ns(suite: str, method: str) -> dict[str, float]:
    return _series(suite, method, "sim_time_ns")


def fault_patterns(suite: str) -> dict[str, dict[str, dict]]:
    """{pattern: {method: record}} of the multi-fault (and, for atv4x8, single-fault) cases."""
    kinds = {"healthy", "links2", "nodes2", "cluster", "node", "link"}
    out: dict[str, dict[str, dict]] = {}
    for record in records(PATTERN_SOURCE[suite]):
        if record["kind"] in kinds:
            out.setdefault(record["pattern"], {})[record["method"]] = record
    return out


def multi_fault_sections(suite: str):
    data = fault_patterns(suite)
    sections = []
    for kind, title, prefix in MULTI_FAULT_KINDS:
        names = sorted((p for p in data if p.startswith(kind + "_")), key=lambda p: int(p.rsplit("_", 1)[1]))
        if names:
            sections.append((kind, title, prefix, names))
    return sections


def scalability_rows() -> list[dict]:
    rows = []
    for name in SCALABILITY_SOURCES:
        path = ae.RESULTS / name / "results.json"
        if path.exists():
            rows += [r for r in json.loads(path.read_text()).values() if r.get("status") == "completed" and r["kind"] == "large"]
    return rows
