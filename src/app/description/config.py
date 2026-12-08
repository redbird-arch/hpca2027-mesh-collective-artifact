"""Config builders for MeshSim and BookSim.

Read a baseline cfg file, apply Python-level overrides, write the resulting
cfg in the backend's native syntax. Comments in the base file are dropped;
a single ``generated from ...`` header replaces them.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any


__all__ = ["meshsim_config", "booksim_config"]


def meshsim_config(
    base: str | Path,
    directory: str | Path,
    name: str,
    **overrides: Any,
) -> Path:
    """Read ``base``, apply ``overrides``, write to ``<directory>/<name>``.

    MeshSim cfg syntax: ``key = value`` per line, ``#`` comments.

    ``name`` must include the desired extension (e.g. ``"demo.cfg"``).
    Returns the written path.

    If you use ``Compute`` or ``Wait`` tasks, ``tensor_power`` /
    ``vector_power`` here should match the ``tensor_power_tops`` /
    ``vector_power_tops`` passed to ``TaskGraph.to_meshsim``.
    """
    base_path = Path(base)
    parsed = _parse(base_path.read_text(), comment_marker="#", strip_trailing_semicolon=False)
    final = _apply_overrides(parsed, overrides, _render_meshsim)
    target = _resolve_target(directory, name)
    _write(final, base_path, target, line_format="{key} = {value}", comment="#")
    return target


def booksim_config(
    base: str | Path,
    directory: str | Path,
    name: str,
    **overrides: Any,
) -> Path:
    """Read ``base``, apply ``overrides``, write to ``<directory>/<name>``.

    BookSim cfg syntax: ``key = value;`` per line, ``//`` comments.

    ``name`` must include the desired extension. Returns the written path.

    Pair this with ``TaskGraph.to_booksim``: ``channel_width`` here must
    match the ``flit_width`` passed to ``to_booksim``. Native multicast is
    enabled by default in generated cfgs.
    """
    base_path = Path(base)
    parsed = _parse(base_path.read_text(), comment_marker="//", strip_trailing_semicolon=True)
    final = _apply_overrides(parsed, overrides, _render_booksim)
    target = _resolve_target(directory, name)
    _write(final, base_path, target, line_format="{key} = {value};", comment="//")
    return target


# ---------------------------------------------------------------------------
# Parsing


def _parse(
    text: str,
    *,
    comment_marker: str,
    strip_trailing_semicolon: bool,
) -> "OrderedDict[str, str]":
    result: "OrderedDict[str, str]" = OrderedDict()
    for raw_line in text.splitlines():
        line = raw_line.split(comment_marker, 1)[0].strip()
        if not line:
            continue
        if strip_trailing_semicolon and line.endswith(";"):
            line = line[:-1].strip()
            if not line:
                continue
        if "=" not in line:
            raise ValueError(f"malformed cfg line: {raw_line!r}")
        key, _, value = line.partition("=")
        result[key.strip()] = value.strip()
    return result


# ---------------------------------------------------------------------------
# Rendering values from Python types to cfg strings


def _render_meshsim(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        # MeshSim doesn't currently use list-valued keys; render as a comma list
        # so downstream parsers see something reasonable if they ever do.
        return ",".join(_render_meshsim(v) for v in value)
    return _scalar_repr(value)


def _render_booksim(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, tuple)):
        # BookSim's list-valued keys (e.g. k_sizes) use {a,b,c}.
        return "{" + ",".join(_scalar_repr(v) for v in value) + "}"
    return _scalar_repr(value)


def _scalar_repr(value: Any) -> str:
    if isinstance(value, float):
        # Preserve the trailing ``.0`` to make floats visually distinct from ints.
        text = repr(value)
        return text
    return str(value)


# ---------------------------------------------------------------------------
# Override application + file writing


def _apply_overrides(
    parsed: "OrderedDict[str, str]",
    overrides: dict[str, Any],
    render,
) -> "OrderedDict[str, str]":
    out = OrderedDict(parsed)
    for key, value in overrides.items():
        out[key] = render(value)
    return out


def _write(
    parsed: "OrderedDict[str, str]",
    base: Path,
    target: Path,
    *,
    line_format: str,
    comment: str,
) -> None:
    lines = [f"{comment} generated from {base}"]
    for key, value in parsed.items():
        lines.append(line_format.format(key=key, value=value))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")


def _resolve_target(directory: str | Path, name: str) -> Path:
    if not name:
        raise ValueError("name must be non-empty")
    name_path = Path(name)
    if name_path.is_absolute():
        raise ValueError(f"name must not be an absolute path: {name!r}")
    return Path(directory) / name_path
