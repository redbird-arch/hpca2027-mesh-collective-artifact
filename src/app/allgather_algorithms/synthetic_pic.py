#!/usr/bin/env python3
"""Plot AllGather bandwidth from a unified ``synthetic.sh`` run.

The preferred input is ``runs/<run-id>/manifests/<mode>.tsv``.  Each manifest
row points at its combination-specific ``artifacts/.../results`` directory and
also supplies the frequency needed to convert BookSim cycles to nanoseconds.
The legacy ``--results-dir`` interface remains available for flat result sets.

Examples::

    python app/allgather_algorithms/synthetic_pic.py \
        --run-id full-5x9-booksim
    python app/allgather_algorithms/synthetic_pic.py \
        --run-root /path/to/runs/full-5x9-booksim --mode all
"""

import argparse
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

file_path = os.path.dirname(os.path.realpath(__file__))

# ----------------------------------------------------------------
# Result parsing
# ----------------------------------------------------------------

# File naming: allgather_{method}_{backend}_{R}x{C}_{bw}_{lat}_{size}kb.txt
FILE_PATTERN = re.compile(
    r"allgather_(?P<method>\w+)_(?P<backend>\w+)_"
    r"(?P<rows>\d+)x(?P<cols>\d+)_"
    r"(?P<bw>\d+)_(?P<lat>\d+)_"
    r"(?P<size_kb>\d+)kb(?:_fn\d+fl\d+)?\.txt$"
)

SIM_TIME_PATTERN = re.compile(r"Sim time:\s*([\d.]+)\s*ns")
BOOKSIM_CYCLES_PATTERN = re.compile(r"Sim cycles:\s*(\d+)")


def parse_result_file(path: Path, backend: str,
                      frequency_ghz: float) -> float | None:
    """Extract sim_time (ns) from a runner log file.

    MeshSim logs persist `Sim time: X ns` directly (see allgather_runner.py:262).
    BookSim logs only persist `Sim cycles: X` (see booksim_trace.py:302); the
    runner converts cycles -> ns via `sim_cycles / args.frequency` at print
    time (allgather_runner.py:463) but doesn't write the ns value to disk, so
    we have to redo that conversion here using the clock frequency.
    """
    text = path.read_text(encoding="utf-8", errors="replace")

    if backend == "booksim":
        m = BOOKSIM_CYCLES_PATTERN.search(text)
        if m:
            cycles = int(m.group(1))
            if cycles > 0:
                # ns = cycles / GHz  (cycles * 1e-9 s / (1/GHz * 1e-9 s)).
                return cycles / frequency_ghz
        return None

    # Default: MeshSim-style "Sim time: X ns" line.
    m = SIM_TIME_PATTERN.search(text)
    if m:
        return float(m.group(1))
    return None


def scan_result_files(
    result_files: list[tuple[Path, float]],
) -> dict:
    """Parse result files with their per-experiment clock frequencies.

    Returns ``{(backend, rows, cols, bw, lat, frequency):
    {method: {size_kb: sim_time_ns}}}``.
    """
    data = defaultdict(lambda: defaultdict(dict))
    for f, frequency_ghz in sorted(
        result_files, key=lambda item: str(item[0])
    ):
        m = FILE_PATTERN.match(f.name)
        if not m:
            continue
        backend = m.group("backend")
        sim_time = parse_result_file(f, backend, frequency_ghz)
        if sim_time is None or sim_time <= 0:
            continue
        cfg_key = (
            backend,
            int(m.group("rows")),
            int(m.group("cols")),
            int(m.group("bw")),
            int(m.group("lat")),
            frequency_ghz,
        )
        data[cfg_key][m.group("method")][int(m.group("size_kb"))] = sim_time
    return data


def scan_results(results_dir: Path, frequency_ghz: float) -> dict:
    """Recursively scan a legacy or unified results directory."""
    return scan_result_files([
        (path, frequency_ghz)
        for path in results_dir.rglob("*.txt")
        if path.is_file()
    ])


def manifest_result_files(
    manifest_path: Path,
    default_frequency_ghz: float,
) -> tuple[list[tuple[Path, float]], int]:
    """Resolve result logs using the manifest written by ``synthetic.sh``."""
    result_files: list[tuple[Path, float]] = []
    missing_result_dirs = 0
    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file, delimiter="\t")
        required = {"frequency", "artifact_dir"}
        missing_columns = required - set(reader.fieldnames or ())
        if missing_columns:
            raise SystemExit(
                f"Manifest {manifest_path} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        for row in reader:
            artifact_dir = Path(row["artifact_dir"])
            if not artifact_dir.is_absolute():
                artifact_dir = manifest_path.parent / artifact_dir
            results_dir = artifact_dir / "results"
            if not results_dir.is_dir():
                missing_result_dirs += 1
                continue
            frequency_text = row.get("frequency", "").strip()
            frequency_ghz = (
                float(frequency_text)
                if frequency_text
                else default_frequency_ghz
            )
            if frequency_ghz <= 0:
                raise SystemExit(
                    f"Invalid frequency {frequency_ghz} in {manifest_path}"
                )
            result_files.extend(
                (path, frequency_ghz)
                for path in results_dir.rglob("*.txt")
                if path.is_file()
            )
    return result_files, missing_result_dirs


# ----------------------------------------------------------------
# Bandwidth computation
# ----------------------------------------------------------------

def compute_bandwidth_gb_s(size_kb: int, sim_time_ns: float) -> float:
    """Effective bandwidth in GB/s = size_bytes / sim_time_seconds."""
    size_bytes = size_kb * 1024
    sim_time_s = sim_time_ns * 1e-9
    return size_bytes / sim_time_s / 1e9  # GB/s


def compute_optimal_bandwidth_gb_s(
    size_kb: int,
    rows: int,
    cols: int,
    bw_gbps: float,
    lat_ns: float,
) -> float:
    """Latency-hidden AllGather lower-bound bandwidth in GB/s.

    T_opt = D*(N-1)/(N*2*bw) + latency, with one startup latency only
    (matches --latency-hidden). bw is in Gbps = bits/ns.
    """
    N = rows * cols
    data_bits = size_kb * 1024 * 8
    t_opt_ns = data_bits * (N - 1) / (N * 2 * bw_gbps) + lat_ns
    return (size_kb * 1024) / t_opt_ns  # GB/s


def size_label(size_kb: int) -> str:
    if size_kb < 1024:
        return f"{size_kb}KB"
    elif size_kb < 1024 * 1024:
        mb = size_kb // 1024
        return f"{mb}MB"
    else:
        gb = size_kb // (1024 * 1024)
        return f"{gb}GB"


# ----------------------------------------------------------------
# Display names and styling
# ----------------------------------------------------------------

DISPLAY_NAMES = {
    "mpiring": "Ring",
    "twodring": "2D Ring",
    "multitree": "MultiTree",
    "tto": "TTO",
    "tidalmesh": "TidalMesh",
    "tacos": "TACOS",
    "ringbiodd": "RingBiodd",
    "fourlines": "FourLines",
    "bald": "BALD",
    "wheel": "Wheel",
    "domino": "Domino",
    "direct": "Direct",
    "directxy": "Direct XY-only",
    "wave": "Wave",
    "teccl": "TECCL",
    "taccl": "TACCL",
}

# Colors and markers — extend as needed
FILL_COLORS = [
    '#ff87ab', '#fcbf49', '#4cc9f0', '#f6f880', '#c77dff',
    '#3ef56c', '#ffb3c6', '#a8dadc', '#ffd6a5', '#b5e48c',
    '#d4a5ff', '#90e0ef', '#f4a261', '#80ed99', '#cdb4db',
]
LINE_COLORS = [
    '#ff5d8f', '#f77f00', '#118ab2', '#b5b50e', '#7b2cbf',
    '#1fb144', '#e63946', '#457b9d', '#e76f51', '#2d6a4f',
    '#6a0572', '#0077b6', '#bc6c25', '#2b9348', '#6d597a',
]
MARKERS = ['^', 'o', 'v', 'D', '*', 's', 'P', 'X', 'h', 'p', '<', '>', '8', 'H', 'd']
MARKER_SIZES = [14, 12, 14, 11, 16, 11, 13, 13, 13, 15, 14, 14, 13, 13, 12]

# Keep newly added methods visually stable instead of assigning their style
# from their changing position in the alphabetically sorted legend.
METHOD_STYLES = {
    "direct": {
        "line_color": "#111111",
        "fill_color": "#111111",
        "marker": "x",
        "marker_size": 15,
    },
    "directxy": {
        "line_color": "#d0007f",
        "fill_color": "#d0007f",
        "marker": "+",
        "marker_size": 15,
    },
}


# ----------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------

def plot_bandwidth(
    methods: dict[str, dict[int, float]],
    sizes_kb: list[int],
    title: str,
    output_stem: str,
    pic_dir: Path,
    rows: int | None = None,
    cols: int | None = None,
    bw_gbps: float | None = None,
    lat_ns: float | None = None,
):
    """
    Plot bandwidth vs message size.

    methods: {method_name: {size_kb: sim_time_ns}}
    """
    x = list(range(len(sizes_kb)))
    x_labels = [size_label(s) for s in sizes_kb]

    # Sort methods by display name for consistent ordering
    sorted_methods = sorted(methods.keys(),
                            key=lambda m: DISPLAY_NAMES.get(m, m))

    plt.figure(figsize=(20, 16))
    ax = plt.gca()

    for idx, method in enumerate(sorted_methods):
        bw_values = []
        for s in sizes_kb:
            sim_time = methods[method].get(s)
            if sim_time is not None:
                bw_values.append(compute_bandwidth_gb_s(s, sim_time))
            else:
                bw_values.append(np.nan)

        label = DISPLAY_NAMES.get(method, method)
        ci = idx % len(FILL_COLORS)
        style = METHOD_STYLES.get(method, {})
        line_color = style.get("line_color", LINE_COLORS[ci])
        fill_color = style.get("fill_color", FILL_COLORS[ci])
        marker = style.get("marker", MARKERS[idx % len(MARKERS)])
        marker_size = style.get(
            "marker_size", MARKER_SIZES[idx % len(MARKER_SIZES)]
        )
        plt.plot(
            x, bw_values,
            label=label,
            marker=marker,
            markersize=marker_size,
            color=line_color,
            markerfacecolor=fill_color,
            markeredgecolor=line_color,
            linestyle='-',
            markeredgewidth=3,
            linewidth=3,
        )

    if (rows is not None and cols is not None
            and bw_gbps is not None and lat_ns is not None):
        opt_bw = [
            compute_optimal_bandwidth_gb_s(s, rows, cols, bw_gbps, lat_ns)
            for s in sizes_kb
        ]
        max_opt_bw = max(opt_bw)
        ax.plot(
            x, opt_bw,
            label=f'{max_opt_bw:.1f} GB/s',
            color='red',
            linestyle=':',
            linewidth=3,
            marker=None,
        )

    plt.xticks(x, x_labels, rotation=25, fontsize=33)
    plt.yticks(fontsize=33)
    plt.xlabel('Message Size', fontsize=40, labelpad=-8)
    plt.ylabel('Bandwidth (GB/s)', fontsize=40)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    n_methods = len(sorted_methods)
    ncol = min(n_methods, 5)
    leg = ax.legend(
        fontsize=28, ncol=ncol, loc='upper center', frameon=False,
        handletextpad=0.3, columnspacing=0.8, labelspacing=0.2,
        bbox_to_anchor=(0.5, 1.1), borderpad=0,
    )

    plt.tight_layout()

    pic_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pic_dir / f"{output_stem}.pdf"
    png_path = pic_dir / f"{output_stem}.png"
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight', pad_inches=0.1,
                bbox_extra_artists=(leg,))
    plt.savefig(png_path, dpi=800, bbox_inches='tight', pad_inches=0.1,
                bbox_extra_artists=(leg,))
    plt.close()
    print(f"  Saved: {pdf_path}")
    print(f"  Saved: {png_path}")


# ----------------------------------------------------------------
# Speedup summary
# ----------------------------------------------------------------

def print_speedups(methods: dict[str, dict[int, float]],
                   sizes_kb: list[int]):
    """Print pairwise speedup of the best method over each other."""
    # Find the method with highest average bandwidth
    avg_bw = {}
    for method, size_map in methods.items():
        bws = [compute_bandwidth_gb_s(s, size_map[s])
               for s in sizes_kb if s in size_map]
        if bws:
            avg_bw[method] = np.mean(bws)

    if len(avg_bw) < 2:
        return

    best = max(avg_bw, key=avg_bw.get)
    best_label = DISPLAY_NAMES.get(best, best)

    print(f"\n  Speedup of {best_label} over others:")
    for method in sorted(methods.keys(),
                         key=lambda m: DISPLAY_NAMES.get(m, m)):
        if method == best:
            continue
        ratios = []
        for s in sizes_kb:
            t_best = methods[best].get(s)
            t_other = methods[method].get(s)
            if t_best and t_other:
                ratios.append(t_other / t_best)
        if ratios:
            label = DISPLAY_NAMES.get(method, method)
            print(f"    vs {label:12s}: "
                  f"min={min(ratios):.2f}x  max={max(ratios):.2f}x  "
                  f"mean={np.mean(ratios):.2f}x")


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot AllGather bandwidth from a synthetic.sh run.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--run-root",
        help="Unified run directory containing manifests/ and artifacts/.",
    )
    source.add_argument(
        "--results-dir",
        help="Legacy flat result directory, scanned recursively.",
    )
    parser.add_argument(
        "--run-id",
        default="default",
        help="Run under app/allgather_algorithms/runs/ (default: default).",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "backend"),
        default="all",
        help="Manifest to plot (default: all). Trace mode has no simulation results.",
    )
    parser.add_argument(
        "--manifest",
        help="Override the manifest path within the selected run.",
    )
    parser.add_argument(
        "--pic-dir",
        help="Plot output directory (default: <run-root>/pic).",
    )
    parser.add_argument("--frequency", type=float, default=1.0,
                        help="Fallback BookSim frequency for legacy results "
                             "or old manifests (default: 1.0 GHz). Unified "
                             "manifest rows use their recorded frequency.")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        global np, plt
        import numpy as np
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        raise SystemExit(
            f"Missing plotting dependency: {error.name}. "
            "Install numpy and matplotlib in the plotting environment."
        ) from error

    if args.frequency <= 0:
        raise SystemExit(f"--frequency must be positive, got {args.frequency}")

    if args.results_dir:
        results_dir = Path(args.results_dir).expanduser().resolve()
        if not results_dir.is_dir():
            raise SystemExit(f"Results directory not found: {results_dir}")
        data = scan_results(results_dir, args.frequency)
        pic_dir = (
            Path(args.pic_dir).expanduser().resolve()
            if args.pic_dir
            else results_dir.parent / "pic"
        )
        source_description = str(results_dir)
    else:
        run_root = (
            Path(args.run_root).expanduser().resolve()
            if args.run_root
            else (Path(file_path) / "runs" / args.run_id).resolve()
        )
        manifest_path = (
            Path(args.manifest).expanduser().resolve()
            if args.manifest
            else run_root / "manifests" / f"{args.mode}.tsv"
        )
        if not manifest_path.is_file():
            raise SystemExit(
                f"Manifest not found: {manifest_path}\n"
                "Run synthetic.sh first, select the correct --mode, or use "
                "--results-dir for legacy output."
            )
        result_files, missing_result_dirs = manifest_result_files(
            manifest_path, args.frequency
        )
        if missing_result_dirs:
            print(
                f"Warning: {missing_result_dirs} manifest artifact directories "
                "do not have results yet."
            )
        data = scan_result_files(result_files)
        pic_dir = (
            Path(args.pic_dir).expanduser().resolve()
            if args.pic_dir
            else run_root / "pic"
        )
        source_description = str(manifest_path)

    if not data:
        raise SystemExit(f"No completed simulation results found via {source_description}")

    for cfg_key, methods in sorted(data.items()):
        backend, rows, cols, bw, lat, frequency = cfg_key

        # Collect all sizes across all methods, sorted
        all_sizes = sorted({s for m in methods.values() for s in m})
        if not all_sizes:
            continue

        frequency_tag = f"{frequency:g}".replace(".", "p")
        stem = (
            f"allgather_{rows}x{cols}_bw{bw}_f{frequency_tag}_"
            f"lat{lat}_{backend}"
        )
        print(f"=== {backend.upper()} {rows}x{cols} bw={bw} lat={lat} "
              f"frequency={frequency:g} "
              f"({len(methods)} methods, {len(all_sizes)} sizes) ===")

        lat_ns = lat / frequency  # lat in cfg_key is latency_cycles
        plot_bandwidth(
            methods, all_sizes, stem, stem, pic_dir,
            rows=rows, cols=cols, bw_gbps=float(bw), lat_ns=lat_ns,
        )
        print_speedups(methods, all_sizes)
        print()


if __name__ == "__main__":
    main()
