#!/usr/bin/env python3
"""Execute per-hop schedules on the TPU slice and time them.

A schedule is a list of rounds; each round lists, per link direction, which card sends how
many bytes to its neighbour.  The program issues one ``jax.lax.ppermute`` per (round,
direction) over the cards that send in that direction, every sender padded to the largest
transfer of that direction in the round.  Round r+1 is tied to the completion of round r
with ``lax.optimization_barrier`` (a dependency token, no data copy), so rounds execute in
lockstep while the transfers inside a round run concurrently on their links.  Hardware-routed
baselines issue source-to-destination transfers and the interconnect routes them.  Payload
contents are irrelevant for timing.

    python3 tpu/run_schedule.py --manifest schedules/4x4/manifest.json --results measured/ppermute

Results: ``<results>/<mesh>/<case>.json`` (median/min of ``--repeat`` runs after warm-up,
compile time, number of ppermute ops) and ``summary.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh import AXES, sync_all_hosts, add_mesh_args, mesh_from_args, shard_map, timeit, make_token, maybe_init_distributed  # noqa: E402


def groups_of(round_entry: dict, grouping: str) -> list[tuple[str, int, list[int], int]]:
    """(direction, bytes, senders, padded_bytes) groups of one round.

    ``exact``: one ppermute per distinct byte count and direction (no padding,
    many ops for AllToAllV). ``direction``: one ppermute per direction, every
    sender padded to the largest transfer of that direction in the round. In
    lockstep execution the round lasts as long as its slowest link anyway, so
    the padding costs HBM traffic but no link time, and the op count stays at
    four per round.
    """
    out = []
    for direction, cards in round_entry.items():
        if grouping == "direction":
            top = max(nbytes for _, nbytes, _ in cards)
            out.append((direction, top, [card for card, _, _ in cards], sum(top - b for _, b, _ in cards)))
        else:
            for nbytes in sorted({nbytes for _, nbytes, _ in cards}):
                out.append((direction, nbytes, [card for card, b, _ in cards if b == nbytes], 0))
    return out


def neighbour(rows: int, cols: int, card: int, direction: str) -> int:
    r, c = divmod(card, cols)
    dr, dc = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 0), "-y": (-1, 0)}[direction]
    return (r + dr) * cols + (c + dc)


def permutation_groups(transfers):
    groups = []
    for src, dst, nbytes in sorted(transfers, key=lambda t: (-t[2], t[0], t[1])):
        for g in groups:
            if all(s != src and d != dst for s, d, _ in g):
                g.append([src, dst, nbytes]); break
        else:
            groups.append([[src, dst, nbytes]])
    return groups


def build_program(mesh, schedule: dict, grouping: str = "direction", inner_repeat: int = 1, max_rounds: int | None = None):
    """Compile the schedule (its first ``max_rounds`` rounds when given) into one jitted program."""
    rows, cols = schedule["mesh"]["rows"], schedule["mesh"]["cols"]
    assert (rows, cols) == (mesh.shape["row"], mesh.shape["col"]), "schedule mesh differs from device mesh"
    plan = []
    padded = 0
    rounds = schedule["rounds"] if max_rounds is None else schedule["rounds"][:max_rounds]
    if schedule.get("mode") == "hardware":
        # Any source->destination transfer; the ICI routes it. One ppermute per
        # permutation group, padded to the group's largest transfer.
        for transfers in rounds:
            ops = []
            for g in permutation_groups(transfers):
                top = max(b for _, _, b in g)
                padded += sum(top - b for _, _, b in g)
                ops.append((top, [(s, d) for s, d, _ in g]))
            plan.append(ops)
    else:
        for entry in rounds:
            groups = groups_of(entry, grouping)
            padded += sum(p for _, _, _, p in groups)
            plan.append([(nbytes, [(card, neighbour(rows, cols, card, d)) for card in senders])
                         for d, nbytes, senders, _ in groups])
    n_ops = sum(len(r) for r in plan)

    @jax.jit
    def run(token):
        def one_schedule(tok):
            # tok: int32[1] per card, a runtime value. Payloads are built from
            # it (iota + tok) so they are not compile-time constants, and the
            # received buffer passes through an optimization_barrier before a
            # single element is read: without both, XLA folds
            # ppermute(constant) away and pushes the slice through the
            # collective, leaving no transfer at all (observed: 1 of 10
            # collective-permutes survived compilation).
            prev = tok
            for groups in plan:
                outs = []
                for nbytes, perm in groups:
                    payload = lax.iota(jnp.uint8, nbytes) + prev[0].astype(jnp.uint8)
                    recv = lax.ppermute(payload, AXES, perm=perm)
                    recv = lax.optimization_barrier(recv)
                    outs.append(recv[:1].astype(jnp.int32))
                if outs:
                    prev = sum(outs)
            return prev

        def body(tok):
            # inner_repeat back-to-back executions inside one program: the
            # token carried through the loop makes iteration i+1 depend on
            # iteration i, so the per-iteration time is the schedule's own
            # makespan without the per-launch host overhead (~200 us on v5e).
            tok = tok.reshape((1,))
            if inner_repeat <= 1:
                return one_schedule(tok).reshape((1, 1))
            return lax.fori_loop(0, inner_repeat, lambda _, t: one_schedule(t), tok).reshape((1, 1))
        return shard_map(body, mesh=mesh, in_specs=P(AXES), out_specs=P(AXES))(token)

    return run, n_ops, padded


def max_card_bytes(schedule: dict) -> int:
    """Largest number of bytes one card sends or receives within a single round."""
    worst = 0
    for r in schedule["rounds"]:
        sent, received = {}, {}
        if schedule.get("mode") == "hardware":
            for src, dst, nbytes in r:
                sent[src] = sent.get(src, 0) + nbytes
                received[dst] = received.get(dst, 0) + nbytes
        else:
            for cards in r.values():
                for card, nbytes, _ in cards:
                    sent[card] = sent.get(card, 0) + nbytes
        worst = max([worst, *sent.values(), *received.values()])
    return worst


def run_case(mesh, schedule: dict, repeat: int, warmup: int, grouping: str = "direction",
             inner_repeat: int = 1, per_round: bool = False) -> dict:
    run, n_ops, padded = build_program(mesh, schedule, grouping, inner_repeat)
    token = make_token(mesh)
    started = time.perf_counter()
    jax.block_until_ready(run(token))
    compile_s = time.perf_counter() - started
    t = timeit(run, token, warmup=warmup, repeat=repeat)
    k = max(1, inner_repeat)
    result = dict(name=schedule["name"], rounds=schedule["stats"]["rounds"], ppermute_ops=n_ops, grouping=grouping,
                  padded_bytes=padded, tasks=schedule["tasks"], total_bytes=schedule["stats"]["total_bytes"],
                  lockstep_bytes=schedule["stats"]["lockstep_bytes"], compile_s=compile_s, inner_repeat=k,
                  program_median_us=t["median_s"] * 1e6,
                  median_us=t["median_s"] * 1e6 / k, min_us=t["min_s"] * 1e6 / k, max_us=t["max_s"] * 1e6 / k,
                  repeat=repeat)
    if per_round:
        # time the prefixes of the schedule (up to ~8 of them plus the first and the last
        # round): the differences are the per-round times on the hardware
        n = len(schedule["rounds"])
        prefixes = sorted({1, n, *(max(1, round(n * i / 8)) for i in range(1, 8))})
        result["prefix_rounds"] = prefixes
        result["prefix_us"] = []
        for m in prefixes:
            if m == n:
                result["prefix_us"].append(result["median_us"]); continue
            run_m, _, _ = build_program(mesh, schedule, grouping, inner_repeat, max_rounds=m)
            jax.block_until_ready(run_m(token))
            tm = timeit(run_m, token, warmup=warmup, repeat=repeat)
            result["prefix_us"].append(tm["median_s"] * 1e6 / k)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--schedule", type=Path, action="append", default=[])
    add_mesh_args(ap)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--filter", help="substring filter on case names")
    ap.add_argument("--inner-repeat", type=int, default=20,
                    help="executions of the schedule inside one program (fori_loop); reported times are per execution")
    ap.add_argument("--grouping", choices=("direction", "exact"), default="direction",
                    help="direction: one ppermute per link direction per round (padding to the slowest link); "
                         "exact: one per distinct byte count (no padding, many ops for AllToAllV)")
    ap.add_argument("--results", type=Path, default=Path("measured/ppermute"))
    ap.add_argument("--per-round", action="store_true", help="also time schedule prefixes (per-round times)")
    ap.add_argument("--max-card-gb", type=float, default=4.0,
                    help="skip a case when one card sends or receives more than this in one round (HBM is 16 GB per chip)")
    args = ap.parse_args()
    maybe_init_distributed()
    mesh = mesh_from_args(args)
    # results are written (and timed) by the lowest process that owns a device of the mesh: on a
    # sub-mesh process 0 may be an idle host whose dispatch returns at once
    writer = jax.process_index() == min(d.process_index for d in mesh.devices.flat)
    mesh_name = f"{mesh.shape['row']}x{mesh.shape['col']}"
    paths = list(args.schedule)
    if args.manifest:
        manifest = json.loads(args.manifest.read_text())
        paths += [args.manifest.parent / c["schedule"] for c in manifest["cases"] if c.get("status") == "ok"]
    if args.filter:
        paths = [p for p in paths if args.filter in p.name]
    if args.limit:
        paths = paths[: args.limit]
    out_dir = args.results / mesh_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    # Executor overhead reference: an empty schedule and one tiny round.
    for name, rounds in (("empty", []), ("one_round_128B", [{"+x": [[c, 128, []] for c in range(mesh.size)
                                                                       if c % mesh.shape["col"] + 1 < mesh.shape["col"]]}])):
        if name not in summary:
            sched = dict(name=name, mesh=dict(rows=mesh.shape["row"], cols=mesh.shape["col"]), tasks=0, rounds=rounds,
                         stats=dict(rounds=len(rounds), total_bytes=0, lockstep_bytes=0, ppermute_groups=len(rounds)))
            summary[name] = run_case(mesh, sched, args.repeat, args.warmup, args.grouping, args.inner_repeat, args.per_round)
            if writer:
                print(f"{name}: median {summary[name]['median_us']:.1f} us", flush=True)
    for index, path in enumerate(paths, 1):
        schedule = json.loads(Path(path).read_text())
        if schedule["name"] in summary:
            continue
        card_gb = max_card_bytes(schedule) / 1024 ** 3
        if card_gb > args.max_card_gb:
            summary[schedule["name"]] = dict(name=schedule["name"], median_us=None,
                                             skipped=f"{card_gb:.1f} GB per card in one round exceeds --max-card-gb {args.max_card_gb}")
            if writer:
                summary_path.write_text(json.dumps(summary, indent=1))
                print(f"[{index}/{len(paths)}] {schedule['name']}: skipped ({summary[schedule['name']]['skipped']})", flush=True)
            continue
        started = time.perf_counter()
        result = run_case(mesh, schedule, args.repeat, args.warmup, args.grouping, args.inner_repeat, args.per_round)
        result["wall_s"] = time.perf_counter() - started
        summary[schedule["name"]] = result
        if writer:
            (out_dir / f"{schedule['name']}.json").write_text(json.dumps(result, indent=1))
            summary_path.write_text(json.dumps(summary, indent=1))
            print(f"[{index}/{len(paths)}] {schedule['name']}: median {result['median_us']:.1f} us "
                  f"(min {result['min_us']:.1f}), {result['rounds']} rounds, {result['ppermute_ops']} ops, "
                  f"compile {result['compile_s']:.1f} s", flush=True)
    if writer:
        print(f"wrote {summary_path}")
    sync_all_hosts()


if __name__ == "__main__":
    main()
