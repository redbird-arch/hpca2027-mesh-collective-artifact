#!/usr/bin/env python3
"""Select and verify Wave chunk ratios.

Wave splits each node's message into A row-first and B column-first chunks.
The exact counts from ``wave.compute_A_B`` balance the two link directions.
Each additional chunk adds one transfer per ordered node pair. This tool selects
the lowest modeled completion time within a specified transfer budget.

  wave_ratio.py ROWS COLS                propose the best pair within --max-transfers
  wave_ratio.py ROWS COLS --ratio A:B    verify the schedule of that pair

The verification reads the schedule itself and checks that it is a complete AllGather:
every node receives every chunk of every other node exactly once, a directed link carries at
most one chunk per slot, a node forwards a chunk only after it has completely received it,
and the chunks of a node cover its whole message.
"""
import argparse
import math
import os
import sys
from array import array

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..'))
from allgather_algorithms import wave  # noqa: E402


def slots(rows: int, cols: int, a: int, b: int) -> int:
    """Makespan in slots: the later of the busiest horizontal and vertical link."""
    return max((cols - 1) * (a + rows * b), (rows - 1) * (b + cols * a))


def time_ns(rows, cols, a, b, data_bits, bandwidth_gbps, latency_ns):
    """Completion time: every slot carries one chunk and pays the link latency once."""
    chunk = math.ceil(math.ceil(data_bits / (rows * cols)) / (a + b))
    return slots(rows, cols, a, b) * (latency_ns + math.ceil(chunk / bandwidth_gbps))


def transfers(rows: int, cols: int, a: int, b: int) -> int:
    nodes = rows * cols
    return (a + b) * nodes * (nodes - 1)


def propose(rows, cols, data_bits, bandwidth_gbps, latency_ns, max_transfers):
    """Fastest coprime pair within the transfer budget (ties: fewer chunks)."""
    a0, b0 = wave.compute_A_B(rows, cols)
    best = None
    for a in range(1, a0 + 1):
        for b in range(1, b0 + 1):
            if math.gcd(a, b) != 1 or transfers(rows, cols, a, b) > max_transfers:
                continue
            key = (time_ns(rows, cols, a, b, data_bits, bandwidth_gbps, latency_ns), a + b)
            if best is None or key < best[0]:
                best = (key, (a, b))
    return best[1]


def verify(rows: int, cols: int, a: int, b: int, data_bits: int) -> int:
    """Check the schedule; returns the number of transfers or raises AssertionError."""
    import numpy as np
    nodes, chunks = rows * cols, a + b
    slot, src, dst, chunk_id = array('q'), array('q'), array('q'), array('q')

    def record(_schedule, t, s, d, kind, _phase, idx, origin):
        assert abs(s[0] - d[0]) + abs(s[1] - d[1]) == 1 and 0 <= d[0] < rows and 0 <= d[1] < cols, "not a mesh link"
        slot.append(t)
        src.append(s[0] * cols + s[1])
        dst.append(d[0] * cols + d[1])
        chunk_id.append((origin[0] * cols + origin[1]) * chunks + (idx if kind == 'A' else a + idx))

    saved = wave.add_event
    wave.add_event = record          # collect compactly instead of building the event list
    try:
        wave.generate_formula_mesh_allgather_schedule(rows, cols, (a, b))
    finally:
        wave.add_event = saved
    slot, src, dst, chunk_id = (np.frombuffer(x, dtype=np.int64) for x in (slot, src, dst, chunk_id))
    count = len(slot)
    received = chunk_id * nodes + dst
    assert len(np.unique(received)) == count == transfers(rows, cols, a, b), "a delivery is missing or duplicated"
    assert not np.any(chunk_id // chunks == dst), "a chunk returns to its origin"
    assert len(np.unique((src * nodes + dst) * (int(slot.max()) + 1) + slot)) == count, "two chunks share a link slot"
    arrival = np.full(nodes * chunks * nodes, -1, dtype=np.int64)
    arrival[received] = slot
    owned = chunk_id // chunks == src
    held = arrival[chunk_id * nodes + src]
    assert np.all(owned | ((held >= 0) & (slot > held))), "a chunk is forwarded before it has arrived"
    assert int(slot.max()) + 1 == slots(rows, cols, a, b), "makespan differs from the closed form"
    per_node = math.ceil(data_bits / nodes)
    assert math.ceil(per_node / chunks) * chunks >= per_node and per_node * nodes >= data_bits, "bits are lost"
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('rows', type=int)
    parser.add_argument('cols', type=int)
    parser.add_argument('--ratio', default=None, metavar='A:B', help='verify this pair instead of proposing one')
    parser.add_argument('--max-transfers', type=float, default=8e6, help='budget of one-hop transfers (default 8e6)')
    parser.add_argument('--data-gb', type=float, default=1.0, help='total AllGather volume (default 1)')
    parser.add_argument('--bandwidth', type=float, default=1792.0, help='link bandwidth in Gb/s (default 1792)')
    parser.add_argument('--latency-ns', type=float, default=2.0, help='link latency in ns (default 2)')
    args = parser.parse_args()
    rows, cols, nodes = args.rows, args.cols, args.rows * args.cols
    data_bits = int(args.data_gb * 8 * 2 ** 30)
    bound = math.ceil(data_bits / nodes) * (nodes - 1) / 2 / args.bandwidth

    def describe(label, a, b):
        t = time_ns(rows, cols, a, b, data_bits, args.bandwidth, args.latency_ns)
        print(f"{label:9s} {a}:{b}  {a + b} chunks per node, {transfers(rows, cols, a, b):.3g} transfers, "
              f"{slots(rows, cols, a, b)} slots, {t:.0f} ns, {100 * bound / t:.2f}% of the bound")

    describe("exact", *wave.compute_A_B(rows, cols))
    if args.ratio:
        a, b = (int(x) for x in args.ratio.split(':'))
        describe("given", a, b)
        print(f"verified: {verify(rows, cols, a, b, data_bits)} transfers form a complete AllGather")
    else:
        describe("proposed", *propose(rows, cols, data_bits, args.bandwidth, args.latency_ns, args.max_transfers))


if __name__ == '__main__':
    main()
