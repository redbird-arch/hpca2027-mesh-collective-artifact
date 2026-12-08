# Fig. 15: AllToAll under failures

AllToAll of 1 GB on a 5x7 mesh: the healthy mesh, each of the 35 single node failures, each of
the 58 single link failures, and 15 multi-failure patterns (two links, two nodes, a 2x2 block):
548 jobs. Under node failures every method shares the message among the surviving nodes.

```bash
bash fig_experiments/fig15_alltoall_faults/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py`, `plot.py`.
* Output: `results/fig15_alltoall_faults/`, `results/figures/fig15_alltoall_faults` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 25 s, peak memory 0.4 GB.
