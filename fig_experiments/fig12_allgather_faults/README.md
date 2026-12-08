# Fig. 12: AllGather under failures

AllGather of 1 GB on a 5x9 mesh: the healthy mesh, each of the 45 single node failures, each of
the 76 single link failures, and 15 multi-failure patterns (five with two failed links, five with
two failed nodes, five with a failed 2x2 block; fixed seeds): 904 jobs. Methods that cannot
handle a pattern are not run for it.

```bash
bash fig_experiments/fig12_allgather_faults/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py`, `plot.py`; the patterns are generated in `common/ae.py` (`single_faults`, `multi_faults`).
* Output: `results/fig12_allgather_faults/`, `results/figures/fig12_allgather_faults` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 55 s, peak memory 0.4 GB.
