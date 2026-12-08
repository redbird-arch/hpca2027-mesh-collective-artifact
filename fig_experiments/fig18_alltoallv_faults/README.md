# Fig. 18: AllToAllV under failures

AllToAllV of one OLMoE matrix (prefill, batch 16, layer 1) on a 4x8 mesh: the healthy mesh, each
of the 32 single node failures, each of the 52 single link failures, and 15 multi-failure
patterns: 500 jobs. Traffic from or to a failed node is dropped for every method.

```bash
bash fig_experiments/fig18_alltoallv_faults/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py`, `plot.py`.
* Output: `results/fig18_alltoallv_faults/`, `results/figures/fig18_alltoallv_faults` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 21 s, peak memory 0.1 GB.
