# Fig. 17: AllToAllV, OLMoE expert routing

AllToAllV on a healthy 4x8 mesh for 32 dispatch matrices recorded from OLMoE (16 layers; prefill
with batch 16 and decode with batch 1024) and five methods: 160 jobs. The traffic bound of a
matrix is the cut bound computed by the Water planner.

```bash
bash fig_experiments/fig17_alltoallv_olmoe/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py`, `plot.py`; matrices in `data/olmoe_alltoallv_4x8`.
* Output: `results/fig17_alltoallv_olmoe/`, `results/figures/fig17_alltoallv_olmoe` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 6 s, peak memory 0.3 GB.
