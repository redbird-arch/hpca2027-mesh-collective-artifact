# Fig. 16: AllToAll, mesh shape

AllToAll of 1 GB on every mesh from 2x2 to 10x10 (81 shapes) and on three large meshes (7x12,
8x16, 16x16) with five methods: 420 jobs.

```bash
bash fig_experiments/fig16_alltoall_shapes/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py`, `plot.py`.
* Output: `results/fig16_alltoall_shapes/`, `results/figures/fig16_alltoall_shapes` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 45 s, peak memory 9 GB.

The longest jobs are BALD and Pairwise on 16x16 (about 40 s each; Pairwise needs 6 GB).
