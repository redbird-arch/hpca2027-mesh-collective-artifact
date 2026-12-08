# Fig. 13: AllGather, mesh shape

AllGather of 1 GB on every mesh from 2x2 to 10x10 (81 shapes) and on five large meshes (7x12,
8x16, 16x16, 8x32, 16x32) with nine methods: 774 jobs.

```bash
bash fig_experiments/fig13_allgather_shapes/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py`, `plot.py`.
* Output: `results/fig13_allgather_shapes/`, `results/figures/fig13_allgather_shapes` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 15 min, peak memory 30 GB.

Wave uses a row-first to column-first chunk ratio of 5:4 on 8x32 and 15:14 on 16x32
to limit task-graph memory. All other shapes use the exact chunk counts. The driver
sets these ratios in `WAVE_CHUNK_RATIO` and passes them via `--wave-chunk-ratio`.
On the reference machine, Wave uses 16 GB and takes about 15 minutes on 16x32,
and uses 8 GB and takes about 9 minutes on 8x16.
