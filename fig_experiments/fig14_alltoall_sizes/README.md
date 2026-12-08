# Fig. 14: AllToAll, message size

AllToAll on a healthy 5x7 mesh for 16 aggregate sizes from 64 KB to 2 GB and six methods
(Pairwise, Ring, 2D Line, BALD, BALD-BT, Water): 96 jobs.

```bash
bash fig_experiments/fig14_alltoall_sizes/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py`, `plot.py`.
* Output: `results/fig14_alltoall_sizes/`, `results/figures/fig14_alltoall_sizes` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 4 s, peak memory 0.2 GB.
