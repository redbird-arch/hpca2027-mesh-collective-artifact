# Fig. 11: AllGather, message size

AllGather on a healthy 5x9 mesh for 16 aggregate sizes from 64 KB to 2 GB and ten methods
(Ring, 2D Ring, RingBiOdd, MultiTree, TidalMesh, TACOS, BALD, BALD-BT, Wave, Wheel): 160 jobs.

```bash
bash fig_experiments/fig11_allgather_sizes/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py` lists the jobs and runs them; `plot.py` draws effective bandwidth against size with the bound.
* Output: `results/fig11_allgather_sizes/`, `results/figures/fig11_allgather_sizes` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 7 s, peak memory 0.7 GB.
