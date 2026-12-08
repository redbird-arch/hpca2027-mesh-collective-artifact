# Fig. 1: link workloads

Draws the four panels of Fig. 1: the load of every directed link for TidalMesh AllGather and
direct AllToAll on a 3x5 mesh, direct AllToAll on a 3x3 mesh with one failed link, and direct
XY-routed AllToAllV for the most imbalanced recorded OLMoE layer on a 4x8 mesh. The loads are
computed in closed form from the routes; nothing is simulated.

```bash
bash fig_experiments/fig01_motivation/run.sh
```

* Scripts: `plot.py` reads `data/olmoe_gsm8k/batch_csv` (expert-routing matrices, 64 ranks, merged in pairs to 32 cards).
* Output: `results/figures/fig01a_allgather_3x5`, `fig01b_alltoall_3x5`, `fig01c_alltoall_failure_3x3`, `fig01d_alltoallv_olmoe` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 1 s, peak memory 0.2 GB.
