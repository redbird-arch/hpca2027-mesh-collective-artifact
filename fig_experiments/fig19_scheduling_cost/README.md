# Fig. 19: scheduling cost

Schedule-construction time (bars) and achieved fraction of the bound (markers) on a 4x4 mesh:
AllGather and AllToAll of 1 GiB, and AllToAllV of one OLMoE matrix folded from 4x8 to 4x4.
Every method runs once as a warm-up and five times measured (TE-CCL once); the median is drawn.

```bash
bash fig_experiments/fig19_scheduling_cost/run.sh        # add --smoke for a small subset
```

* Scripts: `run.py` (measurement), `plot.py`.
* Output: `results/fig19_scheduling_cost/scheduling_overhead_4x4.tsv`, `results/figures/fig19_scheduling_cost` (.pdf, .png)
* Reference run (20 cores, 60 GB limit): 22 s, peak memory 0.4 GB.

* The bars are wall-clock times: they depend on the machine and vary by a few percent between
  runs. The jobs run one at a time, each pinned to one core; run this figure while the machine is
  otherwise idle. The markers (communication time against the bound) are deterministic.
* TE-CCL needs Gurobi with a licence for full-size models (4 threads, 300 s limit; it finishes in
  1 to 4 s here). Without the licence its three runs fail and the figure shows "N/A" for TE-CCL;
  everything else is unaffected.
