# Figs. 20 and 21: end-to-end step time

Step time of Qwen3-32B (dense, tensor parallelism; Fig. 20) and Qwen3-30B-A3B (mixture of
experts, expert parallelism; Fig. 21) on a 4x8 mesh, healthy and with link 11-12 failed, for
prefill and decode at three batch sizes. Computation is analytical (accelerator model in
`src/app/endtoend/configs/default.json`); every collective is simulated: 60 AllGather cases and
5760 AllToAllV cases (dispatch and combine of 48 layers).

```bash
bash fig_experiments/fig20_21_endtoend/run.sh        # add --smoke for a small subset
```

* Scripts: `run.sh` calls `src/app/endtoend/run_endtoend.py` (stages prepare, run, summarize) and `plot.py`; expert-routing traces in `data/qwen3_humaneval`.
* Output: `results/fig20_21_endtoend/` (`cases.csv`, `communication.csv`, `summary.csv`), `results/figures/fig20_endtoend_dense.pdf`, `fig21_endtoend_moe.pdf`
* Reference run (20 cores, 60 GB limit): 1 min, peak memory 1 GB.

`--smoke` runs the first 60 communication cases and draws nothing.
