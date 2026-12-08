# Fig. 23: end-to-end step time on the TPU

This figure needs a TPU v5e slice of 16 chips. The complete procedure for Figs. 22 and 23
(generate the schedules, measure on the slice, merge and plot) is in
[`../common/tpu/README.md`](../common/tpu/README.md).

| File | Step |
| --- | --- |
| `make_schedules.py` | 1. build the schedules and their predictions (no TPU needed) |
| `session.sh` | 2. measurement session, run on the TPU workers |
| `merge.py` | 3. join predictions and measurements |
| `plot.py`, `run.sh` | 3. `run.sh` runs `merge.py` and draws `results/figures/fig23_*.pdf` |

Without measurements `run.sh` stops with a message; it is not part of `run_all.sh`.
