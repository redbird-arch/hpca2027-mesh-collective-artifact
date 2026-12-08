# TPU experiments (Figs. 22 and 23)

Figs. 22 and 23 compare predictions with times measured on a Google TPU v5e slice of
16 chips (a 4x4 mesh). The scripts live in `fig_experiments` (paths in the table are relative to it):

| File | Purpose |
| --- | --- |
| `fig22_tpu_validation/make_schedules.py` | Fig. 22: build the schedules and their predictions (link-level simulator, BookSim, adaptive routing in BookSim) |
| `fig23_tpu_endtoend/make_schedules.py` | Fig. 23: build the layer specification of the four workloads and the schedules of their collectives |
| `common/tpu/algorithms.py`, `predict.py` | method table and shared helpers of the two generators |
| `common/tpu/pack.sh` | pack the executor, the session scripts and the generated schedules for the TPU workers |
| `fig22_tpu_validation/session.sh`, `fig23_tpu_endtoend/session.sh` | the measurement session of each figure (run on the TPU workers, where the archive names them `tpu/session_fig22.sh` and `tpu/session_fig23.sh`) |
| `common/tpu/check_devices.py`, `mesh.py`, `run_schedule.py`, `layer_bench.py` | executor: device mapping, `ppermute` rounds, layer operators |
| `fig22_tpu_validation/merge.py`, `fig23_tpu_endtoend/merge.py` | join predictions and measurements into the table each figure is drawn from |
| `fig22_tpu_validation/plot.py`, `fig23_tpu_endtoend/plot.py`, `run.sh` | merge and draw the figure |

Everything generated (schedules, measurements, tables, figures) is written under
`results/`; nothing is written into the script directories.

The scripts generate schedules and predictions from the experiment configurations.
Measured times depend on the TPU slice and its load and can vary between sessions.

## Requirements

* The simulator part of this repository is installed (`bash setup/install.sh`) and BookSim
  is built (`make -C src booksim`).
* You are logged in to every worker of a TPU v5e slice with 16 chips in a 4x4 topology
  (several worker hosts, each with a share of the chips), each worker has `python3` with
  `pip`, and files can be copied between the machine that holds this repository and the
  workers.

## Step 1: generate schedules and predictions (repository machine)

```bash
source fig_experiments/common/env.sh
python fig_experiments/fig22_tpu_validation/make_schedules.py --jobs 4
python fig_experiments/fig23_tpu_endtoend/make_schedules.py
bash fig_experiments/common/tpu/pack.sh
```

* The Fig. 22 generator writes 20 schedules and `manifest.json` /
  `adaptive_manifest.json` to `results/tpu/fig22/schedules/4x4/`. Building the schedules
  and the link-level predictions takes a few seconds. The BookSim predictions dominate: 10 s to 10 min per case for the
  128 MB, 1 GB and AllToAllV decode cases, and 0.5 h to 3 h for each of the four
  AllToAllV prefill cases (27 GB of traffic; Ring is the longest); about 3 h in total with
  `--jobs 4`. Every
  BookSim process needs less than 1 GB of memory. The script is resumable: finished
  predictions are kept. `--booksim-max-gb 2` skips the four long prefill cases (their
  BookSim bars are then missing from the figure); `--skip-booksim` and `--skip-adaptive`
  skip the BookSim parts completely.
* The Fig. 23 generator writes `results/tpu/fig23/layer_spec_4x4.json` and 26
  schedules to `results/tpu/fig23/schedules/e2e_4x4/` (a few seconds).
* `pack.sh` writes `results/tpu/tpu_upload.tgz` (less than 1 MB).

The measurement does not need the BookSim predictions: step 2 can start as soon as the
schedules exist (`python fig_experiments/fig22_tpu_validation/make_schedules.py --skip-booksim --skip-adaptive`,
then `bash fig_experiments/common/tpu/pack.sh`), and the predictions can be completed later by running the
generator again without these options.

## Step 2: measure (TPU workers)

Copy `results/tpu/tpu_upload.tgz` to every worker (for example
`scp results/tpu/tpu_upload.tgz <worker>:` for each worker). Then, on **every** worker:

```bash
pip3 install -q -U --user "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html numpy
mkdir -p ae_tpu && tar xzf tpu_upload.tgz -C ae_tpu && cd ae_tpu
```

Start each session on **all workers at the same time** (the same command in every
worker's shell, started within a few seconds of each other; the JAX runtime waits until
all workers have joined and hangs if one is missing):

```bash
bash tpu/session_fig22.sh      # about 25 minutes
bash tpu/session_fig23.sh      # about 20 minutes
```

Run one session after the other, never both at once. Each session first prints the
device mapping and runs one schedule as a smoke test, then measures every case (5 timed
runs, each of 5 back-to-back executions, after warm-up; the median is used). A session
that was interrupted can be started again with the same command and continues after the
last finished case.

At the end, the worker that holds the results (the one with the first chip of the slice)
prints the name of the result archive: `tpu_measured_fig22.tgz`, `tpu_measured_fig23.tgz`
in `ae_tpu/`. The other workers have no archive.

## Step 3: collect, merge and plot (repository machine)

Copy the two archives back (for example `scp <worker>:ae_tpu/tpu_measured_fig22.tgz .`)
and unpack them into `results/tpu`:

```bash
tar xzf tpu_measured_fig22.tgz -C results/tpu
tar xzf tpu_measured_fig23.tgz -C results/tpu
bash fig_experiments/fig22_tpu_validation/run.sh
bash fig_experiments/fig23_tpu_endtoend/run.sh
```

Each `run.sh` takes a few seconds: it runs the merge script
(`results/tpu/fig22/table.csv`, `results/tpu/fig23/e2e.csv`) and draws
`results/figures/fig22_tpu_validation.pdf` and `results/figures/fig23_tpu_endtoend.pdf`.

## What the figures show

* **Fig. 22** (4x4, links 9-10 and 10-14 failed): AllGather and AllToAll with 128 MB and
  1 GB, AllToAllV with two OLMoE routing matrices. Per method three bars: the link-level
  prediction (326.3 Gbit/s per link direction, 8.9 us per one-hop transfer), the BookSim
  prediction, and the TPU measurement of the same schedule. The multi-hop transfers of
  Ring and Pairwise follow the simulator's routes around the failed links as one-hop
  transfers, through the same executor as the other methods. FATE and SWAP are
  adaptive-routing policies that exist in BookSim only (best of three seeds; not available
  for the prefill matrix).
* **Fig. 23**: step time of four workloads (dense prefill and MoE decode on the healthy
  slice, dense decode and MoE prefill with link 9-10 failed). Measured = layer operators
  on the busiest chip + measured collectives, times the number of layers; modelled =
  FLOPs at 50% of the 197 TFLOP/s peak + predicted collectives. The lines give the
  speedup over BALD.

## Dry run without a TPU

The executor also runs on emulated CPU devices, which checks the scripts but gives no
meaningful times. In the directory the archive was unpacked in (with `jax` installed):

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=16 JAX_PLATFORMS=cpu MESH_ARGS="--rows 4 --cols 4" REPEAT=1 bash tpu/session_fig22.sh
```

The large cases are slow on a CPU (the 1 GB and prefill cases move many gigabytes).
