# Mesh collectives: artifact

This repository reproduces the experiment figures of the paper: Fig. 1 (motivation) and
Figs. 11 to 23 (evaluation). Figs. 2 to 10 are drawings and have no script.

The artifact includes the input workloads and scripts for each figure. Fig. 1 computes
link loads from routes. Figs. 11 to 21 run simulations and scheduling benchmarks.
Figs. 22 to 23 compare model predictions with measurements from a 16-chip TPU v5e slice.

```
setup/             conda environment, build, self-check, resource limits
src/               simulator (C++), collective algorithms (Python and C++), third-party baselines
data/              input workloads (expert-routing matrices and traces)
fig_experiments/   one directory per figure: run.sh = run the experiment and draw the figure;
                   common/ = shared driver, common/tpu/ = executor and guide of the hardware figures
run_all.sh         every simulator figure, one after the other
results/           everything the scripts write (created on first use, ignored by git)
```

## Quick start

Requirements: Linux x86-64, conda, about 2 GB of disk for the environment and 3 GB for results.
Compilers, make, flex, bison, Python packages and Gurobi all come from conda.

```bash
bash setup/install.sh          # creates the conda environment "mesh_collectives", builds, self-checks
bash run_all.sh --smoke        # optional: a small subset of every experiment, a few minutes
bash run_all.sh                # all simulator figures: about 17 minutes
```

Figures are written to `results/figures/` as PDF and PNG. One figure alone:

```bash
bash fig_experiments/fig14_alltoall_sizes/run.sh            # add --smoke for the small subset
```

A run that is interrupted continues where it stopped; `--fresh` (figures 11 to 18) discards the
finished jobs of that figure and runs them again.

## Figures

| Figure | Directory                | What is run                                                                                                         |
| ------ | ------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| 1      | `fig01_motivation`       | link workloads of four example collectives (closed form, no simulation)                                             |
| 11     | `fig11_allgather_sizes`  | AllGather, 5x9 mesh, 64 KB to 2 GB                                                                                  |
| 12     | `fig12_allgather_faults` | AllGather, 5x9 mesh, 1 GB: every single node or link failure, 15 multi-failure patterns                             |
| 13     | `fig13_allgather_shapes` | AllGather, 1 GB: every mesh from 2x2 to 10x10 and five large meshes up to 16x32                                     |
| 14     | `fig14_alltoall_sizes`   | AllToAll, 5x7 mesh, 64 KB to 2 GB                                                                                   |
| 15     | `fig15_alltoall_faults`  | AllToAll, 5x7 mesh, 1 GB: every single node or link failure, 15 multi-failure patterns                              |
| 16     | `fig16_alltoall_shapes`  | AllToAll, 1 GB: every mesh from 2x2 to 10x10 and three large meshes up to 16x16                                     |
| 17     | `fig17_alltoallv_olmoe`  | AllToAllV, 4x8 mesh: 32 expert-routing matrices (16 layers, prefill and decode)                                     |
| 18     | `fig18_alltoallv_faults` | AllToAllV, 4x8 mesh, one matrix: single and multiple failures                                                       |
| 19     | `fig19_scheduling_cost`  | schedule-construction time and distance to the bound, 4x4 mesh (needs Gurobi for TE-CCL)                            |
| 20, 21 | `fig20_21_endtoend`      | end-to-end step time of a dense and a mixture-of-experts model, 4x8 mesh                                            |
| 22     | `fig22_tpu_validation`   | predictions against measurements on a TPU v5e slice; needs the hardware, see `fig_experiments/common/tpu/README.md` |
| 23     | `fig23_tpu_endtoend`     | end-to-end step time measured on the slice; needs the hardware, same guide                                          |

In the AllToAll and AllToAllV figures, **Pairwise** denotes `pairwise4`, which
synchronizes after each group of four rounds. The `mpipairwise` runner synchronizes
after every round and requires a power-of-two number of participating ranks.

Run time and memory of every figure on the reference machine are listed in the README of its
directory.

## Gurobi

TE-CCL (Fig. 19) solves an integer program with Gurobi. `gurobipy` is installed in the conda
environment, but its bundled licence only accepts small models. With a full licence (for example
a free academic one, `grbgetkey`, or `GRB_LICENSE_FILE` pointing at the licence file) Fig. 19 is
complete. Without one the TE-CCL runs fail, every other method and every other figure is
unaffected, and Fig. 19 is drawn with TE-CCL marked "N/A". `bash setup/check.sh` reports which
case applies.

## Resource limits

`setup/limits.env` holds the limits used for every run: 20 cores and 60 GB. The experiment driver
(`fig_experiments/common/ae.py`) pins itself and all jobs to that many cores, runs at most that
many jobs at once (each simulation is single-threaded), admits a job only while the memory
limits of the running jobs sum to at most the memory limit, and stops any job whose processes
exceed its own limit. `python setup/test_limits.py` (inside the environment, about a minute)
demonstrates these limits. To use a smaller machine, edit `setup/limits.env`. Allow enough
memory for the largest job you intend to run. The 16x32 Wave job in Fig. 13 has a 24 GB
limit in the driver.

## Determinism

For Figs. 11 to 18, completed simulations use fixed seeds, one simulator thread, and
`PYTHONHASHSEED=0`. The driver writes simulated results to `results/<figure>/results.json`
and records elapsed time, construction time, and peak memory in `timings.json`.

## Expected results

* Fig. 19 reports measured schedule-construction time and each schedule's fraction of the
  bound. Construction time depends on the machine.
* Figs. 22 and 23 report TPU measurements, which can vary across slices and sessions.

## Third-party code

`src/third_party` holds the baselines and tools this artifact builds on, each under its own
licence: TACOS (topology-aware collective synthesizer, with a command-line front end `tacos_cli.cpp`;
its random seed is fixed here), TE-CCL (MIT licence, needs Gurobi), and
BookSim 2 (BSD licence; used only by Figs. 22 and 23). The font in `setup/fonts` is distributed
under the SIL Open Font License.
