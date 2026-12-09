# cosc738-exact-loader

Exact-preserving acceleration of the training-input pipeline of a 3D coronary CT angiography (CCTA)
model (COSC738 High Performance Computing, course project, final submission). For every training
sample the loader cuts a curved planar reformation (CPR) along a coronary centreline, resamples the
CT volume, blends a synthetic lesion, augments four views, maps them to four HU windows and hashes
the result. A loader variant may replace the serial reference B0 only if it reproduces the sample
stream bit for bit: the contract has three exactness tiers (T1, T2, T3), checked with chained
SHA-256 digests over the logical record, the input bytes and the target bytes of every sample.

Headline results (medians over three repetitions, 200 measured updates each; source:
`report/key_numbers.json`):

- RTX 4090: the composed variant `combo` takes 171.1 ms per update against 368.1 ms for B0
  (2.15x, tier T1). The compute floor (forward, backward, optimiser) is 169.0 ms, which bounds
  the speedup at 2.18x.
- H200: 162.4 ms against 396.2 ms (2.44x).
- Over 2000 updates in the FP32 deterministic mode, `combo` and B0 have identical chained digests,
  identical losses and identical trained weights (p50 0.300 s against 0.488 s per update, 1.62x).
- 9 of the 11 presets are T1; the two float32-grid presets (`p1f32`, `combo32`) are T3.

Report: `report/main.tex` (build with `latexmk -pdf`; the course submission zip below contains the built `report.pdf`
and `novelty_statement.pdf`). Binding experiment design: `docs/DESIGN.md`.

## Layout

| Path | Content |
|---|---|
| `src/exactload/vtkio.py`, `geometry.py` | legacy VTK 5.1 centreline reader; arc-length resampling, double-reflection frames, window cutting, CPR grid |
| `src/exactload/prepare.py` | offline window preparation (needs SimpleITK and scipy) |
| `src/exactload/recipe.py`, `schedule.py`, `provenance.py` | per-sample reference semantics, schedule, canonical JSON, chained SHA-256 digests |
| `src/exactload/loaders/` | `base.py` interface, `b0_serial.py` (reference B0), `options.py` (`LoaderOptions` and presets), `composed.py` (all other variants), `hashing.py` (P4) |
| `src/exactload/pipeline.py`, `numerics.py` | shared sample-building stages (np64, omp64, batched torch grids), einsum-order probe |
| `src/exactload/omp_grid.py`, `csrc/grid_omp.c`, `scripts/build_omp.py` | B3 OpenMP grid (ctypes wrapper, C source, gcc build script) |
| `src/exactload/hucache.py`, `cache_build.py` | B1 on-disk HU cache and its builder |
| `src/exactload/compare.py`, `model.py`, `train.py`, `timing.py`, `bench.py` | tier tool (T1/T2/T3), residual 3D U-Net, training step, step timer, benchmark CLI |
| `configs/default.json` | every constant of the design |
| `scripts/lab/campaign.py` | measurement campaign: jobs J1-J7 (one GPU job per call) |
| `scripts/xdevice_probe.py`, `rng_probe.py`, `tier_table.py`, `e2e_compare.py`, `xdevice_diff.py` | cross-GPU probes, tier driver, end-to-end comparison |
| `scripts/collect_results.py` | copies fetched results into `results/raw` and writes the checksum manifest |
| `scripts/build_tables.py`, `cost_model.py`, `make_figures.py` | raw results to tables, cost model, figures and key numbers |
| `notebooks/reproduce.ipynb` | regenerates and checks every table and figure from `results/raw` |
| `report/` | `main.tex`, `refs.bib`, `figures/` (generated), `key_numbers.json` (generated) |
| `results/raw/`, `results/tables/` | raw measurement outputs per machine with `MANIFEST.sha256`; tables generated from them |
| `data/` | `cases.txt`, window index `windows-v1.jsonl`, `prepare-v1_report.json` |
| `docs/DESIGN.md` | experiment design v1 (workload, tiers, protocol) |
| `tests/` | pytest suite (synthetic windows; real-data tests skip if data is absent) |
| `requirements-lock.txt`, `requirements-analysis.txt` | environment lockfiles |

## Environment

The measurements were taken with Python 3.12.3, torch 2.9.0+cu126 (CUDA 12.6, cuDNN 9.10) and
numpy 2.2.6 on Linux x86_64 (RTX 4090 host). The H200 node used Python 3.13.5 with the same torch
and numpy versions; its exact package list is `results/raw/h200/M1/env.txt`. The RTX 3060 laptop
used Python 3.12.16, numpy 2.5.4 and the same torch build on Windows 11.

Install the measurement environment (Linux x86_64, Python 3.12) from the lockfile, then the package:

```
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt      # torch 2.9.0+cu126 via the extra index in the file
python -m pip install --no-deps -e .                # or: export PYTHONPATH=src
```

`requirements-lock.txt` pins the 31 packages of the RTX 4090 environment (identical in jobs J1-J7
and probes X1-X4). `requirements-analysis.txt` adds what the table, figure, notebook and test scripts
need (matplotlib, pandas, pytest, nbformat, nbclient, ipykernel, nbconvert). The table and figure
scripts import numpy and matplotlib only, so for the no-GPU reproduction below it is enough to run
`python -m pip install -r requirements-analysis.txt` in any Python 3.12 environment.

Optional extras: `python -m pip install -e ".[prepare]"` adds SimpleITK and scipy (window preparation;
both are in the lockfile). The B3 OpenMP grid needs gcc with OpenMP: `python scripts/build_omp.py`
writes the libraries to `build/` (`--out DIR` to change it; set `EXACTLOAD_OMP_BUILD=DIR` if you do).
Cold page-cache runs (`--cache cold`) use `os.posix_fadvise` and need Linux; on Windows a run records
`cache_mode = "cold-unsupported"` and continues. All timing runs need an NVIDIA GPU.

## Dataset

Two public datasets are used; no labels of any kind are read.

| Data | Source | Licence |
|---|---|---|
| ImageCAS CCTA volumes (Zeng et al., 2023, doi 10.1016/j.compmedimag.2023.102287) | Kaggle, https://www.kaggle.com/datasets/xiaoweixumedicalai/imagecas | Apache-2.0 |
| ImageCAS-X reference centrelines (Bransby et al., arXiv:2608.30404) | Zenodo v1, https://zenodo.org/records/21887809 (doi 10.5281/zenodo.21887809; a newer version exists) | CC BY 4.0 |

Only `volumes_native/<id>.img.nii.gz` and `centerlines_reference/<id>.coronary_{left,right}_centerline.vtk`
are read; `--root` must contain these two folders (the layout of the `ImageCAS-X_800` directory
used here). The 50 case IDs in `data/cases.txt` were drawn with
`numpy.random.default_rng(738)` from a subset of the ImageCAS-X official training split
(`docs/DESIGN.md`, section 1).

Window preparation (CPU, offline, not part of the timed loop), with placeholder paths:

```
python -m exactload.prepare --cases data/cases.txt --root /path/to/ImageCAS-X_800 --out /path/to/windows-v1
```

It writes one uncompressed `.npz` per window (an int16 region of interest of the native volume plus
the frames), `windows.jsonl` and `prepare_report.json` into the output directory. The committed
copies are `data/windows-v1.jsonl` (890 lines: window id, case, tree, cell, start, ROI shape, bytes,
SHA-256 and coordinate convention of each window file) and `data/prepare-v1_report.json` (config
hash, 50 cases, 352 paths, 890 windows, 1,736,335,710 bytes, coordinate convention LPS for all
cases). The SHA-256 values identify the exact window files read by the committed measurements; a
regenerated set should be compared by the other index fields, since byte identity of re-created
`.npz` files is not claimed. The loaders expect the index under the name `windows.jsonl`.

## Reproduce the results from the committed raw data

No GPU and no dataset are needed. Run from the repository root.

Main figures (reads `results/tables` only):

```
python scripts/make_figures.py
```

This writes `fig_steps`, `fig_throughput` (the main figure) and `fig_cost_model` as PDF and PNG
into `report/figures/` and the numbers quoted in the report into `report/key_numbers.json`
(`--tables-dir`, `--out-dir`, `--numbers` change the locations). The output is deterministic: a
rerun gives the committed bytes.

Full chain, from the raw logs to the figures:

```
python scripts/collect_results.py --verify          # results/raw against MANIFEST.sha256
python scripts/build_tables.py                      # results/raw -> results/tables (20 tables)
python scripts/cost_model.py                        # results/tables/throughput_summary.csv -> cost model (4 files)
python scripts/make_figures.py                      # results/tables -> report/figures, report/key_numbers.json
```

The default output locations are the committed ones. To rebuild without touching them, write to a
scratch directory and compare:

```
python scripts/build_tables.py --out-dir /tmp/t
python scripts/cost_model.py --tables-dir /tmp/t --out-dir /tmp/t
python scripts/make_figures.py --tables-dir /tmp/t --out-dir /tmp/t/fig --numbers /tmp/t/key_numbers.json
```

The tables and PDF figures were checked byte-identical to the committed ones under numpy 2.2.6
and 2.5.4. The tarballs in `results/raw` are read member by member; nothing is unpacked.

Notebook (verifies the manifest, rebuilds all tables in a temporary directory and asserts that
they are byte-identical to `results/tables`, shows the tier, throughput and cost-model tables,
draws the three figures, prints `report/key_numbers.json`):

```
jupyter nbconvert --to notebook --execute notebooks/reproduce.ipynb --output-dir /tmp/nb
```

The executed copy goes to `--output-dir`; the committed notebook has no stored outputs. The notebook
rewrites `report/figures/*` and `report/key_numbers.json` in place (same content).

## Correctness tests

```
python -m pytest -q
```

The suite covers geometry, VTK reading, the schedule and digests, B0 determinism, the exact
variants against B0 on synthetic windows, the portable-noise recipe, the campaign CLI, the table
builder, the cost model and the figures (including a headless run of the notebook). GPU tests skip
without CUDA; the OpenMP tests skip when the library is not built.

Real-data tests read two environment variables and skip when they are unset:

| Variable | Meaning |
|---|---|
| `EXACTLOAD_IMAGECAS_ROOT` | ImageCAS-X root, e.g. `/path/to/ImageCAS-X_800` |
| `EXACTLOAD_WINDOWS` | prepared windows directory, e.g. `/path/to/windows-v1` |

Smoke test without the dataset (needs a CUDA GPU): synthetic windows go through the same
cutting code as real ones, and B0 and p1 are compared for exactness.

```
python -c "from exactload.synth import make_synthetic_windows; make_synthetic_windows('synthetic-windows')"
python -m exactload.bench --variant b0 --precision fp32det --updates 4 --warmup 1 --reps 2 --dump-samples 16 --windows synthetic-windows --out /tmp/t/b0
python -m exactload.bench --variant p1 --precision fp32det --updates 4 --warmup 1 --reps 2 --dump-samples 16 --windows synthetic-windows --out /tmp/t/p1
python -m exactload.compare --ref /tmp/t/b0 --cand /tmp/t/p1      # expected: tier=T1
```

## Re-running the measurements

All measurements use `exactload.bench` (`python -m exactload.bench --help`): `--mode throughput`
(20 warm-up and 200 measured updates, 3 repetitions in fresh processes, BF16) or `--mode attribution`
(every step synchronised), `--precision fp32det` for equivalence runs, seed 17, warm page cache
unless stated. The RTX 4090 jobs are driven by `scripts/lab/campaign.py`, one job per call:

```
python scripts/lab/campaign.py --job J2 --windows /path/to/windows-v1 --out /path/to/out/J2 --work /path/to/work
python scripts/lab/campaign.py --job J6 --windows /path/to/windows-v1 --out /path/to/out/J6 --work /path/to/work --e2e-ref /path/to/out/J5
python scripts/lab/campaign.py --job J1 --windows /path/to/windows-v1 --dry-run     # print the invocations only
```

`--smoke` divides all update counts by about 20, `--only NAME[,NAME]` runs part of a job,
`--budget-s` sets the time budget (2400 s). `--out` and `--work` default to `$LAB_OUTPUT_DIR` and
`$LAB_RUN_DIR`. Each job writes `campaign_summary.json` and `campaign_outputs.tar.gz`. Fetched
results are then copied into `results/raw` and checksummed with
`python scripts/collect_results.py --host-dir ... --dev-dir ... --madar-dir ...` (see its docstring for
the expected folders), and the chain above regenerates tables and figures.

| Run | Hardware | What it runs | Tables built from it |
|---|---|---|---|
| J1 | RTX 4090 | FP32 deterministic tier runs of all 11 presets, compared with b0; attribution runs of b0, b1, b3, p1, p4 | `tiers`, `attribution_steps`, `cost_model_terms` |
| J2 | RTX 4090 | throughput of b0, b1, b2, b3, b3fma, p1 | `throughput_*`, `per_update`, `cost_model` |
| J3 | RTX 4090 | throughput of p1f32, p3, p4, combo, combo32 | same |
| J4 | RTX 4090 | cold page cache (b0, b1, b2, p3, combo); sweeps: micro-batch 1/4 (b0, combo), b2 threads 2/8, p3 depth 2, 32 samples per window (b0, combo) | same |
| J5, J6 | RTX 4090 | end-to-end 2000 updates, FP32 deterministic, b0 (J5) and combo (J6), with weight digests; J6 compares with J5 | `e2e` |
| J7 | RTX 4090 | portable noise (`--noise-chunk 8192`): tier runs of all presets, attribution and throughput of b0 and combo with and without it | `tiers_portable`, `portable_cost`, `attribution_portable` |
| X1, X4 | RTX 4090 | `scripts/xdevice_probe.py --updates 2` (X4 with `--noise-chunk 8192`): digest of every recipe stage | `xdevice_stages`, `xdevice_synthetic`, `xdevice_portable_stages`, `xdevice_pairs` |
| X2, X3 | RTX 4090 | `scripts/rng_probe.py` (default sweep; X3: element counts around the RNG grid cap) | `rng_sweep`, `rng_devices`, `rng_edges`, `rng_pairs` |
| laptop | RTX 3060 Laptop | the four probes above and two b0 tier runs (`--precision fp32det --updates 10 --warmup 2 --reps 2 --dump-samples 16`, plain and `--noise-chunk 8192`) | `xdevice_*`, `rng_*`, `xgpu_tiers` |
| M1 | H200 (Slurm) | the four probes and the same two b0 tier runs | same as laptop |
| M2 | H200 (Slurm) | attribution of b0 and p1, throughput of combo, b0, p3, p1, b2, p4 (arguments of J1, J2, J3) | `attribution_steps_h200`, H200 rows of `throughput_*`, H200 part of `cost_model` |
| laptop traces | RTX 3060 Laptop | profiler traces of b0 and combo (`--trace-updates 3`, see Profiling data) | `trace_streams` |

The Slurm jobs M1 and M2 are the exact batch scripts `results/raw/h200/M1/job.slurm` and
`M2/job.slurm`; set the path variables at their top (staged code, windows, virtual environment)
before submitting, and drop the `--dependency` line of M2 if M1 is not queued. The probes and tier
runs of the laptop were run by hand with the arguments in the table.

## Results layout

`results/raw/` holds one folder per machine: `rtx4090/c1-J1 ... c1-J7, c1-X1 ... c1-X4` (campaign
summary, packed outputs, runner receipt, state, contract with the SHA-256 of every staged source
file, and environment), `rtx3060/xdevice`, `rtx3060/xgpu` and `rtx3060/traces`, and `h200/M1`, `h200/M2` (packed
outputs, batch script, package list, accounting line, Slurm stdout and stderr). `MANIFEST.sha256`
lists the SHA-256 of every file; `python scripts/collect_results.py --verify` checks it. Host names,
GPU UUIDs, user paths and account names in these files are redacted, see `results/REDACTIONS.md`.

Profiling data: the per-step timings of an update (`file_read`, `grid`, `h2d`, `grid_sample`, `lesion`,
`augment`, `window`, `hash`, `fwd_bwd`, `optim`) come from attribution-mode runs (`--mode attribution`),
which write these as columns of `rep<r>.csv` and the medians into `summary.json`. They are inside the
campaign tarballs (J1, J7: `runs/attr_*/`) and the Madar tarball (M2) and are condensed in
`attribution_steps*.csv`.

Profiler traces: one Chrome trace each of the serial reference `b0` and the composed loader `combo`
(producer thread on its own CUDA stream, batched GPU grid, deferred hashing on a copy stream), in
`results/raw/rtx3060/traces/<variant>/rep0_trace.json.gz` (about 3 MB each, gzip-compressed JSON), with the
run's `rep0.json` and `summary.json`. They were recorded with `torch.profiler` (CPU and CUDA activities) on
the RTX 3060 Laptop GPU, not on the measurement GPUs, with

```
python -m exactload.bench --variant <b0|combo> --mode throughput --precision bf16 --updates 20 --warmup 10 \
    --reps 1 --trace-updates 3 --windows <windows dir> --out results/dev/traces/<variant>
```

`--trace-updates K` traces measured updates `warmup` to `warmup+K-1` of repetition 0 only; each is a
`update:<u>` range and each timed step is a `step:<name>` range. Open a trace in Perfetto
(<https://ui.perfetto.dev>, the file can stay gzip-compressed) or in `chrome://tracing` (after `gunzip`).
The profiler slows the traced updates, so they are not used for any timing number; all timings come from the
untraced runs above. `trace_streams.csv` summarises the traces per CUDA stream.

Tables in `results/tables/` (all generated; do not edit):

| File | Content |
|---|---|
| `throughput_reps.csv` | one row per (job, invocation, repetition): p50, p95, mean, run wall time, host load, GPU name |
| `throughput_summary.csv` | one row per invocation: medians across repetitions, p50 spread, speedup vs b0 |
| `per_update.csv` | wall time of every measured and warm-up update |
| `attribution_steps.csv`, `attribution_steps_h200.csv` | median ms per update of each step (RTX 4090 job J1; H200 job M2) |
| `attribution_portable.csv`, `portable_cost.csv` | J7: step medians and p50 of b0 and combo with and without portable noise |
| `tiers.csv`, `tiers_portable.csv` | exactness tier of every preset (B0 noise; portable noise) with digest and sample differences |
| `xgpu_tiers.csv` | tier of the same recipe across GPU pairs (RTX 4090, RTX 3060 Laptop, H200) |
| `e2e.csv` | 2000-update end-to-end comparison of b0 and combo (digests, losses, weights, timing) |
| `xdevice_stages.csv`, `xdevice_synthetic.csv`, `xdevice_portable_stages.csv`, `xdevice_pairs.csv` | where two GPUs first differ, per recipe stage and per synthetic probe |
| `rng_sweep.csv`, `rng_edges.csv`, `rng_pairs.csv`, `rng_devices.csv` | seeded GPU/CPU/NumPy noise equality across GPUs by element count; SM counts |
| `trace_streams.csv` | from the profiler traces: per CUDA stream, kernels and kernel busy time per traced update; per variant the summed and the union busy time across streams, their overlap, and the update wall time |
| `cost_model_terms.csv`, `cost_model.csv`, `cost_model_beta.csv`, `cost_model.json` | cost-model terms, predictions against measurements, per-row beta, summary (beta 0.159; 26 of 28 predictions within 5%) |

## Hardware and software metadata

Recorded in the run metadata (`rep*.json`), `environment.json`, `env.txt` and the Slurm output.

| | RTX 4090 lab host | H200 Madar node | RTX 3060 laptop |
|---|---|---|---|
| GPU | RTX 4090 (24,564 MiB) | H200 (143,771 MiB) | RTX 3060 Laptop (6 GB) |
| CPU | Intel Core i9-14900KF, 32 logical CPUs | Intel Xeon Platinum 8562Y+, 2 x 32 cores; job allocation 8 CPUs, 48 GB | Intel (family 6, model 141), 16 logical CPUs |
| OS | Linux 6.11, glibc 2.39 | Linux 5.14 (el9), glibc 2.34 | Windows 11 (10.0.26200) |
| Python | 3.12.3 | 3.13.5 | 3.12.16 |
| torch / CUDA / cuDNN | 2.9.0+cu126 / 12.6 / 9.10 | same | same |
| numpy | 2.2.6 | 2.2.6 | 2.5.4 |
| NVIDIA driver | 535.309.01 | 580.95.05 | 610.60 |
| Threads | OMP and MKL 4 | OMP and MKL 4 | torch 8 |

The RTX 4090 host is a shared lab machine; host load at the start and end of every repetition is
in the metadata and in `throughput_reps.csv`.

## Model revision

There are no pretrained weights and no external model code. The model is the residual 3D U-Net
in `src/exactload/model.py` (4 stages, features 16/32/64/128, residual blocks 1/2/2/2, instance
norm, 4 input channels, 1 output logit), trained from a seeded initialisation. Every run records
the git commit (`git_commit`, `git_dirty`) and the hash of `configs/default.json` (`config_hash`,
`fc266d0d...` for design v1) in its metadata. On the lab host the code was staged without a `.git`
directory, so `git_commit` reads `no-commit` there; the commit the staged tree was exported from is
in `campaign_summary.json` (`host.code.staged_from_head`: `62bea1a` for J1-J6, `9d734cd` for J7), and
`contract.json` lists the SHA-256 of every staged source file, `model.py` included. The H200 runs
record `4045753`, the laptop tier runs `9d734cd`.

These short hashes belong to the private development history; this public repository starts from a single
commit of the final state. Between `62bea1a` and `9d734cd` the only source change is the default-off
`--noise-chunk` option (`recipe.py`, `config.py`, `compare.py`, `pipeline.py`, `bench.py`); after `9d734cd` the
source files changed only by the default-off `--trace-updates` option (`bench.py`, `timing.py`) and docstring
paths. `model.py`, the loaders and the default recipe are unchanged since the measurements, which the
`contract.json` SHA-256 lists let you check file by file.

## Variants (presets, `--variant`)

`b0` reference; `b1` HU cache (`--hu-cache DIR`, built by `python -m exactload.cache_build --windows W --out DIR`);
`b2` thread-pool prefetch (`--threads 4 --depth 2`); `b3` / `b3fma` OpenMP grid (build first with
`python scripts/build_omp.py`; `OMP_NUM_THREADS` sets the team size); `p1` / `p1f32` batched GPU grid in
float64 / float32; `p3` prefetch thread on its own CUDA stream (`--depth 1`); `p4` deferred hashing
(`--hash-threads 1`, `drain_s` in the run JSON); `combo` = p1 + p3 + p4; `combo32` = p1f32 + p3 + p4.
Presets are `LoaderOptions(grid, cache, prefetch, hashing)` points; unsupported combinations raise.
Attribution mode is refused for prefetching variants (b2, p3, combo*). The fused-augmentation
proposal P2 of the design was dropped by the priority rule fixed before measurement.

## Exactness tiers

T1: all three chained digests (logical, input, target) equal those of B0 at the same config and
seed. T2: logical and target digests equal, inputs differ by at most 1e-6 after windowing, repeated
runs agree. T3: anything else. Each repetition of `exactload.bench` runs in a fresh subprocess;
`--out` is a directory with `rep<r>.csv`, `rep<r>.json` (metadata, chained digests, per-sample
digests), `updates.csv` and `summary.json`. The smoke test above shows the two-run comparison with
`exactload.compare`; `python scripts/tier_table.py --windows W --hu-cache C --out DIR` does it
for all presets (J1 and J7 do the same inside the campaign).

## Adding a loader variant

Subclass `exactload.loaders.base.Loader`, implement `get_update(u) -> UpdateBatch`
(inputs `[8,4,4,64,40,40]` float32 cuda, targets `[8,4,64,40,40]` uint8 cuda, per-sample
records), fill `self._records`, optionally implement `prepare()` / `finalize()` for one-time
costs and deferred hashing, and register the class in `loaders/__init__.py`.
Use `recipe.plan_sample` for all random draws so the logical digest stream is shared.

## Credits and licences

Data: ImageCAS (Apache-2.0) and ImageCAS-X (CC BY 4.0); please cite the papers listed in the
dataset section. The windowing constants and the lesion model follow CORA (Hao et al.,
arXiv:2603.24847); the frames use the double-reflection method (Wang et al., 2008). The code in
this repository was written by Rui Hu; no third-party model or loader code is copied.
Report: Rui Hu and Ibrahim (Abe) M. Elfadel, Khalifa University of Science and Technology.
The code is released under the MIT licence (`LICENSE`). The CCTA data are not included; their licences are listed above.

## Submission package

`python scripts/make_submission.py` builds the course-submission zip `dist/COSC738_Project_RuiHu.zip` (`dist/`
is git-ignored) from the committed state: it takes the files from `git archive HEAD` (never the working
tree), builds `report.pdf` and `novelty_statement.pdf` with `latexmk` (dates and PDF ids fixed from the commit,
so the PDFs are reproducible), executes `notebooks/reproduce.ipynb` inside the archived tree, and writes a
deterministic zip with one top-level folder: `report.pdf`, `novelty_statement.pdf`, `reproduce_executed.ipynb`,
`SUBMISSION_README.md` (guide, commit hash), `SHA256SUMS.txt` and `code/` (the archived repository). Before
writing the zip it scans every member, including archives and the executed notebook, for user-profile paths,
OneDrive folder names, other home directories, e-mail addresses and GPU or boot identifiers, and refuses to
write the zip if it finds any.

It refuses to run when tracked files have uncommitted changes (`--allow-dirty` overrides; the zip still reflects
HEAD) and when `report/main.tex` still uses the `\pend{...}` placeholder macro (`--draft` overrides and adds a
`_DRAFT` suffix to the name). Other options: `--out PATH`, `--report-pdf` and `--novelty-pdf` (use existing PDFs
instead of building), `--skip-notebook`. It needs `latexmk` with a TeX Live installation, and the
`requirements-analysis.txt` packages (jupyter, nbconvert; PyMuPDF is optional and only gives page counts).
Its checks are tested by `tests/test_make_submission.py`.
