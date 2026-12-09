# Experiment design (v1, 2026-11-13)

This document fixes the workload, the exactness contract and the measurement protocol
**before** any variant is timed. Every loader variant must implement exactly this
workload; a change here is a new design version (v2, ...) with a dated note, and all
variants are re-measured under it.

## 1. Data

- Source: ImageCAS native CCTA volumes (`*.img.nii.gz`, Apache-2.0) and ImageCAS-X
  reference centrelines (`*.coronary_{left,right}_centerline.vtk`, CC BY 4.0).
- Cases: the 50 IDs in `data/cases.txt`, drawn with `numpy.random.default_rng(738)` from a
  subset of the ImageCAS-X official training split that excludes cases reserved by the
  author's other projects. No labels of any kind are read.
- Paths: every polyline **cell** of each centreline file whose arc length is at least 32 mm.
  Cells are used as-is (no tree assembly); shared junction points are allowed.
- Coordinate convention: decided empirically by `prepare.py` (see §2) and recorded in the
  window index; the run fails if the check does not pass.

## 2. Offline window preparation (`prepare.py`, CPU, not part of the timed loop)

For each path:

1. Resample by arc length at 0.5 mm (linear interpolation along the polyline, float64).
2. Rotation-minimising frames by the double-reflection method (Wang et al., 2008). Initial
   normal: `normalize(cross(t0, e))`, where `e` is the coordinate axis least aligned with `t0`.
3. Windows of 64 consecutive samples starting every 32 samples (16 mm stride); only windows
   fully inside the path.
4. ROI: for both viewing angles (0°, 30°) compute the 40×40 cross-section grid (§3) in world
   coordinates, convert to continuous voxel indices of the native volume, and crop
   `[floor(min)-2, ceil(max)+2]` per axis, clipped to the volume. Store the crop as int16.
5. Write one uncompressed `.npz` per window with: `roi_hu` (int16, z-y-x), `roi_offset_zyx`
   (int64[3]), `spacing_xyz`, `origin`, `direction` (float64; the native image geometry),
   `centers`, `normals`, `binormals` (float64[64,3], world coordinates).
6. Append a line to `windows.jsonl`: window_id, case, tree, cell, start, ROI shape, file
   bytes, file SHA-256.

Alignment check (must pass for every case): the median native HU sampled at all centreline
points is ≥ 200 (contrast-filled lumen). Try world = SimpleITK physical (LPS) first, then
RAS (x, y negated); record the convention that passes; fail if neither does.

## 3. Per-sample recipe (the reference semantics, implemented by B0)

Given a window and its schedule entry (§4):

1. **Grid** (float64 NumPy, then cast to float32). For angle θ ∈ {0°, 30°}:
   `n = cosθ·N + sinθ·B`, `b = −sinθ·N + cosθ·B`; offsets `o_k = (k − 19.5)·0.5 mm`, k = 0..39;
   `world[s, i, j] = c_s + o_j·n_s + o_i·b_s`; continuous voxel index
   `idx = inv(direction)·(world − origin) / spacing` (x, y, z) minus the ROI offset;
   normalised to [−1, 1] with `align_corners=True` per ROI axis. `valid` = index inside the ROI.
2. **Resample**: `torch.nn.functional.grid_sample(roi_float32[None,None], grid, mode='bilinear',
   padding_mode='zeros', align_corners=True)` on the GPU; invalid voxels set to −1024 HU.
   Output per angle: [64, 40, 40] HU.
3. **Synthetic lesion** (slots flagged `lesion=True`, CORA-style): 1–3 Gaussian blobs with
   σ ∈ [0.7, 2.0] mm. Blob centres are defined in **world space**: a path index s ∈ [8, 56),
   a radial offset r ∈ [0, 1.5] mm at a random in-plane angle (angle-0 frame). Target HU is
   drawn from calcified [800, 1500] or soft [30, 90] with probability ½ each.
   For every CPR voxel with world position x: `w(x) = max_blobs exp(−|x − μ|² / 2σ²)`;
   `HU ← HU·(1 − w) + HU_target·w`; target mask = `w ≥ 0.5`. The same world-space lesion is
   applied to both angles. Lesion parameters come from the slot's NumPy `SeedSequence`.
4. **Augmentation**, per (angle, strength) view, strength ∈ {weak, strong}:
   gain U[0.95, 1.05] / U[0.90, 1.10]; offset U[−20, 20] / U[−40, 40] HU;
   noise σ U[0, 10] / U[0, 20] HU. Scalars from
   `numpy SeedSequence([run_seed, epoch, window_seed32, angle_idx, strength_idx])`;
   Gaussian noise from `torch.Generator(device='cuda').manual_seed(noise_seed)` with
   `torch.randn` **on the GPU** (this device choice is part of the contract).
   `HU_view = HU·gain + offset + σ·noise`; invalid voxels reset to −1024.
5. **Windowing** to 4 channels with the published CORA windows (centre, width):
   fat (−100, 140), soft tissue (50, 400), angiographic (350, 700), calcification
   (500, 2000): `x = clamp((HU − (c − w/2)) / w, 0, 1)`, float32.
6. **Output**: input float32 `[4 views, 4 ch, 64, 40, 40]` (views ordered angle-major,
   strength-minor); target uint8 `[4 views, 64, 40, 40]` (per-angle lesion mask, repeated for
   both strengths; all zero for no-lesion slots).
7. **Provenance hash**: per sample, SHA-256 of the canonical JSON logical record (update,
   slot, window_id, epoch, lesion params, augmentation scalars, noise seeds), of the input
   bytes (C-contiguous, little-endian float32) and of the target bytes. Run-level chained
   digests `H_k = SHA256(H_{k−1} ‖ d_k)` for the logical, input and target streams.

## 4. Schedule and training recipe

- Schedule: per epoch e, `rng = default_rng([run_seed, e])` permutes all window indices;
  updates take 8 consecutive windows; slots 0–3 get `lesion=True`, slots 4–7 `False`.
  The schedule is computed up front, so it is identical for every variant by construction.
- Model: 3D residual U-Net (CORA-style, re-implemented), 4 stages, features
  [16, 32, 64, 128], residual blocks [1, 2, 2, 2], strides [1, 2, 2, 2], 4 input channels,
  1 output logit. The 4 views of a sample are independent network inputs.
- Loss: Tversky (α 0.1, β 0.9) + focal (γ 4) on the per-voxel lesion target.
- Optimiser: AdamW, lr 1e-4, weight decay 1e-5, gradient clip 1.0.
  Effective batch 8 samples, micro-batch 2 samples (4 accumulation steps).
- Precision: BF16 autocast for timing runs. Equivalence runs use FP32 with TF32 off,
  `cudnn.deterministic=True`, `torch.use_deterministic_algorithms(True)`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Default run seed 17.

## 5. Variants

| ID | Change relative to B0 |
|---|---|
| B0 | Serial reference: one sample at a time, in the training thread, as in §3 |
| B1 | Precomputed on-disk cache of the resampled HU per window and angle (step 2 output); build time and bytes are charged |
| B2 | Thread-pool prefetcher (no multiprocess workers) |
| B3 | OpenMP C++ grid construction on the CPU |
| P1 | Grids for all samples and angles of an update built in one batched GPU pass |
| P2 | Fused augmentation and windowing (Triton or `torch.compile`), CUDA Graph capture where shapes are static |
| P3 | Double-buffered preparation on a separate CUDA stream |
| P4 | Deferred, batched provenance hashing |

Priority if time runs short: drop P2 first, then the H200 runs.

## 6. Exactness tiers

Compared against B0 at the same config and seed:

- **T1**: all three chained digests identical.
- **T2**: logical and target digests identical; inputs differ but the per-sample maximum
  absolute difference of the windowed input is ≤ 1e-6, and two repeated runs of the variant
  give identical digests.
- **T3**: anything else, including any variant whose repeated runs differ.

## 7. Measurement protocol

- **Throughput mode** (all headline numbers): no synchronisation inside the update; one
  `torch.cuda.synchronize()` after `optimizer.step()`; per-update wall time with
  `time.perf_counter()`. 20 warm-up updates, 200 measured updates, 3 repetitions in separate
  processes. Report p50 (median) and p95 per repetition and the median across repetitions.
- **Amendment v1.1 (2026-11-13, before any RTX 4090 or H200 measurement).** The update
  boundary is `torch.cuda.current_stream().synchronize()` (the training stream), not a
  device-wide `torch.cuda.synchronize()`. A device-wide wait also waits for the next update's
  preparation already queued on a side stream (P3, combo) and so understates overlap. Work
  that a variant puts on the default stream (B0, B1, B3, P1, P4, and B2's worker threads) is still waited
  for. Each run also records `measured_run_wall_s`, the wall time from the first measured
  update to the end of the hash drain; mean time per update = `measured_run_wall_s` / N is
  reported next to p50/p95. `--sync device` keeps the v1 behaviour for comparison.
- **Attribution mode** (step breakdown and cost-model inputs only): synchronise at every
  step boundary and time each step (file read, grid, H2D, grid_sample, lesion, augmentation,
  windowing, hashing, forward/backward, optimiser). It perturbs overlap, so its totals are
  never used as throughput numbers.
- **Page cache**: *warm* = all window files read once before timing; *cold* =
  `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on each file before its first read
  (Linux only). Every row records which.
- **One-time costs** (cache build, compilation, graph capture) are timed and reported
  separately and charged in the break-even analysis.
- **Metadata** per run: git commit, config hash, GPU name and UUID, driver, CUDA, torch,
  Python, CPU model, thread settings, host, UTC time, page-cache mode. Host names, GPU UUIDs, user paths and account names are redacted in the committed copy (`results/REDACTIONS.md`).
- Raw outputs: one CSV row per update (`results/raw/`), one JSON per run with metadata and
  digests. Figures and tables are regenerated only from these files.

## 8. Resources

- Development and smoke tests: local RTX 3060 Laptop (6 GB).
- Measurements: one RTX 4090 of a shared lab host; each job ≤ 45 min, course total ≤ 12 GPU-hours. Optional cross-GPU check: one H200 on KU's Madar cluster, ≤ 4 GPU-hours.
- The lab host sandbox forbids `/dev/shm`, so multiprocess DataLoader workers are not
  available; this is a property of the studied environment, not a shortcut.
