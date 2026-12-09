"""Benchmark harness (DESIGN section 7).

    python -m exactload.bench --variant b0 --mode {throughput,attribution} \
        --windows /path/to/windows-v1 --updates N --warmup W --reps R \
        --cache {warm,cold} --precision {bf16,fp32det} --seed 17 --out results/raw/<name>

Variant-specific options: --hu-cache DIR (b1), --threads/--depth (b2, p3), --hash-threads (p4).
Sweep options: --micro-batch N (1/2/4/8; effective batch stays 8 samples, accumulation = 8/N),
--samples-per-window S (first S cross-sections of each window, multiple of 8, default 64).
--weights-digest stores SHA-256 digests of the model state_dict and optimiser state in the rep JSON
(end-to-end bit-for-bit check).  Every rep JSON also records host load (os.getloadavg, psutil) at
the start and end of the repetition.
--dump-samples K saves the first K samples (inputs/targets as .npy) of repetition 0 for
`python -m exactload.compare`.
--trace-updates K (default 0 = off) records a torch.profiler Chrome trace of measured updates
warmup .. warmup+K-1 of repetition 0 (CPU and CUDA activities, named `update:<u>` and `step:<name>` ranges)
and stores it gzip-compressed as <trace-dir>/rep0_trace.json.gz (--trace-dir, default <out>/trace).  The
profiler overhead makes the traced updates (and the repetition's run wall time) unusable as timings.

Every repetition runs in a fresh subprocess. Outputs under <out>/:
    rep<r>.csv      one row per update (warm-up rows flagged is_warmup=1)
    rep<r>.json     run metadata, chained digests, per-sample digests, summary
    updates.csv     all repetitions concatenated
    summary.json    per-repetition p50/p95 and their median across repetitions
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

STEP_COLS = ("file_read", "grid", "h2d", "grid_sample", "lesion", "augment",
             "window", "hash", "fwd_bwd", "optim")


# --------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------
def _run(cmd, cwd=None):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.startswith("model name"):
                    return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def host_load(first: bool) -> dict:
    """Host load snapshot: 1/5/15-min load average (Linux/macOS) and psutil CPU percent.

    The start snapshot blocks 0.2 s for a psutil reading; the end snapshot reports the mean CPU
    utilisation since the start snapshot, i.e. over the whole repetition.
    """
    rec = {"utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "loadavg": None, "cpu_percent": None}
    try:
        rec["loadavg"] = [float(x) for x in os.getloadavg()]
    except (AttributeError, OSError):
        pass
    try:
        import psutil
        rec["cpu_percent"] = float(psutil.cpu_percent(interval=0.2 if first else None))
        rec["cpu_percent_semantics"] = ("0.2 s sample" if first else "mean since the start snapshot")
        rec["psutil_cpu_count_logical"] = psutil.cpu_count(logical=True)
    except Exception:       # psutil missing or unusable: loadavg only
        pass
    return rec


def collect_metadata(cfg, args, device_props, cache_mode, n_windows):
    import numpy
    import torch
    from .config import (config_hash, effective_micro_batch, effective_noise_chunk,
                         effective_samples_per_window)
    from .recipe import rng_grid_cap
    repo = Path(__file__).resolve().parents[2]
    commit = _run(["git", "rev-parse", "--verify", "HEAD"], cwd=repo) or "no-commit"
    dirty = bool(_run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo))
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"])
    uuid = getattr(device_props, "uuid", None)
    return {
        "variant": args.variant, "mode": args.mode, "precision": args.precision,
        "cache_mode": cache_mode, "cache_requested": args.cache, "seed": args.seed,
        "updates_measured": args.updates, "updates_warmup": args.warmup,
        "micro_batch": effective_micro_batch(cfg),
        "accumulation_steps": int(cfg["schedule"]["samples_per_update"]) // effective_micro_batch(cfg),
        "effective_batch_samples": int(cfg["schedule"]["samples_per_update"]),
        "samples_per_window": effective_samples_per_window(cfg),
        "noise_chunk": effective_noise_chunk(cfg), "rng_grid_cap": rng_grid_cap(device_props),
        "weights_digest_requested": bool(args.weights_digest),
        "windows_dir": str(args.windows), "n_windows": n_windows,
        "git_commit": commit, "git_dirty": dirty, "config_hash": config_hash(cfg),
        "design_version": cfg.get("design_version"),
        "gpu_name": device_props.name, "gpu_uuid": str(uuid) if uuid is not None else "",
        "gpu_total_memory_bytes": int(device_props.total_memory),
        "driver": driver, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "torch": torch.__version__, "numpy": numpy.__version__, "python": platform.python_version(),
        "cpu_model": _cpu_model(), "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", ""),
        "host": platform.node(), "os": platform.platform(),
        "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------
# optional profiler trace
# --------------------------------------------------------------------------
TRACE_FILE = "rep0_trace.json.gz"


def start_trace():
    """Start a CPU+CUDA profiler and turn on the named step ranges (timing.set_tracing)."""
    from torch.profiler import ProfilerActivity, profile
    from .timing import set_tracing
    prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
                   with_stack=False, profile_memory=False)
    set_tracing(True)
    prof.start()
    return prof


def stop_trace(prof, path) -> None:
    """Stop the profiler, turn the step ranges off and store the Chrome trace as a deterministic
    (mtime 0, no file name) gzip file at `path`."""
    import torch
    from .timing import set_tracing
    torch.cuda.synchronize()
    prof.stop()
    set_tracing(False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "trace.json"
        prof.export_chrome_trace(str(raw))
        with open(raw, "rb") as src, open(path, "wb") as dst, \
                gzip.GzipFile(filename="", mode="wb", fileobj=dst, compresslevel=9, mtime=0) as gz:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                gz.write(chunk)


# --------------------------------------------------------------------------
# child: one repetition
# --------------------------------------------------------------------------
def run_child(args) -> int:
    if args.precision == "fp32det":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    from .config import (apply_run_overrides, effective_micro_batch, effective_samples_per_window,
                         load_config)
    from .loaders import get_loader_class
    from .schedule import Schedule
    from .timing import StepTimer, WallClock
    from .train import Trainer, set_precision_mode
    from .windows import WindowIndex, cold_supported, read_file_bytes, reset_cold_state

    cfg = load_config(args.config)
    cfg["schedule"]["run_seed"] = args.seed
    apply_run_overrides(cfg, args.samples_per_window, args.micro_batch, args.noise_chunk)
    load_start = host_load(True)
    set_precision_mode(cfg, args.precision)
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)

    index = WindowIndex.load(args.windows)
    total = args.warmup + args.updates
    sched = Schedule(index.window_ids(), args.seed, total, cfg["schedule"]["samples_per_update"],
                     cfg["schedule"]["lesion_slots"])

    cache_mode = args.cache
    if args.cache == "cold" and not cold_supported():
        cache_mode = "cold-unsupported"
    attribution = args.mode == "attribution"
    timer = StepTimer(attribution)
    clock = WallClock()

    loader = get_loader_class(args.variant)(
        cfg, index, sched, device, timer, "cold" if cache_mode == "cold" else "warm",
        threads=args.threads, depth=args.depth, hash_threads=args.hash_threads,
        cache_dir=args.hu_cache)
    trainer = Trainer(cfg, args.precision, device, args.seed, timer)
    reset_cold_state()

    with clock.measure("loader_prepare"):
        loader.prepare()
    if cache_mode == "warm":
        with clock.measure("page_cache_warm"):
            for wi in sched.window_indices_used():
                read_file_bytes(loader.data_path(wi))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    rows, losses = [], []
    dump_dir, n_dumped = None, 0
    if args.dump_samples > 0 and args.rep == 0:
        dump_dir = Path(args.dump_dir) if args.dump_dir else Path(args.out) / "dump"
        dump_dir.mkdir(parents=True, exist_ok=True)
    # Update boundary (DESIGN v1.1): wait for the training stream only, so prefetching
    # variants are not charged for the next update's work already queued on a side stream.
    if args.sync == "stream":
        boundary = torch.cuda.current_stream(device).synchronize
    else:
        boundary = torch.cuda.synchronize
    t_run0 = None
    trace_k = args.trace_updates if args.rep == 0 else 0      # only repetition 0 is traced
    traced = list(range(args.warmup, args.warmup + trace_k))
    prof = None
    for u in range(total):
        if trace_k and u == args.warmup:
            prof = start_trace()
        t0 = time.perf_counter()
        if u == args.warmup:
            t_run0 = t0
        with (torch.profiler.record_function(f"update:{u}") if u in traced else contextlib.nullcontext()):
            batch = loader.get_update(u)
            loss = trainer.update(batch)
            boundary()
        wall = time.perf_counter() - t0
        if dump_dir is not None and n_dumped < args.dump_samples:      # outside the timed section
            for i in range(batch.inputs.shape[0]):
                if n_dumped >= args.dump_samples:
                    break
                np.save(dump_dir / f"sample_{n_dumped:04d}_input.npy", batch.inputs[i].cpu().numpy())
                np.save(dump_dir / f"sample_{n_dumped:04d}_target.npy", batch.targets[i].cpu().numpy())
                n_dumped += 1
        row = {"variant": args.variant, "rep": args.rep, "update": u,
               "is_warmup": int(u < args.warmup), "mode": args.mode,
               "cache_mode": cache_mode, "precision": args.precision, "sync": args.sync,
               "micro_batch": effective_micro_batch(cfg),
               "samples_per_window": effective_samples_per_window(cfg), "wall_s": wall}
        if attribution:
            row.update(timer.take())
        rows.append(row)
        losses.append(loss)
        if prof is not None and u == traced[-1]:
            trace_dir = Path(args.trace_dir) if args.trace_dir else Path(args.out) / "trace"
            stop_trace(prof, trace_dir / TRACE_FILE)
            prof = None
    t_fin = time.perf_counter()
    loader.finalize()                 # P4: wait for outstanding hashes (reported separately)
    torch.cuda.synchronize()
    t_run_end = time.perf_counter()
    drain_s = t_run_end - t_fin
    load_end = host_load(False)
    for r, l in zip(rows, losses):
        r["loss"] = float(l.item())
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_resv = int(torch.cuda.max_memory_reserved())

    walls = np.array([r["wall_s"] for r in rows if not r["is_warmup"]])
    summary = {
        "n_measured": int(len(walls)),
        "wall_s_p50": float(np.percentile(walls, 50)), "wall_s_p95": float(np.percentile(walls, 95)),
        "wall_s_mean": float(walls.mean()), "wall_s_min": float(walls.min()),
        "wall_s_max": float(walls.max()),
        "updates_per_s_p50": float(1.0 / np.percentile(walls, 50)),
        "peak_gpu_mem_allocated_bytes": peak_alloc, "peak_gpu_mem_reserved_bytes": peak_resv,
    }
    if attribution:
        summary["step_median_s"] = {k: float(np.median([r[k] for r in rows if not r["is_warmup"]]))
                                    for k in STEP_COLS}
        summary["step_mean_s"] = {k: float(np.mean([r[k] for r in rows if not r["is_warmup"]]))
                                  for k in STEP_COLS}
    meta = collect_metadata(cfg, args, props, cache_mode, len(index))
    meta["rep"] = args.rep
    meta["host_load"] = {"start": load_start, "end": load_end}
    meta["weights_digest"] = trainer.state_digests() if args.weights_digest else None
    meta["schedule_digest"] = sched.digest()
    meta["one_time_costs_s"] = {**clock.costs, **loader.one_time_costs}
    meta["drain_s"] = drain_s
    meta["sync"] = args.sync
    # Measured-section wall time from the first measured update to the end of the drain:
    # the unambiguous throughput number for overlapped variants (includes dump I/O if enabled).
    meta["measured_run_wall_s"] = (t_run_end - t_run0) if t_run0 is not None else None
    meta["loader_stats"] = loader.extra_stats()
    meta["loader_threads"] = {"threads": args.threads, "depth": args.depth,
                              "hash_threads": args.hash_threads}
    meta["hu_cache"] = args.hu_cache
    if trace_k:
        meta["trace_updates"] = trace_k
        meta["traced_update_indices"] = traced
        meta["trace_file"] = TRACE_FILE
    meta["dump"] = {"dir": str(dump_dir) if dump_dir else None, "n_samples": n_dumped}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["variant", "rep", "update", "is_warmup", "mode", "cache_mode", "precision", "sync",
            "micro_batch", "samples_per_window", "wall_s"]
    if attribution:
        cols += list(STEP_COLS)
    cols.append("loss")
    with open(out / f"rep{args.rep}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    digests = loader.chained_digests()
    with open(out / f"rep{args.rep}.json", "w") as f:
        json.dump({"metadata": meta, "digests": digests, "summary": summary, "drain_s": drain_s,
                   "loader_stats": meta["loader_stats"],
                   "sample_digests": loader.sample_digests()}, f, indent=1)
    loader.close()
    return 0


# --------------------------------------------------------------------------
# parent: spawn repetitions, merge
# --------------------------------------------------------------------------
def run_parent(args) -> int:
    import statistics
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    child_base = [sys.executable, "-m", "exactload.bench", "--child",
                  "--variant", args.variant, "--mode", args.mode, "--windows", str(args.windows),
                  "--updates", str(args.updates), "--warmup", str(args.warmup),
                  "--cache", args.cache, "--precision", args.precision, "--seed", str(args.seed),
                  "--sync", args.sync, "--out", str(out)]
    if args.config:
        child_base += ["--config", str(args.config)]
    for flag, val in (("--hu-cache", args.hu_cache), ("--threads", args.threads), ("--depth", args.depth),
                      ("--hash-threads", args.hash_threads), ("--dump-dir", args.dump_dir),
                      ("--micro-batch", args.micro_batch),
                      ("--samples-per-window", args.samples_per_window),
                      ("--noise-chunk", args.noise_chunk)):
        if val is not None:
            child_base += [flag, str(val)]
    if args.dump_samples:
        child_base += ["--dump-samples", str(args.dump_samples)]
    if args.weights_digest:
        child_base += ["--weights-digest"]
    if args.trace_updates:
        child_base += ["--trace-updates", str(args.trace_updates)]
        if args.trace_dir:
            child_base += ["--trace-dir", str(args.trace_dir)]
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    if args.precision == "fp32det":
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for r in range(args.reps):
        print(f"[bench] repetition {r + 1}/{args.reps} (fresh process)", flush=True)
        rc = subprocess.run(child_base + ["--rep", str(r)], env=env).returncode
        if rc != 0:
            print(f"[bench] repetition {r} failed with exit code {rc}", file=sys.stderr)
            return rc
    # merge
    reps = []
    all_rows, cols = [], None
    for r in range(args.reps):
        with open(out / f"rep{r}.json") as f:
            reps.append(json.load(f))
        with open(out / f"rep{r}.csv", newline="") as f:
            rd = csv.DictReader(f)
            cols = rd.fieldnames
            all_rows.extend(list(rd))
    with open(out / "updates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    p50 = [r["summary"]["wall_s_p50"] for r in reps]
    p95 = [r["summary"]["wall_s_p95"] for r in reps]
    summary = {
        "variant": args.variant, "mode": args.mode, "precision": args.precision,
        "cache_mode": reps[0]["metadata"]["cache_mode"], "reps": args.reps,
        "updates": args.updates, "warmup": args.warmup,
        "p50_per_rep_s": p50, "p95_per_rep_s": p95,
        "p50_median_across_reps_s": statistics.median(p50),
        "p95_median_across_reps_s": statistics.median(p95),
        "peak_gpu_mem_allocated_bytes": max(r["summary"]["peak_gpu_mem_allocated_bytes"] for r in reps),
        "drain_s_per_rep": [r.get("drain_s", 0.0) for r in reps],
        "digests_per_rep": [r["digests"] for r in reps],
        "digests_identical_across_reps": all(r["digests"] == reps[0]["digests"] for r in reps),
        "micro_batch": reps[0]["metadata"].get("micro_batch"),
        "samples_per_window": reps[0]["metadata"].get("samples_per_window"),
        "measured_run_wall_s_per_rep": [r["metadata"].get("measured_run_wall_s") for r in reps],
        "host_load_per_rep": [r["metadata"].get("host_load") for r in reps],
    }
    if args.weights_digest:
        summary["weights_digest_per_rep"] = [r["metadata"].get("weights_digest") for r in reps]
    if args.mode == "attribution":
        summary["step_median_s_per_rep"] = [r["summary"]["step_median_s"] for r in reps]
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("digests_per_rep", "host_load_per_rep")},
                     indent=1))
    print("digests identical across reps:", summary["digests_identical_across_reps"])
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="b0")
    ap.add_argument("--mode", choices=["throughput", "attribution"], default="throughput")
    ap.add_argument("--windows", required=True)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cache", choices=["warm", "cold"], default="warm")
    ap.add_argument("--precision", choices=["bf16", "fp32det"], default="bf16")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--sync", choices=["stream", "device"], default="stream",
                    help="update boundary: wait for the training stream (DESIGN v1.1) or the whole device")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--hu-cache", default=None, help="HU cache directory (variants with cache=hu)")
    ap.add_argument("--threads", type=int, default=None, help="b2: worker threads (default 4)")
    ap.add_argument("--depth", type=int, default=None, help="b2/p3: updates prepared ahead (b2 2, p3 1)")
    ap.add_argument("--hash-threads", type=int, default=None, help="p4: hashing threads (default 1)")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="samples per forward/backward (1/2/4/8; default from the config, 2); the effective "
                         "batch stays 8 samples, accumulation steps = 8 / N")
    ap.add_argument("--samples-per-window", type=int, default=None,
                    help="use the first S cross-sections of each window (multiple of 8, default 64); the "
                         "lesion path_index range becomes [S/8, 7S/8)")
    ap.add_argument("--noise-chunk", type=int, default=None,
                    help="draw each view's noise in chunks of C elements (recipe.view_noise): identical "
                         "on every GPU whose RNG grid cap is >= C; changes the recipe (compare with b0 at "
                         "the same C).  Default: one randn call per view (the B0 recipe)")
    ap.add_argument("--weights-digest", action="store_true",
                    help="store SHA-256 of the model state_dict and optimiser state at the end of each rep")
    ap.add_argument("--dump-samples", type=int, default=0,
                    help="save the first K samples' inputs/targets (.npy) of repetition 0")
    ap.add_argument("--dump-dir", default=None, help="where to save them (default <out>/dump)")
    ap.add_argument("--trace-updates", type=int, default=0,
                    help="K > 0: record a torch.profiler Chrome trace of measured updates warmup..warmup+K-1 of "
                         "repetition 0 (default 0 = off); the traced updates are not valid timings")
    ap.add_argument("--trace-dir", default=None,
                    help="directory of the trace file rep0_trace.json.gz (default <out>/trace)")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rep", type=int, default=0, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.child:      # fail before spawning any repetition on an invalid sweep value
        from .config import apply_run_overrides, load_config
        apply_run_overrides(load_config(args.config), args.samples_per_window, args.micro_batch,
                            args.noise_chunk)
    if not 0 <= args.trace_updates <= args.updates:
        raise SystemExit("bench: --trace-updates must be between 0 and --updates")
    if args.child:
        return run_child(args)
    return run_parent(args)


if __name__ == "__main__":
    sys.exit(main())
