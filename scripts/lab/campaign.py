"""RTX 4090 measurement campaign (one GPU job per call).

    python scripts/lab/campaign.py --job J1 [--smoke] --windows <dir> [--out <dir>] [--work <dir>]
                                   [--budget-s 2400] [--e2e-ref <J5 outputs>] [--dry-run]
                                   [--only NAME[,NAME...]] [--e2e-updates N]

--only NAMES        run just these invocations of the job (comma-separated `name`s, e.g. thr_b0,thr_p3), in
                    the job's own order; unknown or duplicate names are an error (packs a job into several slots)
--e2e-updates N     J5/J6 only: updates of the end-to-end run (default 2000; still divided by --smoke)

--out defaults to $LAB_OUTPUT_DIR and --work to $LAB_RUN_DIR (the lab runner cannot expand
environment variables in job arguments).  Every bench invocation runs as a subprocess of
`python -m exactload.bench`, sequentially; bf16 and a warm page cache unless stated; seed 17.

    J1  tiers + attribution   fp32det exactness runs of every preset + compare vs b0 (tier table),
                              then attribution mode for b0 b1 b3 p1 p4
    J2  throughput A          b0 b1 b2 b3 b3fma p1                 200+20 updates, 3 reps
    J3  throughput B          p1f32 p3 p4 combo combo32            200+20 updates, 3 reps
    J4  cold + sweeps         cold cache b0 b1 b2 p3 combo (1 rep, 200+20); then 120+20, 1 rep:
                              micro-batch 1/4 (b0, combo), b2 threads 2/8, p3 depth 2,
                              samples-per-window 32 (b0, combo)
    J5  end-to-end b0         fp32det, 2000 updates, no warm-up, 1 rep, --weights-digest
    J6  end-to-end combo      same with combo; with --e2e-ref <J5 outputs> it then runs the
                              end-to-end comparison (scripts/e2e_compare.py) against J5
    J7  portable noise        J1-style fp32det tiers of every preset with --noise-chunk 8192, compared vs
                              tier_b0_port; attribution b0 / b0 portable; throughput b0, b0 portable,
                              combo, combo portable (200+20, 3 reps)

One-time costs (OpenMP builds when b3/b3fma are in the job, the HU cache when b1 is) are built into
--work and timed.  Outputs under --out: runs/<name>/ (bench outputs and logs), tier_table.json/.md
(J1), e2e_compare.json (J6 with --e2e-ref), campaign_summary.json and campaign_outputs.tar.gz (fixed
artifact names).  --smoke divides every updates/warm-up count by about 20 (minimum 2; a warm-up of 0
stays 0) so that a whole job runs in minutes on a laptop.  An internal time budget (--budget-s,
counted from the start of the job) stops starting or kills invocations that no longer fit; skipped
and truncated invocations are recorded in the summary (`all_ok`, `failed`, `skipped`); the exit code
stays 0 once the artifacts are written, because the lab runner fetches outputs of succeeded runs only.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # staged code dir (or the repo)
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "scripts"))

PRESET_ORDER = ["b0", "b1", "b2", "b3", "b3fma", "p1", "p1f32", "p3", "p4", "combo", "combo32"]
RESERVE_S = 120.0            # kept free at the end of the budget for compare, summary and tar
MIN_START_S = 30.0           # do not start an invocation with less than RESERVE_S + this left
SEED = 17
PORTABLE_NOISE_CHUNK = 8192  # J7: --noise-chunk N draws each view's noise in chunks of N (GPU-independent)
PORT = ["--noise-chunk", str(PORTABLE_NOISE_CHUNK)]


# --------------------------------------------------------------------------
# job definitions
# --------------------------------------------------------------------------
def scale(n: int, smoke: bool) -> int:
    if not smoke or n == 0:
        return n
    return max(2, round(n / 20))


def _inv(name, variant, updates, warmup, reps, smoke, mode="throughput", cache="warm",
         precision="bf16", extra=(), group="", dump=0, e2e=False, ref=None):
    args = ["--variant", variant, "--mode", mode, "--cache", cache, "--precision", precision,
            "--updates", str(scale(updates, smoke)), "--warmup", str(scale(warmup, smoke)),
            "--reps", str(reps), "--seed", str(SEED)]
    args += list(extra)
    if e2e:
        args += ["--weights-digest"]
    rec = {"name": name, "variant": variant, "args": args, "group": group, "dump": dump}
    if ref is not None:
        rec["ref"] = ref            # tier runs: name of the reference run they are compared with
    return rec


def build_invocations(job: str, smoke: bool, e2e_updates: int = 2000) -> list:
    inv = []
    if job == "J1":
        for v in PRESET_ORDER:
            inv.append(_inv(f"tier_{v}", v, 10, 2, 2, smoke, precision="fp32det", group="tier", dump=16,
                            ref="tier_b0"))
        for v in ("b0", "b1", "b3", "p1", "p4"):
            inv.append(_inv(f"attr_{v}", v, 40, 10, 1, smoke, mode="attribution", group="attribution"))
    elif job == "J2":
        for v in ("b0", "b1", "b2", "b3", "b3fma", "p1"):
            inv.append(_inv(f"thr_{v}", v, 200, 20, 3, smoke, group="throughput"))
    elif job == "J3":
        for v in ("p1f32", "p3", "p4", "combo", "combo32"):
            inv.append(_inv(f"thr_{v}", v, 200, 20, 3, smoke, group="throughput"))
    elif job == "J4":
        for v in ("b0", "b1", "b2", "p3", "combo"):
            inv.append(_inv(f"cold_{v}", v, 200, 20, 1, smoke, cache="cold", group="cold"))
        for v in ("b0", "combo"):
            for mb in (1, 4):
                inv.append(_inv(f"sweep_{v}_mb{mb}", v, 120, 20, 1, smoke,
                                extra=["--micro-batch", str(mb)], group="micro_batch"))
        for t in (2, 8):
            inv.append(_inv(f"sweep_b2_threads{t}", "b2", 120, 20, 1, smoke,
                            extra=["--threads", str(t)], group="threads"))
        inv.append(_inv("sweep_p3_depth2", "p3", 120, 20, 1, smoke, extra=["--depth", "2"], group="depth"))
        for v in ("b0", "combo"):
            inv.append(_inv(f"sweep_{v}_spw32", v, 120, 20, 1, smoke,
                            extra=["--samples-per-window", "32"], group="samples_per_window"))
    elif job in ("J5", "J6"):
        v = "b0" if job == "J5" else "combo"
        inv.append(_inv(f"e2e_{v}", v, e2e_updates, 0, 1, smoke, precision="fp32det", group="e2e", e2e=True))
    elif job == "J7":
        for v in PRESET_ORDER:
            inv.append(_inv(f"tier_{v}_port", v, 10, 2, 2, smoke, precision="fp32det", group="tier", dump=16,
                            extra=PORT, ref="tier_b0_port"))
        inv.append(_inv("attr_b0", "b0", 40, 10, 1, smoke, mode="attribution", group="attribution"))
        inv.append(_inv("attr_b0_port", "b0", 40, 10, 1, smoke, mode="attribution", group="attribution",
                        extra=PORT))
        for v in ("b0", "combo"):
            inv.append(_inv(f"thr_{v}", v, 200, 20, 3, smoke, group="throughput"))
            inv.append(_inv(f"thr_{v}_port", v, 200, 20, 3, smoke, group="throughput", extra=PORT))
    else:
        raise SystemExit(f"unknown job {job!r}; choose J1..J7")
    return inv


def select_invocations(invs: list, only: str | None, job: str) -> list:
    """Keep the invocations named in `only` (comma-separated), in the job's original order."""
    if only is None:
        return invs
    valid = [i["name"] for i in invs]
    names = [n.strip() for n in only.split(",") if n.strip()]
    msg = f"valid names for {job}: {', '.join(valid)}"
    if not names:
        raise SystemExit(f"--only: no invocation names given; {msg}")
    unknown = [n for n in names if n not in valid]
    if unknown:
        raise SystemExit(f"--only: unknown name(s) {', '.join(unknown)}; {msg}")
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise SystemExit(f"--only: duplicate name(s) {', '.join(dups)}; {msg}")
    return [i for i in invs if i["name"] in names]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sh_out(cmd, cwd=None, timeout=30) -> str:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:       # noqa: BLE001
        return ""


def gpu_snapshot() -> list:
    """All GPUs: index, uuid, util %, memory used/total MiB (context for a shared, possibly busy host)."""
    txt = sh_out(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
                  "--format=csv,noheader,nounits"], timeout=20)
    rows = []
    for ln in txt.splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) == 5:
            rows.append({"index": p[0], "uuid": p[1], "util_pct": p[2], "mem_used_mib": p[3],
                         "mem_total_mib": p[4]})
    return rows


def host_info(code: Path) -> dict:
    info = {"node": platform.node(), "platform": platform.platform(), "python": sys.version.split()[0],
            "executable": sys.executable, "cpu_count": os.cpu_count(),
            "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                    "CUDA_VISIBLE_DEVICES", "LAB_CODE_DIR", "LAB_RUN_DIR",
                                                    "LAB_OUTPUT_DIR")},
            "nvidia_driver": sh_out(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
            .splitlines()[:1], "gpus_at_start": gpu_snapshot()}
    try:
        info["loadavg"] = [float(x) for x in os.getloadavg()]
    except (AttributeError, OSError):
        info["loadavg"] = None
    try:
        import numpy
        import torch
        info.update(torch=torch.__version__, torch_cuda=torch.version.cuda, numpy=numpy.__version__)
    except Exception as e:      # noqa: BLE001
        info["torch_import_error"] = f"{type(e).__name__}: {e}"
    # code identity: git commit if the code dir is a checkout, else what the stage snapshot says
    commit = sh_out(["git", "rev-parse", "--verify", "HEAD"], cwd=str(code))
    code_info = {"code_dir": str(code), "stage_id": code.name, "git_commit": commit or None}
    if commit:
        code_info["git_dirty"] = bool(sh_out(["git", "status", "--porcelain", "--untracked-files=no"],
                                             cwd=str(code)))
    staged = code / "STAGED_FROM.txt"
    if staged.exists():
        lines = staged.read_text(encoding="utf-8", errors="replace").splitlines()
        code_info["staged_from_head"] = lines[:3]
    info["code"] = code_info
    return info


def kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:       # noqa: BLE001
        proc.kill()


def run_logged(cmd, env, cwd, log_prefix: Path, timeout: float) -> dict:
    """Run a subprocess with stdout/stderr to <prefix>.out/.err; kill the process tree on timeout."""
    rec = {"cmd": [str(c) for c in cmd], "exit_code": None, "timed_out": False}
    t0 = time.monotonic()
    kw = {"start_new_session": True} if os.name != "nt" else {}
    with open(f"{log_prefix}.out", "w") as so, open(f"{log_prefix}.err", "w") as se:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=so, stderr=se, **kw)
        try:
            rec["exit_code"] = proc.wait(timeout=max(1.0, timeout))
        except subprocess.TimeoutExpired:
            rec["timed_out"] = True
            kill_tree(proc)
            proc.wait()
    rec["wall_s"] = time.monotonic() - t0
    return rec


def tail(path: Path, n=15) -> str:
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def bench_result(run_dir: Path) -> dict | None:
    """Small extract of <run>/summary.json for the campaign summary."""
    p = run_dir / "summary.json"
    if not p.exists():
        return None
    with open(p) as f:
        s = json.load(f)
    keep = ("p50_median_across_reps_s", "p95_median_across_reps_s", "p50_per_rep_s", "p95_per_rep_s",
            "measured_run_wall_s_per_rep", "cache_mode", "digests_identical_across_reps",
            "peak_gpu_mem_allocated_bytes", "drain_s_per_rep")
    out = {k: s[k] for k in keep if k in s}
    if "step_median_s_per_rep" in s:
        out["step_median_s_per_rep"] = s["step_median_s_per_rep"]
    if "weights_digest_per_rep" in s:
        out["weights_digest_per_rep"] = s["weights_digest_per_rep"]
    return out


def tier_table(rows) -> str:
    lines = ["| variant | tier | logical | input | target | #diff samples (l/i/t) | max abs diff (dumped) | "
             "target mismatch voxels | deterministic |", "|---|---|---|---|---|---|---|---|---|"]
    eq = lambda b: "=" if b else "differs"      # noqa: E731
    for r in rows:
        if "chained_equal" not in r:
            lines.append(f"| {r.get('variant')} | {r.get('tier')} | - | - | - | - | - | - | - |")
            continue
        ce = r["chained_equal"]
        mx = r["max_abs_diff_input"]
        lines.append(f"| {r['variant']} | {r['tier']} | {eq(ce['logical'])} | {eq(ce['input'])} | "
                     f"{eq(ce['target'])} | {r['n_diff_logical_digests']}/{r['n_diff_input_digests']}/"
                     f"{r['n_diff_target_digests']} of {r['n_samples']} | "
                     f"{'n/a' if mx is None else format(mx, '.3g')} | {r['target_mismatch_voxels']} | "
                     f"{r['deterministic']} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, choices=["J1", "J2", "J3", "J4", "J5", "J6", "J7"])
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", default=None, help="default $LAB_OUTPUT_DIR")
    ap.add_argument("--work", default=None, help="scratch for builds, HU cache, sample dumps; default $LAB_RUN_DIR")
    ap.add_argument("--smoke", action="store_true", help="divide updates/warm-up by ~20 (min 2)")
    ap.add_argument("--budget-s", type=float, default=2400.0)
    ap.add_argument("--e2e-ref", default=None, help="J6 only: J5 outputs (unpacked tar or run dir) to compare with")
    ap.add_argument("--dry-run", action="store_true", help="print the invocations and exit")
    ap.add_argument("--only", default=None, metavar="NAMES",
                    help="comma-separated invocation names to run (job order kept), e.g. thr_b0,thr_p3")
    ap.add_argument("--e2e-updates", type=int, default=2000, metavar="N",
                    help="J5/J6 only: updates of the end-to-end run (default 2000; scaled by --smoke)")
    args = ap.parse_args(argv)

    if args.e2e_updates < 1:
        raise SystemExit(f"--e2e-updates must be >= 1, got {args.e2e_updates}")
    is_e2e = args.job in ("J5", "J6")
    if not is_e2e and args.e2e_updates != 2000:
        print("[campaign] --e2e-updates is only used by J5/J6; ignoring", file=sys.stderr)
    # same two-argument call as before unless J5/J6 asked for a non-default length
    kw = {"e2e_updates": args.e2e_updates} if is_e2e and args.e2e_updates != 2000 else {}
    invs = build_invocations(args.job, args.smoke, **kw)
    invs = select_invocations(invs, args.only, args.job)
    if args.dry_run:
        for i in invs:
            print(i["name"], " ".join(i["args"]))
        return 0

    out_s = args.out or os.environ.get("LAB_OUTPUT_DIR")
    work_s = args.work or os.environ.get("LAB_RUN_DIR")
    if not out_s:
        raise SystemExit("--out not given and $LAB_OUTPUT_DIR is not set")
    if not work_s:
        raise SystemExit("--work not given and $LAB_RUN_DIR is not set")
    out, work = Path(out_s).resolve(), Path(work_s).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    runs = out / "runs"
    runs.mkdir(exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    windows = str(args.windows)
    if args.e2e_ref and args.job != "J6":
        print("[campaign] --e2e-ref is only used by J6; ignoring", file=sys.stderr)

    t_start = time.monotonic()

    def remaining() -> float:
        return args.budget_s - (time.monotonic() - t_start)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    omp_dir = work / "omp_build"
    hu_dir = work / "hu_cache"
    dump_root = work / "dumps"
    env["EXACTLOAD_OMP_BUILD"] = str(omp_dir)

    summary = {"job": args.job, "smoke": bool(args.smoke), "started_utc": utc_now(),
               "budget_s": args.budget_s, "seed": SEED, "windows_dir": windows, "out": str(out),
               "work": str(work), "argv": sys.argv[1:],
               "only": [i["name"] for i in invs] if args.only is not None else None,
               "host": host_info(ROOT), "one_time": {},
               "invocations": [], "skipped": [], "compare": {}, "finished": False}

    def write_summary():
        with open(out / "campaign_summary.json", "w") as f:
            json.dump(summary, f, indent=1)

    if is_e2e:
        summary["e2e_updates"] = args.e2e_updates
    write_summary()
    print(f"[campaign] {args.job} smoke={args.smoke} invocations={len(invs)} out={out}", flush=True)

    # ---- one-time costs
    variants = {i["variant"] for i in invs}
    ok = True
    if variants & {"b3", "b3fma"}:
        rec = run_logged([sys.executable, str(ROOT / "scripts" / "build_omp.py"), "--out", str(omp_dir)],
                         env, ROOT, logs / "build_omp", max(60.0, remaining() - RESERVE_S))
        summary["one_time"]["omp_build"] = rec
        print(f"[campaign] omp build exit={rec['exit_code']} wall={rec['wall_s']:.1f}s", flush=True)
        if rec["exit_code"] != 0:
            ok = False
    if "b1" in variants:
        cmd = [sys.executable, "-m", "exactload.cache_build", "--windows", windows, "--out", str(hu_dir)]
        rec = run_logged(cmd, env, ROOT, logs / "cache_build", max(60.0, remaining() - RESERVE_S))
        rep = hu_dir / "cache_report.json"
        if rep.exists():
            with open(rep) as f:
                r = json.load(f)
            rec["cache_report"] = {k: r[k] for k in ("build_wall_s", "bytes", "n_files", "n_windows")}
        summary["one_time"]["hu_cache_build"] = rec
        print(f"[campaign] hu cache build exit={rec['exit_code']} wall={rec['wall_s']:.1f}s", flush=True)
        if rec["exit_code"] != 0:
            ok = False
    write_summary()

    # ---- bench invocations
    from exactload.compare import compare
    tier_rows = []
    for inv in invs:
        name = inv["name"]
        run_dir = runs / name
        rec = {"name": name, "group": inv["group"], "variant": inv["variant"], "args": inv["args"]}
        if not ok:
            rec["skipped"] = "one-time setup failed"
        elif remaining() < RESERVE_S + MIN_START_S:
            rec["skipped"] = "budget_exhausted"
        if "skipped" in rec:
            summary["skipped"].append({"name": name, "reason": rec["skipped"]})
            summary["invocations"].append(rec)
            print(f"[campaign] SKIP {name}: {rec['skipped']}", flush=True)
            write_summary()
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "exactload.bench", *inv["args"], "--windows", windows,
               "--out", str(run_dir)]
        if inv["variant"] == "b1":
            cmd += ["--hu-cache", str(hu_dir)]
        if inv["dump"]:
            cmd += ["--dump-samples", str(inv["dump"]), "--dump-dir", str(dump_root / name)]
        rec["cmd"] = cmd[1:]
        rec["gpu_before"] = gpu_snapshot()
        rec["started_utc"] = utc_now()
        print(f"[campaign] RUN  {name} (budget left {remaining():.0f}s)", flush=True)
        r = run_logged(cmd, env, ROOT, run_dir / "bench", remaining() - RESERVE_S)
        rec.update(exit_code=r["exit_code"], timed_out=r["timed_out"], wall_s=r["wall_s"])
        rec["gpu_after"] = gpu_snapshot()
        if r["exit_code"] != 0:
            rec["stderr_tail"] = tail(run_dir / "bench.err")
        res = bench_result(run_dir)
        if res is not None:
            rec["result"] = res
        summary["invocations"].append(rec)
        print(f"[campaign]      {name}: exit={r['exit_code']} timed_out={r['timed_out']} "
              f"wall={r['wall_s']:.1f}s", flush=True)

        if inv["group"] == "tier":                       # compare against its reference run, then free the dump
            ref_name = inv.get("ref", "tier_b0")          # J1 tier runs (and older invocation dicts): b0
            ref_dir = runs / ref_name
            if r["exit_code"] == 0 and (ref_dir / "rep0.json").exists():
                try:
                    c = compare(ref_dir, run_dir)
                except Exception as e:                   # noqa: BLE001
                    c = {"variant": inv["variant"], "tier": "ERROR", "tier_reason": f"{type(e).__name__}: {e}"}
                with open(run_dir / "compare.json", "w") as f:
                    json.dump(c, f, indent=1)
                tier_rows.append(c)
                print(f"[campaign]      tier {inv['variant']}: {c.get('tier')} ({c.get('tier_reason')})", flush=True)
            else:
                tier_rows.append({"variant": inv["variant"], "tier": "NOT_RUN",
                                  "tier_reason": f"exit_code={r['exit_code']}"})
            if name != ref_name:
                shutil.rmtree(dump_root / name, ignore_errors=True)
        write_summary()

    if tier_rows:
        shutil.rmtree(dump_root, ignore_errors=True)
        with open(out / "tier_table.json", "w") as f:
            json.dump(tier_rows, f, indent=1)
        (out / "tier_table.md").write_text(tier_table(tier_rows) + "\n", encoding="utf-8")
        summary["compare"]["tier_table"] = [{"variant": r.get("variant"), "tier": r.get("tier")}
                                            for r in tier_rows]
        print(tier_table(tier_rows), flush=True)

    # ---- J6: end-to-end comparison with J5
    if args.job == "J6" and args.e2e_ref:
        import e2e_compare
        try:
            res = e2e_compare.compare_e2e(args.e2e_ref, runs / "e2e_combo")
        except Exception as e:                           # noqa: BLE001
            res = {"verdict": "ERROR", "reason": f"{type(e).__name__}: {e}"}
        with open(out / "e2e_compare.json", "w") as f:
            json.dump(res, f, indent=1)
        summary["compare"]["e2e"] = {"verdict": res["verdict"], "reason": res.get("reason")}
        print("[campaign] e2e compare:", res["verdict"], flush=True)

    # ---- finish
    failed = [i["name"] for i in summary["invocations"]
              if "skipped" not in i and (i.get("exit_code") != 0 or i.get("timed_out"))]
    summary["failed"] = failed
    summary["all_ok"] = ok and not failed and not summary["skipped"]
    summary["finished"] = True
    summary["finished_utc"] = utc_now()
    summary["total_wall_s"] = time.monotonic() - t_start
    summary["gpus_at_end"] = gpu_snapshot()
    write_summary()
    tar_path = out / "campaign_outputs.tar.gz"

    def keep(ti: tarfile.TarInfo):
        parts = Path(ti.name).parts
        if "dump" in parts or tar_path.name in parts:
            return None
        return ti

    with tarfile.open(tar_path, "w:gz") as tf:
        for entry in sorted(out.iterdir()):
            if entry.name == tar_path.name:
                continue
            tf.add(str(entry), arcname=entry.name, filter=keep)
    print(f"[campaign] done: all_ok={summary['all_ok']} wall={summary['total_wall_s']:.0f}s "
          f"tar={tar_path.stat().st_size} bytes", flush=True)
    # Exit 0 whenever the artifacts were written: the runner only fetches the outputs of a succeeded
    # run, so a partly failed job must still look succeeded; read `all_ok` / `failed` / `skipped`
    # in campaign_summary.json.
    return 0


if __name__ == "__main__":
    sys.exit(main())
