"""Turn the committed raw results (`results/raw/`) into tidy CSV tables (`results/tables/`).

    python scripts/build_tables.py [--raw-dir results/raw] [--out-dir results/tables]

Reads only --raw-dir (the campaign tarballs and the Madar H200 tarballs are read member by member with `tarfile`,
nothing is extracted into the repo) and writes:

    throughput_reps.csv      one row per (job, invocation, rep): every throughput-mode invocation of J2, J3, J4, J7
                             and the J1 / J7 attribution runs (mode=attribution); tier runs are not included.
                             The H200 job M2 (raw/h200/M2, attribution and throughput runs, gpu_name NVIDIA H200)
                             follows the J7 rows, its invocations in execution order
    throughput_summary.csv   one row per invocation: median across reps of p50/p95/mean, rep spread of p50,
                             speedup_vs_b0 for the J2/J3 thr_* rows (empty for J7), and for the M2 thr_* rows
                             (against M2 thr_b0); rows in the same order as throughput_reps.csv
    per_update.csv[.gz]      every per-update row of those invocations (.gz when larger than 20 MB)
    attribution_steps.csv    J1 attribution runs: median ms per update of every step, and their sum
    attribution_steps_h200.csv  same columns for the H200 attribution runs of M2 (attr_b0, attr_p1)
    tiers.csv                J1 exactness-tier table
    tiers_portable.csv       J7 exactness-tier table (portable-noise recipe, --noise-chunk 8192; same columns)
    portable_cost.csv        J7: p50 per update of b0 / combo with the B0 noise vs the portable noise
    attribution_portable.csv J7: per-step median ms per update, B0 noise vs portable noise (b0)
    e2e.csv                  J5 (b0) vs J6 (combo) end-to-end comparison (scripts/e2e_compare.py)
    xdevice_stages.csv       RTX 3060 vs RTX 4090, per recipe stage (scripts/xdevice_diff.py)
    xdevice_synthetic.csv    same, per synthetic probe
    xdevice_portable_stages.csv  same stage table for the portable-noise probe (X4 vs the laptop's port_rtx3060.json)
    xdevice_pairs.csv        long format, recipe (b0 = B0-noise probes rtx4090.json / rtx3060.json / h200.json,
                             portable = port_*.json) x GPU pair (rtx4090-rtx3060, h200-rtx4090, h200-rtx3060) x
                             recipe stage: entries, differ (the synthetic probes stay in xdevice_synthetic.csv)
    xgpu_tiers.csv           bench tier runs (b0 recipe and portable recipe) of two GPUs, exactload.compare with
                             cross_host=True; the runs are extracted from the raw tarballs to a temporary directory.
                             Rows in this order: (4090 ref, 3060 cand) b0, portable; (4090, H200) b0, portable;
                             (H200, 3060) b0, portable
    rng_sweep.csv            RNG probe: equal across the RTX 3060 and RTX 4090, per source/seed/element count
    rng_devices.csv          SM count and max threads per SM of the machines (rtx3060, rtx4090, h200)
    rng_edges.csv            same comparison (3060 vs 4090) at the element counts around each GPU's RNG grid cap (X3)
    trace_streams.csv        profiler traces of 3 measured updates of b0 and combo (RTX 3060 Laptop, raw/rtx3060/traces):
                             per variant and CUDA stream the kernel count and kernel busy time per traced update (ms),
                             and the same for memory copies (the deferred-hash copy stream runs copies only);
                             the variant-level columns repeat on every row of the variant: summed per-stream busy
                             time, union of the busy time across streams, overlap (sum minus union) and the mean
                             traced update wall time (from the `update:<u>` ranges)
    rng_pairs.csv            the default sweep and the edge sweep for all three pairs (rtx4090-rtx3060, h200-rtx4090,
                             h200-rtx3060): pair, source, seed, n, equal, sweep (default | edges)

Definitions: p50_s / p95_s are the repetition's percentiles of the measured per-update wall times (as
stored by exactload.bench); mean_s = measured_run_wall_s / n_measured_updates (DESIGN section 7, includes
the hash drain); the summary columns are medians across repetitions.  rep spread = (max - min) / median of
the per-rep p50 (empty with a single repetition).  speedup_vs_b0 = p50 of J2 thr_b0 / p50 of the row (M2: p50 of M2 thr_b0 / p50 of the row).
Floats are written with repr() (no rounding); rows are in job, invocation (campaign order), rep order.
threads / depth are the effective values recorded by the loader (`loader_stats.options`) where they apply
(threads: thread-pool prefetch, B2; depth: any prefetching variant), empty otherwise.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import statistics
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

sys.path.insert(0, str(ROOT / "src"))

import e2e_compare      # noqa: E402
import xdevice_diff     # noqa: E402
from exactload.compare import compare as tier_compare      # noqa: E402

GZ_THRESHOLD_BYTES = 20 * 1000 * 1000
THROUGHPUT_JOBS = ("J2", "J3", "J4", "J7")
MADAR_THROUGHPUT_JOBS = ("M2",)
# job of the b0 row a throughput row's speedup_vs_b0 is relative to (J2 / J3 thr_* rows, M2 thr_* rows)
SPEEDUP_BASE_JOB = {"J2": "J2", "J3": "J2", "M2": "M2"}
GROUP_PREFIX = {"attr_": "attribution", "thr_": "throughput", "tier_": "tier"}
STEPS = ("file_read", "grid", "h2d", "grid_sample", "lesion", "augment", "window", "hash", "fwd_bwd", "optim")

REPS_COLS = ["job", "invocation", "group", "variant", "mode", "cache_mode", "precision", "sync", "micro_batch",
             "samples_per_window", "threads", "depth", "rep", "n_measured_updates", "p50_s", "p95_s", "mean_s",
             "measured_run_wall_s", "drain_s", "loadavg_1m_start", "loadavg_1m_end", "cpu_percent_mean",
             "gpu_name"]
SUMMARY_COLS = ["job", "invocation", "group", "variant", "mode", "cache_mode", "precision", "sync", "micro_batch",
                "samples_per_window", "threads", "depth", "n_reps", "n_measured_updates", "p50_s", "p95_s",
                "mean_s", "p50_rep_spread", "speedup_vs_b0", "gpu_name"]
PER_UPDATE_COLS = ["job", "invocation", "variant", "mode", "cache_mode", "rep", "update", "is_warmup", "wall_s"]
E2E_COLS = ["verdict", "reason", "ref_variant", "cand_variant", "precision", "updates", "gpu_ref", "gpu_cand",
            "chained_equal_logical", "chained_equal_input", "chained_equal_target", "chained_digests_equal",
            "n_samples_ref", "n_samples_cand", "n_diff_sample_logical", "n_diff_sample_input",
            "n_diff_sample_target", "n_loss_updates", "n_loss_updates_differ", "loss_max_abs_diff",
            "final_loss_ref", "final_loss_cand", "weights_equal_model", "weights_equal_optimizer",
            "weights_equal_combined", "ref_p50_s", "ref_mean_s", "cand_p50_s", "cand_mean_s",
            "ref_measured_run_wall_s", "cand_measured_run_wall_s"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def fmt(v) -> str:
    """CSV cell: repr-level floats, empty for None."""
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return str(v)


def write_csv(path: Path, cols: list, rows: list, gz: bool = False) -> int:
    def emit(fh):
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])
    if gz:
        with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as g, \
                io.TextIOWrapper(g, encoding="utf-8", newline="") as fh:
            emit(fh)
    else:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            emit(fh)
    return len(rows)


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_tar(path: Path, want) -> dict:
    """{member name: bytes} of the regular files for which want(name) is true, in one sequential pass."""
    out = {}
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            if m.isfile() and want(m.name):
                out[m.name] = tf.extractfile(m).read()
    return out


def wanted(name: str) -> bool:
    if name == "tier_table.json":
        return True
    parts = name.split("/")
    return (len(parts) == 3 and parts[0] == "runs"
            and (parts[2] == "summary.json" or (parts[2].startswith("rep") and parts[2] != "updates.csv")))


def job_dir(raw: Path, job: str) -> Path:
    return raw / "rtx4090" / f"c1-{job}"


def load_job(raw: Path, job: str):
    """(campaign summary, {member: bytes}) of one job; refuses a job that did not finish cleanly."""
    d = job_dir(raw, job)
    summary = read_json(d / "campaign_summary.json")
    if summary.get("job") != job or not summary.get("all_ok"):
        raise SystemExit(f"build_tables: {job} campaign summary is not a clean {job} run "
                         f"(job={summary.get('job')}, all_ok={summary.get('all_ok')}, failed={summary.get('failed')}, "
                         f"skipped={summary.get('skipped')})")
    return summary, read_tar(d / "campaign_outputs.tar.gz", wanted)


def load_madar_job(raw: Path, job: str):
    """(invocations, members) of one Madar H200 Slurm job ("M1" or "M2") stored under `raw/h200/<job>/`.

    members maps the tar member names of `output.tar.gz` with the leading "output/" removed to their bytes
    (every regular file, read in one sequential pass): the M2 bench runs are `runs/<name>/rep0.json`, `rep0.csv`,
    `summary.json`, `updates.csv`, `runs/<name>.log` (the layout of the campaign tarballs of J1..J7), the M1 files
    `h200.json`, `port_h200.json`, `rng_h200.json`, `rng_edges_h200.json` and the tier runs `tier_b0/rep0.json` ...

    invocations lists one dict per bench run folder (a folder with a summary.json), in execution order (the
    `utc_time` of its rep0), with the keys of a campaign summary's invocations that can be derived from the run:
      name     folder name, e.g. "thr_b0"
      group    "attribution" (attr_*), "throughput" (thr_*) or "tier" (tier_*)
      variant  loader variant
      args     bench argument list as in a campaign summary ("--variant", v, "--mode", m, "--cache", c,
               "--precision", p, "--updates", n, "--warmup", w, "--reps", r, "--seed", s, plus
               "--micro-batch", "--samples-per-window", "--noise-chunk" when not at their defaults), so that
               arg_value(args, "--reps") works as for the campaign jobs
      dir      member folder of the run ("runs/thr_b0", "tier_b0")
      n_reps   number of repetitions (summary.json)
    Raises SystemExit when the tarball is missing, a member is outside `output/`, a run folder has an unknown
    prefix, or a repetition file is absent."""
    path = raw / "h200" / job / "output.tar.gz"
    if not path.is_file():
        raise SystemExit(f"build_tables: {path} does not exist (run scripts/collect_results.py)")
    members = {}
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            if not m.name.startswith("output/"):
                raise SystemExit(f"build_tables: {job} tar member {m.name!r} is not under output/")
            members[m.name[len("output/"):]] = tf.extractfile(m).read()
    invs = []
    for sname in sorted(n for n in members if n.endswith("/summary.json")):
        folder = sname[:-len("/summary.json")]
        name = folder.rsplit("/", 1)[-1]
        group = next((g for pre, g in GROUP_PREFIX.items() if name.startswith(pre)), None)
        if group is None:
            raise SystemExit(f"build_tables: {job} run folder {folder!r} has no attr_ / thr_ / tier_ prefix")
        summary = load_json_member(members, sname)
        n_reps = int(summary["reps"])
        for r in range(n_reps):
            for ext in ("json", "csv"):
                if f"{folder}/rep{r}.{ext}" not in members:
                    raise SystemExit(f"build_tables: {job}/{folder}: rep{r}.{ext} is missing from the tarball")
        meta = load_json_member(members, f"{folder}/rep0.json")["metadata"]
        args = ["--variant", meta["variant"], "--mode", meta["mode"], "--cache", meta["cache_requested"],
                "--precision", meta["precision"], "--updates", str(meta["updates_measured"]),
                "--warmup", str(meta["updates_warmup"]), "--reps", str(n_reps), "--seed", str(meta["seed"])]
        if meta["micro_batch"] != 2:
            args += ["--micro-batch", str(meta["micro_batch"])]
        if meta["samples_per_window"] != 64:
            args += ["--samples-per-window", str(meta["samples_per_window"])]
        if meta["noise_chunk"]:
            args += ["--noise-chunk", str(meta["noise_chunk"])]
        invs.append({"name": name, "group": group, "variant": meta["variant"], "args": args, "dir": folder,
                     "n_reps": n_reps, "_utc": meta["utc_time"]})
    invs.sort(key=lambda i: (i["_utc"], i["name"]))
    for i in invs:
        del i["_utc"]
    return invs, members


def arg_value(args: list, flag: str):
    return args[args.index(flag) + 1] if flag in args else None


def effective_threads_depth(rep: dict):
    """threads / depth as recorded by the loader, where the variant uses them (see module docstring)."""
    opts = (rep.get("loader_stats") or {}).get("options") or {}
    prefetch = opts.get("prefetch", "none")
    threads = opts.get("threads") if prefetch == "thread" else None
    depth = opts.get("depth") if prefetch in ("thread", "stream") else None
    return threads, depth


def load_json_member(members: dict, name: str):
    return json.loads(members[name].decode("utf-8"))


def csv_rows(members: dict, name: str) -> list:
    return list(csv.DictReader(io.StringIO(members[name].decode("utf-8"), newline="")))


# --------------------------------------------------------------------------
# throughput tables
# --------------------------------------------------------------------------
def throughput_tables(raw: Path):
    reps_rows, summary_rows, update_rows, attr_rows = [], [], [], []
    jobs = {}
    for job in ("J1",) + THROUGHPUT_JOBS + MADAR_THROUGHPUT_JOBS:
        if job in MADAR_THROUGHPUT_JOBS:
            invocations, members = load_madar_job(raw, job)
            summary = {"job": job, "invocations": invocations}
        else:
            summary, members = load_job(raw, job)
        jobs[job] = (summary, members)
        for inv in summary["invocations"]:
            name = inv["name"]
            if (job == "J1" and inv["group"] != "attribution") or (
                    job in ("J7",) + MADAR_THROUGHPUT_JOBS and inv["group"] == "tier"):
                continue
            args = inv["args"]
            n_reps = int(arg_value(args, "--reps"))
            run_summary = load_json_member(members, f"runs/{name}/summary.json")
            per_rep = []
            for r in range(n_reps):
                rep = load_json_member(members, f"runs/{name}/rep{r}.json")
                meta, sm = rep["metadata"], rep["summary"]
                if meta["mode"] not in ("throughput", "attribution"):
                    raise SystemExit(f"{job}/{name}: unexpected mode {meta['mode']!r}")
                if sm["wall_s_p50"] != run_summary["p50_per_rep_s"][r]:
                    raise SystemExit(f"{job}/{name} rep{r}: p50 differs between rep json and summary.json")
                hl = meta.get("host_load") or {}
                ls, le = (hl.get("start") or {}), (hl.get("end") or {})
                threads, depth = effective_threads_depth(rep)
                n = sm["n_measured"]
                row = {"job": job, "invocation": name, "group": inv["group"], "variant": meta["variant"],
                       "mode": meta["mode"], "cache_mode": meta["cache_mode"], "precision": meta["precision"],
                       "sync": meta.get("sync"), "micro_batch": meta["micro_batch"],
                       "samples_per_window": meta["samples_per_window"], "threads": threads, "depth": depth,
                       "rep": r, "n_measured_updates": n, "p50_s": sm["wall_s_p50"], "p95_s": sm["wall_s_p95"],
                       "mean_s": meta["measured_run_wall_s"] / n,
                       "measured_run_wall_s": meta["measured_run_wall_s"], "drain_s": rep["drain_s"],
                       "loadavg_1m_start": (ls.get("loadavg") or [None])[0],
                       "loadavg_1m_end": (le.get("loadavg") or [None])[0],
                       "cpu_percent_mean": le.get("cpu_percent"), "gpu_name": meta["gpu_name"]}
                reps_rows.append(row)
                per_rep.append(row)
                rows = csv_rows(members, f"runs/{name}/rep{r}.csv")
                n_meas = sum(1 for x in rows if x["is_warmup"] == "0")
                if n_meas != n:
                    raise SystemExit(f"{job}/{name} rep{r}: csv has {n_meas} measured rows, json says {n}")
                for x in rows:
                    update_rows.append({"job": job, "invocation": name, "variant": meta["variant"],
                                        "mode": meta["mode"], "cache_mode": meta["cache_mode"], "rep": r,
                                        "update": x["update"], "is_warmup": x["is_warmup"], "wall_s": x["wall_s"]})
                if meta["mode"] == "attribution":
                    attr_rows.append((job, name, meta["variant"], r, sm["step_median_s"]))
            p50s = [x["p50_s"] for x in per_rep]
            med = statistics.median(p50s)
            first = per_rep[0]
            summary_rows.append({
                **{k: first[k] for k in ("job", "invocation", "group", "variant", "mode", "cache_mode",
                                         "precision", "sync", "micro_batch", "samples_per_window", "threads",
                                         "depth", "n_measured_updates", "gpu_name")},
                "n_reps": n_reps, "p50_s": med,
                "p95_s": statistics.median(x["p95_s"] for x in per_rep),
                "mean_s": statistics.median(x["mean_s"] for x in per_rep),
                "p50_rep_spread": (max(p50s) - min(p50s)) / med if n_reps > 1 else None,
                "speedup_vs_b0": None})
    # speedup against the thr_b0 row of the same GPU: J2 for the J2 / J3 thr_* rows, M2 for the M2 thr_* rows
    base = {j: next(r["p50_s"] for r in summary_rows if r["job"] == j and r["invocation"] == "thr_b0")
            for j in set(SPEEDUP_BASE_JOB.values())}
    for r in summary_rows:
        if r["job"] in SPEEDUP_BASE_JOB and r["invocation"].startswith("thr_"):
            r["speedup_vs_b0"] = base[SPEEDUP_BASE_JOB[r["job"]]] / r["p50_s"]
    return reps_rows, summary_rows, update_rows, attr_rows, jobs


def step_ms(reps: list) -> list:
    """Median over reps of the per-rep step medians, in ms, in STEPS order."""
    return [statistics.median(r[s] for r in reps) * 1000.0 for s in STEPS]


def attribution_rows(attr_runs: list, job: str = "J1") -> list:
    """Median over reps of the per-rep step medians, in ms; plus one 'sum' row per variant (the attribution
    runs of one job only: J1 for attribution_steps.csv, M2 for attribution_steps_h200.csv)."""
    out = []
    by_run = {}
    for j, name, variant, rep, steps in attr_runs:
        if j == job:
            by_run.setdefault((job, name, variant), []).append(steps)
    for (_, name, variant), reps in by_run.items():
        ms = step_ms(reps)
        out += [{"variant": variant, "step": s, "median_ms_per_update": v} for s, v in zip(STEPS, ms)]
        out.append({"variant": variant, "step": "sum", "median_ms_per_update": sum(ms)})
    return out


PORTABLE_VARIANTS = ("b0", "combo")
PORTABLE_COST_COLS = ["variant", "p50_b0_recipe_s", "p50_portable_s", "delta_ms", "ratio_portable_over_b0"]
ATTR_PORTABLE_COLS = ["step", "b0_ms", "portable_ms", "delta_ms"]


def portable_cost_rows(summary_rows: list) -> list:
    """J7: p50 (median across reps of the per-rep p50) of thr_<v> (B0 noise) vs thr_<v>_port (portable noise)."""
    p50 = {r["invocation"]: r["p50_s"] for r in summary_rows if r["job"] == "J7"}
    out = []
    for v in PORTABLE_VARIANTS:
        a, b = p50[f"thr_{v}"], p50[f"thr_{v}_port"]
        out.append({"variant": v, "p50_b0_recipe_s": a, "p50_portable_s": b, "delta_ms": (b - a) * 1000.0,
                    "ratio_portable_over_b0": b / a})
    return out


def attribution_portable_rows(attr_runs: list) -> list:
    """J7: attr_b0 (B0 noise) vs attr_b0_port (portable noise), median ms per update of every step + their sum."""
    by_name = {}
    for job, name, variant, rep, steps in attr_runs:
        if job == "J7":
            by_name.setdefault(name, []).append(steps)
    a, b = step_ms(by_name["attr_b0"]), step_ms(by_name["attr_b0_port"])
    rows = [{"step": s, "b0_ms": x, "portable_ms": y, "delta_ms": y - x} for s, x, y in zip(STEPS, a, b)]
    rows.append({"step": "sum", "b0_ms": sum(a), "portable_ms": sum(b), "delta_ms": sum(b) - sum(a)})
    return rows


# --------------------------------------------------------------------------
# tiers, e2e
# --------------------------------------------------------------------------
def tiers_rows(j1_members: dict) -> list:
    out = []
    for t in load_json_member(j1_members, "tier_table.json"):
        ce = t.get("chained_equal") or {}
        out.append({"variant": t["variant"], "tier": t["tier"], "logical_equal": ce.get("logical"),
                    "input_equal": ce.get("input"), "target_equal": ce.get("target"),
                    "n_diff_logical": t.get("n_diff_logical_digests"), "n_diff_input": t.get("n_diff_input_digests"),
                    "n_diff_target": t.get("n_diff_target_digests"), "n_samples": t.get("n_samples"),
                    "max_abs_diff_input": t.get("max_abs_diff_input"),
                    "target_mismatch_voxels": t.get("target_mismatch_voxels"),
                    "deterministic": t.get("deterministic"), "tier_reason": t.get("tier_reason")})
    return out


TIERS_COLS = ["variant", "tier", "logical_equal", "input_equal", "target_equal", "n_diff_logical", "n_diff_input",
              "n_diff_target", "n_samples", "max_abs_diff_input", "target_mismatch_voxels", "deterministic",
              "tier_reason"]


def e2e_row(raw: Path) -> dict:
    members = {}
    for job in ("J5", "J6"):
        members[job] = read_tar(job_dir(raw, job) / "campaign_outputs.tar.gz",
                                lambda n: n.startswith("runs/e2e_") and n.endswith(("rep0.json", "rep0.csv")))
    with tempfile.TemporaryDirectory(prefix="e2e_tables_") as tmp:
        dirs = {}
        for job, mem in members.items():
            names = {n.split("/")[1] for n in mem}
            if len(names) != 1:
                raise SystemExit(f"{job}: expected exactly one e2e run in the tarball, found {sorted(names)}")
            d = Path(tmp) / job
            for n, data in mem.items():
                dest = d / Path(n).relative_to("runs")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            dirs[job] = d / names.pop()
        res = e2e_compare.compare_e2e(dirs["J5"], dirs["J6"])
        metas = {job: json.loads((dirs[job] / "rep0.json").read_text(encoding="utf-8")) for job in dirs}
    ce, ld = res.get("chained_equal") or {}, res.get("loss") or {}
    we, nd = res.get("weights_equal") or {}, res.get("n_diff_sample_digests") or {}
    ns = res.get("n_samples") or [None, None]
    fl = ld.get("final_loss") or [None, None]

    def timing(job):
        m = metas[job]
        return m["summary"]["wall_s_p50"], m["metadata"]["measured_run_wall_s"] / m["summary"]["n_measured"], \
            m["metadata"]["measured_run_wall_s"]
    (rp50, rmean, rwall), (cp50, cmean, cwall) = timing("J5"), timing("J6")
    return {"verdict": res["verdict"], "reason": res.get("reason"), "ref_variant": res.get("ref_variant"),
            "cand_variant": res.get("cand_variant"), "precision": res.get("precision"),
            "updates": res.get("updates"), "gpu_ref": res.get("gpu_ref"), "gpu_cand": res.get("gpu_cand"),
            "chained_equal_logical": ce.get("logical"), "chained_equal_input": ce.get("input"),
            "chained_equal_target": ce.get("target"),
            "chained_digests_equal": all(ce.values()) if ce else None,
            "n_samples_ref": ns[0], "n_samples_cand": ns[1], "n_diff_sample_logical": nd.get("logical"),
            "n_diff_sample_input": nd.get("input"), "n_diff_sample_target": nd.get("target"),
            "n_loss_updates": (ld.get("n_updates") or [None])[0], "n_loss_updates_differ": ld.get("n_differ"),
            "loss_max_abs_diff": ld.get("max_abs_diff"), "final_loss_ref": fl[0], "final_loss_cand": fl[1],
            "weights_equal_model": we.get("model"), "weights_equal_optimizer": we.get("optimizer"),
            "weights_equal_combined": we.get("combined"), "ref_p50_s": rp50, "ref_mean_s": rmean,
            "cand_p50_s": cp50, "cand_mean_s": cmean, "ref_measured_run_wall_s": rwall,
            "cand_measured_run_wall_s": cwall}


# --------------------------------------------------------------------------
# cross-device
# --------------------------------------------------------------------------
def xdevice_tables(raw: Path, file_3060="rtx3060.json", job="X1", file_4090="rtx4090.json"):
    """Stage and synthetic-probe tables of one xdevice probe (default: the B0-noise probe, X1)."""
    a = read_json(raw / "rtx3060" / "xdevice" / file_3060)
    b = read_json(job_dir(raw, job) / file_4090)
    d = xdevice_diff.diff(a, b)
    stages = [{"stage": st, "entries": v["entries"], "differ": v["differ"]} for st, v in d["stages"].items()]
    synth = [{"probe": k, "same": same} for k, same in sorted(d["synthetic"].items())]
    return stages, synth


XDEVICE_PAIRS_COLS = ["recipe", "gpu_a", "gpu_b", "stage", "entries", "differ"]
DEVICE_PAIRS = (("rtx4090", "rtx3060"), ("h200", "rtx4090"), ("h200", "rtx3060"))


def xdevice_pair_rows(raw: Path, m1_members: dict) -> list:
    """Stage table (xdevice_diff.diff) of every GPU pair in DEVICE_PAIRS, for the B0-noise probes (rtx4090.json of
    X1, rtx3060.json, h200.json of M1) and the portable-noise probes (port_*.json, X4), as long-format rows
    recipe, gpu_a, gpu_b, stage, entries, differ.  The synthetic probes are not part of this table."""
    probes = {
        "b0": {"rtx4090": read_json(job_dir(raw, "X1") / "rtx4090.json"),
               "rtx3060": read_json(raw / "rtx3060" / "xdevice" / "rtx3060.json"),
               "h200": load_json_member(m1_members, "h200.json")},
        "portable": {"rtx4090": read_json(job_dir(raw, "X4") / "port_rtx4090.json"),
                     "rtx3060": read_json(raw / "rtx3060" / "xdevice" / "port_rtx3060.json"),
                     "h200": load_json_member(m1_members, "port_h200.json")}}
    out = []
    for recipe, by_gpu in probes.items():
        for a, b in DEVICE_PAIRS:
            d = xdevice_diff.diff(by_gpu[a], by_gpu[b])
            out += [{"recipe": recipe, "gpu_a": a, "gpu_b": b, "stage": st, "entries": v["entries"],
                     "differ": v["differ"]} for st, v in d["stages"].items()]
    return out


XGPU_COLS = ["recipe", "ref_gpu", "cand_gpu", "tier", "logical_equal", "input_equal", "target_equal",
             "n_diff_logical", "n_diff_input", "n_diff_target", "n_samples", "cand_deterministic"]
XGPU_RECIPES = (("b0", "J1", "tier_b0"), ("portable", "J7", "tier_b0_port"))


def _stage_tier_run(tmp: Path, label: str, members: dict, folder: str) -> Path:
    """Write rep0.json / rep1.json of a tier run held in tar members (`<folder>/rep*.json`) to a temp dir."""
    d = tmp / label / folder.rsplit("/", 1)[-1]
    d.mkdir(parents=True)
    for n in ("rep0.json", "rep1.json"):
        (d / n).write_bytes(members[f"{folder}/{n}"])
    return d


def xgpu_tier_rows(raw: Path, jobs: dict) -> list:
    """Cross-GPU tier rows, exactload.compare with cross_host=True.  Neither side has dumped samples in the raw
    tree, so an input difference cannot be bounded (T2) and is reported as T3.  Rows, in this order:
      RTX 4090 reference (J1 / J7 tarballs) vs RTX 3060 candidate (raw/rtx3060/xgpu): b0, portable;
      and, when jobs holds "M1" (a load_madar_job result), the H200 runs of the M1 tarball:
      RTX 4090 reference vs H200 candidate: b0, portable;  H200 reference vs RTX 3060 candidate: b0, portable."""
    out = []

    def add(recipe, ref, cand):
        res = tier_compare(ref, cand, cross_host=True)
        if res["tier"] == "INVALID":
            raise SystemExit(f"xgpu_tiers {recipe}: {res['tier_reason']} {res['settings_mismatch']}")
        ce = res["chained_equal"]
        out.append({"recipe": recipe, "ref_gpu": res["gpu_ref"], "cand_gpu": res["gpu_cand"],
                    "tier": res["tier"], "logical_equal": ce["logical"], "input_equal": ce["input"],
                    "target_equal": ce["target"], "n_diff_logical": res["n_diff_logical_digests"],
                    "n_diff_input": res["n_diff_input_digests"], "n_diff_target": res["n_diff_target_digests"],
                    "n_samples": res["n_samples"], "cand_deterministic": res["deterministic"]})
    with tempfile.TemporaryDirectory(prefix="xgpu_tiers_") as tmp:
        tmp = Path(tmp)
        for recipe, job, run in XGPU_RECIPES:
            add(recipe, _stage_tier_run(tmp, f"{job}-4090", jobs[job][1], f"runs/{run}"),
                raw / "rtx3060" / "xgpu" / run)
        if "M1" in jobs:
            m1 = jobs["M1"][1]
            for recipe, job, run in XGPU_RECIPES:
                add(recipe, _stage_tier_run(tmp, f"{job}-4090-ref", jobs[job][1], f"runs/{run}"),
                    _stage_tier_run(tmp, f"{job}-h200-cand", m1, run))
            for recipe, job, run in XGPU_RECIPES:
                add(recipe, _stage_tier_run(tmp, f"{job}-h200-ref", m1, run), raw / "rtx3060" / "xgpu" / run)
    return out


RNG_SOURCES = ("gpu_randn", "cpu_randn", "np_normal")


def _rng_compare(a: dict, b: dict) -> list:
    rows = []
    for src in RNG_SOURCES:
        if set(a[src]) != set(b[src]):
            raise SystemExit(f"rng probe: {src} has different seed/size keys on the two machines")

        def key(k):
            s, n = k.split("_")
            return int(s[1:]), int(n[1:])
        for k in sorted(a[src], key=key):
            seed, n = key(k)
            rows.append({"source": src, "seed": seed, "n": n, "equal": a[src][k] == b[src][k]})
    return rows


def rng_tables(raw: Path, m1_members: dict = None):
    """RTX 3060 vs RTX 4090 default sweep rows and the device table (rtx3060, rtx4090 and, when the M1 members are
    given, h200)."""
    a = read_json(raw / "rtx3060" / "xdevice" / "rng_rtx3060.json")
    b = read_json(job_dir(raw, "X2") / "rng_rtx4090.json")
    sweep = _rng_compare(a, b)
    metas = [("rtx3060", a["meta"]), ("rtx4090", b["meta"])]
    if m1_members is not None:
        metas.append(("h200", load_json_member(m1_members, "rng_h200.json")["meta"]))
    devices = [{"device": label, "gpu": m["gpu"], "cc": m.get("cc"), "sm_count": m["sm_count"],
                "max_threads_per_sm": m.get("max_threads_per_sm")} for label, m in metas]
    return sweep, devices


RNG_PAIRS_COLS = ["pair", "source", "seed", "n", "equal", "sweep"]


def rng_pair_rows(raw: Path, m1_members: dict) -> list:
    """Default sweep and edge sweep (element counts around the RNG grid caps) for every pair in DEVICE_PAIRS:
    rows pair ("rtx4090-rtx3060" ...), source, seed, n, equal, sweep ("default" | "edges")."""
    probes = {"default": {"rtx3060": read_json(raw / "rtx3060" / "xdevice" / "rng_rtx3060.json"),
                          "rtx4090": read_json(job_dir(raw, "X2") / "rng_rtx4090.json"),
                          "h200": load_json_member(m1_members, "rng_h200.json")},
              "edges": {"rtx3060": read_json(raw / "rtx3060" / "xdevice" / "rng_edges_rtx3060.json"),
                        "rtx4090": read_json(job_dir(raw, "X3") / "rng_edges_rtx4090.json"),
                        "h200": load_json_member(m1_members, "rng_edges_h200.json")}}
    out = []
    for a, b in DEVICE_PAIRS:
        for sweep, by_gpu in probes.items():
            out += [{"pair": f"{a}-{b}", **r, "sweep": sweep} for r in _rng_compare(by_gpu[a], by_gpu[b])]
    return out


def rng_edge_rows(raw: Path) -> list:
    """X3: element counts on both sides of each GPU's SMs x max-threads-per-SM (3060: 46,080;
    4090: 196,608), where PyTorch caps the grid of its random-number kernels."""
    a = read_json(raw / "rtx3060" / "xdevice" / "rng_edges_rtx3060.json")
    b = read_json(job_dir(raw, "X3") / "rng_edges_rtx4090.json")
    return _rng_compare(a, b)


# --------------------------------------------------------------------------
# profiler traces
# --------------------------------------------------------------------------
TRACE_VARIANTS = ("b0", "combo")
TRACE_STREAMS_COLS = ["variant", "stream", "n_updates", "kernels_per_update", "kernel_busy_ms_per_update",
                      "memcpys_per_update", "memcpy_busy_ms_per_update",
                      "variant_sum_busy_ms_per_update", "variant_union_busy_ms_per_update",
                      "variant_overlap_ms_per_update", "variant_update_wall_ms"]
_UPDATE_RANGE = re.compile(r"update:(\d+)")


def _union_us(intervals) -> float:
    """Total length of the union of (start, end) intervals."""
    total, cur_end = 0.0, None
    for a, b in sorted(intervals):
        if cur_end is None or a > cur_end:
            total += b - a
            cur_end = b
        elif b > cur_end:
            total += b - cur_end
            cur_end = b
    return total


def trace_stream_stats(trace: dict) -> dict:
    """Per-stream kernel statistics of one Chrome trace (torch.profiler export), over the traced updates.

    The traced updates are the `update:<u>` ranges (category user_annotation); the window is from the start of
    the first to the end of the last one, and a kernel (category kernel, stream in args.stream) or memory copy
    (category gpu_memcpy) belongs to it when it starts inside the window.  Returns
        {"updates": {u: wall_us},
         "streams": {stream: {"kernels": n, "busy_us": union of its kernel intervals,
                              "memcpys": n, "memcpy_busy_us": union of its copy intervals}},
         "sum_busy_us": sum of the per-stream kernel busy times, "union_busy_us": union of the kernel intervals
         of all streams, "overlap_us": sum - union}
    (times in microseconds, totals over all traced updates)."""
    updates, kernels, copies = {}, [], []
    for e in trace["traceEvents"]:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if cat == "user_annotation":
            m = _UPDATE_RANGE.fullmatch(e.get("name", ""))
            if m:
                updates[int(m.group(1))] = (float(e["ts"]), float(e["dur"]))
        elif cat == "kernel":
            kernels.append((int(e["args"]["stream"]), float(e["ts"]), float(e["ts"]) + float(e["dur"])))
        elif cat == "gpu_memcpy":
            copies.append((int(e["args"]["stream"]), float(e["ts"]), float(e["ts"]) + float(e["dur"])))
    if not updates:
        raise ValueError("trace has no update:<u> ranges")
    w0 = min(ts for ts, _ in updates.values())
    w1 = max(ts + dur for ts, dur in updates.values())
    by_stream, copy_by_stream = {}, {}
    for events, dest in ((kernels, by_stream), (copies, copy_by_stream)):
        for stream, a, b in events:
            if w0 <= a < w1:
                dest.setdefault(stream, []).append((a, b))
    streams = {st: {"kernels": len(by_stream.get(st, ())), "busy_us": _union_us(by_stream.get(st, ())),
                    "memcpys": len(copy_by_stream.get(st, ())), "memcpy_busy_us": _union_us(copy_by_stream.get(st, ()))}
               for st in sorted(set(by_stream) | set(copy_by_stream))}
    total_sum = sum(v["busy_us"] for v in streams.values())
    total_union = _union_us([x for iv in by_stream.values() for x in iv])
    return {"updates": {u: dur for u, (_, dur) in sorted(updates.items())}, "streams": streams,
            "sum_busy_us": total_sum, "union_busy_us": total_union, "overlap_us": total_sum - total_union}


def trace_stream_rows(raw: Path) -> list:
    """Rows of trace_streams.csv from raw/rtx3060/traces/<variant>/rep0_trace.json.gz."""
    rows = []
    for v in TRACE_VARIANTS:
        with gzip.open(raw / "rtx3060" / "traces" / v / "rep0_trace.json.gz", "rt", encoding="utf-8") as f:
            st = trace_stream_stats(json.load(f))
        n = len(st["updates"])
        common = {"variant": v, "n_updates": n,
                  "variant_sum_busy_ms_per_update": st["sum_busy_us"] / 1000.0 / n,
                  "variant_union_busy_ms_per_update": st["union_busy_us"] / 1000.0 / n,
                  "variant_overlap_ms_per_update": st["overlap_us"] / 1000.0 / n,
                  "variant_update_wall_ms": sum(st["updates"].values()) / 1000.0 / n}
        for stream, d in st["streams"].items():
            rows.append({**common, "stream": stream, "kernels_per_update": d["kernels"] / n,
                         "kernel_busy_ms_per_update": d["busy_us"] / 1000.0 / n,
                         "memcpys_per_update": d["memcpys"] / n,
                         "memcpy_busy_ms_per_update": d["memcpy_busy_us"] / 1000.0 / n})
    return rows


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def build(raw: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    reps, summ, upd, attr_runs, jobs = throughput_tables(raw)
    counts["throughput_reps.csv"] = write_csv(out / "throughput_reps.csv", REPS_COLS, reps)
    counts["throughput_summary.csv"] = write_csv(out / "throughput_summary.csv", SUMMARY_COLS, summ)

    # per_update: plain CSV unless it would exceed the size limit
    plain, gz = out / "per_update.csv", out / "per_update.csv.gz"
    n = write_csv(plain, PER_UPDATE_COLS, upd)
    name = "per_update.csv"
    if plain.stat().st_size > GZ_THRESHOLD_BYTES:
        write_csv(gz, PER_UPDATE_COLS, upd, gz=True)
        plain.unlink()
        name = "per_update.csv.gz"
    else:
        gz.unlink(missing_ok=True)
    counts[name] = n

    counts["attribution_steps.csv"] = write_csv(out / "attribution_steps.csv",
                                                ["variant", "step", "median_ms_per_update"],
                                                attribution_rows(attr_runs))
    counts["attribution_steps_h200.csv"] = write_csv(out / "attribution_steps_h200.csv",
                                                     ["variant", "step", "median_ms_per_update"],
                                                     attribution_rows(attr_runs, "M2"))
    counts["tiers.csv"] = write_csv(out / "tiers.csv", TIERS_COLS, tiers_rows(jobs["J1"][1]))
    counts["tiers_portable.csv"] = write_csv(out / "tiers_portable.csv", TIERS_COLS, tiers_rows(jobs["J7"][1]))
    counts["portable_cost.csv"] = write_csv(out / "portable_cost.csv", PORTABLE_COST_COLS, portable_cost_rows(summ))
    counts["attribution_portable.csv"] = write_csv(out / "attribution_portable.csv", ATTR_PORTABLE_COLS,
                                                   attribution_portable_rows(attr_runs))
    counts["e2e.csv"] = write_csv(out / "e2e.csv", E2E_COLS, [e2e_row(raw)])
    stages, synth = xdevice_tables(raw)
    counts["xdevice_stages.csv"] = write_csv(out / "xdevice_stages.csv", ["stage", "entries", "differ"], stages)
    counts["xdevice_synthetic.csv"] = write_csv(out / "xdevice_synthetic.csv", ["probe", "same"], synth)
    pstages, _ = xdevice_tables(raw, "port_rtx3060.json", "X4", "port_rtx4090.json")
    counts["xdevice_portable_stages.csv"] = write_csv(out / "xdevice_portable_stages.csv",
                                                      ["stage", "entries", "differ"], pstages)
    m1_invs, m1_members = load_madar_job(raw, "M1")
    jobs["M1"] = ({"job": "M1", "invocations": m1_invs}, m1_members)
    counts["xdevice_pairs.csv"] = write_csv(out / "xdevice_pairs.csv", XDEVICE_PAIRS_COLS,
                                            xdevice_pair_rows(raw, m1_members))
    counts["xgpu_tiers.csv"] = write_csv(out / "xgpu_tiers.csv", XGPU_COLS, xgpu_tier_rows(raw, jobs))
    sweep, devices = rng_tables(raw, m1_members)
    counts["rng_sweep.csv"] = write_csv(out / "rng_sweep.csv", ["source", "seed", "n", "equal"], sweep)
    counts["rng_devices.csv"] = write_csv(out / "rng_devices.csv",
                                          ["device", "gpu", "cc", "sm_count", "max_threads_per_sm"], devices)
    counts["rng_edges.csv"] = write_csv(out / "rng_edges.csv", ["source", "seed", "n", "equal"],
                                        rng_edge_rows(raw))
    counts["rng_pairs.csv"] = write_csv(out / "rng_pairs.csv", RNG_PAIRS_COLS, rng_pair_rows(raw, m1_members))
    counts["trace_streams.csv"] = write_csv(out / "trace_streams.csv", TRACE_STREAMS_COLS, trace_stream_rows(raw))
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "tables"))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    counts = build(Path(args.raw_dir), out)
    print(f"[tables] wrote {len(counts)} tables to {out}")
    for k, v in counts.items():
        print(f"  {k:26s} {v:7d} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
