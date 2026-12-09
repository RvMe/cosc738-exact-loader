"""Exactness-tier tool (DESIGN section 6).

    python -m exactload.compare --ref <B0 run dir> --cand <candidate run dir> \
        [--cand-rep2 <dir or rep json>] [--json out.json] [--cross-host]

Both run dirs come from `exactload.bench` with the same settings (seed, updates, warmup,
precision) and `--dump-samples K`.  Repetition 0 of the reference is compared with repetition 0
of the candidate.  The candidate's determinism is judged from its second repetition: the
`--cand-rep2` argument (a run dir, read as its rep0, or a rep json), else `rep1.json` of the
candidate dir if it exists, else "unknown".

Tiers (DESIGN section 6, vs B0 at the same config and seed):
  T1  logical, input and target chained digests all identical.
  T2  logical and target digests identical; inputs differ, per-sample max |delta| of the windowed
      input <= 1e-6, and the candidate's repeated runs give identical digests.
  T3  anything else, including a candidate whose repeated runs differ.
Max |delta| and target mismatches are measured on the dumped samples only (the first K samples);
digest comparison covers every sample of the run.

--cross-host compares runs made on two machines (e.g. the same variant on two GPU models): the
windows directory path may then differ (the window set may not: n_windows and the schedule digest
are still checked), and sample dumps that are not on this machine are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

T2_BOUND = 1e-6


def _load(path, rep=0):
    p = Path(path)
    if p.is_dir():
        p = p / f"rep{rep}.json"
    with open(p) as f:
        return json.load(f), p


def _dump_dir(run_json, run_dir):
    d = run_json["metadata"].get("dump", {}).get("dir")
    if d and Path(d).is_dir():
        return Path(d), int(run_json["metadata"]["dump"]["n_samples"])
    d = Path(run_dir) / "dump"
    return (d, len(list(d.glob("sample_*_input.npy")))) if d.is_dir() else (None, 0)


def compare(ref_dir, cand_dir, cand_rep2=None, cross_host=False) -> dict:
    ref, ref_p = _load(ref_dir, 0)
    cand, cand_p = _load(cand_dir, 0)
    rep2 = None
    if cand_rep2:
        rep2, _ = _load(cand_rep2, 0)
    elif (Path(cand_dir) / "rep1.json").exists():
        rep2, _ = _load(cand_dir, 1)

    mr, mc = ref["metadata"], cand["metadata"]
    keys = ("seed", "precision", "updates_measured", "updates_warmup", "schedule_digest", "config_hash",
            "n_windows", "windows_dir", "samples_per_window", "noise_chunk")
    if cross_host:
        keys = tuple(k for k in keys if k != "windows_dir")
    defaults = {"noise_chunk": 0}           # runs recorded before the option existed used the B0 noise
    get = lambda m, k: m.get(k, defaults.get(k))      # noqa: E731
    mismatch = {k: [get(mr, k), get(mc, k)] for k in keys if get(mr, k) != get(mc, k)}
    out = {"ref": str(ref_dir), "cand": str(cand_dir), "ref_variant": mr["variant"],
           "variant": mc["variant"], "precision": mc["precision"], "settings_mismatch": mismatch,
           "gpu_ref": mr.get("gpu_name"), "gpu_cand": mc.get("gpu_name"), "cross_host": bool(cross_host)}
    if mismatch:
        out.update(tier="INVALID", tier_reason="reference and candidate runs used different settings")
        return out

    dr, dc = ref["digests"], cand["digests"]
    out["chained_equal"] = {k: dr[k] == dc[k] for k in ("logical", "input", "target")}
    sr, sc = ref["sample_digests"], cand["sample_digests"]
    out["n_samples"] = len(sr)
    if len(sr) != len(sc) or any((a["update"], a["slot"]) != (b["update"], b["slot"]) for a, b in zip(sr, sc)):
        out.update(tier="INVALID", tier_reason="sample streams differ in length or order")
        return out
    for k in ("logical", "input", "target"):
        out[f"n_diff_{k}_digests"] = sum(1 for a, b in zip(sr, sc) if a[k] != b[k])

    # dumped samples
    rd, rn = _dump_dir(ref, ref_dir)
    cd, cn = _dump_dir(cand, cand_dir)
    k = min(rn, cn)
    max_abs, n_in_diff, tgt_mis, n_tg_diff = 0.0, 0, 0, 0
    if k > 0:
        for i in range(k):
            a = np.load(rd / f"sample_{i:04d}_input.npy")
            b = np.load(cd / f"sample_{i:04d}_input.npy")
            d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            max_abs = max(max_abs, d)
            n_in_diff += int(d > 0.0)
            ta = np.load(rd / f"sample_{i:04d}_target.npy")
            tb = np.load(cd / f"sample_{i:04d}_target.npy")
            m = int((ta != tb).sum())
            tgt_mis += m
            n_tg_diff += int(m > 0)
    out["dumped_samples"] = k
    out["max_abs_diff_input"] = max_abs if k else None
    out["n_dumped_inputs_differ"] = n_in_diff if k else None
    out["target_mismatch_voxels"] = tgt_mis if k else None
    out["n_dumped_targets_differ"] = n_tg_diff if k else None

    # determinism of the candidate across two repetitions
    if rep2 is None:
        out["deterministic"] = None
        out["deterministic_note"] = "only one candidate repetition available"
    else:
        same_chain = rep2["digests"] == cand["digests"]
        same_samples = rep2["sample_digests"] == cand["sample_digests"]
        out["deterministic"] = bool(same_chain and same_samples)

    ce = out["chained_equal"]
    logical_ok, input_ok, target_ok = ce["logical"], ce["input"], ce["target"]
    det = out["deterministic"]
    if det is False:
        tier, why = "T3", "candidate's repeated runs differ"
    elif logical_ok and input_ok and target_ok:
        tier, why = "T1", "all chained digests identical" + ("" if det else " (determinism not checked)")
    elif logical_ok and target_ok:
        if k == 0:
            tier, why = "T3", "input digests differ and no dumped samples to verify the T2 bound"
        elif max_abs <= T2_BOUND and det:
            tier, why = "T2", f"inputs differ, max |d| = {max_abs:.3g} <= 1e-6 on {k} dumped samples"
        elif max_abs <= T2_BOUND and det is None:
            tier, why = "T3", "T2 needs two candidate repetitions to show determinism"
        else:
            tier, why = "T3", f"input max |d| = {max_abs:.3g} > 1e-6 on {k} dumped samples"
    else:
        tier = "T3"
        why = "logical digests differ" if not logical_ok else "target digests differ"
    out["tier"], out["tier_reason"] = tier, why
    return out


def summary_line(r: dict) -> str:
    if r["tier"] == "INVALID":
        return f"{r['variant']}: INVALID ({r['tier_reason']}) {r['settings_mismatch']}"
    ce = r["chained_equal"]
    eq = lambda b: "eq" if b else "NE"          # noqa: E731
    mx = r.get("max_abs_diff_input")
    return (f"{r['variant']} vs {r['ref_variant']}: tier={r['tier']} logical={eq(ce['logical'])} "
            f"input={eq(ce['input'])} target={eq(ce['target'])} "
            f"diff_samples(l/i/t)={r['n_diff_logical_digests']}/{r['n_diff_input_digests']}/"
            f"{r['n_diff_target_digests']} of {r['n_samples']} "
            f"max|d|={'n/a' if mx is None else format(mx, '.3g')} "
            f"tgt_mismatch_vox={r.get('target_mismatch_voxels')} deterministic={r['deterministic']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--cand-rep2", default=None)
    ap.add_argument("--json", default=None, help="output JSON (default <cand>/compare.json)")
    ap.add_argument("--cross-host", action="store_true",
                    help="runs from two machines: ignore the windows directory path")
    args = ap.parse_args(argv)
    r = compare(args.ref, args.cand, args.cand_rep2, args.cross_host)
    outp = Path(args.json) if args.json else Path(args.cand) / "compare.json"
    with open(outp, "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))
    print(summary_line(r))
    return 0 if r["tier"] != "INVALID" else 2


if __name__ == "__main__":
    sys.exit(main())
