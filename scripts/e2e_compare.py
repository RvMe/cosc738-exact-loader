"""End-to-end bit-for-bit comparison of two bench runs (DESIGN section 6, end-to-end check).

    python scripts/e2e_compare.py --ref <J5 dir> --cand <J6 dir> [--json out.json]

Each directory is either a bench run directory (it contains rep0.json / rep0.csv) or the unpacked
`campaign_outputs.tar.gz` of an end-to-end job (the run is found under runs/e2e_*).  Both runs must
have been made with `--weights-digest` and identical settings (seed, precision, updates, warm-up,
schedule, config).  Compared:

  * the chained logical / input / target digests, and the per-sample digests;
  * the per-update loss sequence (rep0.csv, exact string equality of the float repr);
  * the weights digest (model state_dict and optimiser state, SHA-256 over raw CPU bytes).

Verdict IDENTICAL only when all of them are equal.  Exit code 0 = identical, 1 = different,
2 = runs cannot be compared (missing files, missing weights digest, different settings).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SETTINGS_KEYS = ("seed", "precision", "updates_measured", "updates_warmup", "schedule_digest",
                 "config_hash", "n_windows", "micro_batch", "samples_per_window")


def resolve_run_dir(path) -> Path:
    """A bench run directory, or the unpacked outputs of a campaign job containing exactly one."""
    p = Path(path)
    if (p / "rep0.json").exists():
        return p
    found = sorted(q.parent for q in p.glob("**/rep0.json"))
    e2e = [q for q in found if q.name.startswith("e2e_")]
    pick = e2e or found
    if len(pick) != 1:
        raise FileNotFoundError(f"{p}: expected exactly one bench run (rep0.json), found "
                                f"{[str(q) for q in pick]}")
    return pick[0]


def _losses(run_dir: Path):
    with open(run_dir / "rep0.csv", newline="") as f:
        return [r["loss"] for r in csv.DictReader(f)]


def compare_e2e(ref, cand) -> dict:
    ref_dir, cand_dir = resolve_run_dir(ref), resolve_run_dir(cand)
    with open(ref_dir / "rep0.json") as f:
        r = json.load(f)
    with open(cand_dir / "rep0.json") as f:
        c = json.load(f)
    mr, mc = r["metadata"], c["metadata"]
    out = {"ref_dir": str(ref_dir), "cand_dir": str(cand_dir),
           "ref_variant": mr.get("variant"), "cand_variant": mc.get("variant"),
           "precision": mc.get("precision"), "updates": mc.get("updates_measured"),
           "gpu_ref": mr.get("gpu_name"), "gpu_cand": mc.get("gpu_name")}
    mismatch = {k: [mr.get(k), mc.get(k)] for k in SETTINGS_KEYS if mr.get(k) != mc.get(k)}
    out["settings_mismatch"] = mismatch
    wr, wc = mr.get("weights_digest"), mc.get("weights_digest")
    if mismatch or not wr or not wc:
        out["verdict"] = "INVALID"
        out["reason"] = ("settings differ" if mismatch else
                         "a run has no weights digest (was it made with --weights-digest?)")
        return out

    dr, dc = r["digests"], c["digests"]
    out["chained_equal"] = {k: dr[k] == dc[k] for k in ("logical", "input", "target")}
    out["n_samples"] = [dr.get("n_samples"), dc.get("n_samples")]
    sr, sc = r["sample_digests"], c["sample_digests"]
    n_diff = {k: sum(1 for a, b in zip(sr, sc) if a[k] != b[k]) for k in ("logical", "input", "target")}
    out["n_diff_sample_digests"] = n_diff
    out["sample_streams_same_length"] = len(sr) == len(sc)
    first = next(((a["update"], a["slot"]) for a, b in zip(sr, sc)
                  if any(a[k] != b[k] for k in ("logical", "input", "target"))), None)
    out["first_differing_sample_update_slot"] = first

    lr, lc = _losses(ref_dir), _losses(cand_dir)
    n = min(len(lr), len(lc))
    diffs = [i for i in range(n) if lr[i] != lc[i]]
    out["loss"] = {"n_updates": [len(lr), len(lc)], "n_differ": len(diffs) + abs(len(lr) - len(lc)),
                   "first_differing_update": diffs[0] if diffs else None,
                   "max_abs_diff": max((abs(float(lr[i]) - float(lc[i])) for i in diffs), default=0.0),
                   "final_loss": [lr[-1] if lr else None, lc[-1] if lc else None]}
    out["weights_equal"] = {k: wr.get(k) == wc.get(k) for k in ("model", "optimizer", "combined")}
    out["weights_digest"] = {"ref": wr, "cand": wc}

    identical = (all(out["chained_equal"].values()) and not any(n_diff.values())
                 and out["sample_streams_same_length"] and out["loss"]["n_differ"] == 0
                 and all(out["weights_equal"].values()))
    out["verdict"] = "IDENTICAL" if identical else "DIFFERENT"
    return out


def summary_line(res: dict) -> str:
    if res["verdict"] == "INVALID":
        return f"e2e {res['ref_variant']} vs {res['cand_variant']}: INVALID ({res['reason']}) {res['settings_mismatch']}"
    ce, we, ls = res["chained_equal"], res["weights_equal"], res["loss"]
    eq = lambda b: "eq" if b else "NE"          # noqa: E731
    return (f"e2e {res['ref_variant']} vs {res['cand_variant']}: {res['verdict']} "
            f"digests(l/i/t)={eq(ce['logical'])}/{eq(ce['input'])}/{eq(ce['target'])} "
            f"loss_differ={ls['n_differ']}/{ls['n_updates'][0]} "
            f"weights(model/opt)={eq(we['model'])}/{eq(we['optimizer'])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference run (J5, b0): run dir or unpacked job outputs")
    ap.add_argument("--cand", required=True, help="candidate run (J6, combo)")
    ap.add_argument("--json", default=None, help="write the result here (default: print only)")
    args = ap.parse_args(argv)
    try:
        res = compare_e2e(args.ref, args.cand)
    except (OSError, ValueError, KeyError) as e:
        print(f"e2e_compare: cannot compare: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    print(summary_line(res))
    return {"IDENTICAL": 0, "DIFFERENT": 1}.get(res["verdict"], 2)


if __name__ == "__main__":
    sys.exit(main())
