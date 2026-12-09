"""Compare two xdevice_probe.py outputs stage by stage.

    python scripts/xdevice_diff.py A.json B.json [--json out.json]

Prints, for every stage of the B0 recipe, how many of the per-sample entries differ, and which
synthetic device probes differ.  The first stage (in recipe order) with a difference is where the
two devices diverge.
"""
from __future__ import annotations

import argparse
import json

STAGES = ["roi_hu", "world64", "grid32", "valid", "hu_resampled", "lesion_w64", "hu_lesion", "noise",
          "view_hu", "input", "target"]


def as_list(v):
    return v if isinstance(v, list) else [v]


def diff(a: dict, b: dict) -> dict:
    sa = {(s["update"], s["slot"]): s for s in a["samples"]}
    sb = {(s["update"], s["slot"]): s for s in b["samples"]}
    keys = sorted(set(sa) & set(sb))
    res = {"meta_a": a["meta"], "meta_b": b["meta"], "n_samples": len(keys), "stages": {}, "synthetic": {}}
    for st in STAGES:
        n_ent = n_diff = 0
        for k in keys:
            if st not in sa[k] or st not in sb[k]:
                continue
            for x, y in zip(as_list(sa[k][st]), as_list(sb[k][st])):
                n_ent += 1
                n_diff += x != y
        res["stages"][st] = {"entries": n_ent, "differ": n_diff}
    for k in sorted(set(a["synthetic"]) | set(b["synthetic"])):
        res["synthetic"][k] = a["synthetic"].get(k) == b["synthetic"].get(k)
    first = next((st for st in STAGES if res["stages"][st]["differ"]), None)
    res["first_divergent_stage"] = first
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    with open(args.a) as f:
        a = json.load(f)
    with open(args.b) as f:
        b = json.load(f)
    r = diff(a, b)
    ma, mb = r["meta_a"], r["meta_b"]
    print(f"A: {ma['gpu']} (sm {ma['sm_count']}, numpy {ma['numpy']})   B: {mb['gpu']} (sm {mb['sm_count']}, "
          f"numpy {mb['numpy']})   samples: {r['n_samples']}")
    for st, v in r["stages"].items():
        print(f"  {st:14s} {v['differ']:4d} / {v['entries']:4d} differ")
    for k, same in r["synthetic"].items():
        print(f"  synthetic {k:34s} {'same' if same else 'DIFFERS'}")
    print("first divergent stage:", r["first_divergent_stage"])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
