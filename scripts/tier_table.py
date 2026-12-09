"""Run bench (fp32det, dumped samples) for every preset and compare each against b0.

    python scripts/tier_table.py --windows <dir> --hu-cache <dir> --out results/dev/tier \
        [--dump-root <dir>] [--variants b0 b1 ...] [--updates 10 --warmup 2 --reps 2 --dump 16]

Writes <out>/<variant>/ (bench output + compare.json) and <out>/tier_table.{md,json}.
Sample dumps are large (K x 6.6 MB per variant), so --dump-root lets them live outside the repo tree.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from exactload.compare import compare  # noqa: E402
from exactload.loaders import PRESETS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--hu-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-root", default=None)
    ap.add_argument("--variants", nargs="*", default=list(PRESETS))
    ap.add_argument("--updates", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--dump", type=int, default=16)
    args = ap.parse_args(argv)
    out = Path(args.out)
    env = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    variants = ["b0"] + [v for v in args.variants if v != "b0"]
    for v in variants:
        cmd = [sys.executable, "-m", "exactload.bench", "--variant", v, "--mode", "throughput",
               "--windows", args.windows, "--precision", "fp32det", "--updates", str(args.updates),
               "--warmup", str(args.warmup), "--reps", str(args.reps), "--dump-samples", str(args.dump),
               "--hu-cache", args.hu_cache, "--out", str(out / v)]
        if args.dump_root:
            cmd += ["--dump-dir", str(Path(args.dump_root) / v)]
        print("[tier]", v, flush=True)
        rc = subprocess.run(cmd, env=env).returncode
        if rc != 0:
            print(f"[tier] {v} failed ({rc})", file=sys.stderr)
            return rc
    rows = []
    for v in variants:
        r = compare(out / "b0", out / v)
        with open(out / v / "compare.json", "w") as f:
            json.dump(r, f, indent=1)
        rows.append(r)
    lines = ["| variant | tier | logical | input | target | #diff samples (l/i/t) | max abs diff (dumped) | "
             "target mismatch voxels | deterministic |", "|---|---|---|---|---|---|---|---|---|"]
    eq = lambda b: "=" if b else "differs"      # noqa: E731
    for r in rows:
        ce = r["chained_equal"]
        mx = r["max_abs_diff_input"]
        lines.append(f"| {r['variant']} | {r['tier']} | {eq(ce['logical'])} | {eq(ce['input'])} | {eq(ce['target'])} | "
                     f"{r['n_diff_logical_digests']}/{r['n_diff_input_digests']}/{r['n_diff_target_digests']} "
                     f"of {r['n_samples']} | {mx:.3g} | {r['target_mismatch_voxels']} | {r['deterministic']} |")
    table = "\n".join(lines)
    (out / "tier_table.md").write_text(table + "\n", encoding="utf-8")
    with open(out / "tier_table.json", "w") as f:
        json.dump(rows, f, indent=1)
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
