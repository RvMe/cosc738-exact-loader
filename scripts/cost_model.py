"""Analytic per-update cost model, fitted and validated on the committed measurements.

    python scripts/cost_model.py [--raw-dir results/raw] [--tables-dir results/tables] [--out-dir results/tables]

Work terms (ms per update) come from an attribution run (every step synchronised) of the serial variant
that does the same work, each the median over the measured updates:

    C  fwd_bwd + optim                      training compute (GPU bound)
    P  file_read + ... + hash               the eight preparation steps
    H  hash                                 per-sample D2H copy + SHA-256 (the synchronisation term)
    U  wall - sum of all ten steps          untimed loop work (sample plans, stacking, Python)

A configuration is one main-thread item S and helper items O_1..O_n that run concurrently with it
(a producer thread on its own CUDA stream, a hash thread, prefetch workers).  Predicted update time

    T = max(S, O_1, ..., O_n) + beta * (S + O_1 + ... + O_n - max(S, O_1, ..., O_n))

beta = 0 is perfect overlap, beta = 1 no overlap.  beta is fitted on ONE configuration (J3 thr_p3) and every
other row is a prediction.  Mapping (terms of the attribution run named in brackets):

    serial b0, b1, b3, p1 (own run); b3fma (b3); p1f32 (p1)   S = C + P + U
    p4     deferred hashing   (b0)                        S = C + P - H + U    O = H
    p3     stream prefetch    (b0)                        S = C                O = P + U
    b2     k worker threads   (b0)                        S = C                O_j = (P + U) / k,  j = 1..k
    combo, combo32 (p1)                                   S = C                O = P - H + U,  H

Stated assumptions, so that every measured configuration gets a prediction:
  * cold-cache runs use the warm attribution terms (cold reads are not modelled);
  * micro-batch sweeps use C measured at micro-batch 2 (C is assumed independent of the micro-batch);
  * samples-per-window sweeps scale every term linearly with samples_per_window / 64;
  * J7 rows (another day) use the J7 attribution run for b0 terms and the J1 p1 run for combo.

Cross-GPU check (role "cross-gpu prediction"): the H200 throughput runs of Madar job M2 use the terms of the
H200 attribution runs of the same job (attr_b0, attr_p1) and the beta fitted on the RTX 4090, unchanged.

Outputs (in --out-dir):
    cost_model_terms.csv   C, P, H, U and the attribution wall per attribution run
    cost_model.csv         one row per measured throughput configuration: items, prediction, measurement, error
    cost_model_beta.csv    diagnostic: the beta each overlapped configuration would imply on its own
    cost_model.json        beta, calibration row, RTX 4090 error summary and Amdahl bound (top level), and the
                           same for the H200 cross-GPU check under "h200"
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tables as bt  # noqa: E402

STEPS = bt.STEPS
PREP_STEPS = STEPS[:8]
CALIBRATION = ("J3", "thr_p3")
GPU_4090 = "NVIDIA GeForce RTX 4090"
GPU_H200 = "NVIDIA H200"
CROSS = "cross-gpu prediction"

TERMS_COLS = ["gpu", "job", "invocation", "variant", "n_updates", "C_ms", "P_ms", "H_ms", "U_ms", "wall_ms"]
MODEL_COLS = ["gpu", "job", "invocation", "variant", "cache_mode", "micro_batch", "samples_per_window", "threads",
              "depth", "terms_from", "assumption", "role", "S_ms", "O_ms", "bottleneck", "predicted_ms",
              "measured_ms", "error_ms", "error_pct"]
BETA_COLS = ["gpu", "job", "invocation", "variant", "S_ms", "O_sum_ms", "max_ms", "rest_ms", "measured_ms",
             "implied_beta"]


# --------------------------------------------------------------------------- terms
def terms_from_rows(rows: list) -> dict:
    """C, P, H, U, wall (ms) from per-update attribution rows (dicts with the step columns and wall_s,
    measured updates only)."""
    if not rows:
        raise ValueError("no measured attribution rows")
    ms = lambda r, ks: 1000.0 * sum(float(r[k]) for k in ks)  # noqa: E731
    med = statistics.median
    return {"n_updates": len(rows),
            "C": med(ms(r, ("fwd_bwd", "optim")) for r in rows),
            "P": med(ms(r, PREP_STEPS) for r in rows),
            "H": med(ms(r, ("hash",)) for r in rows),
            "U": med(1000.0 * float(r["wall_s"]) - ms(r, STEPS) for r in rows),
            "wall": med(1000.0 * float(r["wall_s"]) for r in rows)}


def attribution_terms(raw: Path) -> dict:
    """{(job, invocation): terms} of the attribution runs: RTX 4090 (J1, J7) and H200 (Madar job M2)."""
    out = {}

    def add(job, name, members, gpu):
        rows = [r for r in bt.csv_rows(members, f"runs/{name}/rep0.csv") if r["is_warmup"] == "0"]
        t = terms_from_rows(rows)
        t["variant"] = rows[0]["variant"]
        t["gpu"] = gpu
        out[(job, name)] = t

    for job in ("J1", "J7"):
        summary, members = bt.load_job(raw, job)
        for inv in summary["invocations"]:
            if inv["group"] == "attribution":
                add(job, inv["name"], members, GPU_4090)
    invocations, members = bt.load_madar_job(raw, "M2")
    for inv in invocations:
        if inv["group"] == "attribution":
            add("M2", inv["name"], members, GPU_H200)
    return out


# --------------------------------------------------------------------------- model
def scaled(t: dict, f: float) -> dict:
    return {k: (v * f if k in ("C", "P", "H", "U", "wall") else v) for k, v in t.items()}


def items(variant: str, t: dict, threads=None):
    """(S, [O_i]) in ms for a variant, given the terms of its serial reference run."""
    C, P, H, U = t["C"], t["P"], t["H"], t["U"]
    if variant in ("b0", "b1", "b3", "b3fma", "p1", "p1f32"):
        return C + P + U, []
    if variant == "p4":
        return C + P - H + U, [H]
    if variant == "p3":
        return C, [P + U]
    if variant == "b2":
        k = int(threads or 4)
        return C, [(P + U) / k] * k
    if variant in ("combo", "combo32"):
        return C, [P - H + U, H]
    raise KeyError(f"no cost-model mapping for variant {variant!r}")


def predict(S: float, O: list, beta: float) -> float:
    m = max([S] + list(O))
    return m + beta * (S + sum(O) - m)


def fit_beta(S: float, O: list, measured: float) -> float:
    """beta that makes predict(S, O, beta) == measured (one configuration)."""
    m = max([S] + list(O))
    rest = S + sum(O) - m
    if rest <= 0:
        raise ValueError("configuration has no overlapped work; beta is undefined")
    return (measured - m) / rest


TERMS_SOURCE = {"b0": "attr_b0", "b1": "attr_b1", "b2": "attr_b0", "b3": "attr_b3", "b3fma": "attr_b3",
                "p1": "attr_p1", "p1f32": "attr_p1", "p3": "attr_b0", "p4": "attr_b0", "combo": "attr_p1",
                "combo32": "attr_p1"}


def configurations(summary_rows: list) -> list:
    """Throughput rows to model (RTX 4090 and H200), with the attribution run and the scaling they use."""
    out = []
    for r in summary_rows:
        if r["mode"] != "throughput" or r["gpu_name"] not in (GPU_4090, GPU_H200):
            continue
        v = r["variant"]
        src = TERMS_SOURCE[v]
        if r["gpu_name"] == GPU_H200:
            if r["job"] != "M2":
                raise SystemExit(f"cost_model: unexpected H200 job {r['job']!r}")
            out.append({"row": r, "terms_key": ("M2", src), "scale": 1.0,
                        "assumption": "H200 terms, beta from the RTX 4090", "role": CROSS})
            continue
        job = "J7" if (r["job"] == "J7" and src == "attr_b0") else "J1"
        if job == "J7" and r["invocation"].endswith("_port"):
            src = "attr_b0_port"                         # portable-noise recipe has its own attribution run
        notes = []
        if r["cache_mode"] == "cold":
            notes.append("cold run, warm terms")
        if str(r["micro_batch"]) != "2":
            notes.append("C measured at micro-batch 2")
        f = 1.0
        if str(r["samples_per_window"]) != "64":
            f = int(r["samples_per_window"]) / 64.0
            notes.append(f"terms x {f:g} (samples per window)")
        if r["job"] == "J7" and job == "J1":
            notes.append("J1 terms for a J7 run" + (" (B0-noise recipe)" if r["invocation"].endswith("_port") else ""))
        role = "calibration" if (r["job"], r["invocation"]) == CALIBRATION else "prediction"
        out.append({"row": r, "terms_key": (job, src), "scale": f, "assumption": "; ".join(notes), "role": role})
    return out


def num(x):
    return None if x in (None, "") else float(x)


def error_summary(rows: list) -> dict:
    errs = [abs(r["error_pct"]) for r in rows]
    return {"n": len(rows), "mean_abs_error_pct": statistics.mean(errs),
            "median_abs_error_pct": statistics.median(errs), "max_abs_error_pct": max(errs),
            "mean_signed_error_pct": statistics.mean(r["error_pct"] for r in rows),
            "n_within_5pct": sum(e <= 5.0 for e in errs)}


def amdahl(C: float, b0_ms: float, combo_ms: float) -> dict:
    return {"C_ms": C, "b0_measured_ms": b0_ms, "bound_speedup": b0_ms / C, "combo_measured_ms": combo_ms,
            "combo_speedup": b0_ms / combo_ms, "combo_fraction_of_bound": (b0_ms / combo_ms) / (b0_ms / C)}


def build(raw: Path, tables: Path, out: Path) -> dict:
    terms = attribution_terms(raw)
    with open(tables / "throughput_summary.csv", newline="", encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))
    confs = configurations(summary_rows)

    cal = next(c for c in confs if c["role"] == "calibration")
    S, O = items(cal["row"]["variant"], scaled(terms[cal["terms_key"]], cal["scale"]), num(cal["row"]["threads"]))
    beta = fit_beta(S, O, 1000.0 * float(cal["row"]["p50_s"]))

    model_rows, beta_rows = [], []
    for c in confs:
        r = c["row"]
        t = scaled(terms[c["terms_key"]], c["scale"])
        S, O = items(r["variant"], t, num(r["threads"]))
        pred = predict(S, O, beta)
        meas = 1000.0 * float(r["p50_s"])
        m = max([S] + O)
        model_rows.append({
            "gpu": r["gpu_name"], "job": r["job"], "invocation": r["invocation"], "variant": r["variant"],
            "cache_mode": r["cache_mode"], "micro_batch": r["micro_batch"],
            "samples_per_window": r["samples_per_window"], "threads": r["threads"], "depth": r["depth"],
            "terms_from": "/".join(c["terms_key"]), "assumption": c["assumption"], "role": c["role"],
            "S_ms": S, "O_ms": ";".join(bt.fmt(o) for o in O),
            "bottleneck": "main" if (not O or S >= max(O)) else "helper",
            "predicted_ms": pred, "measured_ms": meas, "error_ms": pred - meas,
            "error_pct": 100.0 * (pred - meas) / meas})
        if O:
            beta_rows.append({"gpu": r["gpu_name"], "job": r["job"], "invocation": r["invocation"],
                              "variant": r["variant"], "S_ms": S, "O_sum_ms": sum(O), "max_ms": m,
                              "rest_ms": S + sum(O) - m, "measured_ms": meas,
                              "implied_beta": fit_beta(S, O, meas)})

    terms_rows = [{"gpu": t["gpu"], "job": j, "invocation": n, "variant": t["variant"],
                   "n_updates": t["n_updates"], "C_ms": t["C"], "P_ms": t["P"], "H_ms": t["H"], "U_ms": t["U"],
                   "wall_ms": t["wall"]} for (j, n), t in sorted(terms.items())]
    row = {(r["job"], r["invocation"]): r for r in model_rows}
    preds = [r for r in model_rows if r["role"] == "prediction"]
    s4090 = error_summary(preds)
    info = {
        "beta": beta, "calibration": {"job": CALIBRATION[0], "invocation": CALIBRATION[1]},
        "n_predictions": s4090["n"],
        "mean_abs_error_pct": s4090["mean_abs_error_pct"], "median_abs_error_pct": s4090["median_abs_error_pct"],
        "max_abs_error_pct": s4090["max_abs_error_pct"],
        "worst": sorted(({"job": r["job"], "invocation": r["invocation"], "error_pct": r["error_pct"]}
                         for r in preds), key=lambda d: -abs(d["error_pct"]))[:5],
        "n_within_5pct": s4090["n_within_5pct"],
        "amdahl": amdahl(terms[("J1", "attr_b0")]["C"], row[("J2", "thr_b0")]["measured_ms"],
                         row[("J3", "thr_combo")]["measured_ms"]),
    }
    cross = [r for r in model_rows if r["role"] == CROSS]
    if cross:
        by_meas = [r["invocation"] for r in sorted(cross, key=lambda r: r["measured_ms"])]
        by_pred = [r["invocation"] for r in sorted(cross, key=lambda r: r["predicted_ms"])]
        info["h200"] = {**error_summary(cross), "beta_refitted": False,
                        "order_measured": by_meas, "order_predicted": by_pred, "same_order": by_meas == by_pred,
                        "amdahl": amdahl(terms[("M2", "attr_b0")]["C"], row[("M2", "thr_b0")]["measured_ms"],
                                         row[("M2", "thr_combo")]["measured_ms"])}
    out.mkdir(parents=True, exist_ok=True)
    counts = {"cost_model_terms.csv": bt.write_csv(out / "cost_model_terms.csv", TERMS_COLS, terms_rows),
              "cost_model.csv": bt.write_csv(out / "cost_model.csv", MODEL_COLS, model_rows),
              "cost_model_beta.csv": bt.write_csv(out / "cost_model_beta.csv", BETA_COLS, beta_rows)}
    with open(out / "cost_model.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=1, sort_keys=True)
        f.write("\n")
    return {"counts": counts, "info": info, "rows": model_rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--tables-dir", default=str(ROOT / "results" / "tables"),
                    help="where throughput_summary.csv is read from (written by build_tables.py)")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "tables"))
    args = ap.parse_args(argv)
    res = build(Path(args.raw_dir), Path(args.tables_dir), Path(args.out_dir))
    i = res["info"]
    print(f"[cost_model] beta = {i['beta']:.3f} (fitted on {i['calibration']['job']}/"
          f"{i['calibration']['invocation']}); {i['n_predictions']} predictions, |error| mean "
          f"{i['mean_abs_error_pct']:.1f}%, median {i['median_abs_error_pct']:.1f}%, max {i['max_abs_error_pct']:.1f}%, "
          f"{i['n_within_5pct']} within 5%")
    if "h200" in i:
        h = i["h200"]
        print(f"[cost_model] H200 (terms from M2, beta not refitted): {h['n']} predictions, |error| median "
              f"{h['median_abs_error_pct']:.1f}%, max {h['max_abs_error_pct']:.1f}%, mean signed "
              f"{h['mean_signed_error_pct']:+.1f}%, same order as measured: {h['same_order']}")
    for r in res["rows"]:
        print(f"  {r['job']} {r['invocation']:18s} {r['role']:11s} pred {r['predicted_ms']:6.1f}  meas "
              f"{r['measured_ms']:6.1f}  {r['error_pct']:+5.1f}%  {r['assumption']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
