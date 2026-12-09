"""Report figures and the numbers the report text quotes, built only from the committed result tables.

    python scripts/make_figures.py [--tables-dir results/tables] [--out-dir report/figures]
                                   [--numbers report/key_numbers.json]

Inputs (all under --tables-dir): attribution_steps.csv, attribution_steps_h200.csv, throughput_summary.csv,
throughput_reps.csv, tiers.csv, tiers_portable.csv, xgpu_tiers.csv, rng_edges.csv, rng_pairs.csv, e2e.csv,
cost_model.csv, cost_model_terms.csv, cost_model.json.

Outputs: in --out-dir, fig_steps / fig_throughput / fig_cost_model as vector PDF (byte-deterministic) and a
300-dpi PNG preview; and --numbers, a JSON file (sorted keys, indent 1) with the numbers quoted in the text.

    fig_steps       per-step median ms per update of the serial variants b0 b1 b3 p1 p4 (stacked bars)
    fig_throughput  p50 ms per update of the 11 presets on every GPU listed in MAIN_JOBS, bar fill by exactness
                    tier, error bars min..max of the per-rep p50, one dashed compute-floor line C per GPU (in the
                    GPU's colour), speedup vs b0 on the same GPU above each bar
    fig_cost_model  predicted vs measured ms of the analytic cost model (scripts/cost_model.py)

The H200 (job "M2") holds only b0, b2, p1, p3, p4 and combo; presets a GPU did not run are skipped.  Adding
another GPU is one entry in MAIN_JOBS (plus one in COMPUTE_FLOOR_RUN for its compute floor).  The exactness tier of
a bar is the preset's tier in tiers.csv (a property of the variant, not of the GPU).  Figures are 3.5 in wide
(IEEEtran single column), 8 pt serif text, no titles.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

# The embedded font subsets carry a 'head' table timestamp written by fontTools at save time; a fixed SOURCE_DATE_EPOCH
# (2026-01-01 UTC) makes the PDFs byte-reproducible across runs on the same machine and font set.
os.environ["SOURCE_DATE_EPOCH"] = "1767225600"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# GPU name (as in throughput_summary.csv gpu_name) -> jobs whose throughput runs are the main runs on that GPU.
# Their rows (mode == throughput, invocation thr_<variant>) must hold each preset at most once per GPU.
MAIN_JOBS = {"NVIDIA GeForce RTX 4090": ("J2", "J3"), "NVIDIA H200": ("M2",)}
# fig_cost_model: name only the points whose |error| exceeds this (the rest are discussed in the text)
ANNOTATE_ABOVE_PCT = 10.0
LABELS = {"sweep_b2_threads2": "B2, 2 threads"}
# GPU name -> (job, invocation) of the b0 attribution run whose fwd_bwd + optim is the compute floor C of that GPU
COMPUTE_FLOOR_RUN = {"NVIDIA GeForce RTX 4090": ("J1", "attr_b0"), "NVIDIA H200": ("M2", "attr_b0")}
# GPU name -> table holding that GPU's attribution steps when cost_model_terms.csv has no row for its run
ATTRIBUTION_FALLBACK = {"NVIDIA GeForce RTX 4090": "attribution_steps.csv", "NVIDIA H200": "attribution_steps_h200.csv"}

VARIANTS = ["b0", "b1", "b2", "b3", "b3fma", "p1", "p1f32", "p3", "p4", "combo", "combo32"]
SERIAL_VARIANTS = ["b0", "b1", "b3", "p1", "p4"]
COST_FAMILY = {"b0": "serial", "b1": "serial", "b3": "serial", "b3fma": "serial", "p1": "serial",
               "p1f32": "serial", "p4": "p4", "p3": "p3", "b2": "b2", "combo": "combo", "combo32": "combo"}

# Okabe-Ito colour-blind-safe palette
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
GPU_COLORS = [OI["blue"], OI["vermillion"], OI["green"], OI["purple"], OI["orange"], OI["sky"]]

FIG_W = 3.5  # inches, IEEEtran single column
FIGURES = ("fig_steps", "fig_throughput", "fig_cost_model")


# --------------------------------------------------------------------------- reading
def read_csv(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fnum(x):
    return None if x in (None, "") else float(x)


def short_gpu(name: str) -> str:
    return name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")


# --------------------------------------------------------------------------- style
def serif_family() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Times New Roman" if "Times New Roman" in names else "DejaVu Serif"


def style() -> dict:
    fam = serif_family()
    return {
        "font.family": "serif", "font.serif": [fam, "DejaVu Serif"],
        "mathtext.fontset": "stix" if fam == "Times New Roman" else "dejavuserif",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.4,
        "hatch.linewidth": 0.6, "lines.linewidth": 0.8,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0, "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "cosc738",
        "figure.dpi": 100, "savefig.dpi": 300,
    }


def save(fig, out_dir: Path, name: str) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf, png = out_dir / f"{name}.pdf", out_dir / f"{name}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return [pdf, png]


# --------------------------------------------------------------------------- data
def main_runs(tables: Path) -> dict:
    """{gpu: {variant: {job, invocation, p50_ms, min_ms, max_ms, n_reps}}} for the MAIN_JOBS runs; min/max are the
    extremes of the per-rep p50 in throughput_reps.csv."""
    summary = read_csv(tables / "throughput_summary.csv")
    reps = read_csv(tables / "throughput_reps.csv")
    out = {}
    for gpu, jobs in MAIN_JOBS.items():
        per = {}
        for r in summary:
            if r["gpu_name"] != gpu or r["job"] not in jobs or r["mode"] != "throughput":
                continue
            if not r["invocation"].startswith("thr_"):
                continue
            v = r["invocation"][4:]
            if v not in VARIANTS:
                continue
            if v in per:
                raise ValueError(f"{gpu}: variant {v} appears in more than one main run "
                                 f"({per[v]['job']}/{per[v]['invocation']} and {r['job']}/{r['invocation']})")
            rp = [1000.0 * float(x["p50_s"]) for x in reps
                  if x["job"] == r["job"] and x["invocation"] == r["invocation"] and x["gpu_name"] == gpu]
            if not rp:
                raise ValueError(f"{r['job']}/{r['invocation']}: no rows in throughput_reps.csv")
            per[v] = {"job": r["job"], "invocation": r["invocation"], "p50_ms": 1000.0 * float(r["p50_s"]),
                      "min_ms": min(rp), "max_ms": max(rp), "n_reps": len(rp)}
        b0 = per.get("b0")
        for d in per.values():
            d["speedup_vs_b0"] = None if b0 is None else b0["p50_ms"] / d["p50_ms"]
        out[gpu] = per
    return out


def tier_by_variant(tables: Path, name: str = "tiers.csv") -> dict:
    return {r["variant"]: r["tier"] for r in read_csv(tables / name)}


def compute_floors(tables: Path) -> dict:
    """{gpu: C_ms} for the GPUs of MAIN_JOBS: C_ms of the b0 attribution run (COMPUTE_FLOOR_RUN) in
    cost_model_terms.csv when it has a row for it, else fwd_bwd + optim of that GPU's attribution steps table
    (ATTRIBUTION_FALLBACK); a GPU with neither gets no entry (no floor line is drawn for it)."""
    terms_path = tables / "cost_model_terms.csv"
    terms = read_csv(terms_path) if terms_path.exists() else []
    out = {}
    for gpu in MAIN_JOBS:
        job, inv = COMPUTE_FLOOR_RUN[gpu]
        hit = next((r for r in terms if r["gpu"] == gpu and r["job"] == job and r["invocation"] == inv), None)
        if hit is not None:
            out[gpu] = float(hit["C_ms"])
            continue
        path = tables / ATTRIBUTION_FALLBACK[gpu]
        if path.exists():
            ms = {(r["variant"], r["step"]): float(r["median_ms_per_update"]) for r in read_csv(path)}
            if ("b0", "fwd_bwd") in ms and ("b0", "optim") in ms:
                out[gpu] = ms[("b0", "fwd_bwd")] + ms[("b0", "optim")]
    return out


# --------------------------------------------------------------------------- figure 1: attribution steps
STEP_SEGMENTS = [("file read", ("file_read",), OI["sky"]),
                 ("grid", ("grid",), OI["vermillion"]),
                 ("H2D", ("h2d",), OI["yellow"]),
                 ("lesion", ("lesion",), OI["green"]),
                 ("other GPU prep", ("grid_sample", "augment", "window"), OI["purple"]),
                 ("hash", ("hash",), OI["orange"]),
                 ("compute", ("fwd_bwd", "optim"), OI["blue"])]


def fig_steps(tables: Path, out_dir: Path) -> list:
    rows = read_csv(tables / "attribution_steps.csv")
    ms = {(r["variant"], r["step"]): float(r["median_ms_per_update"]) for r in rows}
    with plt.rc_context(style()):
        fig, ax = plt.subplots(figsize=(FIG_W, 2.2), layout="constrained")
        y = np.arange(len(SERIAL_VARIANTS))
        left = np.zeros(len(SERIAL_VARIANTS))
        for label, steps, color in STEP_SEGMENTS:
            w = np.array([sum(ms[(v, s)] for s in steps) for v in SERIAL_VARIANTS])
            ax.barh(y, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=0.3, label=label)
            left += w
        totals = np.array([ms[(v, "sum")] for v in SERIAL_VARIANTS])
        if not np.allclose(left, totals, rtol=0, atol=1e-6):
            raise ValueError(f"step segments {left} do not add up to the sum rows {totals}")
        for yi, t in zip(y, totals):
            ax.text(t + 4, yi, f"{t:.0f}", va="center", ha="left", fontsize=7)
        ax.set_yticks(y, SERIAL_VARIANTS)
        ax.invert_yaxis()
        ax.set_xlim(0, totals.max() * 1.1)
        ax.set_xlabel("ms per update")
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=3, columnspacing=1.2)
        return save(fig, out_dir, "fig_steps")


# --------------------------------------------------------------------------- figure 2: throughput
def fig_throughput(tables: Path, out_dir: Path) -> list:
    runs = main_runs(tables)
    tiers = tier_by_variant(tables)
    floors = compute_floors(tables)
    gpus = [g for g in MAIN_JOBS if runs.get(g)]
    n = len(gpus)
    width = 0.8 / n
    with plt.rc_context(style()):
        fig, ax = plt.subplots(figsize=(FIG_W, 2.6), layout="constrained")
        top = 0.0
        for gi, gpu in enumerate(gpus):
            color = GPU_COLORS[gi % len(GPU_COLORS)]
            for vi, v in enumerate(VARIANTS):
                d = runs[gpu].get(v)
                if d is None:
                    continue
                if v not in tiers:
                    raise ValueError(f"variant {v} missing from tiers.csv")
                x = vi + (gi - (n - 1) / 2) * width
                hatch = "//////" if tiers[v] == "T3" else None
                ax.bar(x, d["p50_ms"], width=width * 0.92, color=color, edgecolor="white", linewidth=0.3,
                       hatch=hatch, zorder=2)
                ax.errorbar(x, d["p50_ms"], yerr=[[d["p50_ms"] - d["min_ms"]], [d["max_ms"] - d["p50_ms"]]],
                            color="black", capsize=1.2, elinewidth=0.5, capthick=0.5, zorder=3)
                if d["speedup_vs_b0"] is not None:
                    ax.annotate(f"{d['speedup_vs_b0']:.2f}×", (x, d["max_ms"]), xytext=(0, 2),
                                textcoords="offset points", rotation=90, ha="center", va="bottom", fontsize=6)
                top = max(top, d["max_ms"])
        for gi, gpu in enumerate(gpus):
            if gpu in floors:         # white underlay so the line stays visible across bars of its own colour
                ax.axhline(floors[gpu], color="white", linestyle="-", linewidth=1.8, zorder=4)
                ax.axhline(floors[gpu], color=GPU_COLORS[gi % len(GPU_COLORS)], linestyle="--", linewidth=0.8,
                           zorder=5)
        ax.set_ylim(0, top * 1.28)
        ax.set_xlim(-0.6, len(VARIANTS) - 0.4)
        ax.set_xticks(range(len(VARIANTS)), VARIANTS, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_ylabel("ms per update (p50)")
        ax.yaxis.grid(True)
        handles = [Patch(facecolor="#808080", edgecolor="white", label="T1 (exact)"),
                   Patch(facecolor="#808080", edgecolor="white", hatch="//////", label="T3")]
        handles += [Line2D([], [], color=GPU_COLORS[i % len(GPU_COLORS)], linestyle="--", linewidth=0.8,
                           label=(f"{short_gpu(g)} compute floor C = {floors[g]:.0f} ms" if n > 1
                                  else f"compute floor C = {floors[g]:.0f} ms"))
                    for i, g in enumerate(gpus) if g in floors]
        if n > 1:
            handles = [Patch(facecolor=GPU_COLORS[i % len(GPU_COLORS)], label=short_gpu(g))
                       for i, g in enumerate(gpus)] + handles
        fig.legend(handles=handles, loc="outside upper center", ncol=min(len(handles), 3), columnspacing=0.8)
        return save(fig, out_dir, "fig_throughput")


# --------------------------------------------------------------------------- figure 3: cost model
FAMILY_MARKERS = [("serial", "o", "serial"), ("p4", "s", "p4"), ("p3", "^", "p3"),
                  ("b2", "D", "b2"), ("combo", "v", "combo, combo32")]


def fig_cost_model(tables: Path, out_dir: Path) -> list:
    rows = read_csv(tables / "cost_model.csv")
    gpus = sorted({r["gpu"] for r in rows})
    gcolor = {g: GPU_COLORS[i % len(GPU_COLORS)] for i, g in enumerate(gpus)}
    meas = np.array([float(r["measured_ms"]) for r in rows])
    pred = np.array([float(r["predicted_ms"]) for r in rows])
    lo = min(meas.min(), pred.min()) * 0.9
    hi = max(meas.max(), pred.max()) * 1.05
    with plt.rc_context(style()):
        fig, ax = plt.subplots(figsize=(FIG_W, 2.6), layout="constrained")
        xs = np.array([lo, hi])
        ax.fill_between(xs, 0.95 * xs, 1.05 * xs, color="#bdbdbd", alpha=0.35, linewidth=0, zorder=1)
        ax.plot(xs, xs, color="black", linewidth=0.6, zorder=2)
        for r in rows:
            fam = COST_FAMILY.get(r["variant"], "serial")
            marker = next(m for f, m, _ in FAMILY_MARKERS if f == fam)
            x, y = float(r["measured_ms"]), float(r["predicted_ms"])
            if r["role"] == "calibration":
                ax.scatter([x], [y], s=46, marker="*", color=gcolor[r["gpu"]], edgecolor="black",
                           linewidth=0.4, zorder=5)
            else:
                ax.scatter([x], [y], s=13, marker=marker, color=gcolor[r["gpu"]], edgecolor="black",
                           linewidth=0.3, zorder=4)
            if r["role"] != "calibration" and abs(float(r["error_pct"])) > ANNOTATE_ABOVE_PCT:
                below = y < x
                label = LABELS.get(r["invocation"], r["invocation"])
                ax.annotate(label, (x, y), xytext=(6, -14) if below else (-3, 16),
                            textcoords="offset points", fontsize=6, ha="left" if below else "right",
                            va="top" if below else "bottom",
                            arrowprops={"arrowstyle": "-", "linewidth": 0.4, "color": "#444444"})
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("measured ms per update")
        ax.set_ylabel("predicted ms per update")
        ax.grid(True)
        handles = [Line2D([], [], marker=m, linestyle="", markersize=3.5, markerfacecolor="#808080",
                          markeredgecolor="black", markeredgewidth=0.3, label=lab)
                   for _, m, lab in FAMILY_MARKERS]
        handles.append(Line2D([], [], marker="*", linestyle="", markersize=6.5, markerfacecolor="#808080",
                              markeredgecolor="black", markeredgewidth=0.4, label="calibration (p3)"))
        handles += [Patch(facecolor=gcolor[g], edgecolor="black", linewidth=0.3, label=short_gpu(g))
                    for g in gpus]
        handles += [Line2D([], [], color="black", linewidth=0.6, label="$y = x$"),
                    Patch(facecolor="#bdbdbd", alpha=0.6, linewidth=0, label="±5 %")]
        fig.legend(handles=handles, loc="outside right center", ncol=1, fontsize=6.5)
        return save(fig, out_dir, "fig_cost_model")


# --------------------------------------------------------------------------- key numbers
def tier_counts(tables: Path, name: str) -> dict:
    rows = read_csv(tables / name)
    counts, members = {}, {}
    for r in rows:
        counts[r["tier"]] = counts.get(r["tier"], 0) + 1
        members.setdefault(r["tier"], []).append(r["variant"])
    return {"n_presets": len(rows), "counts": counts, "presets": members}


def edge_summary(rows: list) -> dict:
    """{"<source>/seed=<seed>": largest n equal, smallest n unequal, ...} of rows with source, seed, n, equal."""
    groups = {}
    for r in rows:
        groups.setdefault((r["source"], r["seed"]), []).append((int(r["n"]), r["equal"] == "True"))
    out = {}
    for (src, seed), pts in sorted(groups.items()):
        eq = [n for n, e in pts if e]
        ne = [n for n, e in pts if not e]
        out[f"{src}/seed={seed}"] = {"largest_n_equal": max(eq) if eq else None,
                                     "smallest_n_unequal": min(ne) if ne else None, "n_points": len(pts),
                                     "monotone": not eq or not ne or max(eq) < min(ne)}
    return out


def rng_edge_numbers(tables: Path) -> dict:
    return edge_summary(read_csv(tables / "rng_edges.csv"))


def rng_edge_pair_numbers(tables: Path) -> dict:
    """The same summary of the edge sweep of rng_pairs.csv for each GPU pair: {pair: {source/seed: ...}}."""
    rows = [r for r in read_csv(tables / "rng_pairs.csv") if r["sweep"] == "edges"]
    pairs = []
    for r in rows:
        if r["pair"] not in pairs:
            pairs.append(r["pair"])
    return {p: edge_summary([r for r in rows if r["pair"] == p]) for p in pairs}


def key_numbers(tables: Path) -> dict:
    runs = main_runs(tables)
    cm = read_json(tables / "cost_model.json")
    e2e = read_csv(tables / "e2e.csv")[0]
    steps, steps_h200 = {}, {}
    for r in read_csv(tables / "attribution_steps.csv"):
        if r["step"] == "sum":
            steps[r["variant"]] = float(r["median_ms_per_update"])
    for r in read_csv(tables / "attribution_steps_h200.csv"):
        if r["step"] == "sum":
            steps_h200[r["variant"]] = float(r["median_ms_per_update"])
    return {
        "throughput_main_runs": {g: {v: d for v, d in per.items()} for g, per in runs.items()},
        "compute_floor_ms": compute_floors(tables),
        "attribution_total_ms": steps,
        "attribution_total_ms_h200": steps_h200,
        "tiers": {"serial_host": tier_counts(tables, "tiers.csv"),
                  "portable": tier_counts(tables, "tiers_portable.csv")},
        "cost_model": {k: cm[k] for k in ("beta", "calibration", "median_abs_error_pct", "mean_abs_error_pct",
                                          "max_abs_error_pct", "n_within_5pct", "n_predictions", "worst",
                                          "amdahl")},
        "xgpu_tiers": [{"recipe": r["recipe"], "gpus": f"{r['ref_gpu']} vs {r['cand_gpu']}", "tier": r["tier"],
                        "n_diff_input": int(r["n_diff_input"])} for r in read_csv(tables / "xgpu_tiers.csv")],
        "e2e": {"verdict": e2e["verdict"], "ref_variant": e2e["ref_variant"], "cand_variant": e2e["cand_variant"],
                "precision": e2e["precision"], "updates": int(e2e["updates"]),
                "ref_p50_s": float(e2e["ref_p50_s"]), "cand_p50_s": float(e2e["cand_p50_s"]),
                "speedup": float(e2e["ref_p50_s"]) / float(e2e["cand_p50_s"]),
                "chained_digests_equal": e2e["chained_digests_equal"] == "True",
                "weights_equal_combined": e2e["weights_equal_combined"] == "True",
                "loss_max_abs_diff": float(e2e["loss_max_abs_diff"])},
        "rng_edges": rng_edge_numbers(tables),
        "rng_edges_pairs": rng_edge_pair_numbers(tables),
    }


# --------------------------------------------------------------------------- driver
def build(tables_dir, out_dir, numbers_path) -> dict:
    """Write the three figures (PDF + PNG) into out_dir and the key numbers to numbers_path.
    Returns {"figures": [paths], "numbers": dict}."""
    tables, out_dir, numbers_path = Path(tables_dir), Path(out_dir), Path(numbers_path)
    paths = []
    for fn in (fig_steps, fig_throughput, fig_cost_model):
        paths += fn(tables, out_dir)
    numbers = key_numbers(tables)
    numbers_path.parent.mkdir(parents=True, exist_ok=True)
    with open(numbers_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(numbers, f, indent=1, sort_keys=True)
        f.write("\n")
    return {"figures": paths, "numbers": numbers}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables-dir", default=str(ROOT / "results" / "tables"))
    ap.add_argument("--out-dir", default=str(ROOT / "report" / "figures"))
    ap.add_argument("--numbers", default=str(ROOT / "report" / "key_numbers.json"))
    args = ap.parse_args(argv)
    res = build(args.tables_dir, args.out_dir, args.numbers)
    for p in res["figures"]:
        print(f"[figures] wrote {p}")
    print(f"[figures] wrote {args.numbers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
