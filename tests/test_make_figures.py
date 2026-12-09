"""scripts/make_figures.py: the report figures and key numbers are built from the committed tables, deterministically.
The notebook test executes notebooks/reproduce.ipynb headless (skipped without nbformat / nbclient / ipykernel).
No GPU needed."""
import csv
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_figures as mf  # noqa: E402

TABLES = ROOT / "results" / "tables"
GPU = "NVIDIA GeForce RTX 4090"
H200 = "NVIDIA H200"


def rows(name):
    with open(TABLES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def p50_ms(job, invocation):
    r = next(r for r in rows("throughput_summary.csv") if r["job"] == job and r["invocation"] == invocation)
    return 1000.0 * float(r["p50_s"])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("figs")
    res = mf.build(TABLES, d / "figures", d / "key_numbers.json")
    return d, res


def test_figures_exist(built):
    d, res = built
    assert len(res["figures"]) == 6
    for name in mf.FIGURES:
        for ext in ("pdf", "png"):
            p = d / "figures" / f"{name}.{ext}"
            assert p.is_file() and p.stat().st_size > 1000, p
        assert (d / "figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (d / "figures" / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    assert (d / "key_numbers.json").stat().st_size > 0


def test_pdfs_are_byte_deterministic(built, tmp_path):
    d, _ = built
    mf.build(TABLES, tmp_path / "figures", tmp_path / "key_numbers.json")
    for name in mf.FIGURES:
        assert (d / "figures" / f"{name}.pdf").read_bytes() == (tmp_path / "figures" / f"{name}.pdf").read_bytes()
    assert (d / "key_numbers.json").read_bytes() == (tmp_path / "key_numbers.json").read_bytes()


def test_key_numbers_file_is_sorted_json(built):
    d, res = built
    text = (d / "key_numbers.json").read_text(encoding="utf-8")
    assert json.loads(text) == res["numbers"]
    assert text == json.dumps(res["numbers"], indent=1, sort_keys=True) + "\n"


def test_throughput_numbers_match_tables(built):
    _, res = built
    main = res["numbers"]["throughput_main_runs"][GPU]
    assert set(main) == set(mf.VARIANTS)
    assert main["b0"]["job"] == "J2" and main["combo"]["job"] == "J3"
    assert main["b0"]["p50_ms"] == pytest.approx(p50_ms("J2", "thr_b0"))
    assert main["combo"]["speedup_vs_b0"] == pytest.approx(p50_ms("J2", "thr_b0") / p50_ms("J3", "thr_combo"))
    assert main["b0"]["speedup_vs_b0"] == pytest.approx(1.0)
    for v, d in main.items():
        assert d["min_ms"] <= d["p50_ms"] <= d["max_ms"] or d["n_reps"] == 1, v
        reps = [1000.0 * float(r["p50_s"]) for r in rows("throughput_reps.csv")
                if r["job"] == d["job"] and r["invocation"] == d["invocation"]]
        assert (d["min_ms"], d["max_ms"], d["n_reps"]) == (min(reps), max(reps), len(reps))


def test_h200_main_runs_in_key_numbers(built):
    _, res = built
    main = res["numbers"]["throughput_main_runs"][H200]
    assert set(main) == {"b0", "b2", "p1", "p3", "p4", "combo"}              # the presets the H200 job ran
    assert all(d["job"] == "M2" and d["n_reps"] == 3 for d in main.values())
    assert main["b0"]["speedup_vs_b0"] == pytest.approx(1.0)
    for v, d in main.items():
        assert d["p50_ms"] == pytest.approx(p50_ms("M2", f"thr_{v}"))
        # speedup against the H200's own b0, not the 4090's
        assert d["speedup_vs_b0"] == pytest.approx(p50_ms("M2", "thr_b0") / p50_ms("M2", f"thr_{v}"))
        sm = next(r for r in rows("throughput_summary.csv") if r["job"] == "M2" and r["invocation"] == f"thr_{v}")
        assert d["speedup_vs_b0"] == pytest.approx(float(sm["speedup_vs_b0"]))
        reps = [1000.0 * float(r["p50_s"]) for r in rows("throughput_reps.csv")
                if r["job"] == "M2" and r["invocation"] == f"thr_{v}"]
        assert (d["min_ms"], d["max_ms"]) == (min(reps), max(reps))
    assert main["combo"]["speedup_vs_b0"] > main["p1"]["speedup_vs_b0"] > 1.0
    # the 4090 numbers are unchanged by the second GPU
    assert set(res["numbers"]["throughput_main_runs"][GPU]) == set(mf.VARIANTS)


def test_compute_floors(built, tmp_path):
    _, res = built
    floors = res["numbers"]["compute_floor_ms"]
    assert set(floors) == {GPU, H200}
    steps = {(r["variant"], r["step"]): float(r["median_ms_per_update"]) for r in rows("attribution_steps_h200.csv")}
    # cost_model_terms.csv has no H200 row yet: fwd_bwd + optim of the M2 b0 attribution run
    if not any(r["gpu"] == H200 for r in rows("cost_model_terms.csv")):
        assert floors[H200] == pytest.approx(steps[("b0", "fwd_bwd")] + steps[("b0", "optim")])
    j1 = next(r for r in rows("cost_model_terms.csv") if r["job"] == "J1" and r["invocation"] == "attr_b0")
    assert floors[GPU] == pytest.approx(float(j1["C_ms"]))
    # an H200 row of the cost model terms takes precedence; a missing source gives no floor and no failure
    t = tmp_path / "tables"
    t.mkdir()
    for f in TABLES.iterdir():
        if f.is_file():
            (t / f.name).write_bytes(f.read_bytes())
    terms = rows("cost_model_terms.csv")
    if any(r["gpu"] == H200 for r in terms):                 # the committed H200 row is the one used
        h = next(r for r in terms if r["gpu"] == H200 and r["job"] == "M2" and r["invocation"] == "attr_b0")
        assert floors[H200] == pytest.approx(float(h["C_ms"]))
    no_h200 = [r for r in terms if r["gpu"] != H200]
    with open(t / "cost_model_terms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(terms[0]))
        w.writeheader()
        w.writerows(no_h200 + [dict(no_h200[0], gpu=H200, job="M2", invocation="attr_b0", C_ms="123.5")])
    assert mf.compute_floors(t)[H200] == 123.5
    with open(t / "cost_model_terms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(terms[0]))
        w.writeheader()
        w.writerows(no_h200)
    (t / "attribution_steps_h200.csv").unlink()
    assert H200 not in mf.compute_floors(t) and GPU in mf.compute_floors(t)
    mf.fig_throughput(t, tmp_path / "f")                    # still draws, without the H200 floor line
    assert (tmp_path / "f" / "fig_throughput.pdf").stat().st_size > 1000


def test_tier_counts_match_tables(built):
    _, res = built
    for key, name in (("serial_host", "tiers.csv"), ("portable", "tiers_portable.csv")):
        t = res["numbers"]["tiers"][key]
        rs = rows(name)
        assert t["n_presets"] == len(rs)
        for tier in {r["tier"] for r in rs}:
            assert t["counts"][tier] == sum(r["tier"] == tier for r in rs)
            assert sorted(t["presets"][tier]) == sorted(r["variant"] for r in rs if r["tier"] == tier)
        assert sum(t["counts"].values()) == len(rs)


def test_cost_model_numbers_match_json(built):
    _, res = built
    cm = json.loads((TABLES / "cost_model.json").read_text(encoding="utf-8"))
    got = res["numbers"]["cost_model"]
    for k in ("beta", "median_abs_error_pct", "max_abs_error_pct", "n_within_5pct", "n_predictions", "amdahl"):
        assert got[k] == cm[k], k
    # the errors in the json agree with the csv the figure is drawn from
    preds = [abs(float(r["error_pct"])) for r in rows("cost_model.csv") if r["role"] == "prediction"]
    assert len(preds) == cm["n_predictions"]
    assert sum(e <= 5.0 for e in preds) == cm["n_within_5pct"]
    assert max(preds) == pytest.approx(cm["max_abs_error_pct"])


def test_xgpu_e2e_and_rng_numbers(built):
    _, res = built
    n = res["numbers"]
    xg = rows("xgpu_tiers.csv")
    assert [(r["recipe"], r["tier"], int(r["n_diff_input"])) for r in xg] == \
        [(r["recipe"], r["tier"], r["n_diff_input"]) for r in n["xgpu_tiers"]]
    e = rows("e2e.csv")[0]
    assert n["e2e"]["verdict"] == e["verdict"]
    assert n["e2e"]["ref_p50_s"] == float(e["ref_p50_s"]) and n["e2e"]["cand_p50_s"] == float(e["cand_p50_s"])
    for key, d in n["rng_edges"].items():
        src, seed = key.split("/seed=")
        pts = [(int(r["n"]), r["equal"] == "True") for r in rows("rng_edges.csv")
               if r["source"] == src and r["seed"] == seed]
        eq = [x for x, e in pts if e]
        ne = [x for x, e in pts if not e]
        assert d["largest_n_equal"] == (max(eq) if eq else None)
        assert d["smallest_n_unequal"] == (min(ne) if ne else None)
        assert d["n_points"] == len(pts)
        if src == "gpu_randn":      # the GPU generator flips exactly once, at the 3060's SMs x threads/SM cap
            assert d["monotone"] and d["largest_n_equal"] == 46080 and d["smallest_n_unequal"] == 46081
    # new cross-GPU tier rows and the H200 rng edges
    assert len(xg) == 6 and len(n["xgpu_tiers"]) == 6
    by = {(r["recipe"], r["gpus"]): r for r in n["xgpu_tiers"]}
    assert by[("b0", "NVIDIA GeForce RTX 4090 vs NVIDIA H200")]["tier"] == "T1"
    assert by[("portable", "NVIDIA GeForce RTX 4090 vs NVIDIA H200")]["tier"] == "T1"
    assert by[("b0", "NVIDIA H200 vs NVIDIA GeForce RTX 3060 Laptop GPU")]["tier"] == "T3"
    assert by[("portable", "NVIDIA H200 vs NVIDIA GeForce RTX 3060 Laptop GPU")]["tier"] == "T1"
    pairs = n["rng_edges_pairs"]
    assert list(pairs) == ["rtx4090-rtx3060", "h200-rtx4090", "h200-rtx3060"]
    for seed in ("0", "17", str(2 ** 40 + 7)):
        g = lambda pair: pairs[pair][f"gpu_randn/seed={seed}"]      # noqa: E731
        assert (g("h200-rtx4090")["largest_n_equal"], g("h200-rtx4090")["smallest_n_unequal"]) == (196608, 196609)
        assert (g("h200-rtx3060")["largest_n_equal"], g("h200-rtx3060")["smallest_n_unequal"]) == (46080, 46081)
        assert (g("rtx4090-rtx3060")["largest_n_equal"], g("rtx4090-rtx3060")["smallest_n_unequal"]) == (46080, 46081)
        assert all(g(p)["monotone"] and g(p)["n_points"] == 13 for p in pairs)


def test_extra_gpu_gives_grouped_bars_and_skips_missing(monkeypatch, tmp_path):
    """Adding a GPU entry to MAIN_JOBS needs no other change: the extra (invented) GPU holds only some presets and
    has no compute-floor source, so no floor line is drawn for it."""
    tables = tmp_path / "tables"
    tables.mkdir()
    for f in TABLES.iterdir():
        if f.is_file():
            (tables / f.name).write_bytes(f.read_bytes())
    X = "NVIDIA TEST GPU"
    srows = rows("throughput_summary.csv")
    rrows = rows("throughput_reps.csv")
    keep = {"thr_b0", "thr_p1", "thr_combo"}
    new_s = [dict(r, job="Z9", gpu_name=X, p50_s=str(float(r["p50_s"]) * 0.5)) for r in srows
             if r["job"] in ("J2", "J3") and r["invocation"] in keep]
    new_r = [dict(r, job="Z9", gpu_name=X, p50_s=str(float(r["p50_s"]) * 0.5)) for r in rrows
             if r["job"] in ("J2", "J3") and r["invocation"] in keep]
    for name, base, extra in (("throughput_summary.csv", srows, new_s), ("throughput_reps.csv", rrows, new_r)):
        with open(tables / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(base[0]))
            w.writeheader()
            w.writerows(base + extra)
    monkeypatch.setattr(mf, "MAIN_JOBS", {**mf.MAIN_JOBS, X: ("Z9",)})
    monkeypatch.setitem(mf.COMPUTE_FLOOR_RUN, X, ("Z9", "attr_b0"))
    monkeypatch.setitem(mf.ATTRIBUTION_FALLBACK, X, "no_such_table.csv")
    res = mf.build(tables, tmp_path / "f", tmp_path / "k.json")
    main = res["numbers"]["throughput_main_runs"]
    assert set(main[X]) == {"b0", "p1", "combo"}
    assert main[X]["combo"]["speedup_vs_b0"] == pytest.approx(main[GPU]["combo"]["speedup_vs_b0"])
    assert set(main[H200]) == {"b0", "b2", "p1", "p3", "p4", "combo"}      # the real H200 is still there
    assert X not in res["numbers"]["compute_floor_ms"] and H200 in res["numbers"]["compute_floor_ms"]
    assert (tmp_path / "f" / "fig_throughput.pdf").stat().st_size > 1000


def test_notebook_executes_headless(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    pytest.importorskip("pandas")
    nb_path = ROOT / "notebooks" / "reproduce.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code"), "committed notebook has outputs"

    # run the kernel with THIS interpreter, whatever kernelspecs are installed system-wide
    spec = tmp_path / "kernels" / "cosc738_test"
    spec.mkdir(parents=True)
    (spec / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "cosc738_test", "language": "python"}), encoding="utf-8")
    monkeypatch.setenv("JUPYTER_PATH", str(tmp_path))
    monkeypatch.setenv("PYDEVD_DISABLE_FILE_VALIDATION", "1")
    client = nbclient.NotebookClient(nb, timeout=600, kernel_name="cosc738_test",
                                     resources={"metadata": {"path": str(nb_path.parent)}})
    client.execute()
    nbformat.write(nb, tmp_path / "executed.ipynb")
    streams = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code"
                      for o in c.outputs if o.output_type == "stream")
    assert "byte-identical" in streams
    # the notebook prints only the file name of the interpreter (no absolute paths in executed copies)
    assert "python   : " + os.path.basename(sys.executable) in streams
    assert str(tmp_path) not in streams and os.path.dirname(sys.executable) not in streams
