"""collect_results.py and build_tables.py on the committed raw results (results/raw).  No GPU needed.

The collect test needs the fetched, git-ignored results/host (with its madar-fetch folder) and results/dev
folders and is skipped without them; everything else reads only the committed results/raw.
"""
import csv
import gzip
import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_tables      # noqa: E402
import collect_results   # noqa: E402
import redact            # noqa: E402

RAW = ROOT / "results" / "raw"
HOST = ROOT / "results" / "host"
DEV = ROOT / "results" / "dev"
MADAR = HOST / "madar-fetch"


def read_table(out: Path, name: str) -> list:
    p = out / name
    if not p.exists() and (out / (name + ".gz")).exists():
        p = out / (name + ".gz")
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("tables")
    counts = build_tables.build(RAW, out)
    return out, counts


# ---------------------------------------------------------------- collect / manifest
def test_manifest_matches_committed_raw():
    assert collect_results.verify_manifest(RAW) == []
    lines = (RAW / collect_results.MANIFEST).read_text(encoding="utf-8").splitlines()
    paths = [ln.split("  ", 1)[1] for ln in lines]
    assert paths == sorted(paths)
    for src, rel in collect_results.plan(HOST, DEV, MADAR):      # every planned destination is committed
        assert rel in paths, rel
    h200 = sorted(p for p in paths if p.startswith("h200/"))
    assert h200 == sorted(f"h200/{j}/{n}" for j in ("M1", "M2") for n in collect_results.madar_files(j))
    assert len(h200) == 12
    traces = sorted(p for p in paths if p.startswith("rtx3060/traces/"))
    assert traces == sorted(f"rtx3060/traces/{v}/{n}" for v in ("b0", "combo") for n in collect_results.TRACE_FILES)
    assert len(traces) == 6
    planned = collect_results.plan(HOST, DEV, MADAR)
    assert {s.name for s, rel in planned if rel.startswith("rtx3060/traces/")} == set(collect_results.TRACE_FILES)
    # bench writes the trace to its default <out>/trace/ folder
    assert DEV / "traces" / "b0" / "trace" / "rep0_trace.json.gz" in [s for s, rel in planned]
    assert {p.rsplit("/", 1)[1] for p in h200 if p.endswith(".tar.gz")} == {"output.tar.gz"}


def test_manifest_detects_changes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.txt").write_bytes(b"one")
    (tmp_path / "y.txt").write_bytes(b"two")
    (tmp_path / collect_results.MANIFEST).write_text(collect_results.manifest_text(tmp_path), encoding="utf-8")
    assert collect_results.verify_manifest(tmp_path) == []
    (tmp_path / "y.txt").write_bytes(b"twO")
    assert any("checksum mismatch: y.txt" in p for p in collect_results.verify_manifest(tmp_path))
    (tmp_path / "z.txt").write_bytes(b"new")
    assert any("not in manifest: z.txt" in p for p in collect_results.verify_manifest(tmp_path))
    (tmp_path / "a" / "x.txt").unlink()
    assert any("missing: a/x.txt" in p for p in collect_results.verify_manifest(tmp_path))


@pytest.mark.skipif(not (HOST / "c1-J2").is_dir() or not (DEV / "xdevice").is_dir() or not MADAR.is_dir(),
                    reason="results/host, results/host/madar-fetch and results/dev (git-ignored) are not present")
def test_collect_reproduces_committed_raw_and_is_idempotent(tmp_path):
    dst = tmp_path / "raw"
    n_files = len(collect_results.plan(HOST, DEV, MADAR))
    r1 = collect_results.collect(HOST, DEV, dst, madar_dir=MADAR)
    assert r1["copied"] == n_files and r1["replaced"] == 0 and r1["unchanged"] == 0 and r1["manifest_changed"]
    assert collect_results.verify_manifest(dst) == []
    # same bytes as the committed copy (the committed tree additionally holds .gitkeep)
    for p in dst.rglob("*"):
        if p.is_file() and p.name != collect_results.MANIFEST:
            assert p.read_bytes() == (RAW / p.relative_to(dst)).read_bytes(), p
    strip = lambda t: [ln for ln in t.splitlines() if not ln.endswith("  .gitkeep")]      # noqa: E731
    assert strip((dst / collect_results.MANIFEST).read_text(encoding="utf-8")) == \
        strip((RAW / collect_results.MANIFEST).read_text(encoding="utf-8"))
    # second run: no-op
    r2 = collect_results.collect(HOST, DEV, dst, madar_dir=MADAR)
    assert r2 == {"copied": 0, "replaced": 0, "unchanged": n_files, "manifest_changed": False,
                  "manifest_files": n_files}
    # a destination with different bytes: error, nothing written; --force restores it
    victim = dst / "rtx4090" / "c1-J2" / "state.json"
    good = victim.read_bytes()
    victim.write_bytes(b"{}")
    with pytest.raises(SystemExit):
        collect_results.collect(HOST, DEV, dst, madar_dir=MADAR)
    assert victim.read_bytes() == b"{}"
    r3 = collect_results.collect(HOST, DEV, dst, force=True, madar_dir=MADAR)
    assert r3["replaced"] == 1 and victim.read_bytes() == good
    # the Madar files are stored redacted (scripts/redact.py), the tarballs re-packed
    for j in ("M1", "M2"):
        for n in collect_results.madar_files(j):
            rel = f"h200/{j}/{n}"
            assert (dst / rel).read_bytes() == redact.redact_file_bytes(rel, (MADAR / j / n).read_bytes()), (j, n)
    # collecting again into a second tree gives identical bytes (deterministic re-packing)
    dst2 = tmp_path / "raw2"
    collect_results.collect(HOST, DEV, dst2, madar_dir=MADAR)
    for p in dst.rglob("*"):
        if p.is_file():
            assert p.read_bytes() == (dst2 / p.relative_to(dst)).read_bytes(), p


# ---------------------------------------------------------------- tables
def test_row_counts(built):
    _, counts = built
    # reps: 5 J1 attr + 18 (J2) + 15 (J3) + 14 (J4) + 14 (J7: 2 attr + 4 thr x 3 reps) + 20 (M2: 2 attr + 6 thr x 3)
    assert counts["throughput_reps.csv"] == 86
    assert counts["throughput_summary.csv"] == 44       # 5 + 6 + 5 + 14 + 6 (J7) + 8 (M2)
    assert counts["attribution_steps.csv"] == 55
    assert counts["attribution_steps_h200.csv"] == 22   # b0, p1 x (10 steps + sum)
    assert counts["tiers.csv"] == 11
    assert counts["tiers_portable.csv"] == 11
    assert counts["portable_cost.csv"] == 2
    assert counts["attribution_portable.csv"] == 11
    assert counts["xdevice_portable_stages.csv"] == 11
    assert counts["xgpu_tiers.csv"] == 6
    assert counts["xdevice_pairs.csv"] == 2 * 3 * 11
    assert counts["rng_pairs.csv"] == 3 * 3 * 3 * (14 + 13)
    assert counts["e2e.csv"] == 1
    assert counts["xdevice_stages.csv"] == 11
    assert counts["rng_sweep.csv"] == 3 * 3 * 14
    assert counts["rng_devices.csv"] == 3
    assert counts["trace_streams.csv"] == 4             # b0: 1 stream; combo: 3 streams (training, producer, copy)


@pytest.mark.parametrize("job", ["J2", "J3"])
def test_summary_p50_equals_campaign_summary(built, job):
    out, _ = built
    cs = json.loads((RAW / "rtx4090" / f"c1-{job}" / "campaign_summary.json").read_text(encoding="utf-8"))
    rows = {r["invocation"]: r for r in read_table(out, "throughput_summary.csv") if r["job"] == job}
    assert sorted(rows) == sorted(i["name"] for i in cs["invocations"]) and rows
    for inv in cs["invocations"]:
        want = inv["result"]["p50_median_across_reps_s"]
        got = float(rows[inv["name"]]["p50_s"])
        assert abs(got - want) <= 1e-12, inv["name"]
        assert got == want                                   # repr-level floats round-trip exactly
        assert int(rows[inv["name"]]["n_reps"]) == 3


def test_speedup_vs_b0(built):
    out, _ = built
    rows = read_table(out, "throughput_summary.csv")
    base = float(next(r for r in rows if r["job"] == "J2" and r["invocation"] == "thr_b0")["p50_s"])
    base_m2 = float(next(r for r in rows if r["job"] == "M2" and r["invocation"] == "thr_b0")["p50_s"])
    n = n_m2 = 0
    for r in rows:
        if r["job"] in ("J2", "J3") and r["invocation"].startswith("thr_"):
            assert float(r["speedup_vs_b0"]) == base / float(r["p50_s"])
            n += 1
        elif r["job"] == "M2" and r["invocation"].startswith("thr_"):     # H200 rows: against the H200's own thr_b0
            assert float(r["speedup_vs_b0"]) == base_m2 / float(r["p50_s"])
            n_m2 += 1
        else:
            assert r["speedup_vs_b0"] == ""
    assert n == 11 and n_m2 == 6
    assert float(next(r for r in rows if r["invocation"] == "thr_b0")["speedup_vs_b0"]) == 1.0
    assert float(next(r for r in rows if r["job"] == "M2" and r["invocation"] == "thr_b0")["speedup_vs_b0"]) == 1.0


def test_reps_and_per_update_are_consistent(built):
    import numpy as np
    out, _ = built
    reps = read_table(out, "throughput_reps.csv")
    upd = read_table(out, "per_update.csv")
    assert {r["mode"] for r in reps if r["job"] == "J1"} == {"attribution"}
    assert {r["mode"] for r in reps if r["job"] not in ("J1", "J7", "M2")} == {"throughput"}
    assert {(r["invocation"], r["mode"]) for r in reps if r["job"] == "M2"} == {
        ("attr_b0", "attribution"), ("attr_p1", "attribution"), ("thr_b0", "throughput"), ("thr_p3", "throughput"),
        ("thr_p1", "throughput"), ("thr_b2", "throughput"), ("thr_p4", "throughput"), ("thr_combo", "throughput")}
    assert {(r["invocation"], r["mode"]) for r in reps if r["job"] == "J7"} == {
        ("attr_b0", "attribution"), ("attr_b0_port", "attribution"), ("thr_b0", "throughput"),
        ("thr_b0_port", "throughput"), ("thr_combo", "throughput"), ("thr_combo_port", "throughput")}
    assert not any(r["invocation"].startswith("tier_") for r in reps)      # tier runs stay out
    by = {}
    for u in upd:
        by.setdefault((u["job"], u["invocation"], int(u["rep"])), []).append(u)
    assert len(by) == len(reps)
    for r in reps:
        rows = by[(r["job"], r["invocation"], int(r["rep"]))]
        meas = [float(u["wall_s"]) for u in rows if u["is_warmup"] == "0"]
        assert len(meas) == int(r["n_measured_updates"])
        assert abs(float(np.percentile(meas, 50)) - float(r["p50_s"])) <= 1e-12
        assert abs(float(np.percentile(meas, 95)) - float(r["p95_s"])) <= 1e-12
        assert float(r["mean_s"]) == float(r["measured_run_wall_s"]) / int(r["n_measured_updates"])
        assert float(r["mean_s"]) >= statistics.mean(meas) - 1e-9      # drain and loop overhead only add
    # thread-pool / prefetch settings recorded where they apply
    by_inv = {r["invocation"]: r for r in reps if r["job"] not in ("J7", "M2")}
    assert (by_inv["thr_b0"]["threads"], by_inv["thr_b0"]["depth"]) == ("", "")
    assert (by_inv["thr_b2"]["threads"], by_inv["thr_b2"]["depth"]) == ("4", "2")
    assert (by_inv["sweep_b2_threads8"]["threads"], by_inv["sweep_p3_depth2"]["depth"]) == ("8", "2")
    assert by_inv["thr_p3"]["threads"] == "" and by_inv["thr_p3"]["depth"] == "1"
    m2 = {r["invocation"]: r for r in reps if r["job"] == "M2"}
    assert (m2["thr_b0"]["threads"], m2["thr_b0"]["depth"]) == ("", "")
    assert (m2["thr_b2"]["threads"], m2["thr_b2"]["depth"]) == ("4", "2")
    assert m2["thr_p3"]["threads"] == "" and m2["thr_p3"]["depth"] == "1"


def test_attribution_steps(built):
    out, _ = built
    rows = read_table(out, "attribution_steps.csv")
    assert {r["variant"] for r in rows} == {"b0", "b1", "b3", "p1", "p4"}      # no H200 rows in this table
    for v in {r["variant"] for r in rows}:
        steps = [r for r in rows if r["variant"] == v and r["step"] != "sum"]
        total = [r for r in rows if r["variant"] == v and r["step"] == "sum"]
        assert len(steps) == 10 and len(total) == 1
        assert float(total[0]["median_ms_per_update"]) == sum(float(r["median_ms_per_update"]) for r in steps)


def test_attribution_steps_h200(built):
    out, _ = built
    rows = read_table(out, "attribution_steps_h200.csv")
    assert list(rows[0]) == list(read_table(out, "attribution_steps.csv")[0])       # same columns
    assert [r["variant"] for r in rows] == ["b0"] * 11 + ["p1"] * 11
    for v in ("b0", "p1"):
        steps = [r for r in rows if r["variant"] == v and r["step"] != "sum"]
        total = [r for r in rows if r["variant"] == v and r["step"] == "sum"]
        assert [r["step"] for r in steps] == list(build_tables.STEPS) and len(total) == 1
        assert float(total[0]["median_ms_per_update"]) == sum(float(r["median_ms_per_update"]) for r in steps)
        # one repetition: the medians are the rep's own step medians
        rep = json.loads(build_tables.load_madar_job(RAW, "M2")[1][f"runs/attr_{v}/rep0.json"].decode("utf-8"))
        for r in steps:
            assert float(r["median_ms_per_update"]) == rep["summary"]["step_median_s"][r["step"]] * 1000.0


def test_m2_rows_in_throughput_tables(built):
    out, _ = built
    members = build_tables.load_madar_job(RAW, "M2")[1]
    summ = [r for r in read_table(out, "throughput_summary.csv") if r["job"] == "M2"]
    # rows follow the jobs J1..J7, then M2 in execution order
    assert [r["job"] for r in read_table(out, "throughput_summary.csv")][-8:] == ["M2"] * 8
    assert [r["invocation"] for r in summ] == ["attr_b0", "attr_p1", "thr_combo", "thr_b0", "thr_p3", "thr_p1",
                                               "thr_b2", "thr_p4"]
    assert {r["gpu_name"] for r in summ} == {"NVIDIA H200"}
    for r in summ:
        sj = json.loads(members[f"runs/{r['invocation']}/summary.json"].decode("utf-8"))
        assert float(r["p50_s"]) == sj["p50_median_across_reps_s"]
        assert int(r["n_reps"]) == sj["reps"] == (1 if r["group"] == "attribution" else 3)
        assert int(r["n_measured_updates"]) == (40 if r["group"] == "attribution" else 200)
    reps = [r for r in read_table(out, "throughput_reps.csv") if r["job"] == "M2"]
    assert len(reps) == 2 + 6 * 3
    upd = [u for u in read_table(out, "per_update.csv") if u["job"] == "M2"]
    assert {u["invocation"] for u in upd} == {r["invocation"] for r in summ}
    assert len(upd) == 2 * 50 + 6 * 3 * 220            # warm-up + measured updates of every rep
    # the J2 / J3 / J4 / J7 / J1 rows are untouched by the added job
    assert all(r["gpu_name"] == "NVIDIA GeForce RTX 4090" for r in read_table(out, "throughput_summary.csv")
               if r["job"] != "M2")


def test_load_madar_job_m2():
    invs, members = build_tables.load_madar_job(RAW, "M2")
    assert [i["name"] for i in invs] == ["attr_b0", "attr_p1", "thr_combo", "thr_b0", "thr_p3", "thr_p1",
                                         "thr_b2", "thr_p4"]
    assert [i["group"] for i in invs] == ["attribution"] * 2 + ["throughput"] * 6
    assert all(set(i) == {"name", "group", "variant", "args", "dir", "n_reps"} for i in invs)
    b0 = next(i for i in invs if i["name"] == "thr_b0")
    assert b0["variant"] == "b0" and b0["dir"] == "runs/thr_b0" and b0["n_reps"] == 3
    assert b0["args"] == ["--variant", "b0", "--mode", "throughput", "--cache", "warm", "--precision", "bf16",
                          "--updates", "200", "--warmup", "20", "--reps", "3", "--seed", "17"]
    a1 = next(i for i in invs if i["name"] == "attr_p1")
    assert (build_tables.arg_value(a1["args"], "--mode"), build_tables.arg_value(a1["args"], "--updates"),
            build_tables.arg_value(a1["args"], "--warmup"), build_tables.arg_value(a1["args"], "--reps")) == \
        ("attribution", "40", "10", "1")
    # members: names without the leading output/, same layout as the campaign tarballs
    assert not any(n.startswith("output/") for n in members)
    for i in invs:
        for r in range(i["n_reps"]):
            assert f"runs/{i['name']}/rep{r}.json" in members and f"runs/{i['name']}/rep{r}.csv" in members
        assert f"runs/{i['name']}/summary.json" in members and f"runs/{i['name']}.log" in members
    assert "runs/thr_b0/rep3.json" not in members
    meta = json.loads(members["runs/thr_b0/rep0.json"].decode("utf-8"))["metadata"]
    assert meta["gpu_name"] == "NVIDIA H200" and meta["variant"] == "b0"


def test_load_madar_job_m1_and_errors(tmp_path):
    invs, members = build_tables.load_madar_job(RAW, "M1")
    assert [(i["name"], i["group"], i["dir"]) for i in invs] == [("tier_b0", "tier", "tier_b0"),
                                                                 ("tier_b0_port", "tier", "tier_b0_port")]
    assert build_tables.arg_value(invs[0]["args"], "--precision") == "fp32det"
    assert "--noise-chunk" not in invs[0]["args"]
    assert build_tables.arg_value(invs[1]["args"], "--noise-chunk") == "8192"
    for n in ("h200.json", "port_h200.json", "rng_h200.json", "rng_edges_h200.json", "tier_b0/rep0.json",
              "tier_b0_port/rep1.json"):
        assert n in members
    assert not any(n.startswith("output/") for n in members)
    with pytest.raises(SystemExit):                       # no tarball under this raw dir
        build_tables.load_madar_job(tmp_path, "M2")


def test_j7_rows_in_throughput_tables(built):
    out, _ = built
    summ = [r for r in read_table(out, "throughput_summary.csv") if r["job"] == "J7"]
    assert [r["invocation"] for r in summ] == ["attr_b0", "attr_b0_port", "thr_b0", "thr_b0_port", "thr_combo",
                                               "thr_combo_port"]
    assert all(r["speedup_vs_b0"] == "" for r in summ)
    assert {r["gpu_name"] for r in summ} == {"NVIDIA GeForce RTX 4090"}
    cs = json.loads((RAW / "rtx4090" / "c1-J7" / "campaign_summary.json").read_text(encoding="utf-8"))
    want = {i["name"]: i["result"]["p50_median_across_reps_s"] for i in cs["invocations"]
            if i["group"] == "throughput"}
    assert len(want) == 4
    for r in summ:
        if r["invocation"] in want:
            assert float(r["p50_s"]) == want[r["invocation"]] and r["n_reps"] == "3"
    upd = {(u["job"], u["invocation"]) for u in read_table(out, "per_update.csv")}
    assert {i for j, i in upd if j == "J7"} == {r["invocation"] for r in summ}


def test_tiers(built):
    out, _ = built
    rows = read_table(out, "tiers.csv")
    assert len(rows) == 11
    assert {r["variant"] for r in rows if r["tier"] == "T3"} == {"p1f32", "combo32"}
    assert all(r["tier"] == "T1" for r in rows if r["variant"] not in ("p1f32", "combo32"))


def test_tiers_portable(built):
    out, _ = built
    rows = read_table(out, "tiers_portable.csv")
    assert [r["variant"] for r in rows] == [r["variant"] for r in read_table(out, "tiers.csv")]
    assert len(rows) == 11
    assert {r["variant"] for r in rows if r["tier"] == "T3"} == {"p1f32", "combo32"}
    assert all(r["tier"] == "T1" for r in rows if r["variant"] not in ("p1f32", "combo32"))
    assert all(r["n_samples"] == "96" and r["deterministic"] == "True" for r in rows)


def test_portable_cost(built):
    out, _ = built
    rows = {r["variant"]: r for r in read_table(out, "portable_cost.csv")}
    assert list(rows) == ["b0", "combo"]
    summ = {r["invocation"]: r for r in read_table(out, "throughput_summary.csv") if r["job"] == "J7"}
    for v, r in rows.items():
        a, b = float(summ[f"thr_{v}"]["p50_s"]), float(summ[f"thr_{v}_port"]["p50_s"])
        assert float(r["p50_b0_recipe_s"]) == a and float(r["p50_portable_s"]) == b
        assert float(r["delta_ms"]) == (b - a) * 1000.0
        assert float(r["ratio_portable_over_b0"]) == b / a
        assert abs(float(r["delta_ms"])) < 5


def test_attribution_portable(built):
    out, _ = built
    rows = read_table(out, "attribution_portable.csv")
    assert [r["step"] for r in rows] == list(build_tables.STEPS) + ["sum"]
    for r in rows:
        assert float(r["delta_ms"]) == float(r["portable_ms"]) - float(r["b0_ms"])
    steps = rows[:-1]
    assert float(rows[-1]["b0_ms"]) == sum(float(r["b0_ms"]) for r in steps)
    assert float(rows[-1]["portable_ms"]) == sum(float(r["portable_ms"]) for r in steps)
    aug = next(r for r in rows if r["step"] == "augment")
    assert float(aug["portable_ms"]) > float(aug["b0_ms"])
    # J7 attribution runs do not leak into the J1 attribution table
    assert {r["variant"] for r in read_table(out, "attribution_steps.csv")} == {"b0", "b1", "b3", "p1", "p4"}


def test_e2e_identical(built):
    out, _ = built
    (row,) = read_table(out, "e2e.csv")
    assert row["verdict"] == "IDENTICAL"
    assert row["chained_digests_equal"] == "True"
    assert row["n_loss_updates_differ"] == "0" and row["n_loss_updates"] == "2000"
    assert row["n_samples_ref"] == row["n_samples_cand"] == "16000"
    assert row["final_loss_ref"] == row["final_loss_cand"]
    assert [row[k] for k in ("weights_equal_model", "weights_equal_optimizer", "weights_equal_combined")] == ["True"] * 3
    assert (row["ref_variant"], row["cand_variant"]) == ("b0", "combo")
    assert float(row["ref_p50_s"]) > 0 and float(row["cand_p50_s"]) > 0


def test_cross_device_tables(built):
    out, _ = built
    stages = {r["stage"]: r for r in read_table(out, "xdevice_stages.csv")}
    assert list(stages) == ["roi_hu", "world64", "grid32", "valid", "hu_resampled", "lesion_w64", "hu_lesion",
                            "noise", "view_hu", "input", "target"]
    assert all(int(r["differ"]) <= int(r["entries"]) for r in stages.values())
    synth = read_table(out, "xdevice_synthetic.csv")
    assert synth and {r["same"] for r in synth} <= {"True", "False"}
    sweep = read_table(out, "rng_sweep.csv")
    assert {r["source"] for r in sweep} == {"gpu_randn", "cpu_randn", "np_normal"}
    assert {r["seed"] for r in sweep} == {"0", "17", str(2 ** 40 + 7)}
    assert len({int(r["n"]) for r in sweep}) == 14
    dev = {r["device"]: r for r in read_table(out, "rng_devices.csv")}
    assert (dev["rtx3060"]["sm_count"], dev["rtx4090"]["sm_count"]) == ("30", "128")
    assert dev["rtx3060"]["max_threads_per_sm"] == dev["rtx4090"]["max_threads_per_sm"] == "1536"


def test_xdevice_pairs(built):
    out, _ = built
    rows = read_table(out, "xdevice_pairs.csv")
    assert list(rows[0]) == ["recipe", "gpu_a", "gpu_b", "stage", "entries", "differ"]
    pairs = [("rtx4090", "rtx3060"), ("h200", "rtx4090"), ("h200", "rtx3060")]
    assert [(r["recipe"], r["gpu_a"], r["gpu_b"]) for r in rows[::11]] == \
        [(rc, a, b) for rc in ("b0", "portable") for a, b in pairs]
    assert [r["stage"] for r in rows[:11]] == list(build_tables.xdevice_diff.STAGES)
    differ = {(r["recipe"], r["gpu_a"], r["gpu_b"]): sorted(x["stage"] for x in rows
                                                            if (x["recipe"], x["gpu_a"], x["gpu_b"]) ==
                                                            (r["recipe"], r["gpu_a"], r["gpu_b"]) and x["differ"] != "0")
              for r in rows}
    only_lesion = ["lesion_w64"]
    with_3060 = sorted(["lesion_w64", "noise", "view_hu", "input"])
    assert differ[("b0", "h200", "rtx4090")] == only_lesion
    assert differ[("portable", "h200", "rtx4090")] == only_lesion
    assert differ[("portable", "h200", "rtx3060")] == only_lesion
    assert differ[("portable", "rtx4090", "rtx3060")] == only_lesion
    assert differ[("b0", "h200", "rtx3060")] == with_3060
    assert differ[("b0", "rtx4090", "rtx3060")] == with_3060
    for r in rows:
        assert int(r["differ"]) <= int(r["entries"]) and int(r["entries"]) > 0
    # the 4090 / 3060 rows are the existing stage tables
    old = read_table(out, "xdevice_stages.csv")
    new = [r for r in rows if (r["recipe"], r["gpu_a"], r["gpu_b"]) == ("b0", "rtx4090", "rtx3060")]
    assert [(r["stage"], r["entries"], r["differ"]) for r in new] == [(r["stage"], r["entries"], r["differ"]) for r in old]
    old = read_table(out, "xdevice_portable_stages.csv")
    new = [r for r in rows if (r["recipe"], r["gpu_a"], r["gpu_b"]) == ("portable", "rtx4090", "rtx3060")]
    assert [(r["stage"], r["entries"], r["differ"]) for r in new] == [(r["stage"], r["entries"], r["differ"]) for r in old]


def test_rng_pairs_and_devices(built):
    out, _ = built
    rows = read_table(out, "rng_pairs.csv")
    assert list(rows[0]) == ["pair", "source", "seed", "n", "equal", "sweep"]
    assert [r["pair"] for r in rows[::243]] == ["rtx4090-rtx3060", "h200-rtx4090", "h200-rtx3060"]
    assert len(rows) == 3 * (3 * 3 * 14 + 3 * 3 * 13)

    def edge(pair, sweep):
        pts = [(int(r["n"]), r["equal"] == "True") for r in rows
               if r["pair"] == pair and r["sweep"] == sweep and r["source"] == "gpu_randn"]
        eq, ne = [n for n, e in pts if e], [n for n, e in pts if not e]
        assert max(eq) < min(ne)                          # the GPU generator flips exactly once
        return max(eq), min(ne)
    assert edge("h200-rtx4090", "edges") == (196608, 196609)
    assert edge("h200-rtx3060", "edges") == (46080, 46081)
    assert edge("rtx4090-rtx3060", "edges") == (46080, 46081)
    for seed in {r["seed"] for r in rows}:               # every seed behaves alike
        for pair, want in (("h200-rtx4090", (196608, 196609)), ("h200-rtx3060", (46080, 46081))):
            pts = [(int(r["n"]), r["equal"] == "True") for r in rows if r["pair"] == pair and r["sweep"] == "edges"
                   and r["source"] == "gpu_randn" and r["seed"] == seed]
            assert (max(n for n, e in pts if e), min(n for n, e in pts if not e)) == want
    # the 4090-3060 pair reproduces the existing sweep and edge tables
    for sweep, name in (("default", "rng_sweep.csv"), ("edges", "rng_edges.csv")):
        old = [(r["source"], r["seed"], r["n"], r["equal"]) for r in read_table(out, name)]
        new = [(r["source"], r["seed"], r["n"], r["equal"]) for r in rows
               if r["pair"] == "rtx4090-rtx3060" and r["sweep"] == sweep]
        assert new == old
    # the CPU generator of the same numpy agrees between the two Linux machines
    assert all(r["equal"] == "True" for r in rows if r["pair"] == "h200-rtx4090" and r["source"] == "cpu_randn")
    dev = {r["device"]: r for r in read_table(out, "rng_devices.csv")}
    assert list(dev) == ["rtx3060", "rtx4090", "h200"]
    assert (dev["h200"]["gpu"], dev["h200"]["cc"], dev["h200"]["sm_count"], dev["h200"]["max_threads_per_sm"]) == \
        ("NVIDIA H200", "9.0", "132", "2048")


def test_xdevice_portable_stages(built):
    out, _ = built
    stages = {r["stage"]: r for r in read_table(out, "xdevice_portable_stages.csv")}
    assert list(stages) == list(build_tables.xdevice_diff.STAGES)
    for st in ("noise", "view_hu", "input", "target"):
        assert stages[st]["differ"] == "0" and int(stages[st]["entries"]) > 0, st
    # CPU libm float64 (Windows vs Linux) differs; the float32 cast absorbs it
    assert (stages["lesion_w64"]["differ"], stages["lesion_w64"]["entries"]) == ("16", "16")
    assert all(int(r["differ"]) <= int(r["entries"]) for r in stages.values())


def test_xgpu_tiers(built):
    out, _ = built
    allrows = read_table(out, "xgpu_tiers.csv")
    assert [(r["recipe"], r["ref_gpu"].replace("NVIDIA ", "").replace("GeForce ", ""),
             r["cand_gpu"].replace("NVIDIA ", "").replace("GeForce ", "")) for r in allrows] == [
        ("b0", "RTX 4090", "RTX 3060 Laptop GPU"), ("portable", "RTX 4090", "RTX 3060 Laptop GPU"),
        ("b0", "RTX 4090", "H200"), ("portable", "RTX 4090", "H200"),
        ("b0", "H200", "RTX 3060 Laptop GPU"), ("portable", "H200", "RTX 3060 Laptop GPU")]
    assert all(r["n_samples"] == "96" and r["cand_deterministic"] == "True" for r in allrows)
    rows = allrows[:2]
    assert all(r["ref_gpu"] == "NVIDIA GeForce RTX 4090" and r["cand_gpu"] == "NVIDIA GeForce RTX 3060 Laptop GPU"
               for r in rows)
    b0, port = rows
    assert b0["tier"] == "T3"
    assert (b0["logical_equal"], b0["input_equal"], b0["target_equal"]) == ("True", "False", "True")
    assert (b0["n_diff_logical"], b0["n_diff_input"], b0["n_diff_target"]) == ("0", "96", "0")
    assert port["tier"] == "T1"
    assert (port["logical_equal"], port["input_equal"], port["target_equal"]) == ("True",) * 3
    assert (port["n_diff_logical"], port["n_diff_input"], port["n_diff_target"]) == ("0", "0", "0")
    # H200 rows: B0 recipe T1 against the 4090 and T3 (input differs) against the 3060; portable recipe T1 for both
    h_4090_b0, h_4090_port, h_3060_b0, h_3060_port = allrows[2:]
    assert h_4090_b0["tier"] == "T1" and h_4090_port["tier"] == "T1"
    for r in (h_4090_b0, h_4090_port, h_3060_port):
        assert (r["logical_equal"], r["input_equal"], r["target_equal"]) == ("True",) * 3
        assert (r["n_diff_logical"], r["n_diff_input"], r["n_diff_target"]) == ("0", "0", "0")
    assert h_3060_port["tier"] == "T1"
    assert h_3060_b0["tier"] == "T3"
    assert (h_3060_b0["logical_equal"], h_3060_b0["input_equal"], h_3060_b0["target_equal"]) == \
        ("True", "False", "True")
    assert (h_3060_b0["n_diff_logical"], h_3060_b0["n_diff_input"], h_3060_b0["n_diff_target"]) == ("0", "96", "0")


def test_xgpu_tiers_leaves_nothing_behind(tmp_path, monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    jobs = {j: build_tables.load_job(RAW, j) for j in ("J1", "J7")}
    assert len(build_tables.xgpu_tier_rows(RAW, jobs)) == 2            # without the H200 job: the 4090 / 3060 rows
    invs, members = build_tables.load_madar_job(RAW, "M1")
    jobs["M1"] = ({"job": "M1", "invocations": invs}, members)
    assert len(build_tables.xgpu_tier_rows(RAW, jobs)) == 6
    assert list(tmp_path.iterdir()) == []


def test_build_is_deterministic(built, tmp_path):
    out, _ = built
    build_tables.build(RAW, tmp_path)
    names = sorted(p.name for p in out.iterdir())
    for new in ("tiers_portable.csv", "portable_cost.csv", "attribution_portable.csv",
                "xdevice_portable_stages.csv", "xgpu_tiers.csv", "attribution_steps_h200.csv", "xdevice_pairs.csv",
                "rng_pairs.csv"):
        assert new in names
    assert names == sorted(p.name for p in tmp_path.iterdir())
    for n in names:
        assert (out / n).read_bytes() == (tmp_path / n).read_bytes(), n


# ---------------------------------------------------------------- profiler traces
def _synthetic_trace():
    def kern(stream, ts, dur):
        return {"ph": "X", "cat": "kernel", "name": "k", "pid": 0, "tid": stream, "ts": ts, "dur": dur,
                "args": {"stream": stream}}
    ev = [{"ph": "M", "name": "process_name", "pid": 0, "args": {"name": "GPU 0"}},
          {"ph": "X", "cat": "user_annotation", "name": "update:10", "pid": 1, "tid": 1, "ts": 1000.0, "dur": 2000.0},
          {"ph": "X", "cat": "user_annotation", "name": "update:11", "pid": 1, "tid": 1, "ts": 3000.0, "dur": 1000.0},
          {"ph": "X", "cat": "user_annotation", "name": "step:grid", "pid": 1, "tid": 1, "ts": 1000.0, "dur": 5.0},
          {"ph": "X", "cat": "gpu_user_annotation", "name": "update:10", "pid": 0, "tid": 7, "ts": 1000.0, "dur": 1.0},
          {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 1000.0, "dur": 1.0},
          kern(7, 1000.0, 500.0), kern(7, 1600.0, 400.0), kern(7, 3000.0, 600.0),     # stream 7: 3 kernels, 1500 us
          kern(9, 1200.0, 600.0), kern(9, 3500.0, 100.0),                              # stream 9: 2 kernels, 700 us
          kern(7, 500.0, 50.0), kern(9, 4500.0, 50.0),                                 # outside the window
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy", "pid": 0, "tid": 9, "ts": 1000.0, "dur": 900.0,
           "args": {"stream": 9}}]
    return {"traceEvents": ev}


def test_trace_stream_stats_synthetic():
    st = build_tables.trace_stream_stats(_synthetic_trace())
    assert st["updates"] == {10: 2000.0, 11: 1000.0}
    assert st["streams"] == {7: {"kernels": 3, "busy_us": 1500.0, "memcpys": 0, "memcpy_busy_us": 0.0},
                             9: {"kernels": 2, "busy_us": 700.0, "memcpys": 1, "memcpy_busy_us": 900.0}}
    assert st["sum_busy_us"] == 2200.0
    # union: stream 7 [1000,1500] [1600,2000] [3000,3600]; stream 9 [1200,1800] [3500,3600]
    #   -> [1000,2000] [3000,3600] = 1600 us
    assert st["union_busy_us"] == 1600.0 and st["overlap_us"] == 600.0
    with pytest.raises(ValueError):
        build_tables.trace_stream_stats({"traceEvents": []})


def test_union_us():
    assert build_tables._union_us([]) == 0.0
    assert build_tables._union_us([(0, 5), (3, 8), (10, 12), (11, 11.5)]) == 10.0


def test_trace_stream_rows_from_gz(tmp_path):
    for v in build_tables.TRACE_VARIANTS:
        d = tmp_path / "rtx3060" / "traces" / v
        d.mkdir(parents=True)
        with gzip.open(d / "rep0_trace.json.gz", "wt", encoding="utf-8") as f:
            json.dump(_synthetic_trace(), f)
    rows = build_tables.trace_stream_rows(tmp_path)
    assert [(r["variant"], r["stream"]) for r in rows] == [("b0", 7), ("b0", 9), ("combo", 7), ("combo", 9)]
    r = rows[0]
    assert r["n_updates"] == 2 and r["kernels_per_update"] == 1.5 and r["kernel_busy_ms_per_update"] == 0.75
    assert r["variant_sum_busy_ms_per_update"] == 1.1 and r["variant_union_busy_ms_per_update"] == 0.8
    assert r["variant_overlap_ms_per_update"] == pytest.approx(0.3) and r["variant_update_wall_ms"] == 1.5
    assert rows[1]["memcpys_per_update"] == 0.5 and rows[1]["memcpy_busy_ms_per_update"] == 0.45
