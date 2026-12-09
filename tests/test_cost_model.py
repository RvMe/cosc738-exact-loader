"""scripts/cost_model.py: the overlap formula, the variant mapping, and the build on the committed results.
No GPU needed."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import cost_model as cm  # noqa: E402

RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"
T = {"C": 170.0, "P": 190.0, "H": 37.0, "U": 7.0}


def test_predict_limits_and_inverse():
    S, O = 100.0, [60.0, 30.0]
    assert cm.predict(S, O, 0.0) == 100.0                    # perfect overlap: the bottleneck
    assert cm.predict(S, O, 1.0) == pytest.approx(190.0)     # no overlap: the serial sum
    assert cm.predict(50.0, [80.0], 0.25) == pytest.approx(80.0 + 0.25 * 50.0)
    for b in (0.0, 0.159, 0.5, 1.0):
        assert cm.fit_beta(S, O, cm.predict(S, O, b)) == pytest.approx(b)
    assert cm.predict(42.0, [], 0.7) == 42.0                 # serial configuration: beta plays no role
    with pytest.raises(ValueError):
        cm.fit_beta(42.0, [], 50.0)


def test_items_mapping():
    C, P, H, U = T["C"], T["P"], T["H"], T["U"]
    for v in ("b0", "b1", "b3", "b3fma", "p1", "p1f32"):
        assert cm.items(v, T) == (C + P + U, [])
    assert cm.items("p4", T) == (C + P - H + U, [H])
    assert cm.items("p3", T) == (C, [P + U])
    for v in ("combo", "combo32"):
        assert cm.items(v, T) == (C, [P - H + U, H])
    S, O = cm.items("b2", T, 4)
    assert S == C and len(O) == 4 and sum(O) == pytest.approx(P + U)
    assert cm.items("b2", T, None)[1] == O                   # default 4 threads
    assert len(cm.items("b2", T, 2.0)[1]) == 2
    with pytest.raises(KeyError):
        cm.items("nope", T)
    s = cm.scaled({**T, "variant": "b0", "n_updates": 40}, 0.5)
    assert s["C"] == 85.0 and s["U"] == 3.5 and s["n_updates"] == 40 and s["variant"] == "b0"


def test_terms_from_rows():
    def row(wall, **steps):
        r = {k: 0.0 for k in cm.STEPS}
        r.update(steps)
        return {**{k: str(v) for k, v in r.items()}, "wall_s": str(wall)}
    rows = [row(0.300, fwd_bwd=0.15, optim=0.01, grid=0.08, hash=0.03),
            row(0.320, fwd_bwd=0.16, optim=0.01, grid=0.09, hash=0.04),
            row(0.310, fwd_bwd=0.17, optim=0.01, grid=0.07, hash=0.05)]
    t = cm.terms_from_rows(rows)
    assert t["n_updates"] == 3
    assert t["C"] == pytest.approx(170.0) and t["P"] == pytest.approx(120.0) and t["H"] == pytest.approx(40.0)
    assert t["wall"] == pytest.approx(310.0) and t["U"] == pytest.approx(20.0)   # walls minus step sums: 30, 20, 10
    with pytest.raises(ValueError):
        cm.terms_from_rows([])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("cost_model")
    return out, cm.build(RAW, TABLES, out)


def read(p: Path) -> list:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_build_on_committed_results(built):
    out, res = built
    rows = read(out / "cost_model.csv")
    summary = [r for r in read(TABLES / "throughput_summary.csv") if r["mode"] == "throughput"]
    assert {(r["job"], r["invocation"]) for r in rows} == {(r["job"], r["invocation"]) for r in summary}
    cal = [r for r in rows if r["role"] == "calibration"]
    assert [(r["job"], r["invocation"]) for r in cal] == [cm.CALIBRATION]
    assert abs(float(cal[0]["error_ms"])) < 1e-9
    for r in rows:                                          # columns are internally consistent
        S = float(r["S_ms"])
        O = [float(x) for x in r["O_ms"].split(";")] if r["O_ms"] else []
        assert float(r["predicted_ms"]) == pytest.approx(cm.predict(S, O, res["info"]["beta"]))
        assert float(r["error_ms"]) == pytest.approx(float(r["predicted_ms"]) - float(r["measured_ms"]))
    info = json.loads((out / "cost_model.json").read_text(encoding="utf-8"))
    assert 0.0 < info["beta"] < 1.0
    roles = [r["role"] for r in rows]
    assert set(roles) == {"calibration", "prediction", cm.CROSS}
    assert info["n_predictions"] == roles.count("prediction")
    assert all(r["gpu"] == cm.GPU_4090 for r in rows if r["role"] != cm.CROSS)
    a = info["amdahl"]
    assert a["bound_speedup"] == pytest.approx(a["b0_measured_ms"] / a["C_ms"])
    assert 0.0 < a["combo_fraction_of_bound"] <= 1.0
    terms = read(out / "cost_model_terms.csv")
    assert {(t["job"], t["invocation"]) for t in terms} == {
        ("J1", "attr_b0"), ("J1", "attr_b1"), ("J1", "attr_b3"), ("J1", "attr_p1"), ("J1", "attr_p4"),
        ("J7", "attr_b0"), ("J7", "attr_b0_port"), ("M2", "attr_b0"), ("M2", "attr_p1")}
    assert {t["gpu"] for t in terms if t["job"] == "M2"} == {cm.GPU_H200}
    for t in terms:                                         # attribution wall == C + P + U (medians, ~1%)
        s = float(t["C_ms"]) + float(t["P_ms"]) + float(t["U_ms"])
        assert s == pytest.approx(float(t["wall_ms"]), rel=0.01)


def test_h200_cross_gpu_rows(built):
    out, res = built
    rows = read(out / "cost_model.csv")
    cross = [r for r in rows if r["role"] == cm.CROSS]
    m2 = [r for r in read(TABLES / "throughput_summary.csv") if r["job"] == "M2" and r["mode"] == "throughput"]
    assert {r["invocation"] for r in cross} == {r["invocation"] for r in m2} and len(cross) == 6
    for r in cross:                                         # H200 terms, beta from the RTX 4090
        assert r["gpu"] == cm.GPU_H200 and r["terms_from"].startswith("M2/")
    h = res["info"]["h200"]
    assert h["n"] == 6 and h["beta_refitted"] is False
    assert sorted(h["order_measured"]) == sorted(h["order_predicted"])
    assert h["amdahl"]["bound_speedup"] == pytest.approx(h["amdahl"]["b0_measured_ms"] / h["amdahl"]["C_ms"])


def test_committed_tables_are_current(built):
    out, _ = built
    for name in ("cost_model.csv", "cost_model_terms.csv", "cost_model_beta.csv", "cost_model.json"):
        committed = TABLES / name
        assert committed.exists(), f"{name}: run scripts/cost_model.py"
        assert (out / name).read_bytes() == committed.read_bytes(), f"{name} is stale: run scripts/cost_model.py"
