"""Bench additions (host load, --weights-digest, --micro-batch, --samples-per-window), the campaign
runner and the end-to-end comparison."""
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lab"))

from exactload import recipe  # noqa: E402
from exactload.config import (apply_run_overrides, config_hash, effective_micro_batch,  # noqa: E402
                              effective_samples_per_window, lesion_path_range)
from exactload.loaders import build_loader, get_loader_class  # noqa: E402
from exactload.loaders.options import LoaderOptions  # noqa: E402
from exactload.provenance import chain_all, digest_logical  # noqa: E402
from exactload.schedule import Schedule  # noqa: E402
from exactload.timing import StepTimer  # noqa: E402
from exactload.windows import WindowIndex, load_window_file  # noqa: E402

# chained logical digest of plan_sample over 24 fake windows x 4 updates at seed 17, recorded from the
# code before the --samples-per-window change: the default recipe (S = 64) must not move.
GOLDEN_LOGICAL_S64 = "72800de9050892c06dbe869491fbbaab3c2dbcf376d6edfcbf132e83005a8210"


def _logical_chain(cfg, n_updates=4):
    ids = [f"w{i:03d}" for i in range(24)]
    sched = Schedule(ids, 17, n_updates)
    dig = []
    for u in range(n_updates):
        for spec in sched.update(u):
            dig.append({"logical": digest_logical(recipe.plan_sample(spec, cfg)), "input": "00" * 32,
                        "target": "00" * 32})
    return chain_all(dig)["logical"]


# --------------------------------------------------------------------------
# overrides (pure Python)
# --------------------------------------------------------------------------
def test_override_validation_and_effective_values(cfg):
    c = copy.deepcopy(cfg)
    assert effective_samples_per_window(c) == 64 and effective_micro_batch(c) == 2
    assert lesion_path_range(c) == (8, 56)
    apply_run_overrides(c, samples_per_window=32, micro_batch=4)
    assert effective_samples_per_window(c) == 32 and effective_micro_batch(c) == 4
    assert lesion_path_range(c) == (4, 28)
    assert config_hash(c) == config_hash(cfg)          # overrides do not change the base config hash
    for bad in (0, 12, 128, 7):
        with pytest.raises(ValueError):
            apply_run_overrides(copy.deepcopy(cfg), samples_per_window=bad)
    for bad in (0, 3, 16, -1):
        with pytest.raises(ValueError):
            apply_run_overrides(copy.deepcopy(cfg), micro_batch=bad)
    for ok in (1, 2, 4, 8):
        assert effective_micro_batch(apply_run_overrides(copy.deepcopy(cfg), micro_batch=ok)) == ok
    c64 = apply_run_overrides(copy.deepcopy(cfg), samples_per_window=64)
    assert lesion_path_range(c64) == (8, 56)


def test_default_plan_stream_unchanged_s64(cfg):
    base = _logical_chain(cfg)
    assert base == _logical_chain(apply_run_overrides(copy.deepcopy(cfg), samples_per_window=64))
    assert base == GOLDEN_LOGICAL_S64


def test_lesion_blob_positions_follow_s(cfg):
    ids = [f"w{i:03d}" for i in range(24)]
    sched = Schedule(ids, 17, 10)
    for s_val in (16, 32, 64):
        c = apply_run_overrides(copy.deepcopy(cfg), samples_per_window=s_val)
        lo, hi = s_val // 8, 7 * s_val // 8
        seen = []
        for u in range(10):
            for spec in sched.update(u):
                les = recipe.plan_sample(spec, c)["lesion"]
                if les:
                    seen += [b["s"] for b in les["blobs"]]
        assert seen and lo <= min(seen) and max(seen) < hi


# --------------------------------------------------------------------------
# weights digest
# --------------------------------------------------------------------------
def test_tensors_digest_properties():
    from exactload.train import tensors_digest
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    base = tensors_digest([("w", a), ("b", torch.ones(3, dtype=torch.bfloat16))])
    assert base == tensors_digest([("w", a.clone()), ("b", torch.ones(3, dtype=torch.bfloat16))])
    a2 = a.clone()
    a2[1, 2] = torch.nextafter(a2[1, 2], torch.tensor(1e9))            # one ulp
    assert base != tensors_digest([("w", a2), ("b", torch.ones(3, dtype=torch.bfloat16))])
    assert base != tensors_digest([("w", a.reshape(3, 2)), ("b", torch.ones(3, dtype=torch.bfloat16))])
    assert tensors_digest([("s", torch.tensor(3.0))]) != tensors_digest([("s", torch.tensor(4.0))])


@pytest.fixture(scope="module")
def synth_index(synth_dir):
    return WindowIndex.load(synth_dir)


def _train_digests(cfg, idx, device, seed=17, n_updates=2, mb=None):
    from exactload.train import Trainer, set_precision_mode
    c = copy.deepcopy(cfg)
    apply_run_overrides(c, micro_batch=mb)
    sched = Schedule(idx.window_ids(), seed, n_updates)
    loader = get_loader_class("b0")(c, idx, sched, device, StepTimer(False), "warm")
    tr = Trainer(c, "fp32det", device, seed)
    prev = torch.are_deterministic_algorithms_enabled()
    flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32,
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark)
    set_precision_mode(c, "fp32det")
    try:
        for u in range(n_updates):
            loss = tr.update(loader.get_update(u))
        assert torch.isfinite(loss).all()
        return tr.state_digests(), tr
    finally:
        torch.use_deterministic_algorithms(prev)
        (torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32,
         torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark) = flags


def test_trainer_state_digests_reproducible(cfg, synth_index, cuda_device):
    d1, tr = _train_digests(cfg, synth_index, cuda_device)
    d2, _ = _train_digests(cfg, synth_index, cuda_device)
    assert d1 == d2 and set(d1) == {"model", "optimizer", "combined"}
    assert all(len(v) == 64 for v in d1.values())
    assert tr.mb == 2
    d3, _ = _train_digests(cfg, synth_index, cuda_device, seed=18)
    assert d3["model"] != d1["model"] and d3["optimizer"] != d1["optimizer"]


def test_micro_batch_override_sets_accumulation(cfg, synth_index, cuda_device):
    d, tr = _train_digests(cfg, synth_index, cuda_device, n_updates=1, mb=1)
    assert tr.mb == 1 and d["model"]


# --------------------------------------------------------------------------
# samples-per-window (GPU)
# --------------------------------------------------------------------------
def _digests(name, c, idx, device, n_updates=2, cache_dir=None):
    sched = Schedule(idx.window_ids(), 17, n_updates)
    loader = get_loader_class(name)(c, idx, sched, device, StepTimer(False), "warm", cache_dir=cache_dir)
    loader.prepare()
    shapes = []
    try:
        for u in range(n_updates):
            b = loader.get_update(u)
            shapes.append((tuple(b.inputs.shape), tuple(b.targets.shape)))
        loader.finalize()
        torch.cuda.synchronize()
        return loader.chained_digests(), loader.sample_digests(), shapes
    finally:
        loader.close()


def test_s64_bit_identical_and_s32_consistent(cfg, synth_index, cuda_device, tmp_path):
    c64 = apply_run_overrides(copy.deepcopy(cfg), samples_per_window=64)
    ref = _digests("b0", cfg, synth_index, cuda_device)
    assert _digests("b0", c64, synth_index, cuda_device)[:2] == ref[:2]            # S=64 override: no change
    assert ref[2][0] == ((8, 4, 4, 64, 40, 40), (8, 4, 64, 40, 40))

    c32 = apply_run_overrides(copy.deepcopy(cfg), samples_per_window=32)
    b0_32 = _digests("b0", c32, synth_index, cuda_device)
    assert b0_32[2][0] == ((8, 4, 4, 32, 40, 40), (8, 4, 32, 40, 40))
    assert b0_32[0]["input"] != ref[0]["input"] and b0_32[0]["logical"] != ref[0]["logical"]
    # the other grid backends and the HU cache follow S exactly (same T1 relation as at S = 64)
    for name in ("p3", "p4"):
        assert _digests(name, c32, synth_index, cuda_device)[:2] == b0_32[:2]
    p1 = _digests("p1", c32, synth_index, cuda_device)
    assert p1[0]["logical"] == b0_32[0]["logical"] and p1[2][0][0][3] == 32
    from exactload.cache_build import build_cache
    build_cache(synth_index, tmp_path / "hu", cfg, cuda_device)
    b1 = _digests("b1", c32, synth_index, cuda_device, cache_dir=str(tmp_path / "hu"))
    assert b1[:2] == b0_32[:2]


def test_load_window_trim(synth_index):
    w = load_window_file(synth_index.path(0), n_samples=32)
    full = load_window_file(synth_index.path(0))
    assert w["centers"].shape == (32, 3) and np.array_equal(w["centers"], full["centers"][:32])
    assert load_window_file(synth_index.path(0), n_samples=64)["centers"].shape == (64, 3)


# --------------------------------------------------------------------------
# bench CLI: metadata, host load, weights digest
# --------------------------------------------------------------------------
def _bench(args, tmp, name):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    out = tmp / name
    r = subprocess.run([sys.executable, "-m", "exactload.bench", *args, "--out", str(out)], env=env,
                       capture_output=True, text=True)
    return r, out


def test_bench_cli_new_options(synth_dir, tmp_path, cuda_device):
    common = ["--variant", "b0", "--windows", str(synth_dir), "--updates", "2", "--warmup", "1",
              "--reps", "2", "--precision", "fp32det", "--weights-digest", "--micro-batch", "1",
              "--samples-per-window", "32"]
    r, out = _bench(common, tmp_path, "a")
    assert r.returncode == 0, r.stdout + r.stderr
    reps = [json.load(open(out / f"rep{i}.json")) for i in range(2)]
    for rep in reps:
        md = rep["metadata"]
        assert md["micro_batch"] == 1 and md["accumulation_steps"] == 8 and md["effective_batch_samples"] == 8
        assert md["samples_per_window"] == 32 and md["weights_digest_requested"] is True
        hl = md["host_load"]
        assert set(hl) == {"start", "end"}
        for k in ("start", "end"):
            assert "loadavg" in hl[k] and "cpu_percent" in hl[k] and hl[k]["utc_time"]
            if hasattr(os, "getloadavg"):
                assert len(hl[k]["loadavg"]) == 3
        assert set(md["weights_digest"]) == {"model", "optimizer", "combined"}
    assert reps[0]["metadata"]["weights_digest"] == reps[1]["metadata"]["weights_digest"]   # deterministic
    rows = list(csv.DictReader(open(out / "rep0.csv")))
    assert rows[0]["micro_batch"] == "1" and rows[0]["samples_per_window"] == "32"
    s = json.load(open(out / "summary.json"))
    assert s["micro_batch"] == 1 and len(s["weights_digest_per_rep"]) == 2 and len(s["host_load_per_rep"]) == 2

    # same run without --weights-digest: no digest, and the defaults are recorded
    r2, out2 = _bench(["--variant", "b0", "--windows", str(synth_dir), "--updates", "1", "--warmup", "0",
                       "--reps", "1", "--precision", "bf16"], tmp_path, "b")
    assert r2.returncode == 0, r2.stdout + r2.stderr
    md2 = json.load(open(out2 / "rep0.json"))["metadata"]
    assert md2["weights_digest"] is None and md2["micro_batch"] == 2 and md2["samples_per_window"] == 64
    assert md2["accumulation_steps"] == 4 and md2["config_hash"] == config_hash(__import__(
        "exactload.config", fromlist=["load_config"]).load_config())


def test_bench_rejects_invalid_sweep_values(synth_dir, tmp_path):
    from exactload import bench
    for extra in (["--samples-per-window", "12"], ["--micro-batch", "3"]):
        with pytest.raises(ValueError):
            bench.main(["--windows", str(synth_dir), "--out", str(tmp_path / "x"), *extra])


# --------------------------------------------------------------------------
# end-to-end comparison
# --------------------------------------------------------------------------
def _fake_run(d, variant, losses, w_model="m", w_opt="o", chain="c", with_weights=True, n=3):
    d.mkdir(parents=True, exist_ok=True)
    md = {"variant": variant, "seed": 17, "precision": "fp32det", "updates_measured": n, "updates_warmup": 0,
          "schedule_digest": "s", "config_hash": "h", "n_windows": 9, "micro_batch": 2, "samples_per_window": 64,
          "weights_digest": ({"model": w_model, "optimizer": w_opt,
                              "combined": hashlib.sha256((w_model + w_opt).encode()).hexdigest()}
                             if with_weights else None)}
    sd = [{"update": u, "slot": s, "window_id": "w", "logical": "l", "input": chain, "target": "t"}
          for u in range(n) for s in range(2)]
    json.dump({"metadata": md, "digests": {"logical": "l", "input": chain, "target": "t", "n_samples": len(sd)},
               "sample_digests": sd}, open(d / "rep0.json", "w"))
    with open(d / "rep0.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "update", "loss"])
        for u, loss in enumerate(losses):
            w.writerow([variant, u, repr(loss)])


def test_e2e_compare_verdicts(tmp_path):
    import e2e_compare
    L = [1.5, 1.25, 0.3333333333333333]
    _fake_run(tmp_path / "j5" / "runs" / "e2e_b0", "b0", L)
    _fake_run(tmp_path / "j6" / "e2e_combo", "combo", L)
    r = e2e_compare.compare_e2e(tmp_path / "j5", tmp_path / "j6")            # unpacked-outputs layout
    assert r["verdict"] == "IDENTICAL" and r["loss"]["n_differ"] == 0 and all(r["weights_equal"].values())
    assert e2e_compare.main(["--ref", str(tmp_path / "j5"), "--cand", str(tmp_path / "j6"),
                             "--json", str(tmp_path / "o.json")]) == 0
    _fake_run(tmp_path / "l", "combo", [1.5, 1.25, 0.3333333333333334])
    r = e2e_compare.compare_e2e(tmp_path / "j5", tmp_path / "l")
    assert r["verdict"] == "DIFFERENT" and r["loss"]["first_differing_update"] == 2
    _fake_run(tmp_path / "w", "combo", L, w_opt="o2")
    r = e2e_compare.compare_e2e(tmp_path / "j5", tmp_path / "w")
    assert r["verdict"] == "DIFFERENT" and r["weights_equal"] == {"model": True, "optimizer": False,
                                                                   "combined": False}
    _fake_run(tmp_path / "d", "combo", L, chain="x")
    assert e2e_compare.compare_e2e(tmp_path / "j5", tmp_path / "d")["verdict"] == "DIFFERENT"
    _fake_run(tmp_path / "n", "combo", L, with_weights=False)
    assert e2e_compare.compare_e2e(tmp_path / "j5", tmp_path / "n")["verdict"] == "INVALID"
    assert e2e_compare.main(["--ref", str(tmp_path / "j5"), "--cand", str(tmp_path / "nope")]) == 2


# --------------------------------------------------------------------------
# campaign runner
# --------------------------------------------------------------------------
def test_campaign_job_definitions():
    import campaign
    counts = {j: len(campaign.build_invocations(j, False)) for j in ("J1", "J2", "J3", "J4", "J5", "J6")}
    assert counts == {"J1": 16, "J2": 6, "J3": 5, "J4": 14, "J5": 1, "J6": 1}
    j1 = campaign.build_invocations("J1", False)
    assert [i["variant"] for i in j1[:11]] == campaign.PRESET_ORDER
    assert "--dump-samples" not in j1[0]["args"] and j1[0]["dump"] == 16
    a = " ".join(j1[0]["args"])
    assert "--precision fp32det" in a and "--updates 10" in a and "--warmup 2" in a and "--reps 2" in a
    assert "--mode attribution" in " ".join(j1[11]["args"]) and "--updates 40" in " ".join(j1[11]["args"])
    j5 = campaign.build_invocations("J5", False)[0]["args"]
    assert "--weights-digest" in j5 and "--updates" in j5 and j5[j5.index("--updates") + 1] == "2000"
    assert j5[j5.index("--warmup") + 1] == "0"
    # smoke scaling: /20, min 2, zero stays zero
    assert [campaign.scale(n, True) for n in (200, 120, 40, 20, 10, 2, 2000, 0)] == [10, 6, 2, 2, 2, 2, 100, 0]
    assert campaign.scale(200, False) == 200
    j4 = {i["name"]: i["args"] for i in campaign.build_invocations("J4", False)}
    assert "--cache" in j4["cold_b0"] and j4["cold_b0"][j4["cold_b0"].index("--cache") + 1] == "cold"
    assert j4["sweep_combo_spw32"][-2:] == ["--samples-per-window", "32"]
    assert j4["sweep_b2_threads8"][-2:] == ["--threads", "8"]


def test_campaign_runs_with_env_defaults(synth_dir, tmp_path, monkeypatch, cuda_device):
    """--out/--work default to $LAB_OUTPUT_DIR/$LAB_RUN_DIR; summary and tar are written."""
    import campaign
    inv = [campaign._inv("tier_b0", "b0", 2, 1, 2, False, precision="fp32det", group="tier", dump=4),
           campaign._inv("tier_p4", "p4", 2, 1, 2, False, precision="fp32det", group="tier", dump=4),
           campaign._inv("thr_b0", "b0", 1, 0, 1, False, group="throughput")]
    monkeypatch.setattr(campaign, "build_invocations", lambda job, smoke: inv)
    out, work = tmp_path / "out", tmp_path / "work"
    monkeypatch.setenv("LAB_OUTPUT_DIR", str(out))
    monkeypatch.setenv("LAB_RUN_DIR", str(work))
    rc = campaign.main(["--job", "J1", "--windows", str(synth_dir)])
    assert rc == 0
    s = json.load(open(out / "campaign_summary.json"))
    assert s["all_ok"] and s["finished"] and [i["exit_code"] for i in s["invocations"]] == [0, 0, 0]
    assert all(i["wall_s"] > 0 for i in s["invocations"]) and s["host"]["code"]["stage_id"]
    assert (out / "tier_table.json").exists() and (out / "tier_table.md").exists()
    tiers = {r["variant"]: r["tier"] for r in json.load(open(out / "tier_table.json"))}
    assert tiers == {"b0": "T1", "p4": "T1"}
    assert not (work / "dumps").exists()
    with tarfile.open(out / "campaign_outputs.tar.gz") as tf:
        names = tf.getnames()
    assert "campaign_summary.json" in names and any(n.startswith("runs/tier_p4/") for n in names)
    assert not any("dump" in Path(n).parts for n in names)
    assert "runs/thr_b0/summary.json" in names


def test_campaign_budget_skips_and_kills(synth_dir, tmp_path, monkeypatch, cuda_device):
    import campaign
    inv = [campaign._inv("thr_b0", "b0", 400, 0, 1, False), campaign._inv("thr_p4", "p4", 5, 0, 1, False)]
    monkeypatch.setattr(campaign, "build_invocations", lambda job, smoke: inv)
    monkeypatch.setattr(campaign, "RESERVE_S", 1.0)
    monkeypatch.setattr(campaign, "MIN_START_S", 5.0)
    out = tmp_path / "out"
    campaign.main(["--job", "J2", "--windows", str(synth_dir), "--out", str(out), "--work", str(tmp_path / "w"),
                   "--budget-s", "15"])         # first run is killed by the budget, second is skipped
    s = json.load(open(out / "campaign_summary.json"))
    assert s["invocations"][0]["timed_out"] is True and s["all_ok"] is False
    assert s["skipped"] == [{"name": "thr_p4", "reason": "budget_exhausted"}]
    assert (out / "campaign_outputs.tar.gz").exists()
