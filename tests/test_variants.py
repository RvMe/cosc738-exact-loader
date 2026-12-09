"""Loader variants: presets, option validation, exactness against B0, tier tool.

Real prepared windows are used when present (EXACTLOAD_WINDOWS; first 2 cases), otherwise the synthetic windows.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import WINDOWS_ROOT
from exactload import geometry as G
from exactload.loaders import PRESETS, LoaderOptions, build_loader, get_loader_class
from exactload.schedule import Schedule
from exactload.timing import StepTimer
from exactload.windows import WindowIndex, load_window_file

N_UPD = 3
EXACT_PRESETS = ["b1", "b2", "p3", "p4"]       # required to be T1 (digest-identical to b0)


@pytest.fixture(scope="module")
def windows(synth_dir):
    if (WINDOWS_ROOT / "windows.jsonl").exists():
        full = WindowIndex.load(WINDOWS_ROOT)
        cases = sorted({e.case for e in full.entries})[:2]
        return WindowIndex.load(WINDOWS_ROOT, cases=cases)
    return WindowIndex.load(synth_dir)


@pytest.fixture(scope="module", autouse=True)
def deterministic_torch():
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(prev)


@pytest.fixture(scope="module")
def hu_cache(windows, cfg, cuda_device, tmp_path_factory):
    from exactload.cache_build import build_cache
    d = tmp_path_factory.mktemp("hu_cache")
    rep = build_cache(windows, d, cfg, cuda_device)
    assert rep["n_files"] == len(windows) and rep["bytes"] > 0
    assert (d / "cache_report.json").exists()
    return d


def _omp_available():
    try:
        from exactload.omp_grid import OmpGrid
        OmpGrid()
        return True
    except Exception:
        return False


def _run(name, windows, cfg, device, cache_dir, n_updates=N_UPD, seed=17):
    sched = Schedule(windows.window_ids(), seed, n_updates)
    loader = get_loader_class(name)(cfg, windows, sched, device, StepTimer(False), "warm", cache_dir=str(cache_dir))
    loader.prepare()
    try:
        for u in range(n_updates):
            b = loader.get_update(u)
            assert b.inputs.shape == (8, 4, 4, 64, 40, 40) and b.inputs.dtype == torch.float32
            assert b.inputs.is_cuda
            assert b.targets.shape == (8, 4, 64, 40, 40) and b.targets.dtype == torch.uint8
            assert [r.slot for r in b.records] == list(range(8))
        loader.finalize()
        torch.cuda.synchronize()
        return loader.chained_digests(), loader.sample_digests(), loader.extra_stats()
    finally:
        loader.close()


@pytest.fixture(scope="module")
def b0_ref(windows, cfg, cuda_device, hu_cache):
    return _run("b0", windows, cfg, cuda_device, hu_cache)


def test_presets_registered():
    for name in ("b0", "b1", "b2", "b3", "b3fma", "p1", "p1f32", "p3", "p4", "combo", "combo32"):
        assert name in PRESETS
        get_loader_class(name)
    with pytest.raises(KeyError):
        get_loader_class("nope")


def test_unsupported_combinations_raise(cfg, windows, cuda_device):
    sched = Schedule(windows.window_ids(), 17, 2)
    bad = [LoaderOptions(grid="torch64", prefetch="thread"),
           LoaderOptions(grid="torch32", prefetch="thread"),
           LoaderOptions(cache="hu", grid="omp64"),
           LoaderOptions(cache="hu", grid="torch64"),
           LoaderOptions(grid="bogus")]
    for o in bad:
        with pytest.raises(ValueError):
            build_loader(o, cfg, windows, sched, cuda_device, StepTimer(False))
    with pytest.raises(ValueError, match="attribution"):
        build_loader(LoaderOptions(prefetch="thread"), cfg, windows, sched, cuda_device, StepTimer(True))
    ok = build_loader(LoaderOptions(grid="torch64", prefetch="stream", hashing="deferred"), cfg, windows, sched,
                      cuda_device, StepTimer(False))
    assert ok.opts.depth == 1
    assert build_loader(LoaderOptions(prefetch="thread"), cfg, windows, sched, cuda_device,
                        StepTimer(False)).opts.depth == 2


def test_composed_defaults_equal_b0(windows, cfg, cuda_device, b0_ref, hu_cache):
    sched = Schedule(windows.window_ids(), 17, N_UPD)
    loader = build_loader(LoaderOptions(), cfg, windows, sched, cuda_device, StepTimer(False))
    for u in range(N_UPD):
        loader.get_update(u)
    loader.finalize()
    assert loader.chained_digests() == b0_ref[0]
    assert loader.sample_digests() == b0_ref[1]


@pytest.mark.parametrize("name", EXACT_PRESETS)
def test_exact_variants_match_b0(name, windows, cfg, cuda_device, b0_ref, hu_cache):
    d, s, stats = _run(name, windows, cfg, cuda_device, hu_cache)
    assert d == b0_ref[0], f"{name}: chained digests differ from b0"
    assert s == b0_ref[1]
    if name == "p4":
        assert "drain_s" in stats and stats["drain_s"] >= 0.0
    if name == "b1":
        assert stats["hu_cache"]["n_files"] == len(windows)


@pytest.mark.parametrize("name", ["p1", "combo"])
def test_torch64_variants_match_b0(name, windows, cfg, cuda_device, b0_ref, hu_cache):
    """The float64 GPU grid is bit-identical to NumPy; the GPU exp in the lesion field could differ in
    the last ulp in principle, so only the grid is asserted bitwise here (see test_torch_grid_*) and
    the end-to-end result is asserted for equality on this data."""
    d, s, _ = _run(name, windows, cfg, cuda_device, hu_cache)
    assert d["logical"] == b0_ref[0]["logical"] and d["target"] == b0_ref[0]["target"]
    assert d["input"] == b0_ref[0]["input"]


@pytest.mark.parametrize("name", ["p1f32", "combo32"])
def test_torch32_variants_run(name, windows, cfg, cuda_device, b0_ref, hu_cache):
    d, s, _ = _run(name, windows, cfg, cuda_device, hu_cache)
    assert d["logical"] == b0_ref[0]["logical"]       # same plan stream by construction
    assert d["n_samples"] == b0_ref[0]["n_samples"]


@pytest.mark.skipif(not _omp_available(), reason="OpenMP library not built (scripts/build_omp.py)")
def test_b3_matches_b0_and_fma_runs(windows, cfg, cuda_device, b0_ref, hu_cache):
    d, _, stats = _run("b3", windows, cfg, cuda_device, hu_cache)
    assert d == b0_ref[0]
    assert "-ffp-contract=off" in stats["omp_build"]["info"]
    d2, _, stats2 = _run("b3fma", windows, cfg, cuda_device, hu_cache)
    assert d2["logical"] == b0_ref[0]["logical"]
    assert "-ffp-contract=fast" in stats2["omp_build"]["info"]


def _window_samples(windows, k=3):
    return [load_window_file(windows.path(i)) for i in range(0, len(windows), max(1, len(windows) // k))][:k]


@pytest.mark.skipif(not _omp_available(), reason="OpenMP library not built")
def test_omp_grid_bit_exact(windows, cfg):
    from exactload.omp_grid import OmpGrid
    og = OmpGrid(fma=False)
    for w in _window_samples(windows):
        g32, valid, world = og.build(w, cfg["grid"]["angles_deg"])
        for a, th in enumerate(cfg["grid"]["angles_deg"]):
            ref = G.build_grid64(w, th, 40, 0.5)
            assert np.array_equal(world[a], ref["world"])
            assert np.array_equal(g32[a][0], ref["grid"].astype(np.float32))
            assert np.array_equal(valid[a], ref["valid"])


def test_torch_grid_float64_bit_exact(windows, cfg, cuda_device):
    from exactload import pipeline
    ws = _window_samples(windows, 3)
    grid, valid, world = pipeline.torch_grids(ws, cfg, cuda_device, "float64")
    grid, valid, world = grid.cpu().numpy(), valid.cpu().numpy(), world.cpu().numpy()
    for b, w in enumerate(ws):
        for a, th in enumerate(cfg["grid"]["angles_deg"]):
            ref = G.build_grid64(w, th, 40, 0.5)
            assert np.array_equal(world[b, a], ref["world"])
            assert np.array_equal(grid[b, a], ref["grid"].astype(np.float32))
            assert np.array_equal(valid[b, a], ref["valid"])


def test_einsum_order_probe():
    from exactload.numerics import combine3, einsum_sum_order
    o = einsum_sum_order()
    assert o in (0, 1, 2, None)
    if o is not None:
        rng = np.random.default_rng(5)
        d = rng.normal(size=(3, 3))
        rel = rng.normal(size=(8, 40, 3)) * 30
        ein = np.einsum("ab,...b->...a", d, rel)
        got = np.stack([combine3(*[d[a, k] * rel[..., k] for k in range(3)], o) for a in range(3)], -1)
        assert np.array_equal(ein, got)


def test_bench_and_compare_cli(synth_dir, tmp_path):
    """End-to-end: bench with --dump-samples for b0 and p4 (2 reps), then the tier tool -> T1."""
    env_python = sys.executable
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**__import__("os").environ, "PYTHONPATH": src}
    common = ["--windows", str(synth_dir), "--updates", "2", "--warmup", "1", "--precision", "fp32det",
              "--dump-samples", "4", "--mode", "throughput"]
    for v, reps in (("b0", 1), ("p4", 2)):
        cmd = [env_python, "-m", "exactload.bench", "--variant", v, "--reps", str(reps),
               "--out", str(tmp_path / v)] + common
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    rep = json.load(open(tmp_path / "p4" / "rep0.json"))
    assert "drain_s" in rep and rep["metadata"]["loader_stats"]["options"]["hashing"] == "deferred"
    r = subprocess.run([env_python, "-m", "exactload.compare", "--ref", str(tmp_path / "b0"),
                        "--cand", str(tmp_path / "p4")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.load(open(tmp_path / "p4" / "compare.json"))
    assert out["tier"] == "T1" and out["deterministic"] is True
    assert out["max_abs_diff_input"] == 0.0 and out["dumped_samples"] == 4


def test_compare_tier_logic(tmp_path):
    """T2/T3 decisions from synthetic run records."""
    from exactload.compare import compare

    def make(d, inp, tgt="t", logical="l", sd_input=None, dump=None, rep=1):
        d.mkdir(parents=True, exist_ok=True)
        md = {"variant": d.name, "seed": 17, "precision": "fp32det", "updates_measured": 1, "updates_warmup": 0,
              "schedule_digest": "s", "config_hash": "c", "n_windows": 9, "windows_dir": "w",
              "dump": {"dir": str(d / "dump"), "n_samples": 1}}
        sd = [{"update": 0, "slot": 0, "window_id": "w", "logical": logical, "input": sd_input or inp, "target": tgt}]
        for r in range(rep):
            json.dump({"metadata": md, "digests": {"logical": logical, "input": inp, "target": tgt, "n_samples": 1},
                       "sample_digests": sd}, open(d / f"rep{r}.json", "w"))
        (d / "dump").mkdir(exist_ok=True)
        np.save(d / "dump" / "sample_0000_input.npy", dump if dump is not None else np.zeros((2, 2), np.float32))
        np.save(d / "dump" / "sample_0000_target.npy", np.zeros((2, 2), np.uint8))

    make(tmp_path / "ref", "a")
    make(tmp_path / "t1", "a", rep=2)
    assert compare(tmp_path / "ref", tmp_path / "t1")["tier"] == "T1"
    make(tmp_path / "t2", "b", dump=np.full((2, 2), 5e-7, np.float32), rep=2)
    assert compare(tmp_path / "ref", tmp_path / "t2")["tier"] == "T2"
    make(tmp_path / "t3", "b", dump=np.full((2, 2), 1e-3, np.float32), rep=2)
    assert compare(tmp_path / "ref", tmp_path / "t3")["tier"] == "T3"
    make(tmp_path / "t3b", "a", logical="x", rep=2)
    assert compare(tmp_path / "ref", tmp_path / "t3b")["tier"] == "T3"
