"""Portable noise: recipe.view_noise with a chunk length (bench --noise-chunk).

Definition (concatenated per-chunk randn draws from one generator), the B0 limit (one chunk = B0),
the RNG grid-cap formula, the run-override plumbing, the tier tool's settings check, and the
loader variants under the portable recipe (b0 and combo must agree bit for bit, and differ from the
B0-recipe inputs only).  Cross-GPU equality itself needs two GPUs: scripts/xdevice_probe.py
--noise-chunk on each, then scripts/xdevice_diff.py.
"""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from conftest import WINDOWS_ROOT
from exactload import recipe
from exactload.config import apply_run_overrides, config_hash, effective_noise_chunk
from exactload.loaders import get_loader_class
from exactload.schedule import Schedule
from exactload.timing import StepTimer
from exactload.windows import WindowIndex

SHAPE = (64, 40, 40)
N = 64 * 40 * 40
CHUNK = 8192


def _gen(seed, dev):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    return g


def test_rng_grid_cap_formula():
    p = lambda sm, t: SimpleNamespace(multi_processor_count=sm, max_threads_per_multi_processor=t)  # noqa: E731
    assert recipe.rng_grid_cap(p(30, 1536)) == 46_080         # RTX 3060 laptop (measured edge, probe X3)
    assert recipe.rng_grid_cap(p(128, 1536)) == 196_608       # RTX 4090
    assert recipe.rng_grid_cap(p(132, 2048)) == 270_336       # H200
    assert recipe.rng_grid_cap(p(40, 1024)) == 40_960         # T4


def test_rng_grid_cap_of_this_device(cuda_device):
    props = torch.cuda.get_device_properties(cuda_device)
    cap = recipe.rng_grid_cap(props)
    assert cap % recipe.RNG_BLOCK == 0 and cap >= CHUNK


def test_override_plumbing(cfg):
    c = copy.deepcopy(cfg)
    assert effective_noise_chunk(c) == 0
    h = config_hash(c)
    apply_run_overrides(c, noise_chunk=CHUNK)
    assert effective_noise_chunk(c) == CHUNK
    assert config_hash(c) == h                     # run overrides are recorded separately (metadata)
    for bad in (0, -5):
        with pytest.raises(ValueError):
            apply_run_overrides(copy.deepcopy(cfg), noise_chunk=bad)


@pytest.mark.parametrize("seed", [0, 17, 2 ** 40 + 7, 2 ** 62 - 1])
def test_view_noise_definition(seed, cuda_device):
    dev = cuda_device
    b0 = recipe.view_noise(SHAPE, seed, dev, 0)
    assert torch.equal(b0, torch.randn(SHAPE, generator=_gen(seed, dev), device=dev, dtype=torch.float32))
    assert torch.equal(recipe.view_noise(SHAPE, seed, dev, N), b0)            # one chunk = the B0 recipe
    assert torch.equal(recipe.view_noise(SHAPE, seed, dev, 10 ** 9), b0)
    c = recipe.view_noise(SHAPE, seed, dev, CHUNK)
    assert c.shape == SHAPE and c.dtype == torch.float32 and c.is_contiguous()
    g = _gen(seed, dev)
    ref = torch.cat([torch.randn(min(CHUNK, N - s), generator=g, device=dev, dtype=torch.float32)
                     for s in range(0, N, CHUNK)])
    assert torch.equal(c.flatten(), ref)                                      # the definition
    assert not torch.equal(c, b0)                                             # a different recipe
    f = c.flatten()
    assert not torch.equal(f[:CHUNK], f[CHUNK:2 * CHUNK])                     # chunks are not repeats
    assert abs(float(f.mean())) < 0.02 and abs(float(f.std()) - 1.0) < 0.02


# ---------------------------------------------------------------------- tier tool
def test_compare_checks_noise_chunk(tmp_path):
    from exactload.compare import compare

    def make(d, chunk, wdir="w"):
        d.mkdir(parents=True)
        md = {"variant": d.name, "seed": 17, "precision": "fp32det", "updates_measured": 1, "updates_warmup": 0,
              "schedule_digest": "s", "config_hash": "c", "n_windows": 9, "windows_dir": wdir,
              "samples_per_window": 64, "dump": {"dir": "/elsewhere/dump", "n_samples": 4}}
        if chunk is not None:
            md["noise_chunk"] = chunk
        sd = [{"update": 0, "slot": 0, "window_id": "w", "logical": "l", "input": "i", "target": "t"}]
        rec = {"metadata": md, "digests": {"logical": "l", "input": "i", "target": "t", "n_samples": 1},
               "sample_digests": sd}
        for r in range(2):
            json.dump(rec, open(d / f"rep{r}.json", "w"))

    make(tmp_path / "old", None)          # recorded before the option existed: B0 noise
    make(tmp_path / "b0", 0)
    make(tmp_path / "port", CHUNK)
    make(tmp_path / "port2", CHUNK)
    assert compare(tmp_path / "old", tmp_path / "b0")["tier"] == "T1"
    r = compare(tmp_path / "b0", tmp_path / "port")
    assert r["tier"] == "INVALID" and r["settings_mismatch"] == {"noise_chunk": [0, CHUNK]}
    assert compare(tmp_path / "port", tmp_path / "port2")["tier"] == "T1"
    make(tmp_path / "other_host", CHUNK, wdir="/elsewhere")      # same run on another machine
    assert compare(tmp_path / "port", tmp_path / "other_host")["tier"] == "INVALID"
    r = compare(tmp_path / "port", tmp_path / "other_host", cross_host=True)
    assert r["tier"] == "T1" and r["cross_host"] and r["dumped_samples"] == 0   # remote dump skipped


# ---------------------------------------------------------------------- loaders
@pytest.fixture(scope="module")
def windows(synth_dir):
    if (WINDOWS_ROOT / "windows.jsonl").exists():
        full = WindowIndex.load(WINDOWS_ROOT)
        cases = sorted({e.case for e in full.entries})[:2]
        return WindowIndex.load(WINDOWS_ROOT, cases=cases)
    return WindowIndex.load(synth_dir)


def _digests(name, cfg, windows, device, n_updates=2):
    sched = Schedule(windows.window_ids(), 17, n_updates)
    loader = get_loader_class(name)(cfg, windows, sched, device, StepTimer(False), "warm")
    loader.prepare()
    try:
        for u in range(n_updates):
            loader.get_update(u)
        loader.finalize()
        torch.cuda.synchronize()
        return loader.chained_digests(), loader.sample_digests()
    finally:
        loader.close()


def test_variants_under_portable_noise(cfg, windows, cuda_device):
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        port = apply_run_overrides(copy.deepcopy(cfg), noise_chunk=CHUNK)
        b0, b0_s = _digests("b0", cfg, windows, cuda_device)
        b0p, b0p_s = _digests("b0", port, windows, cuda_device)            # recipe.build_sample path
        for name in ("p4", "combo"):                                        # pipeline.finish_views path
            d, s = _digests(name, port, windows, cuda_device)
            assert d == b0p and s == b0p_s, name
    finally:
        torch.use_deterministic_algorithms(prev)
    assert b0p["logical"] == b0["logical"] and b0p["target"] == b0["target"]
    assert b0p["input"] != b0["input"]
    assert all(a["input"] != b["input"] for a, b in zip(b0_s, b0p_s))      # every sample has noise


def test_bench_records_noise_chunk(synth_dir, tmp_path, cuda_device):
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src}
    cmd = [sys.executable, "-m", "exactload.bench", "--variant", "b0", "--windows", str(synth_dir),
           "--updates", "1", "--warmup", "0", "--reps", "1", "--precision", "fp32det",
           "--noise-chunk", str(CHUNK), "--out", str(tmp_path / "b0p")]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    md = json.load(open(tmp_path / "b0p" / "rep0.json"))["metadata"]
    assert md["noise_chunk"] == CHUNK
    assert md["rng_grid_cap"] == recipe.rng_grid_cap(torch.cuda.get_device_properties(cuda_device))
