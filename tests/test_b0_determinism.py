import pytest
import torch

from conftest import WINDOWS_ROOT
from exactload.loaders import get_loader_class
from exactload.schedule import Schedule
from exactload.timing import StepTimer
from exactload.windows import WindowIndex


def _run(synth_dir, cfg, device, seed=17, n_updates=5):
    idx = WindowIndex.load(synth_dir)
    sched = Schedule(idx.window_ids(), seed, n_updates)
    loader = get_loader_class("b0")(cfg, idx, sched, device, StepTimer(False), "warm")
    for u in range(n_updates):
        b = loader.get_update(u)
        assert b.inputs.shape == (8, 4, 4, 64, 40, 40) and b.inputs.dtype == torch.float32
        assert b.inputs.is_cuda
        assert b.targets.shape == (8, 4, 64, 40, 40) and b.targets.dtype == torch.uint8
    loader.finalize()
    return loader.chained_digests(), loader.sample_digests(), sched.digest()


def test_two_runs_identical(synth_dir, cfg, cuda_device):
    d1, s1, sd1 = _run(synth_dir, cfg, cuda_device)
    d2, s2, sd2 = _run(synth_dir, cfg, cuda_device)
    assert sd1 == sd2
    assert d1 == d2
    assert s1 == s2
    assert d1["n_samples"] == 40


def test_seed_changes_digests(synth_dir, cfg, cuda_device):
    d1, _, _ = _run(synth_dir, cfg, cuda_device, seed=17)
    d2, _, _ = _run(synth_dir, cfg, cuda_device, seed=18)
    assert d1["logical"] != d2["logical"]
    assert d1["input"] != d2["input"]


def test_real_windows_if_present(cfg, cuda_device):
    """Same determinism check on 2 real cases if prepare has been run (EXACTLOAD_WINDOWS points at its output)."""
    root = WINDOWS_ROOT
    if not (root / "windows.jsonl").exists():
        pytest.skip("real windows not prepared (set EXACTLOAD_WINDOWS)")
    full = WindowIndex.load(root)
    cases = sorted({e.case for e in full.entries})[:2]
    idx = WindowIndex.load(root, cases=cases)
    out = []
    for _ in range(2):
        sched = Schedule(idx.window_ids(), 17, 5)
        loader = get_loader_class("b0")(cfg, idx, sched, cuda_device, StepTimer(False), "warm")
        for u in range(5):
            loader.get_update(u)
        out.append(loader.chained_digests())
    assert out[0] == out[1]
