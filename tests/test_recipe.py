import numpy as np
import pytest
import torch

from exactload import recipe
from exactload.schedule import Schedule, SlotSpec
from exactload.windows import WindowIndex, load_window_file


def test_windowing_values(cfg):
    hu = torch.tensor([-1024.0, -100.0, 50.0, 350.0, 500.0, 3000.0]).reshape(6, 1, 1)
    x = recipe.window_channels(hu, cfg)
    assert x.shape == (4, 6, 1, 1) and x.dtype == torch.float32
    x = x[..., 0, 0].numpy()
    # fat (-100, 140): [-170, -30]; soft (50, 400): [-150, 250]; angio (350,700): [0,700]; calc (500,2000): [-500,1500]
    np.testing.assert_allclose(x[0], [0, 0.5, 1, 1, 1, 1], atol=1e-6)
    np.testing.assert_allclose(x[1], [0, 0.125, 0.5, 1, 1, 1], atol=1e-6)
    np.testing.assert_allclose(x[2], [0, 0, 50 / 700, 0.5, 500 / 700, 1], atol=1e-6)
    np.testing.assert_allclose(x[3], [0, 400 / 2000, 550 / 2000, 850 / 2000, 0.5, 1], atol=1e-6)
    assert x.min() >= 0 and x.max() <= 1


def _spec(lesion, u=0, slot=0, wid="win", seed=1234):
    return SlotSpec(u, 0, slot, 0, wid, seed, lesion, 17)


def test_plan_deterministic_and_lesion_flag(cfg):
    a = recipe.plan_sample(_spec(True), cfg)
    b = recipe.plan_sample(_spec(True), cfg)
    assert a == b
    assert recipe.plan_sample(_spec(False), cfg)["lesion"] is None
    les = a["lesion"]
    assert 1 <= len(les["blobs"]) <= 3
    for bl in les["blobs"]:
        assert 0.7 <= bl["sigma"] <= 2.0 and 8 <= bl["s"] < 56 and 0 <= bl["r"] <= 1.5
    assert (800 <= les["hu_target"] <= 1500) if les["kind"] == "calcified" else (30 <= les["hu_target"] <= 90)
    assert len(a["views"]) == 4
    assert [(v["angle_idx"], v["strength_idx"]) for v in a["views"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for v in a["views"]:
        lim = cfg["augment"][["weak", "strong"][v["strength_idx"]]]
        assert lim["gain"][0] <= v["gain"] <= lim["gain"][1]
        assert lim["offset_hu"][0] <= v["offset_hu"] <= lim["offset_hu"][1]
        assert lim["noise_sigma_hu"][0] <= v["noise_sigma_hu"] <= lim["noise_sigma_hu"][1]


def test_lesion_mask_nonempty_only_for_lesion_slots(synth_dir, cfg, cuda_device):
    idx = WindowIndex.load(synth_dir)
    sched = Schedule(idx.window_ids(), 17, 6)
    n_lesion = n_clean = 0
    for u in range(6):
        for spec in sched.update(u):
            w = load_window_file(idx.path(spec.window_index))
            plan = recipe.plan_sample(spec, cfg)
            x, t = recipe.build_sample(w, plan, cfg, cuda_device)
            assert x.shape == (4, 4, 64, 40, 40) and x.dtype == torch.float32
            assert t.shape == (4, 64, 40, 40) and t.dtype == torch.uint8
            assert float(x.min()) >= 0 and float(x.max()) <= 1
            per_view = t.reshape(4, -1).sum(1)
            if spec.lesion:
                assert (per_view > 0).all(), "lesion slot must have a non-empty mask in every view"
                # same mask repeated for both strengths of an angle
                assert torch.equal(t[0], t[1]) and torch.equal(t[2], t[3])
                n_lesion += 1
            else:
                assert (per_view == 0).all()
                n_clean += 1
    assert n_lesion > 0 and n_clean > 0
