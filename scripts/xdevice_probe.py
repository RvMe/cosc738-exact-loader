"""Cross-device probe: SHA-256 of every intermediate of the B0 recipe, to locate where two GPUs diverge.

    python scripts/xdevice_probe.py --windows <dir> --out <file.json> [--updates 1] [--seed 17]
                                    [--noise-chunk C]

For the first --updates updates of the default schedule (8 samples each; slots 0-3 carry a lesion) it
re-runs recipe.build_sample step by step with the same stage functions and records the digest of:
grid64 (world + continuous grid, float64), grid32, valid, the resampled HU per angle, the lesion
field (float64) and HU after the lesion, the Gaussian noise of every view, the augmented HU of every
view (before windowing), and the final input / target.  It checks that the final digests equal those
of recipe.build_sample (so the probe measures B0 itself).  It also hashes device-independent probes:
torch.randn on the GPU for fixed seeds and shapes, and grid_sample / elementwise ops on synthetic
data.  Run it on two machines and diff the JSON files (scripts/xdevice_diff.py).
--noise-chunk C probes the portable-noise recipe instead (recipe.view_noise with chunk C, the same
override as `exactload.bench --noise-chunk`); the synthetic probes are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def h_np(a) -> str:
    import numpy as np
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def h_t(t) -> str:
    return h_np(t.detach().cpu().contiguous().numpy())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--noise-chunk", type=int, default=None,
                    help="noise drawn in chunks of C elements (portable recipe); default: B0 recipe")
    args = ap.parse_args(argv)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from exactload import pipeline, recipe
    from exactload.config import apply_run_overrides, config_hash, effective_noise_chunk, load_config
    from exactload.numerics import einsum_sum_order
    from exactload.provenance import digest_tensor
    from exactload.schedule import Schedule
    from exactload.train import set_precision_mode
    from exactload.windows import WindowIndex, load_window_file

    cfg = load_config()
    cfg["schedule"]["run_seed"] = args.seed
    apply_run_overrides(cfg, noise_chunk=args.noise_chunk)
    chunk = effective_noise_chunk(cfg)
    set_precision_mode(cfg, "fp32det")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    out = {"meta": {"gpu": props.name, "sm_count": props.multi_processor_count,
                    "cc": f"{props.major}.{props.minor}", "torch": torch.__version__,
                    "cuda": torch.version.cuda, "numpy": np.__version__, "python": platform.python_version(),
                    "host": platform.node(), "config_hash": config_hash(cfg),
                    "einsum_sum_order": einsum_sum_order(), "noise_chunk": chunk,
                    "max_threads_per_sm": int(props.max_threads_per_multi_processor),
                    "rng_grid_cap": recipe.rng_grid_cap(props)},
           "samples": [], "synthetic": {}}

    # ---- device-level probes on synthetic data (no window files involved)
    syn = out["synthetic"]
    for seed in (0, 1, 12345, 2 ** 40 + 7):
        for shape in ((64, 40, 40), (1000,), (7,)):
            g = torch.Generator(device=dev)
            g.manual_seed(seed)
            syn[f"randn_seed{seed}_{'x'.join(map(str, shape))}"] = h_t(
                torch.randn(shape, generator=g, device=dev, dtype=torch.float32))
    rs = np.random.default_rng(738)
    vol = torch.from_numpy(rs.normal(size=(1, 1, 48, 56, 60)).astype(np.float32) * 300.0).to(dev)
    grid = torch.from_numpy(rs.uniform(-1.05, 1.05, size=(1, 64, 40, 40, 3)).astype(np.float32)).to(dev)
    syn["grid_sample_bilinear"] = h_t(F.grid_sample(vol, grid, mode="bilinear", padding_mode="zeros",
                                                    align_corners=True))
    a = torch.from_numpy(rs.normal(size=(64, 40, 40)).astype(np.float32) * 500.0).to(dev)
    n = torch.from_numpy(rs.normal(size=(64, 40, 40)).astype(np.float32)).to(dev)
    syn["axpb_plus_sn"] = h_t(a * 1.0371 + (-12.25) + 7.3 * n)
    syn["window_clamp"] = h_t(((a - (-170.0)) / 140.0).clamp_(0.0, 1.0))
    w32 = torch.from_numpy(rs.uniform(0, 1, size=(64, 40, 40)).astype(np.float32)).to(dev)
    syn["lesion_blend"] = h_t(a * (1.0 - w32) + w32 * 912.5)

    # ---- the B0 recipe, stage by stage
    index = WindowIndex.load(args.windows)
    sched = Schedule(index.window_ids(), args.seed, args.updates, cfg["schedule"]["samples_per_update"],
                     cfg["schedule"]["lesion_slots"])
    fill = float(cfg["grid"]["fill_hu"])
    for u in range(args.updates):
        for spec in sched.update(u):
            window = load_window_file(index.path(spec.window_index))
            plan = recipe.plan_sample(spec, cfg)
            rec = {"update": u, "slot": spec.slot, "window_id": spec.window_id,
                   "lesion": plan["lesion"] is not None, "roi_hu": h_np(window["roi_hu"])}
            grid32, valid_np, world = pipeline.cpu_grid_np(window, cfg)
            rec["world64"] = [h_np(w) for w in world]
            rec["grid32"] = [h_np(g) for g in grid32]
            rec["valid"] = [h_np(v) for v in valid_np]
            roi_t, grid_t, valid_t = pipeline.h2d_cpu_grid(window, grid32, valid_np, dev)
            hu = pipeline.grid_sample_stage(roi_t, grid_t, valid_t, cfg)
            rec["hu_resampled"] = [h_t(x) for x in hu]
            if plan["lesion"] is not None:
                rec["lesion_w64"] = [h_np(recipe.lesion_field64(world[a], window, plan["lesion"]))
                                     for a in range(len(world))]
            targets = pipeline.lesion_cpu(hu, world, window, plan, cfg, dev)
            rec["hu_lesion"] = [h_t(x) for x in hu]
            noise_h, view_h, views = [], [], []
            shape = tuple(hu[0].shape)
            for v in plan["views"]:                       # same code as pipeline.finish_views
                ai = v["angle_idx"]
                noise = recipe.view_noise(shape, v["noise_seed"], dev, chunk)
                x = hu[ai] * v["gain"] + v["offset_hu"] + v["noise_sigma_hu"] * noise
                x = x.masked_fill(~valid_t[ai], fill)
                noise_h.append(h_t(noise))
                view_h.append(h_t(x))
                views.append(x)
            rec["noise"] = noise_h
            rec["view_hu"] = view_h
            n_ch = len(cfg["windowing"]["channels"])
            inputs = torch.empty((len(views), n_ch) + shape, dtype=torch.float32, device=dev)
            for vi, x in enumerate(views):
                recipe.window_channels(x, cfg, out=inputs[vi])
            tgt = torch.stack([targets[v["angle_idx"]] for v in plan["views"]], dim=0)
            rec["input"] = digest_tensor(inputs)
            rec["target"] = digest_tensor(tgt)
            xr, tr = recipe.build_sample(load_window_file(index.path(spec.window_index)), plan, cfg, dev)
            rec["matches_build_sample"] = (digest_tensor(xr) == rec["input"] and
                                           digest_tensor(tr) == rec["target"])
            out["samples"].append(rec)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    ok = all(s["matches_build_sample"] for s in out["samples"])
    print(f"[xdevice] {props.name} sm={props.multi_processor_count} samples={len(out['samples'])} "
          f"probe==build_sample: {ok} -> {args.out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
