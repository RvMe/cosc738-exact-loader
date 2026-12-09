"""Per-sample recipe: the reference semantics (DESIGN section 3).

`plan_sample` draws every random quantity (lesion blobs, augmentation scalars,
noise seeds) from NumPy SeedSequences; it needs no GPU and no window data, so
all loader variants share one logical stream.
`build_sample` executes the plan exactly as B0 does (float64 NumPy grid ->
float32 -> GPU grid_sample -> world-space lesion -> augmentation with GPU noise
-> windowing).
"""
from __future__ import annotations

import numpy as np

from . import geometry as G
from .config import effective_noise_chunk, lesion_path_range
from .timing import StepTimer

LESION_TAG = 99  # fourth SeedSequence word for the lesion stream (augmentation uses 5 words)
N_VIEWS = 4      # (angle, strength): (0,weak) (0,strong) (30,weak) (30,strong)


# --------------------------------------------------------------------------
# plan: all random draws
# --------------------------------------------------------------------------
def _f(x) -> float:
    return float(x)


def draw_lesion(spec, cfg: dict) -> dict:
    lc = cfg["lesion"]
    ss = np.random.SeedSequence([spec.run_seed, spec.epoch, spec.window_seed, LESION_TAG])
    rng = np.random.default_rng(ss)
    n_blobs = int(rng.integers(lc["n_blobs"][0], lc["n_blobs"][1] + 1))
    p_lo, p_hi = lesion_path_range(cfg)
    blobs = []
    for _ in range(n_blobs):
        sigma = _f(rng.uniform(*lc["sigma_mm"]))
        s = int(rng.integers(p_lo, p_hi))
        r = _f(rng.uniform(*lc["radius_mm"]))
        phi = _f(rng.uniform(0.0, 2.0 * np.pi))
        blobs.append({"s": s, "r": r, "phi": phi, "sigma": sigma})
    calc = bool(rng.random() < lc["calcified_prob"])
    rng_hu = lc["calcified_hu"] if calc else lc["soft_hu"]
    return {"kind": "calcified" if calc else "soft", "hu_target": _f(rng.uniform(*rng_hu)),
            "blobs": blobs}


def draw_aug(spec, angle_idx: int, strength_idx: int, cfg: dict) -> dict:
    ac = cfg["augment"]
    sc = ac[ac["strengths"][strength_idx]]
    ss = np.random.SeedSequence([spec.run_seed, spec.epoch, spec.window_seed, angle_idx, strength_idx])
    rng = np.random.default_rng(ss)
    gain = _f(rng.uniform(*sc["gain"]))
    offset = _f(rng.uniform(*sc["offset_hu"]))
    sigma = _f(rng.uniform(*sc["noise_sigma_hu"]))
    noise_seed = int(rng.integers(0, 2 ** 62))
    return {"angle_idx": angle_idx, "strength_idx": strength_idx, "gain": gain,
            "offset_hu": offset, "noise_sigma_hu": sigma, "noise_seed": noise_seed}


def plan_sample(spec, cfg: dict) -> dict:
    """Logical record of one sample (also the input to the logical digest)."""
    n_angles = len(cfg["grid"]["angles_deg"])
    n_str = len(cfg["augment"]["strengths"])
    views = [draw_aug(spec, a, s, cfg) for a in range(n_angles) for s in range(n_str)]
    return {
        "run_seed": int(spec.run_seed), "update": int(spec.update), "slot": int(spec.slot),
        "epoch": int(spec.epoch), "window_id": spec.window_id, "window_seed": int(spec.window_seed),
        "lesion": draw_lesion(spec, cfg) if spec.lesion else None,
        "views": views,
    }


# --------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------
def lesion_field64(world: np.ndarray, window: dict, lesion: dict) -> np.ndarray:
    """w(x) = max over blobs exp(-|x - mu|^2 / 2 sigma^2), float64 [S,H,W]."""
    c, n, b = window["centers"], window["normals"], window["binormals"]
    w = np.zeros(world.shape[:-1], dtype=np.float64)
    for bl in lesion["blobs"]:
        s = bl["s"]
        mu = c[s] + bl["r"] * (np.cos(bl["phi"]) * n[s] + np.sin(bl["phi"]) * b[s])
        d2 = ((world - mu) ** 2).sum(axis=-1)
        w = np.maximum(w, np.exp(-d2 / (2.0 * bl["sigma"] ** 2)))
    return w


RNG_BLOCK = 256  # threads per block of PyTorch's CUDA random kernels (block_size_bound)


def rng_grid_cap(props) -> int:
    """Threads PyTorch launches at most for one CUDA random-number kernel on a device:
    SMs x (max threads per SM // 256) x 256  (ATen calc_execution_policy, torch 2.9).

    A seeded torch.randn of n elements gives element i the first normal of Philox subsequence i
    only while n <= this cap; above it threads loop over several elements and the values depend on
    the GPU model (RTX 3060: 46,080, RTX 4090: 196,608, H200: 270,336).
    """
    per_sm = int(props.max_threads_per_multi_processor) // RNG_BLOCK
    return int(props.multi_processor_count) * per_sm * RNG_BLOCK


def view_noise(shape, seed: int, device, chunk: int = 0):
    """Standard normal noise of one view, float32 [shape] on `device`, from a CUDA generator
    seeded with `seed`.

    chunk == 0  one torch.randn(shape) call: the B0 recipe.  Values depend on the GPU model once
                the view has more elements than the device's rng_grid_cap.
    chunk  > 0  the flattened view is filled in consecutive pieces of `chunk` elements (the last
                one shorter) by successive draws from the same generator, i.e. it equals
                torch.cat([torch.randn(len_k, generator=g) for each piece k]).  Each piece stays
                below the RNG grid cap of every GPU with rng_grid_cap >= chunk, so the result is
                the same on all of them (same PyTorch build).  chunk >= elements gives the B0 values.
    """
    import torch
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    if chunk <= 0:
        return torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
    n = int(np.prod(shape))
    out = torch.empty(n, dtype=torch.float32, device=device)
    for s in range(0, n, chunk):
        out[s:s + chunk].normal_(generator=gen)
    return out.view(shape)


def window_channels(hu, cfg: dict, out=None):
    """Windowing of a [S,H,W] HU tensor to [4,S,H,W] float32 (optionally into `out`)."""
    import torch
    wc = cfg["windowing"]
    names = wc["channels"]
    if out is None:
        out = torch.empty((len(names),) + tuple(hu.shape), dtype=torch.float32, device=hu.device)
    for k, name in enumerate(names):
        c, w = wc["centre_width_hu"][name]
        lo = c - w / 2.0
        out[k] = ((hu - lo) / w).clamp_(0.0, 1.0)
    return out


def build_sample(window: dict, plan: dict, cfg: dict, device, timer: StepTimer | None = None):
    """Execute one sample. Returns (inputs [4,4,64,40,40] f32, targets [4,64,40,40] u8) on device.

    Steps are wrapped in timer.step(...) so attribution mode can break them down;
    `file_read` and `hash` are handled by the caller (loader).
    """
    import torch
    import torch.nn.functional as F

    if timer is None:
        timer = StepTimer(False)
    gc = cfg["grid"]
    angles = gc["angles_deg"]
    fill = float(gc["fill_hu"])
    n_ang = len(angles)
    n_str = len(cfg["augment"]["strengths"])

    # 1. grid (float64 NumPy -> float32)
    with timer.step("grid"):
        gr = [G.build_grid64(window, th, gc["size"], gc["offset_step_mm"]) for th in angles]
        grid32 = [np.ascontiguousarray(g["grid"].astype(np.float32)[None]) for g in gr]
        valid_np = [np.ascontiguousarray(g["valid"]) for g in gr]

    # 2. host-to-device
    with timer.step("h2d"):
        roi_t = torch.from_numpy(window["roi_hu"]).to(device)
        grid_t = [torch.from_numpy(g).to(device) for g in grid32]
        valid_t = [torch.from_numpy(v).to(device) for v in valid_np]

    # 2. resample
    with timer.step("grid_sample"):
        roi_f = roi_t.to(torch.float32)[None, None]
        hu = []
        for a in range(n_ang):
            h = F.grid_sample(roi_f, grid_t[a], mode="bilinear", padding_mode="zeros",
                              align_corners=True)[0, 0]
            hu.append(h.masked_fill(~valid_t[a], fill))

    # 3. synthetic lesion (world space, float64 on host) and per-angle target
    with timer.step("lesion"):
        shape = tuple(hu[0].shape)
        targets = []
        lesion = plan["lesion"]
        for a in range(n_ang):
            if lesion is None:
                targets.append(torch.zeros(shape, dtype=torch.uint8, device=device))
            else:
                w64 = lesion_field64(gr[a]["world"], window, lesion)
                mask = (w64 >= cfg["lesion"]["mask_threshold"]).astype(np.uint8)
                w32 = torch.from_numpy(w64.astype(np.float32)).to(device)
                targets.append(torch.from_numpy(mask).to(device))
                hu[a] = hu[a] * (1.0 - w32) + w32 * float(lesion["hu_target"])

    # 4. augmentation per (angle, strength) view; noise generated on the GPU
    chunk = effective_noise_chunk(cfg)
    with timer.step("augment"):
        views = []
        for v in plan["views"]:
            a = v["angle_idx"]
            noise = view_noise(shape, v["noise_seed"], device, chunk)
            x = hu[a] * v["gain"] + v["offset_hu"] + v["noise_sigma_hu"] * noise
            views.append(x.masked_fill(~valid_t[a], fill))

    # 5. windowing to 4 channels, assemble outputs
    with timer.step("window"):
        n_ch = len(cfg["windowing"]["channels"])
        inputs = torch.empty((len(views), n_ch) + shape, dtype=torch.float32, device=device)
        for vi, x in enumerate(views):
            window_channels(x, cfg, out=inputs[vi])
        tgt = torch.stack([targets[v["angle_idx"]] for v in plan["views"]], dim=0)
    return inputs, tgt
