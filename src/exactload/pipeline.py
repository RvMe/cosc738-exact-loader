"""Sample-building stages shared by the loader variants (DESIGN section 3).

`recipe.build_sample` is the frozen reference (B0).  The variants re-compose the
same stages with a different *grid backend*, an optional HU cache, and different
scheduling; this module holds the stage functions so that no variant carries its
own copy of the maths:

    grid backends    np64   NumPy float64 on the CPU (B0)          -> cpu_grid_np()
                     omp64  OpenMP C, float64 (B3)                   -> cpu_grid_omp()
                     torch64 / torch32  batched on the GPU (P1)      -> torch_grids()
    stages           h2d_cpu_grid -> grid_sample_stage -> lesion_* -> finish_views

`finish_views` (augmentation + windowing) and `grid_sample_stage` are line-for-line
the code of `recipe.build_sample`; the equality of the np64 composition with B0 is
a unit test (digest equality).
"""
from __future__ import annotations

import numpy as np

from . import geometry as G
from . import recipe
from .config import effective_noise_chunk
from .numerics import combine3, einsum_sum_order_or_default
from .timing import StepTimer

GRID_DTYPES = {"torch64": "float64", "torch32": "float32"}


# --------------------------------------------------------------------------
# CPU grid backends (B0 / B3)
# --------------------------------------------------------------------------
def cpu_grid_np(window: dict, cfg: dict):
    """B0 grid: float64 NumPy -> float32.  Returns (grid32 [1,S,H,W,3] list, valid list, world list)."""
    gc = cfg["grid"]
    gr = [G.build_grid64(window, th, gc["size"], gc["offset_step_mm"]) for th in gc["angles_deg"]]
    grid32 = [np.ascontiguousarray(g["grid"].astype(np.float32)[None]) for g in gr]
    valid_np = [np.ascontiguousarray(g["valid"]) for g in gr]
    return grid32, valid_np, [g["world"] for g in gr]


def cpu_grid_omp(window: dict, cfg: dict, omp):
    gc = cfg["grid"]
    return omp.build(window, gc["angles_deg"], gc["size"], gc["offset_step_mm"])


# --------------------------------------------------------------------------
# GPU stages (identical to recipe.build_sample steps 2)
# --------------------------------------------------------------------------
def h2d_cpu_grid(window, grid32, valid_np, device):
    import torch
    roi_t = torch.from_numpy(window["roi_hu"]).to(device)
    grid_t = [torch.from_numpy(g).to(device) for g in grid32]
    valid_t = [torch.from_numpy(v).to(device) for v in valid_np]
    return roi_t, grid_t, valid_t


def grid_sample_stage(roi_t, grid_t, valid_t, cfg):
    """Trilinear resampling of the ROI; invalid voxels set to the fill value. -> list of [S,H,W] f32."""
    import torch
    import torch.nn.functional as F
    fill = float(cfg["grid"]["fill_hu"])
    roi_f = roi_t.to(torch.float32)[None, None]
    hu = []
    for a in range(len(grid_t)):
        h = F.grid_sample(roi_f, grid_t[a], mode="bilinear", padding_mode="zeros",
                          align_corners=True)[0, 0]
        hu.append(h.masked_fill(~valid_t[a], fill))
    return hu


def resample_cpu_grid(window, cfg, device, grid_fn, timer: StepTimer):
    """Steps 1-2 for a CPU grid backend.  Returns (hu list, valid_t list, world list [numpy f64])."""
    with timer.step("grid"):
        grid32, valid_np, world = grid_fn(window, cfg)
    with timer.step("h2d"):
        roi_t, grid_t, valid_t = h2d_cpu_grid(window, grid32, valid_np, device)
    with timer.step("grid_sample"):
        hu = grid_sample_stage(roi_t, grid_t, valid_t, cfg)
    return hu, valid_t, world


# --------------------------------------------------------------------------
# lesion (step 3): CPU float64 field (np64 / omp64 / cache) and GPU field (P1)
# --------------------------------------------------------------------------
def lesion_cpu(hu, world, window, plan, cfg, device):
    """Same code as recipe.build_sample step 3.  Modifies `hu` in place; returns targets list."""
    import torch
    n_ang = len(hu)
    shape = tuple(hu[0].shape)
    targets = []
    lesion = plan["lesion"]
    for a in range(n_ang):
        if lesion is None:
            targets.append(torch.zeros(shape, dtype=torch.uint8, device=device))
        else:
            w64 = recipe.lesion_field64(world[a], window, lesion)
            mask = (w64 >= cfg["lesion"]["mask_threshold"]).astype(np.uint8)
            w32 = torch.from_numpy(w64.astype(np.float32)).to(device)
            targets.append(torch.from_numpy(mask).to(device))
            hu[a] = hu[a] * (1.0 - w32) + w32 * float(lesion["hu_target"])
    return targets


def lesion_field_torch(world_t, window: dict, lesion: dict, dtype, device):
    """GPU version of recipe.lesion_field64 in the grid dtype.

    Blob centres mu are computed on the host in float64 with the NumPy expression of
    recipe.lesion_field64 (a handful of scalars), then cast to `dtype`.  The squared
    distance is summed explicitly as (dx^2 + dy^2) + dz^2, which is what
    `((world - mu) ** 2).sum(axis=-1)` does in NumPy for a length-3 axis.
    """
    import torch
    c, n, b = window["centers"], window["normals"], window["binormals"]
    w = torch.zeros(tuple(world_t.shape[:-1]), dtype=dtype, device=device)
    for bl in lesion["blobs"]:
        s = bl["s"]
        mu = c[s] + bl["r"] * (np.cos(bl["phi"]) * n[s] + np.sin(bl["phi"]) * b[s])
        mu_t = torch.from_numpy(np.ascontiguousarray(mu)).to(device=device, dtype=dtype)
        d = world_t - mu_t
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        d2 = (dx * dx + dy * dy) + dz * dz
        w = torch.maximum(w, torch.exp(-d2 / (2.0 * bl["sigma"] ** 2)))
    return w


def lesion_gpu(hu, world_t, window, plan, cfg, device, dtype):
    """world_t: [A,S,H,W,3] in `dtype` on the GPU.  Modifies `hu`; returns targets list."""
    import torch
    n_ang = len(hu)
    shape = tuple(hu[0].shape)
    targets = []
    lesion = plan["lesion"]
    thr = cfg["lesion"]["mask_threshold"]
    for a in range(n_ang):
        if lesion is None:
            targets.append(torch.zeros(shape, dtype=torch.uint8, device=device))
        else:
            w = lesion_field_torch(world_t[a], window, lesion, dtype, device)
            targets.append((w >= thr).to(torch.uint8))
            w32 = w.to(torch.float32)
            hu[a] = hu[a] * (1.0 - w32) + w32 * float(lesion["hu_target"])
    return targets


# --------------------------------------------------------------------------
# steps 4-5: augmentation + windowing (identical to recipe.build_sample)
# --------------------------------------------------------------------------
def finish_views(hu, valid_t, targets, plan, cfg, device, timer: StepTimer):
    import torch
    fill = float(cfg["grid"]["fill_hu"])
    shape = tuple(hu[0].shape)
    chunk = effective_noise_chunk(cfg)
    with timer.step("augment"):
        views = []
        for v in plan["views"]:
            a = v["angle_idx"]
            noise = recipe.view_noise(shape, v["noise_seed"], device, chunk)
            x = hu[a] * v["gain"] + v["offset_hu"] + v["noise_sigma_hu"] * noise
            views.append(x.masked_fill(~valid_t[a], fill))
    with timer.step("window"):
        n_ch = len(cfg["windowing"]["channels"])
        inputs = torch.empty((len(views), n_ch) + shape, dtype=torch.float32, device=device)
        for vi, x in enumerate(views):
            recipe.window_channels(x, cfg, out=inputs[vi])
        tgt = torch.stack([targets[v["angle_idx"]] for v in plan["views"]], dim=0)
    return inputs, tgt


# --------------------------------------------------------------------------
# P1: batched grid construction on the GPU
# --------------------------------------------------------------------------
def torch_grids(windows, cfg, device, dtype_name: str, timer: StepTimer | None = None):
    """Grid construction for several windows and all angles in one batched pass.

    Per-window geometry is stacked into batched tensors (centres/normals/binormals
    [B,S,3], origin/spacing/ROI offset/ROI size [B,3], inverse direction [B,3,3]);
    all arithmetic is elementwise with the same operation order as geometry.py, so in
    float64 the result is bit-identical to the NumPy reference (no op is fused: each
    torch op is its own kernel).  The sum over the three einsum products follows
    numerics.einsum_sum_order().

    Returns (grid [B,A,S,H,W,3] float32, valid [B,A,S,H,W] bool, world [B,A,S,H,W,3] dtype).
    """
    import torch
    timer = timer or StepTimer(False)
    dtype = {"float64": torch.float64, "float32": torch.float32}[dtype_name]
    gc = cfg["grid"]
    size, step = gc["size"], gc["offset_step_mm"]
    order = einsum_sum_order_or_default()
    f64 = np.float64

    with timer.step("h2d"):
        def T(x):
            return torch.from_numpy(np.ascontiguousarray(x, dtype=f64)).to(device=device, dtype=dtype)

        th = np.deg2rad(np.asarray(gc["angles_deg"], dtype=f64))
        cA = T(np.cos(th))[None, :, None, None]       # [1,A,1,1]
        sA = T(np.sin(th))[None, :, None, None]
        nsA = T(-np.sin(th))[None, :, None, None]
        o = T(G.grid_offsets(size, step))
        C = T(np.stack([w["centers"] for w in windows]))                       # [B,S,3]
        Nr = T(np.stack([w["normals"] for w in windows]))
        Bi = T(np.stack([w["binormals"] for w in windows]))
        origin = T(np.stack([np.asarray(w["origin"], dtype=f64).reshape(3) for w in windows]))
        dinv = T(np.stack([np.linalg.inv(np.asarray(w["direction"], dtype=f64).reshape(3, 3))
                           for w in windows]))                                  # [B,3,3]
        spacing = T(np.stack([np.asarray(w["spacing_xyz"], dtype=f64).reshape(3) for w in windows]))
        roi_off = T(np.stack([np.asarray(w["roi_offset_zyx"], dtype=f64)[::-1] for w in windows]))
        roi_size_np = np.stack([G.roi_axis_sizes_xyz(w["roi_shape_zyx"]) for w in windows])
        denom = T(np.maximum(roi_size_np - 1.0, 1.0))
        hi = T(roi_size_np - 1.0)

    with timer.step("grid"):
        # view_axes: n = c*N + s*B ; b = -s*N + c*B                [B,A,S,3]
        Nb, Bb = Nr[:, None], Bi[:, None]
        n = cA * Nb + sA * Bb
        b = nsA * Nb + cA * Bb
        # cpr_world: (C + o_j*n) + o_i*b                           [B,A,S,i,j,3]
        oj = o[None, None, None, None, :, None]
        oi = o[None, None, None, :, None, None]
        world = (C[:, None, :, None, None, :]
                 + oj * n[:, :, :, None, None, :]
                 + oi * b[:, :, :, None, None, :])
        rel = world - origin[:, None, None, None, None, :]
        comps, ok = [], None
        for a in range(3):
            p = [dinv[:, a, k][:, None, None, None, None] * rel[..., k] for k in range(3)]
            e = combine3(p[0], p[1], p[2], order)
            idx = e / spacing[:, a][:, None, None, None, None]
            ir = idx - roi_off[:, a][:, None, None, None, None]
            g = 2.0 * ir / denom[:, a][:, None, None, None, None] - 1.0
            v = (ir >= 0.0) & (ir <= hi[:, a][:, None, None, None, None])
            ok = v if ok is None else (ok & v)
            comps.append(g)
        grid = torch.stack(comps, dim=-1).to(torch.float32)
    return grid, ok, world


def sample_from_torch_grid(window, plan, cfg, device, timer, grid_b, valid_b, world_b, dtype_name):
    """Steps 2-5 for one sample whose grid came from `torch_grids` (grid_b etc. are the [A,...] slices).

    grid_sample stays per sample: ROI shapes differ between windows, so it cannot be batched.
    """
    import torch
    dtype = {"float64": torch.float64, "float32": torch.float32}[dtype_name]
    n_ang = grid_b.shape[0]
    with timer.step("h2d"):
        roi_t = torch.from_numpy(window["roi_hu"]).to(device)
    grid_t = [grid_b[a][None] for a in range(n_ang)]
    valid_t = [valid_b[a] for a in range(n_ang)]
    with timer.step("grid_sample"):
        hu = grid_sample_stage(roi_t, grid_t, valid_t, cfg)
    with timer.step("lesion"):
        targets = lesion_gpu(hu, world_b, window, plan, cfg, device, dtype)
    return finish_views(hu, valid_t, targets, plan, cfg, device, timer)
