"""Configuration loading (JSON) and hashing."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def default_config_path() -> Path:
    env = os.environ.get("EXACTLOAD_CONFIG")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "configs" / "default.json"


def load_config(path=None) -> dict:
    p = Path(path) if path else default_config_path()
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


OVERRIDES_KEY = "run_overrides"


def config_hash(cfg: dict) -> str:
    """SHA-256 of the canonical config JSON.  Run-time overrides (`run_overrides`, set by
    `apply_run_overrides`) are excluded, so the hash identifies the base config file and the
    HU cache built from it stays valid for every sweep point."""
    cfg = {k: v for k, v in cfg.items() if k != OVERRIDES_KEY}
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------
# run-time overrides (bench --micro-batch / --samples-per-window)
# --------------------------------------------------------------------------
def apply_run_overrides(cfg: dict, samples_per_window=None, micro_batch=None, noise_chunk=None) -> dict:
    """Record sweep overrides in `cfg["run_overrides"]` (in place) and return `cfg`.

    samples_per_window S: use the first S cross-sections of every window (S in 8..window_len,
        multiple of 8 so that the three stride-2 stages divide it); the lesion path_index range
        becomes [S/8, 7S/8).  S == window_len (64) is the unmodified recipe.
    micro_batch N: samples per forward/backward pass; N must divide the effective batch
        (samples_per_update, 8), accumulation steps = 8 / N.
    noise_chunk C: draw each view's Gaussian noise in consecutive chunks of C elements from its
        generator (recipe.view_noise), which makes the noise independent of the GPU model as long as
        C <= the device's RNG grid capacity (recipe.rng_grid_cap).  This changes the recipe: the
        reference for a run with C is B0 with the same C.  No override (or C >= elements per view)
        is the unmodified recipe.
    """
    ov = {}
    if samples_per_window is not None:
        wl = int(cfg["data"]["window_len"])
        s = int(samples_per_window)
        if not (8 <= s <= wl) or s % 8:
            raise ValueError(f"samples_per_window must be a multiple of 8 in [8, {wl}], got {s}")
        ov["samples_per_window"] = s
    if micro_batch is not None:
        spu = int(cfg["schedule"]["samples_per_update"])
        n = int(micro_batch)
        if n < 1 or spu % n:
            raise ValueError(f"micro_batch must divide samples_per_update={spu}, got {n}")
        ov["micro_batch"] = n
    if noise_chunk is not None:
        c = int(noise_chunk)
        if c < 1:
            raise ValueError(f"noise_chunk must be >= 1, got {c}")
        ov["noise_chunk"] = c
    if ov:
        cfg[OVERRIDES_KEY] = {**cfg.get(OVERRIDES_KEY, {}), **ov}
    return cfg


def effective_samples_per_window(cfg: dict) -> int:
    return int(cfg.get(OVERRIDES_KEY, {}).get("samples_per_window", cfg["data"]["window_len"]))


def effective_micro_batch(cfg: dict) -> int:
    return int(cfg.get(OVERRIDES_KEY, {}).get("micro_batch", cfg["schedule"]["micro_batch_samples"]))


def effective_noise_chunk(cfg: dict) -> int:
    """Noise chunk length C of the run; 0 = one torch.randn call per view (the B0 recipe)."""
    return int(cfg.get(OVERRIDES_KEY, {}).get("noise_chunk", 0))


def lesion_path_range(cfg: dict) -> tuple:
    """[lo, hi) of the lesion path index: cfg value, or [S/8, 7S/8) when S is overridden."""
    s = cfg.get(OVERRIDES_KEY, {}).get("samples_per_window")
    if s is None:
        lo, hi = cfg["lesion"]["path_index"]
        return int(lo), int(hi)
    return s // 8, 7 * s // 8
