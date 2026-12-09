"""B1 on-disk cache of the resampled HU (DESIGN section 5, step-2 output).

One uncompressed `.npz` per window (same relative path as the window file) holding

    hu       float32 [A,S,H,W]  resampled HU per angle, invalid voxels already set to the fill value
    valid    bool    [A,S,H,W]  voxel lies inside the ROI
    centers, normals, binormals  float64 [S,3]   (needed to recompute lesion world positions)

`cache_report.json` in the cache directory records the one-time build cost.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .windows import _COLD_SEEN, cold_supported

REPORT = "cache_report.json"


def cache_file(cache_dir, window_file: str) -> Path:
    return Path(cache_dir) / Path(window_file).with_suffix(".npz")


def save_entry(path, hu, valid, window) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, hu=hu, valid=valid, centers=window["centers"], normals=window["normals"],
             binormals=window["binormals"])
    return path.stat().st_size


def load_entry(path, cold: bool = False, n_samples=None) -> dict:
    path = str(path)
    with open(path, "rb") as f:
        if cold and cold_supported() and path not in _COLD_SEEN:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        _COLD_SEEN.add(path)
        with np.load(f) as z:
            e = {k: z[k] for k in z.files}
    if n_samples is not None and n_samples < e["centers"].shape[0]:
        e["hu"] = np.ascontiguousarray(e["hu"][:, :n_samples])
        e["valid"] = np.ascontiguousarray(e["valid"][:, :n_samples])
        for k in ("centers", "normals", "binormals"):
            e[k] = np.ascontiguousarray(e[k][:n_samples])
    return e


def load_report(cache_dir) -> dict:
    p = Path(cache_dir) / REPORT
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; build the cache with "
                                f"`python -m exactload.cache_build --windows <dir> --out {cache_dir}`")
    with open(p) as f:
        return json.load(f)
