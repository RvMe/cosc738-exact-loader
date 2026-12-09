"""Centreline geometry: arc-length resampling, rotation-minimising frames,
window cutting and CPR grid construction (DESIGN sections 2 and 3.1).

All coordinates are float64 NumPy; "world" means SimpleITK physical (LPS) mm.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# polyline resampling
# --------------------------------------------------------------------------
def polyline_length(points: np.ndarray) -> float:
    d = np.diff(points, axis=0)
    return float(np.sqrt((d * d).sum(axis=1)).sum())


def resample_arclength(points: np.ndarray, step: float = 0.5) -> np.ndarray:
    """Linear interpolation along the polyline at s = 0, step, 2*step, ... <= length.

    Zero-length segments (repeated points) are dropped first.
    """
    points = np.asarray(points, dtype=np.float64)
    seg = np.sqrt((np.diff(points, axis=0) ** 2).sum(axis=1))
    keep = np.concatenate([[True], seg > 1e-9])
    pts = points[keep]
    if len(pts) < 2:
        return pts.copy()
    seg = np.sqrt((np.diff(pts, axis=0) ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    n = int(np.floor(total / step + 1e-9)) + 1
    s = np.arange(n, dtype=np.float64) * step
    out = np.empty((n, 3), dtype=np.float64)
    for k in range(3):
        out[:, k] = np.interp(s, cum, pts[:, k])
    return out


def tangents(points: np.ndarray) -> np.ndarray:
    """Unit tangents by central differences (one-sided at the ends)."""
    t = np.gradient(points, axis=0)
    nrm = np.linalg.norm(t, axis=1, keepdims=True)
    return t / nrm


# --------------------------------------------------------------------------
# rotation-minimising frames (double reflection, Wang et al. 2008)
# --------------------------------------------------------------------------
def initial_normal(t0: np.ndarray) -> np.ndarray:
    e = np.zeros(3)
    e[int(np.argmin(np.abs(t0)))] = 1.0
    n = np.cross(t0, e)
    return n / np.linalg.norm(n)


def rmf_double_reflection(points: np.ndarray, t: np.ndarray, n0: np.ndarray) -> np.ndarray:
    """Propagate a normal along the curve; returns normals [N,3]."""
    npts = len(points)
    normals = np.empty((npts, 3), dtype=np.float64)
    r = np.asarray(n0, dtype=np.float64)
    normals[0] = r
    for i in range(npts - 1):
        v1 = points[i + 1] - points[i]
        c1 = float(v1 @ v1)
        r_l = r - (2.0 / c1) * float(v1 @ r) * v1
        t_l = t[i] - (2.0 / c1) * float(v1 @ t[i]) * v1
        v2 = t[i + 1] - t_l
        c2 = float(v2 @ v2)
        if c2 > 1e-30:
            r = r_l - (2.0 / c2) * float(v2 @ r_l) * v2
        else:
            r = r_l
        r = r - float(r @ t[i + 1]) * t[i + 1]  # remove numerical drift
        r = r / np.linalg.norm(r)
        normals[i + 1] = r
    return normals


def build_frames(samples: np.ndarray):
    """Return (tangents T, normals N, binormals B), each [n,3], B = T x N."""
    t = tangents(samples)
    n = rmf_double_reflection(samples, t, initial_normal(t[0]))
    b = np.cross(t, n)
    return t, n, b


# --------------------------------------------------------------------------
# window cutting
# --------------------------------------------------------------------------
def window_starts(n_samples: int, length: int = 64, stride: int = 32):
    """Start indices of windows lying fully inside a path of n_samples samples."""
    return list(range(0, n_samples - length + 1, stride))


# --------------------------------------------------------------------------
# CPR grid (DESIGN 3.1)
# --------------------------------------------------------------------------
def grid_offsets(size: int = 40, step: float = 0.5) -> np.ndarray:
    k = np.arange(size, dtype=np.float64)
    return (k - (size / 2.0 - 0.5)) * step  # (k - 19.5) * 0.5 for size 40


def view_axes(normals: np.ndarray, binormals: np.ndarray, theta_deg: float):
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    n = c * normals + s * binormals
    b = -s * normals + c * binormals
    return n, b


def cpr_world(centers, normals, binormals, theta_deg, size=40, step=0.5):
    """world[s, i, j] = c_s + o_j * n_s + o_i * b_s  -> [S, size, size, 3]."""
    n, b = view_axes(normals, binormals, theta_deg)
    o = grid_offsets(size, step)
    world = (
        centers[:, None, None, :]
        + o[None, None, :, None] * n[:, None, None, :]
        + o[None, :, None, None] * b[:, None, None, :]
    )
    return world


def world_to_index(world, origin, direction, spacing):
    """Continuous voxel index (x, y, z): inv(direction) @ (world - origin) / spacing."""
    d = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    dinv = np.linalg.inv(d)
    rel = np.asarray(world, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    idx = np.einsum("ab,...b->...a", dinv, rel)
    return idx / np.asarray(spacing, dtype=np.float64)


def index_to_world(idx_xyz, origin, direction, spacing):
    d = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    sc = np.asarray(idx_xyz, dtype=np.float64) * np.asarray(spacing, dtype=np.float64)
    return np.einsum("ab,...b->...a", d, sc) + np.asarray(origin, dtype=np.float64)


def roi_axis_sizes_xyz(roi_shape_zyx):
    z, y, x = roi_shape_zyx
    return np.array([x, y, z], dtype=np.float64)


def normalise_index(idx_roi_xyz: np.ndarray, roi_shape_zyx) -> np.ndarray:
    """Map ROI-relative continuous voxel indices to [-1, 1], align_corners=True."""
    size = roi_axis_sizes_xyz(roi_shape_zyx)
    denom = np.maximum(size - 1.0, 1.0)
    return 2.0 * idx_roi_xyz / denom - 1.0


def denormalise_index(grid_xyz: np.ndarray, roi_shape_zyx) -> np.ndarray:
    size = roi_axis_sizes_xyz(roi_shape_zyx)
    denom = np.maximum(size - 1.0, 1.0)
    return (grid_xyz + 1.0) * 0.5 * denom


def valid_mask(idx_roi_xyz: np.ndarray, roi_shape_zyx) -> np.ndarray:
    size = roi_axis_sizes_xyz(roi_shape_zyx)
    return np.all((idx_roi_xyz >= 0.0) & (idx_roi_xyz <= size - 1.0), axis=-1)


def cpr_index_full(centers, normals, binormals, theta_deg, origin, direction, spacing,
                   size=40, step=0.5):
    """World positions and continuous voxel indices (whole-volume xyz)."""
    world = cpr_world(centers, normals, binormals, theta_deg, size, step)
    idx = world_to_index(world, origin, direction, spacing)
    return world, idx


def roi_bounds_xyz(idx_list, volume_size_xyz, pad=2):
    """[floor(min)-pad, ceil(max)+pad] per axis (inclusive), clipped to the volume.

    idx_list: iterable of [..., 3] arrays (xyz continuous indices for each angle).
    Returns (lo_xyz, hi_xyz) int64, hi inclusive. Raises if the ROI is empty.
    """
    mins = np.min([a.reshape(-1, 3).min(axis=0) for a in idx_list], axis=0)
    maxs = np.max([a.reshape(-1, 3).max(axis=0) for a in idx_list], axis=0)
    lo = np.floor(mins).astype(np.int64) - pad
    hi = np.ceil(maxs).astype(np.int64) + pad
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.asarray(volume_size_xyz, dtype=np.int64) - 1)
    if np.any(hi < lo):
        raise ValueError("ROI lies outside the volume")
    return lo, hi


def build_grid64(window: dict, theta_deg: float, size: int = 40, step: float = 0.5):
    """float64 grid construction for one angle of one prepared window.

    window: dict with centers, normals, binormals, origin, direction, spacing_xyz,
            roi_offset_zyx, roi_shape_zyx.
    Returns dict: world [S,size,size,3], idx_roi [S,size,size,3] (xyz, ROI-relative),
    grid [S,size,size,3] normalised (x,y,z order for grid_sample), valid [S,size,size] bool.
    """
    world, idx_full = cpr_index_full(
        window["centers"], window["normals"], window["binormals"], theta_deg,
        window["origin"], window["direction"], window["spacing_xyz"], size, step)
    off_zyx = np.asarray(window["roi_offset_zyx"], dtype=np.float64)
    off_xyz = off_zyx[::-1]
    idx_roi = idx_full - off_xyz
    grid = normalise_index(idx_roi, window["roi_shape_zyx"])
    valid = valid_mask(idx_roi, window["roi_shape_zyx"])
    return {"world": world, "idx_roi": idx_roi, "grid": grid, "valid": valid}
