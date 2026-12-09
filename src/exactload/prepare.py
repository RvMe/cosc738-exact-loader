"""Offline window preparation (DESIGN section 2). CPU only, not part of the timed loop.

    python -m exactload.prepare --cases data/cases.txt \
        --root /path/to/ImageCAS-X_800 --out /path/to/windows-v1

Reads ONLY  <root>/volumes_native/<id>.img.nii.gz  and
            <root>/centerlines_reference/<id>.coronary_{left,right}_centerline.vtk
SimpleITK / scipy are imported lazily (they are needed here only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import geometry as G
from .config import config_hash, load_config
from .vtkio import cell_polylines

TREES = ("left", "right")


def physical_from_convention(points: np.ndarray, convention: str) -> np.ndarray:
    """Map centreline coordinates to SimpleITK physical (LPS) coordinates."""
    if convention == "LPS":
        return points.copy()
    if convention == "RAS":
        out = points.copy()
        out[:, 0] *= -1.0
        out[:, 1] *= -1.0
        return out
    raise ValueError(convention)


def sample_hu(vol_zyx, points_phys, origin, direction, spacing, cval=-1024.0):
    """Trilinear HU at physical points (outside the volume -> cval)."""
    from scipy.ndimage import map_coordinates
    idx = G.world_to_index(points_phys, origin, direction, spacing)  # x,y,z
    coords = np.stack([idx[:, 2], idx[:, 1], idx[:, 0]], axis=0)
    return map_coordinates(vol_zyx, coords, order=1, mode="constant", cval=cval)


def alignment_check(vol_zyx, all_points, origin, direction, spacing, cfg):
    """Try LPS then RAS; return (convention, median_hu, medians_of_all_conventions) or raise.

    The first convention (in configured order) whose median centreline HU passes is
    used; the medians of all conventions are kept in the report as a discriminativeness check.
    """
    thr = cfg["data"]["alignment_min_median_hu"]
    tried = {}
    chosen = None
    for conv in cfg["data"]["conventions_in_order"]:
        pts = physical_from_convention(all_points, conv)
        med = float(np.median(sample_hu(vol_zyx, pts, origin, direction, spacing)))
        tried[conv] = med
        if chosen is None and med >= thr:
            chosen = conv
    if chosen is None:
        raise RuntimeError(f"alignment check failed for both conventions: {tried}")
    return chosen, tried[chosen], tried


def window_id_of(case, tree, cell, start) -> str:
    return f"{case}_{tree}_c{cell:02d}_s{start:04d}"


def write_window_npz(path: Path, arrays: dict) -> tuple:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, **arrays)  # uncompressed
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
    return n, h.hexdigest()


def windows_for_path(samples, vol_zyx, origin, direction, spacing, cfg):
    """Yield (start, arrays dict) for each window of one resampled path."""
    dcfg, gcfg = cfg["data"], cfg["grid"]
    wl, stride = dcfg["window_len"], dcfg["window_stride"]
    _, normals, binormals = G.build_frames(samples)
    vol_size_xyz = np.array([vol_zyx.shape[2], vol_zyx.shape[1], vol_zyx.shape[0]])
    for start in G.window_starts(len(samples), wl, stride):
        sl = slice(start, start + wl)
        c, n, b = samples[sl], normals[sl], binormals[sl]
        idxs = []
        for theta in gcfg["angles_deg"]:
            _, idx = G.cpr_index_full(c, n, b, theta, origin, direction, spacing,
                                      gcfg["size"], gcfg["offset_step_mm"])
            idxs.append(idx)
        lo, hi = G.roi_bounds_xyz(idxs, vol_size_xyz, dcfg["roi_pad_voxels"])
        roi = np.ascontiguousarray(
            vol_zyx[lo[2]:hi[2] + 1, lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]).astype(np.int16, copy=False)
        yield start, {
            "roi_hu": roi,
            "roi_offset_zyx": np.array([lo[2], lo[1], lo[0]], dtype=np.int64),
            "spacing_xyz": np.asarray(spacing, dtype=np.float64),
            "origin": np.asarray(origin, dtype=np.float64),
            "direction": np.asarray(direction, dtype=np.float64).reshape(3, 3),
            "centers": np.ascontiguousarray(c),
            "normals": np.ascontiguousarray(n),
            "binormals": np.ascontiguousarray(b),
        }


def prepare_paths(vol_zyx, origin, direction, spacing, case, tree_paths, out_dir, cfg,
                  convention="LPS", jsonl=None):
    """Write all windows for one case.

    tree_paths: dict tree -> list of (cell_index, polyline [m,3] in PHYSICAL (LPS) mm),
    already filtered to arc length >= min_path_mm.
    Returns list of index records.
    """
    out_dir = Path(out_dir)
    records = []
    for tree, paths in tree_paths.items():
        for cell, poly in paths:
            samples = G.resample_arclength(poly, cfg["data"]["path_step_mm"])
            for start, arrays in windows_for_path(samples, vol_zyx, origin, direction, spacing, cfg):
                wid = window_id_of(case, tree, cell, start)
                rel = f"{case}/{wid}.npz"
                nbytes, sha = write_window_npz(out_dir / rel, arrays)
                rec = {
                    "window_id": wid, "case": str(case), "tree": tree, "cell": int(cell),
                    "start": int(start), "roi_shape": [int(s) for s in arrays["roi_hu"].shape],
                    "bytes": int(nbytes), "sha256": sha, "file": rel, "convention": convention,
                }
                records.append(rec)
                if jsonl is not None:
                    jsonl.write(json.dumps(rec) + "\n")
                    jsonl.flush()
    return records


def read_volume(path):
    import SimpleITK as sitk
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)  # z, y, x
    if arr.dtype != np.int16:
        lo, hi = arr.min(), arr.max()
        if lo < -32768 or hi > 32767:
            raise ValueError(f"volume {path} does not fit int16 ({lo}, {hi})")
        arr = arr.astype(np.int16)
    return arr, img.GetOrigin(), img.GetDirection(), img.GetSpacing()


def process_case(case, root, out_dir, cfg, jsonl):
    root = Path(root)
    vol_path = root / "volumes_native" / f"{case}.img.nii.gz"
    t0 = time.perf_counter()
    vol, origin, direction, spacing = read_volume(vol_path)
    trees = {}
    all_pts = []
    for tree in TREES:
        p = root / "centerlines_reference" / f"{case}.coronary_{tree}_centerline.vtk"
        if not p.exists():
            continue
        polys = cell_polylines(p)
        trees[tree] = polys
        all_pts.extend(polys)
    if not trees:
        raise RuntimeError(f"case {case}: no centreline files")
    all_points = np.concatenate(all_pts, axis=0)
    conv, med, tried = alignment_check(vol, all_points, origin, direction, spacing, cfg)

    tree_paths, n_paths = {}, 0
    for tree, polys in trees.items():
        sel = []
        for ci, poly in enumerate(polys):
            phys = physical_from_convention(poly, conv)
            if G.polyline_length(phys) >= cfg["data"]["min_path_mm"]:
                sel.append((ci, phys))
        tree_paths[tree] = sel
        n_paths += len(sel)
    recs = prepare_paths(vol, origin, direction, spacing, case, tree_paths, out_dir, cfg, conv, jsonl)
    return {
        "case": str(case), "convention": conv, "median_centreline_hu": med,
        "median_hu_tried": tried, "n_paths": n_paths, "n_windows": len(recs),
        "bytes": int(sum(r["bytes"] for r in recs)),
        "volume_shape_zyx": [int(s) for s in vol.shape],
        "spacing_xyz": [float(s) for s in spacing],
        "direction": [float(d) for d in direction],
        "roi_shapes": [r["roi_shape"] for r in recs],
        "seconds": time.perf_counter() - t0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True, help="text file with one case id per line")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-cases", type=int, default=None, help="debug: only the first N cases")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cases = [ln.strip() for ln in open(args.cases, encoding="utf-8") if ln.strip()]
    if args.max_cases:
        cases = cases[:args.max_cases]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    per_case = []
    with open(out / "windows.jsonl", "w", encoding="utf-8") as jl:
        for i, case in enumerate(cases):
            rep = process_case(case, args.root, out, cfg, jl)
            per_case.append(rep)
            print(f"[{i + 1}/{len(cases)}] case {case}: {rep['convention']} medHU={rep['median_centreline_hu']:.0f} "
                  f"paths={rep['n_paths']} windows={rep['n_windows']} "
                  f"{rep['bytes'] / 1e6:.0f} MB {rep['seconds']:.1f}s", flush=True)
    wall = time.perf_counter() - t_start

    shapes = np.array([s for c in per_case for s in c["roi_shapes"]], dtype=np.int64)
    vox = shapes.prod(axis=1) if len(shapes) else np.zeros(0)
    summary = {
        "design_version": cfg.get("design_version"), "config_hash": config_hash(cfg),
        "n_cases": len(per_case),
        "conventions": {k: sum(1 for c in per_case if c["convention"] == k) for k in ("LPS", "RAS")},
        "total_paths": sum(c["n_paths"] for c in per_case),
        "total_windows": sum(c["n_windows"] for c in per_case),
        "total_bytes": sum(c["bytes"] for c in per_case),
        "roi_shape_zyx": {
            "min": shapes.min(axis=0).tolist() if len(shapes) else None,
            "median": np.median(shapes, axis=0).tolist() if len(shapes) else None,
            "max": shapes.max(axis=0).tolist() if len(shapes) else None,
            "voxels_min": int(vox.min()) if len(vox) else None,
            "voxels_median": float(np.median(vox)) if len(vox) else None,
            "voxels_max": int(vox.max()) if len(vox) else None,
        },
        "wall_time_s": wall,
        "python": sys.version.split()[0], "host": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", ""),
    }
    for c in per_case:
        c.pop("roi_shapes", None)
    with open(out / "prepare_report.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "cases": per_case}, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
