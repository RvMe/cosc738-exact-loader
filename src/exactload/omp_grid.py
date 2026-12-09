"""ctypes wrapper for the B3 OpenMP grid library (csrc/grid_omp.c).

Build it first with `python scripts/build_omp.py`.  `OmpGrid(fma=False)` loads
libexl_grid_omp (b3, -ffp-contract=off); `OmpGrid(fma=True)` loads the
contraction-allowed build (b3fma).  The thread count is controlled by the
OMP_NUM_THREADS environment variable (read by the OpenMP runtime at load time).
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import geometry as G
from .numerics import einsum_sum_order_or_default

ROOT = Path(__file__).resolve().parents[2]
_DLL_DIRS_ADDED = []


def default_build_dir() -> Path:
    return Path(os.environ.get("EXACTLOAD_OMP_BUILD", ROOT / "build"))


class OmpGrid:
    def __init__(self, fma: bool = False, build_dir=None):
        bd = Path(build_dir) if build_dir else default_build_dir()
        rec_path = bd / "omp_build.json"
        if not rec_path.exists():
            raise FileNotFoundError(f"{rec_path} not found; run `python scripts/build_omp.py` first")
        rec = json.load(open(rec_path))
        key = "b3fma" if fma else "b3"
        self.build_key = key
        self.flags = rec["builds"][key]["flags"]
        lib_path = bd / rec["builds"][key]["lib"]
        if sys.platform == "win32":
            for d in rec.get("dll_dirs", []):
                if d not in _DLL_DIRS_ADDED and Path(d).is_dir():
                    os.add_dll_directory(d)
                    _DLL_DIRS_ADDED.append(d)
        self.lib = ctypes.CDLL(str(lib_path))
        c_dp, c_fp, c_u8p = (ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float),
                             ctypes.POINTER(ctypes.c_uint8))
        self.lib.exl_build_grids.argtypes = [ctypes.c_int] * 4 + [c_dp] * 10 + [c_dp, c_fp, c_u8p]
        self.lib.exl_build_grids.restype = None
        self.lib.exl_omp_threads.restype = ctypes.c_int
        self.lib.exl_build_info.restype = ctypes.c_char_p
        self.sum_order = einsum_sum_order_or_default()

    # -- metadata ---------------------------------------------------------
    @property
    def threads(self) -> int:
        return int(self.lib.exl_omp_threads())

    @property
    def build_info(self) -> str:
        return self.lib.exl_build_info().decode()

    # -- main entry -------------------------------------------------------
    def build(self, window: dict, angles_deg, size: int = 40, step: float = 0.5):
        """Both angles of one window.

        Returns (grid32, valid, world): lists over angles of
          grid32 [1,S,size,size,3] float32 (contiguous, ready for grid_sample),
          valid  [S,size,size] bool, world [S,size,size,3] float64.
        The inverse direction matrix, offsets, cos/sin are computed by NumPy exactly
        as in geometry.py and passed in.
        """
        f64 = np.float64
        centers = np.ascontiguousarray(window["centers"], dtype=f64)
        nrm = np.ascontiguousarray(window["normals"], dtype=f64)
        binm = np.ascontiguousarray(window["binormals"], dtype=f64)
        S = centers.shape[0]
        th = np.deg2rad(np.asarray(angles_deg, dtype=f64))
        cs = np.ascontiguousarray(np.stack([np.cos(th), np.sin(th)], axis=1))
        offs = np.ascontiguousarray(G.grid_offsets(size, step))
        origin = np.ascontiguousarray(window["origin"], dtype=f64).reshape(3)
        dinv = np.ascontiguousarray(np.linalg.inv(np.asarray(window["direction"], dtype=f64).reshape(3, 3)))
        spacing = np.ascontiguousarray(window["spacing_xyz"], dtype=f64).reshape(3)
        roi_off = np.ascontiguousarray(np.asarray(window["roi_offset_zyx"], dtype=f64)[::-1])
        roi_size = np.ascontiguousarray(G.roi_axis_sizes_xyz(window["roi_shape_zyx"]))
        A = len(angles_deg)
        world = np.empty((A, S, size, size, 3), dtype=f64)
        grid = np.empty((A, S, size, size, 3), dtype=np.float32)
        valid = np.empty((A, S, size, size), dtype=np.uint8)

        def dp(x):
            return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        self.lib.exl_build_grids(
            A, S, size, int(self.sum_order),
            dp(centers), dp(nrm), dp(binm), dp(cs), dp(offs), dp(origin), dp(dinv), dp(spacing),
            dp(roi_off), dp(roi_size), dp(world),
            grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        grid32 = [np.ascontiguousarray(grid[a][None]) for a in range(A)]
        valid_b = [valid[a].view(np.bool_) for a in range(A)]
        worlds = [world[a] for a in range(A)]
        return grid32, valid_b, worlds
