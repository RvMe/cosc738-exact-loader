"""Synthetic prepared windows for tests (no patient data).

Builds a random-speckle int16 volume with a bright tube along synthetic paths
and runs the *same* window-cutting code as `prepare.py`, so the on-disk format
is identical.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import geometry as G
from .config import load_config
from .prepare import prepare_paths


def helix(centre, radius=5.0, pitch=12.0, length_mm=80.0, phase=0.0, n_dense=4000):
    per_turn = np.hypot(2 * np.pi * radius, pitch)
    turns = length_mm / per_turn
    th = np.linspace(0, 2 * np.pi * turns, n_dense) + phase
    z = pitch * (th - phase) / (2 * np.pi)
    p = np.stack([radius * np.cos(th), radius * np.sin(th), z - z.mean()], axis=1)
    return p + np.asarray(centre)


def arc_curve(centre, length_mm=90.0, n_dense=3000):
    s = np.linspace(-length_mm / 2, length_mm / 2, n_dense)
    p = np.stack([0.002 * s ** 2 - 2.0, 3.0 * np.sin(s / 20.0), s * 0.45], axis=1)
    return p + np.asarray(centre)


def make_case(out_dir, case, cfg, seed=0, shape_zyx=(140, 130, 130),
              spacing=(0.4, 0.4, 0.5), origin=(-30.0, 40.0, -20.0),
              direction=(-1, 0, 0, 0, -1, 0, 0, 0, 1), jsonl=None):
    rng = np.random.default_rng(seed)
    vol = rng.integers(-200, 600, size=shape_zyx, dtype=np.int16)
    D = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    ext = np.array([shape_zyx[2], shape_zyx[1], shape_zyx[0]]) * np.asarray(spacing)
    centre = np.asarray(origin) + D @ (0.5 * ext)
    paths = {"left": [(0, helix(centre, phase=0.3 * seed)), (1, arc_curve(centre))],
             "right": [(0, helix(centre + np.array([1.0, 0.5, 0.0]), radius=4.0, phase=1.0))]}
    return prepare_paths(vol, origin, D, spacing, case, paths, out_dir, cfg, "LPS", jsonl)


def make_synthetic_windows(out_dir, cases=("syn1", "syn2"), cfg=None):
    cfg = cfg or load_config()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    with open(out / "windows.jsonl", "w", encoding="utf-8") as jl:
        for i, c in enumerate(cases):
            recs += make_case(out, c, cfg, seed=i + 1, jsonl=jl)
    return recs
