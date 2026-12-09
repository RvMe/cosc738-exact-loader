"""Prepared-window index (windows.jsonl) and .npz reading."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_COLD_SEEN: set = set()


def cold_supported() -> bool:
    return hasattr(os, "posix_fadvise")


def reset_cold_state() -> None:
    _COLD_SEEN.clear()


@dataclass(frozen=True)
class WindowEntry:
    window_id: str
    case: str
    tree: str
    cell: int
    start: int
    roi_shape: tuple
    nbytes: int
    sha256: str
    file: str
    convention: str


class WindowIndex:
    """Ordered list of prepared windows (order == windows.jsonl order)."""

    def __init__(self, root, entries):
        self.root = Path(root)
        self.entries = list(entries)

    @classmethod
    def load(cls, root, cases=None):
        root = Path(root)
        entries = []
        with open(root / "windows.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if cases is not None and str(d["case"]) not in {str(c) for c in cases}:
                    continue
                entries.append(WindowEntry(
                    window_id=d["window_id"], case=str(d["case"]), tree=d["tree"],
                    cell=int(d["cell"]), start=int(d["start"]),
                    roi_shape=tuple(d["roi_shape"]), nbytes=int(d["bytes"]),
                    sha256=d["sha256"], file=d["file"], convention=d.get("convention", "")))
        return cls(root, entries)

    def __len__(self):
        return len(self.entries)

    def path(self, i: int) -> Path:
        return self.root / self.entries[i].file

    def window_ids(self):
        return [e.window_id for e in self.entries]

    def total_bytes(self):
        return sum(e.nbytes for e in self.entries)


def read_file_bytes(path) -> int:
    """Read a file completely (used to warm the page cache)."""
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            n += len(b)
    return n


def trim_window(w: dict, n_samples) -> dict:
    """Keep the first `n_samples` cross-sections (centers/normals/binormals); no-op when None or >= S."""
    if n_samples is not None and n_samples < w["centers"].shape[0]:
        for k in ("centers", "normals", "binormals"):
            w[k] = np.ascontiguousarray(w[k][:n_samples])
    return w


def load_window_file(path, cold: bool = False, n_samples=None) -> dict:
    """Read one window .npz into plain NumPy arrays.

    cold: on platforms with posix_fadvise, drop the file from the page cache
    before its first read in this process (DESIGN section 7).
    n_samples: use only the first n_samples cross-sections (bench --samples-per-window).
    """
    path = str(path)
    with open(path, "rb") as f:
        if cold and cold_supported() and path not in _COLD_SEEN:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        _COLD_SEEN.add(path)
        with np.load(f) as z:
            w = {k: z[k] for k in z.files}
    w["roi_shape_zyx"] = tuple(int(s) for s in w["roi_hu"].shape)
    w["direction"] = np.asarray(w["direction"], dtype=np.float64).reshape(3, 3)
    return trim_window(w, n_samples)
