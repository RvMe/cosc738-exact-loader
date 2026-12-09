"""Minimal reader for legacy VTK 5.x BINARY POLYDATA centreline files.

Layout handled (as written by the VTK 9 legacy writer):

    # vtk DataFile Version 5.1
    <title>
    BINARY
    DATASET POLYDATA
    POINTS <n> float|double          followed by big-endian xyz
    LINES <n_offsets = ncells+1> <nconn>
    OFFSETS vtktypeint64             followed by (n_offsets) big-endian int64
    CONNECTIVITY vtktypeint64        followed by nconn big-endian int64
    POINT_DATA ... (ignored)

"""
from __future__ import annotations

import numpy as np

_INT_TYPES = {"vtktypeint64": ">i8", "vtktypeint32": ">i4", "int": ">i4", "long": ">i8"}
_FLOAT_TYPES = {"float": ">f4", "double": ">f8"}


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def readline(self) -> str:
        end = self.data.find(b"\n", self.pos)
        if end < 0:
            line = self.data[self.pos:]
            self.pos = len(self.data)
        else:
            line = self.data[self.pos:end]
            self.pos = end + 1
        return line.decode("ascii", errors="replace").strip()

    def next_nonblank(self) -> str:
        while self.pos < len(self.data):
            line = self.readline()
            if line:
                return line
        return ""

    def read_array(self, dtype: str, count: int) -> np.ndarray:
        nbytes = np.dtype(dtype).itemsize * count
        if self.pos + nbytes > len(self.data):
            raise ValueError("truncated VTK file")
        arr = np.frombuffer(self.data, dtype=dtype, count=count, offset=self.pos)
        self.pos += nbytes
        return arr


def read_vtk_polydata(path):
    """Return (points float64 [n,3], cells: list of int64 index arrays)."""
    with open(path, "rb") as f:
        data = f.read()
    r = _Reader(data)
    magic = r.readline()
    if not magic.startswith("# vtk DataFile"):
        raise ValueError(f"not a legacy VTK file: {magic!r}")
    r.readline()  # title
    fmt = r.readline().upper()
    if fmt == "ASCII":
        return _read_ascii(data[r.pos:].decode("ascii", errors="replace"))
    if fmt != "BINARY":
        raise ValueError(f"unsupported VTK file format {fmt!r}")
    if r.readline().upper() != "DATASET POLYDATA":
        raise ValueError("only DATASET POLYDATA is supported")

    points = None
    cells = []
    while r.pos < len(data):
        line = r.next_nonblank()
        if not line:
            break
        tok = line.split()
        key = tok[0].upper()
        if key == "POINTS":
            n = int(tok[1])
            dt = _FLOAT_TYPES[tok[2].lower()]
            points = r.read_array(dt, 3 * n).astype(np.float64).reshape(n, 3)
        elif key == "LINES":
            n_offsets, nconn = int(tok[1]), int(tok[2])
            hdr = r.next_nonblank().split()
            if hdr[0].upper() != "OFFSETS":
                raise ValueError("expected OFFSETS (VTK 5.x file format)")
            offsets = r.read_array(_INT_TYPES[hdr[1].lower()], n_offsets).astype(np.int64)
            hdr = r.next_nonblank().split()
            if hdr[0].upper() != "CONNECTIVITY":
                raise ValueError("expected CONNECTIVITY")
            conn = r.read_array(_INT_TYPES[hdr[1].lower()], nconn).astype(np.int64)
            if offsets[-1] != nconn:
                raise ValueError("offsets/connectivity mismatch")
            cells = [conn[offsets[i]:offsets[i + 1]].copy() for i in range(len(offsets) - 1)]
            break  # everything after LINES (POINT_DATA, FIELD, ...) is ignored
        elif key in ("POINT_DATA", "CELL_DATA", "FIELD"):
            break
        else:
            raise ValueError(f"unsupported section before LINES: {line!r}")
    if points is None:
        raise ValueError("no POINTS section")
    return points, cells


def _read_ascii(text: str):
    """ASCII legacy polydata (same VTK 5.x section layout, whitespace separated)."""
    tok = text.split()
    if tok[:2] != ["DATASET", "POLYDATA"]:
        raise ValueError("only DATASET POLYDATA is supported")
    i = 2
    points = None
    cells = []
    while i < len(tok):
        key = tok[i].upper()
        if key == "POINTS":
            n = int(tok[i + 1])
            i += 3
            points = np.array(tok[i:i + 3 * n], dtype=np.float64).reshape(n, 3)
            i += 3 * n
        elif key == "LINES":
            n_offsets, nconn = int(tok[i + 1]), int(tok[i + 2])
            i += 3
            if tok[i].upper() != "OFFSETS":
                raise ValueError("expected OFFSETS (VTK 5.x file format)")
            i += 2
            offsets = np.array(tok[i:i + n_offsets], dtype=np.int64)
            i += n_offsets
            if tok[i].upper() != "CONNECTIVITY":
                raise ValueError("expected CONNECTIVITY")
            i += 2
            conn = np.array(tok[i:i + nconn], dtype=np.int64)
            if offsets[-1] != nconn:
                raise ValueError("offsets/connectivity mismatch")
            cells = [conn[offsets[k]:offsets[k + 1]].copy() for k in range(len(offsets) - 1)]
            break
        elif key in ("POINT_DATA", "CELL_DATA", "FIELD"):
            break
        else:
            raise ValueError(f"unsupported section before LINES: {tok[i]!r}")
    if points is None:
        raise ValueError("no POINTS section")
    return points, cells


def cell_polylines(path):
    """Each polyline cell as an [m,3] float64 array of points."""
    pts, cells = read_vtk_polydata(path)
    return [pts[c] for c in cells]


def write_vtk_polydata(path, points, cells):
    """Write a legacy VTK 5.1 BINARY polydata (used by tests)."""
    points = np.asarray(points).astype(">f4").reshape(-1, 3)
    offsets = np.zeros(len(cells) + 1, dtype=">i8")
    for i, c in enumerate(cells):
        offsets[i + 1] = offsets[i] + len(c)
    conn = (np.concatenate([np.asarray(c) for c in cells]) if cells else np.zeros(0, np.int64)).astype(">i8")
    with open(path, "wb") as f:
        f.write(b"# vtk DataFile Version 5.1\nvtk output\nBINARY\nDATASET POLYDATA\n")
        f.write(f"POINTS {len(points)} float\n".encode())
        f.write(points.tobytes())
        f.write(f"\nLINES {len(offsets)} {len(conn)}\nOFFSETS vtktypeint64\n".encode())
        f.write(offsets.tobytes())
        f.write(b"\nCONNECTIVITY vtktypeint64\n")
        f.write(conn.tobytes())
        f.write(b"\n")
