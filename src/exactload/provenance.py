"""Provenance hashing (DESIGN section 3.7).

Per sample: SHA-256 of the canonical-JSON logical record, of the input bytes
(C-contiguous little-endian float32) and of the target bytes (uint8).
Run level: chained digests  H_k = SHA256(H_{k-1} || d_k)  with H_0 = 32 zero
bytes, one chain each for the logical, input and target streams, in
(update, slot) order over every sample produced by the run (warm-up included).
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

H0 = b"\x00" * 32


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def sha256_bytes(b) -> str:
    return hashlib.sha256(b).hexdigest()


def digest_logical(record: dict) -> str:
    return sha256_bytes(canonical_json(record))


def digest_array(arr: np.ndarray) -> str:
    """SHA-256 of the C-contiguous little-endian bytes of a NumPy array."""
    a = np.ascontiguousarray(arr)
    if a.dtype.byteorder == ">" or (a.dtype.byteorder == "=" and sys.byteorder == "big"):
        a = a.astype(a.dtype.newbyteorder("<"))
    return hashlib.sha256(a.data).hexdigest()


def digest_tensor(t) -> str:
    """Device-to-host copy followed by SHA-256 (the cost B0 charges to hashing)."""
    return digest_array(t.detach().cpu().numpy())


class Chain:
    def __init__(self):
        self.h = H0
        self.count = 0

    def update(self, hexdigest: str) -> None:
        self.h = hashlib.sha256(self.h + bytes.fromhex(hexdigest)).digest()
        self.count += 1

    def hexdigest(self) -> str:
        return self.h.hex()


def chain_all(sample_digests) -> dict:
    """sample_digests: iterable of dicts with keys logical/input/target (hex)."""
    cl, ci, ct = Chain(), Chain(), Chain()
    for d in sample_digests:
        cl.update(d["logical"])
        ci.update(d["input"])
        ct.update(d["target"])
    return {"logical": cl.hexdigest(), "input": ci.hexdigest(), "target": ct.hexdigest(),
            "n_samples": cl.count}
