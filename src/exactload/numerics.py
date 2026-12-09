"""Numerical facts about the B0 reference that other variants must mirror.

`G.world_to_index` multiplies by the inverse direction matrix with
`np.einsum("ab,...b->...a", dinv, rel)`.  NumPy does not document the order in
which einsum adds the three products, and the order is an implementation detail
of the installed NumPy build.  Observed on NumPy 2.5.4 (Windows x86-64, no FMA):
for every output component  idx_a = (p0 + p2) + p1  with  p_k = dinv[a,k]*rel[k].
The batched GPU grid (P1) and the OpenMP grid (B3) are written so that the
association order is a parameter; `einsum_sum_order()` probes the installed NumPy
once per process and returns the parameter that reproduces it:

    0 -> (p0 + p1) + p2
    1 -> (p0 + p2) + p1      (observed)
    2 -> (p1 + p2) + p0

If no pairing reproduces einsum bit for bit (for example because the build fuses
multiply-adds) the probe returns None and the variants fall back to order 1; the
tier tool then reports the resulting difference rather than hiding it.
"""
from __future__ import annotations

import numpy as np

_CACHED = {}


def combine3(p0, p1, p2, order: int):
    """Add three terms with the association given by `order` (see module doc)."""
    if order == 0:
        return (p0 + p1) + p2
    if order == 1:
        return (p0 + p2) + p1
    if order == 2:
        return (p1 + p2) + p0
    raise ValueError(order)


def einsum_sum_order(trials: int = 4, probe_shape=(16, 40, 40)):
    """Return the order index (0/1/2) matching NumPy's einsum, or None. Cached."""
    if "order" in _CACHED:
        return _CACHED["order"]
    rng = np.random.default_rng(20261113)
    ok = {0: True, 1: True, 2: True}
    for _ in range(trials):
        d = rng.normal(size=(3, 3))
        rel = rng.normal(size=probe_shape + (3,)) * 50.0
        ein = np.einsum("ab,...b->...a", d, rel)
        for a in range(3):
            p = [d[a, k] * rel[..., k] for k in range(3)]
            for order in (0, 1, 2):
                if ok[order] and not np.array_equal(combine3(p[0], p[1], p[2], order), ein[..., a]):
                    ok[order] = False
    found = [o for o in (0, 1, 2) if ok[o]]
    _CACHED["order"] = found[0] if found else None
    return _CACHED["order"]


def einsum_sum_order_or_default() -> int:
    o = einsum_sum_order()
    return 1 if o is None else o
