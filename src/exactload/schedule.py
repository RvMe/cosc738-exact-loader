"""Training schedule (DESIGN section 4).

Per epoch e: rng = default_rng([run_seed, e]) permutes all window indices;
update k of the epoch takes the k-th group of `samples_per_update` consecutive
windows (an incomplete tail is dropped); slots 0..lesion_slots-1 get lesion=True.
The whole schedule is a pure function of (window ids, run_seed, n_updates).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .provenance import canonical_json


def window_seed32(window_id: str) -> int:
    """Stable 32-bit seed component derived from the window id."""
    return int.from_bytes(hashlib.sha256(window_id.encode("utf-8")).digest()[:4], "big")


@dataclass(frozen=True)
class SlotSpec:
    update: int          # global update index
    epoch: int
    slot: int            # 0..samples_per_update-1
    window_index: int    # index into the WindowIndex
    window_id: str
    window_seed: int     # window_seed32
    lesion: bool
    run_seed: int


class Schedule:
    def __init__(self, window_ids, run_seed: int, n_updates: int,
                 samples_per_update: int = 8, lesion_slots: int = 4):
        self.window_ids = list(window_ids)
        self.run_seed = int(run_seed)
        self.n_updates = int(n_updates)
        self.spu = int(samples_per_update)
        self.lesion_slots = int(lesion_slots)
        n = len(self.window_ids)
        if n < self.spu:
            raise ValueError(f"need at least {self.spu} windows, have {n}")
        self.updates_per_epoch = n // self.spu
        seeds = [window_seed32(w) for w in self.window_ids]
        self._updates = []
        perm = None
        cur_epoch = -1
        for u in range(self.n_updates):
            epoch, k = divmod(u, self.updates_per_epoch)
            if epoch != cur_epoch:
                rng = np.random.default_rng([self.run_seed, epoch])
                perm = rng.permutation(n)
                cur_epoch = epoch
            slots = []
            for s in range(self.spu):
                wi = int(perm[k * self.spu + s])
                slots.append(SlotSpec(u, epoch, s, wi, self.window_ids[wi], seeds[wi],
                                      s < self.lesion_slots, self.run_seed))
            self._updates.append(tuple(slots))

    def __len__(self):
        return self.n_updates

    def update(self, u: int):
        return self._updates[u]

    def window_indices_used(self):
        return sorted({s.window_index for up in self._updates for s in up})

    def digest(self) -> str:
        rec = [[(s.update, s.epoch, s.slot, s.window_id, s.lesion) for s in up] for up in self._updates]
        return hashlib.sha256(canonical_json(rec)).hexdigest()
