"""Loader interface shared by all variants (B0 .. P4).

A loader turns the schedule entry of update `u` into one `UpdateBatch`:
 - `inputs`  : cuda float32 [8, 4, 4, 64, 40, 40]   (samples, views, channels, S, H, W)
 - `targets` : cuda uint8   [8, 4, 64, 40, 40]
 - `records` : per-sample `SampleRecord` (logical record + digests)

The training loop only calls `get_update(u)`; prefetching, batched GPU grids,
side streams or deferred hashing live entirely behind this interface.

Digest contract: after `finalize()` returns, `sample_digests()` yields one dict
{update, slot, window_id, logical, input, target} per sample, in (update, slot)
order, for every update that was requested. Variants that hash lazily (P4) may
leave `SampleRecord.digests` as None until `finalize()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..provenance import chain_all


@dataclass
class SampleRecord:
    update: int
    slot: int
    window_id: str
    logical: dict                       # canonical-JSON logical record (plan)
    digests: Optional[dict] = None      # {"logical","input","target"} hex, or None until finalize()


@dataclass
class UpdateBatch:
    update: int
    inputs: "torch.Tensor"             # noqa: F821  (cuda float32)
    targets: "torch.Tensor"            # noqa: F821  (cuda uint8)
    records: list = field(default_factory=list)


class Loader:
    """Abstract base. Subclasses implement `get_update`."""

    name = "base"

    def __init__(self, cfg, index, schedule, device, timer, cache_mode="warm"):
        self.cfg = cfg
        self.index = index
        self.schedule = schedule
        self.device = device
        self.timer = timer
        self.cache_mode = cache_mode      # "warm" | "cold" (cold only where supported)
        self.one_time_costs = {}          # seconds, reported separately (cache build, compile, ...)
        self._records = []                # SampleRecords in (update, slot) order

    # -- interface ---------------------------------------------------------
    def prepare(self):
        """One-time setup (cache build, compilation, graph capture). Timed by the harness."""

    def get_update(self, u: int) -> UpdateBatch:
        raise NotImplementedError

    def finalize(self):
        """Complete any deferred work (lazy hashing, background threads)."""

    def close(self):
        """Release resources."""

    def data_path(self, window_index: int):
        """File this loader reads for a window (used to warm the page cache)."""
        return self.index.path(window_index)

    def extra_stats(self) -> dict:
        """Loader-specific numbers for the run JSON (options, drain_s, cache bytes, ...)."""
        return {}

    # -- provenance --------------------------------------------------------
    def sample_digests(self):
        out = []
        for r in self._records:
            d = r.digests
            if d is None:
                raise RuntimeError("digests not available; call finalize() first")
            out.append({"update": r.update, "slot": r.slot, "window_id": r.window_id, **d})
        return out

    def chained_digests(self) -> dict:
        return chain_all(self.sample_digests())
