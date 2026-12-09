"""Loader options and named presets (DESIGN section 5).

A variant is a point in a small option space, not a separate code path:

    grid      np64     NumPy float64 on the CPU                     (B0)
              omp64    OpenMP C, float64, FMA contraction off       (B3)
              omp64fma OpenMP C, float64, FMA contraction allowed   (b3fma, a measured counter-example)
              torch64  batched on the GPU, float64                  (P1)
              torch32  batched on the GPU, float32                  (P1, not expected to be exact)
              The synthetic-lesion field follows the grid backend: np64/omp64* use the NumPy float64
              field on the CPU as in B0, torch64 the GPU float64 field, torch32 the GPU float32 field.
    cache     none | hu         on-disk cache of the resampled HU (B1)
    prefetch  none | thread     thread-pool prefetch over samples (B2)
                     stream     one producer thread on its own CUDA stream (P3)
    hashing   immediate | deferred   per-sample D2H+SHA-256 in the loop (B0) | pinned async copy + hash thread (P4)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

GRIDS = ("np64", "omp64", "omp64fma", "torch64", "torch32")
CACHES = ("none", "hu")
PREFETCH = ("none", "thread", "stream")
HASHING = ("immediate", "deferred")


@dataclass(frozen=True)
class LoaderOptions:
    grid: str = "np64"
    cache: str = "none"
    prefetch: str = "none"
    hashing: str = "immediate"
    threads: int = 4                    # prefetch=thread: worker threads
    depth: Optional[int] = None         # updates prepared ahead (thread default 2, stream default 1)
    hash_threads: int = 1               # hashing=deferred: hashing threads
    hash_buffers: int = 4               # hashing=deferred: pinned batch buffers (backpressure bound)
    cache_dir: Optional[str] = None     # cache=hu: directory written by exactload.cache_build

    def validate(self) -> "LoaderOptions":
        for name, val, allowed in (("grid", self.grid, GRIDS), ("cache", self.cache, CACHES),
                                   ("prefetch", self.prefetch, PREFETCH),
                                   ("hashing", self.hashing, HASHING)):
            if val not in allowed:
                raise ValueError(f"unknown {name} option {val!r}; choose from {allowed}")
        if self.cache == "hu" and self.grid != "np64":
            raise ValueError("cache=hu holds the B0 (np64) step-2 output; combining it with "
                             f"grid={self.grid!r} is not supported (the grid is not built at all)")
        if self.prefetch == "thread" and self.grid in ("torch64", "torch32"):
            raise ValueError("prefetch=thread works on per-sample tasks; the batched GPU grid (P1) builds "
                             "a whole update at once - use prefetch=none or prefetch=stream")
        if self.threads < 1 or self.hash_threads < 1 or self.hash_buffers < 1:
            raise ValueError("threads, hash_threads and hash_buffers must be >= 1")
        if self.depth is not None and self.depth < 1:
            raise ValueError("depth must be >= 1")
        return self

    def resolved(self) -> "LoaderOptions":
        o = self.validate()
        if o.depth is None:
            o = replace(o, depth=2 if o.prefetch == "thread" else 1)
        return o

    @property
    def omp(self) -> bool:
        return self.grid in ("omp64", "omp64fma")

    @property
    def torch_grid(self) -> bool:
        return self.grid in ("torch64", "torch32")

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


PRESETS = {
    "b0": LoaderOptions(),
    "b1": LoaderOptions(cache="hu"),
    "b2": LoaderOptions(prefetch="thread"),
    "b3": LoaderOptions(grid="omp64"),
    "b3fma": LoaderOptions(grid="omp64fma"),
    "p1": LoaderOptions(grid="torch64"),
    "p1f32": LoaderOptions(grid="torch32"),
    "p3": LoaderOptions(prefetch="stream"),
    "p4": LoaderOptions(hashing="deferred"),
    "combo": LoaderOptions(grid="torch64", prefetch="stream", hashing="deferred"),
    "combo32": LoaderOptions(grid="torch32", prefetch="stream", hashing="deferred"),
}
