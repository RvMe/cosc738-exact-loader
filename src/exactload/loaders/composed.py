"""Composable loader: every variant except the reference B0 class is a `LoaderOptions` point.

Pipeline of one update  (get_update(u) -> UpdateBatch):

    produce samples        per-sample tasks (np64 / omp64 grids, or the HU cache), or one batched
                           GPU pass for the update (torch64 / torch32 grids, P1)
      - file read, plan (shared NumPy SeedSequences), grid, h2d, grid_sample, lesion, augment, window
      - hashing=immediate: per-sample D2H + SHA-256 inside the task (as B0)
    assemble               torch.stack of the samples in schedule order; records in (update, slot) order
      - hashing=deferred : one batched pinned copy on a copy stream + hash thread (loaders/hashing.py)
    prefetch               none   : everything on the calling thread
                           thread : per-sample tasks on a thread pool, `depth` updates ahead (B2); workers
                                    use the default CUDA stream, the consumer assembles in schedule order
                           stream : one producer thread with its own CUDA stream builds whole updates
                                    `depth` ahead (P3); hand-off with a CUDA event + record_stream

Attribution mode (per-step synchronisation) is only meaningful without prefetching and is refused otherwise.
"""
from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial

import torch

from .. import geometry as G
from .. import hucache, pipeline, recipe
from ..config import effective_samples_per_window
from ..numerics import einsum_sum_order
from ..provenance import digest_logical, digest_tensor
from ..timing import StepTimer
from ..windows import load_window_file
from .base import Loader, SampleRecord, UpdateBatch
from .hashing import DeferredHasher
from .options import LoaderOptions

_SENTINEL_ERR = object()


class ComposedLoader(Loader):
    name = "composed"

    def __init__(self, cfg, index, schedule, device, timer, cache_mode="warm",
                 opts: LoaderOptions | None = None, name: str | None = None, **overrides):
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())     # threads need an explicit index
        super().__init__(cfg, index, schedule, device, timer, cache_mode)
        opts = opts or LoaderOptions()
        overrides = {k: v for k, v in overrides.items() if v is not None}
        if overrides:
            opts = replace(opts, **overrides)
        self.opts = opts.resolved()
        if name:
            self.name = name
        if self.opts.prefetch != "none" and timer.attribution:
            raise ValueError("attribution mode synchronises at every step and cannot attribute "
                             "overlapped work; use --mode throughput for prefetching variants")
        self._null = StepTimer(False)
        self.n_samples = effective_samples_per_window(cfg)     # cross-sections per window (default 64)
        self._omp = None
        self._hasher = None
        self._cache_report = None
        self._pool = None
        self._futs = {}
        self._next_submit = 0
        self._q = None
        self._producer = None
        self._stop = threading.Event()
        self._slots = None
        self.stats = {}

    # ------------------------------------------------------------------ setup
    def data_path(self, window_index: int):
        if self.opts.cache == "hu":
            return hucache.cache_file(self.opts.cache_dir, self.index.entries[window_index].file)
        return super().data_path(window_index)

    def prepare(self):
        o = self.opts
        if o.omp:
            from ..omp_grid import OmpGrid
            self._omp = OmpGrid(fma=(o.grid == "omp64fma"))
            self.stats["omp_build"] = {"key": self._omp.build_key, "info": self._omp.build_info,
                                       "threads": self._omp.threads}
        if o.omp or o.torch_grid:
            self.stats["einsum_sum_order"] = einsum_sum_order()
        if o.cache == "hu":
            if not o.cache_dir:
                raise ValueError("cache=hu needs a cache directory (--hu-cache)")
            rep = hucache.load_report(o.cache_dir)
            from ..config import config_hash
            if rep.get("config_hash") != config_hash(self.cfg):
                raise ValueError("HU cache was built with a different config (config_hash mismatch)")
            self._cache_report = rep
            self.one_time_costs["hu_cache_build_s"] = float(rep["build_wall_s"])
            self.stats["hu_cache"] = {"bytes": rep["bytes"], "n_files": rep["n_files"],
                                      "build_wall_s": rep["build_wall_s"]}
        if o.hashing == "deferred":
            self._hasher = DeferredHasher(self.device, o.hash_buffers, o.hash_threads)
        if o.prefetch == "thread":
            self._pool = ThreadPoolExecutor(max_workers=o.threads, thread_name_prefix="exl-b2")

    # ----------------------------------------------------------- sample tasks
    def _make_digests(self, plan, x, t, timer):
        if self.opts.hashing != "immediate":
            return None
        with timer.step("hash"):
            return {"logical": digest_logical(plan), "input": digest_tensor(x), "target": digest_tensor(t)}

    def _sample_task(self, spec, timer):
        """np64 / omp64 grid or HU cache, one sample (runs on any thread)."""
        torch.cuda.set_device(self.device)
        cfg, device = self.cfg, self.device
        cold = self.cache_mode == "cold"
        if self.opts.cache == "hu":
            with timer.step("file_read"):
                entry = hucache.load_entry(self.data_path(spec.window_index), cold=cold,
                                           n_samples=self.n_samples)
            plan = recipe.plan_sample(spec, cfg)
            x, t = self._build_from_cache(entry, plan, timer)
        else:
            with timer.step("file_read"):
                window = load_window_file(self.index.path(spec.window_index), cold=cold,
                                          n_samples=self.n_samples)
            plan = recipe.plan_sample(spec, cfg)
            x, t = self._build_cpu_grid(window, plan, timer)
        rec = SampleRecord(spec.update, spec.slot, spec.window_id, plan,
                           self._make_digests(plan, x, t, timer))
        return x, t, rec

    def _build_cpu_grid(self, window, plan, timer):
        cfg, device = self.cfg, self.device
        if self.opts.grid == "np64":
            grid_fn = pipeline.cpu_grid_np
        else:
            grid_fn = partial(pipeline.cpu_grid_omp, omp=self._omp)
        hu, valid_t, world = pipeline.resample_cpu_grid(window, cfg, device, grid_fn, timer)
        with timer.step("lesion"):
            targets = pipeline.lesion_cpu(hu, world, window, plan, cfg, device)
        return pipeline.finish_views(hu, valid_t, targets, plan, cfg, device, timer)

    def _build_from_cache(self, entry, plan, timer):
        """B1: skip grid and grid_sample; recompute the float64 world positions for lesion slots only."""
        cfg, device = self.cfg, self.device
        gc = cfg["grid"]
        with timer.step("h2d"):
            hu_all = torch.from_numpy(entry["hu"]).to(device)
            valid_all = torch.from_numpy(entry["valid"]).to(device)
        hu = [hu_all[a] for a in range(hu_all.shape[0])]
        valid_t = [valid_all[a] for a in range(valid_all.shape[0])]
        world = None
        if plan["lesion"] is not None:
            with timer.step("grid"):
                world = [G.cpr_world(entry["centers"], entry["normals"], entry["binormals"], th,
                                     gc["size"], gc["offset_step_mm"]) for th in gc["angles_deg"]]
        with timer.step("lesion"):
            targets = pipeline.lesion_cpu(hu, world, entry, plan, cfg, device)
        return pipeline.finish_views(hu, valid_t, targets, plan, cfg, device, timer)

    def _compute_update_batched(self, specs, timer):
        """P1: one batched GPU pass builds world/index/grid/valid for all samples and angles."""
        cfg, device = self.cfg, self.device
        cold = self.cache_mode == "cold"
        dname = pipeline.GRID_DTYPES[self.opts.grid]
        windows, plans = [], []
        with timer.step("file_read"):
            for spec in specs:
                windows.append(load_window_file(self.index.path(spec.window_index), cold=cold,
                                                n_samples=self.n_samples))
        for spec in specs:
            plans.append(recipe.plan_sample(spec, cfg))
        grid, valid, world = pipeline.torch_grids(windows, cfg, device, dname, timer)
        out = []
        for b, spec in enumerate(specs):
            x, t = pipeline.sample_from_torch_grid(windows[b], plans[b], cfg, device, timer,
                                                   grid[b], valid[b], world[b], dname)
            rec = SampleRecord(spec.update, spec.slot, spec.window_id, plans[b],
                               self._make_digests(plans[b], x, t, timer))
            out.append((x, t, rec))
        return out

    def _compute_update(self, u, timer):
        torch.cuda.set_device(self.device)
        specs = self.schedule.update(u)
        if self.opts.torch_grid:
            return self._compute_update_batched(specs, timer)
        return [self._sample_task(spec, timer) for spec in specs]

    def _assemble(self, u, results) -> UpdateBatch:
        inputs = torch.stack([r[0] for r in results], dim=0)
        targets = torch.stack([r[1] for r in results], dim=0)
        batch = UpdateBatch(u, inputs, targets, [r[2] for r in results])
        if self._hasher is not None:
            self._hasher.submit(batch)
        return batch

    # ------------------------------------------------------------------- get
    def get_update(self, u: int) -> UpdateBatch:
        p = self.opts.prefetch
        if p == "none":
            batch = self._assemble(u, self._compute_update(u, self.timer))
        elif p == "thread":
            batch = self._get_thread(u)
        else:
            batch = self._get_stream(u)
        self._records.extend(batch.records)
        return batch

    # -- B2: thread pool over samples
    def _get_thread(self, u):
        hi = min(u + self.opts.depth, len(self.schedule) - 1)
        for v in range(self._next_submit, hi + 1):
            self._futs[v] = [self._pool.submit(self._sample_task, spec, self._null)
                             for spec in self.schedule.update(v)]
            self._next_submit = v + 1
        if u not in self._futs:
            raise RuntimeError("prefetch=thread needs ascending, non-repeated update indices")
        results = [f.result() for f in self._futs.pop(u)]     # slot order == schedule order
        return self._assemble(u, results)

    # -- P3: producer thread with its own CUDA stream
    def _start_producer(self, start):
        self._q = queue.Queue()
        self._slots = threading.Semaphore(self.opts.depth)
        self._side = torch.cuda.Stream(device=self.device)
        self._producer = threading.Thread(target=self._produce_loop, args=(start,),
                                          name="exl-p3", daemon=True)
        self._producer.start()

    def _produce_loop(self, start):
        try:
            torch.cuda.set_device(self.device)
            for u in range(start, len(self.schedule)):
                while not self._slots.acquire(timeout=0.1):
                    if self._stop.is_set():
                        return
                if self._stop.is_set():
                    return
                with torch.cuda.stream(self._side):
                    batch = self._assemble(u, self._compute_update(u, self._null))
                    ev = torch.cuda.Event()
                    ev.record(self._side)
                self._q.put((u, batch, ev))
        except BaseException as e:
            self._q.put((_SENTINEL_ERR, e, None))

    def _get_stream(self, u):
        if self._producer is None:
            self._start_producer(u)
        uu, batch, ev = self._q.get()
        if uu is _SENTINEL_ERR:
            raise batch
        self._slots.release()
        if uu != u:
            raise RuntimeError(f"prefetch=stream is sequential: expected update {uu}, got {u}")
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(ev)                       # hand-off: main stream waits for the side stream
        batch.inputs.record_stream(cur)          # the allocator must not reuse the blocks too early
        batch.targets.record_stream(cur)
        return batch

    # -------------------------------------------------------------- lifecycle
    def finalize(self):
        if self._hasher is not None:
            self._hasher.drain()

    def close(self):
        self._stop.set()
        if self._producer is not None:
            if self._slots is not None:
                self._slots.release()
            self._producer.join(timeout=30)
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        if self._hasher is not None:
            self._hasher.close()

    def extra_stats(self) -> dict:
        s = dict(self.stats)
        s["options"] = self.opts.as_dict()
        if self._hasher is not None:
            s["drain_s"] = self._hasher.drain_s
            s["hash_buffer_wait_s"] = self._hasher.buffer_wait_s
        return s
