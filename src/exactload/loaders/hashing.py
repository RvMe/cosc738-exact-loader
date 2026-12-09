"""P4: deferred, batched provenance hashing.

`DeferredHasher.submit(batch)` is called by the thread that assembled an update:

  1. an event is recorded on the current (producing) stream;
  2. a dedicated copy stream waits for that event and copies the whole update
     (inputs and targets, one batched D2H each) into a pinned host buffer with
     non_blocking=True, then records a "copy done" event;
  3. `record_stream(copy_stream)` on the device tensors keeps the caching allocator
     from recycling them before the copy has finished;
  4. a hash thread waits for the copy event and computes the per-sample SHA-256 from
     the pinned buffer, filling `SampleRecord.digests` (logical digest included).

Digests land in the records, which the loader keeps in (update, slot) order, so the
chained digests are formed in schedule order regardless of which thread finishes
first.  A bounded pool of pinned buffers gives back-pressure (the submit call
blocks, inside the timed update, when the hashing falls behind).  `drain()` waits
for all outstanding hashes; its time is reported as `drain_s`.
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from ..provenance import digest_array, digest_logical


class DeferredHasher:
    def __init__(self, device, n_buffers: int = 4, threads: int = 1):
        self.device = device
        self.copy_stream = torch.cuda.Stream(device=device)
        self.n_buffers = n_buffers
        self.free: "queue.Queue" = queue.Queue()
        self._made = 0
        self._shape = None
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="exl-hash")
        self.pending = []
        self.lock = threading.Lock()
        self.error = None
        self.drain_s = 0.0
        self.buffer_wait_s = 0.0       # total time submit() waited for a free pinned buffer

    # -- buffers ----------------------------------------------------------
    def _get_buffer(self, batch):
        shape = (tuple(batch.inputs.shape), tuple(batch.targets.shape))
        if self._shape is None:
            self._shape = shape
        elif self._shape != shape:
            raise RuntimeError("deferred hasher expects a constant batch shape")
        try:
            return self.free.get_nowait()
        except queue.Empty:
            pass
        if self._made < self.n_buffers:
            self._made += 1
            return (torch.empty(shape[0], dtype=torch.float32, pin_memory=True),
                    torch.empty(shape[1], dtype=torch.uint8, pin_memory=True))
        t0 = time.perf_counter()
        buf = self.free.get()
        self.buffer_wait_s += time.perf_counter() - t0
        return buf

    # -- api --------------------------------------------------------------
    def submit(self, batch) -> None:
        if self.error is not None:
            raise self.error
        buf = self._get_buffer(batch)
        cur = torch.cuda.current_stream(self.device)
        ready = torch.cuda.Event()
        ready.record(cur)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(ready)
            buf[0].copy_(batch.inputs, non_blocking=True)
            buf[1].copy_(batch.targets, non_blocking=True)
            batch.inputs.record_stream(self.copy_stream)
            batch.targets.record_stream(self.copy_stream)
            done = torch.cuda.Event()
            done.record(self.copy_stream)
        fut = self.pool.submit(self._hash, buf, done, list(batch.records))
        with self.lock:
            self.pending.append(fut)

    def _hash(self, buf, done, records) -> None:
        try:
            torch.cuda.set_device(self.device)
            done.synchronize()
            inp, tgt = buf[0].numpy(), buf[1].numpy()
            for i, rec in enumerate(records):
                rec.digests = {"logical": digest_logical(rec.logical),
                               "input": digest_array(inp[i]),
                               "target": digest_array(tgt[i])}
        except BaseException as e:   # surfaced by drain()/submit()
            self.error = e
        finally:
            self.free.put(buf)

    def drain(self) -> float:
        """Wait for every outstanding hash. Returns (and accumulates) the wait time in seconds."""
        t0 = time.perf_counter()
        with self.lock:
            futs, self.pending = self.pending, []
        for f in futs:
            f.result()
        dt = time.perf_counter() - t0
        self.drain_s += dt
        if self.error is not None:
            raise self.error
        return dt

    def close(self) -> None:
        self.pool.shutdown(wait=True)
