"""Step timing for attribution mode (DESIGN section 7).

`StepTimer.step(name)` is a context manager. In attribution mode it
synchronises the CUDA device before and after the step and accumulates the
elapsed `perf_counter` time under `name`. In throughput mode it is a shared
no-op context manager (no synchronisation, no clock reads).

While a profiler trace is being captured (`set_tracing(True)`, used by `bench --trace-updates`),
`step(name)` additionally opens a `torch.profiler.record_function("step:<name>")` range so the step shows
up as a named range in the trace.  With tracing off (the default) `step` costs one module-flag test.
"""
from __future__ import annotations

import time
from contextlib import AbstractContextManager

STEP_NAMES = ("file_read", "grid", "h2d", "grid_sample", "lesion", "augment",
              "window", "hash", "fwd_bwd", "optim")


class _Null(AbstractContextManager):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NULL = _Null()

_TRACING = False


def set_tracing(on: bool) -> None:
    """Turn the named profiler ranges of `StepTimer.step` on or off (module-wide, off by default)."""
    global _TRACING
    _TRACING = bool(on)


class _Traced(AbstractContextManager):
    """A step wrapped in a profiler range; the range is the outermost context."""
    __slots__ = ("name", "inner", "rf")

    def __init__(self, name, inner):
        self.name = name
        self.inner = inner

    def __enter__(self):
        import torch
        self.rf = torch.profiler.record_function(f"step:{self.name}")
        self.rf.__enter__()
        self.inner.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            self.inner.__exit__(*exc)
        finally:
            self.rf.__exit__(*exc)
        return False


class _Step(AbstractContextManager):
    __slots__ = ("timer", "name", "t0")

    def __init__(self, timer, name):
        self.timer = timer
        self.name = name

    def __enter__(self):
        self.timer._sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.timer._sync()
        dt = time.perf_counter() - self.t0
        self.timer.acc[self.name] = self.timer.acc.get(self.name, 0.0) + dt
        return False


class StepTimer:
    def __init__(self, attribution: bool = False):
        self.attribution = bool(attribution)
        self.acc: dict = {}
        self._cuda = None

    def _sync(self):
        if self._cuda is None:
            import torch
            self._cuda = torch.cuda.synchronize
        self._cuda()

    def step(self, name):
        inner = _Step(self, name) if self.attribution else _NULL
        if _TRACING:
            return _Traced(name, inner)
        return inner

    def take(self) -> dict:
        """Return and reset the accumulated per-step times (seconds)."""
        out = {k: self.acc.get(k, 0.0) for k in STEP_NAMES}
        self.acc = {}
        return out


class WallClock:
    """Simple labelled one-time-cost recorder."""

    def __init__(self):
        self.costs: dict = {}

    def measure(self, name):
        costs = self.costs

        class _M(AbstractContextManager):
            def __enter__(s):
                s.t0 = time.perf_counter()
                return s

            def __exit__(s, *exc):
                costs[name] = costs.get(name, 0.0) + time.perf_counter() - s.t0
                return False

        return _M()
