"""Optional profiler trace of bench (--trace-updates) and the named step ranges.  No GPU needed."""
import torch
from torch.profiler import ProfilerActivity, profile

from exactload import bench, timing


def _range_names(prof):
    return {e.name for e in prof.events()}


def test_step_ranges_only_while_tracing():
    timer = timing.StepTimer(False)
    assert timing._TRACING is False
    assert timer.step("grid") is timing._NULL                    # off: the shared no-op, nothing else
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        with timer.step("grid"):
            pass
    assert "step:grid" not in _range_names(prof)
    timing.set_tracing(True)
    try:
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            with timer.step("grid"):
                with timer.step("h2d"):
                    pass
        names = _range_names(prof)
    finally:
        timing.set_tracing(False)
    assert {"step:grid", "step:h2d"} <= names
    assert timer.step("grid") is timing._NULL                    # off again


def test_traced_step_still_times_in_attribution_mode():
    timer = timing.StepTimer(True)
    timer._cuda = lambda: None                                   # no GPU: skip the device synchronisation
    timing.set_tracing(True)
    try:
        with timer.step("fwd_bwd"):
            pass
    finally:
        timing.set_tracing(False)
    assert timer.take()["fwd_bwd"] >= 0.0


def test_bench_trace_options_default_off():
    a = bench.parse_args(["--windows", "w", "--out", "o"])
    assert a.trace_updates == 0 and a.trace_dir is None
    a = bench.parse_args(["--windows", "w", "--out", "o", "--trace-updates", "3", "--trace-dir", "t"])
    assert a.trace_updates == 3 and a.trace_dir == "t"
