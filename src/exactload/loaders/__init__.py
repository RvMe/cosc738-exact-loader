"""Loader variants (DESIGN section 5).

`b0` is the serial reference class (`b0_serial.B0Serial`).  All other variants are
`ComposedLoader` instances configured by a `LoaderOptions` preset (options.py);
`ComposedLoader` with default options reproduces B0 bit for bit (tested).
"""
from .base import Loader, SampleRecord, UpdateBatch  # noqa: F401
from .options import PRESETS, LoaderOptions  # noqa: F401

VARIANTS = tuple(PRESETS)


class _Factory:
    """Callable `(cfg, index, schedule, device, timer, cache_mode="warm", **overrides) -> Loader`."""

    def __init__(self, name):
        self.name = name

    def __call__(self, cfg, index, schedule, device, timer, cache_mode="warm", **overrides):
        if self.name == "b0":
            from .b0_serial import B0Serial
            return B0Serial(cfg, index, schedule, device, timer, cache_mode)
        from .composed import ComposedLoader
        return ComposedLoader(cfg, index, schedule, device, timer, cache_mode,
                              opts=PRESETS[self.name], name=self.name, **overrides)


def get_loader_class(name: str):
    name = name.lower()
    if name not in PRESETS:
        raise KeyError(f"unknown loader variant {name!r}; presets: {', '.join(PRESETS)}")
    return _Factory(name)


def build_loader(opts: LoaderOptions, cfg, index, schedule, device, timer, cache_mode="warm",
                 name="custom", **overrides):
    """Loader for an arbitrary option combination (raises ValueError for unsupported ones)."""
    from .composed import ComposedLoader
    return ComposedLoader(cfg, index, schedule, device, timer, cache_mode, opts=opts, name=name, **overrides)
