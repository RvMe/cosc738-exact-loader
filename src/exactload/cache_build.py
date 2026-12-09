"""Build the B1 HU cache.

    python -m exactload.cache_build --windows <windows dir> --out <cache dir> [--limit N]

For every window the step-2 output is computed by *the same code path as B0*
(`pipeline.resample_cpu_grid` with the NumPy float64 grid, CUDA grid_sample on the
same GPU) and stored (see hucache.py).  The build wall time, bytes and file count
are written to `<out>/cache_report.json`; this is a one-time cost that the
break-even analysis charges to B1.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path


def build_cache(index, out, cfg, device, limit=None) -> dict:
    """Write the cache for `index` into `out`; returns (and stores) the report."""
    import numpy as np
    import torch

    from . import hucache, pipeline
    from .config import config_hash
    from .timing import StepTimer
    from .windows import load_window_file

    n = len(index) if limit is None else min(limit, len(index))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timer = StepTimer(False)
    total_bytes, n_files = 0, 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n):
        window = load_window_file(index.path(i))
        hu, valid_t, _ = pipeline.resample_cpu_grid(window, cfg, device, pipeline.cpu_grid_np, timer)
        hu_np = torch.stack(hu).cpu().numpy()
        valid_np = torch.stack(valid_t).cpu().numpy()
        assert hu_np.dtype == np.float32 and valid_np.dtype == np.bool_
        total_bytes += hucache.save_entry(hucache.cache_file(out, index.entries[i].file), hu_np, valid_np, window)
        n_files += 1
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    props = torch.cuda.get_device_properties(0)
    report = {
        "build_wall_s": wall, "bytes": int(total_bytes), "n_files": int(n_files),
        "windows_dir": str(index.root), "n_windows": int(n), "config_hash": config_hash(cfg),
        "gpu_name": props.name, "torch": torch.__version__, "numpy": np.__version__,
        "python": platform.python_version(), "host": platform.node(),
        "note": "step-2 output (HU float32 [2,64,40,40] + valid bool) computed by the B0 code path",
    }
    with open(out / hucache.REPORT, "w") as f:
        json.dump(report, f, indent=1)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cases", default=None, help="comma-separated case ids (default all)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N windows (tests)")
    args = ap.parse_args(argv)

    import torch

    from .config import load_config
    from .windows import WindowIndex

    cfg = load_config(args.config)
    cases = args.cases.split(",") if args.cases else None
    index = WindowIndex.load(args.windows, cases=cases)
    report = build_cache(index, args.out, cfg, torch.device("cuda"), args.limit)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
