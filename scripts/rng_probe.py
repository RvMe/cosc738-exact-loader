"""RNG cross-device probe: at which tensor size does seeded torch.randn on the GPU stop being
reproducible across GPU models, and which noise sources are device independent?

    python scripts/rng_probe.py --out <file.json>

Hashes (SHA-256 of the float32 bytes) for a sweep of element counts and three seeds of:
  gpu_randn     torch.randn(n, generator=cuda Generator.manual_seed(s), device='cuda')  (the B0 contract)
  cpu_randn     the same with a CPU torch.Generator, generated on the CPU
  np_normal     numpy.random.default_rng(s).standard_normal(n, dtype=float32)
Also records the device properties that enter PyTorch's launch configuration for random kernels
(SM count, max threads per SM).  Run on two GPUs and compare with xdevice_diff-style tooling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform

SIZES = [1000, 4096, 16384, 32768, 49152, 65536, 81920, 98304, 102400, 131072, 196608, 262144,
         409600, 1048576]
SEEDS = [0, 17, 2 ** 40 + 7]


def h(a) -> str:
    return hashlib.sha256(a.tobytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default=None,
                    help="comma-separated element counts instead of the default sweep (e.g. the edges "
                         "around a GPU's SMs x max-threads-per-SM)")
    args = ap.parse_args(argv)
    sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else SIZES
    import numpy as np
    import torch
    dev = torch.device("cuda")
    p = torch.cuda.get_device_properties(0)
    out = {"meta": {"gpu": p.name, "sm_count": p.multi_processor_count, "cc": f"{p.major}.{p.minor}",
                    "max_threads_per_sm": getattr(p, "max_threads_per_multi_processor", None),
                    "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
                    "cpu": platform.processor() or platform.machine(), "host": platform.node()},
           "gpu_randn": {}, "cpu_randn": {}, "np_normal": {}}
    out["meta"]["sizes"] = sizes
    for s in SEEDS:
        for n in sizes:
            k = f"s{s}_n{n}"
            g = torch.Generator(device=dev)
            g.manual_seed(s)
            out["gpu_randn"][k] = h(torch.randn(n, generator=g, device=dev, dtype=torch.float32).cpu().numpy())
            gc = torch.Generator(device="cpu")
            gc.manual_seed(s)
            out["cpu_randn"][k] = h(torch.randn(n, generator=gc, dtype=torch.float32).numpy())
            out["np_normal"][k] = h(np.random.default_rng(s).standard_normal(n, dtype=np.float32))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[rng] {p.name} sm={p.multi_processor_count} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
