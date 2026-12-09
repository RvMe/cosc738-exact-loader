"""Build the B3 OpenMP grid library (csrc/grid_omp.c) with gcc.

    python scripts/build_omp.py [--cc gcc] [--out build]

Produces two shared libraries in <out>/ and a build record `omp_build.json`:

    libexl_grid_omp.{so,dll}      b3     -O3 -fopenmp -fno-fast-math -ffp-contract=off
    libexl_grid_omp_fma.{so,dll}  b3fma  same, but -ffp-contract=fast -mfma (multiply-add fusion allowed)

Both builds use -march=native so the only numerical difference between them is
whether the compiler may contract a*b+c into one fused operation.  (On x86-64 the
contraction cannot happen without -mfma/-march=native, which is why the flag is
explicit.)  Compiler lookup order: --cc, $CC, `gcc`, `x86_64-w64-mingw32-gcc`,
and the conda env's Library/bin (Windows).  The record stores the compiler path so
that the loader can add its directory to the DLL search path on Windows
(libgomp-1.dll lives next to the compiler there).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IS_WIN = sys.platform == "win32"
EXT = ".dll" if IS_WIN else ".so"

BASE_FLAGS = ["-O3", "-fopenmp", "-fno-fast-math", "-march=native", "-shared"]
BUILDS = {
    "b3": {"lib": "libexl_grid_omp" + EXT, "flags": BASE_FLAGS + ["-ffp-contract=off"]},
    "b3fma": {"lib": "libexl_grid_omp_fma" + EXT, "flags": BASE_FLAGS + ["-ffp-contract=fast", "-mfma"]},
}


def find_cc(cli: str | None) -> str:
    cands = [cli, os.environ.get("CC"), "gcc", "x86_64-w64-mingw32-gcc"]
    envbin = Path(sys.executable).parent / "Library" / "bin"
    cands.append(str(envbin / "x86_64-w64-mingw32-gcc.exe"))
    for c in cands:
        if not c:
            continue
        p = shutil.which(c) or (c if Path(c).exists() else None)
        if p:
            return p
    raise SystemExit("no gcc found; install gcc (Linux) or conda-forge m2w64-gcc (Windows) "
                     "or pass --cc")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cc", default=None)
    ap.add_argument("--out", default=str(ROOT / "build"))
    args = ap.parse_args(argv)
    cc = find_cc(args.cc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = ROOT / "csrc" / "grid_omp.c"
    ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    record = {"cc": cc, "cc_version": ver, "dll_dirs": [str(Path(cc).resolve().parent)], "builds": {}}
    for name, b in BUILDS.items():
        lib = out / b["lib"]
        flags = list(b["flags"])
        if not IS_WIN:
            flags.append("-fPIC")
        define = '-DEXL_BUILD_FLAGS="%s"' % " ".join(b["flags"])
        cmd = [cc] + flags + [define, str(src), "-o", str(lib), "-lm"]
        print("[build_omp]", " ".join(cmd))
        subprocess.run(cmd, check=True)
        record["builds"][name] = {"lib": b["lib"], "flags": b["flags"], "bytes": lib.stat().st_size}
    with open(out / "omp_build.json", "w") as f:
        json.dump(record, f, indent=1)
    print("[build_omp] done:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
