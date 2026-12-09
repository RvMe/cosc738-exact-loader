"""CPU-only environment probe for the lab host. Writes probe.json to LAB_OUTPUT_DIR.

Every section is wrapped so exceptions are recorded instead of aborting.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback

STAGE = os.environ.get("LAB_WINDOWS_DIR")      # the staged windows-v1 directory on the lab host
if not STAGE:
    sys.exit("probe_env: set LAB_WINDOWS_DIR to the staged windows directory (the one holding windows.jsonl)")


def guard(fn):
    try:
        return fn()
    except BaseException as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}


def run(cmd, timeout=60, cwd=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return {"rc": p.returncode, "stdout": p.stdout[-4000:], "stderr": p.stderr[-2000:]}
    except BaseException as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def versions():
    out = {"python": sys.version, "executable": sys.executable, "platform": platform.platform()}
    try:
        import torch
        out["torch"] = torch.__version__
        out["torch_cuda_build"] = torch.version.cuda
        out["cuda_available"] = torch.cuda.is_available()
        out["cudnn"] = torch.backends.cudnn.version()
        out["torch_num_threads"] = torch.get_num_threads()
    except BaseException as e:  # noqa: BLE001
        out["torch_error"] = f"{type(e).__name__}: {e}"
    try:
        import numpy
        out["numpy"] = numpy.__version__
    except BaseException as e:  # noqa: BLE001
        out["numpy_error"] = f"{type(e).__name__}: {e}"
    return out


def pip_freeze():
    return run([sys.executable, "-m", "pip", "freeze"], timeout=120)


def tools():
    res = {}
    for t in ["gcc", "g++", "cc", "clang", "nvcc", "ninja", "make"]:
        path = shutil.which(t)
        entry = {"which": path}
        if path:
            v = run([path, "--version"], timeout=30)
            entry["version"] = (v.get("stdout") or v.get("stderr") or str(v)).splitlines()[:2]
        res[t] = entry
    return res


C_SRC = r"""
#include <omp.h>
#include <stdint.h>
int probe_threads(int n, double *out) {
    int maxt = 0;
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        out[i] = (double)i * 2.0;
        #pragma omp critical
        { int t = omp_get_num_threads(); if (t > maxt) maxt = t; }
    }
    return maxt;
}
int max_threads(void) { return omp_get_max_threads(); }
"""


def openmp():
    import ctypes
    run_dir = os.environ.get("LAB_RUN_DIR") or os.getcwd()
    d = os.path.join(run_dir, "omp_probe")
    os.makedirs(d, exist_ok=True)
    c = os.path.join(d, "probe.c")
    so = os.path.join(d, "probe.so")
    with open(c, "w") as f:
        f.write(C_SRC)
    res = {"dir": d}
    comp = run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", c, "-o", so], timeout=120, cwd=d)
    res["compile"] = comp
    if comp.get("rc") != 0:
        res["compiled"] = False
        return res
    res["compiled"] = True
    lib = ctypes.CDLL(so)
    lib.max_threads.restype = ctypes.c_int
    res["omp_max_threads_default"] = lib.max_threads()
    n = 1 << 16
    arr = (ctypes.c_double * n)()
    lib.probe_threads.restype = ctypes.c_int
    lib.probe_threads.argtypes = [ctypes.c_int, ctypes.c_void_p]
    res["omp_threads_observed_in_loop"] = lib.probe_threads(n, ctypes.addressof(arr))
    res["result_ok"] = bool(arr[n - 1] == (n - 1) * 2.0)
    res["multithreaded"] = res["omp_threads_observed_in_loop"] > 1
    return res


def trit():
    try:
        import triton
        return {"importable": True, "version": triton.__version__}
    except BaseException as e:  # noqa: BLE001
        return {"importable": False, "error": f"{type(e).__name__}: {e}"}


def cpu():
    out = {"cpu_count": os.cpu_count()}
    out["sched_getaffinity_size"] = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    out["posix_fadvise_available"] = hasattr(os, "posix_fadvise")
    if hasattr(os, "posix_fadvise"):
        out["POSIX_FADV_DONTNEED_available"] = hasattr(os, "POSIX_FADV_DONTNEED")
    out["env_OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS")
    try:
        out["loadavg"] = os.getloadavg()
    except BaseException as e:  # noqa: BLE001
        out["loadavg_error"] = str(e)
    return out


def data():
    import numpy as np
    jl = os.path.join(STAGE, "windows.jsonl")
    res = {"jsonl": jl}
    with open(jl, "r", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    res["rows"] = len(rows)
    row = rows[0]
    res["first_row"] = row
    p = os.path.join(STAGE, row["file"])
    res["path"] = p
    res["size_on_disk"] = os.path.getsize(p)
    with np.load(p) as z:
        res["keys"] = list(z.files)
        for k in z.files:
            a = z[k]
            res.setdefault("arrays", {})[k] = {"shape": list(a.shape), "dtype": str(a.dtype)}
        if "roi" in z.files:
            res["roi_shape"] = list(z["roi"].shape)
    # existence check over all listed files
    missing = [r["file"] for r in rows if not os.path.exists(os.path.join(STAGE, r["file"]))]
    res["missing_files"] = len(missing)
    return res


def main():
    probe = {
        "versions": guard(versions),
        "pip_freeze": guard(pip_freeze),
        "tools": guard(tools),
        "openmp": guard(openmp),
        "triton": guard(trit),
        "cpu": guard(cpu),
        "data": guard(data),
        "env": {k: os.environ.get(k) for k in ("LAB_CODE_DIR", "LAB_RUN_DIR", "LAB_OUTPUT_DIR")},
    }
    out_dir = os.environ.get("LAB_OUTPUT_DIR") or "."
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "probe.json"), "w", encoding="utf-8") as f:
        json.dump(probe, f, indent=2, default=str)
    print("probe.json written to", out_dir)


if __name__ == "__main__":
    main()
