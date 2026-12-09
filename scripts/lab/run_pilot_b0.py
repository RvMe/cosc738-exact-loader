"""Pilot measurement of reference loader B0 on the lab host (one GPU job).

Runs three bench steps sequentially (each a subprocess), writes
$LAB_OUTPUT_DIR/pilot_summary.json and $LAB_OUTPUT_DIR/pilot_outputs.tar.gz.
"""
import json
import os
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

WINDOWS = os.environ.get("LAB_WINDOWS_DIR")      # the staged windows-v1 directory on the lab host
if not WINDOWS:
    sys.exit("run_pilot_b0: set LAB_WINDOWS_DIR to the staged windows directory (the one holding windows.jsonl)")
TOTAL_BUDGET_S = 1700.0

code = Path(os.environ["LAB_CODE_DIR"]).resolve()
out = Path(os.environ["LAB_OUTPUT_DIR"]).resolve()
runs = out / "runs"
runs.mkdir(parents=True, exist_ok=True)
src = str(code / "src")
env = dict(os.environ)
env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")

STEPS = [
    ("step1_attribution_warm_bf16",
     ["--mode", "attribution", "--updates", "40", "--warmup", "10", "--reps", "1",
      "--cache", "warm", "--precision", "bf16"]),
    ("step2_throughput_warm_bf16",
     ["--mode", "throughput", "--updates", "100", "--warmup", "20", "--reps", "2",
      "--cache", "warm", "--precision", "bf16"]),
    ("step3_throughput_cold_bf16",
     ["--mode", "throughput", "--updates", "100", "--warmup", "20", "--reps", "1",
      "--cache", "cold", "--precision", "bf16"]),
]


def smi():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        return {"rc": r.returncode, "stdout": r.stdout.strip(), "stderr": r.stderr.strip()[-500:]}
    except BaseException as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


summary = {
    "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "nvidia_smi_at_start": smi(),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "python": sys.executable,
    "windows_dir": WINDOWS,
    "windows_dir_exists": os.path.isdir(WINDOWS),
    "steps": [],
}


def write_summary():
    with open(out / "pilot_summary.json", "w") as f:
        json.dump(summary, f, indent=1)


write_summary()
t_start = time.monotonic()
all_ok = True
for name, extra in STEPS:
    remaining = TOTAL_BUDGET_S - (time.monotonic() - t_start)
    step_dir = runs / name
    step_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "exactload.bench", "--variant", "b0", "--windows", WINDOWS,
           *extra, "--seed", "17", "--out", str(step_dir)]
    rec = {"name": name, "cmd": cmd, "exit_code": None, "wall_s": None, "timed_out": False}
    t0 = time.monotonic()
    if remaining < 30:
        rec["skipped"] = "budget_exhausted"
        all_ok = False
    else:
        try:
            with open(step_dir / "stdout.log", "w") as so, open(step_dir / "stderr.log", "w") as se:
                p = subprocess.run(cmd, cwd=str(code), env=env, stdout=so, stderr=se,
                                   timeout=remaining)
            rec["exit_code"] = p.returncode
        except subprocess.TimeoutExpired:
            rec["timed_out"] = True
        except BaseException as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["wall_s"] = time.monotonic() - t0
        if rec["exit_code"] != 0:
            all_ok = False
    summary["steps"].append(rec)
    print(f"[pilot] {name}: exit={rec['exit_code']} wall={rec['wall_s']}", flush=True)
    write_summary()

summary["all_steps_ok"] = all_ok
summary["total_wall_s"] = time.monotonic() - t_start
summary["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
write_summary()
with tarfile.open(out / "pilot_outputs.tar.gz", "w:gz") as tf:
    tf.add(str(runs), arcname="runs")
print("[pilot] done, all_ok =", all_ok, flush=True)
sys.exit(0 if all_ok else 1)
