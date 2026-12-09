"""Copy the finished measurement results into the committed, checksummed `results/raw/` tree.

    python scripts/collect_results.py [--host-dir results/host] [--dev-dir results/dev]
                                      [--madar-dir results/host/madar-fetch]
                                      [--raw-dir results/raw] [--force] [--verify]

Layout written under --raw-dir (every file passes through scripts/redact.py, which replaces host names, GPU
UUIDs, user paths and account names and re-packs the .tar.gz files deterministically, see results/REDACTIONS.md;
receipt.json is in addition stored without its two laptop-local path fields, see source_bytes()):

    rtx4090/c1-J1 .. c1-J7/   campaign_summary.json  campaign_outputs.tar.gz  receipt.json  state.json
                              environment.json  contract.json
    rtx4090/c1-X1/            rtx4090.json      (+ the same four runner files)
    rtx4090/c1-X2/            rng_rtx4090.json  (+ the same four runner files)
    rtx4090/c1-X3/            rng_edges_rtx4090.json  (+ the same four runner files)
    rtx4090/c1-X4/            port_rtx4090.json  (portable-noise probe, + the same four runner files)
    rtx3060/xdevice/          rtx3060.json  rng_rtx3060.json  rng_edges_rtx3060.json  port_rtx3060.json
    rtx3060/xgpu/<run>/       rep0.json  rep1.json  summary.json  for run in tier_b0, tier_b0_port
                              (bench tier runs on the laptop, compared against the 4090's; no dump/ or csvs)
    rtx3060/traces/<variant>/ rep0_trace.json.gz  rep0.json  summary.json  for variant in b0, combo
                              (profiler traces of 3 measured updates, recorded on the laptop with
                              `bench --trace-updates 3`; the trace is a gzip-compressed Chrome trace)
    h200/M1/                  output.tar.gz  (xdevice / rng probes and tier runs on the Madar H200: members under
                              output/ are h200.json port_h200.json rng_h200.json rng_edges_h200.json
                              tier_b0/ tier_b0_port/; kept packed, read member by member by build_tables.py)
                              job.slurm  env.txt  sacct.txt  slurm-cosc738-M1-h200-<jobid>.out  .err
    h200/M2/                  output.tar.gz  (output/runs/<name>/ and <name>.log for attr_b0 attr_p1 thr_combo thr_b0
                              thr_p3 thr_p1 thr_b2 thr_p4, bench arguments of the RTX 4090 jobs J1/J2/J3)
                              + the same five Slurm files, slurm-cosc738-M2-h200-<jobid>.out  .err
    MANIFEST.sha256           "<sha256>  <posix path relative to --raw-dir>", sorted by path, every
                              file under --raw-dir except the manifest itself

Sources: <host-dir>/c1-<job>/{receipt,state,environment,contract}.json, <host-dir>/c1-<job>/output/<file>
<dev-dir>/xdevice/*.json and <dev-dir>/xgpu/<run>/{rep0,rep1,summary}.json,
<dev-dir>/traces/<variant>/{rep0.json,summary.json} and <dev-dir>/traces/<variant>/trace/rep0_trace.json.gz,
<madar-dir>/<M1|M2>/{output.tar.gz,job.slurm,env.txt,sacct.txt,slurm-cosc738-<M1|M2>-h200-*.out,*.err}
(the fetched Madar Slurm jobs; the tar.gz files are re-packed with redacted members, never extracted to disk).

Idempotent: with identical sources a re-run changes nothing.  A destination that exists with different
bytes is an error (nothing is written) unless --force.  --verify only checks the manifest against the files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redact import redact_file_bytes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "MANIFEST.sha256"
RUNNER_FILES = ("receipt.json", "state.json", "environment.json", "contract.json")
JOBS = ("J1", "J2", "J3", "J4", "J5", "J6", "J7")
J_OUTPUTS = ("campaign_summary.json", "campaign_outputs.tar.gz")
X_OUTPUTS = {"X1": "rtx4090.json", "X2": "rng_rtx4090.json", "X3": "rng_edges_rtx4090.json",
             "X4": "port_rtx4090.json"}
DEV_FILES = ("rtx3060.json", "rng_rtx3060.json", "rng_edges_rtx3060.json", "port_rtx3060.json")
XGPU_RUNS = ("tier_b0", "tier_b0_port")
XGPU_FILES = ("rep0.json", "rep1.json", "summary.json")
TRACE_VARIANTS = ("b0", "combo")
TRACE_FILES = ("rep0_trace.json.gz", "rep0.json", "summary.json")
MADAR_SLURM_IDS = {"M1": 1619901, "M2": 1619905}          # Slurm job ids, part of the stdout / stderr file names
MADAR_JOBS = tuple(MADAR_SLURM_IDS)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def madar_files(job: str) -> tuple:
    """File names of one fetched Madar job folder that are copied: the packed output, the batch script, the
    environment listing, the accounting line and the Slurm stdout / stderr."""
    stem = f"slurm-cosc738-{job}-h200-{MADAR_SLURM_IDS[job]}"
    return ("output.tar.gz", "job.slurm", "env.txt", "sacct.txt", f"{stem}.out", f"{stem}.err")


def plan(host_dir: Path, dev_dir: Path, madar_dir: Path = None) -> list:
    """[(source path, destination path relative to the raw dir as a posix string)].  The Madar H200 files are
    included when madar_dir is given."""
    items = []
    for job in JOBS:
        d = host_dir / f"c1-{job}"
        dest = f"rtx4090/c1-{job}"
        items += [(d / "output" / n, f"{dest}/{n}") for n in J_OUTPUTS]
        items += [(d / n, f"{dest}/{n}") for n in RUNNER_FILES]
    for x, out in X_OUTPUTS.items():
        d = host_dir / f"c1-{x}"
        dest = f"rtx4090/c1-{x}"
        items.append((d / "output" / out, f"{dest}/{out}"))
        items += [(d / n, f"{dest}/{n}") for n in RUNNER_FILES]
    items += [(dev_dir / "xdevice" / n, f"rtx3060/xdevice/{n}") for n in DEV_FILES]
    items += [(dev_dir / "xgpu" / run / n, f"rtx3060/xgpu/{run}/{n}") for run in XGPU_RUNS for n in XGPU_FILES]
    for v in TRACE_VARIANTS:       # bench --out <dev>/traces/<v> writes the trace to <out>/trace/ (default --trace-dir)
        items += [(dev_dir / "traces" / v / ("trace" if n.endswith(".gz") else ".") / n, f"rtx3060/traces/{v}/{n}")
                  for n in TRACE_FILES]
    if madar_dir is not None:
        for job in MADAR_JOBS:
            items += [(Path(madar_dir) / job / n, f"h200/{job}/{n}") for n in madar_files(job)]
    return items


def source_bytes(src: Path, rel: str) -> bytes:
    """Bytes to store at `rel` (posix path relative to the raw dir) for the source file `src`: the file's
    content passed through redact_file_bytes (host names, GPU UUIDs, user paths, account names; .tar.gz files
    re-packed).  The runner's fetch receipts additionally lose their `local_dir` / `local_path` fields
    (absolute paths on the author's laptop); remote paths, sizes and the recorded SHA-256 values are kept
    unchanged (those SHA-256 values describe the unredacted originals)."""
    data = src.read_bytes()
    if src.name == "receipt.json":
        rec = json.loads(data.decode("utf-8-sig"))
        rec.pop("local_dir", None)
        for a in rec.get("artifacts", []):
            a.pop("local_path", None)
        data = (json.dumps(rec, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    return redact_file_bytes(rel, data)


def same_bytes(a: Path, b: Path, rel: str) -> bool:
    """True if destination `b` already holds what `a` would be stored as at `rel`."""
    return hashlib.sha256(source_bytes(a, rel)).hexdigest() == sha256_file(b)


def manifest_text(raw_dir: Path) -> str:
    rel = sorted(p.relative_to(raw_dir).as_posix() for p in raw_dir.rglob("*")
                 if p.is_file() and p.relative_to(raw_dir).as_posix() != MANIFEST)
    return "".join(f"{sha256_file(raw_dir / r)}  {r}\n" for r in rel)


def verify_manifest(raw_dir: Path) -> list:
    """Problems between MANIFEST.sha256 and the files under raw_dir (empty list = consistent)."""
    mp = raw_dir / MANIFEST
    if not mp.exists():
        return [f"{mp} does not exist"]
    listed = {}
    for ln in mp.read_text(encoding="utf-8").splitlines():
        digest, sep, rel = ln.partition("  ")
        if not sep or len(digest) != 64:
            return [f"malformed manifest line: {ln!r}"]
        listed[rel] = digest
    on_disk = {p.relative_to(raw_dir).as_posix() for p in raw_dir.rglob("*")
               if p.is_file() and p.relative_to(raw_dir).as_posix() != MANIFEST}
    problems = [f"in manifest but missing: {r}" for r in sorted(set(listed) - on_disk)]
    problems += [f"on disk but not in manifest: {r}" for r in sorted(on_disk - set(listed))]
    problems += [f"checksum mismatch: {r}" for r in sorted(set(listed) & on_disk)
                 if sha256_file(raw_dir / r) != listed[r]]
    if list(listed) != sorted(listed):
        problems.append("manifest lines are not sorted by path")
    return problems


def collect(host_dir: Path, dev_dir: Path, raw_dir: Path, force: bool = False, madar_dir: Path = None) -> dict:
    """Copy the sources into raw_dir and rewrite the manifest.  Raises SystemExit on any problem."""
    items = plan(host_dir, dev_dir, madar_dir)
    missing = [str(s) for s, _ in items if not s.is_file()]
    if missing:
        raise SystemExit("collect_results: missing source file(s):\n  " + "\n  ".join(missing))
    conflicts = [rel for s, rel in items if (raw_dir / rel).exists() and not same_bytes(s, raw_dir / rel, rel)]
    if conflicts and not force:
        raise SystemExit("collect_results: destination exists with different bytes (use --force to overwrite):\n  "
                         + "\n  ".join(conflicts))
    copied = replaced = unchanged = 0
    for src, rel in items:
        dst = raw_dir / rel
        if dst.exists():
            if rel in conflicts:
                replaced += 1
            else:
                unchanged += 1
                continue
        else:
            copied += 1
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(source_bytes(src, rel))
    text = manifest_text(raw_dir)
    mp = raw_dir / MANIFEST
    manifest_changed = not mp.exists() or mp.read_bytes() != text.encode("utf-8")
    if manifest_changed:
        mp.write_bytes(text.encode("utf-8"))
    return {"copied": copied, "replaced": replaced, "unchanged": unchanged,
            "manifest_changed": manifest_changed, "manifest_files": text.count("\n")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host-dir", default=str(ROOT / "results" / "host"), help="fetched RTX 4090 job folders")
    ap.add_argument("--dev-dir", default=str(ROOT / "results" / "dev"), help="laptop results (xdevice/, xgpu/)")
    ap.add_argument("--madar-dir", default=str(ROOT / "results" / "host" / "madar-fetch"),
                    help="fetched Madar H200 job folders (M1/, M2/)")
    ap.add_argument("--raw-dir", default=str(ROOT / "results" / "raw"), help="destination tree")
    ap.add_argument("--force", action="store_true", help="overwrite destinations whose bytes differ")
    ap.add_argument("--verify", action="store_true", help="only check MANIFEST.sha256 against the files")
    args = ap.parse_args(argv)
    raw_dir = Path(args.raw_dir)
    if args.verify:
        problems = verify_manifest(raw_dir)
        for p in problems:
            print(f"[collect] {p}", file=sys.stderr)
        print(f"[collect] manifest {'OK' if not problems else 'INCONSISTENT'} ({raw_dir})")
        return 1 if problems else 0
    r = collect(Path(args.host_dir), Path(args.dev_dir), raw_dir, args.force, Path(args.madar_dir))
    if not (r["copied"] or r["replaced"] or r["manifest_changed"]):
        print(f"[collect] no changes ({r['unchanged']} files already identical, manifest of "
              f"{r['manifest_files']} files up to date)")
    else:
        print(f"[collect] copied {r['copied']}, replaced {r['replaced']}, unchanged {r['unchanged']}; manifest "
              f"{'rewritten' if r['manifest_changed'] else 'unchanged'} ({r['manifest_files']} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
