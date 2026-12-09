"""Privacy redaction of the raw measurement logs before they are committed (see results/REDACTIONS.md).

Used by scripts/collect_results.py (every file copied into results/raw/ passes through redact_file_bytes) and
usable on its own:

    python scripts/redact.py --machine rtx3060 data/prepare-v1_report.json      # rewrite a text file in place

Only identifying strings are replaced: user / home directories, host and node names, GPU UUIDs, Slurm account
names, laptop data paths, tar owner names.  Timing, digest and numeric fields are never touched.  All patterns
are generic (they describe the shape of a value, not the value), and the replacement is idempotent:
redact(redact(x)) == redact(x).

Public functions
    machine_of(relpath)                -> "rtx4090" | "rtx3060" | "h200" | None (from the path inside results/raw)
    redact_text(text, machine, name="") -> str      (name: basename, selects the sacct / Slurm-script rules)
    redact_file_bytes(relpath, data)   -> bytes     (text files, .json.gz files and .tar.gz members are redacted;
                                                     others as is)
    redact_gz_text(name, data, machine) -> bytes    (single gzip-compressed text file, deterministic rewrite)
    redact_tar(data, machine)          -> bytes     (deterministic .tar.gz rewrite)
"""
from __future__ import annotations

import argparse
import copy
import gzip
import io
import re
import sys
import tarfile
from pathlib import Path, PurePosixPath

MACHINE_LABELS = {"rtx4090": "lab-rtx4090", "rtx3060": "laptop-rtx3060", "h200": "madar-h200"}
FALLBACK_LABEL = "redacted-host"
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".txt", ".log", ".out", ".err", ".slurm", ".sh", ".md"}
SCRIPT_SUFFIXES = {".slurm", ".sh", ".sbatch"}

# --- generic patterns (shapes of values, never the values themselves) ---------------------------------
_HOME = re.compile(r"/home/[A-Za-z0-9.-]+/[0-9]{5,}")                           # /home/<domain>/<numeric id>
_NUMERIC_USER = re.compile(r"(?<![A-Za-z0-9_])[0-9]{6,}_[A-Za-z]+(?![A-Za-z0-9_])")  # <id>_<letters> user names
_DATA_DIR = re.compile(r"/data/[A-Za-z0-9_.]+-data(?![A-Za-z0-9_-])")          # /data/<name>-data
_ENV_DIR = re.compile(r"/envs/[A-Za-z0-9_.-]+")                                 # /envs/<environment name>
_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_HOST_KEY = re.compile(r'("(?:host|node|hostname)"\s*:\s*)"(?:[^"\\]|\\.)*"')    # JSON string values only
_ID_KEY = re.compile(r'("(?:gpu_uuid|boot_id)"\s*:\s*)"(?:[^"\\]|\\.)*"')        # bare GPU UUID, machine boot id
_MADAR_NODE = re.compile(r"gpu-[0-9]{3,5}-[0-9]{2}(?:\.[A-Za-z0-9-]+)*")
_ACCOUNT_OPT = re.compile(r"(--account[= ]\s*)[^\s\"']+")
_ACCOUNT_SHORT = re.compile(r"(?<![\w-])(-A[ =]\s*)[^\s\"']+")
_SEP = r"(?:/|\\{1,2})"                                                          # / or \ or \\ (JSON-escaped)
_DRIVE_COURSE = re.compile(rf"[A-Za-z]:{_SEP}[A-Za-z0-9_.-]+{_SEP}COSC738")        # <drive>:/<folder>/COSC738
_DRIVE_CCTA = re.compile(rf"[A-Za-z]:{_SEP}[A-Za-z0-9_.-]+{_SEP}CCTA")             # <drive>:/<folder>/CCTA
_WIN_USER = re.compile(rf'[A-Za-z]:{_SEP}(?i:users){_SEP}[^/\\":*?<>|\r\n]+')      # <drive>:/users/<account name>
_TRACE_NAME = re.compile(r'("traceName"\s*:\s*)"(?:[^"\\]|\\.)*"')                 # profiler: temp export path


def machine_of(relpath) -> str | None:
    """The machine a file under results/raw belongs to, from its path (first matching path component)."""
    for part in PurePosixPath(str(relpath).replace("\\", "/")).parts:
        if part in MACHINE_LABELS:
            return part
    return None


def _sacct(text: str) -> str:
    """Replace the Account column of the data rows of a `sacct --parsable2` listing with `account`."""
    lines = text.split("\n")
    idx = None
    for i, ln in enumerate(lines):
        body = ln[:-1] if ln.endswith("\r") else ln
        cols = body.split("|")
        if idx is None:
            if "Account" in cols:
                idx = cols.index("Account")
            continue
        if body.strip() and len(cols) > idx:
            cols[idx] = "account"
            lines[i] = "|".join(cols) + ln[len(body):]
    return "\n".join(lines)


def redact_text(text: str, machine: str | None, name: str = "") -> str:
    """Apply every rule to a text.  `machine` selects the host-name label (see machine_of); `name` is the
    file's basename and enables the Slurm-accounting and batch-script rules."""
    label = MACHINE_LABELS.get(machine, FALLBACK_LABEL)
    t = text
    t = _HOME.sub("/home/user", t)
    t = _NUMERIC_USER.sub("user", t)
    t = _DATA_DIR.sub("/data/lab", t)
    t = _ENV_DIR.sub("/envs/lab-env", t)
    t = _GPU_UUID.sub("GPU-REDACTED", t)
    t = _ID_KEY.sub(r'\1"REDACTED"', t)
    t = _HOST_KEY.sub(lambda m: f'{m.group(1)}"{label}"', t)
    if machine == "h200":
        t = _MADAR_NODE.sub("madar-h200", t)
    if name == "sacct.txt":
        t = _sacct(t)
    t = _ACCOUNT_OPT.sub(r"\1account", t)
    if PurePosixPath(name).suffix in SCRIPT_SUFFIXES:
        t = _ACCOUNT_SHORT.sub(r"\1account", t)
    t = _DRIVE_COURSE.sub("/path/to/course-data", t)
    t = _DRIVE_CCTA.sub("/path/to", t)
    t = _TRACE_NAME.sub(r'\1"trace.json"', t)
    t = _WIN_USER.sub("/home/user", t)
    return t


def _is_text_name(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in TEXT_SUFFIXES


def _redact_bytes(name: str, data: bytes, machine: str | None) -> bytes:
    """Redact one text member / file; undecodable (binary) content is returned untouched."""
    if not _is_text_name(name):
        return data
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    return redact_text(text, machine, PurePosixPath(name).name).encode("utf-8")


def redact_tar(data: bytes, machine: str | None) -> bytes:
    """Rewrite a .tar.gz: same members in the same order with the same names, types, modes and mtimes; owner
    names `user` / `users`, uid = gid = 1000; text members redacted, binary members byte for byte; the gzip
    header carries mtime 0 and no file name, so the output is a pure function of the input."""
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as src:
        fmt = src.format
        with gzip.GzipFile(filename="", mode="wb", fileobj=out, compresslevel=9, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=fmt) as dst:
                for m in src:
                    ti = copy.copy(m)
                    ti.uname, ti.gname, ti.uid, ti.gid = "user", "users", 1000, 1000
                    ti.pax_headers = {k: v for k, v in m.pax_headers.items()
                                      if k not in ("uid", "gid", "uname", "gname")
                                      and not k.startswith(("SCHILY.", "LIBARCHIVE."))}
                    if m.isreg():
                        body = _redact_bytes(m.name, src.extractfile(m).read(), machine)
                        ti.size = len(body)
                        dst.addfile(ti, io.BytesIO(body))
                    else:
                        dst.addfile(ti)
    return out.getvalue()


def redact_gz_text(name: str, data: bytes, machine: str | None) -> bytes:
    """Rewrite a single gzip-compressed text file (e.g. a profiler trace, `name` ends in .json.gz): the
    decompressed text is redacted with the text rules and recompressed with gzip mtime 0 and no file name,
    so the output is a pure function of the input.  Content that is not gzip or not UTF-8 is returned as is."""
    try:
        text = gzip.decompress(data).decode("utf-8")
    except (OSError, EOFError, UnicodeDecodeError):
        return data
    body = redact_text(text, machine, PurePosixPath(name[:-3]).name).encode("utf-8")
    out = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out, compresslevel=9, mtime=0) as gz:
        gz.write(body)
    return out.getvalue()


def redact_file_bytes(relpath, data: bytes) -> bytes:
    """Redacted bytes of the file stored at `relpath` (posix path inside results/raw, which selects the
    machine).  .tar.gz archives are rewritten member by member; .json.gz files and other text files are
    redacted; anything else is returned unchanged."""
    rel = str(relpath).replace("\\", "/")
    machine = machine_of(rel)
    if rel.endswith((".tar.gz", ".tgz")):
        return redact_tar(data, machine)
    if rel.endswith(".json.gz"):
        return redact_gz_text(rel, data, machine)
    return _redact_bytes(rel, data, machine)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Redact identifying strings in text files (in place).")
    ap.add_argument("--machine", choices=sorted(MACHINE_LABELS), help="label used for host / node values")
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    for f in args.files:
        p = Path(f)
        old = p.read_bytes()
        new = redact_file_bytes(f"{args.machine}/{p.name}" if args.machine else p.name, old)
        if new != old:
            p.write_bytes(new)
            print(f"[redact] rewrote {f}")
        else:
            print(f"[redact] unchanged {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
