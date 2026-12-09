#!/usr/bin/env python
"""Build the course-submission zip from the committed state of this repository.

    python scripts/make_submission.py [--out dist/COSC738_Project_RuiHu.zip] [--draft] [--allow-dirty]
                                      [--report-pdf P] [--novelty-pdf P] [--skip-notebook]

The content always comes from `git archive HEAD` (tracked files only), never from the working tree, so
git-ignored private folders cannot leak into the package. Steps: refuse a dirty tree, refuse unfinished
`\\pend{...}` placeholders in report/main.tex (unless --draft), build the two PDFs from the archived tree
(reproducible: SOURCE_DATE_EPOCH = HEAD commit time), execute notebooks/reproduce.ipynb inside the archived
tree, assemble the zip deterministically, and run a privacy/identity self-check over every member (including
members of tar/gz/zip containers and the executed notebook) before the zip is written.

Zip layout (one top-level folder named after the zip):
    report.pdf, novelty_statement.pdf, reproduce_executed.ipynb, SUBMISSION_README.md, SHA256SUMS.txt,
    code/  (the archived repository tree)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable, NamedTuple

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("dist") / "COSC738_Project_RuiHu.zip"
NOTEBOOK = "notebooks/reproduce.ipynb"
REPORT_TEX = "report/main.tex"
NOVELTY_TEX = "report/novelty.tex"

# ---------------------------------------------------------------------------------------------------------
# Privacy / identity self-check (generic patterns only)
# ---------------------------------------------------------------------------------------------------------

_SEP = r"[\\/]+"
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("Windows user-profile path", re.compile(r"[A-Za-z]:" + _SEP + r"Users" + _SEP + r"[^\\/\s\"'<>|]", re.I)),
    ("OneDrive folder name", re.compile("One" + "Drive - ")),
    ("home directory other than /home/user/", re.compile(r"/home/(?!user/)[A-Za-z0-9._-]+/")),
    ("e-mail address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    ("GPU UUID", re.compile(r"GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}")),
    ("gpu_uuid / boot_id value", re.compile(r"\"(?:gpu_uuid|boot_id)\"\s*:\s*\"(?!REDACTED\")[^\"]+\"")),
]
_EMAIL_RULE = "e-mail address"
# Compressed or opaque binary formats: a raw byte scan for e-mail shapes would give random false positives.
_OPAQUE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".dll", ".so", ".pyd", ".pyc", ".npz",
                    ".pt", ".pth", ".bin", ".nii"}


class Finding(NamedTuple):
    member: str      # zip member (container members are shown as "outer!inner")
    rule: str
    context: str


def _context(text: str, m: re.Match, width: int = 40) -> str:
    a, b = max(0, m.start() - width), min(len(text), m.end() + width)
    return text[a:b].replace("\n", "\\n").replace("\r", "\\r")


def scan_text(member: str, text: str, *, emails: bool = True) -> list[Finding]:
    """Apply every identity pattern to `text` (the caller decodes bytes)."""
    out = []
    for rule, pat in _PATTERNS:
        if rule == _EMAIL_RULE and not emails:
            continue
        for m in pat.finditer(text):
            out.append(Finding(member, rule, _context(text, m)))
    return out


def _pdf_texts(data: bytes) -> list[str]:
    """Metadata and page text of a PDF (empty list when PyMuPDF is missing or the data is not a PDF)."""
    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError:
            return []
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        return []
    try:
        texts = [json.dumps(doc.metadata or {}, ensure_ascii=False)]
        for page in doc:
            texts.append(page.get_text())
        return texts
    finally:
        doc.close()


def scan_member(member: str, data: bytes, *, _depth: int = 0) -> list[Finding]:
    """Scan one file's bytes: its name, its content, and recursively the members of .gz, .tar(.gz) and .zip."""
    findings = scan_text(member, member)                       # the name itself (tar owners are not names here)
    suffix = Path(member.split("!")[-1]).suffix.lower()
    if _depth < 4:
        if data[:2] == b"\x1f\x8b" and suffix in (".gz", ".tgz"):
            try:
                inner = gzip.decompress(data)
            except Exception:
                inner = None
            if inner is not None:
                inner_name = member + "!" + (Path(member.split("!")[-1]).stem or "content")
                return findings + scan_member(inner_name, inner, _depth=_depth + 1)
        if suffix == ".tar" or data[257:262] == b"ustar":
            try:
                with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
                    for ti in tf:
                        for who in (ti.uname, ti.gname, ti.linkname):
                            if who:
                                findings += scan_text(f"{member}!{ti.name} (tar header)", who)
                        if ti.isfile():
                            body = tf.extractfile(ti).read()
                            findings += scan_member(f"{member}!{ti.name}", body, _depth=_depth + 1)
                return findings
            except tarfile.TarError:
                pass
        if suffix == ".zip" and data[:2] == b"PK":
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    for zi in zf.infolist():
                        if not zi.is_dir():
                            findings += scan_member(f"{member}!{zi.filename}", zf.read(zi), _depth=_depth + 1)
                return findings
            except zipfile.BadZipFile:
                pass
    opaque = suffix in _OPAQUE_SUFFIXES
    findings += scan_text(member, data.decode("latin-1"), emails=not opaque)
    if suffix == ".pdf":
        for t in _pdf_texts(data):
            findings += scan_text(member + " (text)", t)
    return findings


def scan_files(files: Iterable[tuple[str, Path | bytes]]) -> list[Finding]:
    out: list[Finding] = []
    for name, src in files:
        data = src if isinstance(src, bytes) else Path(src).read_bytes()
        out += scan_member(name, data)
    return out


# ---------------------------------------------------------------------------------------------------------
# git
# ---------------------------------------------------------------------------------------------------------

def git(*args: str, text: bool = True) -> str | bytes:
    # archive output must not depend on the local line-ending setting; status must (it compares with the working tree)
    conf = ["-c", "core.autocrlf=false"] if args and args[0] == "archive" else []
    p = subprocess.run(["git", *conf, "-C", str(REPO), *args], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout.decode("utf-8", errors="replace") if text else p.stdout


def dirty_files() -> list[str]:
    out = git("status", "--porcelain", "--untracked-files=no")
    return [line for line in out.splitlines() if line.strip()]


def head_info() -> tuple[str, int]:
    return git("rev-parse", "HEAD").strip(), int(git("show", "-s", "--format=%ct", "HEAD").strip())


def extract_head(dest: Path) -> None:
    data = git("archive", "--format=tar", "HEAD", text=False)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:                                    # Python < 3.12 without extraction filters
            tf.extractall(dest)


# ---------------------------------------------------------------------------------------------------------
# report placeholders, PDFs, notebook
# ---------------------------------------------------------------------------------------------------------

def _strip_comment(line: str) -> str:
    return re.sub(r"(?<!\\)%.*$", "", line)


def find_pend_uses(tex: str) -> list[tuple[int, str]]:
    """Lines that use the \\pend placeholder macro, except its \\newcommand definition (comments ignored)."""
    uses = []
    for no, line in enumerate(tex.splitlines(), 1):
        code = _strip_comment(line)
        code = re.sub(r"\\(?:re)?newcommand\*?\s*\{?\\pend\}?", "", code)
        code = re.sub(r"\\(?:providecommand|def)\*?\s*\{?\\pend\}?", "", code)
        if re.search(r"\\pend(?![A-Za-z])", code):
            uses.append((no, line.strip()))
    return uses


def pdf_pages(path: Path) -> int | None:
    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError:
            return None
    try:
        with fitz.open(str(path)) as doc:
            return doc.page_count
    except Exception:
        return None


def build_pdf(tree: Path, tex_rel: str, work: Path, epoch: int, commit: str) -> Path:
    tex = tree / tex_rel
    out = work / tex.stem
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SOURCE_DATE_EPOCH=str(epoch), FORCE_SOURCE_DATE="1")
    # SOURCE_DATE_EPOCH fixes the dates; pdfTeX still derives the trailer /ID from the working directory, so fix it
    # too (first 32 hex digits of the commit hash). The PDFs are then identical for identical inputs.
    pretex = "\\pdftrailerid{" + commit[:32] + "}"
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-usepretex", f"-pretex={pretex}", f"-outdir={out}",
           tex.name]
    print(f"building {tex_rel} ...", flush=True)
    p = subprocess.run(cmd, cwd=tex.parent, env=env, capture_output=True, text=True, errors="replace")
    pdf = out / (tex.stem + ".pdf")
    if p.returncode != 0 or not pdf.exists():
        tail = "\n".join((p.stdout + "\n" + p.stderr).splitlines()[-40:])
        raise RuntimeError(f"latexmk failed for {tex_rel} (exit {p.returncode}):\n{tail}")
    log = out / (tex.stem + ".log")
    if log.exists():
        txt = log.read_text(errors="replace")
        warns = sorted(set(re.findall(r"(?:Citation|Reference) `[^']*' on page \d+ undefined", txt)))
        for w in warns:
            print(f"warning: {tex_rel}: {w}", file=sys.stderr)
    return pdf


def execute_notebook(tree: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
           "--ExecutePreprocessor.timeout=3600", "--ExecutePreprocessor.record_timing=False",
           "--output-dir", str(out_dir), "--output", "reproduce_executed.ipynb", NOTEBOOK]
    env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND="Agg")
    print(f"executing {NOTEBOOK} ...", flush=True)
    p = subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, errors="replace")
    out = out_dir / "reproduce_executed.ipynb"
    if p.returncode != 0 or not out.exists():
        tail = "\n".join((p.stdout + "\n" + p.stderr).splitlines()[-60:])
        raise RuntimeError(f"notebook execution failed (exit {p.returncode}):\n{tail}")
    return out


# ---------------------------------------------------------------------------------------------------------
# zip assembly
# ---------------------------------------------------------------------------------------------------------

def submission_readme(*, commit: str, date: str, draft: bool, notebook: bool) -> str:
    nb_item = ("- `reproduce_executed.ipynb`: the reproduction notebook executed on the final code, with all\n"
               "  outputs (tables, figures, checksum verification) stored.\n") if notebook else (
               "- (`reproduce_executed.ipynb` is not part of this build: it was made with --skip-notebook.)\n")
    nb_map = "`reproduce_executed.ipynb` (with outputs) and `code/notebooks/reproduce.ipynb` (without outputs)" \
        if notebook else "`code/notebooks/reproduce.ipynb`"
    banner = ("\n**DRAFT build.** The report still contains unfinished placeholders; this is not the final\n"
              "submission.\n") if draft else ""
    lines = f"""# COSC738 project: submission package
{banner}
Project: exact-preserving acceleration of the training-input pipeline of a 3D coronary CT angiography model.
Everything in this zip was produced from one git commit (listed at the end).

## Contents

- `report.pdf`: the final project report.
- `novelty_statement.pdf`: the novelty statement.
{nb_item}- `code/`: the complete repository (README.md, src/, scripts/, tests/, configs/, data/, docs/, report
  sources and figures, notebooks/, results/raw and results/tables, environment lockfiles).
- `SHA256SUMS.txt`: SHA-256 checksum of every other file in this zip.

## Mapping to the course requirements

1. Final project report in PDF format: `report.pdf` (source in `code/report/`).
2. Code, scripts and run instructions: `code/` (run instructions in `code/README.md`).
3. Jupyter notebook for reproducing the report results and figures:
   {nb_map}.

Also required: the novelty statement is `novelty_statement.pdf` (source `code/report/novelty.tex`). The raw
benchmark CSVs and logs are in `code/results/raw/`; the derived tables are in `code/results/tables/`.

## How to run

Work in `code/` as the repository root. See `code/README.md` for the full instructions.

1. Environment: Python 3.12. `python -m pip install -r requirements-lock.txt` gives the measurement
   environment (needs an NVIDIA GPU for timing runs); for the no-GPU reproduction below,
   `python -m pip install -r requirements-analysis.txt` is enough.
2. Main figures from the committed tables: `python scripts/make_figures.py`
3. Full chain from raw logs to figures: `python scripts/collect_results.py --verify`,
   `python scripts/build_tables.py`, `python scripts/cost_model.py`, `python scripts/make_figures.py`
   (details in `code/README.md`).
4. Notebook (no GPU, no dataset needed): `jupyter nbconvert --to notebook --execute notebooks/reproduce.ipynb
   --output-dir <scratch dir>`, or open `notebooks/reproduce.ipynb` in Jupyter and run all cells.
5. Tests: `python -m pytest -q`. Tests that need the CCTA data are skipped when it is absent.

## Data and measurements

The CCTA volumes are public data (ImageCAS and ImageCAS-X) and are not included because of their size;
`code/README.md` explains how to obtain them and which environment variables point to them. All raw
measurement logs and result tables are included, and `code/results/raw/MANIFEST.sha256` lists the checksum of
every raw file. Identifying strings in the raw logs (host names, user paths, accounts, GPU identifiers) are
redacted; no timing, digest or count is changed. The rules are in `code/results/REDACTIONS.md`.

## Build information

- Git commit: {commit}
- Build date (commit date, UTC): {date}
"""
    return lines


def collect_files(tree: Path) -> list[tuple[str, Path]]:
    files = []
    for p in sorted(tree.rglob("*")):
        if p.is_file():
            files.append((p.relative_to(tree).as_posix(), p))
    return files


def sha256_file(path: Path | bytes) -> str:
    h = hashlib.sha256()
    if isinstance(path, bytes):
        h.update(path)
    else:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def write_zip(out: Path, top: str, members: list[tuple[str, Path | bytes]], epoch: int) -> None:
    """Deterministic zip: sorted entries, fixed time (commit time, UTC) and permissions, deflate."""
    t = _dt.datetime.fromtimestamp(epoch, _dt.timezone.utc)
    date_time = (max(t.year, 1980), t.month, t.day, t.hour, t.minute, t.second)
    tmp = out.with_name(out.name + ".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, src in sorted(members, key=lambda m: m[0]):
            zi = zipfile.ZipInfo(f"{top}/{name}", date_time=date_time)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3
            zi.external_attr = 0o100644 << 16
            if isinstance(src, bytes):
                zf.writestr(zi, src)
            else:
                with open(src, "rb") as f, zf.open(zi, "w") as dst:
                    shutil.copyfileobj(f, dst, 1 << 20)
    os.replace(tmp, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help=f"zip path (default {DEFAULT_OUT.as_posix()} in the repo)")
    ap.add_argument("--draft", action="store_true", help="allow \\pend placeholders; zip name gets a _DRAFT suffix")
    ap.add_argument("--allow-dirty", action="store_true", help="allow uncommitted changes (the zip reflects HEAD)")
    ap.add_argument("--report-pdf", type=Path, help="use this PDF as report.pdf instead of building main.tex")
    ap.add_argument("--novelty-pdf", type=Path, help="use this PDF as novelty_statement.pdf instead of building novelty.tex")
    ap.add_argument("--skip-notebook", action="store_true", help="do not execute the notebook")
    a = ap.parse_args(argv)

    dirty = dirty_files()
    if dirty:
        if not a.allow_dirty:
            print("error: tracked files have uncommitted changes; commit them or pass --allow-dirty:", file=sys.stderr)
            for line in dirty[:20]:
                print("  " + line, file=sys.stderr)
            return 1
        print("warning: uncommitted changes present; the zip reflects HEAD, not the working tree:", file=sys.stderr)
        for line in dirty[:20]:
            print("  " + line, file=sys.stderr)

    commit, epoch = head_info()
    date = _dt.datetime.fromtimestamp(epoch, _dt.timezone.utc).strftime("%Y-%m-%d")
    out = a.out if a.out is not None else REPO / DEFAULT_OUT
    out = out if out.is_absolute() else Path.cwd() / out
    stem = out.stem + ("_DRAFT" if a.draft and not out.stem.endswith("_DRAFT") else "")
    out = out.with_name(stem + ".zip")
    top = stem

    for p in (a.report_pdf, a.novelty_pdf):
        if p is not None and not p.is_file():
            print(f"error: {p} does not exist", file=sys.stderr)
            return 1

    with tempfile.TemporaryDirectory(prefix="cosc738_sub_") as td:
        work = Path(td)
        tree = work / "tree"
        tree.mkdir()
        extract_head(tree)

        main_tex = tree / REPORT_TEX
        if main_tex.is_file():
            uses = find_pend_uses(main_tex.read_text(encoding="utf-8", errors="replace"))
        else:
            uses = []
        if uses and not a.draft:
            print(f"error: {REPORT_TEX} still contains \\pend placeholders (use --draft to build anyway):", file=sys.stderr)
            for no, line in uses:
                print(f"  line {no}: {line[:120]}", file=sys.stderr)
            return 1
        if uses:
            print(f"note: draft build, {len(uses)} \\pend placeholder(s) remain in {REPORT_TEX}")

        try:
            report_pdf = a.report_pdf or build_pdf(tree, REPORT_TEX, work / "pdf", epoch, commit)
            novelty_pdf = a.novelty_pdf or build_pdf(tree, NOVELTY_TEX, work / "pdf", epoch, commit)
            nb_out = None
            if not a.skip_notebook:
                run_tree = work / "nbrun"
                shutil.copytree(tree, run_tree)                  # the notebook rewrites figures; keep `tree` pristine
                nb_out = execute_notebook(run_tree, work / "nb")
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

        members: list[tuple[str, Path | bytes]] = [
            ("report.pdf", report_pdf),
            ("novelty_statement.pdf", novelty_pdf),
            ("SUBMISSION_README.md", submission_readme(commit=commit, date=date, draft=a.draft,
                                                       notebook=nb_out is not None).encode("utf-8")),
        ]
        if nb_out is not None:
            members.append(("reproduce_executed.ipynb", nb_out))
        members += [(f"code/{rel}", p) for rel, p in collect_files(tree)]

        sums = "".join(f"{sha256_file(src)}  {name}\n" for name, src in sorted(members, key=lambda m: m[0]))
        members.append(("SHA256SUMS.txt", sums.encode("utf-8")))

        print(f"privacy self-check over {len(members)} members ...", flush=True)
        findings = scan_files(members)
        if findings:
            print(f"error: privacy self-check failed ({len(findings)} finding(s)); no zip written:", file=sys.stderr)
            for f in findings[:50]:
                print(f"  {f.member}: {f.rule}: ...{f.context}...", file=sys.stderr)
            if len(findings) > 50:
                print(f"  ... and {len(findings) - 50} more", file=sys.stderr)
            return 1
        print("privacy self-check passed")

        out.parent.mkdir(parents=True, exist_ok=True)
        write_zip(out, top, members, epoch)
        pages = {label: pdf_pages(Path(p)) for label, p in (("report.pdf", report_pdf),
                                                              ("novelty_statement.pdf", novelty_pdf))}

    with zipfile.ZipFile(out) as zf:
        n = len(zf.namelist())
    print("-" * 60)
    print(f"zip      : {out}")
    print(f"size     : {out.stat().st_size / 1e6:.2f} MB ({out.stat().st_size} bytes)")
    print(f"files    : {n}")
    for label, n_pages in pages.items():
        print(f"pages    : {label}: {n_pages if n_pages is not None else 'unknown (PyMuPDF not available)'}")
    print(f"commit   : {commit}")
    print(f"mode     : {'DRAFT' if a.draft else 'final'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
