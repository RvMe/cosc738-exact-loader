"""scripts/make_submission.py: refusals, zip layout, checksums, determinism and the privacy self-check.

The packaging runs are done in a tiny scratch git repository that holds a copy of the script (the script works on
the repository it lives in), with dummy PDFs and --skip-notebook, so they are fast and do not depend on the
state of this repository. Synthetic identifying strings are assembled from parts, so that no literal user path,
address or identifier appears in this file (the package self-check scans this file too)."""
import gzip
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_submission.py"

_spec = importlib.util.spec_from_file_location("make_submission", SCRIPT)
ms = importlib.util.module_from_spec(_spec)
sys.modules["make_submission"] = ms
_spec.loader.exec_module(ms)

BS = chr(92)
KEY_UUID = "gpu_" + "uuid"
KEY_BOOT = "boot_" + "id"
HEX_UUID = "-".join(["0123abcd", "4567", "89ef", "0123", "456789abcdef"])
COMMIT_DATE = "2026-01-02T03:04:06+0000"


def _rules(findings):
    return {f.rule for f in findings}


# ------------------------------------------------------------------------------------------------ checker

def _bad_samples():
    users = "Us" + "ers"
    return {
        "Windows user-profile path": [
            "C:" + BS + users + BS + "someone" + BS + "x",
            "D:/" + users + "/someone/x",
            "e:" + BS * 2 + users.lower() + BS * 2 + "someone",                       # JSON-escaped separators
        ],
        "OneDrive folder name": ["see " + "One" + "Drive - Some Org/files"],
        "home directory other than /home/user/": ["/" + "home" + "/someone/work", "cd /" + "home" + "/a.b-c/x"],
        "e-mail address": ["ab" + "@" + "example.org", "first.last+tag" + "@" + "mail.sub.example.com"],
        "GPU UUID": ["GPU-" + HEX_UUID, "x GPU-" + HEX_UUID.upper() + " y"],
        "gpu_uuid / boot_id value": ['"%s": "%s"' % (KEY_UUID, HEX_UUID), '"%s":"%s"' % (KEY_BOOT, HEX_UUID)],
    }


@pytest.mark.parametrize("rule", sorted(_bad_samples()))
def test_checker_flags_each_rule(rule):
    for sample in _bad_samples()[rule]:
        found = ms.scan_member("code/x.txt", ("line before\n" + sample + "\nline after\n").encode())
        assert rule in _rules(found), (rule, sample)
        assert all(f.member == "code/x.txt" for f in found)
        assert any(sample[:8] in f.context or sample[-8:] in f.context for f in found)       # context is printed


def test_checker_accepts_redacted_and_ordinary_text():
    clean = "\n".join([
        "/" + "home" + "/user/proj/run",
        "GPU-REDACTED",
        '"%s": "REDACTED", "%s": "", "x": 1' % (KEY_UUID, KEY_BOOT),
        "relative/path/to/file.csv and data/cases.txt",
        "x = a @ b.T; y = m @ n.shape",                                                    # matrix product, no address
        "a decorator written as @pytest.fixture on its own line",
        "Users of the system, /" + "Us" + "ers/ without a drive letter",
        "Drive - not preceded by the folder name",
        "/" + "home" + "/<domain>/<id> placeholder shape",
    ]).encode()
    assert ms.scan_member("code/doc.md", clean) == []


def test_checker_reads_members_of_gz_tar_and_nested_archives():
    email = "ab" + "@" + "example.org"
    inner = ("log " + email + "\n").encode()
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        ti = tarfile.TarInfo("out/run.log")
        ti.size = len(inner)
        tf.addfile(ti, io.BytesIO(inner))
        ok = b"nothing here\n"
        ti2 = tarfile.TarInfo("out/ok.txt")
        ti2.size = len(ok)
        tf.addfile(ti2, io.BytesIO(ok))
    tgz = gzip.compress(tar_buf.getvalue())
    found = ms.scan_member("code/results/raw/a/out.tar.gz", tgz)
    assert [f.rule for f in found] == ["e-mail address"]
    assert found[0].member.startswith("code/results/raw/a/out.tar.gz!") and found[0].member.endswith("run.log")

    # json.gz
    body = json.dumps({"traceName": "C:" + BS + "Us" + "ers" + BS + "someone" + BS + "t.json"}).encode()
    found = ms.scan_member("code/trace.json.gz", gzip.compress(body))
    assert _rules(found) == {"Windows user-profile path"}

    # tar.gz inside a zip
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("inner/o.tar.gz", tgz)
    found = ms.scan_member("code/bundle.zip", zbuf.getvalue())
    assert _rules(found) == {"e-mail address"} and found[0].member.count("!") >= 2


def test_checker_scans_member_names_and_tar_owner_fields():
    found = ms.scan_member("code/" + "One" + "Drive - X/a.txt", b"ok")
    assert _rules(found) == {"OneDrive folder name"}
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        ti = tarfile.TarInfo("f.txt")
        ti.uname = "ab" + "@" + "example.org"
        tf.addfile(ti, io.BytesIO(b""))
    assert _rules(ms.scan_member("x.tar", tar_buf.getvalue())) == {"e-mail address"}


def test_checker_ignores_email_shapes_in_opaque_binaries_only():
    junk = b"\x89PNG\r\n\x1a\n" + ("ab" + "@" + "example.org").encode() + b"\x00"
    assert ms.scan_member("code/fig.png", junk) == []
    path = ("C:" + BS + "Us" + "ers" + BS + "someone").encode()
    assert _rules(ms.scan_member("code/fig.png", junk + path)) == {"Windows user-profile path"}


# ------------------------------------------------------------------------------------------------ \pend

def test_find_pend_uses():
    defn = r"\newcommand{\pend}[1]{\textcolor{red}{[#1]}}"
    assert ms.find_pend_uses(defn + "\n% \\pend{commented out}\nText 50\\% done.\n") == []
    uses = ms.find_pend_uses(defn + "\nrepository \\pend{URL}.\nlater \\pend{x}\n")
    assert [n for n, _ in uses] == [2, 3]
    assert ms.find_pend_uses("\\pendulum is another macro\n") == []


# ------------------------------------------------------------------------------------------------ packaging

def _git(repo, *args, **kw):
    env = dict(os.environ, GIT_AUTHOR_DATE=COMMIT_DATE, GIT_COMMITTER_DATE=COMMIT_DATE)
    return subprocess.run(["git", "-c", "user.name=ci", "-c", "user.email=" + "ci" + "@" + "host.test", *args],
                          cwd=repo, env=env, check=True, capture_output=True, text=True, **kw)


MAIN_OK = "\\documentclass{article}\n\\newcommand{\\pend}[1]{[#1]}\n\\begin{document}Done.\\end{document}\n"
MAIN_PEND = MAIN_OK.replace("Done.", "Repository \\pend{URL}.")


@pytest.fixture
def make_repo(tmp_path):
    counter = [0]

    def make(main_tex=MAIN_OK, extra=None):
        counter[0] += 1
        repo = tmp_path / f"repo{counter[0]}"
        (repo / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, repo / "scripts" / "make_submission.py")
        files = {
            "README.md": "# demo\n",
            ".gitignore": "results/host/\ndist/\n",
            "src/pkg/a.py": "x = 1\n",
            "report/main.tex": main_tex,
            "report/novelty.tex": "\\documentclass{article}\\begin{document}N\\end{document}\n",
            "notebooks/reproduce.ipynb": json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
            "results/raw/m.csv": "a,b\n1,2\n",
            "results/REDACTIONS.md": "# redactions\n",
        }
        files.update(extra or {})
        for rel, txt in files.items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8", newline="\n")
        _git(repo, "init", "-q")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "init")
        # git-ignored private material: must never reach the zip
        (repo / "results" / "host").mkdir(parents=True)
        (repo / "results" / "host" / "private.txt").write_text("private\n")
        (repo / "untracked.txt").write_text("untracked\n")
        return repo

    return make


@pytest.fixture
def pdfs(tmp_path):
    a, b = tmp_path / "rep.pdf", tmp_path / "nov.pdf"
    a.write_bytes(b"%PDF-1.4\nreport\n%%EOF\n")
    b.write_bytes(b"%PDF-1.4\nnovelty\n%%EOF\n")
    return a, b


def _run(repo, out, pdfs, *flags):
    cmd = [sys.executable, str(repo / "scripts" / "make_submission.py"), "--skip-notebook",
           "--report-pdf", str(pdfs[0]), "--novelty-pdf", str(pdfs[1]), "--out", str(out), *flags]
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True)


def _head(repo):
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def test_draft_zip_layout_and_checksums(make_repo, pdfs, tmp_path):
    repo = make_repo()
    out = tmp_path / "o" / "Pkg.zip"
    r = _run(repo, out, pdfs, "--draft", "--allow-dirty")
    assert r.returncode == 0, r.stderr
    zpath = tmp_path / "o" / "Pkg_DRAFT.zip"
    assert zpath.exists() and not out.exists()
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        assert names == sorted(names)
        tops = {n.split("/")[0] for n in names}
        assert tops == {"Pkg_DRAFT"}
        rel = {n.split("/", 1)[1] for n in names}
        assert {"report.pdf", "novelty_statement.pdf", "SUBMISSION_README.md", "SHA256SUMS.txt"} <= rel
        assert "reproduce_executed.ipynb" not in rel                       # --skip-notebook
        code = {n[len("code/"):] for n in rel if n.startswith("code/")}
        assert code == {"README.md", ".gitignore", "src/pkg/a.py", "report/main.tex", "report/novelty.tex",
                        "notebooks/reproduce.ipynb", "results/raw/m.csv", "results/REDACTIONS.md",
                        "scripts/make_submission.py"}
        assert not any("private" in n or "untracked" in n or "host" in n.split("/") for n in names)
        assert zf.read("Pkg_DRAFT/report.pdf") == pdfs[0].read_bytes()
        assert zf.read("Pkg_DRAFT/novelty_statement.pdf") == pdfs[1].read_bytes()

        # checksum file: every other member, correct hashes, sorted
        lines = zf.read("Pkg_DRAFT/SHA256SUMS.txt").decode().splitlines()
        listed = {}
        for line in lines:
            digest, name = line.split("  ", 1)
            listed[name] = digest
        assert [ln.split("  ", 1)[1] for ln in lines] == sorted(listed)
        assert set(listed) == rel - {"SHA256SUMS.txt"}
        for name, digest in listed.items():
            assert hashlib.sha256(zf.read("Pkg_DRAFT/" + name)).hexdigest() == digest, name

        # fixed metadata
        for zi in zf.infolist():
            assert zi.date_time == (2026, 1, 2, 3, 4, 6)
            assert zi.compress_type == zipfile.ZIP_DEFLATED
            assert zi.external_attr >> 16 == 0o100644

        # guide
        guide = zf.read("Pkg_DRAFT/SUBMISSION_README.md").decode()
        assert 40 <= len(guide.splitlines()) <= 80
        assert _head(repo) in guide and "2026-01-02" in guide and "DRAFT" in guide
        assert "\u2014" not in guide and "\u2013" not in guide
        for word in ("code/README.md", "REDACTIONS.md", "python -m pytest -q", "scripts/make_figures.py", "ImageCAS"):
            assert word in guide
    assert "privacy self-check passed" in r.stdout and "zip" in r.stdout and _head(repo) in r.stdout


def test_final_name_and_no_draft_banner(make_repo, pdfs, tmp_path):
    repo = make_repo()
    r = _run(repo, tmp_path / "Final.zip", pdfs)
    assert r.returncode == 0, r.stderr
    with zipfile.ZipFile(tmp_path / "Final.zip") as zf:
        assert {n.split("/")[0] for n in zf.namelist()} == {"Final"}
        assert "DRAFT" not in zf.read("Final/SUBMISSION_README.md").decode()


def test_two_runs_give_identical_bytes(make_repo, pdfs, tmp_path):
    repo = make_repo()
    outs = []
    for i in (1, 2):
        out = tmp_path / f"run{i}" / "Pkg.zip"
        r = _run(repo, out, pdfs, "--draft")
        assert r.returncode == 0, r.stderr
        outs.append((tmp_path / f"run{i}" / "Pkg_DRAFT.zip").read_bytes())
    assert outs[0] == outs[1]


def test_refuses_dirty_tracked_files_unless_allowed(make_repo, pdfs, tmp_path):
    repo = make_repo()
    (repo / "src" / "pkg" / "a.py").write_text("x = 2\n")
    out = tmp_path / "d" / "Pkg.zip"
    r = _run(repo, out, pdfs, "--draft")
    assert r.returncode == 1 and "uncommitted" in r.stderr and "a.py" in r.stderr
    assert not list((tmp_path / "d").glob("*.zip"))
    r = _run(repo, out, pdfs, "--draft", "--allow-dirty")
    assert r.returncode == 0 and "HEAD" in r.stderr
    with zipfile.ZipFile(tmp_path / "d" / "Pkg_DRAFT.zip") as zf:
        assert zf.read("Pkg_DRAFT/code/src/pkg/a.py") == b"x = 1\n"        # HEAD, not the working tree


def test_refuses_pend_placeholders_unless_draft(make_repo, pdfs, tmp_path):
    repo = make_repo(main_tex=MAIN_PEND)
    out = tmp_path / "p" / "Pkg.zip"
    r = _run(repo, out, pdfs)
    assert r.returncode == 1 and "pend" in r.stderr and "line 3" in r.stderr
    assert not (tmp_path / "p" / "Pkg.zip").exists()
    r = _run(repo, out, pdfs, "--draft")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "p" / "Pkg_DRAFT.zip").exists()


def test_privacy_failure_blocks_the_zip_and_names_the_member(make_repo, pdfs, tmp_path):
    leak = "contact " + "ab" + "@" + "example.org" + "\n"
    repo = make_repo(extra={"docs/notes.txt": leak})
    out = tmp_path / "q" / "Pkg.zip"
    r = _run(repo, out, pdfs, "--draft")
    assert r.returncode == 1
    assert "privacy self-check failed" in r.stderr and "code/docs/notes.txt" in r.stderr and "e-mail" in r.stderr
    assert not list((tmp_path / "q").glob("*.zip*"))


def test_missing_pdf_argument_is_an_error(make_repo, pdfs, tmp_path):
    repo = make_repo()
    cmd = [sys.executable, str(repo / "scripts" / "make_submission.py"), "--draft", "--skip-notebook",
           "--report-pdf", str(tmp_path / "nope.pdf"), "--novelty-pdf", str(pdfs[1]), "--out", str(tmp_path / "z.zip")]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    assert r.returncode == 1 and "does not exist" in r.stderr
