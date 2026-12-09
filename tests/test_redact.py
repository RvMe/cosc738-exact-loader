"""scripts/redact.py: one test per rule (made-up values only), tar determinism, binary members untouched."""
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import redact  # noqa: E402

R = redact.redact_text

# Synthetic identifying strings are assembled from parts, so that no literal user path, GPU UUID or account
# shape appears in this file (scripts/make_submission.py scans every packaged file for such shapes).
HOME = "/" + "ho" + "me" + "/"                                              # the home-directory prefix
WUSERS = "X:" + "/" + "Us" + "ers" + "/"                                    # a Windows user-profile prefix
UUID1 = "-".join(["GPU", "0123abcd", "4567", "89ef", "0123", "456789abcdef"])
BOOT1 = "-".join(["fedcba98", "7654", "3210", "fedc", "ba9876543210"])


def test_home_path_with_numeric_id():
    assert R("B=" + HOME + "example.org/123456/proj/run", "h200") == "B=/home/user/proj/run"
    assert R(HOME + "example.org/123456", None) == "/home/user"
    assert R(HOME + "alice/work", "h200") == HOME + "alice/work"        # no numeric id: not a student-ID path


def test_numeric_user_token():
    assert R("owner 1234567_ab group", None) == "owner user group"
    assert R("12345_ab", None) == "12345_ab"                             # fewer than 6 digits
    assert R("run_1234567_x", None) == "run_1234567_x"                   # part of a longer identifier


def test_data_dir_and_env_name():
    assert R("/data/someone-data/staging/x", "rtx4090") == "/data/lab/staging/x"
    assert R("/data/someone-data/envs/my-env-v1/bin/python", "rtx4090") == "/data/lab/envs/lab-env/bin/python"
    assert R("/data/other/path", "rtx4090") == "/data/other/path"


def test_gpu_uuid():
    u = UUID1
    assert R(f"NVIDIA X, {u}, 1.0", "h200") == "NVIDIA X, GPU-REDACTED, 1.0"
    assert R('"uuid": "%s"' % UUID1.upper(), None) == '"uuid": "GPU-REDACTED"'
    assert R("GPU-notauuid", None) == "GPU-notauuid"
    bare = '{"%s": "%s", "%s": "%s", "x": 1}' % ("gpu_" + "uuid", UUID1[4:], "boot_" + "id", BOOT1)
    assert json.loads(R(bare, "rtx3060")) == {"gpu_uuid": "REDACTED", "boot_id": "REDACTED", "x": 1}
    assert R(R(bare, None), None) == R(bare, None)


@pytest.mark.parametrize("machine,label", [("rtx4090", "lab-rtx4090"), ("rtx3060", "laptop-rtx3060"),
                                           ("h200", "madar-h200")])
def test_host_keys_by_machine(machine, label):
    for sep in (": ", ":", " : "):
        txt = '{"host"%s"Example-PC", "node"%s"Example-PC", "hostname"%s"x.example.org", "other": "keep"}' % (sep, sep, sep)
        out = json.loads(R(txt, machine))
        assert out == {"host": label, "node": label, "hostname": label, "other": "keep"}
    # non-string values (campaign_summary's host dict) are left alone
    assert R('{"host": {"code": 1}}', machine) == '{"host": {"code": 1}}'
    assert R('{"host": "a\\"b"}', machine) == '{"host": "%s"}' % label


def test_madar_node_names_only_for_h200():
    out = "gpu-0123-04.hpc.example.org\nran on gpu-0123-04.\n"
    assert R(out, "h200") == "madar-h200\nran on madar-h200.\n"
    assert R(out, "rtx4090") == out


def test_sacct_account_column():
    txt = ("JobID|JobName|Account|Partition|NodeList\n"
           "1|job|acct-xyz|gpu|gpu-0123-04\n"
           "1.batch|batch|acct-xyz|gpu|gpu-0123-04\n")
    out = R(txt, "h200", "sacct.txt")
    assert out == ("JobID|JobName|Account|Partition|NodeList\n"
                   "1|job|account|gpu|madar-h200\n"
                   "1.batch|batch|account|gpu|madar-h200\n")
    crlf = R(txt.replace("\n", "\r\n"), "h200", "sacct.txt")
    assert crlf == out.replace("\n", "\r\n")
    assert R(txt, "h200", "other.txt").count("acct-xyz") == 2          # only sacct.txt has the column rule


def test_slurm_account_options():
    s = "#SBATCH --account=acct-xyz\n#SBATCH -A other-acct\nsrun --account other-acct python x.py\n"
    out = R(s, "h200", "job.slurm")
    assert "acct-xyz" not in out and "other-acct" not in out
    assert out == "#SBATCH --account=account\n#SBATCH -A account\nsrun --account account python x.py\n"
    assert R("grep -A 3 foo", "h200", "notes.txt") == "grep -A 3 foo"      # -A is only touched in batch scripts


def test_windows_data_paths():
    assert R("X:/Derived/COSC738/windows-v1", "rtx3060") == "/path/to/course-data/windows-v1"
    assert R('"X:\\\\Derived\\\\COSC738\\\\windows-v1"', "rtx3060").startswith('"/path/to/course-data')
    assert R("X:\\Derived\\COSC738", "rtx3060") == "/path/to/course-data"
    assert R("X:/Data/CCTA/ImageCAS-X_800", None) == "/path/to/ImageCAS-X_800"
    assert R("/srv/COSC738/x", None) == "/srv/COSC738/x"                  # only drive-letter paths


def test_unknown_machine_fallback_and_idempotence():
    assert R('{"host": "A"}', None) == '{"host": "redacted-host"}'
    txt = ('{"host": "Example-PC", "p": "' + HOME + 'example.org/123456/a", "u": "' + UUID1 + '",'
           ' "w": "/data/someone-data/envs/e1"}')
    once = R(txt, "rtx4090")
    assert R(once, "rtx4090") == once


def test_numbers_and_digests_untouched():
    txt = ('{"wall_s": 12.345678901234, "digest": "%s", "n": 1234567, "ts": "2026-11-15T14:00:44+00:00"}'
           % ("ab12" * 16))
    assert R(txt, "rtx4090") == txt


def test_machine_of():
    assert redact.machine_of("rtx4090/c1-J1/x.json") == "rtx4090"
    assert redact.machine_of("rtx3060\\xgpu\\t\\rep0.json") == "rtx3060"
    assert redact.machine_of("h200/M1/job.slurm") == "h200"
    assert redact.machine_of("data/prepare.json") is None


def test_redact_file_bytes_text_and_binary():
    rel = "rtx3060/xdevice/a.json"
    assert redact.redact_file_bytes(rel, b'{"host": "Example-PC"}') == b'{"host": "laptop-rtx3060"}'
    assert redact.redact_file_bytes("rtx3060/a.npy", b'{"host": "Example-PC"}') == b'{"host": "Example-PC"}'
    bad = b'\xff\xfe{"host": "Example-PC"}'                  # not UTF-8 text: untouched
    assert redact.redact_file_bytes(rel, bad) == bad


# ------------------------------------------------------------------------------------------------ tar.gz
def _make_tar(fmt=tarfile.PAX_FORMAT):
    binary = bytes(range(256)) * 8
    buf = io.BytesIO()
    with gzip.GzipFile(filename="orig.tar", mode="wb", fileobj=buf, mtime=12345) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=fmt) as t:
            d = tarfile.TarInfo("out")
            d.type, d.mode, d.mtime = tarfile.DIRTYPE, 0o755, 1700000000
            d.uname, d.gname, d.uid, d.gid = "1234567_zz", "grp_users", 4242, 5252
            t.addfile(d)
            members = [("out/host.json", b'{"host": "Example-PC", "x": 1.5}\n', 1700000001.25, 0o664),
                       ("out/run.log", b"home " + HOME.encode() + b"example.org/123456/p\n", 1700000002, 0o644),
                       ("out/blob.bin", binary, 1700000003, 0o600),
                       ("out/bad.json", b'\xff\xfe{"host": "Example-PC"}', 1700000004, 0o644)]
            for name, body, mtime, mode in members:
                ti = tarfile.TarInfo(name)
                ti.size, ti.mtime, ti.mode = len(body), mtime, mode
                ti.uname, ti.gname, ti.uid, ti.gid = "1234567_zz", "grp_users", 4242, 5252
                t.addfile(ti, io.BytesIO(body))
    return buf.getvalue(), binary


@pytest.mark.parametrize("fmt", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT, tarfile.USTAR_FORMAT])
def test_redact_tar_content_and_metadata(fmt):
    raw, binary = _make_tar(fmt)
    out = redact.redact_tar(raw, "rtx4090")
    with tarfile.open(fileobj=io.BytesIO(raw)) as a, tarfile.open(fileobj=io.BytesIO(out)) as b:
        assert b.format == a.format
        ma, mb = a.getmembers(), b.getmembers()
        assert [m.name for m in mb] == [m.name for m in ma]                 # same order and names
        for x, y in zip(ma, mb):
            assert (y.type, y.mode, y.mtime) == (x.type, x.mode, x.mtime)
            assert (y.uname, y.gname, y.uid, y.gid) == ("user", "users", 1000, 1000)
        body = {m.name: b.extractfile(m).read() for m in mb if m.isreg()}
    assert body["out/host.json"] == b'{"host": "lab-rtx4090", "x": 1.5}\n'
    assert body["out/run.log"] == b"home /home/user/p\n"
    assert body["out/blob.bin"] == binary                                   # binary member untouched
    assert body["out/bad.json"] == b'\xff\xfe{"host": "Example-PC"}'       # undecodable "text" untouched
    assert redact.redact_tar(raw, "rtx4090") == out                         # deterministic
    assert out[:3] == b"\x1f\x8b\x08" and out[3] == 0 and out[4:8] == b"\0\0\0\0"   # no FNAME, mtime 0
    assert redact.redact_file_bytes("rtx4090/c1-J1/x.tar.gz", raw) == out
    again = redact.redact_tar(out, "rtx4090")                               # idempotent as well
    assert again == out


def test_redact_tar_keeps_fractional_mtime_in_pax():
    raw, _ = _make_tar(tarfile.PAX_FORMAT)
    out = redact.redact_tar(raw, "rtx4090")
    with tarfile.open(fileobj=io.BytesIO(out)) as t:
        assert t.getmember("out/host.json").mtime == 1700000001.25


# ------------------------------------------------------------------------------------------------ json.gz
def _gz(body: bytes, name="orig.json", mtime=12345) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename=name, mode="wb", fileobj=buf, mtime=mtime) as g:
        g.write(body)
    return buf.getvalue()


def test_redact_json_gz_content_and_determinism():
    body = b'{"host": "Example-PC", "dur": 12.5, "name": "step:grid"}'
    raw = _gz(body)
    out = redact.redact_file_bytes("rtx3060/traces/b0/rep0_trace.json.gz", raw)
    assert gzip.decompress(out) == b'{"host": "laptop-rtx3060", "dur": 12.5, "name": "step:grid"}'
    assert out[:3] == b"\x1f\x8b\x08" and out[3] == 0 and out[4:8] == b"\0\0\0\0"      # no FNAME, mtime 0
    assert redact.redact_file_bytes("rtx3060/traces/b0/rep0_trace.json.gz", _gz(body, "other.json", 99)) == out
    assert redact.redact_file_bytes("rtx3060/traces/b0/rep0_trace.json.gz", out) == out   # idempotent


def test_redact_json_gz_not_text_untouched():
    rel = "rtx3060/traces/b0/x.json.gz"
    bad = _gz(b'\xff\xfe{"host": "Example-PC"}')
    assert redact.redact_file_bytes(rel, bad) == bad                        # not UTF-8
    junk = b"not a gzip stream"
    assert redact.redact_file_bytes(rel, junk) == junk                      # not gzip
    other = _gz(b'{"host": "Example-PC"}')
    assert redact.redact_file_bytes("rtx3060/traces/b0/x.bin.gz", other) == other    # only .json.gz is rewritten


def test_windows_user_directory():
    bs = chr(92)

    def win(*parts, sep=bs):                  # built from parts, so the test source holds no literal user path
        return sep.join(parts)

    assert R(WUSERS + "Some Person/AppData/Local/Temp/t1/a.json", None) == "/home/user/AppData/Local/Temp/t1/a.json"
    esc = win("X:", "Users", "Some Person", "AppData", "x", sep=bs + bs)            # JSON-escaped separators
    assert R('"%s"' % esc, None) == '"/home/user%s"' % (bs + bs + "AppData" + bs + bs + "x")
    assert R(win("X:", "users", "jdoe", "Documents"), None) == "/home/user" + bs + "Documents"    # any letter case
    assert R("see /Users/jdoe/x and Users of the system", None) == "see /Users/jdoe/x and Users of the system"
    once = R(WUSERS + "Example/a", None)
    assert R(once, None) == once


def test_profiler_trace_name():
    txt = '{"a": 1,\r\n  "traceName": "' + WUSERS + 'Example/AppData/Local/Temp/tmp_ab12/trace.json"\r\n}'
    assert R(txt, "rtx3060") == '{"a": 1,\r\n  "traceName": "trace.json"\r\n}'
    assert R('{"name": "x:y"}', None) == '{"name": "x:y"}'


def test_json_gz_trace_with_user_path():
    body = ('{"traceEvents": [{"name": "update:10", "dur": 1.5}], '
            '"traceName": "' + WUSERS + 'Example/AppData/Local/Temp/tmp1/trace.json"}').encode()
    out = redact.redact_file_bytes("rtx3060/traces/combo/rep0_trace.json.gz", _gz(body))
    txt = gzip.decompress(out).decode()
    assert "Example" not in txt and "Users" not in txt and '"traceName": "trace.json"' in txt
    assert json.loads(txt)["traceEvents"] == [{"name": "update:10", "dur": 1.5}]
