"""campaign.py command line: --only (run a subset of a job) and --e2e-updates (J5/J6 length)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lab"))

import campaign  # noqa: E402


def _dry(capsys, *argv):
    """main(--dry-run ...) -> (names printed, {name: arg string}, stderr)."""
    assert campaign.main(["--dry-run", "--windows", "x", *argv]) == 0
    cap = capsys.readouterr()
    lines = cap.out.splitlines()
    return [ln.split(" ", 1)[0] for ln in lines], {ln.split(" ", 1)[0]: ln.split(" ", 1)[1] for ln in lines}, cap.err


def _names(job):
    return [i["name"] for i in campaign.build_invocations(job, False)]


def test_only_filters_and_keeps_job_order(capsys):
    names, _, _ = _dry(capsys, "--job", "J2", "--only", "thr_p1,thr_b0")
    assert names == ["thr_b0", "thr_p1"]
    names, _, _ = _dry(capsys, "--job", "J2", "--only", "thr_p1,thr_b2,thr_b0")
    assert names == ["thr_b0", "thr_b2", "thr_p1"]


def test_only_ignores_whitespace(capsys):
    names, _, _ = _dry(capsys, "--job", "J2", "--only", " thr_b3 , thr_b0 ")
    assert names == ["thr_b0", "thr_b3"]


@pytest.mark.parametrize("job,only", [("J1", "tier_b0"), ("J1", "attr_p4,tier_p1"), ("J3", "thr_combo32"),
                                      ("J4", "sweep_b0_mb1,cold_b0"), ("J5", "e2e_b0"), ("J6", "e2e_combo")])
def test_only_other_jobs(capsys, job, only):
    names, _, _ = _dry(capsys, "--job", job, "--only", only)
    wanted = {n.strip() for n in only.split(",")}
    assert names == [n for n in _names(job) if n in wanted]


def test_only_dry_run_args_unchanged(capsys):
    full_names, full_args, _ = _dry(capsys, "--job", "J2")
    names, args, _ = _dry(capsys, "--job", "J2", "--only", "thr_b1")
    assert names == ["thr_b1"] and len(full_names) == 6
    assert args["thr_b1"] == full_args["thr_b1"]


@pytest.mark.parametrize("only", ["nope", "thr_b0,nope", "tier_b0", "thr_b0,thr_b0", "thr_b0, thr_p1,thr_b0",
                                  "", " ", ",", " , "])
def test_only_bad_names_exit(only):
    with pytest.raises(SystemExit) as ei:
        campaign.main(["--dry-run", "--windows", "x", "--job", "J2", "--only", only])
    msg = str(ei.value)
    assert "--only" in msg
    for n in _names("J2"):                       # the message lists the valid names
        assert n in msg


def test_select_invocations_none_is_identity():
    invs = campaign.build_invocations("J2", False)
    assert campaign.select_invocations(invs, None, "J2") is invs


def test_e2e_updates_default_is_2000(capsys):
    for job, name in (("J5", "e2e_b0"), ("J6", "e2e_combo")):
        _, args, err = _dry(capsys, "--job", job)
        assert "--updates 2000 " in args[name] + " "
        assert err == ""


@pytest.mark.parametrize("job,name", [("J5", "e2e_b0"), ("J6", "e2e_combo")])
def test_e2e_updates_override(capsys, job, name):
    _, args, err = _dry(capsys, "--job", job, "--e2e-updates", "1500")
    assert "--updates 1500 " in args[name]
    assert "--warmup 0 " in args[name] and "--weights-digest" in args[name]
    assert err == ""
    _, args, _ = _dry(capsys, "--job", job, "--e2e-updates", "1500", "--smoke")
    assert f"--updates {campaign.scale(1500, True)} " in args[name]
    assert campaign.scale(1500, True) == 75


@pytest.mark.parametrize("bad", ["0", "-5"])
def test_e2e_updates_must_be_positive(bad):
    with pytest.raises(SystemExit) as ei:
        campaign.main(["--dry-run", "--windows", "x", "--job", "J5", "--e2e-updates", bad])
    assert "--e2e-updates" in str(ei.value)


def test_e2e_updates_ignored_with_warning_for_other_jobs(capsys):
    for job in ("J1", "J2", "J3", "J4"):
        names, args, _ = _dry(capsys, "--job", job)
        names2, args2, err = _dry(capsys, "--job", job, "--e2e-updates", "1500")
        assert (names, args) == (names2, args2)
        assert "--e2e-updates" in err and err.count("\n") == 1
    _, _, err = _dry(capsys, "--job", "J2", "--e2e-updates", "2000")      # default value: silent
    assert err == ""


def test_build_invocations_signature_backward_compatible():
    assert campaign.build_invocations("J5", False) == campaign.build_invocations("J5", False, 2000)
    inv = campaign.build_invocations("J6", True, 1500)[0]["args"]
    assert inv[inv.index("--updates") + 1] == "75"


def _fake_run(tmp_path, monkeypatch, argv):
    """Run campaign.main for real, but with run_logged/host_info/gpu_snapshot stubbed: no subprocess."""
    import json
    cmds = []

    def fake_run_logged(cmd, env, cwd, log_prefix, timeout):
        cmds.append([str(c) for c in cmd])
        return {"cmd": cmds[-1], "exit_code": 0, "timed_out": False, "wall_s": 0.0}

    monkeypatch.setattr(campaign, "run_logged", fake_run_logged)
    monkeypatch.setattr(campaign, "host_info", lambda code: {})
    monkeypatch.setattr(campaign, "gpu_snapshot", lambda: [])
    out, work = tmp_path / "out", tmp_path / "work"
    assert campaign.main(["--windows", "x", "--out", str(out), "--work", str(work), *argv]) == 0
    return cmds, json.loads((out / "campaign_summary.json").read_text())


def _bench_variants(cmds):
    return [c[c.index("--variant") + 1] for c in cmds if "exactload.bench" in c]


def test_only_one_time_setup_follows_filtered_list(tmp_path, monkeypatch):
    # J2 full: OpenMP build (b3/b3fma) and HU cache (b1) are both needed
    cmds, s = _fake_run(tmp_path / "a", monkeypatch, ["--job", "J2"])
    flat = [" ".join(c) for c in cmds]
    assert any("build_omp" in f for f in flat) and any("cache_build" in f for f in flat)
    assert s["only"] is None and "e2e_updates" not in s
    # only b0/p1: neither is built
    cmds, s = _fake_run(tmp_path / "b", monkeypatch, ["--job", "J2", "--only", "thr_p1,thr_b0"])
    assert _bench_variants(cmds) == ["b0", "p1"]
    assert not any("build_omp" in " ".join(c) or "cache_build" in " ".join(c) for c in cmds)
    assert s["only"] == ["thr_b0", "thr_p1"] and s["one_time"] == {}
    assert [i["name"] for i in s["invocations"]] == ["thr_b0", "thr_p1"] and s["all_ok"] is True
    # b3 only: OpenMP build but no HU cache
    cmds, _ = _fake_run(tmp_path / "c", monkeypatch, ["--job", "J2", "--only", "thr_b3fma"])
    flat = [" ".join(c) for c in cmds]
    assert any("build_omp" in f for f in flat) and not any("cache_build" in f for f in flat)
    # b1 only: HU cache but no OpenMP build; the bench gets --hu-cache
    cmds, _ = _fake_run(tmp_path / "d", monkeypatch, ["--job", "J2", "--only", "thr_b1"])
    flat = [" ".join(c) for c in cmds]
    assert any("cache_build" in f for f in flat) and not any("build_omp" in f for f in flat)
    assert "--hu-cache" in cmds[-1]


def test_summary_records_e2e_updates_for_j5_j6_only(tmp_path, monkeypatch):
    cmds, s = _fake_run(tmp_path / "a", monkeypatch, ["--job", "J5", "--e2e-updates", "1500"])
    assert s["e2e_updates"] == 1500 and s["only"] is None
    assert cmds[-1][cmds[-1].index("--updates") + 1] == "1500"
    _, s = _fake_run(tmp_path / "b", monkeypatch, ["--job", "J6"])
    assert s["e2e_updates"] == 2000
    _, s = _fake_run(tmp_path / "c", monkeypatch, ["--job", "J3", "--only", "thr_p3", "--e2e-updates", "7"])
    assert "e2e_updates" not in s and s["only"] == ["thr_p3"]


# ---------------------------------------------------------------- J7 portable noise
J7_NAMES = ([f"tier_{v}_port" for v in campaign.PRESET_ORDER]
            + ["attr_b0", "attr_b0_port", "thr_b0", "thr_b0_port", "thr_combo", "thr_combo_port"])


def _has_noise_chunk(inv):
    return "--noise-chunk" in inv["args"]


def test_j7_names_and_order():
    assert len(J7_NAMES) == 17
    assert _names("J7") == J7_NAMES


def test_j7_invocation_fields():
    invs = {i["name"]: i for i in campaign.build_invocations("J7", False)}
    for v in campaign.PRESET_ORDER:
        i = invs[f"tier_{v}_port"]
        a = i["args"]
        assert i["variant"] == v and i["group"] == "tier" and i["dump"] == 16
        assert a[a.index("--updates") + 1] == "10" and a[a.index("--warmup") + 1] == "2"
        assert a[a.index("--reps") + 1] == "2" and a[a.index("--precision") + 1] == "fp32det"
    for n in ("attr_b0", "attr_b0_port"):
        i = invs[n]
        a = i["args"]
        assert i["variant"] == "b0" and i["group"] == "attribution" and i["dump"] == 0
        assert a[a.index("--mode") + 1] == "attribution"
        assert (a[a.index("--updates") + 1], a[a.index("--warmup") + 1], a[a.index("--reps") + 1]) == ("40", "10", "1")
    for n, v in (("thr_b0", "b0"), ("thr_b0_port", "b0"), ("thr_combo", "combo"), ("thr_combo_port", "combo")):
        i = invs[n]
        a = i["args"]
        assert i["variant"] == v and i["group"] == "throughput" and i["dump"] == 0
        assert a[a.index("--mode") + 1] == "throughput"
        assert (a[a.index("--updates") + 1], a[a.index("--warmup") + 1], a[a.index("--reps") + 1]) == ("200", "20", "3")
    # the port variants differ from their plain twins only by the noise-chunk args
    for n in ("attr_b0", "thr_b0", "thr_combo"):
        assert invs[n + "_port"]["args"] == invs[n]["args"] + campaign.PORT


def test_noise_chunk_only_on_port_invocations():
    assert campaign.PORTABLE_NOISE_CHUNK == 8192
    assert campaign.PORT == ["--noise-chunk", "8192"]
    for job in ("J1", "J2", "J3", "J4", "J5", "J6", "J7"):
        for smoke in (False, True):
            for i in campaign.build_invocations(job, smoke):
                a = i["args"]
                if job == "J7" and i["name"].endswith("_port"):
                    assert a.count("--noise-chunk") == 1
                    assert a[a.index("--noise-chunk") + 1] == "8192"
                    assert " ".join(a).count("--noise-chunk 8192") == 1
                else:
                    assert "--noise-chunk" not in a, (job, i["name"])


def test_tier_ref_values():
    for i in campaign.build_invocations("J1", False):
        if i["group"] == "tier":
            assert i["ref"] == "tier_b0"
    j1_tiers = [i for i in campaign.build_invocations("J1", False) if i["group"] == "tier"]
    assert len(j1_tiers) == len(campaign.PRESET_ORDER)
    j7_tiers = [i for i in campaign.build_invocations("J7", False) if i["group"] == "tier"]
    assert len(j7_tiers) == len(campaign.PRESET_ORDER)
    for i in j7_tiers:
        assert i["ref"] == "tier_b0_port"
    # the reference run is itself a tier run of the same job
    for job in ("J1", "J7"):
        invs = campaign.build_invocations(job, False)
        refs = {i["ref"] for i in invs if i["group"] == "tier"}
        assert len(refs) == 1 and refs <= {i["name"] for i in invs}


def test_j7_only_selection(capsys):
    names, _, _ = _dry(capsys, "--job", "J7", "--only", "thr_combo_port,tier_b0_port")
    assert names == ["tier_b0_port", "thr_combo_port"]
    names, args, _ = _dry(capsys, "--job", "J7", "--only", "tier_b0_port,thr_combo_port")
    assert names == ["tier_b0_port", "thr_combo_port"]
    assert all("--noise-chunk 8192" in args[n] for n in names)
    with pytest.raises(SystemExit) as ei:                  # J1's names are not J7's
        campaign.main(["--dry-run", "--windows", "x", "--job", "J7", "--only", "tier_b0"])
    assert "--only" in str(ei.value) and "tier_b0_port" in str(ei.value)


def test_j7_smoke_scaling():
    full = {i["name"]: i["args"] for i in campaign.build_invocations("J7", False)}
    smoke = {i["name"]: i["args"] for i in campaign.build_invocations("J7", True)}
    a = smoke["tier_b1_port"]
    assert a[a.index("--updates") + 1] == "2" and campaign.scale(10, True) == 2
    assert a[a.index("--warmup") + 1] == "2"
    assert a[a.index("--noise-chunk") + 1] == "8192"           # the chunk size is not scaled
    assert smoke["thr_combo_port"][smoke["thr_combo_port"].index("--updates") + 1] == "10"
    assert list(full) == list(smoke)


def test_j7_dry_run(capsys):
    names, args, err = _dry(capsys, "--job", "J7")
    assert names == J7_NAMES and err == ""
    assert "--precision fp32det" in args["tier_b0_port"]
    _, _, err = _dry(capsys, "--job", "J7", "--e2e-updates", "1500")     # warned and ignored like J1-J4
    assert "--e2e-updates" in err and err.count("\n") == 1
    names2, args2, _ = _dry(capsys, "--job", "J7", "--e2e-updates", "1500")
    assert (names2, args2) == (names, args)
    names3, _, _ = _dry(capsys, "--job", "J7", "--smoke")
    assert names3 == J7_NAMES
