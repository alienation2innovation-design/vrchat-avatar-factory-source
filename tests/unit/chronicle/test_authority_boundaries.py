"""The authority gate at every REAL boundary, failing closed FIRST.

Each boundary is driven through its production entrypoint with the
thing that would do damage -- the lease, the Blender spawn, the job
file, the chronicle append -- replaced by a tripwire. A refusal that
happens after the tripwire is not a refusal, so every negative case
asserts the tripwire never fired and nothing was staged, and every
boundary has a positive control proving the tripwire is reachable.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from factory.chronicle import iteration as IT

REPO = Path(__file__).resolve().parents[3]
for p in (str(REPO), str(REPO / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, p)

LINEAGE = "lord-z-full-rebuild-v1"


class Tripwire(Exception):
    pass


def trip(*a, **k):
    raise Tripwire("reached")


def _subject(repo, name="subject.blend", data=b"BLEND:subject"):
    path = Path(repo) / name
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


FIXTURE_ACTIONS = ("fixture-read", "forearm-connector")


def _open_writer(repo, source, actions=FIXTURE_ACTIONS):
    from tests.unit.chronicle.conftest import make_lord_z_package
    if not (Path(repo) / "avatar-projects" / "lord-z" / "PROJECT.json").is_file():
        make_lord_z_package(Path(repo))
    plan = IT.open_iteration(repo, "lord-z", kind="plan", subject="s",
                             scope="wrist recovery", source_sha256=source,
                             actions=list(actions))
    return IT.open_iteration(repo, "lord-z", kind="writer", subject="w",
                             parent=plan["iteration_id"])


def _job(repo, sha, *, avatar="lord-z", name="job.json", action="fixture-read"):
    job = {"schema": "af-lord-z-blender-job/1", "avatar_id": avatar,
           "action": action,
           "lineage_id": LINEAGE, "repo_root": str(repo),
           "subject": {"path": "subject.blend", "sha256": sha}}
    # a job builder stamps the canonical work the package derives (a job
    # without it is refused at the gate: test_launch_work_binding.py). With
    # no package yet -- or for a product that has none -- there is nothing
    # to stamp from, and the unstamped job is exactly what gets refused.
    try:
        job = IT.stamp_work(repo, job)
    except IT.IterationError:
        pass
    path = Path(repo) / name
    path.write_text(json.dumps(job), encoding="utf-8")
    return path


# --- tools/lb_qa.py run_stage ---------------------------------------------

@pytest.fixture
def lbqa(monkeypatch):
    import subprocess
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "WriterLease", trip)
    monkeypatch.setattr(lb_qa.attest, "spawn_blender", trip)
    monkeypatch.setattr(subprocess, "run", trip)
    monkeypatch.setattr(subprocess, "Popen", trip)
    return lb_qa


def test_lb_qa_refuses_the_lord_z_stage_without_authority(authority_repo,
                                                          lbqa):
    _, sha = _subject(authority_repo)
    job = _job(authority_repo, sha)
    with pytest.raises(SystemExit, match="REFUSED"):
        lbqa.run_stage("lord_z_component_stage", ["--job", str(job)],
                       repo_root=authority_repo)
    assert not (authority_repo / "builds" / "_attest").exists()


def test_lb_qa_refuses_a_subject_the_plan_did_not_bind(authority_repo, lbqa,
                                                       monkeypatch):
    _, sha = _subject(authority_repo)
    import subprocess
    monkeypatch.undo()               # git is needed to open the iteration
    _open_writer(authority_repo, "c" * 64)
    monkeypatch.setattr(lbqa, "WriterLease", trip)
    monkeypatch.setattr(lbqa.attest, "spawn_blender", trip)
    monkeypatch.setattr(subprocess, "run", trip)
    with pytest.raises(SystemExit, match="source"):
        lbqa.run_stage("lord_z_component_stage",
                       ["--job", str(_job(authority_repo, sha))],
                       repo_root=authority_repo)


def test_lb_qa_refuses_an_unreadable_lord_z_job(authority_repo, lbqa):
    with pytest.raises(SystemExit, match="REFUSED"):
        lbqa.run_stage("lord_z_component_stage",
                       ["--job", str(authority_repo / "missing.json")],
                       repo_root=authority_repo)


def test_lb_qa_refuses_any_stage_whose_job_declares_lord_z(authority_repo,
                                                           lbqa, tmp_path):
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    (stage_dir / "probe.py").write_text("print('x')\n", encoding="utf-8")
    _, sha = _subject(authority_repo)
    with pytest.raises(SystemExit, match="REFUSED"):
        lbqa.run_stage("probe", ["--job", str(_job(authority_repo, sha,
                                                   avatar="Lord Zyvrax"))],
                       repo_root=authority_repo, stage_dir=stage_dir,
                       host=True)


def test_lb_qa_leaves_other_stages_alone(authority_repo, lbqa, tmp_path):
    """Positive control: a non-Lord-Z stage reaches the lease."""
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    (stage_dir / "probe.py").write_text("print('x')\n", encoding="utf-8")
    _, sha = _subject(authority_repo)
    with pytest.raises(Tripwire):
        lbqa.run_stage("probe", ["--job", str(_job(authority_repo, sha,
                                                   avatar="kairo"))],
                       repo_root=authority_repo, stage_dir=stage_dir,
                       host=True)


def test_lb_qa_reaches_the_lease_under_live_authority(authority_repo,
                                                      monkeypatch):
    """Positive control: bound authority, matching subject -> the lease."""
    _, sha = _subject(authority_repo)
    _open_writer(authority_repo, sha)
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "WriterLease", trip)
    with pytest.raises(Tripwire):
        lb_qa.run_stage("lord_z_component_stage",
                        ["--job", str(_job(authority_repo, sha))],
                        repo_root=authority_repo)


# --- tools/af/lord_z_components.py ------------------------------------------

@pytest.fixture
def lzc(authority_repo, monkeypatch):
    from tests.unit.chronicle.conftest import make_lord_z_package
    make_lord_z_package(Path(authority_repo))
    import lord_z_components as CLI
    monkeypatch.setattr(CLI, "REPO_ROOT", authority_repo)
    monkeypatch.setattr(CLI, "_run_stage", trip)
    return CLI


def _forearm(repo, subject):
    return ["forearm-connector", "--subject", str(subject),
            "--census", str(repo / "census.json"),
            "--evidence-root", str(repo),
            "--staging", str(repo / "staging" / "r1"),
            "--receipt", str(repo / "evidence" / "r1" / "receipt.json")]


def test_lord_z_launch_refuses_before_staging(authority_repo, lzc, capsys):
    subject, _ = _subject(authority_repo)
    rc = lzc.main(_forearm(authority_repo, subject))
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["result"] == "REFUSED"
    assert "writer" in out["why"]
    assert not (authority_repo / "staging").exists()
    assert not (authority_repo / "evidence").exists()


def test_lord_z_launch_refuses_a_subject_the_plan_did_not_bind(
        authority_repo, lzc, capsys):
    subject, _ = _subject(authority_repo)
    _open_writer(authority_repo, "c" * 64)
    rc = lzc.main(_forearm(authority_repo, subject))
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and "source" in out["why"]
    assert not (authority_repo / "staging").exists()


def test_lord_z_launch_refuses_under_a_closed_plan(authority_repo, lzc,
                                                   capsys):
    subject, sha = _subject(authority_repo)
    writer = _open_writer(authority_repo, sha)
    plan_dir = (authority_repo / IT.ROOT / "lord-z" / writer["parent"])
    receipt = {"schema": IT.CLOSE_RECEIPT_SCHEMA,
               "iteration_id": writer["parent"], "product": "lord-z",
               "closed_utc": "2026-09-24T00:00:00Z", "declaration": {}}
    receipt["receipt_digest"] = IT.receipt_digest(receipt)
    (plan_dir / "close.json").write_text(json.dumps(receipt),
                                         encoding="utf-8")
    rc = lzc.main(_forearm(authority_repo, subject))
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and "not OPEN" in out["why"]
    assert not (authority_repo / "staging").exists()


def test_lord_z_launch_passes_the_gate_under_live_authority(
        authority_repo, lzc, monkeypatch):
    """Positive control: the gate lets the bound subject through to the
    stage (the tripwire), having staged the job only after it."""
    subject, sha = _subject(authority_repo)
    _open_writer(authority_repo, sha)
    monkeypatch.setattr(lzc.SC, "load_census", lambda p: object())
    monkeypatch.setattr(lzc.C, "load_foundation", lambda root: object())
    monkeypatch.setattr(
        lzc, "_whole_character_job",
        lambda census, ev, staging, receipt, **k: ({"subject": {
            "sha256": sha}}, ()))
    with pytest.raises(Tripwire):
        lzc.main(_forearm(authority_repo, subject))
    assert (authority_repo / "staging" / "r1" / "job.json").is_file()


# --- factory/components/runner.py production_producer -----------------------

def test_production_producer_refuses_before_the_job_file(authority_repo,
                                                         monkeypatch):
    from factory.components import runner
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "run_stage", trip)
    staging = authority_repo / "st" / "i000"
    job = {"repo_root": str(authority_repo), "staging": str(staging),
           "avatar_id": "lord-z", "lineage_id": LINEAGE,
           "action": "fixture-read"}
    with pytest.raises(IT.IterationError):
        runner.production_producer(job)
    assert not (authority_repo / "st").exists()


def test_production_producer_reaches_the_stage_under_authority(
        authority_repo, monkeypatch):
    from factory.components import runner
    from tools import lb_qa
    _open_writer(authority_repo, IT.NONE_SOURCE)
    monkeypatch.setattr(lb_qa, "run_stage", trip)
    staging = authority_repo / "st" / "i000"
    job = {"repo_root": str(authority_repo), "staging": str(staging),
           "avatar_id": "lord-z", "lineage_id": LINEAGE,
           "action": "fixture-read"}
    with pytest.raises(Tripwire):
        runner.production_producer(job)


def test_production_producer_refuses_a_foreign_lineage(authority_repo,
                                                       monkeypatch):
    from factory.components import runner
    from tools import lb_qa
    _open_writer(authority_repo, IT.NONE_SOURCE)
    monkeypatch.setattr(lb_qa, "run_stage", trip)
    job = {"repo_root": str(authority_repo),
           "staging": str(authority_repo / "st" / "i000"),
           "avatar_id": "lord-z", "lineage_id": "lord-zyvrax",
           "action": "fixture-read"}
    with pytest.raises(IT.IterationError, match="lineage"):
        runner.production_producer(job)
    assert not (authority_repo / "st").exists()


# --- tools/af/lead.py --------------------------------------------------------

def _assessment():
    from factory.supervisor import verdict as V
    return {"verdict": V.READY_FOR_GARY, "verdict_row": {"why": "w"},
            "milestone": "af-r15", "capacity": {},
            "board": {"startable_now": [], "running": [], "refillable": [],
                      "orchestrator_defect": False}}


def test_lead_record_fails_closed_without_authority(authority_repo,
                                                    monkeypatch, capsys):
    from tools.af import lead
    monkeypatch.setattr(lead.B, "assess", trip)
    monkeypatch.setattr(lead, "record", trip)
    rc = lead.main(["--avatar-id", "lord-z", "--repo-root",
                    str(authority_repo), "--record"])
    out = capsys.readouterr().out
    assert rc != 0
    assert "AUTHORITY: MISSING" in out
    assert not (authority_repo / "builds" / "_orchestration").exists()


def test_lead_read_only_prints_authority_missing(authority_repo, monkeypatch,
                                                 capsys):
    from tools.af import lead
    monkeypatch.setattr(lead.B, "assess", lambda *a: _assessment())
    rc = lead.main(["--avatar-id", "lord-zyvrax", "--repo-root",
                    str(authority_repo)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "AUTHORITY: MISSING" in out


def _reached(monkeypatch, lead):
    calls = []
    monkeypatch.setattr(lead.B, "assess",
                        lambda *a: calls.append(a) or _assessment())
    monkeypatch.setattr(lead, "record", lambda *a: calls.append("record"))
    return calls


def test_lead_record_proceeds_under_an_open_plan(authority_repo, monkeypatch,
                                                 capsys):
    """Positive control: a live plan lets the record action through."""
    from tools.af import lead
    IT.open_iteration(authority_repo, "lord-z", kind="plan", subject="s",
                      scope="wrist", source_sha256=IT.NONE_SOURCE)
    calls = _reached(monkeypatch, lead)
    rc = lead.main(["--avatar-id", "lord-z", "--repo-root",
                    str(authority_repo), "--record"])
    assert rc == 0 and "record" in calls
    assert "AUTHORITY: PRESENT" in capsys.readouterr().out


def test_lead_leaves_other_avatars_alone(authority_repo, monkeypatch, capsys):
    from tools.af import lead
    calls = _reached(monkeypatch, lead)
    rc = lead.main(["--avatar-id", "kairo", "--repo-root",
                    str(authority_repo), "--record"])
    assert rc == 0 and "record" in calls
    assert "AUTHORITY: NOT_APPLICABLE" in capsys.readouterr().out
