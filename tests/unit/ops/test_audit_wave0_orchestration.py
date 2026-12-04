"""Audit 2026-11-12 (builds/_audit/2026-11-12-pipeline-c112785d), wave 0, orchestration findings O1, O2 and O5: the audit's reproduced counterexamples as regression tests,
each beside a control that must keep working.  The real entry points are called (tools.lb_qa.require_product_authority, factory.ops.ownership.lead_ownership and the Studio
bridge dispatch, factory.supervisor.lease.canonical_root / WriterLease.path); applications and git are replaced by fakes."""
import json
import subprocess

import pytest

from factory.avatar import active_mission as AM
from factory.ops import ownership as OWN
from factory.supervisor import lease as LEASE
from tests.unit.af.test_region_family_identity import SYNTH, bare, repo  # noqa: F401  (fixtures)
from tests.unit.ops.test_ops_claude_session import stub as claude_stub  # noqa: F401
from tests.unit.ops.test_ops_recovery import PRODUCT, cat, world  # noqa: F401  (fixture)
from tests.unit.ops.test_ops_studio_bridge import _no_host_probe, bridge, declare  # noqa: F401  (fixtures)
from tools import lb_qa


# ---- O1: an unexpected failure while establishing the active mission stops the stage gate ---------------------------------------------------------------
def _with_policy(repo, monkeypatch):  # noqa: F811
    """a packaged product whose project carries an appearance policy (so the active-mission block applies); the separate whole-avatar baseline gate that runs before it is
    switched off for these tests so the mission block is what is exercised"""
    from factory.avatar import carrier_baseline as CB
    monkeypatch.setattr(CB, "stage_requires_baseline", lambda stage, repo_root=None: False)
    p = repo / "avatar-projects" / SYNTH / "PROJECT.json"
    doc = json.loads(p.read_text("utf-8"))
    doc.setdefault("appearance_policy", {"fixture": True})
    p.write_text(json.dumps(doc), "utf-8")
    from factory.avatar import appearance_authority as AA
    reached = []

    def next_gate(*a, **k):                                                                        # the gate that runs immediately AFTER the active-mission block
        reached.append("LATER_WRITER_GATE_REACHED")
        raise AA.AppearanceAuthorityRefused("sentinel: the next gate was reached")
    monkeypatch.setattr(AA, "require", next_gate)
    return reached


@pytest.mark.parametrize("exc", [RuntimeError("store unreadable"), OSError("disk error"), ValueError("bad record"), KeyError("plan")])
def test_o1_an_unexpected_mission_error_refuses_before_any_later_gate(repo, monkeypatch, exc):  # noqa: F811
    reached = _with_policy(repo, monkeypatch)

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(AM, "require_current", boom)
    with pytest.raises(SystemExit, match="cannot establish the active mission"):
        lb_qa.require_product_authority("probe", [], repo, SYNTH, job={"avatar_id": SYNTH})
    assert reached == []


def test_o1_controls_current_reaches_the_later_gate_and_a_typed_refusal_still_stops(repo, monkeypatch):  # noqa: F811
    reached = _with_policy(repo, monkeypatch)
    monkeypatch.setattr(AM, "require_current", lambda *a, **k: {"status": "CURRENT"})
    with pytest.raises(SystemExit, match="sentinel: the next gate was reached"):
        lb_qa.require_product_authority("probe", [], repo, SYNTH, job={"avatar_id": SYNTH})
    assert reached == ["LATER_WRITER_GATE_REACHED"]

    def refused(*a, **k):
        raise AM.ActiveMissionRefused("%s: the active mission is MISMATCH: stale target" % SYNTH)
    monkeypatch.setattr(AM, "require_current", refused)
    with pytest.raises(SystemExit, match="the active mission is MISMATCH"):
        lb_qa.require_product_authority("probe", [], repo, SYNTH, job={"avatar_id": SYNTH})
    assert reached == ["LATER_WRITER_GATE_REACHED"]                                                # the typed refusal stopped before the next gate: nothing was added


# ---- O2: Lead ownership is writable only while the active mission is CURRENT ----------------------------------------------------------------------------
def _own(tmp_path, mission):
    declare(tmp_path, interface="studio", interface_session="s1")
    return OWN.lead_ownership(tmp_path, "p", interface="studio", session="s1", derive=lambda repo, product=None, **k: mission)


def test_o2_control_a_current_mission_with_a_plan_is_writable(tmp_path):
    out = _own(tmp_path, {"status": "CURRENT", "plan": {"id": "p1"}, "candidate": {"sha256": "a" * 64}, "problems": []})
    assert out["may_mutate"] is True and out["why"] == []


@pytest.mark.parametrize("status", ["MISMATCH", "AMBIGUOUS", "NO_ACTIVE_MISSION", None, "current"])
def test_o2_a_mission_that_is_not_current_is_not_writable_even_with_a_plan_id(tmp_path, status):
    out = _own(tmp_path, {"status": status, "plan": {"id": "p1"}, "candidate": {"sha256": "a" * 64}, "problems": ["stale target"]})
    assert out["may_mutate"] is False
    assert any("not CURRENT" in w for w in out["why"]) and any("stale target" in w for w in out["why"]), out["why"]


def test_o2_a_current_mission_without_a_plan_stays_refused(tmp_path):
    out = _own(tmp_path, {"status": "CURRENT", "plan": {"id": None}, "problems": []})
    assert out["may_mutate"] is False and any("no open authority-bound plan" in w for w in out["why"])


def test_o2_the_studio_bridge_dispatches_nothing_on_a_mismatched_mission(world, bridge, monkeypatch):  # noqa: F811
    (world.repo / "factory" / "ops").mkdir(parents=True)
    state = {"status": "MISMATCH"}
    monkeypatch.setattr(AM, "derive", lambda repo, product=None, **k: {"status": state["status"], "plan": {"id": "plan-fixture"}, "candidate": {"sha256": world.job["candidate_sha256"]},
                                                                      "problems": ["the appearance target changed after the plan opened"] if state["status"] != "CURRENT" else []})
    declare(world.repo, interface="studio", interface_session="studio-test", handed_over_by="the terminal Lead", handed_over_utc="2026-11-05T12:00:00Z")
    c = bridge(world.repo)
    own = c.send("GET", "/ownership?product=" + PRODUCT)[1]
    assert own["may_mutate"] is False and any("not CURRENT" in w for w in own["why"])
    rec = c.send("POST", "/ops/finish-repair", {"request_id": "rq-mismatch", "args": {"job": world.job}, "wait_s": 60})[1]
    assert cat(rec["envelope"]) == "CAPABILITY_UNAVAILABLE" and world.launches == [] and not world.receipt.exists()
    assert c.bridge.epochs.get(PRODUCT) is None                                                    # no ownership epoch was claimed for the refused dispatch
    state["status"] = "CURRENT"                                                                    # the paired control: the same request shape runs once the mission holds
    rec = c.send("POST", "/ops/finish-repair", {"request_id": "rq-current", "args": {"job": world.job}, "wait_s": 60})[1]
    assert rec["envelope"]["state"] == "OK" and len(world.launches) == 1


# ---- O5: a failed git lookup may not give a linked checkout a private lock / builds root ------------------------------------------------------------------
@pytest.fixture()
def checkouts(tmp_path, monkeypatch):
    """a main checkout and two linked worktrees, as git lays them out on disk (no git is run)"""
    monkeypatch.setattr(LEASE, "_CANONICAL", {})
    main = tmp_path / "main"
    (main / ".git" / "worktrees").mkdir(parents=True)
    (main / ".git" / "objects").mkdir()                                                              # a real git directory has HEAD and an object store
    (main / ".git" / "HEAD").write_text("ref: refs/heads/main\n", "utf-8")
    links = []
    for name in ("w1", "w2"):
        admin = main / ".git" / "worktrees" / name
        admin.mkdir()
        (admin / "commondir").write_text("../..\n", "utf-8")
        wt = tmp_path / "lanes" / name
        wt.mkdir(parents=True)
        (wt / ".git").write_text("gitdir: %s\n" % admin.as_posix(), "utf-8")
        (admin / "gitdir").write_text((wt / ".git").as_posix() + "\n", "utf-8")
        links.append(wt)
    return main, links


def _git_fails(monkeypatch, exc=OSError("git not available")):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if isinstance(exc, BaseException):
            raise exc
        return exc
    monkeypatch.setattr(LEASE.subprocess, "run", run)
    return calls


def test_o5_two_worktrees_resolve_one_lease_namespace_even_when_git_fails(checkouts, monkeypatch):
    main, (w1, w2) = checkouts
    _git_fails(monkeypatch)
    assert LEASE.canonical_root(w1) == main.resolve() == LEASE.canonical_root(w2) == LEASE.canonical_root(main)
    assert LEASE.builds_root(w1) == main.resolve() / "builds"
    assert LEASE.WriterLease(w1, "blender").path == LEASE.WriterLease(w2, "blender").path
    assert str(LEASE.WriterLease(w1, "blender").path).startswith(str(main.resolve()))


@pytest.mark.parametrize("failure", [OSError("git not available"), subprocess.TimeoutExpired("git", 30),
                                     subprocess.CompletedProcess(["git"], 128, "", "fatal: not a git repository"), subprocess.CompletedProcess(["git"], 0, "\n", "")])
def test_o5_an_unresolvable_linked_checkout_is_refused_and_the_failure_is_not_cached(checkouts, monkeypatch, failure):
    main, (w1, w2) = checkouts
    (w1 / ".git").write_text("gitdir: %s\n" % (main / ".git" / "worktrees" / "gone").as_posix(), "utf-8")       # the pointer names an admin dir that does not exist
    _git_fails(monkeypatch, failure)
    with pytest.raises(LEASE.CanonicalRootUnresolved):
        LEASE.canonical_root(w1)
    with pytest.raises(LEASE.CanonicalRootUnresolved):
        LEASE.builds_root(w1)
    with pytest.raises(LEASE.CanonicalRootUnresolved):
        LEASE.WriterLease(w1, "blender").path
    assert not (w1 / "builds").exists() and str(w1.resolve()) not in LEASE._CANONICAL                # nothing private was accepted, created or remembered
    monkeypatch.setattr(LEASE.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, str(main / ".git") + "\n", ""))
    assert LEASE.canonical_root(w1) == main.resolve()                                                # git recovers: the same process now gets the shared root


def test_o5_controls_a_successful_lookup_and_a_plain_folder_behave_as_before(checkouts, tmp_path, monkeypatch):
    main, (w1, w2) = checkouts
    monkeypatch.setattr(LEASE.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, str(main / ".git") + "\n", ""))
    assert LEASE.canonical_root(w1) == main.resolve() and LEASE.canonical_root(w2) == main.resolve()
    monkeypatch.setattr(LEASE, "_CANONICAL", {})
    bare_dir = tmp_path / "not-a-checkout"
    bare_dir.mkdir()
    _git_fails(monkeypatch, subprocess.CompletedProcess(["git"], 128, "", "fatal: not a git repository"))
    assert LEASE.canonical_root(bare_dir) == bare_dir.resolve() and LEASE.builds_root(bare_dir) == bare_dir.resolve() / "builds"   # a bare fixture folder: unchanged


# ---- review R2 (Codex, 6abc2c2b): damaged worktree metadata may not yield a different root than the healthy sibling -------------------------------------
def _damage(kind, main, wt):
    admin = main / ".git" / "worktrees" / wt.name
    if kind == "missing commondir":
        (admin / "commondir").unlink()
    elif kind == "empty commondir":
        (admin / "commondir").write_text("\n", "utf-8")
    elif kind == "commondir names a folder that is not a git directory":
        (admin / "commondir").write_text("..\n", "utf-8")                                           # -> main/.git/worktrees
    elif kind == "commondir names nothing":
        (admin / "commondir").write_text("../../../gone/.git\n", "utf-8")
    elif kind == "empty gitdir pointer":
        (wt / ".git").write_text("gitdir:\n", "utf-8")
    elif kind == "not a pointer":
        (wt / ".git").write_text("garbage\n", "utf-8")


@pytest.mark.parametrize("kind", ["missing commondir", "empty commondir", "commondir names a folder that is not a git directory", "commondir names nothing",
                                  "empty gitdir pointer", "not a pointer"])
def test_r2_damaged_worktree_metadata_refuses_and_never_becomes_a_private_root(checkouts, monkeypatch, kind):
    main, (w1, w2) = checkouts
    _damage(kind, main, w2)
    _git_fails(monkeypatch)
    assert LEASE.canonical_root(w1) == main.resolve()                                                # the healthy sibling
    with pytest.raises(LEASE.CanonicalRootUnresolved):
        LEASE.canonical_root(w2)
    with pytest.raises(LEASE.CanonicalRootUnresolved):
        LEASE.WriterLease(w2, "blender").path
    assert str(w2.resolve()) not in LEASE._CANONICAL and set(LEASE._CANONICAL.values()) == {main.resolve()}     # nothing wrong was cached
    monkeypatch.setattr(LEASE.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, str(main / ".git") + "\n", ""))
    assert LEASE.canonical_root(w2) == main.resolve()                                                # git recovers: one namespace again


def test_r2_a_main_checkout_whose_git_folder_is_not_a_git_directory_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(LEASE, "_CANONICAL", {})
    odd = tmp_path / "odd"
    (odd / ".git").mkdir(parents=True)                                                               # an empty folder named .git proves nothing
    _git_fails(monkeypatch)
    with pytest.raises(LEASE.CanonicalRootUnresolved):
        LEASE.canonical_root(odd)


def test_r2_controls_legitimate_layouts_still_resolve_when_git_fails(checkouts, tmp_path, monkeypatch):
    main, (w1, w2) = checkouts
    _git_fails(monkeypatch)
    assert LEASE.canonical_root(main) == main.resolve() == LEASE.canonical_root(w1) == LEASE.canonical_root(w2)
    assert LEASE.canonical_root(main / ".git" / "worktrees") == main.resolve()                       # a folder inside the checkout
    absolute = main / ".git" / "worktrees" / "w1" / "commondir"
    absolute.write_text(str((main / ".git").resolve()) + "\n", "utf-8")                             # commondir may be an absolute path
    monkeypatch.setattr(LEASE, "_CANONICAL", {})
    assert LEASE.canonical_root(w1) == main.resolve()
    sep = tmp_path / "separate"                                                                      # git init --separate-git-dir, or a submodule: a pointer to a full git directory
    store = tmp_path / "stores" / "separate.git"
    (store / "objects").mkdir(parents=True)
    (store / "HEAD").write_text("ref: refs/heads/main\n", "utf-8")
    sep.mkdir()
    (sep / ".git").write_text("gitdir: %s\n" % store.as_posix(), "utf-8")
    assert LEASE.canonical_root(sep) == sep.resolve()
    plain = tmp_path / "plain"
    plain.mkdir()
    assert LEASE.canonical_root(plain) == plain.resolve()                                            # an ordinary non-git fixture
