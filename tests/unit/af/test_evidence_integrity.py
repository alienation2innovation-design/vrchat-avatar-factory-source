"""Finished evidence stays finished, and a producer's exit code survives.

Two defects are regression-tested here, and both were REAL, both were
silent, and both produced green runs over wrong facts.

ONE -- a unit suite that rewrote production evidence. Five modules wrote
into finished lane namespaces under `builds/_agents/` on every ordinary
`pytest` run:

    tests/unit/generation_meshy/test_artifacts.py   afgen-c1-transport
    tests/unit/generation_vault/test_evidence.py    afgen-c1-vault (rmtree!)
    tests/unit/generation/test_report.py            afgen-provider-core
    tests/unit/generation/test_neutrality.py        afgen-provider-core
    tests/unit/rc1g/test_orbitalsensitivity.py      rc1g-orbital-sensitivity

Each of those lanes was finished, accepted and integrated, and each
lane's `result.json` cites the overwritten files BY SHA256. `builds/` is
gitignored, so git could not notice and nothing else was looking. A Lead
who ran the suite between accepting a wave and reading its evidence was
reading files the run had just rewritten.

TWO -- a runner that reported the wrong exit code. AF-F1 Lane C recorded
against itself: "The background wrapper reported 'exited with code 0'
for that run while pytest had reported 2 failed. The command was piped
through tail, so the shell reported TAIL's exit status." `a | b` exits
with b's status in every POSIX shell, so `pytest | tail` is a command
that reports success whenever `tail` can write, which is always.

The tests below drive each mechanism to FIRE rather than merely not
complain, because a guard nobody has seen refuse is a guard nobody knows
is connected.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import evidencebarrier
import evidenceseal
import runner

REPO_ROOT = Path(__file__).resolve().parents[3]


# =====================================================================
# helpers
# =====================================================================

def make_evidence(root: Path, namespace: str = "builds/_agents/a-lane",
                  files: dict[str, str] | None = None) -> Path:
    """A miniature repo with one finished lane namespace in it."""
    files = files or {"result.json": '{"outcome": "DELIVERED"}\n',
                      "proof.json": '{"n": 1}\n'}
    target = root / namespace
    target.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (target / name).write_text(text, encoding="utf-8")
    return target


def seal_of(root: Path, namespace: str = "builds/_agents/a-lane") -> dict:
    return evidenceseal.seal(root, [namespace], seal_id="test",
                             why="a test", at_utc="1970-01-01T00:00:00Z")


# =====================================================================
# The seal: it must SEE each kind of change, separately
# =====================================================================

def test_a_sealed_namespace_verifies_intact_when_nothing_moved(tmp_path):
    make_evidence(tmp_path)
    document = seal_of(tmp_path)
    assert document["totals"]["files"] == 2
    assert evidenceseal.verify(tmp_path, document) == []


def test_one_rewritten_byte_is_reported_as_modified(tmp_path):
    """The defect itself: evidence overwritten in place."""
    target = make_evidence(tmp_path)
    document = seal_of(tmp_path)

    (target / "result.json").write_text('{"outcome": "PARTIAL"}\n',
                                        encoding="utf-8")

    problems = evidenceseal.verify(tmp_path, document)
    assert len(problems) == 1
    assert problems[0]["kind"] == evidenceseal.MODIFIED
    assert problems[0]["path"].endswith("result.json")
    assert problems[0]["sealed_sha256"] != problems[0]["actual_sha256"]


def test_a_deleted_artifact_is_reported_as_missing(tmp_path):
    target = make_evidence(tmp_path)
    document = seal_of(tmp_path)

    (target / "proof.json").unlink()

    problems = evidenceseal.verify(tmp_path, document)
    assert [p["kind"] for p in problems] == [evidenceseal.MISSING]
    assert problems[0]["path"].endswith("proof.json")


def test_an_added_file_is_reported_not_ignored(tmp_path):
    """A namespace that GREW is a namespace something wrote into.

    Reported deliberately: a check that only looked for changed bytes
    would call a run clean while a test dropped new artifacts beside
    the accepted ones.
    """
    target = make_evidence(tmp_path)
    document = seal_of(tmp_path)

    (target / "surprise.json").write_text("{}\n", encoding="utf-8")

    problems = evidenceseal.verify(tmp_path, document)
    assert [p["kind"] for p in problems] == [evidenceseal.ADDED]
    assert problems[0]["path"].endswith("surprise.json")


def test_a_seal_of_the_wrong_schema_version_is_refused(tmp_path):
    make_evidence(tmp_path)
    path = tmp_path / "seal.json"
    document = seal_of(tmp_path)
    document["schema_version"] = "af-evidence-seal/99"
    evidenceseal.write(document, path)
    with pytest.raises(evidenceseal.EvidenceSealError) as exc:
        evidenceseal.load(path)
    assert "schema_version" in str(exc.value)


def test_a_seal_is_written_with_lf_on_every_platform(tmp_path):
    """The seal is TRACKED, so CRLF here is a diff on every machine."""
    make_evidence(tmp_path)
    path = evidenceseal.write(seal_of(tmp_path), tmp_path / "seal.json")
    assert b"\r\n" not in path.read_bytes()


# =====================================================================
# The barrier: it must REFUSE, and it must not refuse everything
# =====================================================================

@pytest.fixture
def barrier(tmp_path):
    """A barrier over a fake repo, installed and guaranteed removed."""
    made = evidencebarrier.EvidenceBarrier(tmp_path)
    made.install()
    try:
        yield made
    finally:
        made.remove_barrier()


def test_writing_into_a_protected_root_is_blocked(tmp_path, barrier):
    target = tmp_path / "builds" / "_agents" / "a-lane"
    target.mkdir(parents=True)
    with pytest.raises(evidencebarrier.EvidenceWriteBlocked) as exc:
        (target / "result.json").write_text("clobbered", encoding="utf-8")
    assert "result.json" in str(exc.value)
    assert "finished evidence" in str(exc.value)


def test_the_ledger_is_protected_too(tmp_path, barrier):
    """A test that can rewrite a ledger row can hide a real payment."""
    target = tmp_path / "builds" / "_ledger" / "generation"
    target.mkdir(parents=True)
    with pytest.raises(evidencebarrier.EvidenceWriteBlocked):
        (target / "slot.json").write_text("{}", encoding="utf-8")


def test_deleting_and_renaming_protected_evidence_is_blocked(tmp_path,
                                                             barrier):
    """`rmtree` reaches evidence through `os.unlink`/`os.rmdir`, which is
    how one offender DELETED a finished vault before rebuilding it."""
    target = tmp_path / "builds" / "_agents" / "a-lane"
    target.mkdir(parents=True)
    victim = target / "result.json"
    barrier.remove_barrier()
    victim.write_text("{}", encoding="utf-8")
    barrier.install()

    with pytest.raises(evidencebarrier.EvidenceWriteBlocked):
        os.remove(victim)
    with pytest.raises(evidencebarrier.EvidenceWriteBlocked):
        os.rename(victim, target / "moved.json")
    assert victim.is_file(), "the file must still be there"


def test_reading_protected_evidence_is_never_blocked(tmp_path, barrier):
    """The barrier is about writes. A Lead must still be able to read."""
    target = tmp_path / "builds" / "_agents" / "a-lane"
    target.mkdir(parents=True)
    barrier.remove_barrier()
    (target / "result.json").write_text('{"ok": true}', encoding="utf-8")
    barrier.install()

    assert json.loads((target / "result.json").read_text(
        encoding="utf-8")) == {"ok": True}


def test_writing_outside_the_protected_roots_is_untouched(tmp_path, barrier):
    elsewhere = tmp_path / "builds" / "_work" / "something"
    elsewhere.mkdir(parents=True)
    (elsewhere / "fine.json").write_text("{}", encoding="utf-8")
    assert (elsewhere / "fine.json").is_file()

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "fine.txt").write_text("ok", encoding="utf-8")
    assert (scratch / "fine.txt").read_text(encoding="utf-8") == "ok"


def test_pathlib_does_not_walk_past_the_barrier(tmp_path, barrier):
    """`pathlib` calls `io.open`, not `builtins.open`.

    They are the same function object, but `Path.open` looks the name up
    in the `io` MODULE -- so patching only `builtins` would leave every
    `write_text` in the repository sailing straight through. This test
    is the reason both attributes are rebound.
    """
    target = tmp_path / "builds" / "_agents" / "a-lane"
    target.mkdir(parents=True)
    with pytest.raises(evidencebarrier.EvidenceWriteBlocked):
        with (target / "x.json").open("w", encoding="utf-8") as handle:
            handle.write("clobbered")


def test_the_override_is_the_only_way_through(tmp_path, monkeypatch):
    """Deliberate regeneration must remain possible, and must be named."""
    monkeypatch.setenv(evidencebarrier.OVERRIDE_ENV, "1")
    made = evidencebarrier.EvidenceBarrier(tmp_path)
    assert made.install() is False, "the override must refuse to install"
    target = tmp_path / "builds" / "_agents" / "a-lane"
    target.mkdir(parents=True)
    (target / "result.json").write_text("{}", encoding="utf-8")
    assert (target / "result.json").is_file()


def test_an_allowed_namespace_is_writable_inside_a_protected_root(tmp_path):
    """A lane must be able to write ITS OWN evidence while it runs."""
    made = evidencebarrier.EvidenceBarrier(
        tmp_path, allow=("builds/_agents/mine",))
    made.install()
    try:
        mine = tmp_path / "builds" / "_agents" / "mine"
        mine.mkdir(parents=True)
        (mine / "result.json").write_text("{}", encoding="utf-8")
        assert (mine / "result.json").is_file()

        theirs = tmp_path / "builds" / "_agents" / "theirs"
        theirs.mkdir(parents=True)
        with pytest.raises(evidencebarrier.EvidenceWriteBlocked):
            (theirs / "result.json").write_text("{}", encoding="utf-8")
    finally:
        made.remove_barrier()


def test_the_barrier_is_installed_for_this_very_session():
    """Not a property of the class -- a property of THIS run.

    The class working proves nothing if `tests/conftest.py` forgot to
    install it. This asserts against the real repository root, which is
    the configuration that actually protects the evidence.
    """
    live = REPO_ROOT / "builds" / "_agents" / "af-f1-instruments" / "result.json"
    if not live.is_file():
        pytest.skip("F1 lane evidence is absent from this checkout")
    with pytest.raises(evidencebarrier.EvidenceWriteBlocked):
        live.write_text("clobbered", encoding="utf-8")


# =====================================================================
# THE REGRESSION THAT MATTERS: real accepted evidence, byte for byte
# =====================================================================

F1_SEAL = REPO_ROOT / "docs" / "f1" / "af-f1-evidence-seal.json"


@pytest.mark.live_evidence
@pytest.mark.skipif(not F1_SEAL.is_file(),
                    reason="the F1 evidence seal is not in this checkout")
def test_the_accepted_f1_lane_evidence_is_byte_identical_to_its_seal():
    """The four accepted F1 lanes' artifacts, against a TRACKED seal.

    This is the regression test for defect ONE, stated in the terms
    that matter: not "the barrier class refuses a write" but "the real
    bytes the Lead accepted are still the bytes on disk".

    `tests/conftest.py` also runs this comparison at session end, which
    is where it has real force -- pytest orders by path, so a check
    living here in `tests/unit/af/` runs long before the offenders in
    `tests/unit/generation_*/` and `tests/unit/rc1g/` would have had
    their chance. Both exist on purpose: this one names the failure
    against a specific lane, the session hook catches it wherever in the
    run it happened.
    """
    document = evidenceseal.load(F1_SEAL)
    present = [ns for ns in document["namespaces"]
               if (REPO_ROOT / ns["namespace"]).is_dir()]
    if not present:
        pytest.skip("builds/_agents is absent from this checkout")

    problems = evidenceseal.verify(REPO_ROOT, document)
    assert problems == [], (
        "ACCEPTED F1 LANE EVIDENCE HAS CHANGED since the Lead sealed it:\n"
        + json.dumps(problems, indent=2))


@pytest.mark.live_evidence
@pytest.mark.skipif(not F1_SEAL.is_file(),
                    reason="the F1 evidence seal is not in this checkout")
def test_the_seal_records_the_four_lanes_and_their_two_shas_each():
    """Provenance, not just hashes.

    A seal that recorded bytes but not WHICH worker commit and WHICH
    merge commit produced them could not answer the only question that
    matters later: the evidence for what, accepted at what point.
    """
    document = evidenceseal.load(F1_SEAL)
    lanes = {lane["task_id"]: lane for lane in document["lanes"]}
    assert set(lanes) == {"af-f1-instruments", "af-f1-rules",
                          "af-f1-techreg", "af-f1-depgraph"}
    for task_id, lane in lanes.items():
        assert len(lane["worker_result_sha"]) == 40, task_id
        assert len(lane["merge_sha"]) == 40, task_id
        assert lane["base_sha"] == \
            "ae5665f823d41c0a33ebde968cd60edf4bf08deb", task_id
        assert lane["lane_outcome"] in ("DELIVERED", "PARTIAL"), task_id


# =====================================================================
# The runner: the producer's exit code, and nobody else's
# =====================================================================

def test_a_failing_producer_reports_its_own_exit_code(tmp_path):
    """THE NEGATIVE CONTROL.

    The producer exits 3. The consumer -- reading the log and printing
    its tail -- succeeds completely. The recorded status must be the
    PRODUCER's 3, because this is the exact shape of `pytest | tail`,
    where the reader's success became the whole command's answer.
    """
    log = tmp_path / "run.log"
    record = runner.run(
        [sys.executable, "-c",
         "import sys; print('produced output'); sys.exit(3)"],
        repo_root=REPO_ROOT, log_path=log)

    assert record["exit_code"] == 3
    assert record["outcome"] == runner.FAILED
    assert runner.exit_code_for(record) == 3

    # The consumer succeeds -- and changes nothing about the verdict.
    assert "produced output" in runner.tail(log)
    assert runner.exit_code_for(record) == 3


def test_a_passing_producer_reports_zero(tmp_path):
    log = tmp_path / "run.log"
    record = runner.run([sys.executable, "-c", "print('fine')"],
                        repo_root=REPO_ROOT, log_path=log)
    assert record["exit_code"] == 0
    assert record["outcome"] == runner.PASSED
    assert runner.exit_code_for(record) == 0


def test_output_goes_to_a_file_so_nothing_is_ever_piped(tmp_path):
    """The structural fix, not a convention.

    There is no pipe anywhere in `runner.run`: the OS writes the
    producer's stdout and stderr straight into a file, and reading it is
    a separate act afterwards. A downstream command cannot supply a
    status it was never asked for.
    """
    log = tmp_path / "run.log"
    record = runner.run(
        [sys.executable, "-c",
         "import sys; print('out'); print('err', file=sys.stderr); "
         "sys.exit(7)"],
        repo_root=REPO_ROOT, log_path=log)
    text = log.read_text(encoding="utf-8")
    assert "out" in text and "err" in text, "stderr must be captured too"
    assert record["exit_code"] == 7
    assert record["log_sha256"] and len(record["log_sha256"]) == 64
    assert record["log_bytes"] == log.stat().st_size


def test_a_producer_that_never_launched_has_no_exit_code(tmp_path):
    """An unmeasured exit is not a zero.

    A launch failure records `exit_code: null` and still returns a
    non-zero status. The alternative -- defaulting to 0 because no
    number arrived -- is how "we did not find out" becomes "it passed".
    """
    record = runner.run(["a-command-that-does-not-exist-af-f1"],
                        repo_root=REPO_ROOT, log_path=tmp_path / "run.log")
    assert record["exit_code"] is None
    assert record["outcome"] == runner.LAUNCH_FAILED
    assert runner.exit_code_for(record) != 0


def test_a_timeout_is_not_a_pass(tmp_path):
    record = runner.run(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        repo_root=REPO_ROOT, log_path=tmp_path / "run.log", timeout=1.0)
    assert record["outcome"] == runner.TIMED_OUT
    assert record["exit_code"] is None
    assert runner.exit_code_for(record) != 0


def test_the_record_names_which_tree_was_tested(tmp_path):
    """A green run against a dirty tree is not a green run against a
    commit, and a certificate that cannot name what it certified is the
    defect this repository has already paid for once."""
    record = runner.run([sys.executable, "-c", "pass"],
                        repo_root=REPO_ROOT, log_path=tmp_path / "run.log",
                        candidate="lord-zyvrax", generation="w1")
    assert len(record["git_sha"]) == 40
    assert record["candidate"] == "lord-zyvrax"
    assert record["generation"] == "w1"
    assert "git_status_porcelain" in record
    assert record["started_at"].endswith("Z")
    assert record["finished_at"].endswith("Z")


def test_the_cli_exits_with_the_producer_status(tmp_path):
    """End to end, through `main`, because that is what a script calls."""
    code = runner.main([
        "--log", str(tmp_path / "cli.log"),
        "--record", str(tmp_path / "cli.json"),
        "--tail", "5",
        "--", sys.executable, "-c", "import sys; sys.exit(5)"])
    assert code == 5
    record = json.loads((tmp_path / "cli.json").read_text(encoding="utf-8"))
    assert record["exit_code"] == 5
    assert record["schema_version"] == runner.SCHEMA_VERSION


# --- SR-13 / F1.2 (2026-10-23): TRACKED evidence is read-only to the harness ------------------------------------
# The aborted full-suite run rewrote docs/r14/evidence/s6/requests.json (two already_in_ledger flags, credits
# 240 -> 180) because test_s6_requests_validate... called `S6.main(["plan"])` against the real tracked path.
# git showed it only because the file is tracked; the barrier covered builds/ alone.

def test_tracked_evidence_paths_are_protected_by_the_barrier():
    import evidencebarrier
    repo = Path(__file__).resolve().parents[3]
    barrier = evidencebarrier.EvidenceBarrier(repo)
    for rel in ("docs/r14/evidence/s6/requests.json", "docs/r14/evidence/s6/ledger.json",
                "docs/r14/evidence/ac5/sr13-status.json"):
        assert barrier.is_protected(repo / rel), rel
    assert not barrier.is_protected(repo / "docs/handoffs/2026-10-23-sr13-park.md")


def test_the_aborted_run_mutation_is_refused_when_it_is_attempted():
    """The failing case: the exact write that rewrote requests.json, at its default (tracked) path, under the
    session-wide barrier tests/conftest.py installs for every run."""
    from tools import s6_meshy_garments as S6
    before = S6.REQUESTS.read_bytes()
    with pytest.raises(evidencebarrier.EvidenceWriteBlocked):
        S6.REQUESTS.write_text("{}", encoding="utf-8")
    assert S6.REQUESTS.read_bytes() == before
