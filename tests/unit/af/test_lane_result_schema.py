"""`af-lane-result/1` is declared and was never enforced.

WHAT WAS FOUND, 2026-09-04. `schema/af-lane-result-1.schema.json` lists
twelve required fields. Validating every `builds/_agents/*/result.json`
against that list: **55 of 158 are invalid**, across many campaigns.
Both `af-wave collect` and `broker finish` accepted every one of them.

THE CONSEQUENCE IS NOT COSMETIC. `tools/af/frontier.py::_lane_outcome`
reads `result.json["outcome"]`. A lane that omits it — `z15-unity-gaps`
wrote `status: "DELIVERED"` instead — returns `None`, which the frontier
cannot tell from *not finished*. So a **completed, integrated lane reads
as unfinished forever**, the frontier reports `ORCHESTRATOR_DEFECT` and
recommends launching it again. That is how finished work gets run twice.

WHY A QUARANTINE AND NOT A FIX. Rewriting 55 historical result files
would mean the Lead inventing `approves` and `rights` — the two
authority-bearing fields — on behalf of lanes that have long since
finished. Those are exactly the fields nobody downstream may supply. So
the existing 55 are pinned as legacy and the guard's job is that there is
never a 56th.

--------------------------------------------------------------------------
AND THEN THE GUARD ITSELF BROKE, 2026-09-05.

Both census assertions used to carry `skipif(not AGENTS.is_dir())` and to
compute their population from `AGENTS.glob("*/result.json")` — whatever
happened to be on disk. `builds/` is gitignored, so a fresh worktree has
no `builds/_agents/` at all and both tests SKIPPED. They then UN-SKIPPED
the moment a lane wrote the `result.json` its own manifest requires, at
which point the census — a measurement of 158 files in the main repo —
was compared against a directory holding exactly ONE lane, and
`quarantined - now` reported all 56 quarantined lanes as REPAIRED.

So obeying the manifest turned a required test red, and it did so **in
the direction of a false all-clear**: the failure message asked for 56
lanes to be dropped from the quarantine that nobody had repaired. Every
lane in the Z31 wave hit it.

THE RULE THAT SETTLES IT: **an absence is never evidence.** A quarantined
lane counts as repaired only when its `result.json` is PRESENT and now
valid. A lane that is simply not in this checkout is UNMEASURED, and
unmeasured is not repaired. With that, the answer no longer depends on
how many lanes happen to be on disk — zero, one, or all 158 — so the
`skipif` guards are gone and the assertions always run.
`test_the_census_answer_does_not_depend_on_who_is_on_disk` drives it to
failure on a synthetic tree, which is the test that would have caught it.
"""
from __future__ import annotations

import json
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SCHEMA = REPO_ROOT / "schema" / "af-lane-result-1.schema.json"
AGENTS = REPO_ROOT / "builds" / "_agents"
CENSUS = (REPO_ROOT / "docs" / "r14" / "evidence" / "z15-integrity"
          / "lane-result-schema-census.json")


def _required():
    return json.loads(SCHEMA.read_text(encoding="utf-8"))["required"]


def _invalid_now(agents_root: pathlib.Path = AGENTS):
    """task_id -> sorted missing required fields, for what is on disk.

    The root is a parameter so the census logic can be driven against a
    synthetic population; production callers pass nothing.
    """
    req = _required()
    out = {}
    if not agents_root.is_dir():
        return out
    for path in sorted(agents_root.glob("*/result.json")):
        tid = path.parent.name
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            out[tid] = ["UNREADABLE"]
            continue
        missing = [k for k in req if k not in doc]
        if missing:
            out[tid] = missing
    return out


def _present(agents_root: pathlib.Path = AGENTS):
    """The task ids this checkout can actually speak about."""
    if not agents_root.is_dir():
        return set()
    return {p.parent.name for p in agents_root.glob("*/result.json")}


def _new_offenders(quarantined, agents_root: pathlib.Path = AGENTS):
    """Lanes that are invalid and were never quarantined. Population-
    independent already: a lane absent from disk cannot offend."""
    return sorted(set(_invalid_now(agents_root)) - set(quarantined))


def _repaired(quarantined, agents_root: pathlib.Path = AGENTS):
    """Quarantined lanes whose result.json is PRESENT and now valid.

    The `& _present(...)` is the whole fix. Without it a lane that is
    merely not in this checkout reads as repaired, and a worktree holding
    one lane declared all 56 of them fixed.
    """
    measurable = set(quarantined) & _present(agents_root)
    return sorted(measurable - set(_invalid_now(agents_root)))


def _census():
    return json.loads(CENSUS.read_text(encoding="utf-8"))


def test_no_new_lane_writes_an_invalid_result():
    """The quarantine. 55 legacy files are pinned; a 56th is a failure."""
    new = _new_offenders(_census()["missing_by_task"])
    assert new == [], (
        f"{len(new)} lane(s) wrote a result.json that "
        f"af-lane-result/1 rejects: {new}. Every required field exists "
        "because something downstream reads it -- `outcome` is what the "
        "frontier uses to tell a finished lane from an unfinished one.")


def test_the_census_does_not_quietly_grow_stale():
    """A lane that gets REPAIRED must leave the quarantine.

    Otherwise the list only ever grows and stops meaning anything. Only a
    lane whose result.json is actually here counts: an absent lane is
    UNMEASURED, and unmeasured is not repaired.
    """
    repaired = _repaired(_census()["missing_by_task"])
    assert repaired == [], (
        f"these lanes now satisfy the schema and should be dropped from "
        f"the census: {repaired}")


def _write_result(root: pathlib.Path, task_id: str, doc):
    path = root / task_id / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _valid_doc(task_id: str):
    return {k: (task_id if k == "task_id" else "x") for k in _required()}


def test_the_census_answer_does_not_depend_on_who_is_on_disk(tmp_path):
    """THE REGRESSION. Same quarantine, four populations, one answer.

    Under the old `quarantined - now` this failed on the first three: an
    empty tree and a one-lane tree each reported every quarantined lane
    repaired, which is a false all-clear, and it fired precisely when a
    lane obeyed its manifest and wrote the result.json it was required to
    write.
    """
    quarantined = {"lane-a": ["outcome"], "lane-b": ["approves"],
                   "lane-c": ["rights"]}

    empty = tmp_path / "none"
    empty.mkdir()

    absent = tmp_path / "absent-dir"          # not created at all

    # One lane, obeying its manifest, writing a VALID result.
    one = tmp_path / "one"
    _write_result(one, "z32-lane-contract", _valid_doc("z32-lane-contract"))

    # The whole quarantined population, still broken, plus that lane.
    everyone = tmp_path / "all"
    _write_result(everyone, "z32-lane-contract",
                  _valid_doc("z32-lane-contract"))
    for tid in quarantined:
        _write_result(everyone, tid, {"task_id": tid})

    for root in (absent, empty, one, everyone):
        assert _repaired(quarantined, root) == [], (
            f"{root.name}: a lane was called REPAIRED without its "
            f"result.json being read")
        assert _new_offenders(quarantined, root) == [], (
            f"{root.name}: a valid or quarantined lane was reported as a "
            f"new offender")


def test_a_quarantined_lane_that_is_genuinely_fixed_still_leaves():
    """The negative control for the fix above.

    Presence-gating must not make the staleness check unfailable — if it
    did, the quarantine could never shrink and the test would be
    decoration. A quarantined lane whose file IS here and IS valid must
    still be reported.
    """
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _write_result(root, "lane-a", _valid_doc("lane-a"))
        _write_result(root, "lane-b", {"task_id": "lane-b"})
        assert _repaired({"lane-a": ["outcome"], "lane-b": ["outcome"]},
                         root) == ["lane-a"]


def test_a_new_invalid_lane_is_still_caught():
    """The negative control for the quarantine itself."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _write_result(root, "brand-new-lane", {"task_id": "brand-new-lane"})
        assert _new_offenders({"lane-a": ["outcome"]}, root) == \
            ["brand-new-lane"]


def test_outcome_is_required_and_is_what_the_frontier_reads():
    """Pin the coupling, so neither side can drift alone."""
    assert "outcome" in _required()
    frontier = (REPO_ROOT / "tools" / "af" / "frontier.py").read_text(
        encoding="utf-8")
    assert 'get("outcome")' in frontier, (
        "the frontier no longer reads `outcome`; if the field it reads "
        "changed, the schema's required list must change with it")


def test_the_census_records_the_scale_rather_than_one_example():
    """55 of 158 is the finding. One example would read as a quirk."""
    census = _census()
    assert census["invalid"] == len(census["missing_by_task"])
    assert census["invalid"] >= 50, census["invalid"]
    assert census["checked"] > census["invalid"]
    # The specific case that exposed it.
    assert "outcome" in census["missing_by_task"]["z15-unity-gaps"]


# --------------------------------------------------------------------------
# `measurements[]` — expressive room for a run that is EVIDENCE.
#
# `tests[]` means runs asserted GREEN, and `laneresult` refuses DELIVERED
# beside a non-zero exit there. That guard is correct and is NOT touched
# below. What it had no room for is the run whose non-zero exit IS the
# measurement: `z31-visual-gates` was refused on a BASELINE (exit 1), a
# NEGATIVE CONTROL with the module deliberately removed (exit 2) and an
# AFTER run carrying the same pre-existing reds — and its only other
# option was to omit them, which is the outcome the guard is least able to
# detect.
# --------------------------------------------------------------------------

import sys                                                     # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "tools" / "af"))
import laneresult as LR                                        # noqa: E402


def _manifest(**over):
    m = {"task_id": "af-wave-one", "role": "candidate-worker",
         "required_outputs": ["builds/_agents/af-wave-one/result.json"],
         "required_tests": ["tests/unit/af/test_lane_result_schema.py"],
         "output_namespace": "builds/_agents/af-wave-one/"}
    m.update(over)
    return m


def _result(**over):
    doc = {
        "schema_version": "af-lane-result/1",
        "task_id": "af-wave-one",
        "role": "candidate-worker",
        "outcome": "DELIVERED",
        "headline": "The measurement ran and its non-zero exit is the point.",
        "produced": [{"path": "builds/_agents/af-wave-one/result.json",
                      "what": "this report"}],
        "tests": [{"command": "python -m pytest tests/unit/af -q",
                   "exit_code": 0, "passed": 510, "failed": 0}],
        "assumptions": ["the pinned Blender was not needed"],
        "deliberately_not_done": ["did not touch the schema"],
        "open_for_the_lead": [],
        "blockers": [],
        "approves": "NOTHING. Gary is the visual gate.",
        "rights": "produced no third-party derived content",
    }
    doc.update(over)
    return doc


def _measurement(**over):
    row = {"command": "python -m pytest tests/unit/motion -q  [BASELINE]",
           "exit_code": 1,
           "expected_nonzero": True,
           "why": "baseline taken before any code; 21 pre-existing reds "
                  "named in the worker protocol, none of them this lane's"}
    row.update(over)
    return row


def test_a_document_without_measurements_behaves_exactly_as_before():
    """The compatibility floor. Every historical document lacks the key,
    and none of them may change class because it now exists."""
    doc = _result()
    assert "measurements" not in doc
    assert LR.validate_result(doc, _manifest()) == []
    assert LR.check_measurements(doc, _manifest()) == []


def test_a_declared_measurement_lets_a_measuring_lane_report_delivered():
    """The z31-visual-gates case, end to end."""
    doc = _result(measurements=[
        _measurement(),
        _measurement(command="pytest tests/unit/motion/test_visual_gates.py "
                             " [NEGATIVE CONTROL, module removed]",
                     exit_code=2,
                     why="the negative control: with visualgates.py removed "
                         "collection must fail, and exit 2 is the proof "
                         "the gate was really doing the work"),
    ])
    assert LR.validate_result(doc, _manifest()) == []


def test_the_tests_guard_is_untouched_by_any_of_this():
    """DO NOT SIMPLY RELAX THE GUARD. A non-zero exit in tests[] is still
    incompatible with DELIVERED, measurements or no measurements."""
    doc = _result(measurements=[_measurement()])
    doc["tests"].append({"command": "python -m pytest tests/unit/af -q",
                         "exit_code": 1})
    problems = LR.validate_result(doc, _manifest())
    assert any(p["path"] == "$.tests[1]" and "not a pass" in p["message"]
               for p in problems), problems


def test_an_undeclared_non_zero_measurement_is_still_a_failure():
    """The hole this must not open: a red run cannot simply be moved."""
    doc = _result(measurements=[_measurement(expected_nonzero=False)])
    problems = LR.validate_result(doc, _manifest())
    assert any("expected_nonzero" in p["message"] for p in problems), problems


def test_a_measurement_must_say_why_in_a_field_somebody_reads():
    doc = _result(measurements=[_measurement(why="baseline")])
    problems = LR.validate_result(doc, _manifest())
    assert any(p["path"].endswith(".why") for p in problems), problems

    missing = _measurement()
    missing.pop("why")
    problems = LR.validate_result(_result(measurements=[missing]),
                                  _manifest())
    assert any(p["path"].endswith(".why") for p in problems), problems


def test_a_required_test_can_never_be_filed_as_a_measurement():
    """THE HOLE THAT WOULD OTHERWISE OPEN. A lane could take the test its
    manifest requires, let it fail, and re-file it as evidence with a
    plausible sentence. A required test is an assertion by definition."""
    doc = _result(measurements=[_measurement(
        command="python -m pytest tests/unit/af/test_lane_result_schema.py",
        why="the required test is red for reasons that are not mine and I "
            "would like this to read as evidence")])
    problems = LR.validate_result(doc, _manifest())
    assert any("required_test" in p["message"] for p in problems), problems

    # Same command, backslashes, because a Windows worker writes it that
    # way and a token match that missed it would be the whole hole.
    doc = _result(measurements=[_measurement(
        command=r"python -m pytest tests\unit\af\test_lane_result_schema.py",
        why="the required test is red for reasons that are not mine and I "
            "would like this to read as evidence")])
    assert any("required_test" in p["message"]
               for p in LR.validate_result(doc, _manifest()))


def test_a_measurement_that_passed_belongs_in_tests():
    doc = _result(measurements=[_measurement(exit_code=0)])
    problems = LR.validate_result(doc, _manifest())
    assert any("belongs in tests[]" in p["message"]
               for p in problems), problems


def test_a_measurement_may_not_claim_an_authority():
    doc = _result(measurements=[_measurement(
        why="Gary approved this run so its exit code does not matter")])
    problems = LR.validate_result(doc, _manifest())
    assert any("approval" in p["message"] for p in problems), problems


def test_an_unknown_measurement_field_is_refused():
    doc = _result(measurements=[_measurement(verdict="PASS")])
    problems = LR.validate_result(doc, _manifest())
    assert any("unknown measurement field" in p["message"]
               for p in problems), problems


# ---- the schema half is a PROPOSAL, and applying it must change nothing --

def test_the_proposal_is_bound_to_the_schema_it_was_written_against():
    """Either the schema is still the bytes the patch was derived from,
    or the patch is already applied. Anything else means the schema moved
    under the proposal and it must be re-derived, not applied."""
    import hashlib
    live = hashlib.sha256(SCHEMA.read_bytes()).hexdigest()
    assert (live == LR.PROPOSED_AGAINST_SCHEMA_SHA256
            or LR.schema_carries_measurements()), (
        f"schema/af-lane-result-1.schema.json now hashes to {live} but the "
        f"proposal in laneresult.py was written against "
        f"{LR.PROPOSED_AGAINST_SCHEMA_SHA256} and has not been applied; "
        "re-derive the proposal rather than applying a stale one")


def test_applying_the_proposal_is_a_schema_edit_and_nothing_else():
    """It adds ONE property and touches no other byte of the schema."""
    live = LR.load_schema()
    patched = LR.proposed_schema(live)
    assert set(patched) == set(live)
    for key in live:
        if key != "properties":
            assert patched[key] == live[key], key
    added = set(patched["properties"]) - set(live["properties"])
    assert added == {"measurements"} or added == set()
    for key in live["properties"]:
        assert patched["properties"][key] == live["properties"][key], key
    # It is NOT added to `required`: every document written before it
    # exists must stay valid.
    assert "measurements" not in patched.get("required", [])


def test_the_reader_gives_the_same_verdict_before_and_after_the_patch(
        monkeypatch):
    """`laneresult` enforces the shape itself, so the day `schema/` gains
    the property nothing about what is ACCEPTED may move. Only where the
    message comes from."""
    live = LR.load_schema()
    patched = LR.proposed_schema(live)
    manifest = _manifest()

    corpus = [
        ("no measurements key", _result()),
        ("a valid measurement", _result(measurements=[_measurement()])),
        ("undeclared non-zero",
         _result(measurements=[_measurement(expected_nonzero=False)])),
        ("thin why", _result(measurements=[_measurement(why="x")])),
        ("unknown field", _result(measurements=[_measurement(v="PASS")])),
        ("not an object", _result(measurements=["python -m pytest"])),
        ("empty list", _result(measurements=[])),
    ]

    for label, doc in corpus:
        monkeypatch.setattr(LR, "load_schema", lambda: live)
        before = LR.validate_result(doc, manifest)
        monkeypatch.setattr(LR, "load_schema", lambda: patched)
        after = LR.validate_result(doc, manifest)
        assert bool(before) == bool(after), (
            f"{label}: the patch changed whether this document is "
            f"accepted (before={before}, after={after})")
        if not before:
            assert before == after == [], label


def test_the_patch_alone_would_also_have_refused_the_bad_documents():
    """The negative control on the proposal: the schema fragment is not
    decoration that only laneresult enforces."""
    from jsonschema import Draft202012Validator
    patched = LR.proposed_schema()
    validator = Draft202012Validator(patched)
    good = _result(measurements=[_measurement()])
    assert list(validator.iter_errors(good)) == []
    for bad in (_measurement(why="x"), _measurement(v="PASS")):
        doc = _result(measurements=[bad])
        assert list(validator.iter_errors(doc)), bad
    dropped = _measurement()
    dropped.pop("expected_nonzero")
    assert list(validator.iter_errors(_result(measurements=[dropped])))


# --------------------------------------------------------------------------
# `broker finish` — validate, THEN write; and a way back that is not
# "edit the state file".
#
# These live here, in the lane-result test file, because they are the
# completion-path half of the same defect and `tests/unit/af/
# test_af_broker.py` is outside this lane's owned_paths. Nothing below
# touches the real repo: every test builds a throwaway git repo.
#
# WHAT HAPPENED, measured on the real `builds/_agents/z31-visual-gates/
# task.state.json`. The lane delivered, passed its required tests and
# produced its outputs. Its first `finish` refused because required
# outputs were looked for in the MAIN repo while the lane had written
# them in its worktree. Its second refused on three `tests[]` rows — a
# baseline, a negative control and an after-run — and THAT refusal wrote
# `status: "failed"` before it raised. `finish` then accepted only
# prepared/running, so every later call answered "not in a finishable
# state (state: failed)", and `rebase` addresses a stale base_sha rather
# than a failed status. The lane could have edited its own state file and
# deliberately did not.
# --------------------------------------------------------------------------

import hashlib                                                 # noqa: E402
import subprocess                                              # noqa: E402

import pytest                                                  # noqa: E402

import broker                                                  # noqa: E402
import manifest as af                                          # noqa: E402
from factory.gitenv import git_env                             # noqa: E402


def _git(repo: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=af-test",
         "-c", "user.email=af@test", *args],
        capture_output=True, text=True, timeout=60, env=git_env())
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


TASK = "af-contract-test"


@pytest.fixture()
def repo(tmp_path):
    """A throwaway repo that gitignores builds/, exactly as the real one
    does — which is why a lane's outputs live in its worktree and not in
    the main checkout."""
    repo = tmp_path / "repo"
    (repo / "specs").mkdir(parents=True)
    (repo / "specs" / "input.json").write_text('{"seed": 1}\n',
                                               encoding="utf-8")
    (repo / "tracked.txt").write_text("hello\n", encoding="utf-8")
    (repo / ".gitignore").write_text("builds/\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def _task(repo: pathlib.Path, task_id: str = TASK) -> dict:
    m = {
        "schema_version": "af-task-0.1.0",
        "task_id": task_id,
        "milestone": "AF-R14-TEST",
        "role": "candidate-worker",
        "status": "assigned",
        "base_sha": _git(repo, "rev-parse", "HEAD"),
        "branch": f"agents/{task_id}",
        "worktree_path": f"worktrees/{task_id}",
        "owned_paths": [f"builds/_agents/{task_id}/",
                        f"worker-report/{task_id}/"],
        "forbidden_paths": [],
        "input_artifact_hashes": {
            "specs/input.json": hashlib.sha256(
                (repo / "specs" / "input.json").read_bytes()).hexdigest()},
        "output_namespace": f"builds/_agents/{task_id}/",
        "required_outputs": [f"builds/_agents/{task_id}/result.json"],
        "required_tests": ["tests/unit/af/test_lane_result_schema.py"],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [],
        "qa_status": "pending",
        "integration_status": "pending",
    }
    tasks = broker.tasks_dir(repo)
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / f"{task_id}.json").write_text(json.dumps(m, indent=2) + "\n",
                                           encoding="utf-8")
    return m


def _worker_commit(repo: pathlib.Path, rel: str, content: str) -> str:
    wt = repo / "worktrees" / TASK
    target = wt / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-q", "-m", f"work: {rel}")
    return _git(wt, "rev-parse", "HEAD")


def _write_lane_result(root: pathlib.Path, doc) -> pathlib.Path:
    path = root / f"builds/_agents/{TASK}/result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def _lane_doc(**over):
    doc = _result(task_id=TASK)
    doc.update(over)
    return doc


def test_finish_finds_a_required_output_written_in_the_worktree(repo):
    """THE FIRST REFUSAL. builds/ is gitignored, so the lane's real
    artifact is in its worktree and the main checkout has nothing —
    which is exactly what `finish` used to hash."""
    _task(repo)
    broker.prepare(TASK, repo)
    _worker_commit(repo, f"worker-report/{TASK}/r.txt", "in scope\n")
    written = _write_lane_result(repo / "worktrees" / TASK, _lane_doc())
    assert not (repo / f"builds/_agents/{TASK}/result.json").is_file()

    completion = broker.finish(TASK, repo)
    rel = f"builds/_agents/{TASK}/result.json"
    assert completion["output_hashes"][rel] == hashlib.sha256(
        written.read_bytes()).hexdigest()
    assert completion["output_sources"][rel] == "worktree"


def test_finish_refuses_when_the_two_copies_of_an_output_disagree(repo):
    """Accepting either location must not mean silently picking one. If
    the worktree and the main checkout hold different bytes there is no
    single artifact to certify."""
    _task(repo)
    broker.prepare(TASK, repo)
    _worker_commit(repo, f"worker-report/{TASK}/r.txt", "in scope\n")
    _write_lane_result(repo / "worktrees" / TASK, _lane_doc())
    _write_lane_result(repo, _lane_doc(headline="A different report "
                                                "entirely, same filename."))
    with pytest.raises(broker.BrokerError, match="differs between the "
                                                 "worktree and the repo"):
        broker.finish(TASK, repo)


def test_a_finish_refusal_reports_every_reason_in_one_write(repo):
    """VALIDATE, THEN WRITE. The old code checked in sequence and wrote
    in the middle of it, so the first refusal hid the rest."""
    m = _task(repo)
    broker.prepare(TASK, repo)
    _worker_commit(repo, "tracked.txt", "out of scope\n")
    _write_lane_result(repo / "worktrees" / TASK,
                       _lane_doc(approves="Gary approved this"))

    with pytest.raises(broker.BrokerError) as exc:
        broker.finish(TASK, repo)
    assert "outside owned_paths" in str(exc.value)
    assert "af-lane-result/1" in str(exc.value)

    state = broker.read_state(m, repo)
    refusals = [e for e in state["lifecycle"] if e["event"] == "finish-refused"]
    assert len(refusals) == 1, "a refusal must be exactly one write"
    kinds = {r["kind"] for r in refusals[0]["reasons"]}
    assert kinds == {"diff-scope-violation", "lane-result-invalid"}


def test_a_refused_lane_is_not_a_dead_end(repo):
    """THE z31-visual-gates CASE. Refuse, fix the report, finish."""
    m = _task(repo)
    broker.prepare(TASK, repo)
    _worker_commit(repo, f"worker-report/{TASK}/r.txt", "in scope\n")
    bad = _lane_doc()
    bad["tests"] = [{"command": "pytest tests/unit/motion -q [BASELINE]",
                     "exit_code": 1}]
    _write_lane_result(repo / "worktrees" / TASK, bad)

    with pytest.raises(broker.BrokerError, match="af-lane-result/1"):
        broker.finish(TASK, repo)
    assert broker.read_state(m, repo)["status"] == "failed"

    # The lane files the same run where it belongs and finishes. Under
    # the old code every call from here answered "not in a finishable
    # state (state: failed)" forever.
    fixed = _lane_doc(measurements=[_measurement(
        command="pytest tests/unit/motion -q [BASELINE]")])
    _write_lane_result(repo / "worktrees" / TASK, fixed)
    completion = broker.finish(TASK, repo)
    assert completion["commit"]
    assert broker.read_state(m, repo)["status"] == "finished"


def test_reopen_clears_the_flag_and_says_what_it_cleared(repo):
    m = _task(repo)
    broker.prepare(TASK, repo)
    _worker_commit(repo, "tracked.txt", "out of scope\n")
    _write_lane_result(repo / "worktrees" / TASK, _lane_doc())
    with pytest.raises(broker.BrokerError):
        broker.finish(TASK, repo)
    assert broker.read_state(m, repo)["status"] == "failed"

    info = broker.reopen(TASK, repo, why="Lead adjudicated the scope breach")
    assert info["cleared_after"] == ["finish-refused"]
    state = broker.read_state(m, repo)
    # `prepared`, not `running`: a reopened lane has no live worker, and
    # plan.py reads `running` as in flight.
    assert state["status"] == "prepared"
    entry = state["lifecycle"][-1]
    assert entry["event"] == "reopened"
    assert entry["why"] == "Lead adjudicated the scope breach"
    # The refusal record is KEPT. Reopening is not erasing.
    assert any(e["event"] == "finish-refused" for e in state["lifecycle"])


def test_reopen_refuses_a_lane_that_genuinely_finished(repo):
    """Its own refusal, and the one that matters: a completion record is
    the single durable statement that a lane finished."""
    _task(repo)
    broker.prepare(TASK, repo)
    _worker_commit(repo, f"worker-report/{TASK}/r.txt", "in scope\n")
    _write_lane_result(repo / "worktrees" / TASK, _lane_doc())
    broker.finish(TASK, repo)
    with pytest.raises(broker.BrokerError, match="completion record"):
        broker.reopen(TASK, repo)


def test_reopen_refuses_a_lane_that_is_already_finishable(repo):
    _task(repo)
    broker.prepare(TASK, repo)
    with pytest.raises(broker.BrokerError, match="no flag to clear"):
        broker.reopen(TASK, repo)


def test_reopen_refuses_a_task_with_no_broker_state(repo):
    _task(repo)
    with pytest.raises(broker.BrokerError, match="nothing to reopen"):
        broker.reopen(TASK, repo)


def test_reopen_is_bound_to_the_manifest_it_was_prepared_under(repo):
    """A state transition may not run under a contract that changed."""
    _task(repo)
    broker.prepare(TASK, repo)
    _worker_commit(repo, "tracked.txt", "out of scope\n")
    _write_lane_result(repo / "worktrees" / TASK, _lane_doc())
    with pytest.raises(broker.BrokerError):
        broker.finish(TASK, repo)
    path = broker.tasks_dir(repo) / f"{TASK}.json"
    drifted = json.loads(path.read_text(encoding="utf-8"))
    drifted["owned_paths"].append("tracked.txt")
    path.write_text(json.dumps(drifted, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(broker.BrokerError, match="manifest drift"):
        broker.reopen(TASK, repo)


def test_a_measuring_lane_can_finish_end_to_end(repo):
    """The whole defect, closed: a lane whose evidence exited non-zero
    files it as a measurement and gets a completion record."""
    m = _task(repo)
    broker.prepare(TASK, repo)
    _worker_commit(repo, f"worker-report/{TASK}/r.txt", "in scope\n")
    _write_lane_result(repo / "worktrees" / TASK, _lane_doc(measurements=[
        _measurement(),
        _measurement(command="pytest tests/unit/motion/test_gates.py "
                             "[NEGATIVE CONTROL, module removed]",
                     exit_code=2,
                     why="with the module removed collection must fail; "
                         "exit 2 is the proof the gate was doing work"),
    ]))
    completion = broker.finish(TASK, repo)
    assert completion["lane_result"] == LR.SCHEMA_VERSION
    assert broker.read_state(m, repo)["status"] == "finished"
    row = LR.classify(m, repo / "worktrees" / TASK)
    assert row["conformance"] == LR.CONFORMS
    assert len(row["measurements"]) == 2
