"""The guarantees the Chronicle is worthless without.

Every test here exists because the thing it checks has already gone
wrong somewhere in this repo, or because the plan named it as a
mandatory protection:

  * a rewritten append-only log answers nothing (`ledger.py` said so
    first, and this inherits its sequence check);
  * a worker vouching for its own output is how 55 of 158 lane results
    were invalid against their own schema;
  * a retried worker double-writing history is what content-derived
    ids exist to prevent;
  * a linked worktree appending to canonical history would rebuild the
    fragmentation this whole subsystem is here to end.
"""
from __future__ import annotations

import json
import threading

import pytest

from factory.chronicle import event as E
from factory.chronicle import proposal as P
from factory.chronicle import writer as W
from factory.chronicle.writer import Chronicle


@pytest.fixture
def repo(tmp_path):
    """A canonical checkout: `.git` is a DIRECTORY, as in the real one."""
    (tmp_path / ".git").mkdir()
    return tmp_path


@pytest.fixture
def chronicle(repo):
    return Chronicle(repo, "lord-zyvrax")


def an_event(**over):
    fields = dict(avatar_id="lord-zyvrax", event_type="measured",
                  actor_type="instrument", status="REPORTED",
                  subject={"path": "a.blend", "sha256": "a" * 64})
    fields.update(over)
    return E.build(**fields)


# ---------------------------------------------------------------------
# 1 - identity, ordering and time are three different things
# ---------------------------------------------------------------------

def test_the_namespace_constant_has_not_drifted():
    """The literal is pinned so re-identifying every event ever written
    has to be a visible edit."""
    import uuid
    assert E.EVENT_ID_NAMESPACE == uuid.uuid5(uuid.NAMESPACE_URL,
                                              E.EVENT_ID_SEED)


def test_event_id_is_a_uuid5_not_a_ulid():
    import uuid
    parsed = uuid.UUID(an_event()["event_id"])
    assert parsed.version == 5


def test_identity_ignores_time_and_payload():
    """Two runs of one measurement on the same bytes are ONE event."""
    first = an_event(timestamp_utc="2026-01-01T00:00:00Z",
                     measurements={"a": 1})
    second = an_event(timestamp_utc="2026-09-05T12:00:00Z",
                      measurements={"a": 2})
    assert first["event_id"] == second["event_id"]


def test_a_different_subject_is_a_different_event():
    other = an_event(subject={"path": "a.blend", "sha256": "b" * 64})
    assert an_event()["event_id"] != other["event_id"]


def test_logical_key_separates_events_that_share_a_subject():
    assert an_event(logical_key="arm")["event_id"] != \
        an_event(logical_key="hand")["event_id"]


def test_ordering_does_not_come_from_the_identity(chronicle):
    """`seq` is the order. If a reader ever sorts by `event_id` they get
    UUID order, which is meaningless -- so the writer must supply seq."""
    for key in ("a", "b", "c"):
        chronicle.append("measured", actor_type="instrument",
                         status="REPORTED", logical_key=key,
                         subject={"path": "x", "sha256": "c" * 64})
    rows = chronicle.read()
    assert [row["seq"] for row in rows] == [0, 1, 2]


# ---------------------------------------------------------------------
# 2 - append-only, and detectably so
# ---------------------------------------------------------------------

def test_an_event_edited_in_place_fails_verification(chronicle):
    chronicle.append("note", actor_type="lead", status="UNKNOWN",
                     logical_key="n", text="original")
    rows = chronicle.read()
    rows[0]["text"] = "tampered"
    chronicle.path.write_text(E.canonical(rows[0]) + "\n",
                              encoding="utf-8", newline="\n")
    report = chronicle.verify()
    assert report["ok"] is False
    assert report["tampered_digests"]


def test_verify_is_green_on_an_untouched_log(chronicle):
    for key in "abcde":
        chronicle.append("measured", actor_type="instrument",
                         status="REPORTED", logical_key=key,
                         subject={"path": "x", "sha256": "d" * 64})
    report = chronicle.verify()
    assert report["ok"] is True
    assert report["events"] == 5


def test_a_torn_final_line_is_reported_not_silently_dropped(chronicle):
    """Silently dropping it is the false-green pattern: the log loses an
    event and still looks healthy."""
    chronicle.append("note", actor_type="lead", status="UNKNOWN",
                     logical_key="n", text="ok")
    with chronicle.path.open("a", encoding="utf-8") as handle:
        handle.write('{"event_id": "half-writ')
    with pytest.raises(E.ChronicleError, match="torn append"):
        chronicle.read()


def test_a_digest_mismatch_is_refused_at_the_door(chronicle):
    event = dict(an_event())
    event["measurements"] = {"changed": "after the digest"}
    with pytest.raises(E.ChronicleError, match="provenance_digest"):
        chronicle.append_event(event)


# ---------------------------------------------------------------------
# 3 - idempotency
# ---------------------------------------------------------------------

def test_appending_the_same_event_twice_writes_one_row(chronicle):
    event = an_event()
    first, created_first = chronicle.append_event(event)
    second, created_second = chronicle.append_event(event)
    assert created_first is True
    assert created_second is False
    assert first["seq"] == second["seq"]
    assert len(chronicle.read()) == 1


def test_a_retrying_worker_cannot_double_write_history(chronicle):
    for _ in range(5):
        chronicle.append("human_test_requested", actor_type="lead",
                         status="REPORTED", logical_key="candidate-1",
                         subject={"path": "c.vrca", "sha256": "e" * 64})
    assert len(chronicle.read()) == 1


# ---------------------------------------------------------------------
# 4 - concurrency
# ---------------------------------------------------------------------

def test_concurrent_appends_do_not_lose_or_corrupt_events(chronicle):
    """The old ledger re-read before writing and hoped. This locks."""
    count = 24
    errors = []

    def write(index):
        try:
            chronicle.append("measured", actor_type="instrument",
                             status="REPORTED",
                             logical_key=f"probe-{index}",
                             subject={"path": "x", "sha256": "f" * 64})
        except Exception as exc:                   # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(i,))
               for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    rows = chronicle.read()
    assert len(rows) == count
    assert sorted(row["seq"] for row in rows) == list(range(count))
    assert len({row["event_id"] for row in rows}) == count
    assert chronicle.verify()["ok"] is True


# ---------------------------------------------------------------------
# 5 - one writer, one place
# ---------------------------------------------------------------------

def test_a_linked_worktree_may_not_append(tmp_path):
    """`.git` is a FILE in a worktree -- verified against this repo's own
    `worktrees/` tree."""
    (tmp_path / ".git").write_text(
        "gitdir: C:/Projects/vrchat-avatar-factory/.git/worktrees/lane",
        encoding="utf-8")
    lane = Chronicle(tmp_path, "lord-zyvrax")
    with pytest.raises(E.ChronicleError, match="linked git worktree"):
        lane.append("measured", actor_type="worker", status="REPORTED",
                    logical_key="k",
                    subject={"path": "x", "sha256": "a" * 64})


def test_the_canonical_checkout_is_allowed(repo):
    assert W.is_linked_worktree(repo) is False
    W.assert_canonical_checkout(repo)


def test_a_worker_may_not_admit_events(chronicle):
    with pytest.raises(E.ChronicleError, match="may not admit"):
        chronicle.append("measured", actor_type="worker",
                         status="REPORTED", admitted_by="worker",
                         logical_key="k",
                         subject={"path": "x", "sha256": "a" * 64})


def test_the_admitting_role_is_recorded_on_the_row(chronicle):
    row, _ = chronicle.append("note", actor_type="supervisor",
                              status="UNKNOWN", admitted_by="supervisor",
                              logical_key="n", text="hello")
    assert row["admitted_by"] == "supervisor"
    assert E.verify_digest(row), \
        "admitted_by must be excluded from the digest, like seq"


# ---------------------------------------------------------------------
# 6 - status is about evidence, not about good news
# ---------------------------------------------------------------------

def test_verified_requires_the_bytes_it_is_verified_against():
    with pytest.raises(E.ChronicleError, match="subject.sha256"):
        E.build(avatar_id="lord-zyvrax", event_type="measured",
                actor_type="instrument", status="VERIFIED")


def test_a_twelve_character_prefix_is_refused_as_a_hash():
    """A display prefix stored as if it were the hash is exactly the
    mistake the approved-master record warns about in its own notes."""
    with pytest.raises(E.ChronicleError, match="64 lowercase hex"):
        E.build(avatar_id="lord-zyvrax", event_type="measured",
                actor_type="instrument", status="REPORTED",
                subject={"path": "x", "sha256": "7fb2dbdbed07"})


@pytest.mark.parametrize("bad", ["PASS", "OK", "APPROVED", "verified"])
def test_there_is_no_fifth_status(bad):
    with pytest.raises(E.ChronicleError, match="not a chronicle status"):
        E.build(avatar_id="lord-zyvrax", event_type="note",
                actor_type="lead", status=bad)


def test_an_unknown_event_type_is_refused():
    with pytest.raises(E.ChronicleError, match="not a chronicle event"):
        E.build(avatar_id="lord-zyvrax", event_type="sculpted_probably",
                actor_type="lead", status="UNKNOWN")


def test_the_ten_ledger_events_all_survive_the_move():
    """The migration must be a change of container, not a
    re-interpretation of any historical row."""
    from factory.avatar import ledger
    assert set(ledger.EVENTS) <= set(E.EVENT_TYPES)


# ---------------------------------------------------------------------
# 7 - workers propose, the Lead admits
# ---------------------------------------------------------------------

def test_a_worker_cannot_propose_something_as_verified(tmp_path):
    with pytest.raises(E.ChronicleError, match="may not propose"):
        P.propose(tmp_path, avatar_id="lord-zyvrax",
                  event_type="measured", actor_type="worker",
                  status="VERIFIED",
                  subject={"path": "x", "sha256": "a" * 64})


def test_proposals_land_in_the_lane_namespace_not_the_chronicle(
        tmp_path, chronicle):
    P.propose(tmp_path, avatar_id="lord-zyvrax", event_type="measured",
              actor_type="worker", status="REPORTED", logical_key="k")
    assert (tmp_path / P.PROPOSALS_NAME).is_file()
    assert chronicle.read() == []


def test_admission_refuses_an_event_whose_subject_is_missing(
        repo, chronicle, tmp_path):
    P.propose(tmp_path, avatar_id="lord-zyvrax", event_type="measured",
              actor_type="worker", status="REPORTED",
              subject={"path": "gone.blend", "sha256": "a" * 64})
    report = P.admit(chronicle, P.read_proposals(tmp_path),
                     repo_root=repo)
    assert report["admitted"] == []
    assert "does not exist" in report["refused"][0]["why"]


def test_admission_refuses_an_event_about_different_bytes(
        repo, chronicle, tmp_path):
    """The stale-artefact failure class: right name, wrong content."""
    subject = repo / "candidate.blend"
    subject.write_bytes(b"the bytes that were measured")
    real = P.sha256_file(subject)
    P.propose(tmp_path, avatar_id="lord-zyvrax", event_type="measured",
              actor_type="worker", status="REPORTED",
              subject={"path": "candidate.blend", "sha256": real})
    subject.write_bytes(b"different bytes, same filename")

    report = P.admit(chronicle, P.read_proposals(tmp_path),
                     repo_root=repo)
    assert report["admitted"] == []
    assert "the artefact changed" in report["refused"][0]["why"]


def test_a_good_proposal_is_admitted_and_recorded(repo, chronicle,
                                                  tmp_path):
    subject = repo / "candidate.blend"
    subject.write_bytes(b"stable bytes")
    P.propose(tmp_path, avatar_id="lord-zyvrax", event_type="measured",
              actor_type="worker", status="REPORTED",
              subject={"path": "candidate.blend",
                       "sha256": P.sha256_file(subject)},
              measurements={"surface_elbow_fraction": 0.43})
    report = P.admit(chronicle, P.read_proposals(tmp_path),
                     repo_root=repo)
    assert len(report["admitted"]) == 1
    assert report["refused"] == []
    row = chronicle.read()[0]
    assert row["admitted_by"] == "lead"
    assert row["measurements"]["surface_elbow_fraction"] == 0.43


def test_admitting_twice_is_idempotent(repo, chronicle, tmp_path):
    subject = repo / "candidate.blend"
    subject.write_bytes(b"stable bytes")
    P.propose(tmp_path, avatar_id="lord-zyvrax", event_type="measured",
              actor_type="worker", status="REPORTED",
              subject={"path": "candidate.blend",
                       "sha256": P.sha256_file(subject)})
    proposals = P.read_proposals(tmp_path)
    P.admit(chronicle, proposals, repo_root=repo)
    second = P.admit(chronicle, proposals, repo_root=repo)
    assert second["admitted"] == []
    assert len(second["already_present"]) == 1
    assert len(chronicle.read()) == 1


def test_upgrading_to_verified_keeps_the_same_event(repo, tmp_path):
    """Status is not an identity field, so checking the evidence does
    not manufacture a second event."""
    event = P.propose(tmp_path, avatar_id="lord-zyvrax",
                      event_type="measured", actor_type="worker",
                      status="REPORTED", logical_key="k",
                      subject={"path": "x", "sha256": "a" * 64})
    upgraded = P.upgrade_to_verified(event)
    assert upgraded["event_id"] == event["event_id"]
    assert upgraded["status"] == "VERIFIED"
    assert E.verify_digest(upgraded)


# ---------------------------------------------------------------------
# 8 - supersession never edits the superseded event
# ---------------------------------------------------------------------

def test_superseding_leaves_the_original_untouched(chronicle):
    old, _ = chronicle.append("measured", actor_type="instrument",
                              status="REPORTED", logical_key="old",
                              subject={"path": "x", "sha256": "a" * 64},
                              measurements={"thumb_mm": 111.9999})
    chronicle.append("superseded", actor_type="lead", status="REPORTED",
                     logical_key="retraction",
                     supersedes=[old["event_id"]],
                     why="111.9999mm IS the current thumb; the "
                         "correction was withdrawn")
    rows = chronicle.read()
    assert rows[0]["measurements"]["thumb_mm"] == 111.9999
    assert "superseded_by" not in rows[0]
    assert chronicle.superseded_ids() == {old["event_id"]}
    assert chronicle.verify()["ok"] is True


# ---------------------------------------------------------------------
# 9 - the file on disk
# ---------------------------------------------------------------------

def test_the_log_is_one_json_object_per_line(chronicle):
    for key in "abc":
        chronicle.append("note", actor_type="lead", status="UNKNOWN",
                         logical_key=key, text=key)
    lines = chronicle.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    for line in lines:
        assert json.loads(line)["schema_version"] == E.SCHEMA


def test_chronicle_lives_at_the_tracked_root(chronicle, repo):
    assert chronicle.path == repo / "chronicle" / "lord-zyvrax" / \
        "events.jsonl"
    assert "builds" not in chronicle.path.parts, \
        "the old home was gitignored and unbacked-up; that is the bug"


def test_avatars_lists_only_those_with_a_log(repo):
    assert W.avatars(repo) == []
    Chronicle(repo, "lord-zyvrax").append(
        "note", actor_type="lead", status="UNKNOWN", logical_key="n",
        text="x")
    assert W.avatars(repo) == ["lord-zyvrax"]
