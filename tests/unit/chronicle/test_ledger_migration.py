"""Moving 33 rows of the only real append-only log we had.

The ledger answers "which build was Gary wearing when the floor was
wrong?" It could only ever answer that because nothing was overwritten,
so a migration that loses, reorders or silently rewrites a row destroys
the one property that made it worth moving.

Every test here is a way that could happen.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from factory.avatar import ledger as ledger_mod
from factory.chronicle import migrate as M
from factory.chronicle.event import ChronicleError, canonical
from factory.chronicle.writer import Chronicle


@pytest.fixture
def repo(tmp_path):
    (tmp_path / ".git").mkdir()
    return tmp_path


def write_ledger(repo, avatar_id="lord-zyvrax", rows=None):
    rows = rows if rows is not None else SAMPLE_ROWS
    path = ledger_mod.ledger_path(repo, avatar_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"schema": ledger_mod.SCHEMA, "avatar_id": avatar_id,
         "note": "test ledger", "rows": rows},
        indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path


SAMPLE_ROWS = [
    {"sequence": 0, "event": "generation_opened",
     "utc": "2026-09-03T11:05:36Z", "generation": "7fb2dbdbed07",
     "source_sha256": "7f" + "b" * 62},
    {"sequence": 1, "event": "platform_built",
     "utc": "2026-09-03T12:00:00Z", "platform": "Windows",
     "generation": "7fb2dbdbed07"},
    {"sequence": 2, "event": "human_test_requested",
     "utc": "2026-09-04T01:00:00Z", "platform": "Windows",
     "environment": "LOCAL_BUILD_TEST", "candidate": "cand-1",
     "nested": {"a": [1, 2, {"b": None}]}},
    {"sequence": 3, "event": "human_test_result",
     "utc": "2026-09-04T02:00:00Z", "platform": "Windows",
     "passed": False, "note": "arms look like stretch armstrong"},
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------
# 1 - losslessness is proven before anything is written
# ---------------------------------------------------------------------

def test_roundtrip_is_the_identity_on_every_shape():
    assert M.check_roundtrip(SAMPLE_ROWS) == []


def test_roundtrip_survives_nested_structures_and_nulls():
    """`ledger_fields` must carry values verbatim, not normalise them."""
    row = {"sequence": 0, "event": "note", "utc": "2026-01-01T00:00:00Z",
           "deep": {"list": [1, None, {"x": False}], "empty": {}},
           "zero": 0, "false": False, "empty_string": ""}
    assert M.check_roundtrip([row]) == []
    event = M.row_to_event(row, avatar_id="lord-zyvrax",
                           source_path="p", source_sha256="s")
    assert canonical(M.event_to_row(event)) == canonical(row)


def test_a_non_lossless_row_refuses_and_writes_nothing(repo):
    """The negative control. If the round-trip ever stopped being exact
    the migration must abort rather than half-move an append-only log."""
    write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")

    original = M.event_to_row

    def lossy(event):
        row = original(event)
        row.pop("generation", None)          # drop a field on the way back
        return row

    M.event_to_row = lossy
    try:
        receipt = M.migrate(chronicle, repo)
    finally:
        M.event_to_row = original

    assert receipt["outcome"] == "REFUSED_NOT_LOSSLESS"
    assert receipt["events_written"] == 0
    assert chronicle.read() == [], "nothing may be written on refusal"


def test_an_unknown_event_name_is_refused_not_invented():
    with pytest.raises(ChronicleError, match="refuses to invent"):
        M.row_to_event({"sequence": 0, "event": "vibes_checked",
                        "utc": "2026-01-01T00:00:00Z"},
                       avatar_id="lord-zyvrax", source_path="p",
                       source_sha256="s")


# ---------------------------------------------------------------------
# 2 - the source is never touched
# ---------------------------------------------------------------------

def test_the_source_file_is_byte_identical_after_migration(repo):
    path = write_ledger(repo)
    before = sha(path)
    M.migrate(Chronicle(repo, "lord-zyvrax"), repo)
    assert sha(path) == before, "migration must not modify its source"


def test_an_interrupted_migration_leaves_the_source_recoverable(repo):
    """Kill the writer halfway. The old ledger must still be complete."""
    path = write_ledger(repo)
    before = sha(path)
    chronicle = Chronicle(repo, "lord-zyvrax")

    calls = {"n": 0}
    real_append = chronicle.append_event

    def explode(event, **kw):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("worker killed mid-migration")
        return real_append(event, **kw)

    chronicle.append_event = explode
    with pytest.raises(KeyboardInterrupt):
        M.migrate(chronicle, repo)

    assert sha(path) == before
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert len(reloaded["rows"]) == len(SAMPLE_ROWS)
    # And re-running completes it, because admission is idempotent.
    chronicle.append_event = real_append
    receipt = M.migrate(chronicle, repo)
    assert receipt["outcome"] == "MIGRATED"
    assert receipt["chronicle_events"] == len(SAMPLE_ROWS)


# ---------------------------------------------------------------------
# 3 - the receipt proves it rather than asserting it
# ---------------------------------------------------------------------

def test_the_receipt_records_both_digests_and_the_row_count(repo):
    path = write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    receipt = M.migrate(chronicle, repo)

    assert receipt["outcome"] == "MIGRATED"
    assert receipt["source_sha256"] == sha(path)
    assert receipt["source_rows"] == len(SAMPLE_ROWS)
    assert receipt["events_written"] == len(SAMPLE_ROWS)
    assert receipt["chronicle_sha256"] == sha(chronicle.path)
    assert receipt["roundtrip_lossless"] is True
    assert receipt["source_preserved"] is True
    assert receipt["verify"]["ok"] is True
    assert (chronicle.dir / M.RECEIPT_NAME).is_file()


def test_migrating_twice_writes_nothing_the_second_time(repo):
    write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    first = M.migrate(chronicle, repo)
    second = M.migrate(chronicle, repo)
    assert first["events_written"] == len(SAMPLE_ROWS)
    assert second["events_written"] == 0
    assert second["already_present"] == len(SAMPLE_ROWS)
    assert len(chronicle.read()) == len(SAMPLE_ROWS)


def test_migrated_rows_are_reported_never_verified(repo):
    write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    M.migrate(chronicle, repo)
    for event in chronicle.read():
        assert event["status"] == "REPORTED"
        assert "why_reported" in event["migrated_from"]


def test_migrated_events_are_identifiable_as_migrated(repo):
    write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    M.migrate(chronicle, repo)
    for event in chronicle.read():
        assert event["migrated_from"]["schema"] == M.MIGRATION_SOURCE
        assert "ledger_sequence" in event


def test_nothing_to_migrate_is_not_an_error(repo):
    receipt = M.migrate(Chronicle(repo, "lord-zyvrax"), repo)
    assert receipt["outcome"] == "NOTHING_TO_MIGRATE"


# ---------------------------------------------------------------------
# 4 - old path vs new path behave the same
# ---------------------------------------------------------------------

def test_the_ledger_view_reproduces_the_original_rows_exactly(repo):
    write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    M.migrate(chronicle, repo)
    rendered = M.ledger_rows_from_chronicle(chronicle)
    assert canonical(rendered) == canonical(SAMPLE_ROWS)


def test_load_answers_the_same_questions_before_and_after(repo):
    """Equivalence, question by question, on the ledger's own API."""
    write_ledger(repo)
    before = ledger_mod.Ledger.load(repo, "lord-zyvrax")
    assert before.backed_by_chronicle is False

    M.migrate(Chronicle(repo, "lord-zyvrax"), repo)
    after = ledger_mod.Ledger.load(repo, "lord-zyvrax")
    assert after.backed_by_chronicle is True

    assert canonical(after.rows) == canonical(before.rows)
    assert after.generations() == before.generations()
    assert after.intended_generation() == before.intended_generation()
    assert after.platforms() == before.platforms()
    assert after.platform_rows("Windows") == before.platform_rows("Windows")
    assert after.last("human_test_result") == \
        before.last("human_test_result")
    assert after.platform_generation("Windows") == \
        before.platform_generation("Windows")


def test_appending_after_cutover_goes_to_the_chronicle(repo):
    write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    M.migrate(chronicle, repo)

    led = ledger_mod.Ledger.load(repo, "lord-zyvrax")
    led.append("platform_uploaded", repo_root=repo, platform="Windows",
               generation="7fb2dbdbed07")
    led.write(repo)

    assert len(chronicle.read()) == len(SAMPLE_ROWS) + 1
    assert chronicle.verify()["ok"] is True
    again = ledger_mod.Ledger.load(repo, "lord-zyvrax")
    assert again.last("platform_uploaded")["platform"] == "Windows"


def test_the_old_file_becomes_a_derived_read_only_view(repo):
    path = write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    M.migrate(chronicle, repo)

    led = ledger_mod.Ledger.load(repo, "lord-zyvrax")
    led.append("note", repo_root=repo, text="after cutover")
    led.write(repo)

    view = json.loads(path.read_text(encoding="utf-8"))
    assert view["derived"] is True
    assert view["read_only"] is True
    assert "do not append" in view["note"]
    assert view["derived_from"] == str(chronicle.path)
    # And it is CURRENT -- a frozen copy would be a stale artefact,
    # which is a documented failure class in this repo.
    assert len(view["rows"]) == len(SAMPLE_ROWS) + 1


def test_the_compat_view_always_equals_the_chronicle(repo):
    write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    M.migrate(chronicle, repo)
    led = ledger_mod.Ledger.load(repo, "lord-zyvrax")
    for index in range(3):
        led.append("note", repo_root=repo, text=f"n{index}")
    led.write(repo)

    path = ledger_mod.ledger_path(repo, "lord-zyvrax")
    view = json.loads(path.read_text(encoding="utf-8"))["rows"]
    assert canonical(view) == \
        canonical(M.ledger_rows_from_chronicle(chronicle))


def test_the_sequence_stays_append_only_across_the_cutover(repo):
    write_ledger(repo)
    chronicle = Chronicle(repo, "lord-zyvrax")
    M.migrate(chronicle, repo)
    led = ledger_mod.Ledger.load(repo, "lord-zyvrax")
    led.append("note", repo_root=repo, text="x")
    led.write(repo)

    rows = M.ledger_rows_from_chronicle(chronicle)
    sequences = [row["sequence"] for row in rows]
    assert sequences == sorted(sequences)
    assert len(set(sequences)) == len(sequences)
    ledger_mod.Ledger._check_append_only(rows, "view")


def test_a_worker_worktree_cannot_write_through_the_ledger_either(
        tmp_path):
    """The guard has to hold through the compatibility layer, or the
    layer is a hole in it."""
    (tmp_path / ".git").write_text("gitdir: elsewhere", encoding="utf-8")
    write_ledger(tmp_path)
    chronicle = Chronicle(tmp_path, "lord-zyvrax")
    with pytest.raises(ChronicleError, match="linked git worktree"):
        M.migrate(chronicle, tmp_path)
