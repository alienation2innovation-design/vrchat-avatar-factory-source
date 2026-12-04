"""The quarantine preserves the record. It does not delete it.

REFUSING TO COLLECT AND DELETING ARE THE SAME INSTRUCTION. A lane's
evidence lives in its worktree until something copies it out, and
`broker.cleanup` removes worktrees -- so a quarantine that refused
collection would destroy the only record that the quarantined work ever
happened. An earlier revision of this repair did exactly that.

So `finish`, receipt anchoring, collection and durable archival all keep
working for an E0 lane, and these tests hold them to it.

The one thing that changes is that `_collect_evidence` used to leave an
existing destination file untouched and then HASH IT, reporting whatever
was already there as this run's evidence.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "tools" / "af") not in sys.path:
    sys.path.insert(0, str(REPO / "tools" / "af"))

import broker  # noqa: E402
import laneresult  # noqa: E402

#: EXACTLY what _collect_evidence writes -- compact, sorted, non-ASCII
#: preserved. NOT indent=2: the worker writes its files with indent=2,
#: so the archived bytes are a RE-SERIALIZATION and can never be
#: byte-equal to the source. Asserting byte equality there would fail
#: forever; asserting that the archive is the canonical form of the
#: exact source DOCUMENT is the true claim, and it still fails the
#: moment a different document is substituted.
CANON = dict(sort_keys=True, separators=(",", ":"), ensure_ascii=False)

EVIDENCE = ("result.json", "receipt.json", "certificate.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(doc: dict) -> bytes:
    return json.dumps(doc, **CANON).encode("utf-8")


def test_a_quarantined_lane_still_finishes(v2_lane) -> None:
    """FACTUAL. finish records what the run did; it grants nothing."""
    completion = broker.finish(v2_lane.task_id, v2_lane.repo)
    assert completion["lane_result"] == laneresult.SCHEMA_VERSION_V2


def test_a_quarantined_lane_is_still_collected(v2_lane) -> None:
    broker.finish(v2_lane.task_id, v2_lane.repo)
    evidence = broker.collect(v2_lane.task_id, v2_lane.repo)["evidence"]
    assert evidence["state"] == "VALIDATED"
    assert evidence["durable_digests"], "collection published nothing"


def test_the_archived_document_is_the_exact_source_document(v2_lane) -> None:
    broker.finish(v2_lane.task_id, v2_lane.repo)
    evidence = broker.collect(v2_lane.task_id, v2_lane.repo)["evidence"]
    durable = v2_lane.repo / evidence["durable_root"]
    for name in EVIDENCE:
        source_doc = json.loads(
            (v2_lane.source / name).read_text(encoding="utf-8"))
        archived = (durable / name).read_bytes()
        # the DOCUMENT is identical, field for field ...
        assert json.loads(archived.decode("utf-8")) == source_doc, name
        # ... and the archived BYTES are the canonical form of it, so
        # nothing was re-rendered, re-ordered or silently normalised.
        assert archived == _canonical(source_doc), name
        assert evidence["durable_digests"][name] == _sha(durable / name)


def test_the_evidence_survives_cleanup_byte_for_byte(v2_lane) -> None:
    """THE FAILURE THIS GUARDS. Four W1 lanes wrote their result.json
    only in the worktree; cleanup removed the worktree, and the only
    copy went with it. Nothing was corrupt -- the record simply stopped
    existing, and the frontier read four delivered lanes as never
    started."""
    broker.finish(v2_lane.task_id, v2_lane.repo)
    evidence = broker.collect(v2_lane.task_id, v2_lane.repo)["evidence"]
    durable = v2_lane.repo / evidence["durable_root"]

    before = {p.name: _sha(p) for p in sorted(durable.iterdir()) if p.is_file()}
    assert before

    broker.cleanup(v2_lane.task_id, v2_lane.repo)
    assert not v2_lane.worktree.exists(), "cleanup left the worktree"

    after = {p.name: _sha(p) for p in sorted(durable.iterdir()) if p.is_file()}
    assert after == before


def test_a_conflicting_pre_existing_destination_refuses(v2_lane) -> None:
    """It used to leave the existing file alone and then hash it, so
    unrelated bytes were reported as this run's evidence -- a digest
    that looks like proof and is a description of something else.

    The destination comes from the first collect's own return value
    rather than from a guess at the layout: `durable_root` is
    `quarantine_namespace or receipts_namespace(...)`, and this test
    must not encode which branch produced it.
    """
    broker.finish(v2_lane.task_id, v2_lane.repo)
    durable = v2_lane.repo / broker.collect(
        v2_lane.task_id, v2_lane.repo)["evidence"]["durable_root"]

    (durable / "receipt.json").write_text('{"stale":true}',
                                          encoding="utf-8", newline="\n")

    with pytest.raises(broker.BrokerError,
                       match="differs from the validated evidence"):
        broker.collect(v2_lane.task_id, v2_lane.repo)


def test_an_identical_pre_existing_destination_is_idempotent(v2_lane) -> None:
    """Collection is re-runnable. Refusing on equal bytes would make a
    second collect look like tampering."""
    broker.finish(v2_lane.task_id, v2_lane.repo)
    first = broker.collect(v2_lane.task_id, v2_lane.repo)["evidence"]
    second = broker.collect(v2_lane.task_id, v2_lane.repo)["evidence"]
    assert second["durable_digests"] == first["durable_digests"]


def test_collection_says_out_loud_that_it_is_not_an_adoption(v2_lane) -> None:
    broker.finish(v2_lane.task_id, v2_lane.repo)
    evidence = broker.collect(v2_lane.task_id, v2_lane.repo)["evidence"]
    assert "not an adoption" in evidence["what_this_is_not"]
    assert evidence["disposition"]["evidence_class"] == "E0_QUARANTINED"
    assert evidence["disposition"]["adoptable"] is False
