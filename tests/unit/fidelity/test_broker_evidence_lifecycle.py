"""The REAL broker routes, not a hand-copied imitation of them.

WHY THE PREVIOUS TEST PROVED NOTHING. It created a directory, copied two
files into it with `write_bytes`, called `shutil.rmtree`, and then read
the files back. Every line of that was the test doing the work the
broker is supposed to do -- so it demonstrated that copying a file
preserves it, which was not in doubt, and said nothing whatever about
whether `broker.collect` copies anything or whether `broker.cleanup`
leaves it alone.

This file runs the actual verbs against a real throwaway git repository:

    broker.prepare  ->  a real worktree on a real branch
    (the lane writes its outputs, receipt, certificate and result)
    broker.finish   ->  hashes the outputs itself, validates the receipt
                        against those hashes, SEALS the anchor
    broker.collect  ->  validates the chain and makes the evidence durable
    broker.cleanup  ->  removes the worktree and the branch

and then asserts that the evidence is still there afterwards, still
verifies, and still cannot advance anything.

THE ANCHOR IS NOT CIRCULAR HERE EITHER. `finish` re-hashes the outputs
from disk and refuses a receipt whose claimed hashes disagree, and only
then records the digest. The forgery tests below swap the receipt AND
the lane result together -- so they agree with each other perfectly --
and collection still refuses, against a number sealed before either
could be touched.

Marked `record_not_live`: every negative case here is a record that
would have been read as live state.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "af"))

import broker  # noqa: E402
import laneresult  # noqa: E402
import manifest as af  # noqa: E402

from factory.fidelity import certificate as CERT  # noqa: E402
from factory.fidelity import collectability as K  # noqa: E402
from factory.fidelity import context as C  # noqa: E402
from factory.fidelity import dagprojection as P  # noqa: E402
from factory.fidelity import sealed  # noqa: E402

pytestmark = pytest.mark.record_not_live

UTC = "2026-09-10T00:00:00Z"


# --- a real repository, a real lane -----------------------------------

def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=str(repo), check=True,
                          capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    """A throwaway git repository. Nothing here touches the real one."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "lane@example.invalid")
    _git(root, "config", "user.name", "Synthetic Lane")
    (root / ".gitignore").write_text("builds/\n", encoding="utf-8")
    (root / "agents" / "tasks").mkdir(parents=True)
    (root / "README.md").write_text("synthetic\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


def _namespace(kind):
    return "builds/%s/synthetic-lane/" % kind


def _write_manifest(repo, namespace):
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    doc = {
        "schema_version": af.SCHEMA_VERSION,
        "task_id": "synthetic-lane",
        "milestone": "AF-SYNTHETIC",
        "role": "candidate-worker",
        "status": "created",
        "base_sha": base,
        "branch": "agents/synthetic-lane",
        "worktree_path": "worktrees/synthetic-lane",
        "owned_paths": [namespace],
        "forbidden_paths": ["builds/lord-zyvrax/"],
        "input_artifact_hashes": {},
        "output_namespace": namespace,
        "required_outputs": [namespace + "result.json",
                             namespace + "thing.txt"],
        "required_tests": [],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [],
        "qa_status": "pending",
        "integration_status": "pending",
        "notes": "synthetic lane for the evidence-lifecycle test",
    }
    path = repo / "agents" / "tasks" / "synthetic-lane.json"
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "manifest")
    doc["base_sha"] = _git(repo, "rev-parse", "HEAD").stdout.strip()
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "rebase manifest onto itself")
    return doc


# --- the evidence a lane files ----------------------------------------

def _mission():
    dag = {"schema_version": "af-dag-0.1.0", "milestone": "AF-SYNTHETIC",
           "nodes": [{"task_id": "synthetic-lane", "resource": "host",
                      "writes": True, "depends_on": [], "state": "READY"}]}
    return C.mission_authority_context(
        avatar="synthetic-avatar", milestone="AF-SYNTHETIC", lineage="syn1",
        projection=P.project(dag), ruling_digests=[], authority_events=[],
        utc=UTC)


def _prerun():
    return C.pre_run_context(
        mission=_mission(), task_id="synthetic-lane", attempt_id="attempt-1",
        dependency_claims=[], base_sha="0" * 40, input_artifact_hashes={},
        owned_paths=[], forbidden_paths=[], utc=UTC)


def _certificate(verdict=CERT.SUPPORTED):
    return sealed.seal({
        "schema": CERT.CERTIFICATE_SCHEMA,
        "verdict": verdict,
        "refusals": [],
        "scope": {"name": CERT.CERTIFICATE_SCHEMA,
                  "covers": ["the bytes of thing.txt"],
                  "excludes": ["anything about how it looks"],
                  "warning": "not a visual verdict"},
        "subject": {"artifact_ids": ["thing.txt"]},
        "utc": UTC,
    })


def _lane_writes(repo, manifest, *, outcome="DELIVERED", verdict=None,
                 run_id="run-1"):
    """What the worker produces in its worktree, as a worker would."""
    import hashlib
    worktree = repo / manifest["worktree_path"]
    namespace = manifest["output_namespace"]
    out = worktree / namespace
    out.mkdir(parents=True, exist_ok=True)

    (out / "thing.txt").write_text("the artefact\n", encoding="utf-8",
                                   newline="\n")
    thing_hash = hashlib.sha256(
        (out / "thing.txt").read_bytes()).hexdigest()

    if verdict is None:
        verdict = (CERT.SUPPORTED if outcome == "DELIVERED"
                   else CERT.UNMEASURED)
    certificate = _certificate(verdict)
    disposition = {"DELIVERED": "ADOPTABLE",
                   K.QUARANTINED: "QUARANTINED"}.get(outcome,
                                                     "NON_ADOPTABLE")
    receipt = C.post_run_receipt(
        pre_run=_prerun(), run_id=run_id, outcome=outcome,
        certificate_digest=certificate["digest"],
        artifact_ids=[namespace + "thing.txt"],
        artifact_byte_hashes={namespace + "thing.txt": thing_hash},
        artifact_disposition=disposition, utc=UTC)
    result = {
        "schema_version": laneresult.SCHEMA_VERSION_V2,
        "task_id": manifest["task_id"],
        "outcome": outcome,
        "receipt_digest": receipt["digest"],
        "headline": "the synthetic lane produced one synthetic artefact",
        "produced": [{"path": namespace + "thing.txt",
                      "what": "one line of text"}],
        "tests": [], "assumptions": [], "deliberately_not_done": [],
        "open_for_the_lead": [], "blockers": [],
        "approves": "nothing", "rights": "no rights dimension",
    }
    for name, doc in ((laneresult.RESULT_BASENAME, result),
                      (laneresult.RECEIPT_BASENAME, receipt),
                      (laneresult.CERTIFICATE_BASENAME, certificate)):
        (out / name).write_text(json.dumps(doc, indent=2), encoding="utf-8",
                                newline="\n")

    _git(worktree, "add", "-A")
    _git(worktree, "commit", "-qm", "lane work", "--allow-empty")
    return {"certificate": certificate, "receipt": receipt, "result": result,
            "out": out}


def _run_lane(repo, namespace="builds/_agents/synthetic-lane/", **kwargs):
    manifest = _write_manifest(repo, namespace)
    broker.prepare("synthetic-lane", repo)
    written = _lane_writes(repo, manifest, **kwargs)
    return manifest, written


# ---------------------------------------------------------------------
# the happy path, through the real verbs
# ---------------------------------------------------------------------

@pytest.mark.parametrize("namespace", ["builds/_agents/synthetic-lane/",
                                       "builds/_review/synthetic-lane/"])
def test_a_delivered_lane_finishes_collects_and_survives_cleanup(repo,
                                                                 namespace):
    """BOTH namespaces. `builds/_review/` is as real as `builds/_agents/`
    and a hard-coded `_agents` path would put a review lane's evidence
    somewhere nothing protects."""
    manifest, written = _run_lane(repo, namespace)

    completion = broker.finish("synthetic-lane", repo)
    state = broker.read_state(manifest, repo)
    anchor = K.read_receipt_anchor(state)
    assert anchor == written["receipt"]["digest"], (
        "finish did not seal the receipt anchor; without it the chain has "
        "only two links and swapping both defeats it")
    assert completion["lane_result"] == laneresult.SCHEMA_VERSION_V2

    collected = broker.collect("synthetic-lane", repo)
    assert collected["durable"]
    evidence = collected["evidence"]
    assert evidence["state"] == "VALIDATED"
    assert evidence["disposition"]["adoptable"] is True
    assert evidence["durable_root"].startswith(namespace)

    durable = repo / evidence["durable_root"]
    for name in (laneresult.RESULT_BASENAME, laneresult.RECEIPT_BASENAME,
                 laneresult.CERTIFICATE_BASENAME):
        assert (durable / name).is_file(), name

    broker.cleanup("synthetic-lane", repo)
    assert not (repo / manifest["worktree_path"]).exists(), (
        "cleanup did not remove the worktree, so this test would prove "
        "nothing about surviving it")

    for name in (laneresult.RESULT_BASENAME, laneresult.RECEIPT_BASENAME,
                 laneresult.CERTIFICATE_BASENAME):
        assert (durable / name).is_file(), (
            "%s did not survive cleanup" % name)
    kept = json.loads((durable / laneresult.RECEIPT_BASENAME).read_text(
        encoding="utf-8"))
    assert C.verify_digest(kept) == written["receipt"]["digest"]
    kept_cert = json.loads(
        (durable / laneresult.CERTIFICATE_BASENAME).read_text(
            encoding="utf-8"))
    assert CERT.validate_certificate(kept_cert) is not None


# ---------------------------------------------------------------------
# quarantine: preserved by the real routes, and still useless
# ---------------------------------------------------------------------

def test_quarantine_evidence_survives_the_real_collect_and_cleanup(repo):
    """THE WHOLE POINT OF COLLECTING IT.

    Run through the actual broker: the worktree really is removed, and
    the certificate, receipt, result and declared artefact are all still
    readable afterwards -- while the disposition still refuses every use.
    """
    manifest, written = _run_lane(repo, outcome=K.QUARANTINED)
    broker.finish("synthetic-lane", repo)
    collected = broker.collect("synthetic-lane", repo)

    evidence = collected["evidence"]
    assert evidence["state"] == "VALIDATED"
    assert evidence["disposition"]["outcome"] == K.QUARANTINED
    assert evidence["disposition"]["collectable"] is True
    assert evidence["durable_root"].endswith("/quarantine/run-1/"), \
        evidence["durable_root"]

    durable = repo / evidence["durable_root"]
    broker.cleanup("synthetic-lane", repo)
    assert not (repo / manifest["worktree_path"]).exists()

    for name in (laneresult.RESULT_BASENAME, laneresult.RECEIPT_BASENAME,
                 laneresult.CERTIFICATE_BASENAME):
        assert (durable / name).is_file(), (
            "%s did not survive cleanup; quarantine that is not collected "
            "is quarantine that is deleted" % name)
    assert (repo / manifest["output_namespace"] / "thing.txt").is_file(), (
        "the declared artefact itself must be durable too")

    kept_receipt = json.loads(
        (durable / laneresult.RECEIPT_BASENAME).read_text(encoding="utf-8"))
    kept_result = json.loads(
        (durable / laneresult.RESULT_BASENAME).read_text(encoding="utf-8"))
    kept_cert = json.loads(
        (durable / laneresult.CERTIFICATE_BASENAME).read_text(
            encoding="utf-8"))
    state = broker.read_state(manifest, repo)
    disposition = K.validate_evidence_binding(
        kept_cert, kept_receipt, kept_result,
        K.read_receipt_anchor(state), manifest=manifest)
    assert disposition.collectable and not disposition.adoptable
    from factory.fidelity.identity import FidelityRefused
    for gate in (K.assert_adoptable, K.assert_can_be_current,
                 K.assert_integration_ready, K.assert_can_close_dependency):
        with pytest.raises(FidelityRefused):
            gate(disposition)


def test_collect_does_not_call_a_quarantined_lane_integration_ready(repo):
    _run_lane(repo, outcome=K.QUARANTINED)
    broker.finish("synthetic-lane", repo)
    collected = broker.collect("synthetic-lane", repo)
    assert collected["evidence"]["disposition"]["integration_ready"] is False
    assert "not an adoption" in collected["evidence"]["what_this_is_not"]


# ---------------------------------------------------------------------
# forgery, against the real sealed anchor
# ---------------------------------------------------------------------

def _forged_receipt(written, run_id="run-2"):
    return C.post_run_receipt(
        pre_run=_prerun(), run_id=run_id, outcome="DELIVERED",
        certificate_digest=written["certificate"]["digest"],
        artifact_ids=written["receipt"]["artifact_ids"],
        artifact_byte_hashes=written["receipt"]["artifact_byte_hashes"],
        artifact_disposition="ADOPTABLE", utc=UTC)


def test_forging_the_receipt_alone_is_caught_by_the_result_link(repo):
    """The receipt is not a required output, so no hash guard sees it.
    The lane result still names the receipt that finish sealed."""
    manifest, written = _run_lane(repo)
    broker.finish("synthetic-lane", repo)
    forged = _forged_receipt(written)
    (written["out"] / laneresult.RECEIPT_BASENAME).write_text(
        json.dumps(forged, indent=2), encoding="utf-8", newline="\n")
    with pytest.raises(broker.BrokerError, match="TAMPERING"):
        broker.collect("synthetic-lane", repo)


def test_forging_the_result_is_caught_before_the_chain_is_even_read(repo):
    """A pre-existing guard, recorded here because it fires FIRST.

    `result.json` is a declared required output, so `collect` compares it
    against the hash `finish` recorded and refuses on drift before any
    evidence chain is consulted. Without this test the next reader would
    reasonably assume the anchor caught it, and would be wrong about
    which defence is load-bearing where.
    """
    manifest, written = _run_lane(repo)
    broker.finish("synthetic-lane", repo)
    tampered = dict(written["result"], headline="a different headline "
                                                "entirely, twenty chars plus")
    (written["out"] / laneresult.RESULT_BASENAME).write_text(
        json.dumps(tampered, indent=2), encoding="utf-8", newline="\n")
    with pytest.raises(broker.BrokerError, match="changed after it finished"):
        broker.collect("synthetic-lane", repo)


def test_replacing_receipt_and_result_together_after_collection_refuses(repo):
    """THE ANCHOR, in the scenario only the anchor can catch.

    Both documents are replaced with a self-consistent forged pair, in
    the DURABLE namespace, after collection -- so there is no worktree
    copy left to compare against and no output-hash guard in the way.
    They agree with each other perfectly. The anchor, sealed by `finish`
    before either could be touched, still disagrees.
    """
    manifest, written = _run_lane(repo)
    broker.finish("synthetic-lane", repo)
    collected = broker.collect("synthetic-lane", repo)
    durable = repo / collected["evidence"]["durable_root"]

    forged_receipt = _forged_receipt(written)
    forged_result = dict(written["result"],
                         receipt_digest=forged_receipt["digest"])
    (durable / laneresult.RECEIPT_BASENAME).write_text(
        json.dumps(forged_receipt, indent=2), encoding="utf-8", newline="\n")
    (durable / laneresult.RESULT_BASENAME).write_text(
        json.dumps(forged_result, indent=2), encoding="utf-8", newline="\n")

    # internally consistent, and each verifies on its own
    assert forged_result["receipt_digest"] == forged_receipt["digest"]
    assert C.verify_digest(forged_receipt) == forged_receipt["digest"]

    state = broker.read_state(manifest, repo)
    from factory.fidelity.identity import FidelityRefused
    with pytest.raises(FidelityRefused, match="TAMPERING"):
        K.validate_evidence_binding(
            written["certificate"], forged_receipt, forged_result,
            K.read_receipt_anchor(state), manifest=manifest)


def test_the_anchor_cannot_be_resealed_by_a_second_finish(repo):
    """Once finish has said which receipt a run produced, that is the
    answer. A rewritable anchor is not an anchor."""
    manifest, written = _run_lane(repo)
    broker.finish("synthetic-lane", repo)
    state = broker.read_state(manifest, repo)
    first = K.read_receipt_anchor(state)
    assert first == written["receipt"]["digest"]

    from factory.fidelity.identity import FidelityRefused
    with pytest.raises(FidelityRefused, match="already sealed"):
        K.seal_receipt_anchor(state, "0" * 64)


def test_finish_refuses_a_receipt_whose_hashes_disagree_with_the_files(repo):
    """The anchor is sealed only after finish re-hashes the outputs.

    A receipt is not believed about what it produced -- which is what
    makes the anchor independent rather than a restatement of the
    receipt.
    """
    manifest, written = _run_lane(repo)
    out = written["out"]
    lying = json.loads((out / laneresult.RECEIPT_BASENAME).read_text(
        encoding="utf-8"))
    key = manifest["output_namespace"] + "thing.txt"
    lying["artifact_byte_hashes"][key] = "0" * 64
    lying.pop("digest")
    lying = sealed.seal(lying)
    (out / laneresult.RECEIPT_BASENAME).write_text(
        json.dumps(lying, indent=2), encoding="utf-8", newline="\n")
    result = json.loads((out / laneresult.RESULT_BASENAME).read_text(
        encoding="utf-8"))
    result["receipt_digest"] = lying["digest"]
    (out / laneresult.RESULT_BASENAME).write_text(
        json.dumps(result, indent=2), encoding="utf-8", newline="\n")

    with pytest.raises(broker.BrokerError, match="disagree with what finish"):
        broker.finish("synthetic-lane", repo)


def test_a_v2_result_with_no_receipt_beside_it_refuses_at_finish(repo):
    manifest, written = _run_lane(repo)
    (written["out"] / laneresult.RECEIPT_BASENAME).unlink()
    with pytest.raises(broker.BrokerError, match="receipt"):
        broker.finish("synthetic-lane", repo)


def test_an_unmeasured_certificate_cannot_deliver_through_the_real_broker(
        repo):
    """The end-to-end form of the false green. The lane files DELIVERED
    and ADOPTABLE with an UNMEASURED certificate, and collection refuses
    rather than recording an adoptable disposition."""
    _run_lane(repo, outcome="DELIVERED", verdict=CERT.UNMEASURED)
    broker.finish("synthetic-lane", repo)
    with pytest.raises(broker.BrokerError, match="does not authorise"):
        broker.collect("synthetic-lane", repo)


# ---------------------------------------------------------------------
# BOUNDARY: legacy lanes are untouched
# ---------------------------------------------------------------------

def test_a_legacy_v1_lane_still_finishes_and_collects(repo):
    """BOUNDARY. 239 manifests and 41 pre-contract results exist; none of
    this may start refusing them."""
    manifest = _write_manifest(repo, "builds/_agents/synthetic-lane/")
    broker.prepare("synthetic-lane", repo)
    worktree = repo / manifest["worktree_path"]
    out = worktree / manifest["output_namespace"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "thing.txt").write_text("the artefact\n", encoding="utf-8",
                                   newline="\n")
    (out / "result.json").write_text(json.dumps({
        "schema_version": laneresult.SCHEMA_VERSION,
        "task_id": "synthetic-lane", "outcome": "DELIVERED",
        "headline": "a legacy lane filed a legacy result document",
        "produced": [{"path": manifest["output_namespace"] + "thing.txt",
                      "what": "one line of text"}],
        "tests": [], "assumptions": [],
        "deliberately_not_done": [], "open_for_the_lead": [], "blockers": [],
        "approves": "nothing", "rights": "no rights dimension"}, indent=2),
        encoding="utf-8", newline="\n")
    _git(worktree, "add", "-A")
    _git(worktree, "commit", "-qm", "legacy lane", "--allow-empty")

    completion = broker.finish("synthetic-lane", repo)
    assert completion["lane_result"] == laneresult.SCHEMA_VERSION
    collected = broker.collect("synthetic-lane", repo)
    assert collected["durable"]
    assert collected["evidence"]["state"] == "LEGACY_OR_ABSENT"
    state = broker.read_state(manifest, repo)
    assert K.read_receipt_anchor(state) is None, (
        "a legacy lane must not acquire an anchor it never sealed")
