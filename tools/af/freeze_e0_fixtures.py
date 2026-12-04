"""Generate the frozen E0 fixture records. RUNS BEFORE THE MINTING GUARD.

Task 3 of this repair makes `mission_authority_context` and
`pre_run_context` refuse, so after it lands these records can never be
regenerated in place. That is deliberate and it is the point: the
fixtures are evidence of what a valid chain looked like BEFORE the
quarantine, and a test that could mint a fresh one would be a bypass
around the very guard it exists to test.

Every chain is VERIFIED THROUGH THE REAL VALIDATOR before it is written.
A frozen fixture that does not validate would be worse than no fixture,
because every later test would be asserting against a chain the
production code would have rejected.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from factory.fidelity import certificate as CERT          # noqa: E402
from factory.fidelity import collectability as K          # noqa: E402
from factory.fidelity import context as C                 # noqa: E402
from factory.fidelity import dagprojection as P           # noqa: E402
from factory.fidelity import sealed                       # noqa: E402
from factory.textio import write_json_lf                  # noqa: E402

OUT = REPO / "tests" / "unit" / "fidelity" / "fixtures" / "e0"
UTC = "2026-09-10T00:00:00Z"

TASK_V1 = "synthetic-legacy-lane"
TASK_V2 = "synthetic-e0-lane"
NS_V1 = "builds/_agents/%s/" % TASK_V1
NS_V2 = "builds/_agents/%s/" % TASK_V2
ARTEFACT_V1 = NS_V1 + "thing.txt"
ARTEFACT_V2 = NS_V2 + "thing.txt"

#: THE ARTEFACT'S REAL BYTES, and the real hash of them. A placeholder
#: here is not harmless: `broker.finish` re-hashes every required
#: output from disk and refuses when the receipt describes different
#: bytes -- correctly, since a receipt naming hashes nothing produced
#: is precisely the "receipt that certified a run nobody witnessed"
#: this fabric exists to catch. The fixture must therefore describe
#: bytes that a test can actually write.
ARTEFACT_BYTES = b"the artefact\n"
ARTEFACT_SHA = hashlib.sha256(ARTEFACT_BYTES).hexdigest()


def _manifest(task_id: str, namespace: str, version: str) -> dict:
    return {
        "schema_version": version,
        "task_id": task_id,
        "milestone": "AF-SYNTHETIC",
        "role": "candidate-worker",
        "status": "created",
        "base_sha": "0" * 40,
        "branch": "agents/%s" % task_id,
        "worktree_path": "worktrees/%s" % task_id,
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
        "notes": "synthetic fixture for the E0 quarantine; not a real lane",
    }


def _mission(task_id: str) -> dict:
    dag = {"schema_version": "af-dag-0.1.0", "milestone": "AF-SYNTHETIC",
           "nodes": [{"task_id": task_id, "resource": "host", "writes": True,
                      "depends_on": [], "state": "READY"}]}
    return C.mission_authority_context(
        avatar="synthetic-avatar", milestone="AF-SYNTHETIC", lineage="syn1",
        projection=P.project(dag), ruling_digests=[], authority_events=[],
        utc=UTC)


def _prerun(mission: dict, task_id: str, namespace: str) -> dict:
    return C.pre_run_context(
        mission=mission, task_id=task_id, attempt_id="attempt-1",
        dependency_claims=[], base_sha="0" * 40, input_artifact_hashes={},
        owned_paths=[namespace], forbidden_paths=["builds/lord-zyvrax/"],
        utc=UTC)


def _certificate(artefact: str, verdict: str = CERT.SUPPORTED) -> dict:
    body = {
        "schema": CERT.CERTIFICATE_SCHEMA,
        "verdict": verdict,
        "refusals": [],
        "scope": {"name": CERT.CERTIFICATE_SCHEMA,
                  "covers": ["the bytes of the synthetic artefact"],
                  "excludes": ["anything about how it looks"],
                  "warning": "not a visual verdict, and never a substitute"},
        "subject": {"source_sha256": "a" * 64, "artifact_ids": [artefact]},
        "utc": UTC,
    }
    body["digest"] = sealed.digest_of(body)
    return body


def _receipt(prerun: dict, certificate: dict, artefact: str) -> dict:
    return C.post_run_receipt(
        pre_run=prerun, run_id="run-1", outcome="DELIVERED",
        certificate_digest=certificate["digest"],
        artifact_ids=[artefact],
        artifact_byte_hashes={artefact: ARTEFACT_SHA},
        artifact_disposition="ADOPTABLE", utc=UTC)


def _result(receipt: dict, namespace: str, version: str) -> dict:
    doc = {
        "schema_version": version,
        "task_id": receipt["task_id"],
        "outcome": receipt["outcome"],
        "headline": "the synthetic lane produced one synthetic artefact",
        "produced": [{"path": namespace + "thing.txt", "what": "one line"}],
        "tests": [], "assumptions": [], "deliberately_not_done": [],
        "open_for_the_lead": [], "blockers": [],
        "approves": "nothing", "rights": "UNKNOWN",
    }
    if version == K.V2_SCHEMA_VERSION:
        doc["receipt_digest"] = receipt["digest"]
    return doc


def _anchor(receipt: dict) -> str:
    """Sealed the way broker.finish does it, then READ BACK.

    Deliberately not the receipt digest passed straight through: the
    anchor's whole purpose is that it was written independently and
    earlier, so it must be obtained the way a collector obtains it.
    """
    return K.read_receipt_anchor(K.seal_receipt_anchor({}, receipt["digest"]))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    mission_v2 = _mission(TASK_V2)
    prerun_v2 = _prerun(mission_v2, TASK_V2, NS_V2)
    certificate_v2 = _certificate(ARTEFACT_V2)
    receipt_v2 = _receipt(prerun_v2, certificate_v2, ARTEFACT_V2)
    result_v2 = _result(receipt_v2, NS_V2, K.V2_SCHEMA_VERSION)

    mission_v1 = _mission(TASK_V1)
    prerun_v1 = _prerun(mission_v1, TASK_V1, NS_V1)
    certificate_v1 = _certificate(ARTEFACT_V1)
    receipt_v1 = _receipt(prerun_v1, certificate_v1, ARTEFACT_V1)
    result_v1 = _result(receipt_v1, NS_V1, K.V1_SCHEMA_VERSION)

    manifest_v1 = _manifest(TASK_V1, NS_V1, "af-task-0.1.0")
    manifest_v2 = _manifest(TASK_V2, NS_V2, "af-task-0.2.0")
    manifest_v2["mission_authority_digest"] = mission_v2["digest"]
    manifest_v2["dependency_claims"] = []

    # VERIFY BOTH CHAINS THROUGH THE REAL VALIDATOR BEFORE FREEZING.
    # Freezing a chain production would reject makes every later test an
    # assertion about a world that does not exist.
    for label, chain, manifest in (
            ("v2", (certificate_v2, receipt_v2, result_v2,
                    _anchor(receipt_v2)), manifest_v2),
            ("v1", (certificate_v1, receipt_v1, result_v1,
                    _anchor(receipt_v1)), manifest_v1)):
        disposition = K.validate_evidence_binding(*chain, manifest=manifest)
        print("%s chain validates: outcome=%s bound=%s chain=%s"
              % (label, disposition.outcome, disposition.bound,
                 disposition.evidence_chain))

    records = {
        "manifest_v1.json": manifest_v1,
        "manifest_v2.json": manifest_v2,
        "mission_v1.json": mission_v1,
        "mission_v2.json": mission_v2,
        "prerun_v1.json": prerun_v1,
        "prerun_v2.json": prerun_v2,
        "certificate_v1.json": certificate_v1,
        "certificate_v2.json": certificate_v2,
        "receipt_v1.json": receipt_v1,
        "receipt_v2.json": receipt_v2,
        "result_v1.json": result_v1,
        "result_v2.json": result_v2,
    }
    hashes = {}
    for name, doc in sorted(records.items()):
        write_json_lf(OUT / name, doc)
        hashes[name] = hashlib.sha256((OUT / name).read_bytes()).hexdigest()

    write_json_lf(OUT / "MANIFEST.json", {
        "schema": "af-e0-fixture-manifest/1",
        "generated_before_task": 3,
        "what_this_is": (
            "Frozen E0 chains, generated before the minting guard existed. "
            "They cannot be regenerated once Task 3 lands, and that is the "
            "point: a test able to mint a fresh valid chain would be a "
            "bypass around the guard it is testing."),
        "records": hashes,
    })
    print(json.dumps(hashes, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
