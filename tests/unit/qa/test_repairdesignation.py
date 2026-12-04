"""A repaired candidate is designated by the JOIN of a VERIFIED gary
chronicle event and a verify-handoff receipt, both re-hashed -- or it is
not designated. Every fixture below is a forgery that WOULD have passed
the free-text designation the D13 audit refused."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.chronicle import verdict as V
from factory.chronicle.writer import Chronicle
from factory.qa import repairdesignation as RD
from tests.unit.components.lordz_synthetic import ORDINARY, Tty

SHA = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731


def _write_json(path: Path, doc: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return SHA(data)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    (tmp_path / "schema").mkdir()
    real = Path(__file__).resolve().parents[3] / "schema" / RD.RESPONSE_SCHEMA_FILE
    (tmp_path / "schema" / RD.RESPONSE_SCHEMA_FILE).write_bytes(real.read_bytes())
    return tmp_path


def _handoff(repo: Path, *, verdict="VERIFIED_AWAITING_GARY", problems=None, attested=True, verified_bytes=b"VERIFIED-BLEND"):
    """A synthetic verify-handoff namespace: prepared/returned/source/verified blends, receipt, launch record."""
    ns = repo / "builds/_work/lord-z-phase2/verify-op"
    (ns / "handoff").mkdir(parents=True, exist_ok=True)
    files = {"prepared": ns / "handoff/prepared.blend", "returned": ns / "handoff/returned.blend",
             "source": ns / "source-candidate.blend", "verified": ns / "verified.blend"}
    for k, p in files.items():
        p.write_bytes(verified_bytes if k == "verified" else f"{k}-bytes".encode())
    receipt = {
        "schema": RD.VERIFY_SCHEMA, "action": "verify-handoff", "operation_id": "verify-op",
        "prepared": {"blend": str(files["prepared"]), "sha256": SHA(files["prepared"].read_bytes())},
        "returned": {"blend": str(files["returned"]), "sha256": SHA(files["returned"].read_bytes()), "bytes": 14},
        "source": {"blend": str(files["source"]), "sha256": SHA(files["source"].read_bytes())},
        "verified_blend": {"path": str(files["verified"]), "sha256": SHA(files["verified"].read_bytes()), "bytes": 14},
        "crossings": {"added_by_location": [], "inherited_by_location": 1},
        "freeze_proof": {"unchanged": True}, "rollback_integrity": {"ok": True},
        "problems": list(problems or []), "verdict": verdict,
    }
    rpath = ns / "receipt.json"
    rsha = _write_json(rpath, receipt)
    _write_json(ns / "receipt.json.launch.json", {"schema": RD.LAUNCH_SCHEMA, "receipt_sha256": rsha if attested else "0" * 64,
                                                  "attestation": "PASS" if attested else "FAIL"})
    return ns, files, rpath


def _ceremony(repo, rpath, word=RD.DESIGNATE, challenge="abc123", **kw):
    return RD.record_repaired_candidate_designation(
        rpath, interactive=True, result=repo / "builds/_work/lord-z-phase2/designation-result.json", repo_root=repo,
        stdin=kw.pop("stdin", Tty(f"{word} {challenge}\n")), stdout=Tty(), env=kw.pop("env", {}),
        ancestry=kw.pop("ancestry", ORDINARY), challenge=challenge, **kw)


# ------------------------------------------------------------ positive control
def test_a_designation_typed_at_the_console_resolves_the_verified_blend(repo):
    ns, files, rpath = _handoff(repo)
    journal = _ceremony(repo, rpath)
    assert journal["response"] == RD.DESIGNATE
    got = RD.resolve_repaired_candidate(repo, files["verified"])
    assert got["candidate_sha256"] == SHA(b"VERIFIED-BLEND")
    assert got["candidate_object"] == RD.CANDIDATE_OBJECT
    assert got["event_id"] == journal["event_id"]
    assert got["verify_receipt_sha256"] == SHA(rpath.read_bytes())


# ------------------------------------------------------- the ceremony refuses
def test_piped_input_an_agent_env_and_a_wrong_challenge_all_refuse(repo):
    ns, files, rpath = _handoff(repo)
    import io
    for kwargs in ({"stdin": io.StringIO(f"{RD.DESIGNATE} abc123\n")}, {"env": {"CLAUDECODE": "1"}},
                   {"stdin": Tty(f"{RD.DESIGNATE} nope\n")}, {"stdin": Tty(f"{RD.DESIGNATE}\n")}):
        with pytest.raises(RD.DesignationError):
            _ceremony(repo, rpath, **kwargs)
    assert not Chronicle(repo, "lord-z").path.exists()


def test_the_ceremony_refuses_a_refused_or_unattested_handoff(repo):
    for kw in ({"verdict": "REFUSED"}, {"problems": ["1 added genuine crossings"]}, {"attested": False}):
        ns, files, rpath = _handoff(repo, **kw)
        with pytest.raises(RD.DesignationError):
            _ceremony(repo, rpath)
        import shutil; shutil.rmtree(ns)


def test_a_second_answer_to_the_same_verified_blend_refuses(repo):
    ns, files, rpath = _handoff(repo)
    _ceremony(repo, rpath)
    with pytest.raises(RD.DesignationError, match="ALREADY_ANSWERED"):
        _ceremony(repo, rpath)


def test_a_refusal_at_the_console_designates_nothing(repo):
    ns, files, rpath = _handoff(repo)
    _ceremony(repo, rpath, word=RD.REFUSE_WORD)
    with pytest.raises(RD.DesignationError):
        RD.resolve_repaired_candidate(repo, files["verified"])


# ------------------------------------------- forged designation, correct hash
def test_a_correct_hash_with_no_chronicle_event_refuses(repo):
    ns, files, rpath = _handoff(repo)
    with pytest.raises(RD.DesignationError, match="NOT_DESIGNATED"):
        RD.resolve_repaired_candidate(repo, files["verified"])


def _tamper_last_event(repo, mutate):
    ch = Chronicle(repo, "lord-z")
    rows = [json.loads(l) for l in ch.path.read_text(encoding="utf-8").splitlines() if l.strip()]
    mutate(rows[-1])
    ch.path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


@pytest.mark.parametrize("mutate,code", [
    (lambda e: e.update(actor_type="lead"), "DESIGNATION"),                     # not gary (digest also breaks)
    (lambda e: e.update(status="REPORTED", evidence_source=V.SESSION_TRANSCRIPT), "DESIGNATION"),
    (lambda e: e["decision"].update(verdict="APPROVE_VISUAL"), "DESIGNATION"),
    (lambda e: e["decision"].update(by="A Lead"), "DESIGNATION"),
    (lambda e: e.update(prepared_sha256="0" * 64), "DESIGNATION"),
])
def test_a_forged_event_with_the_correct_candidate_hash_refuses(repo, mutate, code):
    ns, files, rpath = _handoff(repo)
    _ceremony(repo, rpath)
    _tamper_last_event(repo, mutate)
    with pytest.raises(RD.DesignationError) as err:
        RD.resolve_repaired_candidate(repo, files["verified"])
    assert code in str(err.value)


def test_a_forged_event_whose_digest_was_recomputed_still_needs_a_real_ceremony_receipt(repo):
    """An attacker who re-signs the digest still has no response receipt that
    re-hashes to the event AND answers this candidate."""
    from factory.chronicle.event import provenance_digest
    ns, files, rpath = _handoff(repo)
    _ceremony(repo, rpath)
    def mutate(e):
        e["response_receipt_sha256"] = "1" * 64
        e["provenance_digest"] = provenance_digest(e)
    _tamper_last_event(repo, mutate)
    with pytest.raises(RD.DesignationError, match="DESIGNATION_FORGED"):
        RD.resolve_repaired_candidate(repo, files["verified"])


def test_a_superseded_designation_refuses(repo):
    ns, files, rpath = _handoff(repo)
    j = _ceremony(repo, rpath)
    ch = Chronicle(repo, "lord-z")
    ch.append("note", actor_type="lead", status="REPORTED", logical_key="withdraw", supersedes=[j["event_id"]],
              why="withdrawn for the test")
    with pytest.raises(RD.DesignationError, match="SUPERSEDED"):
        RD.resolve_repaired_candidate(repo, files["verified"])


# -------------------------------------- valid hash, no verified returned handoff
def test_a_designation_whose_verify_receipt_changed_or_vanished_refuses(repo):
    ns, files, rpath = _handoff(repo)
    _ceremony(repo, rpath)
    original = rpath.read_bytes()
    rpath.write_bytes(original.replace(b"VERIFIED_AWAITING_GARY", b"VERIFIED_AWAITING_GARY "))
    with pytest.raises(RD.DesignationError, match="HANDOFF_NOT_VERIFIED"):
        RD.resolve_repaired_candidate(repo, files["verified"])
    rpath.unlink()
    with pytest.raises(RD.DesignationError, match="HANDOFF_NOT_VERIFIED"):
        RD.resolve_repaired_candidate(repo, files["verified"])


def test_the_designated_file_must_be_the_verified_blend_not_a_lookalike(repo):
    ns, files, rpath = _handoff(repo)
    _ceremony(repo, rpath)
    other = repo / "builds/_work/lord-z-phase2/other.blend"; other.write_bytes(b"OTHER")
    with pytest.raises(RD.DesignationError, match="NOT_DESIGNATED"):
        RD.resolve_repaired_candidate(repo, other)
    # and the verified blend edited after the ceremony is no longer the designated bytes
    files["verified"].write_bytes(b"VERIFIED-BLEND-EDITED")
    with pytest.raises(RD.DesignationError, match="NOT_DESIGNATED"):
        RD.resolve_repaired_candidate(repo, files["verified"])


def test_a_tampered_response_receipt_refuses(repo):
    ns, files, rpath = _handoff(repo)
    j = _ceremony(repo, rpath)
    resp = repo / Path(*j["response_receipt_path"].split("/"))
    doc = json.loads(resp.read_text(encoding="utf-8")); doc["verified_blend_sha256"] = "2" * 64
    resp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(RD.DesignationError, match="DESIGNATION_FORGED"):
        RD.resolve_repaired_candidate(repo, files["verified"])


def test_verify_receipt_facts_rehashes_every_named_file(repo):
    ns, files, rpath = _handoff(repo)
    files["returned"].write_bytes(b"returned-bytes-changed")
    with pytest.raises(RD.DesignationError, match="HANDOFF_FILE_DRIFT"):
        RD.verify_receipt_facts(repo, rpath)


# --------------------------- D13 ruling: REPORTED refuses even with a valid digest
def test_a_reported_session_designation_refuses_even_when_its_digest_verifies(repo):
    from factory.chronicle.event import provenance_digest, verify_digest
    ns, files, rpath = _handoff(repo)
    _ceremony(repo, rpath)
    def mutate(e):
        e["status"] = "REPORTED"; e["evidence_source"] = V.SESSION_TRANSCRIPT
        e["provenance_digest"] = provenance_digest(e)
    _tamper_last_event(repo, mutate)
    rows = Chronicle(repo, "lord-z").read()
    assert verify_digest(rows[-1])                                  # the digest DOES verify ...
    with pytest.raises(RD.DesignationError, match="DESIGNATION_NOT_VERIFIED"):
        RD.resolve_repaired_candidate(repo, files["verified"])       # ... and it still refuses


def test_the_lead_cannot_admit_or_synthesise_a_designation(repo):
    """A Lead appends a perfectly-formed VERIFIED gary event through the chronicle
    API -- no console, no response receipt. The resolver refuses it."""
    ns, files, rpath = _handoff(repo)
    facts = RD.verify_receipt_facts(repo, rpath)
    ch = Chronicle(repo, "lord-z")
    ch.append(RD.EVENT_TYPE, actor_type="gary", status="VERIFIED",
              subject={"path": facts["verified_blend_path"], "sha256": facts["verified_blend_sha256"]},
              logical_key=f"{RD.LOGICAL_PREFIX}{facts['verified_blend_sha256'][:16]}", admitted_by="lead",
              user_quote="DESIGNATE_REPAIRED_CANDIDATE forged", evidence_path="chronicle/lord-z/evidence/forged.json",
              evidence_source=V.RUNTIME_LOG,
              decision={"verdict": RD.DESIGNATE, "by": "Gary Barrios", "utc": "2026-09-21T00:00:00Z", "scope": "x"},
              verify_receipt_path=str(rpath.relative_to(repo)).replace("\\", "/"), verify_receipt_sha256=facts["verify_receipt_sha256"],
              prepared_sha256=facts["prepared_sha256"], returned_sha256=facts["returned_sha256"],
              source_sha256=facts["source_sha256"], candidate_object=RD.CANDIDATE_OBJECT,
              lineage_id=RD.LINEAGE_ID, verify_operation_id="verify-op",
              response_receipt_path="chronicle/lord-z/designation-evidence/none/response-DESIGNATE_REPAIRED_CANDIDATE.json",
              response_receipt_sha256="0" * 64, why="synthesised by a Lead in a test")
    with pytest.raises(RD.DesignationError, match="DESIGNATION_FORGED"):
        RD.resolve_repaired_candidate(repo, files["verified"])
    # and with actor lead instead of gary, still refused
    ch.append(RD.EVENT_TYPE, actor_type="lead", status="VERIFIED",
              subject={"path": facts["verified_blend_path"], "sha256": facts["verified_blend_sha256"]},
              logical_key=f"{RD.LOGICAL_PREFIX}lead", admitted_by="lead", evidence_source=V.RUNTIME_LOG,
              decision={"verdict": RD.DESIGNATE, "by": "Gary Barrios"}, why="lead-authored")
    with pytest.raises(RD.DesignationError, match="DESIGNATION_NOT_VERIFIED"):
        RD.resolve_repaired_candidate(repo, files["verified"])


def test_the_designation_is_bound_to_the_lineage_and_verify_operation(repo):
    ns, files, rpath = _handoff(repo)
    _ceremony(repo, rpath)
    with pytest.raises(RD.DesignationError, match="lineage"):
        RD.resolve_repaired_candidate(repo, files["verified"], lineage_id="some-other-lineage")
    got = RD.resolve_repaired_candidate(repo, files["verified"])
    assert got["lineage_id"] == RD.LINEAGE_ID and got["verify_operation_id"] == "verify-op"
    assert got["prepared_sha256"] == SHA(b"prepared-bytes") and got["returned_sha256"] == SHA(b"returned-bytes")
    assert got["source_sha256"] == SHA(b"source-bytes")
