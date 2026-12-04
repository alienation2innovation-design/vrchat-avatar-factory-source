"""The recovery manifest classifies by record, never by inference.

Every test here is a shape that WOULD have produced a wrong answer: a
REPORTED verdict read as an approval, a frozen PASS that came from an
argparse default, a human-test result read as a visual verdict, a
superseded row still deciding, a directory name standing in for a
sidecar. A positive-only suite would pass just as happily against a
classifier that believes everything it reads.
"""
from __future__ import annotations

from factory.avatar import recovery
from tools.af import recovery_manifest


def test_classes_are_exactly_the_four_gary_named():
    assert recovery.CLASSES == ("APPROVED_VISUAL", "REJECTED_VISUAL",
                                "MEASUREMENT_ONLY", "UNKNOWN_REQUIRES_REVIEW")


def test_a_verified_chronicle_visual_pass_is_the_only_route_to_approved():
    records = [{"source": "chronicle", "status": "VERIFIED",
                "verdict": "VISUAL_PASS MASTER", "actor_type": "gary",
                "gate": "GATE-LB-VR1-VISUAL"}]
    assert recovery.classify_subject(records) == "APPROVED_VISUAL"


def test_a_reported_visual_pass_is_not_an_approval():
    """chronicle/lord-z seqs 14-17 are REPORTED / OPERATOR_STATEMENT and
    say so themselves: the console ceremony has NOT been held."""
    records = [{"source": "chronicle", "status": "REPORTED",
                "verdict": "VISUAL_PASS MASTER", "actor_type": "gary"}]
    assert recovery.classify_subject(records) == "UNKNOWN_REQUIRES_REVIEW"


def test_a_verified_pass_from_a_non_gary_actor_is_not_an_approval():
    records = [{"source": "chronicle", "status": "VERIFIED",
                "verdict": "VISUAL_PASS MASTER", "actor_type": "lead"}]
    assert recovery.classify_subject(records) == "UNKNOWN_REQUIRES_REVIEW"


def test_a_frozen_pass_with_no_chronicle_backing_is_unknown():
    """tools/lb_freeze.py once defaulted --verdict PASS --approved-by
    "Gary Barrios / human visual gate", so a FROZEN.json gate block is
    not evidence that a human was ever shown anything."""
    records = [{"source": "frozen", "gate": "GATE-LB-PC1-VISUAL",
                "verdict": "PASS",
                "approved_by": "Gary Barrios / human visual gate"}]
    assert recovery.classify_subject(records) == "UNKNOWN_REQUIRES_REVIEW"


def test_a_human_test_pass_is_measurement_only_not_a_visual_approval():
    """chronicle/lord-z seq 10 is a PASS on worn BEHAVIOUR.

    MEASURED, and it corrects an earlier belief: every human_test_result
    in this repository is status REPORTED with actor_type "lead", and the
    human who wore it is named in ledger_fields.recorded_by. Requiring
    VERIFIED here would leave MEASUREMENT_ONLY permanently empty and hide
    that Gary physically wore the hands.
    """
    records = [{"source": "chronicle", "status": "REPORTED",
                "actor_type": "lead", "event_type": "human_test_result",
                "human_test_result": "PASS", "human_test_feature": "hands",
                "recorded_by": "Gary"}]
    assert recovery.classify_subject(records) == "MEASUREMENT_ONLY"


def test_a_human_test_pass_recorded_by_a_process_is_not_a_measurement():
    records = [{"source": "chronicle", "status": "REPORTED",
                "actor_type": "lead", "event_type": "human_test_result",
                "human_test_result": "PASS", "human_test_feature": "hands",
                "recorded_by": "lead"}]
    assert recovery.classify_subject(records) == "UNKNOWN_REQUIRES_REVIEW"


def test_a_superseded_record_does_not_decide_anything():
    """seq 11 is superseded by seq 13, which says verbatim that it must
    not be read as a hands verdict."""
    records = [{"source": "chronicle", "status": "REPORTED",
                "event_type": "human_test_result", "human_test_result": "FAIL",
                "human_test_feature": "hands", "recorded_by": "Gary Barrios",
                "superseded_by": "a later event supersedes ledger row #2"}]
    assert recovery.classify_subject(records) == "UNKNOWN_REQUIRES_REVIEW"


def test_a_ledger_row_supersession_is_resolved_to_the_event_it_means():
    """Chronicle.superseded_ids() honours edges between EVENT IDs.

    Seq 13 supersedes `af-parity-ledger/1#2` -- a LEDGER ROW -- and the
    row it means is seq 11, whose ledger_sequence is 2. Nothing in the
    chronicle reader resolves that, so without this the withdrawn hands
    FAIL reads as live, which is exactly what seq 13 says in capitals it
    must not.
    """
    events = [{"seq": 11, "ledger_sequence": 2},
              {"seq": 13, "supersedes": "af-parity-ledger/1#2"}]
    assert recovery._superseded_ledger_rows(events) == {2}


def test_a_supersedes_naming_an_event_id_is_not_a_ledger_row():
    events = [{"seq": 13, "supersedes": "0f0e5c2a-1111-2222-3333-444455556666"}]
    assert recovery._superseded_ledger_rows(events) == set()


def test_a_directory_name_is_not_a_verdict():
    """m2m3-cuff-replace-REJECTED-gate-dispute/ carries its disposition
    in the directory name only and holds no verdict JSON."""
    records = [{"source": "directory_name", "hint": "REJECTED"}]
    assert recovery.classify_subject(records) == "UNKNOWN_REQUIRES_REVIEW"


def test_an_explicit_rejection_sidecar_rejects():
    records = [{"source": "verdict_sidecar", "verdict": "REJECTED_VISUAL",
                "ruled_by": "Gary"}]
    assert recovery.classify_subject(records) == "REJECTED_VISUAL"


def test_a_rejection_outranks_an_approval_on_the_same_subject():
    records = [{"source": "chronicle", "status": "VERIFIED",
                "verdict": "VISUAL_PASS MASTER", "actor_type": "gary"},
               {"source": "verdict_sidecar", "verdict": "REJECTED_VISUAL",
                "ruled_by": "Gary"}]
    assert recovery.classify_subject(records) == "REJECTED_VISUAL"


def test_a_superseded_rejection_does_not_reject():
    records = [{"source": "verdict_sidecar", "verdict": "REJECTED_VISUAL",
                "superseded_by": "a later ruling"}]
    assert recovery.classify_subject(records) == "UNKNOWN_REQUIRES_REVIEW"


def test_no_records_at_all_is_unknown_not_approved():
    assert recovery.classify_subject([]) == "UNKNOWN_REQUIRES_REVIEW"


# --- the manifest built against the real repository -------------------

def test_absences_are_stated_not_inferred():
    manifest = recovery_manifest.manifest()
    absences = " ".join(manifest["absences"])
    assert "no VERIFIED APPROVE_VISUAL" in absences
    assert "no accepted component directory" in absences
    assert manifest["counts"]["APPROVED_VISUAL"] == 1


def test_the_one_approval_is_the_masters_source_glb():
    """GATE-LB-VR1-VISUAL binds the GLB's bytes, not the .blend's."""
    manifest = recovery_manifest.manifest()
    approved = [s for s in manifest["subjects"]
                if s["classification"] == "APPROVED_VISUAL"]
    assert len(approved) == 1
    assert approved[0]["sha256"] == recovery_manifest.LORD_Z_SOURCES.approved_source_sha256


def test_the_master_blend_says_why_it_is_not_approved():
    """Gary's spec names the .blend as appearance authority and the
    VERIFIED verdict is on the GLB it was built from. Different bytes
    cannot inherit a verdict, but the row must explain itself rather
    than reading as an unexamined unknown."""
    manifest = recovery_manifest.manifest()
    rows = [s for s in manifest["subjects"]
            if s["sha256"] == recovery_manifest.LORD_Z_SOURCES.derived_artifact_sha256]
    assert len(rows) == 1
    assert rows[0]["classification"] == "UNKNOWN_REQUIRES_REVIEW"
    assert rows[0]["derived_from"]["sha256"] == recovery_manifest.LORD_Z_SOURCES.approved_source_sha256
    assert "derived from it" in rows[0]["why"]


def test_the_worn_candidate_is_measurement_only_not_approved():
    manifest = recovery_manifest.manifest()
    rows = [s for s in manifest["subjects"]
            if s["sha256"].startswith("7f33522a3c39")]
    assert len(rows) == 1
    assert rows[0]["classification"] == "MEASUREMENT_ONLY"


def test_the_withdrawn_hands_fail_is_marked_superseded():
    manifest = recovery_manifest.manifest()
    rows = [s for s in manifest["subjects"]
            if s["sha256"].startswith("7f33522a3c39")]
    fails = [r for r in rows[0]["records"]
             if r.get("human_test_result") == "FAIL"
             and r.get("human_test_feature") == "hands"]
    assert fails and all(r.get("superseded_by") for r in fails)


def test_every_subject_carries_a_digest_or_says_it_has_none():
    manifest = recovery_manifest.manifest()
    for subject in manifest["subjects"]:
        assert "sha256" in subject
        assert subject["classification"] in recovery.CLASSES
        assert subject["why"]


def test_the_manifest_approves_nothing():
    manifest = recovery_manifest.manifest()
    assert manifest["approves"] == "NOTHING."


def test_committed_manifest_matches_the_generator_byte_for_byte():
    committed = (recovery.REPO_ROOT / recovery_manifest.JSON_PATH)
    assert committed.read_text(encoding="utf-8") == recovery_manifest.render(), (
        "docs/r14/evidence/recovery/manifest.json has drifted from "
        "tools/af/recovery_manifest.py. Regenerate with "
        "`python -m tools.af.recovery_manifest --write`.")


def test_the_manifest_is_written_with_lf():
    raw = (recovery.REPO_ROOT / recovery_manifest.JSON_PATH).read_bytes()
    assert b"\r\n" not in raw
