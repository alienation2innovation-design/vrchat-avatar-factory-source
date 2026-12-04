"""Region form checks at the REAL request path (Gary, 2026-11-15: enforce the abs and head process for every avatar and every body part; prove it catches the rejected forearm
before asking).

Every case builds a disposable avatar project, makes its internal review COMPLETE and CLEAN (so nothing but the check under test can hold it), and then writes a NEW
`visual_review_requested` event through the Chronicle writer that every real request goes through.  What is asserted is what happened: how many events exist afterwards.

Since the independent review of 2026-11-15 the SUBJECT of each case is the measured mesh itself (the bytes a reviewer is shown), because a check counts only when its inputs
are established as measurements of the geometry shown:

    forearm    the saved round-four target of Lord Z's left forearm (tests/fixtures/region_form/forearm_r4/, the target's own vertices): refused by what the SOFTWARE measures.
               Finding 1: the displayed arm kept fixed and a CLEAN arm's measurements bound to it: zero events, as a candidate and as a target's rendered geometry.
               A registered extraction tool's queue receipt is the only other tie; a receipt for another body part, another asset or an unregistered step is no tie.
    coverage   finding 2: an elbow the anatomy enumerates (no surface declaration) is held; a scope nothing declares is held; a declared garment owes nothing.
    torso      the flattened-abdomen control (tests/fixtures/torso/c-flat-001/) is refused; the accepted torso (runtime artifact, skipped when absent) is admitted.
    head       a jaw-open shape that moves both lips is refused; finding 4: invalid jaw data is UNMEASURED and held, never clean.
    recipe     finding 3: a writer job that will run an unqualified recipe does not start although another recipe of the part is demonstrated; a proposed target whose only
               recipe still lists a missing reference is not offered.

A check result is never read from a stored verdict: each status call recomputes it from the bound files (or returns the same computation from the content-addressed cache)."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import diagnostic_envelope as DE
from factory.avatar import reference_package as RP
from factory.avatar import region_mechanics as RM
from factory.avatar import writer_gate as WG
from factory.generation import part_scan as PS
from factory.qa import approval_readiness as AR
from factory.qa import region_form as RF
from tests.unit.avatar import reference_fixtures as RFX
from tests.unit.generation import test_part_scan as TPS
from tests.unit.qa.test_approval_readiness import evidence

REPO = Path(__file__).resolve().parents[3]
R4 = REPO / "tests/fixtures/region_form/forearm_r4"
FLAT = REPO / "tests/fixtures/torso/c-flat-001"
GOOD_TORSO = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/torso-back-pelvis/jobs/v2-c007-blend")
SUBJECT = {"kind": "subject"}


def sha(p):
    return RF._sha(p)


def project(repo, product, scopes, monkeypatch):
    """a disposable avatar: the real contracts, its own anatomy contract and its own declared surface scopes; no generated source (so the intake owes it no scan)"""
    for rel in (PS.CONTRACT, RP.CONTRACT, RF.CONTRACT, RM.CONTRACT):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, repo / rel)
    (repo / "contracts/anatomy").mkdir(parents=True, exist_ok=True)
    doc = TPS.anatomy_doc()
    doc["avatar_id"] = product
    (repo / "contracts/anatomy" / (product + ".json")).write_text(json.dumps(doc), encoding="utf-8")
    proj = repo / "avatar-projects" / product
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "PROJECT.json").write_text(json.dumps({"avatar_id": product, "surface_scopes": [{"region": r, "region_type": t, "declared_by": "fixture", "why": "test"} for r, t in scopes]}), encoding="utf-8")
    monkeypatch.setattr(PS, "builds_root", lambda r: Path(r) / "builds")


def bind(repo, product, scope, subject_sha, check, files, measured_from=SUBJECT):
    """the form evidence of one subject: copies of the measured files inside the project, bound by sha256, with HOW they relate to the geometry shown (None = a statement only)"""
    d = RF.evidence_path(repo, product, scope, subject_sha).parent
    d.mkdir(parents=True, exist_ok=True)
    refs = {}
    for name, src in files.items():
        dst = d / ("%s-%s%s" % (subject_sha[:8], name, Path(src).suffix))
        shutil.copyfile(src, dst)
        refs[name] = {"path": dst.relative_to(repo).as_posix(), "sha256": sha(dst)}
    row = {"inputs": refs, **({"measured_from": measured_from} if measured_from else {})}
    RF.evidence_path(repo, product, scope, subject_sha).write_text(json.dumps({
        "schema": RF.SCHEMA, "product_id": product, "scope": scope, "subject_sha256": subject_sha, "join": "fixture: measured data exported from this subject",
        "checks": {check: row}}), encoding="utf-8")
    return refs


def events(repo, product):
    p = repo / "chronicle" / product / "events.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def request(repo, product, subject_sha, scope, rid, **more):
    """a NEW approval request (its own key) through the Chronicle writer; returns (events added, refusal text or None)"""
    from factory.chronicle.event import ChronicleError
    from factory.chronicle.writer import Chronicle
    before = len(events(repo, product))
    try:
        Chronicle(repo, product).append("visual_review_requested", actor_type="lead", status="REPORTED", subject={"path": "subject", "sha256": subject_sha}, component_id=scope, admitted_by="lead",
                                        logical_key=rid, **more)
        why = None
    except ChronicleError as exc:
        why = str(exc)
    return len(events(repo, product)) - before, why


def reviewed(repo, product, scope, name="subject.blend", mesh=None, **kw):
    """a subject whose internal review is complete and clean: on its own it is READY_FOR_GARY.  `mesh`: the subject IS this mesh file (the bytes shown); otherwise an opaque file."""
    subject = repo / "assets" / product / (Path(mesh).name if mesh else name)
    subject.parent.mkdir(parents=True, exist_ok=True)
    if mesh:
        shutil.copyfile(mesh, subject)
    else:
        subject.write_bytes(("candidate of %s %s %s" % (product, scope, name)).encode())
    s, _, _ = evidence(repo, product, scope, subject=subject, **kw)
    return s


def limb_files(tmp, ridges=False, side="Right"):
    """a smooth tapered synthetic limb (the part scanner's own fixture figure) with its true joints"""
    P, F, UV, image, truth = TPS.figure(ridges=ridges)
    g = tmp / ("limb-%s-%s.npz" % (side, ridges))
    np.savez(g, P=P, F=F)
    t = truth[side]
    lm = tmp / ("limb-%s.json" % side)
    lm.write_text(json.dumps({"elbow": [float(v) for v in t["elbow"]], "wrist": [float(v) for v in t["wrist"]]}), encoding="utf-8")
    return {"geometry": g, "landmarks": lm}


def limb_subject(repo, product, scope, files, **kw):
    """the limb mesh itself as the reviewed subject, with its own measurements bound"""
    s = reviewed(repo, product, scope, mesh=files["geometry"], **kw)
    bind(repo, product, scope, s, "limb_form", files)
    return s


R4_FILES = {"geometry": R4 / "round_four_target_arm.npz", "landmarks": R4 / "landmarks.json"}
found = lambda st: {f["finding"]: f for c in st["form_checks"]["checks"] for f in c["findings"]}  # noqa: E731


# ---------------------------------------------------------------------------------------------------------------------------------------- 1. the rejected forearm
def test_the_saved_round_four_forearm_target_is_refused_by_what_the_software_measures_with_clean_reviews_and_no_recorded_rejection(tmp_path, monkeypatch):
    project(tmp_path, "avatar-a", [("forearm-left", "limb_segment")], monkeypatch)
    s = limb_subject(tmp_path, "avatar-a", "forearm-left", R4_FILES)
    assert s == sha(R4_FILES["geometry"])                                                                                       # the reviewed bytes ARE the rejected mesh
    assert not (tmp_path / "avatar-projects/avatar-a/reference-package").exists()                                               # no ruling, no rejected example, no reviewer note in this project
    st = AR.status(tmp_path, "avatar-a", s, "forearm-left")
    assert st["state"] == "REWORK_REQUIRED" and st["approval_request_allowed"] is False
    f = found(st)
    assert f["taper_rewidening"]["state"] == "PRESENT" and f["taper_rewidening"]["detected_by"].startswith("software")
    assert "narrows to" in f["taper_rewidening"]["reading"] and "widens again" in f["taper_rewidening"]["reading"]             # the swelling above a waist
    m = f["taper_rewidening"]["measured"]["depth"]
    assert 0.6 <= m["narrowest_before_at"] <= 0.7 and 0.75 <= m["rewidened_at"] <= 0.85                                          # where the reviewers saw it: waist about 0.6, wider again about 0.74 to 0.8
    assert f["oblique_ridges"]["state"] == "UNRESOLVED" and "strands" in f["oblique_ridges"]["reading"]                        # strands the scanner cannot clear: held for the views
    assert st["form_checks"]["checks"][0]["relationship_to_shown_geometry"] == "ESTABLISHED (subject)"
    assert any(p.startswith("REWORK: form check limb_form (software, from the geometry shown)") for p in st["problems"])
    added, why = request(tmp_path, "avatar-a", s, "forearm-left", "r4-1")
    assert added == 0 and "swelling above a waist" in why and "strands" in why
    added, why = request(tmp_path, "avatar-a", s, "forearm-left", "r4-2")                                                       # asking again writes nothing either
    assert added == 0 and events(tmp_path, "avatar-a") == []


def test_finding_1_the_displayed_arm_kept_fixed_with_a_clean_arms_measurements_bound_to_it_writes_no_request(tmp_path, monkeypatch):
    """Codex 2026-11-15: subject, renders, reviews, product and scope fixed; only the form evidence rebound to a clean different mesh went READY_FOR_GARY and wrote an event."""
    project(tmp_path, "avatar-a", [("forearm-left", "limb_segment")], monkeypatch)
    s = limb_subject(tmp_path, "avatar-a", "forearm-left", R4_FILES)
    assert AR.status(tmp_path, "avatar-a", s, "forearm-left")["state"] == "REWORK_REQUIRED"
    clean = limb_files(tmp_path, side="Left")
    for label, how in (("claims-subject", SUBJECT), ("statement-only", None)):
        bind(tmp_path, "avatar-a", "forearm-left", s, "limb_form", clean, measured_from=how)                                    # the swap: the same displayed arm, a clean arm's files
        st = AR.status(tmp_path, "avatar-a", s, "forearm-left")
        assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and st["approval_request_allowed"] is False, label
        assert any(p.startswith("FORM CHECK NOT VERIFIED (limb_form)") for p in st["problems"]) and st["form_checks"]["rework"] == []
        c = st["form_checks"]["checks"][0]                                                                                      # what the clean files read is reported with its label; it clears nothing
        assert c["relationship_to_shown_geometry"].startswith("NOT ESTABLISHED") and all(f["state"] == "ABSENT" and "NOT established" in f["detected_by"] for f in c["findings"])
        added, why = request(tmp_path, "avatar-a", s, "forearm-left", "swap-" + label)
        assert added == 0 and "FORM CHECK NOT VERIFIED" in why, label
    assert events(tmp_path, "avatar-a") == []
    bind(tmp_path, "avatar-a", "forearm-left", s, "limb_form", R4_FILES)                                                        # its own measurements back: the software finding returns
    assert AR.status(tmp_path, "avatar-a", s, "forearm-left")["state"] == "REWORK_REQUIRED"


def test_finding_1_a_target_is_measured_on_the_geometry_its_manifest_renders_and_another_mesh_cannot_clear_it(tmp_path, monkeypatch):
    project(tmp_path, "avatar-a", [("forearm-left", "limb_segment")], monkeypatch)
    surface = tmp_path / "r4-surface.npz"
    shutil.copyfile(R4_FILES["geometry"], surface)

    def use_surface(manifest, fit):
        manifest["rendered_subject"] = {"path": str(surface), "sha256": sha(surface)}
        fit["target_sha256"] = sha(surface)
    s, _, _ = evidence(tmp_path, "avatar-a", "forearm-left", purpose="shape_target", kind="target", rendered_subject=surface, mutate_fit=use_surface, declare_type="limb_segment")
    q = dict(purpose="shape_target", subject_kind="target")
    bind(tmp_path, "avatar-a", "forearm-left", s, "limb_form", R4_FILES)
    st = AR.status(tmp_path, "avatar-a", s, "forearm-left", **q)
    assert st["state"] == "REWORK_REQUIRED" and st["form_checks"]["shown_geometry"]["sha256"] == sha(surface) != s            # the manifest is a wrapper: the rendered geometry is what is measured
    assert found(st)["taper_rewidening"]["state"] == "PRESENT"
    assert request(tmp_path, "avatar-a", s, "forearm-left", "t-own", review_purpose="shape_target", subject_kind="target")[0] == 0
    bind(tmp_path, "avatar-a", "forearm-left", s, "limb_form", limb_files(tmp_path, side="Left"))                               # the swap
    st = AR.status(tmp_path, "avatar-a", s, "forearm-left", **q)
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and any(p.startswith("FORM CHECK NOT VERIFIED (limb_form)") for p in st["problems"])
    added, why = request(tmp_path, "avatar-a", s, "forearm-left", "t-swap", review_purpose="shape_target", subject_kind="target")
    assert added == 0 and "FORM CHECK NOT VERIFIED" in why and events(tmp_path, "avatar-a") == []


def _extraction(repo, product, scope, opened_sha, files, *, region=None, step_registered=True, outputs=None):
    """a registered extraction tool in THIS repository's contract and the session queue's receipt of one run of it (written by the queue's own function, as a session does)"""
    tool = repo / "tools/extract/export_region.py"
    tool.parent.mkdir(parents=True, exist_ok=True)
    tool.write_text("# fixture extraction step: exports the opened asset's region as .npz and its landmarks\n", encoding="utf-8")
    c = json.loads((repo / RF.CONTRACT).read_text(encoding="utf-8"))
    c["extraction"]["tools"] = [{"path": "tools/extract/export_region.py", "what": "fixture"}] if step_registered else []
    (repo / RF.CONTRACT).write_text(json.dumps(c), encoding="utf-8")
    d = repo / "session"
    (d / "cmd").mkdir(parents=True, exist_ok=True)
    (d / "SUBJECT.json").write_text(json.dumps({"copy": {"path": "opened.blend", "sha256": opened_sha}}), encoding="utf-8")
    req = d / "cmd" / "1.json"
    env = {"product_id": product, "candidate_sha256": opened_sha, "region": region or scope, "operation": "target_development", "step_sha256": sha(tool),
           "outputs": [str(v) for v in (outputs or files).values()]}
    rc = DE.write_step_receipt(d, {"session": "s1"}, req, {"file": str(tool), "envelope": env})
    return {"kind": "extraction", "receipt": {"path": str(rc), "sha256": sha(rc)}}


def test_an_export_counts_only_with_a_registered_tools_queue_receipt_for_this_asset_and_this_body_part(tmp_path, monkeypatch):
    project(tmp_path, "avatar-b", [("forearm-right", "limb_segment")], monkeypatch)
    s = reviewed(tmp_path, "avatar-b", "forearm-right")                                                                         # an opaque subject (a .blend): not itself a readable mesh
    refs = bind(tmp_path, "avatar-b", "forearm-right", s, "limb_form", limb_files(tmp_path), measured_from=None)
    bound = {n: tmp_path / r["path"] for n, r in refs.items()}

    def state(mf):
        doc = json.loads(RF.evidence_path(tmp_path, "avatar-b", "forearm-right", s).read_text(encoding="utf-8"))
        doc["checks"]["limb_form"]["measured_from"] = mf
        RF.evidence_path(tmp_path, "avatar-b", "forearm-right", s).write_text(json.dumps(doc), encoding="utf-8")
        st = AR.status(tmp_path, "avatar-b", s, "forearm-right")
        return st["state"], " | ".join(st["problems"])
    assert state(None)[0] == "INTERNAL_REVIEW_REQUIRED"                                                                         # a sentence in `join` ties nothing
    assert "another asset was measured" in state(_extraction(tmp_path, "avatar-b", "forearm-right", "0" * 64, bound))[1]       # the session had ANOTHER asset open
    assert "for body part forearm-left, not forearm-right" in state(_extraction(tmp_path, "avatar-b", "forearm-right", s, bound, region="forearm-left"))[1]
    assert "not an extraction tool this repository registers" in state(_extraction(tmp_path, "avatar-b", "forearm-right", s, bound, step_registered=False))[1]
    other = limb_files(tmp_path, ridges=True)
    assert "are not outputs of that step" in state(_extraction(tmp_path, "avatar-b", "forearm-right", s, bound, outputs=other))[1]
    assert request(tmp_path, "avatar-b", s, "forearm-right", "x-0")[0] == 0
    ok = state(_extraction(tmp_path, "avatar-b", "forearm-right", s, bound))                                                    # the control: this asset, this part, a registered step, these outputs
    assert ok[0] == "READY_FOR_GARY", ok[1]
    assert request(tmp_path, "avatar-b", s, "forearm-right", "x-1") == (1, None)


def test_the_current_arm_passes_the_taper_check_and_is_refused_for_its_ridges_so_the_two_checks_are_separate(tmp_path, monkeypatch):
    project(tmp_path, "avatar-a", [("forearm-left", "limb_segment")], monkeypatch)
    s = limb_subject(tmp_path, "avatar-a", "forearm-left", {"geometry": R4 / "current_z4m_arm.npz", "landmarks": R4 / "landmarks.json"})
    st = AR.status(tmp_path, "avatar-a", s, "forearm-left")
    assert {k: v["state"] for k, v in found(st).items()} == {"taper_rewidening": "ABSENT", "oblique_ridges": "PRESENT"} and st["state"] == "REWORK_REQUIRED"
    assert request(tmp_path, "avatar-a", s, "forearm-left", "cur-1")[0] == 0


def test_controls_a_clean_limb_on_another_avatar_and_side_is_admitted_and_a_ridged_one_is_not(tmp_path, monkeypatch):
    project(tmp_path, "avatar-b", [("forearm-right", "limb_segment")], monkeypatch)
    clean = limb_subject(tmp_path, "avatar-b", "forearm-right", limb_files(tmp_path))
    st = AR.status(tmp_path, "avatar-b", clean, "forearm-right")
    assert st["state"] == "READY_FOR_GARY", st["problems"]
    assert {k: v["state"] for k, v in found(st).items()} == {"taper_rewidening": "ABSENT", "oblique_ridges": "ABSENT"}
    assert request(tmp_path, "avatar-b", clean, "forearm-right", "ok-1") == (1, None)
    ridged = limb_subject(tmp_path, "avatar-b", "forearm-right", limb_files(tmp_path, ridges=True))                             # the same avatar and scope, a ridged limb as the subject
    st = AR.status(tmp_path, "avatar-b", ridged, "forearm-right")
    assert st["state"] == "REWORK_REQUIRED" and any("oblique ridges" in p for p in st["problems"])
    added, why = request(tmp_path, "avatar-b", ridged, "forearm-right", "ok-2")
    assert added == 0 and "oblique ridges" in why and len(events(tmp_path, "avatar-b")) == 1


# ---------------------------------------------------------------------------------------------------------------------------------------- 2. which parts owe what
def test_finding_2_an_elbow_the_anatomy_enumerates_is_held_although_no_surface_declaration_names_it(tmp_path, monkeypatch):
    """Codex 2026-11-15: the fixture's own anatomy enumerated elbow-left; with no duplicate surface declaration its appearance request wrote one event with no form finding."""
    project(tmp_path, "avatar-a", [("forearm-left", "limb_segment")], monkeypatch)
    assert "elbow-left" in RM.required_regions(tmp_path, "avatar-a")
    s = reviewed(tmp_path, "avatar-a", "elbow-left")
    st = AR.status(tmp_path, "avatar-a", s, "elbow-left")
    fc = st["form_checks"]
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and fc["coverage"] == "COVERAGE_MISSING" and fc["region_type"] == "joint_region" and fc["declared_by"].startswith("anatomy contract")
    assert any(p.startswith("FORM COVERAGE MISSING: elbow-left is a joint_region of this avatar") and "its own applicable evidence is missing" in p for p in st["problems"])
    added, why = request(tmp_path, "avatar-a", s, "elbow-left", "elbow-1")
    assert added == 0 and "FORM COVERAGE MISSING" in why and events(tmp_path, "avatar-a") == []
    bind(tmp_path, "avatar-a", "elbow-left", s, "limb_form", limb_files(tmp_path))                                              # a check made for another kind of part is not borrowed
    assert AR.status(tmp_path, "avatar-a", s, "elbow-left")["state"] == "INTERNAL_REVIEW_REQUIRED"
    assert request(tmp_path, "avatar-a", s, "elbow-left", "elbow-2")[0] == 0


def test_a_declared_part_with_no_measured_data_and_a_scope_nothing_declares_are_held_and_a_declared_garment_owes_nothing(tmp_path, monkeypatch):
    project(tmp_path, "avatar-b", [("forearm-right", "limb_segment"), ("sash", "garment")], monkeypatch)
    s = reviewed(tmp_path, "avatar-b", "forearm-right")
    st = AR.status(tmp_path, "avatar-b", s, "forearm-right")
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and any(p.startswith("FORM CHECK NOT RUN (limb_form)") for p in st["problems"])
    added, why = request(tmp_path, "avatar-b", s, "forearm-right", "none-1")
    assert added == 0 and "FORM CHECK NOT RUN" in why
    nowhere = reviewed(tmp_path, "avatar-b", "mystery")                                                                         # nothing this avatar declares names it: which part it shows is unknown
    st = AR.status(tmp_path, "avatar-b", nowhere, "mystery")
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and st["form_checks"]["coverage"] == "COVERAGE_UNKNOWN"
    assert request(tmp_path, "avatar-b", nowhere, "mystery", "mystery-1")[0] == 0
    sash = reviewed(tmp_path, "avatar-b", "sash")                                                                               # the control: the avatar declares it, and it is not a body part
    st = AR.status(tmp_path, "avatar-b", sash, "sash")
    assert st["state"] == "READY_FOR_GARY" and st["form_checks"]["coverage"] == "NOT_APPLICABLE" and "not a body part" in st["form_checks"]["note"]
    assert request(tmp_path, "avatar-b", sash, "sash", "sash-1") == (1, None)
    assert RF.required(tmp_path, "avatar-b", "forearm-right", "motion")["coverage"] == "NOT_APPLICABLE"                        # a limb's motion request is judged by its mechanics evidence
    (tmp_path / "contracts/anatomy/avatar-b.json").write_text("{not json", encoding="utf-8")                                    # declarations that cannot be read: unknown, never none
    assert any("FORM COVERAGE UNKNOWN" in p for p in AR.status(tmp_path, "avatar-b", sash, "sash")["problems"])


def test_measured_data_that_changes_after_it_was_bound_or_belongs_to_another_subject_is_not_used(tmp_path, monkeypatch):
    project(tmp_path, "avatar-b", [("forearm-right", "limb_segment")], monkeypatch)
    files = limb_files(tmp_path)
    s = limb_subject(tmp_path, "avatar-b", "forearm-right", files)
    assert AR.status(tmp_path, "avatar-b", s, "forearm-right")["state"] == "READY_FOR_GARY"                                    # the control
    lm = tmp_path / json.loads(RF.evidence_path(tmp_path, "avatar-b", "forearm-right", s).read_text(encoding="utf-8"))["checks"]["limb_form"]["inputs"]["landmarks"]["path"]
    lm.write_bytes(lm.read_bytes() + b" ")
    st = AR.status(tmp_path, "avatar-b", s, "forearm-right")
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and any("no longer have the recorded bytes" in p for p in st["problems"])
    assert request(tmp_path, "avatar-b", s, "forearm-right", "chg-1")[0] == 0
    ev = RF.evidence_path(tmp_path, "avatar-b", "forearm-right", s)
    doc = json.loads(ev.read_text(encoding="utf-8"))
    doc["subject_sha256"] = "0" * 64                                                                                             # evidence written for another subject
    ev.write_text(json.dumps(doc), encoding="utf-8")
    assert any("cannot be read as" in p for p in AR.status(tmp_path, "avatar-b", s, "forearm-right")["problems"])


def test_every_scope_is_held_when_the_form_check_contract_is_unavailable(tmp_path, monkeypatch):
    project(tmp_path, "avatar-b", [("forearm-right", "limb_segment"), ("sash", "garment")], monkeypatch)
    s = limb_subject(tmp_path, "avatar-b", "forearm-right", limb_files(tmp_path))
    other = reviewed(tmp_path, "avatar-b", "sash")
    (tmp_path / RF.CONTRACT).unlink()
    assert any("form-check contract" in p for p in AR.status(tmp_path, "avatar-b", s, "forearm-right")["problems"])
    assert request(tmp_path, "avatar-b", s, "forearm-right", "nc-1")[0] == 0
    assert request(tmp_path, "avatar-b", other, "sash", "nc-2")[0] == 0                                                         # whether anything applies to the sash cannot be read either


# ---------------------------------------------------------------------------------------------------------------------------------------- 3. the flattened abdomen
def _torso_inputs(kind):
    par = REPO / "contracts/source/lord-z-torso-parameters.json"
    if kind == "flat":
        return {"plan": FLAT / "plan-c-flat-001.npz", "rings": FLAT / "rings-c-flat-001.json", "parameters": par}
    return {"plan": GOOD_TORSO / "build/plan-v2-c007-blend.npz", "rings": GOOD_TORSO / "build/rings-v2-c007-blend.json", "parameters": par, "delivered": GOOD_TORSO / "delivered.npz"}


def test_the_flattened_abdomen_is_refused_by_the_torso_relief_check_at_the_request_writer(tmp_path, monkeypatch):
    project(tmp_path, "avatar-t", [("torso", "torso")], monkeypatch)
    files = _torso_inputs("flat")
    s = reviewed(tmp_path, "avatar-t", "torso", mesh=files["plan"])                                                             # the subject is the delivered surface itself
    bind(tmp_path, "avatar-t", "torso", s, "torso_relief", files)
    st = AR.status(tmp_path, "avatar-t", s, "torso")
    assert st["state"] == "REWORK_REQUIRED"
    f = st["form_checks"]["checks"][0]["findings"][0]
    assert f["finding"] == "flattened_or_displaced_relief" and f["state"] == "PRESENT" and "relief abdomen_front" in f["reading"] and "relief midline_abdomen" in f["reading"]
    assert f["measured"]["abdomen_front"]["rms_ratio"] < 0.75 and f["measured"]["midline_abdomen"]["rms_ratio"] < 0.75          # the abdomen kept under three quarters of the source's relief
    added, why = request(tmp_path, "avatar-t", s, "torso", "flat-1")
    assert added == 0 and "relief abdomen_front" in why and events(tmp_path, "avatar-t") == []


@pytest.mark.skipif(not (GOOD_TORSO / "delivered.npz").is_file(), reason="the accepted torso's runtime artifact is not on this machine")
def test_control_the_accepted_torso_passes_the_same_check_and_its_request_is_admitted(tmp_path, monkeypatch):
    project(tmp_path, "avatar-t", [("torso", "torso")], monkeypatch)
    files = _torso_inputs("good")
    s = reviewed(tmp_path, "avatar-t", "torso", mesh=files["delivered"])
    bind(tmp_path, "avatar-t", "torso", s, "torso_relief", files)
    st = AR.status(tmp_path, "avatar-t", s, "torso")
    assert st["state"] == "READY_FOR_GARY", st["problems"]
    assert st["form_checks"]["checks"][0]["findings"][0]["state"] == "ABSENT"
    assert request(tmp_path, "avatar-t", s, "torso", "good-1") == (1, None)
    flat = _torso_inputs("flat")                                                                                                # finding 1 on the torso: the accepted surface cannot answer for another subject
    other = reviewed(tmp_path, "avatar-t", "torso", mesh=flat["plan"])
    bind(tmp_path, "avatar-t", "torso", other, "torso_relief", files)
    assert request(tmp_path, "avatar-t", other, "torso", "good-for-flat")[0] == 0


# ---------------------------------------------------------------------------------------------------------------------------------------- 4. both lips following the jaw
def _mouth(tmp, both_lips, **override):
    """the synthetic head of the head tests with a jaw-open shape: made with the shipped head's jaw mask (the lower jaw only), or with a mask that takes the whole muzzle
    (what bone heat gave the jaw before the mask existed: the upper lip moves with it)"""
    for p in (str(REPO), str(REPO / "tests/unit/avatar")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from blender_scripts.authoring.lord_z import head_face_ears as HF
    from lordz_synthetic_head import SyntheticHead
    h = SyntheticHead.build(radius=0.11, ear_height=0.06)
    mask = HF.jaw_mask(h.points, h.jaw_hinge, h.chin)
    if both_lips:
        mask = mask.copy()
        mask[h.upper_lip] = True
    delta = HF.jaw_open_delta(h.points, mask, h.jaw_hinge, h.side, angle_deg=22.0)
    data = dict(points=h.points, upper_lip=h.upper_lip, lower_lip=h.lower_lip, up=h.up, jaw_open_delta=delta)
    data.update(override)
    f = tmp / ("mouth-%s-%s.npz" % (both_lips, "-".join(sorted(override)) or "valid"))
    np.savez(f, **data)
    return {"mouth": f}


def test_a_jaw_open_shape_that_moves_both_lips_is_caught_and_the_masked_shape_passes(tmp_path, monkeypatch):
    project(tmp_path, "avatar-h", [("head", "head_face")], monkeypatch)
    cfg = RF.load_contract(tmp_path)["checks"]["lip_separation"]
    bad_files, good_files = _mouth(tmp_path, True), _mouth(tmp_path, False)
    bad = RF.check_lip_separation(tmp_path, "avatar-h", "head", bad_files, cfg, tmp_path)[0]
    good = RF.check_lip_separation(tmp_path, "avatar-h", "head", good_files, cfg, tmp_path)[0]
    assert bad["state"] == "PRESENT" and "both lips follow the jaw" in bad["reading"] and bad["measured"]["opening_mm"] < cfg["min_opening_mm"]
    assert good["state"] == "ABSENT" and good["measured"]["opening_mm"] > 20 and good["measured"]["upper_lip_motion_mm"] == 0.0
    s = reviewed(tmp_path, "avatar-h", "head", mesh=bad_files["mouth"], purpose="motion")
    bind(tmp_path, "avatar-h", "head", s, "lip_separation", bad_files)
    st = AR.status(tmp_path, "avatar-h", s, "head", purpose="motion")
    assert st["state"] == "REWORK_REQUIRED" and any("both lips follow the jaw" in p for p in st["problems"])
    added, why = request(tmp_path, "avatar-h", s, "head", "lips-1", review_purpose="motion")
    assert added == 0 and "both lips follow the jaw" in why
    g = sha(good_files["mouth"])                                                                                                # the control at the check: nothing the software measures is wrong
    bind(tmp_path, "avatar-h", "head", g, "lip_separation", good_files)
    ev = RF.evaluate(tmp_path, "avatar-h", g, "head", purpose="motion")
    assert ev["rework"] == [] and ev["problems"] == [] and ev["checks"][0]["findings"][0]["state"] == "ABSENT"
    bind(tmp_path, "avatar-h", "head", s, "lip_separation", good_files)                                                         # finding 1 on the head: the good mouth's file cannot clear the bad mouth
    assert request(tmp_path, "avatar-h", s, "head", "lips-swap", review_purpose="motion")[0] == 0
    assert RF.evaluate(tmp_path, "avatar-h", s, "head", purpose="appearance")["coverage"] == "COVERAGE_MISSING"                # a head's appearance has no software check yet: held, not waved through


@pytest.mark.parametrize("override,why", [
    ({"up": np.zeros(3)}, "no direction"),                                                                                      # Codex 2026-11-15: reported ABSENT with a reading of nan mm to nan mm
    ({"up": np.array([0.0, np.nan, 1.0])}, "finite"),
    ({"jaw_open_delta": "nan"}, "finite"),
    ({"upper_lip": np.array([10 ** 6])}, "do not have"),
    ({"up": np.array([[0.0, 0.0, 1.0]])}, "finite"),
])
def test_finding_4_invalid_jaw_data_is_unmeasured_and_its_request_is_held(tmp_path, monkeypatch, override, why):
    project(tmp_path, "avatar-h", [("head", "head_face")], monkeypatch)
    cfg = RF.load_contract(tmp_path)["checks"]["lip_separation"]
    valid = _mouth(tmp_path, False)
    assert RF.check_lip_separation(tmp_path, "avatar-h", "head", valid, cfg, tmp_path)[0]["state"] == "ABSENT"                  # the control: the same mouth, valid, opens
    if isinstance(override.get("jaw_open_delta"), str):
        with np.load(valid["mouth"]) as z:
            d = z["jaw_open_delta"].copy()
        d[0, 0] = np.nan
        override = {"jaw_open_delta": d}
    files = _mouth(tmp_path, False, **override)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = RF.check_lip_separation(tmp_path, "avatar-h", "head", files, cfg, tmp_path)[0]
    assert f["state"] == "UNMEASURED" and why in f["reading"] and "nan mm" not in f["reading"]
    s = reviewed(tmp_path, "avatar-h", "head", mesh=files["mouth"], purpose="motion")
    bind(tmp_path, "avatar-h", "head", s, "lip_separation", files)
    st = AR.status(tmp_path, "avatar-h", s, "head", purpose="motion")
    assert st["approval_request_allowed"] is False and any(p.startswith("form check lip_separation is UNMEASURED") for p in st["problems"]) and st["form_checks"]["rework"] == []
    added, text = request(tmp_path, "avatar-h", s, "head", "jaw-invalid", review_purpose="motion")
    assert added == 0 and "UNMEASURED" in text and events(tmp_path, "avatar-h") == []


def test_a_limb_whose_sections_are_not_finite_is_unmeasured():
    cfg = json.loads((REPO / RF.CONTRACT).read_text(encoding="utf-8"))["checks"]["limb_form"]["taper"]
    prof = [{"fraction": 0.1 + 0.05 * i, "width": 0.05 - 0.001 * i, "depth": 0.05 - 0.001 * i} for i in range(17)]
    assert RF.limb_taper(prof, cfg)["state"] == "ABSENT"
    prof[5]["depth"] = float("nan")
    assert RF.limb_taper(prof, cfg)["state"] == "UNMEASURED"


# ---------------------------------------------------------------------------------------------------------------------------------------- 5. the recipe the job will run
def _two_recipes(repo, product="avatar-a", region="forearm-left"):
    """a complete package whose first recipe is DEMONSTRATED and whose second has no qualification plan (UNQUALIFIED)"""
    base = repo / "base"
    base.write_bytes(b"fixture base")
    h = sha(base)
    path = RFX.install(repo, product, region, h, region_type="limb_segment")
    pkg = json.loads(path.read_text(encoding="utf-8"))
    pkg["recipes"][1]["recipe_id"] = "unready-shape"
    RFX.write_package(repo, pkg)
    assert [m["qualification"] for m in RP.method_qualification(repo, pkg)] == ["DEMONSTRATED", "UNQUALIFIED"]
    return h


def test_finding_3_an_unqualified_recipe_cannot_start_although_another_recipe_of_the_part_is_demonstrated(tmp_path):
    """Codex 2026-11-15: one DEMONSTRATED and one UNQUALIFIED recipe gave zero refusals for a job naming either method."""
    h = _two_recipes(tmp_path)
    gate = lambda method, **kw: RP.writer_gate_problems(tmp_path, "avatar-a", h, dict(region="forearm-left", purpose="shape_target", **({"recipe_id": method} if method else {})),  # noqa: E731
                                                        writer_class="visible_geometry", **kw)
    assert gate("segment-surface") == []                                                                                        # the control: the demonstrated recipe may run
    unready = gate("unready-shape")
    assert unready and any("SELECTED RECIPE NOT READY" in w and "unready-shape" in w and "UNQUALIFIED" in w for w in unready)
    assert any("SELECTED RECIPE NOT DEMONSTRATED" in w for w in unready)
    assert any("NO RECIPE SELECTED" in w for w in gate(None)) and any("SELECTED RECIPE UNKNOWN" in w for w in gate("no-such-recipe"))
    # the diagnostic session's step authorization asks the same question of the envelope's recipe (the reference stage of a separate target)
    for method, ok in (("segment-surface", True), ("unready-shape", False), (None, False)):
        why = RP.authoring_preflight(tmp_path, "avatar-a", "forearm-left", h, stage="target_development", recipe=method)
        assert (why == []) is ok, (method, why)
    assert RP.authoring_preflight(tmp_path, "avatar-a", "forearm-left", h, stage="target_development") == []                    # a reader that runs nothing (the report): any ready recipe


def test_the_torso_neck_and_segment_launcher_asks_for_the_regions_references_and_the_recipe_the_launch_will_run(tmp_path):
    """the legacy visible-writer launcher (writer_gate.launch_problems, reached through writer_progress.run_visible_writer) did not read the reference package at all.
    Exercised without launching anything: this is the function the launcher calls before any window or process exists."""
    h = _two_recipes(tmp_path, product="lord-z", region="forearms-wrists")
    launch = {"profile": "forearms-wrists", "task_id": "r15-forearms-wrists", "candidate_sha256": h}
    assert any("NO RECIPE SELECTED" in w for w in WG.reference_problems(tmp_path, launch))
    assert any("SELECTED RECIPE NOT READY" in w for w in WG.reference_problems(tmp_path, dict(launch, recipe_id="unready-shape")))
    assert WG.reference_problems(tmp_path, dict(launch, recipe_id="segment-surface")) == []                                     # the control
    torso = WG.reference_problems(tmp_path, {"profile": "torso", "task_id": "r15-torso-back-pelvis", "recipe_id": "x", "diagnostic": True})
    assert len(torso) == 1 and "no reference package for lord-z / torso-back-pelvis" in torso[0]                               # a diagnostic label does not waive it
    assert WG.reference_problems(tmp_path, {"profile": "views"}) == [] and WG.reference_problems(tmp_path, {"profile": "assembly"}) == []
    seen = []
    WG.reference_problems(tmp_path, dict(launch, recipe_id="segment-surface"), gate=lambda *a, **k: seen.append((a, k)) or [])
    assert seen[0][0][3] == {"region": "forearms-wrists", "purpose": "shape_target", "recipe_id": "segment-surface"}


def test_a_proposed_target_whose_recipe_still_lists_a_missing_reference_is_not_offered_and_the_reference_is_named(tmp_path, monkeypatch):
    """the second case of the forearm replay: no recorded rejection and nothing measured wrong; the plan's missing reference alone keeps the target with the Lead"""
    s, _, _ = evidence(tmp_path, "avatar-a", "sleeve", purpose="shape_target", kind="target")                                   # a declared garment: no body-part form check is in the way
    q = dict(purpose="shape_target", subject_kind="target")
    assert AR.status(tmp_path, "avatar-a", s, "sleeve", **q)["state"] == "READY_FOR_GARY"                                       # the control: complete package, demonstrated recipe
    assert request(tmp_path, "avatar-a", s, "sleeve", "t-0", review_purpose="shape_target", subject_kind="target") == (1, None)
    p = RP.record_path(tmp_path, "avatar-a", "sleeve")
    pkg = json.loads(p.read_text(encoding="utf-8"))
    pkg["recipes"] = [{"description": "conform to the reference scan", "status": "research_suggestion", "limitations": "not run"}]
    RFX.bind_plan(tmp_path, pkg, mutate=lambda d: d.update(missing_evidence=["a relaxed, nearly straight inner view at this rest rotation", "inner and outer views of one thick forearm near rest"]))
    p.write_text(json.dumps(pkg), encoding="utf-8")
    st = AR.status(tmp_path, "avatar-a", s, "sleeve", **q)
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and any("NO RECIPE READY" in w for w in st["problems"])
    assert sum("MISSING REFERENCE OR EVIDENCE" in w for w in st["problems"]) == 2
    added, why = request(tmp_path, "avatar-a", s, "sleeve", "t-1", review_purpose="shape_target", subject_kind="target")
    assert added == 0 and "a relaxed, nearly straight inner view" in why and "one thick forearm" in why
    assert len(events(tmp_path, "avatar-a")) == 1                                                                               # only the control's request exists


def test_a_recorded_rejection_is_reported_as_learned_from_a_record_apart_from_what_the_software_measured(tmp_path, monkeypatch):
    project(tmp_path, "avatar-a", [("forearm-left", "limb_segment")], monkeypatch)
    s = limb_subject(tmp_path, "avatar-a", "forearm-left", R4_FILES)
    d = tmp_path / "avatar-projects/avatar-a/diagnostics/2026-11-15-forearm-target"
    d.mkdir(parents=True)
    (d / "rulings.json").write_text(json.dumps({"schema": RP.RULINGS_SCHEMA, "product": "avatar-a", "proposals": [
        {"id": "round-4-target", "ruling": "REJECTED", "by": "internal review (author and independent)", "subject_sha256": s, "scopes": ["forearm-left"],
         "reason": "a transverse ledge at about 0.28 to 0.35 of the span; an inflated swelling at 0.3 to 0.5; stronger strands at 0.6 to 0.85"}]}), encoding="utf-8")
    st = AR.status(tmp_path, "avatar-a", s, "forearm-left")
    software = [p for p in st["problems"] if "form check" in p]
    recorded = [p for p in st["problems"] if "form check" not in p]
    assert st["state"] == "REWORK_REQUIRED" and software and any("reject" in p.lower() for p in recorded), st["problems"]
    assert not any("ledge" in p for p in software)                                                                             # the ledge is NOT something the software measures: it is known from the record only
    bind(tmp_path, "avatar-a", "forearm-left", s, "limb_form", limb_files(tmp_path, side="Left"))                               # with a clean arm's files swapped in, the recorded rejection still stands
    st = AR.status(tmp_path, "avatar-a", s, "forearm-left")
    assert st["state"] == "REWORK_REQUIRED" and any("reject" in p.lower() for p in st["problems"])
    added, why = request(tmp_path, "avatar-a", s, "forearm-left", "rec-1")
    assert added == 0


# ------------------------------------------------------------------------------------------------------------------- review of 437d6833: saved scans; the task's own part
def _scanned_limb(repo, monkeypatch, *, target, ridges, intake=False):
    """one limb of an avatar with NO prior rejection, shown as a candidate (its own bytes) or as a proposed target (a manifest that renders it), with complete clean reviews
    and the part scanner's SAVED scan of the bytes shown.  Returns (subject sha, files for direct form evidence, request options, status options)."""
    prod, scope = TPS.PRODUCT, "forearm-left"
    project(repo, prod, [(scope, "limb_segment")], monkeypatch)
    if intake:                                                                                                                  # the generated-source intake's own scan (the source IS the subject)
        mesh, truth, _bound = TPS.source(repo, monkeypatch, ridges=ridges)
    else:
        P, F, UV, image, truth = TPS.figure(ridges=ridges)
        mesh = repo / "subject.npz"
        np.savez(mesh, P=P, F=F, UV=UV, image=image)
    TPS.landmarks(repo, truth)
    files = {"geometry": mesh, "landmarks": PS.landmarks_path(repo, prod, scope)}
    if target:
        def use_mesh(manifest, fit):
            manifest["rendered_subject"] = {"path": str(mesh), "sha256": sha(mesh)}
            fit["target_sha256"] = sha(mesh)
        s, _, _ = evidence(repo, prod, scope, purpose="shape_target", kind="target", mutate_fit=use_mesh, rendered_subject=mesh)
        assert s != sha(mesh)                                                                                                   # two identities: the manifest reviewed and the geometry it renders
    else:
        s, _, _ = evidence(repo, prod, scope, subject=mesh)
    scan = (PS.intake_scan(repo, prod, TPS.TASK, scope, landmarks="declared") if intake else PS.subject_scan(repo, prod, scope, mesh, landmarks="declared"))["scan"]
    assert scan["identification"]["status"] == "IDENTIFIED" and scan["measurements"]["ridges"]["status"] == ("PRESENT" if ridges else "ABSENT")
    q = dict(purpose="shape_target", subject_kind="target") if target else {}
    e = dict(review_purpose="shape_target", subject_kind="target") if target else {}
    return prod, scope, s, files, e, q


@pytest.mark.parametrize("route", ["candidate", "target", "intake"])
def test_review_437d6833_a_ridged_arm_writes_no_request_from_its_saved_scan_or_from_direct_measurement_on_an_avatar_with_no_rejection(tmp_path, monkeypatch, route):
    """Codex at 437d6833: the saved-scan branch read only the taper and left the ridges to the scanner's review-history policy, which reports a measured ridge of an avatar
    with no prior rejection as NO_STANDING_REJECTION.  The same ridged mesh was READY_FOR_GARY (one event) from its saved scan and REWORK_REQUIRED (zero) from direct form
    evidence.  Both paths now read one scanner record with one function."""
    prod, scope, s, files, e, q = _scanned_limb(tmp_path, monkeypatch, target=route == "target", ridges=True, intake=route == "intake")
    assert not RF.evidence_path(tmp_path, prod, scope, s).is_file()
    saved = AR.status(tmp_path, prod, s, scope, **q)
    assert saved["state"] == "REWORK_REQUIRED", saved["problems"]
    assert {k: f["state"] for k, f in found(saved).items()} == {"taper_rewidening": "ABSENT", "oblique_ridges": "PRESENT"}
    assert any("from the saved part scan of the geometry shown" in w and "oblique ridges" in w for w in saved["problems"])
    n, why = request(tmp_path, prod, s, scope, "saved-scan", **e)
    assert n == 0 and why and "REWORK" in why
    bind(tmp_path, prod, scope, s, "limb_form", files)                                                                          # now the direct measurement of the same bytes as well
    direct = AR.status(tmp_path, prod, s, scope, **q)
    assert direct["state"] == "REWORK_REQUIRED" and any("from the geometry shown" in w for w in direct["problems"])
    assert not any("FORM READINGS DISAGREE" in w for w in direct["problems"])                                                   # the two readings of one geometry agree
    assert request(tmp_path, prod, s, scope, "direct-form", **e)[0] == 0
    assert events(tmp_path, prod) == []


@pytest.mark.parametrize("route", ["candidate", "target", "intake"])
def test_review_437d6833_control_the_smooth_arm_is_admitted_from_its_saved_scan_and_from_direct_measurement(tmp_path, monkeypatch, route):
    prod, scope, s, files, e, q = _scanned_limb(tmp_path, monkeypatch, target=route == "target", ridges=False, intake=route == "intake")
    saved = AR.status(tmp_path, prod, s, scope, **q)
    assert saved["state"] == "READY_FOR_GARY", saved["problems"]
    assert {k: f["state"] for k, f in found(saved).items()} == {"taper_rewidening": "ABSENT", "oblique_ridges": "ABSENT"}
    assert request(tmp_path, prod, s, scope, "saved-scan", **e) == (1, None)
    bind(tmp_path, prod, scope, s, "limb_form", files)
    assert AR.status(tmp_path, prod, s, scope, **q)["state"] == "READY_FOR_GARY"
    assert request(tmp_path, prod, s, scope, "direct-form", **e) == (1, None)


def test_review_437d6833_one_function_reads_a_scanner_record_and_an_unresolved_or_missing_ridge_reading_is_never_clean(tmp_path, monkeypatch):
    cfg = RF.load_contract(REPO)["checks"]["limb_form"]
    prof = [{"fraction": i / 20.0, "width": 0.09 - 0.002 * i, "depth": 0.08 - 0.002 * i} for i in range(21)]
    states = lambda ridges: [(f["finding"], f["state"]) for f in RF.limb_findings({"measurements": {"fine_profile": prof, **({"ridges": ridges} if ridges is not None else {})}}, cfg)]  # noqa: E731
    assert states({"status": PS.ABSENT}) == [("taper_rewidening", "ABSENT"), ("oblique_ridges", "ABSENT")]
    assert states({"status": PS.PRESENT})[1] == ("oblique_ridges", "PRESENT")
    assert states({"status": PS.UNCERTAIN})[1] == ("oblique_ridges", "UNRESOLVED")
    assert states(None)[1] == ("oblique_ridges", "UNMEASURED") and states({"status": "something else"})[1] == ("oblique_ridges", "UNMEASURED")
    assert RF.limb_findings({"measurements": {}}, cfg)[0]["state"] == "UNMEASURED"
    # an unresolved reading in a SAVED scan holds the request exactly as it does in a direct measurement
    prod, scope, s, files, e, q = _scanned_limb(tmp_path, monkeypatch, target=False, ridges=False)
    real = RF.limb_findings
    monkeypatch.setattr(RF, "limb_findings", lambda rec, c: [dict(f, state="UNRESOLVED") if f["finding"] == "oblique_ridges" else f for f in real(rec, c)])
    held = AR.status(tmp_path, prod, s, scope)
    assert held["state"] == "INTERNAL_REVIEW_REQUIRED" and any("saved part scan" in w and "UNRESOLVED" in w for w in held["problems"])
    assert request(tmp_path, prod, s, scope, "unresolved")[0] == 0


def test_review_437d6833_a_saved_scan_that_finds_ridges_is_not_overruled_by_bound_files_that_read_the_same_bytes_as_clean(tmp_path, monkeypatch):
    """the landmark file of direct form evidence is the record's own input: where the two established readings of one geometry differ, the defect stands and the difference is named"""
    prod, scope, s, files, e, q = _scanned_limb(tmp_path, monkeypatch, target=False, ridges=True)
    bind(tmp_path, prod, scope, s, "limb_form", files)
    real = RF.run_check
    monkeypatch.setattr(RF, "run_check", lambda *a, **k: (lambda r: {**r, "findings": [dict(f, state="ABSENT") for f in r["findings"]]})(real(*a, **k)))
    st = AR.status(tmp_path, prod, s, scope)
    assert st["state"] == "REWORK_REQUIRED" and any("FORM READINGS DISAGREE (limb_form)" in w and "saved scan PRESENT, bound files ABSENT" in w for w in st["problems"])
    assert request(tmp_path, prod, s, scope, "disagree")[0] == 0


def test_review_437d6833_a_launch_is_checked_against_the_part_its_own_task_changes_and_no_other(tmp_path, monkeypatch):
    """Codex at 437d6833: a torso job that named `reference_region=forearms-wrists` was checked against the forearm package and admitted; the older `head` and `shoulder`
    profiles were outside the list of profiles asked.  Nothing is launched: reference_problems is what launch_problems calls before any window or process exists."""
    h = _two_recipes(tmp_path, product="lord-z", region="forearms-wrists")                                                     # a complete forearm package with a demonstrated recipe
    ok = "segment-surface"
    torso = {"profile": "torso", "task_id": "r15-torso-back-pelvis", "candidate_sha256": h, "recipe_id": ok}
    own = WG.reference_problems(tmp_path, torso)
    assert len(own) == 1 and "no reference package for lord-z / torso-back-pelvis" in own[0]
    for other in ("forearms-wrists", "forearm-left", "head-face-ears", "no-such-part"):
        why = WG.reference_problems(tmp_path, dict(torso, reference_region=other))
        assert len(why) == 1 and "is not a part task r15-torso-back-pelvis (profile torso) changes" in why[0], why
    seen = []
    WG.reference_problems(tmp_path, dict(torso, reference_region="forearms-wrists", task_id="r15-forearms-wrists"), gate=lambda *a, **k: seen.append(a) or [])
    assert seen == []                                                                                                           # the launch's own task_id word does not move the check either: the PROFILE's task does
    RFX.install(tmp_path, "lord-z", "torso-back-pelvis", h, region_type="limb_segment")                                         # the control: the torso's OWN package and a demonstrated recipe
    assert WG.reference_problems(tmp_path, torso) == [] and WG.reference_problems(tmp_path, dict(torso, reference_region="torso-back-pelvis")) == []
    assert any("NO RECIPE SELECTED" in w for w in WG.reference_problems(tmp_path, dict(torso, recipe_id=None)))
    # the older compatibility profiles verify the recipe of their own part or cannot start
    for prof, task, part in (("head", "r15-head-face-ears", "head-face-ears"), ("shoulder", "r15-neck-shoulders", "neck-shoulders"), ("neck-shoulders", "r15-neck-shoulders", "neck-shoulders"),
                             ("head-face-ears", "r15-head-face-ears", "head-face-ears")):
        launch = {"profile": prof, "task_id": task, "candidate_sha256": h}
        none = WG.reference_problems(tmp_path, launch)
        assert none and all("lord-z / %s" % part in w for w in none), (prof, none)
        assert WG.reference_problems(tmp_path, dict(launch, recipe_id=ok, reference_region="forearms-wrists"))[0].startswith("REFERENCE_PACKAGE: the launch names reference_region")
    RFX.install(tmp_path, "lord-z", "head-face-ears", h, region_type="limb_segment")
    head = {"profile": "head", "task_id": "r15-head-face-ears", "candidate_sha256": h}
    assert WG.reference_problems(tmp_path, dict(head, recipe_id=ok)) == []                                                      # the control: its own package, the recipe it will run
    assert any("NO RECIPE SELECTED" in w for w in WG.reference_problems(tmp_path, head))
    # a bilateral segment task under the avatar's per-side names: both sides are asked
    seg = {"profile": "forearms-wrists", "task_id": "r15-forearms-wrists", "candidate_sha256": h, "recipe_id": ok, "reference_region": "forearm-left"}
    RFX.install(tmp_path, "lord-z", "forearm-left", h, region_type="limb_segment")
    one = WG.reference_problems(tmp_path, seg)
    assert one and all("forearm-right" in w for w in one), one
    RFX.install(tmp_path, "lord-z", "forearm-right", h, region_type="limb_segment")
    assert WG.reference_problems(tmp_path, seg) == []
    # read-only inspection stays available; a profile whose part is not mapped cannot start a writer
    assert WG.reference_problems(tmp_path, {"profile": "views"}) == []
    monkeypatch.setitem(WG.PROFILES, "new-writer", {"task_id": "r15-new-part", "roles": {}, "check": lambda m: []})
    unmapped = WG.reference_problems(tmp_path, {"profile": "new-writer", "task_id": "r15-new-part", "recipe_id": ok})
    assert len(unmapped) == 1 and "has no declared part for its recipe check" in unmapped[0]
    assert set(WG.PROFILES) - {"new-writer"} - set(WG.NO_REFERENCE_CHECK) == {q for q in WG.PROFILES if WG.PROFILES[q]["task_id"] in WG.TASK_PARTS}   # every writing profile is mapped


# ------------------------------------------------------------------------------------------------------------------- review of 7081c3f3: a stale saved scan of a target
@pytest.mark.parametrize("target", [False, True])
def test_review_7081c3f3_a_saved_scan_whose_landmarks_are_gone_or_changed_supplies_no_form_evidence_for_a_candidate_or_a_target(tmp_path, monkeypatch, target):
    """Codex at 7081c3f3: with the tracked landmark record renamed, the candidate was held and the proposed target (same mesh, same saved scan) was READY_FOR_GARY and wrote
    one event: readiness asked the scanner about the manifest, whose rows for the displayed mesh the scanner skips, and the form check read the saved scan without the
    scanner's freshness validation.  The approval stays bound to the manifest; the saved scan is validated against the exact mesh the manifest displays."""
    prod, scope, s, files, e, q = _scanned_limb(tmp_path, monkeypatch, target=target, ridges=False)
    mesh, lm, held = sha(files["geometry"]), files["landmarks"], files["landmarks"].with_suffix(".held")
    assert (s != mesh) is target
    assert AR.status(tmp_path, prod, s, scope, **q)["state"] == "READY_FOR_GARY" and request(tmp_path, prod, s, scope, "current", **e) == (1, None)
    lm.rename(held)                                                                                                             # mesh, saved scan, review packet and manifest are unchanged
    st = AR.status(tmp_path, prod, s, scope, **q)
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and st["approval_request_allowed"] is False, st["problems"]
    assert any("landmark record the region mapping used changed or is gone" in w for w in st["problems"])
    assert any(("FORM CHECK NOT VERIFIED (limb_form): the saved part scan of the geometry shown (%s)" % mesh[:12]) in w for w in st["problems"])
    assert st["form_checks"]["shown_geometry"]["sha256"] == mesh and st["form_checks"]["checks"][0]["relationship_to_shown_geometry"].startswith("NOT USABLE")
    n, why = request(tmp_path, prod, s, scope, "landmarks-missing", **e)
    assert n == 0 and why
    held.rename(lm)
    original = lm.read_text(encoding="utf-8")
    lm.write_text(json.dumps({**json.loads(original), "edited": "after the scan"}), encoding="utf-8")                           # present, but no longer what the scan used
    assert AR.status(tmp_path, prod, s, scope, **q)["state"] == "INTERNAL_REVIEW_REQUIRED" and request(tmp_path, prod, s, scope, "landmarks-changed", **e)[0] == 0
    lm.write_text(original, encoding="utf-8")                                                                                   # restored: the smooth control proceeds
    assert AR.status(tmp_path, prod, s, scope, **q)["state"] == "READY_FOR_GARY", AR.status(tmp_path, prod, s, scope, **q)["problems"]
    assert request(tmp_path, prod, s, scope, "restored", **e) == (1, None)
    ev = events(tmp_path, prod)
    assert len(ev) == 2 and all(x["subject"]["sha256"] == s for x in ev)                                                        # the request is about the approval subject (the manifest for a target)


def test_review_7081c3f3_a_stale_saved_scan_on_file_is_named_even_when_direct_evidence_of_the_displayed_mesh_is_bound(tmp_path, monkeypatch):
    prod, scope, s, files, e, q = _scanned_limb(tmp_path, monkeypatch, target=True, ridges=False)
    held = files["landmarks"].with_suffix(".held")
    files["landmarks"].rename(held)
    lm2 = tmp_path / "direct-landmarks.json"
    lm2.write_text(held.read_text(encoding="utf-8"), encoding="utf-8")
    bind(tmp_path, prod, scope, s, "limb_form", {"geometry": files["geometry"], "landmarks": lm2})                              # an established direct measurement of the displayed mesh
    st = AR.status(tmp_path, prod, s, scope, **q)
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and any("FORM CHECK NOT VERIFIED (limb_form): the saved part scan" in w for w in st["problems"])
    assert request(tmp_path, prod, s, scope, "stale-with-direct", **e)[0] == 0
    held.rename(files["landmarks"])
    assert AR.status(tmp_path, prod, s, scope, **q)["state"] == "READY_FOR_GARY" and request(tmp_path, prod, s, scope, "current-with-direct", **e) == (1, None)


def test_review_7081c3f3_a_ridged_target_with_a_stale_saved_scan_is_held_not_cleared_and_is_rework_once_the_scan_is_current(tmp_path, monkeypatch):
    prod, scope, s, files, e, q = _scanned_limb(tmp_path, monkeypatch, target=True, ridges=True)
    held = files["landmarks"].with_suffix(".held")
    files["landmarks"].rename(held)
    st = AR.status(tmp_path, prod, s, scope, **q)
    assert st["state"] == "INTERNAL_REVIEW_REQUIRED" and any("NOT current reads" in w and "oblique ridges" in w for w in st["problems"])
    assert request(tmp_path, prod, s, scope, "ridged-stale", **e)[0] == 0
    held.rename(files["landmarks"])
    assert AR.status(tmp_path, prod, s, scope, **q)["state"] == "REWORK_REQUIRED" and request(tmp_path, prod, s, scope, "ridged-current", **e)[0] == 0
    assert events(tmp_path, prod) == []
