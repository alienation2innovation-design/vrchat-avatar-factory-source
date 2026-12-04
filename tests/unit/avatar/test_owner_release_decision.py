"""An owner's release decision for ONE candidate, carried through the existing publisher without falsifying its Motion Certificate.

The certificate for the exact headset-tested candidate refuses (required gates FAIL). The owner decided to publish that exact version PRIVATELY with the failures disclosed. Everything here is a negative
control for what the decision must NOT be able to do: make a certificate satisfied, carry to another candidate / manifest / platform / failed-gate set, survive a tampered or unverified certificate,
cover ANY refusal that is not a disclosed failed-gate verdict, or relax any other publish condition. Certificates are written with the real store and read back through the real CLI boundary.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import cli
from factory.avatar import ownerdecision as od
from factory.avatar import parity as parity_mod
from factory.avatar import publish as publish_mod
from factory.motion import certificate as cert_mod
from factory.motion import store as store_mod

BLEND = "59bfdd5f12a92fc6b8230f682a55b8e3e177fc96c5557f0bc938759d276e7b53"
FBX = "5483d07f286c162263bbbeb891ffe461236096f3fbc139797f7728a033b9d704"
GEN = BLEND[:12]
FAILED = ["arm_symmetry", "directional_reach", "elbow_bend_direction", "elbow_fraction", "eye_convergence", "eye_pivot_on_centre", "eye_rest_divergence",
          "eye_worst_gaze", "lid_follow", "min_reach", "no_cross_digit_weights", "sweep_symmetry", "thumb_opposition"]
IK = "the IK matrix has FAIL cell(s): ['arm-span-convention/cross_body', 'segment-sum-convention/to_chest']"
QUOTE = "yes work with claude code and do whatever it takes to push this new avatar permanently to my vr chat account"
SOURCE = "owner conversation 2026-10-01 (quoted by Codex)"
PARITY = {"links": {"source": {"source_sha256": BLEND, "generation": GEN}}, "local_chain_current": True}


def make_certificate(**over):
    """A certificate shaped like `certify_motion`'s: issue body -> certificate_sha256/id -> post-issue fields -> certificate_content_sha256."""
    body = {"schema": "af-motion-certificate/1", "avatar_id": "av", "artifact": "Windows", "generation": GEN, "source_sha256": BLEND, "result": "MOTION_REFUSED", "satisfied": False,
            "required_failed": list(FAILED), "required_unmeasured": [], "subject_verified": True, "subject_status": "SUBJECT_VERIFIED",
            "generation_check": {"all_current": True, "stale_or_unstamped": []}, "evidence_runs": {"all_versioned": True, "legacy_unversioned": [], "runs": []},
            "refusals": [f"required gates are RED: {sorted(FAILED)}", IK]}
    body.update(over)
    sha = cert_mod.digest(body)
    body["certificate_sha256"] = sha
    body["certificate_id"] = f"av:Windows:{GEN}:{sha[:12]}"
    body["ratios"] = {"post_issue": 1}                                  # added after issue, as certify_motion does
    body["certificate_content_sha256"] = cert_mod.digest({k: v for k, v in body.items() if k not in ("certificate_content_sha256", "stored")})
    return body


def reseal(cert, **changes):
    """Edit a certificate AND recompute every hash, so it is a correctly hashed certificate that says something else."""
    body = {k: v for k, v in cert.items() if k not in ("certificate_sha256", "certificate_id", "certificate_content_sha256", "ratios", "stored")}
    body.update(changes)
    return make_certificate(**body)


@pytest.fixture
def world(tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifests" / "av.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text('{"avatar": {"id": "av", "name": "Lord Z"}}', encoding="utf-8")
    manifest = {"avatar": {"id": "av", "name": "Lord Z"}, "_path": str(manifest_path)}
    state = {"blend": BLEND, "fbx": FBX}
    monkeypatch.setattr(parity_mod, "current_bindings", lambda repo, man, avatar_id, platform: {"blend_sha256": state["blend"], "fbx_sha256": state["fbx"]})
    world = {"root": tmp_path, "manifest": manifest, "manifest_path": manifest_path, "state": state}
    put(world, make_certificate())
    return world


def put(world, cert):
    """Store a certificate with the real store (index `current` points at it)."""
    store_mod.write(world["root"], cert)
    world["cert"] = cert
    return cert


def stored_path(world):
    return Path(world["root"]) / store_mod.index_path(world["root"], "av").relative_to(world["root"]).parent / f"Windows-{GEN}-{world['cert']['certificate_sha256'][:12]}.json"


def summary(world):
    return cli._motion_certificate(world["root"], world["manifest"], "pc", PARITY)


def rec(world, **kw):
    return od.record(world["root"], world["manifest"], "pc", summary(world), PARITY,
                     **dict(dict(quote=QUOTE, quote_source=SOURCE, recorded_by="Claude (isolated worktree), on the owner's instruction"), **kw))


def check(world, platform="pc"):
    return od.verify(world["root"], world["manifest"], platform, summary(world), PARITY)


def tamper_stored_file(world, **changes):
    """Edit the stored certificate's bytes WITHOUT recomputing any hash (what a tampered file looks like)."""
    path = stored_path(world)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.update(changes)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ recording
def test_a_correctly_hashed_disclosed_refusal_records_and_binds_everything(world):
    first = rec(world)
    body = first["decision"]
    assert first["written"] is True and body["schema"] == od.SCHEMA and body["scope"] == "private-windows-publication" and body["platform"] == "pc"
    assert body["blend_sha256"] == BLEND and body["fbx_sha256"] == FBX and body["manifest_digest"] == hashlib.sha256(world["manifest_path"].read_bytes()).hexdigest()
    c = body["certificate"]
    assert c["required_failed"] == sorted(FAILED) and c["result"] == "MOTION_REFUSED" and c["subject_verified"] is True and c["subject_status"] == "SUBJECT_VERIFIED"
    assert c["refusals"] == [f"required gates are RED: {sorted(FAILED)}", IK], "the exact refusal list is bound, not only the failed-gate names"
    assert body["decision_sha256"] == od.decision_sha256(body) and rec(world)["written"] is False


def test_recording_refuses_other_platforms_missing_words_a_wrong_source_and_unhashable_inputs(world):
    with pytest.raises(od.OwnerDecisionRefused, match="Windows"):
        od.record(world["root"], world["manifest"], "android", summary(world), PARITY, quote=QUOTE, quote_source=SOURCE, recorded_by="x")
    for field in ("quote", "quote_source", "recorded_by"):
        with pytest.raises(od.OwnerDecisionRefused, match=field):
            rec(world, **{field: "  "})
    with pytest.raises(od.OwnerDecisionRefused, match="too short"):
        rec(world, quote="yes go")
    other_parity = {"links": {"source": {"source_sha256": BLEND, "generation": GEN}}}
    world["state"]["blend"] = "1" * 64
    with pytest.raises(od.OwnerDecisionRefused, match="source link"):
        od.record(world["root"], world["manifest"], "pc", summary(world), other_parity, quote=QUOTE, quote_source=SOURCE, recorded_by="x")
    world["state"]["blend"] = BLEND
    world["state"]["fbx"] = None
    with pytest.raises(od.OwnerDecisionRefused, match="cannot be hashed"):
        rec(world)


@pytest.mark.parametrize("label,changes,match", [
    ("satisfied", dict(satisfied=True, result="MOTION_CERTIFIED", required_failed=[], refusals=[]), "only a MOTION_REFUSED"),
    ("no failed gate", dict(required_failed=[], refusals=[]), "no failed required gate|RED-gates refusal"),
    ("unmeasured gate", dict(required_unmeasured=["eye_pivot_on_centre"]), "UNMEASURED"),
    ("subject unverified", dict(subject_verified=False, subject_status="SUBJECT_UNVERIFIED"), "subject is not verified"),
    ("subject mismatch", dict(subject_verified=False, subject_status="SUBJECT_MISMATCH"), "subject is not verified"),
    ("subject flag missing", dict(subject_verified=None), "subject is not verified"),
    ("evidence not current", dict(generation_check={"all_current": False, "stale_or_unstamped": [{"evidence": "x"}]}), "not all current"),
    ("legacy unversioned run", dict(evidence_runs={"all_versioned": False, "legacy_unversioned": ["old"], "runs": []}), "unversioned or legacy"),
    ("missing required sweep", dict(refusals=[f"required gates are RED: {sorted(FAILED)}", "required sweeps did not run: missing=['arm.elbow_90'] empty=[]"]), "cannot cover"),
    ("failed control", dict(refusals=[f"required gates are RED: {sorted(FAILED)}", "gates that no longer fail the build they name, on the very value they name: ['x']. A threshold was loosened."]), "cannot cover"),
    ("unselected gates", dict(refusals=[f"required gates are RED: {sorted(FAILED)}", "required gates were never selected: ['x']"]), "cannot cover"),
    ("stale generation", dict(refusals=[f"required gates are RED: {sorted(FAILED)}", "evidence does not belong to generation 59bfdd5f12a9: ['arm']"]), "cannot cover"),
    ("rejected applicability", dict(refusals=[f"required gates are RED: {sorted(FAILED)}", "gate applicability evidence was REJECTED, the gates stay required: x"]), "cannot cover"),
    ("hand refusal", dict(refusals=[f"required gates are RED: {sorted(FAILED)}", "the professional-hand certificate is REFUSED: x"]), "cannot cover"),
    ("red refusal is not the failed set", dict(refusals=["required gates are RED: ['arm_symmetry']"]), "not exactly its required_failed"),
    ("IK refusal without the failed gate", dict(required_failed=["arm_symmetry"], refusals=["required gates are RED: ['arm_symmetry']", IK]), "cannot cover"),
])
def test_correctly_hashed_certificates_with_any_non_disclosed_reason_cannot_be_accepted(world, label, changes, match):
    put(world, reseal(world["cert"], **changes))
    with pytest.raises(od.OwnerDecisionRefused, match=match):
        rec(world)
    got = check(world)
    assert got["valid"] is False


def test_the_ik_matrix_cells_are_covered_only_because_directional_reach_is_a_failed_gate(world):
    assert "directional_reach" in world["cert"]["required_failed"]
    assert rec(world)["written"] is True


# ------------------------------------------------------------------ the stored bytes are validated (the audited tamper repro, through the real CLI boundary)
def test_a_stored_certificate_edited_after_the_decision_voids_it_even_with_every_claimed_hash_untouched(world):
    rec(world)
    assert check(world)["valid"] is True
    tamper_stored_file(world, subject_verified=False, subject_status="SUBJECT_MISMATCH", refusals=world["cert"]["refusals"] + ["subject evidence names a different avatar"])
    got = check(world)
    assert got["valid"] is False and any("FULL content" in p for p in got["problems"]), got["problems"]
    s = summary(world)
    assert s["integrity_failed"] is True and s["satisfied"] is False and s["result"] == "CERTIFICATE_CONTENT_MISMATCH", "the CLI boundary refuses the edited certificate before summarising it"
    ev = cli._prior_evidence(world["root"] / "ev", world["root"] / "ev" / "t.png", "pc", repo_root=world["root"], manifest=world["manifest"])
    assert ev["owner_decision"]["valid"] is False
    assert publish_mod.evaluate(PRE, APPROVALS, dict(ev, assembled=True, build_tested=True, licensing_ok=True, source_parity={"local_chain_current": True}))["may_upload"] is False


def test_an_edit_to_only_a_post_issue_field_is_also_caught_by_the_full_content_hash(world):
    rec(world)
    tamper_stored_file(world, ratios={"post_issue": 999})
    assert check(world)["valid"] is False


def test_a_certificate_issued_before_full_content_hashing_cannot_carry_a_decision_but_still_reads_normally(world):
    legacy = {k: v for k, v in make_certificate(note="issued before full-content hashing existed").items() if k != "certificate_content_sha256"}   # a different issue body -> a different stored file
    put(world, legacy)
    with pytest.raises(od.OwnerDecisionRefused, match="issue a new certificate"):
        rec(world)
    s = summary(world)
    assert s["result"] == "MOTION_REFUSED" and "integrity_failed" not in s, "old certificates are read exactly as before"


def test_a_decision_is_for_exactly_this_stored_certificate(world):
    rec(world)
    new = reseal(world["cert"], required_unmeasured=[], generation_check={"all_current": True, "stale_or_unstamped": [], "note": "reissued"})
    put(world, new)
    got = check(world)
    assert got["valid"] is False and any("certificate_id differs" in p or "certificate_sha256 differs" in p for p in got["problems"])


# ------------------------------------------------------------------ verification binds the candidate, the manifest, the platform and the failed-gate set
def test_a_decision_for_exactly_this_candidate_manifest_and_certificate_verifies(world):
    rec(world)
    got = check(world)
    assert got["valid"] is True and got["accepted_failed_gates"] == sorted(FAILED) and got["quote"] == QUOTE and got["decision_id"]


def test_no_recorded_decision_is_not_valid(world):
    got = check(world)
    assert got["valid"] is False and "no owner decision is recorded" in got["problems"][0]


@pytest.mark.parametrize("label,change,match", [
    ("another blend", lambda w: w["state"].update(blend="1" * 64), "blend_sha256 differs"),
    ("another fbx", lambda w: w["state"].update(fbx="2" * 64), "fbx_sha256 differs"),
    ("edited manifest", lambda w: w["manifest_path"].write_text('{"avatar": {"id": "av", "name": "Lord Z (edited)"}}', encoding="utf-8"), "manifest_digest differs"),
])
def test_a_decision_does_not_survive_a_changed_candidate_or_manifest(world, label, change, match):
    rec(world)
    change(world)
    got = od.verify(world["root"], world["manifest"], "pc", summary(world), {"links": {"source": {"source_sha256": world["state"]["blend"], "generation": GEN}}})
    assert got["valid"] is False and any(match in p for p in got["problems"]), got["problems"]


def test_a_decision_does_not_carry_when_the_failed_gate_set_changes(world):
    rec(world)
    put(world, reseal(world["cert"], required_failed=FAILED[:-1], refusals=[f"required gates are RED: {sorted(FAILED[:-1])}", IK]))
    got = check(world)
    assert got["valid"] is False and any("failed-gate set" in p or "required_failed differs" in p for p in got["problems"])
    put(world, reseal(world["cert"], required_failed=FAILED + ["arm_new_gate"], refusals=[f"required gates are RED: {sorted(FAILED + ['arm_new_gate'])}", IK]))
    assert check(world)["valid"] is False


def test_a_decision_is_for_windows_only_and_for_its_own_avatar(world):
    rec(world)
    assert check(world, platform="android")["valid"] is False
    other = copy.deepcopy(world["manifest"])
    other["avatar"]["id"] = "another-avatar"
    assert od.verify(world["root"], other, "pc", summary(world), PARITY)["valid"] is False


def test_a_foreign_or_malformed_file_in_the_decisions_directory_never_validates(world):
    first = rec(world)
    directory = Path(first["path"]).parent
    (directory / "0000000000000000.json").write_text("not json", encoding="utf-8")
    (directory / "1111111111111111.json").write_text(json.dumps({"schema": "x"}), encoding="utf-8")
    forged = dict(first["decision"], authorization={"quote": "", "source": "", "recorded_by": ""})
    forged["decision_sha256"] = od.decision_sha256(forged)
    (directory / (forged["decision_sha256"][:16] + ".json")).write_text(json.dumps(forged), encoding="utf-8")
    assert check(world)["decision_id"] == first["decision"]["decision_sha256"]
    Path(first["path"]).unlink()
    got = check(world)
    assert got["valid"] is False and any("no owner quote" in p for p in got["problems"])


# ------------------------------------------------------------------ the publisher: the certificate stays refused, every other condition stays mandatory
PRE = {"authentication": {"state": "authenticated", "can_publish_avatars": True}, "visibility": {"allowed": True, "release_status": "private"}, "thumbnail": {"rendered": True}}
APPROVALS = {"rights_confirmed": True, "upload_approved": True}
OWNER = {"valid": True, "decision_id": "abc123", "problems": [], "quote": QUOTE, "quote_source": SOURCE}


def evidence(owner=None, cert=None, **over):
    ev = {"platform": "pc", "assembled": True, "build_tested": True, "licensing_ok": True, "source_parity": {"local_chain_current": True},
          "motion_certificate": cert if cert is not None else cert_mod.summarise(make_certificate()), "owner_decision": owner}
    ev.update(over)
    return ev


def test_without_an_owner_decision_the_publisher_still_stops_at_the_motion_certificate():
    got = publish_mod.evaluate(PRE, APPROVALS, evidence())
    assert got["may_upload"] is False and got["gate"]["gate"] == publish_mod.GATE_MOTION_CERTIFICATE
    assert got["conditions"]["motion_certificate"] is False and got["motion"]["owner_decision_valid"] is False


def test_a_valid_owner_decision_stands_in_for_that_one_requirement_and_the_certificate_stays_refused_in_the_output():
    got = publish_mod.evaluate(PRE, APPROVALS, evidence(owner=OWNER))
    assert got["may_upload"] is True and got["missing"] == [] and got["gate"] is None
    assert got["conditions"]["motion_certificate"] is False and got["conditions"]["motion_owner_decision"] is True
    assert got["motion"]["certificate_satisfied"] is False and got["motion"]["certificate_result"] == "MOTION_REFUSED"
    assert got["motion"]["required_failed"] == sorted(FAILED) and got["motion"]["owner_decision_id"] == "abc123"


@pytest.mark.parametrize("breaks", [{"authentication": {"state": "no_credentials"}}, {"visibility": {"allowed": True, "release_status": "public"}},
                                    {"visibility": {"allowed": False, "release_status": "private"}}, {"thumbnail": {"rendered": False}}])
def test_every_other_preflight_condition_stays_mandatory_with_an_owner_decision(breaks):
    got = publish_mod.evaluate(dict(PRE, **breaks), APPROVALS, evidence(owner=OWNER))
    assert got["may_upload"] is False and got["missing"]


@pytest.mark.parametrize("name,ev_over,approvals", [
    ("assembled", {"assembled": False}, APPROVALS), ("build_tested", {"build_tested": False}, APPROVALS), ("licensing", {"licensing_ok": False}, APPROVALS),
    ("source parity", {"source_parity": {"local_chain_current": False, "links_not_current": ["source"]}}, APPROVALS),
    ("rights", {}, {"rights_confirmed": False, "upload_approved": True}), ("per-run approval", {}, {"rights_confirmed": True, "upload_approved": False}),
])
def test_assembly_build_licensing_parity_rights_and_the_per_run_approval_are_never_replaced_by_the_decision(name, ev_over, approvals):
    got = publish_mod.evaluate(PRE, approvals, evidence(owner=OWNER, **ev_over))
    assert got["may_upload"] is False and got["missing"], name


def test_an_owner_decision_cannot_stand_in_for_an_absent_or_satisfied_certificate():
    absent = publish_mod.evaluate(PRE, APPROVALS, dict(evidence(owner=OWNER), motion_certificate=None))
    assert absent["may_upload"] is False and absent["gate"]["gate"] == publish_mod.GATE_MOTION_CERTIFICATE
    satisfied = publish_mod.evaluate(PRE, APPROVALS, evidence(owner=OWNER, cert=dict(cert_mod.summarise(make_certificate()), satisfied=True, result="MOTION_CERTIFIED", required_failed=[])))
    assert satisfied["may_upload"] is True and satisfied["motion"]["owner_decision_valid"] is False
    invalid = publish_mod.evaluate(PRE, APPROVALS, evidence(owner=dict(OWNER, valid=False, problems=["blend_sha256 differs"])))
    assert invalid["may_upload"] is False and invalid["motion"]["owner_decision_problems"] == ["blend_sha256 differs"]


def test_the_summary_keeps_the_refusal_and_every_failed_gate_visible_beside_the_owners_words():
    manifest = {"avatar": {"id": "av", "name": "Lord Z"}, "publish": {"description": "Lord Z. Private Windows/PCVR avatar.", "tags": ["alien"]}}
    text = "\n".join(publish_mod.summary({}, manifest, evidence(owner=OWNER)))
    assert "MOTION CERTIFICATE MOTION_REFUSED" in text and "sweep_symmetry" in text and "OWNER DECISION   abc123" in text and QUOTE in text


# ------------------------------------------------------------------ the supported CLI and the publisher's evidence
class Args:
    def __init__(self, **kw):
        self.__dict__.update(dict(platform="pc", json=True, quote=QUOTE, quote_source=SOURCE, recorded_by="Claude, on the owner's instruction"))
        self.__dict__.update(kw)


def test_the_cli_records_one_decision_and_refuses_what_the_module_refuses(world, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_source_parity", lambda repo, man, platform: PARITY)
    assert cli._record_owner_decision(world["root"], world["manifest"], Args()) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["result"] == "RECORDED" and Path(out["path"]).is_file() and out["decision"]["certificate"]["result"] == "MOTION_REFUSED"
    assert cli._record_owner_decision(world["root"], world["manifest"], Args()) == 0 and json.loads(capsys.readouterr().out)["result"] == "UNCHANGED"
    put(world, reseal(world["cert"], subject_verified=False, subject_status="SUBJECT_UNVERIFIED"))
    assert cli._record_owner_decision(world["root"], world["manifest"], Args(quote=QUOTE + " again")) == 1
    assert json.loads(capsys.readouterr().out)["result"] == "REFUSED"


def test_the_publishers_evidence_carries_the_verified_decision_and_never_changes_the_certificate(world, monkeypatch):
    monkeypatch.setattr(cli, "_source_parity", lambda repo, man, platform: PARITY)
    ev_dir = world["root"] / "ev"
    ev_dir.mkdir()
    thumb = ev_dir / "thumbnail.png"
    thumb.write_bytes(b"png")
    before = cli._prior_evidence(ev_dir, thumb, "pc", repo_root=world["root"], manifest=world["manifest"])
    assert before["owner_decision"]["valid"] is False and before["motion_certificate"]["satisfied"] is False
    rec(world)
    after = cli._prior_evidence(ev_dir, thumb, "pc", repo_root=world["root"], manifest=world["manifest"])
    assert after["owner_decision"]["valid"] is True and after["motion_certificate"] == before["motion_certificate"]
    assert after["motion_certificate"]["result"] == "MOTION_REFUSED" and after["motion_certificate"]["required_failed"] == sorted(FAILED)


def test_the_new_module_has_no_way_to_write_or_rewrite_a_certificate_report_or_threshold():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(od))
    calls = {f"{n.func.value.id}.{n.func.attr}" for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)}
    assert not [c for c in calls if c.startswith(("store_mod.", "cert_mod.issue", "cert_mod.summarise"))] and "cert_mod.digest" in calls
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "store" not in imported and "gates" not in imported
    assigned = {t.value for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in [n.value] if isinstance(t, ast.Constant) and isinstance(t.value, str)}
    assert "MOTION_CERTIFIED" not in assigned and "PASS" not in assigned


# ------------------------------------------------------------------ the certificate gains a full-content hash and a real subject record
def test_certify_motion_hashes_the_full_content_before_it_stores_it():
    import inspect
    from factory.avatar import certify
    src = inspect.getsource(certify.certify_motion)
    assert src.index('certificate["certificate_content_sha256"]') < src.index('certificate["stored"] = store_mod.write(')
    assert '"certificate_content_sha256", "stored"' in src, "the hash excludes itself and the storage receipt, and nothing else"


class _Anatomy:
    avatar_id = "lord-z"


def test_a_facts_identity_record_from_the_sweep_run_makes_the_subject_verified_and_its_absence_does_not():
    repo = Path(__file__).resolve().parents[3]
    record = {"ok": True, "avatar_id": "lord-z", "requested_as": "lord-z", "resolved_to": "lord-z", "findings": [], "inspected": {"armature": "Beeruz_Armature"},
              "digests": {"skeleton_topology_digest": "a" * 64, "core_bone_set_digest": "b" * 64}}
    verified = cert_mod._check_subject(_Anatomy(), {"identity": record}, [], {}, repo)
    assert verified["verified"] is True and verified["status"] == cert_mod.SUBJECT_VERIFIED and verified["records_found"] == ["facts.identity"]
    assert cert_mod._check_subject(_Anatomy(), {}, [], {}, repo)["verified"] is False
    assert cert_mod._check_subject(_Anatomy(), {"identity": dict(record, ok=False, findings=[{"code": "FORBIDDEN_BONE"}])}, [], {}, repo)["verified"] is False
    other = cert_mod._check_subject(_Anatomy(), {"identity": dict(record, avatar_id="gumbo-gator", resolved_to="gumbo-gator", requested_as="gumbo-gator")}, [], {}, repo)
    assert other["verified"] is False and other["status"] == cert_mod.SUBJECT_REFUSED


def test_the_sweep_run_records_who_is_open_in_the_scene_it_measured():
    rs = (Path(__file__).resolve().parents[3] / "blender_scripts" / "authoring" / "motion" / "run_sweeps.py").read_text(encoding="utf-8")
    assert "identity_subject.identify(avatar_id" in rs and 'facts["identity"] = subject' in rs
    assert rs.index("identity_subject.identify(") < rs.index("eyes = eye_sweep.run("), "the subject is taken before the eye sweep re-opens the blend"
