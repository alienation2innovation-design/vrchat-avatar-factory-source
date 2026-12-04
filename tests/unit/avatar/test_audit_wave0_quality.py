"""Audit 2026-11-12 (builds/_audit/2026-11-12-pipeline-c112785d), wave 0, quality findings Q1-Q4 and Q6: the audit's reproduced counterexamples as regression tests.

Every counterexample is a record that WOULD pass a reader that believes what it is told; each is paired with a control that must keep passing, so the fix is not "always refuse".
No application is launched: the writer boundary is exercised through factory.avatar.blender_lock.run_registered with the process replaced by a fake."""
import copy
import json
import subprocess

import pytest

from factory.avatar import blender_lock as BL
from factory.avatar import reference_package as RP
from factory.avatar import region_mechanics as RM
from factory.qa import approval_readiness as AR
from tests.unit.avatar import reference_fixtures as RF
from tests.unit.avatar.test_region_mechanics import REPO, good_record, repo  # noqa: F401  (fixture)
from tests.unit.qa import test_approval_readiness as QR
from tools.phase import plan_gate, preservation_gate as PG, writer_gate


# ---- Q1: mechanics may not verify on unsupported joint, axis or deformation claims ---------------------------------------------------------------------
def test_q1_control_a_complete_record_still_verifies(repo):  # noqa: F811
    s = RM.status(repo, good_record(repo))
    assert s["overall"] == RM.VERIFIED and RM.problems(repo, good_record(repo)) == []


def test_q1_a_record_with_no_existing_joint_transform_is_a_gap_not_verified(repo):  # noqa: F811
    rec = good_record(repo)
    del rec["joints"][0]["existing"]
    s = RM.status(repo, rec)
    assert s["overall"] == RM.NOT_VERIFIED and s["classes"]["anatomical"] == RM.GAP and s["action"] == "VERIFY"
    assert any("no existing joint" in g for g in s["gaps"]), s["gaps"]


def test_q1_axes_that_only_say_measured_are_a_gap(repo):  # noqa: F811
    rec = good_record(repo)
    rec["joints"][0]["axes"] = {"status": "MEASURED"}                                              # the audit's fixture: a status word and nothing measured
    s = RM.status(repo, rec)
    assert s["overall"] == RM.NOT_VERIFIED and s["classes"]["anatomical"] == RM.GAP and s["action"] == "VERIFY"
    assert any("axes" in g and "hip" in g for g in s["gaps"]), s["gaps"]
    bad = good_record(repo)
    bad["joints"][0]["axes"]["vectors"] = {"flexion": [0.0, 0.0, 0.0]}                             # a vector that points nowhere is not an axis
    assert RM.status(repo, bad)["classes"]["anatomical"] == RM.GAP
    nan = good_record(repo)
    nan["joints"][0]["axes"]["vectors"] = {"flexion": [float("nan"), 0.0, 1.0]}
    assert RM.status(repo, nan)["classes"]["anatomical"] == RM.GAP


def test_q1_one_unsupported_deformation_pass_does_not_cover_every_movement(repo):  # noqa: F811
    rec = good_record(repo)
    rec["evidence"]["deformation"] = [{"id": "raise-deformation", "subject_sha256": rec["candidate"]["sha256"], "motion_test": "runtime-raise", "result": "PASS"}]   # the audit's row: no artifact
    s = RM.status(repo, rec)
    assert s["overall"] == RM.NOT_VERIFIED and s["classes"]["deformation"] == RM.GAP and s["action"] == "VERIFY"
    assert any("deformation" in g and "evidence" in g for g in s["gaps"]), s["gaps"]
    one = good_record(repo)
    one["evidence"]["deformation"] = [e for e in one["evidence"]["deformation"] if e["motion_test"] == "runtime-raise"]                                              # real evidence, one family only
    s = RM.status(repo, one)
    assert s["classes"]["deformation"] == RM.GAP and any("flexion_extension" in g and "axial_rotation" in g for g in s["gaps"]), s["gaps"]


def test_q1_deformation_evidence_of_another_candidate_or_another_result_is_not_evidence(repo):  # noqa: F811
    rec = good_record(repo)
    row = rec["evidence"]["deformation"][0]
    p = repo / row["evidence"]["path"]
    doc = json.loads(p.read_text("utf-8"))
    doc["candidate_sha256"] = "b" * 64
    p.write_text(json.dumps(doc), "utf-8")
    row["evidence"]["sha256"] = RF.sha_of(p)                                                        # re-bound: only the CONTENT is wrong
    s = RM.status(repo, rec)
    assert s["classes"]["deformation"] == RM.GAP and s["overall"] == RM.NOT_VERIFIED


def test_q1_control_a_failing_deformation_still_fails_and_a_misplaced_joint_still_fails(repo):  # noqa: F811
    rec = good_record(repo)
    row = rec["evidence"]["deformation"][0]
    p = repo / row["evidence"]["path"]
    doc = json.loads(p.read_text("utf-8"))
    doc["result"] = "FAIL"
    p.write_text(json.dumps(doc), "utf-8")
    row.update(result="FAIL")
    row["evidence"]["sha256"] = RF.sha_of(p)
    assert RM.status(repo, rec)["classes"]["deformation"] == RM.FAILED
    mis = good_record(repo)
    mis["joints"][0]["existing"]["location_m"] = [0.19, 0.06, 0.82]
    assert RM.status(repo, mis)["classes"]["anatomical"] == RM.FAILED


# ---- Q2: a demonstrated method must have produced an existing result, and the inspected images must be captures of that result ---------------------------
@pytest.fixture()
def refs(tmp_path):
    RF.contracts(tmp_path)
    RF.put(tmp_path, "assets/candidate.blend", b"synthetic candidate")
    return tmp_path


def _applied(refs, pkg):
    RF.write_package(refs, pkg)
    return RP.authoring_preflight(refs, "avatar-a", "forearm-left", pkg["candidate"]["sha256"])


def test_q2_control_a_demonstration_with_a_real_result_and_its_captures_is_accepted(refs):
    pkg = RF.good_package(refs)
    assert RP.problems(refs, pkg) == [] and _applied(refs, pkg) == []


def test_q2_a_made_up_result_hash_demonstrates_nothing(refs):
    pkg = RF.good_package(refs)
    RF.bind_demonstration(refs, pkg, mutate=lambda d: d["result"].update(sha256="6" * 64))        # the audit's counterexample
    assert any("result" in p for p in RP.problems(refs, pkg)), RP.problems(refs, pkg)
    assert any("no demonstrated recipe" in w for w in _applied(refs, pkg))
    nopath = RF.good_package(refs)
    RF.bind_demonstration(refs, nopath, mutate=lambda d: d["result"].pop("path"))
    assert any("result" in p and "path" in p for p in RP.problems(refs, nopath))


def test_q2_reference_images_are_not_captures_of_the_result(refs):
    pkg = RF.good_package(refs)

    def reference_only(d):                                                                         # the pre-fix fixture: the package's own reference images offered as the inspected result
        d["inspected"]["images"] = [{"path": v["path"], "sha256": v["sha256"], "view": v["view"], "role": "result"} for v in pkg["visual_references"]]
    RF.bind_demonstration(refs, pkg, mutate=reference_only)
    why = RP.problems(refs, pkg)
    assert any("reference" in p and "result" in p for p in why), why
    assert any("no demonstrated recipe" in w for w in _applied(refs, pkg))


def test_q2_captures_of_other_geometry_are_not_captures_of_the_result(refs):
    pkg = RF.good_package(refs)

    def other_render(d):
        native = json.loads((refs / d["inspected"]["render_identity"]["path"]).read_text("utf-8"))
        native["body"]["blend_sha256"] = "7" * 64                                                  # the renderer drew something else
        d["inspected"]["render_identity"] = RF.put(refs, d["inspected"]["render_identity"]["path"], native)
    RF.bind_demonstration(refs, pkg, mutate=other_render)
    assert any("render" in p and "result" in p for p in RP.problems(refs, pkg)), RP.problems(refs, pkg)


def test_q2_control_an_empty_record_is_still_refused(refs):
    pkg = RF.good_package(refs)
    RF.bind_demonstration(refs, pkg, raw=b"{}")
    assert RP.demonstration_problems(refs, pkg, pkg["recipes"][0])


# ---- Q3: a target is ready only for the candidate that will receive it ---------------------------------------------------------------------------------
def _target(tmp_path):
    sha, root, index = QR.evidence(tmp_path, kind="target", purpose="shape_target")
    return sha, root, lambda: AR.status(tmp_path, "test-cat", sha, "forearm", purpose="shape_target", subject_kind="target")


def test_q3_control_a_target_bound_to_its_recipient_is_ready_for_internal_offer(tmp_path):
    sha, root, status = _target(tmp_path)
    s = status()
    assert s["state"] == "READY_FOR_GARY" and s["problems"] == [], s["problems"]


def test_q3_a_package_of_another_candidate_makes_the_target_stale(tmp_path):
    sha, root, status = _target(tmp_path)
    assert status()["state"] == "READY_FOR_GARY"
    path = RP.record_path(tmp_path, "test-cat", "forearm")
    p = json.loads(path.read_text("utf-8"))
    new = "d" * 64                                                                                 # the audit's substitution: package now describes candidate B, target / capture / reviews unchanged
    p["candidate"]["sha256"] = new
    for lm in p["landmarks"]:
        lm["source"]["asset_sha256"] = new
    for m in p["dimensions"]["measurements"]:
        m["measured_on_sha256"] = new
    RF.bind_demonstration(tmp_path, p)
    RF.write_package(tmp_path, p)
    s = status()
    assert s["state"] != "READY_FOR_GARY" and s["approval_request_allowed"] is False
    assert any("STALE" in w or "describes candidate" in w for w in s["problems"]), s["problems"]


def test_q3_a_target_that_names_no_recipient_or_no_measured_fit_is_not_ready(tmp_path):
    sha, root, status = _target(tmp_path)

    def strip(key):
        def fn(manifest):
            manifest.pop(key)
        return fn
    for key, word in (("recipient", "recipient"), ("alignment", "alignment")):
        t = tmp_path / key
        sha2, root2, index2 = QR.evidence(t, kind="target", purpose="shape_target", mutate_target=strip(key))
        s = AR.status(t, "test-cat", sha2, "forearm", purpose="shape_target", subject_kind="target")
        assert s["state"] != "READY_FOR_GARY" and any(word in w for w in s["problems"]), (key, s["problems"])


def test_q3_a_fit_measured_on_another_recipient_or_missing_a_protected_interface_is_refused(tmp_path):
    def other_recipient(manifest, fit):
        fit["recipient_sha256"] = "e" * 64

    def missing_interface(manifest, fit):
        fit["interfaces"].pop("wrist")
    for n, fn in enumerate((other_recipient, missing_interface)):
        t = tmp_path / str(n)
        sha2, root2, index2 = QR.evidence(t, kind="target", purpose="shape_target", mutate_fit=fn)
        s = AR.status(t, "test-cat", sha2, "forearm", purpose="shape_target", subject_kind="target")
        assert s["state"] != "READY_FOR_GARY" and any("fit" in w for w in s["problems"]), s["problems"]


# ---- Q4: a present but unreadable component declaration is not "no protection" --------------------------------------------------------------------------
def test_q4_declaration_distinguishes_absent_undeclared_and_invalid(tmp_path):
    d = tmp_path / "avatar-projects/p"
    d.mkdir(parents=True)
    assert PG.declaration(tmp_path, "nobody") is None                                              # no coverage file: the documented component-free product
    (d / "coverage.json").write_text(json.dumps({"obligations": []}), "utf-8")
    assert PG.declaration(tmp_path, "p") is None                                                   # readable, declares no components: still component-free
    (d / "coverage.json").write_text(json.dumps({"components": {"parts": [{"id": "body"}]}}), "utf-8")
    assert PG.declaration(tmp_path, "p") == {"parts": [{"id": "body"}]}
    for bad in ("{broken", json.dumps([1, 2]), json.dumps({"components": "all"}), json.dumps({"components": {"parts": "body"}})):
        (d / "coverage.json").write_text(bad, "utf-8")
        with pytest.raises(PG.DeclarationInvalid):
            PG.declaration(tmp_path, "p")


class _Proc:
    pid = 4242
    returncode = 0

    def communicate(self):
        return b"", b""


@pytest.fixture()
def boundary(tmp_path, monkeypatch):
    """the real writer boundary (blender_lock.run_registered) with the application replaced by a fake that records every launch"""
    monkeypatch.setenv("AF_BLENDER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(plan_gate, "check", lambda *a, **k: None)
    monkeypatch.setattr(writer_gate, "grant", lambda *a, **k: None)
    monkeypatch.setattr(writer_gate, "classify", lambda script, repo_root=None: {"class": "non_visible"})
    snaps = []
    monkeypatch.setattr(PG, "snapshot_of", lambda blend, repo_root=None: snaps.append(str(blend)) or (_ for _ in ()).throw(AssertionError("no snapshot may be taken")))
    launched = []
    monkeypatch.setattr(BL.subprocess, "Popen", lambda cmd, **kw: launched.append(cmd) or _Proc())
    (tmp_path / "avatar-projects/p").mkdir(parents=True)
    src = tmp_path / "candidate.blend"
    src.write_bytes(b"candidate")

    def run(product="p"):
        sp = tmp_path / "spec.json"
        sp.write_text(json.dumps({"product": product, "blend": str(src), "out_blend": str(tmp_path / "successor.blend"), "report": str(tmp_path / "report.json"),
                                  "mutable_scope": [{"component": "hand_left", "data_types": ["weights"], "rows": "all"}]}), "utf-8")
        return BL.run_registered(["blender", "-b", "--python", "tools/phase/fake_writer.py", "--", str(sp)], "t", repo_root=tmp_path)
    return {"run": run, "launched": launched, "snaps": snaps, "tmp": tmp_path}


def test_q4_a_registered_writer_on_a_malformed_declaration_is_refused_before_any_process(boundary):
    (boundary["tmp"] / "avatar-projects/p/coverage.json").write_text("{broken", "utf-8")
    with pytest.raises(writer_gate.GateRefused, match="coverage.json"):
        boundary["run"]()
    assert boundary["launched"] == [] and boundary["snaps"] == []


def test_q4_control_a_component_free_product_keeps_its_documented_behaviour(boundary):
    boundary["run"]("nobody")                                                                      # no coverage file at all: not gated here, the writer runs
    assert len(boundary["launched"]) == 1 and boundary["snaps"] == []


# ---- Q6: hash-bound reference evidence reproduces from a clean checkout ---------------------------------------------------------------------------------
def _git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, timeout=60)


def test_q6_every_tracked_file_a_reference_package_binds_hashes_the_same_in_git_as_the_package_says():
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    import hashlib
    checked = 0
    for pkg_path in sorted((REPO / "avatar-projects").glob("*/reference-package/*.json")):
        if pkg_path.stem in RP.NOT_PACKAGES:
            continue
        pkg = json.loads(pkg_path.read_text("utf-8"))
        for label, path, sha in RP._bound_files(pkg):
            rel = str(path or "").split("#")[0]
            if not rel or _git("ls-files", "--error-unmatch", rel).returncode != 0:
                continue                                                                           # not a tracked file (kept outside the repository): nothing a checkout could change
            blob = _git("show", ":" + rel)
            assert blob.returncode == 0
            assert hashlib.sha256(blob.stdout).hexdigest() == sha, "%s: %s is stored in git with other bytes than the package binds (line-ending conversion?)" % (pkg_path.name, rel)
            eol = _git("ls-files", "--eol", rel).stdout.decode()
            assert "attr/-text" in eol, "%s must be pinned -text so a checkout cannot rewrite hash-bound bytes: %s" % (rel, eol)
            checked += 1
    assert checked > 0
