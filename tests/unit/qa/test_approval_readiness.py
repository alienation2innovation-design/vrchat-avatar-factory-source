"""Approval solicitation is earned by current scoped image reviews, never by a PASS label."""
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from factory.qa import approval_readiness as R


def ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return ref(path)


def declare(repo, product, region, region_type="garment"):
    """The avatar's OWN declaration of the scope under review (since 2026-11-15 a scope nothing declares has unknown form coverage and is held: factory.qa.region_form).  The
    generic fixture declares its scope a garment (no body-part form check applies), so these tests stay about the review evidence; a project entry a test wrote itself is kept."""
    import shutil
    from factory.qa import region_form
    from tests.unit.avatar import reference_fixtures as RF
    from factory.generation import part_scan
    for rel in (RF.RP.CONTRACT, RF.RM.CONTRACT, region_form.CONTRACT, part_scan.CONTRACT):
        if not (repo / rel).is_file():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(RF.REPO / rel, repo / rel)
    pj = repo / "avatar-projects" / product / "PROJECT.json"
    if not pj.exists():
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps({"avatar_id": product, "surface_scopes": [{"region": region, "region_type": region_type, "declared_by": "fixture", "why": "the scope under review"}]}), encoding="utf-8")


def evidence(repo, product="test-cat", region="forearm", *, subject=None, purpose="appearance", kind="candidate", identity_kind="file_sha256", subject_sha=None, rendered_subject=None,
             reference_package=True, mutate_target=None, mutate_fit=None, declare_type="garment", inventory=True):
    """`inventory`: since 2026-11-18 a subject whose saved file is a scene / model format owes a dependency inventory bound to its bytes.  The fixture's toy files read
    nothing outside themselves, so the ready fixture carries the VERIFIED SELF-CONTAINED form (zero-dependency manifest + bound read-back with zero references, written by
    the real save-side helper) in the packet, and the capture and both reviews are bound to it.  `inventory=False` is the fixture of a subject whose inventory was omitted."""
    root = repo / "evidence" / product / region
    root.mkdir(parents=True, exist_ok=True)
    if declare_type:
        declare(repo, product, region, declare_type)
        try:                                                                # a project entry the test wrote itself decides the type: the fixture package follows the avatar's declaration
            rows = json.loads((repo / "avatar-projects" / product / "PROJECT.json").read_text(encoding="utf-8")).get("surface_scopes") or []
            declare_type = next((r["region_type"] for r in rows if r.get("region") == region), declare_type)
        except (OSError, ValueError, KeyError, AttributeError):
            pass
    if kind == "target" and reference_package:
        # A proposed target is offered only against its scope's reference package (factory.avatar.reference_package.approval_block, stage target_approval): the ready fixture has a
        # complete one.  `reference_package=False` is the fixture of a target whose scope has none.
        # The package describes the RECIPIENT: the candidate the target would be applied to (audit 2026-11-12 Q3).
        from tests.unit.avatar import reference_fixtures as RF
        recipient = root / "recipient.blend"
        recipient.write_bytes(b"recipient candidate " + product.encode() + region.encode())
        RF.install(repo, product, region, ref(recipient)["sha256"], region_type=declare_type or "limb_segment")
    if subject is None:
        subject = root / "subject.blend"
        subject.write_bytes(b"distinct candidate " + product.encode() + region.encode())
    sha = subject_sha or ref(subject)["sha256"]
    design = save(root / "design.json", {"design": "preserve declared character and interfaces"})
    source = root / "source.glb"
    source.write_bytes(b"source reference")
    if kind == "target":
        subject = root / "target.json"
        recipient = root / "recipient.blend"
        if not recipient.exists():
            recipient.write_bytes(b"recipient candidate " + product.encode() + region.encode())
        fit = {"schema": "af-target-fit/1", "recipient_sha256": ref(recipient)["sha256"], "target_sha256": ref(source)["sha256"],
               "interfaces": {"wrist": {"max_deviation_mm": 0.0}, "elbow": {"max_deviation_mm": 0.2}}}
        manifest = {"schema": "af-visual-target/1", "product": product, "scope": region, "rendered_subject": ref(source), "recipient": ref(recipient),
                    "alignment": {"scale": 1, "anchor": "wrist"}, "protected_interfaces": ["wrist", "elbow"]}
        if mutate_fit:
            mutate_fit(manifest, fit)
        manifest["alignment"]["fit_evidence"] = save(root / "fit.json", fit)
        if mutate_target:
            mutate_target(manifest)
        save(subject, manifest)
        sha = ref(subject)["sha256"]
    binding = {"product": product, "scope": region, "purpose": purpose, "subject_kind": kind, "candidate_sha256": sha}
    dep = {}
    if inventory:
        from factory.avatar import candidate_dependencies as CD
        try:
            saved = Path(json.loads(subject.read_text(encoding="utf-8"))["rendered_subject"]["path"]) if kind == "target" else subject
        except (OSError, ValueError, KeyError, TypeError):
            saved = None                                                    # a manifest a test broke on purpose: the saved file is not established and nothing is inventoried
        if saved is not None and CD.external_reference_capability(saved)[0] == CD.CARRIES:
            # one deps root per saved file: a test that reviews a second candidate in the same folder gets that candidate's own inventory (written once, never replaced)
            inv = CD.write_inventory(saved, "v001", root / "deps" / CD.sha256_file(saved)[:12], [])
            dep = {"candidate_dependencies": {"manifest": inv["manifest"], "saved_file_references": inv["saved_file_references"]},
                   "candidate_binding": CD.evidence_binding(json.loads(Path(inv["manifest"]["path"]).read_text(encoding="utf-8")))}
    bound = {"candidate_binding": dep["candidate_binding"]} if dep else {}
    images = []
    for i, view in enumerate(("front", "side", "back", "detail")):
        path = root / (view + ".png")
        im = Image.new("RGB", (32, 32), (80, 100, 140))
        im.putpixel((i, i), (255, 0, 0))
        im.save(path)
        images.append({"view": view, "image": ref(path)})
    native_subject = ref(rendered_subject or (source if kind == "target" else subject))
    native = save(root / "native.json", {"schema": "af-render-identity/2", "mode": "PRODUCTION_FULL_MATERIAL",
        "body": {"blend": native_subject["path"], "blend_sha256": native_subject["sha256"], "textures": [images[0]["image"]]},
        "target_manifest": ref(subject) if kind == "target" else None,
        "views": [{"name": im["view"], "file": im["image"]["path"], "sha256": im["image"]["sha256"],
                   "camera": {"dir": d, "ortho_scale": 1, "dist": 2}} for im, d in zip(images, [[0,-1,0], [1,0,0], [0,1,0], [0,-1,0]])]})
    capture = save(root / "capture.json", {"schema": "af-approval-capture/1", **binding,
        "subject": ref(subject), "dependencies": [ref(source), design], "images": images,
        "application": "fixture renderer", "treatment": "textured", "render_identity": native, **bound})
    packet = save(root / "packet.json", {"schema": "af-approval-packet/1", **binding,
        "subject": ref(subject), "identity_kind": identity_kind, "author_id": "author-session", "references": [ref(source), design],
        "capture_run": capture, "requirements": "No twisted form or damaged protected wrist; keep character design.",
        **({"candidate_dependencies": dep["candidate_dependencies"]} if dep else {})})
    reviews = []
    for role, worker in (("author", "author-session"), ("independent", "reviewer-session")):
        reviews.append(save(root / (role + ".json"), {"schema": "af-inspection/1", **binding, **bound,
            "packet": packet, "worker": {"id": worker, "kind": role}, "capture_run": capture,
            "views": [{**v, "verdict": "CLEAN", "notes": "Surface and interface are readable in this view."} for v in images],
            "checks": {check: {"verdict": "PASS", "notes": "Compared against the declared target and protected interface.",
                       "views": ["front", "side", "back", "detail"]} for check in R.required_checks(purpose)}}))
    index = R.record_path(repo, product, sha, region, purpose=purpose, subject_kind=kind)
    save(index, {"schema": "af-approval-readiness/1", "packet": packet, "reviews": reviews})
    return sha, root, index


def check(repo, product="test-cat", region="forearm", **kw):
    sha, root, index = evidence(repo, product, region, **kw)
    return sha, root, index, lambda: R.status(repo, product, sha, region,
        purpose=kw.get("purpose", "appearance"), subject_kind=kw.get("kind", "candidate"))


def replace_review(root, index, role, mutate):
    path = root / (role + ".json")
    doc = json.loads(path.read_text())
    mutate(doc)
    updated = save(path, doc)
    pointer = json.loads(index.read_text())
    pointer["reviews"][0 if role == "author" else 1] = updated
    save(index, pointer)


def refresh_capture(root, index, mutate_capture=None, mutate_native=None):
    """Resign dependencies so negative tests exercise content, not stale hashes."""
    capture = json.loads((root / "capture.json").read_text())
    if mutate_native:
        native = json.loads((root / "native.json").read_text())
        mutate_native(native)
        capture["render_identity"] = save(root / "native.json", native)
    if mutate_capture:
        mutate_capture(capture)
    cap_ref = save(root / "capture.json", capture)
    packet = json.loads((root / "packet.json").read_text())
    packet["capture_run"] = cap_ref
    packet_ref = save(root / "packet.json", packet)
    pointer = json.loads(index.read_text())
    pointer["packet"] = packet_ref
    for i, role in enumerate(("author", "independent")):
        review = json.loads((root / (role + ".json")).read_text())
        review.update(packet=packet_ref, capture_run=cap_ref)
        for row in review["views"]:
            row["image"] = next(r["image"] for r in capture["images"] if r["view"] == row["view"])
        pointer["reviews"][i] = save(root / (role + ".json"), review)
    save(index, pointer)


@pytest.mark.parametrize("product,region", [("test-cat", "forearm"), ("test-bird", "wing"), ("test-robot", "wheel"), ("test-human", "trousers")])
def test_any_avatar_or_part_needs_both_live_reviews(tmp_path, product, region):
    sha, root, index, read = check(tmp_path, product, region)
    assert read()["approval_request_allowed"]
    assert read()["state"] == "READY_FOR_GARY"
    (root / "independent.json").unlink()
    result = read()
    assert not result["approval_request_allowed"]
    assert result["owner"] == "Lead"
    assert result["diagnostic_viewable"]


def test_no_record_or_pass_string_is_not_readiness(tmp_path):
    result = R.status(tmp_path, "test-cat", "a" * 64, "forearm")
    assert result["state"] == "INTERNAL_REVIEW_REQUIRED"
    path = R.record_path(tmp_path, "test-cat", "a" * 64, "forearm")
    save(path, {"status": "PASS"})
    assert not R.status(tmp_path, "test-cat", "a" * 64, "forearm")["approval_request_allowed"]


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(product="other-avatar"),
    lambda d: d.update(scope="hand"),
    lambda d: d.update(candidate_sha256="a" * 64),
    lambda d: d.update(subject_kind="target"),
    lambda d: d["worker"].update(id="author-session"),
    lambda d: d["checks"].pop("form"),
    lambda d: d["checks"]["form"].update(verdict="FAIL"),
    lambda d: d["checks"]["interfaces"].update(verdict="UNVERIFIED"),
    lambda d: d["views"][0].update(verdict="DEFECT"),
    lambda d: d["views"][0].update(notes=""),
    lambda d: d.update(views=d["views"][:1]),
    lambda d: d["checks"]["form"].update(views=["not-a-view"]),
])
def test_a_failing_or_inadequate_review_cannot_ask_gary(tmp_path, mutation):
    _, root, index, read = check(tmp_path)
    replace_review(root, index, "independent", mutation)
    assert not read()["approval_request_allowed"]


@pytest.mark.parametrize("name", ["subject.blend", "source.glb", "design.json", "front.png", "capture.json", "packet.json", "independent.json"])
def test_every_read_rechecks_all_inputs(tmp_path, name):
    _, root, _, read = check(tmp_path)
    assert read()["approval_request_allowed"]
    with (root / name).open("ab") as f:
        f.write(b"changed")
    assert not read()["approval_request_allowed"]


def test_target_is_separate_from_candidate_and_does_not_require_runtime(tmp_path):
    sha, _, _, read = check(tmp_path, kind="target", purpose="shape_target")
    assert read()["approval_request_allowed"]
    assert not R.status(tmp_path, "test-cat", sha, "forearm")["approval_request_allowed"]


def test_rejection_cannot_be_cleared_by_new_clean_review(tmp_path):
    sha, _, _, read = check(tmp_path)
    save(tmp_path / "avatar-projects/test-cat/candidate-rulings.json", {"rulings": [
        {"sha256": sha, "ruling": "REJECTED", "basis": "twisted forearm"}]})
    assert not read()["approval_request_allowed"]


def test_corrupt_index_fails_closed_without_deleting_evidence(tmp_path):
    _, root, index, read = check(tmp_path)
    index.write_text("{bad json")
    assert not read()["approval_request_allowed"]
    assert (root / "front.png").is_file()


def test_unreadable_rejection_history_remains_internal_work(tmp_path):
    _, _, _, read = check(tmp_path)
    history = tmp_path / "chronicle/test-cat/events.jsonl"
    history.parent.mkdir(parents=True)
    history.write_text('{"torn":')
    result = read()
    assert result["state"] == "INTERNAL_REVIEW_REQUIRED"
    assert not result["approval_request_allowed"]
    assert "history" in str(result["problems"])


def test_appearance_cannot_borrow_a_clay_review(tmp_path):
    _, root, index, read = check(tmp_path)
    refresh_capture(root, index, lambda c: c.update(treatment="clay"))
    assert not read()["approval_request_allowed"]
    assert "material views" in str(read()["problems"])


@pytest.mark.parametrize("mutate,reason", [
    (lambda d: d["views"][0]["camera"].update(dir=[0, 1, 0]), "claimed view"),
    (lambda d: d["body"].update(blend_sha256="b" * 64), "requested subject"),
    (lambda d: d.update(mode="CLAY"), "cannot establish appearance"),
    (lambda d: d["body"].update(textures=[]), "bound textures"),
    (lambda d: d.update(schema="unknown/1"), "not qualified"),
])
def test_native_producer_evidence_is_rechecked_not_just_labels(tmp_path, mutate, reason):
    _, root, index, read = check(tmp_path)
    refresh_capture(root, index, mutate_native=mutate)
    assert not read()["approval_request_allowed"]
    assert reason in str(read()["problems"])


def test_one_image_renamed_four_views_cannot_pass_even_with_fresh_reviews(tmp_path):
    _, root, index, read = check(tmp_path)
    def reuse(c):
        for row in c["images"][1:]:
            row["image"] = c["images"][0]["image"]
            row["render_view"] = "front"
    refresh_capture(root, index, reuse)
    assert "duplicate image" in str(read()["problems"])


@pytest.mark.parametrize("kind", ["candidate", "target"])
def test_subject_cannot_be_just_a_texture_dependency(tmp_path, kind):
    _, root, index, read = check(tmp_path, kind=kind)
    other = root / "other.blend"
    other.write_bytes(b"another model")
    def wrong_model(native):
        body = native["body"]
        body["textures"].append({"path": body["blend"], "sha256": body["blend_sha256"]})
        body.update(blend=str(other), blend_sha256=ref(other)["sha256"])
    refresh_capture(root, index, mutate_native=wrong_model)
    assert not read()["approval_request_allowed"]
    assert "requested subject" in str(read()["problems"])


@pytest.mark.parametrize("coverage", [
    {"required_regions": None, "coverage": "UNDECLARED"},
    {"required_regions": ["forearm"], "coverage_gap": "anatomy cannot be resolved"},
    {"required_regions": ["forearm", "shoulder"]},
])
def test_whole_avatar_motion_needs_known_complete_anatomy(tmp_path, monkeypatch, coverage):
    from factory.avatar import region_mechanics
    _, _, _, read = check(tmp_path, region="whole-avatar", purpose="motion")
    monkeypatch.setattr(region_mechanics, "product_status", lambda *a: {
        "regions": {"forearm": {"overall": region_mechanics.VERIFIED}}, **coverage})
    assert not read()["approval_request_allowed"]
    assert "coverage" in str(read()["problems"])


def test_whole_avatar_cannot_hide_a_serious_part_defect(tmp_path):
    sha, _, _, read = check(tmp_path, region="whole-avatar")
    path = tmp_path / "contracts/pipeline/visual-observations.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"kind": "observation", "id": "bad-arm", "product": "test-cat",
        "candidate_sha256": sha, "component": "forearm", "severity": "SERIOUS"}) + "\n")
    assert read()["state"] == "REWORK_REQUIRED"


def test_direct_chronicle_request_cannot_bypass_internal_review(tmp_path):
    from factory.chronicle.writer import Chronicle
    from factory.chronicle.event import ChronicleError
    ch = Chronicle(tmp_path, "test-cat")
    with pytest.raises(ChronicleError, match="internal visual review"):
        ch.append("visual_review_requested", actor_type="lead", status="REPORTED",
            subject={"path": "candidate", "sha256": "a" * 64}, component_id="forearm", admitted_by="lead")
    assert not ch.read()
    sha, _, _, _ = check(tmp_path)
    ch.append("visual_review_requested", actor_type="lead", status="REPORTED",
        subject={"path": "candidate", "sha256": sha}, component_id="forearm", admitted_by="lead")
    assert len(ch.read()) == 1


def test_a_recorded_gary_rejection_blocks_only_its_live_scope(tmp_path):
    from factory.chronicle.writer import Chronicle
    sha, _, _, read = check(tmp_path)
    ch = Chronicle(tmp_path, "test-cat")
    ch.append("decided", actor_type="gary", status="REPORTED",
        subject={"path": "candidate", "sha256": sha}, component_id="hand",
        decision={"verdict": "REJECT_VISUAL"}, admitted_by="lead", logical_key="fixture-hand",
        user_quote="fixture rejection", evidence_path="fixture-user-feedback")
    assert read()["approval_request_allowed"]
    ch.append("decided", actor_type="gary", status="REPORTED",
        subject={"path": "candidate", "sha256": sha}, component_id="forearm",
        decision={"verdict": "REJECT_VISUAL"}, admitted_by="lead", logical_key="fixture-forearm",
        user_quote="fixture rejection", evidence_path="fixture-user-feedback")
    assert read()["state"] == "REWORK_REQUIRED"


def test_motion_request_cannot_use_static_reviews_alone(tmp_path):
    _, _, _, read = check(tmp_path, purpose="motion")
    assert not read()["approval_request_allowed"]
    assert "mechanics evidence" in str(read()["problems"])


def test_missing_readiness_refuses_before_component_transaction_writes(tmp_path):
    from types import SimpleNamespace
    from factory.components import review
    receipt = SimpleNamespace(candidate_sha256="a" * 64)
    with pytest.raises(review.ReviewError, match="internal visual review"):
        review.file_visual_request(receipt, gate="test-gate", component_id="forearm", plan_path="plan.json",
            plan_sha="b" * 64, request_id="r", expected_published="published", selector_path="selector.json",
            out="out", result="result.json", repo_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


# ---- Lead integration (2026-11-12): a missing review reads as a sentence, and Gary's rulings on proposed targets are honoured ----
def _target_rulings(repo, text):
    p = repo / "avatar-projects/p/diagnostics/2026-11-12-forearm-target/rulings.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_a_subject_with_no_review_at_all_says_so_plainly(tmp_path):
    from factory.qa import approval_readiness as AR
    from tests.unit.avatar import reference_fixtures as RF
    RF.contracts(tmp_path)
    s = AR.status(tmp_path, "p", "c" * 64, "forearm-left", purpose="shape_target", subject_kind="target")
    assert s["state"] == "INTERNAL_REVIEW_REQUIRED" and not s["approval_request_allowed"] and s["diagnostic_viewable"]
    assert s["problems"][1].startswith("FORM COVERAGE UNKNOWN: forearm-left is not a region of the anatomy contract of p")       # nothing this avatar declares names the scope: held, never assumed inapplicable
    del s["problems"][1]
    assert s["problems"] == ["no internal visual review is recorded for this exact subject, scope and purpose",                    # ...and, for a target, its scope has no reference package
                             "reference package: no reference package for p / forearm-left (avatar-projects/p/reference-package/forearm-left.json): offering a proposed target needs "
                             "this avatar's own references first"]
    # (2026-11-18) nothing establishes the saved file, so its dependency inventory is UNKNOWN: reported in its own block, never assumed self-contained
    assert s["candidate_dependencies"]["applicable"] == "UNKNOWN" and s["candidate_dependencies"]["inventory"] == "UNKNOWN" and not s["candidate_dependencies"]["self_contained"]
    assert "the dependency inventory is unknown" in s["candidate_dependencies"]["problems"][0]
    candidate = AR.status(tmp_path, "p", "c" * 64, "forearm-left")                                                                 # a candidate is not read against the package
    assert candidate["problems"][0] == "no internal visual review is recorded for this exact subject, scope and purpose" and "reference_package" not in candidate
    assert len(candidate["problems"]) == 2 and candidate["problems"][1].startswith("FORM COVERAGE UNKNOWN")


def test_a_fully_reviewed_target_is_not_offered_while_its_scope_has_no_reference_package(tmp_path):
    """Codex review 2026-11-12, gap 2: complete author and independent reviews computed READY_FOR_GARY for a target whose scope had no reference package at all."""
    from tests.unit.avatar import reference_fixtures as RF
    RF.contracts(tmp_path)
    sha, root, _ = evidence(tmp_path, "test-cat", "forearm-left", purpose="shape_target", kind="target", reference_package=False)
    q = dict(purpose="shape_target", subject_kind="target")
    held = R.status(tmp_path, "test-cat", sha, "forearm-left", **q)
    assert held["state"] == "INTERNAL_REVIEW_REQUIRED" and not held["approval_request_allowed"] and held["reference_package"]["package"] == "MISSING"
    assert len(held["problems"]) == 1 and held["problems"][0].startswith("reference package: no reference package for test-cat / forearm-left")
    with pytest.raises(R.NotReady, match="no reference package for test-cat / forearm-left"):
        R.require(tmp_path, "test-cat", sha, "forearm-left", **q)
    RF.install(tmp_path, "test-cat", "forearm-left", "c" * 64, region_type="garment")                                         # a complete package of ANOTHER candidate is stale for this target's recipient (audit Q3)
    assert R.status(tmp_path, "test-cat", sha, "forearm-left", **q)["state"] == "INTERNAL_REVIEW_REQUIRED"
    RF.install(tmp_path, "test-cat", "forearm-left", ref(root / "recipient.blend")["sha256"], region_type="garment")           # the paired control: the same reviews, a complete package of the recipient
    assert R.status(tmp_path, "test-cat", sha, "forearm-left", **q)["state"] == "READY_FOR_GARY"


def test_a_target_is_not_offered_while_the_reference_rules_cannot_be_read(tmp_path):
    sha, _, _ = evidence(tmp_path, "test-cat", "forearm-left", purpose="shape_target", kind="target")
    (tmp_path / "contracts/workflow/reference-package.json").unlink()
    held = R.status(tmp_path, "test-cat", sha, "forearm-left", purpose="shape_target", subject_kind="target")
    assert not held["approval_request_allowed"] and any(p.startswith("reference package cannot be read") for p in held["problems"])


def test_a_target_gary_rejected_cannot_be_offered_to_him_again(tmp_path):
    import json
    from factory.qa import approval_readiness as AR
    ref = "d" * 64
    _target_rulings(tmp_path, json.dumps({"schema": "af-target-proposal-rulings/1", "proposals": [
        {"id": "forearm-target-1", "ruling": "REJECTED", "by": "Gary", "subject_sha256": ref, "scopes": ["forearm-left", "forearm-right"]},
        {"id": "preview-2", "ruling": "NOT PROPOSED", "by": "Lead", "subject_sha256": "e" * 64}]}))
    s = AR.status(tmp_path, "p", ref, "forearm-left", purpose="shape_target", subject_kind="target")
    assert s["state"] == "REWORK_REQUIRED" and s["problems"][0] == "REWORK: Gary rejected this proposed target (forearm-target-1)" and not s["approval_request_allowed"]
    assert len(s["problems"]) == 3 and s["problems"][1].startswith("FORM COVERAGE UNKNOWN") and s["problems"][2].startswith("reference package")   # this made-up scope is declared by nothing and has no reference package; the rejection still leads
    assert AR.status(tmp_path, "p", ref, "whole-avatar", subject_kind="target")["state"] == "REWORK_REQUIRED"
    assert AR.status(tmp_path, "p", ref, "tail", subject_kind="target")["state"] == "INTERNAL_REVIEW_REQUIRED"          # another scope: not rejected, still not ready
    assert AR.status(tmp_path, "p", "e" * 64, "forearm-left", subject_kind="target")["state"] == "INTERNAL_REVIEW_REQUIRED"   # the Lead's own withdrawal is not a Gary rejection
    with pytest.raises(AR.NotReady, match="Gary rejected this proposed target"):
        AR.require(tmp_path, "p", ref, "forearm-right", purpose="shape_target", subject_kind="target")


@pytest.mark.parametrize("text", ["{ truncated", '{"schema": "af-target-proposal-rulings/1", "proposals": "lost"}'])
def test_unreadable_target_rulings_are_not_an_absence(tmp_path, text):
    from factory.qa import approval_readiness as AR
    _target_rulings(tmp_path, text)
    s = AR.status(tmp_path, "p", "d" * 64, "forearm-left", subject_kind="target")
    assert not s["approval_request_allowed"] and "target rulings cannot be read" in s["problems"][0]


# ---- Codex review of the integration (codex-readiness-integration-dd3cb012): a valid target MANIFEST wrapping Gary-rejected geometry computed READY_FOR_GARY ----
def _target_fixture(tmp_path, scope="forearm-left"):
    sha, root, index = evidence(tmp_path, "test-cat", scope, purpose="shape_target", kind="target")
    return sha, root, ref(root / "source.glb")["sha256"]


def _rule(repo, product, proposals, name="rejected-target"):
    save(repo / "avatar-projects" / product / "diagnostics" / name / "rulings.json", {"schema": "af-target-proposal-rulings/1", "product": product, "proposals": proposals})


def test_a_valid_target_manifest_cannot_launder_geometry_gary_rejected(tmp_path):
    manifest, root, geometry = _target_fixture(tmp_path)
    q = dict(purpose="shape_target", subject_kind="target")
    assert R.status(tmp_path, "test-cat", manifest, "forearm-left", **q)["state"] == "READY_FOR_GARY"          # the clean-target control: valid evidence, no ruling
    _rule(tmp_path, "test-cat", [{"id": "rejected-forearm", "by": "Gary", "ruling": "REJECTED", "subject_sha256": geometry, "scopes": ["forearm-left"]}])
    direct = R.status(tmp_path, "test-cat", geometry, "forearm-left", **q)
    through_manifest = R.status(tmp_path, "test-cat", manifest, "forearm-left", **q)
    assert direct["state"] == "REWORK_REQUIRED"
    assert through_manifest["state"] == "REWORK_REQUIRED" and not through_manifest["approval_request_allowed"]
    assert through_manifest["problems"] == ["REWORK: Gary rejected this proposed target (rejected-forearm)"]
    with pytest.raises(R.NotReady, match="Gary rejected this proposed target"):
        R.require(tmp_path, "test-cat", manifest, "forearm-left", **q)


def test_a_rejected_manifest_identity_is_refused_as_well_as_its_geometry(tmp_path):
    manifest, root, geometry = _target_fixture(tmp_path)
    _rule(tmp_path, "test-cat", [{"id": "rejected-proposal", "by": "Gary", "ruling": "REJECTED", "subject_sha256": manifest, "scopes": ["forearm-left"]}])
    assert R.status(tmp_path, "test-cat", manifest, "forearm-left", purpose="shape_target", subject_kind="target")["state"] == "REWORK_REQUIRED"


@pytest.mark.parametrize("ruling, where", [
    ({"id": "other-scope", "by": "Gary", "ruling": "REJECTED", "scopes": ["tail"]}, "test-cat"),                 # the same geometry rejected for an unrelated region
    ({"id": "other-product", "by": "Gary", "ruling": "REJECTED", "scopes": ["forearm-left"]}, "test-bird"),      # ... or by another avatar's record
    ({"id": "lead-withdrew", "by": "Lead", "ruling": "NOT PROPOSED", "scopes": ["forearm-left"]}, "test-cat"),   # the Lead's own withdrawal is not Gary's rejection
])
def test_unrelated_rulings_do_not_block_a_clean_target(tmp_path, ruling, where):
    manifest, root, geometry = _target_fixture(tmp_path)
    _rule(tmp_path, where, [dict(ruling, subject_sha256=geometry)])
    assert R.status(tmp_path, "test-cat", manifest, "forearm-left", purpose="shape_target", subject_kind="target")["state"] == "READY_FOR_GARY"


def test_a_rejected_work_cited_only_as_a_comparison_reference_does_not_block_the_target(tmp_path):
    manifest, root, geometry = _target_fixture(tmp_path)
    comparison = ref(root / "design.json")["sha256"]                                                        # a declared design/source reference of the packet, not the target itself
    assert comparison != geometry
    _rule(tmp_path, "test-cat", [{"id": "rejected-elsewhere", "by": "Gary", "ruling": "REJECTED", "subject_sha256": comparison, "scopes": ["forearm-left"]}])
    assert R.status(tmp_path, "test-cat", manifest, "forearm-left", purpose="shape_target", subject_kind="target")["state"] == "READY_FOR_GARY"
