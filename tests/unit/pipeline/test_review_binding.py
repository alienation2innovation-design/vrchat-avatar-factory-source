"""Real files and renderer receipts: a review cannot certify other bytes or views."""
import hashlib
import json
from pathlib import Path

import pytest

from tools.phase import coarse_review as CR
from tools.phase import render_identity as RI
from tools.phase import visual_review as VR


def ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def reviewed_fixture(tmp_path, monkeypatch, *, name="trousers.prefit.npz", content=b"prefit", production=False):
    candidate = tmp_path / name
    candidate.write_bytes(content)
    refs = {}
    for view in VR.REQUIRED_VIEWS:
        p = tmp_path / ("approved_" + view + ".png")
        p.write_bytes(("approved " + view).encode())
        refs[view] = str(p)
    monkeypatch.setattr(CR, "REFERENCES", refs)
    piece = {"npz": str(candidate)}
    if production:
        for key in ("albedo", "normal"):
            path = tmp_path / (name + "_" + key + ".png")
            path.write_bytes(key.encode())
            piece[key] = str(path)
        (tmp_path / "body.blend").write_bytes(b"body and materials")
    rows = []
    cameras = {"front": [0, -1, 0], "side": [-1, 0, 0], "back": [0, 1, 0], "threeq": [-1, -1, 0]}
    for view in VR.REQUIRED_VIEWS:
        image = tmp_path / (name + "_" + view + ".png")
        image.write_bytes((name + view).encode())
        spec = {"mode": "production" if production else "diagnostic", "pieces": [piece], "views": [
            {"name": "full_" + view, "target": [0, 0, 0], "dir": cameras[view], "dist": 6, "ortho_scale": 1,
             "reference": refs[view]}]}
        if production:
            spec["body_blend"] = str(tmp_path / "body.blend")
        identity = RI.build_identity(spec, {"full_" + view: str(image)}, "test renderer")
        ip = tmp_path / (name + "_" + view + ".identity.json")
        ip.write_text(json.dumps(identity))
        rows.append({"product": "lord-z", "component": "trousers", "candidate_sha256": ref(candidate)["sha256"],
                     "lineage": "test", "attempt": 1, "reviewer": "scoped-reviewer", "view": view,
                     "evidence_image": ref(image), "reference_image": ref(Path(refs[view])),
                     "render_evidence": ref(ip), "render_view": "full_" + view,
                     "verdict": "CLEAN", "notes": "Compared exact candidate with approved silhouette."})
    return candidate, rows


def test_fabricated_candidate_and_one_front_image_cannot_certify_four_views(tmp_path):
    image = tmp_path / "front.png"
    image.write_bytes(b"an existing front image")
    row = {"product": "lord-z", "component": "trousers", "candidate_sha256": "f" * 64,
           "lineage": "test", "attempt": 1, "reviewer": "scoped-reviewer", "view": "front",
           "evidence_image": ref(image), "reference_image": ref(image), "verdict": "CLEAN", "notes": "x"}
    with pytest.raises(VR.VisualReviewError):
        VR.record_view_review(row, tmp_path)


def test_valid_renderer_binding_accepts_four_distinct_views(tmp_path, monkeypatch):
    candidate, rows = reviewed_fixture(tmp_path, monkeypatch)
    for row in rows:
        VR.record_view_review(row, tmp_path)
    assert VR.status(ref(candidate)["sha256"], tmp_path)["status"] == "REVIEWED"


@pytest.mark.parametrize("fault", ["candidate", "view", "reference", "component"])
def test_existing_front_receipt_cannot_be_relabelled(tmp_path, monkeypatch, fault):
    _, rows = reviewed_fixture(tmp_path, monkeypatch)
    row = rows[0]
    if fault == "candidate":
        row["candidate_sha256"] = "f" * 64
    elif fault == "view":
        row["view"] = "side"
    elif fault == "component":
        row["component"] = "body"
    else:
        row["reference_image"] = row["evidence_image"]
    with pytest.raises(VR.VisualReviewError):
        VR.record_view_review(row, tmp_path)


@pytest.mark.parametrize("changed", ["candidate", "image", "identity", "reference"])
def test_consumption_rechecks_evidence_bytes(tmp_path, monkeypatch, changed):
    candidate, rows = reviewed_fixture(tmp_path, monkeypatch)
    sha = ref(candidate)["sha256"]
    for row in rows:
        VR.record_view_review(row, tmp_path)
    target = {"candidate": candidate, "image": Path(rows[0]["evidence_image"]["path"]),
              "identity": Path(rows[0]["render_evidence"]["path"]), "reference": Path(rows[0]["reference_image"]["path"])}[changed]
    target.write_bytes(b"changed since review")
    assert VR.status(sha, tmp_path)["status"] == "UNVERIFIED"
    assert VR.advancement_problems(sha, "test", tmp_path)


def test_clean_prefit_does_not_authorize_changed_final_candidate(tmp_path, monkeypatch):
    _, rows = reviewed_fixture(tmp_path, monkeypatch)
    for row in rows:
        VR.record_view_review(row, tmp_path)
    (tmp_path / "trousers.npz").write_bytes(b"postfit moved cloth 69 mm")
    with pytest.raises(PermissionError, match="final"):
        CR.require_reviewed(tmp_path, lineage="test", repo=tmp_path)


def test_clean_prefit_and_exact_final_reviews_authorize_bake(tmp_path, monkeypatch):
    _, rows = reviewed_fixture(tmp_path, monkeypatch)
    for row in rows:
        VR.record_view_review(row, tmp_path)
    _, final_rows = reviewed_fixture(tmp_path, monkeypatch, name="trousers.npz", content=b"final")
    for row in final_rows:
        VR.record_view_review(row, tmp_path)
    assert CR.require_reviewed(tmp_path, lineage="test", repo=tmp_path) == rows[0]["candidate_sha256"]


def test_finalizer_cannot_bypass_final_review_guard(tmp_path):
    from tools.phase import s2_garment_derive as SD
    (tmp_path / "trousers.npz").write_bytes(b"unreviewed final candidate")
    with pytest.raises(PermissionError, match="final candidate"):
        SD.finalize("trousers", tmp_path)


def test_clay_review_cannot_certify_final_appearance(tmp_path, monkeypatch):
    candidate, rows = reviewed_fixture(tmp_path, monkeypatch)
    for row in rows:
        VR.record_view_review(row, tmp_path)
    assert VR.status(ref(candidate)["sha256"], tmp_path, purpose="appearance")["status"] == "UNVERIFIED"


@pytest.mark.parametrize("fault", ["raw_image", "mislabelled_sheet"])
def test_contact_sheet_is_bound_to_both_real_render_views(tmp_path, monkeypatch, fault):
    from PIL import Image
    candidate = tmp_path / "trousers.prefit.npz"
    candidate.write_bytes(b"candidate")
    refs, results = {}, {}
    for view in VR.REQUIRED_VIEWS:
        p = tmp_path / ("ref_" + view + ".png")
        Image.new("RGB", (2, 3), "red").save(p)
        refs[view] = str(p)
    monkeypatch.setattr(CR, "REFERENCES", refs)
    for kind, cameras in (("solo", CR.SOLO), ("full", CR.FULL)):
        out = tmp_path / kind
        out.mkdir()
        views, files = [], {}
        for camera in cameras:
            view = camera["name"].split("_")[1]
            p = out / (view + ".png")
            Image.new("RGB", (3, 3), "blue" if kind == "solo" else "green").save(p)
            views.append({**camera, "reference": refs[view]})
            files[camera["name"]] = str(p)
        identity = RI.build_identity({"mode": "diagnostic", "pieces": [{"npz": str(candidate)}], "views": views}, files, "test")
        (out / "identity.json").write_text(json.dumps(identity))
        results[kind] = identity
    sheets = CR.contact_sheets(tmp_path, results)
    rows = {}
    for view, p in sheets.items():
        manifest = Path(p).with_suffix(".identity.json")
        assert manifest.is_file(), "contact sheets need renderer provenance before review"
        row = {"product": "lord-z", "component": "trousers", "candidate_sha256": ref(candidate)["sha256"],
               "lineage": "test", "attempt": 1, "reviewer": "lead", "view": view,
               "evidence_image": ref(Path(p)), "reference_image": ref(Path(refs[view])),
               "render_evidence": ref(manifest), "verdict": "CLEAN", "notes": "Compared actual views."}
        VR.record_view_review(row, tmp_path)
        rows[view] = row
    assert VR.status(ref(candidate)["sha256"], tmp_path)["status"] == "REVIEWED"
    if fault == "raw_image":
        (tmp_path / "full" / "front.png").write_bytes(b"swapped raw rendering")
        assert VR.status(ref(candidate)["sha256"], tmp_path)["status"] == "UNVERIFIED"
    else:
        # Even authentic raw receipts cannot justify the wrong contact sheet.
        side = Path(sheets["side"])
        side.write_bytes(Path(sheets["front"]).read_bytes())
        identity = side.with_suffix(".identity.json")
        doc = json.loads(identity.read_text())
        doc["image"] = ref(side)
        identity.write_text(json.dumps(doc))
        row = {**rows["side"], "evidence_image": ref(side), "render_evidence": ref(identity)}
        with pytest.raises(VR.VisualReviewError, match="sheet pixels"):
            VR.record_view_review(row, tmp_path)


def test_replacement_bound_review_can_supersede_legacy_unbound_review(tmp_path, monkeypatch):
    candidate, rows = reviewed_fixture(tmp_path, monkeypatch)
    old = {**rows[0], "schema": VR.SCHEMA, "kind": "view_review", "id": "legacy"}
    del old["render_evidence"]
    VR._append(old, tmp_path)
    for row in rows:
        VR.record_view_review(row, tmp_path)
    assert VR.status(ref(candidate)["sha256"], tmp_path)["status"] == "REVIEWED"


def test_invalid_successor_review_cannot_clear_the_repeated_defect_guard(tmp_path, monkeypatch):
    _, rows = reviewed_fixture(tmp_path, monkeypatch)
    for attempt in (1, 2):
        VR.record_observation({**rows[0], "attempt": attempt, "region": "hip", "region_class": "hip",
                               "kind_of_defect": "SHELF", "cause": "GEOMETRY", "severity": "SERIOUS",
                               "defect": "lip", "responsible_stage": "fit", "next_correction": "repair"}, tmp_path)
    VR._append({**rows[0], "kind": "view_review", "id": "invalid", "attempt": 3, "candidate_sha256": "f" * 64}, tmp_path)
    assert VR.stalled("test", tmp_path)["stalled"]


def test_production_label_without_material_bindings_is_not_appearance_evidence(tmp_path, monkeypatch):
    _, rows = reviewed_fixture(tmp_path, monkeypatch)
    identity_path = Path(rows[0]["render_evidence"]["path"])
    identity = json.loads(identity_path.read_text())
    identity.update(mode=RI.PRODUCTION, satisfies_production_evidence=True)
    identity_path.write_text(json.dumps(identity))
    rows[0]["render_evidence"] = ref(identity_path)
    with pytest.raises(VR.VisualReviewError, match="material|body"):
        VR.record_view_review(rows[0], tmp_path)


def test_relabelled_camera_does_not_count_as_a_different_view(tmp_path, monkeypatch):
    _, rows = reviewed_fixture(tmp_path, monkeypatch)
    row = rows[2]
    ip = Path(row["render_evidence"]["path"])
    identity = json.loads(ip.read_text())
    identity["views"][0]["camera"]["dir"] = [0, -1, 0]
    ip.write_text(json.dumps(identity))
    row["render_evidence"] = ref(ip)
    with pytest.raises(VR.VisualReviewError, match="camera"):
        VR.record_view_review(row, tmp_path)


def test_consumption_does_not_accept_unknown_verdict_from_ledger(tmp_path, monkeypatch):
    candidate, rows = reviewed_fixture(tmp_path, monkeypatch)
    for row in rows:
        VR._append({**row, "kind": "view_review", "id": row["view"], "verdict": "NOT_LOOKED_AT"}, tmp_path)
    assert VR.status(ref(candidate)["sha256"], tmp_path)["status"] == "UNVERIFIED"


def test_a_review_from_another_lineage_cannot_authorize_advancement(tmp_path, monkeypatch):
    candidate, rows = reviewed_fixture(tmp_path, monkeypatch)
    for row in rows:
        VR.record_view_review(row, tmp_path)
    assert VR.advancement_problems(ref(candidate)["sha256"], "different/current-lineage", tmp_path)


def test_batch_requires_appearance_review_not_clean_clay(tmp_path, monkeypatch):
    from tools.phase import batch_gate as BG
    candidate, rows = reviewed_fixture(tmp_path, monkeypatch)
    sha = ref(candidate)["sha256"]
    for row in rows:
        VR.record_view_review({**row, "lineage": "lord-z/trousers/f-series"}, tmp_path)
    p = tmp_path / "avatar-projects/lord-z/garment-sources.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"garments": {"trousers": {"fitted": {"npz_sha256": sha}}}}))
    assert VR.status(sha, tmp_path)["status"] == "REVIEWED"
    assert any("appearance" in p for p in BG.visual_review_problems(tmp_path))


@pytest.mark.parametrize("change", ["normal", "body.blend"])
def test_current_production_review_is_accepted_until_material_or_body_changes(tmp_path, monkeypatch, change):
    from tools.phase import batch_gate as BG
    candidate, rows = reviewed_fixture(tmp_path, monkeypatch, production=True)
    sha = ref(candidate)["sha256"]
    for row in rows:
        VR.record_view_review({**row, "lineage": "lord-z/trousers/f-series"}, tmp_path)
    p = tmp_path / "avatar-projects/lord-z/garment-sources.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"garments": {"trousers": {"fitted": {"npz_sha256": sha}}}}))
    assert BG.visual_review_problems(tmp_path) == []
    changed = tmp_path / (candidate.name + "_normal.png" if change == "normal" else "body.blend")
    changed.write_bytes(b"new bytes")
    assert BG.visual_review_problems(tmp_path)
