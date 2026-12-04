"""Region-only packets and the viewer's evidence keys (host-only: the Blender viewer script is never executed here)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from factory.avatar import livepreview as lp
from factory.avatar import preview_controls as pc
from tests.unit.chronicle.region_glb import NODES_9F03D8ED, NODES_COMPLETE, REGION_MARKER, make_glb

REPO = Path(__file__).resolve().parents[3]
VIEWER = REPO / "blender_scripts/qa/live_preview_view.py"


def _setup(tmp_path, monkeypatch, nodes, marker=None, sidecar=None, sides=("left", "right")):
    from tools import relay_eye_author_preview as pub
    out = tmp_path / "run"
    out.mkdir()
    glb = out / "relay-eye-author.glb"
    make_glb(glb, nodes, marker=marker)
    if sidecar is not None:
        (out / "region-packet.json").write_text(json.dumps(sidecar), encoding="utf-8")
    eye = lambda s: {"pivot": [s * .03, .82, .03], "forward": [0, 0, 1], "up": [0, 1, 0],
                     "opening_centre": [s * .036, .82, .045], "axis": [s * 1.0, 0, 0],
                     "look_limits_deg": {"up": 15, "down": 10, "inward": 20, "outward": 20}}
    eyes = {"left": eye(1), "right": eye(-1)}
    (out / "eye-author-views.json").write_text(json.dumps({"eyes": {k: v for k, v in eyes.items() if k in sides}}), encoding="utf-8")
    repo = tmp_path / "repo"
    reg = repo / ".local/relay-normal-surface-20261004T020643Z"
    reg.mkdir(parents=True)
    ident = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    (reg / "body-point.json").write_text(json.dumps({"acceptance": {"normal_surface": {"target_to_source_gltf": ident}}}), encoding="utf-8")
    src = tmp_path / "meshy.glb"
    monkeypatch.setattr(pub, "REPO", repo)
    monkeypatch.setattr(pub, "SOURCE", src)
    monkeypatch.setattr(pub, "SOURCE_SHA", make_glb(src, ["Meshy_Source"]))
    calls = []
    monkeypatch.setattr(pub.lp, "publish", lambda r, i: calls.append(i) or {"preview_id": "pv"})
    return pub, out, calls


# ------------------------------------------------------------------ refusals

def test_whole_face_missing_an_eye_is_refused_even_with_a_marker(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, NODES_9F03D8ED, marker=REGION_MARKER)
    with pytest.raises(lp.PreviewRefused, match="Relay_LeftEye"):
        pub.main([str(out)])
    assert calls == []


def test_partial_artifact_without_marker_is_refused(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, ["Relay_RightEye"])
    with pytest.raises(lp.PreviewRefused, match="REGION_ONLY"):
        pub.main([str(out)])
    assert calls == []


def test_no_eye_node_at_all_is_refused(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, ["Something"], marker=REGION_MARKER)
    with pytest.raises(lp.PreviewRefused):
        pub.main([str(out)])
    assert calls == []


def test_unreadable_glb_is_refused_not_published(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, NODES_COMPLETE)
    (out / "relay-eye-author.glb").write_bytes(b"glb")
    with pytest.raises(lp.PreviewRefused, match="inventory"):
        pub.main([str(out)])
    assert calls == []


def test_missing_glb_is_refused(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, NODES_COMPLETE)
    with pytest.raises(lp.PreviewRefused):
        pub.main([str(out), "--glb", "eye-author-mesh.glb"])


def test_default_glb_name_is_the_real_one():
    from tools import relay_eye_author_preview as pub
    assert pub.DEFAULT_GLB == "relay-eye-author.glb"


# ------------------------------------------------------------------ region-only labelling

def test_region_only_packet_is_a_labelled_focused_diagnostic(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, ["Relay_RightEye"], marker=REGION_MARKER, sides=("left", "right"))
    assert pub.main([str(out), "--only-side", "right"]) == 0
    ident = calls[0]
    names = [r["name"] for r in ident["region"]]
    assert not any("face" in n.lower() for n in names)
    assert all("right" in n for n in names) and "Authored right eye" in names
    ia = ident["incomplete_assembly"]
    assert ia["present"] == ["Relay_RightEye"] and set(ia["missing"]) == {"Relay_Body", "Relay_LeftEye"}
    assert ia["label"] == "FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY"
    assert ident["final_view"] == "Authored right eye"
    assert ident["expected_inventory"]["nodes"] == ["Relay_RightEye"]


def test_region_only_without_only_side_shows_just_the_present_eye(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, ["Relay_LeftEye"], sidecar=REGION_MARKER)
    assert pub.main([str(out)]) == 0
    names = [r["name"] for r in calls[0]["region"]]
    assert names and all("left" in n for n in names)
    assert calls[0]["final_view"] == "Authored left eye"


def test_banner_leads_with_the_incomplete_assembly_line(tmp_path):
    cand = tmp_path / "c.glb"
    sha = make_glb(cand, ["Relay_RightEye"])
    ident = lp.identity(product="relay", lineage="l", app="BLENDER", kind="DIAGNOSTIC", candidate_path=cand, candidate_sha256=sha,
                        source_path=cand, source_sha256=sha, stage="s", operation_id="o", app_project_path="p", region=[{"name": "x"}],
                        incomplete_assembly={"present": ["Relay_RightEye"], "missing": ["Relay_LeftEye"], "label": pc.INCOMPLETE_LABEL})
    text = lp.banner(ident)
    assert text.splitlines()[0] == "*** FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY - REGION ONLY ***"
    complete = lp.identity(product="relay", lineage="l", app="BLENDER", kind="DIAGNOSTIC", candidate_path=cand, candidate_sha256=sha,
                           source_path=cand, source_sha256=sha, stage="s", operation_id="o", app_project_path="p")
    assert "INCOMPLETE" not in lp.banner(complete) and complete["incomplete_assembly"] is None


def test_a_complete_whole_face_preview_is_refused_fail_closed_by_the_real_gate(tmp_path, monkeypatch):
    """Codex review: the gate is NOT monkeypatched. Body + both eyes in the inventory does not make a verified complete face, so every COMPLETE preview is refused."""
    pub, out, calls = _setup(tmp_path, monkeypatch, NODES_COMPLETE)
    with pytest.raises(lp.PreviewRefused, match="VERIFIED_COMPLETE_BASELINE"):
        pub.main([str(out)])
    assert calls == [], "a complete whole-face preview was published"


def test_the_gate_refusal_is_precise_and_names_the_bytes_and_the_missing_producer(tmp_path, monkeypatch):
    pub, out, _ = _setup(tmp_path, monkeypatch, NODES_COMPLETE)
    with pytest.raises(lp.PreviewRefused) as ei:
        pub.require_complete_assembly_gate({"kind": "COMPLETE"}, out / "relay-eye-author.glb")
    msg = str(ei.value)
    for needle in ("relay-eye-author.glb", "complete_face_producer", "GAP-3", "REGION_ONLY", "not currently a COMPLETE_ASSEMBLY_REVIEW_REQUIRED"):
        assert needle in msg, needle


def test_an_unreadable_or_missing_candidate_is_a_refusal_not_a_crash(tmp_path, monkeypatch):
    pub, out, _ = _setup(tmp_path, monkeypatch, NODES_COMPLETE)
    with pytest.raises(lp.PreviewRefused, match="cannot read"):
        pub.require_complete_assembly_gate({"kind": "COMPLETE"}, out / "does-not-exist.glb")


def test_an_unresolvable_record_store_refuses_rather_than_opens(tmp_path, monkeypatch):
    """The scratch repo has no identity contract and no chronicle: the resolver cannot answer, and an unanswerable question is a refusal."""
    pub, out, _ = _setup(tmp_path, monkeypatch, NODES_COMPLETE)
    with pytest.raises(lp.PreviewRefused, match="cannot resolve the record|not currently"):
        pub.require_complete_assembly_gate({"kind": "COMPLETE"}, out / "relay-eye-author.glb")


def test_a_reviewed_complete_candidate_opens_only_as_a_labelled_review_preview(tmp_path, monkeypatch):
    """With a live COMPLETE_ASSEMBLY_REVIEW_REQUIRED record the gate opens, and the identity kind is REVIEW_ONLY (never DIAGNOSTIC-as-region, never PRODUCTION)."""
    pub, out, calls = _setup(tmp_path, monkeypatch, NODES_COMPLETE)
    from factory.qa import face_records
    monkeypatch.setattr(face_records, "resolve_baseline", lambda *a, **k: {"state": "COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "reviewable": True, "problems": []})
    assert pub.main([str(out)]) == 0
    assert calls[0]["kind"] == "REVIEW_ONLY" and calls[0]["stage"].endswith("(COMPLETE_ASSEMBLY_REVIEW_REQUIRED)") and not calls[0].get("incomplete_assembly")


def test_a_stale_or_unreviewable_record_does_not_open_the_gate(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, NODES_COMPLETE)
    from factory.qa import face_records
    monkeypatch.setattr(face_records, "resolve_baseline",
                        lambda *a, **k: {"state": "COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "reviewable": False, "problems": ["stale: the candidate's current bytes are not the reviewed bytes"]})
    with pytest.raises(lp.PreviewRefused, match="stale"):
        pub.main([str(out)])
    assert calls == []


def test_no_flag_marker_or_inventory_can_open_the_complete_gate(tmp_path, monkeypatch):
    """Flipping the registry cannot open it: the gate resolves no receipt, so availability alone proves nothing. A REGION_ONLY marker on a complete inventory is no key either."""
    from factory.qa import operations
    pub, out, calls = _setup(tmp_path, monkeypatch, NODES_COMPLETE, marker=REGION_MARKER)
    monkeypatch.setattr(operations, "available", lambda name: True)
    monkeypatch.setattr(operations, "require", lambda name: None)
    with pytest.raises(lp.PreviewRefused):
        pub.main([str(out)])
    assert calls == []


def test_empty_present_is_a_refusal_not_a_crash(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, ["Relay_RightEye"], marker=REGION_MARKER)
    with pytest.raises(lp.PreviewRefused, match="no eye side"):
        pub.main([str(out), "--only-side", "left"])
    assert calls == []


def test_missing_look_limits_do_not_crash(tmp_path, monkeypatch):
    pub, out, calls = _setup(tmp_path, monkeypatch, ["Relay_RightEye"], marker=REGION_MARKER)
    views = json.loads((out / "eye-author-views.json").read_text("utf-8"))
    for e in views["eyes"].values():
        e.pop("look_limits_deg")
    (out / "eye-author-views.json").write_text(json.dumps(views), encoding="utf-8")
    assert pub.main([str(out)]) == 0
    assert calls[0]["look"]["frames"] == {}


# ------------------------------------------------------------------ pure helpers

def test_inventory_from_glb_json_reads_nodes_shape_keys_materials():
    doc = {"nodes": [{"name": "A"}, {"name": "B"}, {}],
           "meshes": [{"name": "M1", "extras": {"targetNames": ["Blink", "AF_Blink_050"]}},
                      {"name": "M2", "primitives": [{"extras": {"targetNames": ["Wide"]}}]}, {"name": "M3"}],
           "materials": [{"name": "Iris"}, {"name": "Skin"}]}
    inv = pc.inventory_from_glb_json(doc)
    assert inv["nodes"] == ["A", "B", ""] and inv["materials"] == ["Iris", "Skin"]
    assert inv["shape_keys"] == {"M1": ["Blink", "AF_Blink_050"], "M2": ["Wide"]}
    assert pc.inventory_from_glb_json({}) == {"nodes": [], "shape_keys": {}, "materials": []}


def test_inventory_matches_reports_missing_and_extra():
    exp = {"nodes": ["Relay_RightEye"], "shape_keys": {"m": ["Blink"]}, "materials": ["Iris"]}
    assert pc.inventory_matches(exp, {"nodes": ["Relay_RightEye", "Armature"], "shape_keys": {"o": ["Basis", "Blink"]},
                                      "materials": ["Iris"]})["ok"] is True
    bad = pc.inventory_matches(exp, {"nodes": [], "shape_keys": {}, "materials": ["Iris"]})
    assert bad["ok"] is False and bad["missing"] == {"nodes": ["Relay_RightEye"], "shape_keys": ["Blink"]}
    assert pc.inventory_matches({}, {})["ok"] is True


def test_read_glb_json_rejects_garbage(tmp_path):
    p = tmp_path / "x.glb"
    p.write_bytes(b"not a glb at all, but long enough to have a header....")
    with pytest.raises(ValueError):
        pc.read_glb_json(p)


def test_marker_from_glb_or_sidecar(tmp_path):
    a = tmp_path / "a" / "m.glb"
    a.parent.mkdir()
    make_glb(a, ["Relay_RightEye"], marker=REGION_MARKER)
    assert pc.read_region_marker(a, pc.read_glb_json(a))["packet_kind"] == "REGION_ONLY"
    b = tmp_path / "b" / "m.glb"
    b.parent.mkdir()
    make_glb(b, ["Relay_RightEye"])
    assert pc.read_region_marker(b, pc.read_glb_json(b)) is None
    (b.parent / "region-packet.json").write_text(json.dumps(REGION_MARKER), encoding="utf-8")
    assert pc.read_region_marker(b, pc.read_glb_json(b))["packet_kind"] == "REGION_ONLY"
    (b.parent / "region-packet.json").write_text("{ nope", encoding="utf-8")
    assert pc.classify_packet(["Relay_RightEye"], pc.read_region_marker(b, pc.read_glb_json(b)))["kind"] == "REFUSED"


def test_default_state_lists_only_present_sides_and_has_no_face_for_a_region_packet():
    regions = [{"name": "Authored right eye"}, {"name": "Authored right eye - iris and pupil"}]
    st = pc.default_state("eye_author", regions, "Authored right eye", sides=["right"])
    assert "Right Eye" in st["controls"] and "Left Eye" not in st["controls"] and "Face" not in st["controls"]
    assert st["frame_region"] == "Authored right eye"
    assert pc.default_state("eye_author", regions, None, sides=["right"])["frame_region"] == "Authored right eye"
    assert pc.default_state("eye_author", [], None, sides=[])["frame_region"] is None


def test_packet_labels_and_permanent_label():
    ia = {"present": ["Relay_RightEye"], "missing": ["Relay_LeftEye"]}
    assert pc.packet_labels(None) == {"banner": "", "label": ""}
    assert pc.packet_labels(ia)["banner"].startswith("*** FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY")
    assert pc.label_text(False, "pv", "c" * 64, "s" * 64, ia).startswith("FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY")
    assert "SOURCE" in pc.label_text(True, "pv", "c" * 64, "s" * 64, ia)
    assert pc.label_text(True, "pv", "c" * 64, "s" * 64).startswith("SOURCE")


# ------------------------------------------------------------------ static assertions on the (unexecuted) viewer script

def test_viewer_script_parses_and_records_the_new_evidence_keys():
    src = VIEWER.read_text("utf-8")
    ast.parse(src)
    for key in ("candidate_file_sha256_at_import", "candidate_file_sha256_after", "imported_matches_bound_candidate",
                "imported_object_inventory", "viewer_file_is_carrier", "viewer_carrier_file"):
        assert f'"{key}"' in src, key
    assert "viewer_copy_matches_bound_candidate" not in src and '"viewer_file_sha256_on_disk"' not in src


def test_viewer_never_compares_the_blend_carrier_with_the_candidate_hash():
    tree = ast.parse(VIEWER.read_text("utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            text = ast.unparse(node)
            assert not ("bpy.data.filepath" in text and "candidate_sha256" in text), text


def test_viewer_hashes_the_glb_around_the_import_and_skips_an_unloaded_source():
    src = VIEWER.read_text("utf-8")
    a = src.index('STATE["import"]["candidate_file_sha256_at_import"]')
    b = src.index("bpy.ops.import_scene.gltf(filepath=IDENT[\"candidate_path\"])")
    c = src.index('STATE["import"]["candidate_file_sha256_after"]')
    assert a < b < c
    assert "_source_shot" in src and "SOURCE shot skipped" in src and "compare source unavailable" in src
    assert "_matched_store" in src and "_matched_apply" in src and '"camera": _cam_snapshot()' in src


def test_viewer_has_no_whole_face_block_for_a_region_packet_and_one_comparison():
    src = VIEWER.read_text("utf-8")
    assert 'if "face" in lname and not region_only' in src
    assert "region_only and COMPARED" in src
    assert "INCOMPLETE = IDENT.get(\"incomplete_assembly\")" in src and "INCOMPLETE)" in src
