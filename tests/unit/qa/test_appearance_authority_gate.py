"""Fail-closed APPEARANCE-AUTHORITY gate (Gary rejected a synthesized hue-mask / tiled preview on 2026-10-11).  Where a project has an exact reviewed appearance candidate, a preview or writer that touches appearance must bind its
candidate and material hashes and may not substitute a motif name, swatch, tile, scale, hue mask or approximation.  Scratch repo with a small fake vault; the real manifest is checked for shape only."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.avatar import appearance_authority as AA
from factory.avatar import livepreview as lp

REPO = Path(__file__).resolve().parents[3]
BLEND = hashlib.sha256(b"candidate blend").hexdigest()


def sh(b):
    return hashlib.sha256(b).hexdigest()


def world(tmp_path):
    root = tmp_path / "repo"
    vault = root / "builds/_vault/appearance/lord-z/c04"
    vault.mkdir(parents=True)
    contents = {"candidate_blend": b"candidate blend", "diamond_base": b"base", "diamond_normal": b"normal", "diamond_emission": b"emission", "diamond_metal": b"metal", "diamond_smooth": b"smooth",
                "unity_fbx": b"fbx", "unity_prefab": b"prefab", "author_py": b"author", "projection_json": b"projection", "receipt_json": b"receipt", "authoring_manifest_json": b"manifest"}
    files = {}
    for k, b in contents.items():
        (vault / k).write_bytes(b)
        files[k] = {"vault_path": f"builds/_vault/appearance/lord-z/c04/{k}", "sha256": sh(b)}
    maps = {k: files[k]["sha256"] for k in ("diamond_base", "diamond_normal", "diamond_emission", "diamond_metal", "diamond_smooth")}
    doc = {"candidate_blend_sha256": files["candidate_blend"]["sha256"], "material_maps": maps, "authoring": {k: files[k]["sha256"] for k in ("author_py", "projection_json", "receipt_json", "authoring_manifest_json")},
           "unity_fbx_sha256": files["unity_fbx"]["sha256"], "unity_prefab_sha256": files["unity_prefab"]["sha256"], "files": files}
    mf = root / "assets/reference/lord-z/c04/MANIFEST.json"
    mf.parent.mkdir(parents=True)
    mf.write_text(json.dumps(doc), "utf-8")
    pj = root / "avatar-projects/lord-z/PROJECT.json"
    pj.parent.mkdir(parents=True)
    pj.write_text(json.dumps({"appearance_policy": {"exact_appearance_candidate": {"manifest": "assets/reference/lord-z/c04/MANIFEST.json", "manifest_sha256": sh(mf.read_bytes()),
                                                                                  "candidate_blend_sha256": doc["candidate_blend_sha256"], "material_maps": maps}}}), "utf-8")
    return root


def test_the_real_project_declares_the_exact_candidate_and_its_manifest_pins_every_file():
    pol = AA.policy(REPO, "lord-z")
    assert pol["candidate_blend_sha256"] == "0ae0bc360ae321b281044763f26ba1c9a43c152ea6aff2e244586588712e2ffb"
    assert pol["material_maps"]["diamond_base"] == "830fd40a8b29c84322369e64ad4910b9d4f21c5974e129fb8f33131e2bc32ac8"
    mf = json.loads((REPO / pol["manifest"]).read_text("utf-8"))
    assert hashlib.sha256((REPO / pol["manifest"]).read_bytes()).hexdigest() == pol["manifest_sha256"]
    assert mf["unity_fbx_sha256"] == "0be2c41ad37a28849f70123c9a7a7b1a03bfb157e4d627f84821baaa9f5313bd" and mf["unity_prefab_sha256"] == "310754a2e06f51ae3f9ae2f97ab6110c08c00dadc8bce3caeb485f59f6157827"
    assert {"author_py", "projection_json", "receipt_json"} <= set(mf["authoring"])
    assert mf["art_sha256"] == "0d7bce3a5c632679e776efb0de4094bca6660dc7ed1782e78333279beca47048"
    assert "graininess" in " ".join(mf["gary_conditions"]) and "NOT reopened" in " ".join(mf["gary_conditions"])


def test_a_project_without_an_exact_candidate_is_not_gated(tmp_path):
    (tmp_path / "avatar-projects/relay").mkdir(parents=True)
    (tmp_path / "avatar-projects/relay/PROJECT.json").write_text("{}", "utf-8")
    assert AA.problems(tmp_path, "relay", {"motif": "anything"}) == [] and AA.exact_binding(tmp_path, "relay") is None


def test_an_exact_binding_passes_and_a_non_appearance_object_is_untouched(tmp_path):
    root = world(tmp_path)
    live = AA.exact_binding(root, "lord-z")
    assert AA.problems(root, "lord-z", {"appearance_binding": live, "stage": "x"}) == []
    assert AA.problems(root, "lord-z", {"stage": "wrist", "candidate": "x"}) == []


@pytest.mark.parametrize("obj,why", [
    ({"motif": "astral diamond"}, "no `appearance_binding`"),
    ({"motif_name": "Astral Diamond"}, "substitution keys"),
    ({"swatch": "emerald"}, "substitution keys"),
    ({"tile": {"path": "tile.png"}}, "substitution keys"),
    ({"periods_m": [0.12, 0.20]}, "substitution keys"),
    ({"scale_m": 0.12}, "substitution keys"),
    ({"hue_mask": True}, "substitution keys"),
    ({"approximation": "synthesized"}, "substitution keys"),
    ({"synthesized": True}, "substitution keys"),
    ({"nested": {"deeper": [{"diamond": {"tile_period": 0.1}}]}}, "substitution keys"),
])
def test_must_fail__a_motif_name_swatch_tile_scale_or_approximation_cannot_stand_in(tmp_path, obj, why):
    root = world(tmp_path)
    assert any(why in p for p in AA.problems(root, "lord-z", obj)), AA.problems(root, "lord-z", obj)
    with pytest.raises(AA.AppearanceAuthorityRefused):
        AA.require(root, "lord-z", obj, where="t")


def test_must_fail__a_binding_that_is_wrong_partial_or_extended_is_refused_even_with_no_substitution_key(tmp_path):
    root = world(tmp_path)
    live = AA.exact_binding(root, "lord-z")
    for broken in ({**live, "candidate_blend_sha256": "0" * 64}, {**live, "material_maps": {**live["material_maps"], "diamond_base": "1" * 64}}, {k: v for k, v in live.items() if k != "authoring"},
                   {**live, "extra": "x"}, {**live, "manifest_sha256": "2" * 64}, "bound", None):
        assert AA.problems(root, "lord-z", {"appearance_binding": broken}), broken
    assert AA.problems(root, "lord-z", {"appearance_binding": live, "swatch": "emerald"}), "a valid binding does not excuse a substitution key"


def test_must_fail__a_changed_or_missing_vault_file_voids_the_binding(tmp_path):
    root = world(tmp_path)
    (root / "builds/_vault/appearance/lord-z/c04/diamond_base").write_bytes(b"tampered")
    with pytest.raises(AA.AppearanceAuthorityRefused, match="does not verify"):
        AA.exact_binding(root, "lord-z")
    assert AA.problems(root, "lord-z", {"appearance_binding": {}})
    (root / "builds/_vault/appearance/lord-z/c04/diamond_base").unlink()
    with pytest.raises(AA.AppearanceAuthorityRefused, match="missing"):
        AA.exact_binding(root, "lord-z")
    mf = root / "assets/reference/lord-z/c04/MANIFEST.json"
    mf.write_text(mf.read_text("utf-8") + " ", "utf-8")
    with pytest.raises(AA.AppearanceAuthorityRefused, match="manifest"):
        AA.exact_binding(root, "lord-z")


def test_the_live_preview_system_refuses_an_unbound_or_substituting_preview(tmp_path):
    root = world(tmp_path)
    cand = root / "builds/_vault/appearance/lord-z/c04/candidate_blend"
    base = dict(product="lord-z", lineage="l", app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(cand), candidate_sha256=BLEND, source_path=str(cand), source_sha256=BLEND, stage="s", operation_id="o",
                app_project_path=str(root))
    ident = lp.identity(**base)
    ident["tour_mode"] = "diamond"
    ident["diamond"] = {"periods_m": [0.12, 0.2]}
    with pytest.raises(lp.PreviewRefused, match="substitution keys"):
        lp.publish(root, ident, launcher=lambda c: None, busy=lambda r, a: False)
    ident2 = lp.identity(**base)
    ident2["motif"] = "astral diamond"
    with pytest.raises(lp.PreviewRefused, match="no `appearance_binding`"):
        lp.publish(root, ident2, launcher=lambda c: None, busy=lambda r, a: False)
    ok = lp.identity(**base)
    ok["appearance_binding"] = AA.exact_binding(root, "lord-z")
    assert lp.publish(root, ok, launcher=lambda c: 123, busy=lambda r, a: False)["state"] in ("CURRENT", "AVAILABLE")


def test_the_launcher_gate_calls_the_appearance_authority_and_the_rejected_tool_refuses():
    assert "_AA.require(repo_root, resolved, job, where=stage)" in (REPO / "tools/lb_qa.py").read_text("utf-8")
    r = subprocess.run([sys.executable, "-m", "tools.lordz_diamond_preview"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "REJECTED APPROACH" in (r.stderr + r.stdout)
    assert "hue_mask" not in (REPO / "blender_scripts/qa/lordz_diagnostic_view.py").read_text("utf-8")


def test_the_rejected_approach_is_recorded_in_the_project_policy_and_a_document():
    pol = json.loads((REPO / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))["appearance_policy"]
    rej = pol["rejected_approaches"][0]
    assert "pv-b5129a659162" in rej["what"] and "a5cf6591" in rej["what"] and "1f730d6f" in rej["what"] and rej["rejected_by"].startswith("Gary")
    assert (REPO / rej["record"]).is_file() and "invented scales (0.12 m / 0.20 m)" in rej["never_again"]
