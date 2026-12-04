"""The clean-base visual gate refuses legacy clothing content that object names cannot show (negative fixtures: a record that WOULD have fooled the old 'no separate cuff object' claim)."""
import json

import numpy as np

from tools import base_v1_c4_clean_gate as G

def _lin(c):
    c = c / 255.0
    return (c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


TMPL = [_lin(171), _lin(143), _lin(204)]            # the declared flat skin target, sRGB (171,143,204)


def _census(tmp_path, name, faces, materials):
    """faces: list of (slot, z, rgb_linear, metal); materials: census material records."""
    d = tmp_path / name
    d.mkdir()
    cen = np.array([[0.1, 0.0, z] for _, z, _, _ in faces], np.float32)
    np.savez(d / "faces.npz", cen=cen, area=np.ones(len(faces), np.float32), mat=np.array([f[0] for f in faces], np.int32), uv=np.zeros((len(faces), 2), np.float32),
             island=np.arange(len(faces), dtype=np.int32), rgb=np.array([f[2] for f in faces], np.float32), metal=np.array([f[3] for f in faces], np.float32))
    json.dump({"file": name + ".blend", "materials": materials, "vertices": 3 * len(faces), "faces": len(faces), "scene_objects": [{"object": "Beeruz_Body", "materials": [], "images": []}]}, open(d / "census.json", "w"))
    return d


def _mesh(tmp_path, name, nfaces):
    co = np.array([[i * 0.01, 0, 0.5] for i in range(3 * nfaces)], np.float32)
    np.savez(tmp_path / name, co=co, poly_verts=np.arange(3 * nfaces, dtype=np.int32), poly_sizes=np.full(nfaces, 3, np.int32), poly_mat=np.zeros(nfaces, np.int32), template_slots=np.array([0], np.int32))
    return tmp_path / name


MATS = [{"slot": 0, "name": "BASE_template_skin", "flat_base_color_linear": TMPL, "nodes": []},
        {"slot": 1, "name": "LB_Beeruz_Body", "nodes": []},
        {"slot": 2, "name": "BASE_bare_atlas", "bare_variant": {"keep_image": "k"}, "nodes": []}]


def _project(tmp_path):
    p = tmp_path / "PROJECT.json"
    p.write_text(json.dumps({"garment_policy": {"legacy_texture_hashes": ["a" * 64]}, "build_order_policy": {"legacy_clothing_texture_hashes": "garment_policy.legacy_texture_hashes"}}), "utf-8")
    return p


def _run(tmp_path, faces):
    c = _census(tmp_path, "c", faces, MATS)
    r = _census(tmp_path, "r", [(1, 1.0, [0.4, 0.3, 0.2], 1.0)], MATS)
    out = tmp_path / "gate.json"
    rc = G.main(["--census", str(c), "--mesh", str(_mesh(tmp_path, "m.npz", len(faces))), "--reference-census", str(r), "--out", str(out), "--project", str(_project(tmp_path))])
    return rc, json.load(open(out))


def test_clean_body_without_a_source_measurement_is_material_pass_but_not_base_ready(tmp_path):
    rc, g = _run(tmp_path, [(0, 1.0, TMPL, 0.0), (2, 0.5, TMPL, 0.0), (2, 1.6, TMPL, 0.0)])
    assert g["material_verdict"] == "MATERIAL_CLEAN_PASS" and g["base_verdict"] == "NOT_READY" and rc == 1
    assert g["head_exempt"] is False and any("rest-form" in f or "rest form" in f for f in g["failures"])
    assert any("head not exempt" in x for x in g["banner_lines"])


def test_legacy_head_refuses_the_whole_body_gate(tmp_path):
    rc, g = _run(tmp_path, [(0, 1.0, TMPL, 0.0), (2, 0.5, TMPL, 0.0), (1, 1.6, [0.3, 0.2, 0.3], 0.0)])
    assert rc == 1 and g["material_verdict"] == "REFUSED" and g["legacy_faces_whole_body"] == 1


def test_legacy_material_left_below_the_head_refuses(tmp_path):
    rc, g = _run(tmp_path, [(0, 1.0, TMPL, 0.0), (1, 1.2, [0.4, 0.3, 0.2], 1.0)])
    assert rc == 1 and g["verdict"] == "REFUSED" and g["legacy_faces_whole_body"] == 1
    assert "REFUSED" in g["banner_lines"][0] or "NOT_READY" in g["banner_lines"][0]


def test_gold_painted_on_a_bare_material_refuses(tmp_path):
    rc, g = _run(tmp_path, [(0, 1.0, TMPL, 0.0), (2, 1.2, [0.7, 0.55, 0.1], 0.0)])
    assert rc == 1 and g["garment_colour_faces"] == 1


def test_dark_skin_next_to_the_torso_refuses_on_discontinuity(tmp_path):
    # two faces sharing an edge on different materials, one clearly off colour
    d = _census(tmp_path, "c", [(0, 1.0, TMPL, 0.0), (2, 1.0, [0.2, 0.15, 0.25], 0.0)], MATS)
    r = _census(tmp_path, "r", [(1, 1.0, [0.4, 0.3, 0.2], 1.0)], MATS)
    np.savez(tmp_path / "m.npz", co=np.array([[0, 0, 0.5], [1, 0, 0.5], [0, 1, 0.5], [1, 1, 0.5]], np.float32), poly_verts=np.array([0, 1, 2, 1, 3, 2], np.int32), poly_sizes=np.array([3, 3], np.int32),
             poly_mat=np.zeros(2, np.int32), template_slots=np.array([0], np.int32))
    out = tmp_path / "gate.json"
    rc = G.main(["--census", str(d), "--mesh", str(tmp_path / "m.npz"), "--reference-census", str(r), "--out", str(out), "--project", str(_project(tmp_path))])
    g = json.load(open(out))
    assert rc == 1 and g["skin_discontinuity"]["worst_delta_e"] > 3.0
