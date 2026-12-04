"""Synthetic-mesh tests for tools.relay_source_capture (no real Meshy source needed; host only, no Blender)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tools import relay_source_capture as C

TOOL = Path(C.__file__)
N = 100
HALF = 0.01
RES = 2 * HALF / N

SKIN = (192, 138, 110)
WHITE = (235, 232, 226)
BLUE = (60, 120, 160)
DARK = (10, 10, 14)


def _texture():
    t = np.zeros((N, N, 3), np.uint8)
    t[:] = SKIN
    t[45:60, 30:70] = WHITE            # sclera block
    t[45:60, 45:55] = BLUE             # iris inside it
    t[50:54, 49:51] = DARK             # pupil hole inside the iris
    t[33:45, 30:70] = DARK             # band, touching the aperture from above
    t[10:18, 20:80] = DARK             # brow, separate
    return t


def _src(tilt=False):
    g = 21
    xs = np.linspace(-HALF * 1.2, HALF * 1.2, g)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(g * g)], 1)
    T = []
    for j in range(g - 1):
        for i in range(g - 1):
            a, b, c, d = j * g + i, j * g + i + 1, (j + 1) * g + i, (j + 1) * g + i + 1
            T += [[a, b, d], [a, d, c]]
    nrm = np.tile([0.0, 0.0, 1.0], (len(P), 1))
    if tilt:
        nrm = np.stack([P[:, 0] / HALF * 0.5, P[:, 1] / HALF * 0.3, np.ones(len(P))], 1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    uv = np.stack([(P[:, 0] + HALF) / (2 * HALF), (HALF - P[:, 1]) / (2 * HALF)], 1)
    tex = _texture()
    return dict(positions=P, normals=nrm, uv=uv, tris=np.array(T, np.int64), texture=tex, texture_sha256="0" * 64, image_hashes=["a" * 64, "b" * 64, "c" * 64],
                material_roles={"base_color": "0" * 64}, n_vertices=len(P))


def _cam(group="eye", **kw):
    cam = C.make_camera("syn_" + group, group, (0, 0, 0), (0, 0, 1), (0, 1, 0), HALF, RES, **kw)
    if group == "face":
        cam["eye_midpoint"] = [0.0, 0.0, 0.0]
    return cam


def test_refuses_on_sha_mismatch(tmp_path):
    p = tmp_path / "model.glb"
    p.write_bytes(b"not the source")
    with pytest.raises(C.Refused, match="mismatch"):
        C.bind_source(p, C.SOURCE_SHA)
    assert C.bind_source(p, hashlib.sha256(b"not the source").hexdigest())
    with pytest.raises(C.Refused, match="missing"):
        C.bind_source(tmp_path / "absent.glb", C.SOURCE_SHA)
    with pytest.raises(C.Refused):
        C.load_source(p, C.SOURCE_SHA)


def test_refuses_existing_output_directory(tmp_path):
    out = tmp_path / "stamp"
    out.mkdir()
    marker = out / "keep.txt"
    marker.write_text("x")
    with pytest.raises(C.Refused, match="exists"):
        C.capture(_src(), [_cam()], out)
    assert marker.read_text() == "x" and [p.name for p in out.iterdir()] == ["keep.txt"]
    with pytest.raises(C.Refused, match="exists"):
        C.run(tmp_path, data_root=tmp_path, stamp="stamp")


def test_never_overwrites_a_file(tmp_path):
    f = tmp_path / "a.png"
    C.write_new(f, b"1")
    with pytest.raises(FileExistsError):
        C.write_new(f, b"2")
    assert f.read_bytes() == b"1"


def test_render_is_deterministic():
    a = C.render_view_files(_src(True), _cam())
    b = C.render_view_files(_src(True), _cam())
    assert a.keys() == b.keys()
    assert all(a[k][0] == b[k][0] and a[k][1]["sha256"] == b[k][1]["sha256"] for k in a)


def test_clay_and_textured_differ_but_cover_the_same_pixels():
    src, cam = _src(True), _cam()
    sh = C.shade(src, cam, C.rasterise(src, cam))
    assert not np.array_equal(sh["textured"], sh["clay"])
    assert sh["hit"].mean() > 0.95
    bg = np.array(C.BACKGROUND)
    assert np.array_equal(~sh["hit"], (sh["textured"] == bg).all(-1) & (sh["clay"] == bg).all(-1))
    g = sh["clay"][sh["hit"]]
    assert (g[:, 0] == g[:, 1]).all() and (g[:, 1] == g[:, 2]).all()          # one flat grey albedo
    # a tilted normal field must show in clay (shading varies) while the albedo texture of a flat colour region does not
    assert len(np.unique(g[:, 0])) > 3


def test_clay_lighting_is_identical_for_every_view():
    """The light is fixed in camera space: a surface facing the viewer gets the same grey in every camera."""
    src = _src(False)
    a = C.shade(src, _cam(), C.rasterise(src, _cam()))
    cam2 = C.make_camera("other", "eye", (0, 0, 0), (0, 0, 1), (1, 0, 0), HALF, RES)       # rolled 90 degrees: same facing, different image axes
    b = C.shade(src, cam2, C.rasterise(src, cam2))
    assert np.unique(a["clay"][a["hit"]]).tolist() == np.unique(b["clay"][b["hit"]]).tolist()


def test_mask_rules_on_a_synthetic_coloured_patch():
    src, cam = _src(), _cam()
    sh = C.shade(src, cam, C.rasterise(src, cam))
    m = C.derive_masks(sh["textured"], sh["hit"], cam)
    assert set(m) == set(C.MASKS_BY_GROUP["eye"])
    assert m["skin"][80, 10] and not m["skin"][52, 40] and not m["skin"][41, 50]
    assert m["sclera"][52, 35] and m["sclera"][57, 66] and not m["sclera"][41, 50]
    assert m["iris"][47, 50] and not m["iris"][52, 35]
    assert m["aperture_interior"][52, 35] and m["aperture_interior"][47, 50]
    assert m["aperture_interior"][52, 50], "the enclosed pupil is filled into the opening"
    assert not m["aperture_interior"][41, 50] and not m["aperture_interior"][80, 10]
    assert m["dark_all"][41, 50] and m["dark_all"][13, 50]
    assert m["dark_band"][41, 50], "the band touching the opening is in dark_band"
    assert not m["dark_band"][52, 50], "a small unconnected pupil is below the component area floor and is not in dark_band"
    assert not m["dark_band"][13, 50], "the separate brow is excluded from dark_band"
    assert not (m["skin"] & m["dark_all"]).any() and not (m["skin"] & m["sclera"]).any()


def test_face_masks_hair_is_above_the_eye_line_only():
    t = np.zeros((N, N, 3), np.uint8)
    t[:] = SKIN
    t[0:40, :] = (240, 235, 220)           # cream block above the eye line (row 50)
    t[70:100, :] = (240, 235, 220)         # cream block below it (a collar)
    src = _src()
    src["texture"] = t
    cam = _cam("face")
    sh = C.shade(src, cam, C.rasterise(src, cam))
    m = C.derive_masks(sh["textured"], sh["hit"], cam)
    assert set(m) == set(C.MASKS_BY_GROUP["face"])
    assert m["hair"][20, 50] and not m["hair"][85, 50]
    assert m["non_skin"][20, 50] and m["skin"][55, 50] and not (m["skin"] & m["non_skin"]).any()


def test_camera_table_is_one_matched_table():
    fr = {"left": dict(centre=np.array([0.035, 0.78, 0.04]), forward=np.array([0.4, 0.13, 0.9]), up=np.array([-0.28, 0.96, 0.0]), scale=0.95),
          "right": dict(centre=np.array([-0.035, 0.78, 0.04]), forward=np.array([-0.38, 0.11, 0.92]), up=np.array([0.28, 0.96, 0.0]), scale=0.95)}
    cams = C.camera_table(fr)
    names = [c["name"] for c in cams]
    assert len(names) == len(set(names)) == 11
    assert {"face_front", "face_three_quarter_left", "face_three_quarter_right", "face_profile_left", "face_profile_right"} <= set(names)
    for side in ("left", "right"):
        assert {f"eye_{side}_front", f"eye_{side}_oblique_in", f"eye_{side}_oblique_out"} <= set(names)
    face = [c for c in cams if c["group"] == "face"]
    assert len({tuple(c["origin"]) for c in face}) == 1 and len({tuple(c["up"]) for c in face}) == 1
    for c in cams:
        B = np.stack([c["right"], c["up"], c["forward"]])
        assert np.allclose(B @ B.T, np.eye(3), atol=1e-9) and c["resolution"][0] == c["resolution"][1] == int(round(2 * c["half_extent_m"] / c["pixel_m"]))
    by = {c["name"]: c for c in cams}
    for side, inward in (("left", -1.0), ("right", 1.0)):
        fw = np.array(by[f"eye_{side}_front"]["forward"])
        assert np.dot(by[f"eye_{side}_oblique_in"]["forward"], [inward, 0, 0]) > np.dot(fw, [inward, 0, 0])
        assert np.dot(by[f"eye_{side}_oblique_out"]["forward"], [inward, 0, 0]) < np.dot(fw, [inward, 0, 0])
    assert np.allclose(by["face_front"]["forward"], [0, 0, 1]) and np.allclose(by["face_profile_left"]["forward"], [1, 0, 0])


def test_manifest_completeness(tmp_path):
    src = _src(True)
    cams = [_cam("eye"), _cam("face")]
    cams[1]["name"] = "syn_face_x"
    out = tmp_path / "evidence" / "stamp"
    records, det = C.capture(src, cams, out, determinism_cameras=("syn_eye",))
    reg = tmp_path / "reg.json"
    reg.write_text("{}")
    frm = tmp_path / "frames.json"
    frm.write_text("{}")
    fr = {s: dict(centre=np.zeros(3), forward=np.array([0, 0, 1.0]), up=np.array([0, 1.0, 0]), scale=1.0) for s in ("left", "right")}
    man = C.build_manifest(src_path=tmp_path / "m.glb", sha_start=C.SOURCE_SHA, sha_end=C.SOURCE_SHA, reg_path=reg, frames_path=frm, frames=fr, cameras=cams, records=records,
                           determinism=det, started="s", finished="f", src=src, out_dir=out)
    json.dumps(man)
    on_disk = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    assert set(on_disk) == {r["file"] for r in records}
    assert all(on_disk[r["file"]] == r["sha256"] for r in records)
    per_cam = {c["name"]: [r for r in records if r["camera"] == c["name"]] for c in cams}
    for c in cams:
        modes = {r["mode"] for r in per_cam[c["name"]]}
        assert {"textured", "clay", "mask", "mask_overlay"} <= modes
        assert {r["mask"] for r in per_cam[c["name"]] if r["mode"] == "mask"} == set(C.MASKS_BY_GROUP[c["group"]])
        assert len({tuple(r["size"]) for r in per_cam[c["name"]]}) == 1
    assert man["thresholds_frozen"] is False and man["visual_review_required"] is True
    assert man["source"]["unchanged"] is True and man["source"]["sha256_start"] == man["source"]["sha256_end"]
    assert isinstance(man["not_captured"], list) and man["not_captured"] and all("item" in x and "why" in x for x in man["not_captured"])
    assert {"Blink-100 source reference"} <= {x["item"] for x in man["not_captured"]}
    assert man["tool"]["tool_blob_sha"] and man["registration"]["sha256"] and man["eye_frames"]["sha256"]
    assert det and all(d["identical"] for d in det)
    assert set(man["mask_rules"]) >= {"skin", "dark_band", "aperture_interior", "hair"}


def test_source_change_is_reported(tmp_path):
    """A differing end hash marks the source as changed (and the CLI exit code is then non-zero)."""
    src = _src()
    reg = tmp_path / "r.json"
    reg.write_text("{}")
    fr = {s: dict(centre=np.zeros(3), forward=np.array([0, 0, 1.0]), up=np.array([0, 1.0, 0]), scale=1.0) for s in ("left", "right")}
    man = C.build_manifest(src_path=tmp_path / "m.glb", sha_start=C.SOURCE_SHA, sha_end="f" * 64, reg_path=reg, frames_path=reg, frames=fr, cameras=[], records=[], determinism=[],
                           started="s", finished="f", src=src, out_dir=tmp_path)
    assert man["source"]["unchanged"] is False


def test_static_tool_writes_nothing_outside_the_output_root():
    text = TOOL.read_text("utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    opens = re.findall(r"(?<![\w.])open\(([^)]*)\)", code)
    assert opens, "expected the exclusive-create and read helpers"
    for args in opens:
        assert re.search(r'"(rb|xb)"', args), f"open() with a mode other than rb / xb: {args}"
    assert code.count('"xb"') == 1                                  # exactly one write path: write_new
    for banned in ("write_text(", "write_bytes(", '"w"', "'w'", '"wb"', '"ab"', '"a"', "shutil", "os.remove", "unlink(", "os.rename", ".replace(str", "rmtree", "os.system", "Popen("):
        assert banned not in code, banned
    for banned_mod in ("bpy", "bmesh", "socket", "urllib", "requests", "http.client", "meshy", "unity"):
        assert not re.search(rf"^\s*(import|from)\s+{banned_mod}\b", code, re.M), banned_mod
    saves = re.findall(r"\.save\(([^)]*)\)", code)
    assert saves and all(s.startswith("buf") for s in saves), saves   # PNGs are encoded to memory; files only go through write_new
    assert "mkdir(parents=True, exist_ok=False)" in code
    assert all(m == "git" for m in re.findall(r'subprocess\.run\(\["(\w+)"', code))
    assert re.findall(r'run_git\("([a-z-]+)"', code) == ["rev-parse", "rev-parse", "hash-object", "status"]       # read-only git queries only
