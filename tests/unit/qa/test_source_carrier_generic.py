"""Generic source-preserving-carrier capability (tools.source_preserving_carrier + factory.avatar.carrier_baseline + factory.qa.carrier_visual_coverage + factory.qa.carrier_failure_classes).

Everything here is product-neutral: synthetic meshes, plus the committed evidence of the real negative / positive controls (docs/afgen/source-carrier/...).  Relay-bound constants must never appear in the shared tool."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree

from factory.qa import carrier_failure_classes as FC
from factory.qa import carrier_visual_coverage as VC
from factory.qa import face_carrier_bake as CB
from factory.qa import face_preflight as PF
from tools import relay_source_semantics as SEM
from tools import source_preserving_carrier as SC

REPO = Path(__file__).resolve().parents[3]


def grid(n=40, size=0.4):
    """A flat, UV-mapped square sheet (collapses freely in its interior; its rim is a mesh boundary)."""
    xs = np.linspace(0, size, n + 1)
    P = np.array([[x, y, 0.0] for y in xs for x in xs])
    UV = np.array([[x / size, y / size] for y in xs for x in xs])
    F = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 1, a + n + 2
            F += [[a, b, c], [b, d, c]]
    P = P + np.array([0.0, 0.0, 0.0])
    N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
    return CB.SourceSurface(P, np.array(F), N, UV)


def sphere(n=24, m=48, r=0.5):
    th, ph = np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, m + 1)
    P = np.array([[r * np.sin(t) * np.cos(p), r * np.cos(t), r * np.sin(t) * np.sin(p)] for t in th for p in ph])
    UV = np.array([[j / m, i / n] for i in range(n + 1) for j in range(m + 1)])
    F = []
    for i in range(n):
        for j in range(m):
            a = i * (m + 1) + j
            F += [[a, a + m + 1, a + 1], [a + 1, a + m + 1, a + m + 2]]
    N = P / np.linalg.norm(P, axis=1, keepdims=True)
    return CB.SourceSurface(P, np.array(F), N, UV)


@pytest.fixture(autouse=True)
def _no_texture_file(monkeypatch):
    monkeypatch.setattr(SC, "texture_size", lambda spec: 1024.0)


def make_spec(S, tmp):
    spec = SC.Spec("synthetic", "none.glb", "0" * 64, tmp)
    isl, _ = SEM.islands(S)
    np.save(spec.face_island_path, isl.astype(np.int32))
    np.savez_compressed(spec.baseline_path, colour_centres=np.zeros((0, 3)), shading_centres=np.zeros((0, 3)))
    return spec


def arrays_of(S):
    F = S.F_oriented
    return {"P": S.P[F].reshape(-1, 3), "F": np.arange(len(F) * 3).reshape(-1, 3), "UV": S.UV[F].reshape(-1, 2), "N": S.N[F].reshape(-1, 3), "FM": np.zeros(len(F), np.int32), "cuv": S.UV[F], "cn": S.N[F]}


# -------------------------------------------------------------------- product-bound constants stay out of the shared tool
def test_the_shared_tool_carries_no_relay_bound_coordinate_region_or_path():
    text = (REPO / "tools" / "source_preserving_carrier.py").read_text("utf-8")
    for banned in ("SHOE_Y_M", "-0.78", "region_of", "relay_whole_avatar_census", "docs/afgen", "relay-false-green", "SMALL_ISLAND_FACES = 300", "wrist_cuff", "shoe_foot"):
        assert banned not in text, banned
    imports = [ln for ln in text.splitlines() if ln.startswith(("from tools import", "from factory"))]
    relay_named = [ln for ln in imports if "relay_" in ln]
    # the ONLY Relay-named imports are the product-neutral helpers awaiting extraction (see the recipe's extraction_status)
    assert all(("relay_fidelity_wholebody" in ln) or ("relay_qem" in ln) or ("relay_source_semantics" in ln) for ln in relay_named), relay_named


def test_parameters_are_measured_from_the_source_and_scale_with_it():
    small, big = sphere(r=0.5), sphere(r=1.5)
    with tempfile.TemporaryDirectory() as t:
        a = SC.measure_parameters(small, SC.Spec("a", "x.glb", "0" * 64, t))
        b = SC.measure_parameters(big, SC.Spec("b", "x.glb", "0" * 64, t))
    assert abs(b["eps_mm"] / a["eps_mm"] - 3.0) < 0.05
    assert a["extent_mm"] == [1000.0, 1000.0, 1000.0] and b["extent_mm"] == [3000.0, 3000.0, 3000.0]
    assert a["bbox_hi_m"] != b["bbox_hi_m"] and a["product"] == "a"
    assert "shoe_y_m" not in a and "regions" not in a


def test_detail_pins_expand_only_around_the_unexplained_faces():
    pts = np.array([[x * 0.01, 0.0, 0.0] for x in range(100)])
    pins = SC.expand_detail_pins(cKDTree(pts), np.array([[0.20, 0, 0]]), np.array([[20, 21, 22]]), 0.0125, len(pts))
    on = np.nonzero(pins)[0]
    assert on.min() >= 19 and on.max() <= 22, on
    assert pins.sum() < 10 and not SC.expand_detail_pins(cKDTree(pts), np.zeros((0, 3)), np.zeros((0, 3), int), 0.01, 100).any()


# -------------------------------------------------------------------- the whole-avatar preflight refuses an unsimplified or incomplete carrier
def test_a_flat_sheet_collapsed_to_giant_triangles_is_refused_by_the_extent_and_boundary_gates():
    S = grid()
    with tempfile.TemporaryDirectory() as t:
        spec = make_spec(S, Path(t))
        prm = SC.measure_parameters(S, spec)
        pl = SC.decimate(S, spec, prm, None, log=lambda *a: None)
        pf = SC.preflight(S, spec, prm, pl["arr"])
        assert not pf["ok"] and "max_extent_m" in pf["violated"]


def test_a_missing_island_and_an_unsimplified_carrier_are_refused():
    S = sphere()
    with tempfile.TemporaryDirectory() as t:
        spec = make_spec(S, Path(t))
        prm = SC.measure_parameters(S, spec)
        same = SC.preflight(S, spec, prm, arrays_of(S))
        assert "nothing_simplified" in same["violated"], same["violated"]
        arr = arrays_of(S)
        keep = np.arange(len(S.F_oriented)) < len(S.F_oriented) // 2         # half of the avatar is missing
        half = {"P": S.P[S.F_oriented[keep]].reshape(-1, 3), "F": np.arange(int(keep.sum()) * 3).reshape(-1, 3), "UV": S.UV[S.F_oriented[keep]].reshape(-1, 2), "N": S.N[S.F_oriented[keep]].reshape(-1, 3),
                "FM": np.zeros(int(keep.sum()), np.int32), "cuv": S.UV[S.F_oriented[keep]], "cn": S.N[S.F_oriented[keep]]}
        missing = SC.preflight(S, spec, prm, half)
        assert not missing["ok"] and ("island_census" in missing["violated"] or "boundary_edges_outside" in missing["violated"]), missing["violated"]


def test_a_real_simplification_of_a_dense_closed_surface_passes_the_whole_avatar_preflight_and_keeps_exact_source_vertices():
    S = sphere(64, 96)
    with tempfile.TemporaryDirectory() as t:
        spec = make_spec(S, Path(t))
        prm = SC.measure_parameters(S, spec)
        pl = SC.decimate(S, spec, prm, None, log=lambda *a: None)
        assert len(pl["arr"]["F"]) < len(S.F_oriented)
        d, _ = cKDTree(S.P).query(pl["arr"]["P"])
        assert d.max() < 1e-12                                              # every surviving vertex is an exact source vertex
        pf = SC.preflight(S, spec, prm, pl["arr"])
        assert pf["ok"], (pf["violated"], pf["keys"])


# -------------------------------------------------------------------- failure classes are wired to real checks, fixtures and regressions
def test_every_generic_failure_class_names_a_real_check_a_real_fixture_and_an_existing_regression():
    known = set(PF.LIMITS) | {"foreign_colour_faces", "shading_normal_faces", "island_census", "deviation_max_mm"}
    ids = [c["id"] for c in FC.CLASSES]
    assert len(ids) == len(set(ids)) and len(ids) >= 10
    for c in FC.CLASSES:
        assert set(c["detected_by"]) <= known, c["id"]
        assert FC.node_exists(REPO, c["regression"]), (c["id"], c["regression"])
        if c["fixture"]:
            assert (REPO / c["fixture"]).is_file(), (c["id"], c["fixture"])
    required = {"unresolved_origin_vertices", "stretched_web_triangles", "unexpected_long_edges", "torn_wrist_cuff_transition", "foreign_colour_shards", "pants_streaks_and_stretched_leg_faces",
                "missing_source_components", "uv_material_normal_loss", "artificial_seams_and_open_edges", "cross_layer_welding", "regional_pass_whole_avatar_broken"}
    assert required <= set(ids)


# -------------------------------------------------------------------- required matched visual coverage
def fake_evidence(tmp, shades=("textured", "clay", "wire"), drop=None):
    ev = {"steps": [], "capture_sha256": {}}
    i = 0
    for shade in shades:
        for cam in VC.REQUIRED_CAMERAS:
            for who in (("carrier",) if shade == "wire" else ("source", "carrier")):
                if (shade, cam, who) == drop:
                    continue
                i += 1
                name = f"{i:03d}-{shade}-{cam}-{who}.png"
                Image.new("RGB", (8, 8), (i % 255, 1, 1)).save(tmp / name)
                ev["steps"].append({"index": i, "id": f"{shade}-{cam}-{who}", "file": name, "camera": cam, "shade": shade, "shows": [who]})
                ev["capture_sha256"][name] = hashlib.sha256((tmp / name).read_bytes()).hexdigest()
    (tmp / "evidence.json").write_text(json.dumps(ev), "utf-8")
    return tmp / "evidence.json"


def test_visual_coverage_requires_every_view_in_clean_textured_clay_and_wireframe(tmp_path):
    full = VC.coverage(fake_evidence(tmp_path))
    assert full["complete"] and all(full["groups_complete"].values())
    (tmp_path / "t").mkdir()
    only_textured = VC.coverage(fake_evidence(tmp_path / "t", shades=("textured",)))
    assert not only_textured["complete"] and {m["shade"] for m in only_textured["missing"]} == {"clay", "wire"}
    (tmp_path / "d").mkdir()
    dropped = VC.coverage(fake_evidence(tmp_path / "d", drop=("textured", "wrist_radial_left", "source")))
    assert not dropped["complete"] and dropped["missing"] == [{"shade": "textured", "camera": "wrist_radial_left", "missing": ["source"]}]
    assert {"whole_front_back", "whole_sides", "whole_three_quarter", "face", "clothing_transitions", "joints", "hands", "crotch", "legs", "feet", "accessories"} <= set(VC.GROUPS)


def test_a_tampered_capture_does_not_count_as_coverage(tmp_path):
    ev = fake_evidence(tmp_path)
    f = next(tmp_path.glob("001-*.png"))
    Image.new("RGB", (8, 8), (255, 255, 255)).save(f)
    r = VC.coverage(ev)
    assert not r["complete"] and r["capture_problems"]


# -------------------------------------------------------------------- the derive checkpoint is durable only when it is complete and hash-bound
def _ck_spec(tmp):
    SCm = SC
    base = tmp / "baseline.npz"
    isl = tmp / "island.npy"
    np.savez(base, a=np.arange(3))
    np.save(isl, np.arange(3))
    return SCm.Spec("demo", "src.glb", "a" * 64, tmp, face_island_path=isl, baseline_path=base)


def test_a_complete_bound_checkpoint_resumes_and_any_mismatch_is_ignored(tmp_path):
    spec = _ck_spec(tmp_path)
    prm = {"eps_mm": 0.5, "source_sha256": "a" * 64}
    detail = np.zeros(100, bool)
    detail[[3, 9, 40]] = True
    SC._save_checkpoint(spec, prm, 1, detail, [{"round": 0}])
    rec, ids = SC._load_checkpoint(spec, prm, 100)
    assert list(ids) == [3, 9, 40] and rec["next_round"] == 1
    assert SC._load_checkpoint(spec, {**prm, "eps_mm": 0.6}, 100) is None                 # different parameters
    assert SC._load_checkpoint(spec, prm, 10) is None                                      # pins out of range for this mesh
    (tmp_path / "derive-checkpoint-pins-r1.npy").write_bytes(b"corrupt")
    assert SC._load_checkpoint(spec, prm, 100) is None                                     # pins file changed after the checkpoint
    (tmp_path / "derive-checkpoint.json").write_text("{not json")
    assert SC._load_checkpoint(spec, prm, 100) is None                                     # partial record
