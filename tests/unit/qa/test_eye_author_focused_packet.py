"""A one-side eye-author run is a bounded REGION_ONLY diagnostic: typed result, no OVERALL PASS, no whole-face export, marker in the GLB and the sidecar.
Small synthetic fixtures only (no Blender, no real run).  Regression: 9f03d8ed printed OVERALL PASS and exported a whole-face GLB with no Relay_LeftEye."""
import json
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import relay_eye_author_build as B
from factory.dcc import relay_eye_author_export as X
from factory.iterate import loop as IT
from factory.qa import eye_author as Q

ROOT = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------ typed result

def test_result_kind_matrix():
    assert Q.RESULT_KINDS == ("PASS", "FAIL", "FOCUSED_DIAGNOSTIC_PASS", "FOCUSED_DIAGNOSTIC_FAIL")
    assert Q.derive_result_kind("PASS", ("left", "right")) == "PASS"
    assert Q.derive_result_kind("FAIL", ("right", "left")) == "FAIL"
    assert Q.derive_result_kind("PASS", ("left",)) == "FOCUSED_DIAGNOSTIC_PASS"
    assert Q.derive_result_kind("FAIL", ("right",)) == "FOCUSED_DIAGNOSTIC_FAIL"
    assert Q.derive_result_kind("PASS", ()) == "FOCUSED_DIAGNOSTIC_PASS"
    with pytest.raises(ValueError):
        Q.derive_result_kind("PENDING", ("left", "right"))


def test_full_run_status_semantics_are_unchanged():
    assert Q.derive_run_status({"left": "PASS", "right": "PASS"}, ("left", "right"), [], ()) == "PASS"
    assert Q.derive_run_status({"left": "PASS", "right": "FAIL"}, ("left", "right"), [], ()) == "FAIL"
    assert Q.derive_run_status({"left": "PASS", "right": "PASS"}, ("left", "right"), ["x"], ()) == "FAIL"
    assert Q.derive_run_status({"left": "NOT_EVALUATED", "right": "PASS"}, ("right",), [], ()) == "PASS"


@pytest.mark.parametrize("kind", ("FOCUSED_DIAGNOSTIC_PASS", "FOCUSED_DIAGNOSTIC_FAIL"))
def test_focused_line_is_region_only_and_never_overall_pass(kind):
    line = Q.overall_line(kind)
    assert "OVERALL PASS" not in line and "REGION_ONLY" in line and not Q.is_avatar_readiness(kind)
    with pytest.raises(ValueError):
        Q.overall_line("PASS ")


def test_only_a_full_pass_is_readiness():
    assert [k for k in Q.RESULT_KINDS if Q.is_avatar_readiness(k)] == ["PASS"]
    assert Q.overall_line("FAIL") == "OVERALL FAIL" and Q.overall_line("PASS") == "OVERALL PASS"


def test_cli_source_uses_typed_result_and_documents_exit_zero():
    src = (ROOT / "tools/relay_eye_author.py").read_text("utf-8")
    assert "overall_line" in src and "result_kind" in src
    assert not re.search(r'print\(\s*"OVERALL"\s*,\s*report\["status"\]', src)
    assert 'return 0 if report["status"] == "PASS" else 1' not in src
    assert "FOCUSED_DIAGNOSTIC_PASS" in src.split('"""', 2)[1]            # the module docstring says what exit 0 means for a focused run
    doc = (ROOT / "docs/afgen/relay-false-green/region-packet-eye-author.md").read_text("utf-8")
    assert "exit" in doc.lower() and "FOCUSED_DIAGNOSTIC_PASS" in doc and "Relay_RegionWindow" in doc


# ------------------------------------------------------------------ the skipped side is not built

def test_an_unauthored_side_is_skipped_entirely_and_leaves_the_state_untouched():
    class S:                                    # any access to the shared state by a skipped side would fail loudly
        def __getattr__(self, name):
            raise AssertionError("author_side touched S.%s for a skipped side" % name)
    P = np.array([[0, 0, 0], [0.01, 0, 0], [0.01, 0.01, 0], [0, 0.01, 0]], float)
    import factory.dcc.relay_eye_author as A
    orig = A.eye_frame
    A.eye_frame = lambda P_, loop, hint, tris: (np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
    try:
        iface = {"openings": {"left": {"mesh_vertex_indices": [0, 1, 2, 3]}}}
        world = {}
        params = {"eyes": {"left": {"axis": [0, 0, 1]}}}
        # S.P / S.patch_tris are read for the frame only; give a minimal object for those two
        s = type("S", (), dict(P=P, patch_tris=np.array([[0, 1, 2]])))()
        rec = B.author_side(s, 0, "left", iface, world, params, authored=False)
    finally:
        A.eye_frame = orig
    assert rec["skipped"] is True and rec["side"] == "left" and set(rec) == {"side", "side_index", "o", "E", "skipped"}
    assert "collar_base" not in rec and "centre" not in rec                   # no socket, no eyeball, no collar, no shell


# ------------------------------------------------------------------ the bounded window

def test_region_window_keeps_the_authored_neighbourhood_and_drops_the_other_side():
    xs = np.linspace(-0.1, 0.1, 41)
    P = np.array([[x, y, 0.0] for x in xs for y in (0.0, 0.005)], float)
    n = len(xs)
    tris = np.array([(2 * i, 2 * i + 1, 2 * i + 3) for i in range(n - 1)] + [(2 * i, 2 * i + 3, 2 * i + 2) for i in range(n - 1)])
    left_o, right_o = np.array([0.04, 0, 0]), np.array([-0.04, 0, 0])
    win = X.region_window(P, {"patch": tris, "collar": np.zeros((0, 3), np.int64)}, [left_o], [right_o], 0.045, 0.030)
    kept = win["patch"]
    cen = P[kept].mean(1)
    assert len(kept) and (np.linalg.norm(cen - left_o, axis=1) < 0.045).all()
    assert (np.linalg.norm(cen - right_o, axis=1) >= 0.030).all()
    assert len(kept) < len(tris)                                              # bounded: the rest of the face is not in the packet
    assert len(win["collar"]) == 0
    with pytest.raises(X.ExportRefused):
        X.region_window(P, {"patch": tris}, [np.array([5.0, 5.0, 5.0])], [], 0.045, 0.030)


# ------------------------------------------------------------------ the exporter refuses a whole-face partial and requires the marker

def _interface(tmp_path):
    doc = dict(asset=dict(version="2.0"), images=[], textures=[], samplers=[dict(magFilter=9729, minFilter=9987)],
               materials=[dict(name="budget", pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1])), dict(name="eye_patch_original_chart", pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1]))])
    p = tmp_path / "interface.gltf"
    p.write_text(json.dumps(doc), "utf-8")
    return p


def _face(name):
    P = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], np.float32)
    return dict(name=name, positions=P, normals=np.tile([0, 0, 1.0], (3, 1)), uv=np.zeros((3, 2)), groups=[("patch", np.array([[0, 1, 2]]), "patch")],
                deltas=[np.zeros((3, 3), np.float32)])


def _eye(name):
    v = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], np.float32)
    return dict(name=name, centre=[0.03, 0.0, 0.0], vertices=v, normals=np.tile([0, 0, 1.0], (3, 1)), uv=np.zeros((3, 2)), tris=np.array([[0, 1, 2]]), extras={})


def _packet(sides=("left",)):
    return dict(packet_kind="REGION_ONLY", authored_sides=list(sides), result_kind="FOCUSED_DIAGNOSTIC_PENDING", certifiable=False, source_sha256="a" * 64,
                editable_regions=["left_eyeball"], protected_regions=["right_eyeball"])


def _glb_nodes(path):
    b = Path(path).read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    return json.loads(b[20:20 + n])


def test_whole_face_node_without_both_eyes_is_refused(tmp_path):
    for packet in (None, _packet()):
        with pytest.raises(X.ExportRefused, match="whole-face"):
            X.write_author_glb(tmp_path / "x.glb", _face("Relay_Body"), [_eye("Relay_LeftEye")], _interface(tmp_path), None, ["Blink"], "t", packet=packet)
    assert not (tmp_path / "x.glb").exists()


def test_partial_export_requires_packet_metadata(tmp_path):
    with pytest.raises(X.ExportRefused, match="packet metadata"):
        X.write_author_glb(tmp_path / "x.glb", _face("Relay_RegionWindow"), [_eye("Relay_LeftEye")], _interface(tmp_path), None, ["Blink"], "t")
    bad = _packet()
    del bad["protected_regions"]
    with pytest.raises(X.ExportRefused, match="protected_regions"):
        X.write_author_glb(tmp_path / "x.glb", _face("Relay_RegionWindow"), [_eye("Relay_LeftEye")], _interface(tmp_path), None, ["Blink"], "t", packet=bad)
    with pytest.raises(X.ExportRefused, match="certifiable"):
        X.write_author_glb(tmp_path / "x.glb", _face("Relay_RegionWindow"), [_eye("Relay_LeftEye")], _interface(tmp_path), None, ["Blink"], "t", packet=dict(_packet(), certifiable=True))
    with pytest.raises(X.ExportRefused, match="authored_sides"):
        X.write_author_glb(tmp_path / "x.glb", _face("Relay_RegionWindow"), [_eye("Relay_RightEye")], _interface(tmp_path), None, ["Blink"], "t", packet=_packet(("left",)))


def test_region_packet_carries_marker_in_glb_and_sidecar(tmp_path):
    sha = X.write_author_glb(tmp_path / "relay-eye-author.glb", _face("Relay_RegionWindow"), [_eye("Relay_LeftEye")], _interface(tmp_path), None, ["Blink"], "t", packet=_packet())
    doc = _glb_nodes(tmp_path / "relay-eye-author.glb")
    names = [n["name"] for n in doc["nodes"]]
    assert names == ["Relay_RegionWindow", "Relay_LeftEye"] and "Relay_Body" not in names and "Relay_RightEye" not in names
    mk = doc["asset"]["extras"]["region_packet"]
    assert mk["packet_kind"] == "REGION_ONLY" and mk["authored_sides"] == ["left"] and mk["certifiable"] is False and mk["source_sha256"] == "a" * 64
    assert "candidate_sha256" not in mk                                       # a GLB cannot embed its own hash
    side = json.loads((tmp_path / "region-packet.json").read_text("utf-8"))
    assert side["candidate_sha256"] == sha and side["packet_kind"] == "REGION_ONLY" and side["certifiable"] is False
    X.update_sidecar(tmp_path / "relay-eye-author.glb", result_kind="FOCUSED_DIAGNOSTIC_PASS")
    side = json.loads((tmp_path / "region-packet.json").read_text("utf-8"))
    assert side["result_kind"] == "FOCUSED_DIAGNOSTIC_PASS" and side["certifiable"] is False and side["candidate_sha256"] == sha


def test_complete_face_export_is_unchanged_and_unmarked(tmp_path):
    X.write_author_glb(tmp_path / "f.glb", _face("Relay_Body"), [_eye("Relay_LeftEye"), _eye("Relay_RightEye")], _interface(tmp_path), None, ["Blink"], "t")
    doc = _glb_nodes(tmp_path / "f.glb")
    assert [n["name"] for n in doc["nodes"]][0] == "Relay_Body" and "extras" not in doc["asset"] and not (tmp_path / "region-packet.json").exists()
    with pytest.raises(X.ExportRefused, match="REGION_ONLY"):
        X.write_author_glb(tmp_path / "g.glb", _face("Relay_Body"), [_eye("Relay_LeftEye"), _eye("Relay_RightEye")], _interface(tmp_path), None, ["Blink"], "t", packet=_packet(("left", "right")))


# ------------------------------------------------------------------ FAST_LOOP.json is consistent

def test_fast_marker_records_region_only_for_one_side_and_never_certifiable(tmp_path):
    one = IT.write_fast_marker(tmp_path / "a", reason="r", inputs={}, mode=IT.IterationMode(False, ("right",)))
    d = json.loads(one.read_text("utf-8"))
    assert d["region_only"] is True and d["authored_sides"] == ["right"] and d["certifiable"] is False and d["status"] == "FAST_LOOP_NOT_CERTIFIABLE"
    IT.update_fast_marker(tmp_path / "a", result_kind="FOCUSED_DIAGNOSTIC_PASS")
    d = json.loads(one.read_text("utf-8"))
    assert d["result_kind"] == "FOCUSED_DIAGNOSTIC_PASS" and d["certifiable"] is False and d["status"] == "FAST_LOOP_NOT_CERTIFIABLE"
    both = json.loads(IT.write_fast_marker(tmp_path / "b", reason="r", inputs={}, mode=IT.IterationMode(False, ("left", "right"))).read_text("utf-8"))
    assert "region_only" not in both
