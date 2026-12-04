"""Frozen v11 of the Relay eye author: every output-affecting parameter comes from the frozen contract, and a run cannot PASS otherwise.

Rejected e243db57 (Codex): its aperture rounding fraction, its liner rule and its skin-sample offset were CODE constants while the plan bound frozen v10 -- a focused PASS
that was a false green.  These tests reproduce that situation as a negative (v10 does not cover the output-affecting registry -> FAIL) and pin v11 (it covers it).
The LOCAL visual checks are exercised on synthetic controls and on the rejected e243db57 fixture (read-only; skipped when builds/ is absent).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import relay_eye_author as A
from factory.dcc import relay_eye_params as PRM
from factory.iterate import invocation as INV
from factory.qa import eye_author as Q
from factory.qa import eye_glb as GLB
from factory.qa import eye_local_checks as LC

ROOT = Path(__file__).resolve().parents[3]
V10 = ROOT / "contracts/eye/relay-eye-author-frozen-v10.json"
V11 = ROOT / "contracts/eye/relay-eye-author-frozen-v11.json"
E243 = ROOT / "builds/_dev/relay/eye-author/20261008T023320Z"
SCALE = 0.9519234164712698                       # the Relay world scale (tools.relay_eye_boundary world["scale"])


def _load(path):
    return json.loads(Path(path).read_text("utf-8"))


def _stores(frozen):
    rules = PRM.Tracked("author_rules", {k: (tuple(v) if isinstance(v, list) else v) for k, v in frozen["author_rules"].items()})
    thr = PRM.Tracked("thresholds", dict(frozen["thresholds"]))
    return rules, thr


@pytest.fixture
def v11_live():
    """Apply frozen v11 to the live stores the way the tool does and restore them afterwards."""
    saved_r, saved_t = dict(A.RULES), dict(Q.THRESHOLDS)
    f = _load(V11)
    for k, v in f["author_rules"].items():
        A.RULES[k] = tuple(v) if isinstance(v, list) else v
    for k, v in f["thresholds"].items():
        Q.THRESHOLDS[k] = v
    A.RULES.reset_tracking()
    Q.THRESHOLDS.reset_tracking()
    yield f
    A.RULES.clear()
    A.RULES.update(saved_r)
    Q.THRESHOLDS.clear()
    Q.THRESHOLDS.update(saved_t)
    A.RULES.reset_tracking()
    Q.THRESHOLDS.reset_tracking()


# ---------------------------------------------------------------- A: the contract
def test_v10_is_untouched_and_v11_supersedes_it():
    assert hashlib.sha256(V10.read_bytes()).hexdigest().startswith("95c0767d")
    f = _load(V11)
    assert f["version"] == "relay-eye-author-frozen/11" and "v10" in f["supersedes"]
    assert f["frozen_before_run"] is True


def test_v11_carries_every_registered_output_affecting_parameter():
    f = _load(V11)
    missing_r = set(PRM.OUTPUT_AFFECTING_RULES) - set(f["author_rules"])
    missing_t = set(PRM.OUTPUT_AFFECTING_THRESHOLDS) - set(f["thresholds"])
    assert not missing_r and not missing_t
    # the named constants of e243db57 that lived in code
    for name in ("aperture_round_fraction", "liner_upper_mm", "liner_lower_mm", "liner_upper_ramp_mm", "skin_sample_from_mm", "skin_sample_to_mm", "iris_pupil_edge_mm",
                 "iris_limbus_edge_mm", "design_blue_margin", "design_ransac_iterations", "aperture_graph_sigma_upper_mm", "eyeball_texture_px", "lid_zone_mm"):
        assert name in f["author_rules"], name


def test_the_tool_binds_the_current_frozen_contract():
    from tools import relay_eye_author as RA
    assert RA.FROZEN.name == "relay-eye-author-frozen-v12.json" and RA.FROZEN.exists()


def test_every_parameter_the_code_reads_is_registered():
    """Static audit: every string key read from the tracked stores in the authoring code is in the registry (a new constant cannot hide in code)."""
    pat = re.compile(r'\b(?:R_|rules|RULES|thr_|thr|THRESHOLDS)\[\s*"([A-Za-z_0-9]+)"\s*\]')
    files = ["factory/dcc/relay_eye_author.py", "factory/dcc/relay_eye_author_build.py", "factory/dcc/relay_eye_procedural.py", "factory/dcc/relay_eye_author_cut.py",
             "factory/dcc/relay_eye_author_export.py", "factory/qa/eye_local_checks.py", "tools/relay_eye_author.py", "factory/qa/eye_author.py"]
    registry = set(PRM.OUTPUT_AFFECTING_RULES) | set(PRM.OUTPUT_AFFECTING_THRESHOLDS) | set(PRM.OUTPUT_AFFECTING_RULES_V12) | set(PRM.OUTPUT_AFFECTING_THRESHOLDS_V12)
    unregistered = {}
    for f in files:
        for m in pat.finditer((ROOT / f).read_text("utf-8")):
            if m.group(1) not in registry:
                unregistered.setdefault(f, set()).add(m.group(1))
    assert not unregistered, unregistered


# ---------------------------------------------------------------- B: enforcement
def test_v10_does_not_cover_the_registry__the_e243db57_situation_fails():
    """NEGATIVE regression: the parameters e243db57 used from code are absent from v10 -> coverage fails and so does every status derived from it."""
    v10 = _load(V10)
    rules, thr = _stores(v10)
    probs = PRM.coverage_problems(v10, rules, thr)
    text = "\n".join(probs)
    for name in ("aperture_round_fraction", "liner_upper_mm", "skin_sample_from_mm", "iris_pupil_edge_mm"):
        assert name in text, name
    assert Q.derive_eye_status("right", ["right"], [], [], {}, probs) == "FAIL"
    assert Q.derive_eye_status("right", ["right"], [], [], {}, []) == "PASS"
    assert Q.derive_run_status({"right": "PASS", "left": "NOT_EVALUATED"}, ["right"], [], probs) == "FAIL"
    assert Q.derive_run_status({"right": "PASS", "left": "NOT_EVALUATED"}, ["right"], [], []) == "PASS"
    assert Q.derive_run_status({"right": "FAIL"}, ["right"], [], []) == "FAIL"


def test_v11_covers_the_registry_and_the_live_stores():
    f = _load(V11)
    rules, thr = _stores(f)
    assert PRM.coverage_problems(f, rules, thr) == []


def test_a_value_held_only_in_code_fails_the_coverage():
    f = _load(V11)
    rules, thr = _stores(f)
    rules["a_code_only_constant"] = 3.0                         # a live value the frozen contract does not carry
    assert any("a_code_only_constant" in p for p in PRM.coverage_problems(f, rules, thr))
    rules2, thr2 = _stores(f)
    rules2.get("another_constant", 0.5)                         # read with a code default
    assert any("another_constant" in p and "code default" in p for p in PRM.coverage_problems(f, rules2, thr2))


def test_a_missing_frozen_key_raises_instead_of_defaulting():
    rules = PRM.Tracked("author_rules", {"a": 1})
    with pytest.raises(PRM.FrozenParameterMissing):
        rules["aperture_round_fraction"]
    assert rules["a"] == 1 and rules.consumed == {"a"}


def test_the_consumed_table_names_value_and_frozen_source(v11_live):
    A.RULES["aperture_round_fraction"]
    Q.THRESHOLDS["void_pixels_max"]
    rows = {r["name"]: r for r in PRM.consumed_table(v11_live, A.RULES, Q.THRESHOLDS)}
    assert rows["aperture_round_fraction"]["frozen_source"] == "author_rules.aperture_round_fraction" and rows["aperture_round_fraction"]["matches_frozen"]
    assert rows["void_pixels_max"]["frozen_source"] == "thresholds.void_pixels_max"


def test_apply_frozen_loads_v11_and_detects_an_edit_after_binding(tmp_path, v11_live):
    from tools import relay_eye_author as RA
    f = tmp_path / "frozen.json"
    f.write_bytes(V11.read_bytes())
    frozen, sha, applied = RA.apply_frozen(f)
    assert sha == hashlib.sha256(V11.read_bytes()).hexdigest()
    RA.verify_unchanged(f, sha, applied)                                           # unchanged: fine
    edited = _load(f)
    edited["author_rules"]["aperture_round_fraction"] = 0.2
    f.write_text(json.dumps(edited), "utf-8")
    with pytest.raises(RA.FrozenChanged):
        RA.verify_unchanged(f, sha, applied)


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)


def test_editing_v11_after_the_plan_bound_its_hash_is_refused(tmp_path):
    """The plan binds frozen_sha256; the invocation gate refuses any later edit (pattern of tests/unit/chronicle/test_invocation_authority.py, built on INV only)."""
    (tmp_path / "contracts/eye").mkdir(parents=True)
    (tmp_path / "interface").mkdir()
    (tmp_path / "interface/repaired-working-mesh.glb").write_bytes(b"glb")
    fz = tmp_path / "contracts/eye/relay-eye-author-frozen-v11.json"
    fz.write_bytes(V11.read_bytes())
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x")
    auth = {"schema": INV.SCHEMA, "tool": "relay_eye_author", "source_sha256": hashlib.sha256(b"glb").hexdigest(), "sides": ["right"], "mode": INV.FOCUSED,
            "certifiable": False, "full_certification": False, "frozen_sha256": hashlib.sha256(fz.read_bytes()).hexdigest(), "output_namespace": "builds/_dev/relay/eye-author"}
    kw = dict(tool="relay_eye_author", root=tmp_path, interface_glb=tmp_path / "interface/repaired-working-mesh.glb", frozen=fz, sides=("right",), full_certification=False,
              output_dir=tmp_path / "builds/_dev/relay/eye-author")
    assert INV.require_authorized([auth], INV.request(**kw))["frozen_sha256"] == auth["frozen_sha256"]
    edited = _load(fz)
    edited["author_rules"]["liner_upper_mm"] = 2.5
    fz.write_text(json.dumps(edited), "utf-8")                                      # edited after binding, uncommitted
    with pytest.raises(INV.InvocationRefused, match="frozen parameters"):
        INV.require_authorized([auth], INV.request(**kw))
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "edit")      # committed but a different hash: still refused
    with pytest.raises(INV.InvocationRefused, match="frozen parameters"):
        INV.require_authorized([auth], INV.request(**kw))


# ---------------------------------------------------------------- C: local checks, synthetic controls
def _thr():
    return _load(V11)["thresholds"]


def _scene(n=500, a=170, b=64, liner=0.8, px=0.1):
    """Synthetic neutral render: skin background, almond aperture (white), liner band of `liner` mm above it, blue iris with a dark pupil."""
    import cv2
    img = np.full((n, n, 3), (190.0, 138.0, 108.0))
    ap = np.zeros((n, n), np.uint8)
    cv2.ellipse(ap, (250, 250), (a, b), 0, 0, 360, 1, -1)
    ap = ap.astype(bool)
    rows = np.arange(n)[:, None]
    for c in range(n):
        col = np.flatnonzero(ap[:, c])
        if len(col):
            top = col[0]
            k = int(round(liner / px))
            img[max(top - k, 0):top, c] = (24, 22, 26)
    img[ap] = (236, 234, 230)
    yy, xx = np.mgrid[0:n, 0:n]
    d = np.hypot(xx - 250, yy - 258)
    img[(d <= 55) & ap] = (50, 110, 170)
    img[(d <= 22) & ap] = (8, 10, 16)
    return img, ap, (250.0, 258.0, 55.0)


def test_local_checks_pass_on_a_clean_synthetic_eye_and_fail_on_each_defect():
    thr = _thr()
    img, ap, circ = _scene()
    closed = np.full_like(img, (190.0, 138.0, 108.0))
    closed[250:256, 80:420] = (24, 22, 26)                                 # a clean 0.6 mm seam
    v = LC.measure_all(img, ap, closed, circ, 0.4, 0.1, thr, None)
    probs, _ = LC.judge(v, thr)
    assert not [p for p in probs if "pupil_edge" not in p and "limbus_edge" not in p], probs      # hard-edged synthetic: only the edge-width floor is not modelled here
    # lumpy liner: a 3 mm bump on the upper edge
    bad = img.copy()
    top = np.flatnonzero(ap[:, 300])[0]
    bad[top - 30:top, 290:320] = (24, 22, 26)
    probs, rows = LC.judge(LC.measure_all(bad, ap, closed, circ, 0.4, 0.1, thr, None), thr)
    assert any(r["check"] == "liner_profile" and not r["ok"] for r in rows)
    # pale outline ring around the aperture on the lid
    ring = img.copy()
    from scipy import ndimage as ndi
    d = ndi.distance_transform_edt(~ap) * 0.1
    ring[(d > 3.0) & (d < 4.0)] = (230, 215, 205)
    probs, rows = LC.judge(LC.measure_all(ring, ap, closed, circ, 0.4, 0.1, thr, None), thr)
    assert any(r["check"] == "socket_halo" and not r["ok"] for r in rows)
    # blotchy closed seam: a 4 mm lump on a thin seam
    blot = closed.copy()
    blot[244:262, 300:340] = (24, 22, 26)
    probs, rows = LC.judge(LC.measure_all(img, ap, blot, circ, 0.4, 0.1, thr, None), thr)
    assert any(r["check"] == "closed_seam" and not r["ok"] for r in rows)
    # grey tick below the left canthus
    tick = img.copy()
    tick[278:290, 90:100] = (160, 150, 142)
    probs, rows = LC.judge(LC.measure_all(tick, ap, closed, circ, 0.4, 0.1, thr, None), thr)
    assert any(r["check"] == "canthus" and "grey" in r["metric"] and not r["ok"] for r in rows)
    # ragged lower rim colour
    rim = img.copy()
    bot = np.flatnonzero(ap[:, 250])[-1]
    rim[bot + 8:bot + 30, 240:262] = (90, 70, 60)
    probs, rows = LC.judge(LC.measure_all(rim, ap, closed, circ, 0.4, 0.1, thr, None), thr)
    assert any(r["check"] == "lower_rim" and not r["ok"] for r in rows)


def test_a_blurred_pupil_edge_fails_the_edge_check():
    thr = _thr()
    img, ap, circ = _scene()
    yy, xx = np.mgrid[0:500, 0:500]
    d = np.hypot(xx - 250, yy - 258)
    t = np.clip((d - 22 + 9) / 18.0, 0, 1)[..., None]                      # a 1.8 mm ramp
    blur = img.copy()
    inside = ap & (d <= 55)
    blur[inside] = (np.array([8, 10, 16]) * (1 - t) + np.array([50, 110, 170]) * t)[inside]
    v = LC.edges(blur, ap, circ, 0.4, 0.1)
    assert v["pupil_edge_mm"] > thr["pupil_edge_max_mm"]
    sharp = LC.edges(img, ap, circ, 0.4, 0.1)
    assert sharp["pupil_edge_mm"] <= thr["pupil_edge_max_mm"]


# ---------------------------------------------------------------- C: e243db57 MUST FAIL (read-only fixture)
def _e243_values():
    rep = _load(E243 / "eye-author.json")
    dc = rep["eyes"]["right"]["source_matched_measurements"]["design_circle"]
    thr = _thr()
    cpx = ((dc["centre_xy_mm"][0] / 1e3 * SCALE + 0.04) / 1e-4 - 0.5, (0.04 - dc["centre_xy_mm"][1] / 1e3 * SCALE) / 1e-4 - 0.5, dc["radius_mm"] / 1e3 * SCALE / 1e-4)
    gl = GLB.load(E243 / "relay-eye-author.glb")
    v = _load(E243 / "eye-author-views.json")["eyes"]["right"]
    names = [g["name"] for g in gl["face"]["groups"]]
    sock = [names.index(n) for n in ("collar", "shell") if n in names]
    kw = (np.array(v["forward"]), np.array(v["up"]), np.array(v["opening_centre"]), 0.04 / SCALE, 1e-4 / SCALE)
    Rn = GLB.render(gl, [0, 0, 0, 0], *kw)
    Rc = GLB.render(gl, [0, 0, 0, 1], *kw)
    vis = np.isin(Rn["label"], sock) | (Rn["label"] >= 100)
    vals = LC.measure_all(Rn["rgb"], vis, Rc["rgb"], cpx, dc["pupil_ratio"], 1e-4 / SCALE * 1e3, thr, 17.754)
    return LC.judge(vals, thr)[1]


@pytest.mark.skipif(not (E243 / "relay-eye-author.glb").exists(), reason="rejected e243db57 glb not present (builds/ is not committed)")
def test_e243db57_fails_every_local_check_class():
    rows = _e243_values()
    failed = {(r["check"], r["metric"]) for r in rows if not r["ok"]}
    classes = {c for c, _ in failed}
    assert classes >= {"liner_profile", "liner_iris", "canthus", "lower_rim", "socket_halo", "edges", "closed_seam"}, sorted(classes)
    by = {(r["check"], r["metric"]): r for r in rows}
    assert by[("liner_profile", "max_thickness_mm")]["value"] > 2 * by[("liner_profile", "max_thickness_mm")]["limit"]
    assert by[("canthus", "left_grey_pixels")]["value"] > by[("canthus", "left_grey_pixels")]["limit"]
    assert by[("lower_rim", "max_jump_de")]["value"] > 2 * by[("lower_rim", "max_jump_de")]["limit"]
    assert by[("socket_halo", "p99_de")]["value"] > by[("socket_halo", "p99_de")]["limit"]
    assert by[("edges", "pupil_edge_mm")]["value"] > by[("edges", "pupil_edge_mm")]["limit"]
    assert by[("closed_seam", "thickness_max_mm")]["value"] > by[("closed_seam", "thickness_max_mm")]["limit"]
