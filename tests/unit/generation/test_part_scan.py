"""Body-part identification and surface scan at Meshy intake (factory/generation/part_scan.py), and what it does to an approval request.

Fixtures are synthetic whole figures in ONE unnamed mesh (trunk, head, legs, feet, two arms in an A-pose), built here from a girth profile, so every case is judged against a known
answer: where the wrist and elbow are, which side is which, whether there are ridges.  The Lord Z cases replay the real export offline and are skipped where it is not on disk."""
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from factory.generation import part_scan as PS

REPO = Path(__file__).resolve().parents[3]
PRODUCT = "test-cat"
TASK = "task-0001"
ARM_LEN, WRIST_D, ELBOW_D = 0.72, 0.20, 0.46                              # distances from the fingertip along the arm


# --------------------------------------------------------------------------- a synthetic figure
def _revolve(origin, axis, stations, radius, squash=None, n=48):
    """a surface of revolution along `axis` from `origin`; radius(u, theta) at each station u; closed by a cap vertex at each end"""
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = ref - axis * (ref @ axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    th = np.arange(n) * 2 * math.pi / n
    P, F, U = [], [], []
    for u in stations:
        r = radius(u, th)
        s1, s2 = squash(u) if squash else (1.0, 1.0)
        for k in range(n):
            P.append(origin + axis * u + (e1 * math.cos(th[k]) * s1 + e2 * math.sin(th[k]) * s2) * r[k])
            U.append(u)
    m = len(stations)
    for i in range(m - 1):
        for k in range(n):
            a, b, c, d = i * n + k, i * n + (k + 1) % n, (i + 1) * n + k, (i + 1) * n + (k + 1) % n
            F += [(a, b, c), (b, d, c)]
    for end, i in ((stations[0], 0), (stations[-1], m - 1)):
        P.append(origin + axis * end)
        U.append(end)
        cap = len(P) - 1
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            F.append((cap, b, a) if i == 0 else (cap, a, b))
    return np.asarray(P), np.asarray(F, np.int64), np.asarray(U)


def _girth(u, elbow_dip=True):
    """arm radius at distance u from the fingertip: hand, wrist minimum at 0.20, forearm belly, elbow dip at 0.46, upper arm"""
    pts = [(0.0, 0.006), (0.03, 0.03), (0.10, 0.048), (0.16, 0.040), (WRIST_D, 0.027), (0.26, 0.036), (0.36, 0.046), (ELBOW_D, 0.039 if elbow_dip else 0.0475), (0.56, 0.050), (0.72, 0.052)]
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    t = np.interp(u, x, y)
    return t


def figure(*, ridges=False, elbow_dip=True, toes=True, cuff=None, ridge_height=0.006, ridge_twist=9.0, arms=("Left", "Right"), body=True, strands=None, ellipse=None):
    """(P, F, UV, image, truth): one unnamed mesh in the declared axes (up Z, forward -Y, left +X)"""
    parts, uvs = [], []

    def add(P, F, uv):
        base = sum(len(p[0]) for p in parts)
        parts.append((P, F + base))
        uvs.append(uv)

    truth = {}
    for side, sg in ((n, 1.0 if n == "Left" else -1.0) for n in arms):
        d = np.array([sg * math.sqrt(0.5), 0.0, -math.sqrt(0.5)])
        shoulder = np.array([sg * 0.2, 0.0, 1.45])
        tip = shoulder + d * ARM_LEN
        stations = np.arange(0.0, ARM_LEN + 1e-9, 0.004)

        def radius(u, th, sg=sg):
            r = np.full(len(th), _girth(u, elbow_dip))
            if ridges and WRIST_D < u < ELBOW_D:
                for th0 in np.arange(5) * 2 * math.pi / 5:                # five narrow ridges, 6 mm high, wrapping the forearm as they run down it
                    dd = (th - (th0 + sg * ridge_twist * (u - WRIST_D)) + math.pi) % (2 * math.pi) - math.pi
                    r = r + ridge_height * np.exp(-(dd ** 2) / (2 * 0.09 ** 2))
            if strands and WRIST_D < u < ELBOW_D:                              # broad strands (count, height) turning around the limb as they run down it
                r = r + strands[1] * np.cos(strands[0] * (th - sg * ridge_twist * (u - WRIST_D)))
            if ellipse and WRIST_D < u < ELBOW_D:                              # the section's own oval (height, turn rate)
                r = r + ellipse[0] * np.cos(2 * (th - sg * ellipse[1] * (u - WRIST_D)))
            return r

        def squash(u):
            f = 1.0 if u > 0.19 else 0.45 + 0.55 * max(0.0, (u - 0.14) / 0.05)        # the hand is flat
            return (1.0 if u > 0.19 else 1.25, f)
        P, F, U = _revolve(tip, -d, stations, radius, squash)
        add(P, F, np.stack([np.full(len(U), 0.25), 0.05 + 0.9 * U / ARM_LEN], 1))
        truth[side] = {"tip": tip, "axis_distal": d, "wrist": tip - d * WRIST_D, "elbow": tip - d * ELBOW_D}
    up = np.array([0.0, 0.0, 1.0])
    if not body:                                                          # a standalone part: one arm and nothing else
        P, F, UV = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate(uvs)
        image = np.zeros((256, 8, 3), np.uint8)
        image[:] = (150, 90, 170)
        return P, F, UV, image, truth
    skin_uv = lambda n: np.tile([0.75, 0.5], (n, 1))                      # noqa: E731
    P, F, U = _revolve(np.array([0.0, 0.0, 0.85]), up, np.arange(0.0, 0.7001, 0.02), lambda u, th: np.full(len(th), 0.17), lambda u: (1.0, 0.7))
    add(P, F, skin_uv(len(P)))
    P, F, U = _revolve(np.array([0.0, 0.0, 1.55]), up, np.arange(0.0, 0.2001, 0.02), lambda u, th: np.full(len(th), 0.02 + 0.1 * math.sin(math.pi * min(max(u, 0.01), 0.19) / 0.2)))
    add(P, F, skin_uv(len(P)))
    for sg in (1.0, -1.0):
        P, F, U = _revolve(np.array([sg * 0.1, 0.0, 0.05]), up, np.arange(0.0, 0.8501, 0.02), lambda u, th: np.full(len(th), 0.06))
        add(P, F, skin_uv(len(P)))
        y0, y1 = (-0.2, 0.06) if toes else (-0.13, 0.13)                  # toes forward (-Y), or a symmetric block
        P, F, U = _revolve(np.array([sg * 0.1, y1, 0.025]), np.array([0.0, -1.0, 0.0]), np.arange(0.0, (y1 - y0) + 1e-9, 0.01), lambda u, th: np.full(len(th), 0.03), lambda u: (1.6, 0.8))
        add(P, F, skin_uv(len(P)))
    P, F, UV = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate(uvs)
    image = np.zeros((256, 8, 3), np.uint8)
    image[:] = (150, 90, 170)
    if cuff:                                                              # a band of another colour along the arm, in distance from the fingertip
        a, b = (int(round((0.05 + 0.9 * v / ARM_LEN) * 255)) for v in cuff)
        image[a:b + 1, :4] = (210, 170, 40)
    return P, F, UV, image, truth


def anatomy_doc():
    return {"schema": "af-anatomy-contract/1", "avatar_id": PRODUCT, "coordinate_system": {"source_space": "blender", "up": "Z", "forward": "-Y", "units": "m", "side_sign": {"axis": "X", "left_is_positive": True}},
            "rest_pose": {"space": "a_pose"}, "arm_chains": [{"side": "Left"}, {"side": "Right"}]}


def install(repo, scopes=(("forearm-left", "limb_segment"),), rejected=()):
    """a product in a fixture repo: the real scan and reference contracts, its own anatomy, its declared regions and (optionally) its standing rejections"""
    for rel in (PS.CONTRACT, "contracts/workflow/reference-package.json", "contracts/workflow/region-form-checks.json"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, repo / rel)
    (repo / "contracts/anatomy").mkdir(parents=True, exist_ok=True)
    (repo / "contracts/anatomy" / (PRODUCT + ".json")).write_text(json.dumps(anatomy_doc()), encoding="utf-8")
    proj = repo / "avatar-projects" / PRODUCT
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "PROJECT.json").write_text(json.dumps({"avatar_id": PRODUCT, "surface_scopes": [{"region": r, "region_type": t, "declared_by": "fixture", "why": "test"} for r, t in scopes]}), encoding="utf-8")
    reject(repo, rejected)


def reject(repo, classes, region="forearm-left"):
    p = repo / "avatar-projects" / PRODUCT / "reference-package" / (region + ".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"rejected_methods": [{"id": "rm-" + c, "method_class": c, "by": "Gary"} for c in classes], "proportion_checks": []}), encoding="utf-8")


def source(repo, monkeypatch, name="model", transform=None, **kw):
    """write a fixture source file, bind it as the product's source for TASK, and keep runtime output inside the fixture repo"""
    P, F, UV, image, truth = figure(**kw)
    if transform is not None:                                             # move the whole figure (and its known answers) rigidly
        P = transform(P)
        truth = {side: {k: (transform(v[None, :])[0] if k != "axis_distal" else v) for k, v in t.items()} for side, t in truth.items()}
    path = repo / "vault" / (name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, P=P, F=F, UV=UV, image=image)
    bound = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "glb": path}

    def product_source(_repo, product):
        if product != PRODUCT:
            return None
        sha = hashlib.sha256(bound["glb"].read_bytes()).hexdigest()
        if sha != bound["sha256"]:
            raise PS.ScanRefused("stale source hash: the file at %s hashes to %s, the source authority binds %s" % (bound["glb"], sha[:16], bound["sha256"][:16]))
        return {"task_id": TASK, "glb": Path(bound["glb"]).as_posix(), "sha256": sha, "binding": "fixture"}
    monkeypatch.setattr(PS, "product_source", product_source)
    monkeypatch.setattr(PS, "builds_root", lambda r: Path(r) / "builds")
    return path, truth, bound


def landmarks(repo, truth, side="Left", region="forearm-left", proximal="elbow", distal="wrist"):
    t = truth[side]
    doc = {"schema": "af-source-part-landmarks/1", proximal: t[proximal].tolist(), distal: t[distal].tolist(), "flexion": [0.0, 1.0, 0.0], "flexion_source": "fixture bend plane", "records": []}
    p = PS.landmarks_path(repo, PRODUCT, region)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc), encoding="utf-8")
    return doc


# --------------------------------------------------------------------------- 1. identification
def test_a_forearm_is_identified_from_declared_landmarks_and_measured(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, bound = source(tmp_path, monkeypatch)
    landmarks(tmp_path, truth)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    ident, meas = r["scan"]["identification"], r["scan"]["measurements"]
    assert ident["status"] == PS.IDENTIFIED and ident["method"] == "landmarks" and ident["side"] == "Left"
    assert r["scan"]["subject"] == {"kind": "source", "sha256": bound["sha256"]} and r["row"]["source"]["task_id"] == TASK       # bound to avatar, task, source hash, part and side
    ev = ident["evidence"]
    assert ev["source_form"]["form"] == "whole figure in one mesh" and ev["source_form"]["named_parts"] is False
    assert ev["facing"]["facing"] == "CONSISTENT"                                                                                 # left is a finding (the toes), not an assumption
    assert ev["opposite_side"]["entirely_on_declared_side"] is True and ev["opposite_side"]["distance_from_midline_mm"] > 100
    assert ev["selection"]["faces"] > 1000 and len(ev["selection"]["face_indices_sha256"]) == 64
    faces = np.load(Path(r["scan_dir"]) / "selected_faces.npy")
    assert len(faces) == ev["selection"]["faces"]
    assert [s["status"] for s in meas["stations"]] == ["VALID"] * 7
    at = {s["fraction"]: s["measure"]["eq_radius"] for s in meas["stations"]}
    for f, got in at.items():                                                                                                     # the sections are the profile the figure was built from
        assert got == pytest.approx(float(np.interp(ELBOW_D - f * (ELBOW_D - WRIST_D), [WRIST_D, 0.26, 0.36, ELBOW_D], [0.027, 0.036, 0.046, 0.039])), rel=0.03)
    assert meas["taper"]["status"] == "MEASURED" and 0.3 <= meas["taper"]["fullest_at_fraction"] <= 0.5 and meas["taper"]["rethickens_distally"] is False
    assert meas["ridges"]["status"] == PS.ABSENT
    w = meas["wrist_to_hand"]
    assert w["status"] == "MEASURED" and w["narrowest_mm"] == pytest.approx(54.0, abs=6.0) and 0.3 < w["ratio"] < 0.7
    names = {(v["name"], v["treatment"]) for v in r["scan"]["views"]["views"]}
    assert names == {(n, t) for n in ("orbit_000", "orbit_090", "orbit_180", "orbit_270", "wide_000", "wide_090") for t in ("geometry", "textured")}
    assert all((tmp_path / v["path"]).is_file() for v in r["row"]["views"])                                                       # the matched views are bound beside the record


def test_without_landmarks_the_limb_is_localized_from_the_surface_and_says_how_far(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")                                                                   # no landmark record exists: automatic
    ident = r["scan"]["identification"]
    auto = ident["evidence"]["automatic_localization"]
    assert ident["method"] == "automatic_surface_localization" and ident["status"] == PS.IDENTIFIED
    assert auto["landmarks"]["wrist"]["d_mm"] == pytest.approx(WRIST_D * 1000, abs=12) and auto["landmarks"]["elbow"]["d_mm"] == pytest.approx(ELBOW_D * 1000, abs=12)
    assert auto["landmarks"]["wrist"]["kind"] == "surface_girth_minimum" and "not joints" in ident["evidence"]["boundary_uncertainty"]["kind"]
    assert any("no flexion direction" in g for g in r["scan"]["explicit_gaps"])


def test_a_straight_arm_with_no_elbow_to_read_stays_ambiguous_with_the_exact_reason(tmp_path, monkeypatch):
    install(tmp_path)
    source(tmp_path, monkeypatch, elbow_dip=False)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    ident = r["scan"]["identification"]
    assert ident["status"] == PS.AMBIGUOUS and r["scan"]["measurements"] is None
    assert "the elbow cannot be placed from the surface" in ident["reasons"][0] and "wrist" in ident["evidence"]["automatic_localization"]["landmarks"]
    ev = PS.evaluate(tmp_path, PRODUCT, "forearm-left", "f" * 64)
    assert ev["scanned"] and not ev["rework"] and any("not identified (AMBIGUOUS)" in p and "elbow" in p for p in ev["problems"])


def test_landmarks_on_the_other_arm_are_a_wrong_side_not_a_scan(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch)
    landmarks(tmp_path, truth, side="Right")                                                                                      # the right arm's landmarks filed for forearm-left
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    ident = r["scan"]["identification"]
    assert ident["status"] == PS.WRONG_SIDE and "on the Right side" in ident["reasons"][0] and r["scan"]["measurements"] is None
    assert any("WRONG_SIDE" in p for p in PS.evaluate(tmp_path, PRODUCT, "forearm-left", "f" * 64)["problems"])


def test_a_figure_with_no_toe_direction_cannot_tell_left_from_right(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch, toes=False)
    landmarks(tmp_path, truth)
    ident = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")["scan"]["identification"]
    assert ident["status"] == PS.AMBIGUOUS and ident["evidence"]["facing"]["facing"] == "UNESTABLISHED"
    assert "side not established" in ident["reasons"][0] and "left and right" in ident["reasons"][0]


def test_a_band_of_another_colour_is_reported_as_obscured_surface(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch, cuff=(0.21, 0.25))                                                             # a cuff just above the wrist, inside the segment
    landmarks(tmp_path, truth)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    bands = r["scan"]["measurements"]["colour_bands"]
    assert bands["status"] == "MEASURED" and any(b["inside_segment"] and b["from"] >= 0.7 for b in bands["obscured_bands"])
    assert any(g.startswith("obscured surface") and "INSIDE the segment" in g for g in r["scan"]["explicit_gaps"])


# --------------------------------------------------------------------------- 2. a different body-part type, and one with no implementation
def test_a_hand_is_identified_but_only_what_is_implemented_is_claimed(tmp_path, monkeypatch):
    install(tmp_path, scopes=(("hand-left", "hand"),))
    path, truth, _ = source(tmp_path, monkeypatch)
    truth["Left"]["fingertip"] = truth["Left"]["tip"]
    landmarks(tmp_path, truth, region="hand-left", proximal="wrist", distal="fingertip")
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "hand-left")
    assert r["scan"]["identification"]["status"] == PS.IDENTIFIED and r["scan"]["region_type"] == "hand"
    assert set(r["scan"]["measurements"]) == {"colour_bands"}                                                                     # no sections, no ridges, no proportion: not implemented for a hand
    assert sum(g.startswith("not implemented for this part type") for g in r["scan"]["explicit_gaps"]) == 4


def test_a_part_type_with_no_identification_is_unsupported_and_stays_in_internal_review(tmp_path, monkeypatch):
    install(tmp_path, scopes=(("torso", "torso"),))
    source(tmp_path, monkeypatch)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "torso")
    assert r["scan"]["identification"]["status"] == PS.UNSUPPORTED and r["scan"]["views"] is None
    assert any("UNSUPPORTED_PART_TYPE" in p for p in PS.evaluate(tmp_path, PRODUCT, "torso", "f" * 64)["problems"])
    with pytest.raises(PS.ScanRefused, match="declares no region"):
        PS.intake_scan(tmp_path, PRODUCT, TASK, "calf-left")                                                                      # only a part the avatar declares is scanned


# --------------------------------------------------------------------------- 3. reuse and invalidation
def test_a_repeat_intake_reuses_the_scan_and_a_changed_mapping_makes_a_new_one(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch)
    doc = landmarks(tmp_path, truth)
    first = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    again = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    assert first["reused"] is False and again["reused"] is True and again["key"] == first["key"] and again["scan_dir"] == first["scan_dir"]
    doc["wrist"] = (np.asarray(doc["wrist"]) + [0.004, 0.0, -0.004]).tolist()                                                     # the region mapping changes
    PS.landmarks_path(tmp_path, PRODUCT, "forearm-left").write_text(json.dumps(doc), encoding="utf-8")
    stale = PS.evaluate(tmp_path, PRODUCT, "forearm-left", "f" * 64)
    assert any("stale" in p and "landmark record" in p for p in stale["problems"])                                                # the bound evidence is invalid until the scan is repeated
    moved = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    assert moved["reused"] is False and moved["key"] != first["key"]
    assert not PS.evaluate(tmp_path, PRODUCT, "forearm-left", "f" * 64)["problems"]


def test_a_changed_source_refuses_intake_and_makes_the_bound_scan_stale(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, bound = source(tmp_path, monkeypatch)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    P, F, UV, image, _ = figure(ridges=True)
    np.savez(path, P=P, F=F, UV=UV, image=image)                                                                                  # the file under the bound hash changes
    with pytest.raises(PS.ScanRefused, match="stale source hash"):
        PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    ev = PS.evaluate(tmp_path, PRODUCT, "forearm-left", "f" * 64)
    assert any("stale" in p and "stale source hash" in p for p in ev["problems"])


def test_the_real_source_resolver_refuses_a_file_that_no_longer_matches_its_binding(tmp_path, monkeypatch):
    from factory import source_authority as SA
    glb = tmp_path / "model.glb"
    glb.write_bytes(b"changed bytes")
    reg = SA.registry_path(tmp_path, PRODUCT)
    reg.parent.mkdir(parents=True)
    reg.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(SA, "resolve", lambda product, repo_root=None: {"meshy_task_id": TASK, "glb_path": str(glb), "glb_sha256": "0" * 64, "binding_record_id": "x"})
    with pytest.raises(PS.ScanRefused, match="stale source hash"):
        PS.resolve_source(tmp_path, PRODUCT, TASK)
    monkeypatch.setattr(SA, "resolve", lambda product, repo_root=None: {"meshy_task_id": TASK, "glb_path": str(glb), "glb_sha256": hashlib.sha256(glb.read_bytes()).hexdigest(), "binding_record_id": "x"})
    with pytest.raises(PS.ScanRefused, match="is not the source authority"):
        PS.resolve_source(tmp_path, PRODUCT, "another-task")

    def broken(product, repo_root=None):
        raise SA.SourceAuthorityRefused("registry unreadable")
    monkeypatch.setattr(SA, "resolve", broken)
    with pytest.raises(PS.ScanRefused, match="does not resolve"):                                                                 # a registry that exists and does not resolve is not "no source"
        PS.product_source(tmp_path, PRODUCT)
    assert PS.product_source(tmp_path, "an-avatar-with-no-project-entry") is None


def test_a_changed_review_makes_the_binding_stale(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    assert [f["disposition"] for f in r["row"]["findings"] if f["finding"] == "diagonal_ridges"] == ["NO_STANDING_REJECTION"]     # ridges measured; nobody has rejected them here
    reject(tmp_path, ["rope_or_spiral_ridges"])                                                                                   # Gary rejects that look afterwards
    assert any("applicable review changed" in p for p in PS.evaluate(tmp_path, PRODUCT, "forearm-left", "f" * 64)["problems"])
    r2 = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")                                                                  # repeat intake: the SCAN is reused, its findings are re-read
    assert r2["reused"] is True and [f["disposition"] for f in r2["row"]["findings"] if f["finding"] == "diagonal_ridges"] == ["KNOWN_REJECTED_DEFECT"]


# --------------------------------------------------------------------------- 4. what reaches Gary
def _ready(repo, subject, region="forearm-left"):
    from tests.unit.qa.test_approval_readiness import evidence
    from factory.qa import approval_readiness as R
    sha, _, _ = evidence(repo, PRODUCT, region, subject=subject)
    return sha, lambda: R.status(repo, PRODUCT, sha, region)


def _request(repo, sha):
    from factory.chronicle.writer import Chronicle
    ch = Chronicle(repo, PRODUCT)
    ch.append("visual_review_requested", actor_type="lead", status="REPORTED", subject={"path": "candidate", "sha256": sha}, component_id="forearm-left", admitted_by="lead")
    return ch


def test_passing_control_a_clean_identified_arm_with_both_reviews_may_be_requested(tmp_path, monkeypatch):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    sha, status = _ready(tmp_path, path)
    out = status()
    assert out["state"] == "READY_FOR_GARY" and out["approval_request_allowed"] is True and out["source_scan"]["scanned"] and not out["source_scan"]["problems"]
    assert len(_request(tmp_path, sha).read()) == 1                                                                               # the actual request is admitted


def test_a_correctly_identified_arm_with_a_rejected_defect_goes_back_for_rework(tmp_path, monkeypatch):
    from factory.chronicle.event import ChronicleError
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    assert r["scan"]["identification"]["status"] == PS.IDENTIFIED and r["scan"]["measurements"]["ridges"]["status"] == PS.PRESENT
    sha, status = _ready(tmp_path, path)                                                                                          # full packet, two CLEAN reviews: the scan still decides
    out = status()
    assert out["state"] == "REWORK_REQUIRED" and out["approval_request_allowed"] is False
    assert any(p.startswith("REWORK: source scan: diagonal_ridges") and "faithful to the source" in p for p in out["problems"])
    with pytest.raises(ChronicleError, match="REWORK: source scan"):
        _request(tmp_path, sha)
    assert not (tmp_path / "chronicle" / PRODUCT / "events.jsonl").exists() or not _read(tmp_path)


def _read(repo):
    from factory.chronicle.writer import Chronicle
    return Chronicle(repo, PRODUCT).read()


def test_matching_a_defective_source_cannot_clear_a_candidate_that_was_never_scanned(tmp_path, monkeypatch):
    from factory.chronicle.event import ChronicleError
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    cand = tmp_path / "candidate.blend"
    cand.write_bytes(b"a candidate built faithfully from the source")
    sha, status = _ready(tmp_path, cand)
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any("matching the source cannot clear it" in p for p in out["problems"])
    with pytest.raises(ChronicleError, match="matching the source cannot clear it"):
        _request(tmp_path, sha)
    P, F, UV, image, _ = figure()                                                                                                 # the candidate's own geometry, scanned: the ridges are gone
    own = tmp_path / "candidate.npz"
    np.savez(own, P=P, F=F, UV=UV, image=image)
    sha2, status2 = _ready(tmp_path, own)
    assert status2()["state"] == "INTERNAL_REVIEW_REQUIRED"                                                                       # still unscanned
    PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own, landmarks="declared")
    assert status2()["state"] == "READY_FOR_GARY"


@pytest.mark.parametrize("case", ["wrong_side", "ambiguous", "stale"])
def test_an_uncertain_or_stale_identification_keeps_the_request_with_the_lead(tmp_path, monkeypatch, case):
    from factory.chronicle.event import ChronicleError
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch, toes=(case != "ambiguous"))
    landmarks(tmp_path, truth, side="Right" if case == "wrong_side" else "Left")
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    sha, status = _ready(tmp_path, path)
    if case == "stale":
        (tmp_path / PS.CONTRACT).write_text((tmp_path / PS.CONTRACT).read_text(encoding="utf-8").replace('"version": "1.0.0"', '"version": "1.0.1"'), encoding="utf-8")
    out = status()
    want = {"wrong_side": "not identified (WRONG_SIDE)", "ambiguous": "side not established", "stale": "is stale and must be repeated"}[case]
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and out["approval_request_allowed"] is False and any(want in p for p in out["problems"])
    with pytest.raises(ChronicleError, match="internal visual review required"):
        _request(tmp_path, sha)


def test_a_region_with_no_scan_is_unchanged_and_an_unreadable_binding_is_not_an_absence(tmp_path, monkeypatch):
    install(tmp_path)
    ev = PS.evaluate(tmp_path, PRODUCT, "forearm-left", "a" * 64)                                                                  # declared, but the avatar has no generated source: nothing is owed
    assert (ev["scanned"], ev["required"], ev["problems"], ev["rework"], ev["rows"]) == (False, False, [], [], [])
    bp = PS.binding_path(tmp_path, PRODUCT, "forearm-left")
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text("{not json", encoding="utf-8")
    assert "unknown, not absent" in PS.evaluate(tmp_path, PRODUCT, "forearm-left", "a" * 64)["problems"][0]


def test_the_route_names_this_code_for_source_comparison_intake():
    route = json.loads((REPO / "contracts/workflow/avatar-route.json").read_text(encoding="utf-8"))
    comp = [c for c in route["components"] if c["id"] == "source_comparison_intake"][0]
    assert "factory/generation/part_scan.py" in comp["code"] and PS.CONTRACT in comp["code"]
    from factory.ops import registry
    assert registry.operations()["source-part-scan"].mutating is False


# --------------------------------------------------------------------------- 5. Lord Z: the real export, offline
LORDZ_GLB = Path("C:/Projects/vrchat-avatar-factory-operator/builds/_vault/generation/meshy/01a133db-31ef-776d-b04b-4ed603efae84/model.glb")
BASELINE = Path("C:/Projects/vrchat-avatar-factory/builds/_audit/2026-11-14-meshy-forearm-surface/measurements.json")
needs_lordz = pytest.mark.skipif(not (LORDZ_GLB.is_file() and BASELINE.is_file()), reason="the Lord Z export or the offline baseline is not on this machine")


@needs_lordz
def test_lord_z_saved_landmarks_reproduce_the_offline_baseline_sections(tmp_path):
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert hashlib.sha256(LORDZ_GLB.read_bytes()).hexdigest() == base["sha256"] and base["sha256"].startswith("353afadc")
    lm = json.loads(PS.landmarks_path(REPO, "lord-z", "forearm-left").read_text(encoding="utf-8"))
    rec = PS.scan_file(LORDZ_GLB, repo=REPO, product="lord-z", region="forearm-left", region_type="limb_segment", landmarks=lm, out_dir=tmp_path / "scan", landmarks_declared=True)
    assert rec["identification"]["status"] == PS.IDENTIFIED and rec["identification"]["evidence"]["facing"]["facing"] == "CONSISTENT"
    scale = base["source_alignment"]["scale"]                                                                                     # the baseline measured in z4m space; the scan measures the source itself
    for got, want in zip(rec["measurements"]["stations"], base["sections"]["Meshy source"]):
        assert got["fraction"] == want["fraction"] and got["status"] == want["status"] == "VALID"
        for k, power in (("width", 1), ("depth", 1), ("perimeter", 1), ("area", 2)):
            assert got["measure"][k] * scale ** power == pytest.approx(want["measure"][k], rel=2e-4), (got["fraction"], k)
    assert rec["measurements"]["ridges"]["status"] == PS.PRESENT                                                                  # the diagonal ridges are already in the source geometry
    assert rec["measurements"]["wrist_to_hand"]["narrowest_is"].startswith("in the hand base")


@needs_lordz
def test_lord_z_without_landmarks_places_the_wrist_but_not_the_elbow(tmp_path):
    rec = PS.scan_file(LORDZ_GLB, repo=REPO, product="lord-z", region="forearm-left", region_type="limb_segment", landmarks=None, out_dir=tmp_path / "scan")
    ident = rec["identification"]
    assert ident["status"] == PS.AMBIGUOUS and ident["method"] == "automatic_surface_localization" and rec["measurements"] is None
    auto = ident["evidence"]["automatic_localization"]
    assert "wrist" in auto["landmarks"] and "elbow" not in auto["landmarks"] and "the elbow cannot be placed from the surface" in ident["reasons"][0]
    assert 40 < auto["droop_deg"] < 50                                                                                            # the declared A-pose is what the surface shows


# --------------------------------------------------------------------------- 6. negative controls from the independent review (2026-11-14)
def _ridges(**kw):
    P, F, UV, image, truth = figure(**kw)
    mesh = {"P": P, "F": F, "UV": UV, "FM": np.zeros(len(F), np.int64), "images": {0: image}, "materials": {0: {"base colour": True}}, "space": "anatomy", "primitives": 1, "named": False}
    t = truth["Left"]
    contract = PS.load_contract(REPO)
    ident, work = PS.identify(mesh, anatomy_doc(), "forearm-left", "limb_segment", contract, {"elbow": t["elbow"].tolist(), "wrist": t["wrist"].tolist(), "flexion": [0.0, 1.0, 0.0]})
    assert ident["status"] == PS.IDENTIFIED, ident["reasons"]
    return PS.ridge_scan(work, contract)


def test_the_ridge_measure_reads_direction_and_does_not_call_other_relief_diagonal_ridges():
    helix = _ridges(ridges=True)
    want = math.degrees(math.atan(9.0 * 0.038))                                                                                   # the helix the fixture builds: twist rate x mean radius
    assert helix["status"] == PS.PRESENT and helix["ridge_angle_from_axis_deg"] == pytest.approx(want, abs=4.0)
    straight = _ridges(ridges=True, ridge_twist=0.0)
    assert straight["status"] == PS.UNCERTAIN and straight["ridge_angle_from_axis_deg"] < 2.0                                     # narrow relief along the limb is not the rejected diagonal pattern
    assert _ridges()["status"] == PS.ABSENT
    low = _ridges(ridges=True, ridge_height=0.0015)                                                                               # real but shallow ridges are never reported as "no ridges"
    assert low["status"] != PS.ABSENT and low["relief_peak_mm"] > 0.4
    assert helix["direction_energy_by_angle_deg"]["0-4"] < 0.2 and straight["direction_energy_by_angle_deg"]["0-4"] > 0.8


def test_the_source_file_cannot_be_refiled_as_a_subject_to_drop_its_own_row(tmp_path, monkeypatch):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    cand = tmp_path / "candidate.blend"
    cand.write_bytes(b"a candidate built faithfully from the source")
    sha, status = _ready(tmp_path, cand)
    assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
    with pytest.raises(PS.ScanRefused, match="ARE the bound source"):
        PS.subject_scan(tmp_path, PRODUCT, "forearm-left", path, landmarks="declared")
    rows = json.loads(PS.binding_path(tmp_path, PRODUCT, "forearm-left").read_text(encoding="utf-8"))["scans"]
    assert [r["subject"]["kind"] for r in rows] == ["source"] and status()["state"] == "INTERNAL_REVIEW_REQUIRED"


def test_a_scan_of_another_part_of_the_arm_cannot_clear_the_forearm(tmp_path, monkeypatch):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    P, F, UV, image, t2 = figure(ridges=True)                                                                                     # the candidate keeps the ridged forearm
    own = tmp_path / "candidate.npz"
    np.savez(own, P=P, F=F, UV=UV, image=image, note=np.array("candidate"))
    sha, status = _ready(tmp_path, own)
    L = t2["Left"]
    upper = {"elbow": (L["tip"] - L["axis_distal"] * 0.70).tolist(), "wrist": (L["tip"] - L["axis_distal"] * 0.50).tolist(), "flexion": [0.0, 1.0, 0.0]}   # landmarks on the smooth upper arm
    r = PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own, landmarks=upper)
    assert r["scan"]["identification"]["status"] == PS.AMBIGUOUS and "not at this part" in " ".join(r["scan"]["identification"]["reasons"])
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and out["approval_request_allowed"] is False
    r = PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own, landmarks="declared")                                             # scanned where the forearm is: the ridges are found
    assert status()["state"] == "REWORK_REQUIRED"


def test_an_edited_binding_row_cannot_hide_a_finding(tmp_path, monkeypatch):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    sha, status = _ready(tmp_path, path)
    assert status()["state"] == "REWORK_REQUIRED"
    bp = PS.binding_path(tmp_path, PRODUCT, "forearm-left")
    doc = json.loads(bp.read_text(encoding="utf-8"))
    for f in doc["scans"][0]["findings"]:
        f["disposition"] = "NOT_FOUND"
    bp.write_text(json.dumps(doc), encoding="utf-8")
    assert status()["state"] == "REWORK_REQUIRED"                                                                                 # the finding is re-read from the hash-bound scan record


@pytest.mark.parametrize("text", ["{not json", json.dumps({"rejected_methods": "all of them"})])
def test_a_reference_package_that_cannot_be_read_is_not_an_absence_of_rejections(tmp_path, monkeypatch, text):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    (tmp_path / "avatar-projects" / PRODUCT / "reference-package" / "forearm-left.json").write_text(text, encoding="utf-8")
    ev = PS.evaluate(tmp_path, PRODUCT, "forearm-left", "f" * 64)
    assert any("standing rejections are unknown, not none" in p for p in ev["problems"])
    with pytest.raises(PS.ScanRefused, match="unknown, not none"):
        PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")


def test_a_rejection_recorded_under_garys_full_name_still_counts(tmp_path, monkeypatch):
    install(tmp_path)
    p = tmp_path / "avatar-projects" / PRODUCT / "reference-package" / "forearm-left.json"
    p.write_text(json.dumps({"rejected_methods": [{"method_class": "rope_or_spiral_ridges", "by": "Gary Barrios"}, {"method_class": "something_else", "by": "Lead"}]}), encoding="utf-8")
    assert PS.review_basis(tmp_path, PRODUCT, "forearm-left")["rejected_method_classes"] == ["rope_or_spiral_ridges"]


def test_the_right_forearm_is_found_on_the_other_side_and_the_side_sign_must_be_declared(tmp_path, monkeypatch):
    install(tmp_path, scopes=(("forearm-right", "limb_segment"), ("forearm-left", "limb_segment")))
    path, truth, _ = source(tmp_path, monkeypatch)
    landmarks(tmp_path, truth, side="Right", region="forearm-right")
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-right")
    ident = r["scan"]["identification"]
    assert ident["status"] == PS.IDENTIFIED and ident["side"] == "Right" and ident["evidence"]["opposite_side"]["x_range_m"][1] < 0
    ap = tmp_path / "contracts/anatomy" / (PRODUCT + ".json")
    doc = anatomy_doc()
    del doc["coordinate_system"]["side_sign"]
    ap.write_text(json.dumps(doc), encoding="utf-8")
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-right")
    assert r["scan"]["identification"]["status"] == PS.AMBIGUOUS and "left_is_positive" in r["scan"]["identification"]["reasons"][0]
    doc = anatomy_doc()
    doc["coordinate_system"]["side_sign"]["left_is_positive"] = False                                                             # an avatar that declares its left at -x: the same landmarks are now on its LEFT
    ap.write_text(json.dumps(doc), encoding="utf-8")
    assert PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-right")["scan"]["identification"]["status"] == PS.WRONG_SIDE


def test_a_figure_facing_backwards_contradicts_the_declared_axes(tmp_path, monkeypatch):
    install(tmp_path)
    turn = lambda P: P * np.array([-1.0, -1.0, 1.0])                                                                              # noqa: E731  half a turn about the vertical
    path, truth, _ = source(tmp_path, monkeypatch, transform=turn)
    landmarks(tmp_path, truth, side="Right")                                                                                      # the arm that is now at +x is the figure's own RIGHT arm
    ident = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")["scan"]["identification"]
    assert ident["status"] == PS.AMBIGUOUS and ident["evidence"]["facing"]["facing"] == "CONTRADICTS" and "wrong arm" in ident["reasons"][0]


def test_a_figure_that_does_not_stand_on_the_origin_keeps_its_side_checks(tmp_path, monkeypatch):
    install(tmp_path)
    shift = lambda P: P + np.array([1.5, 0.0, 0.0])                                                                               # noqa: E731
    path, truth, _ = source(tmp_path, monkeypatch, transform=shift)
    landmarks(tmp_path, truth)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    ident = r["scan"]["identification"]
    assert ident["status"] == PS.IDENTIFIED and ident["evidence"]["source_form"]["midline_x_m"] == pytest.approx(1.5, abs=0.01)
    landmarks(tmp_path, truth, side="Right")                                                                                      # both arms are at positive x in file coordinates; the right one is still the wrong side
    assert PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")["scan"]["identification"]["status"] == PS.WRONG_SIDE


def test_a_standalone_part_is_scanned_but_its_side_is_only_declared(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch, arms=("Left",), body=False)
    landmarks(tmp_path, truth)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    ident = r["scan"]["identification"]
    assert ident["evidence"]["source_form"]["form"] == "standalone part" and ident["status"] == PS.AMBIGUOUS
    assert "standalone part" in ident["reasons"][0] and r["scan"]["measurements"]["ridges"]["status"] == PS.ABSENT                # measured and shown; not accepted as identified
    auto = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left", landmarks="automatic")["scan"]["identification"]                 # and with no landmarks there is nothing to localize it by
    assert auto["status"] == PS.AMBIGUOUS and "a standalone part needs landmarks" in auto["reasons"][0]


def test_an_unreadable_binding_blocks_the_request_itself(tmp_path, monkeypatch):
    from factory.chronicle.event import ChronicleError
    install(tmp_path)
    path, truth, _ = source(tmp_path, monkeypatch)
    sha, status = _ready(tmp_path, path)
    first = status()                                                                                                              # declared region + bound source, never scanned: the scan is owed
    assert first["state"] == "INTERNAL_REVIEW_REQUIRED" and any("required source scan of forearm-left is missing" in p for p in first["problems"])
    bp = PS.binding_path(tmp_path, PRODUCT, "forearm-left")
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text("{not json", encoding="utf-8")
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and out["approval_request_allowed"] is False
    with pytest.raises(ChronicleError, match="unknown, not absent"):
        _request(tmp_path, sha)


def test_an_edited_scan_record_is_not_reused_and_a_replaced_source_takes_its_row_with_it(tmp_path, monkeypatch):
    install(tmp_path)
    path, truth, bound = source(tmp_path, monkeypatch)
    landmarks(tmp_path, truth)
    first = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    rec = Path(first["scan_dir"]) / "scan.json"
    rec.write_text(rec.read_text(encoding="utf-8").replace('"IDENTIFIED"', '"IDENTIFIED" '), encoding="utf-8")
    with pytest.raises(PS.ScanRefused, match="not intact"):
        PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    P, F, UV, image, _ = figure(cuff=(0.5, 0.6))                                                                                  # the product's source is legitimately replaced
    np.savez(path, P=P, F=F, UV=UV, image=image)
    bound["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    second = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    rows = json.loads(PS.binding_path(tmp_path, PRODUCT, "forearm-left").read_text(encoding="utf-8"))["scans"]
    assert second["reused"] is False and [r["subject"]["sha256"] for r in rows] == [bound["sha256"]]
    assert not PS.evaluate(tmp_path, PRODUCT, "forearm-left", "f" * 64)["problems"]


# --------------------------------------------------------------------------- 7. second review round (2026-11-14)
@pytest.mark.parametrize("strands", [(6, 0.003), (4, 0.005), (3, 0.004)])
def test_broad_strands_twisting_around_the_limb_are_never_reported_as_no_ridges(tmp_path, monkeypatch, strands):
    r = _ridges(strands=strands)
    assert r["status"] == PS.UNCERTAIN and r["broad_band"]["relief_rms_mm"] > 1.0 and r["broad_band"]["energy_above_10_deg"] > 0.4 and "turn around the limb" in r["reading"]
    assert _ridges(strands=(strands[0], strands[1]), ridge_twist=0.0)["broad_band"]["energy_above_10_deg"] < 0.1               # the same strands running straight are not a twist
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, strands=strands)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    sha, status = _ready(tmp_path, path)                                                                                          # the source itself, two CLEAN reviews
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any("cannot say whether the rejected" in p for p in out["problems"])
    cand = tmp_path / "candidate.blend"
    cand.write_bytes(b"built from that source")
    sha2, status2 = _ready(tmp_path, cand)
    assert status2()["state"] == "INTERNAL_REVIEW_REQUIRED" and any("may carry diagonal_ridges" in p for p in status2()["problems"])


def test_a_landmark_the_surface_cannot_check_is_accepted_only_from_the_avatars_own_record(tmp_path, monkeypatch):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True, elbow_dip=False)                                                  # a straight arm: the surface shows a wrist and no elbow
    doc = landmarks(tmp_path, truth)
    r = PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")                                                                   # the avatar's tracked record asserts the elbow
    ev = r["scan"]["identification"]["evidence"]["landmarks_vs_surface"]
    assert r["scan"]["identification"]["status"] == PS.IDENTIFIED and ev["not_checkable_from_surface"] == ["elbow"] and ev["authority"] == "the avatar's tracked landmark record"
    L = truth["Left"]
    half = {"elbow": (L["tip"] - L["axis_distal"] * 0.23).tolist(), "wrist": doc["wrist"], "flexion": [0.0, 1.0, 0.0]}             # a caller moves the elbow to keep only a short stretch by the wrist
    with pytest.raises(PS.ScanRefused, match="cannot replace the source's mapping"):                                            # the source's mapping is the avatar's record, not a caller's
        PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left", landmarks=half)
    P, F, UV, image, _ = figure(ridges=True, elbow_dip=False)
    own = tmp_path / "candidate.npz"
    np.savez(own, P=P, F=F, UV=UV, image=image, note=np.array("candidate"))
    sha, status = _ready(tmp_path, own)
    got = PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own, landmarks=half)["scan"]["identification"]
    assert got["status"] == PS.AMBIGUOUS and "unverified claim" in " ".join(got["reasons"])
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and out["approval_request_allowed"] is False


def test_a_binding_row_cannot_be_pointed_at_another_subjects_clean_scan(tmp_path, monkeypatch):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    P, F, UV, image, _ = figure()
    clean = tmp_path / "clean.npz"
    np.savez(clean, P=P, F=F, UV=UV, image=image, note=np.array("clean"))
    PS.subject_scan(tmp_path, PRODUCT, "forearm-left", clean, landmarks="declared")
    cand = tmp_path / "candidate.blend"
    cand.write_bytes(b"a held candidate")
    sha, status = _ready(tmp_path, cand)
    assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
    bp = PS.binding_path(tmp_path, PRODUCT, "forearm-left")
    doc = json.loads(bp.read_text(encoding="utf-8"))
    for row in doc["scans"]:
        if row["subject"]["kind"] == "subject":
            row["subject"]["sha256"] = sha                                                                                        # the clean scan relabelled as the held candidate's
    bp.write_text(json.dumps(doc), encoding="utf-8")
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any("not an identified scan of this product, region and subject" in p for p in out["problems"])


# --------------------------------------------------------------------------- 8. third review round (2026-11-14)
def test_a_callers_own_landmarks_never_clear_even_when_they_pass_every_check(tmp_path, monkeypatch):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    P, F, UV, image, t2 = figure()                                                                                                # a clean candidate
    own = tmp_path / "candidate.npz"
    np.savez(own, P=P, F=F, UV=UV, image=image, note=np.array("candidate"))
    sha, status = _ready(tmp_path, own)
    L = t2["Left"]
    near = {"elbow": (L["elbow"] + L["axis_distal"] * 0.04).tolist(), "wrist": L["wrist"].tolist(), "flexion": [0.0, 1.0, 0.0]}   # inside the tolerance at both ends, 40 mm of the proximal end left out
    r = PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own, landmarks=near)
    assert r["scan"]["identification"]["status"] == PS.IDENTIFIED                                                                 # a usable diagnostic scan...
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any("supplied by a caller" in p for p in out["problems"])               # ...that answers for nothing
    PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own, landmarks="declared")                                                 # the avatar's own mapping, the same one the source was read with
    assert status()["state"] == "READY_FOR_GARY"


@pytest.mark.parametrize("kw", [{"strands": (6, 0.003), "ridge_twist": 4.0}, {"strands": (4, 0.005), "ridge_twist": 3.2}, {"ellipse": (0.008, 25.0)}])
def test_broad_forms_turning_at_a_shallow_angle_or_an_oval_turning_far_are_not_absent(kw):
    r = _ridges(**kw)
    assert r["status"] == PS.UNCERTAIN and "turn around the limb" in r["reading"]
    straight = _ridges(strands=(6, 0.003), ridge_twist=0.0)                                                                       # broad masses that run along the limb are not a twist
    assert straight["status"] == PS.ABSENT and straight["broad_band"]["energy_off_axis"] < 0.25
    natural = _ridges(ellipse=(0.005, 4.0))                                                                                       # an oval section turning about 60 degrees, as a pronated forearm's does
    assert natural["status"] == PS.ABSENT and natural["section_ellipse"]["turn_deg_over_scanned_span"] < 150


# --------------------------------------------------------------------------- 9. fourth review round (2026-11-14)
def test_a_subject_exported_at_an_offset_along_the_arm_cannot_clear_with_the_declared_record(tmp_path, monkeypatch):
    install(tmp_path, rejected=["rope_or_spiral_ridges"])
    path, truth, _ = source(tmp_path, monkeypatch, ridges=True)
    landmarks(tmp_path, truth)
    PS.intake_scan(tmp_path, PRODUCT, TASK, "forearm-left")
    P, F, UV, image, t2 = figure()                                                                                                # a clean candidate, moved 45 mm along its own left arm
    own = tmp_path / "candidate.npz"
    np.savez(own, P=P + t2["Left"]["axis_distal"] * 0.045, F=F, UV=UV, image=image, note=np.array("offset"))
    sha, status = _ready(tmp_path, own)
    r = PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own, landmarks="declared")                                             # the declared landmarks now sit on another stretch of the limb
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and out["approval_request_allowed"] is False
    if r["scan"]["identification"]["status"] == PS.IDENTIFIED:
        assert any("did not measure the same stretch of the limb" in p for p in out["problems"])
    same = tmp_path / "candidate-in-place.npz"
    np.savez(same, P=P, F=F, UV=UV, image=image, note=np.array("in place"))
    sha2, status2 = _ready(tmp_path, same)
    PS.subject_scan(tmp_path, PRODUCT, "forearm-left", same, landmarks="declared")
    assert status2()["state"] == "READY_FOR_GARY"                                                                                 # the same candidate where the source was read does clear


# --------------------------------------------------------------------------- 10. through NORMAL Meshy intake and fresh approval-request events (Codex review of 1f16abbc)
VTASK = "01a1027c-a3c7-727e-bb6a-4287a3b87bbe"


def _png(rgb):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def glb_bytes(P, F, UV, image, normal_map=False, two_materials=None):
    """a real binary glTF of the figure: one unnamed mesh, POSITION / NORMAL / TEXCOORD_0 / indices, an embedded base colour image (and, optionally, a normal map)"""
    import struct
    G = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1).astype(np.float32)                                                              # declared axes -> glTF (y up)
    fn = np.cross(G[F[:, 1]] - G[F[:, 0]], G[F[:, 2]] - G[F[:, 0]])
    N = np.zeros_like(G)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N = (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    chunks = [G.tobytes(), N.tobytes(), UV.astype(np.float32).tobytes(), F.astype(np.uint32).tobytes(), _png(image)]
    if normal_map:
        chunks.append(_png(np.full((4, 4, 3), (128, 128, 255), np.uint8)))
    views, blob = [], b""
    for c in chunks:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(c)})
        blob += c + b"\0" * (-len(c) % 4)
    mat = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
    if two_materials:                                                     # ONE face keeps the first material (plain skin); every other face uses a second material
        return _glb_two(G, N, UV, F, image, two_materials)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(G), "type": "VEC3", "min": G.min(0).tolist(), "max": G.max(0).tolist()},
                         {"bufferView": 1, "componentType": 5126, "count": len(G), "type": "VEC3"}, {"bufferView": 2, "componentType": 5126, "count": len(G), "type": "VEC2"},
                         {"bufferView": 3, "componentType": 5125, "count": int(F.size), "type": "SCALAR"}],
           "images": [{"bufferView": 4, "mimeType": "image/png"}], "textures": [{"source": 0}], "materials": [mat],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}]}
    if normal_map:
        doc["images"].append({"bufferView": 5, "mimeType": "image/png"})
        doc["textures"].append({"source": 1})
        mat["normalTexture"] = {"index": 1}
    js = json.dumps(doc).encode("utf-8")
    js += b" " * (-len(js) % 4)
    return b"glTF" + struct.pack("<II", 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + blob


def _glb_two(G, N, UV, F, image, kind):
    """two primitives over the same vertices: face 0 with material 0 (a plain skin image, no other map); all other faces with material 1, which carries `image` and a normal map
    (kind 'textured') or no base colour at all (kind 'no_base_colour')"""
    import struct
    plain = np.zeros((4, 4, 3), np.uint8)
    plain[:] = (150, 90, 170)
    chunks = [G.tobytes(), N.tobytes(), UV.astype(np.float32).tobytes(), F[:1].astype(np.uint32).tobytes(), F[1:].astype(np.uint32).tobytes(), _png(plain), _png(image),
              _png(np.full((4, 4, 3), (128, 128, 255), np.uint8))]
    views, blob = [], b""
    for c in chunks:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(c)})
        blob += c + b"\0" * (-len(c) % 4)
    second = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}, "normalTexture": {"index": 2}} if kind == "textured" else {"pbrMetallicRoughness": {}, "normalTexture": {"index": 2}}
    attrs = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(G), "type": "VEC3", "min": G.min(0).tolist(), "max": G.max(0).tolist()},
                         {"bufferView": 1, "componentType": 5126, "count": len(G), "type": "VEC3"}, {"bufferView": 2, "componentType": 5126, "count": len(G), "type": "VEC2"},
                         {"bufferView": 3, "componentType": 5125, "count": 3, "type": "SCALAR"}, {"bufferView": 4, "componentType": 5125, "count": int(F[1:].size), "type": "SCALAR"}],
           "images": [{"bufferView": 5, "mimeType": "image/png"}, {"bufferView": 6, "mimeType": "image/png"}, {"bufferView": 7, "mimeType": "image/png"}],
           "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
           "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}, second],
           "meshes": [{"primitives": [{"attributes": attrs, "indices": 3, "material": 0}, {"attributes": attrs, "indices": 4, "material": 1}]}]}
    js = json.dumps(doc).encode("utf-8")
    js += b" " * (-len(js) % 4)
    return b"glTF" + struct.pack("<II", 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + blob


def vaulted(repo, monkeypatch, *, scopes=(("forearm-left", "limb_segment"),), proportion=None, normal_map=False, two_materials=None, **kw):
    """a product whose Meshy task is VAULTED in a fixture repo (ledger slot, vault with checksums and provenance, PROJECT.json naming the task), exactly as normal intake expects it.
    Nothing of the scanner is stubbed; only the runtime output root is kept inside the fixture repo."""
    install(repo, scopes=scopes)
    P, F, UV, image, truth = figure(**kw)
    data = glb_bytes(P, F, UV, image, normal_map, two_materials)
    n_primitives = 2 if two_materials else 1
    v = repo / "builds" / "_vault" / "generation" / "meshy" / VTASK
    v.mkdir(parents=True)
    (v / "model.glb").write_bytes(data)
    (v / "glb_validation.json").write_text(json.dumps({"vertices": int(len(P)), "faces": int(len(F))}), "utf-8")
    files = {n: {"bytes": (v / n).stat().st_size, "sha256": hashlib.sha256((v / n).read_bytes()).hexdigest()} for n in ("model.glb", "glb_validation.json")}
    (v / "checksums.json").write_text(json.dumps({"files": files, "excluded": ["checksums.json", "provenance.json"]}), "utf-8")
    (v / "provenance.json").write_text(json.dumps({"campaign_id": "c1", "slot_id": "s1", "endpoint": "multi-image-to-3d", "policy": {"policy_id": "P"}, "model_ids": ["meshy-7.1"]}), "utf-8")
    slot = repo / "builds" / "_ledger" / "generation" / "c1" / "slots"
    slot.mkdir(parents=True)
    (slot / "s1.json").write_text(json.dumps({"campaign_id": "c1", "slot_id": "s1", "state": "VAULTED", "remote_task_id": VTASK, "provider": "meshy", "submit_attempts": 1, "idempotency_key": "k" * 64}), "utf-8")
    sha = files["model.glb"]["sha256"]
    pj = repo / "avatar-projects" / PRODUCT / "PROJECT.json"
    doc = json.loads(pj.read_text(encoding="utf-8"))
    doc["sources"] = [{"id": "meshy_figure_raw_v1", "task_id": VTASK, "sha256": sha}]
    pj.write_text(json.dumps(doc), encoding="utf-8")
    (repo / "tools" / "phase").mkdir(parents=True)
    (repo / "tools" / "phase" / "meshy_intake_import.py").write_text("# fake", "utf-8")
    if proportion:
        (repo / "avatar-projects" / PRODUCT / "reference-package" / "forearm-left.json").write_text(json.dumps({"rejected_methods": [], "proportion_checks": [{"name": "wrist_to_hand", "verdict": proportion}]}), "utf-8")
    monkeypatch.setattr(PS, "builds_root", lambda r: Path(r) / "builds")
    report = {"glb_sha256": sha, "blender_version": "4.5.12", "gltf_importer_version": "4.5.0", "unit_system": "METRIC", "unit_scale": 1.0, "collection_objects": 1,
              "objects": [{"name": "Mesh", "type": "MESH", "vertices": int(len(P)), "triangles": int(len(F)), "scale": [1, 1, 1], "material_slots": n_primitives}],
              "materials": [{"name": "M", "images": [{"name": "base", "size": [8, 256], "packed": True, "sha256": "a" * 64}]}]}
    calls = []

    def editor(_repo, job_path):                                                                                                  # the Blender import is the one thing faked: it is not what is under test
        job = json.loads(Path(job_path).read_text("utf-8"))
        calls.append(job)
        Path(job["out_blend"]).write_bytes(b"intake blend")
        Path(job["report"]).write_text(json.dumps(report), "utf-8")
        return {"returncode": 0, "tail": "fake blender"}
    return v / "model.glb", sha, editor, calls


def _limb_candidate(path):
    """a candidate that IS a readable mesh: the fixture's smooth tapered figure (since the independent review of 2026-11-15 a form check counts only when it was measured on the
    geometry shown, so a candidate whose form is to be measured is the mesh itself)"""
    P, F, UV, image, truth = figure()
    np.savez(path, P=P, F=F)
    return path


def _declare_garment(repo, region, sha):
    """a garment the avatar declares through its own reference package (a scope nothing declares has unknown form coverage and is held; a garment is not a body part)"""
    from tests.unit.avatar import reference_fixtures as RFX
    RFX.install(repo, PRODUCT, region, sha, region_type="garment")


def _bind_clean_form(repo, sha, mesh, region="forearm-left", side="Left"):
    """the measured data of a candidate that is NOT the scanned source: since 2026-11-15 a declared limb owes a form check of the subject's own geometry (factory.qa.region_form).
    Here: the candidate's own bytes (`mesh`, the fixture's smooth tapered figure) with its true joints."""
    from factory.qa import region_form as RFM
    P, F, UV, image, truth = figure()
    d = RFM.evidence_path(repo, PRODUCT, region, sha).parent
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mesh, d / "limb.npz")
    (d / "limb.json").write_text(json.dumps({"elbow": [float(v) for v in truth[side]["elbow"]], "wrist": [float(v) for v in truth[side]["wrist"]]}), encoding="utf-8")
    ref = lambda q: {"path": q.relative_to(repo).as_posix(), "sha256": hashlib.sha256(q.read_bytes()).hexdigest()}
    RFM.evidence_path(repo, PRODUCT, region, sha).write_text(json.dumps({"schema": RFM.SCHEMA, "product_id": PRODUCT, "scope": region, "subject_sha256": sha, "join": "fixture",
                                                                         "checks": {"limb_form": {"measured_from": {"kind": "subject"},
                                                                                                  "inputs": {"geometry": ref(d / "limb.npz"), "landmarks": ref(d / "limb.json")}}}}), encoding="utf-8")


def _events(repo):
    p = repo / "chronicle" / PRODUCT / "events.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def _fresh_request(repo, sha, rid, region="forearm-left"):
    """a NEW approval-request event each time (its own request id), through the Chronicle writer that every real request goes through"""
    from factory.chronicle.writer import Chronicle
    Chronicle(repo, PRODUCT).append("visual_review_requested", actor_type="lead", status="REPORTED", subject={"path": "candidate", "sha256": sha}, component_id=region, admitted_by="lead",
                                    logical_key=rid)                              # the Chronicle's own key for events that share a subject and are genuinely distinct


def test_normal_intake_scans_a_declared_part_on_first_import_and_reuses_it_on_resume(tmp_path, monkeypatch):
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)
    first = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert first["state"] == "IMPORTED" and first["reused"] is False and first["part_scans"]["forearm-left"]["state"] == "SCANNED"
    assert first["part_scans"]["forearm-left"]["identification"] == PS.IDENTIFIED and PS.binding_path(tmp_path, PRODUCT, "forearm-left").is_file()
    row = json.loads(PS.binding_path(tmp_path, PRODUCT, "forearm-left").read_text(encoding="utf-8"))["scans"][0]
    assert row["subject"] == {"kind": "source", "sha256": sha} and row["source"]["task_id"] == VTASK and row["source"]["binding"] == "PROJECT.json sources"
    again = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)                                                               # a resume: no second import, the same scan
    assert again["reused"] is True and len(calls) == 1 and again["part_scans"]["forearm-left"]["state"] == "REUSED" and again["part_scans"]["forearm-left"]["key"] == first["part_scans"]["forearm-left"]["key"]
    PS.binding_path(tmp_path, PRODUCT, "forearm-left").unlink()                                                                   # the evidence is lost between sessions: a resume restores it
    assert I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)["part_scans"]["forearm-left"]["state"] == "REUSED" and PS.binding_path(tmp_path, PRODUCT, "forearm-left").is_file()


def test_an_avatar_that_declares_no_part_imports_exactly_as_before(tmp_path, monkeypatch):
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, scopes=())
    rec = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert rec["state"] == "IMPORTED" and rec["part_scans"] == {} and not (tmp_path / "avatar-projects" / PRODUCT / "source-scan").exists()
    cand = tmp_path / "legacy.blend"
    cand.write_bytes(b"a candidate of an avatar with no declared surface scope")
    sha_c, status = _ready(tmp_path, cand, region="trousers")
    held = status()                                                                                                               # since 2026-11-15: a scope nothing declares is held (unknown form coverage)...
    assert held["state"] == "INTERNAL_REVIEW_REQUIRED" and any(p.startswith("FORM COVERAGE UNKNOWN") for p in held["problems"]) and "source_scan" not in held
    _declare_garment(tmp_path, "trousers", sha_c)                                                                                 # ...and a garment the avatar declares is read exactly as before: no scan is owed
    assert status()["state"] == "READY_FOR_GARY" and "source_scan" not in status()
    _fresh_request(tmp_path, sha_c, "r1", region="trousers")
    assert len(_events(tmp_path)) == 1


def test_an_owed_scan_that_is_missing_keeps_the_request_with_the_lead(tmp_path, monkeypatch):
    from factory.chronicle.event import ChronicleError
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)
    sha_s, status = _ready(tmp_path, glb)                                                                                         # complete clean internal reviews of the source itself
    assert sha_s == sha
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any("required source scan of forearm-left is missing" in p for p in out["problems"])
    with pytest.raises(ChronicleError, match="required source scan"):
        _fresh_request(tmp_path, sha, "before-intake")
    assert _events(tmp_path) == []                                                                                                # a refused request writes nothing
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert status()["state"] == "READY_FOR_GARY"
    _fresh_request(tmp_path, sha, "after-intake")
    assert len(_events(tmp_path)) == 1
    PS.binding_path(tmp_path, PRODUCT, "forearm-left").unlink()                                                                   # the binding disappears: the requirement does not
    with pytest.raises(ChronicleError, match="required source scan"):
        _fresh_request(tmp_path, sha, "binding-gone")
    assert len(_events(tmp_path)) == 1
    doc_before = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert doc_before["part_scans"]["forearm-left"]["state"] == "REUSED"
    (tmp_path / PS.CONTRACT).write_text((tmp_path / PS.CONTRACT).read_text(encoding="utf-8").replace('"version": "1.0.0"', '"version": "1.0.1"'), encoding="utf-8")
    with pytest.raises(ChronicleError, match="stale"):                                                                            # a stale scan is not a current one
        _fresh_request(tmp_path, sha, "stale")
    assert len(_events(tmp_path)) == 1


@pytest.mark.parametrize("verdict,admitted", [("FAIL", False), ("PASS", True)])
def test_a_failed_wrist_proportion_blocks_the_candidate_appearance_request(tmp_path, monkeypatch, verdict, admitted):
    from factory.chronicle.event import ChronicleError
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, proportion=verdict)                                                  # a clean, ridgeless arm
    rec = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert rec["part_scans"]["forearm-left"]["identification"] == PS.IDENTIFIED
    _, status = _ready(tmp_path, glb)
    out = status()
    if admitted:
        assert out["state"] == "READY_FOR_GARY"
        _fresh_request(tmp_path, sha, "r1")
        assert len(_events(tmp_path)) == 1
    else:
        assert out["state"] == "REWORK_REQUIRED" and any(p.startswith("REWORK: proportion check wrist_to_hand stands FAILED") for p in out["problems"])
        with pytest.raises(ChronicleError, match="proportion check wrist_to_hand stands FAILED"):
            _fresh_request(tmp_path, sha, "r1")
        assert _events(tmp_path) == []


@pytest.mark.parametrize("cuff,admitted", [((0.21, 0.25), False), ((0.13, 0.17), True), (None, True)])
def test_skin_hidden_inside_the_reviewed_region_is_held_and_an_accessory_outside_it_is_not(tmp_path, monkeypatch, cuff, admitted):
    from factory.chronicle.event import ChronicleError
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=cuff)                                                           # a cuff above the wrist; a band on the hand; nothing
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    scan = json.loads((tmp_path / json.loads(PS.binding_path(tmp_path, PRODUCT, "forearm-left").read_text(encoding="utf-8"))["scans"][0]["scan"]["path"]).read_text(encoding="utf-8"))
    bands = scan["measurements"]["colour_bands"]["obscured_bands"]
    _, status = _ready(tmp_path, glb)
    out = status()
    if admitted:
        assert not any(b["inside_segment"] for b in bands) and (cuff is None or any(not b["inside_segment"] for b in bands))      # the hand band is seen and is outside the forearm
        assert out["state"] == "READY_FOR_GARY"
        _fresh_request(tmp_path, sha, "r1")
        assert len(_events(tmp_path)) == 1
    else:
        assert any(b["inside_segment"] for b in bands)
        assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any("skin of forearm-left is hidden" in p and "better evidence" in p for p in out["problems"])
        with pytest.raises(ChronicleError, match="better evidence"):
            _fresh_request(tmp_path, sha, "r1")
        assert _events(tmp_path) == []


def test_the_scan_says_which_texture_maps_its_views_actually_show(tmp_path, monkeypatch):
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, normal_map=True)
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    scan = json.loads((tmp_path / json.loads(PS.binding_path(tmp_path, PRODUCT, "forearm-left").read_text(encoding="utf-8"))["scans"][0]["scan"]["path"]).read_text(encoding="utf-8"))
    v = scan["views"]
    assert v["maps_shown"] == {"geometry": [], "textured": ["base colour"]} and v["maps_in_source_not_shown"] == ["normal"] and "does NOT show" in v["lighting"]
    gaps = " | ".join(scan["explicit_gaps"])
    assert "base colour image only" in gaps and "normal map(s) are NOT shown" in gaps and "are shown in the textured views" not in gaps
    assert "does not establish bare skin" in gaps                                                                                 # a matching colour is not proof that nothing is worn


# --------------------------------------------------------------------------- 11. Codex review of 24cd58c6: four more ways a request got through
def _scan_of(repo, region="forearm-left", kind="source"):
    rows = json.loads(PS.binding_path(repo, PRODUCT, region).read_text(encoding="utf-8"))["scans"]
    row = [r for r in rows if r["subject"]["kind"] == kind][-1]
    return json.loads((repo / row["scan"]["path"]).read_text(encoding="utf-8"))


@pytest.mark.parametrize("lost", ["vault", "contract"])
def test_an_owed_scan_stays_owed_when_its_source_vault_or_the_scan_contract_cannot_be_read(tmp_path, monkeypatch, lost):
    from factory.chronicle.event import ChronicleError
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)
    cand = _limb_candidate(tmp_path / "candidate.npz")                                                                            # a readable candidate (the mesh itself) with complete clean reviews
    sha_c, status = _ready(tmp_path, cand)
    other = tmp_path / "trousers.blend"
    other.write_bytes(b"a garment this avatar declares through its own package, not as a surface scope")
    sha_o, status_o = _ready(tmp_path, other, region="trousers")
    _declare_garment(tmp_path, "trousers", sha_o)
    if lost == "vault":
        (tmp_path / "builds" / "_vault").rename(tmp_path / "builds" / "_vault_elsewhere")                                         # PROJECT.json still names the task and hash
        want = "its vault is not available here"
    else:
        (tmp_path / PS.CONTRACT).unlink()
        want = "scan contract"
    out = status()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and out["approval_request_allowed"] is False and any(want in p for p in out["problems"])
    with pytest.raises(ChronicleError, match=want):
        _fresh_request(tmp_path, sha_c, "r-lost")
    assert _events(tmp_path) == []
    if lost == "vault":                                                                                                           # an undeclared scope never consults the source: unchanged
        assert status_o()["state"] == "READY_FOR_GARY"
        _fresh_request(tmp_path, sha_o, "r-other", region="trousers")
        assert len(_events(tmp_path)) == 1
        (tmp_path / "builds" / "_vault_elsewhere").rename(tmp_path / "builds" / "_vault")                                         # and with the source back, intake and a clean scan restore the request
        I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
        assert any(p.startswith("FORM CHECK NOT RUN (limb_form)") for p in status()["problems"])                                  # the source is clean and scanned; the CANDIDATE's own form is not yet measured
        _bind_clean_form(tmp_path, sha_c, cand)
        assert status()["state"] == "READY_FOR_GARY"                                                                              # a clean source, scanned, and the candidate's own measured form: it may be requested
        _fresh_request(tmp_path, sha_c, "r-restored")
        assert len(_events(tmp_path)) == 2


def test_a_declared_part_the_scanner_does_not_implement_is_reported_and_its_request_held(tmp_path, monkeypatch):
    from factory.chronicle.event import ChronicleError
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, scopes=(("forearm-left", "limb_segment"), ("torso", "torso")))
    rec = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert rec["part_scans"]["forearm-left"]["state"] == "SCANNED" and rec["part_scans"]["torso"]["state"] == "UNSUPPORTED"
    assert rec["part_scans"]["torso"]["measured"].startswith("nothing") and not PS.binding_path(tmp_path, PRODUCT, "torso").exists()   # reported; nothing claimed, nothing bound
    cand = tmp_path / "torso.blend"
    cand.write_bytes(b"a torso candidate with complete clean reviews")
    sha_t, status_t = _ready(tmp_path, cand, region="torso")
    out = status_t()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any("the intake does not scan torso" in p and "was not examined" in p for p in out["problems"])
    with pytest.raises(ChronicleError, match="the intake does not scan torso"):
        _fresh_request(tmp_path, sha_t, "r-torso", region="torso")
    assert _events(tmp_path) == []
    _, status_f = _ready(tmp_path, glb)                                                                                           # the supported part of the same avatar is unaffected
    assert status_f()["state"] == "READY_FOR_GARY"
    _fresh_request(tmp_path, sha, "r-forearm")
    assert len(_events(tmp_path)) == 1


@pytest.mark.parametrize("candidate,admitted", [("no_colour", False), ("still_covered", False), ("bare", True)])
def test_a_known_occlusion_is_cleared_only_by_seeing_skin_in_the_same_area(tmp_path, monkeypatch, candidate, admitted):
    from factory.chronicle.event import ChronicleError
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=(0.21, 0.25))
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert any(b["inside_segment"] for b in _scan_of(tmp_path)["measurements"]["colour_bands"]["obscured_bands"])
    P, F, UV, image, _ = figure(cuff=(0.21, 0.25) if candidate == "still_covered" else None)                                      # the same geometry as an exact candidate snapshot
    own = tmp_path / ("candidate-%s.npz" % candidate)
    if candidate == "no_colour":
        np.savez(own, P=P, F=F)                                                                                                   # no base colour image at all: LESS evidence than the source
    else:
        np.savez(own, P=P, F=F, UV=UV, image=image)
    sha_c, status = _ready(tmp_path, own)
    scan = PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own)["scan"]
    assert scan["identification"]["status"] == PS.IDENTIFIED
    out = status()
    if admitted:
        assert out["state"] == "READY_FOR_GARY"
        _fresh_request(tmp_path, sha_c, "r1")
        assert len(_events(tmp_path)) == 1
    else:
        assert scan["measurements"]["colour_bands"]["status"] == ("UNMEASURED" if candidate == "no_colour" else "MEASURED")
        assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any(("cannot be established" in p) or ("is hidden between" in p) for p in out["problems"])
        with pytest.raises(ChronicleError, match="cannot be established|is hidden between"):
            _fresh_request(tmp_path, sha_c, "r1")
        assert _events(tmp_path) == []


@pytest.mark.parametrize("kind", ["textured", "no_base_colour"])
def test_each_face_is_read_from_its_own_material_and_unreadable_coverage_is_flagged(tmp_path, monkeypatch, kind):
    from factory.chronicle.event import ChronicleError
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=(0.21, 0.25), two_materials=kind)                                # the cuff is in the SECOND material's image
    rec = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert rec["part_scans"]["forearm-left"]["identification"] == PS.IDENTIFIED
    scan = _scan_of(tmp_path)
    cb, views = scan["measurements"]["colour_bands"], scan["views"]
    mats = {m["material"]: m for m in views["materials_of_shown_faces"]}                                                           # the shown faces' own materials (the single first-material face is at the fingertip)
    assert mats[1]["faces"] > 1000 and mats.get(0, {"faces": 1})["faces"] == 1 and views["maps_in_source_not_shown"] == ["normal"]
    assert [m["material"] for m in cb["materials"]] == [1]                                                                        # every measured face uses the second material
    _, status = _ready(tmp_path, glb)
    out = status()
    if kind == "textured":
        assert cb["status"] == "MEASURED" and any(b["inside_segment"] for b in cb["obscured_bands"])                              # the cuff is found
        assert views["maps_shown"]["textured"] == ["base colour"] and views["faces_without_readable_base_colour"]["faces"] == 0
        want = "is hidden between"
    else:
        assert cb["status"] == "UNMEASURED" and "has no base colour texture" in cb["why"]
        assert views["faces_without_readable_base_colour"]["faces"] > 1000 and views["faces_without_readable_base_colour"]["materials"] == [1]
        want = "cannot be established"
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any(want in p for p in out["problems"])
    with pytest.raises(ChronicleError, match=want):
        _fresh_request(tmp_path, sha, "r1")
    assert _events(tmp_path) == []


# --------------------------------------------------------------------------- 12. Codex review of 87ca81a6: five more decisions that were wrong
def _reglb(raw, edit):
    """the same binary glTF with its JSON document edited"""
    import struct
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + size])
    edit(doc)
    js = json.dumps(doc).encode("utf-8")
    js += b" " * (-len(js) % 4)
    tail = raw[20 + size:]
    return raw[:8] + struct.pack("<III", 20 + len(js) + len(tail), len(js), 0x4E4F534A) + js + tail


def _with_glb(monkeypatch, edit=None, uv=None):
    """make the vaulted fixture write a GLB whose stored UVs and JSON document are changed"""
    import sys
    me, plain = sys.modules[__name__], glb_bytes

    def changed(P, F, UV, image, normal_map=False, two_materials=None):
        raw = plain(P, F, UV if uv is None else uv(UV), image, normal_map, two_materials)
        return raw if edit is None else _reglb(raw, edit)
    monkeypatch.setattr(me, "glb_bytes", changed)


def _refused(repo, sha, rid, match, region="forearm-left"):
    from factory.chronicle.event import ChronicleError
    before = len(_events(repo))
    with pytest.raises(ChronicleError, match=match):
        _fresh_request(repo, sha, rid, region=region)
    assert len(_events(repo)) == before                                                                                           # a refused request writes nothing


def _admitted(repo, sha, rid, region="forearm-left"):
    before = len(_events(repo))
    _fresh_request(repo, sha, rid, region=region)
    assert len(_events(repo)) == before + 1


@pytest.mark.parametrize("row", ["path_and_hash", "hash_only", "path_hash_and_task"])
def test_a_generated_source_named_by_path_and_hash_keeps_its_scan_requirement(tmp_path, monkeypatch, row):
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=(0.21, 0.25))                                                   # the source wears a cuff: a scan that is skipped would let it through
    pj = tmp_path / "avatar-projects" / PRODUCT / "PROJECT.json"
    doc = json.loads(pj.read_text(encoding="utf-8"))
    src = {"id": "mesh-master", "kind": "3d", "provider": "Meshy 7.1", "sha256": sha}
    if row != "hash_only":
        src["path"] = glb.relative_to(tmp_path).as_posix()
    if row == "path_hash_and_task":
        src["task_id"] = VTASK
    doc["sources"] = [src]
    pj.write_text(json.dumps(doc), encoding="utf-8")
    req = PS.scan_requirement(tmp_path, PRODUCT, "forearm-left")
    assert req["required"] is True and req["source"]["sha256"] == sha and req["source"]["task_id"] == VTASK                       # intake and readiness agree: the avatar HAS a generated source
    _, status = _ready(tmp_path, glb)
    assert any("required source scan of forearm-left is missing" in p for p in status()["problems"])
    _refused(tmp_path, sha, "before-intake", "required source scan")
    first = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    assert first["part_scans"]["forearm-left"]["state"] == "SCANNED" and first["part_scans"]["forearm-left"]["identification"] == PS.IDENTIFIED
    again = I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)                                                               # the repeat-intake control
    assert again["part_scans"]["forearm-left"]["state"] == "REUSED" and len(calls) == 1
    assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
    _refused(tmp_path, sha, "after-intake", "is hidden between")


def test_a_declared_generated_source_that_cannot_be_identified_is_held_and_no_source_owes_nothing(tmp_path, monkeypatch):
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)
    pj = tmp_path / "avatar-projects" / PRODUCT / "PROJECT.json"
    doc = json.loads(pj.read_text(encoding="utf-8"))
    cand = _limb_candidate(tmp_path / "cand.npz")
    sha_c, status = _ready(tmp_path, cand)

    def sources(rows):
        doc["sources"] = rows
        pj.write_text(json.dumps(doc), encoding="utf-8")
    sources([{"kind": "3d", "provider": "meshy", "sha256": "f" * 64}])                                                            # declared by a hash no vaulted model has
    assert any("cannot be identified" in p for p in status()["problems"])
    _refused(tmp_path, sha_c, "unidentified", "cannot be identified")
    sources([{"kind": "3d", "provider": "meshy", "path": "assets/absent.glb", "sha256": "f" * 64}])                              # declared at a path that is not here
    _refused(tmp_path, sha_c, "absent", "not available here")
    sources([{"kind": "3d", "provider": "meshy (derived)", "path": "work/arm.blend", "sha256": "e" * 64}])                       # only a derived working file
    _refused(tmp_path, sha_c, "derived", "only as derived files")
    loose = tmp_path / "assets" / "model.glb"                                                                                     # the same model outside any vault, named by path and hash
    loose.parent.mkdir()
    loose.write_bytes(glb.read_bytes() + b" ")
    lsha = hashlib.sha256(loose.read_bytes()).hexdigest()
    sources([{"kind": "3d", "provider": "meshy", "path": "assets/model.glb", "sha256": lsha}])
    got = PS.product_source(tmp_path, PRODUCT)
    assert got["sha256"] == lsha and got["task_id"] is None
    _refused(tmp_path, sha_c, "loose", "required source scan")
    sources([{"kind": "3d", "provider": "meshy", "path": "assets/model.glb", "sha256": "0" * 64}])                               # the bytes there are not the bytes declared
    _refused(tmp_path, sha_c, "stale", "stale source hash")
    sources([])                                                                                                                   # genuinely no generated source: no SCAN is owed, as before
    assert PS.scan_requirement(tmp_path, PRODUCT, "forearm-left")["required"] is False
    assert any(p.startswith("FORM CHECK NOT RUN (limb_form)") for p in status()["problems"])                                      # the declared forearm still owes a form check of the candidate itself
    _bind_clean_form(tmp_path, sha_c, cand)
    assert status()["state"] == "READY_FOR_GARY"
    _admitted(tmp_path, sha_c, "no-source")
    sources([{"kind": "2d", "provider": "generated image", "path": "ref.png", "sha256": "a" * 64}])                              # a design image is not a generated 3D source
    _admitted(tmp_path, sha_c, "image-only")


def _sector_cuff(width, tone=0):
    """the figure with its wrist cuff kept only on `width` of the 48 vertices of each ring (48 = the whole cuff, 0 = bare), and optionally an ordinary skin tone variation"""
    P, F, UV, image, truth = figure(cuff=(0.21, 0.25))
    UV = UV.copy()
    outside = np.arange(len(P)) % 48 >= width
    UV[outside & (UV[:, 0] == 0.25), 0] = 0.75                                                                                    # the cuff is in the first half of the atlas only
    if tone:
        image = image.copy()
        skin = (image == (150, 90, 170)).all(2)
        wave = (np.arange(image.shape[0]) % 7 - 3) * (tone / 3.0)
        image[skin] = np.clip(image[skin].astype(float) + np.repeat(wave, image.shape[1]).reshape(image.shape[:2])[skin][:, None], 0, 255).astype(np.uint8)
    return P, F, UV, image


@pytest.mark.parametrize("width,tone,admitted", [(48, 0, False), (12, 0, False), (4, 0, False), (0, 0, True), (0, 24, True)])
def test_a_partly_visible_cuff_does_not_clear_a_known_occlusion(tmp_path, monkeypatch, width, tone, admitted):
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=(0.21, 0.25))                                                   # the source has the whole cuff
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    P, F, UV, image = _sector_cuff(width, tone)
    own = tmp_path / "candidate.npz"
    np.savez(own, P=P, F=F, UV=UV, image=image)
    scan = PS.subject_scan(tmp_path, PRODUCT, "forearm-left", own)["scan"]
    cb = scan["measurements"]["colour_bands"]
    inside = [b for b in cb["bands"] if b["inside_segment"]]
    sha_c, status = _ready(tmp_path, own)
    out = status()
    if admitted:
        assert not [q for q in cb["obscured_patches"] if q["inside_segment"]] and all(c == 1.0 for b in inside for c in b["sector_skin_fraction"])
        assert out["state"] == "READY_FOR_GARY", out["problems"]
        _admitted(tmp_path, sha_c, "r1")
        return
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED"
    if width < 48:                                                                                                                # the band average still reads as skin; the patch does not
        assert not [b for b in cb["obscured_bands"] if b["inside_segment"]] and all(b["skin_fraction"] >= 0.6 for b in inside)
        assert [q for q in cb["obscured_patches"] if q["inside_segment"]]
        assert any("part of the skin of forearm-left does not read as bare skin" in p for p in out["problems"])
        assert any("all the way round" in p and "a patch around the limb" in p for p in out["problems"])
        _refused(tmp_path, sha_c, "r1", "does not read as bare skin")
    else:
        _refused(tmp_path, sha_c, "r1", "is hidden between")


def test_a_source_with_only_part_of_a_cuff_is_held(tmp_path, monkeypatch):
    import sys
    from factory.generation import intake as I
    me, whole = sys.modules[__name__], figure

    P, F, UV, image = _sector_cuff(12)
    truth = whole(cuff=(0.21, 0.25))[4]
    monkeypatch.setattr(me, "figure", lambda **kw: (P, F, UV, image, truth))
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=(0.21, 0.25))
    monkeypatch.setattr(me, "figure", whole)
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    cb = _scan_of(tmp_path)["measurements"]["colour_bands"]
    assert not [b for b in cb["obscured_bands"] if b["inside_segment"]] and [q for q in cb["obscured_patches"] if q["inside_segment"]]
    _, status = _ready(tmp_path, glb)
    assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
    _refused(tmp_path, sha, "r1", "does not read as bare skin")


@pytest.mark.parametrize("mapping", ["plain", "offset", "scale", "rotation", "mirrored_wrap"])
@pytest.mark.parametrize("cuff", [(0.21, 0.25), None])
def test_equivalent_texture_mappings_give_the_same_decision(tmp_path, monkeypatch, mapping, cuff):
    from factory.generation import intake as I
    name = "KHR_texture_transform"

    def info(doc):
        return doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]

    def use(doc, tt):
        doc["extensionsUsed"], doc["extensionsRequired"] = [name], [name]
        info(doc)["extensions"] = {name: tt}
    if mapping == "offset":                                                                                                       # every stored U moved by +0.5, moved back by the material
        _with_glb(monkeypatch, lambda d: use(d, {"offset": [-0.5, 0]}), lambda UV: UV + np.array([0.5, 0.0]))
    elif mapping == "scale":                                                                                                      # stored coordinates doubled, halved by the material
        _with_glb(monkeypatch, lambda d: use(d, {"scale": [0.5, 0.5]}), lambda UV: UV * 2.0)
    elif mapping == "rotation":                                                                                                   # stored coordinates turned a quarter, turned back by the material
        _with_glb(monkeypatch, lambda d: use(d, {"rotation": math.pi / 2}), lambda UV: np.stack([-UV[:, 1], UV[:, 0]], 1))                # the transform gives (v, -u): stored (-V, U) shows texel (U, V)
    elif mapping == "mirrored_wrap":                                                                                              # stored U reflected about 1, reflected back by a mirrored sampler
        def mirror(d):
            d["samplers"] = [{"wrapS": 33648, "wrapT": 10497}]
            d["textures"][0]["sampler"] = 0
        _with_glb(monkeypatch, mirror, lambda UV: np.stack([2.0 - UV[:, 0], UV[:, 1]], 1))
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=cuff)
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    cb = _scan_of(tmp_path)["measurements"]["colour_bands"]
    got = [(b["from"], b["skin_fraction"]) for b in cb["bands"] if b["inside_segment"]]
    assert cb["status"] == "MEASURED" and all(f is not None for _, f in got)
    assert [f for a, f in got if a >= 0.8] == ([0.308, 0.083] if cuff else [1.0, 1.0]), got                                      # the SAME reading whichever way the same texels are addressed
    if mapping != "plain":
        assert "TEXCOORD_0 as stored" not in cb["materials"][0]["uv_mapping"]
    _, status = _ready(tmp_path, glb)
    if cuff:
        assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
        _refused(tmp_path, sha, "r1", "is hidden between")
    else:
        assert status()["state"] == "READY_FOR_GARY", status()["problems"]
        _admitted(tmp_path, sha, "r1")


@pytest.mark.parametrize("unsupported", ["other_extension", "second_uv_set", "transform_uv_set", "malformed", "unknown_wrap"])
def test_a_texture_mapping_the_scanner_does_not_implement_is_unknown_coverage(tmp_path, monkeypatch, unsupported):
    from factory.generation import intake as I

    def edit(doc):
        ref = doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]
        if unsupported == "other_extension":
            ref["extensions"] = {"VENDOR_texture_atlas": {"page": 2}}
        elif unsupported == "second_uv_set":
            ref["texCoord"] = 1
        elif unsupported == "transform_uv_set":
            ref["extensions"] = {"KHR_texture_transform": {"texCoord": 1}}
        elif unsupported == "malformed":
            ref["extensions"] = {"KHR_texture_transform": {"offset": "left"}}
        else:
            doc["samplers"] = [{"wrapS": 12345}]
            doc["textures"][0]["sampler"] = 0
    _with_glb(monkeypatch, edit)
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)                                                                      # a bare arm: nothing would hold it if the mapping were assumed plain
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    scan = _scan_of(tmp_path)
    assert scan["measurements"]["colour_bands"]["status"] == "UNMEASURED" and scan["views"]["faces_without_readable_base_colour"]["faces"] > 1000
    _, status = _ready(tmp_path, glb)
    assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
    _refused(tmp_path, sha, "r1", "cannot be established")


@pytest.mark.parametrize("assignment,admitted", [("absent", False), ("assigned", True)])
def test_faces_with_no_material_assigned_do_not_borrow_another_materials_texture(tmp_path, monkeypatch, assignment, admitted):
    from factory.generation import intake as I
    if assignment == "absent":
        _with_glb(monkeypatch, lambda d: d["meshes"][0]["primitives"][0].pop("material"))                                         # a textured material exists; the primitive does not use it
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)
    mesh = PS.read_mesh(glb)
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    scan = _scan_of(tmp_path)
    cb, views = scan["measurements"]["colour_bands"], scan["views"]
    _, status = _ready(tmp_path, glb)
    if admitted:
        assert set(mesh["FM"].tolist()) == {0} and cb["status"] == "MEASURED" and status()["state"] == "READY_FOR_GARY"
        _admitted(tmp_path, sha, "r1")
        return
    assert set(mesh["FM"].tolist()) == {-1} and mesh["images"][-1] is None
    assert cb["status"] == "UNMEASURED" and "no material assigned" in cb["why"] and [m["material"] for m in cb["materials"]] == [-1]
    assert views["maps_shown"]["textured"] == [] and views["faces_without_readable_base_colour"]["materials"] == [-1]
    assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
    _refused(tmp_path, sha, "r1", "cannot be established")


def test_an_unavailable_scan_contract_blocks_the_declared_forearm_and_not_an_unrelated_scope(tmp_path, monkeypatch):
    from factory.generation import intake as I
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)                                                                      # the avatar declares the forearm only
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    cand = tmp_path / "trousers.blend"
    cand.write_bytes(b"an independently reviewed garment")
    sha_t, trousers = _ready(tmp_path, cand, region="trousers")
    _declare_garment(tmp_path, "trousers", sha_t)                                                                                 # declared by its own package (a garment, not a surface scope the intake scans)
    _, forearm = _ready(tmp_path, glb)
    assert trousers()["state"] == "READY_FOR_GARY" and forearm()["state"] == "READY_FOR_GARY"
    _admitted(tmp_path, sha_t, "trousers-before", region="trousers")
    _admitted(tmp_path, sha, "forearm-before")
    (tmp_path / PS.CONTRACT).rename(tmp_path / "contract-offline.json")
    assert trousers()["state"] == "READY_FOR_GARY", trousers()["problems"]                                                        # the scope the avatar does not declare needs no scan contract
    _admitted(tmp_path, sha_t, "trousers-during", region="trousers")
    out = forearm()
    assert out["state"] == "INTERNAL_REVIEW_REQUIRED" and any("scan contract" in p and "not available" in p for p in out["problems"])
    _refused(tmp_path, sha, "forearm-during", "scan contract")
    assert "_error" in I.part_scans(tmp_path, PRODUCT, VTASK) or I.part_scans(tmp_path, PRODUCT, VTASK)["forearm-left"]["state"] == "FAILED"
    (tmp_path / "contract-offline.json").rename(tmp_path / PS.CONTRACT)
    assert forearm()["state"] == "READY_FOR_GARY"
    _admitted(tmp_path, sha, "forearm-restored")


# ------------------------------------------------------------------------------------------------------------------------------ 13. the material's VISIBLE colour (review of 5a41cfda)
def _with_material(monkeypatch, edit=None, image=None):
    """make the vaulted fixture write a GLB whose base colour image and JSON document are changed (the stored geometry and UVs stay the same)"""
    import sys
    me, plain = sys.modules[__name__], glb_bytes

    def changed(P, F, UV, rgb, normal_map=False, two_materials=None):
        raw = plain(P, F, UV, rgb if image is None else image(rgb), normal_map, two_materials)
        return raw if edit is None else _reglb(raw, edit)
    monkeypatch.setattr(me, "glb_bytes", changed)


def _material(doc):
    return doc["materials"][0]


def _linear_times(rgb, factor):
    c = rgb.astype(float) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) * factor
    return np.rint(255 * np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)).astype(np.uint8)


def _alpha_image(hole):
    """a skin-coloured image everywhere; alpha `hole` where the fixture paints its cuff, fully opaque elsewhere"""
    def make(rgb):
        out = np.empty((*rgb.shape[:2], 4), np.uint8)
        out[:, :, :3], out[:, :, 3] = (150, 90, 170), 255
        if hole is not None:
            out[rgb[:, :, 0] == 210, 3] = hole
        return out
    return make


@pytest.mark.parametrize("encoding", ["baked", "factor"])
@pytest.mark.parametrize("cuff", [(0.21, 0.25), None])
def test_the_same_visible_colour_reads_the_same_baked_or_supplied_by_a_material_factor(tmp_path, monkeypatch, encoding, cuff):
    from factory.generation import intake as I
    if encoding == "baked":
        _with_material(monkeypatch, image=lambda rgb: _linear_times(rgb, 0.30))
    else:
        _with_material(monkeypatch, edit=lambda d: _material(d)["pbrMetallicRoughness"].update(baseColorFactor=[0.30, 0.30, 0.30, 1.0]))
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=cuff)
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    cb = _scan_of(tmp_path)["measurements"]["colour_bands"]
    assert cb["status"] == "MEASURED"
    assert np.abs(np.array(cb["skin_reference_rgb"]) - np.array([85, 49, 97])).max() <= 1, cb["skin_reference_rgb"]              # the colour the material SHOWS, up to 8-bit rounding of the baked image
    assert [(b["from"], b["to"]) for b in cb["obscured_bands"] if b["inside_segment"]] == ([(0.8, 0.9), (0.9, 1.0)] if cuff else [])
    if encoding == "factor":
        assert "linear light" in cb["materials"][0]["uv_mapping"]
    _, status = _ready(tmp_path, glb)
    if cuff:
        assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
        _refused(tmp_path, sha, "r1", "is hidden between")
    else:
        assert status()["state"] == "READY_FOR_GARY", status()["problems"]
        _admitted(tmp_path, sha, "r1")


@pytest.mark.parametrize("case", ["masked_wrist", "blend_zero_wrist", "blend_partial_wrist", "factor_alpha_below_cutoff", "opaque_ignores_alpha", "mask_fully_opaque", "blend_fully_opaque"])
def test_skin_the_material_does_not_show_is_never_counted_as_visible_skin(tmp_path, monkeypatch, case):
    """the texels are skin-coloured everywhere; only the alpha of the wrist stripe (or the material's mode) differs"""
    from factory.generation import intake as I
    hole = {"masked_wrist": 0, "blend_zero_wrist": 0, "blend_partial_wrist": 128, "factor_alpha_below_cutoff": None, "opaque_ignores_alpha": 0, "mask_fully_opaque": None, "blend_fully_opaque": None}[case]

    def edit(doc):
        mat = _material(doc)
        if case in ("masked_wrist", "mask_fully_opaque", "factor_alpha_below_cutoff"):
            mat["alphaMode"], mat["alphaCutoff"] = "MASK", 0.5
        elif case.startswith("blend"):
            mat["alphaMode"] = "BLEND"
        if case == "factor_alpha_below_cutoff":                                                                                  # an opaque image the FACTOR makes invisible everywhere
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, 0.25]
    _with_material(monkeypatch, edit=edit, image=_alpha_image(hole))
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch, cuff=(0.21, 0.25))
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    scan = _scan_of(tmp_path)
    cb = scan["measurements"]["colour_bands"]
    _, status = _ready(tmp_path, glb)
    if case in ("opaque_ignores_alpha", "mask_fully_opaque", "blend_fully_opaque"):                                              # controls: everything is shown
        assert cb["status"] == "MEASURED" and not cb["not_visible_bands"] and not cb["obscured_bands"] and not cb["unknown_bands"]
        assert status()["state"] == "READY_FOR_GARY", status()["problems"]
        _admitted(tmp_path, sha, "r1")
        return
    assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
    if case == "factor_alpha_below_cutoff":
        assert cb["status"] == "UNMEASURED" and "visible" in cb["why"]
        _refused(tmp_path, sha, "r1", "cannot be established")
    elif case == "blend_partial_wrist":
        assert [b for b in cb["unknown_bands"] if b["inside_segment"]]
        _refused(tmp_path, sha, "r1", "is unknown between")
    else:
        assert [(b["from"], b["to"]) for b in cb["not_visible_bands"] if b["inside_segment"]] == [(0.8, 0.9), (0.9, 1.0)]
        assert cb["skin_reference_rgb"] == [150, 90, 170]                                                                        # the colour is skin; it is the visibility that is missing
        _refused(tmp_path, sha, "r1", "is not visible between")


def test_a_wrist_hole_changes_the_textured_views_and_not_the_geometry_views(tmp_path, monkeypatch):
    from factory.generation import intake as I
    seen = {}
    for name, mode in (("opaque", "OPAQUE"), ("masked", "MASK")):
        repo = tmp_path / name
        repo.mkdir()
        with monkeypatch.context() as mp:
            _with_material(mp, edit=lambda d, mode=mode: _material(d).update(alphaMode=mode), image=_alpha_image(0))
            glb, sha, editor, calls = vaulted(repo, mp, cuff=(0.21, 0.25))
            I.import_asset(repo, PRODUCT, VTASK, runner=editor)
            seen[name] = {(v["name"], v["treatment"]): v["sha256"] for v in _scan_of(repo)["views"]["views"]}
    for (view, treatment), sha in seen["opaque"].items():
        if treatment == "geometry":
            assert seen["masked"][(view, treatment)] == sha
    assert all(seen["masked"][k] != v for k, v in seen["opaque"].items() if k[1] == "textured" and k[0].startswith("orbit"))    # every view around the wrist shows the missing band


@pytest.mark.parametrize("case", ["fallback_1_override_0", "fallback_0_override_1", "direct_0", "direct_1", "override_not_a_number"])
def test_the_uv_set_that_takes_effect_decides_whether_the_texture_is_read(tmp_path, monkeypatch, case):
    from factory.generation import intake as I
    name = "KHR_texture_transform"

    def edit(doc):
        prim = doc["meshes"][0]["primitives"][0]["attributes"]
        prim["TEXCOORD_1"] = prim["TEXCOORD_0"]
        ref = _material(doc)["pbrMetallicRoughness"]["baseColorTexture"]
        if case.startswith("fallback"):
            ref["texCoord"] = 1 if case == "fallback_1_override_0" else 0
            doc["extensionsUsed"] = [name]
            ref["extensions"] = {name: {"texCoord": 1 - ref["texCoord"]}}
        elif case == "direct_1":
            ref["texCoord"] = 1
        elif case == "override_not_a_number":
            ref["extensions"] = {name: {"texCoord": "0"}}
    _with_material(monkeypatch, edit=edit)
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)                                                                      # a bare arm
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    cb = _scan_of(tmp_path)["measurements"]["colour_bands"]
    _, status = _ready(tmp_path, glb)
    if case in ("fallback_1_override_0", "direct_0"):                                                                            # TEXCOORD_0 is what the material really uses
        assert cb["status"] == "MEASURED", cb.get("why")
        assert status()["state"] == "READY_FOR_GARY", status()["problems"]
        _admitted(tmp_path, sha, "r1")
    else:
        assert cb["status"] == "UNMEASURED"
        assert ("TEXCOORD_1" in cb["why"]) == (case != "override_not_a_number")
        assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
        _refused(tmp_path, sha, "r1", "cannot be established")


@pytest.mark.parametrize("case", ["three_number_factor", "factor_above_one", "unknown_alpha_mode", "bad_cutoff", "material_extension"])
def test_a_material_reading_the_scanner_does_not_implement_is_unknown_coverage(tmp_path, monkeypatch, case):
    from factory.generation import intake as I

    def edit(doc):
        mat = _material(doc)
        if case == "three_number_factor":
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0]
        elif case == "factor_above_one":
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 2.0, 1.0, 1.0]
        elif case == "unknown_alpha_mode":
            mat["alphaMode"] = "DITHER"
        elif case == "bad_cutoff":
            mat["alphaMode"], mat["alphaCutoff"] = "MASK", "half"
        else:
            mat["extensions"] = {"KHR_materials_pbrSpecularGlossiness": {"diffuseFactor": [0, 0, 0, 1]}}
    _with_material(monkeypatch, edit=edit)
    glb, sha, editor, calls = vaulted(tmp_path, monkeypatch)                                                                      # a bare arm: nothing would hold it if the material were assumed plain
    I.import_asset(tmp_path, PRODUCT, VTASK, runner=editor)
    cb = _scan_of(tmp_path)["measurements"]["colour_bands"]
    assert cb["status"] == "UNMEASURED"
    _, status = _ready(tmp_path, glb)
    assert status()["state"] == "INTERNAL_REVIEW_REQUIRED"
    _refused(tmp_path, sha, "r1", "cannot be established")
