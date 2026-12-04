"""Publish the read-only DIAGNOSTIC Blender tour of the Phase 4 work (commit f33ac619): approved Meshy source vs the FW1 carrier, identical frozen cameras, one avatar visible at a time.

    python -m tools.relay_phase4_preview [--print-tour]

Resolves and hashes the approved Meshy source and the exact FW1 carrier recorded in the Phase 4 derivation ledger, copies them (and the synthetic N22 / N31 controls) to REVIEW COPIES
under builds/_preview/relay/phase4-review-copies/ after verifying every hash, and publishes through factory.avatar.livepreview (kind DIAGNOSTIC: never a production input).  Nothing is
authored, nothing is modified; the originals are only read.  The viewer is blender_scripts/qa/phase4_diagnostic_view.py.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.qa import face_fidelity as FF  # noqa: E402
from tools import relay_fidelity_featureweighted as FWB  # noqa: E402

PHASE4_COMMIT = "f33ac619"
LEDGER = REPO / "docs/afgen/relay-false-green/phase4/derivation-ledger.json"
CAMERAS = REPO / "docs/afgen/relay-baseline/derived-cameras-proposal.json"
PROJECT = REPO / "avatar-projects/relay/PROJECT.json"
SOURCE = Path(r"C:\Projects\vrchat-avatar-factory\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb")
CONTROL_DIR = Path(r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad\wb2-out\calibration\synthetic-control")
FLOOR = REPO / "builds/_work/relay-v1/phase4/preview/floor.json"
COPIES = REPO / "builds/_preview/relay/phase4-review-copies"
IDS = {"carrier": "FW1_fw_a_52k_seed11", "n22": "N22_dent_small_outside_mask", "n31": "N31_normals_flipped_cheek_10mm"}
CHEEK = [0.038488, 0.744747, 0.046685]            # the declared synthetic-defect centre recorded in the N22 / N31 construction notes (glTF metres)


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def resolve():
    """(source_entry, {key: control entry}) with every hash verified against the ledger and the project record."""
    ledger = json.loads(LEDGER.read_text("utf-8"))
    src_sha = ledger["inputs"]["source_sha256"]
    proj = json.loads(PROJECT.read_text("utf-8"))
    if src_sha not in json.dumps(proj):
        raise SystemExit("REFUSED: the ledger's source sha256 is not recorded in avatar-projects/relay/PROJECT.json")
    if sha_file(SOURCE) != src_sha:
        raise SystemExit("REFUSED: the Meshy source does not match its bound sha256")
    rows = {c["id"]: c for c in ledger["controls"]}
    ctl = {}
    for key, cid in IDS.items():
        want = rows[cid]["glb_sha256"]
        path = CONTROL_DIR / cid / "carrier.glb"
        if sha_file(path) != want:
            raise SystemExit(f"REFUSED: {cid} does not match the ledger sha256")
        ctl[key] = {"id": cid, "path": path, "sha256": want}
    return {"path": SOURCE, "sha256": src_sha}, ctl, ledger


def copy_verified(entry, name):
    COPIES.mkdir(parents=True, exist_ok=True)
    dst = COPIES / f"{entry['sha256'][:12]}-{name}.glb"
    if not dst.is_file() or sha_file(dst) != entry["sha256"]:
        shutil.copyfile(entry["path"], dst)
    if sha_file(dst) != entry["sha256"]:
        raise SystemExit(f"REFUSED: review copy of {name} is not byte-identical")
    return {"path": str(dst), "sha256": entry["sha256"], "origin": str(entry["path"])}


def az_cam(name, target, az, el, ortho, up=(0.0, 1.0, 0.0)):
    a, e = np.radians(az), np.radians(el)
    to_cam = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    return {"name": name, "target": [float(v) for v in target], "forward": [float(v) for v in -to_cam], "up": list(up), "ortho": float(ortho)}


def frozen_cam(d):
    pos, tgt = np.array(d["position"], float), np.array(d["target"], float)
    f = (tgt - pos) / np.linalg.norm(tgt - pos)
    return {"name": d["name"], "target": d["target"], "forward": [float(v) for v in f], "up": d["up"], "ortho": float(d["ortho_scale"])}


def surface_z(P, x, y, r=0.004):
    m = (np.hypot(P[:, 0] - x, P[:, 1] - y) < r)
    return float(P[m, 2].max()) if m.any() else 0.04


def build_tour(frozen, geo, src_pos, floor):
    tour = []

    def add(id_, label, color, show, shade, cam, *, overlay=False, synthetic=False):
        tour.append({"id": id_, "label": label, "color": color, "show": show, "shade": shade, "cam": cam, "overlay": overlay, "synthetic": synthetic, "partner": None})
        return len(tour) - 1

    def pair(base, label_extra, cam, shade, a="source", b="carrier", overlay=False, synth=None):
        names = {"source": ("MESHY SOURCE", "source"), "carrier": ("FW1 CARRIER", "carrier"), "n22": ("SYNTHETIC DEFECT N22 (6 mm radius / 1.0 mm dent; test control, NOT the avatar)", "synthetic"),
                 "n31": ("SYNTHETIC DEFECT N31 (10 mm normals-flipped patch; test control, NOT the avatar)", "synthetic")}
        ids = []
        for k in (a, b):
            nm, col = names[k]
            ids.append(add(f"{base}-{k}", f"{nm} | {shade} | {cam['name']}{label_extra}", col, [k], shade, cam, overlay=overlay, synthetic=k in ("n22", "n31")))
        tour[ids[0]]["partner"], tour[ids[1]]["partner"] = ids[1], ids[0]
        return ids

    fc = {d["name"]: frozen_cam(d) for d in frozen}
    # ---- clean views: face_front
    pair("A1-front-textured", "", fc["face_front"], "textured")
    pair("A2-front-clay", "", fc["face_front"], "clay")
    add("A3-front-carrier-wire", "FW1 CARRIER | wireframe (clay + edges) | face_front", "carrier", ["carrier"], "wire", fc["face_front"])
    # ---- matched three-quarter and oblique toggles
    for cn in ("face_three_quarter_left", "face_three_quarter_right", "face_oblique_left", "face_oblique_right"):
        pair(f"B-{cn}-textured", "", fc[cn], "textured")
        pair(f"B-{cn}-clay", "", fc[cn], "clay")
    # ---- tight regions (anatomy from the declared geometry; z from the Meshy source surface)
    d, mx, ey = geo["d_io"], geo["eye_mid_x"], geo["eye_y"]

    def pt(dx, dy):
        x, y = mx + dx * d, ey + dy * d
        return [x, y, surface_z(src_pos, x, y)]
    tight = [("right-temple", pt(-1.15, 0.15), -35, 5), ("left-temple", pt(1.15, 0.15), 35, 5), ("right-cheek", pt(-0.75, -0.45), -20, 0), ("left-cheek", pt(0.75, -0.45), 20, 0),
             ("forehead", pt(0.0, 0.70), 0, 0), ("right-mouth-corner", pt(-0.35, -1.10), -15, 0), ("left-mouth-corner", pt(0.35, -1.10), 15, 0)]
    for name, tgt, az, el in tight:
        cam = az_cam(f"tight-{name}", tgt, az, el, 0.05)
        pair(f"C-{name}-textured", "", cam, "textured")
        pair(f"C-{name}-clay", "", cam, "clay")
    for en in ("eye_left_tight", "eye_right_tight"):
        pair(f"C-{en}-textured", "", fc[en], "textured")
        pair(f"C-{en}-clay", "", fc[en], "clay")
    # ---- measured carrier-floor error overlay (only after every clean view)
    m = floor["face_oblique_left"]
    mcam = fc["face_oblique_left"]
    note = f" | OVERLAY: measured carrier-vs-source residual {m['max_mm']:.2f} mm over {m['component_area_mm2']:.1f} mm2 (Phase 4 detrended inward residual, camera face_oblique_left; yellow<0.5 orange<1.0 red>=1.0 mm)"
    pair("D1-floor-overlay-clay", note, mcam, "clay", overlay=True)
    close = az_cam("floor-closeup (face_oblique_left direction)", m["world_gltf"], 60.0, 15.0, 0.045)
    pair("D2-floor-overlay-closeup-clay", note, close, "clay", overlay=True)
    pair("D3-floor-overlay-closeup-textured", note, close, "textured", overlay=True)
    pair("D4-floor-no-overlay-closeup-clay", " | (same close-up, overlay OFF)", close, "clay")
    # ---- synthetic test defects (labelled; never the candidate)
    sfront = az_cam("synthetic-cheek-front", CHEEK, 0.0, 0.0, 0.05)
    sgraze = az_cam("synthetic-cheek-graze", CHEEK, 50.0, 8.0, 0.05)
    for k in ("n22", "n31"):
        pair(f"E-{k}-front-textured", "", sfront, "textured", a="carrier", b=k)
        pair(f"E-{k}-front-clay", "", sfront, "clay", a="carrier", b=k)
        pair(f"E-{k}-graze-clay", "", sgraze, "clay", a="carrier", b=k)
    for t in tour:
        if t["id"].endswith("-carrier") and t["id"].startswith(("E-n22", "E-n31")):
            t["label"] = t["label"].replace("FW1 CARRIER", "FW1 CARRIER (parent of the synthetic control)")
    return tour


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    src, ctl, ledger = resolve()
    floor = json.loads(FLOOR.read_text("utf-8"))
    frozen = json.loads(CAMERAS.read_text("utf-8"))["cameras"]["definitions"]
    geo = FWB.load_geometry(REPO)
    src_pos = FF.load_glb_mesh(SOURCE)["positions"]
    mcam = FF.normalize_camera(next(d for d in frozen if d["name"] == "face_oblique_left"))
    overlay = dict(floor["face_oblique_left"])
    overlay["camera_frame"] = {"right": mcam["r"].tolist(), "up": mcam["u"].tolist(), "forward": mcam["f"].tolist()}
    overlay["note"] = "pixels of the largest residual component (resid_inward_max_mm 1.2372535681790593 / 36.574 mm2 in the Phase 4 derivation of FW1), recomputed by the same code on the same captures"
    ov_path = FLOOR.with_name("floor_overlay.json")
    ov_path.write_text(json.dumps(overlay), "utf-8")
    objects = {"source": copy_verified(src, "meshy-source"), "carrier": copy_verified(ctl["carrier"], "FW1_carrier"),
               "n22": copy_verified(ctl["n22"], "N22_SYNTHETIC"), "n31": copy_verified(ctl["n31"], "N31_SYNTHETIC")}
    tour = build_tour(frozen, geo, src_pos, floor)
    if "--print-tour" in argv:
        print(len(tour), "views"); [print(i, t["id"]) for i, t in enumerate(tour)]
        return 0
    s, c = src["sha256"], ctl["carrier"]["sha256"]
    banner = ["DIAGNOSTIC / NOT A PRODUCTION CANDIDATE  -  read-only review copies, no avatar authoring has occurred",
              f"Phase 4 commit {PHASE4_COMMIT}  |  carrier class NOT FROZEN  |  live visibility is not approval",
              f"MESHY SOURCE (approved)  sha256 {s}",
              f"FW1 CARRIER ({IDS['carrier']}, derivation control)  sha256 {c}",
              f"SYNTHETIC test controls, shown only when labelled:  N22 {ctl['n22']['sha256'][:16]}..  N31 {ctl['n31']['sha256'][:16]}..",
              "keys: T toggle source/carrier (or parent/synthetic)  |  Right/Left next/previous view  |  one avatar visible at a time, identical frozen cameras"]
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC", candidate_path=objects["carrier"]["path"], candidate_sha256=c,
                        source_path=objects["source"]["path"], source_sha256=s, stage="relay_phase4_diagnostic", operation_id=f"phase4-{PHASE4_COMMIT}", app_project_path=str(REPO))
    ident["phase4"] = {"phase4_commit": PHASE4_COMMIT, "banner_lines": banner, "objects": objects, "source": {"sha256": s}, "carrier": {"sha256": c},
                       "overlay": {"path": str(ov_path), "sha256": sha_file(ov_path)}, "tour": tour, "final_index": 1,
                       "cameras_file_sha256": sha_file(CAMERAS), "ledger_sha256": ledger["ledger_sha256"]}
    r = lp.publish(REPO, ident, view_script=REPO / "blender_scripts/qa/phase4_diagnostic_view.py")
    print(json.dumps({k: r[k] for k in ("preview_id", "state", "pid", "queued", "opened", "message") if k in r}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
