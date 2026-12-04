"""Source-derived definitions of the base-body regions (overnight order Part B): rings, planes, pins and seeds, all from detectors on the registered source (M8) and from the neighbours' pinned rings.

`define(region, V, F, repo)` returns a plain dict the build tool, the job and the gate profile share:
  rings   [{name, centre, normal (OUTWARD from the region), pin (a region_pins pin or None)}]  - declared open rings, pinned ones are the neighbour's
  seeds   points inside each piece (the region is the connected piece of the cut surface containing them)
  face_filter  coarse window so the cuts do not touch the whole master
  expected_components, pinned names, landmarks (what the detectors measured), upstream task ids whose candidate evidence the pins stand in for.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from factory.avatar import neck_region as N
from factory.avatar import region_pins as P
from factory.avatar import segment_region as S

REPO = Path(__file__).resolve().parents[2]
BUILDS = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1")
TORSO_IT = os.environ.get("AF_TORSO_IT", "v2-c007-bakeasm")   # the torso job the hip rings and the tail root are pinned to (Part C: v2-c007-rings)
EVIDENCE = REPO / "docs/r14/evidence/base-v1/candidate5"
NECK_PIN_ITERATION = os.environ.get("AF_NECK_IT", "v1-ns4")                      # the neck-shoulders diagnostic every neck-adjacent region pins to (overnight order: head ring, shoulder rings)

REGION_META = {
    "upper-arms-elbows": {"object_name": "Upper_Arms_Elbows", "component_id": "upper-arms-elbows", "capture_z": 1.15, "capture_x": 0.0, "sides": ("left", "right"), "task_id": "r15-upper-arms-elbows"},
    "forearms-wrists": {"object_name": "Forearms_Wrists", "component_id": "forearms-wrists", "capture_z": 1.0, "capture_x": 0.0, "sides": ("left", "right"), "task_id": "r15-forearms-wrists"},
    "thighs-knees": {"object_name": "Thighs_Knees", "component_id": "thighs-knees", "capture_z": 0.5, "capture_x": 0.0, "sides": ("left", "right"), "task_id": "r15-thighs-knees"},
    "lower-legs-ankles-feet": {"object_name": "Lower_Legs_Feet", "component_id": "lower-legs-ankles-feet", "capture_z": 0.25, "capture_x": 0.0, "sides": ("left", "right"), "task_id": "r15-lower-legs-feet"},
    "tail": {"object_name": "Tail", "component_id": "tail", "capture_z": 0.6, "capture_x": 0.0, "sides": (), "task_id": "r15-tail"},
    "head-face-ears": {"object_name": "Head_Face_Ears", "component_id": "head-face-ears", "capture_z": 1.7, "capture_x": 0.0, "sides": (), "task_id": "r15-head-face-ears"},
}


def job_dir(region, it):
    return BUILDS / region / "jobs" / it


def evidence_dir(region, it, diagnostic=True):
    return EVIDENCE / region / ("diagnostic" if diagnostic else "candidates") / it


def neck_pin(ring_name, it=NECK_PIN_ITERATION) -> dict:
    """The neck-shoulders diagnostic's ring `ring_name` (shoulder-left / shoulder-right / head) as a pin."""
    jd = BUILDS / "neck-shoulders" / "jobs" / it
    ids = P.ring_ids_from_rings_json(jd / "build" / f"rings-{it}.json", ring_name)
    manifest = EVIDENCE / "neck-shoulders" / "diagnostic" / it / "manifest.json"
    return P.pin_from_export(ring_name, jd / "delivered.npz", ids, current_source={"path": manifest, "key": ["candidate", "sha256"]})


def region_pin(region, it, ring_name) -> dict:
    """A ring of a Part B region's own diagnostic candidate (forearms pin the upper arms' elbow rings, lower legs the thighs' knee rings)."""
    jd = job_dir(region, it)
    ids = P.ring_ids_from_rings_json(jd / "build" / f"rings-{it}.json", ring_name)
    manifest = evidence_dir(region, it) / "manifest.json"
    return P.pin_from_export(ring_name, jd / "delivered.npz", ids, current_source={"path": manifest, "key": ["candidate", "sha256"]})


def torso_pin(name, *, plane_z=None, near=None, radius=None) -> dict:
    jd = BUILDS / "torso-back-pelvis" / "jobs" / TORSO_IT
    cands = P.torso_loop_ids(jd / "delivered.npz", plane_z=plane_z, near=near, radius=radius)
    if not cands:
        raise S.SegmentError(f"torso ring {name}: no boundary loop matches")
    if len(cands) > 1 and near is None:
        cands = sorted(cands, key=lambda c: -float(c[1].mean(axis=0)[0]))
    return cands


def _arm_axis_rows():
    prm = json.loads((REPO / "contracts/source/lord-z-neck-shoulders-parameters.json").read_text("utf-8"))["parameters"]
    return prm["shoulder_planes"]["rows"]


def _side_filter(sign, xmin=0.17):
    return lambda cen, s=sign: cen[:, 0] * s > xmin


def define_arms(kind, V, F, *, elbow_it=None) -> dict:
    """upper-arms-elbows (shoulder ring pinned to the neck, elbow ring owned) or forearms-wrists (elbow ring pinned to the upper arms, wrist ring owned), both sides."""
    rows = _arm_axis_rows()
    rings, seeds, lm_out = [], {}, {}
    for sign, side, nk in ((1.0, "left", "shoulder-left"), (-1.0, "right", "shoulder-right")):
        c0, ax = np.asarray(rows[nk]["plane_centre"], float), np.asarray(rows[nk]["plane_normal_axis"], float)
        st = S.march_limb(V, F, c0, ax, step_m=0.01, max_steps=75, face_filter=_side_filter(sign))
        lm = S.limb_landmarks(st, kind="arm")
        ec, en = S.station_plane(st, lm["first_joint"])
        wc, wn = S.station_plane(st, lm["second_joint"])
        lm_out[side] = {"elbow_station": lm["first_joint"], "wrist_station": lm["second_joint"], "elbow_arc_cm": st[lm["first_joint"]]["arc_m"] * 100, "wrist_arc_cm": st[lm["second_joint"]]["arc_m"] * 100,
                        "elbow_area_cm2": st[lm["first_joint"]]["area"] * 1e4, "wrist_area_cm2": st[lm["second_joint"]]["area"] * 1e4, "rise_first": lm["rise_first"], "rise_second": lm["rise_second"],
                        "axis_at_elbow": en.tolist(), "axis_at_wrist": wn.tolist(), "area_profile_cm2": lm["area_cm2"]}
        if kind == "upper-arms-elbows":
            rings.append({"name": f"shoulder-{side}", "side": side, "centre": c0, "normal": -ax, "pin": neck_pin(nk)})
            rings.append({"name": f"elbow-{side}", "side": side, "centre": ec, "normal": en, "pin": None})
            mid = st[lm["first_joint"] // 2]["centroid"]
        else:
            up = region_pin("upper-arms-elbows", elbow_it, f"elbow-{side}")
            rings.append({"name": f"elbow-{side}", "side": side, "centre": ec, "normal": -en, "pin": up})
            rings.append({"name": f"wrist-{side}", "side": side, "centre": wc, "normal": wn, "pin": None})
            mid = st[(lm["first_joint"] + lm["second_joint"]) // 2]["centroid"]
        seeds[side] = [mid]
    return {"rings": rings, "seeds": seeds, "face_filter": lambda cen: np.abs(cen[:, 0]) > 0.17, "expected_components": 2, "landmarks": lm_out}


def _torso_ring_pin(name, ids) -> dict:
    cur = ({"path": REPO / "contracts/components/lord-z/packages/torso-back-pelvis.json", "key": ["candidate", "sha256"]} if TORSO_IT == "v2-c007-bakeasm"
           else {"path": BUILDS / "torso-back-pelvis" / "jobs" / TORSO_IT / "state.json", "key": ["steps", "build", "result", "blend_sha256"]})     # a torso candidate that is not queued is identified by its own job
    return P.pin_from_export(name, BUILDS / "torso-back-pelvis" / "jobs" / TORSO_IT / "delivered.npz", ids, current_source=cur)


def define_legs(kind, V, F, *, knee_it=None) -> dict:
    """thighs-knees (hip ring pinned to the torso, knee ring owned) or lower-legs-ankles-feet (knee ring pinned to the thighs, the foot closed), both sides."""
    cands = P.torso_loop_ids(BUILDS / "torso-back-pelvis" / "jobs" / TORSO_IT / "delivered.npz", plane_z=0.7103575418484468, tol_m=1e-6)
    if len(cands) != 2:
        raise S.SegmentError(f"the torso export has {len(cands)} hip loops on z = lower_shorts_z, need 2")
    rings, seeds, lm_out, filters = [], {}, {}, {}
    for lp, Pp in cands:
        c0 = Pp.mean(axis=0)
        sign = 1.0 if c0[0] > 0 else -1.0
        side = "left" if sign > 0 else "right"
        ff = (lambda cen, s=sign: (cen[:, 0] * s > 0.0) & (cen[:, 2] < 0.78))
        filters[side] = ff
        st = S.march_limb(V, F, c0, [0.0, 0.0, -1.0], step_m=0.01, max_steps=80, face_filter=ff)
        lm = S.limb_landmarks(st, kind="leg", skip_m=0.04)
        kc, kn = S.station_plane(st, lm["first_joint"])
        ac, an = S.station_plane(st, lm["second_joint"])
        lm_out[side] = {"knee_station": lm["first_joint"], "ankle_station": lm["second_joint"], "knee_arc_cm": st[lm["first_joint"]]["arc_m"] * 100, "ankle_arc_cm": st[lm["second_joint"]]["arc_m"] * 100,
                        "knee_area_cm2": st[lm["first_joint"]]["area"] * 1e4, "ankle_area_cm2": st[lm["second_joint"]]["area"] * 1e4, "rise_first": lm["rise_first"], "rise_second": lm["rise_second"],
                        "knee_z_m": float(kc[2]), "ankle_z_m": float(ac[2]), "area_profile_cm2": lm["area_cm2"]}
        if kind == "thighs-knees":
            rings.append({"name": f"hip-{side}", "side": side, "centre": c0, "normal": np.array([0.0, 0.0, 1.0]), "pin": _torso_ring_pin(f"hip-{side}", lp)})
            rings.append({"name": f"knee-{side}", "side": side, "centre": kc, "normal": kn, "pin": None})
            seeds[side] = [st[lm["first_joint"] // 2]["centroid"]]
        else:
            rings.append({"name": f"knee-{side}", "side": side, "centre": kc, "normal": -kn, "pin": region_pin("thighs-knees", knee_it, f"knee-{side}")})
            seeds[side] = [st[(lm["first_joint"] + lm["second_joint"]) // 2]["centroid"]]
    order = {"left": 0, "right": 1}
    rings.sort(key=lambda r: (order[r["side"]], 0 if r["pin"] is not None else 1))
    return {"rings": rings, "seeds": seeds, "face_filter": filters, "expected_components": 2, "landmarks": lm_out}


def define_tail(V, F) -> dict:
    z = np.load(BUILDS / "torso-back-pelvis" / "jobs" / TORSO_IT / "delivered.npz")
    TV, TF = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    small = [lp for lp in N.boundary_loops(TF) if len(lp) < 40]
    if len(small) != 1:
        raise S.SegmentError(f"the torso export has {len(small)} small boundary loops, need the one tail-root ring")
    ids = small[0]
    c, n = N.plane_fit(TV[np.asarray(ids)])
    if (c - TV.mean(axis=0)) @ n < 0:
        n = -n                                                       # outward from the torso: into the tail
    ff = lambda cen: (cen[:, 1] > 0.1) & (np.abs(cen[:, 0]) < 0.3) & (cen[:, 2] < 0.95)
    st0 = S.march_limb(V, F, c, n, step_m=0.02, max_steps=60, face_filter=ff)
    axis = np.array([c] + [s_["centroid"] for s_ in st0])
    r_root = float(np.linalg.norm(TV[np.asarray(ids)] - c, axis=1).mean())
    box = ff

    def ff(cen, box=box, axis=axis, r=1.6 * r_root):                 # a tube about the tail axis: the pelvis/cloth sheets that reach the root plane sideways are not tail (rev 1 board: wings at the root)
        near = np.min(np.linalg.norm(cen[:, None, :] - axis[None, :, :], axis=2), axis=1)
        return box(cen) & (near < r)
    st = S.march_limb(V, F, c, n, step_m=0.02, max_steps=60, face_filter=ff)
    lm = {"tube_radius_m": 1.6 * r_root, "root_ring_radius_m": r_root, "stations": len(st), "length_cm": st[-1]["arc_m"] * 100, "root_area_cm2": st[0]["area"] * 1e4, "tip_area_cm2": st[-1]["area"] * 1e4, "tip_centroid": st[-1]["centroid"]}
    rings = [{"name": "tail-root", "side": None, "centre": c, "normal": -n, "pin": _torso_ring_pin("tail-root", ids)}]
    return {"rings": rings, "seeds": {None: [(np.asarray(c) + 0.15 * n).tolist()]}, "face_filter": {None: ff}, "expected_components": 1, "landmarks": {"tail": lm}}


def define_head(V, F) -> dict:
    prm = json.loads((REPO / "contracts/source/lord-z-neck-shoulders-parameters.json").read_text("utf-8"))["parameters"]
    hp = prm["head_plane"]
    c, n = np.asarray(hp["centre"], float), np.asarray(hp["normal"], float)
    pin = {**neck_pin("head"), "name": "neck-head"}                    # the gate joins a pin to its ring by name; the neighbour calls this ring "head"
    pts = P.pin_points(pin)
    pc, pn = N.plane_fit(pts)                                       # the pinned ring's own plane (the head ring of the neck candidate), pointing up into the head
    if pn @ n < 0:
        pn = -pn
    ff = lambda cen: cen[:, 2] > 1.30
    rings = [{"name": "neck-head", "side": None, "centre": pc, "normal": -pn, "pin": pin}]
    return {"rings": rings, "seeds": {None: [(pc + 0.10 * pn).tolist()]}, "face_filter": {None: ff}, "expected_components": 1, "landmarks": {"head_plane_centre": pc.tolist(), "head_plane_normal": pn.tolist(), "ring_vertices": int(len(pts))}}


def define(region, V, F, *, upstream=None) -> dict:
    upstream = upstream or {}
    meta = dict(REGION_META[region])
    if region in ("upper-arms-elbows", "forearms-wrists"):
        d = define_arms(region, V, F, elbow_it=upstream.get("upper-arms-elbows"))
        d["upstream_tasks"] = ["r15-neck-shoulders", "r15-torso-back-pelvis"] if region == "upper-arms-elbows" else ["r15-upper-arms-elbows", "r15-neck-shoulders", "r15-torso-back-pelvis"]
    elif region in ("thighs-knees", "lower-legs-ankles-feet"):
        d = define_legs(region, V, F, knee_it=upstream.get("thighs-knees"))
        d["upstream_tasks"] = ["r15-torso-back-pelvis"] if region == "thighs-knees" else ["r15-thighs-knees", "r15-torso-back-pelvis"]
    elif region == "tail":
        d = define_tail(V, F)
        d["upstream_tasks"] = ["r15-torso-back-pelvis"]
    elif region == "head-face-ears":
        d = define_head(V, F)
        d["upstream_tasks"] = ["r15-neck-shoulders", "r15-torso-back-pelvis"]
    else:
        raise S.SegmentError(f"region {region!r} is not defined yet")
    d.update(meta)
    d["region"] = region
    d["ring_names"] = [r["name"] for r in d["rings"]]
    d["pinned"] = [r["name"] for r in d["rings"] if r["pin"] is not None]
    return d
