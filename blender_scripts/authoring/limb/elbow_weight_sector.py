"""Elbow skin-weight SECTOR rule: give the elbow an olecranon and a crease by re-centring the UpperArm/LowerArm
pair boundary differently around the limb -- proximally on the posterior (outer) side, distally on the anterior
(inner) side -- without moving any bone, any vertex, any shape key, UV or material.

    blender -b --factory-startup --python blender_scripts/authoring/limb/elbow_weight_sector.py -- \\
        --subject <rigged.blend> --out <dir> [--mesh Lord_Z_Base_Body] [--sides Left,Right]
        [--posterior-mm 28] [--anterior-mm 12] [--capsule-mm 120] [--front-axis -y]

WHY (Gary, 2026-11-03: "the bent arms still look rubbery, lack a convincing elbow, and appear to bend at the
wrong place" -- a rejection). Measured on the exact rig, not assumed (z3z/z4a blend 93f67f8b):
  * the LowerArm weight rises 0.1 -> 0.9 over 190 -> 230 mm from the shoulder in EVERY sector (posterior,
    superior, inferior all 190/210/230), a 40 mm blend perfectly centred on the bone at 211 mm;
  * the bend-proof at 120 deg shows the skin deforming over 204 -> 228 mm, again centred on the bone, with p99
    edge stretch 2.5x on the outside and p1 compression 0.39 on the inside: a rubber hose, no bony point.
A real elbow is NOT symmetric: the olecranon (posterior) is forearm-rigid from a few centimetres ABOVE the
joint, and the antecubital skin (anterior) stays upper-arm-rigid until BELOW it. Only the boundary of the
pair moves, by sector -- K2's delta rule (`factory.limbs.elbowmove.shifted_pair_weights`: pair mass kept per
vertex, a vertex's own departure from the rule survives, every other group untouched), with the shift varying
continuously around the limb: d(theta) = posterior_mm * max(0, cos(theta - theta_post)) - anterior_mm *
max(0, cos(theta - theta_ant)), theta measured around the UpperArm->Hand chord, theta_post facing +front_axis
(the back of a T/A-posed arm), theta_ant facing the front. Superior/inferior (hinge-axis) sectors are left
where they are, so the bend axis and the inner/outer silhouettes change for the right reason.

This is a weights-only change; the rest surface cannot move (proved). It is NOT the rejected taper / crease
sculpt / relaxation / intersection-push loop: no vertex moves, no shape key is added. Whether it reads as an
elbow is Gary's call on the actual Unity renderers; the script reports the new per-sector crossings so the
claim "the posterior boundary moved proximally by N mm" is checkable.

PROOFS (refuse on failure): evaluated rest surface of every mesh unchanged (<= 1e-6 m); coordinates, shape keys,
UVs, material slots unchanged; no bone moved; weights changed only in the UpperArm/LowerArm groups of the
named mesh; pair mass unchanged per vertex (<= 1e-9). Writes `<out>/rigged.blend` and
`<out>/elbow_weight_sector.json`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from factory.limbs import elbowmove as EM  # noqa: E402

# a WRITER: it runs only inside the family launcher's owned transaction
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
assert_inherited_transaction('limb_elbow_weight_sector')

# the sibling writer's proven helpers (weights, digests, stations), imported by path so one definition serves both
_spec = importlib.util.spec_from_file_location("elbow_relocate_helpers", Path(__file__).with_name("elbow_relocate.py"))
_ER = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ER)
_args, _sha, _evaluated, _mesh_digest, _weights, _world_points, _bones, _station = (
    _ER._args, _ER._sha, _ER._evaluated, _ER._mesh_digest, _ER._weights, _ER._world_points, _ER._bones, _ER._station)


def sector_shift(P, U, H, front, posterior_mm, anterior_mm):
    """Per-vertex proximal shift d(theta) around the chord U->H. `front` is the world direction the avatar faces;
    the posterior of the arm faces -front."""
    u = (H - U) / np.linalg.norm(H - U)
    f = np.asarray(front, float); f = f - (f @ u) * u; f = f / np.linalg.norm(f)
    rel = (P - U) - np.outer((P - U) @ u, u)
    n = np.linalg.norm(rel, axis=1)
    cos_front = np.where(n > 1e-9, (rel @ f) / np.maximum(n, 1e-9), 0.0)
    # anterior faces the front (+cos), posterior faces the back (-cos); hinge-axis sectors get ~0
    return posterior_mm * np.clip(-cos_front, 0.0, 1.0) - anterior_mm * np.clip(cos_front, 0.0, 1.0), cos_front


def shifted_pair_weights_per_vertex(w_upper, w_lower, s_mm, profile, d_mm, apply_mask):
    """EM.shifted_pair_weights with a PER-VERTEX shift (same delta rule, same mass conservation)."""
    wu = np.asarray(w_upper, float).copy(); wl = np.asarray(w_lower, float).copy()
    s = np.asarray(s_mm, float); d = np.asarray(d_mm, float)
    M = wu + wl
    p = np.where(M > 1e-9, wu / np.maximum(M, 1e-9), 1.0)
    p2 = np.clip(p + (profile(s + d) - profile(s)), 0.0, 1.0)
    on = (M > 1e-9) & np.asarray(apply_mask, bool)
    wu[on] = M[on] * p2[on]; wl[on] = M[on] * (1.0 - p2[on])
    return wu, wl


def crossings(s_mm, wl, mask, sel):
    """Station where the mean LowerArm weight first reaches 0.1 / 0.5 / 0.9 in a sector (10 mm bins)."""
    st, lw = [], []
    for b0 in np.arange(100.0, 330.0, 10.0):
        m = mask & sel & (s_mm >= b0) & (s_mm < b0 + 10.0)
        if m.sum() >= 2:
            st.append(b0); lw.append(float(wl[m].mean()))
    lw = np.array(lw)
    return {str(th): (float(st[int(np.argmax(lw >= th))]) if len(lw) and lw.max() >= th else None) for th in (0.1, 0.5, 0.9)}


def main() -> int:
    import bpy
    a = _args()
    out = Path(a["out"]).resolve(); out.mkdir(parents=True, exist_ok=True)
    subject = Path(a["subject"]).resolve()
    mesh_name = a.get("mesh") or "Lord_Z_Base_Body"
    sides = [s for s in (a.get("sides") or "Left,Right").split(",") if s]
    posterior_mm = float(a.get("posterior_mm") or 28.0)
    anterior_mm = float(a.get("anterior_mm") or 12.0)
    capsule_mm = float(a.get("capsule_mm") or 120.0)
    front = {"-y": (0, -1, 0), "+y": (0, 1, 0)}[a.get("front_axis") or "-y"]
    rep = {"schema": "af-limb-elbow-weight-sector/1",
           "inputs": {"subject": {"path": subject.as_posix(), "sha256": _sha(subject)}},
           "parameters": {"posterior_mm": posterior_mm, "anterior_mm": anterior_mm, "capsule_mm": capsule_mm, "front_axis": a.get("front_axis") or "-y", "mesh": mesh_name},
           "refusals": [], "sides": {}}
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    rest_before = {o.name: _evaluated(bpy, o) for o in meshes}
    digest_before = {o.name: _mesh_digest(o) for o in meshes}
    bones_before = _bones(arm)
    M = np.array(arm.matrix_world)
    body = bpy.data.objects[mesh_name]
    names, Wb = _weights(body)
    Wn = Wb.copy()
    Pw = _world_points(body)
    allowed = set()
    for side in sides:
        up, lo, ha = ("%s%s" % (side, n) for n in ("UpperArm", "LowerArm", "Hand"))
        if up not in names or lo not in names:
            rep["refusals"].append("%s: no %s/%s groups on %s" % (side, up, lo, mesh_name)); continue
        allowed |= {up, lo}
        w = lambda v: M[:3, :3] @ np.array(v) + M[:3, 3]                     # noqa: E731
        U, L, H = (w(arm.data.bones[n].head_local) for n in (up, lo, ha))
        ip, il = names.index(up), names.index(lo)
        s_mm, dist = _station(Pw, U, L, H)
        chord_mm = (np.linalg.norm(L - U) + np.linalg.norm(H - L)) * 1000.0
        mask = (dist <= capsule_mm) & (s_mm >= 0.0) & (s_mm <= chord_mm + 20.0)
        wu, wl = Wn[:, ip], Wn[:, il]
        pair = wu + wl
        pU = np.where(pair > 1e-9, wu / np.maximum(pair, 1e-9), 1.0)
        prof = EM.share_profile(s_mm, pU, mask & (pair > 0.5), chord_mm + 12.0)
        d, cos_front = sector_shift(Pw, U, H, front, posterior_mm, anterior_mm)
        before = {"posterior": crossings(s_mm, wl, mask, cos_front < -0.5), "anterior": crossings(s_mm, wl, mask, cos_front > 0.5),
                  "hinge_sides": crossings(s_mm, wl, mask, np.abs(cos_front) <= 0.5)}
        a_u, a_l = shifted_pair_weights_per_vertex(wu, wl, s_mm, prof, d, mask)
        Wn[:, ip], Wn[:, il] = a_u, a_l
        after = {"posterior": crossings(s_mm, a_l, mask, cos_front < -0.5), "anterior": crossings(s_mm, a_l, mask, cos_front > 0.5),
                 "hinge_sides": crossings(s_mm, a_l, mask, np.abs(cos_front) <= 0.5)}
        changed = (np.abs(a_u - wu) > 1e-6) | (np.abs(a_l - wl) > 1e-6)
        if not np.allclose(a_u + a_l, pair, atol=1e-9):
            rep["refusals"].append("%s: pair mass changed" % side)
        rep["sides"][side] = {"bones": {"upper": up, "lower": lo, "hand": ha}, "bone_elbow_station_mm": round(float(np.linalg.norm(L - U) * 1000.0), 2),
                              "chord_mm": round(float(chord_mm), 2), "vertices_reweighted": int(changed.sum()),
                              "lowerarm_weight_crossings_mm": {"before": before, "after": after}}
    for j, gname in enumerate(names):
        col = Wn[:, j]
        if np.array_equal(col, Wb[:, j]):
            continue
        vg = body.vertex_groups[gname]
        for i in np.flatnonzero(col > 1e-6):
            vg.add([int(i)], float(col[i]), "REPLACE")
        z = np.flatnonzero((col <= 1e-6) & (Wb[:, j] > 0))
        if len(z):
            vg.remove([int(i) for i in z])
    changed_groups = sorted({names[j] for j in range(len(names)) if not np.allclose(Wn[:, j], Wb[:, j], atol=1e-6)})
    rep["body_groups_changed"] = changed_groups
    if set(changed_groups) - allowed:
        rep["refusals"].append("groups outside the pairs changed: %s" % sorted(set(changed_groups) - allowed))
    bpy.context.view_layer.update()
    rest_after = {o.name: _evaluated(bpy, o) for o in meshes}
    digest_after = {o.name: _mesh_digest(o) for o in meshes}
    bones_after = _bones(arm)
    moved = sorted(n for n in bones_before if np.abs(bones_before[n][0] - bones_after[n][0]).max() > 1e-9 or np.abs(bones_before[n][1] - bones_after[n][1]).max() > 1e-9)
    worst = {n: float(np.abs(rest_after[n] - rest_before[n]).max()) if len(rest_before[n]) else 0.0 for n in rest_before}
    rep["proofs"] = {"rest_evaluated_max_delta_m": worst,
                     "coordinates_shapekeys_uvs_materials_unchanged": {n: digest_before[n] == digest_after[n] for n in digest_before},
                     "bones_moved": moved}
    if max(worst.values()) > 1e-6:
        rep["refusals"].append("the rest surface moved (worst %.3g m)" % max(worst.values()))
    if not all(rep["proofs"]["coordinates_shapekeys_uvs_materials_unchanged"].values()):
        rep["refusals"].append("coordinates, shape keys, UVs or materials changed")
    if moved:
        rep["refusals"].append("bones moved: %s" % moved)
    if not rep["refusals"]:
        path = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=False)
        rep["output"] = {"path": path.as_posix(), "sha256": _sha(path)}
    (out / "elbow_weight_sector.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"refusals": rep["refusals"], "sides": {s: v["lowerarm_weight_crossings_mm"] for s, v in rep["sides"].items()}}, indent=1))
    return 0 if not rep["refusals"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
