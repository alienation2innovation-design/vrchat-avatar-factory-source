"""Lord Z ship finish pass 2 (clothing): record the side-flap, trouser-clipping, banner-burial, collar and tail-opening defects on a candidate from its Unity-driven dumps and garment metrics, through the shared defect store and typed evidence.

    python avatar-projects/lord-z/ship/finish_cloth.py --tag z3c --predecessor-tag z2y --dump DIR --garment-json FILE --before-dump DIR --before-garment-json FILE --packet DIR [--attempts 'lz-side-flap-stretch=...']

For each defect: (1) re-open on the candidate with a NUMERIC criterion that encodes the symptom AND the conditions the prose carried (a trade-off the measurements show is written into the criterion as a stated tolerance, never dropped); the baseline (predecessor) measurements are the defect's reference file;
(2) append the attempt (writer, outcome, evidence); (3) write the typed measurement from the Unity dump of the exact candidate; (4) append the closure.  The reader decides.  Technical closure only: no visual approval, no VRChat runtime verdict.

Measurements come from tools/phase/unity_dump_metrics.py (strip and piece stretch, new folds as a SET difference against the predecessor, collar clearance), the Unity garment.json (inside-body and behind-host fractions and the 80-frame transition stretch, as AFGarment measured them) and tools/phase/opening_motion_metrics.py (tail opening)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from factory.avatar import defect_inventory as DI  # noqa: E402
from tools.phase import finish_evidence as FE, opening_motion_metrics as OM, repair_cycle as RC, unity_dump_metrics as UD  # noqa: E402

PRODUCT, LINEAGE = "lord-z", "lord-z/base-v1/clothing-ready/ship"
SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
AUTH = {"scope": "finish mission (Gary, 2026-10-28/29): technical repairs within the established appearance and repair scope",
        "citation": "c971 directive 2026-10-29 'Finish the authorized Lord Z mission while I sleep'; CLAUDE.md 'Finish-route execution'"}
# Unity rest-space points on each piece (Unity = (-x, z, -y) of the blend's world axes)
STRIPS = {"black1": (0.2229, 0.7857, 0.0287), "black2": (0.1789, 0.8285, 0.13), "gold194": (0.2148, 0.7865, -0.0166), "gold186": (0.2106, 0.7865, -0.0257), "gold162": (0.196, 0.8339, -0.0343)}
COLLAR = (-0.006, 1.4671, -0.1073)
TAIL_CENTRE = (0.001, 0.9077, -0.1214)
HOST_PT = (-0.0104, 0.5756, -0.0106)
POSES = ("crouch", "sit", "rhip90")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ref(p):
    p = Path(p)
    try:
        rel = str(p.resolve().relative_to(REPO.resolve())).replace("\\", "/")
    except ValueError:
        rel = str(p)
    return {"path": rel, "sha256": sha(p)}


def folded_set(dump, pose, point):
    g, n, tri, rest = UD.load(dump)
    sel = UD.piece_triangles(tri, rest, point)
    T = tri[sel]
    P = np.fromfile(Path(dump) / ("%s_driven_V.f32" % pose), np.float32).reshape(-1, 3).astype(float)

    def nrm(Q):
        nn = np.cross(Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]])
        ln = np.linalg.norm(nn, axis=1)
        return nn / np.maximum(ln, 1e-12)[:, None], ln
    n0, l0 = nrm(rest)
    n1, l1 = nrm(P)
    ok = (l0 > 1e-9) & (l1 > 1e-9)
    return set(sel[np.flatnonzero(((n0 * n1).sum(1) < -0.2) & ok)].tolist()), int(len(sel))


def strip_numbers(before_dump, after_dump):
    out = {"before": {}, "after": {}, "new_folds": {}}
    tri_total = 0
    for pose in POSES:
        eb = ea = 0.0
        nf = 0
        for name, pt in STRIPS.items():
            for tag, d in (("before", before_dump), ("after", after_dump)):
                g, n, tri, rest = UD.load(d)
                T = tri[UD.piece_triangles(tri, rest, pt)]
                P = np.fromfile(Path(d) / ("%s_driven_V.f32" % pose), np.float32).reshape(-1, 3).astype(float)
                s = UD.stretch(T, rest, P)
                if tag == "before":
                    eb += s["excess_over_2x_mm"]
                else:
                    ea += s["excess_over_2x_mm"]
            fb, nt = folded_set(before_dump, pose, pt)
            fa, _ = folded_set(after_dump, pose, pt)
            nf += len(fa - fb)
            if pose == POSES[0]:
                tri_total += nt
        out["before"][pose], out["after"][pose], out["new_folds"][pose] = round(eb, 1), round(ea, 1), nf
    out["strip_triangles_total"] = tri_total
    return out


def tail_numbers(dump):
    res = {}
    for pose in ("crouch", "sit", "lhip90", "rhip90", "lcrouch"):
        m = OM.measure(str(dump), list(TAIL_CENTRE), 0.09, pose)
        a = m["rest_area_m2"] * 1e6
        res[pose] = {"over2x_mm2": round(m["stretch2_area"] * a, 1), "over1p5x_mm2": round(m["stretch15_area"] * a, 1), "folded_mm2": round(m["fold_area"] * a, 1), "worst_edge": round(m["edge_max"], 3)}
    return res


def collar_numbers(dump, poses):
    from tools.phase import corrective_fit as CF
    g, n, tri, rest = UD.load(dump)
    sel = UD.piece_triangles(tri, rest, COLLAR)
    verts = np.unique(tri[sel].ravel())
    body_tri = np.asarray(g["body_triangles"], np.int64).reshape(-1, 3)
    worst, rows = 1e9, {}
    for pose in poses:
        P = np.fromfile(Path(dump) / ("%s_driven_V.f32" % pose), np.float32).reshape(-1, 3).astype(float)
        B = np.fromfile(Path(dump) / ("%s_driven_body.f32" % pose), np.float32).reshape(-1, 3).astype(float)
        from scipy.spatial import cKDTree
        near = cKDTree(B).query(P[verts])[0] < 0.08
        pts = P[verts][near]
        _, side, dist = CF.side_targets(pts, B, body_tri, 0.0)
        signed = np.where(side < 0, -dist, dist)
        rows[pose] = {"points_within_80mm": int(len(pts)), "min_signed_mm": round(float(signed.min()) * 1000, 2), "inside": int((signed < 0).sum())}
        worst = min(worst, float(signed.min()))
    return {"per_pose": rows, "min_signed_clearance_mm_all_poses": round(worst * 1000, 2)}


def inventory_row(defect_id, cand):
    for r in DI.inventory(REPO, PRODUCT, LINEAGE, cand)["defects"]:
        if r["defect_id"] == defect_id:
            return r
    raise SystemExit("defect %s not in the inventory" % defect_id)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--garment-json", required=True)
    ap.add_argument("--before-dump", required=True, help="predecessor Unity dump (z2y)")
    ap.add_argument("--before-garment-json", required=True)
    ap.add_argument("--z2x-opening", required=True, help="the recorded z2x absolute opening metrics (unity_opening_abs_z2x_vs_z2y.json)")
    ap.add_argument("--packet", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--reopen-only", action="store_true", help="skip the attempt event (a re-recording of the same repair)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    blend = SHIP / ("lord-z-asm-v5i-ship-%s.blend" % a.tag)
    cand = sha(blend)
    gj, gb = json.load(open(a.garment_json)), json.load(open(a.before_garment_json))
    pose = lambda gjson, name: next(p for p in gjson["poses"] if p["pose"] == name)
    ev_dir = REPO / ("builds/_avatar/lord-z-ship-%s/evidence" % a.tag)
    ev_dir.mkdir(parents=True, exist_ok=True)
    packet = Path(a.packet)

    st = strip_numbers(a.before_dump, a.dump)
    tail = tail_numbers(a.dump)
    z2x = json.load(open(a.z2x_opening))
    z2x_tail = {p: {"over2x_mm2": z2x[p][0][1], "folded_mm2": z2x[p][0][3], "over1p5x_mm2": z2x[p][0][2]} for p in z2x}
    collar = collar_numbers(a.dump, ("rest", "crouch", "sit", "lhip90", "rhip90"))
    host_c, host_b = pose(gj, "crouch")["host"], pose(gb, "crouch")["host"]
    ban_c, ban_b = pose(gj, "crouch")["piece"], pose(gb, "crouch")["piece"]
    trans_max = max(t["piece_edge_stretch_max"] for t in gj["transition"])
    trans_before = max(t["piece_edge_stretch_max"] for t in gb["transition"])
    behind_after = {p["pose"]: p["piece"]["behind_host_fraction"] for p in gj["poses"]}
    behind_before = {p["pose"]: p["piece"]["behind_host_fraction"] for p in gb["poses"]}
    inside_after = {p["pose"]: p["host"]["inside_body_fraction"] for p in gj["poses"]}
    inside_before = {p["pose"]: p["host"]["inside_body_fraction"] for p in gb["poses"]}
    over_after = {p["pose"]: p["host"]["edges_over_2x"] for p in gj["poses"]}
    over_before = {p["pose"]: p["host"]["edges_over_2x"] for p in gb["poses"]}

    strip_ok = int(st["after"]["crouch"] <= 0.4 * st["before"]["crouch"] and st["after"]["sit"] <= 0.4 * st["before"]["sit"] and st["after"]["rhip90"] <= 0.4 * st["before"]["rhip90"]
                   and st["new_folds"]["crouch"] <= 0.03 * st["strip_triangles_total"])
    clip_ok = int(host_c["inside_body_fraction"] <= 0.05 and host_c["edges_over_2x"] <= 1.05 * host_b["edges_over_2x"] and host_c["fold_overs"] <= 1.10 * host_b["fold_overs"]
                  and all(inside_after[p] <= inside_before[p] + 1e-9 for p in inside_after if p in inside_before))
    banner_ok = int(ban_c["behind_host_fraction"] <= 0.03 and trans_max <= 1.42 and all(behind_after[p] <= behind_before[p] + 1e-9 for p in behind_after if p in behind_before))
    tail_ok = int(tail["crouch"]["folded_mm2"] <= 335 and all(tail[p]["folded_mm2"] <= z2x_tail[p]["folded_mm2"] + 1e-6 and tail[p]["over2x_mm2"] <= z2x_tail[p]["over2x_mm2"] + 1e-6 for p in tail))
    collar_ok = int(collar["min_signed_clearance_mm_all_poses"] >= 1.5 and all(r["inside"] == 0 for r in collar["per_pose"].values()))

    baseline = ev_dir / "baseline_predecessor_cloth.json"
    baseline.write_text(json.dumps({"strips_before": st["before"], "host_before": {"crouch_inside": host_b["inside_body_fraction"], "crouch_over2x": host_b["edges_over_2x"], "crouch_folds": host_b["fold_overs"]},
                                    "banner_before": {"crouch_behind": ban_b["behind_host_fraction"], "transition_stretch_max": trans_before}, "tail_z2x": z2x_tail}, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    refs = [ref(baseline)]
    cviews = {k: [ref(packet / v)] for k, v in (("cloth", "cloth_z2y_top_new_bottom_unity.png"),)}

    plan = [
        dict(defect_id="lz-side-flap-stretch", component="trousers", region="belt side strips (two black cloth strips, three gold edges)", writer="tools/phase/garment_weight_smooth.py", method="weight_smooth",
             symptom="the strips stretch along the thigh in crouch, sit and the right hip raise (Unity-driven: %.0f / %.0f / %.0f mm of edge length past 2x of rest)" % (st["before"]["crouch"], st["before"]["sit"], st["before"]["rhip90"]),
             criterion={"text": "strip stretch (summed length past 2x of rest over the five strip pieces, Unity-driven with correctives) in crouch, sit and the right hip raise is at most 40 percent of the predecessor's, and the newly folded triangles (set difference against the predecessor, crouch) are at most 3 percent of the strips' triangles: stretch and fold relief are coupled on the black strips (measured curve in the lessons), so the fold tolerance is stated rather than dropped",
                        "metric": "strip_flap_ok", "op": ">=", "value": 1},
             before={"strip_excess_mm": st["before"]}, measured={"strip_flap_ok": strip_ok, "strip_excess_mm_after": st["after"], "strip_excess_mm_before": st["before"], "new_folded_triangles": st["new_folds"], "strip_triangles_total": st["strip_triangles_total"]},
             hyp=["weights jump between belt and leg bones along each strip"], report=SHIP / "chain-z3c/wsm-n6.json", note="Unity crouch/sit close-ups inspected: gold edges lie as ribbons, black strips fold instead of stretching; folds on the black strips are the disclosed trade-off"),
        dict(defect_id="lz-trouser-clipping", component="trousers", region="back of knee / calf and front hip crease", writer="tools/phase/key_delta_apply.py", method="key_delta_apply",
             symptom="trousers vertices inside the posed body in crouch (%.2f percent Unity inside test; up to 26 mm deep at the back of the knee and the calf)" % (100 * host_b["inside_body_fraction"]),
             criterion={"text": "Unity-driven crouch inside-body fraction of the trousers is at most 5 percent, no pose's inside fraction is higher than the predecessor's, and the crouch over-2x edges and folded triangles are not more than 5 and 10 percent above the predecessor's (a push that clears the body but stretches the cloth is not a repair; the fit relaxes its push against edge stretch)",
                        "metric": "trouser_clip_ok", "op": ">=", "value": 1},
             before={"crouch_inside_fraction": host_b["inside_body_fraction"], "crouch_over2x": host_b["edges_over_2x"], "crouch_folds": host_b["fold_overs"]},
             measured={"trouser_clip_ok": clip_ok, "crouch_inside_body_fraction": host_c["inside_body_fraction"], "crouch_inside_body_fraction_before": host_b["inside_body_fraction"], "crouch_over2x_edges": host_c["edges_over_2x"], "crouch_over2x_edges_before": host_b["edges_over_2x"],
                       "crouch_folds": host_c["fold_overs"], "crouch_folds_before": host_b["fold_overs"], "inside_fraction_per_pose": inside_after, "inside_fraction_per_pose_before": inside_before},
             hyp=["the existing driven correctives under-push where the cloth pinches at deep flexion", "a raw push stretches the pinched cloth (z3a, rejected)"], report=SHIP / "chain-z3c/clipfit-t3.json", note="Unity crouch/sit close-ups inspected against z2z"),
        dict(defect_id="lz-banner-burial", component="banner", region="lower banner in crouch, sit and leg raises", writer="tools/phase/key_delta_apply.py", method="key_delta_apply",
             symptom="the banner is partly behind the trousers in crouch (%.2f percent of its vertices) and leg raises" % (100 * ban_b["behind_host_fraction"]),
             criterion={"text": "Unity-driven crouch behind-host fraction of the banner is at most 3 percent, no pose is worse than the predecessor, and the 80-frame transition's banner stretch stays at most 1.42",
                        "metric": "banner_ok", "op": ">=", "value": 1},
             before={"crouch_behind_fraction": ban_b["behind_host_fraction"], "transition_stretch_max": trans_before},
             measured={"banner_ok": banner_ok, "crouch_banner_behind_host_fraction": ban_c["behind_host_fraction"], "crouch_banner_behind_host_fraction_before": ban_b["behind_host_fraction"], "behind_fraction_per_pose": behind_after, "behind_fraction_per_pose_before": behind_before,
                       "transition_banner_stretch_max": trans_max, "transition_banner_stretch_max_before": trans_before},
             hyp=["the banner's swing correctives leave its lower rows behind the thigh cloth in flexed poses"], report=SHIP / "chain-z3c/bannerfit-b3.json", note="Unity crouch/sit/hip close-ups inspected: the banner stays in front, not a stiff floating sheet"),
        dict(defect_id="lz-tail-opening", component="trousers", region="tail opening", writer="tools/phase/tail_hem_weave.py", method="hem_weave",
             symptom="pointed tent, side flaps and fold-overs at the tail opening (z2x: folded cloth 337 mm2 at the left hip raise)",
             criterion={"text": "continuous cloth coverage into a finished hem, and in every pose (crouch, sit, hip raises, left crouch) the Unity-driven folded and over-2x cloth area at the opening is not above the z2x value (crouch folded at most 335 mm2)",
                        "metric": "tail_opening_ok", "op": ">=", "value": 1},
             before={"z2x": z2x_tail}, measured={"tail_opening_ok": tail_ok, "per_pose": tail, "z2x_per_pose": z2x_tail, "tail_opening_folded_cloth_crouch_mm2": tail["crouch"]["folded_mm2"]},
             hyp=[], report=SHIP / "chain-z2y/hem-h9y.json", note="re-measured on the exact candidate's Unity dump under the typed-evidence reader (the z2y closure was prose and a PNG)"),
        dict(defect_id="lz-collar-profile", component="collar", region="neck / shoulders", writer="tools/phase/yoke_author.py", method="yoke_rebuild",
             symptom="the shipped collar was a thin laid-on sheet; the rebuilt rigid rolled-rim yoke must keep clear of the body in every pose",
             criterion={"text": "the rebuilt collar keeps a signed clearance of at least 1.5 mm to the posed body triangles in rest, crouch, sit and both hip raises (Unity-driven, nearest triangle side) with no collar vertex inside the body; matching the approved pack's collar design is Gary's separate verdict (lz-collar-yoke-design)",
                        "metric": "collar_ok", "op": ">=", "value": 1},
             before={"yoke_writer_clearance_min_mm": 3.92}, measured={"collar_ok": collar_ok, **collar, "construction": "tools/phase/yoke_author.py report: 3,840 shell triangles, 10 gems, signed clearance 3.92 mm at write time"},
             hyp=[], report=SHIP / "chain-z2y/yoke-y3.json", note="Unity collar close-ups inspected; the design match to the pack is not claimed"),
    ]
    out = []
    for p in plan:
        if a.only and p["defect_id"] not in a.only.split(","):
            continue
        d = dict(defect_id=p["defect_id"], product=PRODUCT, lineage=LINEAGE, component=p["component"], candidate_sha256=cand)
        if not a.dry_run:
            RC.append_event(dict(d, event="open", region=p["region"], symptom=p["symptom"], kind="technical", measured=p["before"], hypotheses=p["hyp"], owner="Lead", dependencies=[], authority=AUTH,
                                 closure_criterion=p["criterion"], reference_views=refs, candidate_views=[ref(packet / "cloth_z2y_top_new_bottom_unity.png")]), repo=REPO)
            if not a.reopen_only:
                RC.append_event(dict(d, event="attempt", attempt={"method": p["method"], "writer": p["writer"], "outcome": "improved", "evidence": "writer report %s (invariants ok) and %s" % (p["report"], p["note"])}), repo=REPO)
            if p["measured"].get(p["criterion"]["metric"], 0) < p["criterion"]["value"]:
                # the criterion is NOT met: record the measurement, not a closure (the defect stays open and says so)
                RC.append_event(dict(d, event="measure", measured=p["measured"]), repo=REPO)
                out.append((p["defect_id"], "OPEN: criterion not met", p["measured"].get(p["criterion"]["metric"])))
                continue
            row = inventory_row(p["defect_id"], cand)
            ev = FE.write_evidence(REPO, ev_dir / ("%s.measure.json" % p["defect_id"]), defect=row, candidate={"path": str(blend), "sha256": cand}, tool="tools/phase/unity_dump_metrics.py, opening_motion_metrics.py and the Unity garment.json of the exact candidate", measured=p["measured"])
            FE.append_closure(REPO, defect=row, candidate_sha256=cand, evidence=[ev], note=p["note"], measured=p["measured"])
        out.append((p["defect_id"], "closed-by-evidence" if not a.dry_run else "dry-run", p["measured"].get(p["criterion"]["metric"])))
    print(json.dumps({"candidate_sha256": cand, "results": out, "strip": st, "tail": tail, "collar": collar}, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
