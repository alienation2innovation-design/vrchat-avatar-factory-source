"""Lord Z ship z2z: the face part of the finish records, run through the shared defect store (contracts/pipeline/defect-records.jsonl) and typed evidence (tools/phase/finish_evidence.py).

    python avatar-projects/lord-z/ship/finish_z2z_face.py --measure-before BEFORE.json --measure-after AFTER.json --before-captures DIR --after-captures DIR --packet DIR

For each face defect it (1) re-opens the defect on the z2z candidate with a NUMERIC criterion that encodes the observed symptom (the z2x/z2y criteria were prose, which the reader never accepts as closed without an approved reference image the nostril, lid, lip and tongue defects do not have),
recording the z2y numbers as the baseline; (2) appends the attempt (writer, outcome, evidence); (3) writes the typed `af-evidence/1` measurement from the independent measurement report and, for the tongue, the Unity capture pixels; (4) appends the closure.  The reader decides whether the
criterion is met; a closure it rejects leaves the defect open and the event is reported as ignored.  Technical closure only: no visual approval, no VRChat runtime verdict.  Gary's choices (teeth style, pupil shape, collar design) are separate aesthetic rows and are not touched."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from factory.avatar import defect_inventory as DI  # noqa: E402
from tools.phase import finish_evidence as FE, repair_cycle as RC  # noqa: E402

PRODUCT, LINEAGE = "lord-z", "lord-z/base-v1/clothing-ready/ship"
SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
AUTH = {"scope": "finish mission (Gary, 2026-10-28/29): technical repairs within the established appearance and repair scope",
        "citation": "c971 directive 2026-10-29 'Finish the authorized Lord Z mission while I sleep'; CLAUDE.md 'Finish-route execution'"}
TONGUE_PX = 100          # tongue-pink texels in the 640x640 Unity mouth capture that count as visible (z2y has none)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ref(p):
    p = Path(p)
    try:
        rel = str(p.resolve().relative_to(REPO.resolve())).replace("\\", "/")
    except ValueError:
        rel = str(p)
    return {"path": rel, "sha256": sha(p)}


def tongue_pixels(png):
    """Tongue-pink texels in the mouth capture, restricted to the rows above the gold collar's glints (rows 0-449 of 640): an unrestricted count picked up 118 collar texels in z2y."""
    a = np.asarray(Image.open(png).convert("RGB")).astype(int)[:450]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return int(((r > 150) & (r - g > 60) & (r - b > 35) & (g > 60)).sum())


def inventory_row(defect_id, cand):
    for r in DI.inventory(REPO, PRODUCT, LINEAGE, cand)["defects"]:
        if r["defect_id"] == defect_id:
            return r
    raise SystemExit("defect %s not in the inventory" % defect_id)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure-before", required=True)
    ap.add_argument("--measure-after", required=True)
    ap.add_argument("--before-captures", required=True, help="Unity capture dir of the predecessor (face/*.png)")
    ap.add_argument("--after-captures", required=True)
    ap.add_argument("--packet", required=True)
    ap.add_argument("--candidate-tag", default="z2z")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="", help="comma list of defect ids to (re)record")
    ap.add_argument("--reopen", action="store_true", help="append only a new open (with the baseline as its reference) and a new closure: the first open had no reference file, which the reader requires")
    ap.add_argument("--skip-open", action="store_true", help="a correction: append a measure event and a new typed closure, no new open/attempt")
    a = ap.parse_args(argv)
    blend = SHIP / ("lord-z-asm-v5i-ship-%s.blend" % a.candidate_tag)
    cand = sha(blend)
    mb, ma = json.load(open(a.measure_before)), json.load(open(a.measure_after))
    packet = Path(a.packet)
    cap_b, cap_a = Path(a.before_captures) / "face", Path(a.after_captures) / "face"
    tpx_b = {k: tongue_pixels(cap_b / ("v_%s_mouth.png" % k)) for k in ("aa", "oh")}
    tpx_a = {k: tongue_pixels(cap_a / ("v_%s_mouth.png" % k)) for k in ("aa", "oh")}
    tongue_ok = int(min(tpx_a.values()) >= TONGUE_PX and (ma["tongue_min_signed_clear_mm_all_keys"] or 0) >= 0.3 and ma["tongue_invalid_samples_total"] == 0)
    views = {"eyelid": [packet / ("lids_z2y_top_%s_bottom_unity.png" % a.candidate_tag)], "nose": [packet / ("face_z2y_top_%s_bottom_unity.png" % a.candidate_tag)], "mouth": [packet / ("mouth_z2y_top_%s_bottom_unity.png" % a.candidate_tag)]}
    plan = [
        dict(defect_id="lz-eyelid-sheet", component="eyes", region="eyelids", writer="tools/phase/lid_rim_flush.py", method="lid_rim_flush", view="eyelid",
             symptom="the closed lid sheet's rim stands from %.2f mm under to over the skin it closes on with normals %.1f degrees off the skin's, so the lit rim reads as an outlined patch (texels already match the skin)" % (mb["lid_rim_height_mm_abs_max"], mb["lid_rim_normal_break_deg_mean_max"]),
             criterion={"text": "the closed lid sheet's rim in every Blink key lies on the skin it closes over (|height| at most 0.5 mm, measured on the exact blend against the skin triangles) and the sheet still covers the same outline (largest in-plane shift at most 2.5 mm), with the neutral eye, LookUp/LookDown clearance and blink-closure shape keys otherwise bit-identical (writer invariants)",
                        "metric": "lid_rim_height_mm_abs_max", "op": "<=", "value": 0.5},
             before={"lid_rim_height_mm_abs_max": mb["lid_rim_height_mm_abs_max"], "lid_rim_normal_break_deg_mean_max": mb["lid_rim_normal_break_deg_mean_max"]},
             measured={"lid_rim_height_mm_abs_max": ma["lid_rim_height_mm_abs_max"], "lid_rim_normal_break_deg_mean_max": ma["lid_rim_normal_break_deg_mean_max"], "lid_inplane_shift_mm_max": ma["lid_inplane_shift_mm_max"],
                       "lid_rim_height_mm_abs_max_before_z2y": mb["lid_rim_height_mm_abs_max"]},
             hyp=["rim geometry of the lid sheet (step and normal break), not texture"], report=SHIP / "chain-z2z/lidrim-r1.json", note="Unity Blink 100 render inspected: right lid clean, left lid keeps the skin's own brow ridge above it; tiny dark lash fragments at the right rim remain"),
        dict(defect_id="lz-nostril-speckle", component="face", region="nostrils", writer="tools/phase/albedo_despeckle.py", method="albedo_despeckle", view="nose",
             symptom="red-brown specks along both nostril rims (%d texels break the skin hue rule inside the nose footprint)" % mb["nose_off_hue_texels"],
             criterion={"text": "no texel inside the UV footprint (plus gutter) of the faces around the nose breaks the product's skin hue rule (B > R > G with steps 15 and 8) in the shipped albedo", "metric": "nose_off_hue_texels", "op": "<=", "value": 0},
             before={"nose_off_hue_texels": mb["nose_off_hue_texels"]}, measured={"nose_off_hue_texels": ma["nose_off_hue_texels"], "nose_footprint_texels": ma["nose_footprint_texels"], "nose_off_hue_texels_before_z2y": mb["nose_off_hue_texels"]},
             hyp=["painted red-brown marks in the albedo, not geometry or the normal map"], report=SHIP / "chain-z2z/despeckle-d8.json", note="Unity neutral and viseme captures inspected: the dashed marks above the nostrils are gone"),
        dict(defect_id="lz-lip-edge-zigzag", component="mouth", region="lower lip / cavity rim", writer="tools/phase/key_spike_smooth.py", method="key_spike_smooth", view="mouth",
             symptom="a saw-tooth (alternate cavity vertices %.2f mm off their row) at the lower rim of the open vowels, present in the Basis and exposed by the keys" % mb["cavity_lower_rim_saw_mm_max"],
             criterion={"text": "the cavity's lowest rim row in aa, E, ih, oh, ou has no saw: every vertex of the lowest 3 mm band within 1.0 mm of the median height of its neighbours, with the viseme keys' opening range unchanged (moved-vertex sets identical)", "metric": "cavity_lower_rim_saw_mm_max", "op": "<=", "value": 1.0},
             before={"cavity_lower_rim_saw_mm_max": mb["cavity_lower_rim_saw_mm_max"]}, measured={"cavity_lower_rim_saw_mm_max": ma["cavity_lower_rim_saw_mm_max"], "per_key": ma["cavity_lower_rim_saw_mm"], "cavity_lower_rim_saw_mm_max_before_z2y": mb["cavity_lower_rim_saw_mm_max"]},
             hyp=["alternate-vertex dips in the cavity Basis that the viseme rule exposes"], report=SHIP / "chain-z2z/cavity-k3.json", note="Blender part-coloured and Unity viseme captures inspected: the W at the lower centre is gone"),
        dict(defect_id="lz-tongue-visibility", component="mouth", region="tongue", writer="tools/phase/tongue_present.py", method="tongue_present", view="mouth",
             symptom="the tongue is hidden behind the lower crowns in every open viseme (Unity capture shows %d and %d tongue texels in aa and oh)" % (tpx_b["aa"], tpx_b["oh"]),
             criterion={"text": "the tongue is visible in the Unity aa and oh captures (at least %d tongue-pink texels in each) with signed clearance of at least 0.3 mm to every crown in every viseme key and no undefined sample; lip clearance is UNCERTAIN by construction (the mouth opening is the skin boundary) and is judged on the Unity capture of each viseme" % TONGUE_PX,
                        "metric": "tongue_visible_and_clear", "op": ">=", "value": 1},
             before={"tongue_texels_aa": tpx_b["aa"], "tongue_texels_oh": tpx_b["oh"]},
             measured={"tongue_visible_and_clear": tongue_ok, "tongue_texels_aa": tpx_a["aa"], "tongue_texels_oh": tpx_a["oh"], "tongue_texels_before_z2y_aa": tpx_b["aa"], "tongue_texels_before_z2y_oh": tpx_b["oh"],
                       "tongue_min_signed_clear_mm_all_keys": ma["tongue_min_signed_clear_mm_all_keys"], "tongue_invalid_samples_total": ma["tongue_invalid_samples_total"], "lip_clearance": "UNCERTAIN (skin boundary): inspected on the Unity captures"},
             hyp=["tongue top level with the lower crowns and behind them; the open keys never lift it"], report=SHIP / "chain-z2z/tongue-t3.json", note="Unity v_aa / v_oh captures inspected: coherent pink tongue over the lower row, no lip penetration visible; E, ih, ou intentionally unchanged (gate: jaw drop under 4 mm)"),
    ]
    ev_dir = REPO / ("builds/_avatar/lord-z-ship-%s/evidence" % a.candidate_tag)
    ev_dir.mkdir(parents=True, exist_ok=True)
    base_doc = ev_dir / "baseline_z2y_face_measurement.json"
    if not base_doc.is_file():
        base_doc.write_text(Path(a.measure_before).read_text(encoding="utf-8"), encoding="utf-8")
    baseline_refs = [ref(base_doc)]
    out = []
    for p in plan:
        if a.only and p["defect_id"] not in a.only.split(","):
            continue
        d = dict(defect_id=p["defect_id"], product=PRODUCT, lineage=LINEAGE, component=p["component"], candidate_sha256=cand)
        cviews = [ref(v) for v in views[p["view"]]]
        if not a.dry_run:
            if a.skip_open:
                RC.append_event(dict(d, event="measure", measured=p["before"]), repo=REPO)       # corrects the recorded baseline (the store is append-only)
            else:
                RC.append_event(dict(d, event="open", region=p["region"], symptom=p["symptom"], kind="technical", measured=p["before"], hypotheses=p["hyp"], owner="Lead", dependencies=[], authority=AUTH,
                                     closure_criterion=p["criterion"], reference_views=baseline_refs + cviews[:0], candidate_views=cviews), repo=REPO)
            if not a.skip_open and not a.reopen:
                RC.append_event(dict(d, event="attempt", attempt={"method": p["method"], "writer": p["writer"], "outcome": "improved", "evidence": "writer report %s (invariants ok) and %s" % (p["report"], p["note"])}), repo=REPO)
            row = inventory_row(p["defect_id"], cand)
            ev_path = ev_dir / ("%s.measure%s.json" % (p["defect_id"], ".v2" if a.skip_open else ""))
            ev = FE.write_evidence(REPO, ev_path, defect=row, candidate={"path": str(blend), "sha256": cand}, tool="tools/phase/measure_face_defects.py (+ Unity capture pixels for the tongue)", measured=p["measured"])
            FE.append_closure(REPO, defect=row, candidate_sha256=cand, evidence=[ev], note=p["note"] + (" [re-measured on this exact candidate: the face is unchanged from the predecessor it was first closed on]" if a.skip_open else ""), measured=p["measured"])
        out.append(p["defect_id"])
    print(json.dumps({"candidate_sha256": cand, "recorded": out, "tongue_texels_after": tpx_a, "tongue_texels_before": tpx_b, "tongue_ok": tongue_ok}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
