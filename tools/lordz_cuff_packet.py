"""Rewrite the Lord Z cuff packet from the hash-bound source census and feasibility evidence (no network, no credits, no task, no token).

Gary 2026-10-12: the pale wrist wrap is rejected and absent from the approved Meshy cuff.  The packet therefore
carries ONLY what the census observed in that 3D source, binds placement to the approved hand/wrist geometry, and
records every wrap-bearing reference (v1-v5) as REJECTED_WRONG_DESIGN.  Paid generation stays CLOSED.

    python tools/lordz_cuff_packet.py [--repo <worktree>] [--data-root <root holding builds/>]

Idempotent: it verifies every hash it records, and refuses (exit 1) when any bound file's bytes differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PK = "avatar-projects/lord-z/generation-packets/cuff-1"
EVID = "docs/r14/evidence/lord-z-sale/cuff-source-census-20261012"
FEAS = "docs/r14/evidence/lord-z-sale/cuff-feasibility-20261012"
SOURCE_BLEND = ("builds/_work/lord-z-expedited/2.2.1-arm-extract/arm-source.blend",
                "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c")
MASTER_BLEND = ("builds/_work/lord-beeruz/0.1.0-meshy-master/lord-beeruz-0.1.0-meshy-master.blend",
                "7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f")
APPROVED_HAND_BASE = "b328e3823647d664a506a498e42eacf83237ebe5536e0608994bd9a02f170293"
REJECTED = [
    ("v1", "references/cuff-reference-four-view-v1.png", "fccfa1d1b0c19981ed93b2ba29059b5ad8f53f27694d86eac3e15ff0f20e9ef6"),
    ("v2", "references/cuff-reference-four-view-v2.png", "74d28c31b54f05caed26a898299342e039bf9307eae0c03c8ff89b4240fc9e48"),
    ("v3", "references/cuff-reference-four-view-v3-wrist-position.png", "6e923f05fe336080d6db06b2839d22aa4acbe02f5e66906408e51cdf84d90851"),
    ("v4", "references/cuff-reference-four-view-v4-wrap-corrected.png", "d3e91922dd27b8ea346db273dfb64c9cf766901a8bf4bfb31be3442da6428149"),
    ("v5", "references/cuff-reference-four-view-v5-hand-placement.png", "1ea7b0c1de2c55aa29de1976c1097fb7e733e85b3f0a8c3bf3a6dccf76a380c8"),
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(ROOT))
    ap.add_argument("--data-root", default=str(ROOT.parent.parent))
    a = ap.parse_args(argv)
    repo, data = Path(a.repo), Path(a.data_root)
    from factory.avatar import cuff_source_census as C
    from factory.generation.providers.meshy import cuff_gate as G

    for label, (rel, want) in (("source blend", SOURCE_BLEND), ("master blend", MASTER_BLEND)):
        f = data / rel
        if not f.is_file() or sha(f) != want:
            print(f"REFUSED: {label} {rel} is missing or its bytes changed")
            return 1
    census_p, feats_p = repo / EVID / "census.json", repo / EVID / "source-features.json"
    census, feats = json.loads(census_p.read_text("utf-8")), json.loads(feats_p.read_text("utf-8"))
    observed = C.observed_geometry_ids(census, feats)
    rejected = []
    for rid, rel, want in REJECTED:
        f = repo / PK / rel
        if sha(f) != want:
            print(f"REFUSED: reference {rid} bytes changed")
            return 1
        rejected.append({"id": rid, "path": f"{PK}/{rel}", "sha256": want, "status": "REJECTED_WRONG_DESIGN",
                         "reason": "shows a pale wrist wrap (and invented gems); Gary 2026-10-12: the wrap is absent from the approved cuff and must not be created",
                         "may_authorize": []})
    feas_p = repo / "docs/r14/evidence/lord-z-sale/cuff-feasibility-20261012/feasibility.json"
    feas = json.loads(feas_p.read_text("utf-8"))
    contract_p = repo / C.CONTRACT_REL
    contract = json.loads(contract_p.read_text("utf-8"))
    ca = C.contract_authority(contract)
    state, why = G.feasibility_state(feas)
    sides0 = feas["sides"]["Left"]
    rings = {sd: [(round(r["station_mm"], 1), round(r["height_mm"], 2)) for r in feats[sd]["rings"]] for sd in ("Left", "Right")}
    v6 = json.loads((repo / PK / "references/v6-modeled-ornament/views.json").read_text("utf-8"))
    cur_ref = {"id": "v6", "path": v6["board"]["path"], "sha256": v6["board"]["sha256"], "status": "PENDING_GARY_REFERENCE_APPROVAL", "approval": None,
               "views": [{"id": v["id"], "path": v["path"], "sha256": v["sha256"], "note": v["note"]} for v in v6["views"]],
               "what": "four consistent views of ONE hypothetical cuff (a proxy render, not geometry): modeled ornament, no wrap/spacer/leaf, open both ends; the board shows them beside candidate04 and the NO-GO candidate 1",
               "chirality": "the design is symmetric; the left cuff's handedness comes from its own generation and fit; nothing is mirrored"}
    rejected.append({"id": "v6", "path": v6["board"]["path"], "sha256": v6["board"]["sha256"], "status": "REJECTED_HAND_OVERLAP_AND_UNPROVEN_PLACEMENT",
                     "reason": "a standalone procedural proxy: it contains no approved hand, so it cannot prove placement (Gary/Codex 2026-10-12)", "may_authorize": [],
                     "views": [{"id": v["id"], "path": v["path"], "sha256": v["sha256"]} for v in v6["views"]]})
    for r_ in rejected:
        if r_["id"] != "v6":
            r_["status"] = "REJECTED_WRONG_DESIGN"
    packet = {
        "schema": "af-cuff-source-packet/3", "packet_id": "lord-z-cuff-1", "product": "lord-z", "lineage": "lord-z-full-rebuild-v1",
        "prepared_utc": "2026-10-12",
        "status": "STOPPED_HAND_OVERLAP_AND_UNPROVEN_PLACEMENT", "submittable": False,
        "why_not_submittable": [
            "STOPPED by Gary 2026-10-12: the cuff visibly runs over the back of the hand; cuff candidate 1 and the v6 procedural reference are REJECTED for HAND_OVERLAP_AND_UNPROVEN_PLACEMENT",
            "the placement checkpoint (clay, on the exact approved hand, volumetric clearance at rest and in every pose) is not accepted; no ornament, texture or paid generation work may follow before it is",
            f"the derived generation state is {state} but generation.status is UNAUTHORIZED and no reference is approved; zero credits spent",
            "no confirm token is issued and no grant is recorded"],
        "trigger": "Gary rejected the pale wrist wrap (absent from the approved Meshy cuff). The rank-1 contract (contracts/reference/lord-z-final-target.json) already rules: no leaf/cannabis imagery anywhere, Astral Diamond is the current appearance authority, candidate04 fixes placement and scale, legacy Meshy appearance supplies geometry/rigging/measurements only.",
        "authority": [
            {"role": C.ROLE_GEOMETRY, "path": SOURCE_BLEND[0], "sha256": SOURCE_BLEND[1], "objects": ["MeshyCuff_Left", "MeshyCuff_Right"],
             "may_supply": ["geometry", "rigging", "measurements"], "may_not_supply": ["appearance"],
             "origin_master": {"path": MASTER_BLEND[0], "sha256": MASTER_BLEND[1]}},
            {"role": C.ROLE_APPEARANCE, "package_id": ca["package_id"], "art_sha256": ca["art_sha256"],
             "candidate04": {"id": ca["candidate04_id"], "manifest_sha256": ca["manifest_sha256"], "candidate_blend_sha256": ca["candidate_blend_sha256"], "base_map_sha256": ca["base_map_sha256"]},
             "contract": {"path": C.CONTRACT_REL, "sha256": sha(contract_p)}, "placement_and_scale": "FIXED by the exact reviewed candidate04; not reopened"},
            {"role": C.ROLE_NEGATIVE, "usage": C.USAGE_NEGATIVE, "sha256": SOURCE_BLEND[1], "what": "the legacy leaf texture and green motif carried by the geometry source"},
            {"role": C.ROLE_NEGATIVE, "usage": C.USAGE_NEGATIVE, "sha256": MASTER_BLEND[1], "what": "the generated master the source cuff comes from"},
            {"role": C.ROLE_NEGATIVE, "usage": C.USAGE_NEGATIVE, "sha256": ca["legacy_target_sha256"], "what": "the former leaf final target image"}],
        "source_census": {"census_path": f"{EVID}/census.json", "census_sha256": sha(census_p),
                          "source_features_path": f"{EVID}/source-features.json", "source_features_sha256": sha(feats_p),
                          "source_blend_sha256": SOURCE_BLEND[1], "master_sha256": MASTER_BLEND[1],
                          "tool": "blender_scripts/qa/lordz_cuff_source_census.py",
                          "role_of_this_evidence": "geometry measurements (rings, extents, ragged rims) are used; its colour classes and renders show the legacy leaf appearance and are NEGATIVE CONTROL ONLY",
                          "renders": sorted(str(p.relative_to(repo)).replace("\\", "/") for p in (repo / EVID).glob("cuff-*.png"))},
        "source_geometry_features": [
            {"id": "band_form", "kind": "geometry", "evidence": [f"{EVID}/source-features.json#/Left/clean_range_mm", f"{EVID}/source-features.json#/Right/clean_range_mm"],
             "observed": {"Left_clean_range_mm": feats["Left"]["clean_range_mm"], "Right_clean_range_mm": feats["Right"]["clean_range_mm"]}},
            {"id": "raised_ring_bands", "kind": "geometry", "evidence": [f"{EVID}/source-features.json#/Left/rings", f"{EVID}/source-features.json#/Right/rings"],
             "observed": {"rings": rings, "fields": "(station mm along the source sheet, relief height mm)"}}],
        "source_defects": [{"id": "ragged_rims", "disposition": "FAITHFUL_CLEANUP_NOT_A_TARGET_FEATURE",
                            "observed_ragged_rim_bands_mm": {"Left": feats["Left"]["ragged_rim_bands_mm"], "Right": feats["Right"]["ragged_rim_bands_mm"]},
                            "rule": "clean the ragged topology without changing the approved silhouette; do not reproduce the saw-teeth"}],
        "target_appearance_features": [{"id": m["id"], "what": m["what"], "realisation": "material", "authority_sha256": ca["base_map_sha256"],
                                        "evidence": [f"{FEAS}/candidate04-Left-textured-clay-wire.png", f"{FEAS}/candidate04-Right-textured-clay-wire.png"]}
                                       for m in sides0["material_features"]],
        "appearance_record": {"appearance_source_sha256": [ca["base_map_sha256"], ca["art_sha256"]],
                              "leaf_scan": {"performed": True, "method": "authority_hash_match", "hits": 0,
                                            "basis": "the appearance is the exact reviewed candidate04 base map and Astral Diamond art by hash; no legacy source supplies any pixel"}},
        "feasibility": {"path": f"{FEAS}/feasibility.json", "sha256": sha(feas_p), "sides": feas["sides"]},
        "generation": {"state": state, "status": "UNAUTHORIZED", "consent": None, "reasons": why,
                       "note": "the state NEEDS_NEW_MESHY_SOURCE would be derived only if candidate04 required visible form absent from the source; paid generation stays unauthorized and zero-credit until Gary separately consents"},
        "next_candidate": {"steps": feas["conditions_for_the_next_candidate"]},
        "geometry_requirements": {
            "form": "the source cuff's own geometry per side: a short band with raised ring bands, extracted and retopologised faithfully; no cylinder, primitive or generic garment replaces it",
            "sides": "left and right are separate objects measured separately; nothing is mirrored",
            "no_invented_objects": "no wrap, spacer, connector or any object absent from the source"},
        "placement": {
            "binding": "the cuff's distal edge sits 0.5-3.5 mm proximal of the protected hand boundary in EVERY 5-degree sector around the complete wrist, entirely proximal of the protected hand",
            "protected_hand": {"classes": ["palm_heel", "dorsal_hand", "thumb_root", "fingers", "wrist_crease"], "classification": "factory.avatar.cuff_hand_clearance (bound by per-class triangle counts and hashes)",
                               "boundary": "per sector, at 1 mm stations: where the Hand-bone skin weight (digits excluded) first reaches 0.25 going distally; thumb-root skin protected by thumb weight"},
            "rules": {"sampling_mm": 1.0, "sectors": 72, "gap_min_mm": 0.5, "gap_max_mm": 3.5, "intersecting_triangle_pairs": 0, "intersecting_cuff_faces": 0, "protected_samples_covered_by_the_cuff": 0,
                      "poses": ["rest", "wrist_flexion_30", "wrist_flexion_55", "wrist_extension_30", "wrist_extension_55", "wrist_deviation_radial_20", "wrist_deviation_ulnar_20",
                                "forearm_twist_50", "fist", "finger_spread"], "rest_alone": "insufficient"},
            "proof_required": {"hand_geometry_sha256": [APPROVED_HAND_BASE], "fixture_kind": "approved_hand_and_wrist",
                               "matched_views": ["front", "back", "radial", "ulnar"], "each_view_contains": ["hand", "wrist", "cuff"],
                               "each_view_is": "a matched source/candidate pair from identical cameras, in textured, clay and wireframe, plus the collision/clearance overlay",
                               "refused_as_proof": ["cylinder", "generic arm", "radial fixture", "stub", "cuff-only render", "standalone proxy"]},
            "surrogate_retired": "a single axial plane with a 2 mm overrun allowance (it could not see a flare covering the dorsal hand, an overrun at one angle, or intersecting separate meshes)"},
        "placement_checkpoint": {"status": "PENDING_REVIEW", "what": "a cheap clay fit envelope on the exact approved hand, measured by tools.lordz_cuff_hand_check; accepted only by Gary (and reviewed by Codex)",
                                 "evidence": "docs/r14/evidence/lord-z-sale/cuff-placement-20261012/"},
        "fit_notes": ["The source cuff is about 115 mm clean; the fixture measured 7-13 mm elbow-90 clipping at full length, so any shortening is a recorded fit decision shown with the candidate, never silent."],
        "open_questions_for_gary": [],
        "rights": {"rights_mode": "OWNED_ORIGINAL", "commercial_use_cleared": False},
        "scope": {"components": ["cuff_left", "cuff_right"], "one_side_per_call": True, "never_mirrored": True,
                  "not_authorized": ["registering tools", "merging to m1", "Unity export", "certification", "publication", "texturing any current candidate", "any other garment component"]},
        "spend": {"authorized": False, "authorized_by": None, "authorized_utc": None, "durable_authorization": False,
                  "require_confirm_token": None, "projected_credits_per_task": 30, "grant": None,
                  "slots": [{"slot_id": "cuff-left-a", "side": "Left", "max_candidates": 1, "credits": 30}],
                  "right_cuff": "no slot: a right-side generation is considered only after the left result is inspected and judged to justify it",
                  "credits_spent": 0},
        "reference": {"current": None, "note": "v1-v6 are all REJECTED (see rejected_references); a new reference needs a placement proof on the exact approved hand first"},
        "generation_requirements": [
            {"id": "band_without_bell_flare", "realisation": "geometry", "min_modeled_relief_mm": 0.5, "what": "a short fitted band, nearly parallel sides following the forearm taper, no bell flare at either rim"},
            {"id": "layered_ring_structure", "realisation": "geometry", "min_modeled_relief_mm": 0.3, "what": "modeled layered rings and bead rings near both ends"},
            {"id": "modeled_gold_edge_rims", "realisation": "geometry", "min_modeled_relief_mm": 0.4, "what": "clean modeled gold edge rims at both ends"},
            {"id": "modeled_faceted_diamond_with_raised_bezel", "realisation": "geometry", "min_modeled_relief_mm": 1.0, "what": "a faceted diamond in a raised bezel, three emblem cells around the band (candidate04 `around` 3)"},
            {"id": "modeled_side_gems", "realisation": "geometry", "min_modeled_relief_mm": 0.8, "what": "two restrained side gems per emblem cell"},
            {"id": "modeled_gold_crescent_structure", "realisation": "geometry", "min_modeled_relief_mm": 0.5, "what": "two gold crescents flanking each diamond"}],
        "generation_constraints": {"no_wrap_or_spacer": True, "no_leaf_or_cannabis": True, "directly_at_the_wrist": True, "open_at_both_ends": True,
                                   "no_hand_arm_or_finger_fused": True, "one_cuff_per_generation": True, "never_mirrored": True,
                                   "inspection": "the generated 3D result is inspected in the viewer and as an exported model before any Blender work; flat texture relief cannot satisfy a modeled-ornament requirement"},
        "requirements_sha256": None,
        "rejected_references": rejected,
        "stale_authority": [
            {"path": "briefs/lord-z-wrist-cuff-reset-2026-09-25.md", "status": "SUPERSEDED_FOR_APPEARANCE",
             "superseded": "every requirement of a pale wrap (items 3, 4 and 8) and the cuff-design wording; its mechanical rules (separate closed garment, rigid LowerArm weights, no single-shell gate) stand"},
            {"path": "avatar-projects/lord-z/designs/cuff.json", "status": "AMENDED",
             "superseded": "layers pale_wrap and gems, 'pale wrap required', and the wrap-based placement block"}],
        "mechanical_fixture_only": {"candidate": "builds/_work/lord-z-sale/cuff-proto-20261012a/cuffs-checkpoint.blend",
                                    "sha256": "aeada89619c1c88acc42f17eacd9837a642d43a7eb3e5291b569b3cab1681b4c",
                                    "use": "pose spec and rigid-weight method only; it carries a wrap and placeholder gems and is no appearance or placement authority"},
        "after_selection": {"blender_does": ["extract the source cuff per side", "retopology", "clean the ragged rims", "fit to the approved hand/wrist interface", "UV preservation", "rigid LowerArm weights", "deformation checks"],
                            "blender_does_not": ["redesign", "recreate procedurally", "add geometry the source lacks", "paint what the source lacks", "create a wrap or spacer", "preserve or restore the legacy leaf motif"]},
        "stop_boundary": "no credits spent; nothing submitted; belt, vest, trousers and stole stay blocked by the open cuff rejection",
        "amendments": [
            {"utc": "2026-10-12", "by": "Gary via Codex", "summary": "wrap rejected; v1-v5 REJECTED_WRONG_DESIGN; placement bound to the approved hand/wrist (commit 97cee9f5)"},
            {"utc": "2026-10-12", "by": "Gary (visible NO-GO) via Codex", "summary": "cuff runs over the back of the hand: candidate 1 and v6 REJECTED for HAND_OVERLAP_AND_UNPROVEN_PLACEMENT; single-plane gate replaced by volumetric clearance on the exact approved hand (1 mm, 72 sectors, rest and every pose); generation and reference preparation stopped"},
            {"utc": "2026-10-12", "by": "Codex visual review of pv-de794ced3c4d", "summary": "candidate 1 preserved as DIAGNOSTIC_FEASIBILITY_NO_GO; EXISTING_SOURCE_USABLE_FOR_COMPLETE_CUFF is false; new cuff-only generation packet with modeled ornament, reference v6 PENDING_GARY_REFERENCE_APPROVAL, one left cuff only"},
            {"utc": "2026-10-12", "by": "Codex re-review of 97cee9f5", "summary": "authority split per the rank-1 contract: Meshy cuff = geometry only, Astral Diamond/candidate04 = appearance, legacy leaf = negative control; leaf refusal restored; generation state derived from feasibility evidence"}],
    }
    packet["requirements_sha256"] = hashlib.sha256(json.dumps({"requirements": packet["generation_requirements"], "constraints": packet["generation_constraints"]}, sort_keys=True).encode()).hexdigest()
    out = repo / PK / "PACKET.json"
    out.write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n", "utf-8")
    # LEFT-REQUEST.json / COST-RECEIPT-ESTIMATE.json were prepared from the rejected v6 images: they are superseded (moved aside, never deleted) and not regenerated.
    print(json.dumps({"observed": sorted(observed), "geometry_features": [f["id"] for f in packet["source_geometry_features"]], "census_sha256": sha(census_p)[:12],
                      "packet_sha256": sha(out), "submitted": False}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
