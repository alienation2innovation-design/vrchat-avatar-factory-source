"""The replacement-workflow audit: what every rebuilt Lord Z item removed.

Gary's ruling, 2026-09-17: the repeated duplication is an architectural
pipeline defect -- the system preserves obsolete fused geometry and
appends its replacement. This tool writes the audit he asked for, joining

  * a stage inventory read out of the scripts themselves (every deletion
    site quoted with its line number, gathered read-only), and
  * the live `feature_layer_census.py` measurement of the rejected
    candidate,

into his nine columns per rebuilt item, and it runs the Replacement
Contract over the real stage records so the audit's verdict and the gates'
verdict are the same computation.

    python -m tools.af.replacement_audit [--census <dir>] [--out <path>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from factory.qa import replacement
from factory.qa import replacementgates

REPO = Path(__file__).resolve().parents[2]

#: The approved visual target Gary bound for the cuffs, 2026-09-17.
TARGET = {
    "item": "arm_cuff",
    "blend": ("builds/_work/lord-beeruz/0.1.0-meshy-master/"
              "lord-beeruz-0.1.0-meshy-master.blend"),
    "sha256": ("7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941"
               "ec03d1f"),
    "authority": ("GATE-LB-VR1-VISUAL approves the Meshy master's "
                  "APPEARANCE -- not its topology, triangle budget or "
                  "rig"),
}

#: OPERATION CLASSES. Only REPLACE removes anything. RESHAPE is not a
#: third kind: it is an ADD that reads as a REPLACE, and this audit
#: judges it as ADD until the old feature is measurably absent.
REPLACE, RESHAPE, ADD, MEASURE = "REPLACE", "RESHAPE", "ADD", "MEASURE-ONLY"

#: The inventory. Every field is read out of the named script or its own
#: JSON report; `deletion_site` is quoted verbatim from the source.
STAGES = [
    # ---- arms ------------------------------------------------------
    {"item": "arm region (arms + fused armband + fused cuff)",
     "script": "blender_scripts/authoring/lord_z_arm_region_cut.py",
     "receiving": "Beeruz_Body", "operation": REPLACE,
     "old_face_set": ("station+connectivity flood, seeded at the elbow "
                      "(L422), bounded by a humeral sphere / centreline "
                      "tube / cap (L400-417)"),
     "deletion_site": "L663 bmesh.ops.delete(bm, geom=doomed, context='FACES_ONLY')",
     "recorded": "sides.<side>.removed_faces (counts, not indices)",
     "new_component": "rebuilt arm parts + armband/cuff as own objects",
     "fused_before": "fused"},
    {"item": "arm parts welded to the socket",
     "script": "blender_scripts/authoring/lord_z_arm_assemble.py",
     "receiving": "Beeruz_Body socket", "operation": ADD,
     "old_face_set": "n/a -- the body was cut upstream",
     "deletion_site": "L377/L403/L440/L444 operate on the PART bmesh only",
     "recorded": "duplicate_faces_removed, spur_faces_removed",
     "new_component": "welded arms",
     "fused_before": "absent (cut in stage 1)"},
    # ---- cuffs -----------------------------------------------------
    {"item": "wrist cuff (M2/M3 rebuild)",
     "script": "blender_scripts/qa/cuff_rebuild.py",
     "receiving": "Beeruz_Body (assembly body)", "operation": REPLACE,
     "old_face_set": ("PER-FACE centre-normal ray, +/-30 mm (L535-546) "
                      "-- the method Gary later banned; it cannot "
                      "produce a connected band"),
     "deletion_site": "L598 bpy.ops.mesh.delete(type='FACE')",
     "recorded": "old_fused_cuff_removal.faces_removed = 1433",
     "new_component": "Beeruz_ArmCuff_Left/Right, 2304 faces each",
     "fused_before": "fused"},
    {"item": "wrist cuff containment residue",
     "script": "blender_scripts/qa/cuff_clearance_fix.py",
     "receiving": "Beeruz_Body", "operation": REPLACE,
     "old_face_set": "radius rule against the cuff inner wall (L207-215)",
     "deletion_site": "L232 bpy.ops.mesh.delete(type='FACE')",
     "recorded": "body.faces_removed = 2",
     "new_component": "none -- residue removal",
     "fused_before": "fused"},
    {"item": "wrist cuff band -> forearm skin",
     "script": "blender_scripts/qa/cuff_band_replace.py",
     "receiving": "Beeruz_Body", "operation": RESHAPE,
     "old_face_set": ("stations + connectivity (L186-212); boundary-loop "
                      "proof L214-256"),
     "deletion_site": "none -- header L23 says 'reshape, do not delete'",
     "recorded": "body_after.faces_deleted = 0",
     "new_component": "BAND_skin material slot on the SAME faces",
     "fused_before": "fused"},
    {"item": "wrist cuff refit onto foundation B",
     "script": "blender_scripts/qa/cuff_refit.py",
     "receiving": "Beeruz_Body (B)", "operation": ADD,
     "old_face_set": "NONE COMPUTED -- no face set exists in this stage",
     "deletion_site": "no deletion call of any kind against the body",
     "recorded": ("body_preserved.vertices_written_to_body = 0, "
                  "presented as proof of care"),
     "new_component": "the frozen cuffs, expanded radially 11.5-11.9 mm",
     "fused_before": "fused, and still fused afterward"},
    {"item": "wrist cuff atlases",
     "script": "blender_scripts/qa/cuff_texture_reauthor.py",
     "receiving": "cuff objects only", "operation": ADD,
     "old_face_set": "n/a -- texture only",
     "deletion_site": "none; only bpy.data.images.remove",
     "recorded": "geometry_unchanged = true",
     "new_component": "corrected basecolor/roughness/metallic atlases",
     "fused_before": "fused, and still fused afterward"},
    # ---- garments --------------------------------------------------
    {"item": "all M2/M3 garments (vest, sash, trousers, ankle bands)",
     "script": "blender_scripts/qa/showcase_assemble_v2.py",
     "receiving": "Beeruz_Body", "operation": REPLACE,
     "old_face_set": ("colour mask AND normal-ray occlusion: "
                      "replace = (garment | zfight) & covered (L369)"),
     "deletion_site": "L547 bpy.ops.mesh.delete(type='FACE')",
     "recorded": ("replacement.faces_removed = 8566 of 16658 "
                  "garment-class faces (20.35% of the body)"),
     "new_component": "OUT_* garment objects",
     "fused_before": "fused"},
    {"item": "M2/M3 garments on foundation B",
     "script": "blender_scripts/qa/rebuild_from_b.py",
     "receiving": "Beeruz_Body (B)", "operation": RESHAPE,
     "old_face_set": ("stations + connectivity, 1463 L / 1437 R faces, "
                      "1 component, 2 boundary loops (L190-268)"),
     "deletion_site": "none -- header L21-25 'reshaped, not deleted'",
     "recorded": "m2m3_components.body_faces_deleted_for_them = 0",
     "new_component": "frozen cuffs + non-cuff OUT_* components",
     "fused_before": "fused"},
    {"item": "waist / sash shells",
     "script": "blender_scripts/qa/waist_component_fix.py",
     "receiving": "new objects", "operation": ADD,
     "old_face_set": "n/a -- nothing removed from the body",
     "deletion_site": "L358/L377 prune LOSING CANDIDATE shells only",
     "recorded": "per-component shells / budget",
     "new_component": "waist garment shells",
     "fused_before": "fused (left in place)"},
    {"item": "body hem ridges under cuff and armband",
     "script": "blender_scripts/authoring/lord_z_garment_rims.py",
     "receiving": "Beeruz_Body + garments", "operation": RESHAPE,
     "old_face_set": "radial open within --hem-zone-mm of the cloth edge",
     "deletion_site": "none",
     "recorded": "body.vertices_moved, max_move_mm",
     "new_component": "none -- reshape",
     "fused_before": "fused"},
    # ---- ornaments -------------------------------------------------
    {"item": "medallion, beaded collar, pendant, belt buckle",
     "script": "blender_scripts/qa/ornament_recover.py",
     "receiving": "new objects", "operation": ADD,
     "old_face_set": "faces_on_body recorded but never removed",
     "deletion_site": "L749 prunes the throw-away extract file only",
     "recorded": "faces_on_body, per-item face counts",
     "new_component": "recovered ornament objects",
     "fused_before": "fused (left in place)"},
    {"item": "ornament placement / conflicting body faces",
     "script": "blender_scripts/qa/ornament_assemble.py",
     "receiving": "Beeruz_Body", "operation": RESHAPE,
     "old_face_set": ("declared footprint intersected with a "
                      "signed-distance-outside-master conflict mask"),
     "deletion_site": "none",
     "recorded": ("in_place_correction.faces_deleted = 0, "
                  "objects_created = 0"),
     "new_component": "none -- in-place inset",
     "fused_before": "fused"},
    {"item": "chest jewelry shell",
     "script": "blender_scripts/qa/chest_jewelry_v2.py",
     "receiving": "new object", "operation": ADD,
     "old_face_set": "n/a",
     "deletion_site": "L529 prunes scratch objects only",
     "recorded": "shell composition percentages",
     "new_component": "chest jewelry shell",
     "fused_before": "fused (left in place)"},
    # ---- substrates ------------------------------------------------
    {"item": "DERIVED_substrate / DERIVED_cuff_substrate",
     "script": "blender_scripts/qa/substrate_fix.py",
     "receiving": "the two substrate objects", "operation": ADD,
     "old_face_set": "n/a -- the substrates ARE copies of removed faces",
     "deletion_site": "L442 only un-hides for render",
     "recorded": "texels_changed_outside_the_substrate_islands",
     "new_component": "corrected substrate shape and appearance",
     "fused_before": "separate (DERIVED)"},
    # ---- the instruments that were supposed to catch it ------------
    {"item": "assembly duplicate gate",
     "script": "blender_scripts/qa/assembly_gate.py",
     "receiving": "n/a", "operation": MEASURE,
     "old_face_set": "n/a",
     "deletion_site": ("L166 removes MSRC_* master scaffolding -- "
                       "'remove them, not hide them' (L160)"),
     "recorded": ("refuses 'more than one cuff per wrist' -- counted by "
                  "NAME (`startswith(GARMENT_PREFIX) or CUFF_MARK in "
                  "name`, L76), so a cuff fused into Beeruz_Body is "
                  "invisible to it. It does correctly REMOVE the MSRC_* "
                  "scaffolding rather than hiding it"),
     "new_component": "none",
     "fused_before": "n/a"},
    {"item": "cuff review board invariant",
     "script": "blender_scripts/qa/cuff_refit_board.py",
     "receiving": "n/a", "operation": MEASURE,
     "old_face_set": "n/a",
     "deletion_site": "n/a",
     "recorded": ("one_body_one_cuff_per_side = TRUE on a candidate "
                  "with two cuff bands per forearm; it counted objects "
                  "NAMED ArmCuff (2) and full-figure meshes (1)"),
     "new_component": "none",
     "fused_before": "n/a"},
]


def rejected_declarations():
    """The real records for the rejected candidate's two stages.

    Neither stage declared an operation, because no such field existed.
    That absence is rule 1's first real refusal and it is recorded here
    as `None` rather than filled in with the answer it would have given.
    """
    return [
        {"stage": "cuff_refit",
         "entrypoint": "blender_scripts/qa/cuff_refit.py",
         "operation": None,
         "feature": "arm_cuff",
         "receiving_object": "Beeruz_Body",
         "ownership_mask": {},
         "preservation_scope": None,
         "preserved_inside_mask": None,
         "uniqueness_evidence": "object_name_census",
         "compared_with": "previous_candidate",
         "approved_target": {},
         "numeric_verdict": "PASS",
         "numeric_evidence": (
             "0 genuine crossings and 0 touch contacts in all five "
             "poses, 0.8 mm min clearance, 2.000 mm uniform shell "
             "thickness, exposed wrist within 0.0002 mm")},
        {"stage": "cuff_texture_reauthor",
         "entrypoint": "blender_scripts/qa/cuff_texture_reauthor.py",
         "operation": None,
         "feature": "arm_cuff",
         "receiving_object": "Beeruz_Body",
         "ownership_mask": {},
         "preservation_scope": None,
         "preserved_inside_mask": None,
         "uniqueness_evidence": "object_name_census",
         "compared_with": "previous_candidate",
         "approved_target": {},
         "numeric_verdict": "PASS",
         "numeric_evidence": (
             "0 skin-class texels in the trusted islands, 0 sentinel "
             "across 12 maps, 0 crossings, every geometry digest "
             "unchanged")},
    ]


def _cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def render(census, own=None):
    """The audit document."""
    L = []
    w = L.append
    w("# Lord Z — replacement-workflow audit")
    w("")
    w("Status: **READ-ONLY AUDIT.** No geometry was written, no candidate "
      "produced, nothing promoted, packaged or sent to a headset. The "
      "rejected candidates are preserved unchanged as "
      "`REJECTED_VISUAL_DUPLICATE_CUFF` evidence.")
    w("")
    w("Generated by `python -m tools.af.replacement_audit`.")
    w("")
    w("## 1. The finding")
    w("")
    w("Three operation classes exist in the pipeline and **only one "
      "removes anything**:")
    w("")
    w("| class | old faces | stages |")
    w("|---|---|---|")
    for op, note in ((REPLACE, "deleted from the receiving object"),
                     (RESHAPE, "survive, re-formed, `faces_deleted: 0` "
                               "asserted as a virtue"),
                     (ADD, "nothing removed"),
                     (MEASURE, "n/a — instruments")):
        rows = [s for s in STAGES if s["operation"] == op]
        w("| **%s** | %s | %d |" % (op, note, len(rows)))
    w("")
    w("`RESHAPE` is the subtler half of the same defect. Re-forming "
      "garment faces into \"skin\" leaves the garment's **texels** on "
      "them: on foundation B, `rebuild-from-b.json` measures "
      "**244,095 of the wrist band's 427,199 texels as garment-class "
      "(57.1%)**. A reshaped band still reads as a cuff unless its "
      "texels are refilled, which that stage had to do and never "
      "shipped. This audit therefore counts RESHAPE as an ADD until the "
      "old feature is measurably absent.")
    w("")
    w("**Nothing in the pipeline could express any of this.** There was "
      "no `operation: ADD|REPLACE` field, no ownership mask and no "
      "old-face concept anywhere in `contracts/` or `factory/`, so every "
      "rebuild defaulted to appending.")
    w("")
    w("## 2. The approved visual target")
    w("")
    w("| | |")
    w("|---|---|")
    w("| item | `%s` |" % TARGET["item"])
    w("| target | `%s` |" % TARGET["blend"])
    w("| sha256 | `%s` |" % TARGET["sha256"])
    w("| authority | %s |" % TARGET["authority"])
    w("")
    w("Every cuff board in this campaign compared the candidate with the "
      "**previous candidate** and showed an improvement on it, while the "
      "feature was duplicated throughout. Rule 9 exists for that.")
    w("")
    w("## 3. Per-item audit")
    w("")
    head = ("| item | receiving object | old visible face set | old item "
            "| operation | new component | deletion site / proof of "
            "absence | recorded as |")
    w(head)
    w("|---|---|---|---|---|---|---|---|")
    for s in STAGES:
        w("| %s<br>`%s` | %s | %s | %s | **%s** | %s | %s | %s |" % (
            _cell(s["item"]), _cell(s["script"]), _cell(s["receiving"]),
            _cell(s["old_face_set"]), _cell(s["fused_before"]),
            s["operation"], _cell(s["new_component"]),
            _cell(s["deletion_site"]), _cell(s["recorded"])))
    w("")
    w("## 4. Visible instance count — measured, not named")
    w("")
    if not census:
        w("**UNMEASURED.** No `feature-layer-census.json` was supplied.")
    else:
        w("Instrument: `blender_scripts/qa/feature_layer_census.py`. It "
          "marches a ray outward from the limb axis at 24 × 48 = 1,152 "
          "samples per side, through **every** mesh including the body, "
          "and counts garment layers. Two consecutive hits are one layer "
          "only if they share an owner and sit within %g mm — an "
          "ownership change always ends a layer, because the refit "
          "seated the new cuff 0.8 mm off the arm and no gap threshold "
          "above that can separate the two."
          % census.get("layer_gap_mm", 0))
        w("")
        w("Candidate: `%s`, sha256 `%s`."
          % (census["candidate"]["blend"],
             census["candidate"]["sha256"][:16] + "…"))
        w("")
        w("| feature | side | expected | **actual** | stacked samples "
          "| layer histogram |")
        w("|---|---|---|---|---|---|")
        for fname, sides in (census.get("features") or {}).items():
            for side, ent in sides.items():
                if "unmeasured" in ent:
                    w("| %s | %s | 1 | UNMEASURED | — | %s |"
                      % (fname, side, _cell(ent["unmeasured"])))
                    continue
                w("| %s | %s | 1 | **%d** | %d of %d | %s |" % (
                    fname, side, ent["visible_instances"],
                    ent["stacked_samples"], ent["samples"],
                    _cell(ent["visible_layer_histogram"])))
        w("")
        w("Attribution — this is the column a name census cannot produce:")
        w("")
        w("| feature | side | owner | fused | samples | share |")
        w("|---|---|---|---|---|---|")
        for fname, sides in (census.get("features") or {}).items():
            for side, ent in sides.items():
                for inst in ent.get("instances", []):
                    w("| %s | %s | `%s` | %s | %d | %.1f%% |" % (
                        fname, side, inst["owner"],
                        "**YES**" if inst["fused"] else "no",
                        inst["samples"], 100.0 * inst["share_of_samples"]))
        w("")
        w("The inner instance on both sides is owned by "
          "`Beeruz_Body` — the old fused cuff, never deleted, covering "
          "41–50% of the wrist sample grid with a second complete cuff "
          "standing over it.")
    w("")
    w("## 5. The Replacement Contract over the real records")
    w("")
    w("`factory/qa/replacement.py::contract_refusals` and the ten gates "
      "in `factory/qa/replacementgates.py` are the same computation: "
      "each gate filters this refusal list for its own rule number, so "
      "they cannot drift apart.")
    w("")
    for decl in rejected_declarations():
        rows = replacement.contract_refusals(decl, census or {},
                                             target=TARGET["sha256"])
        verdicts = replacementgates.evaluate(decl, census or {},
                                             TARGET["sha256"])
        failed = [v["gate"] for v in verdicts if v["status"] == "FAIL"]
        w("### `%s`" % decl["stage"])
        w("")
        w("`%s`" % decl["entrypoint"])
        w("")
        w("Declared operation: **%s**. Numeric verdict it reported: "
          "**%s** — %s" % (decl["operation"] or "NONE (no such field "
                           "existed)", decl["numeric_verdict"],
                           decl["numeric_evidence"]))
        w("")
        w("**%d of 10 gates FAIL**: %s" % (len(failed), ", ".join(
            "`%s`" % g for g in failed) or "none"))
        w("")
        for r in rows:
            w("- %s" % r)
        w("")
    w("## 6. The two instruments that passed it")
    w("")
    w("- `cuff_refit_board.py` reported `one_body_one_cuff_per_side: "
      "true` by counting objects **named** `ArmCuff` (two) and "
      "full-figure meshes (one). A cuff fused into `Beeruz_Body` owns no "
      "object, so the census could not see it. Rule 7.")
    w("- the collision survey found **0 genuine crossings and 0 touch "
      "contacts** on both sides in all five poses — because the refit "
      "had deliberately expanded the new cuff until it *enclosed* the "
      "old one. Collision-freedom was the achievement that hid the "
      "duplicate. Rule 8.")
    w("")
    w("## 7. The exact old cuff face ownership")
    w("")
    if not own:
        w("**UNMEASURED.** No `old-cuff-ownership.json` was supplied.")
    else:
        w("Instrument: `blender_scripts/qa/old_cuff_ownership.py`, "
          "read-only, on foundation B (`%s`, sha256 `%s...`)."
          % (own["foundation"]["blend"],
             own["foundation"]["sha256"][:16]))
        w("")
        w("**The finding that decides the method.** Dumping every band "
          "face's station, radius, class and area shows the garment and "
          "the skin are **interleaved on one surface at the same "
          "radius** -- there is no outer garment shell over an inner "
          "skin shell:")
        w("")
        w("| station | faces | garment | median r skin | median r garment |")
        w("|---|---|---|---|---|")
        w("| 0-15 mm | 881 | 382 | 33.9 mm | 35.2 mm |")
        w("| 15-60 mm | 348 | 0 | 33-39 mm | -- |")
        w("| 60-153 mm | 234 | 131 | 38-46 mm | 34-43 mm |")
        w("")
        w("So a colour selection returns confetti (31-35 components, "
          "13-14 single-face islands, measured on this same forearm) and "
          "no station rule takes the garment without the skin beside it. "
          "The mask is therefore the band restricted to the frozen "
          "cuff's own authored station span -- the surface the new cuff "
          "occludes -- and **the later REPLACE must reconstruct forearm "
          "skin in the hole.** That is not optional, and the artifact "
          "says so in its own text.")
        w("")
        w("| | Left | Right |")
        w("|---|---|---|")
        rows = [("band faces", "band", "faces"),
                ("band components", "band", "components"),
                ("band boundary loops", "band", "boundary_loops"),
                ("mask station span (mm)", "ownership_mask",
                 "station_span_mm"),
                ("**mask faces**", "ownership_mask", "faces"),
                ("mask vertices", "ownership_mask", "vertices"),
                ("**mask components**", "ownership_mask", "components"),
                ("**mask boundary loops**", "ownership_mask",
                 "boundary_loops"),
                ("garment faces inside", "ownership_mask",
                 "garment_faces"),
                ("skin/other faces inside", "ownership_mask",
                 "skin_and_other_faces"),
                ("garment area share", "ownership_mask",
                 "garment_area_share"),
                ("face-index sha256", "ownership_mask",
                 "face_index_sha256")]
        for label, block, key in rows:
            vals = []
            for side in ("Left", "Right"):
                v = own["sides"][side][block][key]
                if key == "face_index_sha256":
                    v = "`%s...`" % v[:16]
                vals.append(_cell(v))
            w("| %s | %s | %s |" % (label, vals[0], vals[1]))
        w("")
        w("Verdict: **%s**%s" % (
            own["verdict"],
            "" if not own["refusals"] else " -- " + "; ".join(
                own["refusals"])))
        w("")
        w("The face-index lists themselves are in "
          "`docs/r14/evidence/replacement-contract/"
          "old-cuff-ownership.json`. **Nothing was deleted to produce "
          "them.**")
    w("")
    w("## 8. What this audit does not do")
    w("")
    w("It does not repair Lord Z. No geometry is written, no old face is "
      "deleted, no candidate is produced, nothing is promoted, packaged "
      "or sent to a headset. The single-cuff rebuild is a separate, "
      "later decision.")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", help="dir holding feature-layer-census.json")
    ap.add_argument("--ownership",
                    help="dir or path holding old-cuff-ownership.json")
    ap.add_argument("--out", default="docs/r14/M2-M3-REPLACEMENT-AUDIT.md")
    a = ap.parse_args()
    census = None
    if a.census:
        p = Path(a.census)
        if p.is_dir():
            p = p / "feature-layer-census.json"
        census = json.loads(p.read_text(encoding="utf-8"))
    out = Path(a.out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    own = None
    if a.ownership:
        q = Path(a.ownership)
        if q.is_dir():
            q = q / "old-cuff-ownership.json"
        own = json.loads(q.read_text(encoding="utf-8"))
    out.write_text(render(census, own), encoding="utf-8", newline="\n")
    print(json.dumps({"wrote": str(out.relative_to(REPO)),
                      "stages_audited": len(STAGES),
                      "census": bool(census),
                      "ownership": bool(own)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
