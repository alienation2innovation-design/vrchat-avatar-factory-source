"""Generate `contracts/pipeline/replacement-contract.json`.

THE FIELD THAT DID NOT EXIST. Before 2026-09-17 nothing in `contracts/`
or `factory/` could say what a production stage REMOVES. There was no
`operation`, no ownership mask and no old-face concept anywhere, so every
Lord Z rebuild defaulted to appending its component beside the original
and the fourth cuff rebuild reached a visual review with two complete
cuff bands per forearm.

This contract declares, per production stage: ADD or REPLACE, the
receiving object, the feature, whether an ownership mask is required, and
the approved visual target the stage's renders are compared against.

FLOOR, NEVER OVERRIDE. The one precedent in the tree for a field like
this is `factory/avatar/depgraph.py:995-1012`, whose `DOMAIN_GATES` is a
floor a contract may ADD to and may never REMOVE from. The same rule
applies here and `stricter_of` is the only way to combine two
declarations: ADD -> REPLACE is allowed, REPLACE -> ADD is not. If a
stage contract could loosen an operation, a stage that had been made to
say REPLACE could quietly go back to appending, which is the defect.

Edit THIS FILE and regenerate; the JSON is generated and drift-tested
byte for byte, exactly as `region-item-workflow.json` is.

    python -m tools.af.replacement_contract --write
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from factory.qa import replacement

REPO = Path(__file__).resolve().parents[2]
CONTRACT = Path("contracts") / "pipeline" / "replacement-contract.json"

SCHEMA = "af-replacement-contract/1"

#: Strictness order. `stricter_of` never moves left.
ORDER = {"ADD": 0, "REPLACE": 1}

#: The approved visual targets, bound by hash. Rule 9 compares a
#: candidate against THESE, never against the previous candidate.
TARGETS = {
    "meshy_master": {
        "blend": ("builds/_work/lord-beeruz/0.1.0-meshy-master/"
                  "lord-beeruz-0.1.0-meshy-master.blend"),
        "sha256": ("7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5"
                   "cf941ec03d1f"),
        "authority": ("GATE-LB-VR1-VISUAL approves the Meshy master's "
                      "APPEARANCE -- not its topology, not its triangle "
                      "budget, not its rig"),
        "ruled_by": "Gary, 2026-09-17",
    },
}

#: Every stage that places or produces a visible item, with the operation
#: it is bound to. A stage marked REPLACE may not run without an
#: ownership mask; a stage marked ADD may not produce a second visible
#: instance of a feature the receiving object already carries.
STAGES = [
    {"stage": "arm region cut",
     "entrypoint": "blender_scripts/authoring/lord_z_arm_region_cut.py",
     "operation": "REPLACE",
     "feature": "arm_region",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": ("the fused armband and cuff leave WITH the arm region; "
              "the removal is real (L663) and its face set comes from a "
              "station+connectivity flood")},
    {"stage": "arm assemble",
     "entrypoint": "blender_scripts/authoring/lord_z_arm_assemble.py",
     "operation": "ADD",
     "feature": "arm_region",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": "the body was cut upstream; this welds the parts on"},
    {"stage": "cuff rebuild",
     "entrypoint": "blender_scripts/qa/cuff_rebuild.py",
     "operation": "REPLACE",
     "feature": "arm_cuff",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": ("REPLACE is correct and its MASK was not: a per-face "
              "centre-normal ray cannot produce a connected band, and "
              "that method is banned")},
    {"stage": "cuff band replace",
     "entrypoint": "blender_scripts/qa/cuff_band_replace.py",
     "operation": "REPLACE",
     "feature": "arm_cuff",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": ("declares itself a reshape -- 'reshape, do not delete', "
              "faces_deleted: 0. Reshaping garment faces into skin "
              "leaves their TEXELS garment, so this is bound to REPLACE "
              "and must satisfy rule 4 before it can pass")},
    {"stage": "cuff refit",
     "entrypoint": "blender_scripts/qa/cuff_refit.py",
     "operation": "REPLACE",
     "feature": "arm_cuff",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": ("REJECTED_VISUAL_DUPLICATE_CUFF. It computed no face set "
              "at all and recorded vertices_written_to_body: 0 as proof "
              "of care; it had enclosed the old cuff rather than "
              "replacing it")},
    {"stage": "cuff texture reauthor",
     "entrypoint": "blender_scripts/qa/cuff_texture_reauthor.py",
     "operation": "ADD",
     "feature": "arm_cuff",
     "receiving_object": "cuff objects",
     "target": "meshy_master",
     "note": ("texture only and legitimately ADD -- but it inherited a "
              "duplicated feature and reported PASS, which is rule 10")},
    {"stage": "showcase assemble v2",
     "entrypoint": "blender_scripts/qa/showcase_assemble_v2.py",
     "operation": "REPLACE",
     "feature": "m2m3_garments",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": ("the only stage that both declared replacement in prose "
              "and performed it: 8,566 of 16,658 garment-class faces "
              "removed")},
    {"stage": "rebuild from foundation B",
     "entrypoint": "blender_scripts/qa/rebuild_from_b.py",
     "operation": "REPLACE",
     "feature": "m2m3_garments",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": ("body_faces_deleted_for_them: 0. Bound to REPLACE for the "
              "same reason as the band reshape above")},
    {"stage": "waist component fit",
     "entrypoint": "blender_scripts/qa/waist_component_fix.py",
     "operation": "REPLACE",
     "feature": "waist_garment",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": ("builds shells beside a body that still wears the waist "
              "garment; ADD would leave two")},
    {"stage": "ornament recover",
     "entrypoint": "blender_scripts/qa/ornament_recover.py",
     "operation": "REPLACE",
     "feature": "ornaments",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": ("records faces_on_body and removes none of them, so the "
              "recovered medallion, collar, pendant and buckle sit over "
              "their own originals")},
    {"stage": "ornament assemble",
     "entrypoint": "blender_scripts/qa/ornament_assemble.py",
     "operation": "REPLACE",
     "feature": "ornaments",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": "in_place_correction.faces_deleted: 0, objects_created: 0"},
    {"stage": "chest jewelry",
     "entrypoint": "blender_scripts/qa/chest_jewelry_v2.py",
     "operation": "REPLACE",
     "feature": "chest_jewelry",
     "receiving_object": "Beeruz_Body",
     "target": "meshy_master",
     "note": "a new shell over a body that still wears the jewelry"},
    {"stage": "substrate fix",
     "entrypoint": "blender_scripts/qa/substrate_fix.py",
     "operation": "ADD",
     "feature": "substrate",
     "receiving_object": "DERIVED substrate objects",
     "target": "meshy_master",
     "note": ("legitimately ADD: a substrate IS the copy of faces a "
              "REPLACE removed, and it is tagged DERIVED")},
]


def stricter_of(a, b):
    """The stricter of two declared operations.

    ADD -> REPLACE is allowed; REPLACE -> ADD is not. A contract may only
    ever move a stage toward removing more, never toward appending.
    """
    for op in (a, b):
        if op is not None and op not in replacement.OPERATIONS:
            raise ValueError("%r is not an operation; expected one of %s"
                             % (op, list(replacement.OPERATIONS)))
    if a is None:
        return b
    if b is None:
        return a
    return a if ORDER[a] >= ORDER[b] else b


def document():
    rows = []
    for s in STAGES:
        op = s["operation"]
        rows.append({
            "stage": s["stage"],
            "entrypoint": s["entrypoint"],
            "operation": op,
            "feature": s["feature"],
            "receiving_object": s["receiving_object"],
            "ownership_mask_required": op == "REPLACE",
            "preservation_scope": (replacement.PRESERVATION_SCOPE
                                   if op == "REPLACE" else None),
            "uniqueness_evidence": replacement.UNIQUENESS_EVIDENCE,
            "approved_target": s["target"],
            "note": s["note"],
        })
    return {
        "schema": SCHEMA,
        "status": "BINDING",
        "ruled_by": "Gary, 2026-09-17",
        "generated_by": "tools/af/replacement_contract.py",
        "how_to_read_this": (
            "RATIFIES NOTHING about how any region is authored. This "
            "declares, per production stage, whether it ADDS a component "
            "or REPLACES one, and what a REPLACE must name. It is a "
            "FLOOR: a stage contract may make an operation stricter "
            "(ADD -> REPLACE) and may never loosen it, the same rule "
            "`factory/avatar/depgraph.py` DOMAIN_GATES carries, and for "
            "the same reason -- a field that could be loosened would let "
            "a stage go back to appending."),
        "the_defect": (
            "four successive Lord Z cuff rebuilds appended beside the "
            "original because no field existed in which to say what they "
            "removed. The fourth reached a visual review carrying two "
            "complete cuff bands per forearm, with zero triangle "
            "crossings, 0.8 mm clearance and a report reading "
            "one_body_one_cuff_per_side: true -- a count of objects "
            "NAMED ArmCuff."),
        "rules": [
            "1. every stage declares ADD or REPLACE; an absent "
            "declaration is not ADD",
            "2. REPLACE requires an exact old-face ownership mask: a "
            "face-index digest, one connected component, two boundary "
            "loops",
            "3. preservation applies only outside that mask",
            "4. the old visible feature must be absent after replacement",
            "5. exactly one visible instance of the feature may remain",
            "6. a feature fused into Beeruz_Body counts as an instance",
            "7. object names are not proof of uniqueness",
            "8. spatially nested or stacked feature surfaces are refused "
            "even when collision-free",
            "9. candidate renders are compared with the approved target, "
            "not with the previous candidate",
            "10. a numeric PASS cannot override a visibly duplicated "
            "feature",
        ],
        "gates": list(_gate_names()),
        "operations": list(replacement.OPERATIONS),
        "strictness_order": ORDER,
        "approved_targets": TARGETS,
        "stages": rows,
        "approves": "NOTHING.",
    }


def _gate_names():
    from factory.qa import replacementgates
    return replacementgates.REGISTERED_GATE_NAMES


def render():
    return json.dumps(document(), indent=2, sort_keys=False) + "\n"


def contract_file():
    return REPO / CONTRACT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    text = render()
    if a.write:
        out = contract_file()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print("wrote %s" % CONTRACT.as_posix())
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
