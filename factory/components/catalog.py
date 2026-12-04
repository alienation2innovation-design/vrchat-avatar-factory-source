"""The closed Lord Z component catalog.

Twelve component ids in the approved order, their kinds, their
dependency order, every interface between them with ONE owner, the
twelve ordered production stages, the surfaces each component owns,
and the deterministic derivation of the twelve plan documents and the
assembly document from a foundation.

WHY THE CATALOG IS CODE AND THE FOUNDATION IS DATA. What a component IS
-- that hands follow forearms, that the torso owns the neck seam, that
a garment is a separate mesh -- was decided in the approved design and
does not change per measurement. What the seams MEASURE -- where the
wrist station sits, what the perimeter is -- comes from the real source
and lives in `contracts/components/lord-z/foundation.json`. Plans are
derived from both, so a plan can never disagree with either.

SEAM OWNERSHIP FOLLOWS THE CANONICAL-CONNECTOR RULE (Gary, 2026-09-09):
the body side defines the interface and the replacement terminates in
an exact derived copy. Torso owns neck, hips and tail root; neck and
shoulders own the head seam and the shoulders; upper arms own elbows;
forearms own wrists; thighs own knees. Garments and items ATTACH; they
never own a seam.

NOTHING HERE IS A MEASUREMENT AND NOTHING HERE IS AN APPROVAL.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from types import MappingProxyType

from factory.motion.contracts import canonical_json

AVATAR_ID = "lord-z"
LINEAGE_ID = "lord-z-full-rebuild-v1"

FOUNDATION_SCHEMA = "af-avatar-component-foundation/1"
PLAN_SCHEMA = "af-avatar-component-plan/1"
PACKAGE_SCHEMA = "af-avatar-component-package/1"
ASSEMBLY_SCHEMA = "af-avatar-assembly/1"

FOUNDATION_SCHEMA_FILE = "af-avatar-component-foundation-1.schema.json"
PLAN_SCHEMA_FILE = "af-avatar-component-plan-1.schema.json"
PACKAGE_SCHEMA_FILE = "af-avatar-component-package-1.schema.json"
ASSEMBLY_SCHEMA_FILE = "af-avatar-assembly-1.schema.json"

CONTRACTS_DIR = "contracts/components/lord-z"
PACKAGE_ROOT = f"builds/_components/{AVATAR_ID}/{LINEAGE_ID}"

#: The approved twelve, in the design's order.
COMPONENT_IDS: tuple[str, ...] = (
    "head-face-ears",
    "neck-shoulders",
    "torso-back-pelvis",
    "upper-arms-elbows",
    "forearms-wrists",
    "hands-digits",
    "thighs-knees",
    "lower-legs-ankles-feet",
    "tail",
    "upper-garments",
    "trousers-sash-panels",
    "accessories",
)

COMPONENT_KIND: MappingProxyType = MappingProxyType({
    "head-face-ears": "anatomy",
    "neck-shoulders": "anatomy",
    "torso-back-pelvis": "anatomy",
    "upper-arms-elbows": "anatomy",
    "forearms-wrists": "anatomy",
    "hands-digits": "anatomy",
    "thighs-knees": "anatomy",
    "lower-legs-ankles-feet": "anatomy",
    "tail": "anatomy",
    "upper-garments": "garment",
    "trousers-sash-panels": "garment",
    "accessories": "item",
})

#: Left/right components are measured and accepted SEPARATELY.
BILATERAL: MappingProxyType = MappingProxyType({
    "upper-arms-elbows": ("left", "right"),
    "forearms-wrists": ("left", "right"),
    "hands-digits": ("left", "right"),
    "thighs-knees": ("left", "right"),
    "lower-legs-ankles-feet": ("left", "right"),
})

#: Explicit, in the approved order: torso precedes neck/head, upper arms
#: precede forearms/hands, thighs precede lower legs, garments follow
#: their anatomy, accessories follow their attachment owners.
DEPENDENCIES: MappingProxyType = MappingProxyType({
    "torso-back-pelvis": (),
    "neck-shoulders": ("torso-back-pelvis",),
    "upper-arms-elbows": ("torso-back-pelvis",),
    "thighs-knees": ("torso-back-pelvis",),
    "tail": ("torso-back-pelvis",),
    "head-face-ears": ("neck-shoulders",),
    "forearms-wrists": ("upper-arms-elbows",),
    "lower-legs-ankles-feet": ("thighs-knees",),
    "hands-digits": ("forearms-wrists",),
    "upper-garments": ("torso-back-pelvis", "neck-shoulders",
                       "upper-arms-elbows", "forearms-wrists"),
    "trousers-sash-panels": ("torso-back-pelvis", "thighs-knees",
                             "lower-legs-ankles-feet", "tail"),
    "accessories": ("head-face-ears", "neck-shoulders", "forearms-wrists",
                    "hands-digits", "lower-legs-ankles-feet",
                    "upper-garments", "trousers-sash-panels"),
})

#: The ordered per-component production loop. Closed.
STAGES: tuple[str, ...] = (
    "bind_source", "inspect_source", "map_construction", "rest_form",
    "functional_surface", "topology_interface", "uv_bake", "rig_weights",
    "motion", "matched_review", "visual_decision", "freeze",
)

#: Stages a technical receipt can prove. `visual_decision` is Gary's and
#: `freeze` is the publication itself; neither is a receipt a producer
#: writes about its own work.
TECHNICAL_STAGES: tuple[str, ...] = tuple(
    s for s in STAGES if s not in ("visual_decision", "freeze"))


@dataclass(frozen=True, slots=True)
class InterfaceSpec:
    kind: str                       # "seam" | "attachment"
    between: tuple[str, str]
    owner: str
    what: str


def _seam(a, b, owner, what):
    return InterfaceSpec("seam", (a, b), owner, what)


def _attach(a, b, owner, what):
    return InterfaceSpec("attachment", (a, b), owner, what)


INTERFACE_SPECS: MappingProxyType = MappingProxyType({
    "head-neck": _seam("head-face-ears", "neck-shoulders", "neck-shoulders",
                       "the neck loop the head terminates in"),
    "neck-torso": _seam("neck-shoulders", "torso-back-pelvis",
                        "torso-back-pelvis", "the base-of-neck loop"),
    "shoulder-left": _seam("neck-shoulders", "upper-arms-elbows",
                           "neck-shoulders", "left deltoid seam"),
    "shoulder-right": _seam("neck-shoulders", "upper-arms-elbows",
                            "neck-shoulders", "right deltoid seam"),
    "elbow-left": _seam("upper-arms-elbows", "forearms-wrists",
                        "upper-arms-elbows", "left elbow loop"),
    "elbow-right": _seam("upper-arms-elbows", "forearms-wrists",
                         "upper-arms-elbows", "right elbow loop"),
    "wrist-left": _seam("forearms-wrists", "hands-digits", "forearms-wrists",
                        "left wrist loop the hand copies"),
    "wrist-right": _seam("forearms-wrists", "hands-digits", "forearms-wrists",
                         "right wrist loop the hand copies"),
    "hip-left": _seam("torso-back-pelvis", "thighs-knees", "torso-back-pelvis",
                      "left hip loop"),
    "hip-right": _seam("torso-back-pelvis", "thighs-knees", "torso-back-pelvis",
                       "right hip loop"),
    "knee-left": _seam("thighs-knees", "lower-legs-ankles-feet", "thighs-knees",
                       "left knee loop"),
    "knee-right": _seam("thighs-knees", "lower-legs-ankles-feet",
                        "thighs-knees", "right knee loop"),
    "tail-root": _seam("torso-back-pelvis", "tail", "torso-back-pelvis",
                       "the tail root loop on the pelvis"),
    "upper-garments-torso": _attach("upper-garments", "torso-back-pelvis",
                                    "torso-back-pelvis",
                                    "vest and drape over the torso"),
    "upper-garments-shoulders": _attach("upper-garments", "neck-shoulders",
                                        "neck-shoulders",
                                        "shoulder drape attachment"),
    "upper-garments-arms": _attach("upper-garments", "upper-arms-elbows",
                                   "upper-arms-elbows",
                                   "vest armholes and drape clearance"),
    "upper-garments-forearms": _attach("upper-garments", "forearms-wrists",
                                       "forearms-wrists",
                                       "sleeve-free clearance at the forearm"),
    "trousers-pelvis": _attach("trousers-sash-panels", "torso-back-pelvis",
                               "torso-back-pelvis",
                               "waistband, sash and panel attachment"),
    "trousers-thighs": _attach("trousers-sash-panels", "thighs-knees",
                               "thighs-knees", "harem trouser clearance"),
    "trousers-lower-legs": _attach("trousers-sash-panels",
                                   "lower-legs-ankles-feet",
                                   "lower-legs-ankles-feet",
                                   "trouser hem at the ankle"),
    "trousers-tail": _attach("trousers-sash-panels", "tail", "tail",
                             "rear panel clearance for the tail root"),
    "accessories-head": _attach("accessories", "head-face-ears",
                                "head-face-ears",
                                "tiara, forehead gem and ear piercings"),
    "accessories-neck": _attach("accessories", "neck-shoulders",
                                "neck-shoulders",
                                "collar necklace and leaf medallion"),
    "accessories-forearms": _attach("accessories", "forearms-wrists",
                                    "forearms-wrists",
                                    "wristbands and the gold/black cuffs"),
    "accessories-hands": _attach("accessories", "hands-digits", "hands-digits",
                                 "rings"),
    "accessories-ankles": _attach("accessories", "lower-legs-ankles-feet",
                                  "lower-legs-ankles-feet", "anklets"),
    "accessories-upper-garments": _attach("accessories", "upper-garments",
                                          "upper-garments",
                                          "chest beads over the vest"),
    "accessories-trousers": _attach("accessories", "trousers-sash-panels",
                                    "trousers-sash-panels",
                                    "belt ornaments over the sash"),
})

#: What each component's authored surface covers. Names, not vertices.
OWNED_SURFACES: MappingProxyType = MappingProxyType({
    "head-face-ears": ("skull", "face", "muzzle", "nose", "eye-sockets",
                       "eyelids", "lips", "oral-cavity", "teeth", "tongue",
                       "eyes", "ears"),
    "neck-shoulders": ("neck", "trapezius", "deltoids", "clavicle-region"),
    "torso-back-pelvis": ("chest", "abdomen", "back", "pelvis", "buttocks",
                          "hidden-body-under-garments"),
    "upper-arms-elbows": ("upper-arm-left", "upper-arm-right", "elbow-left",
                          "elbow-right"),
    "forearms-wrists": ("forearm-left", "forearm-right", "wrist-left",
                        "wrist-right"),
    "hands-digits": ("palm-left", "palm-right", "dorsum-left",
                     "dorsum-right", "thumb-left", "thumb-right",
                     "index-left", "index-right", "middle-left",
                     "middle-right", "ring-left", "ring-right",
                     "little-left", "little-right", "claws"),
    "thighs-knees": ("thigh-left", "thigh-right", "knee-left", "knee-right"),
    "lower-legs-ankles-feet": ("shin-left", "shin-right", "calf-left",
                               "calf-right", "ankle-left", "ankle-right",
                               "foot-left", "foot-right", "toes-left",
                               "toes-right"),
    "tail": ("tail",),
    "upper-garments": ("vest", "shoulder-drape", "leaf-back-motif"),
    "trousers-sash-panels": ("harem-trousers", "waist-sash", "front-panel",
                             "back-panel"),
    "accessories": ("tiara", "forehead-gem", "ear-piercings",
                    "collar-necklace", "leaf-medallion", "chest-beads",
                    "armbands", "wristbands", "cuffs", "rings", "anklets",
                    "gemstones"),
})

#: Which census members each component authors FROM. Package/member
#: ids from contracts/source/lord-z-full-rebuild-v1.json; the old wrist
#: collars are NEGATIVE_CONTROL and appear nowhere here.
SOURCE_IDS: MappingProxyType = MappingProxyType({
    cid: ("meshy-full-body/model.glb",
          "reference-pack/ChatGPT Image Aug 25, 2026, 09_58_36 PM.png")
    for cid in COMPONENT_IDS if cid != "hands-digits"
} | {
    # Gary's ruling (order S6, lord-z seq 395): the Beeruz-era clothed generation is NOT a Lord Z source.  A garment's source is its refined B-pack design sheet (DESIGN_AUTHORITY) + the concept sheet.
    "trousers-sash-panels": ("void-pharaoh-v1/refined/B2_trousers.jpg", "void-pharaoh-v1/refined/B3_sash.jpg",
                             "reference-pack/ChatGPT Image Aug 25, 2026, 09_58_36 PM.png"),
    "upper-garments": ("void-pharaoh-v1/refined/B6_vest.jpg", "void-pharaoh-v1/refined/B1_collar.jpg",
                       "reference-pack/ChatGPT Image Aug 25, 2026, 09_58_36 PM.png"),
    "accessories": ("void-pharaoh-v1/refined/B4_bands.jpg", "void-pharaoh-v1/refined/B5_jewelry.jpg",
                    "reference-pack/ChatGPT Image Aug 25, 2026, 09_58_36 PM.png"),
    "hands-digits": ("meshy-hand4a-right/model.glb",
                     "p1-ladder-v4-p-8k/left/candidate.blend",
                     "p1-ladder-v4-p-8k/right/candidate.blend",
                     "hand-rebuild-pack-v1/00-approved-visual-anchor.png"),
})


def interfaces_of(component_id: str) -> tuple[str, ...]:
    return tuple(iid for iid, spec in INTERFACE_SPECS.items()
                 if component_id in spec.between)


def neighbors_of(component_id: str) -> tuple[str, ...]:
    out = []
    for spec in INTERFACE_SPECS.values():
        if component_id in spec.between:
            other = spec.between[1] if spec.between[0] == component_id \
                else spec.between[0]
            if other not in out:
                out.append(other)
    return tuple(out)


def visual_gate(component_id: str) -> str:
    if component_id not in COMPONENT_IDS:
        raise KeyError(component_id)
    return f"GATE-LZ-COMPONENT-{component_id.upper()}-VISUAL"


ASSEMBLY_VISUAL_GATE = "GATE-LZ-ASSEMBLY-PC-VISUAL"


def foundation_digest_of(doc) -> str:
    """The foundation's identity: sha256 over its canonical JSON. Never
    stored in the document, so the document cannot contain itself."""
    return hashlib.sha256(canonical_json(doc).encode("utf-8")).hexdigest()


def _construction_fields(component_id: str) -> dict:
    """Garment/item declarations. Values are the design's intent and the
    stages that must COMPLETE them; a painted region satisfies none."""
    if COMPONENT_KIND[component_id] == "anatomy":
        return {}
    common = {
        "separate_mesh_required": True,
        "body_must_exist_beneath": True,
        "deformation_owner": component_id,
        "clearance": {"minimum_m": 0.004,
                      "why": "no interpenetration at rest or in the "
                             "scoped pose set"},
    }
    if component_id == "upper-garments":
        return common | {
            "panels": ["vest-front-left", "vest-front-right", "vest-back",
                       "shoulder-drape-left", "shoulder-drape-right"],
            "seams": ["vest-side-left", "vest-side-right",
                      "vest-shoulder-left", "vest-shoulder-right",
                      "drape-to-vest"],
            "openings": ["neck", "armhole-left", "armhole-right", "hem"],
            "layer_order": ["torso-back-pelvis", "upper-garments",
                            "accessories"],
            "attachment_points": ["upper-garments-torso",
                                  "upper-garments-shoulders",
                                  "upper-garments-arms",
                                  "upper-garments-forearms"],
            "body_coverage": ["torso", "upper-arms"],
        }
    if component_id == "trousers-sash-panels":
        return common | {
            "panels": ["trouser-left", "trouser-right", "waist-sash",
                       "front-panel", "back-panel"],
            "seams": ["inseam-left", "inseam-right", "outseam-left",
                      "outseam-right", "crotch", "waistband"],
            "openings": ["waist", "hem-left", "hem-right", "tail-opening"],
            "layer_order": ["torso-back-pelvis", "thighs-knees",
                            "lower-legs-ankles-feet", "trousers-sash-panels",
                            "accessories"],
            "attachment_points": ["trousers-pelvis", "trousers-thighs",
                                  "trousers-lower-legs", "trousers-tail"],
            "body_coverage": ["pelvis", "thighs", "lower-legs"],
        }
    return common | {
        "panels": ["tiara", "forehead-gem", "ear-piercings",
                   "collar-necklace", "leaf-medallion", "chest-beads",
                   "armband-left", "armband-right", "wristband-left",
                   "wristband-right", "cuff-left", "cuff-right", "rings",
                   "anklet-left", "anklet-right"],
        "seams": [],
        "openings": ["cuff-left-wrist", "cuff-right-wrist"],
        "layer_order": ["anatomy", "upper-garments", "trousers-sash-panels",
                        "accessories"],
        "attachment_points": ["accessories-head", "accessories-neck",
                              "accessories-forearms", "accessories-hands",
                              "accessories-ankles",
                              "accessories-upper-garments",
                              "accessories-trousers"],
        "body_coverage": [],
        "cuff_rule": "a cuff is removable: removing it must still expose "
                     "a welded manifold wrist. It may cover a valid join "
                     "and can never provide one.",
    }


def derive_plans(foundation_doc, foundation_sha256: str) -> dict:
    """The twelve plan documents, deterministically, from one foundation."""
    plans = {}
    for cid in COMPONENT_IDS:
        interface_ids = list(interfaces_of(cid))
        protected = []
        for iid in interface_ids:
            row = foundation_doc["interfaces"][iid]
            a, b = row["between"]
            other = b if a == cid else a
            if other not in protected:
                protected.append(other)
        plans[cid] = {
            "schema": PLAN_SCHEMA,
            "avatar_id": AVATAR_ID,
            "lineage_id": LINEAGE_ID,
            "component_id": cid,
            "kind": COMPONENT_KIND[cid],
            "foundation_sha256": foundation_sha256,
            "source_ids": list(SOURCE_IDS[cid]),
            "owned_surfaces": list(OWNED_SURFACES[cid]),
            "protected_neighbors": protected,
            "interface_ids": interface_ids,
            "depends_on": list(DEPENDENCIES[cid]),
            "bilateral": list(BILATERAL.get(cid, ())),
            "required_stages": list(STAGES),
            "construction": _construction_fields(cid),
            "visual_gate": visual_gate(cid),
            "package_namespace": f"{PACKAGE_ROOT}/{cid}/",
            "pin_path": f"{CONTRACTS_DIR}/packages/{cid}.json",
            "version_pin_dir": f"{CONTRACTS_DIR}/packages/{cid}/",
            "review_selector": f"runtime/lord-z/reviews/{cid}.json",
            "correction_selector": f"runtime/lord-z/corrections/{cid}.json",
        }
    return plans


def derive_assembly(foundation_doc, foundation_sha256: str) -> dict:
    return {
        "schema": ASSEMBLY_SCHEMA,
        "avatar_id": AVATAR_ID,
        "lineage_id": LINEAGE_ID,
        "foundation_sha256": foundation_sha256,
        "inputs": list(COMPONENT_IDS),
        "input_pins": {cid: f"{CONTRACTS_DIR}/packages/{cid}.json"
                       for cid in COMPONENT_IDS},
        "join_interfaces": [iid for iid, spec in INTERFACE_SPECS.items()
                            if spec.kind == "seam"],
        "attachment_interfaces": [iid for iid, spec in INTERFACE_SPECS.items()
                                  if spec.kind == "attachment"],
        "anatomical_join": [cid for cid in COMPONENT_IDS
                            if COMPONENT_KIND[cid] == "anatomy"],
        "separate_meshes": [cid for cid in COMPONENT_IDS
                            if COMPONENT_KIND[cid] != "anatomy"],
        "may": {
            "place_in_common_frame": True,
            "join_declared_interface_loops": True,
            "bind_shared_skeleton_materials_runtime": True,
            "produce_new_immutable_candidate": True,
        },
        "may_not": {
            "global_remesh": False,
            "decimate": False,
            "move_protected_vertices": False,
            "change_source_identity": False,
            "reuse_old_body_collars": False,
            "hide_failed_seam_behind_cuff": False,
            "treat_technical_pass_as_visual_approval": False,
        },
        "shape_key_policy": "union of names across anatomical inputs; a "
                            "missing key contributes Basis; seam deltas "
                            "must agree within tolerance or refuse",
        "seam_delta_tolerance_m": 0.0005,
        "visual_gate": ASSEMBLY_VISUAL_GATE,
        "selector_path": f"{CONTRACTS_DIR}/assembled-pc.json",
        "version_pin_dir": f"{CONTRACTS_DIR}/assemblies/",
        "staging_namespace": f"{PACKAGE_ROOT}/.assembly-incoming/",
        "budgets": dict(foundation_doc["budgets"]),
    }
