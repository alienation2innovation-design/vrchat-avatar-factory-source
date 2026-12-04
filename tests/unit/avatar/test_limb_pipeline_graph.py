"""The limb pipeline as a declared contract, on the engine that exists.

Gary's requirement from the outset: every stage has a contract, and a
later stage may not silently compensate for an earlier-stage failure.
`factory/avatar/depgraph.py` already computes exactly that -- it was
built for `lord-zyvrax-parity` and `bone-move-intention` and nobody had
pointed it at the limbs. This is the third pipeline. Nothing in the
engine is modified, extended or worked around; it is loaded and used.

WHERE THE AUTHORITATIVE DOCUMENT LIVES, AND WHY IT IS HERE.
`tools/af/pipelinecontracts.py` keeps its two documents as module
constants in `factory/avatar/depgraph.py` and emits the contract from
them, because both are TRANSCRIPTIONS of code that already exists
(`parity.LINKS`, and the documented bone-move intention). The limb
pipeline transcribes nothing: no module in `factory/` walks limb
stages, so there is no code for a constant to be authoritative over.
It also cannot live in `depgraph.py` or `pipelinecontracts.py` --
lane `z-limb-depgraph` owns neither file.

So the discipline is kept and the location moves: the constant below is
authoritative, `render()` emits the contract from it, and
`test_the_committed_contract_matches_the_document` compares the
committed bytes to `render()`. Editing one without the other names the
drift, which is the property that mattered. Regenerate outside pytest,
the way the other regeneration commands in this repo are run:

    python tests/unit/avatar/test_limb_pipeline_graph.py --write

`docs/r14/ZYVRAX-LIMB-DEPGRAPH.md` carries the proposed relocation into
`depgraph.py` + `pipelinecontracts.py` for the Lead to apply.

TWO CORRECTIONS TO THE BRIEF, both proved below rather than asserted.

1. The brief calls the per-node prose `digit_blind_spots`. The engine's
   key -- in `depgraph.DIGEST_BLIND_SPOTS`, in `evaluate_composed`, and
   in both committed contracts -- is `digest_blind_spots`. It is a
   DIGEST blind spot: what a hash cannot see. Spelling it the brief's
   way would have filed the limb annotations under a key no reader and
   no existing test looks at.

2. The brief says `domain_gates` and the blind spots are "annotations
   for a reader; neither is read back by `graph_from_document`". That
   was true when this file was written and the consequence was sharper
   than the sentence sounds: `depgraph.DOMAIN_GATES` is a GLOBAL
   registry keyed by node_id, it knew none of these node ids, so
   `evaluate_composed` treated every gated limb node as UNGATED and
   reported it CURRENT on a digest alone -- the exact failure
   `compose_status` was written to prevent, reintroduced for this
   pipeline by where the registry lived.

   SETTLED by lane z-domain-gates: the loader now carries
   `domain_gates`, `gates_for` takes the node and unions the
   declaration with the registry floor, and the two tests that pinned
   the defect have been replaced by their opposites --
   `test_every_limb_nodes_declared_gates_now_reach_the_engine` and
   `test_the_gate_annotations_are_read_back_into_the_graph`. See
   docs/r14/ZYVRAX-DOMAIN-GATES.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from factory.avatar import depgraph as D

REPO = Path(__file__).resolve().parents[3]
CONTRACT_DIR = REPO / "contracts" / "pipeline"

LIMB_PIPELINE_ID = "lord-zyvrax-limb"
CONTRACT_VERSION = "zyvrax-limb/1"

_SOURCE = ("tests/unit/avatar/test_limb_pipeline_graph.py"
           "::LIMB_PIPELINE_DOCUMENT")


# =====================================================================
# THE DOCUMENT
# =====================================================================
#
# Engine-read keys, and only these: node_id, produces, depends_on,
# identity_inputs, carry_forward, human_result. Everything else on a
# node is an annotation for the operator and for the lane that builds
# the stage. `graph_from_document` ignores unknown keys, which is why
# the drift guard compares the LOADED GRAPH as well as the bytes.

_NODES = [
    {
        "node_id": "reference_authority",
        "stage": "Reference authority lock",
        "produces": "the locked reference set governing limb form, with "
                    "authority declared PER FEATURE",
        "depends_on": [],
        "identity_inputs": ["concept_sheet.sha256", "master.sha256",
                            "authority_hierarchy.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "none: this is the root of the limb pipeline",
        "source_generation": "master.sha256[:12] of the approved master",
        "owned_blender_data": "none. This stage opens no .blend",
        "mutable_region": "none. It writes a lock, not geometry",
        "forbidden_data": "any .blend, and any averaging of the sheet "
                          "with the master: a midpoint is a shape "
                          "neither artefact contains",
        "expected_output": "contracts/reference/zyvrax-limb-source-lock"
                           ".json with every authority_conflict resolved",
        "measurements": [
            "sheet cap fit: 24 lateral-contour points to a circle at "
            "radius 40.21 px = 107.4 mm, rms residual 0.62 px, max 1.45 "
            "px (docs/r10 3b)",
            "sheet-derived deltoid cap depth 97.0 mm from a 534 mm "
            "bideltoid (docs/r10 5.1)"],
        "render_outputs": ["the three-way silhouette board: master vs "
                           "concept sheet vs current candidate (Z2-R)"],
        "tests": ["tests/unit/motion/test_measure_provenance.py"],
        "required_previous_stage": None,
        "hash_binding": "identity_digest over concept_sheet.sha256, "
                        "master.sha256 and authority_hierarchy.sha256",
        "provenance": "docs/r14/ZYVRAX-AUTHORITY-HIERARCHY.md, Gary's "
                      "ruling of 2026-09-03",
        "rollback_input": "the previous zyvrax-limb-source-lock.json",
        "stop_criteria": [
            "a feature whose authority is unresolved: STOP, do not pick",
            "a region with no primary view is recorded REFERENCE GAP / "
            "UNMEASURED and never silently upgraded to grounded"],
        "domain_gates": ["authority_resolved_per_feature",
                         "reference_gaps_declared"],
        "digest_blind_spots": [
            "A DIGEST CANNOT SEE WHICH ARTEFACT WINS. Both files can be "
            "byte-current while the lock names the wrong one as primary "
            "for muscular volume, which is the exact conflict "
            "ZYVRAX-AUTHORITY-HIERARCHY.md had to be ruled on",
            "six regions (axilla, wrist, thumb, index, middle, little) "
            "have no primary view at all; their absence is not a hash "
            "mismatch and no digest will ever report it"],
    },
    {
        "node_id": "limb_source",
        "stage": "Limb source master",
        "produces": "the promoted master .blend the limb work starts "
                    "from",
        "depends_on": ["reference_authority"],
        "identity_inputs": ["master.sha256", "source_generation"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "source_generation",
        "source_generation": "source_generation",
        "owned_blender_data": "the whole master; read-only at this stage",
        "mutable_region": "none",
        "forbidden_data": "builds/_work/lord-beeruz/CURRENT-PC-MASTER"
                          ".json and every existing generation "
                          "directory: this stage points at a master, it "
                          "does not mutate one",
        "expected_output": "a master pointer whose disk bytes agree "
                           "with it",
        "measurements": ["master.sha256", "component count"],
        "render_outputs": [],
        "tests": ["tests/unit/motion/test_candidate_master.py",
                  "tests/unit/avatar/test_identity.py"],
        "required_previous_stage": "reference_authority",
        "hash_binding": "identity_digest over master.sha256 and "
                        "source_generation",
        "provenance": "provenance.master_pointer",
        "rollback_input": "the previously promoted master",
        "stop_criteria": ["pointer and disk disagree: BROKEN, not STALE"],
        "domain_gates": ["pointer_matches_disk"],
        "digest_blind_spots": [
            "A DIGEST CANNOT SEE WHICH CHARACTER A FILE IS. Two "
            "different avatars hash differently and that says nothing "
            "about identity; naming and ancestry are "
            "factory/avatar/identity.py's job, never a hash and never a "
            "coordinate"],
    },
    {
        "node_id": "rig_landmarks",
        "stage": "Limb rig landmarks",
        "produces": "the limb landmark set: clavicle root, clavicle "
                    "endpoint, shoulder joint, elbow, wrist, and the "
                    "digit joints that do not exist yet",
        "depends_on": ["limb_source"],
        "identity_inputs": ["master.sha256",
                            "limb_landmark_contract.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "source_generation",
        "source_generation": "source_generation",
        "owned_blender_data": "the landmark artifact only; no mesh, no "
                              "armature",
        "mutable_region": "the limb rows of the landmark artifact",
        "forbidden_data": "face_landmarks.json and the cranial ids in "
                          "rc1g/contracts.LANDMARKS",
        "expected_output": "limb landmark rows including the digit "
                           "landmarks the repository has none of",
        "measurements": ["clavicle root position",
                         "shoulder joint height and lateral position",
                         "axilla height",
                         "the 243.427 mm generic-humanoid offset, as a "
                         "SANITY CHECK and never as a translation"],
        "render_outputs": ["a landmark overlay on the five ruling "
                           "poses"],
        "tests": ["tests/unit/avatar/test_placement.py",
                  "MISSING: no test asserts a limb landmark set is "
                  "complete, because no limb landmark set exists"],
        "required_previous_stage": "limb_source",
        "hash_binding": "identity_digest over master.sha256 and "
                        "limb_landmark_contract.sha256",
        "provenance": "docs/r14/ZYVRAX-SHOULDER-ROOT.md and "
                      "docs/r14/ZYVRAX-RULING-LOW-SHOULDER.md",
        "rollback_input": "the previous limb landmark artifact",
        "stop_criteria": [
            "the shoulder root is placed to satisfy the generic 243.427 "
            "mm offset rather than the reference silhouette: STOP. Gary "
            "ruled that number diagnostic evidence, not artistic "
            "authority",
            "a digit landmark is absent: STOP before the hand stages"],
        "domain_gates": ["shoulder_root_placement", "axilla_height",
                         "digit_landmarks_present"],
        "digest_blind_spots": [
            "THE STAGE THE BRIEF NAMES: bad shoulder-root placement "
            "fails HERE, and a digest cannot see it. The landmark "
            "artifact can hash perfectly while the root sits 243 mm "
            "from where the reference silhouette puts it",
            "the root is not misplaced by default -- Z2-A measured it "
            "as a high-gain lever at 0.94-1.00 follow, so a small "
            "landmark error reaches the whole cap. That gain is a "
            "behavioural fact no hash carries"],
    },
    {
        "node_id": "limb_armature",
        "stage": "Limb armature",
        "produces": "the limb bones of the 48-bone core, built from the "
                    "landmarks",
        "depends_on": ["rig_landmarks", "instrument:arm.range"],
        "identity_inputs": ["limb_landmarks.digest",
                            "skeleton_contract.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "source_generation",
        "source_generation": "source_generation",
        "owned_blender_data": "the armature object; edit bones for the "
                              "limb chain only",
        "mutable_region": "Shoulder, UpperArm, LowerArm, Hand and the "
                          "four digit chains, both sides",
        "forbidden_data": "spine, head and leg bones; the four-digit "
                          "core is owner-permanent at 48 bones, not 54",
        "expected_output": "an armature whose limb chain matches the "
                           "landmark set bone for bone",
        "measurements": ["bone lengths per side",
                         "bilateral bone-length symmetry",
                         "reach envelope cells"],
        "render_outputs": ["the bone board for the limb chain"],
        "tests": ["tests/unit/motion/test_reachcheck.py",
                  "tests/unit/motion/test_envelope_matrix.py",
                  "tests/unit/motion/test_four_digit_invariant.py"],
        "required_previous_stage": "rig_landmarks",
        "hash_binding": "identity_digest over limb_landmarks.digest and "
                        "skeleton_contract.sha256",
        "provenance": "blender_scripts/builder/v2/skeleton2.py is "
                      "ground truth for the core",
        "rollback_input": "the previous armature",
        "stop_criteria": [
            "a fifth digit appears: STOP. 1 opposable thumb + 3 fingers "
            "is canon and the count is not a preference",
            "the reach envelope reports a failed IK cell"],
        "domain_gates": ["reach_envelope_clear", "bilateral_bone_symmetry",
                         "digit_count_is_four"],
        "digest_blind_spots": [
            "bilateral bone-length symmetry of 0.000201 mm is a STATIC "
            "fact. It is not posed-deformation proof and must never be "
            "quoted as one",
            "an instrument reference is not a node: instrument:arm.range "
            "produces nothing here and its status has to arrive in the "
            "fact set. Unanswered, it is UNPROVEN, never satisfied"],
    },
    {
        "node_id": "shoulder_girdle",
        "stage": "Shoulder girdle geometry",
        "produces": "the clavicle-to-scapula surface and its chest and "
                    "back integration",
        "depends_on": ["rig_landmarks"],
        "identity_inputs": ["master.sha256", "limb_landmarks.digest",
                            "girdle_spec.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "source_generation",
        "source_generation": "source_generation",
        "owned_blender_data": "Beeruz_Body vertex positions inside the "
                              "girdle ROI",
        "mutable_region": "the girdle ROI: positions only",
        "forbidden_data": "faces, UVs, vertex order, and every vertex "
                          "outside the ROI, which stays byte-identical",
        "expected_output": "a continuous chest/back-to-shoulder surface "
                           "with a natural clavicle-to-deltoid "
                           "transition",
        "measurements": ["clavicle-to-deltoid transition continuity",
                         "axilla height", "shoulder line"],
        "render_outputs": ["arms down, T-pose, 90-degree abduction, "
                           "forward raise, elbow 90 -- the five ruling "
                           "poses, rendered identically"],
        "tests": ["MISSING: no girdle authoring stage exists. "
                  "blender_scripts/authoring/lb_retopo/s3_limbs.py is an "
                  "AUDIT, not an authoring stage"],
        "required_previous_stage": "rig_landmarks",
        "hash_binding": "identity_digest over master.sha256, "
                        "limb_landmarks.digest and girdle_spec.sha256",
        "provenance": "the axilla engine "
                      "(builder/v2/axilla_anatomy.py + "
                      "axilla_topology.py) as a design PATTERN; its ROI "
                      "and loop structure are the procedural body's, "
                      "not Zyvrax's",
        "rollback_input": "the pre-girdle mesh",
        "stop_criteria": [
            "any vertex outside the ROI moves at all",
            "a landmark vertex is displaced"],
        "domain_gates": ["roi_boundary_frozen", "axilla_height",
                         "surface_continuity"],
        "digest_blind_spots": [
            "A DIGEST CANNOT SEE A POSE. Every committed sil_* number "
            "in docs/r14/evidence/z-blender-1/ is HANG and the probe is "
            "REST -- 50.370 mm of bideltoid between them. A girdle "
            "measured in one pose and certified against the other is "
            "arithmetically green and physically wrong",
            "'reads low-shouldered or stuck' is criterion 1 of eleven "
            "and not one of the eleven is a distance"],
    },
    {
        "node_id": "deltoid_shell",
        "stage": "Deltoid cap",
        "produces": "the deltoid cap surface: the lateral bulge the "
                    "master does not have",
        "depends_on": ["shoulder_girdle", "instrument:limb.silhouette"],
        "identity_inputs": ["shoulder_girdle.digest",
                            "deltoid_spec.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "shoulder_girdle.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "Beeruz_Body vertex positions inside the "
                              "deltoid ROI",
        "mutable_region": "the deltoid ROI: positions only",
        "forbidden_data": "faces, UVs, vertex order, the girdle ROI",
        "expected_output": "a visible capped deltoid with a convincing "
                           "deltoid-to-biceps/triceps transition",
        "measurements": ["bideltoid width, spec target 534.0 mm",
                         "deltoid cap depth, spec target 97.0 mm",
                         "joint separation",
                         "committed: sil_current 598.646 / 93.873 / "
                         "410.900; sil_s3 and sil_candidate 519.708 / "
                         "89.843 / 340.022 -- all HANG pose"],
        "render_outputs": ["the five ruling poses against the canonical "
                           "references"],
        "tests": ["tests/unit/motion/test_limb_silhouette_probe.py",
                  "tests/unit/motion/test_c16_arm_silhouette.py",
                  "MISSING: rescued/p3_silhouette.py is the only "
                  "instrument in the repository that can see the "
                  "deltoid at all and it is NOT productionised"],
        "required_previous_stage": "shoulder_girdle",
        "hash_binding": "identity_digest over shoulder_girdle.digest and "
                        "deltoid_spec.sha256",
        "provenance": "CONCEPT SHEET IS PRIMARY for deltoid volume; the "
                      "approved master is not authority here",
        "rollback_input": "the post-girdle, pre-deltoid mesh",
        "stop_criteria": [
            "cap depth is chased by moving the root rather than "
            "building the cap: STOP",
            "the sheet and the master are averaged: STOP"],
        "domain_gates": ["bideltoid_width", "deltoid_cap_depth",
                         "silhouette_pose_declared"],
        "digest_blind_spots": [
            "THE STAGE THE BRIEF NAMES: a bad deltoid must fail HERE, "
            "before weights. It is upstream of limb_weights in this "
            "graph so a moved deltoid makes the weights STALE by "
            "computation rather than by intention",
            "A WEIGHT-ATTRIBUTED PROBE IS BLIND TO THE CAP. The station "
            "probe attributes a vertex by dominant skin weight and the "
            "cap's outer surface is shared with Shoulder/Chest, so the "
            "instrument most likely to be reached for cannot see "
            "precisely the mass the spec asks for",
            "every committed cap number is HANG pose; the probe is REST"],
    },
    {
        "node_id": "upper_arm",
        "stage": "Upper arm shell",
        "produces": "the humerus shell: biceps and triceps volume and "
                    "the taper into the elbow",
        "depends_on": ["deltoid_shell"],
        "identity_inputs": ["deltoid_shell.digest",
                            "upper_arm_spec.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "deltoid_shell.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "Beeruz_Body vertex positions in the "
                              "upper-arm ROI",
        "mutable_region": "the upper-arm ROI: positions only",
        "forbidden_data": "the deltoid ROI and the forearm ROI",
        "expected_output": "muscular fullness per the concept sheet, "
                           "not the master's near-uniform tube",
        "measurements": ["shell cross-sections along the humerus",
                         "upper-arm circumference profile"],
        "render_outputs": ["the five ruling poses"],
        "tests": ["tests/unit/motion/test_limb_instruments.py"],
        "required_previous_stage": "deltoid_shell",
        "hash_binding": "identity_digest over deltoid_shell.digest and "
                        "upper_arm_spec.sha256",
        "provenance": "CONCEPT SHEET IS PRIMARY for upper-arm muscular "
                      "fullness",
        "rollback_input": "the post-deltoid mesh",
        "stop_criteria": ["the arm reads as a long thin tube: that is "
                          "the rejected candidate's description and the "
                          "master's own"],
        "domain_gates": ["upper_arm_fullness", "elbow_taper"],
        "digest_blind_spots": [
            "'muscular fullness' is a silhouette judgement against a "
            "drawing. No hash of vertex positions decides it, and the "
            "master hashing correctly is the reason the conflict needed "
            "a ruling rather than a measurement"],
    },
    {
        "node_id": "forearm",
        "stage": "Forearm shell",
        "produces": "the forearm shell and its twist region",
        "depends_on": ["upper_arm"],
        "identity_inputs": ["upper_arm.digest", "forearm_spec.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "upper_arm.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "Beeruz_Body vertex positions in the "
                              "forearm ROI",
        "mutable_region": "the forearm ROI: positions only",
        "forbidden_data": "the upper-arm ROI and the wrist ROI",
        "expected_output": "a muscular taper per the sheet, with enough "
                           "loops in the twist zone to deform",
        "measurements": ["forearm taper profile",
                         "loop count in the twist zone"],
        "render_outputs": ["the five ruling poses, plus wrist roll"],
        "tests": ["tests/unit/motion/test_wrist_roll_carry_live.py",
                  "tests/unit/motion/test_topology.py"],
        "required_previous_stage": "upper_arm",
        "hash_binding": "identity_digest over upper_arm.digest and "
                        "forearm_spec.sha256",
        "provenance": "CONCEPT SHEET IS PRIMARY for forearm muscular "
                      "taper",
        "rollback_input": "the post-upper-arm mesh",
        "stop_criteria": ["fewer than three loops in the twist zone"],
        "domain_gates": ["forearm_taper", "twist_zone_loops"],
        "digest_blind_spots": [
            "loop COUNT is measurable; whether the loops are where a "
            "twist actually needs them is a deformation fact that only "
            "a posed render shows"],
    },
    {
        "node_id": "wrist",
        "stage": "Wrist",
        "produces": "the wrist transition between forearm and palm",
        "depends_on": ["forearm"],
        "identity_inputs": ["forearm.digest", "wrist_spec.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "forearm.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "Beeruz_Body vertex positions in the "
                              "wrist ROI",
        "mutable_region": "the wrist ROI: positions only",
        "forbidden_data": "the forearm ROI and the palm ROI",
        "expected_output": "the MINIMUM ANATOMICALLY NECESSARY wrist, "
                           "flagged as a reference-gap region",
        "measurements": ["wrist width and depth", "rest clearance"],
        "render_outputs": ["wrist roll, flagged REFERENCE GAP in the "
                           "matched visual packet"],
        "tests": ["tests/unit/motion/test_rest_clearance.py"],
        "required_previous_stage": "forearm",
        "hash_binding": "identity_digest over forearm.digest and "
                        "wrist_spec.sha256",
        "provenance": "NO AUTHORITATIVE PRIMARY VIEW. Gary's ruling: "
                      "report UNMEASURED / REFERENCE GAP, derive the "
                      "minimum anatomically necessary, and flag it",
        "rollback_input": "the post-forearm mesh",
        "stop_criteria": [
            "the gap is filled by midpointing, by a posed original, or "
            "by relabelling an ANATOMY_PRIOR as a REFERENCE_PIXEL: "
            "STOP. That last is criterion 7 of the reference-grounding "
            "gate and Gary's ruling did not touch it"],
        "domain_gates": ["reference_gap_flagged", "rest_clearance"],
        "digest_blind_spots": [
            "THE HOLE IS THE POINT: this region has no primary view, so "
            "there is nothing for a digest to be compared against. A "
            "current hash here means 'unchanged since the last "
            "ungrounded guess', not 'grounded'"],
    },
    {
        "node_id": "palm",
        "stage": "Palm shell and metacarpal structure",
        "produces": "the palm shell, the metacarpal structure and the "
                    "knuckle line",
        "depends_on": ["wrist", "instrument:hand.palm"],
        "identity_inputs": ["wrist.digest", "palm_spec.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "wrist.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "Beeruz_Body vertex positions in the palm "
                              "ROI",
        "mutable_region": "the palm ROI: positions only",
        "forbidden_data": "the wrist ROI, and every digit ROI",
        "expected_output": "a palm with measurable width and depth, and "
                           "a metacarpal structure to hang four digits "
                           "off",
        "measurements": [
            "palm width and depth: UNMEASURED on the current master. "
            "Z1-A proved the REGRESSION -- on a synthetic hand skinned "
            "the way the real one is, the rescued selector returns an "
            "empty set and the new selector returns a six-vertex palm "
            "of 70.0 mm x 24.0 mm. That is evidence about the selector, "
            "not about Beeruz_Body",
            "UV island count on Beeruz_Body: UNMEASURED"],
        "render_outputs": ["palm-down and palm-up boards"],
        "tests": ["tests/unit/motion/test_limb_instruments.py",
                  "tests/unit/motion/test_hand_system.py"],
        "required_previous_stage": "wrist",
        "hash_binding": "identity_digest over wrist.digest and "
                        "palm_spec.sha256",
        "provenance": "NO AUTHORITATIVE PRIMARY VIEW for individual "
                      "hand geometry; s1_scaffold.py allocates the hand "
                      "ONE sphere at the centroid, radius 0.070, gain "
                      "3.0, and s3_limbs.joint_sites() never names a "
                      "finger joint",
        "rollback_input": "the post-wrist mesh",
        "stop_criteria": [
            "palm width or depth cannot be measured on the master: "
            "STOP. A hand built on an unmeasurable palm cannot be "
            "certified, and an unmeasurable gate is a finding rather "
            "than a pass"],
        "domain_gates": ["palm_width_depth_measured",
                         "metacarpal_structure", "reference_gap_flagged"],
        "digest_blind_spots": [
            "THE STAGE THE BRIEF NAMES: a bad palm must fail HERE, "
            "before the thumb. thumb depends on palm in this graph, so "
            "a moved palm makes the thumb STALE by computation",
            "a null measurement and a passing measurement hash "
            "identically if the null is recorded as a value. The palm "
            "probe returning an EMPTY SET is how the selector defect "
            "survived: nothing distinguishes 'no vertices selected' "
            "from 'no vertices moved'"],
    },
    {
        "node_id": "thumb",
        "stage": "Thumb: CMC, base and web",
        "produces": "the opposable thumb, its carpometacarpal base and "
                    "the thumb web",
        "depends_on": ["palm"],
        "identity_inputs": ["palm.digest", "thumb_spec.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "palm.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "Beeruz_Body vertex positions in the "
                              "thumb ROI",
        "mutable_region": "the thumb ROI: positions only",
        "forbidden_data": "the palm ROI and the three finger ROIs",
        "expected_output": "a thumb that opposes, with a web that "
                           "deforms",
        "measurements": ["opposition angle", "pinch clearance",
                         "thumb bend axis"],
        "render_outputs": ["opposition, fist, point and pinch boards"],
        "tests": ["tests/unit/motion/test_c15_hand_opposition.py",
                  "tests/unit/motion/test_thumbsolve.py",
                  "tests/unit/motion/test_digit_axis.py",
                  "tests/unit/motion/test_pinch_boards.py"],
        "required_previous_stage": "palm",
        "hash_binding": "identity_digest over palm.digest and "
                        "thumb_spec.sha256",
        "provenance": "the art-direction banner c558209fdc0d2c3b is "
                      "SUPPORTING DESIGN INTENT ONLY. It establishes "
                      "that the thumb opposes; it does NOT define thumb "
                      "geometry and may not be used to derive one",
        "rollback_input": "the post-palm mesh",
        "stop_criteria": [
            "thumb geometry is derived from the banner: STOP",
            "the thumb is built before the palm is measurable: STOP"],
        "domain_gates": ["thumb_opposes", "thumb_web_deforms",
                         "reference_gap_flagged"],
        "digest_blind_spots": [
            "opposition is a POSED fact. A thumb can hash correctly in "
            "rest and fail to oppose in every pose that matters"],
    },
    {
        "node_id": "fingers",
        "stage": "Index, Middle, Little",
        "produces": "the three fingers, their knuckles and their "
                    "fingertip topology",
        "depends_on": ["palm"],
        "identity_inputs": ["palm.digest", "finger_spec.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "palm.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "Beeruz_Body vertex positions in the "
                              "three finger ROIs",
        "mutable_region": "the finger ROIs: positions only",
        "forbidden_data": "the palm ROI and the thumb ROI",
        "expected_output": "three fingers with MCP, PIP and DIP loops "
                           "that deform",
        "measurements": ["ring resolution per digit segment",
                         "loops in each joint zone"],
        "render_outputs": ["fist, point and spread boards"],
        "tests": ["tests/unit/motion/test_four_digit_invariant.py",
                  "tests/unit/motion/test_digit_count_probe.py",
                  "tests/unit/motion/test_topology.py"],
        "required_previous_stage": "palm",
        "hash_binding": "identity_digest over palm.digest and "
                        "finger_spec.sha256",
        "provenance": "1 opposable thumb + 3 fingers = 4 digits is "
                      "canon and owner-permanent",
        "rollback_input": "the post-palm mesh",
        "stop_criteria": [
            "a fourth finger appears: STOP",
            "s3_limbs.joint_sites() is relied on to densify a finger "
            "joint: it never names one"],
        "domain_gates": ["digit_count_is_four", "joint_zone_loops",
                         "reference_gap_flagged"],
        "digest_blind_spots": [
            "the digit-count probe fails its own control, so "
            "MASTER_DIGIT_COUNT is UNRESOLVED. A pipeline that treated "
            "an unresolved count as a passing one would certify the "
            "wrong hand",
            "fingers and thumb are SIBLINGS here, not a chain. A moved "
            "thumb must not invalidate the fingers, and this graph is "
            "the thing that says so"],
    },
    {
        "node_id": "limb_topology",
        "stage": "Limb topology audit",
        "produces": "the shoulder-to-fingertip topology certificate: "
                    "ring resolution, loop placement, deformation loops",
        "depends_on": ["thumb", "fingers"],
        "identity_inputs": ["thumb.digest", "fingers.digest",
                            "topology_contract.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "thumb.digest and fingers.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "reads the whole limb; writes only the "
                              "certificate",
        "mutable_region": "none. An audit does not author",
        "forbidden_data": "every ROI. s3_limbs.py's remedial subdivide "
                          "is authoring dressed as an audit and does "
                          "not belong at this stage",
        "expected_output": "a topology certificate for the whole limb, "
                           "with per-region rows",
        "measurements": ["MIN_RING_RESOLUTION per segment",
                         "MIN_LOOPS_IN_ZONE per joint zone"],
        "render_outputs": ["a wireframe board per region"],
        "tests": ["tests/unit/motion/test_topology.py"],
        "required_previous_stage": "thumb and fingers",
        "hash_binding": "identity_digest over thumb.digest, "
                        "fingers.digest and topology_contract.sha256",
        "provenance": "s3_limbs.py's two questions, generalised to "
                      "digit joints it never asked about",
        "rollback_input": "the previous topology certificate",
        "stop_criteria": ["any joint zone below its loop minimum"],
        "domain_gates": ["ring_resolution", "joint_zone_loops"],
        "digest_blind_spots": [
            "a certificate that PASSED and a certificate that was never "
            "run hash differently but read the same to anyone who only "
            "checks that a file is current"],
    },
    {
        "node_id": "limb_weights",
        "stage": "Limb weighting",
        "produces": "the shoulder-to-fingertip weight field, authored "
                    "rather than inherited from heat",
        "depends_on": ["limb_topology", "limb_armature",
                       "instrument:weight.mirror"],
        "identity_inputs": ["limb_topology.digest", "armature.digest",
                            "weight_method_contract.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "limb_topology.digest and armature.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "vertex groups for the limb chain",
        "mutable_region": "limb vertex groups only",
        "forbidden_data": "head vertex groups; the jaw_mask() and RIGID "
                          "assignments are head interventions and stay "
                          "head interventions",
        "expected_output": "authored clavicle, deltoid, twist, elbow, "
                           "forearm, wrist, palm and per-digit weights",
        "measurements": ["unweighted_vertices",
                         "bilateral weight-field mirror error",
                         "per-region weight sums"],
        "render_outputs": ["weight-paint boards per region"],
        "tests": ["tests/unit/motion/test_skin_classifier.py",
                  "MISSING: unweighted_vertices is produced at "
                  "g2_weights.py:310, g4_qa.py:197 and c1_tpose.py:219 "
                  "and NOTHING in factory/motion/gates.py reads any of "
                  "them",
                  "MISSING: no weight-field mirror check exists "
                  "anywhere in the repository"],
        "required_previous_stage": "limb_topology",
        "hash_binding": "identity_digest over limb_topology.digest, "
                        "armature.digest and "
                        "weight_method_contract.sha256",
        "provenance": "g2_weights.py:229 calls parent_set("
                      "type='ARMATURE_AUTO') and everything after it is "
                      "SUBTRACTIVE ONLY. Search that file for clavicle, "
                      "deltoid, twist, elbow, forearm or palm: zero hits",
        "rollback_input": "the previous weight field",
        "stop_criteria": [
            "weight explainability alone is offered as freeze proof: "
            "STOP. Z2-A reported 0 unexplained on a comparison where 85 "
            "immutable vertices moved up to 0.285 mm carrying limb "
            "weights of 0.0197 and below",
            "a freeze check asks WHICH BONE DOMINATES: STOP. Dominant-"
            "weight attribution once falsely convicted 1,640 torso "
            "vertices, none within 100 mm of a shoulder joint. The "
            "question is 'any nonzero weight on any bone you moved'"],
        "domain_gates": ["unweighted_vertices_zero",
                         "bilateral_weight_mirror",
                         "immutable_region_frozen",
                         "no_dominant_weight_attribution"],
        "digest_blind_spots": [
            "THE STAGE THE BRIEF NAMES: bad weights must fail HERE, "
            "before corrective shapes, and this graph puts "
            "corrective_shapes downstream so that is computed",
            "WEIGHT EXPLAINABILITY IS NOT FREEZE PROOF. 0 unexplained "
            "and 85 moved immutable vertices were the same run. A "
            "digest over the weight field cannot see a vertex that "
            "moved under a weight of 0.0197",
            "the mirror instrument does not exist, so "
            "instrument:weight.mirror is an external whose status must "
            "arrive in the fact set. Unanswered it is UNPROVEN, which "
            "is the honest reading and not a failure of this graph"],
    },
    {
        "node_id": "corrective_shapes",
        "stage": "Corrective deformation shapes",
        "produces": "the corrective shape keys and the poses that drive "
                    "them",
        "depends_on": ["limb_weights"],
        "identity_inputs": ["limb_weights.digest",
                            "corrective_pose_set.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "limb_weights.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "limb corrective shape keys",
        "mutable_region": "corrective shape keys only; the rest pose is "
                          "not a corrective",
        "forbidden_data": "the 61 face shape keys",
        "expected_output": "a corrective per pose in the declared "
                           "corrective set",
        "measurements": ["per-pose deviation before and after the "
                         "corrective"],
        "render_outputs": ["before/after boards for every corrective "
                           "pose"],
        "tests": ["MISSING: no limb corrective set exists to test"],
        "required_previous_stage": "limb_weights",
        "hash_binding": "identity_digest over limb_weights.digest and "
                        "corrective_pose_set.sha256",
        "provenance": "the head's shape-key discipline, generalised; "
                      "there is no limbparts.py",
        "rollback_input": "the weighted mesh with no correctives",
        "stop_criteria": [
            "a corrective is authored to hide a weighting defect: STOP. "
            "A later stage may not silently compensate for an earlier-"
            "stage failure, and that is the whole reason this graph "
            "exists"],
        "domain_gates": ["corrective_pose_coverage",
                         "no_upstream_compensation"],
        "digest_blind_spots": [
            "THE COMPENSATION CASE. A corrective that cancels a bad "
            "weight produces a mesh that looks right in exactly the "
            "poses that were corrected, and every digest in the chain "
            "is current. Only a reader who sees that limb_weights was "
            "not CURRENT when the corrective was authored catches it -- "
            "which is what this edge is for"],
    },
    {
        "node_id": "deform_evidence",
        "stage": "Posed deformation evidence",
        "produces": "the posed deformation attestation for the limb",
        "depends_on": ["corrective_shapes", "instrument:pose.harness"],
        "identity_inputs": [],
        "carry_forward": D.MOTION_FINGERPRINT,
        "contract_version": CONTRACT_VERSION,
        "input_generation": "corrective_shapes.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "none; it poses and measures",
        "mutable_region": "none",
        "forbidden_data": "the rest mesh",
        "expected_output": "a deformation record over the five ruling "
                           "poses plus the hand poses",
        "measurements": ["per-pose deviation", "self-intersection",
                         "motion fingerprint"],
        "render_outputs": ["the posed boards"],
        "tests": ["tests/unit/motion/test_poseboards.py",
                  "tests/unit/motion/test_fingerprint.py"],
        "required_previous_stage": "corrective_shapes",
        "hash_binding": "none. THIS NODE IS AN ATTESTATION, not bytes. "
                        "It declares no identity_inputs and its status "
                        "must arrive from an adapter",
        "provenance": "ledger.attestation, scoped to a generation",
        "rollback_input": "the previous attestation",
        "stop_criteria": ["the pose the evidence was taken in is not "
                          "recorded with the number: STOP"],
        "domain_gates": ["deformation_attested"],
        "digest_blind_spots": [
            "not digest-comparable at all: an attestation is a ledger "
            "row. This is the ONLY node in the limb pipeline entitled "
            "to carry forward, and only when the motion fingerprint is "
            "byte-identical AND the viewpoint is unchanged",
            "it is NOT a human_test_result. That row is strictly "
            "stricter, is bound to a candidate_id and a receipt, and is "
            "modelled by gary_visual_approval, which can never carry "
            "forward at all"],
    },
    {
        "node_id": "visual_packet",
        "stage": "Matched visual packet",
        "produces": "the matched visual packet Gary judges, with every "
                    "reference-gap region flagged as such",
        # BOTH EDGES ARE LOAD-BEARING, and the first one was missing
        # from this contract's first draft until the known-bad control
        # caught it. `deform_evidence` alone is not enough: it is the
        # one node in this pipeline entitled to CARRY FORWARD, so a
        # packet hanging off it inherits that entitlement and Gary's
        # approval survives a shoulder-root change. A render is a
        # picture of the MESH, so it depends on the mesh.
        "depends_on": ["corrective_shapes", "deform_evidence"],
        "identity_inputs": ["corrective_shapes.digest",
                            "render_recipe.sha256"],
        "contract_version": CONTRACT_VERSION,
        "input_generation": "corrective_shapes.digest",
        "source_generation": "source_generation",
        "owned_blender_data": "none; it renders",
        "mutable_region": "none",
        "forbidden_data": "any geometry edit made to improve a render",
        "expected_output": "identical renders of the five ruling poses "
                           "for candidate and reference, with axilla, "
                           "wrist, thumb, index, middle and little "
                           "labelled REFERENCE GAP",
        "measurements": ["camera parameters, recorded so the two sides "
                         "are comparable at all"],
        "render_outputs": ["the packet"],
        "tests": ["tests/unit/avatar/test_metadata.py"],
        "required_previous_stage": "corrective_shapes and deform_evidence",
        "hash_binding": "identity_digest over corrective_shapes.digest "
                        "and render_recipe.sha256",
        "provenance": "Gary's ruling: reference-gap regions are flagged "
                      "so he judges them AS reference-gap regions",
        "rollback_input": "the previous packet",
        "stop_criteria": [
            "a reference-gap region is shown without its flag: STOP",
            "the two sides were rendered with different cameras"],
        "domain_gates": ["reference_gaps_flagged", "pose_set_complete",
                         "cameras_identical"],
        "digest_blind_spots": [
            "A PNG HASH IS NOT PICTURE IDENTITY. Two packets can hash "
            "differently and show the same thing, or hash the same and "
            "have been made from different cameras if the recipe is "
            "what was hashed",
            "A DIGEST CANNOT SEE A CARRY-FORWARD IT INHERITED. Hanging "
            "this node off deform_evidence alone made Gary's approval "
            "survive a shoulder-root move, because the attestation "
            "carried forward on an unchanged fingerprint and the packet "
            "rode along behind it. The corrective_shapes edge is what "
            "closes that; the known-bad control found it, not review"],
    },
    {
        "node_id": "gary_visual_approval",
        "stage": "Gary's visual gate",
        "produces": "a recorded visual ruling on this candidate",
        "depends_on": ["visual_packet"],
        "identity_inputs": ["visual_packet.receipt_sha256"],
        "human_result": True,
        "contract_version": CONTRACT_VERSION,
        "input_generation": "the generation named in the receipt",
        "source_generation": "the generation named in the receipt",
        "owned_blender_data": "none",
        "mutable_region": "none",
        "forbidden_data": "everything. An approval writes a row",
        "expected_output": "an approval or a rejection, bound to one "
                           "candidate",
        "measurements": [],
        "render_outputs": [],
        "tests": ["tests/unit/avatar/test_human_test_gate.py"],
        "required_previous_stage": "visual_packet",
        "hash_binding": "the receipt, which is a digest over a body "
                        "that includes the source generation",
        "provenance": "GATE-LB-VR1-VISUAL approved the LOOK of one "
                      "master, 'and nothing else'",
        "rollback_input": "none. A ruling is not rolled back; a new one "
                          "is recorded",
        "stop_criteria": [
            "an approval is inherited across a generation: REFUSED at "
            "load time and again at evaluate time",
            "no agent records this. Gary is the visual gate"],
        "domain_gates": ["gary_approved"],
        "digest_blind_spots": [
            "THE RULE THAT MAY NEVER BE SOFTENED. A human result is "
            "bound to a candidate_id and a receipt_sha256, the receipt "
            "digests a body carrying the source generation, so a newer "
            "generation has a different receipt and does not inherit "
            "the older PASS. Declaring carry_forward here is a contract "
            "error, not a policy choice",
            "an approval of the LOOK does not convert a local "
            "anatomical deficiency into canon: that is what Gary had to "
            "rule when the approved master's tube arm nearly certified "
            "itself"],
    },
]

LIMB_PIPELINE_DOCUMENT = {
    "schema": D.GRAPH_SCHEMA,
    "pipeline_id": LIMB_PIPELINE_ID,
    "note": ("The Lord Zyvrax limb pipeline, shoulder to fingertip, as "
             "a declared dependency graph. The ordering exists so a "
             "failure is attributed where it belongs: a bad shoulder "
             "root fails at rig_landmarks, a bad deltoid fails before "
             "limb_weights, a bad palm fails before thumb, and bad "
             "weights fail before corrective_shapes. None of that is an "
             "intention here; it is a computation."),
    "nodes": _NODES,
}

_WHY = (
    "THE LIMB PRODUCTION CHAIN, AS A CONTRACT. Gary's requirement from "
    "the outset was that every stage has a contract and a later stage "
    "may not silently compensate for an earlier-stage failure. The "
    "engine that computes that already existed for "
    "`lord-zyvrax-parity` and `bone-move-intention`; nobody had pointed "
    "it at the limbs, which are the only region of this character with "
    "no purpose-built authoring pair at all. Ordering is the deliverable: "
    "corrective_shapes sits downstream of limb_weights so that "
    "'the corrective is hiding a weighting defect' is something the "
    "graph reports rather than something a reviewer has to notice.")

_HOW_TO_READ = (
    "`identity_inputs` are what a DIGEST can compare: if their "
    "canonical-JSON digest moves, the node is STALE and the report "
    "names which input moved. `domain_gates` are what a digest CANNOT "
    "see -- behavioural facts an adapter must measure. `depends_on` "
    "entries containing a colon are NAMESPACED EXTERNAL REFERENCES: "
    "instruments this pipeline does not produce, whose status must "
    "arrive in the fact set, and which are UNPROVEN until it does. "
    "THE GATES BELOW ARE ENFORCED. They were not when this contract "
    "was first filed: `depgraph.DOMAIN_GATES` is a global registry "
    "keyed by node_id, it contained four parity node ids and none of "
    "these, and `graph_from_document` dropped the declaration on load "
    "-- so `evaluate_composed` treated all eighteen gated nodes here as "
    "ungated and reported them CURRENT on a digest alone. Lane "
    "z-domain-gates made the declaration load-bearing: the loader "
    "carries `domain_gates` and `gates_for` unions it with the registry "
    "floor, so a node below whose gates no adapter has measured is "
    "UNPROVEN, never CURRENT. A contract may ADD gates here and may "
    "never remove one the engine already knows. "
    "docs/r14/ZYVRAX-DOMAIN-GATES.md records the change.")


def annotate(document: dict) -> dict:
    """The document plus the operator-facing header.

    The per-node annotations are already in the document, because
    `depgraph.gates_for` and `depgraph.DIGEST_BLIND_SPOTS` know none of
    these node ids -- which is itself the finding recorded above.
    """
    out = json.loads(json.dumps(document))
    out["authored_by"] = "lane z-limb-depgraph (AF-R14)"
    out["generated_by"] = ("tests/unit/avatar/test_limb_pipeline_graph"
                           ".py --write")
    out["why"] = _WHY
    out["how_to_read_this"] = _HOW_TO_READ
    return out


def render(document: dict = LIMB_PIPELINE_DOCUMENT) -> str:
    return json.dumps(annotate(document), indent=2) + "\n"


def limb_graph() -> dict:
    """The graph as the module declares it, never read from disk."""
    return D.graph_from_document(LIMB_PIPELINE_DOCUMENT,
                                 LIMB_PIPELINE_ID, source=_SOURCE)


def contract_file() -> Path:
    return CONTRACT_DIR / f"{LIMB_PIPELINE_ID}.json"


def write_contract(directory: Path = CONTRACT_DIR) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{LIMB_PIPELINE_ID}.json"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render())
    return path


# =====================================================================
# fixtures
# =====================================================================

#: One value per declared identity input. Deliberately readable rather
#: than hash-shaped: `identity_digest` canonicalises whatever it is
#: handed, and a fixture a reader can follow is worth more here than a
#: fixture that looks like production.
BASE_VALUES = {
    "concept_sheet.sha256": "sheet-v1",
    "master.sha256": "master-v1",
    "authority_hierarchy.sha256": "hierarchy-v1",
    "source_generation": "gen-v1",
    "limb_landmark_contract.sha256": "landmarks-v1",
    "limb_landmarks.digest": "landmark-set-v1",
    "skeleton_contract.sha256": "skeleton-v1",
    "girdle_spec.sha256": "girdle-v1",
    "shoulder_girdle.digest": "girdle-mesh-v1",
    "deltoid_spec.sha256": "deltoid-v1",
    "deltoid_shell.digest": "deltoid-mesh-v1",
    "upper_arm_spec.sha256": "upperarm-v1",
    "upper_arm.digest": "upperarm-mesh-v1",
    "forearm_spec.sha256": "forearm-v1",
    "forearm.digest": "forearm-mesh-v1",
    "wrist_spec.sha256": "wrist-v1",
    "wrist.digest": "wrist-mesh-v1",
    "palm_spec.sha256": "palm-v1",
    "palm.digest": "palm-mesh-v1",
    "thumb_spec.sha256": "thumb-v1",
    "thumb.digest": "thumb-mesh-v1",
    "finger_spec.sha256": "fingers-v1",
    "fingers.digest": "fingers-mesh-v1",
    "topology_contract.sha256": "topology-v1",
    "limb_topology.digest": "topology-cert-v1",
    "armature.digest": "armature-v1",
    "weight_method_contract.sha256": "weightmethod-v1",
    "limb_weights.digest": "weights-v1",
    "corrective_pose_set.sha256": "correctives-v1",
    "corrective_shapes.digest": "corrective-mesh-v1",
    "render_recipe.sha256": "recipe-v1",
    "visual_packet.receipt_sha256": "receipt-v1",
}

FINGERPRINT = "fp-limb-v1"


@pytest.fixture
def graph():
    return limb_graph()


@pytest.fixture
def green(graph):
    """THE CONTROL. Every node CURRENT before anything is moved.

    Without it every cascade test below would be satisfied by a graph
    that is never current, which proves nothing at all.
    """
    return D.all_current_facts(graph, BASE_VALUES,
                               fingerprint_before=FINGERPRINT)


# =====================================================================
# the contract exists, loads, and cannot drift
# =====================================================================

def test_the_contract_file_exists_where_the_loader_looks():
    path = D.contract_path(LIMB_PIPELINE_ID, REPO)
    assert path.is_file(), path
    assert path == contract_file()


def test_the_committed_contract_matches_the_document():
    """THE DRIFT GUARD, on the bytes.

    `tools/af/pipelinecontracts.py --check` knows only its own two
    documents, so it will never notice this file drifting. This is the
    check that does. Regenerate with:

        python tests/unit/avatar/test_limb_pipeline_graph.py --write
    """
    committed = contract_file().read_text(encoding="utf-8")
    assert committed == render(), (
        "contracts/pipeline/lord-zyvrax-limb.json has drifted from "
        "LIMB_PIPELINE_DOCUMENT; regenerate it rather than editing "
        "either side alone")


def test_the_contract_loads_to_the_same_graph_as_the_document():
    """THE DRIFT GUARD, on the LOADED GRAPH.

    The bytes check above would pass on a file whose annotations were
    reshuffled into keys the loader reads. This is the object every
    consumer actually gets.
    """
    from_file = D.load_graph(LIMB_PIPELINE_ID, REPO)
    from_module = limb_graph()
    assert from_file["nodes"] == from_module["nodes"]
    assert from_file["order"] == from_module["order"]
    assert from_file["externals"] == from_module["externals"]


def test_the_contract_is_written_with_lf():
    """`tests/unit/avatar/test_pipeline_contracts.py` globs this whole
    directory for CRLF. A contract written on Windows without an
    explicit newline would turn that lane's test red for a file it does
    not own."""
    assert b"\r\n" not in contract_file().read_bytes()


def test_the_gate_annotations_are_read_back_into_the_graph():
    """REPLACES `test_the_annotations_are_not_read_back_into_the_graph`.

    That test asserted the loader kept six keys and dropped
    `domain_gates` along with the rest of the operator prose. It was an
    accurate description of the engine, and it was pinning the defect:
    a declaration the loader discards cannot gate anything, so all
    eighteen nodes here composed CURRENT with their gates unmeasured.

    INVERTED, NOT RELAXED, and the replacement is STRICTER than the
    original in two ways: it still pins the exact key set, so a future
    field cannot be added unnoticed, AND it asserts the VALUES survive
    the round trip -- which the original never checked for any key.

    The rest of the rich contract -- `stage`, `measurements`,
    `provenance`, `stop_criteria` -- is still reader-facing and still
    dropped, which is asserted below so that "carry the gates" does not
    quietly become "carry everything".
    """
    document = json.loads(contract_file().read_text(encoding="utf-8"))
    declared = {n["node_id"]: n for n in document["nodes"]}
    loaded = D.load_graph(LIMB_PIPELINE_ID, REPO)

    for node_id, node in loaded["nodes"].items():
        assert set(node) == {"node_id", "produces", "depends_on",
                             "identity_inputs", "carry_forward",
                             "human_result", "domain_gates",
                             "digest_blind_spots"}, node_id
        assert node["domain_gates"] == declared[node_id]["domain_gates"]
        assert node["digest_blind_spots"] == \
            declared[node_id]["digest_blind_spots"]

    for dropped in ("stage", "measurements", "provenance",
                    "stop_criteria"):
        assert dropped in declared["rig_landmarks"]
        assert dropped not in loaded["nodes"]["rig_landmarks"]


# =====================================================================
# THE CORRECTION TO THE BRIEF
# =====================================================================

def test_the_annotation_key_is_digest_blind_spots_not_digit():
    """The brief calls it `digit_blind_spots`. The engine, both
    committed contracts and `evaluate_composed` all say
    `digest_blind_spots`: it is what a DIGEST cannot see. Filing limb
    prose under the brief's spelling would have put it in a key nothing
    reads."""
    document = json.loads(contract_file().read_text(encoding="utf-8"))
    for node in document["nodes"]:
        assert "digit_blind_spots" not in node, node["node_id"]
        assert node["digest_blind_spots"], node["node_id"]
    assert hasattr(D, "DIGEST_BLIND_SPOTS")
    assert not hasattr(D, "DIGIT_BLIND_SPOTS")


def test_every_limb_nodes_declared_gates_now_reach_the_engine():
    """REPLACES `test_the_engines_gate_registry_does_not_know_the_limb_
    nodes`, which said of itself: "when the Lead applies it, this test
    fails and is replaced by its opposite, which is the point of
    writing it down." This is that opposite.

    IT ALSO PINS WHICH FIX WAS APPLIED, because two different engines
    would satisfy the first half. Option A was to paste the eighteen
    limb node ids into the global `DOMAIN_GATES`; that would make
    `gates_for` answer correctly here while leaving the next pipeline
    to rediscover the identical defect. Option B -- taken -- made the
    contract's own declaration load-bearing.

    So the second half asserts the registry is STILL ignorant of every
    limb node. If a later regression is "fixed" by padding the
    registry, that assertion fails and names the reason. A test that
    only checked `gates_for` would pass under either option and could
    not tell a reader which engine they were running.
    """
    document = json.loads(contract_file().read_text(encoding="utf-8"))
    declared = {n["node_id"]: n["domain_gates"] for n in document["nodes"]}
    assert declared["rig_landmarks"]
    assert declared["limb_weights"]

    loaded = D.load_graph(LIMB_PIPELINE_ID, REPO)
    for node_id, gates in declared.items():
        assert list(D.gates_for(loaded["nodes"][node_id])) == gates, \
            node_id

    # The fix is the CONTRACT, not the registry. Both halves matter.
    assert all(D.registry_gates(nid) == () for nid in declared), (
        "a limb node has been added to the global DOMAIN_GATES. That "
        "is option A wearing option B's test: the registry is a floor "
        "for the pipelines the engine ships with, and padding it once "
        "per pipeline is the design this lane replaced.")


def test_an_unmeasured_limb_gate_refuses_to_compose_current():
    """THE KNOWN-BAD CONTROL, at the level of the whole graph.

    An identity-perfect fact set and no adapter verdict anywhere.
    Before the fix all eighteen nodes composed CURRENT -- a green limb
    report whose gates nobody had measured. After it, every one is
    UNPROVEN and names the gate that is missing.

    The `rig_landmarks` assertion is the brief's own example driven to
    fire: the landmark artifact can hash perfectly while the shoulder
    root sits 243 mm from where the reference puts it, and only
    `shoulder_root_placement` can see that.
    """
    graph = D.load_graph(LIMB_PIPELINE_ID, REPO)
    values = {name: "unmoved"
              for node in graph["nodes"].values()
              for name in node["identity_inputs"]}
    facts = D.all_current_facts(graph, values, fingerprint_before="fp")

    identity = D.evaluate(graph, facts)
    assert all(row["status"] == D.CURRENT
               for row in identity["nodes"].values()), \
        "the fixture must be identity-current, or this proves nothing"

    composed = D.evaluate_composed(graph, facts)
    assert composed["current"] == []
    assert len(composed["not_current"]) == 18

    landmarks = composed["nodes"]["rig_landmarks"]
    assert landmarks["identity_status"] == D.CURRENT
    assert landmarks["status"] == D.UNPROVEN
    assert landmarks["composed_by"] == D.DOMAIN_LAYER
    assert "shoulder_root_placement" in landmarks["unmeasured_gates"]


def test_composing_with_the_contracts_gates_refuses_an_unmeasured_node():
    """What the fix buys, driven to fire.

    Read `gated` from the contract instead of the global registry and
    `compose_status` immediately does its job: a limb node with a
    perfectly current digest and no adapter verdict is UNPROVEN.
    "Nobody measured the shoulder root" and "the shoulder root is fine"
    stop producing the same answer.
    """
    document = json.loads(contract_file().read_text(encoding="utf-8"))
    gates = {n["node_id"]: n["domain_gates"] for n in document["nodes"]}

    unwired = D.compose_status(D.CURRENT, None, gated=False)
    assert unwired["status"] == D.CURRENT          # today

    wired = D.compose_status(D.CURRENT, None,
                             gated=bool(gates["rig_landmarks"]))
    assert wired["status"] == D.UNPROVEN           # after the patch
    assert "unmeasured gate is not a passed gate" in wired["why"]


# =====================================================================
# the shape of the graph
# =====================================================================

def test_the_graph_is_acyclic_and_rooted_at_the_reference(graph):
    assert graph["order"][0] == "reference_authority"
    assert graph["order"][-1] == "gary_visual_approval"
    assert len(graph["order"]) == len(graph["nodes"]) == 18


def test_the_instruments_are_external_references_not_nodes(graph):
    """An instrument produces nothing in this pipeline. It is a
    namespaced external whose status must arrive in the fact set, and
    an unanswered one is UNPROVEN rather than absent-and-fine."""
    assert graph["externals"] == [
        "instrument:arm.range",
        "instrument:hand.palm",
        "instrument:limb.silhouette",
        "instrument:pose.harness",
        "instrument:weight.mirror",
    ]
    assert not set(graph["externals"]) & set(graph["nodes"])


def test_every_stage_carries_the_fields_a_builder_needs():
    """The brief's node shape, asserted rather than hoped for."""
    document = json.loads(contract_file().read_text(encoding="utf-8"))
    required = ("stage", "contract_version", "input_generation",
                "source_generation", "owned_blender_data",
                "mutable_region", "forbidden_data", "expected_output",
                "measurements", "render_outputs", "tests",
                "required_previous_stage", "hash_binding",
                "provenance", "rollback_input", "stop_criteria",
                "domain_gates", "digest_blind_spots")
    for node in document["nodes"]:
        missing = [key for key in required if key not in node]
        assert not missing, f"{node['node_id']} lacks {missing}"


def test_the_declared_ordering_matches_the_briefs_four_requirements(graph):
    """The four sentences the brief asks the graph to enforce, read off
    the topological order rather than off a diagram."""
    order = graph["order"]
    at = order.index
    assert at("rig_landmarks") < at("shoulder_girdle") < \
        at("deltoid_shell")
    assert at("deltoid_shell") < at("limb_weights")
    assert at("palm") < at("thumb")
    assert at("limb_weights") < at("corrective_shapes")


def test_a_human_result_may_never_declare_carry_forward():
    """Refused at load time, so no contract can express the softening.

    An approval bound to a receipt over a body carrying the source
    generation does not survive a new generation, whatever a
    fingerprint says.
    """
    document = json.loads(json.dumps(LIMB_PIPELINE_DOCUMENT))
    for node in document["nodes"]:
        if node["node_id"] == "gary_visual_approval":
            node["carry_forward"] = D.MOTION_FINGERPRINT
    with pytest.raises(D.GraphError) as excinfo:
        D.graph_from_document(document, LIMB_PIPELINE_ID)
    assert any("does not inherit the older PASS" in p
               for p in excinfo.value.problems)


def test_only_the_attestation_may_carry_forward(graph):
    carriers = [nid for nid, node in graph["nodes"].items()
                if node["carry_forward"] == D.MOTION_FINGERPRINT]
    assert carriers == ["deform_evidence"]
    assert graph["nodes"]["gary_visual_approval"]["human_result"] is True
    assert graph["nodes"]["deform_evidence"]["human_result"] is False


# =====================================================================
# THE CONTROL: green before anything is moved
# =====================================================================

def test_the_green_control_is_actually_green(graph, green):
    report = D.evaluate(graph, green)
    assert report["all_current"], report["not_current"]
    assert report["not_current"] == []


def test_an_unanswered_instrument_is_unproven_not_satisfied(graph, green):
    """The instrument half of the control. Drop one external's status
    and the stage that depends on it stops being current -- because an
    unanswered dependency is not a satisfied one."""
    facts = json.loads(json.dumps(green))
    facts["external"].pop("instrument:limb.silhouette")
    report = D.evaluate(graph, facts)
    assert report["externals"]["instrument:limb.silhouette"]["status"] \
        == D.UNPROVEN
    assert report["nodes"]["deltoid_shell"]["status"] == D.STALE
    assert report["nodes"]["limb_weights"]["status"] == D.STALE
    assert report["nodes"]["reference_authority"]["status"] == D.CURRENT


# =====================================================================
# KNOWN-BAD CONTROLS: an upstream failure invalidates its descendants
# =====================================================================

def _case(graph, green, title, what_moved, values):
    return D.proof_case(graph, green, title, what_moved, values=values)


def test_a_bad_shoulder_root_fails_at_the_rig_landmark_stage(graph, green):
    """THE BRIEF'S FIRST REQUIREMENT.

    Move only the landmark contract. rig_landmarks goes STALE on its
    OWN evidence; everything downstream goes STALE by propagation; and
    `explain` walks the whole way back to rig_landmarks rather than
    stopping at the first thing that looks broken.
    """
    case = _case(graph, green, "bad shoulder root",
                 "the limb landmark contract",
                 {"limb_landmark_contract.sha256": "landmarks-v2"})
    after = D.evaluate(graph, D.invalidate(
        green, values={"limb_landmark_contract.sha256": "landmarks-v2"}))

    assert after["nodes"]["rig_landmarks"]["status"] == D.STALE
    assert after["nodes"]["rig_landmarks"]["self_caused"] is True
    assert after["nodes"]["rig_landmarks"]["decided_by"] == \
        "identity_digest"

    # Upstream is untouched. A cascade that dirties its own ancestors
    # is not attribution, it is a blanket.
    assert after["nodes"]["reference_authority"]["status"] == D.CURRENT
    assert after["nodes"]["limb_source"]["status"] == D.CURRENT

    # Every descendant, and ONLY descendants -- less the ONE node
    # entitled to survive. `deform_evidence` is an attestation and the
    # synthetic control holds its motion fingerprint fixed, so
    # `may_carry_forward` says yes and the graph is right to let it.
    # Naming the exception is the honest form of this assertion; a
    # blanket "everything downstream" would have been wrong and would
    # have hidden the carry-forward path.
    expected = set(D.descendants(graph, "rig_landmarks"))
    survivor = {"deform_evidence"}
    assert set(after["not_current"]) == \
        (expected | {"rig_landmarks"}) - survivor
    assert set(case["became_stale"]) == \
        (expected | {"rig_landmarks"}) - survivor
    assert after["nodes"]["deform_evidence"]["decided_by"] == \
        "carry_forward"

    for node_id in ("deltoid_shell", "limb_weights",
                    "corrective_shapes", "visual_packet",
                    "gary_visual_approval"):
        assert D.explain(after, node_id)["root_origin"] == \
            "rig_landmarks", node_id

    assert case["fact_set_untouched"] is True

    # AND THE REAL CASE. Moving the shoulder root changes articulation,
    # so the fingerprint moves too and the exception closes: nothing in
    # the pipeline survives, including the attestation.
    real = D.evaluate(graph, D.invalidate(
        green,
        values={"limb_landmark_contract.sha256": "landmarks-v2"},
        carry_forward={"deform_evidence": {
            "after": {"motion_fingerprint": "fp-limb-v2"}}}))
    assert set(real["not_current"]) == expected | {"rig_landmarks"}


def test_a_bad_deltoid_fails_before_weights(graph, green):
    """THE BRIEF'S SECOND REQUIREMENT.

    limb_weights is not merely also-broken: it is STALE *because of*
    deltoid_shell, its own evidence intact, decided by propagation. A
    weighting lane reading this report is told to fix the deltoid, not
    the weights.
    """
    after = D.evaluate(graph, D.invalidate(
        green, values={"deltoid_spec.sha256": "deltoid-v2"}))

    assert after["nodes"]["deltoid_shell"]["status"] == D.STALE
    assert after["nodes"]["deltoid_shell"]["self_caused"] is True

    weights = after["nodes"]["limb_weights"]
    assert weights["status"] == D.STALE
    assert weights["self_caused"] is False
    assert weights["decided_by"] == "propagation"
    assert D.explain(after, "limb_weights")["root_origin"] == \
        "deltoid_shell"

    # The armature is a SIBLING of the shell chain: it hangs off
    # rig_landmarks, not off the deltoid, and it must stay current.
    assert after["nodes"]["limb_armature"]["status"] == D.CURRENT
    assert after["nodes"]["shoulder_girdle"]["status"] == D.CURRENT


def test_a_bad_palm_fails_before_the_thumb(graph, green):
    """THE BRIEF'S THIRD REQUIREMENT, with the sibling control that
    makes it mean something: a moved palm invalidates BOTH thumb and
    fingers, and a moved thumb invalidates NEITHER the palm nor the
    fingers."""
    after = D.evaluate(graph, D.invalidate(
        green, values={"palm_spec.sha256": "palm-v2"}))
    assert after["nodes"]["palm"]["status"] == D.STALE
    assert after["nodes"]["thumb"]["status"] == D.STALE
    assert after["nodes"]["fingers"]["status"] == D.STALE
    assert D.explain(after, "thumb")["root_origin"] == "palm"
    assert after["nodes"]["wrist"]["status"] == D.CURRENT

    sibling = D.evaluate(graph, D.invalidate(
        green, values={"thumb_spec.sha256": "thumb-v2"}))
    assert sibling["nodes"]["thumb"]["status"] == D.STALE
    assert sibling["nodes"]["fingers"]["status"] == D.CURRENT
    assert sibling["nodes"]["palm"]["status"] == D.CURRENT
    # ...and the audit downstream of both still goes stale.
    assert sibling["nodes"]["limb_topology"]["status"] == D.STALE


def test_bad_weights_fail_before_corrective_shapes(graph, green):
    """THE BRIEF'S FOURTH REQUIREMENT, and the one the whole graph is
    for: a corrective authored over a weight field that is not current
    is a later stage compensating for an earlier-stage failure, and
    this is the computation that says so."""
    after = D.evaluate(graph, D.invalidate(
        green, values={"weight_method_contract.sha256": "weightmethod-v2"}))

    assert after["nodes"]["limb_weights"]["status"] == D.STALE
    correctives = after["nodes"]["corrective_shapes"]
    assert correctives["status"] == D.STALE
    assert correctives["decided_by"] == "propagation"
    assert correctives["because"]["node"] == "limb_weights"

    # The geometry upstream of the weights is untouched: a weighting
    # defect must not be reported as a modelling defect.
    for node_id in ("deltoid_shell", "palm", "thumb", "fingers",
                    "limb_topology"):
        assert after["nodes"][node_id]["status"] == D.CURRENT, node_id


def test_a_moved_master_leaves_nothing_in_the_limb_pipeline_current(
        graph, green):
    """The whole-chain control, and the single exception named.

    The master is the root input; move it and every node traces to
    reference_authority. The one node that does not go stale is
    `deform_evidence`, because the synthetic control holds its motion
    fingerprint fixed and `may_carry_forward` is THE discriminator --
    called, not second-guessed. Move the fingerprint as well, which is
    what a real bone move does, and nothing is left.
    """
    after = D.evaluate(graph, D.invalidate(
        green, values={"master.sha256": "master-v2"}))
    assert set(after["not_current"]) == \
        set(graph["order"]) - {"deform_evidence"}
    for node_id in graph["order"]:
        if node_id == "deform_evidence":
            continue
        assert D.explain(after, node_id)["root_origin"] == \
            "reference_authority", node_id

    real = D.evaluate(graph, D.invalidate(
        green, values={"master.sha256": "master-v2"},
        carry_forward={"deform_evidence": {
            "after": {"motion_fingerprint": "fp-limb-v2"}}}))
    assert real["not_current"] == list(graph["order"])


def test_an_approval_does_not_survive_a_new_generation(graph, green):
    """A human result can never carry forward, and it is refused at
    evaluate time as well as at load time so a hand-built graph cannot
    smuggle it past. Here the packet moves and the approval goes STALE
    with carry-forward explicitly refused and never even asked."""
    after = D.evaluate(graph, D.invalidate(
        green, values={"render_recipe.sha256": "recipe-v2"}))
    approval = after["nodes"]["gary_visual_approval"]
    assert approval["status"] == D.STALE
    assert approval["carry_forward"]["carried"] is False
    assert approval["carry_forward"]["asked"] is False
    assert "receipt_sha256" in approval["carry_forward"]["why"]


def test_the_attestation_carries_forward_only_on_an_identical_pose(
        graph, green):
    """`deform_evidence` is the one node entitled to survive an
    upstream change, and only when the motion fingerprint AND the
    viewpoint are unchanged. Both halves are driven."""
    moved = {"corrective_pose_set.sha256": "correctives-v2"}

    kept = D.evaluate(graph, D.invalidate(green, values=moved))
    assert kept["nodes"]["corrective_shapes"]["status"] == D.STALE
    assert kept["nodes"]["deform_evidence"]["status"] == D.CURRENT
    assert kept["nodes"]["deform_evidence"]["decided_by"] == \
        "carry_forward"

    rearticulated = D.evaluate(graph, D.invalidate(
        green, values=moved,
        carry_forward={"deform_evidence": {
            "after": {"motion_fingerprint": "fp-limb-v2"}}}))
    assert rearticulated["nodes"]["deform_evidence"]["status"] == D.STALE
    assert "articulation changed" in \
        rearticulated["nodes"]["deform_evidence"]["carry_forward"]["why"]

    moved_viewpoint = D.evaluate(graph, D.invalidate(
        green, values=moved,
        carry_forward={"deform_evidence": {
            "viewpoint_after": [0.0, 1.7, 0.1]}}))
    assert moved_viewpoint["nodes"]["deform_evidence"]["status"] == \
        D.STALE
    assert "viewpoint changed" in \
        moved_viewpoint["nodes"]["deform_evidence"]["carry_forward"]["why"]


def test_a_corrective_cannot_be_certified_over_stale_weights(graph, green):
    """THE COMPENSATION CASE, end to end.

    The weights go stale, the corrective is REBUILT so its own digest
    is perfectly current against the new weight field -- and the graph
    still refuses, because limb_weights itself was never brought back
    to CURRENT. A digest of the corrective alone would have said yes.
    """
    facts = D.invalidate(
        green, values={"weight_method_contract.sha256": "weightmethod-v2",
                       "limb_weights.digest": "weights-v2"})
    # The corrective is re-authored against the new weight digest: its
    # own recorded identity now matches exactly.
    node = graph["nodes"]["corrective_shapes"]
    wanted = {name: facts["values"][name]
              for name in node["identity_inputs"]}
    facts["nodes"]["corrective_shapes"] = {
        "exists": True,
        "input_digest": D.identity_digest(wanted),
        "recorded_inputs": dict(wanted)}

    after = D.evaluate(graph, facts)
    row = after["nodes"]["corrective_shapes"]
    assert row["own_status"] == D.CURRENT
    assert row["status"] == D.STALE
    assert row["decided_by"] == "propagation"
    assert row["because"]["node"] == "limb_weights"


# =====================================================================
# regeneration, outside pytest
# =====================================================================

if __name__ == "__main__":                       # pragma: no cover
    if "--write" in sys.argv[1:]:
        print(f"wrote {write_contract()}")
        sys.exit(0)
    if "--check" in sys.argv[1:]:
        path = contract_file()
        if not path.is_file():
            print(f"MISSING: {path}")
            sys.exit(1)
        if path.read_text(encoding="utf-8") != render():
            print(f"DRIFTED: {path}")
            sys.exit(1)
        print(f"CURRENT: {path} matches LIMB_PIPELINE_DOCUMENT")
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
