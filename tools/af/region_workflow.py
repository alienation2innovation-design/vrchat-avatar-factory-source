"""The region-and-item stage contract, compiled instead of recited.

`docs/REGION-AUTHORING-STANDARD.md` says every region, garment and item
gets the head's process. That document has been a CONVENTION, and its
own "what has to be built for this to be real" section says so: seven of
its ten stages are enforced by nobody.

A convention is what produced the current arms. So the stages are
declared here as an `af-pipeline-graph/1` document -- the SAME schema
`lord-zyvrax-parity`, `bone-move-intention` and `lord-zyvrax-limb`
already use, loaded by the SAME `factory/avatar/depgraph.py`, and
compiled by the SAME `factory/workflow/compile.py` against its eight
proofs. No new engine, no second policy authority, no rival format.

WHAT THIS IS FOR, AND IT IS NOT DECORATION. `compile.py` refuses a stage
that has no executable entrypoint, whose implementation nothing reaches,
whose contracts nobody parses, whose gates are unregistered, or whose
authority is unratified -- and it names the reason. Pointing it at this
document turns "seven stages are conventions" from a sentence somebody
wrote into a measurement somebody can re-run. Several nodes below
DELIBERATELY carry no entrypoint, because none exists; they compile to
UNDECLARED_ENTRYPOINT, which is the true answer and the point.

Filling one in later is a real change to a real number. That is the
difference between this file and a checklist.

WHAT IT IS NOT. It does not ratify the standard -- the document stays
`PROPOSED_NOT_RATIFIED` and ratification still means Gary returning
ACCEPT / MODIFY / REJECT per stage. It grants no authority, registers no
gate and approves nothing.

Regenerate outside pytest, as the other regeneration commands here are
run:

    python -m tools.af.region_workflow --write

`tests/unit/avatar/test_region_item_workflow.py` compares the committed
bytes with `render()` and fails on any drift, so editing the JSON alone
names itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.avatar import depgraph as D                    # noqa: E402

PIPELINE_ID = "region-item-workflow"
CONTRACT_DIR = REPO_ROOT / "contracts" / "pipeline"

#: The audit that supplied the evidence for every stage below. Named in
#: the document so a reader can check a claim rather than trust it.
AUDIT = "docs/r14/audits/lord-z-workflow-2026-09-08/REPORT.md"
STANDARD = "docs/REGION-AUTHORING-STANDARD.md"

NODES = [
    {
        "node_id": "bind_scope_and_authority",
        "stage": "A. Bind scope and authority",
        "produces": ("the exact source and hash, current lineage, "
                     "region/item identity, allowed writes and protected "
                     "neighbours for one region or item"),
        "depends_on": [],
        "entrypoint": "factory/limbref/authority.py",
        "requires_contracts": ["contracts/reference/zyvrax-limb-authority.json"],
        "produces_paths": [
            "contracts/reference/zyvrax-limb-source-lock.json"],
        "identity_inputs": ["concept_sheet.sha256", "master.sha256",
                            "region_id", "lineage.head"],
        "domain_gates": ["reference_authority_declared"],
        "digest_blind_spots": [
            "a digest cannot see that the lineage a record names is the "
            "lineage that is CURRENT. The audit found a directory called "
            "0.5.0-unity-export whose u0_export.json names a later "
            "0.9.0-pc-corrected source: the folder name is not the "
            "provenance",
        ],
        "the_rule": ("no stale lineage and no invented approval. An "
                     "unresolved gap stays LABELLED; it is never rounded "
                     "to fine"),
    },
    {
        "node_id": "validate_visual_inputs",
        "stage": "B. Validate the visual inputs",
        "produces": ("clean views of one consistent subject and pose, "
                     "with observed features separated from inferred "
                     "ones and every required feature visible"),
        "depends_on": ["bind_scope_and_authority"],
        "entrypoint": "factory/generation/reference.py",
        "requires_contracts": [],
        "produces_paths": [
            "docs/r14/evidence/hand-reference-v1/hand_reference_pack.json"],
        "identity_inputs": ["reference_pack.sha256", "crop_set.sha256"],
        "domain_gates": ["view_subject_is_one_object",
                         "required_features_visible"],
        "digest_blind_spots": [
            "a pack digest cannot see that a panel is a LABELLED "
            "COMPOSITE rather than a subject. The approved hand anchor "
            "is a title band, four captioned panels and a footer: its "
            "PANELS are inputs and the sheet itself never is",
        ],
        "the_rule": ("a pretty illustration is not a 3D measurement, "
                     "and a labelled collage is not one object"),
    },
    {
        # THE STAGE THE GRAPH NEVER HAD, AND THE HAND IS THE ONLY REGION
        # THAT EVER RAN IT. Paid part generation appeared in this document
        # only as a clause inside stage C's `the_rule` -- "New spend needs
        # live human consent and is never a lane's to take" -- which is a
        # true sentence attached to the wrong stage. C inspects a candidate
        # that already exists; nothing owned BUYING one.
        #
        # The consequence is the arm. The hand got a dedicated
        # high-resolution generated part and was approved; the arm never
        # had an authoritative sculpt at all, and every candidate from 4.2
        # to 4.11 was correction layered on inherited 0.4.0 surface. That
        # is not a sculpting failure, it is a missing stage, and 4.11 is
        # what a missing stage looks like after it reaches a headset.
        "node_id": "generate_authoritative_part",
        "stage": "B2. Obtain the authoritative part surface",
        "produces": ("a dedicated high-resolution generated mesh for THIS "
                     "region, bought under a bounded, human-confirmed "
                     "spend authorisation, with the full request "
                     "recorded"),
        "depends_on": ["validate_visual_inputs"],
        "entrypoint": "tools/af/campaign.py",
        "requires_contracts": ["agents/campaigns/zyvrax-hand-4.json"],
        # No produces_paths: this stage's real artefact is the ledger
        # slot, which lives in the gitignored builds/ tree. Naming an
        # uncommitted path would turn proof 8 into a lie in the other
        # direction, so it is omitted exactly as six other stages omit it.
        "identity_inputs": ["campaign_id", "slot_id", "policy_digest",
                            "reference_pack_digest", "seed",
                            "payload_digest"],
        "resource": "human",
        "domain_gates": ["spend_authorisation_bounded_and_confirmed",
                         "generation_recorded_before_the_socket_opens"],
        "digest_blind_spots": [
            "a campaign digest cannot see whether a human confirmed it. "
            "The confirm token is the only thing that separates a "
            "prepared campaign from an authorised one, and a prepared "
            "campaign is not an authorised one",
            "a policy digest cannot see that the policy was never "
            "CALLABLE for this subject. MESHY_ARM_HIGH_QUALITY did not "
            "exist until 2026-09-15 and the Subject enum held only "
            "{full_figure, head, hand}, so an arm campaign would have "
            "recorded a hand subject and every later comparison would "
            "have been against the wrong sample class",
            "a consumed_credits figure cannot see that the consent it "
            "spent was reused. durable_authorization is false on every "
            "part campaign precisely so a second call cannot inherit "
            "the first one's permission",
            "a campaign digest cannot see that the region did not need "
            "GENERATING AT ALL. Both Lord Z arms were bought, at 60 credits, "
            "for a region whose acceptable geometry was already sitting in "
            "the approved master -- and every gate on the generation path "
            "passed, because none of them asks where the surface should have "
            "come from",
        ],
        "the_rule": ("CORRECTED 2026-09-15 after both generated arms were "
                     "rejected. A region gets a DEDICATED AUTHORITATIVE "
                     "SURFACE, not a correction pass on inherited surface -- "
                     "but where that surface comes from is a DECISION, not a "
                     "default. If the approved full-body master already "
                     "carries ACCEPTABLE geometry for this region, that "
                     "master surface IS the sculpt authority and the region "
                     "is EXTRACTED from it; regenerating it from 2D images "
                     "throws away a surface already in hand at a million "
                     "vertices and stitches a new one. Image-to-3D generation "
                     "is RESERVED for MISSING or REJECTED source geometry, "
                     "which is what the hands were and what the arms were "
                     "not. When generation IS the route, the spend is "
                     "bounded, confirmed by a human on the command line, "
                     "recorded before the socket opens, and never carried "
                     "forward. Binding: "
                     "contracts/pipeline/sculpt-authority-rule.json"),
    },
    {
        "node_id": "establish_rest_form",
        "stage": "C. Establish a real rest form",
        "produces": ("an actual neutral 3D candidate for the region or "
                     "item, shown close-up AND in body context"),
        "depends_on": ["generate_authoritative_part"],
        "entrypoint": "blender_scripts/qa/hand_master_probe.py",
        "requires_contracts": [],
        "identity_inputs": ["candidate.sha256", "generation.task_id"],
        "domain_gates": ["rest_form_inspected", "digit_count_correct",
                         "no_spikes_or_open_boundary"],
        "digest_blind_spots": [
            "a candidate digest says nothing about ARRANGEMENT. The "
            "2026-09-08 hand master was one closed surface with zero "
            "boundary edges and no spikes, and was rejected anyway: it "
            "had three parallel fingers and two opposed thumbs",
        ],
        "the_rule": ("reject wrong shape, wrong digit count or spikes "
                     "HERE, before the expensive stages. New spend needs "
                     "live human consent and is never a lane's to take"),
    },
    {
        "node_id": "map_construction",
        "stage": "D. Map the construction",
        "produces": ("named anatomy or panels and attachments, the "
                     "coordinate frame and units, ownership, interfaces "
                     "and coverage"),
        "depends_on": ["establish_rest_form"],
        "entrypoint": "blender_scripts/authoring/lb_rig/landmarks.py",
        # Both landed 2026-09-08 and both are PARSED by a validator that
        # ships with them, which is what proof 3 actually asks. A
        # contract nobody reads compiles to UNPARSED_CONTRACT, and this
        # repository already has three of those.
        "requires_contracts": [
            "contracts/hand-landmarks/zyvrax-hand-5.json",
            "contracts/items/lord-zyvrax-costume.json",
        ],
        "produces_paths": [
            "contracts/hand-landmarks/zyvrax-hand-5.json",
            "docs/r14/evidence/w1-wrist-interface/summary.json"],
        "identity_inputs": ["candidate.sha256", "landmark_set.sha256"],
        "domain_gates": ["landmarks_not_substituted",
                         "both_sides_derived_independently"],
        "digest_blind_spots": [
            "a landmark set digests identically whether it was measured "
            "or SUBSTITUTED. The original Left thumb recorded "
            "flood_fill_ok:false, substituted:true, 49.34mm borrowed "
            "from other digits, and was mirrored onto the Right",
            "the retopology scaffold takes attributes by NEAREST PROXY "
            "VERTEX and keeps no vertex identity, so an old landmark set "
            "cannot be reapplied to new topology however well it hashes",
        ],
        "the_rule": ("no borrowed landmark, no missing subject, and no "
                     "rig that validates itself"),
    },
    {
        "node_id": "build_topology_and_interface",
        "stage": "E. Build topology and interface",
        "produces": ("functional loops and AUTHORED surface wherever the "
                     "generic result cannot function, with the "
                     "neighbours frozen"),
        "depends_on": ["map_construction"],
        "entrypoint": "blender_scripts/authoring/motion/region_freeze.py",
        "requires_contracts": [],
        "identity_inputs": ["candidate.sha256", "region_id",
                            "frozen_neighbours.sha256"],
        "resource": "blender",
        "domain_gates": ["region_freeze_unexplained_total_zero",
                         "authored_surface_not_a_bone_move",
                         # The Replacement Contract's construction-time
                         # obligations. A stage that builds a component
                         # for a receiving object must say whether it
                         # ADDS or REPLACES, name the exact faces a
                         # REPLACE removes, and scope its preservation
                         # outside that mask. Lord Z's cuff was rebuilt
                         # four times with no field in which to say any
                         # of it, so every rebuild appended.
                         "stage_declares_add_or_replace",
                         "replace_carries_exact_old_face_mask",
                         "preservation_scoped_outside_the_mask"],
        "digest_blind_spots": [
            "region_freeze is BLIND to a rest-frame twist, and it prints "
            "PASS on a candidate it never compared when the topology "
            "changed under it",
            "a triangle count cannot tell an authored aperture from a "
            "subdivision. S2 cut real apertures; S3 densified nothing "
            "and reported densified_faces:{}",
        ],
        "the_rule": ("never remesh the protected body to finish one "
                     "region, and a count-only PASS is not function"),
    },
    {
        "node_id": "preserve_appearance",
        "stage": "F. Preserve the appearance",
        "produces": ("UVs, material links, bake-HIT evidence, and "
                     "matched textured and clay comparisons"),
        "depends_on": ["build_topology_and_interface"],
        "entrypoint": "blender_scripts/authoring/lb_retopo/s4_uvbake.py",
        "requires_contracts": [],
        "identity_inputs": ["candidate.sha256", "uv_layout.sha256",
                            "texture_set.sha256"],
        "resource": "blender",
        "domain_gates": ["bake_hit_mask_recorded", "uv_overlap_measured",
                         "comparison_matched"],
        "digest_blind_spots": [
            "a texture digest cannot distinguish a transferred pixel "
            "from a FILLED fallback one; the white-emission hit mask is "
            "what separates them",
            "a board's digest cannot see that the clay treatment covered "
            "only ONE subject. s9_board applies clay to the candidate "
            "while the master renders textured",
        ],
        "the_rule": ("diagnose UV separately from geometry, and a "
                     "fallback pixel is not a transferred one"),
    },
    {
        "node_id": "fit_and_weight",
        "stage": "G. Fit and weight",
        "produces": ("correct frames, explicit bone or item ownership, "
                     "and a baseline plus the region's own corrections"),
        "depends_on": ["preserve_appearance"],
        "entrypoint": "blender_scripts/authoring/lb_rig/g2_weights.py",
        "requires_contracts": ["contracts/rigging/zyvrax-limb-weights.json"],
        "produces_paths": [
            "contracts/rigging/zyvrax-limb-weights.json"],
        "identity_inputs": ["candidate.sha256", "skeleton.sha256",
                            "weight_digest"],
        "resource": "blender",
        "domain_gates": ["region_override_authored_where_needed",
                         "no_cross_digit_weights", "no_unweighted_vertices"],
        "digest_blind_spots": [
            "weight_digest is blind to dict INSERTION ORDER: two "
            "processes match it bit-for-bit and still skin a vertex "
            "about 1e-15mm apart. Quantise to 1e-6 before digesting",
            "a digest cannot see that authored weights SHRANK the scored "
            "subject. The 0.5 region-label floor is per SINGLE BONE, and "
            "20 vertices per hand once vanished from a probe with no "
            "error at all",
        ],
        "the_rule": ("copy the algorithm, RE-MEASURE the constant; "
                     "verify both sides and the units"),
    },
    {
        "node_id": "prove_motion",
        "stage": "H. Prove the motion",
        "produces": ("deformed surfaces through the intended range, "
                     "intermediate samples, clearance, and positive and "
                     "negative controls"),
        "depends_on": ["fit_and_weight"],
        "entrypoint": "blender_scripts/authoring/lb_rig/g3_poses.py",
        "requires_contracts": [],
        "identity_inputs": ["candidate.sha256", "pose_set.sha256"],
        "resource": "blender",
        "domain_gates": ["intermediate_poses_sampled",
                         "controls_present_positive_and_negative"],
        "digest_blind_spots": [
            "a producer's exit code and its announced ok are not QA "
            "verdicts. g3_poses announced ok:True as a LITERAL beside "
            "five real clipping failures, and exited zero",
            "a rest-pose measurement says nothing about the same surface "
            "mid-motion, which is where a garment intersects",
        ],
        "the_rule": ("report a measured failure even when the producer "
                     "exits zero; unmeasurable never passes"),
    },
    {
        "node_id": "integrate_exact_candidate",
        "stage": "I. Integrate the exact candidate",
        "produces": ("source to export to Unity import, with the real "
                     "material, shape and bone consumers checked"),
        "depends_on": ["prove_motion"],
        "entrypoint": "blender_scripts/authoring/lb_unity/u0_export.py",
        "requires_contracts": [],
        "identity_inputs": ["candidate.sha256", "export.sha256",
                            "unity_import.sha256"],
        "domain_gates": ["shape_keys_reach_a_consumer",
                         "materials_wired_to_renderers",
                         "loaded_candidate_matches_certified",
                         # The Replacement Contract on the ASSEMBLED
                         # candidate: the old feature gone, exactly one
                         # visible instance, a fused instance counted,
                         # object names refused as proof, and stacked
                         # surfaces refused even at zero collisions.
                         # The rejected cuff candidate satisfied every
                         # collision and clearance number it had.
                         "old_visible_feature_absent_after_replace",
                         "exactly_one_visible_feature_instance",
                         "fused_feature_counted_as_an_instance",
                         "object_name_is_not_uniqueness_proof",
                         "no_nested_or_stacked_feature_surfaces"],
        "digest_blind_spots": [
            "the export content fingerprint hashes INVENTORY -- counts, "
            "names, UV layers, shape names, bone names -- and contains "
            "no coordinate, no shape delta and no bone transform. Two "
            "exports can match it and differ everywhere",
            "verifying that four texture files were copied does not "
            "prove they are wired into a renderer material",
            "a shape existing in the .blend or the FBX is not proof it "
            "plays in the avatar",
        ],
        "the_rule": ("an inventory fingerprint is not geometry, and "
                     "local evidence never certifies a cloud package"),
    },
    {
        # THE OTHER STAGE THE GRAPH NEVER HAD, AND THE ONE 4.11 WALKED
        # STRAIGHT THROUGH. `factory/avatar/humantest.py` -- the gate whose
        # whole job is to refuse sending a person to a headset on a
        # candidate nobody proved -- appeared NOWHERE in these ten nodes.
        #
        # What that cost, measured: the bundle was written at 18:09:59Z and
        # the human-test receipt was created at 18:10:01Z. Eight seconds
        # LATER. It returned HUMAN_TEST_NOT_READY, and an advisory exit 1
        # from a separate, later command cannot recall a file the VRChat
        # SDK has already dropped into the client's avatar folder. The
        # builder never consults the gate: factory/avatar/cli.py dispatches
        # `test` straight to bridge.run(), and the only pre-build gate on
        # the entire path is the floor/placement check in Test.cs.
        #
        # A GATE THAT RUNS AFTER THE ARTIFACT EXISTS IS NOT A GATE. That
        # is the rule this node exists to make true, and its regression
        # class is `record_not_live :: gate_runs_after_the_artifact`.
        "node_id": "real_vrchat_runtime_test",
        "stage": "I2. Test the exact candidate in the real VRChat runtime",
        "produces": ("a person wearing the EXACT exported .vrca in "
                     "VRChat, runtime screenshots bound to that bundle's "
                     "sha256, and their verdict recorded against the "
                     "candidate they actually wore"),
        "depends_on": ["integrate_exact_candidate"],
        "entrypoint": "factory/avatar/humantest.py",
        "requires_contracts": ["contracts/vrchat/rules-2026-09-03.json"],
        # The human-test receipts live under gitignored builds/; the
        # runtime captures are committed, and their manifest is the one
        # artefact of this stage a reader can open from a clean checkout.
        "produces_paths": [
            "docs/references/headset-captures/lord-z/MANIFEST.json"],
        "identity_inputs": ["candidate_id", "bundle.sha256", "generation",
                            "platform", "environment", "feature"],
        "resource": "human",
        "domain_gates": ["visual_runtime_screenshots_present",
                         "visual_review_approved",
                         "arm_chain_is_first_child_in_built_avatar"],
        "digest_blind_spots": [
            "a green gate board cannot see the runtime. Candidate 4.11 "
            "passed 14 of 14 arm gates and 0 of those 14 exercised "
            "VRChat: 12 measured Blender-evaluated geometry and 2 "
            "measured Unity Editor transforms our own scripts posed and "
            "parameterised",
            "an offline render agreeing with itself is not a runtime "
            "observation. arm_deformation_rendered passed on 128 Blender "
            "EEVEE frames, and its own describe calls that 'the exact "
            "shape of the green days that ended with Gary in a headset "
            "looking at rubber arms'",
            "a gate VERDICT says nothing about WHEN it ran. 4.11's "
            "NOT_READY was issued eight seconds after the bundle it "
            "refused was already on disk and loadable, and the candidate "
            "record states loadable_in_client: true as a fact about it",
            "a corrective probe that sets animator.avatar = null, poses "
            "the bones by its own arithmetic, computes the contact "
            "distance itself and hand-feeds the parameter reports "
            "contact_distance_difference_mm 0.0 -- an arithmetic "
            "tautology, not two systems agreeing",
        ],
        "the_rule": ("automated Blender or Unity posing is SUPPORTING "
                     "EVIDENCE ONLY. It may never mark a region complete "
                     "unless the exact exported .vrca has passed a real "
                     "VRChat deformation review, and the screenshots "
                     "must bind to that bundle's sha256. A gate that "
                     "runs after the artifact exists is not a gate"),
    },
    {
        "node_id": "review_and_collect",
        "stage": "J. Review and collect",
        "produces": ("a readable packet with precise evidence scope, and "
                     "a real decision wherever one is owed"),
        "depends_on": ["real_vrchat_runtime_test"],
        "entrypoint": "factory/visualapproval.py",
        "requires_contracts": [],
        "identity_inputs": ["candidate.sha256", "gate", "chronicle.head"],
        "domain_gates": ["decision_scope_recorded",
                         "no_default_minted_verdict",
                         # The Replacement Contract at REVIEW: what the
                         # candidate was compared against, and the fact
                         # that a green board cannot outvote a duplicated
                         # feature. Every cuff board in the Lord Z
                         # campaign compared the candidate with the
                         # PREVIOUS candidate and showed an improvement,
                         # while the feature was doubled throughout.
                         "candidate_compared_with_approved_target",
                         "visible_duplicate_overrides_numeric_pass"],
        "digest_blind_spots": [
            "a FROZEN record saying Gary/PASS is not a human verdict. "
            "tools/lb_freeze.py defaulted to PASS and Gary's name and "
            "copied it into both VERSION and FROZEN, so two records were "
            "never two sources",
            "the ABSENCE of a verdict is not a question Gary owes. "
            "Inventing one from an absence is the record_not_live trap",
        ],
        "the_rule": ("no default-minted human PASS, and no promotion, "
                     "publication or headset request inferred from a "
                     "technical result"),
    },
]

DOCUMENT = {
    "schema": D.GRAPH_SCHEMA,
    "pipeline_id": PIPELINE_ID,
    "note": (
        "The region-and-item stage contract from "
        f"{STANDARD}, as a declared dependency graph on the engine that "
        "already exists. It applies to EVERY region, garment and item -- "
        "a hand, a cuff, a tail, a prop -- and the specialisation is in "
        "what each stage MEASURES, never in which stages apply."),
    "nodes": NODES,
}

_WHY = (
    "THE STANDARD, COMPILED RATHER THAN RECITED. "
    f"{STANDARD} has been a convention, and its own 'what has to be "
    "built for this to be real' section says seven of its ten stages "
    "are enforced by nobody. A convention is what produced the current "
    "arms. Declaring the stages in af-pipeline-graph/1 puts them in "
    "front of factory/workflow/compile.py, which refuses a stage whose "
    "entrypoint does not resolve, whose implementation nothing reaches, "
    "whose contracts nobody parses, whose gates are unregistered or "
    "whose authority is unratified -- and NAMES the reason. Several "
    "nodes here will not compile. That is the measurement, not a "
    "defect in the document."
)

_HOW_TO_READ = (
    "`identity_inputs` are what a DIGEST can compare. `domain_gates` "
    "are what a digest CANNOT see and an adapter must measure; a node "
    "whose gates no adapter has measured is UNPROVEN, never CURRENT. "
    "`produces_paths` names a COMMITTED artefact a stage really "
    "makes; six stages here have none, and that is the honest answer "
    "rather than a placeholder -- their outputs live under the "
    "gitignored `builds/` tree or do not exist yet, and proof 8 says "
    "so by name. "
    "`digest_blind_spots` are the specific ways this repository has "
    "ALREADY been fooled at that stage, each drawn from a recorded "
    "failure rather than imagined -- read them as the reason the gate "
    "beside them exists. `the_rule` is the sentence that decides an "
    "argument at that stage. "
    "THIS DOCUMENT RATIFIES NOTHING. The standard stays "
    "PROPOSED_NOT_RATIFIED and ratification still means Gary returning "
    "ACCEPT / MODIFY / REJECT per stage. Declaring a stage does not "
    "make it enforced, grant it authority, or register its gates -- "
    "compile.py is what says which of those are true, and today the "
    "honest answer for most of these stages is that they are not."
)


def annotate(document: dict = None) -> dict:
    out = json.loads(json.dumps(document or DOCUMENT))
    out["authored_by"] = "LORD Z MAIN LEAD (AF-R14)"
    out["generated_by"] = "python -m tools.af.region_workflow --write"
    out["derived_from"] = [STANDARD, AUDIT]
    out["why"] = _WHY
    out["how_to_read_this"] = _HOW_TO_READ
    return out


def render(document: dict = None) -> str:
    return json.dumps(annotate(document), indent=2) + "\n"


def graph() -> dict:
    """The graph as this module declares it, never read from disk."""
    return D.graph_from_document(DOCUMENT, PIPELINE_ID,
                                 source="tools/af/region_workflow.py")


def contract_file(directory: Path = CONTRACT_DIR) -> Path:
    return Path(directory) / f"{PIPELINE_ID}.json"


def write_contract(directory: Path = CONTRACT_DIR) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = contract_file(directory)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render())
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true",
                        help="regenerate the committed contract")
    args = parser.parse_args(argv)
    graph()                      # refuse to emit a document that is not a graph
    if args.write:
        print(f"wrote {write_contract().relative_to(REPO_ROOT).as_posix()}")
    else:
        sys.stdout.write(render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
