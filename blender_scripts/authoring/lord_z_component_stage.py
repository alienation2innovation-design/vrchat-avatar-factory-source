"""The ONLY launchable Lord Z Blender stage: a closed dispatcher.

    blender --background --factory-startup --python-exit-code 17 \\
        --python blender_scripts/_attest_child.py -- \\
        --af-stage blender_scripts/authoring/lord_z_component_stage.py \\
        -- --job <job.json>

launched by `tools.lb_qa.run_stage("lord_z_component_stage", ...)`, which
holds the capacity-1 WriterLease across this process's whole lifetime
and records parent/child attestation. Nothing else may launch it and it
launches nothing else.

WHY A CLOSED LITERAL REGISTRY. The writer census grants launcher
coverage per stage DIRECTORY: `tools/lb_qa.py` resolves
`blender_scripts/authoring/<stage>.py` and can reach nothing else. The
Lord Z modules live one level down, under `blender_scripts/authoring/
lord_z/`, and are covered ONLY through this file, ONLY when they are
imported statically below and their callable is named in `REGISTRY`
under a literal `(action, component)` key. A JSON field naming a
module, a dynamic import, a prefix match, or an unregistered nested file
is uncovered by construction -- `factory.supervisor.census.delegated_
dispatch` checks exactly that and the census tests mutate this file to
prove it.

THE ASSERTION COMES FIRST. `assert_inherited_transaction` runs before
the job is even read, so an unsanctioned `blender -b --python` of this
file stops here with no owner rather than opening a source.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

from blender_scripts.authoring.lord_z import common  # noqa: E402
from blender_scripts.authoring.lord_z import foundation_probe  # noqa: E402
from blender_scripts.authoring.lord_z import import_sources  # noqa: E402
from blender_scripts.authoring.lord_z import hands_digits  # noqa: E402
from blender_scripts.authoring.lord_z import head_face_ears  # noqa: E402
from blender_scripts.authoring.lord_z import torso_back_pelvis  # noqa: E402
from blender_scripts.authoring.lord_z import neck_shoulders  # noqa: E402
from blender_scripts.authoring.lord_z import upper_arms_elbows  # noqa: E402
from blender_scripts.authoring.lord_z import forearms_wrists  # noqa: E402
from blender_scripts.authoring.lord_z import thighs_knees  # noqa: E402
from blender_scripts.authoring.lord_z import lower_legs_ankles_feet  # noqa: E402
from blender_scripts.authoring.lord_z import tail  # noqa: E402
from blender_scripts.authoring.lord_z import measure_interfaces  # noqa: E402
from blender_scripts.authoring.lord_z import retopo_head  # noqa: E402
from blender_scripts.authoring.lord_z import quadriflow_diagnosis  # noqa: E402
from blender_scripts.authoring.lord_z import scaffold_audit  # noqa: E402
from blender_scripts.authoring.lord_z import ear_mask  # noqa: E402
from blender_scripts.authoring.lord_z import t4_export  # noqa: E402
from blender_scripts.authoring.lord_z import t4_refit  # noqa: E402
from blender_scripts.authoring.lord_z import t4_ears  # noqa: E402
from blender_scripts.authoring.lord_z import fast_preview
from blender_scripts.authoring.lord_z import hybrid_retopo
from blender_scripts.authoring.lord_z import hybrid_feature
from blender_scripts.authoring.lord_z import hybrid_clean
from blender_scripts.authoring.lord_z import hybrid_replace
from blender_scripts.authoring.lord_z import local_repair
from blender_scripts.authoring.lord_z import micro_patch
from blender_scripts.authoring.lord_z import interactive_handoff
from blender_scripts.authoring.lord_z import t4_donor  # noqa: E402
from blender_scripts.authoring.lord_z import t4_manual  # noqa: E402
from blender_scripts.authoring.lord_z import master_regions  # noqa: E402
from blender_scripts.authoring.lord_z import master_equivalence  # noqa: E402
from blender_scripts.authoring.lord_z import whole_character_render  # noqa: E402
from blender_scripts.authoring.lord_z import medallion_field  # noqa: E402
from blender_scripts.authoring.lord_z import pendant_untangle  # noqa: E402
from blender_scripts.authoring.lord_z import pendant_reconstruct  # noqa: E402
from blender_scripts.authoring.lord_z import medallion_verify  # noqa: E402
from blender_scripts.authoring.lord_z import forearm_connector  # noqa: E402
from blender_scripts.authoring.lord_z import hand_integration  # noqa: E402
from blender_scripts.authoring.lord_z import wrist_material_diagnostic  # noqa: E402
from blender_scripts.authoring.lord_z import wrist_geometry_diagnostic  # noqa: E402
from blender_scripts.authoring.lord_z import wrist_corrected_candidate  # noqa: E402
from blender_scripts.authoring.lord_z import wrist_clay_silhouette  # noqa: E402
from blender_scripts.authoring.lord_z import wrist_cuff_rebuild  # noqa: E402
from blender_scripts.authoring.lord_z import wrist_separate_cuff  # noqa: E402
from blender_scripts.authoring.lord_z import meshy_cuff_survey  # noqa: E402
from blender_scripts.authoring.lord_z import meshy_cuff_transfer  # noqa: E402
from blender_scripts.authoring.lord_z import cuff_source_pilot  # noqa: E402
from blender_scripts.authoring.lord_z import cuff_target_diagnostic  # noqa: E402
from blender_scripts.authoring.lord_z import rig_bind  # noqa: E402
from blender_scripts.authoring.lord_z import uv_material_verify  # noqa: E402
from blender_scripts.authoring.lord_z import unity_export  # noqa: E402
from blender_scripts.authoring.lord_z import rig_correct_hands  # noqa: E402
from blender_scripts.authoring.lord_z import pose_crossing_audit  # noqa: E402
from blender_scripts.authoring.lord_z import rig_correct_body  # noqa: E402
from blender_scripts.authoring.lord_z import hand_sculpt  # noqa: E402
from blender_scripts.authoring.lord_z import hand_correctives  # noqa: E402
from blender_scripts.authoring.lord_z import pose_boards  # noqa: E402
from blender_scripts.authoring.lord_z import candidate_provenance  # noqa: E402
from blender_scripts.authoring.lord_z import head_hand_review  # noqa: E402
from blender_scripts.authoring.lord_z import hand_isolation_audit  # noqa: E402
from blender_scripts.authoring.lord_z.iterations.torso_back_pelvis import (  # noqa: E402
    i001_hidden_body_under_garments, i002_authored_anatomy_and_thigh_loops,
    i003_defined_anatomy_and_symmetric_thigh_loops, i004_source_bound_torso)

#: (action, component) -> callable. A LITERAL. Adding an entry means
#: adding a static import above and a line here, in one reviewed diff.
#:
#: NOT_VALIDATED_DO_NOT_EXECUTE, and therefore not imported and not
#: registered: factory/components/junctionfix.py,
#: blender_scripts/authoring/lord_z/head_refit.py and
#: blender_scripts/authoring/lord_z/ornament_rebuild.py. They were written
#: on top of a verifier an independent audit then failed, and none of them
#: has ever run. They stay in the tree because deleting work is not how
#: this repository records a decision; they are not reachable from here
#: until the T4 verifier passes.
#: See docs/r14/evidence/phase-2/t4-quarantine.json.
REGISTRY = {
    ("measure-foundation", "foundation"): foundation_probe.run,
    ("import-sources", "source"): import_sources.run,
    ("measure-hands", "hands-digits"): hands_digits.measure,
    ("author-component", "hands-digits"): hands_digits.run,
    ("measure-head", "head-face-ears"): head_face_ears.measure,
    ("author-component", "torso-back-pelvis"): torso_back_pelvis.run,
    ("author-component", "neck-shoulders"): neck_shoulders.run,
    ("author-component", "upper-arms-elbows"): upper_arms_elbows.run,
    ("author-component", "forearms-wrists"): forearms_wrists.run,
    ("author-component", "thighs-knees"): thighs_knees.run,
    ("author-component", "lower-legs-ankles-feet"): lower_legs_ankles_feet.run,
    ("author-component", "tail"): tail.run,
    # The whole-character build. `verify-master-equivalence` is the
    # gate the derived .blend must pass before it may be used as a
    # measurement source at all (Gary, 2026-09-18): the APPROVED
    # bytes are the GLB's, and a proxy earns its use read-only.
    ("verify-master-equivalence", "whole-character"):
        master_equivalence.run,
    ("measure-master-regions", "whole-character"): master_regions.run,
    # T3: nothing is authored until the ten interfaces bind.
    ("measure-interfaces", "whole-character"): measure_interfaces.run,
    # T4: the head and ears, against the approved surface, only
    # once the pre-authoring geometry contract binds.
    ("author-head", "whole-character"): retopo_head.run,
    # Why does QuadriFlow decline this head? Authors nothing.
    ("diagnose-quadriflow", "whole-character"):
        quadriflow_diagnosis.run,
    # T4 step 1: is the candidate head usable as a TOPOLOGY
    # scaffold? Audits; authors nothing.
    ("audit-scaffold", "whole-character"): scaffold_audit.run,
    # The authored ear-ornament removal mask: a
    # region-specific override, decided by eye and frozen to
    # polygon indices.
    ("author-ear-mask", "whole-character"): ear_mask.run,
    # Raw mesh, raw cameras, overlays. Judges nothing; the
    # independent verifier reads what this writes.
    ("export-t4", "whole-character"): t4_export.run,
    ("remove-t4", "whole-character"): t4_export.run_removal,
    ("refit-t4", "whole-character"): t4_refit.run_refit,
    ("measure-ears", "whole-character"): t4_ears.run_measure,
    ("author-ears", "whole-character"): t4_ears.run_author,
    ("root-overlay", "whole-character"): t4_ears.run_root_overlay,
    ("ab-overlay", "whole-character"): t4_ears.run_ab_overlay,
    ("ab-bind", "whole-character"): t4_ears.run_ab_bind,
    ("build-ears", "whole-character"): t4_ears.run_ear_build,
    ("guide-overlay", "whole-character"): t4_ears.run_guide_overlay,
    ("author-blade", "whole-character"): t4_manual.run_blade,
    ("author-rim", "whole-character"): t4_manual.run_rim,
    ("rim-overlay", "whole-character"): t4_manual.run_rim_overlay,
    ("bead-landmarks", "whole-character"): t4_manual.run_bead_landmarks,
    # bead-ruler / bead-select RETIRED (Part D D4): t4_manual.run_bead_ruler and run_bead_segment are defined in no committed file (they existed only in an uncommitted checkout, lesson seq 32);
    # the dispatcher may not name a callable that a clean checkout cannot import.
    ("ear-ledger", "whole-character"): t4_ears.run_ledger,
    ("ear-ledger-adaptive", "whole-character"): t4_ears.run_adaptive_ledger,
    # FAST_FULL_CHARACTER_PREVIEW. Gary 2026-09-19: the serial
    # T4 -> T5 -> T6 chain is superseded and no visible region may
    # block construction of the rest of the character.
    ("fast-preview", "whole-character"): fast_preview.run_preview,
    # HYBRID_GAME_ASSET_RETOPO. Weighted global decimation is
    # REJECTED_METHOD; this route builds a new surface instead of
    # collapsing the old one.
    ("retopo-blockout", "whole-character"): hybrid_retopo.run_blockout,
    ("retopo-identity", "whole-character"): hybrid_retopo.run_identity,
    ("retopo-identity-2", "whole-character"): hybrid_retopo.run_identity_2,
    # HYBRID_FEATURE_LAYER. Gary 2026-09-20: voxel per-region assembly is
    # REJECTED_METHOD; Stage A body + ring-cut identity parts + separate
    # feature components from bounded geometric masks.
    ("feature-assemble", "whole-character"): hybrid_feature.run_feature_assemble,
    ("feature-masks", "whole-character"): hybrid_feature.run_feature_masks,
    ("body-density-compare", "whole-character"): hybrid_feature.run_body_density_compare,
    ("feature-prepare", "whole-character"): hybrid_feature.run_feature_prepare,
    ("feature-assemble-2", "whole-character"): hybrid_feature.run_feature_assemble_2,
    ("feature-clean", "whole-character"): hybrid_clean.run_feature_clean,
    ("feature-replace", "whole-character"): hybrid_replace.run_feature_replace,
    ("local-repair", "whole-character"): local_repair.run_local_repair,
    ("pendant-patch", "whole-character"): micro_patch.run_pendant_patch,
    # AUTONOMOUS_PENDANT_UNTANGLE (Gary 2026-09-21: autonomy is a requirement;
    # the manual handoff is CANCELLED_AS_PRODUCTION_ROUTE). Route A then B.
    ("pendant-untangle", "whole-character"): pendant_untangle.run_untangle,
    # TARGET_CONSTRAINED_DROP_RECONSTRUCTION (Gary 2026-09-22): the lower drop
    # pendant rebuilt from the master inside the smallest simple boundary.
    ("pendant-reconstruct", "whole-character"): pendant_reconstruct.run_reconstruct,
    # READ-ONLY: the accepted medallion is byte-identical on the adopted candidate
    ("medallion-verify", "whole-character"): medallion_verify.run_verify,
    # READ-ONLY: the af-lord-z-forearm-connector/1 records the hand component has
    # demanded since it was written and that NOTHING produced -- the only instances
    # were test fixtures, so hands-digits could never run.
    ("forearm-connector", "whole-character"): forearm_connector.run_extract,
    # ONE bounded integration candidate: the rejected hands out at the declared
    # station, the accepted station-cut P-8k hands in, welded through the measured
    # 24-point rings, and exactly two authorised donor reductions.
    ("hand-integration", "whole-character"): hand_integration.run_integrate,
    ("wrist-material-diagnostic", "whole-character"):
        wrist_material_diagnostic.run_material_only,
    ("wrist-geometry-diagnostic", "whole-character"):
        wrist_geometry_diagnostic.run_geometry_only,
    ("wrist-corrected-candidate", "whole-character"):
        wrist_corrected_candidate.run_corrected_candidate,
    # ONE clay silhouette candidate from d45: radial re-profile only, whole-file freeze proof
    ("wrist-clay-silhouette", "whole-character"):
        wrist_clay_silhouette.run_clay_silhouette,
    # both cuffs rebuilt as ring topology from d45 (clay + local UV/material)
    ("wrist-cuff-rebuild", "whole-character"):
        wrist_cuff_rebuild.run_cuff_rebuild,
    # each cuff a SEPARATE closed garment over the preserved d45 arm (supersedes the ring tube)
    ("wrist-separate-cuff", "whole-character"):
        wrist_separate_cuff.run_separate_cuff,
    # READ-ONLY: the Meshy master's cuff (arm-extract) beside the current parent
    ("meshy-cuff-survey", "whole-character"): meshy_cuff_survey.run_survey,
    # the Meshy master's own cuff carried onto the parent at its source position
    ("meshy-cuff-transfer", "whole-character"): meshy_cuff_transfer.run_transfer,
    # ISOLATED pilot: the actual Meshy cuff surface retopologised (SOURCE_SURFACE_RETOPOLOGY)
    ("cuff-source-pilot", "whole-character"): cuff_source_pilot.run_pilot,
    # TARGET_AUTHORING: the refused cuffs assembled on the parent (+ one declared correction)
    ("cuff-target-diagnostic", "whole-character"): cuff_target_diagnostic.run_diagnostic,
    # the accepted candidate bound to the working armature; deformation measured under the library poses
    ("rig-bind", "whole-character"): rig_bind.run_bind,
    # READ-ONLY: UVs, materials and images of the bound candidate against the accepted one
    ("uv-material-verify", "whole-character"): uv_material_verify.run_verify,
    # the FBX Unity reads, round-tripped and measured; textures beside it
    ("unity-export", "whole-character"): unity_export.run_export,
    # RIG_VISUAL_REFUSED_V1: finger bones retargeted to the accepted hand, hand weights re-authored, outside frozen
    ("rig-correct-hands", "whole-character"): rig_correct_hands.run_correct,
    # READ-ONLY: every posed crossing located, clustered and rendered close up
    ("pose-crossing-audit", "whole-character"): pose_crossing_audit.run_audit,
    # region weighting corrections driven by the audit's clusters, each kept only if measured to help
    ("rig-correct-body", "whole-character"): rig_correct_body.run_correct,
    # HANDS REFUSED_V1: rigid finger fan and thumb abduction for neutral separation
    ("hand-sculpt", "whole-character"): hand_sculpt.run_sculpt,
    # corrective shape keys for the declared hand/wrist envelopes, proved at the pose
    ("hand-correctives", "whole-character"): hand_correctives.run_correctives,
    # READ-ONLY: matched before/after boards, framed from the bones each view names
    ("pose-boards", "whole-character"): pose_boards.run_boards,
    ("prepare-handoff", "whole-character"): interactive_handoff.run_prepare,
    ("verify-handoff", "whole-character"): interactive_handoff.run_verify,
    # EXACT_ARTWORK_FIELD_REPLACE. Gary 2026-09-21: Source A, LANCZOS, on the
    # REPAIRED candidate only; refuses any other candidate or artwork hash.
    ("medallion-field-replace", "whole-character"): medallion_field.run_field_replace,
    ("donor-sweep", "whole-character"): t4_donor.run_sweep,
    ("donor-board", "whole-character"): t4_donor.run_boards,
    ("donor-board2", "whole-character"): t4_donor.run_boards2,
    ("render-diagnostic", "whole-character"):
        whole_character_render.diagnostic,
    ("render-checkpoint", "whole-character"):
        whole_character_render.checkpoint,
    # Tasks 9 and 10: what the SHIPPED candidate actually carries, read
    # as geometry and as a rig rather than as a frozen PASS record.
    ("verify-candidate-provenance", "whole-character"):
        candidate_provenance.run,
    # Task 9 redone: the head ISOLATED and aligned, not the whole body.
    ("review-head-and-hands", "whole-character"): head_hand_review.run,
    # Diagnostic: why was another arm in the hand board, and is
    # the candidate itself duplicated? Repairs nothing.
    ("audit-hand-isolation", "whole-character"):
        hand_isolation_audit.run,
}


#: (component, sequence) -> the ONE correction's `apply`. A LITERAL, one
#: reviewed line per defect packet, beside the static import of the
#: module the packet names. Iteration zero needs no entry.
ITERATIONS = {
    ("torso-back-pelvis", 1): i001_hidden_body_under_garments.apply,
    ("torso-back-pelvis", 2): i002_authored_anatomy_and_thigh_loops.apply,
    ("torso-back-pelvis", 3): i003_defined_anatomy_and_symmetric_thigh_loops.apply,
    ("torso-back-pelvis", 4): i004_source_bound_torso.apply,
}


def dispatch(job: dict):
    key = (job.get("action"), job.get("component"))
    if key not in REGISTRY:
        raise common.JobError(
            f"no registered Lord Z action for {key!r}; the registry is "
            f"closed: {sorted(REGISTRY)}")
    sequence = int(job.get("sequence") or 0)
    if sequence > 0:
        wired = (job.get("component"), sequence)
        if wired not in ITERATIONS:
            raise common.JobError(
                f"no correction is wired for {wired!r}; the iterations table "
                f"is closed: {sorted(ITERATIONS)}")
        job["_correction"] = ITERATIONS[wired]
    return REGISTRY[key](job)


def main(argv=None) -> int:
    assert_inherited_transaction("lord_z_component_stage")
    job = common.load_job(common.job_path_from_argv(argv))
    result = dispatch(job)
    print(f"[lord_z] {job['action']} {job['component']} -> "
          f"{job['receipt']} ({result.get('seconds')} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
