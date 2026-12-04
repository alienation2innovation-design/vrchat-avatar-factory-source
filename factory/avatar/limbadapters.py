"""Domain adapters for `contracts/pipeline/lord-zyvrax-limb.json`.

WHAT THIS EXISTS FOR. `z-domain-gates` made the limb contract's
`domain_gates` load-bearing: all eighteen nodes now compose UNPROVEN
instead of falsely CURRENT. That lane's closing words named the risk it
was handing on --

    This patch makes the declaration load-bearing; it does not measure
    anything. Until an adapter supplies verdicts, every limb node is
    UNPROVEN. That is honest and it is also unusable, and someone will
    be tempted to relax the gate rather than write the adapter.

-- so this module is the adapter, and NOTHING here relaxes a gate. No
threshold is defined in this file. Every limit an adapter compares
against is read out of a committed contract that some other lane
authored and owns.

WHAT AN ADAPTER MAY ANSWER FROM. A committed, host-readable artefact,
named by path and pinned by sha256 in the verdict it produces. That is
enforced, not merely intended: `verdict()` refuses to build a row with
no evidence path. An adapter cannot answer from a prior, from a
campaign document's prose, or from canon, because none of those can be
supplied as an evidence file.

THE FOUR REFUSALS THIS MODULE IS BUILT AROUND. Each is a way a gate can
look measured while measuring nothing, and each has already happened
somewhere in this repository.

1.  **A gate name nothing declares.** `register()` refuses a name that
    no node of the contract declares. The brief for this lane named
    `no_limb_weight_outside_envelope` as an already-answerable gate; it
    appears nowhere in the contract, and `evaluate_composed` silently
    IGNORES extra keys in an adapter's `gates` map. An adapter keyed to
    it would have run, produced a number, contributed nothing, and left
    no trace of having contributed nothing.

2.  **A gate reported at a node that does not declare it.**
    `domain_verdicts()` refuses. `depgraph.gates_for` matches by name
    per node, so a verdict filed at the wrong node is invisible in both
    directions at once.

3.  **A verdict measured on the wrong subject.** Every verdict names
    the subject it measured. A subject that is not the node's subject
    can never produce PASS -- it produces UNMEASURED carrying the
    number as `signal`. This is the failure that once put Gary in a
    headset wearing a package seven hours older than the fix it was
    supposed to carry: nothing compared the thing under test with the
    thing being certified.

4.  **A node status asserted rather than derived.** `evaluate_composed`
    takes the node status from the adapter and does NOT check that the
    adapter measured every gate it declared -- an adapter may hand it
    CURRENT while `unmeasured_gates` is non-empty and the node composes
    CURRENT anyway. So this module never asserts a node status. It
    derives one from the per-gate rows, and CURRENT requires every
    declared gate PASS.

POSE. Every committed `sil_*` record is HANG pose and
`limb_silhouette_probe` measures REST -- 50.370 mm of bideltoid, in the
direction of the defect this campaign is chasing. `compare_poses()` is
called and its verdict is carried in the row. Gary's ruling of
2026-09-03 is binding: anatomy is never certified or rejected from a
POSE_CONFOUNDED comparison, so no adapter here turns a `sil_*` number
into an anatomical verdict.

NO BLENDER. Nothing in this module imports `bpy`, opens a `.blend` or
starts a Blender process. `blender_scripts.authoring.lb_retopo.s3_limbs`
imports `bpy` unguarded at module scope and is therefore read with
`ast`, never imported.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from factory.avatar import depgraph as D
from factory.motion.gates import FAIL, NOT_APPLICABLE, PASS, UNMEASURED

SCHEMA = "af-limb-adapters/1"

#: The pipeline these adapters are written against. An adapter set is
#: bound to one contract; pointing it at another is a different job.
PIPELINE_ID = "lord-zyvrax-limb"

#: What a gate row may say. Deliberately the SAME four words the motion
#: gate library uses, imported from it rather than restated, so a
#: reader never has to work out whether two vocabularies agree.
GATE_STATUSES = (PASS, FAIL, UNMEASURED, NOT_APPLICABLE)


class AdapterError(RuntimeError):
    """An adapter was asked for something it must not answer."""


# =====================================================================
# 1. The triage
# =====================================================================
#
# All 37 distinct gate names of the limb contract, classified by WHAT
# COULD SUPPLY A VERDICT. This is data, not prose, so the report and
# the tests read the same table and a name cannot drift between them.
#
# `blocked_by` is required for everything that is not MEASURABLE_NOW
# and names the exact missing thing -- not "needs Blender", but which
# probe output, which contract field, which unresolved quantity.

MEASURABLE_NOW = "MEASURABLE_NOW"
NEEDS_GEOMETRY_LEASE = "NEEDS_GEOMETRY_LEASE"
HUMAN = "HUMAN"
UNRESOLVED_UPSTREAM = "UNRESOLVED_UPSTREAM"

TRIAGE_CLASSES = (MEASURABLE_NOW, NEEDS_GEOMETRY_LEASE, HUMAN,
                  UNRESOLVED_UPSTREAM)

TRIAGE = {
    # -- MEASURABLE NOW, and an adapter below answers each one --------
    "authority_resolved_per_feature": {
        "triage": MEASURABLE_NOW,
        "reason": "the source lock records every authority conflict "
                  "with a status field; whether one is still OPEN is a "
                  "read, not a judgement",
        "reads": "contracts/reference/zyvrax-limb-source-lock.json",
    },
    "reference_gaps_declared": {
        "triage": MEASURABLE_NOW,
        "reason": "the coverage register names the regions with no "
                  "primary view and the quantities no reference can "
                  "supply; a gap that is declared in neither register "
                  "is an undeclared gap",
        "reads": "contracts/reference/zyvrax-limb-coverage.json",
    },
    "reference_gap_flagged": {
        "triage": MEASURABLE_NOW,
        "reason": "per node, whether that node's region is carried in "
                  "one of the two gap registers. It takes BOTH: the "
                  "palm has a primary view and is still a gap, because "
                  "`palm_arch_and_depth` is a quantity the reference "
                  "cannot supply",
        "reads": "contracts/reference/zyvrax-limb-coverage.json, "
                 "contracts/reference/zyvrax-limb-authority.json",
    },
    "digit_landmarks_present": {
        "triage": MEASURABLE_NOW,
        "reason": "the only limb landmark producer in the repository "
                  "is `s3_limbs.joint_sites()`, and which site names it "
                  "can ever emit is a static property of committed "
                  "source. Read with `ast`; the module imports bpy",
        "reads": "blender_scripts/authoring/lb_retopo/s3_limbs.py",
    },
    "silhouette_pose_declared": {
        "triage": MEASURABLE_NOW,
        "reason": "every committed silhouette record carries a `pose` "
                  "field, and `compare_poses()` says whether it may be "
                  "read beside the probe's own pose",
        "reads": "docs/r14/evidence/z-blender-1/sil_*.json",
    },
    "reach_envelope_clear": {
        "triage": MEASURABLE_NOW,
        "reason": "NOT the old '0 failed IK cells'. What is measurable "
                  "is whether that recorded cell still describes the "
                  "current body -- `reachprep.evidence_currency` "
                  "answers it from two committed records and REFUSES",
        "reads": "docs/r14/evidence/z-blender-1/p0_inventory.json, "
                 "docs/r14/evidence/z-blender-1/verify_candidate.json",
    },
    "bilateral_bone_symmetry": {
        "triage": MEASURABLE_NOW,
        "reason": "a committed verify record carries a measured "
                  "bilateral row. The measurement runs; its SUBJECT is "
                  "a superseded candidate, so the adapter reports "
                  "UNMEASURED for this node and carries the number as "
                  "signal rather than certifying an armature nobody "
                  "has built yet",
        "reads": "docs/r14/evidence/z-blender-1/verify_candidate.json",
    },

    # -- HUMAN ---------------------------------------------------------
    "gary_approved": {
        "triage": HUMAN,
        "reason": "Gary is the visual gate. No agent records this, and "
                  "`_carry_forward` already refuses to let a human "
                  "result inherit across a generation -- undisturbed "
                  "here",
        "blocked_by": "a real ledger row binding an approval to one "
                      "candidate id",
    },

    # -- UNRESOLVED UPSTREAM: the QUANTITY is unresolved ---------------
    "digit_count_is_four": {
        "triage": UNRESOLVED_UPSTREAM,
        "reason": "canon is permanently 1 thumb + 3 fingers, and canon "
                  "is not a measurement. MASTER_DIGIT_COUNT returns 4 "
                  "on the master and 3-or-2 on a build known to have "
                  "four, so the probe is not validated. An adapter "
                  "that answered this would be reporting the canon",
        "blocked_by": "a digit-count probe validated against a build "
                      "whose count is independently known",
    },
    "bideltoid_width": {
        "triage": UNRESOLVED_UPSTREAM,
        "reason": "skin-only bideltoid is refused on all three builds "
                  "-- no separator candidate meets the pre-registered "
                  "policy -- and every committed number is HANG pose "
                  "against a REST probe, 50.370 mm in the direction of "
                  "the defect. The target is 534.2 primary / 523.5 "
                  "lower boundary and MIDPOINTING IS FORBIDDEN, so "
                  "there is not even one number to compare against",
        "blocked_by": "an accepted skin/armour separator, plus a "
                      "same-pose subject",
    },
    "deltoid_cap_depth": {
        "triage": UNRESOLVED_UPSTREAM,
        "reason": "cap depth subtracts a joint separation, the master "
                  "has no armature, so MASTER_DELTOID_CAP_DEPTH cannot "
                  "be expressed at all. `cap_depth_record` returns "
                  "UNRESOLVED by design and that is the correct answer",
        "blocked_by": "a joint separation measured on the subject, "
                      "which needs an armature the master lacks",
    },
    "palm_width_depth_measured": {
        "triage": UNRESOLVED_UPSTREAM,
        "reason": "palm width, depth and arch were never authored, and "
                  "`palm_arch_and_depth` is registered as a quantity "
                  "the reference cannot supply. The node's own stop "
                  "criterion says an unmeasurable palm is a finding "
                  "rather than a pass",
        "blocked_by": "a palm width/depth definition on a subject, "
                      "which no artefact currently carries",
    },
    "axilla_height": {
        "triage": UNRESOLVED_UPSTREAM,
        "reason": "`axilla_shape` is a declared REFERENCE GAP with no "
                  "primary view and no authority. The lease would "
                  "produce a height; there is no committed band to "
                  "compare it against, so the lease alone does not "
                  "make this answerable",
        "blocked_by": "an axilla authority -- a supplied reference or "
                      "Gary's explicit artistic ruling",
    },

    # -- NEEDS THE GEOMETRY LEASE --------------------------------------
    "pointer_matches_disk": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "no Blender is needed -- it is a sha256 of a file "
                  "against a recorded pointer -- but the subject is "
                  "not in this checkout. Recorded here as a lease gate "
                  "because the missing thing is the same missing "
                  "thing: an artefact under builds/",
        # The pointer is named by FILENAME and not by full path on
        # purpose. `test_nothing_avatar_specific_is_hardcoded_in_the
        # _bridge` refuses an avatar id in any operative string literal
        # under `factory/avatar/`, and it caught this row -- correctly.
        # The gate is avatar-agnostic; only the checkout that runs it
        # knows which subject directory to look in.
        "blocked_by": "the CURRENT-PC-MASTER.json pointer under "
                      "builds/_work/<subject>/ and the master .blend "
                      "it names; builds/ is gitignored and absent from "
                      "every lane worktree",
    },
    "shoulder_root_placement": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "the landmark rows this gate measures do not exist. "
                  "243.427 mm is diagnostic evidence and Gary ruled it "
                  "is not artistic authority, so it may not stand in "
                  "as the target either",
        "blocked_by": "the rig_landmarks output: shoulder root "
                      "position beside the reference silhouette's, in "
                      "one same-pose comparison",
    },
    "roi_boundary_frozen": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a freeze verdict over an ROI whose geometry has not "
                  "been authored",
        "blocked_by": "`region_contract.verify_freeze` over the "
                      "shoulder girdle edit, eight checks reported "
                      "separately",
    },
    "surface_continuity": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "continuity across the clavicle-to-deltoid "
                  "transition is a mesh property of geometry that does "
                  "not exist",
        "blocked_by": "a normals/edge-continuity probe over the "
                      "authored girdle surface",
    },
    "upper_arm_fullness": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "station radii on an authored upper arm, against the "
                  "concept sheet's ratios",
        "blocked_by": "station-radius rows on the authored upper arm",
    },
    "elbow_taper": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a taper ratio across the elbow of authored geometry",
        "blocked_by": "station-radius rows either side of the elbow",
    },
    "forearm_taper": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a taper ratio along an authored forearm",
        "blocked_by": "station-radius rows along the forearm",
    },
    "twist_zone_loops": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "an edge-loop count in the forearm twist zone; the "
                  "node's stop criterion is fewer than three",
        "blocked_by": "a loop census over the authored forearm",
    },
    "rest_clearance": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a clearance measured at rest on an authored wrist",
        "blocked_by": "a rest-pose clearance probe over the wrist",
    },
    "metacarpal_structure": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a metacarpal structure to hang four digits off, on "
                  "a palm nobody has authored",
        "blocked_by": "the palm output, which is itself blocked on an "
                      "unmeasurable palm",
    },
    "thumb_opposes": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "opposition is a posed measurement and needs both a "
                  "thumb and a pose run",
        "blocked_by": "a posed opposition probe over the authored "
                      "thumb; `thumb_trajectory` is also a declared "
                      "reference gap",
    },
    "thumb_web_deforms": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a deformation of the thumb web under pose",
        "blocked_by": "a posed deformation probe over the authored web",
    },
    "joint_zone_loops": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "MCP, PIP and DIP loop counts. `s3_limbs.joint_sites()` "
                  "names no digit joint, so nothing currently densifies "
                  "one -- the same absence `digit_landmarks_present` "
                  "measures, one stage later",
        "blocked_by": "a loop census over authored digit joints",
    },
    "ring_resolution": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "per-region ring counts for the whole limb",
        "blocked_by": "a topology certificate over the authored limb",
    },
    # ALSO UPDATED by `z8-findings-cleanup`, and NOT in its brief. This
    # row is the same defect as `bilateral_weight_mirror` one entry
    # down: "read by none" was measured before `z5-gate-register`
    # delivered `factory/motion/rigweights.py`. That module's
    # `assemble_unweighted` reads ALL THREE producer spellings --
    # `vertices_with_zero_influence`, `zero_influence_vertices`,
    # `unweighted_vertices` -- refuses when they disagree, and feeds
    # the registered `no_unweighted_vertices` gate. It is read. Only
    # the subject is missing, which is what this row should have said.
    "unweighted_vertices_zero": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "the fact is produced in three places and IS now "
                  "read: `rigweights.assemble_unweighted` normalises "
                  "all three spellings, escalates a disagreement "
                  "rather than picking a side, and FAILS rather than "
                  "reporting UNMEASURED when no producer wrote any of "
                  "them. It still needs a weighted limb to count on",
        "blocked_by": "an authored limb weight set",
        "consumer": "factory.motion.rigweights.assemble_unweighted",
        "no_longer_blocked_by": ("a consumer for the fact -- "
                                 "registered by z5-gate-register"),
    },
    # UPDATED by `z8-findings-cleanup`. THE FIRST HALF OF THIS ROW
    # STOPPED BEING TRUE.
    #
    # It read "no weight-field mirror check exists anywhere in the
    # repository", and named that instrument FIRST in `blocked_by`.
    # `blender_scripts/authoring/motion/weight_mirror.py` now exists --
    # promoted from Z4's `_mirror_job` by `z7-weight-mirror`, schema
    # `af-weight-mirror/1` -- and its fact consumer,
    # `factory.motion.rigweights.assemble_mirror`, reads both its shape
    # and Z4's nested one since `z8-findings-cleanup`. The gate
    # `weight_mirror_support_matched` is registered in
    # `factory/motion/rigweights.py` and its controls are driven.
    #
    # A row that names a missing instrument which has since been built
    # is worse than a vague one: it sends the next reader to write a
    # second copy of something that already exists. What remains
    # blocking is REAL and is named below, and it is not the
    # instrument.
    "bilateral_weight_mirror": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "the instrument EXISTS and its consumer is wired: "
                  "`weight_mirror.mirror_report` decides the verdict "
                  "in pure Python from samples a caller supplies, and "
                  "`rigweights.assemble_mirror` reads it. What is "
                  "missing is a subject and a lease. The BVH half that "
                  "finds the correspondences -- "
                  "`weight_mirror.collect_samples` -- needs bpy and the "
                  "capacity-1 geometry lease, and there is still no "
                  "authored limb weight set to run it on. Note also "
                  "that a run is not automatically a verdict: the "
                  "instrument returns UNPROVEN when correspondences "
                  "land beyond the subject's own median edge, and that "
                  "refuses at the consumer rather than reading as a "
                  "zero",
        "blocked_by": "an authored limb weight set, then the "
                      "capacity-1 geometry lease to run "
                      "`weight_mirror.py --job mirror` over it",
        "instrument": "blender_scripts/authoring/motion/weight_mirror.py",
        "consumer": "factory.motion.rigweights.assemble_mirror",
        "no_longer_blocked_by": ("a weight-field mirror instrument -- "
                                 "built by z7-weight-mirror, wired by "
                                 "z8-findings-cleanup"),
    },
    "immutable_region_frozen": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a freeze verdict over the immutable region after "
                  "the weight edit. Weight explainability alone is "
                  "explicitly refused as freeze proof",
        "blocked_by": "`region_contract.verify_freeze` over the weight "
                      "edit, with the declared-edit check named",
    },
    "no_dominant_weight_attribution": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a constraint on how the weight evidence was "
                  "produced -- 'any nonzero weight on any bone you "
                  "moved', never 'which bone dominates'. There is no "
                  "weight evidence to inspect",
        "blocked_by": "the limb weight evidence, so its method can be "
                      "read",
    },
    "corrective_pose_coverage": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "one corrective per pose in the declared corrective "
                  "set, on shapes nobody has authored",
        "blocked_by": "the corrective shape set",
    },
    "no_upstream_compensation": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "whether a corrective hides an earlier stage's "
                  "failure -- comparable only once both stages have "
                  "outputs",
        "blocked_by": "the corrective set and the weight set, so the "
                      "two can be compared",
    },
    "deformation_attested": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "a deformation record over the five ruling poses "
                  "plus the hand poses, with the pose recorded beside "
                  "every number",
        "blocked_by": "a posed deformation run over the authored limb",
    },
    "reference_gaps_flagged": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "NOT the same gate as `reference_gap_flagged`. This "
                  "one asks whether the RENDERED packet carries the "
                  "flag visibly, which needs the renders",
        "blocked_by": "the visual packet renders",
    },
    "pose_set_complete": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "all five ruling poses present in the packet",
        "blocked_by": "the visual packet renders",
    },
    "cameras_identical": {
        "triage": NEEDS_GEOMETRY_LEASE,
        "reason": "candidate and reference rendered with one camera. "
                  "The render recipe declares the cameras; whether the "
                  "two sides USED the same one is a property of the "
                  "output manifest",
        "blocked_by": "the render manifest, which binds each output to "
                      "its camera",
    },
}


def triage_table(graph=None) -> dict:
    """The triage, checked against the contract it claims to cover.

    Refuses on either kind of drift. A gate the contract declares and
    the table omits is an unclassified gate hiding behind a table that
    looks complete; a table row naming a gate the contract does not
    declare is the `no_limb_weight_outside_envelope` mistake in the
    other direction.
    """
    declared = declared_gates(graph) if graph is not None else None
    if declared is not None:
        missing = sorted(set(declared) - set(TRIAGE))
        extra = sorted(set(TRIAGE) - set(declared))
        if missing or extra:
            raise AdapterError(
                f"the triage table and the contract disagree; "
                f"unclassified={missing} not_declared={extra}")
    counts = {name: 0 for name in TRIAGE_CLASSES}
    for row in TRIAGE.values():
        counts[row["triage"]] += 1
    return {"schema": SCHEMA, "pipeline_id": PIPELINE_ID,
            "gates": dict(TRIAGE), "counts": counts,
            "total": len(TRIAGE)}


# =====================================================================
# 2. Evidence, and the refusal to answer without it
# =====================================================================

def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence(repo_root, *relative_paths) -> list:
    """Pin each input by path and sha256, or say it is ABSENT.

    An input that is not there is recorded as absent rather than
    skipped. `builds/` does not exist in a lane worktree at all, so
    "the file was not there" and "the adapter did not look" have to
    stay different answers.
    """
    rows = []
    for rel in relative_paths:
        path = Path(repo_root) / rel
        if path.is_file():
            rows.append({"path": str(rel).replace("\\", "/"),
                         "sha256": sha256_of(path),
                         "bytes": path.stat().st_size})
        else:
            rows.append({"path": str(rel).replace("\\", "/"),
                         "sha256": None, "absent": True})
    return rows


def verdict(gate: str, status: str, *, why: str, subject: str,
            evidence_rows, measured=None, signal=None) -> dict:
    """One gate row. Refuses to exist without evidence and a subject.

    THE POINT OF THE REFUSALS. An adapter that answers from a prior has
    no evidence file to name and no subject it measured, so it cannot
    build a row here. That is the whole defence against the thing this
    lane was warned about: a larger number of adapters that answer from
    a prior is worse than a smaller number that measure.
    """
    if status not in GATE_STATUSES:
        raise AdapterError(
            f"{gate}: {status!r} is not one of {list(GATE_STATUSES)}")
    rows = list(evidence_rows or ())
    if not rows:
        raise AdapterError(
            f"{gate}: a verdict must name the committed artefact it "
            f"was measured from. An adapter with no evidence path is "
            f"answering from a prior")
    if not subject:
        raise AdapterError(
            f"{gate}: a verdict must name the subject it measured. "
            f"'Measured on something' and 'measured on the thing being "
            f"certified' are the distinction that once cost a physical "
            f"test")
    if status == PASS and any(row.get("absent") for row in rows):
        raise AdapterError(
            f"{gate}: PASS from evidence that is not on disk. An "
            f"absent input is UNMEASURED, never a pass")
    row = {"gate": gate, "status": status, "why": why,
           "subject": subject, "evidence": rows}
    if measured is not None:
        row["measured"] = measured
    if signal is not None:
        # A number the adapter genuinely measured, which is NOT the
        # verdict. Carried beside the row and never inside it -- Z4's
        # weight-explainability rule, applied to the same hazard.
        row["signal"] = signal
    return row


# =====================================================================
# 3. The registry
# =====================================================================

_ADAPTERS = {}


def declared_gates(graph=None) -> dict:
    """gate name -> the node ids that declare it, from the CONTRACT.

    The contract is the authority on which gates exist. Anything else
    -- this module's own table, a brief, a campaign document -- is a
    claim about the contract and is checked against it.
    """
    graph = graph if graph is not None else load_limb_graph()
    out = {}
    for node_id in graph["order"]:
        for gate in D.gates_for(graph["nodes"][node_id]):
            out.setdefault(gate, []).append(node_id)
    return out


def register(gate: str, fn=None, *, graph=None):
    """Bind an adapter to a gate the contract actually declares.

    REFUSES AN UNDECLARED NAME, and this is not defensive tidiness.
    `evaluate_composed` computes `unmeasured_gates` as the declared
    gates missing from the adapter's map and never looks at the other
    direction, so a key nobody declared is dropped in silence. This
    lane's own brief named `no_limb_weight_outside_envelope` as an
    already-answerable gate; it is declared by no node of this
    contract. An adapter written to it would have measured something
    real, contributed nothing, and reported no error.
    """
    def bind(func):
        names = declared_gates(graph)
        if gate not in names:
            raise AdapterError(
                f"no node of {PIPELINE_ID} declares a gate named "
                f"{gate!r}, so a verdict for it can never be read. "
                f"`evaluate_composed` ignores an undeclared key "
                f"silently. Declared gates: {sorted(names)}")
        _ADAPTERS[gate] = func
        return func
    return bind if fn is None else bind(fn)


def adapters() -> dict:
    return dict(_ADAPTERS)


def load_limb_graph(repo_root=None) -> dict:
    return D.load_graph(PIPELINE_ID, repo_root or repo_root_default())


def repo_root_default() -> Path:
    """This checkout's root: three parents up from this file.

    factory/avatar/limbadapters.py -> factory/avatar -> factory -> root
    """
    return Path(__file__).resolve().parents[2]


# =====================================================================
# 4. The adapters
# =====================================================================

SOURCE_LOCK = "contracts/reference/zyvrax-limb-source-lock.json"
COVERAGE = "contracts/reference/zyvrax-limb-coverage.json"
AUTHORITY = "contracts/reference/zyvrax-limb-authority.json"
S3_LIMBS = "blender_scripts/authoring/lb_retopo/s3_limbs.py"
INVENTORY = "docs/r14/evidence/z-blender-1/p0_inventory.json"
VERIFY_CANDIDATE = "docs/r14/evidence/z-blender-1/verify_candidate.json"
SIL_RECORDS = ("docs/r14/evidence/z-blender-1/sil_current.json",
               "docs/r14/evidence/z-blender-1/sil_s3.json",
               "docs/r14/evidence/z-blender-1/sil_candidate.json")

#: A conflict is settled when its own status field says so. The words
#: are matched case-insensitively against the START of the status,
#: because the committed statuses are sentences ("OPEN -- ESCALATED TO
#: GARY. ..."). Matching anywhere in the string would read the word
#: "RESOLVED" out of a sentence explaining that nothing is resolved.
SETTLED_PREFIXES = ("RESOLVED", "SETTLED", "CLOSED", "RULED")


def _load(repo_root, rel):
    path = Path(repo_root) / rel
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def measure_authority_resolved_per_feature(repo_root) -> dict:
    """Is every declared authority conflict settled in the lock?

    The node's `expected_output` is the source lock "with every
    authority_conflict resolved", and each conflict carries its own
    status. This reads that field and nothing else.

    IT DOES NOT READ THE RULING DOCUMENT, deliberately.
    `docs/r14/ZYVRAX-AUTHORITY-HIERARCHY.md` records Gary's binding
    ruling of 2026-09-03 settling `sheet_vs_master_arm_volume`, and the
    lock -- measured the same day -- still says OPEN. Answering from
    the prose would make the gate green while the machine-readable
    contract every other consumer reads still says otherwise. The
    disagreement is the finding; hiding it is not this module's job.
    """
    rows = evidence(repo_root, SOURCE_LOCK)
    lock = _load(repo_root, SOURCE_LOCK)
    if lock is None:
        return verdict(
            "authority_resolved_per_feature", UNMEASURED,
            why="the source lock is not in this checkout",
            subject="contracts/reference/zyvrax-limb-source-lock.json",
            evidence_rows=rows)
    conflicts = lock.get("authority_conflicts") or []
    unsettled = []
    for conflict in conflicts:
        status = str(conflict.get("status") or "").strip().upper()
        if not status.startswith(SETTLED_PREFIXES):
            unsettled.append({"id": conflict.get("id"),
                              "quantity": conflict.get("quantity"),
                              "status": conflict.get("status")})
    if not conflicts:
        return verdict(
            "authority_resolved_per_feature", UNMEASURED,
            why="the lock declares no conflicts at all, which is not "
                "the same as having resolved them; an empty register "
                "is not evidence that nobody disagreed",
            subject=f"{SOURCE_LOCK}#/authority_conflicts",
            evidence_rows=rows, measured=0)
    if unsettled:
        return verdict(
            "authority_resolved_per_feature", FAIL,
            why=(f"{len(unsettled)} of {len(conflicts)} declared "
                 f"authority conflicts are still unsettled in the "
                 f"lock: "
                 + "; ".join(f"{c['id']} ({c['quantity']})"
                             for c in unsettled)
                 + ". The node's own stop criterion is 'a feature "
                   "whose authority is unresolved: STOP, do not pick'"),
            subject=f"{SOURCE_LOCK}#/authority_conflicts",
            evidence_rows=rows, measured=len(unsettled),
            signal={"unsettled": unsettled,
                    "conflicts_declared": len(conflicts)})
    return verdict(
        "authority_resolved_per_feature", PASS,
        why=f"all {len(conflicts)} declared authority conflicts carry "
            f"a settled status",
        subject=f"{SOURCE_LOCK}#/authority_conflicts",
        evidence_rows=rows, measured=0)


def _gap_registers(repo_root):
    """The two places a reference gap can be declared, and why both.

    A REGION can have no primary view at all; a QUANTITY can be one no
    reference could ever supply even where the region is covered. The
    palm is the case that forces reading both: it has a primary view --
    the wrist/hand callout, which owns the DORSUM only -- and
    `palm_arch_and_depth` is still registered as unsupplied.
    """
    coverage = _load(repo_root, COVERAGE) or {}
    authority = _load(repo_root, AUTHORITY) or {}
    summary = coverage.get("register_summary") or {}
    return {
        "regions_with_no_primary_view": list(
            summary.get("regions_with_no_primary_view")
            or authority.get("regions_with_no_primary_view") or ()),
        "no_authority_exists": list(
            summary.get("no_authority_exists") or ()),
        "prior_quantities_reference_cannot_supply": sorted(
            (authority.get("prior_quantities_reference_cannot_supply")
             or {}).keys()),
        "regions": list(authority.get("regions") or ()),
    }


def measure_reference_gaps_declared(repo_root) -> dict:
    """Is every region without a primary view actually declared?

    The gate is about DECLARATION, not about filling anything. Gary's
    ruling is that gaps are declared and flagged, never silently
    filled, so what is measurable is whether the register that is
    supposed to name them does.
    """
    rows = evidence(repo_root, COVERAGE, AUTHORITY)
    if any(row.get("absent") for row in rows):
        return verdict(
            "reference_gaps_declared", UNMEASURED,
            why="a gap register is not in this checkout",
            subject="the limb reference registers", evidence_rows=rows)
    reg = _gap_registers(repo_root)
    regions = set(reg["regions"])
    no_view = set(reg["regions_with_no_primary_view"])
    stray = sorted(no_view - regions)
    if stray:
        return verdict(
            "reference_gaps_declared", FAIL,
            why=(f"the no-primary-view register names {stray}, which "
                 f"the region register does not contain; a gap "
                 f"declared against a region that does not exist "
                 f"flags nothing"),
            subject=f"{COVERAGE}#/register_summary",
            evidence_rows=rows, measured=len(stray))
    if not no_view and not reg["no_authority_exists"]:
        return verdict(
            "reference_gaps_declared", FAIL,
            why="both gap registers are empty. Six limb regions have "
                "no primary view; an empty register is silence, and "
                "silence is what this gate exists to refuse",
            subject=f"{COVERAGE}#/register_summary",
            evidence_rows=rows, measured=0)
    return verdict(
        "reference_gaps_declared", PASS,
        why=(f"{len(no_view)} regions are declared as having no "
             f"primary view ({sorted(no_view)}) and "
             f"{len(reg['no_authority_exists'])} quantities are "
             f"declared as having no authority "
             f"({reg['no_authority_exists']}); every one names a "
             f"region the region register carries"),
        subject=f"{COVERAGE}#/register_summary",
        evidence_rows=rows, measured=len(no_view),
        signal=reg)


#: Which region each gap-flagging node is about. Taken from the node's
#: own `produces` text, not invented: the wrist node produces the
#: wrist, the fingers node produces three fingers.
NODE_REGIONS = {
    "wrist": ("wrist",),
    "palm": ("palm",),
    "thumb": ("thumb",),
    "fingers": ("index", "middle", "little"),
}

#: Quantities the reference cannot supply, per region. Only needed
#: where the REGION register says covered and the QUANTITY register
#: does not -- the palm.
REGION_QUANTITIES = {
    "palm": ("palm_arch_and_depth",),
    "wrist": ("anatomical_wrist_radius",),
    "thumb": ("thumb_trajectory",),
    "index": ("digit_segment_ratios",),
    "middle": ("digit_segment_ratios",),
    "little": ("digit_segment_ratios",),
}


def measure_reference_gap_flagged(repo_root, node_id) -> dict:
    """Is this node's region carried in a gap register?

    Per node, because the gate is declared at four nodes and the answer
    differs between them. The palm is the reason both registers are
    read: it is NOT in `regions_with_no_primary_view`, and it is still
    a gap, because `palm_arch_and_depth` is a quantity the reference
    cannot supply. A one-register adapter would report the palm covered
    and be wrong in the direction that matters.
    """
    rows = evidence(repo_root, COVERAGE, AUTHORITY)
    if any(row.get("absent") for row in rows):
        return verdict(
            "reference_gap_flagged", UNMEASURED,
            why="a gap register is not in this checkout",
            subject=f"node {node_id}", evidence_rows=rows)
    reg = _gap_registers(repo_root)
    no_view = set(reg["regions_with_no_primary_view"])
    unsupplied = set(reg["prior_quantities_reference_cannot_supply"])
    unsupplied |= set(reg["no_authority_exists"])

    found, unflagged = {}, []
    for region in NODE_REGIONS.get(node_id, ()):
        by_region = region in no_view
        by_quantity = sorted(
            q for q in REGION_QUANTITIES.get(region, ())
            if q in unsupplied)
        if by_region or by_quantity:
            found[region] = {"no_primary_view": by_region,
                             "unsupplied_quantities": by_quantity}
        else:
            unflagged.append(region)
    if not NODE_REGIONS.get(node_id):
        return verdict(
            "reference_gap_flagged", UNMEASURED,
            why=f"no region mapping is recorded for node {node_id!r}",
            subject=f"node {node_id}", evidence_rows=rows)
    if unflagged:
        return verdict(
            "reference_gap_flagged", FAIL,
            why=(f"{unflagged} appear in neither gap register, so this "
                 f"node would author them as if the reference "
                 f"supported them"),
            subject=f"node {node_id}: regions "
                    f"{list(NODE_REGIONS[node_id])}",
            evidence_rows=rows, measured=len(unflagged))
    return verdict(
        "reference_gap_flagged", PASS,
        why=(f"every region this node authors is carried in a gap "
             f"register: "
             + "; ".join(
                 f"{r} (" + ("no primary view"
                             if v["no_primary_view"] else
                             "covered region, unsupplied quantities "
                             + str(v["unsupplied_quantities"])) + ")"
                 for r, v in sorted(found.items()))),
        subject=f"node {node_id}: regions "
                f"{list(NODE_REGIONS[node_id])}",
        evidence_rows=rows, measured=len(found), signal=found)


#: Tokens that would name a digit landmark. Deliberately broad: the
#: measurement is an ABSENCE, so over-matching can only make the result
#: weaker, never falsely strong.
DIGIT_TOKENS = ("mcp", "pip", "dip", "cmc", "thumb", "index", "middle",
                "little", "ring", "finger", "digit", "knuckle",
                "phalan", "metacarp", "twist")


def _joint_site_names(source: str) -> dict:
    """Every site name `joint_sites()` can emit, read statically.

    `s3_limbs` imports bpy at module scope, so it cannot be imported
    here. It also cannot be run without a mesh. What CAN be answered
    without either is which names the function is capable of writing,
    and that is a property of the committed source.

    Two passes, and the second is the one that makes the result safe.
    The first resolves the literal keys and the loop-bound `name`
    values, which is the exact site list. The second collects EVERY
    string constant in the function -- a deliberate over-approximation.
    If not one string anywhere in the body carries a digit token, then
    no interpolation of any of them can produce a digit site either,
    whatever this parser failed to resolve.
    """
    tree = ast.parse(source)
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef)
               and n.name == "joint_sites"), None)
    if fn is None:
        return {"found": False}

    bound = {}
    for node in ast.walk(fn):
        if not isinstance(node, ast.For):
            continue
        rows = getattr(node.iter, "elts", []) or []
        # `for side in ("left", "right")` -- a bare name over string
        # constants. The live producer uses the tuple form below, but a
        # resolver that only knows one of the two silently degrades a
        # site name to `{?}` and reports fewer sites than exist.
        if isinstance(node.target, ast.Name):
            for row in rows:
                if isinstance(row, ast.Constant) and isinstance(row.value, str):
                    bound.setdefault(node.target.id, set()).add(row.value)
            continue
        if not isinstance(node.target, ast.Tuple):
            continue
        # `for name, x, zone in (("shoulder", ...), ("elbow", ...))`
        ids = [e.id if isinstance(e, ast.Name) else None
               for e in node.target.elts]
        for index, name in enumerate(ids):
            if name is None:
                continue
            for row in rows:
                if (isinstance(row, ast.Tuple)
                        and index < len(row.elts)
                        and isinstance(row.elts[index], ast.Constant)
                        and isinstance(row.elts[index].value, str)):
                    bound.setdefault(name, set()).add(
                        row.elts[index].value)

    names = set()
    for node in ast.walk(fn):
        if not (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "sites"):
            continue
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            names.add(key.value)
        elif isinstance(key, ast.JoinedStr):
            parts = [""]
            for piece in key.values:
                if isinstance(piece, ast.Constant):
                    parts = [p + str(piece.value) for p in parts]
                elif (isinstance(piece, ast.FormattedValue)
                      and isinstance(piece.value, ast.Name)
                      and piece.value.id in bound):
                    parts = [p + v for p in parts
                             for v in sorted(bound[piece.value.id])]
                else:
                    parts = [p + "{?}" for p in parts]
            names.update(parts)

    literals = {c.value for c in ast.walk(fn)
                if isinstance(c, ast.Constant)
                and isinstance(c.value, str)}
    return {"found": True, "sites": sorted(names),
            "all_string_literals": sorted(literals),
            "loop_bound": {k: sorted(v) for k, v in sorted(bound.items())}}


def measure_digit_landmarks_present(repo_root) -> dict:
    """Can the limb landmark stage name a digit joint at all?

    `s3_limbs.py` is the only limb landmark producer in the repository
    and `joint_sites()` is documented as "every joint the brief names".
    The node's stop criterion is "a digit landmark is absent: STOP
    before the hand stages", so the absence is the gate.
    """
    rows = evidence(repo_root, S3_LIMBS)
    path = Path(repo_root) / S3_LIMBS
    if not path.is_file():
        return verdict(
            "digit_landmarks_present", UNMEASURED,
            why="the landmark producer is not in this checkout",
            subject=S3_LIMBS, evidence_rows=rows)
    found = _joint_site_names(path.read_text(encoding="utf-8"))
    if not found.get("found"):
        return verdict(
            "digit_landmarks_present", UNMEASURED,
            why="`joint_sites` is not defined in the landmark "
                "producer; the shape this adapter reads has moved",
            subject=f"{S3_LIMBS}::joint_sites", evidence_rows=rows)
    digit_sites = sorted(
        s for s in found["sites"]
        if any(t in s.lower() for t in DIGIT_TOKENS))
    digit_literals = sorted(
        s for s in found["all_string_literals"]
        if any(t in s.lower() for t in DIGIT_TOKENS))
    if digit_sites:
        return verdict(
            "digit_landmarks_present", PASS,
            why=f"the landmark stage can emit digit sites: "
                f"{digit_sites}",
            subject=f"{S3_LIMBS}::joint_sites", evidence_rows=rows,
            measured=len(digit_sites))
    return verdict(
        "digit_landmarks_present", FAIL,
        why=(f"`joint_sites()` can emit {len(found['sites'])} site "
             f"names and not one is a digit joint: {found['sites']}. "
             f"No MCP, PIP, DIP, CMC or twist site exists. The "
             f"over-approximation agrees -- not one of the "
             f"{len(found['all_string_literals'])} string literals "
             f"anywhere in the function carries a digit token "
             f"({digit_literals or 'none'}), so no interpolation of "
             f"them could produce one either"),
        subject=f"{S3_LIMBS}::joint_sites", evidence_rows=rows,
        measured=0, signal=found)


def measure_silhouette_pose_declared(repo_root) -> dict:
    """Does every committed silhouette record declare its pose?

    And -- carried beside the verdict, never inside it -- may those
    records be read against the probe that measures the same quantity?
    They may not. All three are HANG and the probe is REST, which is
    50.370 mm of bideltoid in the direction of the defect being chased.

    THE GATE IS DECLARATION AND ONLY DECLARATION. It would be easy to
    make this row FAIL on the pose mismatch, and it would be wrong: the
    records declared their pose honestly all along, nothing downstream
    read it, and the gate is named for exactly the thing they got
    right. Turning the confound into this gate's failure would leave
    the campaign with a red row that a re-render could clear without
    anybody having fixed the consumer that ignores the field.
    """
    from blender_scripts.authoring.motion import limb_silhouette_probe

    rows = evidence(repo_root, *SIL_RECORDS)
    present = [r for r in rows if not r.get("absent")]
    if not present:
        return verdict(
            "silhouette_pose_declared", UNMEASURED,
            why="no committed silhouette record is in this checkout",
            subject="the committed sil_* records", evidence_rows=rows)
    undeclared, comparisons = [], {}
    for rel in SIL_RECORDS:
        record = _load(repo_root, rel)
        if record is None:
            continue
        name = Path(rel).stem
        pose = record.get("pose")
        if not str(pose or "").strip():
            undeclared.append(name)
            continue
        comparisons[name] = {
            "pose": pose,
            "bideltoid_mm": record.get("bideltoid_mm"),
            "against_probe": limb_silhouette_probe.compare_poses(
                pose, limb_silhouette_probe.POSE),
        }
    confounded = sorted(
        n for n, c in comparisons.items()
        if not c["against_probe"]["comparable"])
    if undeclared:
        return verdict(
            "silhouette_pose_declared", FAIL,
            why=f"{undeclared} carry no pose. An unlabelled number is "
                f"not a rest number by default",
            subject="the committed sil_* records", evidence_rows=rows,
            measured=len(undeclared))
    return verdict(
        "silhouette_pose_declared", PASS,
        why=(f"all {len(comparisons)} committed silhouette records "
             f"declare a pose. THE DECLARATION IS THE GATE AND IT IS "
             f"NOT PERMISSION TO COMPARE: {confounded} are "
             f"POSE_CONFOUNDED against `limb_silhouette_probe.POSE` "
             f"= {limb_silhouette_probe.POSE!r}, and Gary's ruling of "
             f"2026-09-03 forbids certifying or rejecting anatomy "
             f"from that comparison"),
        subject="the committed sil_* records", evidence_rows=rows,
        measured=len(comparisons),
        signal={"records": comparisons, "pose_confounded": confounded,
                "probe_pose": limb_silhouette_probe.POSE})


def measure_reach_envelope_clear(repo_root) -> dict:
    """May the recorded reach cell be read as clearing this envelope?

    NOT "0 failed IK cells". That number is the recorded cell for a
    body that no longer exists, and `z-reach-harness` separately found
    that re-measuring it today would produce a SECOND invalid pass --
    `arm.overhead` raises the wrist 0.0 mm and `arm.lateral`'s pose
    list is empty, so three sweep ids are one measurement wearing three
    labels. Its recommendation that the old envelope "be re-read with
    that in mind before it is cited again" is still open.

    So what this adapter measures is the currency question, which IS
    answerable from two committed records with no Blender:
    `evidence_currency` compares the reach inputs the cell was recorded
    on against the ones the current record carries, and the rule is
    identity -- a micron refuses exactly as a metre does.
    """
    from factory.motion import reachprep

    rows = evidence(repo_root, INVENTORY, VERIFY_CANDIDATE)
    if any(row.get("absent") for row in rows):
        return verdict(
            "reach_envelope_clear", UNMEASURED,
            why="a reach input record is not in this checkout",
            subject="the recorded reach cell", evidence_rows=rows)
    recorded = reachprep.inputs_from_inventory(
        _load(repo_root, INVENTORY))
    current = reachprep.inputs_from_verify_record(
        _load(repo_root, VERIFY_CANDIDATE))
    currency = reachprep.evidence_currency(
        recorded, current, cells=[{"id": "lateral"}])
    if currency["verdict"] == reachprep.REFUSED:
        return verdict(
            "reach_envelope_clear", UNMEASURED,
            why=(f"the recorded reach evidence may not be carried "
                 f"forward: {currency['why']}. There is no current "
                 f"reach verdict to report, and the old one describes "
                 f"a different body -- reporting it as clear would be "
                 f"the second invalid pass `z-reach-harness` predicted"),
            subject="the recorded reach cell against the current "
                    "reach inputs",
            evidence_rows=rows,
            signal={"currency": currency["verdict"],
                    "recorded_digest": currency.get("recorded_digest"),
                    "current_digest": currency.get("current_digest"),
                    "drift": currency.get("drift")})
    return verdict(
        "reach_envelope_clear", UNMEASURED,
        why=(f"the reach inputs are current ({currency['verdict']}), "
             f"but currency is not a reach verdict. The envelope has "
             f"to be re-run, and `reachprep.preflight` must clear "
             f"first -- three of the five directions are produced by "
             f"axes nobody measured"),
        subject="the recorded reach cell against the current reach "
                "inputs",
        evidence_rows=rows,
        signal={"currency": currency["verdict"]})


def measure_bilateral_bone_symmetry(repo_root) -> dict:
    """Left and right limb bones the same length -- on WHICH rig?

    A committed verify record carries a measured bilateral row, and it
    passes: 23 pairs, worst delta 0.000201 mm against a 0.01 mm
    threshold. The measurement is real and this adapter runs it.

    IT STILL DOES NOT PASS THIS GATE, and that is the point. The record
    was measured on `6.0.0-pc-armredesign` -- the candidate the limb
    rebuild exists to replace -- and the `limb_armature` node's subject
    is an armature nobody has built. A verdict measured on a superseded
    subject composing CURRENT for the subject under construction is the
    exact shape of the failure that once sent Gary to a headset in a
    seven-hour-old package while every local report was green.

    So the row is UNMEASURED for this node, and the number is carried
    as `signal`: it is a good sign about the instrument and about the
    previous rig, and it is not evidence about the new one.
    """
    rows = evidence(repo_root, VERIFY_CANDIDATE)
    record = _load(repo_root, VERIFY_CANDIDATE)
    if record is None:
        return verdict(
            "bilateral_bone_symmetry", UNMEASURED,
            why="the verify record is not in this checkout",
            subject="the limb armature", evidence_rows=rows)
    bilateral = record.get("bilateral") or {}
    if not bilateral:
        return verdict(
            "bilateral_bone_symmetry", UNMEASURED,
            why="the verify record carries no bilateral row",
            subject=record.get("source") or VERIFY_CANDIDATE,
            evidence_rows=rows)
    return verdict(
        "bilateral_bone_symmetry", UNMEASURED,
        why=(f"the only committed bilateral measurement was taken on "
             f"{record.get('source')}, which is a superseded "
             f"candidate and not the armature this node produces. It "
             f"reports {bilateral.get('status')} over "
             f"{bilateral.get('pairs_compared')} pairs, worst delta "
             f"{bilateral.get('worst_length_delta_mm')} mm on "
             f"{bilateral.get('worst_bone')} against a "
             f"{bilateral.get('threshold_mm')} mm threshold. That is a "
             f"fact about a different rig; carrying it forward as this "
             f"node's verdict would certify a body nobody has built"),
        subject=record.get("source") or VERIFY_CANDIDATE,
        evidence_rows=rows,
        signal={"bilateral": bilateral,
                "subject_is_the_nodes_subject": False})


register("authority_resolved_per_feature",
         measure_authority_resolved_per_feature)
register("reference_gaps_declared", measure_reference_gaps_declared)
register("reference_gap_flagged", measure_reference_gap_flagged)
register("digit_landmarks_present", measure_digit_landmarks_present)
register("silhouette_pose_declared", measure_silhouette_pose_declared)
register("reach_envelope_clear", measure_reach_envelope_clear)
register("bilateral_bone_symmetry", measure_bilateral_bone_symmetry)


# =====================================================================
# 5. Composition
# =====================================================================

def node_status(gate_rows) -> dict:
    """Derive a node's domain status from its gate rows.

    DERIVED, NEVER ASSERTED, and this is the one place the composition
    is actually made safe. `evaluate_composed` takes whatever status an
    adapter hands it and does not check that the adapter measured the
    gates the node declares -- hand it CURRENT with two of three gates
    missing and the node composes CURRENT, with `unmeasured_gates`
    non-empty beside it and nothing reading that. So the status is
    computed here from the rows:

    * any FAIL          -> BROKEN. Measured evidence contradicting a
                           required invariant, which is the only status
                           in `DOMAIN_STATUSES` that says so. UNPROVEN
                           would report "nobody measured" about
                           something that was measured and failed.
    * every gate PASS   -> CURRENT.
    * anything else     -> UNPROVEN, naming what is missing.

    A FAIL wins over a missing gate. A node with one measured failure
    and two unmeasured gates is not "unmeasured": something known about
    it already contradicts the contract.
    """
    rows = list(gate_rows or ())
    failed = [r["gate"] for r in rows if r["status"] == FAIL]
    unmeasured = [r["gate"] for r in rows if r["status"] == UNMEASURED]
    passed = [r["gate"] for r in rows if r["status"] == PASS]
    if failed:
        return {"status": D.BROKEN,
                "why": f"measured failure at {sorted(set(failed))}"}
    if unmeasured:
        return {"status": D.UNPROVEN,
                "why": f"unmeasured at {sorted(set(unmeasured))}"}
    if passed:
        return {"status": D.CURRENT,
                "why": f"every declared gate measured and satisfied: "
                       f"{sorted(set(passed))}"}
    return {"status": D.UNPROVEN,
            "why": "no adapter supplied a verdict for any declared "
                   "gate at this node"}


def no_adapter_row(gate: str) -> dict:
    """An explicit UNMEASURED row for a gate no adapter answers.

    THIS FUNCTION EXISTS BECAUSE ITS ABSENCE WAS A LIVE DEFECT IN THIS
    MODULE, found by running it rather than by reading it. The first
    draft of `measure()` skipped a declared gate with no adapter
    instead of reporting it. `node_status` then saw, at the `wrist`
    node, one PASS row and nothing else -- and returned CURRENT, with
    `rest_clearance` unmeasured. Five nodes composed CURRENT that way:
    `wrist`, `palm`, `thumb`, `fingers` and -- worst of the five --
    `deltoid_shell`, whose `bideltoid_width` and `deltoid_cap_depth`
    are both UNRESOLVED UPSTREAM and can not be measured by anybody
    today.

    That is the precise defect this module's own docstring warns about
    at point 4, reproduced by the module that documents it, one
    function below the warning. It is worth stating plainly: the
    warning did not prevent it, and only running the composition did.

    So a declared gate with no adapter now produces a row that SAYS
    nothing measured it, carrying its triage class and the exact thing
    it is blocked on. `verdict()` is not used and not weakened -- that
    constructor refuses a row without evidence, which is right for a
    row that claims a measurement. This one claims the opposite.
    """
    row = TRIAGE.get(gate, {})
    return {
        "gate": gate,
        "status": UNMEASURED,
        "why": (f"no adapter answers this gate. triage="
                f"{row.get('triage', 'UNCLASSIFIED')}; blocked on: "
                f"{row.get('blocked_by') or row.get('reason') or 'unrecorded'}"),
        "subject": None,
        "evidence": [],
        "triage": row.get("triage", "UNCLASSIFIED"),
        "blocked_by": row.get("blocked_by"),
        "no_adapter": True,
    }


def measure(repo_root=None, graph=None) -> dict:
    """Every declared gate of every node, answered or explicitly not.

    Per NODE and not per gate, because four of the seven gates that
    have adapters are declared at more than one node and one of them --
    `reference_gap_flagged` -- has a different answer at each.

    EVERY declared gate gets a row, including the thirty that no
    adapter answers. See `no_adapter_row`: returning only the answered
    ones made five nodes compose CURRENT.
    """
    repo_root = Path(repo_root or repo_root_default())
    graph = graph if graph is not None else load_limb_graph(repo_root)
    out = {}
    for node_id in graph["order"]:
        node = graph["nodes"][node_id]
        rows = []
        for gate in D.gates_for(node):
            fn = _ADAPTERS.get(gate)
            if fn is None:
                rows.append(no_adapter_row(gate))
                continue
            try:
                row = fn(repo_root, node_id)
            except TypeError:
                row = fn(repo_root)
            if row["gate"] != gate:
                raise AdapterError(
                    f"the adapter for {gate!r} returned a row for "
                    f"{row['gate']!r}; a row filed under the wrong "
                    f"name is measured by nobody")
            rows.append(row)
        if rows:
            out[node_id] = rows
    return out


def domain_verdicts(repo_root=None, graph=None) -> dict:
    """The `domain=` argument `evaluate_composed` takes.

    Every gate key here is one the node itself declares. That is
    checked rather than trusted: `evaluate_composed` computes
    `unmeasured_gates` as declared-minus-supplied and never looks at
    supplied-minus-declared, so a key nobody declared is dropped
    without a word.
    """
    repo_root = Path(repo_root or repo_root_default())
    graph = graph if graph is not None else load_limb_graph(repo_root)
    measured = measure(repo_root, graph)
    out = {}
    for node_id, rows in measured.items():
        declared = set(D.gates_for(graph["nodes"][node_id]))
        supplied = {r["gate"] for r in rows}
        stray = sorted(supplied - declared)
        if stray:
            raise AdapterError(
                f"node {node_id!r} does not declare {stray}; a verdict "
                f"filed at a node that does not declare the gate is "
                f"read by nobody in either direction")
        # EVERY declared gate must have a row, or the derived status is
        # computed over a subset and CURRENT means "the ones we looked
        # at passed". That is what made five nodes green in the first
        # draft; see `no_adapter_row`.
        gaps = sorted(declared - supplied)
        if gaps:
            raise AdapterError(
                f"node {node_id!r} declares {gaps} and no row was "
                f"produced for them. A node status derived from a "
                f"subset of its gates reports the subset")
        status = node_status(rows)
        # ONLY CONCLUDED ROWS GO INTO `gates`, and the reason is a
        # second trap in the same corner as the first.
        # `evaluate_composed` computes `unmeasured_gates` as "declared
        # minus the keys of this map" -- so handing it a key for every
        # gate, including the thirty nothing measured, empties that
        # list. The composed report then shows sixteen UNPROVEN nodes
        # with `unmeasured_gates: []` beside each, which reads as
        # "everything was measured and something else refused it".
        #
        # The engine's field means "no verdict was supplied", so a gate
        # with no conclusion must not supply one. UNMEASURED is not a
        # conclusion. The full row set, refusals and all, stays in
        # `measure()` where a reader gets the reason.
        concluded = {r["gate"]: r for r in rows
                     if r["status"] in (PASS, FAIL, NOT_APPLICABLE)}
        out[node_id] = {
            "status": status["status"],
            "why": status["why"],
            "gates": concluded,
            "rows": {r["gate"]: r for r in rows},
        }
    return out


def compose(repo_root=None, facts=None) -> dict:
    """The composed limb report, with real verdicts where they exist.

    `facts` defaults to the synthetic all-current control, so what the
    report shows is the DOMAIN layer's answer alone. That is the honest
    default for this lane: no limb geometry has been authored, so an
    identity fact set read off disk would refuse every node for a
    second, unrelated reason and hide what the gates say.
    """
    repo_root = Path(repo_root or repo_root_default())
    graph = load_limb_graph(repo_root)
    if facts is None:
        values = {name: "unmoved"
                  for node in graph["nodes"].values()
                  for name in node["identity_inputs"]}
        facts = D.all_current_facts(graph, values, fingerprint_before="fp")
    return D.evaluate_composed(graph, facts,
                               domain=domain_verdicts(repo_root, graph))


def summary(repo_root=None) -> dict:
    """What a reader of this lane needs, in one call."""
    repo_root = Path(repo_root or repo_root_default())
    graph = load_limb_graph(repo_root)
    composed = compose(repo_root)
    rows = measure(repo_root, graph)
    gate_rows = [r for node_rows in rows.values() for r in node_rows]
    return {
        "schema": SCHEMA,
        "pipeline_id": PIPELINE_ID,
        "triage": triage_table(graph)["counts"],
        "gates_declared": len(declared_gates(graph)),
        "gate_mentions": sum(len(D.gates_for(graph["nodes"][n]))
                             for n in graph["order"]),
        "adapters": sorted(_ADAPTERS),
        "gate_rows": {
            PASS: sorted({r["gate"] for r in gate_rows
                          if r["status"] == PASS}),
            FAIL: sorted({r["gate"] for r in gate_rows
                          if r["status"] == FAIL}),
            # An adapter RAN and could not conclude, versus no adapter
            # exists. Both are UNMEASURED and they are not the same
            # finding: the first is a measurement that refused, the
            # second is work nobody has done.
            "UNMEASURED_BY_AN_ADAPTER_THAT_RAN": sorted(
                {r["gate"] for r in gate_rows
                 if r["status"] == UNMEASURED and not r.get("no_adapter")}),
            "NO_ADAPTER": sorted({r["gate"] for r in gate_rows
                                  if r.get("no_adapter")}),
        },
        "nodes": {
            D.CURRENT: sorted(composed["current"]),
            D.BROKEN: sorted(n for n, r in composed["nodes"].items()
                             if r["status"] == D.BROKEN),
            D.UNPROVEN: sorted(n for n, r in composed["nodes"].items()
                               if r["status"] == D.UNPROVEN),
        },
        # From THIS module's rows, not from the composed report's
        # `unmeasured_gates`. Both are correct and they answer
        # different questions: the engine's field is "which declared
        # gate had no key supplied", and after the fix above the two
        # agree -- but a reader of this summary wants the reason, and
        # only these rows carry it.
        "still_unproven_because": {
            node_id: {r["gate"]: r["why"] for r in node_rows
                      if r["status"] == UNMEASURED}
            for node_id, node_rows in sorted(rows.items())
            if composed["nodes"][node_id]["status"] == D.UNPROVEN
        },
        "measured_failures": {
            r["gate"]: r["why"] for node_rows in rows.values()
            for r in node_rows if r["status"] == FAIL
        },
    }
