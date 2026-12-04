"""The shared-base changes nobody owns, as ANCHORED, APPLICABLE hunks.

WHY THIS MODULE EXISTS. Five changes were each found by a lane that
CORRECTLY REFUSED to make them, because their durable home is a shared
producer or a forbidden path. Each was then written into that lane's
report prose and, having no owner and no node, became invisible to the
frontier. Prose in a delivered report is not a work item.

WHAT A PROPOSAL HAS TO BE TO BE WORTH ANYTHING. z33's report proposed
five hunks in prose. Two of them cannot be applied as written:

  * hunk 2's anchor is the literal line ``        "stop_reasons": [],``
    and that line occurs TWICE in `pinchfeasibility.py`, byte for byte
    -- once in `synthetic_control`'s fixture at 1406 and once on
    `evaluate_bilateral`'s success path at 1875. "Replacing
    `"stop_reasons": []` on the success-path return" does not say which,
    and the wrong one edits the control z25 asserts against.
  * z31's probe hunk is written with ``...`` ellipses inside the code
    block, so it is a sketch, not a patch.

So every hunk here carries an ANCHOR that is verified to occur EXACTLY
ONCE in its target at this base, and a REPLACEMENT that is the anchor's
full replacement text. `verify()` reads the real files and says so.
A hunk whose anchor has rotted is reported, not silently applied.

WHAT THIS MODULE MAY NOT DO, and does not. It edits nothing. Every
target below is outside this lane's owned paths, which is the whole
reason the backlog exists; the deliverable is a patch that COULD be
applied verbatim, not the application. It changes no threshold: the 0.5
label floor, the 0.35 cut, `ring_k`, `PAD_WEIGHT_FLOOR` and the 5 mm
requirement are untouched, and `test_z36_backlog_hunks.py` asserts that
by TOKENISING the replacements -- comments and strings excluded -- rather
than by trusting this paragraph. It does not enlarge `keep` and does not
re-baseline the campaign.

LINE ENDINGS. Anchors are stored with ``\\n``. `_target_text` reads with
universal newlines, so an anchor matches whether the file on disk is LF
or CRLF. Anything applying these must write back in the file's own
ending -- `Path.write_text` on Windows turns every ``\\n`` into ``\\r\\n``
and produces a whole-file diff.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import subprocess
import tokenize
from pathlib import Path

SCHEMA = "af-z36-backlog/1"

#: This lane's worktree root. `parents[2]` because this file is
#: `<root>/tools/af/z36_backlog_hunks.py`.
REPO = Path(__file__).resolve().parents[2]

#: THE COMMIT THESE ANCHORS DESCRIBE, and the reason this module reads
#: git rather than the working tree.
#:
#: The anchors were verified against the tree at this commit, and this
#: module is the RECORD of that. Reading the working tree instead made
#: the record self-falsifying: the moment the Lead applied a hunk, the
#: anchor it had just consumed stopped resolving, and
#: `all_anchors_resolve` went False -- reporting the APPLICATION as
#: anchor rot, which is the one thing it must never be confused with.
#:
#: This is CLAUDE.md's `record_not_live` class arriving from the other
#: side. The usual member reads a record and calls it live truth; this
#: one read live state to verify a record about the past. Both are the
#: same missing join. Marked `record_not_live` and run with
#: `pytest -m record_not_live`; the fixture lives beside the module it
#: is about, in `tests/unit/af/test_z36_backlog_hunks.py::
#: test_an_applied_proposal_registry_must_not_read_its_own_application_
#: as_rot`, as this lane's other members of that category already do.
BASE_SHA = "688177d5ad4273db3bdd95a30b605bafb287dcdb"

#: Verdicts a reviewed hunk can carry. `APPLICABLE` means the anchor
#: resolves uniquely and the replacement is complete; `NOT_APPLICABLE`
#: means it cannot be applied as written and says why.
APPLICABLE = "APPLICABLE"
NOT_APPLICABLE = "NOT_APPLICABLE_AS_WRITTEN"

#: Names and literals that would mean a threshold moved. Checked against
#: replacement CODE, never against prose -- a comment may discuss the
#: 0.5 floor, and z31's own test learned to read the AST rather than the
#: docstring for exactly this reason.
FORBIDDEN_NAMES = frozenset({"ring_k", "WEIGHT_FLOOR", "PAD_WEIGHT_FLOOR",
                             "PINCH_CEILING_MM"})
FORBIDDEN_NUMBERS = frozenset({"0.5", "0.35", "0.55", "5.0"})


# ---------------------------------------------------------------------
# the backlog
# ---------------------------------------------------------------------

B1A = {
    "id": "B1a",
    "item": 1,
    "title": "z31 gains the refusal reason for a reference with no faces",
    "found_by": "z33-coverage-in-production (its finding 3 / F4)",
    "target": "tools/af/z31_coverage.py",
    "language": "python",
    "anchor": 'UNLABELLED_BY_OMISSION = "UNLABELLED_VERTEX_ABSENT_BY_OMISSION"',
    "replacement": (
        'UNLABELLED_BY_OMISSION = "UNLABELLED_VERTEX_ABSENT_BY_OMISSION"\n'
        '#: Rule 2 cannot be applied to a reference that declares no\n'
        '#: faces. An empty list is NOT "no face was lost", it is "face\n'
        '#: coverage was never established", and `coverage_delta` cannot\n'
        '#: tell those apart -- it compares an empty set with an empty\n'
        '#: set and reports `identity_is_equal: true`.\n'
        'FACES_UNESTABLISHED = "FACE_COVERAGE_WAS_NEVER_ESTABLISHED"'),
    "breaks_if_applied": [
        "Nothing on its own -- adding a module constant changes no "
        "behaviour. B1b is what uses it.",
    ],
    "breaks_if_not": [
        "B1b cannot be applied; it references this name.",
    ],
    "independent": True,
    "depends_on": [],
}

B1B = {
    "id": "B1b",
    "item": 1,
    "title": "z31.certify REFUSES a faceless reference instead of certifying it",
    "found_by": "z33-coverage-in-production (its finding 3 / F4)",
    "target": "tools/af/z31_coverage.py",
    "language": "python",
    # Placed AFTER the two face-loss blocks on purpose. Overwriting
    # delta["faces"] any earlier would make `delta["faces"]
    # ["lost_by_vertex_absence"]` a KeyError two statements later.
    "anchor": "    omitted = _omitted_from_region_map(candidate)",
    "replacement": (
        '    # A reference that declares NO faces disables the whole face\n'
        '    # half of rule 2. `coverage_delta` compares an empty set with\n'
        '    # an empty set, so it reports `identity_is_equal: true` and a\n'
        '    # reader takes that as evidence that no face was lost. Refuse,\n'
        '    # and overwrite the block that would have been misread.\n'
        '    #\n'
        '    # This runs AFTER the two face-loss blocks above on purpose:\n'
        '    # they read `delta["faces"]["lost_by_..."]`, and replacing the\n'
        '    # mapping before them would make those a KeyError.\n'
        '    if not delta["faces"]["reference"]:\n'
        '        certificate["reasons"].append({\n'
        '            "reason": FACES_UNESTABLISHED,\n'
        '            "what": ("the reference declares no faces, so face "\n'
        '                     "coverage was never established and may not "\n'
        '                     "be reported as clean"),\n'
        '        })\n'
        '        delta["faces"] = {\n'
        '            "UNESTABLISHED": True,\n'
        '            "why": ("the reference declares no faces, so face "\n'
        '                    "coverage was not measured and may not be "\n'
        '                    "reported as clean"),\n'
        '        }\n'
        '\n'
        '    omitted = _omitted_from_region_map(candidate)'),
    "breaks_if_applied": [
        "tests/unit/motion/test_z33_coverage_gate.py::"
        "test_z31_certifies_against_a_reference_carrying_no_faces -- it "
        "asserts CERTIFIED and `identity_is_equal is True`. It is a "
        "NEGATIVE FIXTURE recording the defect, so it must be INVERTED "
        "in the same change, not deleted: a deleted fixture stops "
        "proving the defect cannot come back.",
        "tests/unit/motion/test_z33_coverage_gate.py line 717 -- the "
        "expected `delta['faces']` dict, once B1c removes z33's copy. "
        "The `why` string becomes z31's wording.",
        "`certificate_sha256` changes for any faceless-reference call. "
        "That is the point: it is a different verdict.",
    ],
    "breaks_if_not": [
        "z31.certify keeps CERTIFYING a subject whose face coverage was "
        "never established, for every caller that does not go through "
        "z33 -- which is `require_certified` and "
        "`subject_from_probe_documents`, z31's own production seam.",
        "The two modules keep answering one question with two verdicts.",
    ],
    "independent": False,
    # B1c is NOT listed here even though the two are only correct
    # together: a mutual `depends_on` is a cycle and no apply order
    # exists. The joint constraint is reported by `mutual_pairs()`.
    "depends_on": ["B1a"],
}

B1C = {
    "id": "B1c",
    "item": 1,
    "title": "REMOVE z33's copy of the guard, so the drift closes rather than doubles",
    "found_by": "z36 (this lane) -- the brief asks what z33 should shed",
    "target": "tools/af/z33_coverage_gate.py",
    "language": "python",
    "anchor": (
        '        inner = z31.certify(reference, subject, side=side)\n'
        '        delta = inner.get("delta")\n'
        '        if delta and not expectation["faces"]:\n'
        '            # z31 reports a face-less reference as clean face coverage\n'
        '            # (finding 3). Replace that block rather than carry it: it\n'
        '            # would read as evidence that no face was lost.\n'
        '            delta = dict(delta)\n'
        '            delta["faces"] = {\n'
        '                "UNESTABLISHED": True,\n'
        '                "why": ("no lineage-bound face expectation exists, so face "\n'
        '                        "coverage was not measured and may not be reported "\n'
        '                        "as clean")}'),
    "replacement": (
        '        inner = z31.certify(reference, subject, side=side)\n'
        '        # z31 now refuses a faceless reference itself (B1b) and\n'
        '        # writes the UNESTABLISHED block, so this layer no longer\n'
        '        # rewrites it. Removing the copy is what closes the drift;\n'
        '        # keeping both would double it.\n'
        '        delta = inner.get("delta")'),
    "breaks_if_applied": [
        "Nothing, ONCE B1b has landed. Applied WITHOUT B1b it is a "
        "regression: z33 stops masking the misleading `faces` block and "
        "z31 does not yet refuse, so `certify_subject` reports "
        "`identity_is_equal: true` on unestablished face coverage.",
    ],
    "breaks_if_not": [
        "Two modules keep the same guard in two places, which is the "
        "doubling the brief names.",
        "z33 would emit its own UNESTABLISHED block over z31's, hiding "
        "which layer refused.",
    ],
    "independent": False,
    "depends_on": ["B1b"],
    "note": (
        "z33's UNESTABLISHED_FACES REASON stays. It is not a duplicate "
        "of z31's: it answers 'the lineage DOCUMENT establishes no "
        "faces', carries the side and `faces_unestablished_because`, and "
        "fires on a path z31 never sees -- when the expectation "
        "establishes no vertices either, `certify_subject` skips the "
        "z31 call entirely (`if expectation[\"vertex_ids\"]:`) and z31's "
        "reason would never be produced. Removing it would LOSE the "
        "refusal in that case. What was drift is the VERDICT differing "
        "on one input; two layers naming one fact is not."),
}

B2 = {
    "id": "B2",
    "item": 2,
    "title": "z31.audit_probe_side: one present field is not sufficiency",
    "found_by": "z33-coverage-in-production (its finding 4 / F5)",
    "target": "tools/af/z31_coverage.py",
    "language": "python",
    "anchor": (
        '    fields = ("mesh_vertex_total", "expected_vertex_ids", "unlabelled_vertices")\n'
        '    present = [name for name in fields if side_doc.get(name) is not None]\n'
        '    return {\n'
        '        "schema": SCHEMA,\n'
        '        "self_sufficient": bool(present),\n'
        '        "census_fields_present": present,\n'
        '        "census_fields_absent": [n for n in fields if n not in present],'),
    "replacement": (
        '    fields = ("mesh_vertex_total", "expected_vertex_ids", "unlabelled_vertices")\n'
        '    present = [name for name in fields if side_doc.get(name) is not None]\n'
        '    absent = [n for n in fields if n not in present]\n'
        '    return {\n'
        '        "schema": SCHEMA,\n'
        '        # PRESENCE IS NOT SUFFICIENCY. `bool(present)` made ONE\n'
        '        # field enough. A document carrying `mesh_vertex_total`\n'
        '        # alone cannot say WHICH vertices were expected, and one\n'
        '        # carrying `expected_vertex_ids` without\n'
        '        # `unlabelled_vertices` cannot say the gap between\n'
        '        # expected and kept was ACCOUNTED FOR rather than lost.\n'
        '        # All three, or the document certifies nothing.\n'
        '        "self_sufficient": not absent,\n'
        '        # "present but not enough" and "absent" are two different\n'
        '        # repairs and must not read the same.\n'
        '        "partial": bool(present) and bool(absent),\n'
        '        "census_fields_present": present,\n'
        '        "census_fields_absent": absent,'),
    "breaks_if_applied": [
        "tests/unit/motion/test_z33_coverage_gate.py:320 -- "
        "`assert z31.audit_probe_side(one_field)['self_sufficient'] is "
        "True` becomes False. Must flip in the same change. Its point "
        "changes too: it was written to show the two modules DISAGREE, "
        "and afterwards it shows they agree on presence while z33 still "
        "adds coherence.",
        "Nothing in production: measured, `z31.audit_probe_side` has "
        "ZERO non-test callers outside z33's docstring. See "
        "`callers_of_audit_probe_side()`.",
    ],
    "breaks_if_not": [
        "A probe document carrying `mesh_vertex_total` alone reports "
        "`self_sufficient: True` and certifies nothing, which is the "
        "same class of defect z33 was asked to fix in its own copy.",
    ],
    "independent": True,
    "depends_on": [],
    "note": (
        "DELIBERATELY NOT the whole of z33's rule. z33 additionally "
        "checks COHERENCE -- kept subset-of expected, every expected "
        "vertex kept or explicitly unlabelled. That stays in z33. z31 "
        "answers 'does this document CARRY a census'; z33 answers 'does "
        "that census COVER'. That is layering, and it is only honest "
        "because the weaker answer can no longer come back True on one "
        "field. z31 may not import z33 -- z33 imports z31."),
}

B3A = {
    "id": "B3a",
    "item": 3,
    "title": "z33 hunk 1 -- propagate unmeasured crossings into stop_reasons",
    "found_by": "z33-coverage-in-production",
    "target": "factory/motion/pinchfeasibility.py",
    "language": "python",
    "anchor": (
        '    stop_reasons = [\n'
        '        *measurement_stops,\n'
        '        *trajectory_collision["stop_reasons"],\n'
        '    ]'),
    "replacement": (
        '    # An unmeasured crossing is not a crossing that did not\n'
        '    # happen. `collision_status` already STOPs on these; without\n'
        '    # this the side STOPs with an EMPTY stop_reasons list and a\n'
        '    # caller summarising by reason reports a cleaner hand than\n'
        '    # exists.\n'
        '    unmeasured_stops = []\n'
        '    collar_unmeasured = int((allowance_verdict or {}).get("unmeasured") or 0)\n'
        '    if collision["unmeasured_intersections"] or collar_unmeasured:\n'
        '        unmeasured_stops.append(\n'
        '            f"{collision[\'unmeasured_intersections\']} crossing(s) could not "\n'
        '            f"be measured and {collar_unmeasured} were classified UNMEASURED "\n'
        '            f"against the collar")\n'
        '    stop_reasons = [\n'
        '        *measurement_stops,\n'
        '        *trajectory_collision["stop_reasons"],\n'
        '        *unmeasured_stops,\n'
        '    ]'),
    "review": APPLICABLE,
    "breaks_if_applied": [
        "Any test asserting `stop_reasons == []` on a side with "
        "unmeasured crossings -- which is z33's own negative fixture "
        "for F2, and it should invert.",
        "Status-preserving: `status` is computed from `statuses` and "
        "`measurement_stops` on the line above the anchor, and this "
        "hunk touches neither. It adds reasons only.",
    ],
    "breaks_if_not": [
        "A side STOPs with an empty `stop_reasons` and every caller "
        "summarising by reason reports a cleaner hand than exists.",
    ],
    "independent": True,
    "depends_on": [],
}

B3B = {
    "id": "B3b",
    "item": 3,
    "title": "z33 hunk 2 -- stop discarding side reasons (ANCHOR DISAMBIGUATED)",
    "found_by": "z33-coverage-in-production; ambiguity found by z36",
    "target": "factory/motion/pinchfeasibility.py",
    "language": "python",
    # z33 named the anchor as the bare line `        "stop_reasons": [],`.
    # It occurs TWICE, byte for byte: 1406 inside `synthetic_control`'s
    # fixture and 1875 on `evaluate_bilateral`'s success path. Editing
    # the first breaks the controls z25's `_control_results` asserts on.
    # Anchored with its two neighbours, which are unique.
    "anchor": (
        '        "schema": "af-pinch-feasibility-bilateral/1",\n'
        '        "status": status,\n'
        '        "stop_reasons": [],'),
    "replacement": (
        '        "schema": "af-pinch-feasibility-bilateral/1",\n'
        '        "status": status,\n'
        '        # Both sides\' reasons, kept. This return hardcoded an\n'
        '        # empty list, so a side that STOPped contributed its\n'
        '        # status to the bilateral verdict and none of its reasons.\n'
        '        "stop_reasons": [f"{side}: {reason}"\n'
        '                         for side in ("Left", "Right")\n'
        '                         for reason in sides[side]["stop_reasons"]],'),
    "review": NOT_APPLICABLE,
    "review_why": (
        "AS Z33 WROTE IT, NOT APPLICABLE. Its anchor is the literal "
        "`        \"stop_reasons\": [],` and that line occurs twice in "
        "the file, byte-identical including indentation: 1406 in "
        "`synthetic_control`'s fixture and 1875 on the "
        "`evaluate_bilateral` success path. A text-directed apply hits "
        "1406 first and edits the CONTROL -- and z25's "
        "`_control_results` raises ValueError when a control does not "
        "return its expected status. The hunk above is the same change "
        "with an anchor that resolves once."),
    "breaks_if_applied": [
        "Tests asserting the bilateral `stop_reasons == []` while a "
        "side STOPs -- z33's F3 fixture, which should invert.",
        "`sides[side]` is indexed for both 'Left' and 'Right' "
        "unconditionally. On this return path `sides` carries both, but "
        "any future single-side caller would KeyError.",
    ],
    "breaks_if_not": [
        "Both sides' stop reasons stay discarded from the bilateral "
        "summary even when a side STOPs.",
    ],
    "independent": True,
    "depends_on": [],
}

B3C = {
    "id": "B3c",
    "item": 3,
    "title": "z33 hunk 3 -- the durable coverage hook, RESHAPED to wrap-after",
    "found_by": "z33-coverage-in-production; shape defect found by z36",
    "target": "factory/motion/pinchfeasibility.py",
    "language": "python",
    "anchor": (
        '    stop_reasons = [\n'
        '        *measurement_stops,\n'
        '        *trajectory_collision["stop_reasons"],\n'
        '    ]\n'
        '    return {\n'
        '        "schema": "af-pinch-feasibility-result/1",\n'
        '        "side": subject["side"],\n'
        '        "status": status,\n'
        '        "stop_reasons": stop_reasons,\n'
        '        "min_pad_vertex_gap_mm": min_gap,\n'
        '        "endpoint_pad_vertex_gap_mm": endpoint_gap,\n'
        '        "pad_gap_trajectory": pad_gap_trajectory,\n'
        '        "pinch": {\n'
        '            "status": pinch_status,\n'
        '            "ceiling_mm": PINCH_CEILING_MM,\n'
        '            "measurement": "minimum evaluated thumb-pad/index-pad vertex distance",\n'
        '            "bound_on_true_surface_gap": "UPPER",\n'
        '        },\n'
        '        "collision": collision,\n'
        '        "opposition": trajectory,\n'
        '        "gate_eligible": False,\n'
        '    }'),
    "replacement": (
        '    stop_reasons = [\n'
        '        *measurement_stops,\n'
        '        *trajectory_collision["stop_reasons"],\n'
        '    ]\n'
        '    result = {\n'
        '        "schema": "af-pinch-feasibility-result/1",\n'
        '        "side": subject["side"],\n'
        '        "status": status,\n'
        '        "stop_reasons": stop_reasons,\n'
        '        "min_pad_vertex_gap_mm": min_gap,\n'
        '        "endpoint_pad_vertex_gap_mm": endpoint_gap,\n'
        '        "pad_gap_trajectory": pad_gap_trajectory,\n'
        '        "pinch": {\n'
        '            "status": pinch_status,\n'
        '            "ceiling_mm": PINCH_CEILING_MM,\n'
        '            "measurement": "minimum evaluated thumb-pad/index-pad vertex distance",\n'
        '            "bound_on_true_surface_gap": "UPPER",\n'
        '        },\n'
        '        "collision": collision,\n'
        '        "opposition": trajectory,\n'
        '        "gate_eligible": False,\n'
        '    }\n'
        '    if COVERAGE_GUARD is None:\n'
        '        return result\n'
        '    return COVERAGE_GUARD(subject, result)'),
    "companion_anchor": "def _validate_subject(subject):",
    "companion_replacement": (
        '#: The exogenous coverage guard, or None. `_validate_subject`\n'
        '#: checks the subject against its OWN vertex_ids and is therefore\n'
        '#: structurally blind to a subject that SHRANK -- there is no\n'
        '#: reference in it to be smaller *than*. This is where one gets\n'
        '#: injected, without `factory/` importing `tools/`.\n'
        '#:\n'
        '#: SHAPE, and it is not a detail. The guard takes\n'
        '#: `(subject, result)` and returns a RESULT: it may downgrade\n'
        '#: `status` and ADD strings to `stop_reasons`, and every measured\n'
        '#: field survives. `tools/af/z33_coverage_gate.guard_result` is\n'
        '#: exactly this shape.\n'
        '#:\n'
        '#: A hook that instead returned REASONS before measurement -- the\n'
        '#: shape first proposed -- routes the refusal through\n'
        '#: `_stopped_result`, and that carries no `pad_gap_trajectory`,\n'
        '#: no `endpoint_pad_vertex_gap_mm` and an `opposition` with no\n'
        '#: `conditions`. The only production caller,\n'
        '#: `tools/af/z25_evaluated_feasibility.py`, reads all three at\n'
        '#: lines 1053, 1080 and 1083. It would raise KeyError before it\n'
        '#: could report the refusal.\n'
        '#:\n'
        '#: `None` is PERMISSIVE and is deliberately the landing default:\n'
        '#: flipping it fail-closed in the same change STOPs every\n'
        '#: existing caller including z25\'s synthetic controls. That flip\n'
        '#: is its own change -- see B3d. Until it happens this hook\n'
        '#: protects nothing on its own.\n'
        'COVERAGE_GUARD = None\n'
        '\n'
        '\n'
        'def _validate_subject(subject):'),
    "review": NOT_APPLICABLE,
    "review_why": (
        "AS Z33 WROTE IT, THE WRONG SHAPE. z33 proposed a GATE-BEFORE "
        "hook -- `reasons = reasons + list(COVERAGE_GATE(subject))` at "
        "the top of `evaluate_side`, feeding `_stopped_result`. Two "
        "measured problems. (1) TYPE: `_validate_subject` returns a list "
        "of STRINGS and `_stopped_result` does `list(reasons)`, while a "
        "coverage certificate's reasons are DICTS -- z33's own "
        "`guard_result` has to render them as "
        "f\"COVERAGE {row['reason']}: {row['what']}\" to get strings. "
        "The hunk never says which the hook returns. (2) BEHAVIOUR: "
        "`_stopped_result` returns a SKELETON. It has no "
        "`pad_gap_trajectory`, no `endpoint_pad_vertex_gap_mm`, and its "
        "`opposition` is `{'verdict': STOP, 'gate_eligible': False}` "
        "with no `conditions`. `z25_evaluated_feasibility.py` reads "
        "`evaluated['opposition']['conditions'][name]` at 1053, "
        "`evaluated['endpoint_pad_vertex_gap_mm']` at 1080 and "
        "`evaluated['pad_gap_trajectory']` at 1083 -- three KeyErrors "
        "the moment the gate ever refuses. z33's OWN working "
        "mechanisms, `guard_result` and `enforce()`, are wrap-after and "
        "do not have this problem; the proposed durable hunk did not "
        "match them. Reshaped above to the mechanism z33 actually "
        "built and tested."),
    "breaks_if_applied": [
        "Nothing while `COVERAGE_GUARD is None` -- that is the whole "
        "point of the permissive default, and it is also why the hunk "
        "protects nothing until B3d.",
        "`evaluate_bilateral` resolves `evaluate_side` as a module "
        "global, so it is covered by the same hook with no second edit.",
    ],
    "breaks_if_not": [
        "The refusal stays bound for one process by `enforce()` and "
        "nothing calls it. DELIVERED is not PROTECTED.",
    ],
    "independent": True,
    "depends_on": [],
}

B3D = {
    "id": "B3d",
    "item": 3,
    "title": "z33 hunk 4 -- wire the REAL candidate path (line 1025, never 801)",
    "found_by": "z33-coverage-in-production",
    "target": "tools/af/z25_evaluated_feasibility.py",
    "language": "python",
    "anchor": "        evaluated = pinch.evaluate_side(merged)",
    "replacement": (
        '        # THE REAL MERGED CANDIDATE. Line 801 scores SYNTHETIC\n'
        '        # CONTROLS and must not be gated: `_control_results`\n'
        '        # raises ValueError when a control does not return its\n'
        '        # expected status, and a blanket bind turns\n'
        '        # `synthetic_control("positive", "Left")` from PASS to\n'
        '        # STOP. `z33_coverage_gate.is_synthetic_control` is the\n'
        '        # discriminator; the gate itself exempts nothing.\n'
        '        from tools.af import z33_coverage_gate as coverage\n'
        '        evaluated = coverage.certified_evaluate_side(\n'
        '            merged, expectation_document, probe_side_doc=probe_side)'),
    "review": APPLICABLE,
    "review_why": (
        "The anchor resolves once: the control call at 801 reads "
        "`            result = pinch.evaluate_side(subject)`, different "
        "text and different indentation, so this cannot hit it. "
        "`certified_evaluate_side` is wrap-after, so every field z25 "
        "reads downstream survives a refusal -- which is exactly why "
        "B3c had to be reshaped to match."),
    "breaks_if_applied": [
        "`expectation_document` and `probe_side` are NOT in scope at "
        "1025. The Lead must resolve them at the call site; z33's hunk "
        "names them without binding them, so this hunk is INCOMPLETE "
        "until that is written.",
        "z33 claimed this 'refuses today because face coverage is "
        "unestablished'. THE LEAD HAS WITHDRAWN THAT -- see z35's brief: "
        "builds/_lead/z25/posed-hand.json carries per-side face arrays "
        "(Left 1729, Right 1742) and is sha256-bound from the COMMITTED "
        "continuity-certificate.json. Whether it refuses now depends on "
        "the expectation document the Lead binds, not on an absence.",
    ],
    "breaks_if_not": [
        "The only production caller keeps calling the ungated "
        "entrypoint directly, and no coverage refusal can reach it.",
    ],
    "independent": False,
    "depends_on": ["B3c"],
}

B4 = {
    "id": "B4",
    "item": 4,
    "title": "the probe census, ADDITIVE -- keep does not move, nothing re-baselines",
    "found_by": "z31-coverage-safeguard",
    "target": "blender_scripts/qa/posed_hand_probe.py",
    "language": "python",
    "anchor": "    return region_of, keep, faces",
    "replacement": (
        '    # THE CENSUS, AND IT IS PURELY ADDITIVE. `keep` above is\n'
        '    # untouched, so no scored subject moves and no collision\n'
        '    # count changes. What it adds is the number no document\n'
        '    # could previously report: how many vertices were EXPECTED.\n'
        '    #\n'
        '    # `> 0.0` is a PRESENCE test, not a new tunable -- it asks\n'
        '    # whether a region bone influences the vertex at all. `keep`\n'
        '    # filters the same set by the dominant-influence floor, so\n'
        '    # the difference is exactly what that floor discarded.\n'
        '    # `keep` is a subset of `expected` by construction: clearing\n'
        '    # the floor on a bone implies a non-zero weight on it.\n'
        '    expected = {index for index, weighted in enumerate(weights)\n'
        '                if any(weighted.get(f"{side}{suffix}", 0.0) > 0.0\n'
        '                       for suffixes in REGIONS.values()\n'
        '                       for suffix in suffixes)}\n'
        '    kept = set(keep)\n'
        '    dropped_faces = sorted(\n'
        '        tuple(sorted(int(v) for v in polygon.vertices))\n'
        '        for polygon in mesh_obj.data.polygons\n'
        '        if set(polygon.vertices) <= expected\n'
        '        and not set(polygon.vertices) <= kept)\n'
        '    census = {\n'
        '        "mesh_vertex_total": len(mesh_obj.data.vertices),\n'
        '        "expected_vertex_ids": sorted(expected),\n'
        '        "unlabelled_vertices": sorted(expected - kept),\n'
        '        "faces_dropped_count": len(dropped_faces),\n'
        '        # Face KEYS, in ORIGINAL vertex ids. The count alone\n'
        '        # cannot establish face coverage, which is why the gate\n'
        '        # refuses every real candidate without this.\n'
        '        "faces_dropped_keys": [list(key) for key in dropped_faces],\n'
        '    }\n'
        '    return region_of, keep, faces, census'),
    "companion_anchor": (
        '        region_of, keep, faces_out = _surface_index(mesh_obj, weights, side)'),
    "companion_replacement": (
        '        region_of, keep, faces_out, census = _surface_index(\n'
        '            mesh_obj, weights, side)'),
    "companion2_anchor": (
        '        side_doc = {\n'
        '            "vertex_ids": keep,'),
    "companion2_replacement": (
        '        side_doc = {\n'
        '            "vertex_ids": keep,\n'
        '            **census,'),
    "review": APPLICABLE,
    "breaks_if_applied": [
        "tests/unit/motion/test_z31_coverage.py::"
        "test_the_probe_emits_no_census_so_a_document_cannot_self_certify "
        "-- it AST-asserts the three census names are ABSENT from "
        "`_surface_index`. It must invert in the same change.",
        "Any caller unpacking `_surface_index` into three names. "
        "Measured: exactly one, line 361, and the companion hunk "
        "updates it.",
        "The output document grows. `expected_vertex_ids` is roughly "
        "the kept count plus the dropped count per side, and "
        "`faces_dropped_keys` adds one row per dropped face. It does "
        "not change any existing key.",
    ],
    "breaks_if_not": [
        "A probe document still cannot distinguish 'the mesh has 1756 "
        "vertices here' from '1776 were expected and 20 vanished', so "
        "coverage can only ever be established by comparison against a "
        "reference.",
        "Face coverage stays UNESTABLISHED from a NEW probe run, so the "
        "z33 gate refuses every future candidate. (For the EXISTING "
        "candidate the Lead has withdrawn the hard block -- see B3d.)",
    ],
    "independent": True,
    "depends_on": [],
    "louder_variant_not_proposed": (
        "CARRYING THE UNLABELLED VERTICES INTO `keep`, with an "
        "`unlabelled` region, would make the probe itself "
        "absence-proof. IT IS NOT PROPOSED AND MUST NOT BE APPLIED HERE. "
        "It ENLARGES THE SCORED SUBJECT: `keep` is what "
        "`_evaluate_candidate` samples and what every face index, every "
        "deform-weight row and every collision measurement is taken "
        "over. z29 measured the size of the change at 20 vertices per "
        "hand. Every collision count this campaign has recorded was "
        "taken over the smaller subject, so adding those vertices moves "
        "all of them at once -- and a count that falls afterwards could "
        "not be told apart from a repair. That is a Lead decision about "
        "a shared producer and a deliberate re-baseline, not a worker's, "
        "and this lane's brief forbids it. The additive census above "
        "reports the same vertices WITHOUT scoring them, which is the "
        "order Gary set. `z31_coverage.carry_unlabelled` already "
        "implements the marker, so the decision stays one call away."),
}

B5 = {
    "id": "B5",
    "item": 5,
    "title": "name the worktree-red family in the worker protocol",
    "found_by": "z31, z33 and z36 each attributing them to themselves first",
    "target": "docs/p0/WORKER-PROTOCOL-P0.md",
    "language": "markdown",
    "anchor": (
        "**So the counts do not subtract cleanly across environments.** "
        "Account for\nfailures BY NAME, not by differencing totals"),
    "replacement": (
        "**A THIRD IS RED IN EVERY WORKTREE FOR A DIFFERENT REASON.**\n"
        "`tests/unit/af/test_lane_blockers.py::"
        "test_the_live_tree_still_has_unread_blocker_rows`\n"
        "asserts `unclassified_count + malformed_count > 0`. "
        "`frontier.lane_blockers`\n"
        "globs `<repo>/builds/_agents/*/result.json`, and a fresh "
        "worktree has no\n"
        "`builds/_agents/` at all, so the function returns its `empty` "
        "record and the\n"
        "sum is `0 + 0`. Measured 2026-09-07: the MAIN repo answers "
        "**31 unclassified,\n272 malformed**; a fresh worktree answers "
        "**0 and 0**.\n"
        "\n"
        "**AND IT CAN TURN GREEN UNDER YOU.** It is not a stable red. "
        "The moment your\nlane writes `result.json` into its own "
        "`builds/_agents/<id>/` namespace, that\nglob starts matching "
        "*your* file. One blocker object with no `needs` field, or\n"
        "one bare-string blocker, makes the count non-zero and the test "
        "passes --\nverified against a synthesised tree. So do not read "
        "it flipping as evidence\nthat you fixed something, and do not "
        "read it staying red as evidence that you\nbroke something. A "
        "`DELIVERED` result with empty `blockers` leaves it red.\n"
        "\n"
        "**THE NETGUARD MECHANISM IS NOT WHAT IT LOOKS LIKE, EITHER.** "
        "The two tests\nabove inject `argv0=\"\"` through their "
        "`refusals` helper precisely so the\nsuite does not depend on "
        "where it runs. That neutralisation does not work:\n"
        "`\"\"` is not `None`, so it reaches `_under_worktrees`, and "
        "`Path(\"\").resolve()`\nreturns the PROCESS WORKING DIRECTORY "
        "-- the worktree. The `argv0` signal\nsilently becomes a second "
        "`cwd` signal. `worktree_signals` already maps an\nempty "
        "`sys.argv[0]` to `None` one line earlier, so the module is "
        "inconsistent\nwith itself about what empty means. **Do not "
        "\"fix\" this yourself**: it would\nmake a guard refuse less, "
        "which is tuning the instrument, and it is the\nLead's call.\n"
        "\n"
        "**So three tests, by name, are yours to ignore in a worktree:**\n"
        "\n"
        "- `tests/unit/generation_remote_contract/test_netguard.py::"
        "test_an_empty_session_marker_is_an_ordinary_shell`\n"
        "- `tests/unit/generation_remote_contract/test_netguard.py::"
        "test_the_declared_host_from_an_ordinary_shell_is_allowed`\n"
        "- `tests/unit/af/test_lane_blockers.py::"
        "test_the_live_tree_still_has_unread_blocker_rows`\n"
        "\n"
        "This matters for `pytest -m record_not_live`. The number quoted "
        "in briefs is\n**138, and that is a MAIN-REPO number.** In a "
        "worktree the same command\ncollects 138 and reports **137 "
        "passed, 1 failed**, and the one failure is the\n"
        "`test_lane_blockers` case above. Three lanes have now spent "
        "time attributing\nsome member of this family to themselves.\n"
        "\n"
        "**So the counts do not subtract cleanly across environments.** "
        "Account for\nfailures BY NAME, not by differencing totals"),
    "review": APPLICABLE,
    "breaks_if_applied": [
        "Nothing executable -- it is documentation. It supersedes no "
        "existing sentence; the netguard paragraph above it stays and "
        "this corrects its mechanism.",
    ],
    "breaks_if_not": [
        "Every new lane re-derives the same three failures. Measured "
        "three times: z31 filed the lane_blockers case in "
        "open_for_the_lead, z33 filed it again as 'third member of that "
        "family', and this lane met it a third time.",
    ],
    "independent": True,
    "depends_on": [],
}

BACKLOG = (B1A, B1B, B1C, B2, B3A, B3B, B3C, B3D, B4, B5)


# ---------------------------------------------------------------------
# verification -- an anchor that does not resolve is not a hunk
# ---------------------------------------------------------------------

def base_text(target, repo=None):
    """The target as it stood at `BASE_SHA`, newlines normalised.

    Read from git, not from disk. An anchor written with ``\\n`` must
    match a blob stored either way, and what APPLIES a hunk must still
    write back in the file's own ending.

    REFUSES rather than falling back to the working tree. A fallback
    would make a missing base commit look like a green verification of
    the live tree, which is the whole defect this function exists to
    close.
    """
    root = Path(repo or REPO)
    done = subprocess.run(["git", "show", f"{BASE_SHA}:{target}"],
                          cwd=str(root), capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(
            f"cannot read {target} at {BASE_SHA[:7]}: "
            f"{done.stderr.decode('utf-8', 'replace').strip()}. These "
            f"anchors describe that commit, so without it the backlog "
            f"cannot be verified at all -- and it must not be verified "
            f"against the working tree instead.")
    return done.stdout.decode("utf-8").replace("\r\n", "\n")


def _target_text(item, repo=None):
    """The item's target at `BASE_SHA`."""
    return base_text(item["target"], repo)


def anchor_report(item, repo=None):
    """Does every anchor in this item resolve EXACTLY once?

    Reported rather than asserted, so a rotted anchor is visible instead
    of being applied to the wrong place -- which is the defect that made
    z33's hunk 2 unusable.
    """
    text = _target_text(item, repo)
    rows = []
    for key in ("anchor", "companion_anchor", "companion2_anchor"):
        anchor = item.get(key)
        if anchor is None:
            continue
        count = text.count(anchor)
        rows.append({
            "which": key,
            "occurrences": count,
            "resolves": count == 1,
            "anchor_sha256": hashlib.sha256(
                anchor.encode("utf-8")).hexdigest(),
        })
    return rows


def _code_tokens(source):
    """NAME and NUMBER tokens of a replacement, comments and strings out.

    Read from the CODE. A module that quoted a floor in a comment and
    was failed for it would teach lanes to hide the discussion instead
    of the change.
    """
    names, numbers = set(), set()
    try:
        stream = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in stream:
            if token.type == tokenize.NAME:
                names.add(token.string)
            elif token.type == tokenize.NUMBER:
                numbers.add(token.string)
    except (tokenize.TokenError, IndentationError):
        # A hunk body is a FRAGMENT, so it does not have to tokenise to
        # the end. Whatever was read before the break still counts, and
        # reporting nothing here would be the silent pass.
        pass
    return names, numbers


def threshold_report(item):
    """Any threshold this hunk would MOVE. Must always be empty.

    NOT "does the replacement mention a threshold". B3c carries the
    whole `evaluate_side` return dict across, `"ceiling_mm":
    PINCH_CEILING_MM` and all, and a rule that failed it for that would
    be unusable -- and would push the next author into rewriting the
    hunk to dodge the check rather than into leaving the threshold
    alone.

    So the rule is CONSERVATION: every forbidden name and literal must
    occur the SAME NUMBER OF TIMES in the replacement as in the anchor
    it replaces. Introducing one is a move. Dropping one is also a move,
    which the two-sided comparison catches and a subset test would not.
    """
    if item.get("language") != "python":
        return {"checked": False, "introduced": [], "dropped": []}

    pairs = (("anchor", "replacement"),
             ("companion_anchor", "companion_replacement"),
             ("companion2_anchor", "companion2_replacement"))
    introduced, dropped = {}, {}
    for anchor_key, replacement_key in pairs:
        anchor = item.get(anchor_key)
        replacement = item.get(replacement_key)
        if not anchor or not replacement:
            continue
        before = _forbidden_counts(anchor)
        after = _forbidden_counts(replacement)
        for token in set(before) | set(after):
            delta = after.get(token, 0) - before.get(token, 0)
            if delta > 0:
                introduced[token] = introduced.get(token, 0) + delta
            elif delta < 0:
                dropped[token] = dropped.get(token, 0) - delta
    return {
        "checked": True,
        "introduced": sorted(introduced),
        "dropped": sorted(dropped),
    }


def _forbidden_counts(source):
    """How many times each forbidden token appears, in CODE only."""
    counts = {}
    try:
        stream = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in stream:
            text = token.string
            if ((token.type == tokenize.NAME and text in FORBIDDEN_NAMES)
                    or (token.type == tokenize.NUMBER
                        and text in FORBIDDEN_NUMBERS)):
                counts[text] = counts.get(text, 0) + 1
    except (tokenize.TokenError, IndentationError):
        pass
    return counts


def verify(repo=None):
    """The whole backlog, measured against the real files."""
    items = []
    for item in BACKLOG:
        anchors = anchor_report(item, repo)
        thresholds = threshold_report(item)
        items.append({
            "id": item["id"],
            "item": item["item"],
            "title": item["title"],
            "target": item["target"],
            "review": item.get("review", APPLICABLE),
            "anchors": anchors,
            "all_anchors_resolve": all(row["resolves"] for row in anchors),
            "thresholds_named_in_code": thresholds,
            "independent": item["independent"],
            "depends_on": list(item["depends_on"]),
        })
    return {
        "schema": SCHEMA,
        "items": items,
        "all_anchors_resolve": all(row["all_anchors_resolve"]
                                   for row in items),
        "no_threshold_moved": all(
            not row["thresholds_named_in_code"]["introduced"]
            and not row["thresholds_named_in_code"]["dropped"]
            for row in items),
        "mutual_pairs": mutual_pairs(),
        "apply_order": apply_order(),
        "lead_application": LEAD_APPLICATION,
    }


#: WHAT THE LEAD ACTUALLY DID WITH EACH HUNK, as data.
#:
#: z36 produced proposals and applied nothing, which was correct -- every
#: target was outside its owned paths. The application is the Lead's, and
#: a proposal registry that cannot say which of its own items were taken
#: is a list of suggestions, not a record. Every id in `BACKLOG` must
#: appear here with a verdict and a reason; `test_z36_backlog_hunks.py`
#: asserts that rather than trusting this comment.
APPLIED = "APPLIED"
DEFERRED = "DEFERRED"

LEAD_APPLICATION = {
    "by": "LORD Z - MAIN LEAD",
    "when_utc": "2026-09-08",
    "verdicts": {
        "B1a": {"verdict": APPLIED, "why": "a constant, safe alone."},
        "B1b": {"verdict": APPLIED,
                "why": ("with B1c in ONE commit -- `mutual_pairs()` "
                        "says they are only correct together.")},
        "B1c": {"verdict": APPLIED, "why": "with B1b, same commit."},
        "B2": {"verdict": APPLIED,
               "why": ("`bool(present)` was never sufficiency. Zero "
                       "production callers, so nothing downstream "
                       "moves.")},
        "B3a": {"verdict": APPLIED, "why": "safe alone."},
        "B3b": {"verdict": APPLIED,
                "why": ("z36's REANCHORED form. z33's own anchor "
                        "matched two byte-identical places and the "
                        "first is the synthetic control z25 asserts "
                        "on.")},
        "B3c": {"verdict": APPLIED,
                "why": ("z36's RESHAPED wrap-after form. z33's "
                        "gate-before shape would KeyError three times "
                        "in the only production caller. It lands "
                        "PERMISSIVE: flipping COVERAGE_GUARD "
                        "fail-closed is a separate deliberate change "
                        "and is NOT made here.")},
        "B3d": {
            "verdict": DEFERRED,
            "why": ("INCOMPLETE AS WRITTEN, and deferring it is not a "
                    "judgement call. Its replacement names "
                    "`expectation_document` and `probe_side`, and "
                    "neither is bound at line 1025 -- applying it "
                    "verbatim is a NameError in "
                    "`z25_evaluated_feasibility.py`, not a wiring. "
                    "z36 said so and put it to the Lead: WHICH "
                    "lineage document the real candidate is held to "
                    "is an evidence choice, not a host-lane one. It "
                    "is not being made now, because the hand that "
                    "call site scores is being REBUILT rather than "
                    "repaired -- binding an expectation document to a "
                    "surface that is about to be replaced would pick "
                    "the answer for a mesh that will not exist. The "
                    "hunk stays registered, anchored and unapplied."),
            "unbound_names": ["expectation_document", "probe_side"],
            "revisit_when": ("the rebuilt hand has a candidate and a "
                             "lineage document of its own."),
        },
        "B4": {"verdict": APPLIED,
               "why": ("the ADDITIVE census, per Gary's direction. It "
                       "does not enlarge `keep` and does not "
                       "re-baseline the campaign. The louder variant "
                       "stays unproposed and unapplied.")},
        "B5": {"verdict": APPLIED,
               "why": ("protocol-doc text. It also corrects the "
                       "mechanism: section 6 blamed worktrees/ in "
                       "argv0 when the suite injects argv0='' "
                       "precisely to prevent that.")},
    },
}


#: Every (anchor_key, replacement_key) pair a hunk may carry.
ANCHOR_KEYS = (("anchor", "replacement"),
               ("companion_anchor", "companion_replacement"),
               ("companion2_anchor", "companion2_replacement"))


def _anchors(item):
    for akey, rkey in ANCHOR_KEYS:
        if item.get(akey) is not None:
            yield akey, item[akey], item[rkey]


def overlapping_anchor_regions():
    """Hunks whose anchors CONTAIN one another in the same file.

    FOUND WHEN THE LEAD APPLIED THIS BACKLOG, and it is a defect in the
    backlog, not in the applier. `verify()` checks each anchor resolves
    exactly once AT THE BASE, one hunk at a time. Nothing checked that
    the hunks could all be applied to the SAME FILE in sequence -- and
    B3a's 4-line anchor sits INSIDE B3c's 22-line anchor, so applying
    B3a first rewrites those lines and B3c's anchor then resolves ZERO
    times.

    `apply_order()` cannot see this: it is a DEPENDENCY order, and B3a
    and B3c declare no dependency on each other because neither needs
    the other's behaviour. Containment is a different relation and it
    points the other way -- the OUTER anchor must be consumed first,
    which works here only because B3c's replacement still contains
    B3a's anchor.

    Each proposal was verified alone. The composition never was.
    """
    rows = []
    for outer in BACKLOG:
        for inner in BACKLOG:
            if outer["id"] == inner["id"]:
                continue
            if outer["target"] != inner["target"]:
                continue
            for _, oanchor, oreplacement in _anchors(outer):
                for ikey, ianchor, _ in _anchors(inner):
                    if ianchor not in oanchor:
                        continue
                    rows.append({
                        "outer": outer["id"],
                        "inner": inner["id"],
                        "inner_which": ikey,
                        "target": outer["target"],
                        "outer_must_come_first": True,
                        "inner_survives_the_outer_replacement":
                            ianchor in oreplacement,
                        "why": (f"{inner['id']}'s anchor is a substring "
                                f"of {outer['id']}'s. Applying "
                                f"{inner['id']} first rewrites the text "
                                f"{outer['id']} anchors on, and "
                                f"{outer['id']} then resolves zero "
                                f"times."),
                    })
    return rows


def application_order():
    """The order a Lead must actually apply these in.

    `apply_order()` plus the containment edges from
    `overlapping_anchor_regions()`. Deterministic, and VERIFIED by
    simulating the whole application against the base rather than
    asserted -- an order that has not been run is a guess.
    """
    declared = apply_order()
    rank = {key: index for index, key in enumerate(declared)}
    depends = {item["id"]: set(item["depends_on"]) for item in BACKLOG}
    for row in overlapping_anchor_regions():
        # inner waits for outer.
        depends[row["inner"]].add(row["outer"])

    remaining, ordered = list(declared), []
    while remaining:
        ready = sorted((key for key in remaining
                        if depends[key] <= set(ordered)),
                       key=lambda key: rank[key])
        if not ready:
            raise ValueError(
                f"no application order exists for {remaining}: a "
                f"dependency and a containment edge point opposite "
                f"ways, and one of the hunks has to be re-anchored")
        ordered.extend(ready)
        remaining = [key for key in remaining if key not in ready]
    return ordered


def dry_run(order=None, repo=None):
    """Apply every hunk to the BASE text in memory. Report, do not write.

    The only honest way to say an order works.
    """
    by_id = {item["id"]: item for item in BACKLOG}
    order = list(order or application_order())
    texts, steps = {}, []
    for key in order:
        item = by_id[key]
        target = item["target"]
        if target not in texts:
            texts[target] = base_text(target, repo)
        for akey, anchor, replacement in _anchors(item):
            count = texts[target].count(anchor)
            steps.append({"id": key, "which": akey, "target": target,
                          "occurrences": count, "applied": count == 1})
            if count != 1:
                return {"order": order, "steps": steps, "clean": False,
                        "failed_at": f"{key}/{akey}",
                        "texts": texts}
            texts[target] = texts[target].replace(anchor, replacement)
    return {"order": order, "steps": steps, "clean": True,
            "failed_at": None, "texts": texts}


def apply_order():
    """A topological order that never applies a dependant first.

    Deterministic: ties break on declaration order, so the order is a
    record rather than a coin toss.
    """
    remaining = [item["id"] for item in BACKLOG]
    depends = {item["id"]: set(item["depends_on"]) for item in BACKLOG}
    ordered = []
    while remaining:
        ready = [key for key in remaining
                 if depends[key] <= set(ordered)]
        if not ready:
            # A cycle. B1b and B1c depend on each other in EFFECT --
            # see `mutual_pairs()` -- so they are declared one-way and
            # the mutual constraint is reported separately.
            raise ValueError(f"dependency cycle among {remaining}")
        ordered.extend(ready)
        remaining = [key for key in remaining if key not in ready]
    return ordered


def mutual_pairs():
    """Hunks that are only correct when applied TOGETHER.

    A one-way `depends_on` cannot say this, and applying either half
    alone is a regression rather than a partial improvement.
    """
    return [{
        "pair": ["B1b", "B1c"],
        "why": ("B1b without B1c leaves z33 overwriting z31's new "
                "UNESTABLISHED block with its own, so the drift doubles "
                "instead of closing. B1c without B1b removes the only "
                "guard there is, and `certify_subject` starts reporting "
                "`identity_is_equal: true` on unestablished face "
                "coverage. Land them in one commit."),
    }]


# ---------------------------------------------------------------------
# the measurements the proposals rest on
# ---------------------------------------------------------------------

def callers_of_audit_probe_side(repo=None):
    """Who actually calls `z31_coverage.audit_probe_side`.

    AST, not a substring scan. A census that greps for a literal call
    misses every caller that DELEGATES it -- this repo has already paid
    for that once, when scanning for `save_as_mainfile(` found 31
    writers and missed 13. So this also reports DYNAMIC reaches
    (`getattr`) separately, because those a name-directed search cannot
    see at all.
    """
    root = Path(repo or REPO)
    direct, dynamic = [], []
    for path in sorted(root.glob("**/*.py")):
        relative_parts = path.relative_to(root).parts
        # RELATIVE parts, not absolute. This lane's own root IS
        # `...\worktrees\z36-...`, so testing `path.parts` excluded every
        # file in the repo and the census reported ZERO callers -- which
        # is the only reason it was caught: a census that answers "none"
        # about a function with known call sites is answering the wrong
        # question, not reporting a clean result.
        if "worktrees" in relative_parts or ".git" in relative_parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        relative = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                # THE QUALIFIER IS THE POINT. z33 defines its OWN
                # `audit_probe_side` and calls it unqualified twice, so
                # a name-only census reports five call sites for a
                # function that has two. `z31.` / `cov.` is z31's;
                # `gate.` and a bare name are z33's.
                if (isinstance(func, ast.Attribute)
                        and func.attr == "audit_probe_side"):
                    qualifier = (func.value.id
                                 if isinstance(func.value, ast.Name)
                                 else "<expression>")
                    direct.append({"file": relative, "line": func.lineno,
                                   "qualifier": qualifier})
                elif isinstance(func, ast.Name) \
                        and func.id == "audit_probe_side":
                    direct.append({"file": relative, "line": func.lineno,
                                   "qualifier": None})
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == "getattr" and node.args:
                last = node.args[-1]
                if isinstance(last, ast.Constant) \
                        and last.value == "audit_probe_side":
                    dynamic.append({"file": relative, "line": node.lineno})
    return {"direct": direct, "dynamic": dynamic}


def netguard_empty_argv0():
    """Why the two netguard tests are red, measured rather than asserted.

    The suite's `refusals` helper injects `argv0=""` so the tests do not
    depend on where they run. `""` is not `None`, so it reaches
    `_under_worktrees`, and `Path("").resolve()` is the PROCESS WORKING
    DIRECTORY. The neutralisation becomes a second `cwd` signal.
    """
    from factory.generation import netguard as ng

    clean = str(REPO.parent / "vrchat-avatar-factory"
                / "factory" / "generation" / "netguard.py")
    return {
        "empty_string_resolves_to": str(Path("").resolve()),
        # ENVIRONMENT-DEPENDENT, and recorded as such: this is True
        # only when the process cwd happens to sit under `worktrees/`,
        # which is why it was True in the lane that measured it and
        # False in the main repo. It is the SYMPTOM, not the defect.
        "under_worktrees_of_empty_string": ng._under_worktrees(""),
        # THE DEFECT ITSELF, and it holds anywhere: `""` is not read as
        # "no signal", it is read as the current working directory. So
        # an injected empty argv0 does not neutralise the argv0 signal,
        # it silently duplicates the cwd one.
        "empty_string_is_read_as_the_cwd":
            ng._under_worktrees("") == ng._under_worktrees(os.getcwd()),
        "under_worktrees_of_none": ng._under_worktrees(None),
        "signals_with_empty_argv0": list(ng.worktree_signals(
            module_file=clean, cwd=str(REPO.parent / "vrchat-avatar-factory"),
            argv0="")),
        "signals_with_explicit_main_repo_argv0": list(ng.worktree_signals(
            module_file=clean, cwd=str(REPO.parent / "vrchat-avatar-factory"),
            argv0=str(REPO.parent / "vrchat-avatar-factory" / "x.py"))),
        "why": ("`worktree_signals` maps an empty `sys.argv[0]` to None "
                "one line earlier, so the module is inconsistent with "
                "itself about what empty means. NOT PROPOSED as a fix: "
                "it would make a guard refuse less."),
    }


def lane_blockers_flip(tmp_root):
    """Whether a lane writing its OWN result.json turns the red green.

    `tmp_root` is a caller-supplied empty directory. This function
    creates nothing outside it and reads no live tree.
    """
    from tools.af import frontier

    root = Path(tmp_root)
    namespace = root / "builds" / "_agents" / "a-lane"
    namespace.mkdir(parents=True, exist_ok=True)
    out = {}

    out["no_builds_agents_dir"] = _blocker_counts(frontier, root.parent
                                                  / "definitely-absent")
    (namespace / "result.json").write_bytes(json.dumps(
        {"task_id": "a-lane", "outcome": "DELIVERED",
         "blockers": []}).encode("utf-8"))
    out["delivered_with_empty_blockers"] = _blocker_counts(frontier, root)

    (namespace / "result.json").write_bytes(json.dumps(
        {"task_id": "a-lane", "outcome": "DELIVERED",
         "blockers": [{"what": "x", "why": "y"}]}).encode("utf-8"))
    out["one_object_blocker_with_no_needs"] = _blocker_counts(frontier, root)

    (namespace / "result.json").write_bytes(json.dumps(
        {"task_id": "a-lane", "outcome": "DELIVERED",
         "blockers": ["a bare string"]}).encode("utf-8"))
    out["one_bare_string_blocker"] = _blocker_counts(frontier, root)
    return out


def _blocker_counts(frontier, root):
    rows = frontier.lane_blockers(repo=root)
    total = rows["unclassified_count"] + rows["malformed_count"]
    return {
        "unclassified_count": rows["unclassified_count"],
        "malformed_count": rows["malformed_count"],
        # This is the assertion the test makes.
        "test_would_pass": total > 0,
    }


def measurements(tmp_root):
    """Every live measurement this backlog rests on, in one record."""
    return {
        "schema": SCHEMA,
        "audit_probe_side_callers": callers_of_audit_probe_side(),
        "netguard_empty_argv0": netguard_empty_argv0(),
        "lane_blockers_flip": lane_blockers_flip(tmp_root),
    }
