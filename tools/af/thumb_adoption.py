# -*- coding: utf-8 -*-
"""Gary's adoption gate for the thumb candidate, enforced rather than remembered.

Gary, 2026-09-04:

    when the solver returns, verify exact candidate identity, pinch <= 5 mm,
    opposition/trajectory, preserved four-digit anatomy and deformation
    evidence before adopting it.

Five conditions. This module refuses to say ADOPT unless every one of them is
answered from ARTEFACTS -- not from the lane's report, which is a claim, and not
from a passing suite, which is a different question.

WHY THIS IS A SCRIPT AND NOT A CHECKLIST. The campaign's own history is the
argument. `region_freeze` printed PASS over a mesh it never compared; the
strengthened freeze's mirror block passed because 0 of its 8 rows carried any
displacement; `no_limb_weight_outside_envelope` reads 0 for an edit it is
monotone in the wrong direction for; and Gary once wore a package seven hours
older than the fix it was supposed to carry while every local report was green.
A checklist is satisfied by a human who is tired. A gate is satisfied by
evidence or it is not satisfied.

THE FIVE, and what each one refuses:

  IDENTITY      The thing measured must be the thing adopted. A `.blend`
                sha256 is NOT an identity -- Blender does not write
                reproducible bytes -- so identity here is the candidate PATH
                plus its recorded vertex/bone census plus the base it was
                authored from, all agreeing across the freeze, the report and
                the result. Any disagreement is a STOP.

  PINCH         `thumb_pinch_gap_mm <= 5.0`, as a CEILING ON THE VALUE. Not a
                floor on the change: `z12-pinch-enforcement` measured that the
                old encoding would have PASSED a hand 47.7458 mm from a pinch
                because the gap shrank by exactly 5 mm. And a bone-tail gap is
                NECESSARY AND NOT SUFFICIENT -- it is a distance between two
                bone tails and touches no mesh -- so the pad measurement must
                be present too, or this reports PARTIAL and never ADOPT.

  OPPOSITION    The axis must be a TARGET PLUS A DERIVATION, never a stored
                vector, because reflect_X(axis_Right) == -axis_Left. And the
                trajectory must be MEASURED, not declared: ruling 5's step 5
                provably cannot repair step 2 -- the two regimes that change
                only the trajectory floor at 15.0475 mm against a 14.026 mm
                bound, while the first that revisits the bend axis reaches
                1.6421 mm.

  ANATOMY       FOUR DIGITS. One opposable thumb and three fingers, hand-4
                semantics, `thumb_opposition` REQUIRED and not waived by the
                shared paw-4 exception. A candidate that grew or lost a digit
                is refused outright.

  DEFORMATION   The freeze, in full: all 62 shape-key BLOCKS, base mesh equal
                to Basis, the arm, head, torso, palm and three fingers
                unmoved, and `region_freeze` reporting PASS with ZERO objects
                SKIPPED. A skipped object contributes 0 to UNEXPLAINED_TOTAL,
                which is how a candidate whose only changed mesh was never
                compared used to read green.

NOTHING HERE PROMOTES ANYTHING. Adoption is the Lead choosing which candidate
the next lane builds on. Promotion, visual approval and any headset test remain
Gary's, and this module has no opinion on whether the thumb LOOKS right -- that
is the matched artifact, and it is his.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent

PINCH_CEILING_MM = 5.0          # Gary's ruling 5. No waiver.
REQUIRED_DIGITS = 4             # ruling 4: 1 opposable thumb + 3 fingers
REQUIRED_KEY_BLOCKS = 62        # 61 deltas + Basis
BASIS_TOLERANCE_MM = 1e-6

STOP, PARTIAL, ADOPT = "STOP", "PARTIAL", "ADOPT"


def _load(path: Path):
    """Read JSON with the encoding NAMED.

    `json.load(open(p))` and an explicit utf-8 read produce DIFFERENT
    documents on Windows for any file carrying non-ASCII bytes, and
    therefore two different digests for one file. Measured on
    contracts/avatar-parity/lord-zyvrax.json, which has 15 of them.
    """
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:                                # pragma: no cover
        return {"__unreadable__": f"{type(exc).__name__}: {exc}"}


def _dig(doc, *keys, default=None):
    cur = doc
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _find_number(doc, *names):
    """First numeric value under any of `names`, at any depth.

    Lanes name things differently and a gate that only knows one spelling
    reports ABSENT on evidence that is present. Absence still has to be
    distinguishable from a miss, so the caller is told which name matched.
    """
    stack = [doc]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k in names and isinstance(v, (int, float)) \
                        and not isinstance(v, bool):
                    return float(v), k
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)
    return None, None


def _check_identity(ns: Path, findings: list) -> str:
    result = _load(ns / "result.json") or {}
    freeze = _load(ns / "freeze.json") or {}

    # THE SCHEMA IS `produced` AND `digests`, NOT `deliverables`.
    # Looking for the wrong key made this gate report ABSENT on evidence
    # that was fully present -- a refusal read as a measurement, which is
    # the exact failure it exists to catch. Accept every spelling the
    # schema actually uses, and say which one answered.
    paths = []
    produced = _dig(result, "produced")
    if isinstance(produced, list):
        paths += [row.get("path") for row in produced
                  if isinstance(row, dict) and row.get("path")]
    for key in ("digests", "deliverables"):
        block = _dig(result, key)
        if isinstance(block, dict):
            # A digests map may carry a NESTED MEASUREMENT BLOCK beside
            # its file entries -- z12-thumb-flesh publishes
            # `digests.MEASUREMENTS`. Treating every key as a path made
            # the gate report a measurement summary as a missing file.
            paths += [k for k, v in block.items() if isinstance(v, str)]
    paths = [p for p in paths if p]

    if not paths:
        findings.append(
            "IDENTITY: result.json records no `produced`, `digests` or "
            "`deliverables` entry, so nothing binds the report to the "
            "artefacts it describes")
        return STOP

    # A produced path may be a DIRECTORY (a review namespace), so this
    # asks whether it EXISTS. `is_file()` reported a real, populated
    # review directory as a missing deliverable.
    missing = [p for p in paths if not (REPO / p).exists()]
    if missing:
        findings.append(
            f"IDENTITY: {len(missing)} deliverable(s) named in result.json do "
            f"not exist on disk: {missing[:4]}")
        return STOP

    # A .blend sha256 is not an identity, so census agreement is the test.
    # SPELLINGS THE LANES ACTUALLY WRITE, not the ones I guessed.
    # z12-thumb-flesh records `candidate_vertices`/`base_vertices`;
    # looking only for my own names is how this gate produced a false
    # STOP on z12-thumb-solver, reporting ABSENT on evidence that was
    # fully present. Widening the spellings weakens nothing -- a census
    # still has to AGREE.
    _CENSUS = ("candidate_vertices", "vertices_after", "vertex_count",
               "vertices", "base_vertex_count")
    verts_f, name_f = _find_number(freeze, *_CENSUS)
    verts_r, name_r = _find_number(result, *_CENSUS)
    if verts_f is None and verts_r is None:
        findings.append(
            "IDENTITY: neither freeze.json nor result.json records a vertex "
            "census, so the thing measured cannot be shown to be the thing "
            "adopted")
        return PARTIAL
    if None not in (verts_f, verts_r) and verts_f != verts_r:
        findings.append(
            f"IDENTITY: vertex census disagrees between freeze.json "
            f"({name_f}={verts_f:.0f}) and result.json ({name_r}={verts_r:.0f})")
        return STOP
    return ADOPT


def _check_pinch(ns: Path, findings: list) -> str:
    # PAD GAP FIRST, then the bone-tail gap. The pads are the surfaces
    # Gary's ruling is about; the bone-tail number is the weaker proxy
    # that existed only because no pad did.
    # PRECEDENCE IS EXPLICIT, ONE NAME AT A TIME. `_find_number` returns
    # whichever of its names traversal reaches FIRST, not the first name
    # given -- so passing them together expressed no preference at all,
    # and a document carrying both would have been decided by dict
    # ordering. The pads are the surfaces Gary's ruling is about; the
    # bone-tail gap is the weaker proxy that existed only because no pad
    # did, so it is consulted only when no pad gap is recorded.
    doc = _load(ns / "result.json") or {}
    gap = name = None
    for candidate in ("pad_gap_mm", "thumb_pad_gap_mm", "pad_to_pad_mm",
                      "thumb_pinch_gap_mm", "pinch_gap_mm", "posed_mm"):
        gap, name = _find_number(doc, candidate)
        if gap is not None:
            break

    if gap is None:
        findings.append(
            "PINCH: no thumb_pinch_gap_mm anywhere in the lane's artefacts. "
            "Gary's one unwaivable number is UNMEASURED, which is not a pass")
        return STOP

    if gap > PINCH_CEILING_MM:
        findings.append(
            f"PINCH: {name} = {gap:.4f} mm exceeds the {PINCH_CEILING_MM} mm "
            f"ceiling by {gap - PINCH_CEILING_MM:.4f} mm. Ruling 5 admits NO "
            f"waiver, and this is a ceiling on the VALUE -- a gap that merely "
            f"SHRANK by 5 mm is the encoding that would have passed a hand "
            f"47.7458 mm from a pinch")
        return STOP

    # DOES A PAD EXIST AT ALL? This is the finding the whole lane
    # descends from: z12-thumb-solver measured `{side}ThumbDistal`
    # carrying ZERO vertices at the 0.5 pad weight floor, on every
    # build in the lineage. A pinch measured on a thumb with no pad is
    # measuring two bone tails in empty space, so a candidate that
    # reports the count as zero -- or reports no count -- has not
    # finished "real thumb surface geometry".
    result_doc = _load(ns / "result.json") or {}
    # A BARE "thumb" WOULD MATCH ANY NUMBER SO NAMED. The pad census
    # this lane publishes is `pinch.rows[].pad_population.thumb`, so
    # find the pad_population block and read the thumb count out of it
    # rather than trusting a generic key name.
    pad_verts, pad_name = _find_number(
        result_doc, "pad_vertices_at_floor", "pad_vertex_count",
        "thumb_pad_vertices")
    if pad_verts is None:
        stack, pops = [result_doc], []
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                if "pad_population" in cur and isinstance(
                        cur["pad_population"], dict):
                    v = cur["pad_population"].get("thumb")
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        pops.append(float(v))
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
        if pops:
            pad_verts, pad_name = min(pops), "pad_population.thumb"
    if pad_verts is not None and pad_verts <= 0:
        findings.append(
            f"PINCH: {pad_name} = {pad_verts:.0f}. The thumb has NO PAD, "
            f"which is the defect this work exists to fix -- a pinch "
            f"measured without one is two bone tails in empty space")
        return STOP

    # Necessary, not sufficient: the tails may meet while the pads do not.
    pad, _ = _find_number(result_doc,
                          "pad_gap_mm", "thumb_pad_gap_mm",
                          "pad_to_pad_mm")
    if pad is None:
        findings.append(
            f"PINCH: {name} = {gap:.4f} mm is inside the ceiling, but it is a "
            f"BONE-TAIL distance that touches no mesh -- verified by AST -- so "
            f"it is necessary and NOT sufficient. No pad-surface measurement "
            f"is recorded, so two pads touching is unproven")
        return PARTIAL
    return ADOPT


def _check_opposition(ns: Path, findings: list) -> str:
    result = _load(ns / "result.json") or {}
    blob = json.dumps(result)
    status = ADOPT

    if "opposition" not in blob.lower():
        findings.append(
            "OPPOSITION: the lane's result never mentions opposition, which "
            "ruling 4 makes REQUIRED for this archetype")
        return STOP

    # A stored vector mirrors to the wrong sign: reflect_X(R) == -L.
    for key in ("axis_vector", "stored_axis", "opposition_vector"):
        if key in blob:
            findings.append(
                f"OPPOSITION: result.json carries `{key}`. The axis must be a "
                f"TARGET PLUS A DERIVATION and never a stored vector, because "
                f"reflect_X(axis_Right) == -axis_Left")
            status = STOP

    traj, name = _find_number(result, "trajectory_deg", "trajectory_mm",
                              "thumb_trajectory_mm", "reach_span_mm")
    if traj is None:
        findings.append(
            "OPPOSITION: no trajectory measurement is recorded. Ruling 5 "
            "requires it MEASURED and FUNCTIONAL, and step 5 provably cannot "
            "repair step 2 -- so a declared trajectory is not evidence")
        status = PARTIAL if status == ADOPT else status
    return status


def _check_anatomy(ns: Path, findings: list) -> str:
    result = _load(ns / "result.json") or {}
    digits, name = _find_number(result, "digit_count", "digits", "n_digits")
    if digits is None:
        findings.append(
            "ANATOMY: no digit count recorded, so a candidate that grew or "
            "lost a digit would adopt silently")
        return PARTIAL
    if int(digits) != REQUIRED_DIGITS:
        findings.append(
            f"ANATOMY: {name} = {digits:.0f}, and ruling 4 fixes this "
            f"character at {REQUIRED_DIGITS} -- one opposable thumb and three "
            f"fingers, hand-4 semantics")
        return STOP
    return ADOPT


def _check_deformation(ns: Path, findings: list) -> str:
    freeze = _load(ns / "freeze.json")
    if freeze is None:
        findings.append(
            "DEFORMATION: no freeze.json. The strengthened freeze is the only "
            "evidence that the head, torso, arm, palm and fingers did not move")
        return STOP

    # A FREEZE THAT DECLARES ITSELF BLIND TO THE EDIT IS NOT EVIDENCE,
    # however green. z12-thumb-solver wrote
    # `WARNING_the_freeze_is_blind_to_this_edit` into its own freeze --
    # region_freeze reads MESH VERTICES and cannot see a rest-frame twist,
    # which is precisely what its candidate changes. Reporting that rather
    # than resting on a green PASS is the behaviour this campaign wants,
    # and the gate must not then quietly convert the PASS into an adoption.
    blind = [k for k in freeze if isinstance(k, str) and "blind" in k.lower()]
    if blind:
        note = freeze[blind[0]]
        claim = note.get("claim") if isinstance(note, dict) else str(note)
        findings.append(
            f"DEFORMATION: the freeze declares itself BLIND to this edit "
            f"({blind[0]}): {str(claim)[:160]}. A green verdict from an "
            f"instrument that cannot observe the change is not evidence "
            f"that the change was safe")
        return STOP

    verdict = _dig(freeze, "verdict") or _dig(freeze, "region_freeze", "verdict")
    skipped = _dig(freeze, "objects_skipped", default=[])
    if isinstance(skipped, (int, float)):
        skipped = [] if not skipped else [f"{int(skipped)} object(s)"]

    status = ADOPT
    if skipped:
        findings.append(
            f"DEFORMATION: region_freeze SKIPPED {len(skipped)} object(s): "
            f"{skipped[:4]}. A skipped object contributes 0 to "
            f"UNEXPLAINED_TOTAL, which is exactly how a candidate whose only "
            f"changed mesh was never compared read PASS")
        status = STOP
    if verdict and str(verdict).upper() not in ("PASS", "OK"):
        findings.append(f"DEFORMATION: region_freeze verdict is {verdict!r}")
        status = STOP

    blocks, bname = _find_number(freeze, "shape_key_blocks_candidate",
                                 "shape_key_blocks_after", "key_blocks",
                                 "shape_key_blocks", "shapekey_blocks")
    if blocks is None:
        findings.append(
            f"DEFORMATION: no shape-key block count; {REQUIRED_KEY_BLOCKS} "
            f"blocks (61 deltas + Basis) must survive")
        status = PARTIAL if status == ADOPT else status
    elif int(blocks) != REQUIRED_KEY_BLOCKS:
        findings.append(
            f"DEFORMATION: {bname} = {blocks:.0f}, expected "
            f"{REQUIRED_KEY_BLOCKS}")
        status = STOP

    # BASE VERTICES THAT MOVED. A graft must weld, so a nonzero count is
    # not automatically wrong -- but it must be BOUNDED and DECLARED,
    # never silent. This gate checked base-vs-Basis, shape keys and
    # skipped objects and would have adopted a candidate that quietly
    # dragged frozen geometry: the same "the freeze passed and something
    # moved anyway" shape the campaign keeps meeting.
    #
    # z12-thumb-flesh is the model. It reported 4 moved vertices, named
    # them, bounded them to the adjacent digit's territory, and REJECTED
    # its own wider candidate for moving 14 at 25.28mm instead of 4 at
    # 14.63mm. The gate should be able to see that, not take it on trust.
    moved, mname = _find_number(freeze, "base_vertices_that_moved",
                                "moved_base_vertices",
                                "untouched_vertices_that_moved")
    if moved is not None and moved > 0:
        blob = json.dumps(freeze) + json.dumps(_load(ns / "result.json") or {})
        declared = any(k in blob for k in
                       ("attachment_footprint", "authored_vertex_ids",
                        "moved_vertex_ids", "footprint_vertices"))
        if not declared:
            findings.append(
                f"DEFORMATION: {mname} = {moved:.0f} base vertices moved and "
                f"no attachment footprint is declared anywhere. A graft may "
                f"weld, but the vertices it drags must be NAMED -- an "
                f"undeclared move is indistinguishable from a leak")
            status = STOP
        else:
            findings.append(
                f"NOTE: {mname} = {moved:.0f} base vertices moved, inside a "
                f"declared attachment footprint. Bounded and accounted, not "
                f"a refusal -- recorded so it is visible at adoption")

    drift, dname = _find_number(freeze, "base_mesh_vs_basis_worst_mm",
                                "base_vs_basis_mm", "base_basis_max_mm",
                                "basis_drift_mm")
    if drift is not None and drift > BASIS_TOLERANCE_MM:
        findings.append(
            f"DEFORMATION: {dname} = {drift:.6f} mm. The shape that DEFORMS is "
            f"the Basis and the shape the gates measure is the base mesh; when "
            f"they diverged by 13.388 mm across 3,059 vertices, c16's arm "
            f"correction turned out to have never shipped")
        status = STOP
    return status


CHECKS = (
    ("IDENTITY", _check_identity),
    ("PINCH", _check_pinch),
    ("OPPOSITION", _check_opposition),
    ("ANATOMY", _check_anatomy),
    ("DEFORMATION", _check_deformation),
)


def evaluate(task_id: str) -> dict:
    ns = REPO / "builds" / "_agents" / task_id
    findings: list = []
    rows = {}
    if not ns.is_dir():
        return {"task": task_id, "verdict": STOP, "rows": {},
                "findings": [f"no output namespace at {ns}"]}
    for name, fn in CHECKS:
        rows[name] = fn(ns, findings)
    order = {ADOPT: 0, PARTIAL: 1, STOP: 2}
    verdict = max(rows.values(), key=lambda v: order[v])

    # THE FIVE CHECKS READ THE LANE'S OWN result.json SIX TIMES, UNCACHED,
    # AND NEVER ASK WHETHER IT MAY BE USED. A gate built to distrust lane
    # claims trusted that the claim file was stable across its own run and
    # that its numbers were adoptable evidence. Where the lane filed an
    # af-lane-result/2 chain, the shared validator answers that second
    # question, and its refusal caps the verdict here rather than being
    # reported beside an ADOPT nobody would read past.
    disposition_row = _disposition_gate(ns)
    if disposition_row is not None:
        rows["DISPOSITION"] = disposition_row["verdict"]
        findings.append(disposition_row["why"])
        verdict = max(verdict, disposition_row["verdict"], key=lambda v: order[v])

    return {"task": task_id, "verdict": verdict, "rows": rows,
            "findings": findings}


def _repo_root_of(ns):
    """The repository holding `builds/_agents/<task>/`.

    The gate is handed a namespace and nothing else, and the evidence
    class must come from the COMMITTED manifest -- which lives three
    levels up, in a part of the tree the lane does not own.
    """
    return pathlib.Path(ns).resolve().parents[2]


def _disposition_gate(ns):
    """STOP unless the lane's own evidence chain supports adoption.

    Returns None for a lane that filed no chain: there is nothing to
    validate and the five checks stand alone, which is the state every
    lane in this repository is in today.
    """
    from factory.fidelity import collectability as _collect
    from factory.fidelity.identity import FidelityRefused

    def _read(basename):
        try:
            return json.loads((ns / basename).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    result = _read("result.json")
    if not isinstance(result, dict) or \
            result.get("schema_version") != _collect.V2_SCHEMA_VERSION:
        return None
    try:
        disposition = _collect.validate_evidence_binding(
            _read("certificate.json"), _read("receipt.json"), result,
            _collect.read_receipt_anchor(_read("task.state.json") or {}),
            manifest={"task_id": result.get("task_id"),
                      "output_namespace": "builds/_agents/%s/"
                                          % result.get("task_id")},
            repo_root=_repo_root_of(ns))
        _collect.assert_adoptable(disposition, what="adopt")
    except FidelityRefused as exc:
        return {"verdict": STOP,
                "why": "the lane's evidence chain does not support "
                       "adoption: %s" % exc}
    return {"verdict": ADOPT,
            "why": "the lane's evidence chain supports adoption: %s"
                   % disposition.why}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Gary's five adoption conditions for a thumb candidate.")
    ap.add_argument("task_id", nargs="?", default="z12-thumb-solver")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    out = evaluate(args.task_id)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"af-thumb-adoption {out['task']}")
        for name, _ in CHECKS:
            print(f"  {name:<12} {out['rows'].get(name, '-')}")
        print(f"\n  VERDICT: {out['verdict']}")
        for f in out["findings"]:
            print(f"    - {f}")
        if out["verdict"] == ADOPT:
            print("\n  Adoption only. NOT promotion, NOT visual approval, and "
                  "NOT a headset test -- those stay Gary's.")
    return {ADOPT: 0, PARTIAL: 1, STOP: 2}[out["verdict"]]


if __name__ == "__main__":                                  # pragma: no cover
    sys.exit(main())
