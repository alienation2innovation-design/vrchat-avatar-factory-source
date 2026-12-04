"""The Motion Certificate.

    MOTION CERTIFIED -- for ONE artifact at ONE generation:

      * every gate the motion contract lists as `required_gates` is
        PASS, measured on evidence generated from THAT generation;
      * every `required_sweeps` entry ran and produced a report hash
        recorded here;
      * every remaining selected gate is either PASS or listed in
        `tolerated_unmeasured` with its note;
      * the IK compatibility matrix shows no FAIL cell against any
        `compatibility_profiles` entry;
      * every gate carrying a `fails_on` entry was demonstrated to
        STILL FAIL its negative control in this run;
      * the professional-hand certificate, where this archetype has a
        hand contract to make that claim under, is HAND_CERTIFIED;
      * no piece of evidence names a SUBJECT other than the one on the
        certificate, and where none names a subject at all the
        certificate says so on its face.

    UNMEASURED is never PASS. Stale evidence never satisfies a newer
    generation. Absence of evidence is failure.

WHAT THIS CERTIFICATE DOES NOT KNOW, stated here because a limit that
is only in the code is a limit nobody reads. `avatar_id` is copied
from the anatomy contract the caller passed in. Nothing in `issue()`'s
inputs carries a rig -- not the facts, not the sweep reports, not the
evidence blocks -- and this module is host-side and cannot import bpy.
So `subject_verified` is False on a certificate whose evidence carries
no identity record, and that is the true answer rather than a missing
one. `_check_subject` and the block comment above it have the detail.

THE NEGATIVE-CONTROL CLAUSE IS THE UNUSUAL ONE, and it is the reason
this certificate is worth anything. `c9_verify` already ran every gate
against the builds that are known to fail it as well as against the
successor, and reported a gate that passed everywhere as the useless
thing it is. That convention is kept and promoted: a certificate that
cannot demonstrate its own gates still fire is not issued.

WHAT "STALE EVIDENCE" MEANS HERE, concretely. Every sweep report and
every fact block is bound to a generation -- the sha256 of the master
it was measured on. A certificate for generation N built from sweeps
measured on N-1 is refused by `_check_generation`, by comparison, not
by trust.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from factory.motion import applicability as applicability_mod
from factory.motion import contracts as contracts_mod
from factory.motion import hand as hand_mod
from factory.motion import sweep as sweep_mod
from factory.motion.gates import (
    FAIL, GATE_LIBRARY, NOT_APPLICABLE, PASS, UNMEASURED,
)

SCHEMA = "af-motion-certificate/1"

CERTIFIED = "MOTION_CERTIFIED"
REFUSED = "MOTION_REFUSED"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def digest(data) -> str:
    return hashlib.sha256(canonical(data).encode("utf-8")).hexdigest()


def check_negative_controls(gate_set, controls: dict) -> dict:
    """Does every gate still FAIL the build it is known to fail?

    `controls` maps a control name to a facts dict measured on that
    build. A gate that names a `fails_on` build and does not fail it
    here has stopped working, and saying so is the only reason the
    other verdicts can be believed.

    A gate whose `fails_on` is empty is reported as UNDEMONSTRATED --
    not as a failure, because some rules are genuine regressions that
    have never been violated, and not as a pass either.
    """
    rows = {}
    for gate in gate_set.gates:
        if gate.name in gate_set.not_applicable:
            continue
        if not gate.fails_on:
            rows[gate.name] = {
                "gate": gate.name,
                "demonstrated": False,
                "why": "this gate names no build it is known to "
                       "fail, so nothing here proves it can fire",
            }
            continue
        still_fails = []
        stopped = []
        disagrees = []
        for control, facts in sorted(controls.items()):
            if control not in gate.fails_on:
                continue
            verdict = gate.evaluate(facts)
            if verdict["status"] == FAIL:
                still_fails.append(
                    {"control": control,
                     "measured": verdict.get("measured"),
                     "claimed": gate.fails_on[control]})
                continue
            if verdict["status"] != PASS:
                # UNMEASURED against a control is not a demonstration
                # and not a broken gate either: the control facts
                # simply do not carry the field. Said, not counted.
                continue
            row = {"control": control,
                   "measured": verdict.get("measured"),
                   "claimed": gate.fails_on[control],
                   "limit": verdict.get("limit")}
            # TWO DIFFERENT FAULTS, and they name different repairs.
            #
            #   * the control build measures the value the gate claims
            #     it does, and the gate passes anyway -- the RULE
            #     changed, and somebody loosened a threshold;
            #   * the control build measures something ELSE -- the
            #     recorded control value and the fact block disagree
            #     about what was measured, which is a provenance fault
            #     in the evidence, not in the rule.
            #
            # Both refuse. Reporting them as one would send whoever
            # reads the refusal to the wrong file.
            if _same_number(verdict.get("measured"),
                            gate.fails_on[control]):
                stopped.append(row)
            else:
                disagrees.append(row)
        named = sorted(gate.fails_on)
        available = sorted(set(named) & set(controls))
        rows[gate.name] = {
            "gate": gate.name,
            "names": named,
            "controls_available": available,
            "still_fails": still_fails,
            "stopped_firing": stopped,
            "control_value_disagrees": disagrees,
            "passed_a_control_it_should_fail": sorted(
                row["control"] for row in stopped + disagrees),
            "demonstrated": bool(still_fails),
            "why": (None if still_fails else
                    "no control build this gate names was supplied, "
                    "so it was not demonstrated in this run"),
        }
    broken = sorted(name for name, row in rows.items()
                    if row.get("stopped_firing"))
    disagreeing = sorted(name for name, row in rows.items()
                         if row.get("control_value_disagrees"))
    demonstrated_names = sorted(
        name for name, row in rows.items() if row["demonstrated"])
    undemonstrated = sorted(
        name for name, row in rows.items() if not row["demonstrated"])
    return {"rows": rows,
            "gates_that_stopped_firing": broken,
            "gates_whose_control_value_disagrees": disagreeing,
            "undemonstrated": undemonstrated,
            # A gate that STOPPED firing, or whose recorded control
            # value is not what that build measures, cannot be
            # vouched for. A gate that was simply not exercised in
            # this run is a different thing, and requiring every
            # control build to be present for every certificate would
            # make certifying a NEW avatar impossible.
            # A gate that STOPPED firing, or whose recorded control
            # value is not what that build measures, cannot be
            # vouched for. A gate that was simply not exercised in
            # this run is a different thing, and requiring every
            # control build to be present for every certificate would
            # make certifying a NEW avatar impossible.
            #
            # BUT ZERO DEMONSTRATIONS IS VOID, NOT SOUND. This used to
            # read `not (broken or disagreeing)` alone, and UNMEASURED
            # verdicts are `continue`d past, so a wrongly shaped
            # control run left BOTH fault buckets empty and reported
            # sound while demonstrating nothing. Measured: 38 of 38
            # gates undemonstrated, sound True. A soundness claim that
            # survives having checked nothing is exactly the vacuous
            # PASS this module exists to prevent -- the same shape as
            # the flat-dict run that printed PASS for four builds
            # including the known-bad.
            "demonstrated": demonstrated_names,
            # VACUOUS means an attempt was made and proved
            # nothing -- controls WERE supplied and not one
            # gate was demonstrated. Supplying none is a
            # different thing and stays sound: some rules are
            # genuine regressions that have never been
            # violated, and requiring a control build for
            # every gate would make certifying a NEW avatar
            # impossible. The danger is believing you ran
            # controls when you did not.
            "vacuous": bool(controls) and not demonstrated_names,
            "sound": not (broken or disagreeing)
                     and not (bool(controls)
                              and not demonstrated_names)}


#: The key `tools/lb_motion.collect_controls` stores per-control provenance
#: under, inside negative-controls.json. `issue` REMOVES it before the
#: controls are evaluated, so it can never be read as a control build.
PROVENANCE_KEY = "__provenance__"

#: Gates whose facts depend on WHICH finger-curl driver posed the hand
#: (`blender_scripts/authoring/motion/hand_sweep.py`, DRIVER_*). A negative
#: control recorded under the legacy distance-to-wrist election says nothing
#: about what the anatomical driver produces. Every other gate reads rest or
#: static facts, which no driver moves.
DRIVER_DEPENDENT_GATES = frozenset({
    "posed_cross_digit_aspect", "no_digit_interpenetration",
    "posed_deformation_spike", "curl_restores"})

DEMONSTRATED_CURRENT = "demonstrated under the current driver"
LEGACY_CONTROL = "legacy-driver control"
NOT_REMEASURABLE = "not re-measurable"
UNDEMONSTRATED = "undemonstrated"


def split_provenance(controls):
    """`(controls_without_provenance, provenance_or_None)`."""
    controls = dict(controls or {})
    return controls, controls.pop(PROVENANCE_KEY, None)


def control_demonstration(gate_set, controls_report: dict,
                          provenance, current_driver) -> dict:
    """Per gate, WHAT KIND of control demonstrated it. REPORT ONLY.

    This reads `check_negative_controls`' rows and the per-control
    provenance and labels each gate one of:

      * `demonstrated under the current driver` -- a control that still
        FAILS the gate stands behind it, and either the gate is not
        driver-dependent or that control was measured under
        `current_driver`;
      * `legacy-driver control` -- driver-dependent gate, demonstrated only
        by numbers recorded under another driver, but the control blend is
        on disk and could be re-measured;
      * `not re-measurable` -- the same, and the blend is absent (or no
        provenance was recorded, which cannot be told apart);
      * `undemonstrated` -- nothing fires it, or the only control it names
        is recorded as no longer failing the gate under the current driver.

    It NEVER changes `check_negative_controls`' verdicts, `sound`, or
    whether a certificate is satisfied: it is a second, stricter reading of
    the same evidence, handed to a human.
    """
    records = (provenance or {}).get("records") or {}
    rows = (controls_report or {}).get("rows") or {}
    out = {}
    for name, row in sorted(rows.items()):
        dependent = name in DRIVER_DEPENDENT_GATES
        firing = [c["control"] for c in row.get("still_fails") or []]
        entry = {"gate": name, "driver_dependent": dependent,
                 "controls_that_fire": firing,
                 "current_driver": current_driver}
        if not row.get("demonstrated"):
            entry.update(status=UNDEMONSTRATED, why=row.get("why"))
            if dependent:
                named = sorted(
                    c for c, rec in records.items()
                    if name in (rec.get("driver_dependent_gates") or ()))
                entry["known_controls"] = {
                    c: {"supplied": records[c].get("supplied", True),
                        "remeasurable": records[c].get("remeasurable"),
                        "remeasured": records[c].get("remeasured")}
                    for c in named}
            out[name] = entry
            continue
        if not dependent:
            entry.update(status=DEMONSTRATED_CURRENT,
                         basis="driver-independent gate")
            out[name] = entry
            continue
        verdicts = []
        for control in firing:
            rec = records.get(control)
            if rec is None:
                verdicts.append((NOT_REMEASURABLE, control,
                                 "no provenance recorded for this control"))
                continue
            remeasured = (rec.get("remeasured") or {}).get(name) or {}
            if remeasured.get("fires_under_current_driver") is False:
                verdicts.append((UNDEMONSTRATED, control,
                                 "re-measured under the current driver it "
                                 "no longer trips this gate: "
                                 f"{remeasured.get('evidence')}"))
            elif rec.get("driver") in (current_driver,
                                       "driver_independent"):
                verdicts.append((DEMONSTRATED_CURRENT, control,
                                 f"measured under {rec.get('driver')}"))
            elif rec.get("remeasurable"):
                verdicts.append((LEGACY_CONTROL, control,
                                 f"recorded under {rec.get('driver')}; "
                                 "the blend is on disk and could be "
                                 "re-measured"))
            else:
                verdicts.append((NOT_REMEASURABLE, control,
                                 f"recorded under {rec.get('driver')}; "
                                 "no blend on disk to re-measure"))
        order = (DEMONSTRATED_CURRENT, LEGACY_CONTROL, NOT_REMEASURABLE,
                 UNDEMONSTRATED)
        # THE BEST honest reading among the firing controls: one control
        # measured under the current driver is a real demonstration.
        best = min((v[0] for v in verdicts), key=order.index,
                   default=UNDEMONSTRATED)
        entry.update(status=best, controls=[
            {"control": c, "reading": s, "why": w}
            for s, c, w in verdicts])
        out[name] = entry
    counts = {}
    for entry in out.values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    flagged = sorted(n for n, e in out.items()
                     if e["driver_dependent"]
                     and e["status"] != DEMONSTRATED_CURRENT)
    return {"schema": "af-control-demonstration/1",
            "current_driver": current_driver,
            "provenance_recorded": provenance is not None,
            "counts": counts,
            "driver_dependent_gates_not_demonstrated_under_current_driver":
                flagged,
            "gates": out,
            "changes_verdict": False}


def _same_number(measured, claimed, tolerance=1e-3) -> bool:
    """Is the measured value the one the gate says that build has?

    Loose on purpose: `fails_on` records numbers as they were written
    down at the time, to three or four places, and 0.406 against a
    measured 0.40612 is the same measurement.
    """
    try:
        return abs(float(measured) - float(claimed)) <= tolerance
    except (TypeError, ValueError):
        return measured == claimed


def _check_generation(evidence, generation) -> dict:
    """Every piece of evidence names the generation it was measured
    on, and it has to be this one."""
    wrong = []
    for name, block in sorted((evidence or {}).items()):
        if not isinstance(block, dict):
            continue
        stamped = block.get("generation")
        if stamped is None:
            wrong.append({"evidence": name, "generation": None,
                          "why": "this evidence names no generation, "
                                 "so it cannot be shown to describe "
                                 "this one"})
        elif stamped != generation:
            wrong.append({"evidence": name, "generation": stamped,
                          "why": f"measured on {stamped}, and this "
                                 f"certificate is for {generation}"})
    return {"generation": generation,
            "stale_or_unstamped": wrong,
            "all_current": not wrong}


def _hand_verdict(anatomy, facts: dict, repo_root,
                  hand_contract=None) -> dict:
    """The professional-hand certificate, ON the motion certificate.

    `hand.professional_hand_certificate` scores O1-O5 and the
    cross-cutting deformation facts and returns HAND_CERTIFIED or
    HAND_REFUSED. IT HAD NO CALLER OUTSIDE THE TEST SUITE. So the
    verdict existed, was correct, was exercised, and reached nothing
    an operator or a publish gate ever read -- which is the same
    failure as a measurement nobody takes, one step further along.

    Resolved from `contracts/hands/<avatar>.json` when the caller does
    not hand one over. An archetype with no hand contract makes no
    hand claim, and this block says so rather than refusing: the
    motion contract already decides which gates are required, and
    since its 1.4.0 `no_digit_interpenetration` is one of them, so the
    surface finding refuses through the ordinary gate path whether or
    not a hand contract exists.
    """
    if hand_contract is None:
        if repo_root is None:
            return {"status": "ABSENT",
                    "why": "no repo root, so no hand contract could "
                           "be resolved"}
        path = hand_mod.contract_path(repo_root, anatomy.avatar_id)
        if not path.is_file():
            return {"status": "ABSENT",
                    "why": f"{path.name} does not exist; this "
                           f"archetype makes no professional-hand "
                           f"claim"}
        try:
            hand_contract = hand_mod.load_contract(path)
        except hand_mod.HandContractError as exc:
            return {"status": "REFUSED",
                    "why": f"the hand contract cannot be trusted: "
                           f"{exc}",
                    "problems": list(exc.problems)}
    verdict = hand_mod.professional_hand_certificate(
        facts.get("hands") or {}, hand_contract)
    verdict["contract_id"] = hand_contract.get("contract_id")
    verdict["contract_version"] = hand_contract.get("version")
    return verdict


# --------------------------------------------------------------------
# WHO IS THIS CERTIFICATE ABOUT?
# --------------------------------------------------------------------
#
# `issue()` stamps `anatomy.avatar_id` onto the body. That id comes
# from the contract the CALLER passed in, not from the rig the facts
# were measured on, so until now the certificate asserted its subject
# BY CONSTRUCTION -- it could not have said anything else, whatever it
# was measured on. That is the same shape as the defect that put a
# person in a headset wearing a package seven hours older than the fix
# it was supposed to carry, while every local report was green:
# nothing compared the thing under test with the thing being certified.
# `docs/PRE-HUMAN-TEST-GATE.md` is the policy that came out of it.
#
# WHAT `issue()` CAN AND CANNOT KNOW, measured rather than assumed.
# Its inputs are `anatomy` (a contract -- an assertion, never
# evidence), `facts` (a dict of numbers), `sweeps` (`af-motion-sweep/1`
# reports: schema, sweep, samples, sample_count, facts, measured_by,
# report_sha256), `evidence` (built by the one production caller as
# `{sweep: {"generation": ...}}`), and `repo_root`. NOT ONE OF THOSE
# CARRIES A RIG. There are no bone names, no armature, no object names
# anywhere in scope, and this module is host-side and cannot import
# bpy. So `issue()` cannot go and look at the subject itself, and any
# check written as though it could would be a check that cannot fail.
#
# BUT IT IS IN A STRICTLY BETTER POSITION THAN `gates.evaluate`, which
# ruled the same question out of its own scope, and the difference is
# worth stating precisely: the gate layer is a pure function over a
# flat dict of floats, whereas `issue()` is handed the WHOLE evidence
# set -- every sweep report and every evidence block, each of which is
# a structured document that a harness with a rig in scope may stamp.
# So the honest thing is not "verify" and not "stay silent". It is:
#
#   * COMPARE, wherever a subject record exists, and refuse on a
#     disagreement -- by comparison, exactly as `_check_generation`
#     refuses stale evidence, never by trust;
#   * RECORD THE ABSENCE, loudly and in the operator's output, when no
#     record exists. An unverifiable subject must not read like a
#     verified one.
#
# ABSENCE RECORDS AND MISMATCH REFUSES, and that split is not
# squeamishness. It is the convention `check_negative_controls` in
# this same file already sets: a control that was never supplied is
# UNDEMONSTRATED, while a control that WAS supplied and did not fire
# refuses. The danger is believing you checked when you did not, and
# `subject_verified: False` on the face of the certificate is what
# stops that.

SUBJECT_VERIFIED = "SUBJECT_VERIFIED"
SUBJECT_UNVERIFIED = "SUBJECT_UNVERIFIED"
SUBJECT_REFUSED = "SUBJECT_REFUSED"

#: The key the four Blender-side adopters of `factory.avatar.identity`
#: ALREADY write their subject block under -- `region_freeze.py:132`
#: writes `"identity": {...}` and `lb_correct/common.py`,
#: `shoulder_width_probe.py` and `c16_arm_silhouette.py` build the same
#: block. This reads THAT key deliberately. Inventing a new provenance
#: field nothing populates would add a second way to look verified
#: without being verified, which is the fault being repaired, not a fix
#: for it.
SUBJECT_KEY = "identity"

#: The block those adopters write:
#: `{avatar_id, ok, inspected, digests, findings}`, a subset of an
#: `identity.assert_avatar` result. A record has to carry at least one
#: of these to be a record at all; anything else is noise under the
#: same key and is counted as unreadable rather than read.
_SUBJECT_FIELDS = ("ok", "avatar_id", "digests", "inspected",
                   "findings", "resolved_to", "requested_as")


def _is_record(value) -> bool:
    return isinstance(value, dict) and any(
        key in value for key in _SUBJECT_FIELDS)


def _subject_records(facts, sweeps, evidence, subject) -> tuple:
    """Every subject record anywhere in this certificate's inputs.

    Searched in the order a reader would search them, and each hit
    NAMES WHERE IT CAME FROM, because a subject claim whose origin is
    unrecorded is one more thing to take on trust.

    TWO SHAPES, BOTH REAL AND BOTH ON DISK. Most stages write the flat
    block -- `region_contract.py:1061`, `clavicle_weights.py:1015`,
    `shoulder_candidates.py:1134` and the three `identity_subject`
    adopters. `region_freeze.py:132` writes a NESTED one,
    `{"before": {...}, "after": {...}, "same_character": bool}`,
    because it compares a rig against itself across an edit. So one
    level of nesting is walked, keyed by its own sub-key. This is
    reading a convention the repo already has, not inventing one: a
    nested record silently skipped would be a subject claim that
    LOOKED read and was not, which is the failure being repaired.
    """
    found, unreadable = [], []

    def offer(where, value):
        if _is_record(value):
            found.append({"where": where, "record": value})
            return
        if isinstance(value, dict):
            nested = [(key, sub) for key, sub in sorted(value.items())
                      if _is_record(sub)]
            if nested:
                for key, sub in nested:
                    found.append({"where": f"{where}.{key}",
                                  "record": sub})
                return
        if value is not None:
            unreadable.append(where)

    if subject is not None:
        offer("the subject passed to issue()", subject)
    offer(f"facts.{SUBJECT_KEY}", (facts or {}).get(SUBJECT_KEY))
    for report in sweeps or ():
        if isinstance(report, dict):
            offer(f"sweep {report.get('sweep')!r}.{SUBJECT_KEY}",
                  report.get(SUBJECT_KEY))
    for name, block in sorted((evidence or {}).items()):
        if isinstance(block, dict):
            offer(f"evidence {name!r}.{SUBJECT_KEY}",
                  block.get(SUBJECT_KEY))
    return found, unreadable


def _same_character(repo_root, claimed: str, given) -> tuple:
    """Do `claimed` and `given` name one character? With the reason.

    Resolved through the identity contract's ENUMERATED alias list, not
    by string equality: `lord-beeruz` and `lord-zyvrax` are one
    character under two live names, and a comparison that did not know
    that would refuse every honest record written by a Blender stage
    whose paths still say `beeruz`.

    Returns `(True | False | None, why)`. None means UNDECIDED -- the
    contract could not be consulted -- and an undecided comparison is
    never reported as agreement.
    """
    if given is None:
        return None, "the record names no avatar_id"
    if repo_root is None:
        return None, (
            "no repo root was supplied, so no identity contract could "
            "be consulted and aliases could not be resolved")
    try:
        from factory.avatar import identity as identity_mod
        contract = identity_mod.find_contract(repo_root, claimed)
    except Exception as exc:           # IdentityError, OSError, import
        return None, (
            f"no identity contract could be resolved for "
            f"{claimed!r}, so aliases could not be checked: {exc}")
    resolved = identity_mod.resolve_alias(contract, given)
    canonical_claim = identity_mod.resolve_alias(contract, claimed)
    if resolved is None:
        return False, (
            f"{given!r} resolves to no alias of "
            f"{contract.get('avatar_id')!r}")
    if canonical_claim is None:
        return None, (
            f"{claimed!r} is not itself an alias of "
            f"{contract.get('avatar_id')!r}, so the two cannot be "
            f"compared through it")
    return resolved == canonical_claim, (
        f"{given!r} -> {resolved!r}, {claimed!r} -> {canonical_claim!r}")


def _check_subject(anatomy, facts, sweeps, evidence, repo_root,
                   subject=None) -> dict:
    """Is the rig these facts were measured on the one being certified?

    Refuses on a DISAGREEMENT and records an ABSENCE. See the block
    comment above for why those are different answers.
    """
    claimed = anatomy.avatar_id
    records, unreadable = _subject_records(
        facts, sweeps, evidence, subject)

    agreed, mismatched, undecided, failed_assertion = [], [], [], []
    topology_digests, core_digests = set(), set()

    for hit in records:
        where, record = hit["where"], hit["record"]
        # WHICH NAME THE RECORD ACTUALLY OFFERS, and it matters that
        # this is not simply `avatar_id`. The adopters build their
        # block from `assert_avatar`, whose `avatar_id` is THE
        # CONTRACT'S canonical id -- it reads `lord-zyvrax` even for a
        # rig that is nothing of the sort. So the name is the weaker
        # of the two signals here and `ok` is the stronger one; the
        # name is still compared, because a record from a stage
        # working on a DIFFERENT character's contract would carry that
        # character's id and nothing else would catch it.
        named = (record.get("resolved_to") or record.get("avatar_id")
                 or record.get("requested_as"))
        same, why = _same_character(repo_root, claimed, named)
        row = {"where": where, "names": named, "why": why,
               "ok": record.get("ok"),
               "findings": list(record.get("findings") or []),
               "inspected": record.get("inspected"),
               "digests": dict(record.get("digests") or {})}
        if same is False:
            mismatched.append(row)
        elif same is None:
            undecided.append(row)
        else:
            agreed.append(row)
        # `ok` is False when the objects that were measured failed the
        # identity contract -- the rig is not the named character, and
        # a certificate built on those facts cannot claim it is. This
        # is the check that actually sees a wrong rig, because the id
        # above cannot.
        if record.get("ok") is False:
            failed_assertion.append(row)
        digests = record.get("digests") or {}
        if digests.get("skeleton_topology_digest"):
            topology_digests.add(digests["skeleton_topology_digest"])
        if digests.get("core_bone_set_digest"):
            core_digests.add(digests["core_bone_set_digest"])

    refusals = []
    if mismatched:
        refusals.append(
            f"the evidence names a different subject than the "
            f"certificate: "
            f"{[(row['where'], row['names']) for row in mismatched]}. "
            f"A certificate may not be issued for {claimed!r} on facts "
            f"measured on somebody else.")
    if failed_assertion:
        refusals.append(
            f"the rig these facts were measured on FAILED its own "
            f"identity assertion, so it is not demonstrably {claimed!r}"
            f": " + "; ".join(
                f"{row['where']}: {row['findings'][:6]}"
                for row in failed_assertion))

    # OBSERVED, NEVER REFUSED. Two records may legitimately disagree on
    # `skeleton_topology_digest`: inserting a twist bone re-parents its
    # child and moves it, which is exactly the change this campaign
    # exists to make, and `identity.py` says so in as many words.
    # `core_bone_set_digest` is the stabler of the two and a
    # disagreement there is worth a human's attention -- but a
    # before/after pair around a correction stage produces one
    # honestly, so refusing on it would block real work to catch a
    # hypothetical. Recorded with the count so it can be looked at.
    observations = []
    if len(topology_digests) > 1:
        observations.append(
            f"{len(topology_digests)} distinct skeleton topology "
            f"digests across {len(records)} subject record(s); a twist "
            f"bone legitimately moves this digest, so it is reported "
            f"and not refused")
    if len(core_digests) > 1:
        observations.append(
            f"{len(core_digests)} distinct core-bone-set digests "
            f"across {len(records)} subject record(s)")
    if unreadable:
        observations.append(
            f"{len(unreadable)} value(s) under the {SUBJECT_KEY!r} key "
            f"carry no subject field and were not read: {unreadable}")

    if refusals:
        status = SUBJECT_REFUSED
        why = "the evidence and the certificate disagree about who this is"
    elif agreed and not undecided:
        status = SUBJECT_VERIFIED
        why = (f"{len(agreed)} subject record(s) resolve to {claimed!r} "
               f"and each passed its own identity assertion")
    else:
        status = SUBJECT_UNVERIFIED
        why = (
            "NOTHING IN THIS CERTIFICATE'S EVIDENCE NAMES ITS SUBJECT. "
            "The avatar_id on this certificate is copied from the "
            "anatomy contract the caller supplied; it is an assertion "
            "about the subject and not a measurement of it. No sweep "
            "report, no evidence block and no facts block carried an "
            f"{SUBJECT_KEY!r} record, and this module is host-side and "
            "cannot open the rig to check. Read this certificate as "
            "being about whatever was measured, which may or may not "
            "be the named character."
            if not records else
            "subject records were found but none could be resolved "
            "against the identity contract")

    return {
        "status": status,
        "verified": status == SUBJECT_VERIFIED,
        "claimed_avatar_id": claimed,
        "claimed_by": ("the anatomy contract passed to issue(), which "
                       "asserts the subject and does not evidence it"),
        "records_found": [hit["where"] for hit in records],
        "record_count": len(records),
        "agreed": agreed,
        "mismatched": mismatched,
        "undecided": undecided,
        "failed_own_assertion": failed_assertion,
        "skeleton_topology_digests": sorted(topology_digests),
        "core_bone_set_digests": sorted(core_digests),
        "observations": observations,
        "refusals": refusals,
        "why": why,
    }


def issue(anatomy, motion, facts: dict, generation: str,
          source_sha256=None, sweeps=(), controls=None,
          motion_fingerprint=None, ik_matrix=None,
          unity_report=None, evidence=None, artifact=None,
          repo_root=None, at_utc=None, hand_contract=None,
          subject=None, applicability=None, applicability_refusals=(),
          evidence_runs=None) -> dict:
    """Produce a Motion Certificate, or a refusal that says why.

    Never raises on bad evidence. A refusal IS the product when the
    evidence does not support a certificate, and it has to carry every
    reason at once or it costs an operator one round trip per fault.
    """
    gate_set = motion.gate_set()
    # PER-CANDIDATE APPLICABILITY. An evidence block (see
    # `factory.motion.applicability`) may move the descriptor-limit eye
    # gates to NOT_APPLICABLE, but only after it re-derives from the
    # manifest on disk and the sweeps in hand. A block that does not is
    # a refusal and the gates stay required.
    applicability_report = {"applied": False, "gates": [], "evidence": None}
    applicability_problems = []
    if applicability is not None:
        applicability_problems = applicability_mod.verify(
            applicability, repo_root or ".", sweeps)
        if not applicability_problems:
            gate_set = gate_set.with_not_applicable(
                [{"gate": name,
                  "why": applicability["why"] + " [applicability evidence "
                         + applicability["evidence_sha256"][:12] + "]"}
                 for name in applicability["gates"]],
                allowed=applicability_mod.LIMIT_GATES)
            applicability_report = {"applied": True,
                                    "gates": list(applicability["gates"]),
                                    "evidence": applicability}
        else:
            applicability_report = {"applied": False, "gates": [],
                                    "evidence": applicability,
                                    "rejected": applicability_problems}
    results = gate_set.evaluate(facts)
    verdict = gate_set.verdict(results)

    ran = sweep_mod.which_ran(list(sweeps), motion.required_sweeps)
    # PROVENANCE IS NOT A CONTROL. It is split off before anything is
    # evaluated, so `check_negative_controls` sees exactly what it always
    # saw; the demonstration report below is a second reading of the same
    # evidence and cannot move a verdict.
    controls, control_provenance = split_provenance(controls)
    controls_report = check_negative_controls(gate_set, controls)
    current_driver = (((facts.get("hands") or {}).get("curl_driver") or {})
                      .get("mode"))
    controls_report["demonstration"] = control_demonstration(
        gate_set, controls_report, control_provenance, current_driver)
    generation_report = _check_generation(evidence, generation)

    refusals = list(applicability_refusals or ())
    if applicability_problems:
        refusals.append(
            "gate applicability evidence was REJECTED, the gates stay "
            "required: " + "; ".join(applicability_problems))
    if verdict["required_failed"]:
        refusals.append(
            f"required gates are RED: {verdict['required_failed']}")
    if verdict["required_unmeasured"]:
        refusals.append(
            f"required gates have no evidence (UNMEASURED is never "
            f"PASS): {verdict['required_unmeasured']}")
    if verdict["required_absent"]:
        refusals.append(
            f"required gates were never selected: "
            f"{verdict['required_absent']}")
    if verdict["unmeasured_not_tolerated"]:
        refusals.append(
            f"unmeasured and not on the contract's tolerated list: "
            f"{verdict['unmeasured_not_tolerated']}")
    if verdict["non_required_failed"]:
        refusals.append(
            f"non-required gates are RED: "
            f"{verdict['non_required_failed']}")
    if not ran["complete"]:
        refusals.append(
            f"required sweeps did not run: missing={ran['missing']} "
            f"empty={ran['ran_but_empty']}")
    if controls_report["gates_that_stopped_firing"]:
        refusals.append(
            f"gates that no longer fail the build they name, on the "
            f"very value they name: "
            f"{controls_report['gates_that_stopped_firing']}. A "
            f"threshold was loosened.")
    if controls_report["gates_whose_control_value_disagrees"]:
        refusals.append(
            f"gates whose recorded control value is not what that "
            f"build measures: "
            f"{controls_report['gates_whose_control_value_disagrees']}"
            f". The rule and the evidence disagree about what was "
            f"measured; a human resolves which, and neither number "
            f"may be edited to make the other fit.")
    if not generation_report["all_current"]:
        refusals.append(
            f"evidence does not belong to generation {generation}: "
            f"{[row['evidence'] for row in generation_report['stale_or_unstamped']]}")
    if motion_fingerprint is None:
        refusals.append(
            "no motion fingerprint was computed, so nothing can say "
            "whether articulation changed on this lineage")
    ik = _check_ik(ik_matrix, motion)
    if ik["refusal"]:
        refusals.append(ik["refusal"])
    hand = _hand_verdict(anatomy, facts, repo_root, hand_contract)
    if hand["status"] == hand_mod.REFUSED:
        refusals.append(
            "the professional-hand certificate is REFUSED: "
            + "; ".join(hand.get("refusals")
                        or [hand.get("why") or "no reason recorded"]))
    # WHO THIS IS ABOUT. Refuses on a disagreement, records an absence.
    subject_check = _check_subject(anatomy, facts, sweeps, evidence,
                                   repo_root, subject)
    refusals.extend(subject_check["refusals"])

    body = {
        "schema": SCHEMA,
        "avatar_id": anatomy.avatar_id,
        # THE AVATAR_ID ABOVE IS A CLAIM. These two say what backs it,
        # and they sit beside it rather than three levels down so a
        # reader cannot take the id at face value without also seeing
        # whether anything checked it.
        "subject_verified": subject_check["verified"],
        "subject_status": subject_check["status"],
        "subject_check": subject_check,
        "artifact": artifact or "master",
        "generation": generation,
        "source_sha256": source_sha256,
        "at_utc": at_utc or utc_now(),
        "contracts": contracts_mod.binding(anatomy, motion),
        "motion_fingerprint": motion_fingerprint,
        "gates": results,
        "gate_verdict": verdict,
        "gate_applicability": applicability_report,
        "evidence_runs": evidence_runs,
        "sweeps": ran,
        "sweep_reports": {
            report["sweep"]: report["report_sha256"]
            for report in sweeps},
        "negative_controls": controls_report,
        "generation_check": generation_report,
        "ik_matrix": ik_matrix,
        "ik_check": ik,
        "hand_certificate": hand,
        "unity_report": unity_report,
        "anatomy": {
            "kind": anatomy.kind,
            "digits": list(anatomy.digits()),
            "sides": list(anatomy.sides),
            "unmapped_slots": list(anatomy.unmapped_slots(repo_root))
            if repo_root else None,
        },
        "result": REFUSED if refusals else CERTIFIED,
        "refusals": refusals,
        "satisfied": not refusals,
        # Copied out of the verdict so a reader of the release layer
        # never has to reach into `gate_verdict` to answer the two
        # questions that decide a publish.
        "required_failed": verdict["required_failed"],
        "required_unmeasured": verdict["required_unmeasured"],
        "tolerated_unmeasured": verdict["tolerated_unmeasured"],
        "not_applicable": verdict["not_applicable"],
        "provisional_gates": sorted(
            name for name, row in gate_set.tolerated.items()
            if row.get("provisional")),
        # OUT OF BAND AND NOT A REFUSAL, with the number. A
        # provisional threshold is one the contract records as chosen
        # without a reference; the reading has to be visible so the
        # evidence that would calibrate it can be compared against it,
        # and it must not block a build in the meantime.
        "provisional_findings": [
            {"gate": name,
             "measured": results.get(name, {}).get("measured"),
             "limit": results.get(name, {}).get("limit"),
             "why_provisional": gate_set.tolerated[name]["why"],
             "expires_when": gate_set.tolerated[name]["expires_when"]}
            for name in verdict.get("provisional_findings") or []],
    }
    body["certificate_sha256"] = digest(body)
    body["certificate_id"] = (
        f"{anatomy.avatar_id}:{body['artifact']}:{generation}:"
        f"{body['certificate_sha256'][:12]}")
    return body


def _check_ik(ik_matrix, motion) -> dict:
    """No FAIL cell against any profile the contract requires."""
    wanted = list(motion.compatibility_profiles)
    if not wanted:
        return {"required_profiles": [], "refusal": None,
                "why": "this archetype declares no compatibility "
                       "profiles"}
    if ik_matrix is None:
        return {"required_profiles": wanted,
                "refusal": ("no Multi-Body IK Compatibility Matrix "
                            "was supplied, and this archetype "
                            "requires "
                            f"{len(wanted)} body profile(s)"),
                "why": "missing evidence is not a pass"}
    covered = set(ik_matrix.get("profiles") or [])
    missing = sorted(set(wanted) - covered)
    failed = sorted(ik_matrix.get("failed_cells") or [])
    unmeasured = sorted(ik_matrix.get("unmeasured_cells") or [])
    refusal = None
    if missing:
        refusal = (f"the IK matrix does not cover required "
                   f"profile(s): {missing}")
    elif failed:
        refusal = f"the IK matrix has FAIL cell(s): {failed}"
    elif unmeasured:
        # A DIFFERENT SENTENCE, and a different repair: nobody ran the
        # sweep, so the reach is not short -- it is unknown.
        refusal = (f"the IK matrix has cell(s) nobody measured: "
                   f"{unmeasured}. Missing evidence is not a pass.")
    return {"required_profiles": wanted,
            "profiles_covered": sorted(covered),
            "missing_profiles": missing,
            "failed_cells": failed,
            "unmeasured_cells": unmeasured,
            "marginal_cells": sorted(
                ik_matrix.get("marginal_cells") or []),
            "refusal": refusal}


def summarise(certificate: dict) -> dict:
    """The shape the release layer consumes.

    Deliberately small: the release state machine needs to know
    whether this artifact may be published and nothing else about it.
    """
    return {
        "certificate_id": certificate.get("certificate_id"),
        "certificate_sha256": certificate.get("certificate_sha256"),
        "generation": certificate.get("generation"),
        "artifact": certificate.get("artifact"),
        "satisfied": bool(certificate.get("satisfied")),
        "result": certificate.get("result"),
        "required_failed": list(certificate.get("required_failed") or []),
        "required_unmeasured": list(
            certificate.get("required_unmeasured") or []),
        "refusals": list(certificate.get("refusals") or []),
        "motion_fingerprint": certificate.get("motion_fingerprint"),
        "provisional_gates": list(
            certificate.get("provisional_gates") or []),
        # ADDITIVE, and carried this far on purpose. The release layer
        # decides a publish off this shape, and "may this be published"
        # and "is this certificate even about the thing being
        # published" are not the same question. A summary that answered
        # the first and stayed silent on the second would be the
        # original defect wearing a smaller dict.
        "subject_verified": bool(certificate.get("subject_verified")),
        "subject_status": certificate.get("subject_status"),
        # WHICH RUN supplied the facts, by manifest hash, and whether any
        # of it is unversioned. The human-test receipt copies this shape.
        "evidence_runs": certificate.get("evidence_runs"),
        "not_applicable": list(certificate.get("not_applicable") or []),
        "gate_applicability_sha256": (
            ((certificate.get("gate_applicability") or {}).get("evidence")
             or {}).get("evidence_sha256")
            if (certificate.get("gate_applicability") or {}).get("applied")
            else None),
    }


def human(certificate: dict) -> list:
    """What an operator reads. Every line is measured."""
    out = ["", f"  MOTION CERTIFICATE = {certificate['result']}", ""]
    out.append(f"    avatar        {certificate['avatar_id']}"
               f"  ({certificate['artifact']})")
    # ALWAYS PRINTED, including -- especially -- when the answer is
    # that nobody checked. An operator who reads the avatar line and
    # finds nothing under it will read the name as verified, which is
    # how a certificate comes to assert a subject nothing measured.
    subject = certificate.get("subject_check") or {}
    status = certificate.get("subject_status") or "SUBJECT_UNRECORDED"
    out.append(f"    subject       {status}"
               f"  ({subject.get('record_count', 0)} record(s))")
    if not certificate.get("subject_verified"):
        out.append(f"      {(subject.get('why') or 'no reason recorded')[:66]}")
        for row in subject.get("mismatched") or []:
            out.append(f"      MISMATCH  {row['where']} names "
                       f"{row['names']!r}")
        for row in subject.get("failed_own_assertion") or []:
            out.append(f"      FAILED ITS OWN IDENTITY ASSERTION  "
                       f"{row['where']}")
    out.append(f"    generation    {certificate['generation']}")
    contracts = certificate.get("contracts") or {}
    for key in ("anatomy_contract", "motion_contract"):
        row = contracts.get(key) or {}
        out.append(f"    {key:<13} {row.get('id')}@"
                   f"{row.get('version')}  "
                   f"{(row.get('sha256') or '')[:12]}")
    out.append(f"    fingerprint   "
               f"{(certificate.get('motion_fingerprint') or '-')[:16]}")

    gates = certificate.get("gates") or {}
    for status in (FAIL, UNMEASURED, NOT_APPLICABLE):
        names = sorted(name for name, row in gates.items()
                       if row["status"] == status)
        if not names:
            continue
        out.append("")
        out.append(f"    {status}")
        for name in names:
            row = gates[name]
            detail = row.get("measured")
            limit = row.get("limit")
            if status == FAIL:
                out.append(f"      {name:<28} {detail} "
                           f"(limit {limit})")
            elif status == NOT_APPLICABLE:
                out.append(f"      {name:<28} {row.get('why', '')[:70]}")
            else:
                note = ("tolerated" if row.get("tolerated")
                        else "NOT TOLERATED")
                out.append(f"      {name:<28} {note}")

    applic = certificate.get("gate_applicability") or {}
    if applic.get("applied"):
        ev = applic["evidence"]
        out += ["", "    GATE APPLICABILITY (per candidate)",
                f"      {', '.join(applic['gates'])} NOT_APPLICABLE: "
                f"eye_look disabled in {ev['manifest']['path']} "
                f"({ev['manifest']['sha256'][:12]}); limits not measured",
                f"      geometry gates still enforced: "
                f"{', '.join(ev['independent_gates_still_enforced'])}"]
    runs = certificate.get("evidence_runs") or {}
    if runs:
        out += ["", "    EVIDENCE RUNS"]
        for row in runs.get("runs") or []:
            out.append(f"      {row.get('kind')}: run {row.get('run_id')} "
                       f"manifest {(row.get('manifest_sha256') or '-')[:12]}"
                       f"  {row.get('dir')}")
        if runs.get("legacy_unversioned"):
            out.append("      LEGACY_UNVERSIONED (not tied to a closed run): "
                       + ", ".join(runs["legacy_unversioned"]))

    sweeps = certificate.get("sweeps") or {}
    if sweeps.get("missing"):
        out += ["", "    SWEEPS THAT DID NOT RUN"]
        for name in sweeps["missing"]:
            out.append(f"      {name}")

    controls = certificate.get("negative_controls") or {}
    if controls.get("gates_that_stopped_firing"):
        out += ["", "    GATES THAT NO LONGER FAIL THEIR OWN CONTROL"]
        for name in controls["gates_that_stopped_firing"]:
            out.append(f"      {name}")
    demo = controls.get("demonstration") or {}
    flagged = demo.get(
        "driver_dependent_gates_not_demonstrated_under_current_driver")
    if flagged:
        out += ["", "    CONTROLS NOT DEMONSTRATED UNDER THE CURRENT DRIVER"
                    f" ({demo.get('current_driver')}); verdicts unchanged"]
        for name in flagged:
            out.append(f"      {name:<28} "
                       f"{demo['gates'][name]['status']}")

    if certificate.get("refusals"):
        out += ["", "    REFUSED BECAUSE"]
        for line in certificate["refusals"]:
            out.append(f"      {line}")
    out.append("")
    return out
