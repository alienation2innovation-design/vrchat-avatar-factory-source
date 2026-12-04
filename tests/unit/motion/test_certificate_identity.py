"""WHO is the Motion Certificate about? -- and the control that proves
the question is actually being asked.

THE DEFECT. `certificate.issue()` stamps `anatomy.avatar_id` onto a
certificate assembled from a facts dict whose subject nothing verified.
The id comes from the contract the CALLER passed in, never from the rig
the facts were measured on, so the certificate asserted its subject by
construction: it could not have said anything else, whatever it was
measured on. That is the same shape as the defect that put a person in
a headset wearing a Windows package seven hours older than the fix it
was supposed to carry while every local report was green -- nothing
compared the thing under test with the thing being certified.

THE KNOWN-BAD CONTROL IS A REAL SECOND CHARACTER, not a hand-written
fixture. `blender_scripts/builder/v2/data/production_base/weights.json`
is the rig whose `KeyError: 'Ring1.R'` was once read as proof that
Zyvrax had a fifth finger and nearly cost 150 vertices per hand. It
shares exactly SIX of its 52 bone names with Zyvrax's 59, and
`test_the_control_is_a_genuinely_different_character` measures that
rather than trusting this sentence.

THE POINT THE CONTROL MAKES, and the reason `ok` and not the name is
the load-bearing signal: `assert_avatar` reports `avatar_id` as THE
CONTRACT'S canonical id, so asserting the production_base rig as Lord
Zyvrax yields a record that SAYS `lord-zyvrax` and `resolved_to:
lord-zyvrax` while being a completely different skeleton. A subject
check that compared only names would pass it. This one refuses it, on
72 findings, and `test_the_control_fires_because_of_ok` drives that
refusal to failure to prove which field is doing the work.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from factory.avatar import identity as identity_mod
from factory.motion import certificate as cert

# The sibling module's fixtures, reused rather than copied: a second
# `green_facts()` would drift from the first, and then this file would
# be certifying against evidence the real suite no longer uses. Bare
# import is the repo's idiom for this (`tests/unit/af/test_af_resources
# .py` does the same); pytest puts the test directory on `sys.path`.
from test_certificate import GREEN_IK, green_facts, sweeps_for

REPO_ROOT = Path(__file__).resolve().parents[3]

#: A REAL capture of the Lord Zyvrax master, committed under `docs/`
#: so it survives -- `builds/` is gitignored and invisible from a lane
#: worktree. 59 bones, and it asserts clean.
ZYVRAX_INVENTORY = (REPO_ROOT / "docs" / "r14" / "evidence"
                    / "z-blender-1" / "p0_inventory.json")

#: THE KNOWN-BAD. A different character in a different naming
#: convention, carrying the Ring digit Zyvrax's contract forbids.
PRODUCTION_BASE = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
                   / "data" / "production_base" / "weights.json")


# --------------------------------------------------------------------
# the two subjects, both read off real committed data
# --------------------------------------------------------------------

@pytest.fixture(scope="module")
def pair():
    from factory.motion import contracts as contracts_mod
    return contracts_mod.load_pair(REPO_ROOT, "lord-zyvrax")


def _zyvrax_objects():
    data = json.loads(ZYVRAX_INVENTORY.read_text(encoding="utf-8"))
    return identity_mod.from_inventory(data)


def _production_base_objects():
    """The second character, from its own weight map.

    The bone names are the vertex-group keys of the real weights file.
    Parents are left None: ancestry cannot be reconstructed from a
    weight map, and inventing one would make the control agree with
    Zyvrax on something it has never been measured to agree on.
    """
    data = json.loads(PRODUCTION_BASE.read_text(encoding="utf-8"))
    names = set()
    for row in data["weights"]:
        if isinstance(row, dict):
            names.update(row)
    return [
        {"name": "ProductionBase_Armature", "type": "ARMATURE",
         "bones": {name: {"parent": None} for name in sorted(names)}},
        {"name": "ProductionBase_Body", "type": "MESH",
         "vertices": len(data["weights"]),
         "vertex_groups": sorted(names)},
    ]


def _record(objects, avatar_id="lord-zyvrax"):
    """The subject block the Blender-side adopters already write.

    Exactly the subset `lb_correct/common.py`, `region_freeze.py` and
    `shoulder_width_probe.py` build -- so what a certificate reads here
    is what a harness really writes, not a shape invented for a test.
    """
    result = identity_mod.assert_avatar(
        objects, avatar_id, repo_root=REPO_ROOT)
    return {
        "avatar_id": result["avatar_id"],
        "requested_as": result["requested_as"],
        "resolved_to": result["resolved_to"],
        "ok": result["ok"],
        "inspected": result["inspected"],
        "digests": result["digests"],
        "findings": [f["code"] for f in result["findings"]],
    }


def issue(pair, facts=None, **over):
    anatomy, motion = pair
    kwargs = {
        "generation": "gen2",
        "source_sha256": "b8f1ac69" + "0" * 56,
        "sweeps": sweeps_for(motion),
        "controls": {},
        "motion_fingerprint": "f" * 64,
        "ik_matrix": GREEN_IK,
        "repo_root": REPO_ROOT,
    }
    kwargs.update(over)
    return cert.issue(anatomy, motion,
                      green_facts() if facts is None else facts,
                      **kwargs)


# --------------------------------------------------------------------
# the control is worth something
# --------------------------------------------------------------------

def test_the_control_is_a_genuinely_different_character():
    """SIX shared names out of 52. Measured, not asserted."""
    contract = identity_mod.load_contract("lord-zyvrax", REPO_ROOT)
    core = contract["core_bones"]
    required = set(core["required"]) | set(
        (core.get("character_bones") or {}).get("required") or [])

    bones = _production_base_objects()[0]["bones"]
    shared = sorted(set(bones) & required)

    assert len(bones) == 52
    assert shared == ["Chest", "Head", "Hips", "Neck", "Spine",
                      "UpperChest"], shared
    # And it carries the digit Zyvrax's contract forbids, which is the
    # concrete thing that once nearly deleted 150 vertices per hand.
    assert [n for n in bones if n.startswith("Ring")]


def test_the_control_record_still_names_zyvrax():
    """WHY `ok` is the load-bearing field and the name is not.

    `assert_avatar` reports the CONTRACT'S canonical id, so a record
    measured on a completely different rig still reads `lord-zyvrax`.
    A subject check that compared only names would wave this through.
    """
    record = _record(_production_base_objects())
    assert record["avatar_id"] == "lord-zyvrax"
    assert record["resolved_to"] == "lord-zyvrax"
    assert record["ok"] is False
    codes = Counter(record["findings"])
    assert codes["FORBIDDEN_BONE"] == 6
    assert codes["MISSING_CORE_BONE"] == 53
    assert sum(codes.values()) == 72, codes


def test_the_real_zyvrax_capture_asserts_clean():
    """The positive side of the control, from a real committed capture."""
    record = _record(_zyvrax_objects())
    assert record["ok"] is True
    assert record["findings"] == []
    assert record["inspected"]["armature"] == "Beeruz_Armature"


# --------------------------------------------------------------------
# THE KNOWN-BAD CONTROL, against issue()
# --------------------------------------------------------------------

def test_facts_measured_on_another_subject_are_refused(pair):
    """A certificate for Zyvrax on the second character's rig: REFUSED."""
    facts = green_facts()
    facts[cert.SUBJECT_KEY] = _record(_production_base_objects())

    issued = issue(pair, facts)

    assert issued["result"] == cert.REFUSED
    assert issued["subject_verified"] is False
    assert issued["subject_status"] == cert.SUBJECT_REFUSED
    assert any("FAILED its own identity assertion" in line
               for line in issued["refusals"]), issued["refusals"]
    # The refusal names WHERE, so it can be repaired rather than argued
    # about.
    assert issued["subject_check"]["records_found"] == ["facts.identity"]


def test_the_control_fires_because_of_ok(pair):
    """DRIVE THE CONTROL TO FAILURE.

    The same certificate, the same facts, the same everything -- with
    the record's `ok` flipped to True. It certifies. So the refusal
    above is attributable to the subject check reading `ok`, and not to
    some other gate that would have refused anyway. A control that
    cannot be made to stop firing has not been shown to fire.
    """
    good = green_facts()
    good[cert.SUBJECT_KEY] = dict(_record(_production_base_objects()),
                                  ok=True, findings=[])
    relaxed = issue(pair, good)
    assert relaxed["result"] == cert.CERTIFIED, relaxed["refusals"]
    assert relaxed["subject_verified"] is True

    bad = green_facts()
    bad[cert.SUBJECT_KEY] = _record(_production_base_objects())
    strict = issue(pair, bad)
    assert strict["result"] == cert.REFUSED

    # And the ONLY difference between the two runs is that one field.
    assert set(good) == set(bad)
    differing = [key for key in good
                 if good[key] != bad[key]]
    assert differing == [cert.SUBJECT_KEY]


def test_a_verified_subject_certifies(pair):
    """The real Zyvrax capture, and the certificate says so."""
    facts = green_facts()
    facts[cert.SUBJECT_KEY] = _record(_zyvrax_objects())

    issued = issue(pair, facts)

    assert issued["result"] == cert.CERTIFIED, issued["refusals"]
    assert issued["subject_verified"] is True
    assert issued["subject_status"] == cert.SUBJECT_VERIFIED
    assert issued["subject_check"]["record_count"] == 1


# --------------------------------------------------------------------
# ABSENCE: recorded, never disguised
# --------------------------------------------------------------------

def test_no_subject_record_is_unverified_and_not_a_refusal(pair):
    """The state of every certificate in the repo today.

    Nothing populates the identity key on the motion evidence path yet,
    and refusing on that would refuse a certificate for a reason its
    evidence cannot yet answer. So this RECORDS -- and `subject_
    verified: False` is what stops it reading as verified.
    """
    issued = issue(pair)

    assert issued["result"] == cert.CERTIFIED, issued["refusals"]
    assert issued["subject_verified"] is False
    assert issued["subject_status"] == cert.SUBJECT_UNVERIFIED
    assert issued["subject_check"]["records_found"] == []
    assert "NAMES ITS SUBJECT" in issued["subject_check"]["why"]


def test_the_absence_is_visible_to_an_operator(pair):
    """It has to be on the printed page, not only in the JSON."""
    lines = cert.human(issue(pair))
    subject = [line for line in lines if "subject" in line]
    assert subject, lines
    assert any(cert.SUBJECT_UNVERIFIED in line for line in subject)


def test_the_absence_reaches_the_release_summary(pair):
    """`summarise()` is what the publish layer reads."""
    summary = cert.summarise(issue(pair))
    assert summary["subject_verified"] is False
    assert summary["subject_status"] == cert.SUBJECT_UNVERIFIED


def test_a_mismatch_is_visible_to_an_operator(pair):
    facts = green_facts()
    facts[cert.SUBJECT_KEY] = _record(_production_base_objects())
    lines = cert.human(issue(pair, facts))
    assert any("FAILED ITS OWN IDENTITY ASSERTION" in line
               for line in lines), lines


# --------------------------------------------------------------------
# the comparison is by ALIAS, and it is closed
# --------------------------------------------------------------------

def test_the_beeruz_alias_is_not_a_mismatch(pair):
    """A false refusal is a defect too.

    Every path under `assets/`, `builds/_work/` and the campaign ledger
    still says `lord-beeruz`, so a harness stamping that name is
    RIGHT. String equality against `lord-zyvrax` would refuse it.
    """
    facts = green_facts()
    facts[cert.SUBJECT_KEY] = {"avatar_id": "lord-beeruz", "ok": True}
    issued = issue(pair, facts)
    assert issued["result"] == cert.CERTIFIED, issued["refusals"]
    assert issued["subject_verified"] is True


@pytest.mark.parametrize("stranger", [
    "production-base-body",
    "vrchat-humanoid-basic",
    # CONTAINS an alias and names something else. The contract's own
    # `not_an_avatar_id` list; a registry key may not select a
    # character.
    "lord-beeruz-references",
    "afgen-n1-beeruz",
])
def test_a_record_naming_another_character_refuses(pair, stranger):
    facts = green_facts()
    facts[cert.SUBJECT_KEY] = {"avatar_id": stranger, "ok": True}
    issued = issue(pair, facts)
    assert issued["result"] == cert.REFUSED, stranger
    assert issued["subject_status"] == cert.SUBJECT_REFUSED
    assert any("different subject" in line
               for line in issued["refusals"]), issued["refusals"]


def test_an_undecidable_comparison_is_never_verified(pair):
    """No repo root, so no contract, so no alias resolution.

    UNDECIDED must not collapse into agreement -- that is precisely how
    a check that cannot fail gets written.
    """
    facts = green_facts()
    facts[cert.SUBJECT_KEY] = {"avatar_id": "lord-zyvrax", "ok": True}
    issued = issue(pair, facts, repo_root=None)
    assert issued["subject_verified"] is False
    assert issued["subject_status"] == cert.SUBJECT_UNVERIFIED
    assert issued["subject_check"]["undecided"]


# --------------------------------------------------------------------
# every input surface is searched, not just `facts`
# --------------------------------------------------------------------

def test_a_subject_record_on_a_sweep_report_is_read(pair):
    anatomy, motion = pair
    reports = sweeps_for(motion)
    reports[0][cert.SUBJECT_KEY] = _record(_production_base_objects())
    issued = issue(pair, sweeps=reports)
    assert issued["result"] == cert.REFUSED
    assert issued["subject_check"]["records_found"] == [
        f"sweep {reports[0]['sweep']!r}.identity"]


def test_a_subject_record_on_an_evidence_block_is_read(pair):
    evidence = {"arm.rest": {"generation": "gen2",
                             cert.SUBJECT_KEY: _record(
                                 _production_base_objects())}}
    issued = issue(pair, evidence=evidence)
    assert issued["result"] == cert.REFUSED
    assert issued["subject_check"]["records_found"] == [
        "evidence 'arm.rest'.identity"]


def test_an_explicit_subject_argument_is_read(pair):
    issued = issue(pair, subject=_record(_zyvrax_objects()))
    assert issued["subject_verified"] is True
    assert issued["subject_check"]["records_found"] == [
        "the subject passed to issue()"]


def test_one_bad_record_among_good_ones_still_refuses(pair):
    """A disagreement anywhere is a disagreement."""
    anatomy, motion = pair
    reports = sweeps_for(motion)
    reports[0][cert.SUBJECT_KEY] = _record(_zyvrax_objects())
    reports[1][cert.SUBJECT_KEY] = _record(_production_base_objects())
    issued = issue(pair, sweeps=reports)
    assert issued["result"] == cert.REFUSED
    assert issued["subject_check"]["record_count"] == 2


# --------------------------------------------------------------------
# what is observed rather than refused, and why
# --------------------------------------------------------------------

def test_disagreeing_topology_digests_are_observed_not_refused(pair):
    """A twist bone legitimately moves the topology digest.

    This campaign exists to add twist and corrective bones, so refusing
    on a moved topology digest would block the very rebuild the
    contract is written to permit. Reported, with the count.
    """
    anatomy, motion = pair
    reports = sweeps_for(motion)
    good = _record(_zyvrax_objects())
    other = dict(good, digests=dict(good["digests"],
                                    skeleton_topology_digest="a" * 64))
    reports[0][cert.SUBJECT_KEY] = good
    reports[1][cert.SUBJECT_KEY] = other

    issued = issue(pair, sweeps=reports)

    assert issued["result"] == cert.CERTIFIED, issued["refusals"]
    assert len(issued["subject_check"]["skeleton_topology_digests"]) == 2
    assert any("topology" in line for line
               in issued["subject_check"]["observations"])


def test_the_nested_before_after_shape_is_read(pair):
    """`region_freeze.py:132` writes a nested record, and it is real.

    `{"before": {...}, "after": {...}, "same_character": bool}` -- it
    compares a rig against itself across an edit. A nested record
    skipped in silence would be a subject claim that LOOKED read and
    was not, which is the whole failure being repaired here.
    """
    before = _record(_zyvrax_objects())
    after = _record(_production_base_objects())
    facts = green_facts()
    facts[cert.SUBJECT_KEY] = {
        "before": before, "after": after,
        "same_character": (before["avatar_id"] == after["avatar_id"]
                           and before["ok"] and after["ok"]),
        "skeleton_topology_changed": True,
    }

    issued = issue(pair, facts)

    assert issued["subject_check"]["records_found"] == [
        "facts.identity.after", "facts.identity.before"]
    # And the bad half still refuses, rather than being averaged away
    # with the good half.
    assert issued["result"] == cert.REFUSED
    # Two genuinely different rigs, so both digests differ -- observed,
    # and NOT the thing that refused. The refusal is the failed identity
    # assertion, which is the signal that means something.
    assert len(issued["subject_check"]["skeleton_topology_digests"]) == 2
    assert issued["subject_check"]["failed_own_assertion"]


def test_a_value_that_is_not_a_record_is_counted_not_read(pair):
    """Noise under the key must not be mistaken for a subject claim."""
    facts = green_facts()
    facts[cert.SUBJECT_KEY] = {"note": "not a subject block"}
    issued = issue(pair, facts)
    assert issued["subject_verified"] is False
    assert issued["subject_check"]["record_count"] == 0
    assert any("were not read" in line for line
               in issued["subject_check"]["observations"])


def test_the_subject_check_is_inside_the_certificate_digest(pair):
    """It has to be bound, or it is a note rather than a claim."""
    issued = issue(pair)
    body = {key: value for key, value in issued.items()
            if key not in ("certificate_sha256", "certificate_id")}
    assert cert.digest(body) == issued["certificate_sha256"]

    tampered = dict(body)
    tampered["subject_verified"] = True
    assert cert.digest(tampered) != issued["certificate_sha256"]
