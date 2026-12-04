"""Every known Zyvrax failure, and the gate that must still catch it.

THE RULE THIS FILE ENFORCES: do not write a gate only after repairing
the artefact it was supposed to detect. A parity gate first written
after the recovery would never have been tested, and would be
indistinguishable from a gate that does not work.

So each defect below is stated with the number a real build actually
measured, and the gate is asserted RED against it. Where the number
came off the current tree rather than a frozen fixture, it was
re-measured during this wave and is quoted here.

ELEVEN CONTROLS, from the plan's own table:

    viewpoint axis / floor            new gates
    A-pose rest twist                 rest_is_t_pose, twist_consumed
    short chain, wide shoulders       compensating_proportions
    Middle-Little bridge              no_webbing (no control exists)
    cross-digit weighting             no_cross_digit_weights
    giant runtime hand spike          no_spike_edge, no_stray_weights
    Quest decimation amplification    digit_density, protected_triangles
    stale Windows server package      six-link parity
    stale Unity PC import             link 3
    stale Unity Android import        link 3
    platform-presence false green     Verify.cs rewrite
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from factory.avatar import ledger as ledger_mod
from factory.avatar import manifest as manifest_mod
from factory.avatar import parity
from factory.motion import envelope, ik_matrix, sweep
from factory.motion.gates import FAIL, GATE_LIBRARY, PASS, UNMEASURED

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = (REPO_ROOT / "tests" / "fixtures" / "motion"
          / "zyvrax-gate-verdicts.json")

_spec = importlib.util.spec_from_file_location(
    "cshelpers", REPO_ROOT / "tests" / "unit" / "avatar"
    / "cshelpers.py")
cshelpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cshelpers)


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _red(gate: str, facts: dict):
    row = GATE_LIBRARY[gate].evaluate(facts)
    assert row["status"] == FAIL, (gate, row)
    return row


# --------------------------------------------------------------------
# 1. The viewpoint axis, and the floor
# --------------------------------------------------------------------

def test_control_the_unconverted_viewpoint_is_below_the_floor():
    """`[0, -0.106327, 1.613712]` with `view_position_space:
    "blender"`. Read as Unity -- which is what the 02:22Z bundle did,
    before `Descriptor.cs` converted -- it declares an eye 106mm BELOW
    the avatar root."""
    facts = sweep.analyse_viewpoint(
        [0.0, -0.106327, 1.613712], "unity")
    assert facts["eye_height_m"] == pytest.approx(-0.106327)
    _red("viewpoint_plausible", {"viewpoint": facts})


def test_control_a_viewpoint_with_no_declared_space_is_red():
    """Nothing about three numbers says which space they are in, and
    the difference between the two readings is 1.72 metres."""
    facts = sweep.analyse_viewpoint(
        [0.0, -0.106327, 1.613712], None)
    _red("viewpoint_space_declared", {"viewpoint": facts})


def test_the_viewpoint_gates_go_green_once_converted():
    """The other half of every control: a gate that can only ever be
    red is indistinguishable from a broken one."""
    facts = sweep.analyse_viewpoint(
        [0.0, -0.106327, 1.613712], "blender")
    assert GATE_LIBRARY["viewpoint_plausible"].evaluate(
        {"viewpoint": facts})["status"] == PASS
    assert GATE_LIBRARY["viewpoint_space_declared"].evaluate(
        {"viewpoint": facts})["status"] == PASS


# --------------------------------------------------------------------
# 2. The A-pose, and the twist it had already spent
# --------------------------------------------------------------------

def test_control_the_frozen_master_rests_in_an_a_pose(golden):
    arms = golden["facts"]["pc_frozen"]["arms"]
    assert arms["rest_worst_from_horizontal_deg"] == 48.7885
    _red("rest_is_t_pose", {"arms": arms})


def test_control_the_a_posed_arm_had_spent_half_its_twist():
    """-0.5268 measured by `RigPose.cs`. Unity centres its arm muscles
    on the SUPPLIED rest pose, so that is twist no animation can
    reach."""
    _red("twist_consumed_at_rest",
         {"arms": {"rest_twist_consumed_fraction": 0.5268}})


# --------------------------------------------------------------------
# 3. A short chain hidden by wide shoulders
# --------------------------------------------------------------------

def test_control_the_lateral_pass_is_subsidised_not_earned(golden):
    """The defect a pooled reach score reads as green."""
    ratios = envelope.avatar_ratios(
        golden["facts"]["pc_repaired"]["arms"])
    profiles = envelope.load_all(REPO_ROOT)
    eye = 1.6127
    reach = {
        "lateral": {"from_centre_over_eye_height": 0.67838 / eye,
                    "over_eye_height": 0.431084 / eye},
        "forward": {"over_eye_height": 0.431084 / eye},
        "overhead": {"over_eye_height": 0.431084 / eye},
        "cross_body": {"over_eye_height": 0.431084 / eye},
        "to_chest": {"over_eye_height": 0.0812 / eye},
    }
    matrix = ik_matrix.build(profiles, ratios, reach)
    assert matrix["compensating_cells"] == [
        "arm-span-convention/lateral"]
    assert len(matrix["failed_cells"]) == 9

    facts = {"ik": {
        "failed_cell_count": len(matrix["failed_cells"]),
        "compensating_cell_count": len(matrix["compensating_cells"])}}
    _red("directional_reach", facts)
    _red("compensating_proportions", facts)


def test_control_the_shoulders_are_wide_on_both_normalisations(
        golden):
    """Wide against eye height AND against the crown.

    The crown reading is the one that had to be re-measured:
    `shoulder_width_ratio` recorded 0.2947 and could no longer
    reproduce it, because `c9_verify` divides by the maximum Z of the
    body mesh -- an EAR TIP, 158.9mm above the crown. Both readings
    are asserted here so the correction cannot be quietly undone.
    """
    ratios = envelope.avatar_ratios(
        golden["facts"]["pc_repaired"]["arms"])
    profile = envelope.load_all(REPO_ROOT)["arm-span-convention"]
    band = profile.within("shoulder_width_over_eye_height",
                          ratios["shoulder_width_over_eye_height"])
    assert band["verdict"] == "ABOVE"
    chain = profile.within(
        "shoulder_to_wrist_over_eye_height",
        ratios["shoulder_to_wrist_over_eye_height"])
    assert chain["verdict"] == "BELOW"

    # And the corrected gate, on the crown Blender measured.
    _red("shoulder_width_over_crown",
         {"arms": {"biacromial_over_crown": 0.29495}})
    # The superseded one PASSES the same build, which is the whole
    # reason it was superseded rather than kept.
    assert GATE_LIBRARY["shoulder_width_ratio"].evaluate(
        golden["facts"]["pc_frozen"])["status"] == PASS


def test_control_the_clavicle_spanning_the_whole_shoulder_is_red():
    """THE DOMINANT CAUSE OF "THE SHOULDERS FEEL LOCKED".

    Measured on the promoted master: the Shoulder bone is 259.082mm --
    1.48x the 175.587mm humerus -- and its head sits at x = -1.91mm,
    on the midline. So the clavicle spans the entire half-width and
    the arm root is parked 256.81mm out. Unity gives the Shoulder two
    low-range muscles and VRChat solves reach through UpperArm and
    LowerArm, so none of that span is reach: the IK matrix fails
    forward, overhead and cross-body by 13.1% and 24.7%.

    `shoulder_width_over_crown` CANNOT see this. It reads joint
    separation, and an avatar can have a perfect biacromial width with
    its clavicle head still on the midline -- which is why this is a
    separate gate and not a second opinion about the first.
    """
    _red("clavicle_span",
         {"arms": {"clavicle_span_fraction": 259.082 / (513.621 / 2)}})
    # A normally-proportioned rig: a 130mm clavicle reaching a 207.7mm
    # shoulder joint, which is the profile target.
    assert GATE_LIBRARY["clavicle_span"].evaluate(
        {"arms": {"clavicle_span_fraction": 130.0 / 207.7}}
    )["status"] == PASS


def test_control_a_hand_angled_off_its_own_forearm_is_red():
    """`rest_is_t_pose` measures the upper and lower arm as HEIGHT
    ABOVE THE HORIZONTAL PLANE, so a hand set 15.462 degrees off its
    forearm INSIDE that plane passed it without being looked at. Unity
    takes the supplied rest pose as its muscle reference, so that
    deviation is baked into every retargeted hand pose.
    """
    _red("wrist_rest_alignment",
         {"arms": {"wrist_rest_deviation_deg": 15.462}})
    assert GATE_LIBRARY["wrist_rest_alignment"].evaluate(
        {"arms": {"wrist_rest_deviation_deg": 2.0}})["status"] == PASS
    # And the gate that was already there says the rig is fine, which
    # is the point: they are different questions.
    assert GATE_LIBRARY["rest_is_t_pose"].evaluate(
        {"arms": {"rest_worst_from_horizontal_deg": 0.0}}
    )["status"] == PASS


def test_control_an_undeclared_stature_datum_is_red():
    """Inferred from a bounding box, this avatar is measured to its
    ear tips and every stature ratio is divided by them."""
    _red("stature_datum_declared", {"stature": {"declared": False}})
    assert GATE_LIBRARY["stature_datum_declared"].evaluate(
        {"stature": {"declared": True}})["status"] == PASS


# --------------------------------------------------------------------
# 4. The Middle-Little bridge -- and why no control exists
# --------------------------------------------------------------------

def test_control_no_build_in_this_lineage_is_actually_webbed(golden):
    """The 0.428 figure was a MEASUREMENT ERROR on a correct hand, not
    a defect on a broken one. Recording it as a control would claim a
    build fails that does not, so the gate stays undemonstrated and
    says so."""
    for build in ("pc_frozen", "pc_repaired", "good_published"):
        facts = golden["facts"][build]
        row = GATE_LIBRARY["no_webbing"].evaluate(facts)
        assert row["status"] in (PASS, UNMEASURED), (build, row)
    # No SHIPPED build is named. The only control is the labelled
    # synthetic one (scratch copy + one added triangle), recorded in
    # tests/fixtures/motion/no-webbing-control.json and exercised in
    # test_no_webbing_counted_zero.py.
    assert set(GATE_LIBRARY["no_webbing"].fails_on) == {
        "synthetic_webbed_index_middle"}
    assert "MEASUREMENT ERROR" in GATE_LIBRARY["no_webbing"].describe

    # The arithmetic is still exercised, against both signs.
    _red("no_webbing",
         {"hands": {"worst_bridge_signed_fraction": 0.4279}})


# --------------------------------------------------------------------
# 5-7. The hands, and what decimation did to them
# --------------------------------------------------------------------

@pytest.mark.parametrize("gate,build,field,measured", [
    ("no_cross_digit_weights", "pc_frozen",
     "max_cross_digit_weight", 0.4816),
    ("no_stray_weights", "pc_frozen", "stray_weight_vertices", 2),
    ("no_spike_edge", "pc_corrected_published",
     "stray_worst_incident_edge_mm", 183.488),
    ("digit_density", "good_published",
     "min_digit_vertex_fraction", 0.1371),
])
def test_control_each_hand_defect_is_still_caught(
        golden, gate, build, field, measured):
    facts = golden["facts"][build]
    row = _red(gate, facts)
    assert row["measured"] == pytest.approx(measured)


def test_control_the_second_decimation_pass_is_still_caught(golden):
    """The published Good tier ran an unprotected reduction AFTER the
    merge and took another 35% off geometry the first pass had
    deliberately kept."""
    _red("protected_triangles",
         {"derivative": {
             "protected_triangles_kept_fraction": 0.654}})


def test_control_a_good_performance_rank_did_not_notice_any_of_it():
    """Rank `Good`, no SDK alerts, 0.171 of the master's vertices left
    on every digit. Every budget check said yes."""
    from factory.motion import fingerprint

    verdict = fingerprint.compare_behaviour(
        {"motion_fingerprint": "a" * 64,
         "outcomes": {"hand.curl_graded": {"curl_hysteresis_mm": 0.4}}},
        {"motion_fingerprint": "b" * 64,
         "performance_rank": "Good", "sdk_alerts": [],
         "outcomes": {"hand.curl_graded":
                      {"curl_hysteresis_mm": 22.0}}})
    assert verdict["parity_holds"] is False


# --------------------------------------------------------------------
# 8-10. The three parity controls, on TODAY'S tree
# --------------------------------------------------------------------

def _live_manifest():
    try:
        return manifest_mod.load(
            REPO_ROOT / "manifests" / "lord-zyvrax.json", REPO_ROOT)
    except manifest_mod.ManifestError:
        return None


live = pytest.mark.skipif(
    _live_manifest() is None,
    reason="the live Zyvrax build tree is not present (builds/ is "
           "gitignored); the same three controls run on a synthetic "
           "tree carrying the same defects in test_parity_links.py")


@live
def test_control_the_stale_windows_server_package_is_detected():
    """The live Windows package is the FIRST upload -- `operation:
    "create"`, `upload_started 02:22:51Z` -- four generations behind,
    beside an Android package one generation behind. Nothing in the
    factory's ledger binds either, so the server link cannot even
    reach the staleness question yet, and it says so rather than
    passing."""
    manifest = _live_manifest()
    chain = parity.chain(REPO_ROOT, manifest, "Windows",
                         ledger_mod.Ledger("lord-zyvrax"))
    link = chain["links"]["server"]
    assert link["status"] not in parity.SATISFIED
    assert link["status"] in (parity.UNPROVEN, parity.ABSENT)


#: The readings the live tree gave BEFORE the M1 recovery wave, kept
#: as a record rather than re-measured. See the fixture's own `why`.
PRE_RECOVERY = json.loads(
    (REPO_ROOT / "tests" / "fixtures" / "motion"
     / "zyvrax-pre-recovery-parity.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("advertised,imported,expected", [
    ("Windows",
     "63622271a44cbb8c065e312343f40703df1e8dbbba2e7841637908c4cad83c64",
     "42231129850a2abdeddde4a56a7c781aefe87fd250a06e63a1c454276bab485e"),
    ("Android",
     "f258704c1ba492ccc6e9fac6d8d5ba3baf149f911579c9a60bca93a48576322f",
     "95938ea6bee348fe8e27a67849f04c429fda6ace4cdde2380e27b3b2cb656cfb"),
])
def test_control_each_stale_unity_import_was_detected(
        advertised, imported, expected):
    """RED before the recovery wave, green after.

    THE TRANSITION IS THE EVIDENCE, and it needs both ends. This end
    is the recorded reading; the other is
    `test_live_..._is_current_after_the_recovery` in
    `test_parity_links.py`, and the DETECTOR itself is exercised
    against a synthetic tree carrying these digests in the same file.
    Measuring `builds/` here made the control true only while the
    defect was, which is the one thing a control may not be.
    """
    link = PRE_RECOVERY["platforms"][advertised]["unity_import"]
    assert link["status"] == parity.STALE
    assert link["imported_sha256"] == imported
    assert link["expected_sha256"] == expected
    assert link["imported_sha256"] != link["expected_sha256"]


@live
def test_control_the_stale_imports_are_repaired_today():
    """And the repair is asserted, so a regression is a failure rather
    than a quietly deleted test."""
    manifest = _live_manifest()
    for advertised in ("Windows", "Android"):
        chain = parity.chain(REPO_ROOT, manifest, advertised,
                             ledger_mod.Ledger("lord-zyvrax"))
        link = chain["links"]["unity_import"]
        assert link["status"] == parity.CURRENT, advertised
        assert link["imported_sha256"] == link["expected_sha256"]


# --------------------------------------------------------------------
# 11. The false green itself
# --------------------------------------------------------------------

def test_control_the_false_green_sentence_cannot_be_printed_again():
    """"cross-platform: PC and standalone Android/Quest clients can
    both load it" -- printed from PRESENCE ALONE over a Windows
    package four generations behind, while its wearer was under the
    floor."""
    code = cshelpers.code_only(
        REPO_ROOT / "unity" / "bridge" / "Verify.cs")
    assert "clients can both load it" not in code
    assert "NOT decidable here" in code
    assert "UNKNOWN from this report alone" in code


#: THE FALSE GREEN, PRESERVED WHERE IT CANNOT BE LOST. It used to be
#: asserted against `builds/_avatar/lord-zyvrax/verify-report.json` --
#: a gitignored build artefact that the NEXT `verify` run overwrites.
#: So the negative control for the defect that cost a physical test
#: was one command away from vanishing, and the only way to keep it
#: was to never run the command that would prove the defect fixed.
#: Copying it verbatim into a tracked fixture resolves that: the
#: control is permanent, and `verify` is free to run.
FALSE_GREEN = json.loads(
    (REPO_ROOT / "tests" / "fixtures" / "motion"
     / "zyvrax-false-green-verify-report.json").read_text(
        encoding="utf-8"))

PRESENCE_ONLY_FIELDS = {"platform", "unity_version", "has_asset"}


def test_control_the_false_green_report_is_preserved_verbatim():
    """THE ARTEFACT ITSELF, unchanged.

    It is what the factory told Gary while the Windows bundle was four
    generations behind and its wearer was under the floor, and it
    stays exactly as written.
    """
    report = FALSE_GREEN["report"]
    coverage = report["vrchat_record"]["platform_coverage"]
    assert coverage["diagnosis"].startswith("cross-platform")
    assert coverage["has_standalonewindows"] is True
    assert coverage["has_android"] is True
    # And the packages it recorded carry NONE of the fields that would
    # have told the two apart.
    for package in report["vrchat_record"]["unity_packages"]:
        assert set(package) == PRESENCE_ONLY_FIELDS


def test_control_the_preserved_fixture_is_the_bytes_it_claims():
    """A fixture that quietly drifted would be no control at all.

    Against `report_sha256`, not `captured_sha256`: the two hash
    different things on purpose. `captured_sha256` is the original
    FILE's bytes and ties the fixture to the artefact it came from;
    this one is the canonical re-serialisation and is what detects
    drift here.
    """
    body = json.dumps(FALSE_GREEN["report"], indent=2,
                      sort_keys=True) + "\n"
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == \
        FALSE_GREEN["report_sha256"], (
        "the preserved false-green report no longer hashes to the "
        "digest recorded when it was captured")


@live
def test_control_a_rerun_verify_may_only_improve_on_the_false_green():
    """`verify` is allowed to run, and may only make things better.

    The old assertion was that the artefact on disk still carried the
    false green -- which made running `verify` at all destroy the
    control, and left the factory unable to ask VRChat what it holds.
    The control now lives in a tracked fixture, so this asserts the
    thing that actually matters about the LIVE artefact: it is either
    still the captured bytes, or it is a re-run that records the
    fields the old one threw away. It may never be a third thing --
    a fresh presence-only report would be the same defect returning.
    """
    live_path = (REPO_ROOT / "builds" / "_avatar" / "lord-zyvrax"
                 / "verify-report.json")
    report = json.loads(live_path.read_text(encoding="utf-8"))
    packages = report["vrchat_record"]["unity_packages"]
    if report == FALSE_GREEN["report"]:
        for package in packages:
            assert set(package) == PRESENCE_ONLY_FIELDS
        return
    for package in packages:
        assert set(package) > PRESENCE_ONLY_FIELDS, (
            "verify was re-run and STILL recorded presence only; "
            "Verify.cs already holds ID, AssetVersion, CreatedAt, "
            "UnitySortNumber and Variant")
        for field in ("id", "asset_version", "created_at",
                      "unity_sort_number"):
            assert package.get(field) is not None, field
