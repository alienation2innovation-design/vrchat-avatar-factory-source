"""The axis override, driven to failure — with no Blender anywhere.

WHAT IS UNDER TEST AND WHERE IT LIVES. `docs/r14/ZYVRAX-AXIS-OBJECTIVE.md`
pre-registered a refutable prediction — the thumb driven about
`(0.619696, -0.043028, -0.783661)` in the palm frame should make
`thumb_pinch_gap_mm` read 46.13 ± 0.2 mm — and there was no way to point
the driver at that hinge, because the anatomy contract declares a
DERIVATION and no components. A prediction that cannot be run is
unfalsifiable, so `z18-axis-probe` proposes an override on the PROBE
path: a new pure module `factory/motion/hingeoverride.py`, a keyword-only
parameter on `hand_sweep.measure_bend_toward`, and two CLI flags on
`blender_scripts/qa/thumb_pinch_geometry_probe.py`.

`blender_scripts/` and `factory/` are not this lane's to write, so the
proposal ships as complete replacement files. THIS FILE MUST STILL RUN
AT EVERY POINT ON THAT ROUTE — before the Lead applies it, after, and in
a fresh clone where `builds/` (gitignored) does not exist. So each
proposed source is resolved in this order:

    1. the APPLIED file in the repo, once the Lead has applied it;
    2. this lane's `builds/_agents/z18-axis-probe/proposed/` copy;
    3. the payload carried verbatim inside `docs/r14/ZYVRAX-AXIS-PROBE.md`,
       which is committed and therefore always present.

`test_every_present_copy_of_a_proposed_file_agrees` then asserts that
every copy that exists is byte-for-byte identical, so route 3 cannot
drift away from route 1 and quietly test something that is not what
shipped.

NO BLENDER, AND THAT IS NOT A LIMITATION HERE. The conversion this lane
gets wrong or right is a change of basis between the palm frame and each
bone's rest frame; `hingeoverride` is pure by construction, so every
refusal in it is reachable on the host. Where a proposed file does import
`bpy` — the probe and `hand_sweep` — the pieces that can be executed
without it (`_refuse_fixture_write`, the argparse guards) are compiled
out of the proposed bytes and RUN, and the rest is asserted structurally
against the real AST rather than a string search.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

from factory.handref import frames as fr
from factory.motion import digit_axis as da

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs" / "r14" / "ZYVRAX-AXIS-PROBE.md"
NAMESPACE = REPO / "builds" / "_agents" / "z18-axis-probe" / "proposed"
FIXTURE = (REPO / "tests" / "fixtures" / "motion"
           / "zyvrax-thumb-pinch-geometry-8.4.0.json")

HINGEOVERRIDE = "factory/motion/hingeoverride.py"
PROBE = "blender_scripts/qa/thumb_pinch_geometry_probe.py"
HAND_SWEEP_PATCH = "builds/_agents/z18-axis-probe/tools/patch_hand_sweep.py"
HAND_SWEEP = "blender_scripts/authoring/motion/hand_sweep.py"

#: The pre-registered axis, per side, in the palm frame (F, S, N) of
#: `factory.motion.hand.palm_frame` ON THAT SIDE. Both were produced
#: independently by `test_axis_objective.pinch_optimal_axis_shipped_table`
#: — a 40 000-direction Fibonacci sweep refined by Nelder-Mead, run once
#: per hand. NEITHER WAS MIRRORED FROM THE OTHER. That they turn out to
#: satisfy `mirror_pseudo` is a result, and it is asserted below.
PINCH_OPTIMAL = {
    "Left": (0.619696, -0.043028, -0.783661),
    "Right": (-0.619696, -0.043028, 0.783661),
}

#: The settled separation between the declared hinge and the pinch-optimal
#: one, from `docs/r14/ZYVRAX-AXIS-OBJECTIVE.md`. Reproduced here, not
#: re-derived: if the palm-frame -> armature conversion in `hingeoverride`
#: is wrong, this is the number that moves.
DECLARED_TO_PINCH_OPTIMAL_DEG = 33.734

_MARKER = re.compile(
    r"<!-- BEGIN-PAYLOAD (?P<path>\S+) sha256=(?P<sha>[0-9a-f]{64}) -->\n"
    r"```(?:[a-z]*)\n(?P<body>.*?)\n```\n"
    r"<!-- END-PAYLOAD (?P=path) -->",
    re.DOTALL)


# ---------------------------------------------------------------------
# Resolving the proposal
# ---------------------------------------------------------------------

def _read(path: Path) -> str:
    """Text, newline-normalised. The comparison here is of SOURCE, not of
    encoding: a payload lifted out of a Markdown file and a file on disk
    must agree about the code, and `.gitattributes` pins LF for both."""
    return path.read_text(encoding="utf-8")


def _payloads() -> dict:
    if not DOC.exists():
        return {}
    text = _read(DOC)
    out = {}
    for match in _MARKER.finditer(text):
        body = match.group("body") + "\n"
        out[match.group("path")] = (body, match.group("sha"))
    return out


def _applied(rel: str) -> Path:
    return REPO / rel


def _proposed(rel: str) -> Path:
    return NAMESPACE / rel


def _copies(rel: str) -> dict:
    """Every copy of `rel` that exists right now, by where it came from.

    The applied file only counts as a copy of the PROPOSAL once it
    actually carries the proposal; before the Lead applies, the repo
    holds the base version and comparing against it would fail for the
    right reason at the wrong time.
    """
    found = {}
    applied = _applied(rel)
    if applied.exists():
        text = _read(applied)
        if "hingeoverride" in text:
            found["applied"] = text
    proposed = _proposed(rel)
    if proposed.exists():
        found["proposed"] = _read(proposed)
    payload = _payloads().get(rel)
    if payload is not None:
        found["doc"] = payload[0]
    return found


def source(rel: str) -> str:
    """The proposed source for `rel`, from the first route that has it."""
    found = _copies(rel)
    for origin in ("applied", "proposed", "doc"):
        if origin in found:
            return found[origin]
    raise AssertionError(
        f"no copy of {rel} is reachable: not applied, not in this lane's "
        f"namespace, and not carried by {DOC.relative_to(REPO)}. The "
        "proposal has been lost.")


def load_module(rel: str, name: str):
    """Import proposed source under `name`, from wherever it lives.

    Written to a real file first and registered in `sys.modules` BEFORE
    execution: `@dataclass` resolves its own annotations through
    `sys.modules[cls.__module__]`, so a module executed without being
    registered raises `AttributeError: 'NoneType' object has no attribute
    '__dict__'` and looks like a defect in the module under test.
    """
    if name in sys.modules:
        return sys.modules[name]
    text = source(rel)
    target = Path(_TMP) / (name + ".py")
    target.write_bytes(text.encode("utf-8"))
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_TMP = None


@pytest.fixture(scope="session", autouse=True)
def _tmp_root(tmp_path_factory):
    global _TMP
    _TMP = str(tmp_path_factory.mktemp("z18-proposed"))
    yield
    for name in ("z18_hingeoverride",):
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def ho(_tmp_root):
    return load_module(HINGEOVERRIDE, "z18_hingeoverride")


@pytest.fixture(scope="module")
def fixture_doc():
    if not FIXTURE.exists():
        pytest.skip(f"{FIXTURE} is absent")
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _chain(names=("P", "I", "D"), frame=None):
    """A three-bone rest chain with explicit frames.

    Deliberately NOT the identity on every bone: `axis_local` is the
    field the driver reads, and with identity frames a wrong transpose
    and a right one produce the same answer.
    """
    frames = frame or [
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        da.rotation_about((0.0, 0.0, 1.0), math.radians(30.0)),
        da.rotation_about((1.0, 0.0, 0.0), math.radians(-50.0)),
    ]
    bones = tuple(
        da.BoneRest(name=n, head=(0.0, float(i), 0.0),
                    tail=(0.0, float(i) + 1.0, 0.0), frame=f)
        for i, (n, f) in enumerate(zip(names, frames)))
    return da.DigitRest(name="Thumb", bones=bones)


ORTHONORMAL = {
    "F": (1.0, 0.0, 0.0),
    "S": (0.0, 1.0, 0.0),
    "N": (0.0, 0.0, 1.0),
}


# ---------------------------------------------------------------------
# 1. The proposal itself is intact
# ---------------------------------------------------------------------

@pytest.mark.parametrize("rel", [HINGEOVERRIDE, PROBE, HAND_SWEEP_PATCH])
def test_every_present_copy_of_a_proposed_file_agrees(rel):
    """A payload in the committed doc and a file on disk must be the same
    code. `builds/` is gitignored, so after the commit the doc is the only
    surviving carrier — if these two can drift, the tests below verify a
    proposal that is not the one the Lead applies."""
    found = _copies(rel)
    assert found, f"{rel} has no reachable copy at all"
    texts = set(found.values())
    assert len(texts) == 1, (
        f"{rel} differs between {sorted(found)}: the proposal has drifted")


@pytest.mark.parametrize("rel", [HINGEOVERRIDE, PROBE, HAND_SWEEP_PATCH])
def test_the_doc_records_the_hash_of_what_it_carries(rel):
    """The BEGIN marker names a sha256 and the Lead applies from it. A
    hash that does not describe the bytes beneath it is worse than none:
    it makes an unverified apply look verified."""
    payload = _payloads().get(rel)
    assert payload is not None, f"{DOC.name} carries no payload for {rel}"
    body, recorded = payload
    measured = hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert measured == recorded, (
        f"{rel}: the doc records {recorded} and carries {measured}")


def test_the_doc_states_the_exact_command_the_lead_should_run():
    """The lane's whole deliverable is that ONE run becomes possible.
    Both sides' components have to appear, spelled the way the CLI takes
    them, or the Lead is retyping a pseudo-vector by hand."""
    assert DOC.exists(), f"{DOC} is missing"
    text = _read(DOC)
    for side, components in PINCH_OPTIMAL.items():
        spec = "{}:Thumb={:.6f},{:.6f},{:.6f}".format(side, *components)
        assert spec in text, f"the doc does not carry {spec}"
    assert "--hinge-override-source" in text


# ---------------------------------------------------------------------
# 2. A supplied axis is validated, and every refusal is reachable
# ---------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    (1.0, 0.0, 0.5),
    (0.619696, -0.043028, -0.783661 * 2.0),
    (0.0, 0.0, 0.0),
    (0.9, 0.0, 0.0),
])
def test_a_non_unit_override_axis_is_refused(ho, bad):
    """NEGATIVE CONTROL. A hinge is a direction; a scaled one is a typo
    wearing a plausible shape, and `to_armature` would happily carry it
    into armature space and normalise the mistake away."""
    with pytest.raises(ho.HingeOverrideError, match="UNIT"):
        ho.validate_components(bad)


@pytest.mark.parametrize("bad", [
    (1.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (),
    (1.0,),
])
def test_a_wrong_length_override_axis_is_refused(ho, bad):
    with pytest.raises(ho.HingeOverrideError, match="exactly three"):
        ho.validate_components(bad)


def test_a_scalar_override_axis_is_refused(ho):
    with pytest.raises(ho.HingeOverrideError, match="three numbers"):
        ho.validate_components(1.0)


@pytest.mark.parametrize("bad", [
    ("F", 0.0, 0.0),
    (float("nan"), 0.0, 0.0),
    (float("inf"), 0.0, 0.0),
    (None, 0.0, 0.0),
])
def test_a_component_that_is_not_a_finite_number_is_refused(ho, bad):
    with pytest.raises(ho.HingeOverrideError):
        ho.validate_components(bad)


@pytest.mark.parametrize("provenance", ["", "   ", None, 7])
def test_an_override_with_no_provenance_is_refused(ho, provenance):
    """An override with no provenance IS a number somebody typed. This is
    the refusal that stops the override becoming a convenience."""
    with pytest.raises(ho.HingeOverrideError):
        ho.HingeOverride("Left", "Thumb", PINCH_OPTIMAL["Left"], provenance)


@pytest.mark.parametrize("bad", ["Left:Thumb", "0.6,0.0,-0.8",
                                 "LeftThumb=1,0,0", "=1,0,0"])
def test_a_malformed_override_spec_is_refused(ho, bad):
    with pytest.raises(ho.HingeOverrideError):
        ho.parse(bad, "a test")


def test_a_well_formed_spec_parses_to_the_axis_it_names(ho):
    override = ho.parse("Left:Thumb=0.619696,-0.043028,-0.783661", "z17")
    assert override.side == "Left"
    assert override.digit == "Thumb"
    assert override.components == PINCH_OPTIMAL["Left"]
    assert override.provenance == "z17"


def test_two_overrides_for_the_same_digit_are_refused(ho):
    """Last-one-wins here would mean the report names one axis and the
    driver turns about another, with nothing to say which."""
    with pytest.raises(ho.HingeOverrideError, match="same digit"):
        ho.parse_all(["Left:Thumb=1,0,0", "Left:Thumb=0,1,0"], "z18 test")


def test_both_hands_can_be_overridden_independently(ho):
    parsed = ho.parse_all(
        ["Left:Thumb=0.619696,-0.043028,-0.783661",
         "Right:Thumb=-0.619696,-0.043028,0.783661"], "z17 pinch-optimal")
    assert set(parsed) == {("Left", "Thumb"), ("Right", "Thumb")}


# ---------------------------------------------------------------------
# 3. The frame — where this was always going to go wrong
# ---------------------------------------------------------------------

@pytest.mark.parametrize("frame", [
    {"F": (1.0, 0.0, 0.0), "S": (0.0, 1.0, 0.0)},
    {"F": (2.0, 0.0, 0.0), "S": (0.0, 1.0, 0.0), "N": (0.0, 0.0, 1.0)},
    {"F": (1.0, 0.0, 0.0), "S": (0.7, 0.714, 0.0), "N": (0.0, 0.0, 1.0)},
    {"F": (1.0, 0.0), "S": (0.0, 1.0, 0.0), "N": (0.0, 0.0, 1.0)},
])
def test_a_palm_frame_that_cannot_carry_an_axis_is_refused(ho, frame):
    """NEGATIVE CONTROL. A change of basis through a non-orthonormal frame
    produces a different direction and raises nothing, so the frame is
    checked rather than trusted."""
    with pytest.raises(ho.HingeOverrideError):
        ho.to_armature((1.0, 0.0, 0.0), frame)


def test_the_conversion_round_trips_through_the_measured_frame(ho,
                                                               fixture_doc):
    for side, components in PINCH_OPTIMAL.items():
        frame = fixture_doc["sides"][side]["opposition"]["palm_frame"]
        back = ho.to_palm(ho.to_armature(components, frame), frame)
        for got, want in zip(back, components):
            assert got == pytest.approx(want, abs=1.0e-6), side


def test_the_same_components_in_a_different_frame_are_a_different_axis(ho,
                                                                      fixture_doc):
    """The components alone do not name a direction. If this ever passes
    trivially, the conversion has stopped reading the frame and the
    override has become a bone-local vector wearing palm-frame labels."""
    left = fixture_doc["sides"]["Left"]["opposition"]["palm_frame"]
    components = PINCH_OPTIMAL["Left"]
    identity = ho.to_armature(components, ORTHONORMAL)
    measured = ho.to_armature(components, left)
    assert fr.angle_between_deg(identity, measured) > 10.0


def test_the_pre_registered_axis_lands_where_the_objective_lane_said(
        ho, fixture_doc):
    """THE CROSS-CHECK THAT TIES THIS LANE TO THE PREDICTION.

    `ZYVRAX-AXIS-OBJECTIVE.md` measured the declared hinge and the
    pinch-optimal hinge 33.734 degrees apart. The declared one is in the
    fixture in ARMATURE space, as Blender measured it; the pinch-optimal
    one is what this module carries out of the palm frame. If the
    conversion is wrong, this angle is the number that moves — and it is
    the same conversion the probe will use to drive the rig.
    """
    for side in ("Left", "Right"):
        block = fixture_doc["sides"][side]
        frame = block["opposition"]["palm_frame"]
        declared = block["bend_axes_declared_axis"]["Thumb"]["axis_world"]
        axis = ho.to_armature(PINCH_OPTIMAL[side], frame)
        angle = fr.angle_between_deg(axis, declared)
        assert angle == pytest.approx(DECLARED_TO_PINCH_OPTIMAL_DEG,
                                      abs=0.001), side


# ---------------------------------------------------------------------
# 4. A rotation axis is a pseudo-vector
# ---------------------------------------------------------------------

def test_the_two_supplied_sides_are_pseudo_mirrors_of_each_other(ho):
    residual = ho.mirror_residual_deg(PINCH_OPTIMAL["Left"],
                                      PINCH_OPTIMAL["Right"])
    assert residual < 1.0e-6


def test_the_componentwise_mirror_is_driven_to_failure(ho):
    """NEGATIVE CONTROL, and the mistake this campaign has already
    shipped once: mirroring a rotation axis as if it were a position. It
    must be wrong by a whole rotation sense, or the test above is passing
    for free."""
    wrong = fr.componentwise_mirror(PINCH_OPTIMAL["Left"])
    assert fr.angle_between_deg(wrong, PINCH_OPTIMAL["Right"]) > 170.0


def test_nothing_in_the_module_derives_one_side_from_the_other(ho):
    """`mirror_residual_deg` REPORTS and nothing consumes it. An
    asymmetric rig is a real thing, and a module that silently mirrored
    would hide it behind a number that always agreed."""
    tree = ast.parse(source(HINGEOVERRIDE))
    callers = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("mirror_pseudo", "mirror_true",
                               "componentwise_mirror")]
    enclosing = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for inner in ast.walk(node):
                if inner in callers:
                    enclosing.add(node.name)
    assert enclosing <= {"mirror_residual_deg"}, (
        f"a mirror is applied inside {sorted(enclosing)}; only the "
        "reporting helper may touch one")


# ---------------------------------------------------------------------
# 5. The bend record, and its self-identification
# ---------------------------------------------------------------------

def test_the_bend_record_says_out_loud_that_it_is_not_a_measurement(ho):
    override = ho.HingeOverride("Left", "Thumb", PINCH_OPTIMAL["Left"],
                                "z17-axis-objective pinch-optimal")
    bend = ho.bend_record(override, ORTHONORMAL, _chain())
    assert bend["basis"] == ho.BASIS
    assert bend["source"].startswith("override:")
    assert bend["override"]["is_override"] is True
    assert bend["override"]["contract_measurement"] is False
    assert bend["override"]["provenance"] == (
        "z17-axis-objective pinch-optimal")
    assert bend["override"]["palm_components"] == list(
        PINCH_OPTIMAL["Left"])
    assert ho.is_override(bend)


def test_the_record_carries_the_frame_it_was_converted_through(ho):
    """RECORD THE FRAME. Palm components with no frame beside them cannot
    be checked afterwards by anybody, which is how a number outlives the
    thing that made it true."""
    override = ho.HingeOverride("Left", "Thumb", PINCH_OPTIMAL["Left"], "z17")
    bend = ho.bend_record(override, ORTHONORMAL, _chain())
    frame = bend["override"]["palm_frame_armature"]
    assert [tuple(frame[k]) for k in ("F", "S", "N")] == [
        ORTHONORMAL["F"], ORTHONORMAL["S"], ORTHONORMAL["N"]]
    assert bend["override"]["axis_armature"] == list(bend["axis_world"])


def test_axis_local_is_one_direction_expressed_in_each_bones_frame(ho):
    """`hand_sweep._drive` reads `axis_local[bone.name]` and turns the
    bone about it. Resolving the components back through each bone's own
    frame must land on ONE armature-space direction, or the digit hinges
    about three different axes and the pose is meaningless."""
    override = ho.HingeOverride("Left", "Thumb", PINCH_OPTIMAL["Left"], "z17")
    chain = _chain()
    bend = ho.bend_record(override, ORTHONORMAL, chain)
    assert set(bend["axis_local"]) == {b.name for b in chain.bones}
    for bone in chain.bones:
        back = da.mat_apply(bone.frame, bend["axis_local"][bone.name])
        assert fr.angle_between_deg(back, bend["axis_world"]) < 1.0e-9


def test_the_supplied_sign_is_driven_exactly_as_supplied(ho):
    """The declared path re-orients its axis so a positive rotation
    closes. An override must NOT: re-deriving the sense would silently
    turn the rig about the axis the caller did not ask for, and the
    prediction is about a signed direction."""
    override = ho.HingeOverride("Left", "Thumb", PINCH_OPTIMAL["Left"], "z17")
    bend = ho.bend_record(override, ORTHONORMAL, _chain())
    assert tuple(bend["axis_world"]) == pytest.approx(
        ho.to_armature(PINCH_OPTIMAL["Left"], ORTHONORMAL), abs=1e-12)
    flipped = ho.HingeOverride(
        "Left", "Thumb",
        tuple(-c for c in PINCH_OPTIMAL["Left"]), "z17 reversed")
    other = ho.bend_record(flipped, ORTHONORMAL, _chain())
    assert fr.angle_between_deg(bend["axis_world"],
                                other["axis_world"]) > 179.999


def test_the_reported_cardinal_is_a_report_and_not_the_thing_driven(ho):
    override = ho.HingeOverride("Left", "Thumb", PINCH_OPTIMAL["Left"], "z17")
    bend = ho.bend_record(override, ORTHONORMAL, _chain())
    assert bend["axis"] in ("X", "Y", "Z")
    assert bend["sign"] in (1.0, -1.0)
    assert bend["cardinal_error_deg"] > 0.0, (
        "a free axis that reports zero cardinal error is a cardinal, and "
        "this one is 33.734 degrees off the declared hinge")


# ---------------------------------------------------------------------
# 6. `accept` — the boundary that makes it impossible by accident
# ---------------------------------------------------------------------

@pytest.mark.parametrize("bend", [
    None,
    {},
    [],
    "Left:Thumb=1,0,0",
    {"axis": "Z", "sign": -1.0, "source": "contract:opposition_axis",
     "basis": "tip-to-target", "axis_local": {"P": (0.0, 0.0, 1.0)}},
    {"basis": "override:palm-frame"},
    {"basis": "override:palm-frame",
     "override": {"is_override": True, "contract_measurement": True,
                  "side": "Left", "digit": "Thumb"}},
])
def test_accept_refuses_anything_that_does_not_identify_itself(ho, bend):
    """THE GUARD THAT STOPS THE OVERRIDE BECOMING THE DEFAULT. A measured
    bend handed to the override parameter — by a mistyped keyword, by a
    refactor, by a future caller — is refused, not obeyed."""
    with pytest.raises(ho.HingeOverrideError):
        ho.accept(bend, "Left", "Thumb")


def test_accept_refuses_an_override_built_for_the_other_hand(ho):
    """The pseudo-vector trap, mechanically. A Left axis driven on the
    Right hand is the exact defect this campaign already shipped once on
    eyelids."""
    override = ho.HingeOverride("Left", "Thumb", PINCH_OPTIMAL["Left"], "z17")
    bend = ho.bend_record(override, ORTHONORMAL, _chain())
    with pytest.raises(ho.HingeOverrideError, match="pseudo-vector"):
        ho.accept(bend, "Right", "Thumb")
    with pytest.raises(ho.HingeOverrideError):
        ho.accept(bend, "Left", "Index")
    assert ho.accept(bend, "Left", "Thumb") is bend


def test_bend_record_refuses_something_that_is_not_an_override(ho):
    with pytest.raises(ho.HingeOverrideError, match="HingeOverride"):
        ho.bend_record({"side": "Left"}, ORTHONORMAL, _chain())


# ---------------------------------------------------------------------
# 7. An override does not leak into a run that did not ask for one
# ---------------------------------------------------------------------

def test_an_unoverridden_run_is_stamped_as_a_contract_measurement(ho):
    summary = ho.summarise({})
    assert summary["measurement_class"] == ho.CONTRACT_MEASUREMENT
    assert summary["hinge_override_count"] == 0
    assert summary["hinge_overrides"] == []
    assert "no hinge override was supplied" in summary["hinge_override_note"]


def test_an_overridden_run_is_stamped_so_no_reader_can_miss_it(ho):
    overrides = ho.parse_all(["Left:Thumb=0.619696,-0.043028,-0.783661"],
                             "z17-axis-objective pinch-optimal")
    summary = ho.summarise(overrides)
    assert summary["measurement_class"] == ho.OVERRIDDEN_MEASUREMENT
    assert "NOT-A-CONTRACT" in summary["measurement_class"]
    assert summary["hinge_override_count"] == 1
    assert summary["hinge_overrides"][0]["provenance"] == (
        "z17-axis-objective pinch-optimal")


def test_the_measure_bend_toward_parameter_is_keyword_only_and_defaults_off():
    """LEAK CONTROL, at the one place the driver is chosen. The parameter
    must be keyword-only with a None default, so no existing positional
    caller can reach it and no future one can reach it by accident."""
    tree = ast.parse(_hand_sweep_source())
    func = _function(tree, "measure_bend_toward")
    names = [a.arg for a in func.args.args]
    assert "hinge_override" not in names, (
        "hinge_override is positional; a caller could supply it by "
        "accident")
    kwonly = [a.arg for a in func.args.kwonlyargs]
    assert kwonly == ["hinge_override"]
    default = func.args.kw_defaults[0]
    assert isinstance(default, ast.Constant) and default.value is None


def test_the_override_guard_runs_before_the_contract_is_consulted():
    """And returns. If the contract were consulted first, an override
    could be silently outranked by a declaration — and if the guard did
    not return, both would be evaluated and the report would name one
    axis while the driver turned about the other."""
    tree = ast.parse(_hand_sweep_source())
    func = _function(tree, "measure_bend_toward")
    body = [n for n in func.body if not (isinstance(n, ast.Expr)
                                         and isinstance(n.value, ast.Constant))]
    guard = body[0]
    assert isinstance(guard, ast.If), "the override guard is not first"
    assert isinstance(guard.test, ast.Compare)
    assert isinstance(guard.test.left, ast.Name)
    assert guard.test.left.id == "hinge_override"
    assert isinstance(guard.test.ops[0], ast.IsNot)
    returns = [n for n in guard.body if isinstance(n, ast.Return)]
    assert len(returns) == 1
    call = returns[0].value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Attribute)
    assert call.func.attr == "accept"


def _hand_sweep_source() -> str:
    """`hand_sweep.py` WITH this lane's hunk, from wherever it is.

    If the Lead has applied the proposal the repo file already carries
    it. If not, the patch script — itself a carried payload — is applied
    to a copy of the base file, which is a real end-to-end check that the
    hunk still applies to the tree it is going to be applied to.
    """
    applied = _read(_applied(HAND_SWEEP))
    if "hingeoverride.accept" in applied:
        return applied
    proposed = _proposed(HAND_SWEEP)
    if proposed.exists():
        return _read(proposed)
    return _apply_patch_script(applied)


def _apply_patch_script(base: str) -> str:
    """Run the carried patch script's substitutions against `base`.

    The script's anchors and replacements are read out of the script
    itself, so this cannot drift from what the Lead runs.
    """
    script = source(HAND_SWEEP_PATCH)
    namespace = {"__name__": "z18_patch", "Path": Path,
                 "hashlib": hashlib, "sys": sys}
    exec(compile(script, "patch_hand_sweep.py", "exec"), namespace)
    blob = base.encode("utf-8")
    for old, new, what in (
            (namespace["IMPORT_ANCHOR"], namespace["IMPORT_NEW"], "import"),
            (namespace["SIG_ANCHOR"], namespace["SIG_NEW"], "signature"),
            (namespace["DOC_ANCHOR"], namespace["DOC_NEW"], "docstring"),
            (namespace["BODY_ANCHOR"], namespace["BODY_NEW"], "body")):
        assert blob.count(old) == 1, (
            f"the {what} anchor no longer matches hand_sweep.py exactly "
            "once; the proposal has to be re-cut against this tree")
        blob = blob.replace(old, new, 1)
    return blob.decode("utf-8")


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"no function named {name}")


# ---------------------------------------------------------------------
# 8. The probe's own refusals, executed without Blender
# ---------------------------------------------------------------------

def _probe_tree():
    return ast.parse(source(PROBE))


def _exec_function(tree, name, namespace):
    """Compile ONE top-level function out of proposed source and run it.

    The probe imports `bpy` at module scope, so it cannot be imported on
    the host. A single function can still be compiled from the real AST
    and executed, which is the difference between asserting that a
    refusal is written and demonstrating that it fires.
    """
    func = _function(tree, name)
    module = ast.Module(body=[func], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "proposed_probe.py", "exec"), namespace)
    return namespace[name]


def test_an_overridden_run_refuses_to_be_written_where_a_fixture_lives(
        tmp_path):
    """A file produced by driving a typed-in hinge must never be able to
    land where `thumbsolve` reads its frozen truth. The stamp inside the
    JSON needs a reader; this refusal does not."""
    namespace = {"Path": Path, "SystemExit": SystemExit}
    refuse = _exec_function(_probe_tree(), "_refuse_fixture_write", namespace)
    fixtures = tmp_path / "tests" / "fixtures" / "motion" / "out.json"
    with pytest.raises(SystemExit) as excinfo:
        refuse(fixtures, {("Left", "Thumb"): object()})
    assert "REFUSED" in str(excinfo.value)
    # ... and it does not fire on a run that overrode nothing, which is
    # the leak direction: an unoverridden probe must keep writing the
    # fixture it has always written.
    assert refuse(fixtures, {}) is None
    assert refuse(tmp_path / "evidence" / "out.json",
                  {("Left", "Thumb"): object()}) is None


def _probe_parser():
    """Rebuild the probe's argparse from its own AST.

    Only the `ap.add_argument(...)` calls inside `main` are executed, so
    the flags, their defaults and their `action` come from the proposed
    bytes rather than from a copy of them in this file.
    """
    main = _function(_probe_tree(), "main")
    parser = argparse.ArgumentParser()
    found = 0
    for node in ast.walk(main):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "add_argument"
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == "ap"):
            call = ast.Expression(body=node.value)
            ast.fix_missing_locations(call)
            eval(compile(call, "probe_args.py", "eval"), {"ap": parser})
            found += 1
    assert found >= 5, f"only {found} probe arguments were rebuilt"
    return parser


BASE_ARGV = ["--blend", "f2-tight.blend", "--out", "out.json"]


def test_the_probe_defaults_to_no_override_at_all():
    args = _probe_parser().parse_args(BASE_ARGV)
    assert args.hinge_override == []
    assert args.hinge_override_source is None


def test_the_probe_takes_one_override_per_side():
    args = _probe_parser().parse_args(BASE_ARGV + [
        "--hinge-override", "Left:Thumb=0.619696,-0.043028,-0.783661",
        "--hinge-override", "Right:Thumb=-0.619696,-0.043028,0.783661",
        "--hinge-override-source", "z17-axis-objective pinch-optimal"])
    assert len(args.hinge_override) == 2
    assert args.hinge_override_source == "z17-axis-objective pinch-optimal"


@pytest.mark.parametrize("argv,expected", [
    (["--hinge-override", "Left:Thumb=1,0,0"], "requires"),
    (["--hinge-override-source", "somewhere"], "no --hinge-override"),
])
def test_an_override_without_its_provenance_is_refused_by_the_probe(
        argv, expected):
    """Executed, not asserted about. The two guards are lifted out of the
    proposed `main` and run against the rebuilt parser, so a guard that
    was written but wired to the wrong condition fails here."""
    args = _probe_parser().parse_args(BASE_ARGV + argv)
    guards = _probe_guards()
    with pytest.raises(SystemExit) as excinfo:
        exec(guards, {"args": args, "SystemExit": SystemExit})
    assert "REFUSED" in str(excinfo.value)
    assert expected in str(excinfo.value)


def test_the_two_guards_pass_a_run_that_supplies_both():
    args = _probe_parser().parse_args(BASE_ARGV + [
        "--hinge-override", "Left:Thumb=0.619696,-0.043028,-0.783661",
        "--hinge-override-source", "z17"])
    exec(_probe_guards(), {"args": args, "SystemExit": SystemExit})
    args = _probe_parser().parse_args(BASE_ARGV)
    exec(_probe_guards(), {"args": args, "SystemExit": SystemExit})


def _probe_guards():
    """The `raise SystemExit` guards in `main` that only read `args`."""
    main = _function(_probe_tree(), "main")
    wanted = []
    for node in main.body:
        if not isinstance(node, ast.If):
            continue
        names = {n.attr for n in ast.walk(node)
                 if isinstance(n, ast.Attribute)}
        raises = [n for n in ast.walk(node) if isinstance(n, ast.Raise)]
        if raises and names <= {"hinge_override", "hinge_override_source"}:
            wanted.append(node)
    assert len(wanted) == 2, (
        f"expected two argv-only guards in the probe, found {len(wanted)}")
    module = ast.Module(body=wanted, type_ignores=[])
    ast.fix_missing_locations(module)
    return compile(module, "probe_guards.py", "exec")


def test_the_probe_names_the_override_in_its_own_output():
    """SELF-IDENTIFYING. `measurement_class` is written at the top of the
    report and beside every side, and the override block travels with the
    bend record — so a reader who opens the file anywhere sees it."""
    text = source(PROBE)
    assert "hingeoverride.summarise(overrides)" in text
    assert '"measurement_class"' in text
    assert "OVERRIDDEN_MEASUREMENT" in text
    tree = _probe_tree()
    assert any(isinstance(n, ast.keyword) and n.arg == "hinge_override"
               for n in ast.walk(tree)), (
        "the probe never passes hinge_override to measure_bend_toward")


class _Anatomy:
    """The smallest anatomy the probe's validation loop reads.

    IT DECLARES A THIRD SIDE ON PURPOSE. The probe's own side loop is a
    hardcoded pair, and the defect this guards is an override naming a
    side the CONTRACT knows about that the loop never visits: it would
    pass a contract-only check and then be silently ignored, producing a
    report indistinguishable from an unoverridden one. With a stub whose
    sides match the loop exactly, a contract-only check and the real one
    are the same check and the test proves nothing.
    """

    sides = ("Left", "Right", "Middle")

    @staticmethod
    def digits_on(side):
        return ("Thumb", "Index", "Middle", "Little")


def _probe_side_guard():
    """`sides = (...)` plus the validation loop, out of the proposed AST.

    Compiled together on purpose: the fix this covers was that the loop
    checked the CONTRACT's sides while the loop below it iterated a
    hardcoded pair, so a side the contract knew about could pass
    validation and then never be visited. Splitting them here would test
    the two halves and not the thing that binds them.
    """
    main = _function(_probe_tree(), "main")
    wanted = []
    for node in main.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "sides"):
            wanted.append(node)
        elif (isinstance(node, ast.For) and wanted
              and any(isinstance(n, ast.Raise) for n in ast.walk(node))):
            wanted.append(node)
            break
    assert len(wanted) == 2, (
        "the probe no longer names its sides once and validates against "
        f"them; found {len(wanted)} of the two nodes")
    module = ast.Module(body=wanted, type_ignores=[])
    ast.fix_missing_locations(module)
    return compile(module, "probe_sides.py", "exec")


@pytest.mark.parametrize("key", [("Middle", "Thumb"), ("left", "Thumb"),
                                 ("Left", "Ring"), ("Left", "Tail")])
def test_an_override_naming_something_the_rig_has_not_got_is_refused(key):
    """A typo that is silently ignored produces a report indistinguishable
    from an unoverridden one, which is exactly what the stamps exist to
    prevent. So it refuses instead."""
    namespace = {"overrides": {key: object()}, "anatomy": _Anatomy,
                 "SystemExit": SystemExit}
    with pytest.raises(SystemExit) as excinfo:
        exec(_probe_side_guard(), namespace)
    assert "REFUSED" in str(excinfo.value)


def test_the_side_guard_passes_the_two_sides_the_probe_measures():
    namespace = {"overrides": {("Left", "Thumb"): object(),
                               ("Right", "Thumb"): object()},
                 "anatomy": _Anatomy, "SystemExit": SystemExit}
    exec(_probe_side_guard(), namespace)
    assert namespace["sides"] == ("Left", "Right")


def test_the_probes_own_lookup_returns_None_when_nothing_was_overridden():
    """THE LEAK DIRECTION INSIDE THE PROBE. `override_bend` is a closure
    over the side loop and cannot be imported without `bpy`, so it is
    compiled out of the proposed AST and run against a stub anatomy: with
    an empty override map it must return None for every digit, which is
    what makes `hinge_override=override_bend("Thumb")` the unchanged path.
    """
    main = _function(_probe_tree(), "main")
    closure = _function(main, "override_bend")
    module = ast.Module(body=[closure], type_ignores=[])
    ast.fix_missing_locations(module)

    calls = []

    class _Hs:
        @staticmethod
        def _digit_rest(anatomy, armature, side, digit):
            calls.append(("_digit_rest", side, digit))
            return object()

    class _Ho:
        @staticmethod
        def bend_record(override, frame, chain):
            calls.append(("bend_record",))
            return {"built": True}

    namespace = {"overrides": {}, "side": "Left", "frame": ORTHONORMAL,
                 "anatomy": None, "armature": None, "hs": _Hs,
                 "hingeoverride": _Ho, "SystemExit": SystemExit}
    exec(compile(module, "proposed_probe.py", "exec"), namespace)
    override_bend = namespace["override_bend"]

    for digit in ("Thumb", "Index", "Middle", "Little"):
        assert override_bend(digit) is None, digit
    assert calls == [], (
        "an un-overridden run touched the override machinery: " + repr(calls))

    # ... and with one supplied for THIS side it does build a record, so
    # the None above is a lookup miss and not a dead branch.
    namespace["overrides"] = {("Left", "Thumb"): object()}
    assert override_bend("Thumb") == {"built": True}
    assert override_bend("Index") is None
    assert calls == [("_digit_rest", "Left", "Thumb"), ("bend_record",)]


def test_the_probes_lookup_is_keyed_on_the_side_it_is_measuring():
    """A Right-hand override must not be picked up while the Left hand is
    being measured. The key is the pair, and this is the cheapest place
    that mistake could have hidden."""
    main = _function(_probe_tree(), "main")
    closure = _function(main, "override_bend")
    module = ast.Module(body=[closure], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"overrides": {("Right", "Thumb"): object()},
                 "side": "Left", "frame": ORTHONORMAL, "anatomy": None,
                 "armature": None, "hs": None, "hingeoverride": None,
                 "SystemExit": SystemExit}
    exec(compile(module, "proposed_probe.py", "exec"), namespace)
    assert namespace["override_bend"]("Thumb") is None


def test_the_probe_writes_the_gap_the_prediction_is_about():
    """The prediction names `thumb_pinch_gap_mm`, and this probe used to
    write that quantity only as `pinch_miss_palm_mm[Index]["mm"]`. A
    reader comparing 46.13 against the report had to already know they
    were the same number."""
    text = source(PROBE)
    assert '"thumb_pinch_gap_mm"' in text
    assert '"thumb_pinch_gap_mm_definition"' in text


def test_the_probe_never_edits_the_anatomy_contract():
    """The override is on the PROBE path. If it ever reaches the
    contract, the derivation the contract declares stops being what the
    rig is driven by, which is the whole thing this lane must not do."""
    text = source(PROBE) + source(HINGEOVERRIDE)
    assert "contracts/anatomy" not in text
    for banned in ("open(", "write_text", "write_bytes"):
        assert banned not in source(HINGEOVERRIDE), (
            f"the pure override module performs I/O ({banned})")
