"""ZH7 -- what the H-stage plan for a FIVE-digit hand has to survive.

Every assertion here is a NEGATIVE FIXTURE in the sense
`tests/unit/supervisor/test_record_is_not_live_state.py` means it: a
piece of code or a committed record that WOULD silently produce a
four-digit result on a five-digit hand, pinned so that it cannot do so
unnoticed. A positive test -- "the four-digit path still works" --
passes just as happily against every one of these.

Gary approved a FIVE-DIGIT hand on 2026-09-08 (chronicle seq 432,
`approval:zyvrax-five-digit-hand-direction`) and set the requirement
separately (seq 433, `requirement:zyvrax-digit-count-five`,
`required_value` 5, `previous_value` 4, scope LORD ZYVRAX ONLY).
`contracts/hands/lord-zyvrax.json#/digit_count` is still 4 and that is
correct -- the coverage row records `current_value` 4 deliberately, and
zh5 owns the ordered contract edit. NOTHING HERE EDITS A CONTRACT and
nothing here asserts a digit count for Kairo or Gumbo, whose product
decision is still four.

Nothing in this module opens Blender, and nothing needs to: every
subject is either pure numpy, a module-level literal reachable by AST,
or a committed JSON.

WHAT IS DELIBERATELY NOT ASSERTED. The thumb election in
`lb_rig.landmarks.name_digits` fits its "line the other bases lie
along" through ALL the bases including the thumb's, so a fifth base
changes the fitted line. Whether that flips the election on Zyvrax is a
property of Zyvrax's measured MCP arc, which no host lane can read, so
it is reported as a risk in ZH7-HSTAGE-PLAN-REPORT.md and is NOT
asserted here. A synthetic hand mis-elects at four digits too, which is
evidence about the fixture and not about the rig.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
BLENDER_SCRIPTS = REPO_ROOT / "blender_scripts"
if str(BLENDER_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BLENDER_SCRIPTS))

from blender_scripts.authoring.lb_retopo import common as retopo_common
from blender_scripts.authoring.lb_rig import landmarks as rig_landmarks


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

def module_constants(relative_path):
    """Module-level literals, read WITHOUT importing.

    `lb_rig/g2_weights.py` and several others `import bpy` at module
    scope, so they cannot be imported on the host. Their gates are
    plain literals and the AST is the honest way to read them: it is
    the same bytes the pinned Blender will execute.
    """
    tree = ast.parse((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            out[target.id] = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError):
            continue
    return out


G2 = module_constants("blender_scripts/authoring/lb_rig/g2_weights.py")


def g2_gate_for(bone_name):
    """`g2_weights.gate_for`, reproduced from the literals it reads.

    Substring match against GATES' keys, first hit wins, `None` when
    nothing matches -- and `allowed_mask` turns a `None` into "may
    influence anything", which the module documents as the spine and
    torso case.
    """
    for key, regions in G2["GATES"].items():
        if key in bone_name:
            return regions
    return None


def digit(base, length_m=0.055):
    """One row in the shape `lb_rig.landmarks.digits()` returns."""
    base = np.asarray(base, dtype=float)
    return {
        "base": base,
        "tip_on_axis": base.copy(),
        "tip": base.copy(),
        "direction": np.array([1.0, 0.0, 0.0]),
        "length_m": length_m,
        "vertices": 200,
        "flood_fill_ok": True,
    }


# =====================================================================
# 1. THE DENSITY WARP -- RadialBump's two recorded failure modes,
#    restated at five-digit scale.
# =====================================================================

def test_the_gain_ceiling_is_a_property_of_support_alone_not_of_radius():
    """A tighter bump does NOT buy a bigger gain.

    `RadialBump.__init__` refuses `gain >= rmax / j` where
    `j = integral of exp(-(r/R)^2)` over `[0, rmax]`. For any support
    past about 3 the Gaussian has decayed, so `j -> R*sqrt(pi)/2` and
    the ceiling collapses to `support * 2/sqrt(pi)` with R cancelling
    out entirely.

    THE CONSEQUENCE FOR FIVE DIGITS. The only way to raise a digit
    bump's gain is to widen its support, and support is a MULTIPLIER on
    radius -- so more density per digit necessarily means a wider reach
    into the digit's neighbours. That trade is the whole H3 design
    problem and it is arithmetic, not tuning.
    """
    ceilings = []
    for radius in (0.070, 0.030, 0.015, 0.008, 0.004):
        lo, hi = 1.0, 60.0
        for _ in range(80):
            mid = (lo + hi) / 2.0
            try:
                retopo_common.RadialBump((0, 0, 0), radius, mid, 4.5)
            except (ValueError, ZeroDivisionError):
                hi = mid
            else:
                lo = mid
        ceilings.append(hi)

    assert max(ceilings) - min(ceilings) < 1e-9, ceilings
    assert ceilings[0] == pytest.approx(5.077706, abs=1e-5)
    assert ceilings[0] == pytest.approx(4.5 * 2.0 / np.sqrt(np.pi), rel=1e-6)


def test_the_committed_hand_bump_is_not_compact_at_hand_scale():
    """`support` is a multiplier, so "compactly supported" is relative.

    `s1_scaffold.py:138` is the whole hand allocation:
    `RadialBump(hand_centroid, radius=0.070, gain=3.0, support=4.5)`.
    Its identity-beyond radius is `0.070 * 4.5 = 315 mm` on a hand
    whose own Hand bone is 122.998 mm (`docs/r14/ZYVRAX-HAND-PIPELINE.md`
    H10, independent sheet/rig agreement to 0.1 mm).

    So the bump that exists to concentrate quads ON the hand is still
    the identity nowhere nearer than two and a half hand-lengths away,
    and everything it inflates inside that ball competes for the same
    fixed QuadriFlow face budget. This is the SAME mechanism as the
    recorded 3.02 -> 23.01 m^2 failure, at a smaller radius.
    """
    constants = module_constants(
        "blender_scripts/authoring/lb_retopo/s1_scaffold.py")
    assert constants["DEFAULT_TARGET_QUADS"] == 29000

    bump = retopo_common.RadialBump((0, 0, 0), radius=0.070, gain=3.0,
                                    support=4.5)
    described = bump.describe()
    assert described["identity_beyond_m"] == pytest.approx(0.315, abs=1e-9)

    hand_bone_mm = 122.998
    assert described["identity_beyond_m"] * 1000.0 > 2.5 * hand_bone_mm


def test_resolve_bumps_displacement_measures_how_much_earlier_bumps_inflated():
    """The resolved centre is the diagnostic H3 has to report.

    `common.resolve_bumps` moves each centre FORWARD through the bumps
    applied before it, because specifying centres in the original frame
    "fired the hand bump into empty space roughly half a metre from the
    hand it was meant to refine". That is the right fix and it is not
    the end of the problem: the SIZE of the move is a direct readout of
    how far the earlier bumps pushed the thing this bump names.

    Seven mutually overlapping bumps -- palm, thenar and five digits --
    move the "Little" centre 117.257 mm, which is 0.953 of the whole
    hand's own 122.998 mm Hand bone. (An earlier draft of this fixture
    asserted "more than a hand length" and was wrong by 5.7 mm; the
    measured figure is what is pinned.) The displacement is not a defect
    in `resolve_bumps`; it is the evidence that the composition inflated
    the hand that much, and a five-digit H3 that does not report it is
    reporting a bump by the name of a thing it is no longer near.

    The geometry here is a PLAUSIBLE five-digit MCP arc, not a Zyvrax
    measurement -- no host lane can measure Zyvrax's. It demonstrates
    the mechanism and its order of magnitude, and the assertion is a
    loose one for that reason.
    """
    step = 0.074943 / 4.0          # measured MCP spread over FOUR gaps
    palm = np.zeros(3)
    layout = [
        ("palm", palm, 0.0300),
        ("thenar", palm + np.array([-0.018, -0.020, -0.010]), 0.0180),
        ("Thumb", palm + np.array([-0.030, -0.030, -0.020]), 0.0280),
        ("Index", palm + np.array([0.040, 0.0 * step, 0.0]), 0.0193),
        ("Middle", palm + np.array([0.048, 1.0 * step, 0.0]), 0.0261),
        ("Ring", palm + np.array([0.044, 2.0 * step, 0.0]), 0.0235),
        ("Little", palm + np.array([0.038, 3.0 * step, 0.0]), 0.0223),
    ]
    raw = [retopo_common.RadialBump(c, r, 4.0, 4.5) for _, c, r in layout]
    resolved = retopo_common.resolve_bumps(raw)

    moves = {name: float(np.linalg.norm(after.centre - before.centre)) * 1000.0
             for (name, _, _), before, after in zip(layout, raw, resolved)}

    hand_bone_mm = 122.998
    assert moves["palm"] == pytest.approx(0.0, abs=1e-9)
    assert moves["Little"] == pytest.approx(117.2568, rel=1e-5), moves
    assert moves["Little"] / hand_bone_mm > 0.9, moves
    # every bump after the first is displaced by its predecessors
    assert min(v for k, v in moves.items() if k != "palm") > 50.0, moves


def test_the_gain_ceiling_guard_is_one_ulp_short_of_its_own_singularity():
    """`gain >= limit` raises ValueError; `gain*j == rmax` divides by zero.

    `limit` is `rmax / j` and the amplitude is
    `rmax * (gain - 1) / (rmax - gain * j)`. A gain that passes
    `gain < limit` can still round `gain * j` up to exactly `rmax`, and
    then the guard has already let it through. The failure is a
    ZeroDivisionError instead of the module's own explanatory
    ValueError.

    It is a sub-ULP hole and it matters here for one reason: H3's whole
    direction of travel is HIGHER gains on digit-sized bumps, so a
    five-digit allocation search is exactly the caller that will sit on
    the ceiling. Found by a bisection looking for the ceiling -- which
    is what such a search IS. Reported, not repaired: `lb_retopo/` is
    not this lane's to edit, and the repair is one line the Lead should
    make (`rmax - gain*j <= 0` beside the existing guard).

    The witness is exact and reproducible, not sampled.
    """
    radius, support = 0.015, 3.0
    witness_gain = 3.3852122824348037

    rmax = radius * support
    grid = np.linspace(0.0, rmax, retopo_common.RadialBump.SAMPLES)
    kernel = np.exp(-(grid / radius) ** 2)
    step = grid[1] - grid[0]
    integral = float(np.sum((kernel[1:] + kernel[:-1]) * 0.5 * step))
    limit = rmax / integral

    # the module's own guard passes this gain ...
    assert witness_gain < limit
    # ... and the expression it then evaluates divides by zero.
    assert rmax - witness_gain * integral == 0.0

    with pytest.raises(ZeroDivisionError):
        retopo_common.RadialBump((0, 0, 0), radius, witness_gain, support)


# =====================================================================
# 2. FIVE DIGITS PROVED, NOT ASSUMED -- the counting instrument and the
#    naming step that follows it.
# =====================================================================

def test_the_contour_counter_is_the_instrument_and_the_blob_counter_is_not():
    """`cross_section_contours` counts loops, not blobs.

    Two contours must be TWO on a plane cut, whatever grid a blob
    counter would have used. This is the property the docstring's
    recorded failure is about: at a 4 mm cell a grid bridged the
    master's 2-3 mm inter-digit gaps and reported ONE finger, and found
    gaps inside a single sparse finger and reported EIGHT.
    """
    from blender_scripts.authoring.lb_retopo import anatomy

    def tube(offset_y, radius=0.0075, rings=12, segments=16):
        points, triangles = [], []
        for ring in range(rings):
            z = -0.02 + 0.04 * ring / (rings - 1)
            for seg in range(segments):
                angle = 2.0 * np.pi * seg / segments
                points.append([radius * np.cos(angle),
                               offset_y + radius * np.sin(angle), z])
        for ring in range(rings - 1):
            for seg in range(segments):
                a = ring * segments + seg
                b = ring * segments + (seg + 1) % segments
                triangles.append([a, b, a + segments])
                triangles.append([b, b + segments, a + segments])
        return np.array(points), np.array(triangles)

    # 3 mm apart: closer than the 4 mm cell that fused the master.
    left_p, left_t = tube(0.0)
    right_p, right_t = tube(0.0180)
    points = np.vstack([left_p, right_p])
    triangles = np.vstack([left_t, right_t + len(left_p)])

    contours, crossed = anatomy.cross_section_contours(
        points, triangles, (0.0, 0.0, 0.0), np.array([0.0, 0.0, 1.0]))
    assert contours == 2, (contours, crossed)
    assert crossed > 0


@pytest.mark.record_not_live
def test_name_digits_returns_four_slots_for_any_five_digit_hand():
    """`rest[:3]` DISCARDS a real digit, silently, on every input.

    `lb_rig.landmarks.name_digits` builds
    `slots = ["Index", "Middle", "Little"]` and then iterates
    `rest[:3]`. `digits()` already returns `found[:5]`, so on a
    five-digit hand the naming step is handed five and returns four:
    no exception, no count in the meta, nothing to read afterwards
    that says one was dropped.

    This is unconditional -- it does not depend on which base the thumb
    heuristic elects, on the spacing, or on the lengths. Six randomised
    five-digit layouts are checked so that a reader cannot dismiss it
    as a property of one fixture.
    """
    rng = np.random.default_rng(20260908)
    for _ in range(6):
        bases = [(0.0, 0.020 * i + rng.normal(0.0, 0.001),
                  rng.normal(0.0, 0.001)) for i in range(4)]
        bases.append((-0.030 + rng.normal(0.0, 0.002), -0.025, -0.020))
        found = [digit(b, 0.05 + 0.01 * rng.random()) for b in bases]

        named, meta = rig_landmarks.name_digits(found, "Left")

        assert len(found) == 5
        assert len(named) == 4
        assert sorted(r["slot"] for r in named) == [
            "Index", "Little", "Middle", "Thumb"]
        assert "dropped" not in meta and "digits_named" not in meta


@pytest.mark.record_not_live
def test_the_naming_meta_states_three_non_thumb_digits_as_present_tense_fact():
    """A fixed sentence that becomes FALSE on the rebuilt hand.

    `name_digits` writes `unmapped_unity_slot: "Ring"` and
    `why_ring_is_empty: "this hand has three non-thumb digits ..."`
    unconditionally -- it is a literal in the return, not a derivation
    from `len(found)`. Fed five digits it still says three, so the
    record would assert the four-digit premise ON the five-digit hand
    that refutes it. That is the `record_not_live` class exactly.
    """
    found = [digit((0.0, 0.020 * i, 0.0)) for i in range(4)]
    found.append(digit((-0.030, -0.025, -0.020), 0.06))

    _, meta = rig_landmarks.name_digits(found, "Left")

    assert meta["unmapped_unity_slot"] == "Ring"
    assert "three non-thumb digits" in meta["why_ring_is_empty"]


def test_the_digit_discovery_cap_is_exactly_five_with_no_headroom():
    """`digits()` ends `return found[:5], {...}`.

    On a four-digit hand that cap was one spare slot; on a five-digit
    hand it is an exact fit. The sweep's own docstring records the
    right hand showing "one isolated cut with five tubes between runs
    of three and four", suppressed by the persistence rule -- so a
    transient sliver at five is a thing this mesh has actually
    produced. The persistence rule is what must carry the load, and
    H2's acceptance is that FIVE PERSISTS over a run of adjacent cuts,
    never that five appeared.
    """
    source = (REPO_ROOT / "blender_scripts/authoring/lb_rig/landmarks.py"
              ).read_text(encoding="utf-8")
    assert "return found[:5], {" in source

    defaults = {}
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "digits":
            names = [a.arg for a in node.args.kwonlyargs]
            values = [ast.literal_eval(d) for d in node.args.kw_defaults]
            defaults = dict(zip(names, values))
    assert defaults["lo_frac"] == 0.45
    assert defaults["hi_frac"] == 0.95
    assert defaults["steps"] == 34
    assert defaults["min_contour_verts"] == 6


# =====================================================================
# 3. RIG FIT AND THE ring_* ROWS -- the positive control, so the plan
#    does not propose rebuilding something that already works.
# =====================================================================

def test_the_v2_landmark_artifact_carries_a_complete_ring_row_set():
    """All eight `ring_*` sets are committed and non-empty.

    `docs/r14/ZYVRAX-HAND-PIPELINE.md` H2 names this file as the design
    template for a Zyvrax hand landmark artifact. It is already
    five-digit; nothing has to be invented to carry Ring through it.
    """
    path = (REPO_ROOT
            / "blender_scripts/builder/v2/data/production_base/landmarks.json")
    sets = json.loads(path.read_text(encoding="utf-8"))["sets"]

    expected = {f"ring_{joint}.{side}"
                for joint in ("mcp", "pip", "dip", "tip")
                for side in ("L", "R")}
    assert expected <= set(sets)
    for name in sorted(expected):
        assert len(sets[name]) >= 5, name
    for joint in ("mcp", "pip", "dip", "tip"):
        assert len(sets[f"ring_{joint}.L"]) == len(sets[f"ring_{joint}.R"])


def test_skeleton_fit_already_knows_how_to_place_a_ring_bone():
    """`_DIGIT_BY_BONE` carries the Ring row, as a LOOKUP only.

    The fit iterates the contract's digit list and reads the landmark
    token out of this table, so the row cannot mint a bone by itself --
    which is exactly what makes keeping it safe. H10 is therefore a
    PORT with no Ring work in it, and the plan says so rather than
    budgeting for a rewrite.
    """
    from builder.v2 import skeleton_fit

    assert skeleton_fit._DIGIT_BY_BONE["Ring"] == "ring"
    assert skeleton_fit.SKELETON_FIT_VERSION == "skelfit-2.0.0"
    assert skeleton_fit.FINGER_PIP_FRACTION == 0.493
    assert skeleton_fit.FINGER_DIP_FRACTION == 0.803


# =====================================================================
# 4. THE WEIGHTING -- the head's two authored overrides, and the three
#    places a Ring bone falls straight through.
# =====================================================================

@pytest.mark.record_not_live
def test_a_ring_bone_escapes_both_of_g2s_weight_gates():
    """No `Ring` key in GATES and no `Ring` in DISTANCE_GATED.

    `gate_for` returns None for `LeftRingProximal`, and `allowed_mask`
    turns None into an all-true mask -- the module's own comment says
    that case "is the spine and the torso, which legitimately reach
    everywhere they are near". `distance_mask` returns None as well,
    because `DISTANCE_GATED` is the four-digit tuple, so the 14 mm
    floor that stops a finger reaching 120 mm does not apply either.

    A fifth digit skinned by `ARMATURE_AUTO` under this file would
    therefore be the ONLY digit in the hand with unrestricted
    whole-side influence. Every other digit is gated twice.
    """
    assert "Ring" not in G2["GATES"]
    assert "Ring" not in G2["DISTANCE_GATED"]
    assert G2["DISTANCE_GATED"] == ("Thumb", "Index", "Middle", "Little",
                                    "Toes")

    for bone in ("LeftRingProximal", "LeftRingIntermediate",
                 "RightRingDistal", "Ring1.L"):
        assert g2_gate_for(bone) is None, bone
        assert not any(key in bone for key in G2["DISTANCE_GATED"]), bone

    for bone in ("LeftThumbProximal", "LeftIndexProximal",
                 "LeftMiddleDistal", "RightLittleIntermediate"):
        assert g2_gate_for(bone) == ("hand_left", "hand_right"), bone
        assert any(key in bone for key in G2["DISTANCE_GATED"]), bone

    assert G2["DISTANCE_FLOOR"] == 0.014
    assert G2["DISTANCE_FACTOR"] == 1.0


def test_the_head_gate_vocabulary_cannot_name_one_digit():
    """Four identical entries: every digit may influence the whole hand.

    `GATES["Index"]` is `("hand_left", "hand_right")`, and so are
    Thumb's, Middle's and Little's. The region gate that exists to stop
    leakage cannot express "the index finger", because
    `lb_retopo/common.REGIONS` has no id finer than a whole hand. That
    is the hole H1's `lb_digit` attribute is for, and it is why the
    hand's analogue of `jaw_mask()` cannot be written until H1 lands.
    """
    per_digit = {name: G2["GATES"][name]
                 for name in ("Thumb", "Index", "Middle", "Little")}
    assert len(set(per_digit.values())) == 1
    assert set(per_digit.values()) == {("hand_left", "hand_right")}

    regions = module_constants(
        "blender_scripts/authoring/lb_retopo/common.py")["REGIONS"]
    hand_ids = {code: name for code, name in regions.items()
                if "hand" in name}
    assert set(hand_ids.values()) == {"hand_left", "hand_right"}
    for name in regions.values():
        assert "palm" not in name and "thumb" not in name and "web" not in name


def test_the_web_shaft_boundary_is_0_15_and_the_thumbs_zero_is_its_CMC():
    """Two precisions the web mask has to get right.

    The signed-along-the-digit convention is already computed by shipped
    code twice -- `c5_hand_repair._signed_fraction`, measured from the
    digit's PROXIMAL BONE HEAD over its full proximal-head to
    distal-tail span, and the `no_webbing` gate that scores the worst of
    them.

    1. The boundary is **0.15**, not 0: `no_webbing`'s limit and
       `c5_hand_repair.GAP_FRACTION_MIN` already agree on it, and a mask
       at zero would invent a third convention.
    2. Zero is the MCP for a FINGER and the **CMC for the THUMB**.
       skeleton_fit anchors `{prefix}1` at the MCP centroid for the
       fingers, but Thumb1 is the METACARPAL, head placed on the
       wrist->MCP ray at THUMB_CMC_FRACTION. A single fraction applied
       uniformly would classify most of the thenar as thumb web.
    """
    from builder.v2 import skeleton_fit
    from factory.motion import gates

    # c5_hand_repair imports bpy at module scope, so read the literal.
    c5 = module_constants(
        "blender_scripts/authoring/lb_correct/c5_hand_repair.py")
    assert c5["GAP_FRACTION_MIN"] == 0.15

    webbing = gates.GATE_LIBRARY["no_webbing"]
    assert webbing.limit == 0.15
    assert webbing.kind == "le"
    assert "negative is behind the finger root" in webbing.describe

    # the origin really is the proximal bone head, over the full chain
    source = (REPO_ROOT
              / "blender_scripts/authoring/lb_correct/c5_hand_repair.py"
              ).read_text(encoding="utf-8")
    assert "root = Vector(proximal.head_local)" in source
    assert "span = Vector(distal.tail_local) - root" in source
    assert "return (co - root).dot(direction) / length" in source

    # and the thumb's proximal head is NOT its MCP
    assert skeleton_fit.THUMB_CMC_FRACTION == 0.45
    thumb_source = (REPO_ROOT / "blender_scripts/builder/v2/skeleton_fit.py"
                    ).read_text(encoding="utf-8")
    assert 'left["Thumb1.L"] = {"head": cmc, "tail": mcp}' in thumb_source
    assert ('left[f"{bone_prefix}1.L"] = {"head": mcp, "tail": pip}'
            in thumb_source)


def test_rigid_is_object_granular_so_it_cannot_reach_a_nail():
    """The head's second authored override does NOT transfer.

    `RIGID` maps an OBJECT NAME to a bone; `g2_weights.main` looks the
    name up with `bpy.data.objects.get`, strips that object's vertex
    groups and parents the whole object to one bone. Eyes, teeth and
    tongue are separate objects, so that works.

    The approved five-digit design has "short dark tapered keratin
    nails" (`docs/r14/reference-proposals/hand-rebuild-pack-v1/
    prompts.md`) and they are part of the body shell, not objects. So
    the hand's RIGID analogue must be VERTEX-granular and must go
    through the weight matrix that `RIGID` deliberately bypasses. It is
    a different mechanism wearing the same name, and the plan says so.
    """
    source = (REPO_ROOT / "blender_scripts/authoring/lb_rig/g2_weights.py"
              ).read_text(encoding="utf-8")
    assert "for name, bone in RIGID.items():" in source
    assert "obj = bpy.data.objects.get(name)" in source
    assert "for group in list(obj.vertex_groups):" in source

    tree = ast.parse(source)
    rigid = next(node for node in tree.body
                 if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id == "RIGID")
    # Every key is `common.<OBJECT>` -- an attribute, never a bone name
    # and never a vertex index.
    assert all(isinstance(key, ast.Attribute) for key in rigid.value.keys)
    assert all(isinstance(value, ast.Constant) for value in rigid.value.values)


# =====================================================================
# 5. THE VOCABULARY AND THE DECIMATION BUDGET -- two more places five
#    digits do not fit yet.
# =====================================================================

@pytest.mark.record_not_live
def test_the_limb_region_vocabulary_has_no_word_for_a_ring_finger():
    """H1 tags vertices from `LimbRegion`, which cannot say `ring`.

    `factory/limbref/contracts.py` records the four-digit canon in a
    comment -- "A fifth digit is not a stylisation choice this package
    may express" -- and
    `tests/unit/limbref/test_contracts.py::test_the_digit_regions_are_four`
    pins it. Both were CORRECT when written and were superseded by
    chronicle seq 433, not by an error. This fixture asserts the
    superseded state so the ordering constraint is visible: H1 cannot
    produce a five-class `lb_digit` attribute until the vocabulary can
    name the fifth class.

    NOT REPAIRED HERE. `factory/limbref/` is outside this lane's owned
    paths, and DIGIT_REGIONS is read by Kairo's and Gumbo's coverage
    rows too.
    """
    from factory.limbref.contracts import DIGIT_REGIONS, LimbRegion

    assert not hasattr(LimbRegion, "RING")
    assert "ring" not in {member.value for member in LimbRegion}
    assert len(DIGIT_REGIONS) == 4


@pytest.mark.record_not_live
def test_quest_decimation_protects_four_digits_and_would_shave_the_fifth():
    """`PROTECT_DIGITS` is the four-digit tuple, by explicit comment.

    `digit_density` (`factory/motion/gates.py`) requires at least 40%
    of the master's vertices to survive on EVERY digit through both
    decimation passes; the published Good tier kept 17% and failed. A
    Ring finger carrying no protection weight is the one digit that
    would be decimated unprotected, so the gate would fail on Ring
    alone -- and the spike defect PROTECT_DIGITS was written to prevent
    would return, on the new finger.
    """
    from blender_scripts.authoring.lb_quest import common as quest_common

    assert quest_common.PROTECT_DIGITS == ("Thumb", "Index", "Middle",
                                           "Little")
    assert "Ring" not in quest_common.PROTECT_DIGITS
    assert quest_common.PROTECT_JOINTS == ("Proximal", "Intermediate",
                                           "Distal")


def test_skeleton2s_surviving_assert_orders_the_five_digit_edit():
    """The import lock is gone; a LITERAL-vs-LITERAL assert is not.

    `ZYVRAX-HAND-PIPELINE.md` says `skeleton2.FINGERS` is "locked to
    [the contract] at import by an `assert`". The contract-reading lock
    was removed at 8805509 -- but `skeleton2.py:163` still asserts
    `FINGERS == DIGITS_BY_AVATAR[DEFAULT_AVATAR]`. It touches no disk,
    so it constrains the ORDER of the five-digit edit rather than
    constraining imports:

      * the two literals must move together, or the import fails for
        Kairo and Gumbo as well;
      * `len(BONE_NAMES_V2) == 24 + len(FINGERS) * 3 * 2` makes the core
        24 + 5*3*2 = **54** bones at five digits, so BONE_NAMES_V2 and
        BONE_PARENTS_V2 must gain the six Ring entries in the SAME
        change.

    The second retires `docs/p0/WORKER-PROTOCOL-P0.md` section 8's
    standing instruction, FOR ZYVRAX ONLY -- "If a test asserts 54 bones
    or five digits, the test is the stale side". Kairo and Gumbo stay at
    48 and the protocol stays right for them.
    """
    from builder.v2 import skeleton2

    source = (REPO_ROOT / "blender_scripts/builder/v2/skeleton2.py"
              ).read_text(encoding="utf-8")
    before_digits_for = source.split("def digits_for")[0]

    assert "assert FINGERS == DIGITS_BY_AVATAR[DEFAULT_AVATAR]" in source
    assert "json.loads" not in before_digits_for
    assert "\nverify_every_avatar()" not in source
    assert ("assert len(BONE_NAMES_V2) == 24 + len(FINGERS) * 3 * 2"
            in source)

    # today, for every avatar
    assert len(skeleton2.FINGERS) == 4
    assert len(skeleton2.BONE_NAMES_V2) == 48
    # and the arithmetic the same assert produces at five
    assert 24 + 5 * 3 * 2 == 54


def test_the_unweighted_vertices_gate_now_exists_so_h11_must_not_rebuild_it():
    """`ZYVRAX-HAND-PIPELINE.md` H11 is STALE on this.

    It lists "A gate on `unweighted_vertices`. The fact is produced and
    nothing reads it" as something the hand must build. It was true when
    written and was closed: `factory/motion/rigweights.py` registers
    `no_unweighted_vertices`, and it is written against the fact's THREE
    producer spellings on purpose -- a gate wired to one spelling
    returns UNMEASURED, which is the trap the module exists to close.

    Pinned so the plan does not budget to build a third answer.
    """
    from factory.motion import rigweights

    gate = rigweights.BY_NAME["no_unweighted_vertices"]
    assert tuple(gate.needs) == ("rig_weights.unweighted_vertices",)
    assert gate.kind == "eq"
    assert gate.equals == 0
    assert "THREE producer spellings" in gate.describe

    spellings = rigweights.CONTROLS["no_unweighted_vertices"][
        "positive"]["records"][0]["unweighted"]
    assert set(spellings) == {"vertices_with_zero_influence",
                              "zero_influence_vertices",
                              "unweighted_vertices"}


def test_the_weight_field_bilateral_mirror_now_exists_too():
    """`ZYVRAX-HAND-PIPELINE.md`'s "build new" item 6 is STALE.

    It says a weight-field bilateral comparison "does not exist anywhere
    in this repository, for any region".
    `blender_scripts/authoring/motion/weight_mirror.py` is that
    instrument, promoted out of `clavicle_weights.py` to an arbitrary
    bone set.

    The property H11 must keep is its THIRD verdict: a weight
    disagreement measured across a large correspondence error is the
    mesh's own shape asymmetry, not a skinning defect, so samples
    outside the bound report UNPROVEN rather than PASS. A five-digit
    hand's web vertices are where correspondence is worst.
    """
    path = (REPO_ROOT
            / "blender_scripts/authoring/motion/weight_mirror.py")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "bilateral_weight_mirror" in text
    for verdict in ("PASS", "FAIL", "UNPROVEN"):
        assert verdict in text
    assert "correspondence" in text


def test_the_identity_contract_still_forbids_a_ring_vertex_group():
    """H11 cannot create `Ring1.L` until zh5's contract edit lands.

    `contracts/identity/lord-zyvrax.json` forbids Ring bones AND Ring
    vertex groups by regex, in both live naming conventions. That is an
    ORDERING constraint on the weighting stage, and the edit belongs to
    zh5 -- `contracts/` is forbidden to this lane. Asserted here so the
    ordering cannot be forgotten, not to argue the contract is wrong.
    """
    import re

    identity = json.loads(
        (REPO_ROOT / "contracts/identity/lord-zyvrax.json"
         ).read_text(encoding="utf-8"))
    pattern = r"(?<![A-Za-z])[Rr]ing(?![a-z])|(?<=[a-z])Ring(?![a-z])"

    forbidden = identity["forbidden"]
    assert pattern in forbidden["bone_patterns"]
    # THE ONE THAT BINDS H11: it is not only the bone that is forbidden.
    assert pattern in forbidden["vertex_group_patterns"]

    compiled = re.compile(pattern)
    assert compiled.search("Ring1.L")
    assert compiled.search("LeftRingProximal")
    # and it must not eat a legitimate bone
    for benign in ("Herring", "StringBone", "Bearing", "Earring",
                   "Ringmaster"):
        assert not compiled.search(benign), benign
