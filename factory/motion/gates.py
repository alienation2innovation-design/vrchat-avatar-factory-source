"""The gates the runtime failures turned into rules.

Gary wore a build that passed every check the factory had -- 49/49
humanoid bones, clean FBX round trip, Quest `Good`, no SDK alerts --
and reported short arms, a spike from the left hand and eyes that
looked wrong. Every one of those checks compared names, counts or
budgets. None of them measured the body.

So each defect that was actually found becomes a rule here, and each
rule carries the number the failing build measured, so that "this gate
works" is checkable rather than asserted.

WHAT CHANGED WHEN THIS BECAME FACTORY INFRASTRUCTURE

`factory.qa.zyvrax_gates` was one avatar's list. This module is the
LIBRARY, and which gates apply -- and at what thresholds -- is chosen
by a MOTION CONTRACT rather than by being present in a module-level
list. Three consequences, all of them the point:

  * a new archetype adds a contract, not a code branch;
  * a threshold can be tightened for one archetype without editing a
    gate every other archetype shares;
  * NOT_APPLICABLE becomes sayable. It is a distinct verdict from
    PASS and from UNMEASURED, it must be argued in the contract, and
    it is never inferred from a missing fact. Missing evidence is
    UNMEASURED, always, and UNMEASURED IS NEVER PASS.

The default limits below are byte-identical to the ones the Zyvrax
wave shipped, so the 26 original gates return the same verdicts on the
same facts. The tests assert exactly that.

PURE PYTHON ON PURPOSE. These take a dict of measured facts, not a
Blender object, so the unit suite can exercise every branch without
launching anything.
"""
from __future__ import annotations

#: The four verdicts. There is no fifth, and no two of them mean the
#: same thing. In particular a gate whose facts are absent is
#: UNMEASURED -- it is never quietly promoted to PASS, and it is never
#: quietly demoted to NOT_APPLICABLE either, because "we did not look"
#: and "it does not apply here" are different statements about an
#: avatar and only one of them is an argument.
PASS = "PASS"
FAIL = "FAIL"
UNMEASURED = "UNMEASURED"
NOT_APPLICABLE = "NOT_APPLICABLE"


def _get(facts, path, default=None):
    """Read a dotted path out of nested facts, tolerating gaps."""
    node = facts
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


class ThresholdError(ValueError):
    """A contract asked to override a threshold in a shape the gate
    cannot take. Refused loudly rather than silently ignored, because
    a threshold override that does nothing is a gate reading a limit
    nobody wrote."""


class Gate:
    """One rule, its threshold, and the build it is known to fail.

    `kind` is what makes a threshold overridable. A gate built as
    ``le``/``ge``/``between``/``eq`` can be rebuilt at a different
    limit by a motion contract; a ``custom`` gate carries its own
    closure and refuses an override, because a contract that thinks it
    moved a limit and did not is worse than a contract that could not.
    """

    #: Which threshold shape each kind accepts, for the error message.
    _SHAPES = {
        "le": "limit",
        "ge": "limit",
        "between": "low + high",
        "eq": "equals",
    }

    def __init__(self, name, describe, needs, kind="custom", limit=None,
                 low=None, high=None, equals=None, check=None,
                 fails_on=None, unit="", absolute=False,
                 absolute_why=None, anatomy_scaled=True, optional=(),
                 provisional=False, provisional_why=None,
                 counted_zero=None):
        self.name = name
        self.describe = describe
        self.needs = tuple(needs)
        #: A gate may declare ITSELF provisional: its limit is a
        #: placeholder nobody has justified, so `GateSet.from_contract`
        #: refuses it under `required_gates` whether or not the contract
        #: remembered to say so in a tolerated row. A contract row
        #: (`tolerated_unmeasured[].provisional`) still governs whether a
        #: FAIL is observational; this flag only closes the door on
        #: requiring a guess. It must say why, like `absolute`.
        self.provisional = bool(provisional)
        self.provisional_why = provisional_why
        if self.provisional and not provisional_why:
            raise ValueError(
                f"{name}: a provisional gate must say why its limit is "
                f"not yet justified")
        #: Facts a custom check READS WHEN PRESENT and can reason
        #: without: they reach the check as None and never make the
        #: gate UNMEASURED by their absence alone. The check itself
        #: decides whether it can conclude, and it says so by returning
        #: `None` for `passed` -- which IS UNMEASURED, with the partial
        #: measurement beside it. A derived (le/ge/...) gate has none.
        self.optional = tuple(optional)
        if self.optional and kind != "custom":
            raise ValueError(f"{name}: only a custom gate can read "
                             f"optional facts")
        #: (count_fact, scanned_fact): a way for a DERIVED gate whose
        #: subject may legitimately not exist to pass on MEASURED
        #: evidence of that. When the primary fact is absent because
        #: there was nothing to measure (no bridging face has a
        #: fraction), the gate reads `count_fact` == 0 over
        #: `scanned_fact` >= 1 -- a counted zero over a stated, nonempty
        #: set -- and passes THAT. Either fact absent, or a nonzero
        #: count with no fraction, stays UNMEASURED: absence of data is
        #: never a pass. The threshold is untouched and stays
        #: overridable, which is why this is not a custom gate.
        if counted_zero is not None:
            counted_zero = tuple(counted_zero)
            if len(counted_zero) != 2 or kind == "custom":
                raise ValueError(f"{name}: counted_zero is "
                                 f"(count_fact, scanned_fact) on a "
                                 f"derived gate")
        self.counted_zero = counted_zero
        self.kind = kind
        self.limit = limit
        self.low = low
        self.high = high
        self.equals = equals
        self.fails_on = dict(fails_on or {})
        self.unit = unit
        #: An absolute threshold is the exception, so it has to say so
        #: and say why. A spike is millimetres; a count of zero is
        #: zero. Everything else is a ratio of the avatar's own body.
        self.absolute = bool(absolute)
        self.absolute_why = absolute_why
        self.anatomy_scaled = bool(anatomy_scaled)
        self._explicit_check = check
        self.check = check if kind == "custom" else self._derive()
        if kind == "custom" and check is None:
            raise ValueError(f"{name}: a custom gate needs a check")
        if self.absolute and not self.absolute_why:
            raise ValueError(
                f"{name}: an absolute threshold must say why it is "
                f"absolute")

    # -- threshold plumbing ------------------------------------------
    def _derive(self):
        key = self.needs[0]
        if self.kind == "le":
            limit = self.limit

            def check(values):
                value = float(values[key])
                return value <= limit, round(value, 5), limit
        elif self.kind == "ge":
            limit = self.limit

            def check(values):
                value = float(values[key])
                return value >= limit, round(value, 5), limit
        elif self.kind == "between":
            low, high = self.low, self.high

            def check(values):
                value = float(values[key])
                return low <= value <= high, round(value, 5), [low, high]
        elif self.kind == "eq":
            wanted = self.equals

            def check(values):
                value = values[key]
                return value == wanted, value, wanted
        else:                                     # pragma: no cover
            raise ValueError(f"{self.name}: unknown kind {self.kind}")
        return check

    def with_threshold(self, spec: dict) -> "Gate":
        """A copy of this gate at a contract-supplied limit."""
        if self.kind == "custom":
            raise ThresholdError(
                f"{self.name} carries its own comparison and cannot "
                f"take a threshold override; change the gate or write "
                f"a new one")
        wanted = self._SHAPES[self.kind]
        given = {k for k in ("limit", "low", "high", "equals")
                 if k in spec}
        needed = set(wanted.replace(" ", "").split("+"))
        if given != needed:
            raise ThresholdError(
                f"{self.name} is a '{self.kind}' gate and needs "
                f"{wanted}; the contract gave "
                f"{sorted(given) or 'nothing'}")
        # A contract that RE-DECLARES `absolute` must argue it in its
        # own words. Inheriting the gate's reason would let a contract
        # move a millimetre limit and keep a justification written for
        # a different number.
        if "absolute" in spec:
            absolute = bool(spec["absolute"])
            why = spec.get("why")
            if absolute and not why:
                raise ThresholdError(
                    f"{self.name}: a contract that declares a "
                    f"threshold absolute must say why in its own "
                    f"words; the gate's reason was written for a "
                    f"different number")
        else:
            absolute = self.absolute
            why = spec.get("why", self.absolute_why)
        # No `optional=` below on purpose: this method REFUSES a custom
        # gate above, and only a custom gate may declare optional facts,
        # so the parameter is unreachable from here. Passing it would be
        # a line that looks load-bearing and is not.
        return Gate(
            self.name, self.describe, self.needs, kind=self.kind,
            limit=spec.get("limit"), low=spec.get("low"),
            high=spec.get("high"), equals=spec.get("equals"),
            fails_on=self.fails_on, unit=self.unit,
            absolute=absolute, absolute_why=why,
            anatomy_scaled=self.anatomy_scaled,
            # A moved placeholder is still a placeholder.
            provisional=self.provisional,
            provisional_why=self.provisional_why,
            counted_zero=self.counted_zero)

    # -- evaluation ---------------------------------------------------
    def evaluate(self, facts) -> dict:
        values = {key: _get(facts, key) for key in self.needs}
        missing = [key for key, value in values.items() if value is None]
        if missing and self.counted_zero is not None:
            count_key, scanned_key = self.counted_zero
            count = _get(facts, count_key)
            scanned = _get(facts, scanned_key)
            if (missing == [self.needs[0]] and len(self.needs) == 1
                    and isinstance(count, int) and count == 0
                    and not isinstance(count, bool)
                    and isinstance(scanned, int) and scanned >= 1):
                return {"gate": self.name, "status": PASS,
                        "measured": None, "limit": self.limit,
                        "unit": self.unit,
                        "basis": "counted_zero",
                        "counted": {count_key: count,
                                    scanned_key: scanned},
                        "describe": self.describe}
        if missing:
            return {"gate": self.name, "status": UNMEASURED,
                    "missing": missing, "describe": self.describe}
        for key in self.optional:
            values[key] = _get(facts, key)
        passed, measured, limit = self.check(values)
        if passed is None:
            # the check read what it had and could not conclude
            return {"gate": self.name, "status": UNMEASURED,
                    "missing": [key for key in self.optional
                                if values.get(key) is None],
                    "measured": measured, "limit": limit,
                    "unit": self.unit, "describe": self.describe}
        row = {"gate": self.name,
               "status": PASS if passed else FAIL,
               "measured": measured, "limit": limit,
               "unit": self.unit, "describe": self.describe}
        # `measured` is rounded to 5 dp for READING; the comparison above used the exact value. Where the rounding changed it (a true -2e-6 degree reverse bend
        # displays as 0.0 beside a FAIL), the exact value travels in the evidence too. Added only then, so every other gate row is byte-for-byte unchanged.
        if self.kind in ("le", "ge", "between") and self.needs:
            try:
                exact = float(values[self.needs[0]])
            except (TypeError, ValueError):
                exact = None
            if exact is not None and isinstance(measured, (int, float)) and exact != measured:
                row["measured_exact"] = exact
        return row


# --------------------------------------------------------------------
# The library. Every gate the factory knows how to apply, keyed by id.
# Which of them run against a given avatar is the motion contract's
# decision, not this list's.
# --------------------------------------------------------------------

#: What `no_webbing` reads on its named control, `synthetic_webbed_index_
#: middle`: the scratch copy of the arm-v4 candidate (28fc7569) with ONE
#: triangle added bridging the Left Index and Left Middle at mid-finger,
#: measured through `HandSkin.measure` -> `sweep.analyse_hand_sweep`.
#: Recorded from `blender_scripts/authoring/hand/webbing_control.py`;
#: the facts block is `tests/fixtures/motion/no-webbing-control.json`.
WEBBED_CONTROL_FRACTION = 0.38355


def _gates():
    return [
        # --- the hands -----------------------------------------------
        Gate("no_stray_weights",
             "no vertex may be dominated by a bone more than two joints "
             "from every one of its mesh neighbours' -- that is a vertex "
             "the rig will fling when the rest pose changes",
             ["hands.stray_weight_vertices"],
             kind="eq", equals=0,
             fails_on={"pc_frozen": 2, "pc_corrected(published)": 2},
             unit="vertices",
             absolute=True,
             absolute_why="a count of zero is zero; there is no "
                          "avatar-relative version of 'no stray "
                          "vertices'"),
        Gate("no_spike_edge",
             "no edge incident on a stray vertex may exceed 20mm; the "
             "published master had two at 183.5mm and 163.4mm, at rest",
             ["hands.stray_worst_incident_edge_mm"],
             kind="le", limit=20.0,
             fails_on={"pc_corrected(published)": 183.488},
             unit="mm",
             absolute=True,
             absolute_why="a spike is a spike in millimetres: it is "
                          "the visible artefact that matters, and it "
                          "does not shrink because the avatar is "
                          "smaller"),
        Gate("no_cross_digit_weights",
             "a vertex owned by one digit may not carry 0.05 or more of "
             "another digit's weight, or curling one finger drags its "
             "neighbour",
             ["hands.max_cross_digit_weight"],
             kind="le", limit=0.05,
             fails_on={"pc_frozen": 0.4816},
             unit="weight",
             absolute=True,
             absolute_why="a normalised skin weight is already "
                          "dimensionless; there is nothing to scale "
                          "it against"),
        Gate("no_webbing",
             "faces may bridge two digits only at the CROTCH. The "
             "fraction is signed along the digit: negative is behind the "
             "finger root, positive is up the finger, and a sheet up the "
             "finger is a web. Measured unsigned, this rig read as webbed "
             "at 0.428 when every face is in fact behind the roots. "
             "THE CONTROL IS SYNTHETIC AND SAYS SO: `synthetic_webbed_"
             "index_middle` is a scratch copy of a real candidate with "
             "ONE triangle added across the Left Index and Left Middle "
             "at mid-finger, measured through the real harness. No "
             "shipped build is webbed, and the 0.428 figure was a "
             "MEASUREMENT ERROR on a correct hand, so no shipped build "
             "is named. A hand with NO bridging face at all has no "
             "fraction to report; it passes on a COUNTED ZERO instead "
             "(`hands.bridge_faces` == 0 over `hands.bridge_triangles_"
             "measured` >= 1 hand triangles) and never on absence",
             ["hands.worst_bridge_signed_fraction"],
             kind="le", limit=0.15,
             fails_on={"synthetic_webbed_index_middle": WEBBED_CONTROL_FRACTION},
             counted_zero=("hands.bridge_faces",
                           "hands.bridge_triangles_measured"),
             unit="fraction of digit length"),
        Gate("distal_digit_gap",
             "adjacent digits must clear each other by 5mm ABOVE the "
             "crotch; measured through the crotch, where fingers touch, "
             "every hand ever modelled reads as welded",
             ["hands.min_distal_gap_mm"],
             kind="ge", limit=5.0,
             fails_on={},
             unit="mm",
             absolute=True,
             absolute_why="the gap has to be visible to a person "
                          "wearing a headset, and a headset resolves "
                          "millimetres, not fractions of a finger"),
        Gate("posed_cross_digit_aspect",
             "in a closed fist, no face bridging two digits may exceed an "
             "aspect ratio of 25. THRESHOLD PROVISIONAL: it was chosen "
             "without a reference for what a well-decimated crotch "
             "measures, and no build yet passes it. The undecimated PC "
             "master measures 10.39; the published Quest Good measured "
             "43.94 on a 21.80mm edge; the repaired Quest Good measures "
             "33.96 on a 10.81mm edge of area 1.72mm2. The sliver sits at "
             "the BOUNDARY of the protected region -- a density cliff -- "
             "so extending protection into the crotch by weight and then "
             "by topology moved it without removing it, both times to the "
             "same 33.962. Read it as a ratio against the master, not as "
             "a pass mark, until a headset says which value is visible",
             ["hands.fist_worst_cross_digit_aspect"],
             kind="le", limit=25.0,
             fails_on={"good_published": 43.944,
                       "medium_published": 62.403,
                       "good_repaired": 33.962},
             unit="longest edge / shortest altitude"),
        Gate("digit_density",
             "a derivative must keep at least 40% of the master's "
             "vertices on every digit; the published Good tier kept 17%",
             ["derivative.min_digit_vertex_fraction"],
             kind="ge", limit=0.40,
             fails_on={"good_published": 0.171},
             unit="fraction of the PC master"),

        # --- the eyes ------------------------------------------------
        Gate("eye_rest_divergence",
             "each eye may rest at most 8.5 degrees off straight ahead; "
             "Eye Look rotates FROM the rest pose and cannot correct it",
             ["eyes.max_rest_outward_deg"],
             kind="le", limit=8.5,
             fails_on={"pc_frozen": 19.7797},
             unit="degrees outward"),
        Gate("eye_worst_gaze",
             "rest divergence plus the descriptor's outer limit may not "
             "exceed 25 degrees outward; the published pair reached 41.78",
             ["eyes.worst_outward_deg"],
             kind="le", limit=25.0,
             fails_on={"pc_frozen": 41.7797},
             unit="degrees outward"),
        Gate("eye_convergence",
             "at full inner gaze the eyes must actually converge, or they "
             "never look AT anything",
             ["eyes.inner_gaze_deg"],
             kind="le", limit=-3.0,
             fails_on={"pc_frozen": -0.2203},
             unit="degrees outward at inner limit"),
        Gate("eye_recession",
             "the cornea may sit at most 2mm behind the eyelid aperture "
             "on the gaze axis. MEASURED BY RAY CAST, not by subtracting "
             "radii: the radius proxy reported 4.571mm of recession on a "
             "pair of eyes that are 0.499mm PROUD",
             ["eyes.worst_recession_mm"],
             kind="le", limit=2.0,
             fails_on={},
             unit="mm behind the aperture",
             absolute=True,
             absolute_why="an eye that reads as sunken reads that way "
                          "in millimetres of parallax, at a fixed "
                          "headset resolution"),
        Gate("eye_pivot_on_centre",
             "the eye bone head must sit within 0.1mm of the eyeball's "
             "own centre, or gaze rotates about the wrong point",
             ["eyes.max_pivot_off_centre_mm"],
             kind="le", limit=0.1,
             fails_on={"pc_frozen": 0.5262},
             unit="mm",
             absolute=True,
             absolute_why="0.1mm is a modelling tolerance, not a "
                          "proportion: the pivot is either on the "
                          "centre or it is not"),
        Gate("lid_follow",
             "the lid shapes the DESCRIPTOR drives must travel at least "
             "0.8 of radius*sin(limit), or the iris slides under a static "
             "lid. The descriptor names LookUp and LookDown; the "
             "EyeLidFollow* shapes are not referenced by it",
             ["eyes.min_lid_follow_fraction"],
             kind="ge", limit=0.8,
             fails_on={"pc_frozen": 0.3699},
             unit="fraction of required travel"),
        Gate("eye_symmetry",
             "the two eye bones must mirror to 0.01mm and rest at the "
             "same outward angle",
             ["eyes.bone_head_mirror_mm", "eyes.rest_outward_delta_deg"],
             check=lambda v: (
                 float(v["eyes.bone_head_mirror_mm"]) <= 0.01
                 and float(v["eyes.rest_outward_delta_deg"]) <= 0.01,
                 {"mirror_mm": v["eyes.bone_head_mirror_mm"],
                  "outward_delta_deg":
                      v["eyes.rest_outward_delta_deg"]},
                 {"mirror_mm": 0.01, "outward_delta_deg": 0.01}),
             fails_on={},
             unit="mm and degrees"),

        # --- the arms ------------------------------------------------
        Gate("arm_symmetry",
             "the two arm chains must mirror to 0.01mm. This one has "
             "always passed at 0.00000 and is kept as a regression: it is "
             "what proved the asymmetric spike could not be the skeleton",
             ["arms.mirror_worst_mm"],
             kind="le", limit=0.01,
             fails_on={},
             unit="mm",
             absolute=True,
             absolute_why="a mirror tolerance is a modelling "
                          "tolerance: two chains either agree to "
                          "within a hundredth of a millimetre or the "
                          "rig is asymmetric"),
        Gate("elbow_fraction",
             "the elbow must sit between 0.50 and 0.60 along the arm "
             "chain. At 0.406 the visual elbow sits too close to the "
             "shoulder and the two-bone IK has an 81mm minimum reach",
             ["arms.elbow_fraction"],
             kind="between", low=0.50, high=0.60,
             fails_on={"pc_frozen": 0.406},
             unit="UpperArm / (UpperArm + LowerArm)"),
        Gate("min_reach",
             "the difference between the two arm segments may not exceed "
             "0.15 of the chain, or the wrist can never come near the "
             "chest: 81.2mm against an allowance of 64.9",
             ["arms.segment_difference_fraction"],
             kind="le", limit=0.15,
             fails_on={"pc_frozen": 0.1876},
             unit="fraction of the chain"),
        Gate("shoulder_width_ratio",
             "SUPERSEDED by `shoulder_width_over_crown`, and kept "
             "unchanged as the record of what was measured. It divides "
             "by `arms.biacromial_over_height`, which `c9_verify` "
             "computes against the maximum Z of the body mesh -- an "
             "EAR TIP on this avatar. Re-measured in Blender on the "
             "pinned 4.5.12 across all three PC masters: 1328 of the "
             "shell's 28,353 vertices are dominated by the four Ear "
             "bones, and removing them drops the top from 1.90031m to "
             "1.74138m. 513.621mm over the ear tips is 0.27028 and "
             "over the crown is 0.29495, so the 0.2947 this gate "
             "recorded was always the CROWN reading and the 0.28 limit "
             "was always a crown limit. 158.9mm of ears in the "
             "denominator carried this build from FAIL to PASS. "
             "Neither number was wrong; they were never the same "
             "measurement, and the gate divided by the wrong one",
             ["arms.biacromial_over_height"],
             kind="le", limit=0.28,
             fails_on={"pc_frozen": 0.2947},
             unit="ratio"),
        Gate("reach_ratio",
             "shoulder-to-wrist over eye height must reach 0.95 of "
             "GARY'S OWN ratio. Deliberately UNMEASURED until he supplies "
             "the five tape measurements: the two standard anthropometric "
             "conventions disagree about this rig by 65mm and 141mm, so "
             "the target has to come from the body it is being matched "
             "to, not from a table. "
             "RETIRED AS A RELEASE REQUIREMENT: one person's tape "
             "measurements are runtime evidence of a defect, not a "
             "commercial specification. It is kept as an OWNER-REFERENCE "
             "diagnostic and no commercial motion contract may require "
             "it; `factory.motion.envelope` and the Multi-Body IK matrix "
             "are what a release is certified against",
             ["arms.reach_over_eye_height", "arms.gary_reach_over_eye_height"],
             check=lambda v: (
                 float(v["arms.reach_over_eye_height"])
                 >= 0.95 * float(v["arms.gary_reach_over_eye_height"]),
                 round(float(v["arms.reach_over_eye_height"]), 5),
                 round(0.95 * float(v["arms.gary_reach_over_eye_height"]),
                       5)),
             fails_on={"pc_frozen": 0.267},
             unit="ratio"),

        # --- the pipeline --------------------------------------------
        Gate("protected_triangles",
             "the eyes and digits must survive BOTH decimation passes. "
             "The published Good tier ran a second, unprotected reduction "
             "after the merge and took another 35% off geometry the first "
             "pass had deliberately kept",
             ["derivative.protected_triangles_kept_fraction"],
             kind="ge", limit=0.95,
             fails_on={"good_published": 0.654},
             unit="fraction kept through the second pass"),
        Gate("quest_good_budget",
             "the Android derivative stays inside Quest Good: 10,000 "
             "triangles, one skinned mesh, one material, 90 bones",
             ["derivative.triangles", "derivative.skinned_meshes",
              "derivative.materials", "derivative.bones"],
             check=lambda v: (
                 float(v["derivative.triangles"]) <= 10000
                 and float(v["derivative.skinned_meshes"]) <= 1
                 and float(v["derivative.materials"]) <= 1
                 and float(v["derivative.bones"]) <= 90,
                 {k.split(".")[-1]: v[k] for k in v},
                 {"triangles": 10000, "skinned_meshes": 1,
                  "materials": 1, "bones": 90}),
             fails_on={},
             unit="counts"),
        Gate("visemes",
             "all 15 vrc.v_* visemes survive every merge and reduction",
             ["derivative.visemes"],
             kind="eq", equals=15,
             fails_on={},
             unit="count",
             absolute=True,
             absolute_why="VRChat defines exactly fifteen visemes; "
                          "the count is a constant of the platform, "
                          "not of the avatar"),
        # SUBJECT: the HUMANOID REFERENCE SKELETON the Avatar was built
        # from (HumanDescription.skeleton), not the imported bind as such.
        # FRAME: avatar root, +Y up; each arm bone's segment, signed
        # degrees from the horizontal plane; fact = max |angle| over
        # Left/Right UpperArm and LowerArm. DERIVATION: in `modelled`
        # mode the reference IS the live bind (RigPose.cs, Blender rest
        # rig); with a computed reference it is the verified T-pose
        # skeleton's positions (factory.motion.rigpose_facts,
        # humanoid_reference.check MATCH) -- the A-pose bind angle is then
        # `arms.bind_worst_from_horizontal_deg`, which no gate reads.
        # Unverifiable reference evidence leaves the fact ABSENT.
        Gate("rest_is_t_pose",
             "the humanoid reference skeleton the Avatar is built from "
             "must be a T-pose: BuildHumanAvatar calibrates the muscles "
             "against the HumanDescription.skeleton it is SUPPLIED and "
             "runs no alignment step of its own. In modelled mode that "
             "skeleton is the imported rest pose itself; with a computed "
             "reference it is the verified T-pose skeleton, and the "
             "imported bind's angle is a separate, ungated fact",
             ["arms.rest_worst_from_horizontal_deg"],
             kind="le", limit=5.0,
             fails_on={"pc_frozen": 23.084},
             unit="degrees from horizontal"),
    ]


def _stature_gates():
    """Gates that divide by the avatar's HEIGHT, done correctly.

    A stature ratio is only as good as its denominator, and the
    denominator has to come from the anatomy contract rather than from
    a bounding box. `c9_verify` used the maximum Z of the body mesh,
    which on a feline is an ear tip; 158.9mm of ears carried the
    frozen master's shoulder ratio from 0.29495 to 0.27028 and across
    the 0.28 limit, from FAIL to PASS.
    """
    return [
        Gate("shoulder_width_over_crown",
             "shoulder-joint separation over the CROWN -- the top of "
             "the head with ears, horns and any other ornament "
             "excluded, as the anatomy contract's `stature` block "
             "declares them -- may not exceed 0.28. At 0.29495 the "
             "shoulders flatter every lateral reach check measured "
             "from the midline while forward, overhead and "
             "across-body reach get no help at all. This replaces "
             "`shoulder_width_ratio`, which divided by a bounding box "
             "and so divided by a pair of ears",
             ["arms.biacromial_over_crown"],
             kind="le", limit=0.28,
             # MEASURED in Blender on the pinned 4.5.12, identical on
             # all three PC masters: 513.621mm over a 1741.38mm crown.
             fails_on={"pc_frozen": 0.29495,
                       "pc_corrected_published": 0.29495,
                       "pc_repaired": 0.29495},
             unit="ratio"),
        Gate("stature_datum_declared",
             "the anatomy contract must say what counts as this "
             "avatar's height and what sits above it. Inferred from a "
             "bounding box, an avatar with ears, horns, a crest or "
             "tall hair is measured to its ornament, and every "
             "stature-normalised ratio is quietly divided by it. "
             "Nothing about a bounding box says which part of it is "
             "the head",
             ["stature.declared"],
             kind="eq", equals=True,
             fails_on={"pc_frozen(before the stature block existed)":
                       False},
             unit="declared",
             absolute=True,
             absolute_why="a datum is declared or it is not; there is "
                          "no fraction of a declaration"),
    ]


def _structure_gates():
    """Rig-structure facts the existing gates cannot see.

    NOT in `_gates()`, which is the frozen Zyvrax 23 and is the record
    of what was measured when. Both of these were found by hand during
    the arm/shoulder forensics, both are RED on the current master,
    and both are things a green chain was already sitting on top of.
    """
    return [
        Gate("clavicle_span",
             "the clavicle may span at most 0.75 of the shoulder "
             "half-width. Measured 1.00885: the Shoulder bone is "
             "259.082mm, 1.48x the humerus, and its head sits on the "
             "MIDLINE, so the bone reaches the whole way out and the "
             "arm root is parked 256.8mm from centre. Unity gives the "
             "Shoulder two low-range muscles and VRChat solves reach "
             "through UpperArm and LowerArm, so that span buys nothing "
             "forward, overhead or across the body -- and swings the "
             "entire arm through a 259mm radius for a small muscle "
             "value, which is what 'the shoulders feel locked' is made "
             "of. `shoulder_width_over_crown` cannot see this: an "
             "avatar may have a correct biacromial width and still "
             "have its clavicle head on the midline",
             ["arms.clavicle_span_fraction"],
             kind="le", limit=0.75,
             fails_on={"pc_frozen": 1.00885},
             unit="clavicle length / shoulder half-width"),
        Gate("wrist_rest_alignment",
             "the hand may sit at most 10 degrees off its own forearm "
             "at rest. Measured 15.462. `rest_is_t_pose` covers the "
             "upper and lower arm only and measures height above the "
             "HORIZONTAL PLANE, so a hand angled away from its forearm "
             "WITHIN that plane is invisible to it -- and Unity takes "
             "the supplied rest pose as its muscle reference, so the "
             "deviation is baked into every retargeted hand pose",
             ["arms.wrist_rest_deviation_deg"],
             kind="le", limit=10.0,
             fails_on={"pc_frozen": 15.462},
             unit="degrees off the forearm axis"),
    ]


def _anatomy_gates():
    """Gates whose applicability is an ANATOMY question.

    These are the reason the contract layer exists. Each one is a real
    rule about a real hand, and each one is wrong about some hand -- so
    none of them may be in a module-level list that runs against
    everything.
    """
    return [
        Gate("thumb_opposition",
             "the thumb must set across the palm by at least 30 degrees "
             "out of the plane of the other digits, or the hand cannot "
             "close on anything it is not already touching. ANATOMY "
             "GATE: it is meaningful only where the contract declares "
             "an opposable thumb, and a contract that declares a paw "
             "must mark it NOT_APPLICABLE with the measurement that "
             "says so. Failing an animal for not being a person is not "
             "a defect this factory reports",
             ["hands.thumb_opposition_deg"],
             kind="ge", limit=30.0,
             fails_on={
                 "pc_frozen(four-digit paw; NOT_APPLICABLE by "
                 "contract)": 0.0},
             unit="degrees out of the digit plane",
             absolute=True,
             absolute_why="an angle out of a plane is already "
                          "dimensionless; scaling it by the avatar's "
                          "size would mean nothing"),
    ]


def _sweep_gates():
    """Gates the POSE SWEEPS made measurable.

    Every one of these needed the rig to be moved before it could be
    measured at all. The original 23 were taken at rest, which is the
    pose where the two vertices that flew 183mm at the T-pose re-rest
    were perfectly still.
    """
    return [
        Gate("elbow_bend_direction",
             "an elbow may not bend backwards, at any pose in the "
             "sweep. Measured as a SIGN against the flexion axis the "
             "anatomy contract declares, not as a magnitude: a "
             "tolerance on |angle| cannot tell a deep bend from an "
             "inverted one, and only one of those is a defect",
             ["arms.worst_backward_elbow_deg"],
             kind="le", limit=0.0,
             fails_on={"synthetic_inverted_axis": 41.2},
             unit="degrees the wrong way",
             absolute=True,
             absolute_why="zero is zero; there is no avatar-relative "
                          "amount of backwards an elbow may bend"),
        # SUBJECT: Unity's arm/forearm Twist muscles read with the scene
        # posed to the SUPPLIED HUMANOID REFERENCE -- the Avatar's own
        # rest definition, before any animation plays. FRAME: Unity muscle
        # units (fraction of range); fact = max |value| over Left/Right Arm
        # and Forearm Twist In-Out. DERIVATION: modelled mode = the bind
        # readback (the bind IS the reference); computed reference = the
        # TPoseReference.cs ReferenceMuscleReadback (restore proved
        # bit-exact), ABSENT until a Unity run produces it. NOT the bind's
        # twist against a T-pose reference (an A-pose palm roll is a pose,
        # filed as the ungated `arms.bind_twist_readback_fraction`) and NOT
        # the zero-muscle neutral: Unity's muscle origin is its relaxed
        # pose, so no T-pose is required to read all-zero muscles.
        Gate("twist_consumed_at_rest",
             "an arm may have spent at most 0.10 of its twist range "
             "before any animation plays, read as Unity's twist muscles "
             "at the humanoid reference skeleton the Avatar was built "
             "from: twist that reference already spends is twist no "
             "animation can reach; the published rig had spent 0.5268 "
             "of it",
             ["arms.rest_twist_consumed_fraction"],
             kind="le", limit=0.10,
             fails_on={"pc_frozen": 0.5268},
             unit="fraction of the twist range"),
        Gate("sweep_symmetry",
             "the two arm chains must stay mirrored THROUGH the "
             "sweep, to 2mm at the wrist. The rest-pose mirror check "
             "has always passed at 0.00000 on this rig -- which is "
             "what proved the asymmetric spike could not be the "
             "skeleton -- and proves nothing whatever about what "
             "happens once the arms move",
             ["arms.sweep_mirror_worst_mm"],
             kind="le", limit=2.0,
             fails_on={"synthetic_asymmetric_sweep": 47.0},
             unit="mm between a pose and its mirror",
             absolute=True,
             absolute_why="a mirror mismatch is visible as a "
                          "mismatch in millimetres at the wrist, at "
                          "a fixed headset resolution, whatever the "
                          "avatar's size"),
        Gate("chain_integrity",
             "no pose in the sweep may break the arm chain: a wrist "
             "that leaves its forearm is a rig fault that only "
             "appears under load",
             ["arms.chain_breaks"],
             kind="eq", equals=0,
             fails_on={"synthetic_broken_chain": 3},
             unit="poses",
             absolute=True,
             absolute_why="a count of zero is zero"),
        Gate("posed_deformation_spike",
             "no vertex may travel more than 20mm away from where "
             "linear blend skinning puts its neighbours, in ANY pose "
             "of the sweep. The two vertices that flew 183.5mm and "
             "163.4mm were perfectly still at the A-posed rest, and "
             "only moved when the rest pose changed",
             ["hands.worst_posed_spike_mm"],
             kind="le", limit=20.0,
             fails_on={"pc_corrected(published)": 183.488},
             unit="mm",
             absolute=True,
             absolute_why="a spike is a spike in millimetres; it is "
                          "the visible artefact that matters"),
        Gate("curl_restores",
             "a digit must come back. The graded curl runs out and "
             "BACK, and the two legs are compared at matching grade: "
             "a rig whose 50%-going-out and 50%-coming-back disagree "
             "does not restore, and no still frame at full curl would "
             "ever show it",
             ["hands.curl_hysteresis_mm"],
             kind="le", limit=1.0,
             fails_on={"synthetic_non_restoring": 6.4},
             unit="mm at matching grade",
             absolute=True,
             absolute_why="a fingertip that comes back a millimetre "
                          "short is a millimetre short at any avatar "
                          "scale a hand is modelled at"),
        Gate("no_unexpected_bridges",
             "no face may appear between two digits that were not "
             "connected in the master. A bridge created by posing is "
             "a bridge the wearer sees",
             ["hands.unexpected_bridges"],
             kind="eq", equals=0,
             fails_on={"synthetic_bridged": 4},
             unit="faces",
             absolute=True,
             absolute_why="a count of zero is zero"),
        Gate("hand_is_manifold",
             "the hand must stay manifold through every pose. "
             "Non-manifold edges are what a decimator leaves when it "
             "closes a gap it should have kept",
             ["hands.non_manifold_edges"],
             kind="eq", equals=0,
             fails_on={"synthetic_non_manifold": 12},
             unit="edges",
             absolute=True,
             absolute_why="a count of zero is zero"),
        Gate("no_digit_interpenetration",
             "no two DIFFERENT digits may occupy the same space above "
             "the crotch, in any pose of any hand sweep. Measured as "
             "posed triangle-against-triangle crossings between two "
             "digits, with the same 'above the crotch' cut "
             "`distal_digit_gap` already argues -- through the crotch, "
             "where digits are joined by construction, every hand ever "
             "modelled reads as welded and as self-intersecting for "
             "exactly the same reason. THE TOTAL SELF-INTERSECTION "
             "COUNT IS NOT THIS GATE and must not become it: linear "
             "blend skinning creases a correct hand into itself at a "
             "full fist, and the repaired master measures 21 crossings "
             "at that pose while the build that was rolled back "
             "measures 111. A limit of zero on the total would refuse "
             "both. Two digits inside each other above their roots has "
             "no benign reading, and the build promoted and rolled back "
             "62 minutes later made two of them, 2.8mm deep, at the "
             "opposition probes",
             ["hands.distal_cross_digit_self_intersections"],
             kind="eq", equals=0,
             fails_on={"pc_wave3_c15_solved": 2},
             unit="crossing triangle pairs between two digits",
             absolute=True,
             absolute_why="a count of zero is zero"),
        Gate("no_cross_hand_weights",
             "a vertex on one hand may not carry 0.05 or more of a "
             "bone belonging to the OTHER hand. Rarer than "
             "cross-digit weighting and far more visible: it moves "
             "one hand when the wearer moves the other",
             ["hands.worst_cross_hand_weight"],
             kind="le", limit=0.05,
             fails_on={"synthetic_cross_hand": 0.31},
             unit="weight",
             absolute=True,
             absolute_why="a normalised skin weight is already "
                          "dimensionless"),

        # --- the viewpoint, which is a MOTION input ------------------
        Gate("viewpoint_space_declared",
             "the descriptor must say which COORDINATE SPACE its "
             "view_position is in. The triple [0, -0.106327, "
             "1.613712] is a correct Blender viewpoint and an eye "
             "106mm below the floor when read as Unity, and nothing "
             "about the three numbers says which was meant",
             ["viewpoint.space_declared"],
             kind="eq", equals=True,
             fails_on={"pc_published(pre-conversion bundle)": False},
             unit="declared",
             absolute=True,
             absolute_why="a coordinate space is declared or it is "
                          "not; there is no fraction of a declaration"),
        Gate("viewpoint_plausible",
             "the converted viewpoint must be a possible eye height "
             "for a standing humanoid: between 0.2m and 3.0m above "
             "the avatar root. Deliberately wide -- this refuses the "
             "IMPOSSIBLE, not the unusual",
             ["viewpoint.eye_height_m"],
             kind="between", low=0.2, high=3.0,
             fails_on={"pc_published(unconverted)": -0.106327},
             unit="metres above the avatar root",
             absolute=True,
             absolute_why="the bound is on what a standing body can "
                          "physically be, in metres; expressing it "
                          "as a ratio of the avatar would make an "
                          "avatar with a broken viewpoint define its "
                          "own plausibility"),
    ]


def _envelope_gates():
    """Gates the COMMERCIAL COMPATIBILITY ENVELOPE made possible.

    These replace `reach_ratio`, which scored a commercial avatar
    against one person's tape measurements. That was right for a
    forensic wave -- the two anthropometric conventions disagree about
    this rig by 76mm, so a target taken from a table would have been a
    guess wearing a decimal point -- and wrong for a product strangers
    wear. The envelope keeps the disagreement instead of resolving it:
    two cited conventions, and an avatar has to clear both.
    """
    return [
        Gate("directional_reach",
             "every direction in the IK compatibility matrix must "
             "clear its requirement against every body profile the "
             "motion contract requires. Directions are scored "
             "SEPARATELY and never pooled: Zyvrax passes lateral by "
             "3.0mm on shoulders 25% wider than the body it is "
             "matched to, while forward, overhead and cross-body all "
             "fail, and one pooled number reads green",
             ["ik.failed_cell_count"],
             kind="eq", equals=0,
             # MEASURED, on the current master, against the two
             # authored profiles: nine of the ten cells fail. The one
             # that does not is the lateral pass this gate exists
             # because of.
             fails_on={"pc_repaired": 9},
             unit="failing cells",
             absolute=True,
             absolute_why="a count of zero is zero"),
        Gate("compensating_proportions",
             "no direction may pass ONLY because a ratio outside its "
             "own envelope is subsidising it. Fires when a lateral "
             "reach clears while the arm chain is BELOW envelope and "
             "the shoulder width is ABOVE it -- shoulder width is "
             "added to a midline measurement for free and buys "
             "nothing forward, overhead or across the body. The wide "
             "shoulders are not the defect; a reach check that reads "
             "green because of them is",
             ["ik.compensating_cell_count"],
             kind="eq", equals=0,
             fails_on={"pc_repaired": 1},
             unit="subsidised cells",
             absolute=True,
             absolute_why="a count of zero is zero"),
        Gate("ik_matrix_complete",
             "every body profile the motion contract requires must "
             "actually exist and have been scored. Certifying against "
             "a shorter list than was asked for is certifying against "
             "a different requirement, and a profile nobody authored "
             "is not a profile an avatar passed",
             ["ik.missing_profile_count"],
             kind="eq", equals=0,
             fails_on={"contract_naming_percentile_profiles": 3},
             unit="profiles named but not authored",
             absolute=True,
             absolute_why="a count of zero is zero"),
    ]


#: The 23 gates the Zyvrax wave shipped, in their original order. Kept
#: as a name so the regression suite can assert this module returns
#: identical verdicts to the list it replaced.
ZYVRAX_GATE_ORDER = tuple(gate.name for gate in _gates())

#: `reach_ratio` scored a commercial avatar against ONE PERSON'S BODY.
#: It stays in the library as an owner-reference diagnostic and is
#: named here so `GateSet.from_contract` can refuse to let a release
#: contract require it. Retiring the gate entirely would delete the
#: record of why the envelope exists; leaving it selectable would let
#: the retirement be undone by editing a JSON file.
OWNER_REFERENCE_GATES = frozenset({"reach_ratio"})

#: Every gate the factory knows, keyed by id. A motion contract picks
#: from here; nothing here runs merely because it exists.
GATE_LIBRARY = {gate.name: gate
                for gate in _gates() + _anatomy_gates()
                + _sweep_gates() + _envelope_gates()
                + _stature_gates() + _structure_gates()}

#: Gates a later measurement replaced. They stay in the library
#: UNCHANGED, because a superseded rule is the record of what was
#: measured and when -- the same discipline `CURRENT-PC-MASTER.json`
#: applies to masters -- and they are refused as release requirements
#: so nothing can go on being certified by the reading that was wrong.
SUPERSEDED_GATES = {
    "shoulder_width_ratio": "shoulder_width_over_crown",
}


def register(gate: Gate, replace: bool = False) -> Gate:
    """Add a gate to the library.

    Later waves add gates from their own modules -- arm sweeps, hand
    sweeps, parity -- and registering rather than editing this file
    keeps the wave that measured a defect and the rule it produced in
    the same place.
    """
    if gate.name in GATE_LIBRARY and not replace:
        raise ValueError(
            f"a gate named {gate.name!r} is already registered; pass "
            f"replace=True only when that is the intent")
    GATE_LIBRARY[gate.name] = gate
    return gate


def _resolvable_library() -> dict:
    """Every gate a contract may name, WITHOUT mutating the library.

    `rigweights` defines three gates and deliberately does not register
    on import, so a test can inspect the definitions without changing a
    process-wide dict. `test_registration_is_a_call_and_not_an_import`
    asserts exactly that, and it caught the Lead wiring the call into
    `factory/motion/__init__.py`, where importing anything from this
    package would have registered them.

    Registering lazily on the first `from_contract` would have been the
    same defect wearing a hat: `GATE_LIBRARY` would hold 43 gates or 46
    depending on whether something had already built a contract, so a
    test that counts it would pass or fail on test ORDER. A count that
    depends on who ran first is not a guard.

    So nothing is mutated. This returns a merged VIEW, the base library
    wins on any name collision, and `GATE_LIBRARY` still means "the
    gates registered right now" -- which is what `register_all()` is
    for, and what the count guard measures.

    `factory.qa.armgates` joins on the same terms and for the same
    reason: nine gates that refuse the arm defect Gary wore, defined in
    a module that does not register them, so a contract may name them
    without the count of what is REGISTERED depending on an import.

    `factory.limbs.gates` joins likewise: eight PROVISIONAL section
    gates over the limb census facts. Every one declares itself
    provisional, so `from_contract` below refuses them under
    `required_gates`; a contract may only tolerate them, and no motion
    contract names them yet -- that is a later, separate decision.
    """
    from factory.limbs import gates as limbgates
    from factory.motion import rigweights
    from factory.qa import armgates

    merged = {gate.name: gate for gate in rigweights.GATES}
    merged.update({gate.name: gate for gate in armgates.GATES})
    merged.update({gate.name: gate for gate in limbgates.GATES})
    merged.update(GATE_LIBRARY)
    return merged


class GateSet:
    """The gates one motion contract selects, at its thresholds.

    Everything a certificate needs to be honest lives here: which
    gates must be PASS, which may be UNMEASURED and why, and which are
    NOT_APPLICABLE and why. The contract argues each one; this class
    only applies what it argued.
    """

    def __init__(self, gates, required=(), tolerated=(),
                 not_applicable=(), contract_id=None,
                 contract_version=None):
        self.gates = list(gates)
        self.required = tuple(required)
        #: gate id -> the whole tolerance row, so the certificate can
        #: print the expiry rather than just the permission.
        self.tolerated = {row["gate"]: dict(row) for row in tolerated}
        self.not_applicable = {row["gate"]: dict(row)
                               for row in not_applicable}
        self.contract_id = contract_id
        self.contract_version = contract_version

    def with_not_applicable(self, rows, allowed) -> "GateSet":
        """A COPY of this set with *rows* declared NOT_APPLICABLE for this
        one candidate, on evidence the caller has already verified.

        The contract argues applicability for every candidate at once;
        this is the per-candidate escape hatch, and it is narrow on
        purpose: only gate names in *allowed* may be moved (the eye
        gates that read the descriptor's limits), a name that is not a
        selected gate is refused, and each row must carry a `why`. The
        original set is untouched.
        """
        names = [row["gate"] for row in rows]
        outside = sorted(set(names) - set(allowed))
        if outside:
            raise ThresholdError(
                f"per-candidate applicability may not move {outside}; "
                f"only {sorted(allowed)} are feature-dependent")
        present = {gate.name for gate in self.gates}
        unknown = sorted(set(names) - present)
        if unknown:
            raise ThresholdError(
                f"cannot declare {unknown} not-applicable: not selected "
                f"gates of this contract")
        if any(not row.get("why") for row in rows):
            raise ThresholdError("a not-applicable row needs a `why`")
        moved = set(names)
        clone = GateSet(
            [gate for gate in self.gates if gate.name not in moved],
            required=[n for n in self.required if n not in moved],
            tolerated=list(self.tolerated.values()),
            not_applicable=list(self.not_applicable.values())
            + [dict(row) for row in rows],
            contract_id=self.contract_id,
            contract_version=self.contract_version)
        return clone

    @classmethod
    def from_contract(cls, contract: dict, library=None) -> "GateSet":
        """Build the set a motion contract describes.

        Refuses on a gate id nobody defines, on a threshold shape a
        gate cannot take, and on a gate that is both required and
        declared not-applicable. All three are contract bugs that
        would otherwise show up as a quietly missing rule.
        """
        library = _resolvable_library() if library is None else library
        required = list(contract.get("required_gates") or [])
        tolerated = list(contract.get("tolerated_unmeasured") or [])
        not_applicable = list(contract.get("not_applicable") or [])
        thresholds = dict(contract.get("thresholds") or {})

        na_names = {row["gate"] for row in not_applicable}
        clash = sorted(set(required) & na_names)
        if clash:
            raise ThresholdError(
                f"the contract both requires and declares "
                f"not-applicable: {clash}")

        # AN OWNER-REFERENCE GATE MAY NOT BE A RELEASE REQUIREMENT.
        # `reach_ratio` scored a commercial avatar against one
        # person's tape measurements. Retiring it by deleting it would
        # erase the record of why the envelope exists; leaving it
        # freely selectable would let the retirement be undone by
        # editing a JSON file. So it stays in the library, usable for
        # diagnosis, and refused here.
        private = sorted(set(required) & OWNER_REFERENCE_GATES)
        if private:
            raise ThresholdError(
                f"these gates score an avatar against ONE PERSON'S "
                f"BODY and cannot be a release requirement: {private}. "
                f"A commercial avatar is certified against "
                f"`contracts/bodies/*.json` and the Multi-Body IK "
                f"matrix. Use them for diagnosis, not for a gate.")

        # A SUPERSEDED GATE MAY NOT BE A RELEASE REQUIREMENT EITHER.
        # It is kept so the reading that was wrong stays on the
        # record; requiring it would go on certifying by that reading.
        replaced = sorted(set(required) & set(SUPERSEDED_GATES))
        if replaced:
            raise ThresholdError(
                "these gates were superseded by a later measurement "
                "and cannot be a release requirement: "
                + ", ".join(f"{name} -> {SUPERSEDED_GATES[name]}"
                            for name in replaced))

        # A PROVISIONAL GATE MAY NOT BE A RELEASE REQUIREMENT. Its
        # threshold is declared to be a number nobody has justified
        # yet, so requiring it would gate a release on a guess -- and
        # because a provisional FAIL is deliberately not a refusal,
        # requiring one would also be silently ineffective, which is
        # worse. Refused loudly instead.
        provisional = sorted(
            {row["gate"] for row in tolerated if row.get("provisional")}
            & set(required))
        if provisional:
            raise ThresholdError(
                f"these gates are declared PROVISIONAL and cannot be "
                f"a release requirement: {provisional}. A provisional "
                f"threshold is one the contract says is not yet "
                f"justified; it is observational until the evidence "
                f"named in `expires_when` exists.")

        wanted = list(dict.fromkeys(
            required
            + [row["gate"] for row in tolerated]
            + sorted(thresholds)))
        unknown = [name for name in wanted + sorted(na_names)
                   if name not in library]
        if unknown:
            raise ThresholdError(
                f"the contract names gates that do not exist: "
                f"{sorted(set(unknown))}")

        # A GATE THAT DECLARES ITSELF PROVISIONAL may not be required
        # either, and this check does not depend on the contract having
        # written a tolerated row: the gate's own declaration is enough.
        # Without it, a contract could require `limb_palm_posed_area` by
        # leaving the row out, and a placeholder limit would gate a
        # release the moment somebody forgot to say it was one.
        self_declared = sorted(
            name for name in required
            if getattr(library[name], "provisional", False))
        if self_declared:
            raise ThresholdError(
                f"these gates declare their own limits PROVISIONAL and "
                f"cannot be a release requirement: {self_declared}. "
                f"List them under `tolerated_unmeasured` with "
                f"`provisional: true`, a `why` and an `expires_when`, "
                f"or ratify a limit and remove the declaration.")

        gates = []
        for name in wanted:
            gate = library[name]
            if name in thresholds:
                gate = gate.with_threshold(thresholds[name])
            gates.append(gate)
        return cls(gates, required=required, tolerated=tolerated,
                   not_applicable=not_applicable,
                   contract_id=contract.get("contract_id"),
                   contract_version=contract.get("version"))

    def evaluate(self, facts: dict) -> dict:
        """Every selected gate, plus a NOT_APPLICABLE row for each gate
        the contract argued away. The argument travels with the row."""
        results = {gate.name: gate.evaluate(facts) for gate in self.gates}
        for name, row in self.not_applicable.items():
            results[name] = {
                "gate": name,
                "status": NOT_APPLICABLE,
                "why": row["why"],
                "describe": GATE_LIBRARY[name].describe
                if name in GATE_LIBRARY else None,
            }
        for name, row in self.tolerated.items():
            if name in results and results[name]["status"] == UNMEASURED:
                results[name]["tolerated"] = True
                results[name]["why"] = row["why"]
                results[name]["expires_when"] = row["expires_when"]
                results[name]["provisional"] = bool(
                    row.get("provisional"))
        return results

    def verdict(self, results: dict) -> dict:
        """Does this evidence satisfy the contract?

        Fails closed on all four of the ways it can fail, and names
        each separately, because "a gate went red" and "a gate we
        never measured is not on the tolerated list" want different
        actions from a human.
        """
        red = sorted(name for name in self.required
                     if results.get(name, {}).get("status") == FAIL)
        # A required gate with no evidence is NOT satisfied. This is
        # the line that keeps a certificate from being issued on
        # silence.
        unmeasured_required = sorted(
            name for name in self.required
            if results.get(name, {}).get("status") == UNMEASURED)
        missing = sorted(name for name in self.required
                         if name not in results)
        untolerated = sorted(
            name for name, row in results.items()
            if row.get("status") == UNMEASURED
            and name not in self.tolerated)
        # A PROVISIONAL GATE IS OBSERVATIONAL, INCLUDING WHEN IT FAILS.
        #
        # The contract says so in as many words about
        # `posed_cross_digit_aspect`: "Promoting a provisional
        # threshold to a pass mark on that evidence would be inventing
        # a number. It stays observational: it must not falsely block
        # a build and it must not falsely certify one."
        #
        # Only half of that was implemented. `tolerated` excused the
        # gate when it was UNMEASURED, and a provisional gate that
        # produced a NUMBER fell into `non_required_failed` and
        # refused the certificate -- which is the first half of the
        # sentence, broken. The Android derivative measured 33.96158
        # against a 25.0 threshold the contract itself records as
        # chosen without a reference, beside an undecimated master at
        # 10.39 that no build has ever cleared.
        #
        # THIS IS NOT A WAIVER, and the difference is the argument.
        # `provisional` may only be set beside a `why` and an
        # `expires_when` the schema requires, `from_contract` refuses
        # to let a provisional gate be a release requirement at all,
        # and the finding is REPORTED rather than dropped -- so the
        # number is on the certificate, named as observational, where
        # a headset attestation can eventually calibrate it.
        provisional = {name for name, row in self.tolerated.items()
                       if row.get("provisional")}
        other_red = sorted(
            name for name, row in results.items()
            if row.get("status") == FAIL and name not in self.required
            and name not in provisional)
        provisional_findings = sorted(
            name for name, row in results.items()
            if row.get("status") == FAIL and name in provisional)
        satisfied = not (red or unmeasured_required or missing
                         or untolerated or other_red)
        return {
            "contract_id": self.contract_id,
            "contract_version": self.contract_version,
            "satisfied": satisfied,
            "required_failed": red,
            "required_unmeasured": unmeasured_required,
            "required_absent": missing,
            "unmeasured_not_tolerated": untolerated,
            "non_required_failed": other_red,
            # Measured, out of band, and NOT a refusal. Carried so the
            # reading is on the certificate rather than lost: this is
            # the list a physical attestation eventually calibrates.
            "provisional_findings": provisional_findings,
            "tolerated_unmeasured": sorted(
                name for name, row in results.items()
                if row.get("status") == UNMEASURED
                and name in self.tolerated),
            "not_applicable": sorted(self.not_applicable),
        }


def evaluate(facts: dict, gates=None, avatar_id=None) -> dict:
    """Every gate in `gates` (default: the whole library) against one
    build's measured facts.

    `avatar_id` NAMES THE SUBJECT, and it is optional on purpose.

    MEASURED MIGRATION COST: zero. This function has no callers. Every
    `evaluate` in the repo resolves to `factory.qa.zyvrax_gates.
    evaluate`, which SHADOWS the re-export with its own narrower
    function over `ZYVRAX_GATE_ORDER`; the two `__init__` re-exports
    are the only other references. So the signature could have been
    changed outright -- and it is still additive, because a public name
    with no callers today is not a public name with no callers
    tomorrow, and `summarise()` right below already carries a comment
    about not silently changing what an existing caller means.

    WHEN GIVEN, IT IS RECORDED AND NOT ENFORCED, and that boundary is
    the honest one. These gates are pure functions over a dict of
    numbers; the dict carries no rig, no bones and no object names, so
    there is nothing here for `factory.avatar.identity` to assert
    against. Writing a check that cannot fail would be worse than
    writing none: it would look like the gap was closed.

    THE GAP IS REAL AND IT IS ONE LAYER UP. `factory/motion/
    certificate.py::issue` stamps `anatomy.avatar_id` onto a
    certificate built from `facts` whose subject nothing verified. That
    is the same shape as the defect that put Gary in a headset wearing
    a package seven hours older than the fix it was supposed to carry:
    a record asserting a subject it never checked. Binding it belongs
    where the rig is in scope, not here.
    """
    chosen = GATE_LIBRARY.values() if gates is None else gates
    results = {gate.name: gate.evaluate(facts) for gate in chosen}
    if avatar_id is not None:
        # A gate name can never collide with this: `GATE_LIBRARY` keys
        # are identifiers and this one is not.
        results["#subject"] = {"avatar_id": avatar_id,
                               "status": NOT_APPLICABLE,
                               "why": "recorded subject, not a gate"}
    return results


def summarise(results: dict) -> dict:
    """Counts, and the names, so a caller never has to re-derive them."""
    rows = {PASS: [], FAIL: [], UNMEASURED: [], NOT_APPLICABLE: []}
    for name, row in results.items():
        rows.setdefault(row["status"], []).append(name)
    return {
        "passed": len(rows[PASS]),
        "failed": len(rows[FAIL]),
        "unmeasured": len(rows[UNMEASURED]),
        "not_applicable": len(rows[NOT_APPLICABLE]),
        "failed_gates": sorted(rows[FAIL]),
        "unmeasured_gates": sorted(rows[UNMEASURED]),
        "not_applicable_gates": sorted(rows[NOT_APPLICABLE]),
        # DELIBERATELY NARROW. `all_passed` answers "is anything red",
        # and it always has. It is NOT the certification question --
        # that is `GateSet.verdict`, which also refuses on unmeasured
        # evidence. Widening this would silently change the meaning of
        # every existing caller.
        "all_passed": not rows[FAIL],
    }
