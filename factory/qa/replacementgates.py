"""The ten Replacement Contract gates, and the candidate that needed them.

Gary's ruling, 2026-09-17: *"The repeated duplication is an architectural
pipeline defect: the system preserves obsolete fused geometry and appends
its replacement."* The candidates `m2m3-cuff-refit-v5` and
`m2m3-cuff-retexture-v4` are `REJECTED_VISUAL_DUPLICATE_CUFF` -- two
complete cuff bands per forearm, each with its own rims and ornament,
presented for review under a report reading
`one_body_one_cuff_per_side: true`.

EVERY GATE HERE READS THE SAME PREDICATES THE CONTRACT DOES.
`factory/qa/replacement.py::contract_refusals` produces one string per
violated rule, and each gate below filters that list for its own rule
number. A gate cannot therefore drift from the contract, and there is no
second implementation of "exactly one instance" to get subtly wrong --
which is how `one_body_one_cuff_per_side` came to exist beside a
collision check that agreed with it.

WHY A NUMERIC GATE CAN CATCH A VISUAL DEFECT HERE, when the standing rule
is that it cannot. It cannot judge whether the cuff looks right; Gary
does that. What it can do is count how many of a feature a ray leaving
the limb axis passes through, and two is wrong whatever it looks like.
That is the whole claim -- a duplicate is a countable fact, and it was
the only visual defect in this campaign that was.

THE FACTS THESE CONSUME come from two documents:

    replacement.declaration   the stage's own ADD/REPLACE declaration
    replacement.census        `feature_layer_census.py`'s measurement
    replacement.target_sha256 the approved visual target, when known

A missing declaration or census leaves every gate UNMEASURED, never
PASS. `target_sha256` is `optional`: rule 9 can refuse a comparison
against the previous candidate without knowing which target was right.

WHY THIS MODULE DOES NOT REGISTER ITSELF ON IMPORT. Same reason as
`armgates` and `visualgates`: a module-level `register()` makes
`len(GATE_LIBRARY)` depend on import order, and a count that depends on
who ran first is not a guard. `factory/workflow/compile.py` reads this
registry BY NAME instead.
"""
from __future__ import annotations

from factory.motion.gates import Gate
from factory.qa import replacement

#: The fact paths every gate reads.
NEEDS = ("replacement.declaration", "replacement.census")
OPTIONAL = ("replacement.target_sha256",)

#: Zero violations of the rule. Absolute because it is a count of
#: refusals, not a measurement of a body.
RULE_LIMIT = 0
ABSOLUTE_WHY = ("a count of contract violations; zero is zero and does "
                "not scale with the avatar")

#: The candidate that would have been refused, per rule, and how many
#: refusals it produced. Measured on the rejected stacked-cuff records.
_REJECTED = "lord-z m2m3-cuff-retexture-v4 (REJECTED_VISUAL_DUPLICATE_CUFF)"


def _refusals(values):
    """The contract's refusal list for these facts, or None if unreadable."""
    declaration = values.get("replacement.declaration")
    census = values.get("replacement.census")
    if not isinstance(declaration, dict) or not isinstance(census, dict):
        return None
    target = values.get("replacement.target_sha256")
    return replacement.contract_refusals(declaration, census, target=target)


def _rule(number):
    """A check that refuses exactly this rule's violations."""
    prefix = "rule %d:" % number

    def check(values):
        rows = _refusals(values)
        if rows is None:
            # None for `passed` IS UNMEASURED, with the reason beside it.
            return (None,
                    {"readable": False,
                     "why": ("a Replacement Contract declaration and a "
                             "feature layer census are both required; a "
                             "stage that produced neither is UNMEASURED, "
                             "not compliant")},
                    RULE_LIMIT)
        mine = [r for r in rows if r.startswith(prefix)]
        return not mine, {"violations": len(mine), "refusals": mine}, \
            RULE_LIMIT

    return check


def _build_gates():
    return [
        Gate("stage_declares_add_or_replace",
             "every production stage declares whether it ADDS a component "
             "or REPLACES one. An absent declaration is not ADD: it is a "
             "refusal, because every script that produced a duplicated "
             "Lord Z feature would have defaulted to ADD and passed",
             NEEDS, optional=OPTIONAL, check=_rule(1),
             fails_on={_REJECTED: 1},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("replace_carries_exact_old_face_mask",
             "a REPLACE stage names the exact faces it removes -- a "
             "positive count, a face-index digest, one connected "
             "component and exactly two boundary loops. A count is not a "
             "mask: without the digest a later stage cannot prove it "
             "deleted the same faces that were measured, and a mask that "
             "is not an annulus is the confetti that colour-mask face "
             "selection produced every time it was tried on this forearm",
             NEEDS, optional=OPTIONAL, check=_rule(2),
             fails_on={_REJECTED: 1},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("preservation_scoped_outside_the_mask",
             "preservation applies only OUTSIDE the ownership mask. "
             "Anything preserved inside it is the old feature surviving "
             "its own replacement, which is exactly what RESHAPE does: "
             "`cuff_band_replace.py` and `rebuild_from_b.py` both assert "
             "`faces_deleted: 0` as a virtue while the garment texels "
             "stay on the faces they re-formed",
             NEEDS, optional=OPTIONAL, check=_rule(3),
             fails_on={_REJECTED: 1},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("old_visible_feature_absent_after_replace",
             "after a REPLACE the old visible feature is gone from the "
             "receiving object, measured rather than asserted. On "
             "foundation B the fused cuff was never deleted -- only the "
             "RESHAPE path was ever aimed at it and it was REFUSED -- so "
             "`vertices_written_to_body: 0` was recorded as proof of care "
             "while it was proof the old cuff was untouched",
             NEEDS, optional=OPTIONAL, check=_rule(4),
             fails_on={_REJECTED: 2},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("exactly_one_visible_feature_instance",
             "exactly one visible instance of the feature remains, per "
             "side. Zero is a missing feature and two is the defect that "
             "reached review; both are refused. UNMEASURED is refused "
             "too, because the count that mattered was never taken",
             NEEDS, optional=OPTIONAL, check=_rule(5),
             fails_on={_REJECTED: 2},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("fused_feature_counted_as_an_instance",
             "a feature fused into `Beeruz_Body` counts as an instance. "
             "It owns no object of its own, which is precisely why a name "
             "census could not see it -- and why the census must declare "
             "that it counts fused layers before its count means "
             "anything",
             NEEDS, optional=OPTIONAL, check=_rule(6),
             fails_on={_REJECTED: 2},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("object_name_is_not_uniqueness_proof",
             "the answer to \"how many are visible\" comes from the "
             "feature layer census and from nothing else. "
             "`cuff_refit_board.py` reported "
             "`one_body_one_cuff_per_side: true` by counting objects "
             "NAMED ArmCuff (two) and full-figure meshes (one), on a "
             "candidate carrying two cuff bands per forearm",
             NEEDS, optional=OPTIONAL, check=_rule(7),
             fails_on={_REJECTED: 1},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("no_nested_or_stacked_feature_surfaces",
             "two layers of the same feature at one sample are refused "
             "EVEN AT ZERO COLLISIONS. The rejected candidate measured 0 "
             "genuine cuff/body crossings and 0 touch contacts on both "
             "sides; the refit had deliberately expanded the new cuff "
             "until it enclosed the old one, so collision-freedom was the "
             "achievement that hid the duplicate",
             NEEDS, optional=OPTIONAL, check=_rule(8),
             fails_on={_REJECTED: 2},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("candidate_compared_with_approved_target",
             "candidate renders are compared with the APPROVED VISUAL "
             "TARGET, named by hash, not with the previous candidate. A "
             "chain of before/after boards measures progress against the "
             "last mistake: every cuff board in this campaign showed an "
             "improvement on its predecessor while the feature was "
             "duplicated throughout",
             NEEDS, optional=OPTIONAL, check=_rule(9),
             fails_on={_REJECTED: 1},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),

        Gate("visible_duplicate_overrides_numeric_pass",
             "a numeric PASS beside a visibly duplicated feature is "
             "itself the refusal. The rejected candidate carried zero "
             "crossings, 0.8 mm clearance everywhere, 2.000 mm uniform "
             "shell thickness, zero sentinel texels and zero skin-class "
             "texels -- every number green, the feature doubled",
             NEEDS, optional=OPTIONAL, check=_rule(10),
             fails_on={_REJECTED: 1},
             unit="violations", absolute=True, absolute_why=ABSOLUTE_WHY,
             anatomy_scaled=False),
    ]


#: The gates, in Gary's rule order.
GATES = tuple(_build_gates())

#: By name, for a contract to select from.
BY_NAME = {gate.name: gate for gate in GATES}

#: The names, so a pipeline contract can require them as a set.
REGISTERED_GATE_NAMES = tuple(gate.name for gate in GATES)


def register_all(replace: bool = False):
    """Add every replacement gate to the live library.

    A CALL, never an import side effect -- see the module docstring.
    """
    from factory.motion import gates as library
    return [library.register(gate, replace=replace) for gate in GATES]


def facts(declaration, census, target_sha256=None):
    """The facts document these gates read, assembled from two records."""
    return {"replacement": {"declaration": declaration, "census": census,
                            "target_sha256": target_sha256}}


def evaluate(declaration, census, target_sha256=None, gates=None):
    """Every replacement gate's verdict against one declaration/census."""
    doc = facts(declaration, census, target_sha256)
    return [gate.evaluate(doc) for gate in (gates or GATES)]
