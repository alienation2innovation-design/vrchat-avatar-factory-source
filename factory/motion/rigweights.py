"""The three weight-field gates, and the assembler that makes them run.

PROPOSED by lane `z5-gate-register` (AF-R14 wave Z5) for
`factory/motion/rigweights.py`. This lane owns no file under
`factory/`, so it delivers the module complete and the Lead applies it.

WHY AN ASSEMBLER AND NOT JUST THREE GATES
-----------------------------------------
`contracts/rigging/zyvrax-limb-weights.json` declared three gates
"ready to register" and nothing registered them, because registering
them naively would have produced three gates that never run.

`Gate.evaluate` (`factory/motion/gates.py:186-192`) returns UNMEASURED
-- not FAIL -- for a key that is absent from the facts. That is the
right default for a fact nobody measured. It is the WRONG outcome for
these three, and for one specific reason each:

  * `no_unweighted_vertices` reads a fact that HAS THREE NAMES.
    `g2_weights.py:310` writes `vertices_with_zero_influence`,
    `g4_qa.py:197` writes `zero_influence_vertices`, and
    `c1_tpose.py:219` writes `unweighted_vertices`. A gate wired to
    one name returns UNMEASURED against the other two producers while
    appearing, in every report, to be a live gate.

  * `no_limb_weight_outside_envelope` is a count whose per-region
    breakdown is load-bearing. Z2-A lost all 85 immutable violations
    off the end of a list that 196 buffer violations filled. A total
    with no breakdown is not the evidence this gate needs.

  * `weight_mirror_support_matched` is only interpretable beside the
    probe's own correspondence residual. Without it, a mirror
    disagreement caused by an asymmetric SURFACE is indistinguishable
    from an asymmetric WEIGHT FIELD, and the gate convicts the weights
    for the mesh's shape.

So the fact assembler is part of the gate, not plumbing in front of
it. It normalises the three names, refuses a total without a
breakdown, refuses a mirror count without a residual, and -- this is
the whole point -- it never leaves the key ABSENT. Where it cannot
produce a number it produces an `Unmeasurable`, which is a `str`
subclass: not `None`, so `Gate.evaluate` does not return UNMEASURED;
never equal to `0`, so an `eq 0` gate FAILS; and JSON-serialisable, so
a certificate carries the reason verbatim instead of a number that
was never measured.

  measured: "ABSENT: no producer wrote vertices_with_zero_influence,
             zero_influence_vertices or unweighted_vertices"

reads, in a report, as exactly what happened. An absent fact here is
not an absent risk.

WHAT THIS MODULE DOES NOT DO
----------------------------
It authors no threshold. All three limits are `0`, absolute, and the
argument for each is quoted from the artefact that measured it. The
two provisional gates in the same contract -- `weight_mirror_worst`
and the two volume-retention gates -- are NOT registered here, because
their limits are `null` and inventing one is the failure this campaign
keeps recording.

PURE PYTHON. Takes dicts of measured facts, never a Blender object.
"""
from __future__ import annotations

from factory.motion.gates import Gate, register

#: The namespace these facts live under, so `needs` reads as a path.
FACT_NAMESPACE = "rig_weights"

#: THE FACT WITH THREE NAMES, in producer order. Kept as a tuple and
#: not collapsed to one name in the producers, because renaming the
#: producers would make every already-written artefact unreadable --
#: and the artefacts are the evidence.
UNWEIGHTED_KEYS = (
    "vertices_with_zero_influence",   # blender_scripts/authoring/lb_rig/g2_weights.py:310
    "zero_influence_vertices",        # blender_scripts/authoring/lb_rig/g4_qa.py:197
    "unweighted_vertices",            # blender_scripts/authoring/lb_correct/c1_tpose.py:219
)

#: The canonical name the gate reads. It is the third producer's
#: spelling, because that is the one the contract, the campaign state
#: document and both lane briefs already use.
CANONICAL_UNWEIGHTED_KEY = "unweighted_vertices"

#: The three region names the envelope count must break down by.
#: `region_contract.py` owns these strings; they are repeated here as
#: DATA the assembler compares against, never as a second definition.
ENVELOPE_REGIONS = (
    "ZYVRAX_LIMB_MUTABLE_REGION",
    "ZYVRAX_LIMB_TRANSITION_BUFFER",
    "ZYVRAX_IMMUTABLE_REGION",
)

#: The five fields the mirror probe must report about ITSELF. Named in
#: `contracts/rigging/zyvrax-limb-weights.json#/mirror_probe_method/
#: mandatory_self_report`.
RESIDUAL_FIELDS = ("samples", "median_mm", "p90_mm", "p99_mm", "max_mm")

#: THE MIRROR RECORD HAS TWO PRODUCER SHAPES, AND THIS CONSUMER READ
#: ONLY ONE OF THEM.
#:
#: Closed by lane `z8-findings-cleanup`. The two shapes are:
#:
#:   `af-weight-mirror/1` -- `blender_scripts/authoring/motion/
#:   weight_mirror.py:mirror_report`, promoted by `z7-weight-mirror`.
#:   FLAT: `mismatches`, `support_threshold`, `mirror_plane`,
#:   `correspondence_residual`, all at the top level.
#:
#:   `af-clavicle-weights/1` -- `blender_scripts/authoring/motion/
#:   clavicle_weights.py:_mirror_job:1693`, written by
#:   `z4-clavicle-weights`. NESTS the count under
#:   `weight_mirror_support_matched/mismatches` and puts the threshold
#:   and the plane under `method/`, not at the top level.
#:
#: MEASURED before the fix: a Z4-shaped record assembled to
#: `Unmeasurable UNREADABLE`, because `int(record.get("mismatches"))`
#: raised `TypeError` on `None`. It failed CLOSED, so nothing was ever
#: falsely certified -- but the two halves had never been run against
#: each other, and a pipe that has never carried anything is not a
#: pipe.
#:
#: CANONICAL IS `af-weight-mirror/1`, THE FLAT ONE. Three reasons, and
#: none of them is that it is newer:
#:
#:   1. it is the only one of the two that can be RUN without the
#:      capacity-1 geometry lease. `_mirror_job` is `# pragma: no
#:      cover` end to end; `mirror_report` takes samples a caller
#:      supplies, which is what makes its controls provable;
#:   2. it reports the count as `None` under UNPROVEN on purpose, so
#:      an unseen correspondence refuses here instead of reading as a
#:      zero. The nested shape has no UNPROVEN state at all: it emits
#:      `PASS if not mismatches else FAIL` and cannot say "I did not
#:      see this";
#:   3. `weight_mirror.py` promoted the Z4 body and its docstring
#:      already declares this module's four field names as its
#:      contract. The nested shape is the ancestor.
#:
#: THE LEGACY SHAPE IS STILL READ, AND IS NOT DEPRECATED INTO SILENCE.
#: Z4's artefacts are on disk and they are the evidence; renaming a
#: producer to suit a consumer is exactly what `UNWEIGHTED_KEYS`
#: refuses to do three lines up. Which shape a number came from is
#: carried as `mirror_record_shape`, so a report never has to guess.
MIRROR_SHAPES = (
    {"shape": "af-weight-mirror/1",
     "canonical": True,
     "count": ("mismatches",),
     "threshold": ("support_threshold",),
     "plane": ("mirror_plane",),
     "producer": "blender_scripts/authoring/motion/weight_mirror.py"
                 ":mirror_report"},
    {"shape": "af-clavicle-weights/1",
     "canonical": False,
     "count": ("weight_mirror_support_matched", "mismatches"),
     "threshold": ("method", "support_min"),
     "plane": ("method", "mirror_plane"),
     "producer": "blender_scripts/authoring/motion/clavicle_weights.py"
                 ":_mirror_job"},
)

#: The shape a new producer should emit.
CANONICAL_MIRROR_SHAPE = "af-weight-mirror/1"

#: The default support threshold, used only when NO shape carried one.
#: It is `CLEAN_LIMIT`. It is a default and the assembler says so in
#: `mirror_support_threshold_source`, because a number that arrives
#: from a default and a number the probe actually used are different
#: facts even when they are the same float.
DEFAULT_SUPPORT_THRESHOLD = 0.0015

#: Likewise for the plane. Z4 spells it `"x = 0"` and Z7 `"x=0"`; both
#: are carried VERBATIM and neither is normalised, because a report
#: that silently rewrites what a producer said is not carrying
#: evidence.
DEFAULT_MIRROR_PLANE = "x=0"


class Unmeasurable(str):
    """A fact that could not be produced, in a shape that FAILS.

    `str` on purpose, and the choice is the design:

      * it is not `None`, so `Gate.evaluate` does not classify it
        UNMEASURED and quietly stop running the gate;
      * `Unmeasurable(...) == 0` is `False`, so every `eq 0` gate here
        returns FAIL;
      * it serialises to JSON with no encoder change anywhere, so
        `certificate.py` and every report writer carry the reason
        verbatim without knowing this class exists.

    The one thing it must never be is a number. A gate that reports
    `measured: 0` because nothing was measured is the failure this
    whole module exists to prevent.
    """

    __slots__ = ("code", "why", "detail")

    def __new__(cls, code, why, **detail):
        self = super().__new__(cls, "{0}: {1}".format(code, why))
        self.code = code
        self.why = why
        self.detail = dict(detail)
        return self

    def __repr__(self):                            # pragma: no cover
        return "Unmeasurable({0!r})".format(str(self))


def is_unmeasurable(value) -> bool:
    """True for a fact this module refused to invent."""
    return isinstance(value, Unmeasurable)


# =====================================================================
# 1. THE ASSEMBLER
# =====================================================================


def find_all(record, key, path=""):
    """Every occurrence of `key` anywhere in a nested record.

    A recursive search and not a fixed path, because the three
    producers nest their number differently: `g2_weights` writes it
    under `report["shell_weights"]`, `g4_qa` writes it at the top of
    its own block, and `c1_tpose` writes it twice -- once per mesh and
    once in a roll-up. A single-path reader finds one of the three and
    reports UNMEASURED for the rest.

    Returns a list of `(json_pointer, value)`, in traversal order.
    """
    found = []
    if isinstance(record, dict):
        for name in record:
            here = "{0}/{1}".format(path, name)
            if name == key:
                found.append((here, record[name]))
            found.extend(find_all(record[name], key, here))
    elif isinstance(record, (list, tuple)):
        for index, item in enumerate(record):
            found.extend(find_all(item, key, "{0}/{1}".format(path, index)))
    return found


def assemble_unweighted(*records):
    """One number, or a loud refusal, from three producer spellings.

    THE RULES, in order:

      1. read all three names, everywhere they occur, in every record;
      2. NONE found anywhere -> `ABSENT`, which FAILS. The gate does
         not get to report UNMEASURED and look alive;
      3. found, and every occurrence agrees -> that integer;
      4. found, and two producers DISAGREE -> `DISAGREEMENT`, which
         FAILS, and names every source and its value. Two producers
         disagreeing about how many vertices are left behind is not a
         number to average; it is a defect in the pipeline that
         produced them.

    Returns `(value, sources)` where `sources` maps each JSON pointer
    that carried a value to that value -- so the report says WHERE the
    number came from, and a disagreement is legible without re-running
    anything.
    """
    sources = {}
    for index, record in enumerate(records):
        prefix = "#{0}".format(index)
        for key in UNWEIGHTED_KEYS:
            for pointer, value in find_all(record, key):
                sources[prefix + pointer] = value

    numeric = {}
    unreadable = {}
    for pointer, value in sources.items():
        try:
            numeric[pointer] = int(value)
        except (TypeError, ValueError):
            unreadable[pointer] = value

    if unreadable and not numeric:
        return Unmeasurable(
            "UNREADABLE",
            "every occurrence of the unweighted-vertex fact held "
            "something that is not a count",
            sources=unreadable), sources

    if not numeric:
        return Unmeasurable(
            "ABSENT",
            "no producer wrote " + ", ".join(UNWEIGHTED_KEYS) +
            "; the fact has three names and none of them is present, "
            "so this gate FAILS rather than reporting UNMEASURED -- an "
            "absent fact here is not an absent risk",
            searched=list(UNWEIGHTED_KEYS)), sources

    distinct = sorted(set(numeric.values()))
    if len(distinct) > 1:
        return Unmeasurable(
            "DISAGREEMENT",
            "the producers disagree about how many vertices carry no "
            "influence: " + ", ".join(str(v) for v in distinct) +
            "; there is no correct way to pick one, so this FAILS",
            values=distinct, sources=numeric), sources
    if unreadable:
        return Unmeasurable(
            "PARTIALLY_UNREADABLE",
            "some occurrences of the fact are not counts, so the "
            "agreement of the rest cannot be trusted",
            readable=numeric, unreadable=unreadable), sources
    return distinct[0], sources


def assemble_envelope(record):
    """The envelope violation count, refused without its breakdown.

    Z4 delivered this fact at
    `builds/_agents/z4-clavicle-weights/reach-table.json#/envelope_gate`
    with a `*_by_region` map beside every total, and the contract's
    `reporting_rule` says why: Z2-A reported one list sorted by
    magnitude, 196 buffer violations at ~30 mm filled it, and all 85
    IMMUTABLE violations -- the entire class the freeze exists to find
    -- fell off the end.

    So a total with no breakdown is refused here rather than passed
    through, and a total that disagrees with its own breakdown is
    refused too.

    Returns `(value, carried)`.
    """
    record = record if isinstance(record, dict) else {}
    by_region = record.get("by_region")
    if not isinstance(by_region, dict) or not by_region:
        return Unmeasurable(
            "NO_PER_REGION_BREAKDOWN",
            "an envelope violation count was supplied without the "
            "per-region breakdown; Z2-A lost all 85 immutable "
            "violations off the end of a globally-sorted list, so a "
            "bare total is not admissible for this gate",
            wanted=list(ENVELOPE_REGIONS)), {}

    missing = [r for r in ENVELOPE_REGIONS if r not in by_region]
    if missing:
        return Unmeasurable(
            "INCOMPLETE_BREAKDOWN",
            "the per-region breakdown does not cover every region the "
            "contract defines; a region nobody counted is not a region "
            "that passed",
            missing=missing), {}

    per_region = {}
    for region in ENVELOPE_REGIONS:
        row = by_region[region]
        row = row if isinstance(row, dict) else {"violations": row}
        try:
            per_region[region] = int(row.get("violations"))
        except (TypeError, ValueError):
            return Unmeasurable(
                "UNREADABLE_BREAKDOWN",
                "region {0} did not report an integer violation "
                "count".format(region),
                region=region, got=row.get("violations")), {}

    total = sum(per_region.values())
    claimed = record.get("violations")
    if claimed is not None and int(claimed) != total:
        return Unmeasurable(
            "TOTAL_DISAGREES_WITH_BREAKDOWN",
            "the reported total {0} is not the sum of its own "
            "per-region counts {1}".format(claimed, total),
            claimed=int(claimed), summed=total,
            by_region=per_region), {}

    carried = {
        "violations_by_region": per_region,
        "max_limb_weight_outside_envelope": record.get("max_weight_outside"),
        "max_weight_outside_by_region": {
            region: (by_region[region] or {}).get("max_weight_outside")
            if isinstance(by_region[region], dict) else None
            for region in ENVELOPE_REGIONS},
        "unclassified": record.get("unclassified"),
    }
    return total, carried


def _dig(record, path):
    """`(found, value)` at a fixed key path. No searching.

    Fixed paths and not `find_all`, because `find_all` would also
    match a `mismatches` key inside a retained vertex row and read a
    per-row field as the verdict. The declared shapes are enumerated;
    an undeclared one is REFUSED by name below rather than guessed at.
    """
    node = record
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return False, None
        node = node[key]
    return True, node


def read_mirror_count(record):
    """Which shape carried the count, and what it said.

    Returns `(shape, value, disagreement)`:

      * `shape` is the `MIRROR_SHAPES` entry whose count key was
        PRESENT, canonical first. Present, not truthy -- Z7 emits
        `mismatches: None` under UNPROVEN deliberately, and treating
        that as absent would send an unseen correspondence down the
        "malformed producer" path, which is the second half of this
        lane's finding (1).
      * `disagreement` is non-empty when MORE THAN ONE shape carried a
        count and they did not agree. Both are then reported and
        neither is chosen. A record carrying two different mismatch
        counts is not a number to prefer; it is a producer defect, and
        this is the same rule `assemble_unweighted` applies to the
        three unweighted spellings.
    """
    present = []
    for entry in MIRROR_SHAPES:
        found, value = _dig(record, entry["count"])
        if found:
            present.append((entry, value))

    if not present:
        return None, None, {}

    values = {}
    for entry, value in present:
        values["/" + "/".join(entry["count"])] = value
    distinct = {repr(v) for v in values.values()}
    if len(present) > 1 and len(distinct) > 1:
        return present[0][0], present[0][1], values
    return present[0][0], present[0][1], {}


def assemble_mirror(record):
    """The mirror mismatch count, refused without the self-report.

    `contracts/rigging/zyvrax-limb-weights.json#/mirror_probe_method/
    mandatory_self_report`: the probe MUST report its own
    correspondence residual beside every weight result.

    This is enforced and not merely requested. The probe mirrors a
    sample position about x = 0 and finds the corresponding surface
    point by BVH nearest hit; the residual is how far that hit landed
    from where a perfectly symmetric surface would have put it. On the
    shipped master it is p99 10.634 mm and max 26.125 mm. A weight
    disagreement measured across a 26 mm correspondence error is not
    evidence about the weight field, and a verdict issued without the
    residual cannot be read at all.

    A missing residual therefore FAILS with `NO_RESIDUAL`, which is a
    statement about the INSTRUMENT and says so, so nobody mistakes it
    for an asymmetric weight field.

    BOTH PRODUCER SHAPES ARE READ -- see `MIRROR_SHAPES`. The flat
    `af-weight-mirror/1` is canonical; the nested
    `af-clavicle-weights/1` is Z4's ancestor shape and is still read,
    because its artefacts on disk are the evidence. Which one a number
    came from is carried as `mirror_record_shape` and is never
    inferred by the reader.

    THE SEVEN REFUSAL CODES, and they are seven and not one because
    they are seven different situations:

      `NO_RESIDUAL`         the probe skipped its mandatory self-report
      `INCOMPLETE_RESIDUAL` the residual has no tail
      `NO_MISMATCH_COUNT`   no recognised shape carried the key at all
      `SHAPE_DISAGREEMENT`  two shapes carried it and disagreed
      `UNPROVEN`            the probe RAN and declined to decide
      `NO_COUNT`            the key is present, empty, and unexplained
      `UNREADABLE`          the count is present and is not an integer

    `UNPROVEN` and `UNREADABLE` were one code before this lane, and
    collapsing them made a probe that correctly reported what it could
    not see read as a broken producer.

    Returns `(value, carried)`.
    """
    record = record if isinstance(record, dict) else {}
    residual = record.get("correspondence_residual")
    if not isinstance(residual, dict):
        return Unmeasurable(
            "NO_RESIDUAL",
            "the mirror probe reported a mismatch count without its "
            "own correspondence residual; a mirror disagreement caused "
            "by an asymmetric SURFACE is indistinguishable from an "
            "asymmetric WEIGHT FIELD without it, and this refusal is "
            "about the instrument, not about the weights",
            wanted=list(RESIDUAL_FIELDS)), {}

    absent = [f for f in RESIDUAL_FIELDS if residual.get(f) is None]
    if absent:
        return Unmeasurable(
            "INCOMPLETE_RESIDUAL",
            "the correspondence residual is missing " +
            ", ".join(absent) +
            "; a residual without its tail says nothing about the "
            "worst correspondence, which is the one that matters",
            missing=absent), {}

    shape, raw, disagreement = read_mirror_count(record)

    if shape is None:
        # Neither declared shape carried the key. Say WHERE this looked
        # and whether a `mismatches` exists somewhere undeclared, so the
        # next producer author reads a map instead of a rejection.
        stray = [pointer for pointer, _v in find_all(record, "mismatches")]
        return Unmeasurable(
            "NO_MISMATCH_COUNT",
            "no recognised mirror record shape carried a mismatch "
            "count; looked at " +
            ", ".join("/" + "/".join(e["count"]) for e in MIRROR_SHAPES) +
            ("; the record does carry `mismatches` at " +
             ", ".join(stray) + ", which is a shape this consumer does "
             "not know" if stray else ""),
            looked_at=["/" + "/".join(e["count"]) for e in MIRROR_SHAPES],
            undeclared_occurrences=stray), {}

    if disagreement:
        return Unmeasurable(
            "SHAPE_DISAGREEMENT",
            "two mirror record shapes in the same record report "
            "different mismatch counts (" +
            ", ".join("{0}={1!r}".format(k, v)
                      for k, v in sorted(disagreement.items())) +
            "); this consumer will not pick one",
            counts=disagreement), {}

    if raw is None:
        # THE UNPROVEN PATH, AND IT IS NOT A MALFORMED PRODUCER.
        # `mirror_report` sets `mismatches` to None exactly when its
        # verdict is UNPROVEN: samples whose correspondence landed
        # further than the subject's own median edge from the mirrored
        # position were NOT SEEN, and reporting zero for them would be
        # reporting an absence of evidence as evidence of symmetry. The
        # old message here -- "did not report an integer mismatch
        # count" -- was true and read like a broken producer. It is the
        # opposite: a probe that knows what it did not see.
        verdict = record.get("verdict")
        if verdict == "UNPROVEN":
            return Unmeasurable(
                "UNPROVEN",
                "the mirror probe ran and declined to decide: {0} of "
                "{1} sampled correspondences landed further than the "
                "subject's own median edge ({2} mm) from the mirrored "
                "position, so they were not seen by this instrument. "
                "This is an unproven correspondence, NOT a malformed "
                "record and NOT an asymmetric weight field".format(
                    record.get("unseen_samples"),
                    record.get("samples"),
                    record.get("correspondence_bound_mm")),
                verdict=verdict,
                unseen_samples=record.get("unseen_samples"),
                samples=record.get("samples"),
                correspondence_bound_mm=record.get(
                    "correspondence_bound_mm"),
                shape=shape["shape"]), {}
        return Unmeasurable(
            "NO_COUNT",
            "the {0} record carries its mismatch key at {1} but left "
            "it empty, and reported no UNPROVEN verdict to explain "
            "why".format(shape["shape"], "/" + "/".join(shape["count"])),
            shape=shape["shape"], verdict=verdict), {}

    try:
        value = int(raw)
    except (TypeError, ValueError):
        return Unmeasurable(
            "UNREADABLE",
            "the mirror probe reported a mismatch count that is not an "
            "integer at {0} of a {1} record".format(
                "/" + "/".join(shape["count"]), shape["shape"]),
            got=raw, shape=shape["shape"]), {}

    # THE THRESHOLD AND THE PLANE ARE READ FROM THE SHAPE THAT CARRIED
    # THE COUNT, AND THEIR SOURCE IS CARRIED BESIDE THEM. Before this
    # lane both were read from a flat key with a hard default, so a Z4
    # record -- which puts them under `method/` -- would have reported
    # the DEFAULT 0.0015 as though the probe had stated it. That the
    # default happens to equal Z4's `SUPPORT_MIN` is a coincidence and
    # not a defence: a number that arrives from a default is a
    # different fact from a number the probe reported, even when the
    # two floats are equal.
    found_threshold, threshold = _dig(record, shape["threshold"])
    found_plane, plane = _dig(record, shape["plane"])

    carried = {
        "mirror_correspondence_residual": {
            field: residual.get(field) for field in RESIDUAL_FIELDS},
        "mirror_support_threshold": (
            threshold if found_threshold else DEFAULT_SUPPORT_THRESHOLD),
        "mirror_support_threshold_source": (
            "/" + "/".join(shape["threshold"]) if found_threshold
            else "DEFAULT: the record stated no support threshold"),
        "mirror_plane": plane if found_plane else DEFAULT_MIRROR_PLANE,
        "mirror_plane_source": (
            "/" + "/".join(shape["plane"]) if found_plane
            else "DEFAULT: the record stated no mirror plane"),
        "weight_mirror_worst": record.get("weight_mirror_worst"),
        "mirror_record_shape": shape["shape"],
        "mirror_record_is_canonical": bool(shape["canonical"]),
        "mirror_record_producer": shape["producer"],
    }
    return value, carried


def assemble(unweighted_records=(), envelope=None, mirror=None):
    """The whole `rig_weights` fact namespace, in one dict.

    Everything downstream reads `facts["rig_weights"][...]`, which is
    what the three gates' `needs` paths resolve against. Nothing here
    is ever absent: each of the three keys holds either an integer or
    an `Unmeasurable`, and both of those FAIL an `eq 0` gate when they
    are not zero.
    """
    unweighted, sources = assemble_unweighted(*unweighted_records)
    env_value, env_carried = assemble_envelope(envelope)
    mir_value, mir_carried = assemble_mirror(mirror)

    facts = {
        CANONICAL_UNWEIGHTED_KEY: unweighted,
        "vertices_with_limb_weight_outside_envelope": env_value,
        "mirror_support_mismatches": mir_value,
        "unweighted_sources": sources,
        "unweighted_key_aliases": list(UNWEIGHTED_KEYS),
    }
    facts.update(env_carried)
    facts.update(mir_carried)
    return {FACT_NAMESPACE: facts}


# =====================================================================
# 2. THE GATES
# =====================================================================

#: Quoted, not paraphrased, from
#: `builds/_agents/z4-clavicle-weights/reach-table.json
#:  #/envelope_gate/before/why_zero_and_not_a_tolerance`.
#: Z4's brief calls this reasoning BINDING, so it is carried as the
#: gate's `absolute_why` verbatim rather than restated.
WHY_ZERO_AND_NOT_A_TOLERANCE = (
    "CLEAN_LIMIT is 0.0015 and the house stray-weight limit is 0.05. "
    "The weights that moved 85 immutable vertices in the Z2-A "
    "negative control were 0.0197 and below: 13.1x above the first, "
    "so cleanup could never have removed them, and 2.5x below the "
    "second, so a gate written to the house idiom would have PASSED "
    "them. A tolerance between those two numbers is fitted to the "
    "single failure on record. The rule is structural instead.")


def _build_gates():
    return [
        Gate("no_unweighted_vertices",
             "every vertex of the shell must carry at least one "
             "influence. A vertex with no influence does not follow "
             "the armature at all and is left behind by every pose. "
             "The fact has THREE producer spellings and the assembler "
             "normalises them; an absent fact FAILS here rather than "
             "reporting UNMEASURED, because a gate that cannot find "
             "its own number has not cleared anything",
             ["rig_weights.unweighted_vertices"],
             kind="eq", equals=0,
             # NO REAL BUILD IN THIS LINEAGE MEASURES A NONZERO COUNT.
             # Z4 measured 0 on the master and 0 on the corrected
             # subject, all three spellings agreeing, in
             # `probe/survey_master.json#/unweighted` and
             # `probe/author.json#/unweighted`. Naming a build here
             # that does not fail would be `no_webbing`'s error, so
             # the known-bad case is carried in CONTROLS as an
             # explicitly SYNTHETIC record instead.
             fails_on={},
             unit="vertices",
             absolute=True,
             absolute_why="a count of zero is zero; there is no "
                          "avatar-relative number of vertices that "
                          "may be left behind"),
        Gate("no_limb_weight_outside_envelope",
             "no vertex outside a limb bone's declared envelope may "
             "carry ANY nonzero weight on that bone. Not a small "
             "weight -- none. The count is assembled from a per-region "
             "breakdown and a bare total is refused, because a "
             "globally-sorted list is how Z2-A lost every immutable "
             "violation it had",
             ["rig_weights.vertices_with_limb_weight_outside_envelope"],
             kind="eq", equals=0,
             # MEASURED by Z4 on the shipped PC master, before its
             # clavicle re-authoring: 2 112 violations, worst weight
             # 0.89187717, of which 85 were in the IMMUTABLE region at
             # up to 0.01966503. After the re-authoring: 0.
             fails_on={"pc_master_before_z4": 2112},
             unit="vertices",
             absolute=True,
             absolute_why=WHY_ZERO_AND_NOT_A_TOLERANCE),
        Gate("weight_mirror_support_matched",
             "a bone that influences a surface point on one side must "
             "influence the mirror of that point on the other side, "
             "under the Left<->Right bone renaming. Support is weight "
             ">= 0.0015, which is CLEAN_LIMIT and not a number this "
             "gate invented. The probe's own correspondence residual "
             "is carried beside the verdict and the assembler refuses "
             "a count without it",
             ["rig_weights.mirror_support_mismatches"],
             kind="eq", equals=0,
             # MEASURED by Z4 by BVH surface correspondence about
             # x = 0: 131 mismatches on the master over 4 783 sample
             # points, 2 on the corrected subject over 2 733. BOTH
             # FAIL. The corrected subject is not certified by this
             # gate and Z4 did not claim it was.
             fails_on={"pc_master_before_z4": 131,
                       "z4_corrected_subject": 2},
             unit="sample points",
             absolute=True,
             absolute_why="presence or absence of an influence is not "
                          "a quantity that scales with the avatar"),
    ]


#: The three gates, in the order the contract declares them.
GATES = tuple(_build_gates())

#: By name, for a contract to select from.
BY_NAME = {gate.name: gate for gate in GATES}

#: The names, so a motion contract can require them as a set.
REGISTERED_GATE_NAMES = tuple(gate.name for gate in GATES)


def register_all(replace: bool = False):
    """Put the three gates into `gates.GATE_LIBRARY`.

    `gates.register` exists for exactly this -- "later waves add gates
    from their own modules" -- so this module does not edit
    `gates.py`. Importing this module does NOT register: registration
    is a call, so a test can import the definitions and inspect them
    without mutating a process-wide library.
    """
    return [register(gate, replace=replace) for gate in GATES]


# =====================================================================
# 3. THE CONTROLS
# =====================================================================
#
# A gate that has never failed has never been tested. Each gate below
# carries a POSITIVE control (a known-good input it must PASS) and a
# NEGATIVE control (a known-bad input it must FAIL), and
# `run_controls` drives every one of them and reports what each
# actually returned.
#
# PROVENANCE IS PART OF EACH CONTROL. `measured` controls quote a
# committed artefact and its JSON pointer. `synthetic` controls are
# constructed here and say so, because a synthetic input proves the
# gate fires and proves nothing whatever about a build.

CONTROLS = {
    "no_unweighted_vertices": {
        "positive": {
            "label": "z4 master survey, all three spellings agreeing",
            "provenance": "measured",
            "source": "builds/_agents/z4-clavicle-weights/probe/"
                      "survey_master.json#/unweighted",
            "records": [{"unweighted": {
                "vertices_with_zero_influence": 0,
                "zero_influence_vertices": 0,
                "unweighted_vertices": 0}}],
            "expect": "PASS",
        },
        "negative": {
            "label": "one producer reports 7 vertices left behind",
            "provenance": "synthetic",
            "why_synthetic": "no build in this lineage has ever "
                             "measured a nonzero unweighted count. "
                             "Naming one in `fails_on` would claim a "
                             "build fails that does not, which is "
                             "`no_webbing`'s error. This input is "
                             "constructed to prove the gate fires; it "
                             "is evidence about the gate and about no "
                             "avatar.",
            "records": [{"shell_weights": {
                "vertices_with_zero_influence": 7}}],
            "expect": "FAIL",
            "expect_measured": 7,
        },
        "negative_absent": {
            "label": "no producer wrote any of the three names",
            "provenance": "measured",
            "source": "the base commit: `factory/motion/gates.py` "
                      "contains no occurrence of `zero_influence`, "
                      "`unweighted` or `influence`, so every record "
                      "assembled for a gate today is this case",
            "records": [{"shell_weights": {"bones": 48}}],
            "expect": "FAIL",
            "expect_code": "ABSENT",
        },
        "negative_disagreement": {
            "label": "two producers disagree, 0 against 3",
            "provenance": "synthetic",
            "why_synthetic": "the disagreement the contract escalates "
                             "to the Lead has not yet been OBSERVED, "
                             "because nothing reads the fact. This "
                             "proves the assembler refuses it rather "
                             "than picking a side.",
            "records": [{"shell_weights": {
                             "vertices_with_zero_influence": 0}},
                        {"qa": {"zero_influence_vertices": 3}}],
            "expect": "FAIL",
            "expect_code": "DISAGREEMENT",
        },
    },
    "no_limb_weight_outside_envelope": {
        "positive": {
            "label": "z4 corrected subject, 0 in every region",
            "provenance": "measured",
            "source": "builds/_agents/z4-clavicle-weights/"
                      "reach-table.json#/envelope_gate/after",
            "record": {
                "violations": 0, "max_weight_outside": 0.0,
                "unclassified": 0,
                "by_region": {
                    "ZYVRAX_LIMB_MUTABLE_REGION": {
                        "violations": 0, "max_weight_outside": 0.0},
                    "ZYVRAX_LIMB_TRANSITION_BUFFER": {
                        "violations": 0, "max_weight_outside": 0.0},
                    "ZYVRAX_IMMUTABLE_REGION": {
                        "violations": 0, "max_weight_outside": 0.0}}},
            "expect": "PASS",
        },
        "negative": {
            "label": "the shipped PC master, 2 112 violations",
            "provenance": "measured",
            "source": "builds/_agents/z4-clavicle-weights/"
                      "reach-table.json#/envelope_gate/before",
            "record": {
                "violations": 2112,
                "max_weight_outside": 0.89187717,
                "unclassified": 0,
                "by_region": {
                    "ZYVRAX_LIMB_MUTABLE_REGION": {
                        "violations": 0, "max_weight_outside": 0.0},
                    "ZYVRAX_LIMB_TRANSITION_BUFFER": {
                        "violations": 2027,
                        "max_weight_outside": 0.89187717},
                    "ZYVRAX_IMMUTABLE_REGION": {
                        "violations": 85,
                        "max_weight_outside": 0.01966503}}},
            "expect": "FAIL",
            "expect_measured": 2112,
        },
        "negative_bare_total": {
            "label": "a total of 0 with no per-region breakdown",
            "provenance": "synthetic",
            "why_synthetic": "this is the Z2-A reporting shape, "
                             "reconstructed. It is the input that must "
                             "not be allowed to read as a PASS.",
            "record": {"violations": 0, "max_weight_outside": 0.0},
            "expect": "FAIL",
            "expect_code": "NO_PER_REGION_BREAKDOWN",
        },
    },
    "weight_mirror_support_matched": {
        "positive": {
            "label": "a bilaterally matched field, residual reported",
            "provenance": "synthetic",
            "why_synthetic": "NO BUILD IN THIS LINEAGE PASSES THIS "
                             "GATE. The master scores 131 mismatches "
                             "and Z4's corrected subject still scores "
                             "2. A positive control therefore cannot "
                             "be quoted from an artefact, and "
                             "constructing one is the only way to show "
                             "the gate is capable of returning PASS "
                             "rather than being a gate that always "
                             "fails.",
            "record": {
                "mismatches": 0,
                "support_threshold": 0.0015,
                "mirror_plane": "x=0",
                "correspondence_residual": {
                    "samples": 2733, "median_mm": 1.040,
                    "p90_mm": 4.130, "p99_mm": 13.630,
                    "max_mm": 26.125}},
            "expect": "PASS",
        },
        "negative": {
            "label": "the shipped PC master, 131 mismatches",
            "provenance": "measured",
            "source": "docs/r14/ZYVRAX-CLAVICLE-WEIGHTS.md section 6",
            "record": {
                "mismatches": 131,
                "support_threshold": 0.0015,
                "mirror_plane": "x=0",
                "weight_mirror_worst": 0.96601,
                "correspondence_residual": {
                    "samples": 4783, "median_mm": 0.979,
                    "p90_mm": 3.878, "p99_mm": 10.634,
                    "max_mm": 26.125}},
            "expect": "FAIL",
            "expect_measured": 131,
        },
        "negative_corrected_still_fails": {
            "label": "Z4's corrected subject, 2 mismatches",
            "provenance": "measured",
            "source": "docs/r14/ZYVRAX-CLAVICLE-WEIGHTS.md section 6",
            "record": {
                "mismatches": 2,
                "support_threshold": 0.0015,
                "mirror_plane": "x=0",
                "weight_mirror_worst": 0.96601,
                "correspondence_residual": {
                    "samples": 2733, "median_mm": 1.040,
                    "p90_mm": 4.130, "p99_mm": 13.630,
                    "max_mm": 26.125}},
            "expect": "FAIL",
            "expect_measured": 2,
        },
        "negative_no_residual": {
            "label": "0 mismatches claimed, no residual reported",
            "provenance": "synthetic",
            "why_synthetic": "the shape a mirror probe would emit if "
                             "its self-report were dropped. It is the "
                             "one input that would otherwise read as "
                             "the only PASS this gate has ever "
                             "returned.",
            "record": {"mismatches": 0},
            "expect": "FAIL",
            "expect_code": "NO_RESIDUAL",
        },
        # ---------------------------------------------------------
        # ADDED BY `z8-findings-cleanup`. Everything below drives the
        # SHAPE reader, which is the half of this assembler that had
        # never been run against the producer it was written for.
        # ---------------------------------------------------------
        "negative_z4_nested_shape_is_now_read": {
            "label": "Z4's nested record, 131 mismatches, READ not "
                     "refused",
            "provenance": "measured",
            "source": "the record shape of "
                      "blender_scripts/authoring/motion/"
                      "clavicle_weights.py:_mirror_job:1693, carrying "
                      "the master counts from "
                      "docs/r14/ZYVRAX-CLAVICLE-WEIGHTS.md section 6",
            "record": {
                "schema": "af-clavicle-weights/1",
                "job": "mirror",
                "method": {"support_min": 0.0015,
                           "mirror_plane": "x = 0"},
                "correspondence_residual": {
                    "samples": 4783, "median_mm": 0.979,
                    "p90_mm": 3.878, "p99_mm": 10.634,
                    "max_mm": 26.125},
                "weight_mirror_support_matched": {
                    "name": "weight_mirror_support_matched",
                    "verdict": "FAIL",
                    "mismatches": 131,
                    "limit": 0,
                    "absolute": True,
                    "samples": 4783}},
            "expect": "FAIL",
            # THE POINT OF THIS CONTROL. Before this lane it returned
            # `Unmeasurable UNREADABLE`, which also FAILS -- so the
            # gate's status alone cannot tell the two apart, and
            # `expect_measured` is what proves the pipe now carries a
            # number rather than a refusal.
            "expect_measured": 131,
        },
        "negative_unproven_is_not_a_malformed_producer": {
            "label": "the probe RAN and declined to decide",
            "provenance": "synthetic",
            "why_synthetic": "`mirror_report` emits this whenever no "
                             "sampled correspondence lands inside the "
                             "subject's own median edge length. No "
                             "artefact in this lineage has recorded "
                             "one yet, because the job that would "
                             "write it needs the capacity-1 geometry "
                             "lease this lane does not hold. It is "
                             "constructed from the producer's own "
                             "return shape.",
            "record": {
                "schema": "af-weight-mirror/1",
                "verdict": "UNPROVEN",
                "mismatches": None,
                "support_threshold": 0.0015,
                "mirror_plane": "x=0",
                "samples": 4783,
                "unseen_samples": 4783,
                "correspondence_bound_mm": 7.412,
                "correspondence_residual": {
                    "samples": 4783, "median_mm": 18.4,
                    "p90_mm": 31.2, "p99_mm": 44.9,
                    "max_mm": 61.03}},
            "expect": "FAIL",
            "expect_code": "UNPROVEN",
        },
        "negative_malformed_count_still_refuses": {
            "label": "a genuinely malformed count -- the control that "
                     "proves UNPROVEN did not swallow UNREADABLE",
            "provenance": "synthetic",
            "why_synthetic": "no producer has emitted this. It exists "
                             "because splitting UNPROVEN out of "
                             "UNREADABLE is only safe if UNREADABLE "
                             "still fires, and a refusal code that no "
                             "input can reach is a refusal that has "
                             "stopped existing.",
            "record": {
                "schema": "af-weight-mirror/1",
                "verdict": "FAIL",
                "mismatches": "one hundred and thirty one",
                "support_threshold": 0.0015,
                "mirror_plane": "x=0",
                "correspondence_residual": {
                    "samples": 4783, "median_mm": 0.979,
                    "p90_mm": 3.878, "p99_mm": 10.634,
                    "max_mm": 26.125}},
            "expect": "FAIL",
            "expect_code": "UNREADABLE",
        },
        "negative_unrecognised_shape": {
            "label": "a third producer shape nobody declared",
            "provenance": "synthetic",
            "why_synthetic": "the failure mode this lane closed, "
                             "reconstructed one level up: a future "
                             "producer that nests the count somewhere "
                             "new must be REFUSED BY NAME rather than "
                             "silently read as absent.",
            "record": {
                "schema": "af-some-future-mirror/1",
                "mirror": {"result": {"mismatches": 0}},
                "correspondence_residual": {
                    "samples": 4783, "median_mm": 0.979,
                    "p90_mm": 3.878, "p99_mm": 10.634,
                    "max_mm": 26.125}},
            "expect": "FAIL",
            "expect_code": "NO_MISMATCH_COUNT",
        },
        "negative_two_shapes_disagree": {
            "label": "both shapes present, 0 against 131",
            "provenance": "synthetic",
            "why_synthetic": "a record carrying both shapes has not "
                             "been observed. It is constructible the "
                             "moment anyone adds the flat key to Z4's "
                             "writer, which is the obvious way to "
                             "'fix' this finding without reading it, "
                             "and the assembler must refuse rather "
                             "than prefer the canonical one.",
            "record": {
                "mismatches": 0,
                "support_threshold": 0.0015,
                "mirror_plane": "x=0",
                "correspondence_residual": {
                    "samples": 4783, "median_mm": 0.979,
                    "p90_mm": 3.878, "p99_mm": 10.634,
                    "max_mm": 26.125},
                "weight_mirror_support_matched": {"mismatches": 131}},
            "expect": "FAIL",
            "expect_code": "SHAPE_DISAGREEMENT",
        },
    },
}


def _facts_for(gate_name, control):
    """Build the fact namespace one control's input implies."""
    if gate_name == "no_unweighted_vertices":
        return assemble(unweighted_records=control["records"])
    if gate_name == "no_limb_weight_outside_envelope":
        return assemble(envelope=control["record"])
    return assemble(mirror=control["record"])


def run_controls(controls=None) -> dict:
    """Drive every control and report what each one ACTUALLY returned.

    Nothing here asserts. It records the verdict, the measured value
    and, where the assembler refused, the refusal code -- and then
    says whether that matched what the control declared it would be.
    A control whose declaration and outcome disagree is reported as
    `disagreed`, never quietly dropped.
    """
    controls = CONTROLS if controls is None else controls
    rows = []
    for gate_name in REGISTERED_GATE_NAMES:
        gate = BY_NAME[gate_name]
        for control_name, control in sorted(
                (controls.get(gate_name) or {}).items()):
            facts = _facts_for(gate_name, control)
            result = gate.evaluate(facts)
            measured = result.get("measured")
            row = {
                "gate": gate_name,
                "control": control_name,
                "label": control["label"],
                "provenance": control["provenance"],
                "source": control.get("source"),
                "expected": control["expect"],
                "status": result["status"],
                "measured": measured,
                "refusal_code": (measured.code
                                 if is_unmeasurable(measured) else None),
            }
            problems = []
            if result["status"] != control["expect"]:
                problems.append(
                    "expected {0}, got {1}".format(
                        control["expect"], result["status"]))
            if "expect_measured" in control and (
                    measured != control["expect_measured"]):
                problems.append(
                    "expected measured {0!r}, got {1!r}".format(
                        control["expect_measured"], measured))
            if "expect_code" in control and (
                    row["refusal_code"] != control["expect_code"]):
                problems.append(
                    "expected refusal {0}, got {1}".format(
                        control["expect_code"], row["refusal_code"]))
            row["problems"] = problems
            row["demonstrated"] = not problems
            rows.append(row)

    by_gate = {}
    for row in rows:
        entry = by_gate.setdefault(
            row["gate"], {"positive": 0, "negative": 0, "disagreed": 0})
        if row["problems"]:
            entry["disagreed"] += 1
        elif row["expected"] == "PASS":
            entry["positive"] += 1
        else:
            entry["negative"] += 1

    return {
        "schema": "af-gate-controls/1",
        "gates": list(REGISTERED_GATE_NAMES),
        "rows": rows,
        "by_gate": by_gate,
        "every_gate_has_both": all(
            by_gate.get(name, {}).get("positive", 0) >= 1
            and by_gate.get(name, {}).get("negative", 0) >= 1
            for name in REGISTERED_GATE_NAMES),
        "disagreements": sum(r["disagreed"] for r in [by_gate[g]
                                                      for g in by_gate]),
    }
