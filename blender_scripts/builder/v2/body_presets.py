"""LB-1D frozen body-candidate vectors (pure parameter data, no
geometry).

The BODY sibling of `face_presets`: every candidate is NOTHING but a
named, fully-explicit 26-component parameter vector for the
body-morphology-1.1.0 engine plus design-intent metadata — the same
canonical lb1-r9-body + the same engine + the vector IS the
candidate. There is no candidate-specific geometry code, topology,
displacement field, or conditional anywhere — enforced by tests
(this module contains only literals and vector arithmetic).

THREE CANDIDATES, ONE PRODUCTION FAN-OUT INPUT SET (LB-1D):

  A  lb1d_a_lean_deity      "Lean Deity"      — elegant lean
  B  lb1d_b_athletic_deity  "Athletic Deity"  — athletic mainstream
  C  lb1d_c_willowy_cosmic  "Willowy Cosmic"  — stylized willowy

These labels are CURATED MORPHOLOGY / PRESENTATION PRESETS — names
for coordinated parameter recipes — not biological classifiers.
"Lord Beeruz" is an internal project codename; the candidates are
body morphology only (an original production asset). Nothing here
copies protected Dragon Ball / Beerus design elements.

FREEZE CONTRACT (LB-1D authorization; ledger entry in
briefs/lord-beeruz.md):
- the three vectors are the approved INPUTS for LB-1D candidate
  generation; production workers consume them VERBATIM via
  `resolve()` — reinterpretation, re-tuning, averaging, or partial
  application is forbidden;
- all three candidates must fan out from the SAME post-authoring
  BASE_SHA through the AF-A0A/A0B/A0C agent lane;
- changing any frozen vector requires a NEW presets revision and a
  new common BASE_SHA (never an in-place edit of a frozen literal);
- no candidate is preselected as winner; Gary alone judges the
  candidates at the visual gate.

Candidate design principles (LB-1D authoring): the Beeruz concept
target is "tall lean athletic silhouette; long limbs; narrow waist;
athletic (not bodybuilder) torso" (briefs/lord-beeruz.md). All
three candidates therefore live in the masculine/androgynous
lean-to-athletic region and explore it in three commercially
distinct directions. Design rules enforced by
`validate_candidate_vectors()`:
- every vector is FULLY EXPLICIT: all 26 fields present as
  literals (a frozen input carries no implicit zeros);
- mass fields stay in [0.0, +0.8]: never hollowed (no emaciation —
  the willowy read comes from the frame, not deflated muscle) and
  never the bodybuilder maximum;
- shoulder_width and deltoid_mass are never negative (their
  measured envelope cliffs are on the negative side);
- the vertical length fields are never negative (deity stature
  direction only) and abdomen_definition is never negative (all
  three carry a lean/taut abdominal read);
- breast_volume <= -0.8 (masculine/androgynous chest wall);
- pairwise differentiation: every candidate pair differs by at
  least DIFF_FLOOR in at least DIFF_COUNT_MIN fields.

The ~2.1 m concept stature is NOT reachable by identity morphology
(stature_reach() = 1.539..1.775 m) and is NOT smuggled in here:
candidate heights stay inside the frozen envelopes; world-fitting
(overall_scale) remains a separate explicit decision outside this
engine, exactly per the LB-1C contract.
"""

from __future__ import annotations

import math

from builder.v2 import base_data, body_morphology as bm

BODY_PRESETS_VERSION = "lb1d-body-candidates-1.0.0"
MILESTONE = "LB-1D"
FREEZE_STATUS = ("FROZEN — approved INPUTS for LB-1D candidate "
                 "generation; NO candidate preselected; Gary is the "
                 "visual gate")

# LB-1D authoring/freeze provenance (the durable record binding the
# frozen literals to the state they were authored against).
AUTHORING_PROVENANCE = {
    "milestone": MILESTONE,
    "presets_version": BODY_PRESETS_VERSION,
    "engine": "body-morphology-1.1.0",
    "canonical_revision": "lb1-r9-body",
    "authored_at_base_sha":
        "8ca874d73783086fdbabc663ca4f7212dcefa8c5",
    "authored_date": "2026-08-27",
    "brief": "briefs/lord-beeruz.md",
    "authorized_by": ("Gary's LB-1D authoring directive (freeze the "
                      "three body candidate vectors); visual "
                      "approval of any candidate remains PENDING at "
                      "the LB-1D visual gate"),
    "consumption_contract": (
        "production candidate workers resolve a candidate by name "
        "via body_presets.resolve() and apply the returned vector "
        "verbatim through body_morphology.morph(); any deviation "
        "is a shared-defect STOP, never a worker-side patch"),
    "revision_rule": (
        "a frozen vector is never edited in place; changing one "
        "requires a new presets revision (new version string, new "
        "digests) and a new common fan-out BASE_SHA"),
}

# Design-rule constants (checked by validate_candidate_vectors()).
DIFF_FLOOR = 0.2
DIFF_COUNT_MIN = 8
MASS_MIN = 0.0
MASS_MAX = 0.8
CHEST_RESORB_MAX = -0.8
NONNEGATIVE_FIELDS = ("shoulder_width", "deltoid_mass",
                      "torso_length", "neck_length", "thigh_length",
                      "shin_length", "abdomen_definition")

CANDIDATES = {
    "lb1d_a_lean_deity": {
        "candidate_id": "A",
        "display_name": "Lean Deity",
        "intent": "elegant lean — premium masculine/androgynous "
                  "deity physique: long graceful proportions "
                  "(1.717 m), clean resorbed chest with restrained "
                  "carriage, marked shoulder-to-waist taper on a "
                  "slim cage, narrow pelvis, long neck, slender but "
                  "believable limbs with moderate lower-body mass, "
                  "tight defined abdomen; fashion-avatar "
                  "silhouette — neither bodybuilder nor frail",
        "params": {
            "shoulder_width": 0.6, "ribcage_width": 0.35,
            "ribcage_depth": 0.2, "waist_width": -0.7,
            "waist_depth": -0.35, "hip_width": -0.75,
            "hip_depth": -0.4, "torso_length": 0.35,
            "breast_volume": -1.0, "chest_projection": 0.35,
            "neck_length": 0.5, "neck_thickness": 0.1,
            "upperarm_length": 0.5, "forearm_length": 0.5,
            "thigh_length": 0.7, "shin_length": 0.7,
            "hand_scale": 0.25, "foot_scale": 0.25,
            "pec_mass": 0.35, "deltoid_mass": 0.35,
            "glute_mass": 0.3, "upperarm_mass": 0.25,
            "forearm_mass": 0.2, "thigh_mass": 0.35,
            "calf_mass": 0.3, "abdomen_definition": 0.8,
        },
    },
    "lb1d_b_athletic_deity": {
        "candidate_id": "B",
        "display_name": "Athletic Deity",
        "intent": "athletic mainstream — premium athletic hero "
                  "body (1.695 m): the strongest shoulder/chest "
                  "presence of the set, obvious but tasteful "
                  "V-taper (broadest shoulders + full pec plate on "
                  "the resorbed chest over a narrow controlled "
                  "waist and pelvis), thick strong neck, developed "
                  "arms/thighs/calves/glutes at moderate-high mass "
                  "(never the +1.0 bodybuilder bound), defined "
                  "abdomen; FBT-friendly near-canonical vertical "
                  "proportions",
        "params": {
            "shoulder_width": 0.9, "ribcage_width": 0.65,
            "ribcage_depth": 0.45, "waist_width": -0.6,
            "waist_depth": -0.25, "hip_width": -0.85,
            "hip_depth": -0.4, "torso_length": 0.2,
            "breast_volume": -1.0, "chest_projection": 0.6,
            "neck_length": 0.25, "neck_thickness": 0.5,
            "upperarm_length": 0.35, "forearm_length": 0.35,
            "thigh_length": 0.55, "shin_length": 0.55,
            "hand_scale": 0.35, "foot_scale": 0.35,
            "pec_mass": 0.75, "deltoid_mass": 0.7,
            "glute_mass": 0.55, "upperarm_mass": 0.65,
            "forearm_mass": 0.55, "thigh_mass": 0.7,
            "calf_mass": 0.65, "abdomen_definition": 0.7,
        },
    },
    "lb1d_c_willowy_cosmic": {
        "candidate_id": "C",
        "display_name": "Willowy Cosmic",
        "intent": "stylized willowy — celestial high-fashion "
                  "physique: the tallest and slenderest of the set "
                  "(1.756 m, longest limbs at full thigh/shin "
                  "envelope), narrowed shallow cage under modest "
                  "shoulders, the narrowest waist, slim pelvis, "
                  "the longest thinnest neck, long graceful hands, "
                  "restrained muscle everywhere with just enough "
                  "lower-body mass to deform believably, smooth "
                  "taut abdomen; supernatural fashion-model "
                  "silhouette — intentional and premium, never "
                  "emaciated",
        "params": {
            "shoulder_width": 0.3, "ribcage_width": -0.35,
            "ribcage_depth": -0.25, "waist_width": -0.85,
            "waist_depth": -0.5, "hip_width": -0.55,
            "hip_depth": -0.35, "torso_length": 0.6,
            "breast_volume": -0.85, "chest_projection": 0.1,
            "neck_length": 0.85, "neck_thickness": -0.35,
            "upperarm_length": 0.9, "forearm_length": 0.9,
            "thigh_length": 1.0, "shin_length": 1.0,
            "hand_scale": 0.35, "foot_scale": 0.2,
            "pec_mass": 0.1, "deltoid_mass": 0.15,
            "glute_mass": 0.2, "upperarm_mass": 0.05,
            "forearm_mass": 0.05, "thigh_mass": 0.2,
            "calf_mass": 0.2, "abdomen_definition": 0.5,
        },
    },
}

CANDIDATE_ORDER = ("lb1d_a_lean_deity", "lb1d_b_athletic_deity",
                   "lb1d_c_willowy_cosmic")

# ---------------------------------------------------------------------------
# GATE-LB-BODY approval record (the ANCHOR_APPROVAL pattern applied to
# the body lane): Gary reviewed the LB-1D gate pack and selected the
# production body DELIBERATELY. This pins the selection for every
# downstream stage (LB-2 head weld first); it promotes NOTHING into
# canonical production_base/ — the Beeruz body remains a deterministic
# derived result of a frozen vector on canonical lb1-r9-body.
# ---------------------------------------------------------------------------

BODY_APPROVAL = {
    "gate": "GATE-LB-BODY",
    "decision": "APPROVED",
    "decided_by": "Gary Barrios (human visual gate)",
    "date": "2026-08-27",
    "selection": "lb1d_a_lean_deity",
    "candidate_id": "A",
    "display_name": "Lean Deity",
    "reviewed_pack": "builds/_review/lb1d-beeruz-body-r2/",
    "reviewed_record":
        "builds/_review/lb1d-beeruz-body-r2/compare/"
        "comparison-record.json",
    "candidate_commit":
        "79db9ec95f72641ec71336d3ed3c764afa127b49",
    "candidate_branch": "agents/lb1d-body-a-r2",
    "fanout_base_sha":
        "bdec7facbec2a8540e642efa3fbb4b2eb5f85684",
    "engine": "body-morphology-1.1.0",
    "presets": BODY_PRESETS_VERSION,
    "canonical_revision": "lb1-r9-body",
    # The audited machine witnesses of the winning candidate (the
    # values a downstream stage must be able to re-derive exactly).
    "witnesses": {
        "vector_digest":
            "0e5011d699127966e71b25ccd1746a86222523f2f38d9b676bff"
            "2d0c7d484796",
        "derived_mesh_hash":
            "05120cd79be5446a7955aa83d7cc52a2c9b1e49bd1fea53f5abf"
            "949e65d19016",
        "determinism_fingerprint":
            "c9978abc1ed66aa69b657ec858589ee37cd1997ebdb98955df87"
            "8f0f388f6705",
        "standing_height_m": 1.716685,
        "worst_pose_stretch": 2.693281,
    },
    "scope": "exactly ONE selected candidate vector becomes the "
             "approved production body macro (pure vector "
             "resolution, no geometry here); B and C remain "
             "historical review evidence; canonical data, the "
             "morphology engine, envelopes, the frozen 54-core "
             "skeleton contract and every safety threshold are "
             "untouched",
    "world_scale": "DEFERRED to LB-13 — the ~2.1 m concept stature "
                   "is NOT baked into the morphology vector; "
                   "overall_scale stays a separate explicit "
                   "world-fitting decision on a finished body",
    "authorizes": "LB-2 (deterministic feline head module welded to "
                  "the approved body's derived neck interface); it "
                  "authorizes NO auxiliary bones (LB-4), NO eye "
                  "geometry (LB-5/S4), and NO canonical promotion",
}

# The APPROVED production body macro: deterministic resolution to
# Gary's selected candidate. No geometry lives here.
APPROVED_BODY = BODY_APPROVAL["selection"]


class BodyPresetError(RuntimeError):
    pass


def resolve(name: str) -> dict:
    """Candidate name -> validated full 26-component vector (copy).
    Pure vector resolution through the ENGINE's validator; no
    geometry lives here. This is the ONLY sanctioned way production
    workers consume a frozen candidate."""
    if name not in CANDIDATES:
        raise BodyPresetError(f"unknown LB-1D candidate {name!r}")
    return bm.validate_params(dict(CANDIDATES[name]["params"]))


def resolve_approved_body() -> dict:
    """The APPROVED (GATE-LB-BODY) production body vector — the full
    validated 26-component vector of Gary's selected candidate.
    Downstream stages (LB-2 onward) consume the Beeruz body through
    THIS function, never by re-naming a candidate."""
    return resolve(APPROVED_BODY)


def approved_body_record() -> dict:
    """The complete approval record + the live-computed witnesses of
    the selected candidate (digest/height recomputed here, so a
    drifted frozen literal is detectable from the record itself)."""
    record = dict(BODY_APPROVAL)
    record["computed"] = {
        "vector_digest": vector_digest(APPROVED_BODY),
        "predicted_height_m": predicted_height_m(APPROVED_BODY),
        "params": resolve(APPROVED_BODY),
    }
    return record


def vector_digest(name: str) -> str:
    """The frozen candidate digest: sha256 of the canonical-JSON
    spec document (milestone/version/engine/canonical revision/
    identity + the FULL resolved 26-field vector). Stable across
    sessions and platforms; pinned in tests and in the LB-1D
    comparison record."""
    return base_data.sha256_of_canonical(spec_document(name))


def spec_document(name: str) -> dict:
    """The complete frozen-input spec for one candidate (the
    document the digest covers)."""
    cand = CANDIDATES[name]
    return {
        "milestone": MILESTONE,
        "presets_version": BODY_PRESETS_VERSION,
        "engine": bm.BODY_MORPHOLOGY_VERSION,
        "canonical_revision": base_data.CANONICAL_REVISION,
        "candidate": name,
        "candidate_id": cand["candidate_id"],
        "display_name": cand["display_name"],
        "frozen": True,
        "params": resolve(name),
    }


def predicted_height_m(name: str) -> float:
    """Predicted standing height from the four vertical envelopes
    (exact by the length-field construction; verified against the
    measured morph in tests)."""
    params = resolve(name)
    dz = math.fsum(bm.envelope_value(f, params[f])
                   for f in bm.STATURE_FIELDS)
    return bm._round6(bm.CANONICAL_HEIGHT_M + dz)


def _pair_diffs(pa: dict, pb: dict) -> dict:
    return {f: abs(pa[f] - pb[f]) for f in bm.PARAM_ORDER}


def validate_candidate_vectors() -> list[dict]:
    """Design-rule battery over the authored literals (the frozen
    LB-1D authoring rules; the FULL morphology safety battery runs
    separately in evaluate_all/tests)."""
    checks = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    resolved = {}
    for cname in CANDIDATE_ORDER:
        cand = CANDIDATES[cname]
        params = cand["params"]
        check(f"{cname}:metadata_shape",
              sorted(cand) == ["candidate_id", "display_name",
                               "intent", "params"],
              ["candidate_id", "display_name", "intent", "params"],
              sorted(cand))
        missing = sorted(set(bm.PARAM_ORDER) - set(params))
        extra = sorted(set(params) - set(bm.PARAM_ORDER))
        check(f"{cname}:fully_explicit_26_fields",
              not missing and not extra,
              [], {"missing": missing, "extra": extra})
        out_of_range = sorted(n for n, v in params.items()
                              if not (-1.0 <= v <= 1.0))
        check(f"{cname}:in_range", not out_of_range, [], out_of_range)
        resolved[cname] = resolve(cname)
        bad_mass = sorted(
            n for n in bm.MASS_FIELDS if n != "abdomen_definition"
            and not (MASS_MIN <= params.get(n, 0.0) <= MASS_MAX))
        check(f"{cname}:mass_in_lean_athletic_band", not bad_mass,
              f"[{MASS_MIN}, {MASS_MAX}]", bad_mass)
        neg = sorted(n for n in NONNEGATIVE_FIELDS
                     if params.get(n, 0.0) < 0.0)
        check(f"{cname}:cliff_and_stature_signs", not neg, [], neg)
        check(f"{cname}:chest_resorbed",
              params.get("breast_volume", 0.0) <= CHEST_RESORB_MAX,
              f"<= {CHEST_RESORB_MAX}",
              params.get("breast_volume", 0.0))
        check(f"{cname}:has_intent", bool(cand.get("intent")),
              "non-empty intent", bool(cand.get("intent")))
    ids = [CANDIDATES[c]["candidate_id"] for c in CANDIDATE_ORDER]
    names = [CANDIDATES[c]["display_name"] for c in CANDIDATE_ORDER]
    check("candidate_ids_unique_abc", ids == ["A", "B", "C"],
          ["A", "B", "C"], ids)
    check("display_names_unique", len(set(names)) == len(names),
          "unique", names)
    for i, a in enumerate(CANDIDATE_ORDER):
        for b in CANDIDATE_ORDER[i + 1:]:
            diffs = _pair_diffs(resolved[a], resolved[b])
            over = sorted(f for f, d in diffs.items()
                          if d >= DIFF_FLOOR - 1e-9)
            check(f"{a}|{b}:differentiated",
                  len(over) >= DIFF_COUNT_MIN,
                  f">= {DIFF_COUNT_MIN} fields differing by "
                  f">= {DIFF_FLOOR}", {"count": len(over),
                                       "fields": over})
    return checks


def separation_evidence(descriptors_by_name: dict) -> dict:
    """Pairwise frozen-descriptor deltas (canonical + candidates) —
    REVIEW EVIDENCE ONLY. No separation floor is ratified for
    bodies; the known frontal-ratio limitations (blind to
    proportional scaling and profile) apply. Gary judges the
    rendered candidates at the gate, not these numbers."""
    names = sorted(descriptors_by_name)
    matrix = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            da, db = descriptors_by_name[a], descriptors_by_name[b]
            deltas = {k: abs(da[k] - db[k]) for k in da}
            max_key = max(deltas, key=lambda k: deltas[k])
            matrix[f"{a}|{b}"] = {
                "max_delta": round(deltas[max_key], 6),
                "max_key": max_key,
                "deltas": {k: round(d, 6)
                           for k, d in sorted(deltas.items())},
            }
    return {"note": "review evidence only — no body separation "
                    "floor is ratified; frontal-ratio descriptors "
                    "are blind to proportional scaling and profile",
            "matrix": matrix}


def evaluate_all(base: dict, landmarks_v1: dict, body_doc: dict,
                 sym: dict, ctx=None,
                 with_weights: bool = True) -> dict:
    """Run every frozen candidate (plus neutral) through the
    COMPLETE body-morphology safety battery; return per-candidate
    results, digests, heights, and the descriptor evidence."""
    if ctx is None:
        ctx = bm.build_context(base, landmarks_v1, body_doc, sym)
    vectors = {"neutral": {}}
    for name in CANDIDATE_ORDER:
        vectors[name] = dict(CANDIDATES[name]["params"])
    results = bm.run_sweep(base, landmarks_v1, body_doc, sym,
                           ctx=ctx, vectors=vectors,
                           with_bodies=True,
                           with_weights=with_weights)
    descriptors = {"canonical": results["neutral"]["descriptors"]}
    mesh_hashes = {}
    heights = {}
    for name in CANDIDATE_ORDER:
        descriptors[name] = results[name]["descriptors"]
        mesh_hashes[name] = base_data.canonical_mesh_hash(
            results[name]["body"])
        heights[name] = results[name]["measurements"]["global"][
            "standing_height_m"]
    return {
        "version": BODY_PRESETS_VERSION,
        "freeze_status": FREEZE_STATUS,
        "provenance": dict(AUTHORING_PROVENANCE),
        "results": results,
        "design_rules": validate_candidate_vectors(),
        "digests": {n: vector_digest(n) for n in CANDIDATE_ORDER},
        "mesh_hashes": mesh_hashes,
        "heights_m": heights,
        "predicted_heights_m": {n: predicted_height_m(n)
                                for n in CANDIDATE_ORDER},
        "separation": separation_evidence(descriptors),
    }
