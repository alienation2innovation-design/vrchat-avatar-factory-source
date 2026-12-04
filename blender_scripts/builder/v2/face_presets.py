"""M1B-S3-C anchor-identity candidates (pure parameter data, no
geometry).

Every candidate is NOTHING but a named 28-component parameter vector
for the face-morphology-1.1.0 engine plus intent metadata: the same
canonical m1b-r8-face + the same engine + the vector IS the identity.
There is no candidate-specific geometry code, topology, displacement
field, or conditional anywhere — enforced by tests (this module
contains only literals and vector arithmetic).

THREE FAMILIES x THREE CANDIDATES. GATE-M1B-ANCHORS is APPROVED
(Gary's visual selection, reviewed S3-C state = commit 7743900):
the APPROVED production anchors are FEM_B / MASC_B / ANDRO_A — see
ANCHOR_APPROVAL and APPROVED_MACROS below. All nine candidate
vectors remain byte-unchanged as historical review evidence; the
old provisional macro map is retained (superseded) because the
reviewed pack was generated with it.

These labels are CURATED MORPHOLOGY / PRESENTATION PRESETS — names
for coordinated parameter recipes — not biological classifiers.

Candidate design principles (S3-C plan): coordinated MODERATE
changes across many independent identity axes; the five measured
thin-headroom fields (brow_height, cheek_fullness,
cheekbone_projection, lip_balance, philtrum_length) stay
|v| <= 0.6; the measured subnasale interaction cliff combination
(mouth_height+ with nose_length+ / nose_projection+ / philtrum- /
face_length+ all strong) is never stacked. Every candidate runs the
FULL face-morphology safety battery regardless.

Revision log (the bounded recorded loop, max 3 rounds per
candidate) lives in briefs/m1b-face.md; the literals here are the
current authored state.
"""

from __future__ import annotations

import math

from builder.v2 import face_audit, face_morphology

FACE_PRESETS_VERSION = "face-presets-1.0.0"
SELECTION_STATUS = ("APPROVED at GATE-M1B-ANCHORS (Gary's visual "
                    "selection; reviewed commit 7743900)")

# GATE-M1B-ANCHORS approval record (the promotion FACE_APPROVAL
# pattern): Gary reviewed the full nine-candidate pack and selected
# the production anchors DELIBERATELY (not the authored _A defaults
# for feminine/masculine).
ANCHOR_APPROVAL = {
    "gate": "GATE-M1B-ANCHORS",
    "decision": "APPROVED",
    "decided_by": "Gary Barrios (human visual gate)",
    "date": "2026-08-26",
    "reviewed_commit": "7743900",
    "reviewed_pack": "builds/_review/m1b-s3c-anchors/",
    "engine": "face-morphology-1.1.0",
    "presets": FACE_PRESETS_VERSION,
    "selections": {
        "feminine": "fem_b",       # "delicate heart"
        "masculine": "masc_b",     # "long rugged"
        "androgynous": "andro_a",  # "elongated fine"
    },
    "scope": "exactly the three selected candidate vectors become "
             "the approved production anchor macros (pure vector "
             "resolution, no geometry); all nine candidates remain "
             "historical review evidence; canonical data, the "
             "morphology engine, envelopes, and safety thresholds "
             "are untouched; S4 eyes and Lord Beeruz are NOT "
             "authorized by this gate",
    "descriptor_standard_followup":
        "the gate exposed a known limitation: profile-dominant "
        "identity (brow depth, chin/nose projection, head depth, "
        "bridge, neck) is under-represented by the frozen "
        "frontal-ratio descriptor vector. The descriptor data and "
        "the PROPOSED frontal pairwise floors remain historical "
        "evidence — not ratified as the universal identity "
        "standard, not weakened. FUTURE requirement: a combined "
        "frontal + profile identity-separation metric before any "
        "separation floor is ratified.",
}

# The APPROVED production anchor macros: deterministic vector
# resolution to Gary's selected candidates. No geometry lives here.
APPROVED_MACROS = dict(ANCHOR_APPROVAL["selections"])

# The measured thin-headroom fields (S3-B probe table: first failure
# within 1.5x of the envelope) — candidate values stay |v| <= 0.6.
THIN_HEADROOM_FIELDS = ("brow_height", "cheek_fullness",
                        "cheekbone_projection", "lip_balance",
                        "philtrum_length")
THIN_HEADROOM_MAX = 0.6
# The measured subnasale interaction cliff members (S3-B): at most
# two of these may exceed |0.5| in a candidate, and mouth_height
# above +0.5 never combines with philtrum_length below -0.5.
SUBNASALE_CLIFF_FIELDS = ("mouth_height", "nose_length",
                          "nose_projection", "philtrum_length",
                          "face_length")

ANCHOR_CANDIDATES = {
    # ---- feminine ---------------------------------------------------
    "fem_a": {
        "intent": "soft oval — reduced jaw/gonial, light chin, "
                  "raised light brow, full cheeks and lips, small "
                  "nose, shorter face, slender neck",
        "family": "feminine",
        "params": {
            "jaw_width": -0.6, "jaw_angle": -0.4, "chin_width": -0.4,
            "chin_length": -0.3, "chin_projection": -0.2,
            "cheekbone_width": 0.4, "cheekbone_projection": 0.3,
            "cheek_fullness": 0.5, "brow_height": 0.4,
            "brow_depth": -0.5, "eye_height": 0.2, "eye_slant": 0.3,
            "nose_width": -0.4, "nose_length": -0.3,
            "nose_projection": -0.2, "bridge_height": -0.2,
            "mouth_width": -0.1, "lip_fullness": 0.6,
            "lip_balance": 0.3, "mouth_height": 0.2,
            "philtrum_length": -0.3, "head_width": -0.2,
            "head_depth": -0.1, "head_height": 0.1,
            "cranium_shape": 0.2, "face_length": -0.4,
            "neck_transition": -0.5,
        },
    },
    "fem_b": {
        "intent": "delicate heart — narrowest jaw, high cheekbones, "
                  "slightly longer pointed chin, lifted canthi, "
                  "taller cranium",
        "family": "feminine",
        "params": {
            "jaw_width": -0.7, "jaw_angle": -0.5, "chin_width": -0.5,
            "chin_length": 0.2, "chin_projection": 0.1,
            "cheekbone_width": 0.5, "cheekbone_projection": 0.4,
            "cheek_fullness": 0.2, "brow_height": 0.5,
            "brow_depth": -0.4, "eye_spacing": 0.2, "eye_height": 0.3,
            "eye_slant": 0.4, "nose_width": -0.5, "nose_length": -0.2,
            "nose_projection": -0.3, "bridge_height": -0.1,
            "mouth_width": -0.2, "lip_fullness": 0.5,
            "lip_balance": 0.2, "mouth_height": 0.1,
            "philtrum_length": -0.2, "head_width": -0.3,
            "head_depth": -0.2, "head_height": 0.2,
            "cranium_shape": 0.3, "face_length": 0.1,
            "neck_transition": -0.6,
        },
    },
    "fem_c": {
        "intent": "gentle wide — soft gonial, wide-set eyes, "
                  "roundest cheeks and lips, shortest face",
        "family": "feminine",
        "params": {
            "jaw_width": -0.3, "jaw_angle": -0.6, "chin_width": -0.3,
            "chin_length": -0.4, "chin_projection": -0.3,
            "cheekbone_width": 0.2, "cheekbone_projection": 0.2,
            "cheek_fullness": 0.6, "brow_height": 0.3,
            "brow_depth": -0.6, "eye_spacing": 0.4, "eye_height": 0.1,
            "eye_slant": 0.2, "nose_width": -0.3, "nose_length": -0.4,
            "nose_projection": -0.4, "bridge_height": -0.3,
            "mouth_width": 0.2, "lip_fullness": 0.7,
            "lip_balance": 0.1, "mouth_height": 0.3,
            "philtrum_length": -0.4, "head_width": 0.1,
            "head_depth": -0.2, "cranium_shape": 0.4,
            "face_length": -0.5, "neck_transition": -0.4,
        },
    },
    # ---- masculine --------------------------------------------------
    "masc_a": {
        "intent": "square heavy — wide angular jaw, chin mass, "
                  "heavy low brow, larger nose, thick neck",
        "family": "masculine",
        "params": {
            "jaw_width": 0.7, "jaw_angle": 0.6, "chin_width": 0.6,
            "chin_length": 0.3, "chin_projection": 0.4,
            "cheekbone_width": 0.2, "cheekbone_projection": -0.1,
            "cheek_fullness": -0.4, "brow_height": -0.5,
            "brow_depth": 0.6, "eye_spacing": -0.1, "eye_height": -0.2,
            "eye_slant": -0.2, "nose_width": 0.4, "nose_length": 0.3,
            "nose_projection": 0.4, "bridge_height": 0.3,
            "lip_fullness": -0.4,
            "lip_balance": -0.2, "mouth_height": -0.1,
            "philtrum_length": 0.4, "head_width": 0.15,
            "head_depth": 0.3, "head_height": 0.1,
            "cranium_shape": -0.2, "face_length": 0.45,
            "neck_transition": 0.7,
        },
    },
    "masc_b": {
        "intent": "long rugged — long face, projected long chin, "
                  "deepest brow, big high-bridge nose, gaunt "
                  "chiseled cheeks, thin lips",
        "family": "masculine",
        "params": {
            "jaw_width": 0.4, "jaw_angle": 0.3, "chin_width": 0.3,
            "chin_length": 0.6, "chin_projection": 0.6,
            "cheekbone_width": 0.2, "cheekbone_projection": 0.3,
            "cheek_fullness": -0.6, "brow_height": -0.5,
            "brow_depth": 0.7, "eye_spacing": -0.3,
            "eye_height": -0.3, "eye_slant": -0.1, "nose_width": 0.3,
            "nose_length": 0.5, "nose_projection": 0.6,
            "bridge_height": 0.6, "mouth_width": -0.3,
            "lip_fullness": -0.6, "lip_balance": -0.3,
            "mouth_height": -0.2, "philtrum_length": 0.4,
            "head_width": -0.2, "head_depth": 0.2, "head_height": 0.3,
            "cranium_shape": -0.3, "face_length": 0.6,
            "neck_transition": 0.4,
        },
    },
    "masc_c": {
        "intent": "broad blunt — head volume, widest chin, blunt "
                  "wide nose, low brow, wide mouth",
        "family": "masculine",
        "params": {
            "jaw_width": 0.6, "jaw_angle": 0.4, "chin_width": 0.7,
            "chin_length": 0.2, "chin_projection": 0.2,
            "cheekbone_width": 0.1, "cheekbone_projection": -0.3,
            "cheek_fullness": -0.2, "brow_height": -0.5,
            "brow_depth": 0.4, "eye_spacing": 0.4, "eye_height": -0.1,
            "eye_slant": -0.3, "nose_width": 0.6, "nose_length": 0.2,
            "nose_projection": 0.2, "bridge_height": 0.2,
            "mouth_width": 0.5, "lip_fullness": -0.3,
            "lip_balance": -0.1, "mouth_height": 0.1,
            "philtrum_length": 0.2, "head_width": 0.6,
            "head_depth": 0.5, "head_height": -0.1,
            "cranium_shape": -0.4, "face_length": -0.2,
            "neck_transition": 0.6,
        },
    },
    # ---- androgynous (its own identity, not a midpoint) -------------
    "andro_a": {
        "intent": "elongated fine — long narrow head, high "
                  "prominent cheekbones, wide-set eyes, fine "
                  "straight nose with strong bridge, narrow mouth",
        "family": "androgynous",
        "params": {
            "face_length": 0.5, "head_width": -0.4, "head_depth": -0.2,
            "head_height": 0.3, "cranium_shape": 0.5,
            "jaw_width": -0.1, "jaw_angle": 0.2, "chin_width": -0.2,
            "chin_length": 0.4, "cheekbone_width": 0.5,
            "cheekbone_projection": 0.5, "cheek_fullness": -0.4,
            "brow_height": 0.1, "eye_spacing": 0.5, "eye_height": 0.1,
            "nose_width": -0.4, "nose_length": 0.3,
            "nose_projection": 0.1, "bridge_height": 0.4,
            "mouth_width": -0.1, "lip_fullness": 0.1,
            "philtrum_length": 0.2,
        },
    },
    "andro_b": {
        "intent": "angular neutral — angular narrow jaw, widest "
                  "cheekbones, low cheek fat, level close-set eyes, "
                  "strong bridge",
        "family": "androgynous",
        "params": {
            "jaw_angle": 0.5, "chin_width": -0.1,
            "chin_length": 0.1, "chin_projection": 0.1,
            "cheekbone_width": 0.6, "cheekbone_projection": 0.2,
            "cheek_fullness": -0.5,
            "eye_spacing": -0.3, "eye_height": 0.2, "eye_slant": -0.2,
            "nose_width": 0.1, "nose_length": 0.3,
            "nose_projection": 0.3, "bridge_height": 0.5,
            "mouth_width": -0.1, "lip_fullness": -0.1,
            "lip_balance": -0.1, "mouth_height": -0.2,
            "philtrum_length": 0.1, "head_width": -0.2,
            "head_depth": 0.1, "head_height": 0.2,
            "cranium_shape": 0.1, "face_length": 0.2,
        },
    },
    "andro_c": {
        "intent": "compact neutral — shorter rounder cranium, "
                  "close-set slightly tilted eyes, moderate "
                  "features, wider mouth",
        "family": "androgynous",
        "params": {
            "face_length": -0.25, "head_width": 0.4, "head_depth": -0.5,
            "head_height": -0.3, "cranium_shape": 0.5,
            "jaw_width": -0.35, "jaw_angle": -0.2, "chin_width": -0.1,
            "chin_length": -0.2,
            "chin_projection": 0.3, "cheekbone_width": -0.35,
            "cheekbone_projection": 0.4, "brow_height": 0.2,
            "brow_depth": 0.3, "eye_spacing": -0.4, "eye_height": -0.2,
            "eye_slant": 0.3, "nose_width": -0.3, "nose_length": -0.2,
            "nose_projection": 0.3, "bridge_height": 0.1,
            "mouth_width": 0.5, "lip_fullness": 0.3,
            "lip_balance": -0.2, "mouth_height": 0.2,
            "philtrum_length": -0.1, "neck_transition": 0.1,
        },
    },
}

FAMILIES = ("feminine", "masculine", "androgynous")

# HISTORICAL pre-gate provisional map (SUPERSEDED by
# APPROVED_MACROS): the reviewed S3-C pack's four-head sheet was
# generated with these A-candidates as a labeled convenience.
PROVISIONAL_MACROS = {
    "feminine": "fem_a",
    "masculine": "masc_a",
    "androgynous": "andro_a",
}


def resolve_macro(family: str) -> dict:
    """APPROVED macro -> the selected candidate's validated full
    28-component vector. Pure deterministic resolution; the macros
    are curated presentation presets, not biological classifiers."""
    if family not in APPROVED_MACROS:
        raise PresetError(f"unknown anchor macro {family!r}")
    return resolve(APPROVED_MACROS[family])

# The PROPOSED identity-separation floors (FACTORY PRODUCTION
# STANDARD — PROPOSED; ratified only at GATE-M1B-ANCHORS, never
# lowered, never tuned to). Their intended role is the FINALIST
# anchor-pair separation judged at the gate; here they are computed
# and REPORTED for every pair as evidence.
SEP_MAX_FLOOR = 0.05
SEP_KEY_FLOOR = 0.02
SEP_KEY_COUNT = 5
# Machine ELIMINATION uses a deliberately weaker OBVIOUS-COLLAPSE
# criterion (nearly indistinguishable under the frozen instrument):
# a pair with max |delta| under OBVIOUS_MAX and fewer than
# OBVIOUS_KEYS keys over the key floor. The mission grants the
# machine only "obviously collapsed" eliminations — choosing among
# distinguishable candidates is Gary's, and a candidate that misses
# the PROPOSED floors is flagged in the report, not silently killed
# (measured: coordinated masculine morphology moves real geometry
# ~9 mm yet cancels in several RATIO keys — the floors evaluation in
# the pack carries that evidence to the gate).
OBVIOUS_MAX = 0.03
OBVIOUS_KEYS = 3


class PresetError(RuntimeError):
    pass


def resolve(name: str) -> dict:
    """Candidate name -> validated full 28-component vector (copy).
    Pure vector resolution; no geometry lives here."""
    if name not in ANCHOR_CANDIDATES:
        raise PresetError(f"unknown anchor candidate {name!r}")
    return face_morphology.validate_params(
        dict(ANCHOR_CANDIDATES[name]["params"]))


def validate_candidate_vectors() -> list[dict]:
    """Design-rule battery over the authored literals."""
    checks = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    for cname, cand in sorted(ANCHOR_CANDIDATES.items()):
        params = cand["params"]
        unknown = sorted(set(params) - set(face_morphology.PARAM_SPECS))
        check(f"{cname}:known_fields", not unknown, [], unknown)
        out_of_range = sorted(n for n, v in params.items()
                              if not (-1.0 <= v <= 1.0))
        check(f"{cname}:in_range", not out_of_range, [], out_of_range)
        thin = sorted(n for n in THIN_HEADROOM_FIELDS
                      if abs(params.get(n, 0.0)) > THIN_HEADROOM_MAX
                      + 1e-9)
        check(f"{cname}:thin_headroom_respected", not thin, [], thin)
        strong = [n for n in SUBNASALE_CLIFF_FIELDS
                  if abs(params.get(n, 0.0)) > 0.5]
        check(f"{cname}:subnasale_stack_bounded", len(strong) <= 2,
              "<= 2 cliff members above |0.5|", strong)
        check(f"{cname}:mouth_up_philtrum_crush_avoided",
              not (params.get("mouth_height", 0.0) > 0.5
                   and params.get("philtrum_length", 0.0) < -0.5),
              "never mouth_height>+0.5 with philtrum<-0.5",
              [params.get("mouth_height", 0.0),
               params.get("philtrum_length", 0.0)])
        check(f"{cname}:family_known", cand["family"] in FAMILIES,
              FAMILIES, cand["family"])
        check(f"{cname}:has_intent", bool(cand.get("intent")),
              "non-empty intent", bool(cand.get("intent")))
    for family, target in PROVISIONAL_MACROS.items():
        check(f"macro_{family}:resolves", target in ANCHOR_CANDIDATES,
              "known candidate", target)
        check(f"macro_{family}:same_family",
              ANCHOR_CANDIDATES[target]["family"] == family,
              family, ANCHOR_CANDIDATES[target]["family"])
    return checks


# ---------------------------------------------------------------------------
# Separation evidence (the frozen 14-key instrument; floors PROPOSED)
# ---------------------------------------------------------------------------


def separation(desc_a: dict, desc_b: dict) -> dict:
    """Pairwise separation between two descriptor dicts (the frozen
    normalized keys): max |delta| and the count above the key floor,
    evaluated against the PROPOSED floors (reported, not ratified)."""
    na, nb = desc_a["normalized"], desc_b["normalized"]
    deltas = {k: abs(na[k] - nb[k]) for k in na}
    max_key = max(deltas, key=lambda k: deltas[k])
    over = sorted(k for k, d in deltas.items() if d > SEP_KEY_FLOOR)
    return {
        "max_delta": round(deltas[max_key], 6),
        "max_key": max_key,
        "keys_over_floor": len(over),
        "over_keys": over,
        "meets_proposed_floors": (deltas[max_key] >= SEP_MAX_FLOOR
                                  and len(over) >= SEP_KEY_COUNT),
        "obvious_collapse": (deltas[max_key] < OBVIOUS_MAX
                             and len(over) < OBVIOUS_KEYS),
    }


def evaluate_candidates(descriptors_by_name: dict) -> dict:
    """Machine ELIMINATION evidence over {name: descriptor-dict}
    including 'canonical'. A candidate collapsing toward canonical
    (below the PROPOSED floors) or toward another FAMILY's candidate
    is flagged ELIMINATED; within-family similarity is allowed
    (candidates are alternatives). Machine logic never ranks the
    survivors — Gary selects at the gate."""
    names = [n for n in sorted(descriptors_by_name) if n != "canonical"]
    matrix = {}
    for i, a in enumerate(["canonical"] + names):
        for b in (["canonical"] + names)[i + 1:]:
            matrix[f"{a}|{b}"] = separation(
                descriptors_by_name[a], descriptors_by_name[b])
    verdicts = {}
    for name in names:
        fam = ANCHOR_CANDIDATES[name]["family"]
        anti = matrix[f"canonical|{name}"]
        collapse_flags = []
        floor_misses = []
        for other in names:
            if other == name:
                continue
            if ANCHOR_CANDIDATES[other]["family"] == fam:
                continue
            key = (f"{name}|{other}" if f"{name}|{other}" in matrix
                   else f"{other}|{name}")
            if matrix[key]["obvious_collapse"]:
                collapse_flags.append(other)
            elif not matrix[key]["meets_proposed_floors"]:
                floor_misses.append(other)
        eliminated = anti["obvious_collapse"] or bool(collapse_flags)
        reasons = []
        if anti["obvious_collapse"]:
            reasons.append("obviously collapsed toward canonical")
        if collapse_flags:
            reasons.append("obviously collapsed toward another "
                           "family: " + ", ".join(collapse_flags))
        verdicts[name] = {
            "family": fam,
            "anti_collapse_vs_canonical": anti,
            "meets_proposed_floors_vs_canonical":
                anti["meets_proposed_floors"],
            "cross_family_floor_misses": floor_misses,
            "cross_family_collapse": collapse_flags,
            "eliminated": eliminated,
            "reasons": reasons,
        }
    return {"matrix": matrix, "verdicts": verdicts,
            "floors": {"label": "FACTORY PRODUCTION STANDARD - "
                                "PROPOSED",
                       "max_floor": SEP_MAX_FLOOR,
                       "key_floor": SEP_KEY_FLOOR,
                       "key_count": SEP_KEY_COUNT,
                       "status": "PROPOSED — evaluated as evidence; "
                                 "ratified only at GATE-M1B-ANCHORS"}}


# ---------------------------------------------------------------------------
# Supplementary profile measures (review evidence — NOT canonical
# descriptor keys; a later gate may promote them explicitly)
# ---------------------------------------------------------------------------


def profile_measures(body: dict, face_doc: dict, ctx: dict) -> dict:
    verts = [tuple(v) for v in body["verts"]]
    sets = face_doc["sets"]

    def cy(name):
        return face_audit.centroid_fsum(verts, sets[name])[1]

    chin_y = cy("chin")
    tip_y = cy("nose_tip")
    brow_y = (cy("brow_mid.L") + cy("brow_mid.R")) / 2.0
    lip_y = (cy("lip_upper_center") + cy("lip_lower_center")) / 2.0
    forehead_y = cy("forehead")
    root_y = cy("nose_root")
    dom_ys = [verts[v][1] for v in ctx["domain"]]
    head_depth = max(dom_ys) - min(dom_ys)
    cran_ys = [verts[v][1] for v in ctx["domain"]
               if verts[v][2] > ctx["eye_z"] + 0.04]
    return {
        "note": "review evidence only — NOT canonical descriptor "
                "keys (forwardness = -y, meters)",
        "chin_forward_m": round(-chin_y, 6),
        "nose_tip_forward_m": round(-tip_y, 6),
        "nose_root_forward_m": round(-root_y, 6),
        "brow_forward_m": round(-brow_y, 6),
        "lip_forward_m": round(-lip_y, 6),
        "forehead_forward_m": round(-forehead_y, 6),
        "head_depth_m": round(head_depth, 6),
        "cranium_depth_m": round(max(cran_ys) - min(cran_ys), 6),
    }


# ---------------------------------------------------------------------------
# The full candidate evaluation (battery + descriptors + evidence)
# ---------------------------------------------------------------------------


def evaluate_all(base: dict, landmarks_v1: dict, face_doc: dict,
                 sym: dict, ctx=None, with_bodies: bool = False) -> dict:
    """Run every candidate (plus canonical) through the complete
    face-morphology battery; return per-candidate results, the
    descriptor/separation evidence, and the profile measures."""
    if ctx is None:
        ctx = face_morphology.build_context(base, landmarks_v1,
                                            face_doc, sym)
    vectors = {"neutral": {}}
    for name in sorted(ANCHOR_CANDIDATES):
        vectors[name] = dict(ANCHOR_CANDIDATES[name]["params"])
    results = face_morphology.run_sweep(
        base, landmarks_v1, face_doc, sym, ctx=ctx,
        with_bodies=True, vectors=vectors)
    descriptors = {"canonical": results["neutral"]["descriptors"]}
    profiles = {"canonical": profile_measures(
        results["neutral"]["body"], face_doc, ctx)}
    for name in sorted(ANCHOR_CANDIDATES):
        descriptors[name] = results[name]["descriptors"]
        profiles[name] = profile_measures(results[name]["body"],
                                          face_doc, ctx)
    evaluation = evaluate_candidates(descriptors)
    if not with_bodies:
        for entry in results.values():
            entry.pop("body", None)
    return {
        "version": FACE_PRESETS_VERSION,
        "selection_status": SELECTION_STATUS,
        "results": results,
        "descriptors": descriptors,
        "profiles": profiles,
        "evaluation": evaluation,
    }
