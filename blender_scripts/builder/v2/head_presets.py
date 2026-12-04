"""LB-2R1 frozen head-correction candidates (pure parameter data).

The head sibling of `body_presets`: each candidate is NOTHING but a
named override vector over the `feline_head` engine defaults plus
design-intent metadata. There is no candidate-specific geometry code,
no conditional and no per-candidate topology anywhere — the same
engine, the same lattice, the same weld; the VECTOR is the candidate.
That is what makes A/B/C comparable at a visual gate.

WHY THIS EXISTS (LB-2R1): Gary REJECTED the LB-2 (`feline-head-1.0.0`)
head at the visual gate. The engineering was sound — exact weld,
deterministic generation, manifold mesh, frozen 54-core skeleton,
S4-ready sockets, real oral cavity — but the PROPORTIONS were wrong:

    rear cranium 87.1 mm deep vs 61.7 mm of face projection
    (ratio 1.41 — a capsule with a face pasted on the front)
    ears 161.2 x 87.3 mm (1.85 tall:wide — rabbit, not Sphynx)

Every candidate here attacks exactly those measurements. The shared
correction (applied by all three) is:

  - REAR CRANIUM cut back hard and the volume moved up and out
    instead of backward (`back_depth_*` down, `axis_y_drift` almost
    removed, new `skullbase_tuck` carving the occiput-to-neck curve);
  - FOREHEAD given a real slope (front depth falls from the brow to
    the crown instead of standing near-vertical);
  - FACE widened (`cheek_/cranium_/jaw_half_width` up);
  - MUZZLE strengthened and widened, whisker pads enlarged;
  - JAW broadened, with a new `gonial_swell` posterior jaw corner so
    the jaw stops tapering into a narrow human chin;
  - EARS shortened, rooted wider and farther laterally, flared
    outward instead of standing as parallel vertical blades;
  - ORBITAL region de-pinched: wider inter-orbital bridge and a much
    gentler socket funnel (`eye_socket_shrink` 0.42 -> ~0.30).

NOTHING above is allowed to touch what the gate already validated:
the approved Body A, the weld ring and its correspondence, the frozen
54-core skeleton, exact bilateral symmetry, determinism, the real
oral cavity, S4 socket semantics, the pierce-anchor concept, or the
originality rules. Those are frozen inputs, not candidate variables —
`validate_candidates()` enforces it field by field.

NO candidate is preselected. Gary alone judges at
GATE-LB2R1-HEAD-FOUNDATION.
"""

from __future__ import annotations

from builder.v2 import base_data, feline_head as fh

HEAD_PRESETS_VERSION = "lb2r1-head-candidates-1.0.0"
MILESTONE = "LB-2R1"
FREEZE_STATUS = ("FROZEN — approved INPUTS for the LB-2R1 head "
                 "correction; NO candidate preselected; Gary is the "
                 "visual gate")

# Fields a candidate may NEVER move: they are the contracts the LB-2
# engineering gate already validated. Overriding one is a refusal.
LOCKED_FIELDS = (
    "weld_blend_end",        # the weld band itself
    "eye_socket_radius",     # S4 reserved eyeball
    "eye_lid_clearance",     # S4 lid clearance
    "eye_socket_rings",      # socket topology
    "mouth_rings",           # oral-cavity topology
    "mouth_depth",           # the real oral cavity
    "ear_pierce_t",          # pierce-anchor zone
)

# The correction every candidate shares (the diagnosis, applied once).
SHARED_CORRECTION = {
    # rear cranium: stop the capsule
    "back_depth_low": 0.0520,
    "back_depth_crown": 0.0250,
    "front_depth_crown": 0.0200,
    "axis_y_drift": 0.0040,
    # tuck placed ABOVE the weld band and given a long falloff, or it
    # steps against the blend and leaves a shelf under the jaw
    "skullbase_t": 0.230,
    "skullbase_phi_half": 1.45,
    "skullbase_t_half": 0.215,
    # forehead slope + crown volume
    "crown_half_width": 0.0380,
    "crown_taper_start": 0.800,
    # face plane forward, orbital region de-pinched
    "front_depth_low": 0.0520,
    "orbit_phi": 0.700,
    "orbit_phi_half": 0.470,
    "orbit_depth": 0.0094,
    "bridge_flatten": 0.0090,
    "bridge_phi_half": 0.300,
    "eye_phi": 0.760,
    # the aperture is an almond cut inside a deeper orbital hollow --
    # a large rectangular patch reads as a square window, not an eye
    "eye_phi_half": 0.275,
    "eye_t_half": 0.052,
    "eye_socket_shrink": 0.340,   # gentler than the pinched 0.42
    "eye_rim_recess": 0.0021,
    # muzzle / whisker pads / nose
    "muzzle_phi": 0.620,
    "muzzle_t_half": 0.085,
    "whisker_phi_half": 0.460,
    "nose_project": 0.0092,
    # mouth: wider, for the 15 viseme families
    "mouth_phi_half": 0.470,
    # jaw
    "chin_phi": 0.560,
    "gonial_phi": 1.620,
    "gonial_phi_half": 0.620,
    "gonial_t": 0.235,
    "gonial_t_half": 0.130,
    # ears: shorter, wider-rooted, flared
    "ear_phi": 1.120,
    "ear_t_half": 0.135,
    # widen early and taper gently: a late, deep taper puts a shoulder
    # kink where the widening stops
    "ear_widen_end": 0.300,
    "ear_tip_scale": 0.070,
    # width now comes from the WIDER ROOT, not from ballooning the
    # shell: a large width_scale over an already-wide rim creases
    "ear_rings": 11,
    "ear_thickness": 0.420,
}

CANDIDATES = {
    "lb2r1_a_balanced_sphynx": {
        "candidate_id": "A",
        "display_name": "Balanced Sphynx",
        "intent": "premium balanced feline head — the safe candidate: "
                  "substantially shorter rear cranium, broader feline "
                  "face at moderate cheek width, developed whisker "
                  "pads, a short but genuinely present muzzle, a broad "
                  "jaw transition, and medium-large Sphynx ears that "
                  "are wide at the base and taper naturally with a "
                  "slight outward angle",
        "params": {
            "skull_height": 0.2080,
            "jaw_half_width": 0.0760,
            "cheek_half_width": 0.0950,
            "cranium_half_width": 0.0820,
            "cheek_t": 0.420,
            "cranium_t": 0.700,
            "front_depth_mid": 0.0600,
            "front_depth_high": 0.0455,
            "back_depth_mid": 0.0560,
            "back_depth_high": 0.0500,
            "skullbase_tuck": 0.0105,
            "muzzle_project": 0.0160,
            "whisker_swell": 0.0150,
            "chin_project": 0.0085,
            "gonial_swell": 0.0088,
            "cheekbone_swell": 0.0105,
            "ear_height": 0.1240,
            "ear_phi_half": 0.520,
            "ear_spread": 0.0520,
            "ear_width_scale": 1.860,
        },
    },
    "lb2r1_b_regal_deity": {
        "candidate_id": "B",
        "display_name": "Regal Deity",
        "intent": "elegant alien/deity feline — the strongest cosmic "
                  "read: a slightly taller cranium that grows UPWARD "
                  "rather than backward, a sloped forehead, refined "
                  "cheek planes, a narrow but clearly visible muzzle, "
                  "a pronounced eye region and an elegant jaw; large "
                  "ears, wider and less vertical than the rejected "
                  "blades. Elongated and otherworldly, never human",
        "params": {
            "skull_height": 0.2200,
            "jaw_half_width": 0.0730,
            "cheek_half_width": 0.0945,
            "cranium_half_width": 0.0810,
            "cheek_t": 0.430,
            "cranium_t": 0.720,
            "front_depth_mid": 0.0590,
            "front_depth_high": 0.0430,
            "back_depth_mid": 0.0590,
            "back_depth_high": 0.0530,
            "skullbase_tuck": 0.0098,
            "muzzle_project": 0.0148,
            "muzzle_phi": 0.575,
            "whisker_swell": 0.0132,
            "chin_project": 0.0078,
            "gonial_swell": 0.0072,
            "cheekbone_swell": 0.0118,
            "brow_project": 0.0112,
            "eye_t": 0.512,
            "ear_height": 0.1200,
            "ear_phi_half": 0.510,
            "ear_spread": 0.0480,
            "ear_width_scale": 1.960,
        },
    },
    "lb2r1_c_strong_feline": {
        "candidate_id": "C",
        "display_name": "Strong Feline",
        "intent": "the most obviously feline of the three: shortest "
                  "rear skull, broadest zygomatic/cheek region, "
                  "largest whisker pads, strongest muzzle and widest "
                  "jaw, with somewhat shorter and broader ears — the "
                  "most recognisable feline profile while staying "
                  "lean and elegant, never an animal mascot",
        "params": {
            "skull_height": 0.2020,
            "jaw_half_width": 0.0800,
            "cheek_half_width": 0.1000,
            "cranium_half_width": 0.0840,
            "cheek_t": 0.410,
            "cranium_t": 0.690,
            "front_depth_mid": 0.0615,
            "front_depth_high": 0.0470,
            "back_depth_mid": 0.0530,
            "back_depth_high": 0.0470,
            "skullbase_tuck": 0.0115,
            "muzzle_project": 0.0172,
            "muzzle_phi": 0.660,
            "whisker_swell": 0.0168,
            "whisker_phi_half": 0.490,
            "chin_project": 0.0092,
            "gonial_swell": 0.0102,
            "cheekbone_swell": 0.0125,
            "ear_height": 0.1160,
            "ear_phi_half": 0.560,
            "ear_spread": 0.0560,
            "ear_width_scale": 1.900,
        },
    },
}

CANDIDATE_ORDER = ("lb2r1_a_balanced_sphynx", "lb2r1_b_regal_deity",
                   "lb2r1_c_strong_feline")


class HeadPresetError(RuntimeError):
    pass


def resolve(name: str) -> dict:
    """Candidate name -> the FULL head parameter vector (engine
    defaults + the shared correction + the candidate's own overrides).
    This is the only sanctioned way to consume a candidate."""
    if name not in CANDIDATES:
        raise HeadPresetError(f"unknown LB-2R1 candidate {name!r}")
    params = dict(fh.PARAMS)
    params.update(SHARED_CORRECTION)
    params.update(CANDIDATES[name]["params"])
    unknown = sorted(set(params) - set(fh.PARAMS))
    if unknown:
        raise HeadPresetError(f"unknown head parameters: {unknown}")
    return params


def overrides(name: str) -> dict:
    """Just the deltas this candidate applies to the engine defaults —
    what the comparison record reports."""
    full = resolve(name)
    return {field: value for field, value in sorted(full.items())
            if fh.PARAMS[field] != value}


def spec_document(name: str) -> dict:
    cand = CANDIDATES[name]
    return {
        "milestone": MILESTONE,
        "presets_version": HEAD_PRESETS_VERSION,
        "engine": fh.FELINE_HEAD_VERSION,
        "canonical_revision": base_data.CANONICAL_REVISION,
        "candidate": name,
        "candidate_id": cand["candidate_id"],
        "display_name": cand["display_name"],
        "frozen": True,
        "params": resolve(name),
    }


def vector_digest(name: str) -> str:
    return base_data.sha256_of_canonical(spec_document(name))


def validate_candidates() -> list[dict]:
    """The LB-2R1 design rules: every candidate must actually correct
    the rejected proportions, and none may touch a locked contract."""
    checks = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    rejected = fh.PARAMS_1_0_0
    for cname in CANDIDATE_ORDER:
        cand = CANDIDATES[cname]
        full = resolve(cname)

        touched = sorted(f for f in LOCKED_FIELDS
                         if full[f] != fh.PARAMS[f])
        check(f"{cname}:locked_contracts_untouched", not touched,
              [], touched)

        # the rear capsule must actually shrink
        check(f"{cname}:rear_cranium_reduced",
              full["back_depth_mid"] <= rejected["back_depth_mid"] * 0.85,
              f"<= {rejected['back_depth_mid'] * 0.85:.4f}",
              full["back_depth_mid"])
        # the face must actually widen
        check(f"{cname}:face_widened",
              full["cheek_half_width"]
              >= rejected["cheek_half_width"] * 1.04,
              f">= {rejected['cheek_half_width'] * 1.04:.4f}",
              full["cheek_half_width"])
        # the muzzle must actually strengthen
        check(f"{cname}:muzzle_strengthened",
              full["muzzle_project"]
              >= rejected["muzzle_project"] * 1.15,
              f">= {rejected['muzzle_project'] * 1.15:.4f}",
              full["muzzle_project"])
        # the jaw must actually broaden, with a real gonial corner
        check(f"{cname}:jaw_broadened",
              full["jaw_half_width"] > rejected["jaw_half_width"]
              and full["gonial_swell"] > 0.0,
              "wider jaw + gonial corner",
              {"jaw": full["jaw_half_width"],
               "gonial": full["gonial_swell"]})
        # the ears must actually shorten and widen, and flare
        check(f"{cname}:ears_shortened",
              full["ear_height"] <= rejected["ear_height"] * 0.85,
              f"<= {rejected['ear_height'] * 0.85:.4f}",
              full["ear_height"])
        check(f"{cname}:ear_roots_widened",
              full["ear_phi_half"]
              >= rejected["ear_phi_half"] * 1.20,
              f">= {rejected['ear_phi_half'] * 1.20:.4f}",
              full["ear_phi_half"])
        check(f"{cname}:ears_flared",
              full["ear_spread"] > rejected["ear_spread"],
              f"> {rejected['ear_spread']}", full["ear_spread"])
        # the forehead must actually slope back
        check(f"{cname}:forehead_slopes",
              full["front_depth_high"] < full["front_depth_mid"],
              "front_depth_high < front_depth_mid",
              {"mid": full["front_depth_mid"],
               "high": full["front_depth_high"]})
        # the neck transition must stop being a cylinder
        check(f"{cname}:skullbase_tucked",
              full["skullbase_tuck"] > 0.0, "> 0",
              full["skullbase_tuck"])
        # the orbital funnel must be gentler than the pinched one
        check(f"{cname}:orbit_depinched",
              full["eye_socket_shrink"]
              < rejected["eye_socket_shrink"],
              f"< {rejected['eye_socket_shrink']}",
              full["eye_socket_shrink"])
        check(f"{cname}:has_intent", bool(cand.get("intent")),
              "non-empty intent", bool(cand.get("intent")))

    ids = [CANDIDATES[c]["candidate_id"] for c in CANDIDATE_ORDER]
    check("candidate_ids_unique_abc", ids == ["A", "B", "C"],
          ["A", "B", "C"], ids)
    names = [CANDIDATES[c]["display_name"] for c in CANDIDATE_ORDER]
    check("display_names_unique", len(set(names)) == len(names),
          "unique", names)
    # the three must be visually distinguishable from one another
    for i, a in enumerate(CANDIDATE_ORDER):
        for b in CANDIDATE_ORDER[i + 1:]:
            pa, pb = resolve(a), resolve(b)
            differing = sorted(f for f in pa if pa[f] != pb[f])
            check(f"{a}|{b}:differentiated", len(differing) >= 8,
                  ">= 8 differing fields",
                  {"count": len(differing), "fields": differing[:12]})
    return checks


# ---------------------------------------------------------------------------
# K-ASSEMBLE (AF-R6) — the head-module registry
# ---------------------------------------------------------------------------
#
# Everything above this line is the LB-2R1 CANDIDATE mechanism: one
# engine (`feline_head`), many parameter VECTORS. It answers "which
# feline head".
#
# This section answers a different question — "WHICH HEAD MODULE" —
# because Kairo is a third head module and not a fourth vector. The
# distinction matters: a vector cannot change topology, and
# `kairo_head` has crown growths, an oral cavity and an ear shell that
# `feline_head` has no parameters for.
#
# THE SELECTION MECHANISM ALREADY EXISTED AND IS NOT INVENTED HERE.
# `beeruz_assembly.build_beeruz_avatar(head_module=...)` has taken an
# injected head module since LB-2R2. What did NOT exist is a way to
# NAME one: every caller in the repo (rc1/rc1g tools, authoring
# scripts, tests) passes an imported Python object. That is fine for a
# test and useless for a spec, a CLI flag or a render lane's manifest.
# This registry is the NAME -> MODULE half, and nothing else.

HEAD_REGISTRY_VERSION = "af-r6-head-registry-1.0.0"

#: The duck-typed contract `beeruz_assembly` actually requires of a
#: head module. It was never written down; it is recorded here because
#: `kairo_head` satisfies all of it EXCEPT the pole key (see
#: `POLE_KEYS`), and that gap is only reachable on the WEIGHTED path —
#: which is why 63 green head tests never saw it.
HEAD_MODULE_CONTRACT = {
    "attributes": ("MERIDIANS", "PARAMS", "build_head", "k_to_j"),
    "build_head_returns": ("verts", "faces", "regions",
                           "interface_slots", "grid_rows", "params",
                           "metadata"),
    "pole_key": "one of POLE_KEYS — the skull-cap pole vertex",
}

#: The same concept under two names. `feline_head`/`feline_head2` call
#: the single centreline vertex at the top of the skull cap
#: `crown_index`; `kairo_head` calls it `apex_index`, because for Kairo
#: "crown" is already taken by the asymmetric bone growths (the
#: `crown_growth` region). Both are the x==0 pole of the cap and both
#: are pinned to a pure `Head` weight by the assembly. Read the pole
#: through `head_pole_index()` and never by a literal key.
POLE_KEYS = ("crown_index", "apex_index")


def _head_modules():
    """Imported lazily so this registry keeps `head_presets`' LB-2R1
    import surface (`feline_head` only) at module load time."""
    from builder.v2 import feline_head2, kairo_head
    return {"feline_head2": feline_head2, "kairo_head": kairo_head}


HEAD_MODULES = {
    "feline-head-1.1.0": {
        "module": "feline_head",
        "milestone": "LB-2R1",
        "status": "REJECTED at GATE-LB2R1 — kept for reproduction only",
        "character": "lord-beeruz",
        "presets": "the LB-2R1 CANDIDATES above",
    },
    "feline-head-2.0.0": {
        "module": "feline_head2",
        "milestone": "LB-2R2",
        "status": "the Beeruz production head",
        "character": "lord-beeruz",
        "presets": None,
    },
    "kairo-head-1.0.0": {
        "module": "kairo_head",
        "milestone": "AF-R2",
        "status": "integrated; never yet built into a whole avatar",
        "character": "kairo",
        "presets": "CROWN_LADDER — GD-K-4 is OPEN, Gary picks",
    },
}

#: The spec-facing name for Kairo, in ONE place, so a spec patch, a
#: doc and a render lane cannot drift apart.
KAIRO_HEAD_NAME = "kairo-head-1.0.0"


class HeadModuleError(RuntimeError):
    """A refusal: an unknown head module, rung or parameter."""


def resolve_head_module(name: str):
    """Head-module NAME -> the imported module object that
    `build_beeruz_avatar(head_module=...)` already accepts."""
    if name not in HEAD_MODULES:
        raise HeadModuleError(
            f"unknown head module {name!r}; known: "
            f"{sorted(HEAD_MODULES)}")
    attr = HEAD_MODULES[name]["module"]
    if attr == "feline_head":
        return fh
    return _head_modules()[attr]


def head_pole_index(head: dict):
    """The skull-cap pole vertex of a BUILT head, whichever name the
    module used. Returns None if the module publishes neither — which
    is a contract violation to report, not a default to paper over."""
    for key in POLE_KEYS:
        if key in head:
            return head[key]
    return None


def crown_ladder(name: str = KAIRO_HEAD_NAME) -> tuple:
    """The rungs a render lane shoots. Data, never a ranking."""
    module = resolve_head_module(name)
    ladder = getattr(module, "CROWN_LADDER", None)
    if ladder is None:
        raise HeadModuleError(
            f"head module {name!r} has no crown ladder")
    return tuple(dict(step) for step in ladder)


def crown_rung_ids(name: str = KAIRO_HEAD_NAME) -> tuple:
    return tuple(step["id"] for step in crown_ladder(name))


def resolve_head_params(name: str, rung=None,
                        overrides: dict | None = None) -> dict:
    """Head-module name (+ optional ladder RUNG ID + optional explicit
    overrides) -> the parameter dict for `build_beeruz_avatar`.

    `rung` is the whole point: it lets a render lane ask for
    `K-CROWN-E` BY NAME instead of hard-coding 0.80, so all five
    pictures can be shot without editing code. Selecting a rung picks
    a CANDIDATE and decides nothing."""
    module = resolve_head_module(name)
    params = dict(module.PARAMS)
    if rung is not None:
        ladder = {step["id"]: step for step in crown_ladder(name)}
        if rung not in ladder:
            raise HeadModuleError(
                f"unknown crown rung {rung!r} for {name!r}; known: "
                f"{sorted(ladder)}")
        params["crown_asymmetry"] = ladder[rung]["asymmetry"]
    if overrides:
        unknown = sorted(set(overrides) - set(module.PARAMS))
        if unknown:
            raise HeadModuleError(f"unknown head parameters: {unknown}")
        params.update(overrides)
    return params


def head_selection(name: str, rung=None,
                   overrides: dict | None = None) -> dict:
    """Everything a build needs in order to select a head BY NAME —
    exactly what a `head` object in the spec would carry once the
    schema has a field for one (docs/r6/KAIRO-ASSEMBLY.md).

    `crown_decision_decided` is deliberately reported: a selection
    carrying an UNDECIDED crown magnitude is a candidate, and a report
    that lost that distinction would let a picture become an
    approval."""
    module = resolve_head_module(name)
    entry = HEAD_MODULES[name]
    params = resolve_head_params(name, rung, overrides)
    ladder_ids = ()
    decided = None
    if getattr(module, "CROWN_LADDER", None) is not None:
        ladder_ids = crown_rung_ids(name)
        decided = bool(getattr(module, "CROWN_ASYMMETRY_DECIDED",
                               False))
    return {
        "registry_version": HEAD_REGISTRY_VERSION,
        "head": name,
        "module": entry["module"],
        "milestone": entry["milestone"],
        "character": entry["character"],
        "crown_rung": rung,
        "crown_ladder": list(ladder_ids),
        "crown_decision": getattr(module, "CROWN_DECISION", None),
        "crown_decision_decided": decided,
        "params": params,
    }


def selection_digest(name: str, rung=None,
                     overrides: dict | None = None) -> str:
    return base_data.sha256_of_canonical(
        head_selection(name, rung, overrides))


def validate_head_registry() -> list:
    """The registry's own rules, in the same shape as
    `validate_candidates()`: every claim is a named check carrying the
    value that proves it."""
    checks = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    for name in sorted(HEAD_MODULES):
        module = resolve_head_module(name)
        version = next(
            (getattr(module, attr) for attr in dir(module)
             if attr.endswith("_VERSION")), None)
        check(f"{name}:name_is_the_module_version", version == name,
              name, version)
        missing = [attr for attr in HEAD_MODULE_CONTRACT["attributes"]
                   if not hasattr(module, attr)]
        check(f"{name}:satisfies_the_module_contract", not missing,
              [], missing)
        check(f"{name}:meridians_are_the_frozen_weld_width",
              module.MERIDIANS == 54, 54, module.MERIDIANS)

    rungs = crown_ladder(KAIRO_HEAD_NAME)
    check("kairo:ladder_has_five_rungs", len(rungs) == 5, 5, len(rungs))
    ids = [step["id"] for step in rungs]
    check("kairo:rung_ids_unique", len(set(ids)) == len(ids),
          "unique", ids)
    values = [step["asymmetry"] for step in rungs]
    check("kairo:ladder_ascends",
          values == sorted(values) and len(set(values)) == len(values),
          "strictly ascending", values)
    for rung, expected in zip(ids, values):
        params = resolve_head_params(KAIRO_HEAD_NAME, rung)
        check(f"kairo:{rung}_is_selectable_by_name",
              params["crown_asymmetry"] == expected, expected,
              params["crown_asymmetry"])
    module = resolve_head_module(KAIRO_HEAD_NAME)
    check("kairo:crown_magnitude_is_still_garys",
          getattr(module, "CROWN_ASYMMETRY_DECIDED") is False,
          "GD-K-4 OPEN — the registry must not answer it",
          getattr(module, "CROWN_ASYMMETRY_DECIDED"))
    selection = head_selection(KAIRO_HEAD_NAME)
    check("kairo:selection_carries_no_colour",
          "material" not in selection and "materials" not in selection,
          "no material key", sorted(selection))
    return checks
