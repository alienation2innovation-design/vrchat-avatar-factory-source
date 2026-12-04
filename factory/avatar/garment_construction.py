"""GARMENT-CONSTRUCTION state (factory-wide, Gary 2026-10-11): every avatar's visible clothing, cuffs, garments, trim and wearable ornaments must come from a real garment-construction workflow.

    PAINTED_REGION     the garment exists only as a material region of another mesh (no separate object)
    EXTRACTED_SHELL    a separate object exists but it is a copy / cut of the body surface, a primitive, thin or unfinished, on the legacy atlas, or without a bound form authority
    GARMENT_DRAFT      a real construction (source-bound, modeled thickness and boundaries, own UVs and material) that still lacks quality, evidence or Gary's verdict
    COMPLETED_GARMENT  GARMENT_DRAFT + every quality threshold + ownership of seams/trim/closures/ornament mounts + matched captures + deformation results + Gary's EXACT visual verdict bound to these bytes

Only COMPLETED_GARMENT satisfies garment coverage for baseline, export, Unity, certification or release.  Completion is NEVER inferred from mesh separation, closed topology, material assignment, coverage, hash preservation or passing structural tests: the last
requirement is a console verdict (GATE-GARMENT-COMPLETION-VISUAL) whose bindings must equal the digest of the garments in the record.

The record (`af-garment-construction/1`) is written from MEASUREMENTS (blender_scripts/qa/lordz_garment_census.py + tools); the state is DERIVED here and the record's own `state` label is ignored.  Recipe: contracts/recipes/garment-production.json.
This module judges a record; it measures and writes nothing."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

SCHEMA = "af-garment-construction/1"
STATES = ("PAINTED_REGION", "EXTRACTED_SHELL", "GARMENT_DRAFT", "COMPLETED_GARMENT")
RECIPE = "garment-production"
RECIPE_VERSION = "1.0.0"
GATE = "GATE-GARMENT-COMPLETION-VISUAL"
KINDS = ("cuff", "vest", "stole", "belt", "trousers", "borders", "armband")
#: Lord Z's required components (the product's own list lives in PROJECT.json#/garment_policy; this is the default)
REQUIRED_COMPONENTS = {"cuff_left": "cuff", "cuff_right": "cuff", "armband_left": "armband", "armband_right": "armband", "vest_shoulders": "vest", "stole_panels": "stole", "belt_medallion": "belt", "trousers": "trousers",
                       "gold_borders_mounts": "borders"}
DERIVATIONS_REFUSED = ("EXTRACTED_BODY_SHELL", "PAINTED_REGION", "PROCEDURAL_PRIMITIVE", "BODY_SURFACE_COPY", "LEGACY_MESH_PRESERVED")
# ---- thresholds
QUAD_FRACTION_MIN = 0.85
NGON_FRACTION_MAX = 0.02
VALENCE_IRREGULAR_MAX = 0.15
BODY_COINCIDENT_MAX = 0.02
THICKNESS_MIN_MM = {"cuff": 2.0, "armband": 2.0, "vest": 1.5, "stole": 1.5, "belt": 2.0, "trousers": 1.5, "borders": 1.0}
NO_WALL_MAX = 0.005   # share of wall polygons allowed to meet no opposing wall
RIM_BEVEL_SEGMENTS_MIN = 2
TEXEL_DENSITY_CV_MAX = 0.35
UV_PADDING_MIN_TEXELS = 4
TEXTURE_MIN_SIDE = 2048
DENSITY_FRACTION_OF_REFERENCE = 0.80
REFERENCE_TEXEL_DENSITY = 12_076_868.0       # candidate04's own torso density at 8192
PENETRATION_P99_MM, PENETRATION_MAX_MM = 0.5, 2.0
CONTACT_FRACTION_MIN = 0.02
FLOATING_FRACTION_MAX = {"cuff": 0.02, "armband": 0.02, "vest": 0.05, "belt": 0.02, "trousers": 0.60, "stole": 0.60, "borders": 0.10}
CLIPPING_MAX_MM = 2.0
FORM_DEVIATION_P99_MM_MAX = 12.0             # garment form vs its approved Meshy source (measured, recorded; fitted-to-body garments differ by design)
REQUIRED_TEXTURES = ("basecolor", "normal", "metallic", "smoothness")
REQUIRED_CAPTURE_KINDS = ("textured", "clay", "wireframe")
REQUIRED_CAPTURE_VIEWS = ("front", "back", "side", "oblique", "arm_down", "elbow_bent")
OWNERSHIP_KEYS = ("seams", "trim", "closures", "ornament_mounts")
REQUIRED_POSES = {"cuff": ("wrist_flexion", "wrist_extension", "forearm_twist"), "armband": ("arm_raise_lateral", "elbow_flex_90"), "vest": ("arm_raise_front", "arm_raise_lateral", "arm_raise_overhead"),
                  "stole": ("hip_flex", "arm_raise_lateral"), "belt": ("hip_flex",), "trousers": ("hip_flex", "knee_flex"), "borders": ("hip_flex",)}


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _sha(x) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def shell_problems(comp, *, legacy_texture_hashes=frozenset()) -> list:
    """Why `comp` is not even a GARMENT_DRAFT: it is no separate mesh, or it is a shell / copy / primitive / legacy mesh, thin or unfinished, on the legacy atlas, or without a bound approved form authority."""
    if not isinstance(comp, dict):
        return ["the component record is not an object"]
    kind = comp.get("kind")
    if kind not in KINDS:
        return [f"unknown component kind {kind!r}"]
    if not comp.get("object"):
        return ["no separate mesh object: a painted material region of another mesh is not a garment"]
    out = []
    if comp.get("derivation") in DERIVATIONS_REFUSED:
        out.append(f"derivation {comp.get('derivation')!r} is a painted region / extracted body shell / primitive / preserved legacy mesh, never a construction")
    src = comp.get("source") or {}
    fd = src.get("form_deviation_mm")
    if not (src.get("id") and src.get("path") and _sha(src.get("sha256")) and src.get("objects") and isinstance(fd, dict) and _num(fd.get("p99"))):
        out.append("no approved form authority: the garment must bind its Meshy 3D source (id, path, sha256, object or face set) and carry a measured form deviation")
    elif fd["p99"] > FORM_DEVIATION_P99_MM_MAX:
        out.append(f"the garment does not follow its approved source: form deviation p99 {fd['p99']:.1f} mm > {FORM_DEVIATION_P99_MM_MAX} mm")
    t = comp.get("topology") or {}
    if _num(t.get("body_coincident_vertex_fraction")) and t["body_coincident_vertex_fraction"] > BODY_COINCIDENT_MAX:
        out.append(f"{t['body_coincident_vertex_fraction']:.0%} of the vertices lie on the body surface: an extracted body shell, not a garment")
    th = comp.get("thickness") or {}
    if not (_num(th.get("min_mm")) and _num(th.get("rim_bevel_segments_min")) and isinstance(th.get("closed_walls"), bool)):
        out.append("thickness and boundaries are not measured (min thickness, rim bevel segments, closed inner and outer walls)")
    else:
        if th["min_mm"] < THICKNESS_MIN_MM[kind]:
            out.append(f"too thin: minimum thickness {th['min_mm']:.2f} mm < {THICKNESS_MIN_MM[kind]} mm")
        nw = th.get("no_wall_fraction")
        if not _num(nw):
            out.append("thickness instrument output lacks no_wall_fraction: re-measure with garment_instruments.thickness")
        elif nw > NO_WALL_MAX:
            out.append(f"{nw:.1%} of the wall polygons meet no opposing wall (single sheet, open shell or inverted normals)")
        if th["rim_bevel_segments_min"] < RIM_BEVEL_SEGMENTS_MIN or not th["closed_walls"]:
            out.append("unfinished boundaries: every rim needs a bevel of at least 2 segments and closed inner and outer walls")
    uv, mt = comp.get("uv") or {}, comp.get("materials") or {}
    if uv.get("uses_legacy_atlas") is not False or uv.get("own_uv_set") is not True:
        out.append("the garment does not own its UVs: it uses the fragmented legacy body atlas")
    if not mt.get("name") or mt.get("shared_with_other_objects") is not False:
        out.append("no dedicated material: the material is missing or shared with other objects")
    tex = mt.get("textures") or {}
    for k in REQUIRED_TEXTURES:
        e = tex.get(k)
        if isinstance(e, dict) and e.get("sha256") in legacy_texture_hashes:
            out.append(f"material texture {k} is a legacy body/cuff atlas file, not a dedicated texture")
    return out


RECIPE_PATH = "contracts/recipes/garment-production.json"


def live_recipe(repo_root=None) -> dict:
    """The recipe as it is NOW: {"version", "sha256", "problems"}.  The file is loaded and validated by factory.recipes (a missing, malformed or invalid recipe reports why), its exact version and SHA-256 are read from the bytes on disk,
    and a recipe whose status still says DRAFT is not eligible to certify a completed construction."""
    from pathlib import Path
    from factory import recipes
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    try:
        doc = recipes.load(root, RECIPE_PATH)
    except Exception as exc:                                    # missing / invalid recipe: refuse, never assume
        return {"version": None, "sha256": None, "problems": [f"the {RECIPE} recipe cannot be resolved: {exc}"]}
    bad = []
    if doc.get("recipe_id") != RECIPE:
        bad.append(f"the recipe file is {doc.get('recipe_id')!r}, not {RECIPE!r}")
    if str(doc.get("status") or "").strip().upper().startswith("DRAFT"):
        bad.append(f"the {RECIPE} recipe {doc.get('version')} is still a DRAFT and is not eligible to certify a completed garment")
    return {"version": doc.get("version"), "sha256": doc.get("_sha256"), "problems": bad}


def recipe_problems(method, recipe) -> list:
    """The construction method must name the recipe, the EXACT version this gate declares and the SHA-256 of the live recipe file, and that live recipe must be valid and not draft."""
    m = method if isinstance(method, dict) else {}
    out = []
    if m.get("recipe") != RECIPE or not m.get("derivation"):
        out.append(f"the construction method is not bound to the {RECIPE} recipe (recipe, recipe_version, derivation)")
    out += list(recipe.get("problems") or [])
    if m.get("recipe_version") != RECIPE_VERSION:
        out.append(f"the construction method names recipe version {m.get('recipe_version')!r}; this gate requires exactly {RECIPE_VERSION}")
    if recipe.get("version") != RECIPE_VERSION:
        out.append(f"the live {RECIPE} recipe is version {recipe.get('version')!r}, not the {RECIPE_VERSION} this gate declares")
    if not _sha(recipe.get("sha256")) or m.get("recipe_sha256") != recipe.get("sha256"):
        out.append("the construction method is not bound to the live recipe's current SHA-256 (the recipe changed, or the record never named it)")
    return out


def seen_objects(own, k, e):
    """objects of every OTHER separately modeled feature of this component (a duplicate binding is refused)."""
    return {x.get("object") for kk in OWNERSHIP_KEYS for x in (own.get(kk) or []) if isinstance(x, dict) and x is not e and x.get("object")}


def feature_problems(comp, kind_key, e) -> list:
    """A modeled owned feature is a real object bound by name, mesh digest and material digest.  A feature that is the garment's own geometry (a bevelled rim, a rolled edge) names the garment's object and carries the garment's own digests."""
    if not (isinstance(e, dict) and e.get("id") and e.get("owner") and e.get("modeled") is True):
        return [f"{kind_key} entry {e!r} is not a modeled, owned feature (id, owner, modeled true): a painted seam or trim is not a construction"]
    out = []
    if not e.get("object") or not _sha(e.get("mesh_digest")) or not _sha(e.get("material_digest")):
        out.append(f"{kind_key} feature {e.get('id')!r} is not bound to an object, its mesh digest and its material digest")
        return out
    if e["object"] == comp.get("object"):
        if e["mesh_digest"] != (comp.get("mesh") or {}).get("digest") or e["material_digest"] != (comp.get("materials") or {}).get("material_digest"):
            out.append(f"{kind_key} feature {e['id']!r} claims to be the garment's own geometry but its digests are not the garment's")
    return out


def _leaf_contract():
    """The rank-1 Lord Z contract (Gary: no leaf/cannabis imagery anywhere; Astral Diamond / candidate04 is the appearance).  Unreadable = refused."""
    try:
        return json.loads((Path(__file__).resolve().parents[2] / "contracts/reference/lord-z-final-target.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None


def leaf_problems(appearance, level) -> list:
    """Fail-closed leaf/cannabis rejection at the material, preview and final-candidate levels (see factory.avatar.cuff_source_census.leaf_problems).
    A legacy source hash, an unnamed appearance, an unrun scan or a colour-statistics scan is refused; a green-area percentage never stands in for semantic authority."""
    from factory.avatar import cuff_source_census as CSC
    contract = _leaf_contract()
    if contract is None:
        return [f"{level}: the rank-1 contract cannot be read; refusing rather than passing an unscanned appearance"]
    return CSC.leaf_problems(appearance, level, contract)


def completion_problems(comp, *, legacy_texture_hashes=frozenset(), recipe=None) -> list:
    """Quality and evidence a real construction still needs before it can be COMPLETED (independent of the shell test).  `recipe` is the live recipe resolution (default: read it from the repository now)."""
    if not isinstance(comp, dict) or comp.get("kind") not in KINDS:
        return ["no valid component record"]
    kind = comp["kind"]
    out = []
    for k in ("id", "object", "method"):
        if not comp.get(k) and not isinstance(comp.get(k), dict):
            out.append(f"binding {k} is missing")
    out += recipe_problems(comp.get("method"), live_recipe() if recipe is None else recipe)
    me = comp.get("mesh") or {}
    if not (me.get("object") == comp.get("object") and _sha(me.get("digest"))):
        out.append("the candidate mesh is not bound by object name and digest")
    t = comp.get("topology") or {}
    need = ("faces", "quad_fraction", "ngon_fraction", "non_manifold_edges", "degenerate_faces", "body_coincident_vertex_fraction", "valence_irregular_fraction", "boundary_loops")
    if not all(_num(t.get(k)) for k in need):
        out.append("topology is not measured (faces, quad/ngon fractions, non-manifold edges, degenerate faces, body-coincident vertices, valence irregularity, boundary loops)")
    else:
        if t["quad_fraction"] < QUAD_FRACTION_MIN:
            out.append(f"rough topology: quad share {t['quad_fraction']:.2f} < {QUAD_FRACTION_MIN}")
        if t["ngon_fraction"] > NGON_FRACTION_MAX:
            out.append(f"rough topology: n-gon share {t['ngon_fraction']:.3f} > {NGON_FRACTION_MAX}")
        if t["valence_irregular_fraction"] > VALENCE_IRREGULAR_MAX:
            out.append(f"no intentional edge flow: irregular-valence share {t['valence_irregular_fraction']:.2f} > {VALENCE_IRREGULAR_MAX}")
        if t["non_manifold_edges"] or t["degenerate_faces"]:
            out.append(f"non-manifold edges {t['non_manifold_edges']} / degenerate faces {t['degenerate_faces']} must be 0")
    uv = comp.get("uv") or {}
    if not all(_num(uv.get(k)) for k in ("overlap_texels", "texel_density_cv", "padding_texels_min", "texel_density_per_m2")):
        out.append("UV ownership is not measured (overlap, density spread, padding, density)")
    else:
        if uv["overlap_texels"] > 0:
            out.append(f"overlapping UVs: {uv['overlap_texels']} texels (no unexplained overlap)")
        if uv["texel_density_cv"] > TEXEL_DENSITY_CV_MAX:
            out.append(f"inconsistent texel density: spread {uv['texel_density_cv']:.2f} > {TEXEL_DENSITY_CV_MAX}")
        if uv["padding_texels_min"] < UV_PADDING_MIN_TEXELS:
            out.append(f"island padding {uv['padding_texels_min']} texels < {UV_PADDING_MIN_TEXELS}: fragmented boundaries bleed")
        if uv["texel_density_per_m2"] < DENSITY_FRACTION_OF_REFERENCE * REFERENCE_TEXEL_DENSITY:
            out.append(f"low-resolution art: {uv['texel_density_per_m2']:.0f} texels/m2 < {DENSITY_FRACTION_OF_REFERENCE:.0%} of candidate04's {REFERENCE_TEXEL_DENSITY:.0f}")
    mt = comp.get("materials") or {}
    tex = mt.get("textures") or {}
    for k in REQUIRED_TEXTURES:
        e = tex.get(k)
        if not (isinstance(e, dict) and _sha(e.get("sha256")) and isinstance(e.get("size"), list) and len(e["size"]) == 2):
            out.append(f"material texture {k} is missing or unbound")
            continue
        if min(e["size"]) < TEXTURE_MIN_SIDE:
            out.append(f"material texture {k} is {e['size'][0]}x{e['size'][1]}: below {TEXTURE_MIN_SIDE} px per side (the 2048x1024 legacy cuff atlas is not enough)")
        if e["sha256"] in legacy_texture_hashes:
            out.append(f"material texture {k} is a legacy body/cuff atlas file")
    if mt.get("baked_directional_lighting") is not False:
        out.append("the base colour must be declared free of permanent directional lighting (baked_directional_lighting false)")
    out += leaf_problems(mt.get("appearance"), "final_candidate")
    if not _sha(mt.get("material_digest")):
        out.append("the candidate material set is not bound by digest")
    own = comp.get("ownership") or {}
    for k in OWNERSHIP_KEYS:
        entries = own.get(k)
        if not isinstance(entries, list):
            out.append(f"ownership of {k} is not declared")
            continue
        if not entries and k not in (own.get("declared_none") or []):
            out.append(f"ownership of {k}: none listed and none declared (an explicit declared_none entry is required)")
        for e in entries:
            out += feature_problems(comp, k, e)
    seen = set()
    for k in OWNERSHIP_KEYS:
        for e in own.get(k) or []:
            if isinstance(e, dict):
                key = e.get("id")
                if key in seen:
                    out.append(f"owned feature id {key!r} is listed twice")
                seen.add(key)
                if e.get("object") != comp.get("object") and e.get("object") in seen_objects(own, k, e):
                    out.append(f"owned feature object {e.get('object')!r} is bound to more than one feature")
    at = comp.get("attachment") or {}
    if not (isinstance(at.get("weights_bound"), bool) and all(_num(at.get(k)) for k in ("unweighted_vertices", "penetration_mm_p99", "penetration_mm_max", "contact_fraction", "floating_fraction")) and at.get("rest_form_passed_visual_before_rigging") is True):
        out.append("attachment is not evidenced (weights, penetration, contact, floating, and the neutral rest form passed visual inspection BEFORE rigging)")
    else:
        if not at["weights_bound"] or at["unweighted_vertices"]:
            out.append(f"not skinned to the armature: {at['unweighted_vertices']} unweighted vertices")
        if at["penetration_mm_p99"] > PENETRATION_P99_MM or at["penetration_mm_max"] > PENETRATION_MAX_MM:
            out.append(f"penetrates the body: p99 {at['penetration_mm_p99']:.2f} mm, max {at['penetration_mm_max']:.2f} mm")
        if at["contact_fraction"] < CONTACT_FRACTION_MIN or at["floating_fraction"] > FLOATING_FRACTION_MAX[kind]:
            out.append(f"floating: contact {at['contact_fraction']:.2f}, floating share {at['floating_fraction']:.2f}")
    cap = comp.get("captures") or {}
    if not (_sha(cap.get("sha256")) and cap.get("path") and set(REQUIRED_CAPTURE_KINDS) <= set(cap.get("kinds") or []) and set(REQUIRED_CAPTURE_VIEWS) <= set(cap.get("views") or []) and cap.get("complete") is True and cap.get("source_candidate_matched") is True):
        out.append("matched SOURCE/CANDIDATE captures are incomplete (textured, clay and wireframe of front, back, side, oblique, arm-down and elbow-bent views, source beside candidate)")
    poses = (comp.get("deformation") or {}).get("poses") or {}
    miss = [p for p in REQUIRED_POSES[kind] if p not in poses]
    if miss:
        out.append(f"deformation not verified for poses {miss}")
    for p in REQUIRED_POSES[kind]:
        e = poses.get(p)
        if isinstance(e, dict) and (not _num(e.get("clipping_mm")) or e["clipping_mm"] > CLIPPING_MAX_MM or e.get("ok") is not True):
            out.append(f"deformation pose {p} clips or failed ({e.get('clipping_mm')} mm)")
    return out


def component_problems(comp, **kw) -> list:
    """Every reason `comp` is not a COMPLETED_GARMENT, ignoring only the verdict (which is a record-level binding)."""
    skw = {k: v for k, v in kw.items() if k != "recipe"}
    s = shell_problems(comp, **skw)
    return s if s and not (isinstance(comp, dict) and comp.get("object")) else s + completion_problems(comp, **kw)


def component_state(comp, *, verdict_ok=False, **kw) -> str:
    """PAINTED_REGION / EXTRACTED_SHELL / GARMENT_DRAFT / COMPLETED_GARMENT, DERIVED from the measurements; the record's own `state` label is ignored."""
    if not isinstance(comp, dict) or not comp.get("object") or comp.get("derivation") == "PAINTED_REGION":
        return "PAINTED_REGION"
    if shell_problems(comp, **{k: v for k, v in kw.items() if k != "recipe"}):
        return "EXTRACTED_SHELL"
    if completion_problems(comp, **kw) or not verdict_ok:
        return "GARMENT_DRAFT"
    return "COMPLETED_GARMENT"


def garment_set_digest(record) -> str:
    """The digest Gary's verdict binds: every component's id, kind, mesh digest and material digest, plus every modeled owned feature (object, mesh digest, material digest), in sorted order."""
    rows = []
    for cid, c in sorted((record.get("components") or {}).items()):
        rows.append("|".join([cid, str(c.get("kind")), str((c.get("mesh") or {}).get("digest")), str((c.get("materials") or {}).get("material_digest"))]))
        for k in OWNERSHIP_KEYS:
            for e in sorted((x for x in ((c.get("ownership") or {}).get(k) or []) if isinstance(x, dict)), key=lambda x: str(x.get("id"))):
                rows.append("|".join(["feature", cid, k, str(e.get("id")), str(e.get("object")), str(e.get("mesh_digest")), str(e.get("material_digest"))]))
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def verdict_problems(record, resolver) -> list:
    """Gary's EXACT visual verdict: the console verdict for this gate and these candidate bytes must be VERIFIED_APPROVAL and its bindings must carry this record's garment-set digest.  `resolver(gate, sha256) -> resolve_verdict dict`."""
    sha = record.get("candidate_sha256")
    if not _sha(sha):
        return ["no candidate sha256: a verdict cannot be bound"]
    try:
        r = resolver(GATE, sha)
    except Exception as exc:                                   # an unreadable chronicle is never an approval
        return [f"Gary's verdict could not be resolved ({exc})"]
    if r.get("resolution") != "VERIFIED_APPROVAL":
        return [f"Gary's exact visual verdict is {r.get('resolution')}: {r.get('why')}"]
    if (r.get("bindings") or {}).get("garment_set_digest") != garment_set_digest(record):
        return ["Gary's verdict was given for a different garment set (its bound garment_set_digest is not this record's): the garments changed since he judged them"]
    return []


def record_problems(record, *, candidate_sha256=None, pin=None, legacy_texture_hashes=frozenset(), resolver=None, required=None, garment_objects=(), changed_materials=(), body_object=None, body_pin_hashes=None, live_objects=None, recipe=None, inventory=None) -> dict:
    """{states per required component, problems, complete, partial, visual_approval_refused}.  COMPLETE only when EVERY required component is a COMPLETED_GARMENT (verdict included) and the protected digests hold."""
    required = required or REQUIRED_COMPONENTS
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return {"states": {}, "problems": [f"not an {SCHEMA} record"], "complete": False}
    out, states = [], {}
    for k in ("product", "lineage", "candidate_sha256"):
        if not record.get(k):
            out.append(f"the record binds no {k}")
    if candidate_sha256 is not None and record.get("candidate_sha256") != candidate_sha256:
        out.append("the record was made for different candidate bytes")
    vprob = verdict_problems(record, resolver) if resolver is not None else ["no verdict resolver: Gary's exact visual verdict cannot be checked"]
    verdict_ok = not vprob
    comps = record.get("components") or {}
    for cid, kind in required.items():
        c = comps.get(cid)
        if c is None:
            states[cid] = "PAINTED_REGION"
            out.append(f"{cid}: not present as a separate component (PAINTED_REGION)")
            continue
        if c.get("kind") != kind:
            out.append(f"{cid}: kind {c.get('kind')!r} is not {kind!r}")
        states[cid] = component_state(c, verdict_ok=verdict_ok, legacy_texture_hashes=legacy_texture_hashes, recipe=recipe)
        if states[cid] != "COMPLETED_GARMENT":
            out += [f"{cid} ({states[cid]}): {p}" for p in component_problems(c, legacy_texture_hashes=legacy_texture_hashes, recipe=recipe)]
        if c.get("state") not in (None, states[cid]):
            out.append(f"{cid}: the record's own state label {c.get('state')!r} disagrees with the measured state {states[cid]}")
    out += owned_object_problems(comps, live_objects)
    inv = inventory_problems(inventory, comps, garment_objects=garment_objects, legacy_texture_hashes=legacy_texture_hashes) if inventory is not None else []      # the verifier always measures it; callers that pass none make no whole-avatar claim
    out += inv
    out += vprob
    if pin is not None:
        out += protected_problems(record.get("protected"), pin, garment_objects=garment_objects, changed_materials=changed_materials, body_object=body_object, body_pin_hashes=body_pin_hashes, body_region=record.get("body_region"), body_candidate_hashes=record.get("body_vertex_hashes"))
    return {"states": states, "problems": out, "complete": not out and all(s == "COMPLETED_GARMENT" for s in states.values()), "partial": bool(inv), "visual_approval_refused": bool(inv), "inventory_problems": inv}


APPROVED_BODY_OBJECTS = frozenset({"Beeruz_Body", "Beeruz_TeethUpper", "Beeruz_TeethLower", "Beeruz_Tongue", "LeftEye", "RightEye"})
BODY_OBJECT = "Beeruz_Body"
LEGACY_APPEARANCE_MARKERS = ("AF_LimbGarment", "c1_cuff", "leaf", "Leaf")


def inventory_problems(inventory, comps, *, garment_objects=(), legacy_texture_hashes=frozenset(), approved=APPROVED_BODY_OBJECTS) -> list:
    """Every VISIBLE mesh object of the candidate must be either an approved body part or owned by a component (its garment or one of its owned features).  A visible object nobody owns is an INHERITED garment: it has no current
    geometry or appearance authority, and a whole-avatar review that shows it is PARTIAL and cannot be visually approved.  An inherited object whose material reads a legacy-atlas texture (by hash) or a legacy path (the leaf cuff atlas) is reported as legacy appearance.
    `inventory` is [{object, faces, hidden_viewport, hidden_render, materials: [..], images: [{path, sha256}]}] measured on the candidate's bytes (blender_scripts/qa/lordz_garment_census.py)."""
    from factory.avatar.cuff_source_census import LEGACY_LEAF_SHAS
    legacy_texture_hashes = frozenset(legacy_texture_hashes) | LEGACY_LEAF_SHAS      # hash-approved for geometry only, never for appearance
    owned = set()
    for c in (comps or {}).values():
        if not isinstance(c, dict):
            continue
        owned.add(c.get("object"))
        for k in OWNERSHIP_KEYS:
            for e in ((c.get("ownership") or {}).get(k) or []):
                if isinstance(e, dict) and e.get("object"):
                    owned.add(e["object"])
    out = []
    for o in inventory or []:
        name = o.get("object")
        if o.get("hidden_viewport") and o.get("hidden_render"):
            continue
        if name == BODY_OBJECT:
            # the approved body's GEOMETRY is protected; its material slots must not carry rejected clothing painted into the legacy atlas (every image of the slots is checked by hash and by legacy path)
            for im in o.get("images") or []:
                if im.get("sha256") in legacy_texture_hashes or any(m in (im.get("path") or "") for m in LEGACY_APPEARANCE_MARKERS):
                    out.append(f"{BODY_OBJECT} carries rejected clothing in a legacy material slot: image {Path(im.get('path') or '').name!r} ({str(im.get('sha256'))[:8]}) is a legacy texture (neutralize the body material before any preview)")
            continue
        if name in approved or name in owned:
            for im in (o.get("images") or []) if (name in owned and name not in approved) else []:       # an OWNED garment may not carry a legacy leaf appearance either (preview level)
                if im.get("sha256") in legacy_texture_hashes or any(m in (im.get("path") or "") for m in ("leaf", "Leaf")):
                    out.append(f"visible object {name!r} carries legacy leaf appearance {Path(im.get('path') or '').name!r} (leaf imagery is forbidden everywhere)")
            continue
        legacy = name in set(garment_objects) or any(m in (name or "") for m in LEGACY_APPEARANCE_MARKERS)
        out.append(f"visible object {name!r} ({o.get('faces')} faces, material {', '.join(o.get('materials') or []) or 'none'}) has no current garment authority: it is an inherited {'legacy garment' if legacy else 'object'} not owned by any component (PARTIAL; visual approval refused)")
        for im in o.get("images") or []:
            if im.get("sha256") in legacy_texture_hashes or any(m in (im.get("path") or "") for m in LEGACY_APPEARANCE_MARKERS):
                out.append(f"visible object {name!r} reads legacy appearance {Path(im.get('path') or '').name!r} (legacy atlas / leaf contamination)")
    return out


def owned_object_problems(comps, live_objects=None) -> list:
    """Every garment and every separately modeled owned feature is its own object: no object is claimed twice (by two components, a component and a feature, or two features); when the candidate was measured (`live_objects` {object: {mesh_digest, material_digest}}) every claimed object exists with exactly the recorded digests."""
    out, claimed = [], {}
    for cid, c in sorted(comps.items()):
        if not isinstance(c, dict):
            continue
        rows = [(c.get("object"), (c.get("mesh") or {}).get("digest"), (c.get("materials") or {}).get("material_digest"), cid)]
        for k in OWNERSHIP_KEYS:
            for e in ((c.get("ownership") or {}).get(k) or []):
                if isinstance(e, dict) and e.get("object") and e.get("object") != c.get("object"):
                    rows.append((e["object"], e.get("mesh_digest"), e.get("material_digest"), f"{cid}/{e.get('id')}"))
        for obj, md, mt, who in rows:
            if obj in claimed and claimed[obj] != who:
                out.append(f"object {obj!r} is claimed by both {claimed[obj]} and {who}")
            claimed[obj] = who
            if live_objects is not None:
                live = live_objects.get(obj)
                if live is None:
                    out.append(f"{who}: object {obj!r} is not in the candidate")
                elif live.get("mesh_digest") != md or live.get("material_digest") != mt:
                    out.append(f"{who}: object {obj!r} differs from the recorded mesh/material digests (changed since measurement)")
    return out


BODY_REGION_MAX_MOVE_MM = 100.0    # no body vertex of a declared region moves further than this (the old flaps the retopology fused into the body stand up to ~90 mm off the skin; the limit still refuses any larger move)
BODY_REGION_MAX_SHARE = 0.20       # a declared region may touch at most this share of the body's vertices


def vertex_hash(xyz) -> str:
    """The per-vertex position hash of blender_scripts/qa/lordz_body_vertex_hashes.py (rounded to 1e-7 m, 12 hex)."""
    return hashlib.sha256(struct.pack("<3d", *[round(float(c), 7) + 0.0 for c in xyz])).hexdigest()[:12]


def body_region_problems(pin_hashes, cand_hashes, region) -> list:
    """Verify a DECLARED body attachment region exactly.  `pin_hashes` / `cand_hashes` are per-vertex hash documents (lordz_body_vertex_hashes.py) of the approved body and of the candidate; `region` is the stage's record:
    {"indices": [...], "old": [[x,y,z]...], "new": [[x,y,z]...], "garments": [...]}.  Everything outside the region must be bit-identical; inside it the old coordinates must be exactly the approved ones, the new coordinates exactly the candidate's, every
    move bounded, the limbs untouched, and nothing undeclared may differ."""
    out = []
    if not (isinstance(pin_hashes, dict) and isinstance(cand_hashes, dict) and isinstance(region, dict)):
        return ["the body region is not evidenced (approved per-vertex hashes, candidate per-vertex hashes and the region record are all required)"]
    n = pin_hashes.get("vertex_count")
    if n != cand_hashes.get("vertex_count") or not isinstance(n, int):
        return ["the candidate body has a different vertex count: topology changed"]
    idx = region.get("indices") or []
    old, new = region.get("old") or [], region.get("new") or []
    if not (len(idx) == len(old) == len(new)) or len(set(idx)) != len(idx):
        return ["the declared body region is malformed (indices, old and new coordinates must agree and be unique)"]
    if any((not isinstance(i, int)) or i < 0 or i >= n for i in idx):
        return ["the declared body region names vertices outside the body"]
    declared = set(idx)
    pos_changed = {i for i in range(n) if pin_hashes["pos"][i] != cand_hashes["pos"][i]}
    key_changed = {i for i in range(n) if pin_hashes["keys"][i] != cand_hashes["keys"][i]}
    if pos_changed - declared:
        out.append(f"{len(pos_changed - declared)} body vertices changed outside the declared region")
    if key_changed - declared:
        out.append(f"{len(key_changed - declared)} shape-key deltas changed outside the declared region")
    if declared - pos_changed:
        out.append(f"{len(declared - pos_changed)} declared vertices did not actually move")
    limb = set(pin_hashes.get("limb_indices") or [])
    if declared & limb or pin_hashes.get("limb_pos_sha256") != cand_hashes.get("limb_pos_sha256"):
        out.append("the arms and hands are part of the declared region or differ from the approved body")
    if len(declared) > BODY_REGION_MAX_SHARE * n:
        out.append(f"the declared region covers {len(declared) / n:.0%} of the body")
    worst = 0.0
    for k, i in enumerate(idx):
        if vertex_hash(old[k]) != pin_hashes["pos"][i]:
            out.append(f"vertex {i}: the recorded old coordinates are not the approved body's")
            break
        if vertex_hash(new[k]) != cand_hashes["pos"][i]:
            out.append(f"vertex {i}: the recorded new coordinates are not the candidate's")
            break
        worst = max(worst, 1000.0 * sum((float(a) - float(b)) ** 2 for a, b in zip(old[k], new[k])) ** 0.5)
    if worst > BODY_REGION_MAX_MOVE_MM:
        out.append(f"a declared body vertex moved {worst:.1f} mm (limit {BODY_REGION_MAX_MOVE_MM:.0f} mm)")
    if not region.get("garments"):
        out.append("the body region names no garment that covers it")
    return out


def protected_problems(protected, pin, *, garment_objects=(), changed_materials=(), body_object=None, body_pin_hashes=None, body_region=None, body_candidate_hashes=None) -> list:
    """Everything the garment lane may not touch must equal the pinned digests: every pinned OBJECT (the body, armature, eyes, teeth, tongue, ...) except the garment objects it replaces, the hand/wrist region, and every pinned MATERIAL except the ones the
    product declares changed.  `protected` and `pin` are geometry-digest documents (blender_scripts/qa/lordz_geometry_digest.py); the names come from the product's garment_policy, never from this module.

    The body object may differ in vertex coordinates (and the shape-key coordinates that move with them) ONLY inside a declared attachment region that `body_region_problems` verifies vertex by vertex; its topology, UVs, weights and every other digest field must still equal the pin."""
    if not isinstance(protected, dict) or not isinstance(pin, dict):
        return ["no protected-digest record"]
    out = []
    for name, want in sorted((pin.get("objects") or {}).items()):
        if name in garment_objects:
            continue
        got = (protected.get("objects") or {}).get(name)
        if got != want:
            if name == body_object and body_region is not None and isinstance(got, dict) and isinstance(want, dict):
                gm, wm = got.get("mesh") or {}, want.get("mesh") or {}
                rest_equal = all(got.get(k) == want.get(k) for k in set(got) | set(want) if k != "mesh") and all(gm.get(k) == wm.get(k) for k in set(gm) | set(wm) if k not in ("vertices", "shape_keys"))
                if not rest_equal:
                    out.append(f"protected object {name}: topology, UVs, weights, slots or transforms differ (only vertex coordinates may change, inside a declared region)")
                    continue
                out += [f"protected object {name}: {p}" for p in body_region_problems(body_pin_hashes, body_candidate_hashes, body_region)]
                continue
            out.append(f"protected object {name} {'is missing' if got is None else 'differs from the approved candidate'}")
    if protected.get("hands_wrists") != pin.get("hands_wrists"):
        out.append("the hand/wrist region differs from the approved hands")
    for m, want in sorted((pin.get("materials") or {}).items()):
        if m in changed_materials:
            continue
        if (protected.get("materials") or {}).get(m) != want:
            out.append(f"material {m} differs from the approved candidate")
    return out


def sale_problems(record) -> list:
    """Beyond Blender: the EXACT imported Unity candidate must have been inspected (identity, original SkinnedMeshRenderers, the required poses)."""
    u = (record or {}).get("unity") if isinstance(record, dict) else None
    if not (isinstance(u, dict) and _sha(u.get("imported_fbx_sha256")) and u.get("prefab") and u.get("original_renderers_inspected") is True and u.get("poses_inspected") and u.get("inspection_capture")):
        return ["the exact imported Unity candidate has not been inspected on its original SkinnedMeshRenderers with the required poses"]
    return []


def load(path) -> dict:
    return json.loads(Path(path).read_text("utf-8"))


# ------------------------------------------------------------------ enforcement: only COMPLETED_GARMENT satisfies garment coverage
GATED_STAGE_WORDS = ("export", "unity", "certif", "promote", "release", "human_test", "publish")


def policy(repo_root, product):
    f = Path(repo_root) / "avatar-projects" / str(product) / "PROJECT.json"
    try:
        return json.loads(f.read_text("utf-8")).get("garment_policy")
    except (OSError, ValueError, AttributeError):
        return None


def record_for(repo_root, product, candidate_sha256):
    """The garment record bound to these candidate bytes (`<record_dir>/<sha256>.json`), or None."""
    pol = policy(repo_root, product)
    if not pol or not _sha(candidate_sha256):
        return None
    f = Path(repo_root) / pol["record_dir"] / f"{candidate_sha256}.json"
    try:
        return json.loads(f.read_text("utf-8"))
    except (OSError, ValueError):
        return None


def coverage_problems(repo_root, product, candidate_sha256, *, resolver=None) -> list:
    """Garment coverage for a candidate: empty for a product with no garment policy; otherwise the record must be COMPLETE (every required garment a COMPLETED_GARMENT with Gary's verdict)."""
    pol = policy(repo_root, product)
    if not pol or not pol.get("required"):
        return []
    rec = record_for(repo_root, product, candidate_sha256)
    if rec is None:
        return [f"{product}: no garment-construction record is bound to candidate {str(candidate_sha256)[:12]}: painted regions, shells, overlays and preserved legacy meshes are not garments"]
    if resolver is None:
        from factory.qa import face_records as FR

        def resolver(gate, sha):
            return FR.resolve_verdict(repo_root, product, gate, sha)
    pin = None
    if pol.get("protected_pin"):
        try:
            pin = json.loads((Path(repo_root) / pol["protected_pin"]).read_text("utf-8"))
        except (OSError, ValueError):
            return ["the protected-digest pin cannot be read"]
    if rec.get("inventory") is None:
        return [f"{product}: the garment record of candidate {str(candidate_sha256)[:12]} carries no inventory of the visible objects: inherited garments and legacy body slots cannot be ruled out"]
    res = record_problems(rec, candidate_sha256=candidate_sha256, pin=pin, resolver=resolver, required=pol.get("required_components") or None, garment_objects=tuple(pol.get("legacy_garment_objects") or ()),
                          changed_materials=tuple(pol.get("changed_materials") or ()), legacy_texture_hashes=frozenset(pol.get("legacy_texture_hashes") or ()), inventory=rec.get("inventory"))
    return res["problems"]


def require_for_stage(repo_root, product, stage, candidate_sha256) -> None:
    """Called by the launcher gate: export, Unity, certification, promotion, release and human-test stages need COMPLETED_GARMENT coverage for a product with a garment policy."""
    if not isinstance(stage, str) or not any(w in stage.lower() for w in GATED_STAGE_WORDS):
        return
    probs = coverage_problems(repo_root, product, candidate_sha256)
    if probs:
        raise GarmentCoverageRefused(f"stage {stage}: " + "; ".join(probs[:6]) + (f" (+{len(probs) - 6} more)" if len(probs) > 6 else ""))


def require_for_job(repo_root, product, stage, input_hashes, *, resolver=None) -> None:
    """Launcher form: a gated stage of a product with a garment policy must consume at least one candidate whose garment record is COMPLETE.  No candidate, or none with COMPLETED_GARMENT coverage, refuses (fail closed)."""
    if not isinstance(stage, str) or not any(w in stage.lower() for w in GATED_STAGE_WORDS):
        return
    pol = policy(repo_root, product)
    if not pol or not pol.get("required"):
        return
    problems = []
    for h in sorted(input_hashes or ()):
        p = coverage_problems(repo_root, product, h, resolver=resolver)
        if not p:
            return
        if record_for(repo_root, product, h) is not None:
            problems += [f"{h[:12]}: {x}" for x in p[:3]]
    raise GarmentCoverageRefused(f"stage {stage}: no input candidate has COMPLETED_GARMENT coverage (painted regions, shells, overlays and preserved legacy meshes are not garments)" + (": " + "; ".join(problems[:4]) if problems else ""))


class GarmentCoverageRefused(RuntimeError):
    pass


def inventory_coverage_problems(inventory, comps, *, garment_objects=(), legacy_texture_hashes=frozenset()) -> list:
    """What a whole-avatar review of this candidate cannot honestly claim: visible inherited objects, legacy appearance on them, and rejected clothing painted into the body's own slots.  Non-empty means PARTIAL and no visual approval, whatever else the record says."""
    return inventory_problems(inventory, comps, garment_objects=garment_objects, legacy_texture_hashes=legacy_texture_hashes)


#: tour item-id substrings that cover a component family; a preview tour that names a subset must still reach every family that is present, required, changed or rejected
TOUR_FAMILY_KEYS = {"cuff": ("cuff-",)}
MANDATORY_WHOLE_VIEWS = ("whole-back", "whole-oblique")
CUFF_REVIEW_KINDS = ("textured", "clay", "wire")


def tour_coverage_problems(tour_only, *, families) -> list:
    """`tour_only` (a list of item-id substrings, empty = the full tour) may not drop a component family that must be reviewed, nor the whole back and oblique views.  Cuffs need matched close-ups in clay, textured and wireframe: a tour that names only some of those shades is refused too."""
    out = []
    if not tour_only:
        return out
    tour = [t for t in tour_only if t]
    for fam in families:
        keys = TOUR_FAMILY_KEYS.get(fam, (fam,))
        if not any(any(k in t or t in k for k in keys) for t in tour):
            out.append(f"the review tour omits the {fam} close-ups ({fam}s are present, required, changed or rejected): matched candidate/source views in clay, textured and wireframe are mandatory")
    for w in MANDATORY_WHOLE_VIEWS:
        if not any(w in t or t in w for t in tour):
            out.append(f"the review tour omits the {w} view (always required)")
    return out


def families_in_play(inventory, *, required_components=(), rejected_components=(), garment_objects=()) -> list:
    """Component families a review must cover: any whose object is in the candidate (visible), whose component is required by the project, or whose component carries an open rejection."""
    fams = set()
    names = {o.get("object") for o in inventory or [] if not (o.get("hidden_viewport") and o.get("hidden_render"))}
    if any("Cuff" in (n or "") for n in names) or any(c.startswith("cuff") for c in list(required_components) + list(rejected_components)):
        fams.add("cuff")
    return sorted(fams)


def preview_refusals(inventory, comps, *, tour_only=(), garment_objects=(), legacy_texture_hashes=frozenset(), required_components=(), rejected_components=()) -> list:
    """Everything that must stop a garment preview from being PUBLISHED: visible inherited or rejected objects, visible legacy texture hashes, legacy clothing slots inside the body, and a tour that skips a family that must be reviewed.  Empty = may publish."""
    out = inventory_coverage_problems(inventory, comps, garment_objects=garment_objects, legacy_texture_hashes=legacy_texture_hashes)
    out += tour_coverage_problems(list(tour_only or []), families=families_in_play(inventory, required_components=required_components, rejected_components=rejected_components, garment_objects=garment_objects))
    return out


def banner_lines(inventory, *, body_region=None, garment_objects=(), legacy_texture_hashes=frozenset(), comps=None) -> list:
    """The preview banner, DERIVED from the exact candidate inventory (never asserted): which constructed garments are present, which visible objects have no authority, and what was done to the body.  It never says anything is 'absent', 'approved' or 'digest-protected': those are claims the gate (not the banner) may make."""
    inv = [o for o in inventory or [] if not (o.get("hidden_viewport") and o.get("hidden_render"))]
    garments = sorted(o["object"] for o in inv if str(o.get("object", "")).startswith(("Garment_", "Trim_", "Ornament_")))
    probs = inventory_coverage_problems(inventory, comps or {}, garment_objects=garment_objects, legacy_texture_hashes=legacy_texture_hashes)
    lines = [f"constructed objects in this candidate ({len(garments)}): {', '.join(garments) if garments else 'none'}"]
    if body_region:
        lines.append(f"the body was modified in a declared attachment region: {body_region.get('vertices')} vertices, largest move {body_region.get('max_move_mm')} mm")
    else:
        lines.append("no declared body attachment region is recorded for this candidate")
    lines.append(("PARTIAL - VISUAL APPROVAL REFUSED: " + f"{len(probs)} coverage problem(s): " + "; ".join(p.split(' (')[0][:90] for p in probs[:3])) if probs else "no visible inherited object and no legacy body slot was found in the inventory of this exact candidate")
    return lines



# ---- DIAGNOSTIC_FEASIBILITY preview (Gary 2026-10-12): the legacy leaf cuff may be SHOWN, but only as a labelled NEGATIVE CONTROL ------------------
FEAS_FIT_PREFIX = ("Cuff_Meshy_Fit_", "Cuff_FitEnvelope_")
FEAS_OWNED_CUFF_PARTS = ("Trim_Cuff_", "Ornament_Cuff_")
FEAS_BENCH_PREFIXES = ("NEGCTRL_", "TARGET_", "LABEL_", "OVERLAY_", "BENCH_")
_FEAS_FORBIDDEN = ("wrap", "spacer", "connector")


def feasibility_preview_refusals(inventory, *, legacy_texture_hashes=frozenset()) -> list:
    """What may stop a DIAGNOSTIC_FEASIBILITY preview from opening.  It may contain: the approved body objects; fitted source cuffs
    (`Cuff_Meshy_Fit_<Side>`, NO image on them: the legacy material is disabled); and bench objects (`NEGCTRL_*` the labelled legacy negative control,
    `TARGET_*` the exact candidate04 reference, `LABEL_*`).  A wrap/spacer/connector, any other visible object, a legacy texture on the body or on a fitted
    cuff, and a negative control or target that is not prefixed and therefore not clearly labelled are all refused."""
    from factory.avatar.cuff_source_census import LEGACY_LEAF_SHAS
    legacy = frozenset(legacy_texture_hashes) | LEGACY_LEAF_SHAS
    out = []
    for o in inventory or []:
        name = o.get("object") or ""
        if o.get("hidden_viewport") and o.get("hidden_render"):
            continue
        if any(w in name.lower() for w in _FEAS_FORBIDDEN):
            out.append(f"visible object {name!r} is a wrap/spacer/connector; the pale wrap is rejected and must not appear")
            continue
        if name in APPROVED_BODY_OBJECTS:
            for im in o.get("images") or []:
                if im.get("sha256") in legacy or any(m in (im.get("path") or "") for m in LEGACY_APPEARANCE_MARKERS):
                    out.append(f"{name} carries a legacy texture in a material slot ({str(im.get('sha256'))[:8]}); neutralize it first")
            continue
        if name.startswith("Garment_Cuff_"):                   # the candidate cuff: its own baked textures must not be a legacy source
            for im in o.get("images") or []:
                if im.get("sha256") in legacy or any(m in (im.get("path") or "") for m in LEGACY_APPEARANCE_MARKERS):
                    out.append(f"candidate cuff {name!r} reads legacy appearance {Path(im.get('path') or '').name!r}")
            continue
        if name.startswith(FEAS_OWNED_CUFF_PARTS):         # the constructed cuff's own separate parts (rings, emblem): owned objects, never an image from a legacy source
            for im in o.get("images") or []:
                if im.get("sha256") in legacy or any(m in (im.get("path") or "") for m in LEGACY_APPEARANCE_MARKERS):
                    out.append(f"cuff part {name!r} reads legacy appearance {Path(im.get('path') or '').name!r}")
            continue
        if name.startswith(FEAS_FIT_PREFIX):
            if o.get("images"):
                out.append(f"fitted cuff {name!r} carries an image; its legacy material must be disabled")
            continue
        if name.startswith(FEAS_BENCH_PREFIXES):
            continue                                   # clearly labelled bench object
        out.append(f"visible object {name!r} is neither an approved body object, a fitted cuff nor a labelled bench object")
    if not any((o.get("object") or "").startswith(FEAS_FIT_PREFIX + ("Garment_Cuff_",)) for o in inventory or []):
        out.append("no on-arm cuff (fitted source or candidate) is present in the scene")
    return out
