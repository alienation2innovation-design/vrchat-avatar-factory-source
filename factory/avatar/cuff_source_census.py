"""Authority split, source census and leaf refusals for the Lord Z cuff.

Gary's rulings (contracts/reference/lord-z-final-target.json, the rank-1 contract):

* cannabis / marijuana / leaf imagery is forbidden everywhere, cuffs included;
* the Astral Diamond package is the CURRENT appearance authority and the exact reviewed candidate04 fixes its
  placement and scale;
* the legacy generated sources, textures and green motif may supply GEOMETRY, rigging and measurements only
  (SUPERSEDED_LEAF_APPEARANCE, NEGATIVE_CONTROL_ONLY).  A legacy source may never be promoted to appearance
  authority, and a leaf cannot pass because its source is hash-approved for geometry or because its green-area
  percentage looks right.

Separately, Gary rejected the pale wrist wrap: it is in no source and must not be created.

Pure functions.  Each returns EVERY problem at once; an unmeasured or absent record is a problem, never a pass.
The source-to-target feasibility derivation lives beside the paid-generation gate (it names the generation state).
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

ROLE_GEOMETRY = "GEOMETRY_CONSTRUCTION_SOURCE_ONLY"
ROLE_APPEARANCE = "CURRENT_APPEARANCE_AUTHORITY"
ROLE_NEGATIVE = "SUPERSEDED_LEAF_APPEARANCE"
USAGE_NEGATIVE = "NEGATIVE_CONTROL_ONLY"
CONTRACT_REL = "contracts/reference/lord-z-final-target.json"

#: source files whose own imagery is the superseded leaf appearance.  They may supply geometry; their pixels never appear.
LEGACY_LEAF_SHAS = frozenset({
    "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c",   # arm-source.blend (geometry source; carries the leaf texture)
    "7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f",   # the generated master blend the cuff objects come from
    "df1d92626aad7b7632c6ae08aee363d217cc171bc97a0ff1a83e5c5b8e34f3c1",   # the former leaf final target image
    "eca7cac9bbcad6086f454b25b8ec7da9b17f2cfb7c6bf6a949c3a6235c834e6b",   # the legacy leaf contract
})
#: a leaf scan is credible only when it identifies the appearance by authority or by review; colour statistics never qualify
LEAF_SCAN_METHODS = ("authority_hash_match", "semantic_review")
LEAF_LEVELS = ("packet", "material", "preview", "final_candidate")
_LEAF_WORDS = re.compile(r"leaf|leaves|cannabis|marijuana|ganja", re.I)
_WRAP_WORDS = re.compile(r"wrap|spacer", re.I)
#: geometry the packet may name must be in the census; these words name geometry the source lacks
_UNOBSERVED_GEOMETRY = re.compile(r"wrap|spacer|diamond|bezel|side[_ ]gem|\bgems?\b|clasp|faceted", re.I)
GEOMETRY_SECTIONS = ("source_geometry_features", "geometry_requirements", "placement")
APPEARANCE_SECTIONS = ("target_appearance_features",)

MIN_RINGS = 3
OBSERVABLE_GEOMETRY = ("band_form", "raised_ring_bands")


def contract_authority(contract: Mapping[str, Any]) -> dict[str, Any]:
    """The hashes the rank-1 contract fixes, read from the contract itself."""
    c04 = contract.get("exact_reviewed_appearance_candidate") or {}
    mot = (contract.get("composite_appearance_authority") or {}).get("motif") or {}
    neg = contract.get("legacy_negative_control") or {}
    return {"art_sha256": mot.get("sha256"), "package_id": mot.get("authority"), "candidate04_id": c04.get("id"),
            "manifest_sha256": c04.get("manifest_sha256"), "candidate_blend_sha256": c04.get("candidate_blend_sha256"),
            "base_map_sha256": c04.get("base_map_sha256"), "legacy_target_sha256": neg.get("image_sha256"),
            "legacy_contract_sha256": neg.get("contract_sha256")}


def authority_problems(packet: Mapping[str, Any], contract: Mapping[str, Any], geometry_source_sha256: str) -> list[str]:
    """Split authority: the generated cuff is geometry only; the Astral Diamond / candidate04 is appearance; legacy leaf is a negative control."""
    ca = contract_authority(contract)
    auth = packet.get("authority")
    if not isinstance(auth, list) or not auth:
        return ["the packet names no authority roles"]
    out: list[str] = []
    by_role: dict[str, list[Mapping[str, Any]]] = {}
    for a in auth:
        if isinstance(a, Mapping):
            by_role.setdefault(str(a.get("role")), []).append(a)
        else:
            out.append(f"{a!r} is not an authority record")
    geo, app, neg = by_role.get(ROLE_GEOMETRY, []), by_role.get(ROLE_APPEARANCE, []), by_role.get(ROLE_NEGATIVE, [])
    if len(geo) != 1 or geo[0].get("sha256") != geometry_source_sha256:
        out.append(f"exactly one {ROLE_GEOMETRY} naming {geometry_source_sha256[:8]} is required")
    for g in geo:
        if "appearance" in (g.get("may_supply") or []):
            out.append("the geometry source may not supply appearance")
    if len(app) != 1:
        out.append(f"exactly one {ROLE_APPEARANCE} (the Astral Diamond / candidate04) is required; found {len(app)}")
    for a in app:
        c04 = a.get("candidate04") or {}
        if a.get("art_sha256") != ca["art_sha256"]:
            out.append("the appearance authority does not name the Astral Diamond art sha256 of the rank-1 contract")
        for k in ("manifest_sha256", "candidate_blend_sha256", "base_map_sha256"):
            if c04.get(k) != ca[k]:
                out.append(f"the appearance authority's candidate04 {k} differs from the rank-1 contract")
        named = {a.get("sha256"), a.get("art_sha256"), *c04.values()}
        if named & LEGACY_LEAF_SHAS:
            out.append("a legacy leaf source was named as appearance authority (promoted from geometry-only)")
    if not neg:
        out.append(f"the legacy leaf sources are not recorded as {ROLE_NEGATIVE}")
    for n in neg:
        if n.get("usage") != USAGE_NEGATIVE:
            out.append(f"legacy leaf source {str(n.get('sha256'))[:8]} usage is {n.get('usage')!r}; it must be {USAGE_NEGATIVE}")
    for a in auth:
        if isinstance(a, Mapping) and a.get("role") not in (ROLE_GEOMETRY, ROLE_APPEARANCE, ROLE_NEGATIVE):
            out.append(f"{a.get('role')!r} is not an authority role (a brief, concept sheet or reference image is never appearance authority)")
    return out


def observed_geometry_ids(census: Mapping[str, Any], source_features: Mapping[str, Any]) -> set[str]:
    """Geometry features the source shows on BOTH sides.  Colour is never a design feature here: the legacy colours are a negative control."""
    if not {"Left", "Right"} <= set(census.get("sides") or {}):
        return set()
    out = set(OBSERVABLE_GEOMETRY)
    for side in ("Left", "Right"):
        if len((source_features.get(side) or {}).get("rings") or []) < MIN_RINGS:
            out.discard("raised_ring_bands")
        if not (source_features.get(side) or {}).get("clean_range_mm"):
            out.discard("band_form")
    return out


def _walk(o: Any, path: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(o, Mapping):
        for k, v in o.items():
            yield from _walk(v, f"{path}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _walk(v, f"{path}[{i}]")
    elif isinstance(o, str):
        yield (path, o)


def _negated(text: str) -> bool:
    return text.lstrip().lower().startswith(("not ", "no ", "refused", "absent", "never"))


def feature_problems(packet: Mapping[str, Any], observed_geometry: set[str], candidate04_material_ids: Sequence[str]) -> list[str]:
    """Geometry is limited to what the census observed; appearance features must be candidate04's; wrap, spacer and leaf are refused by name."""
    out: list[str] = []
    geo = packet.get("source_geometry_features")
    if not isinstance(geo, list) or not geo:
        out.append("the packet lists no source_geometry_features (nothing is bound to the source census)")
        geo = []
    for f in geo:
        fid = f.get("id") if isinstance(f, Mapping) else None
        if fid not in observed_geometry:
            out.append(f"geometry feature {fid!r} was not observed in the approved cuff source; it may not enter a generation packet")
        if isinstance(f, Mapping) and f.get("kind") != "geometry":
            out.append(f"source feature {fid!r} is recorded as {f.get('kind')!r}; the source contributes geometry only")
        if isinstance(f, Mapping) and not f.get("evidence"):
            out.append(f"feature {fid!r} cites no census evidence")
    app = packet.get("target_appearance_features")
    if not isinstance(app, list) or not app:
        out.append("the packet lists no target_appearance_features (the Astral Diamond / candidate04 inventory)")
        app = []
    for f in app:
        fid = f.get("id") if isinstance(f, Mapping) else None
        if fid not in set(candidate04_material_ids):
            out.append(f"appearance feature {fid!r} is not in the candidate04 inventory")
        if isinstance(f, Mapping) and f.get("realisation") != "material":
            out.append(f"appearance feature {fid!r} is realised as {f.get('realisation')!r}; candidate04 carries it as material")
        if isinstance(f, Mapping) and f.get("authority_sha256") in LEGACY_LEAF_SHAS:
            out.append(f"appearance feature {fid!r} names a legacy leaf source")
    for sec in GEOMETRY_SECTIONS:
        for where, text in _walk(packet.get(sec), f"/{sec}"):
            m = _UNOBSERVED_GEOMETRY.search(text)
            if m and not _negated(text):
                kind = "wrap/spacer" if _WRAP_WORDS.search(m.group(0)) else "geometry the source does not contain"
                out.append(f"{where}: names {m.group(0).strip()!r} ({kind}); the approved cuff source has no such object")
    for sec in GEOMETRY_SECTIONS + APPEARANCE_SECTIONS:
        for where, text in _walk(packet.get(sec), f"/{sec}"):
            if _negated(text):
                continue
            if _WRAP_WORDS.search(text):
                out.append(f"{where}: names a wrap or spacer; the pale wrap is rejected and must not be created")
            if _LEAF_WORDS.search(text):
                out.append(f"{where}: names leaf/cannabis imagery, which is forbidden everywhere")
    for name in packet.get("required_features") or []:          # required features are VISIBLE FORM: only the source's observed geometry qualifies
        if name not in observed_geometry:
            out.append(f"required feature {name!r} is neither observed source geometry nor a material feature (form the source lacks cannot be required)")
    return out


def leaf_problems(record: Mapping[str, Any] | None, level: str, contract: Mapping[str, Any]) -> list[str]:
    """Fail-closed leaf/cannabis rejection for a packet, material, preview or final-candidate record.

    The record must name the appearance it carries and show a leaf scan that identifies it by authority hash or by
    review.  A green-area (colour) statistic, an unrun scan, a legacy source hash or an unnamed appearance fails.
    """
    if level not in LEAF_LEVELS:
        return [f"unknown verification level {level!r}"]
    if not isinstance(record, Mapping):
        return [f"{level}: no appearance record was supplied; an unscanned appearance is refused"]
    ca = contract_authority(contract)
    allowed = {ca["art_sha256"], ca["base_map_sha256"], ca["candidate_blend_sha256"]}
    out: list[str] = []
    src = record.get("appearance_source_sha256")
    srcs = [src] if isinstance(src, str) else list(src or [])
    if not srcs:
        out.append(f"{level}: the appearance source is not named")
    for s in srcs:
        if s in LEGACY_LEAF_SHAS:
            out.append(f"{level}: appearance source {str(s)[:8]} is a legacy leaf source; it is hash-approved for geometry only")
        elif s not in allowed:
            out.append(f"{level}: appearance source {str(s)[:8]} is not the Astral Diamond / candidate04 authority")
    scan = record.get("leaf_scan")
    if not isinstance(scan, Mapping) or scan.get("performed") is not True:
        out.append(f"{level}: no leaf/cannabis scan was performed")
    else:
        if scan.get("method") not in LEAF_SCAN_METHODS:
            out.append(f"{level}: leaf scan method {scan.get('method')!r} is not accepted (colour or green-area statistics cannot establish "
                       f"semantic appearance); use one of {LEAF_SCAN_METHODS}")
        hits = scan.get("hits")
        if isinstance(hits, bool) or not isinstance(hits, int):
            out.append(f"{level}: the leaf scan reported no hit count")
        elif hits > 0:
            out.append(f"{level}: leaf or cannabis imagery found: {hits} hit(s)")
    if record.get("required_legacy_motif") or record.get("preserves_legacy_motif"):
        out.append(f"{level}: preserving, restoring or recreating a legacy motif is forbidden")
    return out


def reference_problems(packet: Mapping[str, Any], rejected_shas: Iterable[str]) -> list[str]:
    """A wrap-bearing reference cannot authorize generation, placement or production, whatever its status says."""
    out: list[str] = []
    rejected = set(rejected_shas)
    cur = packet.get("reference_current")
    if cur not in (None, {}):
        sha = cur.get("sha256") if isinstance(cur, Mapping) else None
        out.append(f"reference_current is {sha!r}; no reference sheet may be current")
        if sha in rejected:
            out.append("that reference is REJECTED_WRONG_DESIGN")
    for r in packet.get("rejected_references", []):
        if not str(r.get("status", "")).startswith("REJECTED"):
            out.append(f"reference {r.get('id')!r} is {r.get('status')!r}; every wrap-bearing reference must be REJECTED_WRONG_DESIGN (or another REJECTED_ status)")
    return out


def open_questions_problems(packet: Mapping[str, Any]) -> list[str]:
    """A ruling Gary already made may not be reopened as an unanswered question."""
    out: list[str] = []
    for q in packet.get("open_questions_for_gary") or []:
        text = q if isinstance(q, str) else str(q.get("question", "")) if isinstance(q, Mapping) else ""
        if _LEAF_WORDS.search(text) or re.search(r"green (motif|medallion)|no-leaf|leaf rule", text, re.I):
            out.append(f"open question reopens the settled no-leaf ruling: {text[:80]!r}")
    return out


#: what a cuff-only generation may ask for as MODELED geometry: the structure of the band and the candidate04 inventory (the appearance authority's own parts)
GENERATION_STRUCTURE_IDS = ("band_without_bell_flare", "layered_ring_structure", "modeled_gold_edge_rims")
GENERATION_CANDIDATE04_IDS = ("modeled_faceted_diamond_with_raised_bezel", "modeled_side_gems", "modeled_gold_crescent_structure")
REQUIRED_CONSTRAINTS = ("no_wrap_or_spacer", "no_leaf_or_cannabis", "directly_at_the_wrist", "open_at_both_ends", "no_hand_arm_or_finger_fused",
                        "one_cuff_per_generation", "never_mirrored")


def generation_requirement_problems(packet: Mapping[str, Any]) -> list[str]:
    """The requirements a new cuff-only generation is asked to satisfy: every one is MODELED geometry that comes from the appearance authority or the band
    structure (never a wrap, spacer, leaf or invented extra), and every constraint is present.  Flat material cannot be required to stand in for any of them."""
    out: list[str] = []
    reqs = packet.get("generation_requirements")
    if not isinstance(reqs, list) or not reqs:
        return ["the packet lists no generation_requirements"]
    allowed = set(GENERATION_STRUCTURE_IDS) | set(GENERATION_CANDIDATE04_IDS)
    seen = set()
    for r in reqs:
        rid = r.get("id") if isinstance(r, Mapping) else None
        seen.add(rid)
        if rid not in allowed:
            out.append(f"generation requirement {rid!r} is not part of the band structure or the candidate04 inventory; it may not enter a generation packet")
        if isinstance(r, Mapping):
            if r.get("realisation") != "geometry":
                out.append(f"generation requirement {rid!r} is realised as {r.get('realisation')!r}; the ornament must be modeled geometry (flat texture relief cannot satisfy it)")
            relief = r.get("min_modeled_relief_mm")
            if isinstance(relief, bool) or not isinstance(relief, (int, float)) or relief <= 0:
                out.append(f"generation requirement {rid!r} states no minimum modeled relief")
    for must in set(GENERATION_STRUCTURE_IDS) | set(GENERATION_CANDIDATE04_IDS):
        if must not in seen:
            out.append(f"generation requirement {must!r} is missing")
    cons = packet.get("generation_constraints")
    if not isinstance(cons, Mapping):
        out.append("the packet lists no generation_constraints")
        cons = {}
    for c in REQUIRED_CONSTRAINTS:
        if cons.get(c) is not True:
            out.append(f"constraint {c!r} is not asserted")
    for where, text in _walk({"requirements": reqs, "constraints": {k: v for k, v in cons.items() if isinstance(v, str)}}):
        if _negated(text):
            continue
        if _WRAP_WORDS.search(text) or _LEAF_WORDS.search(text):
            out.append(f"{where}: names a wrap/spacer or leaf/cannabis imagery")
    return out
