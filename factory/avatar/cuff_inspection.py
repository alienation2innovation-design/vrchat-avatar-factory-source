"""Placement and preservation checks for the Lord Z cuff (design card cuff.json).

Pure and measurement-driven: every function takes a measurement record and returns EVERY problem at once.
A missing measurement is a problem, never a pass (unmeasured stays FAIL).

Gary 2026-10-12: the pale wrist wrap is rejected; it is absent from the approved generated cuff and must not be
created.  The cuff's distal rim sits directly beside the anatomical wrist/hand junction with no invented object
between them and no large exposed purple forearm gap.  Blender is mechanics only (extraction/retopology, fit,
UV preservation, weights, deformation): the source's own FORM is preserved, never redesigned.  Its legacy
appearance (the leaf texture and green motif) is superseded: the appearance is the exact reviewed candidate04
(Astral Diamond), and no leaf/cannabis imagery may appear anywhere.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from factory.avatar import cuff_hand_clearance as _clearance
from factory.avatar import cuff_source_census as _census

#: signed: + = the cuff's distal rim lies proximal of the wrist plane (toward the elbow), - = it overruns toward the hand
CUFF_DISTAL_FROM_WRIST_MAX_MM = 2.0
CUFF_DISTAL_FROM_WRIST_MIN_MM = -2.0
#: purple forearm skin visible between the distal rim and the wrist plane (measurement tolerance, not a design gap)
WRIST_GAP_MAX_MM = 2.0
#: the wrist plane is where the skin first widens to this multiple of the wrist's own radius, going distally
WRIST_FLARE_RATIO = 1.25
#: the source's raised ring bands: both sides measured 4; fewer than this in a candidate means rings were lost
MIN_RING_BANDS = 3
MIN_RING_RELIEF_MM = 0.3
#: MODELED ornament required of a cuff produced from a new source: id -> (minimum count, minimum relief in clay, mm; minimum facets)
ORNAMENT_MINIMA = {
    "gold_edge_rims": (2, 0.4, None),
    "layered_rings": (3, 0.3, None),
    "diamond": (1, 1.0, 4),
    "bezel": (1, 0.8, None),
    "side_gems": (2, 0.8, None),
    "crescents": (2, 0.5, None),
}
ORNAMENT_RELIEF_SOURCES = ("geometry_clay",)
PLACEMENT_VIEWS = ("front", "back", "radial", "ulnar")
PLACEMENT_KINDS = ("textured", "clay", "wireframe")
#: stand-ins that cannot prove placement: a placement proof needs the actual approved hand and wrist
FIXTURE_KINDS_REFUSED = ("cylinder", "generic_arm", "stub", "primitive", "radial_fixture")
#: object names that are never part of the cuff
_FORBIDDEN_OBJECT = re.compile(r"wrap|spacer|connector|sleeve_liner", re.I)
ALLOWED_OBJECT = re.compile(r"^(?:[A-Za-z]+_)?[A-Za-z]*Cuff_(Left|Right)(_\w+)?$")


def wrist_plane_mm(profile: Mapping[float, float], wrist_band: tuple[float, float] = (-60.0, -20.0)) -> float | None:
    """The wrist/hand interface along the forearm axis, mm from the wrist JOINT (+ toward the hand).

    ``profile`` maps station s (mm) to the skin radius there.  The wrist's own radius is the median over
    ``wrist_band``; the plane is the first station distal of it where the radius reaches WRIST_FLARE_RATIO
    times that, linearly interpolated.  Returns None when the profile cannot answer (no honest guess).
    """
    st = sorted((float(k), float(v)) for k, v in profile.items())
    band = sorted(v for s, v in st if wrist_band[0] <= s <= wrist_band[1])
    if not band:
        return None
    med = band[len(band) // 2] if len(band) % 2 else 0.5 * (band[len(band) // 2 - 1] + band[len(band) // 2])
    target = WRIST_FLARE_RATIO * med
    prev = None
    for s, r in st:
        if s < wrist_band[1]:
            prev = (s, r)
            continue
        if r >= target:
            if prev is None or prev[1] >= target:
                return s
            return prev[0] + (target - prev[1]) / (r - prev[1]) * (s - prev[0])
        prev = (s, r)
    return None


def _num(m: Mapping[str, Any], key: str, problems: list[str]) -> float | None:
    v = m.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        problems.append(f"{key} was not measured")
        return None
    return float(v)


def placement_problems(m: Mapping[str, Any]) -> list[str]:
    """SURROGATE, NOT A GATE (Gary 2026-10-12: the cuff visibly ran over the back of the hand).  One axial distance from one calculated plane cannot see a flare that covers the
    dorsal hand or an overrun at one angle; `inspection_problems` uses the volumetric `cuff_hand_clearance` instead.  Kept as a unit-tested control showing what the plane misses."""
    out: list[str] = []
    edge = _num(m, "cuff_distal_edge_proximal_of_wrist_plane_mm", out)
    gap = _num(m, "exposed_purple_forearm_gap_mm", out)
    if edge is not None and edge > CUFF_DISTAL_FROM_WRIST_MAX_MM:
        out.append(f"cuff sits {edge:.1f} mm proximal of the wrist plane; the limit is {CUFF_DISTAL_FROM_WRIST_MAX_MM:.1f} mm "
                   f"(cuff too far up the forearm)")
    if edge is not None and edge < CUFF_DISTAL_FROM_WRIST_MIN_MM:
        out.append(f"cuff overruns the wrist plane by {-edge:.1f} mm toward the hand; the limit is {-CUFF_DISTAL_FROM_WRIST_MIN_MM:.1f} mm")
    if gap is not None and gap > WRIST_GAP_MAX_MM:
        out.append(f"{gap:.1f} mm of purple forearm shows between the cuff and the wrist plane; the limit is {WRIST_GAP_MAX_MM:.0f} mm")
    return out


def object_problems(m: Mapping[str, Any]) -> list[str]:
    """No wrap, spacer or other invented intermediate object; every candidate object is a cuff object of its side."""
    names = m.get("candidate_objects")
    if not isinstance(names, Sequence) or isinstance(names, str) or not names:
        return ["the candidate's object list was not recorded"]
    out: list[str] = []
    for n in names:
        if _FORBIDDEN_OBJECT.search(str(n)):
            out.append(f"object {n!r} is a wrap/spacer/connector; the approved generated cuff has none and none may be created")
        elif not ALLOWED_OBJECT.match(str(n)):
            out.append(f"object {n!r} is not a cuff object of the source")
    mids = m.get("intermediate_objects_between_cuff_and_hand")
    if mids is None:
        out.append("intermediate objects between cuff and hand were not measured")
    elif list(mids):
        out.append(f"{len(list(mids))} object(s) sit between the cuff and the hand: {list(mids)!r}")
    return out


def proof_problems(proof: Mapping[str, Any] | None, approved_hand_sha256: Sequence[str]) -> list[str]:
    """Placement is proven only on the actual approved hand, wrist and cuff, in matched front/back/radial/ulnar views."""
    if not isinstance(proof, Mapping):
        return ["no placement proof was recorded"]
    out: list[str] = []
    if proof.get("hand_geometry_sha256") not in set(approved_hand_sha256):
        out.append("the placement proof does not name the approved hand geometry (sha256 mismatch or absent)")
    if str(proof.get("fixture_kind", "")).lower() in FIXTURE_KINDS_REFUSED or not proof.get("fixture_kind") == "approved_hand_and_wrist":
        out.append(f"placement was proven on {proof.get('fixture_kind')!r}; a cylinder or generic arm fixture is not proof "
                   f"(fixture_kind must be 'approved_hand_and_wrist')")
    views = proof.get("views")
    seen = {v.get("id"): v for v in views} if isinstance(views, list) else {}
    for vid in PLACEMENT_VIEWS:
        v = seen.get(vid)
        if v is None:
            out.append(f"the matched {vid} view is missing from the placement proof")
            continue
        if not v.get("sha256"):
            out.append(f"the {vid} view has no image hash")
        for part in ("hand", "wrist", "cuff"):
            if part not in (v.get("contains") or []):
                out.append(f"the {vid} view does not contain the {part}")
        if not v.get("source_sha256") or not v.get("candidate_sha256"):
            out.append(f"the {vid} view is not a matched source/candidate pair")
        for kind in PLACEMENT_KINDS:
            if kind not in (v.get("kinds") or []):
                out.append(f"the {vid} view has no {kind} capture")
    return out


def fusion_problems(m: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    n = m.get("fused_hand_or_finger_faces")
    if isinstance(n, bool) or not isinstance(n, int):
        out.append("fused hand/finger geometry was not measured")
    elif n > 0:
        out.append(f"{n} face(s) of hand, finger or thumb geometry are fused into the cuff")
    return out


def ornament_problems(m: Mapping[str, Any]) -> list[str]:
    """The ornament must be MODELED: relief measured on the clay geometry.  Flat texture, normal-map or decal relief never satisfies the requirement, and an
    exact appearance hash or a matching colour distribution says nothing about geometry (the appearance record is judged separately)."""
    out: list[str] = []
    orn = m.get("ornament")
    if not isinstance(orn, Mapping):
        return ["no ornament inventory was measured on the geometry"]
    for name, (need_n, need_h, need_facets) in ORNAMENT_MINIMA.items():
        f = orn.get(name)
        if not isinstance(f, Mapping) or not f.get("count"):
            out.append(f"{name}: missing as modeled geometry")
            continue
        if f.get("relief_source") not in ORNAMENT_RELIEF_SOURCES:
            out.append(f"{name}: its relief comes from {f.get('relief_source')!r}; only relief measured on the clay geometry counts (flat texture or normal-map relief cannot satisfy a modeled ornament)")
        if f["count"] < need_n:
            out.append(f"{name}: {f['count']} found, {need_n} required")
        r = f.get("modeled_relief_mm")
        if isinstance(r, bool) or not isinstance(r, (int, float)) or r < need_h:
            out.append(f"{name}: modeled relief {r!r} mm is below {need_h} mm (flat or absent, not geometry)")
        if need_facets is not None:
            fc = f.get("facets")
            if isinstance(fc, bool) or not isinstance(fc, int) or fc < need_facets:
                out.append(f"{name}: {fc!r} facets, at least {need_facets} required (a faceted gem)")
    return out


def preservation_problems(m: Mapping[str, Any], contract: Mapping[str, Any]) -> list[str]:
    """The candidate keeps the source's raised ring bands (geometry, in clay) and carries ONLY the candidate04 appearance.

    The source's own colours are never the target: the appearance record must name the Astral Diamond / candidate04
    authority and pass the fail-closed leaf scan.  A colour-area percentage cannot establish it.
    """
    out: list[str] = []
    if m.get("features_measured_in") != "clay":
        out.append("ring relief must be measured in clay (untextured) so painted relief cannot pass")
    rb = m.get("ring_bands")
    if not isinstance(rb, Mapping) or not rb.get("count"):
        out.append("ring_bands: missing")
    else:
        if rb["count"] < MIN_RING_BANDS:
            out.append(f"ring_bands: {rb['count']} found; the source has at least {MIN_RING_BANDS}")
        r = rb.get("min_modeled_relief_mm")
        if isinstance(r, bool) or not isinstance(r, (int, float)) or r < MIN_RING_RELIEF_MM:
            out.append(f"ring_bands: modeled relief {r!r} mm is below {MIN_RING_RELIEF_MM} mm (painted or absent, not geometry)")
    out += _census.leaf_problems(m.get("appearance"), "final_candidate", contract)
    return out


def weights_problems(m: Mapping[str, Any]) -> list[str]:
    """The hard cuff is rigidly weighted to the forearm only: no Hand-bone (or digit) weight on any cuff vertex, and full LowerArm weight (Amendment 1: rigid jewellery never bends or shears with the hand)."""
    w = m.get("weight_summary")
    if not isinstance(w, Mapping):
        return ["the cuff's weight summary was not measured"]
    out: list[str] = []
    hw, lw = w.get("hand_bone_max_weight"), w.get("lowerarm_min_weight")
    if isinstance(hw, bool) or not isinstance(hw, (int, float)):
        out.append("the maximum Hand-bone weight on the cuff was not measured")
    elif hw > 0.0:
        out.append(f"a cuff vertex carries Hand-bone weight {hw:.2f}: the hard cuff is rigid on LowerArm and must not deform with the hand")
    if isinstance(lw, bool) or not isinstance(lw, (int, float)) or lw < 1.0 - 1e-6:
        out.append(f"the minimum LowerArm weight on the cuff is {lw!r}; every cuff vertex must be fully weighted to LowerArm")
    return out


def lineage_problems(m: Mapping[str, Any], rejected_shas: Sequence[str]) -> list[str]:
    """A rejected candidate and every descendant is unschedulable: the record's own hash and every ancestor hash must be absent from the rejected set; an unrecorded lineage is a failure."""
    lin = m.get("lineage_sha256")
    if not isinstance(lin, Sequence) or isinstance(lin, str) or not lin:
        return ["the candidate's lineage (its own sha256 and every ancestor) was not recorded"]
    bad = [x for x in lin if x in set(rejected_shas)]
    return [f"the candidate descends from rejected {x[:8]}; a rejected candidate and its descendants may not be rehabilitated under a new name" for x in bad]


def rejected_shas(repo_root=None) -> list[str]:
    """Every sha256 ruled REJECTED/NO_GO in the product's candidate-rulings.json."""
    import json
    from pathlib import Path
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    f = root / "avatar-projects/lord-z/candidate-rulings.json"
    try:
        return [e["sha256"] for e in json.loads(f.read_text("utf-8")).get("rulings", []) if str(e.get("ruling", "")).upper().startswith(("REJECT", "NO_GO", "NO-GO"))]
    except (OSError, ValueError):
        return []


def inspection_problems(m: Mapping[str, Any], contract: Mapping[str, Any], approved_hand_sha256: Sequence[str], rejected: Sequence[str] | None = None) -> list[str]:
    """Every reason a fitted cuff candidate is refused.  Placement is judged ONLY by the volumetric hand clearance on the exact approved hand (rest and every pose)."""
    return (weights_problems(m) + lineage_problems(m, rejected_shas() if rejected is None else rejected) + _clearance.clearance_problems(m.get("hand_clearance"), approved_hand_sha256) + object_problems(m) + proof_problems(m.get("placement_proof"), approved_hand_sha256)
            + fusion_problems(m) + preservation_problems(m, contract) + ornament_problems(m))
