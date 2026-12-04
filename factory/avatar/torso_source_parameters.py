"""Source-bound torso landmarks and measurements.

These values describe *where* a torso package is cut and scored.  They are
derived from the registered Meshy source, not inherited from a previous plan.
Every measured leaf carries the source sha256 so a source-authority change
invalidates the parameter set as decisively as it invalidates the mesh.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


PARAMETER_PATH = Path("contracts/source/lord-z-torso-parameters.json")
SCHEMA = "af-torso-source-parameters/1"
STRETCH_KIND = "EXTRACTED_SOURCE_SURFACE_REST_EDGES"


class SourceParameterRefused(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iter_measured_parameters(document: dict):
    """Yield ``(dotted_path, leaf)`` for every measured parameter leaf."""
    def walk(value, path):
        if isinstance(value, dict) and {"value", "origin", "source_sha256"} <= set(value):
            yield ".".join(path), value
            return
        if isinstance(value, dict):
            for key, child in value.items():
                yield from walk(child, path + [str(key)])
    yield from walk(document.get("parameters", {}), [])


def binding_problems(document: dict, source_sha256: str) -> list[str]:
    problems = []
    if document.get("schema") != SCHEMA:
        problems.append(f"schema is {document.get('schema')!r}, need {SCHEMA!r}")
    if document.get("source_sha256") != source_sha256:
        problems.append(
            f"parameter set source {document.get('source_sha256')} does not match resolved source {source_sha256}")
    required = {
        "registration", "cut_planes", "ring_heights", "shoulder_planes",
        "extraction", "midline_box", "refinement_zone", "relief_bands_3d",
        "relief_rectangles_rendered", "review_views", "stretch_reference",
    }
    missing = sorted(required - set(document.get("parameters", {})))
    if missing:
        problems.append(f"parameter set lacks required groups {missing}")
    leaves = list(iter_measured_parameters(document))
    if not leaves:
        problems.append("parameter set has no measured leaves")
    for path, leaf in leaves:
        if leaf.get("source_sha256") != source_sha256:
            problems.append(
                f"parameter {path} cites source {leaf.get('source_sha256')}, resolved source is {source_sha256}")
        if not str(leaf.get("origin") or "").strip():
            problems.append(f"parameter {path} has no measurement origin")
    return problems


def load(*, repo_root, authority: dict) -> dict:
    path = Path(repo_root) / PARAMETER_PATH
    try:
        document = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourceParameterRefused(f"torso source parameters are unreadable: {exc}") from exc
    source = str(authority.get("glb_sha256") or "")
    problems = binding_problems(document, source)
    if problems:
        raise SourceParameterRefused("; ".join(problems))
    require_stretch_reference(document, source)
    return document | {"path": str(path), "sha256": _sha256(path)}


def value(document: dict, group: str, name: str | None = None):
    node = document["parameters"][group]
    if name is not None:
        node = node[name]
    if not isinstance(node, dict) or "value" not in node:
        raise SourceParameterRefused(f"{group}{'.' + name if name else ''} is not a measured parameter")
    return node["value"]


def plan_spatial_kwargs(document: dict) -> dict:
    """Return every source-measured spatial input consumed by the torso plan.

    Keeping this mapping beside the validated parameter contract prevents a
    production caller from combining current cut planes with an old source
    selection window or local refinement box.
    """
    refinement = value(document, "refinement_zone")
    return {
        "z_top": float(value(document, "cut_planes", "upper_girdle_z_m")),
        "z_hip": float(value(document, "cut_planes", "lower_shorts_z_m")),
        "x_sh": abs(float(value(document, "shoulder_planes", "left_x_m"))),
        "xmax": float(value(document, "extraction", "abs_x_max_m")),
        "tail_center": value(document, "ring_heights", "tail_root_center_m"),
        "tail_r": float(value(document, "ring_heights", "tail_root_radius_m")),
        "midline_box": (*value(document, "midline_box", "z_m"),
                         float(value(document, "midline_box", "abs_x_max_m"))),
        "zone": [{
            "levels": int(refinement["levels"]),
            "z": list(refinement["z_m"]),
            "xmax": float(refinement["abs_x_max_m"]),
            "reach": float(refinement["reach_m"]),
            "taper": float(refinement["taper_m"]),
            "iters": int(refinement["iterations"]),
        }],
    }


def require_stretch_reference(document: dict, source_sha256: str) -> dict:
    leaf = document.get("parameters", {}).get("stretch_reference", {})
    val = leaf.get("value", {}) if isinstance(leaf, dict) else {}
    if leaf.get("source_sha256") != source_sha256:
        raise SourceParameterRefused("stretch reference source sha256 is stale")
    if val.get("kind") != STRETCH_KIND:
        raise SourceParameterRefused(
            "stretch must use the extracted source surface's own rest edge lengths, never a prior plan")
    return leaf


def candidate_binding_problems(record: dict, resolved_source_sha256: str) -> list[str]:
    """Refuse a candidate planned with another source or no parameter binding."""
    declared = (record.get("source_master_sha256") or record.get("source_sha256")
                or (record.get("source") or {}).get("sha256"))
    problems = []
    if declared != resolved_source_sha256:
        problems.append(
            f"candidate source {declared!r} does not match resolved source "
            f"{resolved_source_sha256}")
    bound = record.get("source_parameters")
    if not isinstance(bound, dict):
        problems.append("candidate has no source-bound torso parameter set")
        return problems
    if bound.get("source_sha256") != resolved_source_sha256:
        problems.append(
            f"candidate parameter source {bound.get('source_sha256')!r} does not "
            f"match resolved source {resolved_source_sha256}")
    embedded = bound.get("parameters")
    if not isinstance(embedded, dict):
        problems.append("candidate does not carry its measured torso parameters")
    else:
        problems.extend(binding_problems(
            {"schema": SCHEMA, "source_sha256": bound.get("source_sha256"),
             "parameters": embedded}, resolved_source_sha256))
    return problems


def build_source_rest_reference(vertices, faces, derived_vertices,
                                source_sha256: str) -> dict:
    """Bind each derived-derived candidate edge to its source-surface rest chord.

    ``vertices`` are the exact source-surface points immediately after source
    projection and before any later writer can move them.  Authored and
    boundary-transition edges are excluded and judged by their continuity and
    curvature gates.
    """
    vertices = np.asarray(vertices, dtype=float)
    derived = np.asarray(derived_vertices, dtype=bool)
    edges = sorted({(min(int(f[i]), int(f[(i + 1) % len(f)])),
                     max(int(f[i]), int(f[(i + 1) % len(f)])))
                    for f in faces for i in range(len(f))
                    if derived[int(f[i])] and derived[int(f[(i + 1) % len(f)])]})
    edge_array = np.asarray(edges, dtype=np.int64).reshape((-1, 2))
    lengths = (np.linalg.norm(vertices[edge_array[:, 0]] - vertices[edge_array[:, 1]], axis=1)
               if len(edge_array) else np.empty(0, dtype=float))
    return {
        "kind": STRETCH_KIND,
        "source_sha256": source_sha256,
        "edges": edge_array,
        "lengths_m": lengths,
    }


def measure_source_rest_stretch(vertices, faces, reference: dict,
                                source_sha256: str) -> dict:
    if reference.get("kind") != STRETCH_KIND:
        raise SourceParameterRefused("stretch reference is not the extracted source surface")
    if reference.get("source_sha256") != source_sha256:
        raise SourceParameterRefused("stretch reference source sha256 does not match resolved authority")
    edges = np.asarray(reference.get("edges"), dtype=np.int64).reshape((-1, 2))
    rest = np.asarray(reference.get("lengths_m"), dtype=float)
    if len(edges) != len(rest) or not len(edges):
        raise SourceParameterRefused("stretch reference has no bound source edges")
    # Refuse a topology change that silently drops or invents a scored edge.
    actual = {tuple(sorted((int(f[i]), int(f[(i + 1) % len(f)]))))
              for f in faces for i in range(len(f))}
    missing = [tuple(map(int, e)) for e in edges if tuple(map(int, e)) not in actual]
    if missing:
        raise SourceParameterRefused(f"delivered mesh lacks {len(missing)} source-rest edges")
    valid = rest > 1e-3
    if not valid.any():
        raise SourceParameterRefused("stretch reference has no source edge at least 1 mm long")
    vertices = np.asarray(vertices, dtype=float)
    now = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    ratios = now[valid] / rest[valid]
    return {
        "reference_kind": STRETCH_KIND,
        "source_sha256": source_sha256,
        "edges": int(valid.sum()),
        "max": float(ratios.max()),
        "p99": float(np.percentile(ratios, 99)),
    }


def _leaf(value_, source, origin, method, units=None):
    out = {"value": value_, "source_sha256": source, "origin": origin,
           "method": method}
    if units:
        out["units"] = units
    return out


def derive(vertices, faces, colours, *, source_sha256: str,
           registration: dict, skin_mask) -> dict:
    """Measure the complete torso plan frame from one registered source.

    The algorithms deliberately use only the registered source surface and its
    source material classification.  Skeleton positions and earlier candidate
    plans are not inputs.
    """
    import trimesh
    from scipy.ndimage import gaussian_filter1d

    V = np.asarray(vertices, dtype=float)
    F = np.asarray(faces, dtype=np.int64)
    skin = np.asarray(skin_mask, dtype=bool)
    edges = np.unique(np.sort(np.vstack((F[:, [0, 1]], F[:, [1, 2]],
                                         F[:, [2, 0]])), axis=1), axis=0)
    mid = V[edges].mean(axis=1)
    transition = (skin[edges[:, 0]] != skin[edges[:, 1]]) & \
        (np.abs(mid[:, 0]) < .22) & (mid[:, 2] > .60) & (mid[:, 2] < 1.20)
    z = np.sort(mid[transition, 2])
    clusters = [q for q in np.split(z, np.where(np.diff(z) > .012)[0] + 1)
                if len(q) >= 100]
    if len(clusters) < 2:
        raise SourceParameterRefused("source has no measurable shorts boundaries")
    lower, upper = clusters[0], clusters[-1]
    hip_z = float(np.percentile(lower, 5))
    waistband_z = float(np.percentile(upper, 95))

    mesh = trimesh.Trimesh(V, F, process=False)

    def sections_at(z0):
        section = mesh.section(plane_origin=[0, 0, float(z0)],
                               plane_normal=[0, 0, 1])
        return [] if section is None else list(section.discrete)

    # The upper girdle is the last separate torso section before the arm loops
    # merge into it.  A 5 mm scan makes the result independent of vertex rows.
    scan_z = np.arange(waistband_z + .12, min(V[:, 2].max() - .1, waistband_z + .45), .005)
    body_width = []
    loop_counts = []
    for zz in scan_z:
        loops = sections_at(zz)
        central = [q for q in loops if q[:, 0].min() < 0 < q[:, 0].max()]
        if not central:
            body_width.append(np.nan); loop_counts.append(0); continue
        q = min(central, key=lambda p: abs(float(p[:, 0].mean())))
        body_width.append(float(q[:, 0].max() - q[:, 0].min()))
        loop_counts.append(len(loops))
    body_width = np.asarray(body_width)
    merge = None
    for i in range(3, len(scan_z)):
        prior = np.nanmedian(body_width[max(0, i - 3):i])
        if np.isfinite(body_width[i]) and body_width[i] > prior * 1.35 and loop_counts[i] <= 2:
            merge = i
            break
    if merge is None:
        raise SourceParameterRefused("source shoulder-to-torso merge landmark was not found")
    upper_z = float(scan_z[merge] - .005)

    # Shoulder plane: median half-width through the source's shoulder taper,
    # 100-140 mm above the torso/arm merge.  This is the surface saddle, not a
    # skeleton joint copied from another asset.
    shoulder_widths = []
    for zz in np.arange(upper_z + .10, upper_z + .145, .005):
        loops = sections_at(zz)
        central = [q for q in loops if q[:, 0].min() < 0 < q[:, 0].max()]
        if central:
            q = max(central, key=len)
            shoulder_widths.append((float(q[:, 0].max() - q[:, 0].min())) * .5)
    if not shoulder_widths:
        raise SourceParameterRefused("source shoulder taper could not be sectioned")
    shoulder_x = float(np.median(shoulder_widths))

    # Tail attachment: the separate posterior tail loop disappears into the
    # central body loop.  The last separate loop supplies radius; the first
    # merged central loop supplies attachment height and back position.
    tail_samples = []
    merged_tail_z = None
    merged_tail_y = None
    for zz in np.arange(hip_z, waistband_z, .005):
        loops = sections_at(zz)
        posterior = [q for q in loops if abs(float(q[:, 0].mean())) < .05
                     and float(q[:, 1].mean()) > .12]
        if posterior:
            q = max(posterior, key=len)
            tail_samples.append(q)
        elif tail_samples:
            central = [q for q in loops if q[:, 0].min() < 0 < q[:, 0].max()]
            if central:
                q = max(central, key=len)
                merged_tail_z = float(zz)
                merged_tail_y = float(q[:, 1].max())
                break
    if not tail_samples or merged_tail_z is None:
        raise SourceParameterRefused("source tail attachment landmark was not found")
    tq = tail_samples[-1]
    tail_radius = float(.25 * ((tq[:, 0].max() - tq[:, 0].min()) +
                               (tq[:, 1].max() - tq[:, 1].min())))
    tail_center = [float(tq[:, 0].mean()), merged_tail_y, merged_tail_z]

    # Front midline curvature names the navel and lower pectoral edge.
    profile_z = np.arange(waistband_z + .005, upper_z - .015, .0025)
    profile_y = []
    for zz in profile_z:
        pick = (np.abs(V[:, 2] - zz) < .002) & (np.abs(V[:, 0]) < .012) & (V[:, 1] < 0) & skin
        profile_y.append(float(np.percentile(V[pick, 1], 5)) if pick.any() else np.nan)
    profile_y = np.asarray(profile_y)
    ok = np.isfinite(profile_y)
    if ok.sum() < 20:
        raise SourceParameterRefused("source front midline profile is incomplete")
    profile_y = np.interp(profile_z, profile_z[ok], profile_y[ok])
    high = profile_y - gaussian_filter1d(profile_y, 5)
    # The navel is the strongest lower-half inward landmark.  Splitting the
    # measured waistband-to-girdle span in half prevents the lower pectoral
    # edge from being mislabeled as the navel on a strongly defined source.
    lower_mask = profile_z < ((waistband_z + upper_z) * .5)
    navel_z = float(profile_z[np.where(lower_mask)[0][np.argmax(high[lower_mask])]])
    upper_mask = profile_z > navel_z + .035
    pec_z = float(profile_z[np.where(upper_mask)[0][np.argmax(high[upper_mask])]])

    # Torso half-width at the navel anchors all horizontal anatomy windows.
    loops = sections_at(navel_z)
    central = [q for q in loops if q[:, 0].min() < 0 < q[:, 0].max()]
    q = max(central, key=len)
    navel_half = float((q[:, 0].max() - q[:, 0].min()) * .5)

    source = source_sha256
    origin_skin = "registered Meshy source skin/non-skin transition edges"
    origin_section = "registered Meshy source horizontal surface sections"
    origin_profile = "registered Meshy source front-midline curvature profile"
    p = {
        "registration": _leaf(registration, source,
            "approved plate-match PRESCREEN_PASS registration", "replay bound prescreen transform"),
        "cut_planes": {
            "waistband_z_m": _leaf(waistband_z, source, origin_skin,
                "95th percentile of upper dense shorts/skin transition cluster", "m"),
            "lower_shorts_z_m": _leaf(hip_z, source, origin_skin,
                "5th percentile of lower dense shorts/skin transition cluster", "m"),
            "upper_girdle_z_m": _leaf(upper_z, source, origin_section,
                "last 5 mm section before central torso loop merges with arm loops", "m"),
        },
        "ring_heights": {
            "hip_left_z_m": _leaf(hip_z, source, origin_skin,
                "source lower shorts/skin transition landmark", "m"),
            "hip_right_z_m": _leaf(hip_z, source, origin_skin,
                "source lower shorts/skin transition landmark", "m"),
            "upper_girdle_z_m": _leaf(upper_z, source, origin_section,
                "source torso/arm merge landmark", "m"),
            "tail_root_center_m": _leaf(tail_center, source, origin_section,
                "last separate posterior tail section and first merged body section", "m"),
            "tail_root_radius_m": _leaf(tail_radius, source, origin_section,
                "mean semi-diameter of last separate posterior tail section", "m"),
        },
        "shoulder_planes": {
            "left_x_m": _leaf(shoulder_x, source, origin_section,
                "median source shoulder-taper half-width 100-140 mm above arm merge", "m"),
            "right_x_m": _leaf(-shoulder_x, source, origin_section,
                "negative of the measured left/right symmetric shoulder-taper half-width", "m"),
        },
        "extraction": {
            "region_z_m": _leaf([hip_z, upper_z], source,
                "source lower-shorts and torso/arm-merge landmarks",
                "inclusive source-surface extraction span", "m"),
            "abs_x_max_m": _leaf(shoulder_x, source, origin_section,
                "source shoulder-taper half-width", "m"),
        },
        "midline_box": {
            "z_m": _leaf([waistband_z, pec_z], source, origin_profile,
                "waistband landmark through lower pectoral-edge curvature landmark", "m"),
            "abs_x_max_m": _leaf(navel_half * .62, source, origin_section,
                "62% of source torso half-width at the navel; covers source central relief", "m"),
        },
    }

    abdomen_x = navel_half * .64
    midline_x = navel_half * .23
    chest_x = min(shoulder_x * .44, navel_half * .85)
    oblique_lo, oblique_hi = navel_half * .49, navel_half * .76
    abd_z = [waistband_z + .015, pec_z]
    chest_z = [pec_z - .005, upper_z - .04]
    mid_z = [waistband_z + .01, navel_z + .02]
    p["relief_bands_3d"] = {
        "abdomen_front": _leaf([abd_z[0], abd_z[1], 0., abdomen_x, "front"], source, origin_profile, "source landmark rectangle", "m"),
        "chest_front": _leaf([chest_z[0], chest_z[1], 0., chest_x, "front"], source, origin_profile, "source landmark rectangle", "m"),
        "midline_abdomen": _leaf([mid_z[0], pec_z, 0., midline_x, "front"], source, origin_profile, "source landmark rectangle", "m"),
        "obliques_front": _leaf([abd_z[0], upper_z - .045, oblique_lo, oblique_hi, "front"], source, origin_profile, "source landmark rectangle", "m"),
        "back": _leaf([abd_z[0], upper_z - .02, 0., shoulder_x * .78, "back"], source, origin_section, "source landmark rectangle", "m"),
    }
    p["refinement_zone"] = _leaf(
        {
            "levels": 2,
            "z_m": [waistband_z + .005, upper_z - .031],
            "abs_x_max_m": navel_half,
            "reach_m": .03,
            "taper_m": .02,
            "iterations": 4,
        }, source, origin_profile,
        "source landmark span and source torso half-width at the navel; "
        "algorithmic subdivision count, reach, taper and iterations are unchanged")
    p["relief_rectangles_rendered"] = {
        "abdomen_front": _leaf(["close_abdomen_navel", 0., abdomen_x, abd_z[0], abd_z[1]], source, origin_profile, "matched render scoring rectangle", "m"),
        "midline_navel": _leaf(["close_abdomen_navel", 0., midline_x, mid_z[0], mid_z[1]], source, origin_profile, "matched render scoring rectangle", "m"),
        "chest_front": _leaf(["close_chest", 0., chest_x, chest_z[0], chest_z[1]], source, origin_profile, "matched render scoring rectangle", "m"),
        "obliques_front": _leaf(["close_obliques_front", oblique_lo, oblique_hi, abd_z[0], abd_z[1]], source, origin_profile, "matched render scoring rectangle", "m"),
    }
    full_z = float((hip_z + upper_z) * .5)
    p["review_views"] = {
        "full_center_z_m": _leaf(full_z, source, origin_section, "midpoint of source package span", "m"),
        "chest_center_z_m": _leaf(float(sum(chest_z) * .5), source, origin_profile, "centre of source chest score band", "m"),
        "abdomen_center_z_m": _leaf(navel_z, source, origin_profile, "source navel curvature landmark", "m"),
        "oblique_center_z_m": _leaf(float(sum(abd_z) * .5), source, origin_profile, "centre of source abdomen/oblique score band", "m"),
        "back_center_z_m": _leaf(float(sum(abd_z) * .5), source, origin_profile, "centre of source back anatomy band", "m"),
        "pelvis_center_z_m": _leaf(float((hip_z + waistband_z) * .5), source, origin_skin, "midpoint of source shorts span", "m"),
    }
    p["stretch_reference"] = _leaf(
        {"kind": STRETCH_KIND, "minimum_rest_edge_m": .001}, source,
        "exact extracted source-surface positions of derived vertices",
        "score delivered derived-derived edges against their own source-surface rest chords")
    return {"schema": SCHEMA, "product": "lord-z", "component": "torso-back-pelvis",
            "source_sha256": source, "parameters": p}
