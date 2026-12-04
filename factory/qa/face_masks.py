"""Source-derived transition masks for the Relay fidelity measurement (host only, numpy only, no Blender/Unity).

WHAT A TRANSITION MASK IS.  ``face_fidelity.measure`` needs, per frozen camera, a pixel mask of the zone in which the candidate is ALLOWED to differ from the
approved Meshy source (the authored eyelid aperture), so that normal / material continuity can be measured across the boundary of that zone.  Everything outside
the mask must match the source.  A mask that is too generous therefore hides real fidelity loss (eyebrow, cheek, hair, eyeliner band) -- so the mask here is

    * NARROW: the eyelid aperture opening of each eye (the closed polygon the reviewed interface already carries: ``opening-<side>.json`` +
      ``mesh_vertex_indices`` into the interface mesh) plus an outward rim of ``rim_out_mm`` (the eyelid-rim / socket ring).  Nothing else.
    * SOURCE/INTERFACE-DERIVED: no colour threshold, no sphere around an "eye centre", no image of any rejected candidate.  The interface is only a topology
      and CONTROL reference (it supplies the opening polygon); it is never an appearance reference.
    * FROZEN: ``definition`` records the parameters, the input hashes, the camera-set hash, each mask's sha256 / area fraction and a frozen ``max_area_fraction``
      per camera.  ``definition['definition_sha256']`` binds all of it.
    * SELF-REFUSING: ``mask_problems`` checks a mask against independently declared PROTECTED ZONES (eyeliner band, eyebrow/hair, cheek, canthus sides, everything
      outside the eye socket radius ``allowed_outward_mm``) and REFUSES any mask that intersects one, exceeds its frozen area, mismatches its hash or omits an eye
      the camera is declared to show.  ``build_masks`` runs this check on its own output and raises ``MaskRefused`` rather than return an oversized mask.

GEOMETRY.  For each eye the opening polygon is expressed in the eye's own plane (centre = mean of the opening loop, normal = the interface's source-space eye
forward, up orthogonalised against it).  Every image pixel is unprojected onto that plane along its camera ray, giving plane coordinates in millimetres; the
mask / protected tests are made in those coordinates (signed distance to the polygon, upper / lower envelope).  A pixel counts only where the eye plane point is
not occluded by the interface surface (so a far eye hidden behind the nose yields an empty mask for that eye, and the camera declares it).  The eye plane is
tangent at the opening centre; over the ~16 mm opening half width the surface departs from it by about a millimetre, which is below the rim width and is
recorded as a limitation rather than hidden.

This module is a MEASUREMENT AID, not a verdict: it emits masks and a definition and has no pass/fail of its own beyond refusing an unsafe mask.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from factory.qa import face_fidelity as FF

SCHEMA = "relay-transition-mask-definition/1"
TOOL_VERSION = "2"
EYES = ("left", "right")

# generator parameters (frozen into the definition)
RIM_OUT_MM = 1.0                  # outward width of the eyelid-rim / socket ring added around the aperture opening
MIN_PLANE_COS = 0.2               # |ray . eye-forward| below this: the eye plane is edge-on, the pixel is not unprojected
VISIBILITY_TOL_MM = 3.0           # the plane point is occluded if the interface surface is nearer than this
MIN_EYE_PIXELS = 25               # an eye counts as visible in a camera only with at least this many mask pixels
NEIGHBOURHOOD_MM = 30.0           # protected sub-zones are asserted within this distance of an opening
AREA_MARGIN = 1.25                # frozen max_area_fraction = AREA_MARGIN * measured fraction (rounded up)
# skin-continuity guard band (CONTINUITY_VERSION below).  Camera independent: widths are millimetres in the validated aperture's eye plane, defined as FIXED MULTIPLES of the declared
# rim width (never tuned on a measured result), symmetric about the mask edge: the aperture interior and the band out to GUARD_FACTOR * rim_out_mm beyond the mask edge are excluded
# from skin-continuity pairs, and the skin ring that is compared lies in the next RING_FACTOR * rim_out_mm.
CONTINUITY_VERSION = FF.CONTINUITY_VERSION
GUARD_FACTOR = 2.0
RING_FACTOR = 3.0
MAX_GUARD_MM = 4.0                # hard bound: a guard band wider than this could hide the lid / socket region itself
MAX_RING_MM = 6.0
# protected-zone parameters (declared SEPARATELY from the generator so an oversized generator is caught)
ALLOWED_OUTWARD_MM = 1.25         # the farthest a mask may reach beyond the opening polygon
EYELINER_BAND_MM = 6.0            # extent of the eyeliner band above the aperture's upper envelope; beyond it is eyebrow / hair


class MaskRefused(FF.FidelityRefused):
    """A transition mask is unsafe or unbound; it must not be used."""


def _canon(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def mask_sha256(mask) -> str:
    m = np.asarray(mask, bool)
    return hashlib.sha256(str(m.shape).encode() + b"\n" + np.packbits(m.reshape(-1)).tobytes()).hexdigest()


def _file_sha(path) -> str:
    return FF._file_sha(path)


def _r(x, nd=9):
    return round(float(x), nd)


# --------------------------------------------------------------------------------------------------- inputs
def read_registration(path) -> np.ndarray:
    """4x4 interface(target) -> source matrix from a registration JSON (``acceptance.normal_surface.target_to_source_gltf``) or a top-level ``matrix``."""
    doc = json.loads(Path(path).read_text("utf-8"))
    m = doc.get("matrix")
    if m is None:
        m = ((doc.get("acceptance") or {}).get("normal_surface") or {}).get("target_to_source_gltf")
    m = np.asarray(m if m is not None else [], float)
    if m.shape != (4, 4):
        raise MaskRefused(f"{path}: no 4x4 registration matrix")
    return m


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not n > 0:
        raise MaskRefused("zero-length direction in the topology views")
    return v / n


def load_interface(interface) -> dict:
    """The interface mesh as a dict (path -> face_fidelity.load_glb_mesh; a dict is passed through).  Used as TOPOLOGY / CONTROL geometry only."""
    if isinstance(interface, dict):
        return interface
    return FF.load_glb_mesh(interface)


def eye_geometry(interface, topology_json, to_source=None) -> dict:
    """{side: {points (N,3) source-space metres, centre, normal, up, axis, poly_mm (N,2) plane coordinates, width_mm, height_mm, indices}} from the interface's own
    opening data.  Every missing piece is a refusal; nothing is borrowed from another eye or from a rejected candidate."""
    mesh = load_interface(interface)
    P = np.asarray(mesh["positions"], float)
    M = np.eye(4) if to_source is None else np.asarray(to_source, float)
    if M.shape != (4, 4):
        raise MaskRefused("to_source must be a 4x4 matrix")
    Ps = P @ M[:3, :3].T + M[:3, 3]
    tp = Path(topology_json)
    try:
        topo = json.loads(tp.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise MaskRefused(f"the eye topology JSON is unreadable: {exc}") from exc
    out = {}
    for side in EYES:
        e = (topo.get("eyes") or {}).get(side)
        if not isinstance(e, dict):
            raise MaskRefused(f"the topology has no '{side}' eye")
        pf = (e.get("opening") or {}).get("polyline_file")
        if not pf:
            raise MaskRefused(f"{side}: the topology names no opening polyline file")
        try:
            op = json.loads((tp.parent / pf).read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise MaskRefused(f"{side}: opening file {pf} is unreadable: {exc}") from exc
        idx = np.asarray(op.get("mesh_vertex_indices") or [], np.int64)
        if len(idx) < 8 or idx.min() < 0 or idx.max() >= len(Ps):
            raise MaskRefused(f"{side}: opening vertex indices missing or outside the interface mesh")
        pts = Ps[idx]
        src = ((e.get("views") or {}).get("source")) or {}
        if "front" not in src or "up" not in src:
            raise MaskRefused(f"{side}: the topology carries no source-space eye frame (views.source.front/up)")
        n = _unit(src["front"])
        u = np.asarray(src["up"], float)
        u = _unit(u - n * (u @ n))
        a = np.cross(u, n)
        c = pts.mean(0)
        poly = ((pts - c) @ np.stack([a, u], 1)) * 1000.0
        # continuity is judged in the eye plane: the real interface loop has a ~3 mm DEPTH step (original facial-layer discontinuity) that the plane projection removes
        seg = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
        if seg.max() > 4.0 * max(np.median(seg), 1e-9):
            raise MaskRefused(f"{side}: the opening loop is not a continuous closed polyline in the eye plane (a segment is {seg.max() / max(np.median(seg), 1e-9):.1f}x the median)")
        out[side] = {"points": pts, "centre": c, "normal": n, "up": u, "axis": a, "poly_mm": poly, "indices": idx,
                     "width_mm": float(np.ptp(poly[:, 0])), "height_mm": float(np.ptp(poly[:, 1])), "opening_file": pf,
                     "opening_file_sha256": _file_sha(tp.parent / pf)}
    return out


# --------------------------------------------------------------------------------------------------- plane unprojection
def _pixel_rays(cam):
    W, H = cam["W"], cam["H"]
    sx = (np.arange(W) + 0.5)[None, :].repeat(H, 0)
    sy = (np.arange(H) + 0.5)[:, None].repeat(W, 1)
    if cam["persp"]:
        xn = (sx / W - 0.5) * 2.0
        yn = (0.5 - sy / H) * 2.0
        d = cam["f"][None, None, :] + cam["r"][None, None, :] * (xn * cam["tan"] * W / H)[..., None] + cam["u"][None, None, :] * (yn * cam["tan"])[..., None]
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        o = np.broadcast_to(cam["pos"], d.shape)
    else:
        s = cam["ortho_scale"]
        x = (sx / W - 0.5) * s * W / H
        y = (0.5 - sy / H) * s
        o = cam["pos"][None, None, :] + cam["r"][None, None, :] * x[..., None] + cam["u"][None, None, :] * y[..., None]
        d = np.broadcast_to(cam["f"], o.shape)
    return o, d


def plane_pixels(cam, geom, min_cos=MIN_PLANE_COS):
    """Unproject every pixel onto the eye plane.  -> (lx, ly in mm (NaN where edge-on), plane_depth along the camera axis, NaN where invalid)."""
    o, d = _pixel_rays(cam)
    n, c = geom["normal"], geom["centre"]
    dn = d @ n
    ok = np.abs(dn) >= min_cos
    t = np.where(ok, ((c - o) @ n) / np.where(ok, dn, 1.0), np.nan)
    q = o + d * t[..., None]
    rel = q - c
    lx = np.where(ok, rel @ geom["axis"] * 1000.0, np.nan)
    ly = np.where(ok, rel @ geom["up"] * 1000.0, np.nan)
    depth = np.where(ok, (q - cam["pos"]) @ cam["f"], np.nan)
    return lx, ly, depth


def _poly_fields(poly, px, py, chunk=12000):
    """Signed distance to the polygon (mm, inside negative) and the polygon's upper / lower envelope at each px (NaN where the vertical line misses it)."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ab2 = np.maximum((ab ** 2).sum(1), 1e-18)
    n = len(px)
    sd = np.empty(n)
    up = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    for s in range(0, n, chunk):
        x = px[s:s + chunk][:, None]
        y = py[s:s + chunk][:, None]
        t = np.clip(((x - a[:, 0]) * ab[:, 0] + (y - a[:, 1]) * ab[:, 1]) / ab2, 0.0, 1.0)
        dist = np.hypot(x - (a[:, 0] + t * ab[:, 0]), y - (a[:, 1] + t * ab[:, 1])).min(1)
        cross = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < a[:, 0] + (y - a[:, 1]) * ab[:, 0] / np.where(ab[:, 1] == 0, 1e-18, ab[:, 1]))
        inside = (cross.sum(1) % 2) == 1
        sd[s:s + chunk] = np.where(inside, -dist, dist)
        vx = ((a[:, 0] > x) != (b[:, 0] > x))
        yy = a[:, 1] + (x - a[:, 0]) * ab[:, 1] / np.where(ab[:, 0] == 0, 1e-18, ab[:, 0])
        has = vx.any(1)
        up[s:s + chunk] = np.where(has, np.where(vx, yy, -np.inf).max(1), np.nan)
        lo[s:s + chunk] = np.where(has, np.where(vx, yy, np.inf).min(1), np.nan)
    return sd, up, lo


def _eye_fields(cam, geom, neighbourhood_mm):
    """Per-pixel (H, W) arrays for ONE eye: sd (inf outside the neighbourhood / edge-on), up_env, lo_env, plane depth."""
    lx, ly, depth = plane_pixels(cam, geom)
    p = geom["poly_mm"]
    lo_b = p.min(0) - neighbourhood_mm
    hi_b = p.max(0) + neighbourhood_mm
    near = np.isfinite(lx) & (lx >= lo_b[0]) & (lx <= hi_b[0]) & (ly >= lo_b[1]) & (ly <= hi_b[1])
    sd = np.full(lx.shape, np.inf)
    up = np.full(lx.shape, np.nan)
    lo = np.full(lx.shape, np.nan)
    if near.any():
        s, u, l = _poly_fields(p, lx[near], ly[near])
        keep = s <= neighbourhood_mm
        idx = np.flatnonzero(near.reshape(-1))
        flat = sd.reshape(-1)
        fu, fl = up.reshape(-1), lo.reshape(-1)
        flat[idx[keep]] = s[keep]
        fu[idx[keep]] = u[keep]
        fl[idx[keep]] = l[keep]
    return {"sd": sd, "up": up, "lo": lo, "ly": ly, "depth": depth}


def _visible(cam, interface_mesh, depth, tol_mm):
    """True where nothing of the interface surface is nearer to the camera than the eye-plane point (the aperture hole shows deeper layers, which are farther)."""
    r = FF.rasterize(interface_mesh, cam)
    d = r["depth"].astype(np.float64)
    return np.isnan(d) | (d >= depth - tol_mm / 1000.0)


# --------------------------------------------------------------------------------------------------- the generator
def _normalise_cameras(cameras):
    cams = [dict(c) for c in cameras]
    names = [c.get("name") for c in cams]
    if not cams or len(set(names)) != len(names):
        raise MaskRefused("the camera set is empty or has duplicate names")
    return cams, {c["name"]: FF.normalize_camera(c) for c in cams}


def _scan(cams, norm, geoms, mesh_s, params, prot, extra=None):
    masks, zones, visible, info = {}, {}, {}, {}
    guard_mm = params["rim_out_mm"] * GUARD_FACTOR
    ring_mm = params["rim_out_mm"] * RING_FACTOR
    for c in cams:
        name = c["name"]
        cam = norm[name]
        shape = (cam["H"], cam["W"])
        allowed = np.zeros(shape, bool)
        mask = np.zeros(shape, bool)
        guard = np.zeros(shape, bool)
        ring = np.zeros(shape, bool)
        zone_acc = {k: np.zeros(shape, bool) for k in ("eyeliner_band", "eyebrow_hair", "cheek", "canthus_sides")}
        vis_eyes = []
        for side in EYES:
            g = geoms[side]
            f = _eye_fields(cam, g, max(NEIGHBOURHOOD_MM, params["rim_out_mm"] + 1.0))
            sd, up, lo = f["sd"], f["up"], f["lo"]
            vis = _visible(cam, mesh_s, f["depth"], params["visibility_tol_mm"])
            m = (sd <= params["rim_out_mm"]) & vis
            mask |= m
            guard |= (sd <= params["rim_out_mm"] + guard_mm) & vis
            ring |= (sd > params["rim_out_mm"] + guard_mm) & (sd <= params["rim_out_mm"] + guard_mm + ring_mm) & vis
            if int(m.sum()) >= params["min_eye_pixels"]:
                vis_eyes.append(side)
            cap = prot["allowed_outward_mm"]
            allowed |= sd <= cap
            ly = f["ly"]
            near = np.isfinite(sd)
            with np.errstate(invalid="ignore"):
                zone_acc["eyeliner_band"] |= near & np.isfinite(up) & (ly > up + cap) & (ly <= up + prot["eyeliner_band_mm"])
                zone_acc["eyebrow_hair"] |= near & np.isfinite(up) & (ly > up + prot["eyeliner_band_mm"])
                zone_acc["cheek"] |= near & np.isfinite(lo) & (ly < lo - cap)
                zone_acc["canthus_sides"] |= near & ~np.isfinite(up) & (sd > cap)
        masks[name] = mask
        if extra is not None:
            extra.setdefault("guard", {})[name] = guard | mask
            extra.setdefault("ring", {})[name] = ring & ~(guard | mask)          # a pixel in either eye's guard band is never a skin pixel
        zones[name] = {k: v & ~allowed for k, v in zone_acc.items()}
        zones[name]["outside_socket"] = ~allowed
        visible[name] = vis_eyes
        info[name] = {"shape": [shape[0], shape[1]], "visible_eyes": vis_eyes}
    return masks, zones, visible, info


def build_masks(interface, topology_json, cameras, *, to_source=None, rim_out_mm=RIM_OUT_MM, protected_params=None, max_area_fraction=None, check=True) -> dict:
    """Derive the per-camera transition masks.

    interface       interface GLB path (or a preloaded face_fidelity mesh dict); topology/control geometry only.
    topology_json   the interface's eye-topology.json (opening polylines are read from the files it names, beside it).
    cameras         frozen camera definitions (contract layout).  An optional ``expects_eyes`` list in a definition names the eyes it MUST show.
    to_source       4x4 interface->source registration (identity if the interface is already in source space).
    max_area_fraction  optional {camera: frozen limit}; by default AREA_MARGIN * measured (rounded up to 6 decimals).
    check           run ``mask_problems`` on the result and raise MaskRefused (default).  False exists only so tests can build an unsafe mask on purpose.

    Returns {'masks': {camera: bool (H, W)}, 'definition': {...}, 'sha256': str, 'protected': {camera: {zone: bool}}}.
    """
    cams, norm = _normalise_cameras(cameras)
    mesh = load_interface(interface)
    geoms = eye_geometry(mesh, topology_json, to_source)
    M = np.eye(4) if to_source is None else np.asarray(to_source, float)
    mesh_s = dict(mesh)
    mesh_s["positions"] = np.asarray(mesh["positions"], float) @ M[:3, :3].T + M[:3, 3]
    params = {"rim_out_mm": float(rim_out_mm), "min_plane_cos": MIN_PLANE_COS, "visibility_tol_mm": VISIBILITY_TOL_MM, "min_eye_pixels": MIN_EYE_PIXELS,
              "neighbourhood_mm": NEIGHBOURHOOD_MM, "area_margin": AREA_MARGIN}
    prot = {"allowed_outward_mm": ALLOWED_OUTWARD_MM, "eyeliner_band_mm": EYELINER_BAND_MM}
    prot.update(protected_params or {})
    guard_mm, ring_mm = params["rim_out_mm"] * GUARD_FACTOR, params["rim_out_mm"] * RING_FACTOR
    cont = {}
    masks, zones, visible, info = _scan(cams, norm, geoms, mesh_s, params, prot, cont)
    interface_sha = _file_sha(interface) if not isinstance(interface, dict) else None
    per_cam = {}
    for c in cams:
        n = c["name"]
        px = int(masks[n].sum())
        frac = px / float(masks[n].size)
        lim = (max_area_fraction or {}).get(n)
        if lim is None:
            lim = float(np.ceil(frac * AREA_MARGIN * 1e6) / 1e6)
        per_cam[n] = {**info[n], "expects_eyes": sorted(c.get("expects_eyes", [])), "mask_sha256": mask_sha256(masks[n]), "area_px": px,
                      "area_fraction": _r(frac, 9), "max_area_fraction": _r(lim, 9),
                      "guard_mask_sha256": mask_sha256(cont["guard"][n]), "guard_area_fraction": _r(float(cont["guard"][n].mean()), 9),
                      "ring_mask_sha256": mask_sha256(cont["ring"][n]), "ring_area_fraction": _r(float(cont["ring"][n].mean()), 9)}
    body = {"schema": SCHEMA, "tool": "factory.qa.face_masks", "tool_version": TOOL_VERSION, "kind": "eyelid_aperture_rim_and_socket_ring",
            "rule": ("mask = pixels whose eye-plane point lies inside the interface's eyelid-aperture opening polygon or within rim_out_mm outside it, where the eye plane "
                     "point is not occluded by the interface surface.  Nothing else; no colour rule, no sphere, no rejected-candidate frame."),
            "parameters": params, "protected": prot,
            "protected_rule": ("a mask pixel is forbidden if it falls in: eyeliner_band (above the aperture upper envelope by more than allowed_outward_mm up to eyeliner_band_mm), "
                               "eyebrow_hair (higher), cheek (below the lower envelope by more than allowed_outward_mm), canthus_sides (beyond the opening's x-range by more "
                               "than allowed_outward_mm), or outside_socket (farther than allowed_outward_mm from every opening)."),
            "registration_to_source": [[_r(v, 12) for v in row] for row in M.tolist()],
            "inputs": {"interface_sha256": interface_sha, "topology_sha256": _file_sha(topology_json),
                       "openings": {s: {"file": geoms[s]["opening_file"], "sha256": geoms[s]["opening_file_sha256"], "vertices": int(len(geoms[s]["indices"])),
                                        "width_mm": _r(geoms[s]["width_mm"], 4), "height_mm": _r(geoms[s]["height_mm"], 4)} for s in EYES}},
            "continuity": {"version": CONTINUITY_VERSION, "guard_factor": GUARD_FACTOR, "ring_factor": RING_FACTOR, "guard_band_mm": _r(guard_mm, 9), "ring_mm": _r(ring_mm, 9),
                           "max_guard_band_mm": MAX_GUARD_MM, "max_ring_mm": MAX_RING_MM,
                           "rule": ("guard = pixels whose eye-plane point lies within rim_out_mm + guard_band_mm of the validated opening polygon (so it contains the mask: the aperture "
                                    "interior, the rim ring and a symmetric band beyond the mask edge); ring = the skin annulus beyond the guard out to + ring_mm; skin-continuity pairs "
                                    "are adjacent pixel pairs with BOTH pixels in the ring, so every pair compares skin to skin and none touches the aperture interior or the guard band.")},
            "camera_set_sha256": _canon(cams), "cameras": per_cam}
    definition = dict(body)
    definition["definition_sha256"] = _canon(body)
    h = hashlib.sha256(definition["definition_sha256"].encode())
    for n in sorted(masks):
        h.update(n.encode() + b"\0" + bytes.fromhex(per_cam[n]["mask_sha256"]))
    result = {"masks": masks, "definition": definition, "sha256": h.hexdigest(), "protected": zones, "continuity": cont}
    if check:
        problems = mask_problems(masks, definition, zones) + continuity_problems(masks, cont, definition)
        if problems:
            raise MaskRefused("the derived transition masks are unsafe: " + "; ".join(problems))
    return result


# --------------------------------------------------------------------------------------------------- the refusal check
def definition_problems(definition) -> list:
    if not isinstance(definition, dict) or definition.get("schema") != SCHEMA:
        return ["the mask definition is missing or has the wrong schema"]
    body = {k: v for k, v in definition.items() if k != "definition_sha256"}
    if definition.get("definition_sha256") != _canon(body):
        return ["definition_sha256 does not match the definition (it was edited after freezing)"]
    return []


def mask_problems(masks, definition, protected) -> list:
    """Every reason these masks must NOT be used.  Empty list = safe to use (still not an approval of anything).

    protected: {camera: {zone name: bool (H, W)}} as returned by ``build_masks``.  Supplying none is itself a refusal (the check cannot be made)."""
    probs = definition_problems(definition)
    if probs:
        return probs
    cams = definition.get("cameras") or {}
    if not isinstance(masks, dict) or sorted(masks) != sorted(cams):
        return [f"mask cameras {sorted(masks) if isinstance(masks, dict) else masks} differ from the definition's {sorted(cams)}"]
    if not protected or sorted(protected) != sorted(cams):
        return ["no protected zones were supplied for every camera: the mask cannot be verified and is refused"]
    out = []
    for name in sorted(cams):
        d = cams[name]
        m = np.asarray(masks[name])
        if m.dtype != bool or list(m.shape) != list(d["shape"]):
            out.append(f"{name}: mask must be a bool array of shape {d['shape']}, got {m.dtype} {list(m.shape)}")
            continue
        if mask_sha256(m) != d["mask_sha256"]:
            out.append(f"{name}: mask bytes do not match the frozen mask_sha256 (changed after freezing)")
        frac = float(m.sum()) / m.size
        if frac > d["max_area_fraction"] + 1e-12:
            out.append(f"{name}: mask area fraction {frac:.6f} exceeds the frozen max_area_fraction {d['max_area_fraction']:.6f}")
        for zone, z in sorted(protected[name].items()):
            z = np.asarray(z, bool)
            if z.shape != m.shape:
                out.append(f"{name}: protected zone {zone!r} has shape {list(z.shape)}, not {list(m.shape)}")
                continue
            hit = int((m & z).sum())
            if hit:
                out.append(f"{name}: mask intersects the protected zone {zone!r} on {hit} pixels")
        missing = [e for e in d.get("expects_eyes", []) if not (m.any() and e in d.get("visible_eyes", []))]
        if missing:
            out.append(f"{name}: the camera is declared to show {missing} but the mask has no visible aperture for it")
    return out


def continuity_problems(masks, continuity, definition) -> list:
    """Every reason the skin-continuity guard / ring masks must NOT be used (bounded, hashed, containing the transition mask, disjoint from the skin ring).  Empty = usable.
    continuity: {'guard': {camera: bool (H, W)}, 'ring': {camera: bool (H, W)}} as returned by ``build_masks``."""
    c = (definition or {}).get("continuity")
    if not isinstance(c, dict) or c.get("version") != CONTINUITY_VERSION:
        return [f"the mask definition carries no continuity definition {CONTINUITY_VERSION!r}"]
    out = []
    if not (0 < c.get("guard_band_mm", -1) <= MAX_GUARD_MM and 0 < c.get("ring_mm", -1) <= MAX_RING_MM):
        out.append(f"the guard band ({c.get('guard_band_mm')} mm) or the skin ring ({c.get('ring_mm')} mm) is outside its hard bound ({MAX_GUARD_MM} / {MAX_RING_MM} mm)")
    cams = definition.get("cameras") or {}
    for key in ("guard", "ring"):
        if not isinstance(continuity, dict) or sorted(continuity.get(key) or {}) != sorted(cams):
            return out + [f"the {key} masks do not cover the definition's cameras"]
    for n in sorted(cams):
        d, m = cams[n], np.asarray(masks[n], bool)
        g, r = np.asarray(continuity["guard"][n], bool), np.asarray(continuity["ring"][n], bool)
        if g.shape != m.shape or r.shape != m.shape:
            out.append(f"{n}: guard / ring shape differs from the transition mask")
            continue
        if mask_sha256(g) != d.get("guard_mask_sha256") or mask_sha256(r) != d.get("ring_mask_sha256"):
            out.append(f"{n}: guard / ring mask bytes do not match the frozen hashes (changed after freezing)")
        if (m & ~g).any():
            out.append(f"{n}: the guard band does not contain the transition mask")
        if (g & r).any():
            out.append(f"{n}: the skin ring intersects the guard band (a continuity pair would touch the aperture or its guard)")
        if m.any() and not r.any():
            out.append(f"{n}: the transition mask is non-empty but no skin ring exists: skin continuity is UNMEASURED")
        if abs(float(g.mean()) - float(d.get("guard_area_fraction", -1.0))) > 1e-9 or abs(float(r.mean()) - float(d.get("ring_area_fraction", -1.0))) > 1e-9:
            out.append(f"{n}: guard / ring area differs from the frozen area fractions")
    return out
