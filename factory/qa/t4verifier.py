"""RETIRED_WRONG_ABSTRACTION_NOT_PRODUCTION_AUTHORITY.

============================================================
THIS MODULE IS RETIRED. IT IS NOT A GATE AND NOT AN AUTHORITY.
Gary's ruling, 2026-09-18, after the independent audit failed it:

    "Do not repair or rewrite the pixel verifier. Proving that a
     diagnostic render matches a face mask became a second renderer
     with its own camera, rasterization, calibration and trust
     failures. Visual evidence is judged visually; geometry
     mutations are verified exactly."

`verify()` and `require()` REFUSE TO RUN. The source below this banner
is otherwise unedited, because it is the evidence.

LINE NUMBERS. The audit cites this file as it stood at commit
96a15ce1 (`git show 96a15ce1:factory/qa/t4verifier.py`), and that is
where its :151, :378, :426, :503 and :715 resolve. This banner and the
two refusals moved everything below them down by 68 lines, so a
citation read against the CURRENT file will land in the wrong place.
Read the audit against the commit, not against this working copy.

WHAT REPLACED IT, and the split that was the whole lesson:
  * visual evidence -> Gary looks at the overlays. There is no pixel
    certification system, and none may be built.
  * geometry change -> factory/qa/facemultiset.py, which compares
    complete before/after face multisets exactly and renders nothing.

WHY IT FAILED. Forged FOUR ways, each reproducible:
  1. check_cameras validated matrix_world while project_points
     rasterised with matrix_world_inverted and matrix_camera, which
     were checked only for shape. Camera and overlay moved together
     VERIFIES at 60 px.
  2. The antialias calibration was a caller-supplied PNG, so the caller
     chose the tolerance: dilating its red 5 px turned an overlay
     misplaced 5 px everywhere from 8 refusals into VERIFIED.
  3. topology_digest was recomputed FROM the dump and compared TO the
     dump; the one external anchor, frozen_mesh_digest, was read at
     :503 and written by nothing. 5,594 vertices displaced 3 mm read
     identically to the genuine run.
  4. The protected partition was complete by construction and nothing
     summed the rows; 4,602 faces truncated to 100 passed.
  And SUPERSAMPLE = 3 was not a correctness fix. Any-subpixel coverage
  only dilates; the verdict on a fixed 1-px-misplaced overlay went
  REFUSED at 3, VERIFIED at 4, VERIFIED at 6, REFUSED at 8. A verdict
  that is not monotonic in a supposed correctness parameter is a
  tolerance.

Audit:        docs/r14/evidence/phase-2/t4-verifier-audit.md
Invalidation: docs/r14/evidence/phase-2/t4-verification-invalidated.json
Its receipts are PRESERVED UNCHANGED and are not valid.
============================================================

The original docstring follows, unedited. Its claims are the ones the
audit disproved.

The independent T4 verifier. It imports no production T4 code.

WHY IT EXISTS. An independent audit found that my overlay "verification"
compared one Blender red render against another Blender red render that
differed only in background colour -- a render compared with itself -- and
that a permissive stub passed 25 of my 29 tests. A verifier sharing code
with the thing it verifies keeps discovering that the thing agrees with
itself.

SO THIS SHARES NOTHING. It imports neither `ear_mask`, nor
`overlayproof`, nor `scaffold_audit`, nor any Blender module. It reads
four inputs -- the candidate's SHA-256, the frozen mask JSON, an exported
mesh dump, exported camera matrices -- plus the saved overlay PNG, and it
re-derives everything:

  * the coordinate digests, from the dumped coordinates, by the formula
    written out below rather than by calling the function that made them;
  * the screen-space footprint of the frozen polygons, by its OWN CPU
    projection and z-buffer;
  * the red region of the saved PNG, by its own classifier.

Then it compares an independently projected mask against an independently
measured red region. Those are two different derivations of the same
quantity, which is what the previous check was not.

NO SAMPLING ANYWHERE. Not a first-N, not a percentile of a slice, not a
truncated list feeding a verdict. The audit found two truncated lists
feeding a gate; here a list is complete or the verifier refuses.

A refusal is a verdict. This module never returns "probably".
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "af-t4-verifier/1"

#: What the frozen mask must contain. Named, because "the mask has some
#: polygons" is the kind of statement an empty mask satisfies.
EXPECTED_POLYGONS = {"left": 88, "right": 60}
EXPECTED_TOTAL = 148

#: sha256("[]"), which is what an EMPTY selection digests to. It is a
#: perfectly well-formed 64-hex string and it passed a drift check in the
#: committed removal-gate receipt, so it is refused BY VALUE.
EMPTY_DIGEST = hashlib.sha256(b"[]").hexdigest()
PLACEHOLDER_DIGESTS = {
    EMPTY_DIGEST: "sha256('[]') -- an empty selection",
    hashlib.sha256(b"").hexdigest(): "sha256 of nothing",
    "0" * 64: "all zeroes", "f" * 64: "all f", "a" * 64: "all a",
}

#: r must exceed BOTH g and b by this. The rendered red arrives as sRGB
#: (250, 101, 93); an absolute channel ceiling written against the
#: authored linear colour counted 128 pixels out of 57,302.
RED_DOMINANCE = 0.15

#: RETAINED FOR THE TABLE, NOT FOR THE VERDICT. These were the whole
#: decision; they are now reported beside a boundary-aware
#: classification that decides.
MAX_COVERAGE_ERROR = 0.10
MAX_FALSE_POSITIVE_SHARE = 0.05

#: THE VERDICT IS BY CLASS. The projected mask is eroded by the measured
#: antialias width and essentially all of that INTERIOR must be red; the
#: projection is dilated by the same width and NO red may fall outside
#: it; the band between is ambiguous and is reported rather than scored.
#: The width itself is measured from a synthetic triangle rendered by the
#: same treatment, so the tolerance is the renderer's rather than one
#: chosen after seeing Lord Z's numbers.
MIN_INTERIOR_RED = 0.995
MAX_EXTERIOR_RED_PIXELS = 0

#: If calibration cannot measure a width, the verifier refuses rather
#: than falling back to a guess.
MAX_PLAUSIBLE_BOUNDARY_PX = 6

#: SUPERSAMPLING, because the two rasterisers disagree about what a pixel
#: IS. This module samples pixel centres; Blender covers a pixel if any
#: of its samples lands inside a triangle. On broad shapes the two agree
#: to a pixel, and on a frill one pixel wide at a grazing angle they do
#: not -- which read as 13 red pixels "outside the mask" that were simply
#: geometry my centre sampling missed. Rasterising at SUPERSAMPLE x the
#: resolution and taking a pixel as covered when ANY subpixel is covered
#: matches the renderer's rule. It widens no tolerance.
SUPERSAMPLE = 3


def sha256_file(path) -> str:
    """This module hashes the file itself. It is given no digests."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def topology_digest(vertices, polygons) -> str:
    """Re-derived over coordinates AND winding.

    THE FORMULA: {"vertices": [[x,y,z] rounded to 9], "polygons": [[v...]
    in winding order]}, compact JSON, sha256. Winding is included because
    re-ordering a polygon's vertices leaves every coordinate untouched
    and flips the face.
    """
    payload = {
        "vertices": [[round(float(c), 9) for c in p] for p in vertices],
        "polygons": [[int(v) for v in poly] for poly in polygons],
    }
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class VerifierRefusal(ValueError):
    """The verifier refuses. There is no 'probably'."""


# --- digests, re-derived from the dump ----------------------------------

def coordinate_digest(vertices, polygons, indices) -> str:
    """Re-derived, not re-used.

    THE FORMULA, written out so this is a reimplementation and not a
    call: for each polygon index in ASCENDING order, for each of its
    vertices in WINDING order, the (x, y, z) rounded to 9 decimals, as a
    flat list; then sha256 of the compact JSON of that list.
    """
    rows = []
    for index in sorted(indices):
        for vertex in polygons[index]:
            x, y, z = vertices[vertex]
            rows.append([round(float(x), 9), round(float(y), 9),
                         round(float(z), 9)])
    payload = json.dumps(rows, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --- the CPU rasteriser -------------------------------------------------

def project_points(points, camera) -> np.ndarray:
    """World -> pixel, with depth. This module's own maths.

    Returns (N, 3): x pixel, y pixel, view depth. y is flipped so row 0
    is the top of the image, matching how the PNG is read.
    """
    world_inv = np.array(camera["matrix_world_inverted"], dtype=np.float64)
    projection = np.array(camera["matrix_camera"], dtype=np.float64)
    width, height = camera["resolution"]

    homogeneous = np.hstack([np.asarray(points, dtype=np.float64),
                             np.ones((len(points), 1))])
    view = homogeneous @ world_inv.T
    clip = view @ projection.T
    w = clip[:, 3:4]
    safe = np.where(np.abs(w) < 1e-12, 1e-12, w)
    ndc = clip[:, :3] / safe
    out = np.empty((len(points), 3), dtype=np.float64)
    out[:, 0] = (ndc[:, 0] * 0.5 + 0.5) * width
    out[:, 1] = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * height
    out[:, 2] = -view[:, 2]
    return out


def rasterise(vertices, polygons, camera):
    """Z-buffered rasterisation. Returns (depth, face id) images.

    Every polygon is fan-triangulated and scan-converted with barycentric
    coordinates. The whole mesh is rasterised so that OCCLUSION is real:
    a masked face behind the ear blade must lose the depth test exactly
    as it does in the render.
    """
    width, height = camera["resolution"]
    projected = project_points(vertices, camera)
    depth = np.full((height, width), np.inf, dtype=np.float64)
    ident = np.full((height, width), -1, dtype=np.int64)

    for index, polygon in enumerate(polygons):
        for k in range(1, len(polygon) - 1):
            tri = (polygon[0], polygon[k], polygon[k + 1])
            a, b, c = (projected[tri[0]], projected[tri[1]],
                       projected[tri[2]])
            if min(a[2], b[2], c[2]) <= 0:
                continue
            lo_x = max(int(np.floor(min(a[0], b[0], c[0]))), 0)
            hi_x = min(int(np.ceil(max(a[0], b[0], c[0]))), width - 1)
            lo_y = max(int(np.floor(min(a[1], b[1], c[1]))), 0)
            hi_y = min(int(np.ceil(max(a[1], b[1], c[1]))), height - 1)
            if lo_x > hi_x or lo_y > hi_y:
                continue
            area = ((b[0] - a[0]) * (c[1] - a[1])
                    - (c[0] - a[0]) * (b[1] - a[1]))
            if abs(area) < 1e-12:
                continue
            ys, xs = np.mgrid[lo_y:hi_y + 1, lo_x:hi_x + 1]
            px = xs + 0.5
            py = ys + 0.5
            w0 = ((b[0] - a[0]) * (py - a[1])
                  - (px - a[0]) * (b[1] - a[1])) / area
            w1 = ((px - a[0]) * (c[1] - a[1])
                  - (c[0] - a[0]) * (py - a[1])) / area
            w2 = 1.0 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not inside.any():
                continue
            z = w2 * a[2] + w1 * b[2] + w0 * c[2]
            window_depth = depth[lo_y:hi_y + 1, lo_x:hi_x + 1]
            window_id = ident[lo_y:hi_y + 1, lo_x:hi_x + 1]
            closer = inside & (z < window_depth)
            window_depth[closer] = z[closer]
            window_id[closer] = index
    return depth, ident


def footprint(vertices, polygons, camera, indices, *,
              supersample=SUPERSAMPLE):
    """Which pixels the frozen polygons OWN, after the depth test.

    Rasterised at `supersample` x and reduced with ANY-subpixel coverage,
    which is the renderer's rule rather than this module's.
    """
    width, height = camera["resolution"]
    scale = max(1, int(supersample))
    big = dict(camera)
    big["resolution"] = [width * scale, height * scale]
    _depth, ident = rasterise(vertices, polygons, big)

    wanted = np.zeros(len(polygons) + 1, dtype=bool)
    for index in indices:
        wanted[int(index)] = True
    fine = np.where(ident >= 0, wanted[np.clip(ident, 0, None)], False)
    if scale == 1:
        return fine, ident
    blocks = fine.reshape(height, scale, width, scale)
    return blocks.any(axis=(1, 3)), ident


# --- the saved image ----------------------------------------------------

def read_png(path):
    """The saved overlay, as float RGB. Uses PIL, not Blender."""
    from PIL import Image

    image = Image.open(str(path)).convert("RGB")
    return np.asarray(image, dtype=np.float64) / 255.0


def red_mask(rgb) -> np.ndarray:
    return ((rgb[:, :, 0] - rgb[:, :, 1] >= RED_DOMINANCE)
            & (rgb[:, :, 0] - rgb[:, :, 2] >= RED_DOMINANCE))


# --- the checks ---------------------------------------------------------

def check_mask(mask, mesh, candidate_sha256) -> list:
    """Everything the frozen mask must be, before a pixel is looked at."""
    problems = []
    if mask.get("schema") != "af-ear-ornament-removal/1":
        problems.append(f"the mask declares schema {mask.get('schema')!r}")
    declared = (mask.get("candidate") or {}).get("sha256")
    if declared != candidate_sha256:
        problems.append(
            f"the mask was authored against candidate "
            f"{str(declared)[:12]} and this is {candidate_sha256[:12]}")

    vertices = mesh["vertices_world_m"]
    polygons = mesh["polygons"]
    total = 0
    for side in ("left", "right"):
        row = (mask.get("sides") or {}).get(side)
        if not isinstance(row, dict):
            problems.append(f"{side}: the mask has no such side")
            continue
        indices = row.get("polygon_indices")
        if not isinstance(indices, list) or not indices:
            problems.append(
                f"{side}: the polygon set is EMPTY. An empty selection "
                f"digests to a well-formed 64-hex string and passed a "
                f"drift check once already")
            continue
        total += len(indices)
        if len(indices) != EXPECTED_POLYGONS[side]:
            problems.append(
                f"{side}: {len(indices)} polygons, and this operation is "
                f"{EXPECTED_POLYGONS[side]}")
        if len(set(indices)) != len(indices):
            problems.append(f"{side}: the polygon set repeats an index")
        out_of_range = [i for i in indices
                        if not 0 <= int(i) < len(polygons)]
        if out_of_range:
            problems.append(
                f"{side}: {len(out_of_range)} polygon indices do not exist "
                f"in a {len(polygons)}-polygon mesh")
            continue

        declared_digest = row.get("coordinate_digest")
        if declared_digest in PLACEHOLDER_DIGESTS:
            problems.append(
                f"{side}: the coordinate digest is "
                f"{PLACEHOLDER_DIGESTS[declared_digest]}")
        recomputed = coordinate_digest(vertices, polygons, indices)
        if recomputed != declared_digest:
            problems.append(
                f"{side}: the coordinate digest recomputes to "
                f"{recomputed[:12]} and the mask froze "
                f"{str(declared_digest)[:12]}")
        if not row.get("boundary_loops"):
            problems.append(f"{side}: no boundary loops were recorded")

    if total and total != EXPECTED_TOTAL:
        problems.append(f"{total} polygons in total, and this operation "
                        f"is {EXPECTED_TOTAL}")
    left = (mask.get("sides") or {}).get("left") or {}
    right = (mask.get("sides") or {}).get("right") or {}
    if left.get("coordinate_digest") and \
            left.get("coordinate_digest") == right.get("coordinate_digest"):
        problems.append(
            "both sides carry the SAME coordinate digest; the ears are "
            "authored independently and are not a mirror pair")
    return problems


def derive_camera(spec, common_spec, bounds):
    """The camera this contract SPECIFIES, from the subject's own bounds.

    Not the camera the export happened to write. A verifier that accepts
    any matrix which projects onto the red can be satisfied by moving the
    camera and the overlay together.
    """
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    centre = (lo + hi) / 2.0
    lateral = hi[0] if spec["lateral_extreme"] == "bounds_max_x" else lo[0]
    aim = np.array([lateral * 0.72 + centre[0] * 0.28,
                    centre[1],
                    lo[2] + (hi[2] - lo[2]) * 0.78])
    span = float((hi - lo).max())
    view = np.asarray(spec["view_vector"], dtype=np.float64)
    view = view / np.linalg.norm(view)
    position = aim + view * span * float(common_spec["distance_scale"])
    return position, aim


def check_cameras(cameras, wanted, contract, bounds) -> list:
    """Every camera must be the one the contract derives."""
    problems = []
    specs = (contract or {}).get("cameras") or {}
    common_spec = (contract or {}).get("common") or {}
    tolerances = (contract or {}).get("tolerances") or {}
    position_tol = float(tolerances.get("position_m", 1e-6))
    direction_tol = float(tolerances.get("direction", 1e-6))

    for name in wanted:
        camera = cameras.get(name)
        if camera is None:
            problems.append(
                f"the camera {name!r} does not exist in the export; a "
                f"frozen mask that names its authoring camera needs that "
                f"name to resolve")
            continue
        spec = specs.get(name)
        if spec is None:
            problems.append(
                f"{name}: the ear-detail camera contract does not specify "
                f"this camera, so nothing says where it should be")
            continue
        for field in ("matrix_world", "matrix_world_inverted",
                      "matrix_camera", "resolution"):
            if not camera.get(field):
                problems.append(f"{name}: no {field}")
        if problems and problems[-1].startswith(f"{name}: no "):
            continue

        matrix = np.array(camera["matrix_camera"], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            problems.append(
                f"{name}: the projection matrix is not a finite 4x4")
            continue

        if list(camera.get("resolution") or []) != list(
                common_spec.get("resolution") or []):
            problems.append(
                f"{name}: resolution {camera.get('resolution')} and the "
                f"contract specifies {common_spec.get('resolution')}")
        if str(camera.get("type")) != str(common_spec.get("type")):
            problems.append(
                f"{name}: camera type {camera.get('type')!r} and the "
                f"contract specifies {common_spec.get('type')!r}")
        for field, key in (("lens_mm", "lens_mm"),
                           ("sensor_width_mm", "sensor_width_mm")):
            if key in common_spec and abs(
                    float(camera.get(field, 0)) - float(
                        common_spec[key])) > 1e-6:
                problems.append(
                    f"{name}: {field} {camera.get(field)} and the contract "
                    f"specifies {common_spec[key]}")

        world = np.array(camera["matrix_world"], dtype=np.float64)
        if np.allclose(world, np.eye(4)):
            problems.append(
                f"{name}: matrix_world is the identity; the camera was "
                f"never placed")
            continue
        position, aim = derive_camera(spec, common_spec, bounds)
        actual_position = world[:3, 3]
        if float(np.linalg.norm(actual_position - position)) > position_tol:
            problems.append(
                f"{name}: the export places it at "
                f"{actual_position.round(6).tolist()} and the contract "
                f"derives {position.round(6).tolist()}")
            continue
        forward = -world[:3, 2]
        forward = forward / (np.linalg.norm(forward) or 1.0)
        wanted_forward = aim - position
        wanted_forward = wanted_forward / (
            np.linalg.norm(wanted_forward) or 1.0)
        if float(np.linalg.norm(forward - wanted_forward)) > direction_tol:
            problems.append(
                f"{name}: it looks along {forward.round(6).tolist()} and "
                f"the contract aims it along "
                f"{wanted_forward.round(6).tolist()}")
    return problems
    """Named cameras must exist and carry a usable projection."""
    problems = []
    for name in wanted:
        camera = cameras.get(name)
        if camera is None:
            problems.append(
                f"the camera {name!r} does not exist in the export; a "
                f"frozen mask that names its authoring camera needs that "
                f"name to resolve")
            continue
        for field in ("matrix_world_inverted", "matrix_camera",
                      "resolution"):
            if not camera.get(field):
                problems.append(f"{name}: no {field}")
        matrix = np.array(camera.get("matrix_camera") or [[0.0]],
                          dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            problems.append(
                f"{name}: the projection matrix is not a finite 4x4")
    return problems


def check_mesh_dump(mesh, candidate_sha256, mask) -> list:
    """A dump is complete, bound to the candidate, and re-digested here.

    A dump that merely declares its own counts is insufficient: the
    verifier recomputes the topology digest from the coordinates and the
    winding it was handed and compares it with what the exporter froze.
    """
    problems = []
    if not mesh.get("complete"):
        problems.append("the mesh dump does not claim to be complete")
    if mesh.get("exporter") != "t4_export":
        problems.append(
            f"the dump names exporter {mesh.get('exporter')!r}; it is not "
            f"the sanctioned exporter")
    if not mesh.get("exporter_version"):
        problems.append("the dump carries no exporter version")
    source = (mesh.get("source_candidate") or {}).get("sha256")
    if source != candidate_sha256:
        problems.append(
            f"the dump was exported from candidate {str(source)[:12]} and "
            f"the file on disk hashes {candidate_sha256[:12]}")
    expected_object = "af_t4_head"
    if mesh.get("object") != expected_object:
        problems.append(
            f"the dump is of object {mesh.get('object')!r}, not "
            f"{expected_object!r}")
    if not mesh.get("matrix_world"):
        problems.append("the dump carries no source object transform")
    vertices = mesh.get("vertices_world_m") or []
    polygons = mesh.get("polygons") or []
    if len(vertices) != mesh.get("vertex_count"):
        problems.append(
            f"the dump carries {len(vertices)} vertices and declares "
            f"{mesh.get('vertex_count')}; a truncated dump is not a dump")
    if len(polygons) != mesh.get("polygon_count"):
        problems.append(
            f"the dump carries {len(polygons)} polygons and declares "
            f"{mesh.get('polygon_count')}")
    if not vertices or not polygons:
        problems.append("the mesh dump is empty")
    if vertices:
        flat = np.asarray(vertices, dtype=np.float64)
        if not np.isfinite(flat).all():
            problems.append("the dump carries a non-finite coordinate")

    if vertices and polygons:
        recomputed = topology_digest(vertices, polygons)
        declared = mesh.get("topology_digest")
        if recomputed != declared:
            problems.append(
                f"the topology digest recomputes to {recomputed[:12]} and "
                f"the dump declares {str(declared)[:12]}; the coordinates "
                f"or the winding changed after the digest was taken")
        frozen = (mask.get("mesh_digest") if isinstance(mask, dict) else None)
        if frozen and mesh.get("frozen_mesh_digest") and \
                frozen != mesh.get("frozen_mesh_digest"):
            problems.append(
                f"the dump cites frozen mesh digest "
                f"{str(mesh.get('frozen_mesh_digest'))[:12]} and the mask "
                f"froze {str(frozen)[:12]}")
    return problems


def check_protected(mask, mesh, protected_regions) -> list:
    """Every published protected region has to RESOLVE to real geometry.

    The audit found ten protected regions published in the frozen
    contract with no measurement anywhere verifying them. A name nothing
    resolves is a promise nothing keeps.
    """
    problems = []
    if not protected_regions:
        problems.append(
            "no protected regions were supplied. They are mandatory: the "
            "audit found ten protected NAMES published in the frozen "
            "contract with no measurement resolving any of them")
        return problems
    if not isinstance(protected_regions, dict):
        return ["the protected regions are not a mapping"]
    if not protected_regions.get("complete"):
        problems.append(
            "the protected partition does not claim to be complete; every "
            "unmasked face must land in exactly one region")
    if not protected_regions.get("disjoint", True):
        problems.append("the protected regions overlap each other")
    if protected_regions.get("overlaps_mask"):
        problems.append(
            f"the protected regions overlap the mask at "
            f"{protected_regions['overlaps_mask'][:8]}")
    bound = protected_regions.get("bound_to_topology_digest")
    if not bound:
        problems.append(
            "the protected regions are not bound to a mesh topology "
            "digest, so nothing ties them to this candidate")
    elif bound != mesh.get("topology_digest"):
        problems.append(
            f"the protected regions are bound to topology "
            f"{str(bound)[:12]} and this mesh is "
            f"{str(mesh.get('topology_digest'))[:12]}")
    regions = protected_regions.get("regions")
    if not isinstance(regions, dict) or not regions:
        problems.append("the protected regions resolve to nothing")
        return problems
    total = protected_regions.get("total_faces")
    if total is not None and total != mesh.get("polygon_count"):
        problems.append(
            f"the protected partition covers a {total}-face mesh and the "
            f"dump has {mesh.get('polygon_count')}")
    protected_regions = regions
    resolved = {name: rows for name, rows in (protected_regions or {}).items()
                if rows}
    for name, rows in sorted((protected_regions or {}).items()):
        if not rows:
            problems.append(
                f"the protected region {name!r} resolves to no faces; a "
                f"region nothing resolves is a promise nothing keeps")
    selected = {int(i) for side in ("left", "right")
                for i in ((mask.get("sides") or {}).get(side) or {})
                .get("polygon_indices", [])}
    for name, rows in sorted(resolved.items()):
        overlap = sorted(selected & {int(i) for i in rows})
        if overlap:
            problems.append(
                f"the mask selects {len(overlap)} face(s) inside the "
                f"protected region {name!r}: {overlap[:8]}")
    return problems


def _dilate(mask, radius):
    """Binary dilation by a square of the given radius. Pure numpy."""
    out = mask.copy()
    for _ in range(int(radius)):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _erode(mask, radius):
    return ~_dilate(~mask, radius)


def calibrate_boundary(calibration) -> dict:
    """Measure the renderer's antialias width on a KNOWN triangle.

    The triangle's exact silhouette is computed by the same projection
    the verifier uses everywhere else, so the width is the difference
    between where the edge is and how far the blend spreads. Measuring it
    on a synthetic shape is the point: the tolerance is the renderer's,
    not a number chosen once Lord Z's result was on screen.
    """
    rgb = read_png(calibration["path"])
    camera = calibration["camera"]
    triangle = calibration["triangle_world_m"]
    polys = calibration.get("polygons") or [[0, 1, 2]]
    projected, _ident = footprint(triangle, polys, camera,
                                  list(range(len(polys))))
    measured = red_mask(rgb)

    if not projected.any():
        return {"status": "REFUSED",
                "why": "the calibration triangle projects to nothing"}
    if not measured.any():
        return {"status": "REFUSED",
                "why": "the calibration render contains no red"}

    width = None
    for radius in range(0, MAX_PLAUSIBLE_BOUNDARY_PX + 1):
        if not (measured & ~_dilate(projected, radius)).any():
            width = radius
            break
    if width is None:
        return {"status": "REFUSED",
                "why": (f"the calibration blend spreads further than "
                        f"{MAX_PLAUSIBLE_BOUNDARY_PX} px; the verifier "
                        f"will not guess a width")}
    interior = _erode(projected, width)
    covered = float((interior & measured).sum() / max(1, interior.sum()))
    return {
        "status": "MEASURED",
        "boundary_width_px": int(width),
        "projected_pixels": int(projected.sum()),
        "red_pixels": int(measured.sum()),
        "interior_red_share": round(covered, 6),
        "subject": "a synthetic triangle of known vertices",
        "why": ("the tolerance is measured from the renderer's own edge "
                "blend, not chosen after seeing the result"),
    }


def classify_overlay(png_path, vertices, polygons, camera, indices,
                     boundary_px) -> dict:
    """Interior / boundary / exterior. The verdict lives here."""
    rgb = read_png(png_path)
    height, width = rgb.shape[0], rgb.shape[1]
    if [width, height] != list(camera["resolution"]):
        return {"image": str(png_path), "refusals": [
            f"{Path(png_path).name}: the image is {width}x{height} and the "
            f"camera says {camera['resolution']}"]}

    projected, _ident = footprint(vertices, polygons, camera, indices)
    measured = red_mask(rgb)
    interior = _erode(projected, boundary_px)
    allowed = _dilate(projected, boundary_px)

    interior_px = int(interior.sum())
    interior_red = int((interior & measured).sum())
    exterior_red = int((measured & ~allowed).sum())
    boundary_red = int((measured & allowed & ~interior).sum())
    interior_share = (interior_red / interior_px) if interior_px else 0.0

    projected_px = int(projected.sum())
    measured_px = int(measured.sum())
    covered = int((projected & measured).sum())
    false_positive = int((measured & ~projected).sum())

    refusals = []
    if measured_px == 0:
        refusals.append(
            f"{Path(png_path).name}: the overlay contains ZERO red pixels")
    if projected_px == 0:
        refusals.append(
            f"{Path(png_path).name}: the frozen polygons project to "
            f"NOTHING from this camera")
    if interior_px == 0 and projected_px:
        refusals.append(
            f"{Path(png_path).name}: the projected mask has no INTERIOR "
            f"after eroding {boundary_px} px; it is thinner than the "
            f"renderer's own edge blend and cannot be judged this way")
    if interior_px and interior_share < MIN_INTERIOR_RED:
        refusals.append(
            f"{Path(png_path).name}: {interior_red} of {interior_px} "
            f"INTERIOR pixels are red ({interior_share:.4f}), below "
            f"{MIN_INTERIOR_RED}; the mask is not painted where it "
            f"projects")
    if exterior_red > MAX_EXTERIOR_RED_PIXELS:
        refusals.append(
            f"{Path(png_path).name}: {exterior_red} red pixels fall "
            f"OUTSIDE the projection dilated by {boundary_px} px; red is "
            f"painted where the mask is not")

    return {
        "image": str(png_path), "camera": camera["name"],
        "boundary_width_px": int(boundary_px),
        "interior_pixels": interior_px, "interior_red": interior_red,
        "interior_red_share": round(float(interior_share), 6),
        "boundary_red": boundary_red,
        "exterior_red": exterior_red,
        "projected_pixels": projected_px, "red_pixels": measured_px,
        "covered_pixels": covered,
        "false_positive_pixels": false_positive,
        "coverage_error": round(
            abs(measured_px - projected_px) / projected_px, 6)
        if projected_px else 1.0,
        "false_positive_share": round(false_positive / projected_px, 6)
        if projected_px else 1.0,
        "verdict_basis": ("interior, boundary and exterior classes; the "
                          "coverage_error and false_positive_share above "
                          "are reported, not decisive"),
        "refusals": refusals,
    }


def check_overlay(png_path, vertices, polygons, camera, indices) -> dict:
    """Independent projection against independently measured red."""
    rgb = read_png(png_path)
    height, width = rgb.shape[0], rgb.shape[1]
    if [width, height] != list(camera["resolution"]):
        return {"image": str(png_path), "refusals": [
            f"{Path(png_path).name}: the image is {width}x{height} and the "
            f"camera says {camera['resolution']}"]}

    projected, _ident = footprint(vertices, polygons, camera, indices)
    measured = red_mask(rgb)

    projected_px = int(projected.sum())
    measured_px = int(measured.sum())
    covered = int((projected & measured).sum())
    false_positive = int((measured & ~projected).sum())
    missed = int((projected & ~measured).sum())

    refusals = []
    if measured_px == 0:
        refusals.append(
            f"{Path(png_path).name}: the overlay contains ZERO red pixels")
    if projected_px == 0:
        refusals.append(
            f"{Path(png_path).name}: the frozen polygons project to "
            f"NOTHING from this camera")

    if projected_px:
        coverage = covered / projected_px
        error = abs(measured_px - projected_px) / projected_px
        fp_share = false_positive / projected_px
        if error > MAX_COVERAGE_ERROR:
            refusals.append(
                f"{Path(png_path).name}: {measured_px} red pixels against "
                f"{projected_px} independently projected; {error:.3f} "
                f"apart, above {MAX_COVERAGE_ERROR}")
        if fp_share > MAX_FALSE_POSITIVE_SHARE:
            refusals.append(
                f"{Path(png_path).name}: {false_positive} red pixels fall "
                f"OUTSIDE the projected mask, {fp_share:.3f} of it; red is "
                f"painted where the mask is not")
    else:
        coverage, error, fp_share = 0.0, 1.0, 1.0

    return {
        "image": str(png_path),
        "camera": camera["name"],
        "projected_pixels": projected_px,
        "red_pixels": measured_px,
        "covered_pixels": covered,
        "false_positive_pixels": false_positive,
        "missed_pixels": missed,
        "coverage": round(float(coverage), 6),
        "coverage_error": round(float(error), 6),
        "false_positive_share": round(float(fp_share), 6),
        "refusals": refusals,
    }


def occlusion(vertices, polygons, camera, indices) -> dict:
    """Visible and occluded selected area, from the same projection."""
    visible, _ident = footprint(vertices, polygons, camera, indices)
    subset = [polygons[int(i)] for i in indices]
    _lone_depth, lone_id = rasterise(vertices, subset, camera)
    unoccluded = int((lone_id >= 0).sum())
    seen = int(visible.sum())
    return {
        "visible_selected_pixels": seen,
        "unoccluded_selected_pixels": unoccluded,
        "occluded_selected_pixels": max(0, unoccluded - seen),
        "occluded_share": (round(1.0 - seen / unoccluded, 6)
                           if unoccluded else None),
    }


# --- the entry point ----------------------------------------------------

RETIRED = "RETIRED_WRONG_ABSTRACTION_NOT_PRODUCTION_AUTHORITY"

RETIREMENT_NOTICE = (
    "factory/qa/t4verifier.py is " + RETIRED + ". Gary retired it on "
    "2026-09-18 after an independent audit forged its VERIFIED verdict "
    "four ways. Visual evidence is judged visually, by Gary, from the "
    "saved overlays; geometry mutations are verified exactly by "
    "factory/qa/facemultiset.py. Do not repair this module, do not "
    "rewrite it, and do not build another pixel-certification system. "
    "Its receipts are preserved as history and are not valid.")


class ModuleRetired(RuntimeError):
    """Raised by every entrypoint of this module. Retirement is total."""


def verify(*, candidate_path, expected_candidate_sha256, mask_path,
           mesh_path, cameras_path, camera_contract_path, overlays,
           protected_regions, calibration) -> dict:
    """The one entry point. Every negative fixture goes through this.

    THE CALLER SUPPLIES NO DIGESTS. It supplies a candidate PATH; this
    module opens the file and hashes the bytes itself. The previous
    signature took `candidate_sha256` on trust, which meant a caller
    could hand it the expected hash for a different candidate and the
    verifier would agree.
    """
    raise ModuleRetired(RETIREMENT_NOTICE)
    candidate_sha256 = sha256_file(candidate_path)
    mask = json.loads(Path(mask_path).read_text(encoding="utf-8"))
    mesh = json.loads(Path(mesh_path).read_text(encoding="utf-8"))
    dump = json.loads(Path(cameras_path).read_text(encoding="utf-8"))
    contract = json.loads(
        Path(camera_contract_path).read_text(encoding="utf-8"))
    cameras = dump.get("cameras") or {}

    refusals = []
    if expected_candidate_sha256 and \
            candidate_sha256 != expected_candidate_sha256:
        refusals.append(
            f"{Path(candidate_path).name} hashes {candidate_sha256[:12]} "
            f"and the expected candidate is "
            f"{str(expected_candidate_sha256)[:12]}")

    refusals += check_mesh_dump(mesh, candidate_sha256, mask)
    refusals += check_mask(mask, mesh, candidate_sha256)

    vertices = mesh.get("vertices_world_m") or []
    bounds = ((np.asarray(vertices).min(axis=0).tolist(),
               np.asarray(vertices).max(axis=0).tolist())
              if vertices else ([0, 0, 0], [0, 0, 0]))
    refusals += check_cameras(cameras, sorted(overlays), contract, bounds)

    # PROTECTED REGIONS ARE MANDATORY. There is no None to pass.
    refusals += check_protected(mask, mesh, protected_regions)

    boundary = calibrate_boundary(calibration) if calibration else {
        "status": "REFUSED", "why": "no calibration render was supplied"}
    if boundary.get("status") != "MEASURED":
        refusals.append(
            f"the antialias boundary width is unmeasured: "
            f"{boundary.get('why')}")

    views = {}
    if not refusals:
        polygons = mesh["polygons"]
        width = boundary["boundary_width_px"]
        # THE UNION, because the union is what is PAINTED. Projecting one
        # side per camera counted the OTHER ear's masked faces -- real
        # mask geometry, correctly red -- as "red outside the mask": 50
        # of the 51 exterior pixels on the right-outer view. The verifier
        # was measuring a different set from the one the image shows.
        indices = sorted({int(i) for row in mask["sides"].values()
                          for i in row["polygon_indices"]})
        for camera_name, png in sorted(overlays.items()):
            camera = cameras[camera_name]
            side = "left" if "left" in camera_name else "right"
            row = classify_overlay(png, vertices, polygons, camera, indices,
                                   width)
            row["side_in_frame"] = side
            row["projected_set"] = "both sides; the render paints the union"
            row.update(occlusion(vertices, polygons, camera, indices))
            refusals += row.pop("refusals")
            views[camera_name] = row

    return {
        "schema": SCHEMA,
        "independent_of": ("ear_mask, overlayproof, scaffold_audit and "
                           "every Blender module; this imports none of "
                           "them"),
        "candidate": {"path": str(candidate_path),
                      "sha256_computed_here": candidate_sha256},
        "mask": str(mask_path), "mesh": str(mesh_path),
        "cameras": str(cameras_path),
        "camera_contract": str(camera_contract_path),
        "expected_polygons": dict(EXPECTED_POLYGONS),
        "calibration": boundary,
        "views": views,
        "refusals": refusals,
        "verdict": "REFUSED" if refusals else "VERIFIED",
        "sampling": "none",
        "approves": "NOTHING.",
    }


def require(**kwargs) -> dict:
    raise ModuleRetired(RETIREMENT_NOTICE)
    out = verify(**kwargs)
    if out["refusals"]:
        raise VerifierRefusal("; ".join(out["refusals"]))
    return out
