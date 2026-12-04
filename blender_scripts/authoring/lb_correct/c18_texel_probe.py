"""What a 1.327x arm scale did to the texture, which nothing could see.

`factory/motion/texel.py` can score a UV layout and compare two of them.
It is pure, it has no way to open a blend, and nothing called it. Texel
density was measured ONCE during retopology, against the original UVs,
and never again -- so when c13 scaled the arm bones by 1.327 and left the
UVs untouched, the texture stretched along the forearm and no gate could
see it. c14 renders pictures and says outright that judging them is
Gary's job.

This stage is the missing caller. It reads real geometry out of a blend,
hands it to the existing module, and does not reimplement any of the
maths that module already owns.

REGION BY WEIGHT, NEVER BY VERTEX INDEX. Each polygon is attributed to
the bone its vertices are actually weighted to, resolved through the
anatomy's own arm chain. A hardcoded vertex list is the fragility that
produced v19908 -- a fingertip weighted to an upper arm, invisible until
a re-rest flung it 183mm.

WORLD SPACE, NOT LOCAL. A polygon's `area` is in the object's local
units. If the object carries a scale and that is not applied, every
density is wrong by its square and the report looks plausible. The
matrix is applied.

MEASUREMENT ONLY. Nothing is written into the blend.
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import common          # noqa: E402
from blender_scripts.authoring.motion import common as motion     # noqa: E402
from factory.motion import texel                                  # noqa: E402

STAGE = "c18_texel_probe"

#: Texture edge in pixels. LB-PC1 authored and measured against this.
DEFAULT_TEXTURE_PX = 4096.0

#: Coarse regions. The arm is the question; everything else is context
#: that keeps the global figure honest.
OTHER = "other"


def region_map(anatomy, sides):
    """bone name -> coarse region, from the anatomy rather than a list."""
    mapping = {}
    for side in sides:
        try:
            arm = anatomy.arm(side)
        except Exception:                                  # noqa: BLE001
            arm = {}
        # The contract's own key names, read from contracts/anatomy:
        # shoulder / upper / lower / hand. Guessing these produced a
        # report whose arm regions were all silently `other`, which
        # looked like a clean global PASS and answered nothing.
        for key, region in (("shoulder", "shoulder"),
                            ("upper", "upper_arm"),
                            ("lower", "lower_arm"),
                            ("hand", "hand")):
            bone = arm.get(key)
            if bone:
                mapping[bone] = region
        for digit in anatomy.digits_on(side):
            for joint in anatomy.joints(digit):
                mapping[anatomy.bone(side, digit, joint)] = "hand"
    return mapping


def dominant_bone(obj, poly, groups):
    """The bone carrying the most weight across a polygon's vertices.

    Deterministic when two bones tie: the name that sorts first wins, so
    the same mesh always reports the same region.
    """
    totals = {}
    for vi in poly.vertices:
        for g in obj.data.vertices[vi].groups:
            name = groups[g.group].name
            totals[name] = totals.get(name, 0.0) + g.weight
    if not totals:
        return None
    best = max(totals.values())
    winners = sorted(n for n, w in totals.items() if w == best)
    return winners[0]


def world_area_m2(obj, poly) -> float:
    """Polygon area in world space.

    Computed from world-space corners rather than by scaling `poly.area`,
    because a non-uniform object scale does not admit a single factor.
    """
    mw = obj.matrix_world
    pts = [mw @ obj.data.vertices[vi].co for vi in poly.vertices]
    if len(pts) < 3:
        return 0.0
    total = Vector((0.0, 0.0, 0.0))
    origin = pts[0]
    for i in range(1, len(pts) - 1):
        total += (pts[i] - origin).cross(pts[i + 1] - origin)
    return float(total.length) * 0.5


def collect_faces(anatomy, sides):
    """Every armature-deformed polygon, as texel.score expects it."""
    mapping = region_map(anatomy, sides)
    faces = []
    meshes = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if not any(m.type == "ARMATURE" for m in obj.modifiers):
            continue
        mesh = obj.data
        uv_layer = mesh.uv_layers.active
        if uv_layer is None:
            meshes.append({"object": obj.name, "skipped": "no active UV"})
            continue
        groups = obj.vertex_groups
        count = 0
        for poly in mesh.polygons:
            ring = [list(uv_layer.data[li].uv)
                    for li in poly.loop_indices]
            bone = dominant_bone(obj, poly, groups)
            faces.append({
                "uv": ring,
                "world_area_m2": world_area_m2(obj, poly),
                "region": mapping.get(bone, OTHER),
            })
            count += 1
        meshes.append({"object": obj.name, "polygons": count})
    return faces, meshes


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    json_out = common.guard_output(out_dir / f"{stem}.json")
    avatar_id = str(job.get("avatar_id", "lord-zyvrax"))
    texture_px = float(job.get("texture_px") or DEFAULT_TEXTURE_PX)

    source = Path(job["source_blend"])
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    anatomy = motion.Anatomy.load(avatar_id, REPO_ROOT)
    faces, meshes = collect_faces(anatomy, anatomy.sides)

    report = {
        "stage": STAGE,
        "wave": "zyvrax-wave-2",
        "avatar_id": avatar_id,
        "source": common.source_record(source),
        "texture_px": texture_px,
        "meshes": meshes,
        "faces_measured": len(faces),
    }

    if not faces:
        report["scored"] = None
        report["status"] = "UNMEASURED"
        report["why"] = "no armature-deformed polygons with active UVs"
    else:
        report["scored"] = texel.score(faces, texture_px)
        report["status"] = "MEASURED"

    compare_to = job.get("compare_to")
    if compare_to and report.get("scored"):
        prior = Path(compare_to)
        if not prior.is_file():
            raise SystemExit(
                f"REFUSED: compare_to names a report that is not there: "
                f"{prior}")
        import json as _json
        before = _json.loads(prior.read_text(encoding="utf-8"))
        if not before.get("scored"):
            raise SystemExit(
                f"REFUSED: {prior.name} carries no score to compare "
                f"against.")
        report["compared_to"] = {
            "path": str(prior),
            "source": before.get("source"),
        }
        report["comparison"] = texel.compare(
            before["scored"], report["scored"])

    common.write_json(json_out, report)

    scored = report.get("scored") or {}
    regions = scored.get("regions") or {}
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(json_out),
        "faces_measured": report["faces_measured"],
        "mm_per_texel_median": scored.get("mm_per_texel_median"),
        "density_spread_p95_over_p05": scored.get(
            "density_spread_p95_over_p05"),
        "regions": {name: {k: block.get(k) for k in
                           ("mm_per_texel_median",
                            "density_spread_p95_over_p05")}
                    for name, block in regions.items()},
        "comparison": report.get("comparison"),
    })


if __name__ == "__main__":                          # pragma: no cover
    main()
