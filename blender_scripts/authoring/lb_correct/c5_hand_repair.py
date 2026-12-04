"""C5 -- repair the hands at source, on the A-posed master.

TWO DEFECTS WERE ALLEGED. `c4` measured them and only one survived.

  1. THE SPIKE -- REAL, AND EXACTLY TWO VERTICES. In a 28,353-vertex
     body, two vertices are weighted 1.000 to a bone that is a
     stranger to every one of their mesh neighbours:

         v19908  on the LEFT MIDDLE fingertip   -> LeftUpperArm  (5 hops)
         v462    on the RIGHT THUMB             -> RightUpperArm (3 hops)

     In the A-posed frozen master this is invisible: the mesh was
     authored in the rest pose, nothing deforms, and each vertex sits
     where it was modelled -- longest incident edge 11.0mm and 8.0mm.
     `c1_tpose` then re-rested the rig and carried the mesh by linear
     blend skinning, vertex by vertex, so those two travelled with the
     ARM while their neighbours travelled with the FINGER. Their
     incident edges became 183.5mm and 163.4mm, AT REST -- a sliver
     running from the fingertip back toward the elbow. Gary reported a
     spike from the left hand near the middle finger. That is v19908.

     THIS STAGE THEREFORE RUNS BEFORE `c1_tpose`, NOT AFTER. Repairing
     it downstream would drag a displaced vertex back into place;
     repairing it here means the displacement never happens.

  2. THE WEB -- NOT A DEFECT. THE MEASUREMENT WAS.

     `q10` reported a band of 21 quads bridging Middle and Little
     "0.224 to 0.428 of the way up both digits", and a real
     interdigital crotch sits at 0.0, so the band read as webbing and
     a topology repair was planned to cut it out.

     `q10` computed that fraction as `(centre - root).length / length`
     -- an UNSIGNED distance from the finger root. It cannot tell 0.28
     of the way up the finger from 0.28 of the way back into the palm.
     Re-measured with the sign (`q10._bridging_faces`, corrected), all
     21 faces sit between -0.362 and -0.026: every one of them is
     BEHIND the finger roots, in the palm. Walked vertex by vertex,
     the junction reaches at most +0.07 of digit length.

     That is an interdigital crotch, which is what joins fingers on a
     hand. Cutting it out would have deleted the four-digit anatomy
     this rig is supposed to keep, and left two floating tubes.

     What WAS real in that region is the SKINNING: 42 vertices on one
     digit carrying up to 0.4816 of weight from the neighbouring
     digit, so curling Little dragged Middle with it. That is cleaned
     here. And what made it LOOK like webbing in the headset was the
     Quest pipeline collapsing each digit from 175 vertices to 24-30,
     which turns crotch quads into sheets -- fixed in `q1_reduce` and
     `q6_good`, measured in `q11_protect_probe`.

NO GEOMETRY IS CHANGED. No vertex is added, moved or removed and no
face is deleted, so the 62 shape keys, the vertex order, the UVs and
the single material come through untouched. The repair is to the
weights, which is where the defect is.

REFUSES rather than writing a master nobody measured: if a stray
survives, if any cross-digit weight survives, if the inventory moves,
or if any face bridging two digits turns out to sit UP a digit rather
than in the palm -- which would be genuine webbing and a decision for
Gary, not for this stage.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.lb_correct import (  # noqa: E402
    c4_hand_pose_probe as probe,
)
from blender_scripts.authoring.lb_quest import (  # noqa: E402
    q10_hand_forensics as forensics,
)

OUT_BLEND = "c5_hand_repair.blend"

#: A second influence below this is numerical dust. Same number `q10`
#: and `c4` use, deliberately -- one threshold, one meaning.
CROSS_WEIGHT_MIN = forensics.CROSS_WEIGHT_MIN

#: A repaired vertex must end up with its dominant bone no more than
#: this many joints from its neighbours'. Two allows a knuckle to
#: blend across a joint; five is the defect.
MAX_NEIGHBOUR_HOPS = 2

#: How far UP a digit a face may bridge to its neighbour before it
#: stops being a crotch and starts being a web. Measured on this rig,
#: the whole junction lies below -0.026, so this has 15% of a digit's
#: length of slack before it fires.
WEB_FRACTION_MAX = 0.15

#: Digit gaps are only meaningful ABOVE the crotch: two fingers touch
#: where they join, and measuring there would call every hand welded.
GAP_FRACTION_MIN = 0.15


def _groups(obj):
    return {g.index: g.name for g in obj.vertex_groups}


def _influence_map(obj):
    """Per vertex: {bone name: weight}, raw."""
    names = _groups(obj)
    rows = []
    for vertex in obj.data.vertices:
        row = {}
        for element in vertex.groups:
            name = names.get(element.group)
            if name is None:
                continue
            weight = float(element.weight)
            if weight > 0.0:
                row[name] = row.get(name, 0.0) + weight
        rows.append(row)
    return rows


def _dominant(row):
    if not row:
        return None
    return max(row.items(), key=lambda kv: kv[1])[0]


def _neighbours(obj):
    out = {}
    for edge in obj.data.edges:
        a, b = edge.vertices
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def _write_weights(obj, index: int, weights: dict) -> None:
    """Replace one vertex's weights outright, normalised."""
    for group in obj.vertex_groups:
        try:
            group.remove([index])
        except RuntimeError:
            pass
    total = sum(weights.values())
    if total <= 0.0:
        return
    for name, weight in weights.items():
        group = obj.vertex_groups.get(name)
        if group is None:
            group = obj.vertex_groups.new(name=name)
        group.add([index], weight / total, "REPLACE")


# --- defect 1: the strays --------------------------------------------

def _find_strays(obj, armature, rows, neighbours) -> list:
    dominant = [_dominant(row) for row in rows]
    cache = {}

    def hops(a, b):
        if a is None or b is None:
            return None
        key = (a, b) if a <= b else (b, a)
        if key not in cache:
            cache[key] = probe._bone_distance(armature, a, b)
        return cache[key]

    strays = []
    for index, own in enumerate(dominant):
        if own is None:
            continue
        near = neighbours.get(index)
        if not near:
            continue
        best = None
        for other in near:
            value = hops(own, dominant[other])
            if value is None:
                continue
            if best is None or value < best:
                best = value
        if best is None or best <= MAX_NEIGHBOUR_HOPS:
            continue
        longest = 0.0
        for other in near:
            longest = max(longest, (obj.data.vertices[index].co
                                    - obj.data.vertices[other].co
                                    ).length)
        strays.append({"vertex": index, "dominant": own,
                       "min_neighbour_bone_hops": best,
                       "longest_incident_edge_mm": round(
                           longest * 1000.0, 3),
                       "co": [round(float(c), 5)
                              for c in obj.data.vertices[index].co],
                       "neighbours": sorted(near)})
    return strays


def _repair_strays(obj, armature, rows, neighbours, strays) -> list:
    """Give each stray the weights its own neighbours already agree on.

    Averaged from the neighbours rather than snapped to one bone: a
    fingertip vertex among fingertip vertices should skin the way they
    do, including whatever legitimate blend they carry. Other strays
    are excluded from the average so one cannot rescue another.
    """
    stray_set = {row["vertex"] for row in strays}
    repaired = []
    for row in strays:
        index = row["vertex"]
        donors = [n for n in row["neighbours"] if n not in stray_set]
        accumulated = {}
        used = 0
        for donor in donors:
            if not rows[donor]:
                continue
            used += 1
            for name, weight in rows[donor].items():
                accumulated[name] = accumulated.get(name, 0.0) + weight
        if not accumulated:
            raise SystemExit(
                f"REFUSED: stray vertex {index} has no weighted "
                f"neighbour to take its skinning from")
        total = sum(accumulated.values())
        new = {name: value / total
               for name, value in accumulated.items()}
        before = dict(rows[index])
        _write_weights(obj, index, new)
        rows[index] = new
        repaired.append({
            "vertex": index,
            "co": row["co"],
            "was": {k: round(v, 4) for k, v in before.items()},
            "now": {k: round(v, 4)
                    for k, v in sorted(new.items(),
                                       key=lambda kv: -kv[1])[:4]},
            "donors": used,
            "was_dominant": row["dominant"],
            "now_dominant": _dominant(new),
            "bone_hops_before": row["min_neighbour_bone_hops"],
            "incident_edge_mm_in_this_rest_pose":
                row["longest_incident_edge_mm"],
        })
    return repaired


# --- defect 2: the weights in the crotch, not the crotch -------------

def _digit_axes(armature) -> dict:
    axes = {}
    for side in common.SIDES:
        for digit in common.DIGITS:
            proximal = armature.data.bones.get(side + digit + "Proximal")
            distal = armature.data.bones.get(side + digit + "Distal")
            if proximal is None or distal is None:
                continue
            root = Vector(proximal.head_local)
            span = Vector(distal.tail_local) - root
            if span.length <= 0:
                continue
            axes[(side, digit)] = (root, span.length,
                                   span / span.length)
    return axes


def _signed_fraction(co, axis) -> float:
    root, length, direction = axis
    return (co - root).dot(direction) / length


def _junction(obj, labels, axes) -> dict:
    """Where the faces that touch two digits actually sit.

    Signed along each digit: negative is behind the root, in the palm,
    which is a crotch. Positive is up the digit, which is a web.
    """
    rows = {}
    worst = None
    for polygon in obj.data.polygons:
        seen = {labels[i] for i in polygon.vertices if labels[i]}
        if len(seen) < 2:
            continue
        centre = Vector((0.0, 0.0, 0.0))
        for index in polygon.vertices:
            centre += obj.data.vertices[index].co
        centre /= float(len(polygon.vertices))
        fractions = [_signed_fraction(centre, axes[label])
                     for label in seen if label in axes]
        if not fractions:
            continue
        value = min(fractions)
        key = " + ".join(sorted("".join(s) for s in seen))
        row = rows.setdefault(key, {"faces": 0, "min": value,
                                    "max": value})
        row["faces"] += 1
        row["min"] = min(row["min"], value)
        row["max"] = max(row["max"], value)
        if worst is None or value > worst[0]:
            worst = (value, polygon.index, key)
    for row in rows.values():
        row["min"] = round(row["min"], 4)
        row["max"] = round(row["max"], 4)
    return {"pairs": rows,
            "worst_signed_fraction": round(worst[0], 4) if worst else None,
            "worst_face": worst[1] if worst else None,
            "worst_pair": worst[2] if worst else None,
            "reading": "negative is behind the finger root, in the "
                       "palm, where a crotch belongs; positive is up "
                       "the digit, which is webbing"}


def _cross_digit_weights(obj, labels, rows) -> dict:
    """Vertices on a digit holding weight from a DIFFERENT digit."""
    found = {}
    for index, label in enumerate(labels):
        if label is None:
            continue
        for name, weight in rows[index].items():
            other = common.digit_of(name)
            if other is None or other == label:
                continue
            if weight < CROSS_WEIGHT_MIN:
                continue
            key = " + ".join(sorted(("".join(label), "".join(other))))
            row = found.setdefault(key, {"vertices": 0,
                                         "max_weight": 0.0})
            row["vertices"] += 1
            row["max_weight"] = round(max(row["max_weight"], weight), 4)
    return found


def _clean_cross_weights(obj, labels, rows) -> dict:
    """Zero every foreign-digit influence on a digit's own vertices.

    THIS is what made one finger drag its neighbour: 42 vertices held
    up to 0.4816 of a second digit's weight. Scoped to vertices a
    DIGIT owns -- the palm is left exactly as it is, because every
    finger's weights legitimately overlap there and clamping it would
    stiffen the whole hand to fix something that is not in it.

    Iterated, because removing a foreign influence renormalises the
    rest and can change which digit is dominant, which changes which
    vertices are in scope.
    """
    cleaned = 0
    removed = 0.0
    rounds = 0
    for _attempt in range(6):
        labels_now = common.vertex_digit_labels(obj)
        touched = 0
        for index, label in enumerate(labels_now):
            if label is None:
                continue
            row = rows[index]
            foreign = {name: weight for name, weight in row.items()
                       if common.digit_of(name) not in (None, label)}
            foreign = {name: weight for name, weight in foreign.items()
                       if weight >= CROSS_WEIGHT_MIN}
            if not foreign:
                continue
            kept = {name: weight for name, weight in row.items()
                    if name not in foreign}
            if not kept:
                continue
            removed = max(removed, max(foreign.values()))
            _write_weights(obj, index, kept)
            total = sum(kept.values())
            rows[index] = {name: weight / total
                           for name, weight in kept.items()}
            touched += 1
        rounds += 1
        cleaned += touched
        if not touched:
            break
    labels[:] = common.vertex_digit_labels(obj)
    return {"vertices_cleaned": cleaned,
            "rounds": rounds,
            "largest_foreign_weight_removed": round(removed, 4)}


def _distal_gaps(obj, labels, axes) -> dict:
    """Closest approach between digits, ABOVE the crotch only.

    Measured over the whole digit this returns 2.35mm and looks like a
    weld; that number is the crotch, where fingers touch. Restricted to
    vertices more than `GAP_FRACTION_MIN` up their own digit, it is
    the gap between the FINGERS.
    """
    buckets = {}
    for index, label in enumerate(labels):
        if label is None or label not in axes:
            continue
        co = obj.data.vertices[index].co
        if _signed_fraction(co, axes[label]) < GAP_FRACTION_MIN:
            continue
        buckets.setdefault(label, []).append(co.copy())
    out = {}
    keys = sorted(buckets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if keys[i][0] != keys[j][0]:
                continue
            best = float("inf")
            for a in buckets[keys[i]]:
                for b in buckets[keys[j]]:
                    distance = (a - b).length
                    if distance < best:
                        best = distance
            out["%s%s + %s%s" % (keys[i][0], keys[i][1],
                                 keys[j][0], keys[j][1])] = round(
                best * 1000.0, 4)
    return out


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    blend_out = common.guard_output(out_dir / OUT_BLEND)
    common.guard_output(out_dir / "c5_hand_repair.json")

    source = common.resolve_source(job, common.SOURCE_BLEND, blend_out)
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    body = bpy.data.objects[common.SHELL]

    def inventory():
        return {
            "vertices": len(body.data.vertices),
            "polygons": len(body.data.polygons),
            "triangles": common.triangle_count(body),
            "vertex_groups": len(body.vertex_groups),
            "shape_keys": (len(body.data.shape_keys.key_blocks)
                           if body.data.shape_keys else 0),
            "materials": len(body.data.materials),
            "uv_layers": len(body.data.uv_layers),
        }

    report = {
        "stage": "c5_hand_repair",
        "source": common.source_record(source),
        "object": body.name,
        "frame": "BLENDER space, Z up, metres unless a name says mm",
        "cross_weight_min": CROSS_WEIGHT_MIN,
        "max_neighbour_hops": MAX_NEIGHBOUR_HOPS,
        "web_fraction_max": WEB_FRACTION_MAX,
        "inventory_before": inventory(),
        "changes_geometry": False,
    }

    axes = _digit_axes(armature)
    rows = _influence_map(body)
    neighbours = _neighbours(body)
    labels = common.vertex_digit_labels(body)

    report["junction_before"] = _junction(body, labels, axes)
    report["cross_digit_weights_before"] = _cross_digit_weights(
        body, labels, rows)
    report["distal_gaps_mm_before"] = _distal_gaps(body, labels, axes)

    # --- 1: the strays ------------------------------------------------
    strays = _find_strays(body, armature, rows, neighbours)
    report["strays_found"] = [
        {k: v for k, v in row.items() if k != "neighbours"}
        for row in strays]
    report["stray_repairs"] = _repair_strays(
        body, armature, rows, neighbours, strays)
    still = _find_strays(body, armature, rows, neighbours)
    report["strays_after"] = len(still)

    # --- 2: the cross-digit weights -----------------------------------
    report["cross_digit_cleanup"] = _clean_cross_weights(
        body, labels, rows)
    report["cross_digit_weights_after"] = _cross_digit_weights(
        body, labels, rows)
    report["junction_after"] = _junction(body, labels, axes)
    report["distal_gaps_mm_after"] = _distal_gaps(body, labels, axes)
    report["vertices_per_digit"] = {
        "".join(label): sum(1 for x in labels if x == label)
        for label in sorted(set(x for x in labels if x))}
    report["inventory_after"] = inventory()

    # --- refuse rather than write something nobody measured ----------
    problems = []
    if still:
        problems.append(
            f"{len(still)} stray-weighted vertices survived: "
            f"{[r['vertex'] for r in still]}")
    if report["cross_digit_weights_after"]:
        problems.append("cross-digit weights survive: "
                        f"{report['cross_digit_weights_after']}")
    worst = report["junction_after"]["worst_signed_fraction"]
    if worst is not None and worst > WEB_FRACTION_MAX:
        problems.append(
            f"a face bridges two digits {worst:.4f} of the way UP "
            f"them, above the {WEB_FRACTION_MAX} crotch allowance: "
            f"that is webbing, and cutting it is a modelling decision "
            f"for Gary rather than a repair this stage may make")
    for key, value in report["inventory_before"].items():
        if report["inventory_after"][key] != value:
            problems.append(
                f"{key} changed: {value} -> "
                f"{report['inventory_after'][key]}; this stage repairs "
                f"weights and must not touch geometry")

    report["problems"] = problems
    if problems:
        common.write_json(out_dir / "c5_hand_repair.json", report)
        raise SystemExit("REFUSED: " + "; ".join(problems))

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["written"] = str(blend_out)
    report["wall_seconds"] = round(time.time() - started, 3)
    common.write_json(out_dir / "c5_hand_repair.json", report)
    common.announce({
        "stage": "c5_hand_repair", "ok": True,
        "strays_repaired": len(report["stray_repairs"]),
        "strays_after": report["strays_after"],
        "cross_digit_vertices_cleaned":
            report["cross_digit_cleanup"]["vertices_cleaned"],
        "cross_digit_weights_after":
            report["cross_digit_weights_after"],
        "junction_worst_signed_fraction":
            report["junction_after"]["worst_signed_fraction"],
        "distal_gaps_mm": report["distal_gaps_mm_after"],
        "inventory": report["inventory_after"],
    })


if __name__ == "__main__":
    main()
