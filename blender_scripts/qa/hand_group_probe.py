"""WHICH VERTICES DOES `LeftHand` ACTUALLY OWN, and where are they.

`character_board.py` frames each hand on the vertices whose `LeftHand`
or `RightHand` weight is >= 0.999, and the left frame it derived spans
1.08 m on a 1.90 m character -- the rendered image shows the feet, the
tail and the trouser cuffs. Either the group holds vertices nowhere
near the hand, or the framing reads the group wrongly. A render cannot
tell those apart; this does.

  python -m tools.lb_qa hand_group_probe --source <blend> -- \
      --blend <blend> --out <dir> [--mesh Beeruz_Body]

For each side it reports the vertex count at each weight threshold, the
bounding box, and -- the discriminator -- the distribution of DISTANCE
from the Hand bone's head, so a set that is genuinely a hand is visible
as a set that is genuinely a hand. Any vertex further from the Hand
bone than the hand is long is listed by index with its coordinate and
its full weight row, because a vertex fully owned by a bone it is
400 mm away from is a deformation defect, not a framing one.

THIS PROBE APPROVES NOTHING and changes nothing. It opens the blend
read-only and writes one JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SIDES = ("Left", "Right")
THRESHOLDS = (0.999, 0.75, 0.5, 0.25, 0.05)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def main() -> int:
    import bpy
    from mathutils import Vector

    args = _args()
    blend = Path(args["blend"])
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    if body is None:
        raise SystemExit("the subject carries no Beeruz_Body mesh")
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise SystemExit("the subject carries no armature")

    name_of = {g.index: g.name for g in body.vertex_groups}
    report = {
        "schema": "af-hand-group-probe/1",
        "blend": str(blend),
        "mesh": body.name,
        "vertices": len(body.data.vertices),
        "vertex_groups": len(body.vertex_groups),
        "approves": "NOTHING. It reports what the weights say.",
        "sides": {},
    }

    for side in SIDES:
        g = body.vertex_groups.get(side + "Hand")
        bone = arm.data.bones.get(side + "Hand")
        if g is None or bone is None:
            report["sides"][side] = {"missing": True}
            continue
        head = arm.matrix_world @ bone.head_local
        tail = arm.matrix_world @ bone.tail_local
        hand_len = (tail - head).length

        counts = {}
        rows = []
        for v in body.data.vertices:
            w = 0.0
            for ge in v.groups:
                if ge.group == g.index:
                    w = float(ge.weight)
                    break
            if w <= 0.0:
                continue
            p = body.matrix_world @ v.co
            d = (p - head).length
            rows.append((v.index, w, p, d))
        for t in THRESHOLDS:
            sel = [r for r in rows if r[1] >= t]
            if not sel:
                counts[str(t)] = {"vertices": 0}
                continue
            lo = Vector((float("inf"),) * 3)
            hi = Vector((float("-inf"),) * 3)
            for _, _, p, _ in sel:
                for i in range(3):
                    lo[i] = min(lo[i], p[i])
                    hi[i] = max(hi[i], p[i])
            ds = sorted(r[3] for r in sel)
            counts[str(t)] = {
                "vertices": len(sel),
                "extent_m": [round(float(c), 6) for c in (hi - lo)],
                "distance_from_hand_head_mm": {
                    "min": round(ds[0] * 1000.0, 3),
                    "median": round(ds[len(ds) // 2] * 1000.0, 3),
                    "p90": round(ds[int(len(ds) * 0.9)] * 1000.0, 3),
                    "max": round(ds[-1] * 1000.0, 3),
                },
            }

        # THE DISCRIMINATOR. A hand vertex is at most a hand's length
        # plus the digits from the wrist; anything past three hand
        # lengths is not a framing question.
        far_cut = hand_len * 3.0
        far = [r for r in rows if r[1] >= 0.999 and r[3] > far_cut]
        far.sort(key=lambda r: -r[3])
        listed = []
        for idx, w, p, d in far[:25]:
            vg = {name_of.get(ge.group, str(ge.group)): round(
                float(ge.weight), 6)
                for ge in body.data.vertices[idx].groups
                if ge.weight > 1e-4}
            listed.append({
                "index": idx,
                "co_m": [round(float(c), 6) for c in p],
                "distance_mm": round(d * 1000.0, 3),
                "weights": vg,
            })
        report["sides"][side] = {
            "group_index": g.index,
            "hand_bone_head_m": [round(float(c), 6) for c in head],
            "hand_bone_length_mm": round(hand_len * 1000.0, 3),
            "any_weight_vertices": len(rows),
            "by_threshold": counts,
            "far_cut_mm": round(far_cut * 1000.0, 3),
            "far_full_weight_vertices": len(far),
            "far_examples": listed,
        }

    # EVERY GROUP AGAINST ITS OWN BONE, not just the two hands.
    # A half-space test that reached the feet from the wrist would reach
    # them from any other bone whose axis points the same way, so the
    # question "which groups hold vertices nowhere near their bone" has
    # to be asked of all sixty-five or the answer is a guess. The
    # yardstick is the bone's own length, because a long bone legitimately
    # owns surface far from its head and a short one does not.
    by_group = {}
    for g in body.vertex_groups:
        b = arm.data.bones.get(g.name)
        if b is None:
            continue
        head = arm.matrix_world @ b.head_local
        blen = (arm.matrix_world @ b.tail_local - head).length
        cut = max(blen * 3.0, 0.05)
        n = far_n = 0
        worst = 0.0
        for v in body.data.vertices:
            for ge in v.groups:
                if ge.group != g.index or ge.weight < 0.05:
                    continue
                d = (body.matrix_world @ v.co - head).length
                n += 1
                worst = max(worst, d)
                if d > cut and ge.weight >= 0.5:
                    far_n += 1
                break
        if n:
            by_group[g.name] = {
                "vertices_over_0.05": n,
                "bone_length_mm": round(blen * 1000.0, 3),
                "cut_mm": round(cut * 1000.0, 3),
                "far_and_majority": far_n,
                "max_distance_mm": round(worst * 1000.0, 3),
            }
    report["by_group"] = {
        k: v for k, v in sorted(by_group.items())
        if v["far_and_majority"] > 0}
    report["groups_with_no_far_vertices"] = sorted(
        k for k, v in by_group.items() if v["far_and_majority"] == 0)

    # HOW MANY BONES CLAIM A VERTEX OUTRIGHT.
    # Linear blend skinning normalises, so a vertex holding 1.0 in three
    # groups is not "fully owned three times"; it is owned a third each
    # by three bones that have nothing to do with one another, and the
    # surface between them tears the moment any of the three moves. A
    # histogram is the cheapest statement of whether that is one stray
    # vertex or a policy.
    names = [g.name for g in body.vertex_groups]
    bones = [b.name for b in arm.data.bones]
    hist = {}
    multi = 0
    multi_examples = []
    sums = []
    for v in body.data.vertices:
        full = [names[ge.group] for ge in v.groups if ge.weight >= 0.999]
        hist[len(full)] = hist.get(len(full), 0) + 1
        sums.append(sum(ge.weight for ge in v.groups))
        if len(full) > 1:
            multi += 1
            if len(multi_examples) < 8:
                p_ = body.matrix_world @ v.co
                multi_examples.append({
                    "index": v.index,
                    "co_m": [round(float(c), 6) for c in p_],
                    "full": sorted(full),
                    "all": {names[ge.group]: round(float(ge.weight), 6)
                            for ge in v.groups if ge.weight > 1e-4},
                })
    sums.sort()
    report["ownership"] = {
        "groups_in_order": names,
        "bones_in_order": bones,
        "groups_that_are_not_bones": sorted(set(names) - set(bones)),
        "bones_that_are_not_groups": sorted(set(bones) - set(names)),
        "full_weight_group_count_histogram": {
            str(k): v for k, v in sorted(hist.items())},
        "vertices_with_more_than_one_full_group": multi,
        "multi_examples": multi_examples,
        "weight_sum": {
            "min": round(sums[0], 6),
            "median": round(sums[len(sums) // 2], 6),
            "p90": round(sums[int(len(sums) * 0.9)], 6),
            "max": round(sums[-1], 6),
        },
        "modifiers": [
            {"type": m.type,
             "object": (m.object.name if getattr(m, "object", None) else None)}
            for m in body.modifiers],
    }

    (out_dir / "hand_groups.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print("hand_group_probe: wrote %s" % (out_dir / "hand_groups.json"))
    for side, blk in report["sides"].items():
        if blk.get("missing"):
            continue
        print("  %-5s full-weight %5d  far %5d  bbox %s"
              % (side, blk["by_threshold"]["0.999"]["vertices"],
                 blk["far_full_weight_vertices"],
                 blk["by_threshold"]["0.999"]["extent_m"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
