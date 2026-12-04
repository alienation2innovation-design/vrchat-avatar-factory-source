"""A HALF-SPACE IS NOT A REGION, and on this body it reached the feet.

WHAT WAS MEASURED. On the adopted candidate, 5,706 vertices hold at
least half their weight in `LeftHand` while sitting more than three
hand-lengths from the `LeftHand` bone -- the furthest is 1,263 mm away,
at the ankle. `RightHand` has 5,934 of them, `LeftLowerArm` 329 and
`RightLowerArm` 285. A single foot vertex carries `LeftHand 1.0`,
`RightHand 1.0` and `RightFoot 1.0` at once. Linear blend skinning
normalises, so that vertex is not owned three times over; it is owned a
third each by an ankle and two wrists, and it smears across the room
the moment either hand turns. The same probe run on the preserved
0.4.0 body reports every vertex summing to exactly 1.0 and not one
vertex with two full groups, so this is not inherited -- it entered
with the hand replacement.

WHERE IT CAME FROM. `blender_scripts/authoring/connector/assemble_
region.py`, in the block commented "EVERYTHING DISTAL OF THE COLLAR IS
THE HAND'S":

    station = (coords_all - origin) @ axis
    distal = np.where(station > collar_m)[0]
    for index in distal:
        hand_group.add([int(index)], 1.0, "REPLACE")

`station` is computed for EVERY vertex in the body, so `station >
collar_m` is an infinite half-space, not the part that was just
attached. Lord Z's arms hang; the wrist plane's distal side therefore
contains the forearm's hand AND the shins, the feet, the trouser cuffs
and the end of the tail. The collar slab above it, `0 <= station <=
collar_m`, has the same shape and is why `LowerArm` is on the list too.
The intent in that comment is right and stays right -- an unweighted
vertex collapses to the armature origin -- but the set it was applied
to was chosen by a plane rather than by the surface.

THIS IS THE SAME CLASS AS THE WRIST-CIRCUMFERENCE RETRACTION, where
one infinite plane cut four rings out of a hanging limb and the
smallest was reported as the wrist. A plane through a folded body
meets it more than once.

WHAT THIS STAGE DOES. Nothing to geometry: not a vertex moves, no
topology, no scale, no material, no wrist. It repairs the four groups
by CONNECTIVITY instead of by a plane.

  For a group G, take the subgraph of the mesh induced on the vertices
  holding any weight in G. The true region and the stray blobs are
  separate components of that subgraph, because the surface between
  them -- the forearm, the torso, the legs -- holds no weight in G at
  all. Keep the component containing the surface vertex nearest G's own
  bone head, and drop G from every other component.

That is a region rather than a half-space, it needs no axis, no origin
and no threshold, and it cannot decide wrongly on a body where the
groups are disconnected -- which is checked and reported, per group, as
the component inventory.

EVERY TOUCHED ROW IS RENORMALISED and every row is verified to sum to
one afterwards, because dropping a 1.0 out of a row that summed to 3.0
changes what the remaining bones are worth. A vertex left with no
weight at all would collapse to the armature origin, so that is a
refusal, not a repair.

    python -m tools.lb_qa lord_z_weight_region_repair -- \
        --subject <rigged.blend> --out <dir> \
        [--mesh Beeruz_Body] [--armature Beeruz_Armature]

THIS STAGE APPROVES NOTHING. Whether the hands then DEFORM acceptably
is `lord_z_digit_deform`'s answer on this output, and whether they LOOK
right is Gary's.
"""
import hashlib
import json
import sys
from collections import deque
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction('lord_z_weight_region_repair')


#: the four groups the assembler wrote with a plane. Nothing else is
#: touched: the digit groups came from bone heat, which is bounded by
#: the surface, and the probe finds no far vertex in any of them.
REPAIRED = ("LeftHand", "RightHand", "LeftLowerArm", "RightLowerArm")
#: below this a weight is dust that the exporter drops anyway; it still
#: counts as membership for the connectivity walk, because a chain of
#: dust is still a chain.
WEIGHT_FLOOR = 1.0e-4
#: a repaired row must sum to one afterwards to this tolerance.
SUM_TOLERANCE = 1.0e-6


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def adjacency(mesh):
    adj = {}
    for edge in mesh.edges:
        a, b = edge.vertices
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def components(members, adj):
    """The connected components of the subgraph induced on `members`."""
    seen = set()
    out = []
    for start in members:
        if start in seen:
            continue
        comp = []
        queue = deque([start])
        seen.add(start)
        while queue:
            v = queue.popleft()
            comp.append(v)
            for n in adj.get(v, ()):
                if n in members and n not in seen:
                    seen.add(n)
                    queue.append(n)
        out.append(comp)
    return out


def main():
    args = _args()
    subject = Path(args["subject"]).resolve()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    if body is None:
        raise SystemExit("the subject carries no Beeruz_Body mesh")
    arm = bpy.data.objects.get(args.get("armature", "Beeruz_Armature"))
    if arm is None:
        arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise SystemExit("the subject carries no armature")

    mesh = body.data
    before_co = np.array([tuple(v.co) for v in mesh.vertices],
                         dtype=np.float64)
    world = np.array([tuple(body.matrix_world @ v.co) for v in mesh.vertices],
                     dtype=np.float64)

    report = {
        "schema": "af-weight-region-repair/1",
        "subject": str(subject),
        "subject_sha256": sha256_of(subject),
        "mesh": body.name,
        "armature": arm.name,
        "vertices": len(mesh.vertices),
        "repaired_groups": list(REPAIRED),
        "parameters": {"weight_floor": WEIGHT_FLOOR,
                       "sum_tolerance": SUM_TOLERANCE},
        "refusals": [],
    }

    adj = adjacency(mesh)
    name_of = {g.index: g.name for g in body.vertex_groups}

    # --- 1. the row inventory, before ---------------------------------
    def rows():
        """vertex -> {group name: weight}, dust included."""
        out = []
        for v in mesh.vertices:
            out.append({name_of[el.group]: float(el.weight)
                        for el in v.groups if el.weight > 0.0})
        return out

    before_rows = rows()
    before_sums = np.array([sum(r.values()) for r in before_rows])
    report["before"] = {
        "weight_sum": {
            "min": round(float(before_sums.min()), 6),
            "median": round(float(np.median(before_sums)), 6),
            "max": round(float(before_sums.max()), 6)},
        "rows_over_one": int((before_sums > 1.0 + SUM_TOLERANCE).sum()),
        "rows_with_two_full_groups": int(sum(
            1 for r in before_rows
            if sum(1 for w in r.values() if w >= 0.999) > 1)),
    }

    # --- 2. the component decision, per group -------------------------
    dropped_by_group = {}
    touched = set()
    inventory = {}
    for gname in REPAIRED:
        g = body.vertex_groups.get(gname)
        bone = arm.data.bones.get(gname)
        if g is None or bone is None:
            report["refusals"].append(
                "%s: the subject has no such group or bone" % gname)
            continue
        head = np.array(tuple(arm.matrix_world @ bone.head_local),
                        dtype=np.float64)
        members = {i for i, r in enumerate(before_rows)
                   if r.get(gname, 0.0) > WEIGHT_FLOOR}
        if not members:
            inventory[gname] = {"members": 0, "components": []}
            continue
        comps = components(members, adj)
        # THE KEEPER IS NAMED BY THE BONE, NOT BY SIZE. The stray blob
        # is the larger component on both hands, so "keep the biggest"
        # would keep the feet and delete the hand.
        member_list = sorted(members)
        d = np.linalg.norm(world[member_list] - head, axis=1)
        nearest = member_list[int(np.argmin(d))]
        keeper = next((c for c in comps if nearest in set(c)), None)
        if keeper is None:                       # unreachable by construction
            report["refusals"].append(
                "%s: the vertex nearest the bone is in no component" % gname)
            continue
        keeper_set = set(keeper)
        blk = []
        for c in comps:
            cd = np.linalg.norm(world[sorted(c)] - head, axis=1)
            blk.append({
                "vertices": len(c),
                "kept": bool(set(c) == keeper_set),
                "nearest_mm": round(float(cd.min()) * 1000.0, 3),
                "furthest_mm": round(float(cd.max()) * 1000.0, 3),
            })
        blk.sort(key=lambda b: -b["vertices"])
        inventory[gname] = {
            "members": len(members),
            "components": blk,
            "kept_vertices": len(keeper_set),
            "dropped_vertices": len(members) - len(keeper_set),
            "bone_head_m": [round(float(c), 6) for c in head],
        }
        drop = members - keeper_set
        dropped_by_group[gname] = drop
        touched |= drop
        # A SINGLE COMPONENT IS THE ANSWER "NOTHING WAS WRONG HERE", and
        # it is recorded rather than assumed: if a future body welds the
        # feet to the hand this test stops discriminating and the
        # inventory is where that becomes visible.
    report["components"] = inventory

    # --- 3. the repair ------------------------------------------------
    after_rows = [dict(r) for r in before_rows]
    for gname, drop in dropped_by_group.items():
        for i in drop:
            after_rows[i].pop(gname, None)

    emptied = [i for i in sorted(touched) if not after_rows[i]]
    if emptied:
        report["refusals"].append(
            "%d vertices would be left with no weight at all and would "
            "collapse to the armature origin; the first is %d at %s"
            % (len(emptied), emptied[0],
               [round(float(c), 6) for c in world[emptied[0]]]))

    if not report["refusals"]:
        for i in sorted(touched):
            row = after_rows[i]
            total = sum(row.values())
            for gname in list(row):
                row[gname] = row[gname] / total
        # WRITE ONLY THE ROWS THAT CHANGED. `vertex_groups.add` on a
        # group a vertex is not in ADDS it, so a blanket rewrite would
        # invent membership; `remove` on a group it is not in is an
        # error. Both are avoided by touching exactly the changed set.
        for i in sorted(touched):
            for gname in before_rows[i]:
                g = body.vertex_groups[gname]
                if gname in after_rows[i]:
                    g.add([int(i)], after_rows[i][gname], "REPLACE")
                else:
                    g.remove([int(i)])

    # --- 4. the proofs ------------------------------------------------
    after_co = np.array([tuple(v.co) for v in mesh.vertices],
                        dtype=np.float64)
    moved = int((np.linalg.norm(after_co - before_co, axis=1) > 0.0).sum())
    report["geometry_unchanged"] = {
        "vertices": int(len(mesh.vertices)),
        "moved": moved,
        "polygons": len(mesh.polygons),
        "is": "a weight repair that moves a vertex is a sculpt and raises",
    }
    if moved:
        report["refusals"].append(
            "%d vertices moved; a weight repair may not move geometry"
            % moved)

    check_rows = rows()
    sums = np.array([sum(r.values()) for r in check_rows])
    bad = [i for i, s in enumerate(sums) if abs(s - 1.0) > SUM_TOLERANCE]
    report["after"] = {
        "weight_sum": {
            "min": round(float(sums.min()), 6),
            "median": round(float(np.median(sums)), 6),
            "max": round(float(sums.max()), 6)},
        "rows_not_summing_to_one": len(bad),
        "rows_with_two_full_groups": int(sum(
            1 for r in check_rows
            if sum(1 for w in r.values() if w >= 0.999) > 1)),
        "rows_rewritten": len(touched),
        "group_rows_dropped": {k: len(v)
                               for k, v in sorted(dropped_by_group.items())},
    }
    if bad:
        # THE BASELINE BODY SUMS TO EXACTLY ONE EVERYWHERE, so a row that
        # does not after this pass is this pass's doing and is named.
        report["refusals"].append(
            "%d rows do not sum to one after the repair; the first is %d "
            "at %.9f" % (len(bad), bad[0], sums[bad[0]]))

    report["approves"] = ("NOTHING. It reports the components it found and "
                          "the rows it rewrote; deformation is measured by "
                          "lord_z_digit_deform on this output and "
                          "appearance is Gary's.")

    blend_out = out_dir / "rigged.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage="lord_z_weight_region_repair",
        extra={"schema": report["schema"],
               "subject": report["subject"],
               "subject_sha256": report["subject_sha256"],
               "parameters": report["parameters"],
               "geometry_unchanged": report["geometry_unchanged"]}))

    (out_dir / "weight_region_repair.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in
                      ("before", "after", "geometry_unchanged", "refusals")},
                     indent=2, sort_keys=True, default=float))
    if report["refusals"]:
        raise SystemExit("REFUSED: %s" % "; ".join(report["refusals"]))
    print("<<<WEIGHT_REGION_REPAIR_OK>>>")


if __name__ == "__main__":
    main()
