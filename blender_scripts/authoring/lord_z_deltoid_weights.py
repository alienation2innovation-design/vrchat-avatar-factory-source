"""AUTHOR THE DELTOID / AXILLA WEIGHT TRANSITION around each measured humeral centre.

Gary's ruling (2026-09-15): "Do not simply move UpperArm heads under
the current weights. First author the deltoid/axilla weight transition
around each measured centre, independently per side." The shoulder
joint stage measured the humeral centre from the source deltoid cap
and, on the rebuilt arm, moved each UpperArm head onto it (58.9 mm).
This stage authors the weights that pivot means.

THE MODEL, per side, in that side's own frame. `a` is the UpperArm's
rest axis from the humeral centre toward the elbow; `r` its measured
sphere radius. For a vertex p in the shoulder region, u = ((p - c)·a)/r
is how far down the arm it sits and v = ((p - c)·Z)/r how far above
the centre. The mass the vertex holds in {Shoulder, UpperArm, Chest,
UpperChest} -- and only that mass; every other group is left exactly
as found -- is redistributed:

    UpperArm  = M · s(u; --arm-from, --arm-to)           the deltoid follows the arm
    Shoulder  = M · (1 - s(u)) · s(v; --chest-below, --chest-to)     the cap follows the clavicle
    Chest     = M · (1 - s(u)) · (1 - s(v))              the axilla and the pectoral stay

with s a smoothstep. The region is every body vertex within
--reach-radii × r of the centre that is not medial of the pectoral
line (|x| ≥ |c_x| - --medial-mm, or above the centre) and not a hand
vertex; over the outermost --feather-mm of it the authored row is
blended into the existing one so nothing steps at the edge.

Nothing here is a heat solve and nothing is mirrored: each side reads
its own centre, radius and axis. The garments then take the body's
weights by nearest face, as they do after every weight stage.

    python -m tools.lb_qa lord_z_deltoid_weights -- \\
        --subject <2.6.1 rigged.blend> --out <dir> \\
        --shoulder-landmarks <source-shoulder-landmarks.json> \\
        [--reach-radii 2.4] [--medial-mm 90] [--feather-mm 20] \\
        [--arm-from -0.4] [--arm-to 1.0] [--chest-below -0.6] [--chest-to 0.2]

It approves nothing; the posed board is the measurement.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_deltoid_weights")

from blender_scripts.authoring import lord_z_arm_joint_correction as joint          # noqa: E402
from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder  # noqa: E402

SCHEMA = "af-deltoid-weights/1"
STAGE = "lord_z_deltoid_weights"
NEWLINE = chr(10)
GOVERNED = ("Shoulder", "UpperArm")
TORSO = ("Chest", "UpperChest")
WEIGHT_FLOOR = 1e-6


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


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def main():
    args = _args()
    for k in ("subject", "out", "shoulder_landmarks"):
        if not args.get(k):
            _refuse("--%s is required" % k)
    subject = Path(args["subject"]).resolve()
    out_dir = Path(args["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    subject_sha = sha256_of(subject)
    lm_path = Path(args["shoulder_landmarks"])
    lm = json.loads(lm_path.read_text(encoding="utf-8"))
    lm_sha = (lm.get("candidate") or {}).get("sha256")
    custody = {"landmark_candidate_sha256": lm_sha, "subject_sha256": subject_sha, "hops": []}
    if lm_sha != subject_sha:
        reached, hops = shoulder.custody_chain(subject, lm_sha, max_hops=24)
        custody["hops"] = hops
        if not reached:
            _refuse("the shoulder landmarks were measured beside %s, not this subject %s, and no chain "
                    "of stage reports keeps the frame" % (str(lm_sha)[:12], subject_sha[:12]))
    P = {"reach_radii": float(args.get("reach_radii", 2.4)), "medial_mm": float(args.get("medial_mm", 90.0)),
         "feather_mm": float(args.get("feather_mm", 20.0)), "arm_from": float(args.get("arm_from", -0.4)),
         "arm_to": float(args.get("arm_to", 1.0)), "chest_below": float(args.get("chest_below", -0.6)),
         "chest_to": float(args.get("chest_to", 0.2))}

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    arm = bpy.data.objects.get(args.get("armature", "Beeruz_Armature"))
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    mesh = body.data
    n = len(mesh.vertices)
    co = np.empty(n * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    gindex = {g.name: g.index for g in body.vertex_groups}
    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "evidence": {"shoulder_landmarks": {"path": str(lm_path), "sha256": sha256_of(lm_path)},
                           "custody": custody},
              "parameters": P, "sides": {}, "refusals": []}

    for side in ("Left", "Right"):
        sh, up, hand_prefix = "%sShoulder" % side, "%sUpperArm" % side, side
        for name in (sh, up):
            if name not in arm.data.bones or name not in gindex:
                _refuse("%s: bone or group %s is absent" % (side, name))
        b_up = arm.data.bones[up]
        c = np.array(b_up.head_local, dtype=np.float64)
        c_lm = np.array(lm["sides"][side]["humeral_head"]["centre_candidate_mm"]) / scale_mm
        if np.linalg.norm(c - c_lm) * scale_mm > 0.01:
            _refuse("%s UpperArm head is %.3f mm from the humeral centre; run the shoulder joint stage "
                    "without --keep-upper-arm first" % (side, np.linalg.norm(c - c_lm) * scale_mm))
        r = float(lm["sides"][side]["humeral_head"]["radius_mm"]) / scale_mm
        a = np.array(b_up.tail_local, dtype=np.float64) - c
        a /= np.linalg.norm(a)
        z = np.array([0.0, 0.0, 1.0])
        d = co - c
        dist = np.linalg.norm(d, axis=1)
        u = (d @ a) / r
        v = (d @ z) / r
        reach = P["reach_radii"] * r
        lateral = (np.abs(co[:, 0]) >= abs(c[0]) - P["medial_mm"] / scale_mm) | (co[:, 2] >= c[2])
        hand_groups = [g.index for g in body.vertex_groups
                       if g.name.startswith(side) and (g.name[len(side):].startswith("Hand") or any(
                           g.name[len(side):].startswith(dg) for dg in ("Thumb", "Index", "Middle", "Ring", "Little")))]
        region = (dist <= reach) & lateral
        feather = smoothstep((reach - dist) / (P["feather_mm"] / scale_mm), 0.0, 1.0)
        s_arm = smoothstep(u, P["arm_from"], P["arm_to"])
        s_cap = smoothstep(v, P["chest_below"], P["chest_to"])
        groups = {name: body.vertex_groups[name] for name in (sh, up) + TORSO if name in gindex}
        gi = {name: g.index for name, g in groups.items()}
        touched, changed, skipped_hand, no_mass = 0, 0, 0, 0
        hist = {"u": [], "v": [], "arm_share": []}
        for i in np.flatnonzero(region):
            vert = mesh.vertices[i]
            row = {e.group: e.weight for e in vert.groups}
            if any(g in row for g in hand_groups):
                skipped_hand += 1
                continue
            M = sum(row.get(gi[name], 0.0) for name in gi)
            if M <= 0.0:
                no_mass += 1
                continue
            w_up = M * s_arm[i]
            w_sh = M * (1.0 - s_arm[i]) * s_cap[i]
            w_ch = M * (1.0 - s_arm[i]) * (1.0 - s_cap[i])
            authored = {up: w_up, sh: w_sh, "Chest": w_ch, "UpperChest": 0.0}
            # feather into the existing row at the region's edge
            f = float(feather[i])
            final = {}
            for name in gi:
                old = row.get(gi[name], 0.0)
                final[name] = f * authored.get(name, 0.0) + (1.0 - f) * old
            # Chest/UpperChest: if the row had no Chest group, put the chest share on UpperChest if present
            if "Chest" not in gi and "UpperChest" in gi:
                final["UpperChest"] = final.get("UpperChest", 0.0) + f * w_ch
            touched += 1
            if any(abs(final[name] - row.get(gi[name], 0.0)) > 1e-9 for name in final):
                changed += 1
            for name, w in final.items():
                g = groups[name]
                if w > WEIGHT_FLOOR:
                    g.add([int(i)], float(w), "REPLACE")
                else:
                    g.remove([int(i)])
            hist["u"].append(float(u[i]))
            hist["v"].append(float(v[i]))
            hist["arm_share"].append(float(s_arm[i]))
        report["sides"][side] = {
            "humeral_centre_mm": [round(float(x) * scale_mm, 3) for x in c],
            "radius_mm": round(r * scale_mm, 3),
            "arm_axis": [round(float(x), 6) for x in a],
            "region_vertices": int(region.sum()), "rows_touched": touched, "rows_changed": changed,
            "skipped_hand_rows": skipped_hand, "rows_without_governed_mass": no_mass,
            "u_p05_p50_p95": [round(float(x), 3) for x in np.percentile(hist["u"], [5, 50, 95])] if hist["u"] else None,
            "v_p05_p50_p95": [round(float(x), 3) for x in np.percentile(hist["v"], [5, 50, 95])] if hist["v"] else None,
            "arm_share_mean": round(float(np.mean(hist["arm_share"])), 4) if hist["arm_share"] else None,
        }

    mesh.update()
    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
             "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    unchanged = {"materials": before["materials"] == after["materials"], "meshes": {}, "bones_changed": [],
                 "rows_changed": 0, "rows_not_summing_to_one": 0, "hand_rows_changed": 0,
                 "rows_changed_outside_regions": 0}
    for name, dgs in before["meshes"].items():
        diff = [k for k, val in dgs.items() if after["meshes"].get(name, {}).get(k) != val]
        unchanged["meshes"][name] = "identical" if not diff else diff
        if diff:
            report["refusals"].append("mesh %s changed in %s" % (name, diff))
    for name, dgs in before["bones"].items():
        if float(np.abs(after["bones"][name]["matrix_local"] - dgs["matrix_local"]).max()) > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(name)
    if unchanged["bones_changed"]:
        report["refusals"].append("bones changed: %s" % unchanged["bones_changed"])
    gname = {g.index: g.name for g in body.vertex_groups}
    hand_words = ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")
    for i, row_b in before["rows"].items():
        row_a = after["rows"][i]
        if row_a != row_b:
            unchanged["rows_changed"] += 1
            if any(any(w in g for w in hand_words) for g in row_b):
                unchanged["hand_rows_changed"] += 1
        if abs(sum(row_a.values()) - 1.0) > 1e-6 and row_a:
            unchanged["rows_not_summing_to_one"] += 1
    if unchanged["hand_rows_changed"]:
        report["refusals"].append("%d hand rows changed" % unchanged["hand_rows_changed"])
    if unchanged["rows_not_summing_to_one"]:
        report["refusals"].append("%d rows stopped summing to one" % unchanged["rows_not_summing_to_one"])
    report["unchanged"] = unchanged
    provenance, unmeasured = shoulder.parent_provenance(subject)
    report["joint_provenance"] = provenance
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured)

    # the garments follow the skin they sit on
    report["garments"] = {}
    for ob in [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Beeruz_Arm")]:
        for g in body.vertex_groups:
            if g.name not in ob.vertex_groups:
                ob.vertex_groups.new(name=g.name)
        bpy.context.view_layer.objects.active = ob
        for other in bpy.data.objects:
            other.select_set(other is ob)
        mod = ob.modifiers.new("skin_weights", "DATA_TRANSFER")
        mod.object = body
        mod.use_vert_data = True
        mod.data_types_verts = {"VGROUP_WEIGHTS"}
        mod.vert_mapping = "POLYINTERP_NEAREST"
        mod.layers_vgroup_select_src = "ALL"
        mod.layers_vgroup_select_dst = "NAME"
        mod.mix_mode = "REPLACE"
        bpy.ops.object.modifier_apply(modifier=mod.name)
        report["garments"][ob.name] = "weights transferred from the body, nearest face interpolated"

    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "deltoid_weights.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "sides": report["sides"], "unchanged": unchanged, "parameters": P,
               "joint_provenance": provenance}))
    (out_dir / "deltoid_weights.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline="\n")
    print(json.dumps({"sides": report["sides"], "unchanged": unchanged}, indent=1, sort_keys=True, default=float))
    print("<<<DELTOID_WEIGHTS_OK>>>")


if __name__ == "__main__":
    main()
