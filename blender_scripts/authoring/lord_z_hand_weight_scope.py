"""UNCOUPLE THE FINGERS AT THE WEBS: foreign-digit weight goes to the palm.

Gary (2026-09-15, item 7): run the hand certification sweeps; correct
measured full-fist claw-through or MCP deformation through SCOPED
WEIGHTS or correctives rather than redesigning the hands; preserve the
approved hand geometry.

WHAT WAS MEASURED (candidate 4.7, `lb_motion measure`, FINDINGS §21.6).
The approved hand4-a weights blend neighbouring digits across the
webs: 1,084 vertices carry 0.05 or more of a digit that is not their
own, up to 0.361 (a Right Index vertex at (-651.7, -51.9, 860.7) mm
carrying Index 0.381 / Middle 0.361), most of them Index-Middle (449)
and Thumb-Index (474). `no_cross_digit_weights` (limit 0.05) reads
0.361, and `integrity_pairs` names the consequence: at HALF curl of
the Index alone, six (Left) and seven (Right) face pairs of Index
cross Middle by 1.9 mm -- the web skin that carries 35 % of the other
finger is dragged after the curling finger into its neighbour. Same
numbers on the promoted master 7f33522a3c39; the arm work did not
touch a hand row.

WHAT THIS STAGE DOES. For every vertex whose dominant digit group is a
digit of one hand, every weight it carries in ANOTHER digit of the
same hand (all three joints) is moved into that hand's `{Side}Hand`
group. The vertex's own digit weights, its Hand weight, its sum and
its coordinates are untouched; no bone moves; nothing outside the two
hands changes. The web skin therefore follows the PALM where it used
to follow the other finger, and each finger's skin follows its own
bone. Scoped by measurement: a vertex with less than --threshold of
foreign digit mass is left alone.

WHAT IT DOES NOT CLAIM. Whether the uncoupled webs deform acceptably
is for the sweeps to say again (`worst_posed_edge_stretch`,
`worst_posed_spike_mm`, `curl_restores`, `no_digit_interpenetration`)
and for Gary to see; the z29 lane on the zyvrax paw found that moving
foreign weight to Hand scored WORSE there, which is why this is run
and measured rather than assumed.

    python -m tools.lb_qa lord_z_hand_weight_scope -- --subject <rigged.blend> --out <dir>
        [--threshold 0.05] [--mesh Beeruz_Body] [--armature Beeruz_Armature]
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_hand_weight_scope")

from blender_scripts.authoring import lord_z_arm_joint_correction as joint  # noqa: E402
from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder  # noqa: E402

SCHEMA = "af-hand-weight-scope/1"
STAGE = "lord_z_hand_weight_scope"
NEWLINE = chr(10)
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
SIDES = ("Left", "Right")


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


def digit_of(group_name):
    for side in SIDES:
        if group_name.startswith(side):
            rest = group_name[len(side):]
            for d in DIGITS:
                if rest.startswith(d):
                    return side, d
    return None


def main():
    a = _args()
    for k in ("subject", "out"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    subject = Path(a["subject"]).resolve()
    out_dir = Path(a["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    threshold = float(a.get("threshold", 0.05))
    subject_sha = sha256_of(subject)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(a.get("mesh", "Beeruz_Body"))
    arm = bpy.data.objects.get(a.get("armature", "Beeruz_Armature"))
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    group_index = {g.name: g.index for g in body.vertex_groups}
    group_name = {g.index: g.name for g in body.vertex_groups}
    hand_group = {side: body.vertex_groups.get(side + "Hand") for side in SIDES}
    for side in SIDES:
        if hand_group[side] is None:
            _refuse("no %sHand vertex group" % side)

    moved_pairs = Counter()
    per_vertex = []
    worst_before, worst_after = 0.0, 0.0
    rows_changed = 0
    for v in body.data.vertices:
        mass = defaultdict(float)
        for e in v.groups:
            r = digit_of(group_name[e.group])
            if r and e.weight > 0.0:
                mass[r] += e.weight
        if not mass:
            continue
        owner = max(mass, key=mass.get)
        side = owner[0]
        foreign = {k: w for k, w in mass.items() if k != owner and k[0] == side}
        if not foreign:
            continue
        worst_before = max(worst_before, max(foreign.values()))
        if max(foreign.values()) < threshold:
            continue
        # every weight of every foreign digit's joints -> the hand
        transfer = 0.0
        for e in list(v.groups):
            r = digit_of(group_name[e.group])
            if r and r != owner and r[0] == side and e.weight > 0.0:
                transfer += e.weight
                body.vertex_groups[e.group].remove([v.index])
        if transfer > 0.0:
            current = 0.0
            for e in v.groups:
                if e.group == hand_group[side].index:
                    current = e.weight
            hand_group[side].add([v.index], current + transfer, "REPLACE")
            rows_changed += 1
            for k, w in foreign.items():
                moved_pairs["%s %s<-%s" % (side, owner[1], k[1])] += 1
            per_vertex.append({"vertex": int(v.index), "owner": "%s%s" % owner,
                               "moved_to_hand": round(transfer, 6),
                               "at_mm": [round(float(c) * scale_mm, 1) for c in (body.matrix_world @ v.co)]})
    # the state after, measured the same way
    for v in body.data.vertices:
        mass = defaultdict(float)
        for e in v.groups:
            r = digit_of(group_name[e.group])
            if r and e.weight > 0.0:
                mass[r] += e.weight
        if not mass:
            continue
        owner = max(mass, key=mass.get)
        foreign = [w for k, w in mass.items() if k != owner and k[0] == owner[0]]
        if foreign:
            worst_after = max(worst_after, max(foreign))

    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(), "bones": joint.bone_snapshot(arm),
             "rows": joint.weight_rows(body)}
    unchanged = {"meshes": {}, "bones_changed": [], "rows_changed": 0, "rows_changed_outside_hands": 0,
                 "weight_sums_changed": 0}
    refusals = []
    for mname, dgs in before["meshes"].items():
        diff = [k for k, val in dgs.items() if after["meshes"].get(mname, {}).get(k) != val]
        unchanged["meshes"][mname] = "identical" if not diff else diff
        if diff:
            refusals.append("mesh %s changed in %s" % (mname, diff))
    for bname, dgs in before["bones"].items():
        if float(np.abs(after["bones"][bname]["matrix_local"] - dgs["matrix_local"]).max()) > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(bname)
    changed_set = {row["vertex"] for row in per_vertex}
    for i, r in before["rows"].items():
        if after["rows"][i] != r:
            unchanged["rows_changed"] += 1
            if i not in changed_set:
                unchanged["rows_changed_outside_hands"] += 1
            if abs(sum(after["rows"][i].values()) - sum(r.values())) > 1e-6:
                unchanged["weight_sums_changed"] += 1
    if unchanged["bones_changed"] or unchanged["rows_changed_outside_hands"] or unchanged["weight_sums_changed"] \
            or before["materials"] != after["materials"]:
        refusals.append("something outside the scoped rows changed: %s" % unchanged)
    if worst_after >= threshold:
        refusals.append("a foreign digit weight of %.4f remains (threshold %.3f)" % (worst_after, threshold))

    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "parameters": {"threshold": threshold},
              "vertices_rescoped": rows_changed, "pairs": dict(moved_pairs),
              "worst_foreign_digit_weight_before": round(worst_before, 6),
              "worst_foreign_digit_weight_after": round(worst_after, 6),
              "examples": sorted(per_vertex, key=lambda r: -r["moved_to_hand"])[:12],
              "unchanged": unchanged, "refusals": refusals}
    provenance, unmeasured = shoulder.parent_provenance(subject)
    report["joint_provenance"] = provenance
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured - set(provenance))
    citation = shoulder.parent_citation(subject)
    if citation:
        report["joint_provenance_citation"] = citation
    out_dir.mkdir(parents=True, exist_ok=True)
    if refusals:
        (out_dir / "hand_weight_scope.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
        _refuse("; ".join(refusals))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "vertices_rescoped": rows_changed, "pairs": dict(moved_pairs),
               "worst_foreign_digit_weight_after": round(worst_after, 6),
               "unchanged": unchanged, "joint_provenance": provenance}))
    (out_dir / "hand_weight_scope.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    print(json.dumps({k: report[k] for k in ("vertices_rescoped", "pairs", "worst_foreign_digit_weight_before",
                                              "worst_foreign_digit_weight_after", "unchanged")}, indent=1, default=float))
    print("<<<HAND_WEIGHT_SCOPE_OK>>>")


if __name__ == "__main__":
    main()
