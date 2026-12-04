"""no_webbing: a MEASURED zero-bridge result and a FAILING CONTROL.

Stage args: --blend <candidate.blend> --out-dir <dir> [--avatar lord-z]
            [--fraction 0.5]

The candidate is opened in memory and its own file is NEVER written (the
control is saved only as a SCRATCH copy under --out-dir). Two measurements go
through the real harness path (`deform.HandSkin.measure` ->
`sweep.analyse_hand_sweep` -> `Gate.evaluate`):

  baseline   the hand as built: bridge_faces 0 over N hand triangles.
  control    the same hand with ONE triangle added that bridges the
             Left Index and the Left Middle at mid-finger (a web). It
             is written to a SCRATCH blend under --out-dir; the
             candidate on disk is untouched.

The control's facts are written as a negative-controls.json block so
the certificate's `check_negative_controls` can demonstrate the gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bmesh  # noqa: E402
import bpy  # noqa: E402

from blender_scripts.authoring.hand.hr_probe import load  # noqa: E402
from factory.motion import sweep as sweep_mod  # noqa: E402
from factory.motion.gates import GATE_LIBRARY  # noqa: E402

CONTROL_TAG = "synthetic_webbed_index_middle"


def hands_facts(skin, anatomy):
    row = {"digit": "Index", "digits": ["Index", "Middle"]}
    row.update(skin.measure(at_rest=True))
    facts = sweep_mod.analyse_hand_sweep(
        [row], digits=anatomy.digits)
    return row, facts


def pick_web_triangle(skin, want):
    """Index vertex A, its Index neighbour B, and the Middle vertex C
    nearest A -- all near `want` of the way up their own digits."""
    def frac(i):
        key = skin.labels[i]
        start, direction, length = skin.digit_axis[key]
        return (skin.rest[i] - start).dot(direction) / length
    left_index = ("Left", "Index")
    left_middle = ("Left", "Middle")
    idx = [i for i in skin.hand_vertices if skin.labels[i] == left_index
           and abs(frac(i) - want) < 0.12]
    mid = [i for i in skin.hand_vertices if skin.labels[i] == left_middle
           and abs(frac(i) - want) < 0.12]
    best = None
    for a in idx:
        for c in mid:
            d = (skin.rest[a] - skin.rest[c]).length
            if best is None or d < best[0]:
                best = (d, a, c)
    d, a, c = best
    b = min((n for n in skin.neighbours[a]
             if skin.labels[n] == left_index and n != a),
            key=lambda n: (skin.rest[n] - skin.rest[c]).length)
    return a, b, c, d, frac(a), frac(c)


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--avatar", default="lord-z")
    ap.add_argument("--fraction", type=float, default=0.5)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    gate = GATE_LIBRARY["no_webbing"]
    _row, base = hands_facts(skin, anatomy)
    base_verdict = gate.evaluate({"hands": base})

    va, vb, vc, dist, fa, fc = pick_web_triangle(skin, a.fraction)
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bm.verts.ensure_lookup_table()
    face = bm.faces.new((bm.verts[va], bm.verts[vb], bm.verts[vc]))
    # a bmesh face has index -1 until the index table is refreshed; the new face is the last one, so the
    # recorded index is the real polygon index of the added web triangle in the saved scratch mesh
    bm.faces.index_update()
    face_index = face.index
    if face_index != len(bm.faces) - 1:
        raise SystemExit("webbing_control: the added web face is not the last face (index %d of %d)"
                         % (face_index, len(bm.faces)))
    bm.to_mesh(mesh.data)
    bm.free()
    mesh.data.update()
    scratch = out / "webbed_scratch.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(scratch), copy=True)
    from blender_scripts.authoring import stage_report as _stage_report
    _stage_report.write_stage_report(scratch, stage="hand webbing_control", extra={
        "script": "blender_scripts/authoring/hand/webbing_control.py",
        "kind": "synthetic_control", "approval": "NOT_A_CANDIDATE",
        "purpose": "negative control: one artificial web triangle added to a copy "
                   "to prove the no_webbing gate fires; never a deliverable",
        "source": {"path": str(a.blend), "sha256": _stage_report.sha256_of(a.blend)},
        "control_tag": CONTROL_TAG, "web_triangle_vertices": [va, vb, vc],
        "web_face_index": face_index})

    skin2 = type(skin)(anatomy, armature, mesh)
    _row2, webbed = hands_facts(skin2, anatomy)
    web_verdict = gate.evaluate({"hands": webbed})
    result = {
        "candidate": a.blend,
        "scratch_copy": str(scratch),
        "web_triangle": {"vertices": [va, vb, vc],
                         "face_index": face_index,
                         "owners": [skin2.labels[v] for v in (va, vb, vc)],
                         "fraction_a_index": round(fa, 4),
                         "fraction_c_middle": round(fc, 4),
                         "a_to_c_mm": round(dist * 1000, 3)},
        "definition": {
            "hand_triangle": "a loop triangle with >=1 vertex whose "
                             "dominant bone is a digit bone",
            "bridge": "a hand triangle whose vertices are owned by >=2 "
                      "different (side, digit) groups",
            "fraction": "rest projection along the digit axis from its "
                        "root bone head, over root-head-to-tip-tail "
                        "length; min over the face's vertices and "
                        "owners"},
        "baseline": {"hands": {k: base.get(k) for k in (
            "bridge_faces", "bridge_triangles_measured",
            "worst_bridge_signed_fraction")}, "gate": base_verdict},
        "control": {"hands": {k: webbed.get(k) for k in (
            "bridge_faces", "bridge_triangles_measured",
            "worst_bridge_signed_fraction")}, "gate": web_verdict},
    }
    (out / "webbing_control_result.json").write_text(
        json.dumps(result, indent=1, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    (out / "negative-controls.no_webbing.json").write_text(
        json.dumps({CONTROL_TAG: {"hands": {
            k: webbed[k] for k in webbed if k in (
                "bridge_faces", "bridge_triangles_measured",
                "worst_bridge_signed_fraction")}}},
            indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("<<<WEBBING>>>" + json.dumps(
        {"baseline": result["baseline"], "control": result["control"],
         "web_triangle": result["web_triangle"]}, default=str) + "<<<END>>>")


if __name__ == "__main__":
    main()
