"""Did anything move that had no business moving?

    blender --background --python region_freeze.py -- <before.blend> <after.blend>

WHY THIS EXISTS. Zyvrax's arms, hands, torso and head are ONE mesh object, so a
whole-object hash proves nothing about what moved, and a per-object check passes
trivially for the head because the eyes, teeth and tongue are separate objects.
Nothing verified the torso inside `Beeruz_Body` until this script.

IT CARRIES TWO TESTS, AND THE FIRST ONE ALONE CONVICTS THE INNOCENT.

  by DOMINANT weight -- a vertex is "frozen" if its heaviest group is not a
  bone the edit moved. This is the intuitive test and it is NOT sufficient
  evidence of a defect. Run against a legitimate shoulder narrowing it accused
  1,640 vertices across chest, hips, spine and both legs, none within 100 mm of
  a shoulder joint. Read literally that says the torso was reshaped. It was not.

  by ANY nonzero weight -- a vertex may move if it carries any weight at all on
  a bone the edit moved, because linear blend skinning gives every nonzero
  weight a real say in the result. A vertex that is 60% `chest` and 40%
  `Shoulder` is "frozen" by dominance and still moves correctly when the
  shoulder joint is pulled inward.

`UNEXPLAINED` -- moved with zero weight on every moved bone -- is the number
that means something. It has no skinning path to the change. On the
`z-blender-1` candidate: 9,585 moved, 9,585 explained, 0 unexplained.

The dominant-weight breakdown is still reported, because WHERE the movement
lands is worth seeing even when it is legitimate.
"""
import json
import sys
from pathlib import Path

import bpy

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring import identity_subject  # noqa: E402

#: Whose freeze is being verified. Overridable with `--avatar`.
AVATAR_ID = identity_subject.AVATAR_ID

#: Bone-name fragments an arm/shoulder/hand edit is expected to move. Override
#: with --moved for a different edit; the default covers the Zyvrax arm work.
DEFAULT_MOVED = ("shoulder", "upperarm", "lowerarm", "hand", "thumb", "index",
                 "middle", "little", "ring", "clavicle")
MOVE_EPS_MM = 0.01


def _argv():
    if "--" not in sys.argv:
        raise SystemExit("usage: ... -- <before.blend> <after.blend> "
                         "[--moved tok,tok,...]")
    rest = sys.argv[sys.argv.index("--") + 1:]
    moved = DEFAULT_MOVED
    if "--moved" in rest:
        i = rest.index("--moved")
        moved = tuple(t.strip().lower() for t in rest[i + 1].split(",") if t.strip())
        rest = rest[:i] + rest[i + 2:]
    if len(rest) < 2:
        raise SystemExit("need <before.blend> <after.blend>")
    return rest[0], rest[1], moved


def _read(path, moved_tokens, avatar_id=None):
    """Every mesh object, and -- new -- WHO this file is.

    THE MESH LOOP IS DELIBERATELY NOT NARROWED. Selecting only the body
    mesh here would break the check rather than sharpen it: the eyes,
    teeth and tongue are separate objects, this script exists because a
    per-object hash passes trivially for the head, and a vertex that
    moved in `Beeruz_Tongue` is exactly the kind of thing it is for.
    Identity here is PROVENANCE, not a filter, which is why it uses
    `identify` and never refuses.

    Returns `(objects, identity)`. The identity block goes into the
    report so the freeze evidence names its subject; it does not decide
    what gets compared.
    """
    bpy.ops.wm.open_mainfile(filepath=path)
    ident = identity_subject.identify(
        avatar_id or AVATAR_ID, repo_root=REPO_ROOT)
    identity_block = {
        "avatar_id": ident["avatar_id"],
        "ok": ident["ok"],
        "inspected": ident["inspected"],
        "digests": ident["digests"],
        "findings": identity_subject.carried_findings(ident),
    }
    out = {}
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        names = {g.index: g.name.lower() for g in ob.vertex_groups}
        rows = []
        for v in ob.data.vertices:
            dom, dw, touched = "", -1.0, 0.0
            for g in v.groups:
                n = names.get(g.group, "")
                if any(t in n for t in moved_tokens):
                    touched += g.weight
                if g.weight > dw:
                    dw, dom = g.weight, n
            rows.append((tuple(v.co), dom, touched))
        out[ob.name] = rows
    return out, identity_block


def main():
    before_path, after_path, moved_tokens = _argv()
    before, before_id = _read(before_path, moved_tokens)
    after, after_id = _read(after_path, moved_tokens)

    # A re-parent, a rename, an added or removed bone -- any of them
    # move this digest, and NONE of them moves a vertex, so the
    # unexplained count cannot see them. Reported beside the freeze
    # result rather than folded into it: adding a twist bone is
    # legitimate and must not read as a defect, but it must not be
    # invisible either.
    topology_changed = (
        before_id["digests"].get("skeleton_topology_digest")
        != after_id["digests"].get("skeleton_topology_digest"))

    report = {"before": before_path, "after": after_path,
              "moved_bone_tokens": list(moved_tokens),
              "move_threshold_mm": MOVE_EPS_MM,
              "identity": {"before": before_id, "after": after_id,
                           "same_character": (before_id["avatar_id"]
                                              == after_id["avatar_id"]
                                              and before_id["ok"]
                                              and after_id["ok"]),
                           "skeleton_topology_changed": topology_changed},
              "objects": {}}
    total_unexplained = 0

    for name, rows_a in before.items():
        rows_b = after.get(name)
        if rows_b is None:
            report["objects"][name] = {"error": "absent from the after file"}
            continue
        if len(rows_a) != len(rows_b):
            report["objects"][name] = {
                "error": f"vertex count changed {len(rows_a)} -> {len(rows_b)}"}
            continue

        moved_n = explained = 0
        worst_frozen, worst_grp, unexplained = 0.0, None, {}
        for (pa, dom, touched), (pb, _, _) in zip(rows_a, rows_b):
            d = sum((x - y) ** 2 for x, y in zip(pa, pb)) ** 0.5 * 1000.0
            if d <= MOVE_EPS_MM:
                continue
            moved_n += 1
            if touched > 0.0:
                explained += 1
            else:
                r = unexplained.setdefault(dom, {"n": 0, "worst_mm": 0.0})
                r["n"] += 1
                r["worst_mm"] = max(r["worst_mm"], round(d, 4))
            if not any(t in dom for t in moved_tokens) and d > worst_frozen:
                worst_frozen, worst_grp = d, dom

        n_unexp = sum(r["n"] for r in unexplained.values())
        total_unexplained += n_unexp
        report["objects"][name] = {
            "vertices": len(rows_a),
            "moved": moved_n,
            "explained_by_any_weight_on_a_moved_bone": explained,
            "UNEXPLAINED": n_unexp,
            "unexplained_by_dominant_group": unexplained,
            "worst_move_in_a_dominant_frozen_group_mm": round(worst_frozen, 6),
            "that_group": worst_grp,
        }

    # AN OBJECT THIS CHECK COULD NOT COMPARE MUST NOT LEAVE IT SAYING PASS.
    #
    # The loop above `continue`s on an absent object and on a vertex-count
    # change, so neither contributes to `total_unexplained` -- and the
    # verdict was then computed over the objects that DID compare. On
    # 2026-09-04 z11-hand-shell hit exactly that: it added 365 vertices to
    # Beeruz_Body, the only mesh it touched -- 28353 -> 28718 -- and the
    # error row this check wrote said so in as many words, while reporting
    #
    #     objects_compared 5, objects_skipped 1, verdict PASS
    #
    # A PASS over the five meshes that did not change, for a candidate
    # whose one changed mesh was never looked at. Any lane that ADDS
    # topology -- which the hand must, because a one-vertex fingertip
    # cannot be fixed by moving vertices -- gets a green that means
    # nothing.
    #
    # Missing evidence is not absence of a defect. The verdict is now
    # UNMEASURED whenever an object was skipped, and the skipped names
    # travel with it so a reader cannot miss which.
    skipped = sorted(n for n, row in report["objects"].items()
                     if isinstance(row, dict) and "error" in row)
    report["UNEXPLAINED_TOTAL"] = total_unexplained
    report["objects_compared"] = len(report["objects"]) - len(skipped)
    report["objects_skipped"] = skipped
    if skipped:
        report["verdict"] = "UNMEASURED"
        report["why"] = (
            "this check could not compare " + ", ".join(skipped)
            + " -- a vertex-count change or an absent object is not "
            "evidence of no movement, and a verdict computed over the "
            "objects that DID compare would be about the wrong meshes")
    else:
        report["verdict"] = "PASS" if total_unexplained == 0 else "FAIL"
    print("REGION_FREEZE_JSON_BEGIN")
    print(json.dumps(report, indent=2))
    print("REGION_FREEZE_JSON_END")
    # Exit code is NOT set from the verdict: this script reports, and the lane
    # or the Lead decides. A non-zero exit here would be read as "the probe
    # crashed", which is a different and much worse claim.


if __name__ == "__main__":
    main()
