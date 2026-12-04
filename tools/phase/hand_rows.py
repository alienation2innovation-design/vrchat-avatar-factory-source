"""Prepare the exact weight rows of a scoped hand repair from a candidate's component snapshot (pure numpy; nothing is written to a blend).

    python -m tools.phase.hand_rows <product> <candidate sha256> <out.json> [--zones end[,root]] [--side Left]

For each hand: establish digit membership from rest geometry and connectivity (tools/phase/finger_ownership.establish_membership -- it refuses when uncertain), compare it with the bone that carries each
vertex today (ownership_check), and for the WRONG-OWNER vertices in the requested zones compute the row the hand-weight step would have written had it known whose finger the vertex is on
(tools/phase/hand_weights.apply with `membership` and `rows`).  The output (af-hand-rows/1) is what a declared-rows weight job carries: {object, rows{vertex id: {group: weight}}}, with the membership
certainty, the before rows and the check, so the job can be reviewed before any writer runs.  A vertex whose membership is undetermined is never given a row."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from tools.phase import component_digest as CD
from tools.phase import component_membership as CM
from tools.phase import finger_ownership as FO
from tools.phase import hand_weights as HW

SCHEMA = "af-hand-rows/1"


def bone_ends(snapshot, armature=None):
    """{bone: (head, tail)} in armature space from the snapshot's rest matrices (row-major 4x4, +Y along the bone)."""
    rig = snapshot["rig"]
    arm = rig[armature] if armature else next(iter(rig.values()))
    out = {}
    for name, b in arm["bones"].items():
        m = np.array(b["matrix_local"], float).reshape(4, 4)
        head = m[:3, 3]
        out[name] = (head, head + m[:3, 1] * float(b["length"]))
    return out


def labels_of(o):
    """Per vertex the finger_ownership label of its dominant group (None when unweighted)."""
    w = np.asarray(o["weights"], np.float32)
    dom = w.argmax(axis=1)
    return [FO.label(o["groups"][int(g)]) if w[i, g] > 0 else None for i, g in enumerate(dom)]


def prepare(snapshot, pin, body, parts, zones=("end",), sides=("Left", "Right")):
    """parts: {"Left": component id, "Right": component id}.  Returns the af-hand-rows/1 document."""
    o = snapshot["objects"][body]
    be = bone_ends(snapshot)
    edges = [tuple(int(x) for x in e) for e in np.asarray(o["edges"]).reshape(-1, 2)]
    labels = labels_of(o)
    W = np.asarray(o["weights"], np.float64)
    names = list(o["groups"])
    n = W.shape[0]
    doc = {"schema": SCHEMA, "candidate_sha256": (snapshot.get("blend") or {}).get("sha256"), "object": body, "zones": list(zones), "sides": {}, "rows": {}, "before": {}}
    for side in sides:
        ids = pin["objects"][body]["components"][parts[side]]
        try:
            mem = FO.establish_membership(o["verts"], edges, be, side, ids)
        except FO.MembershipRefused as exc:
            doc["sides"][side] = {"refused": str(exc)}
            continue
        chk = FO.ownership_check(labels, mem)
        wrong = [x for x in chk["wrong_owner"] if x["zone"] in zones]
        target = sorted(x["vertex"] for x in wrong)
        pov = [set() for _ in range(n)]
        for v in ids:
            pov[v] = {"hand-left" if side == "Left" else "hand-right"}
        new, rep = HW.apply(o["verts"], None, pov, names, be, W, membership={side: mem}, rows=target) if target else (W, {"sides": {}})
        for v in target:
            doc["rows"][str(v)] = {names[j]: round(float(new[v, j]), 6) for j in np.nonzero(new[v] > 1e-6)[0]}
            doc["before"][str(v)] = {names[j]: round(float(W[v, j]), 6) for j in np.nonzero(W[v] > 1e-6)[0]}
        doc["sides"][side] = {"component": parts[side], "hand_vertices": len(ids), "membership": {k: mem[k] for k in ("pieces", "roots", "certainty", "undetermined", "loose")},
                              "web_vertices": mem["zone"].count("web"), "check": {k: chk[k] for k in ("inspected", "roots_inspected", "complete", "problems", "wrong_owner_count")},
                              "wrong_owner": chk["wrong_owner"], "rows_prepared": target, "wrong_owner_not_in_requested_zones": sorted(x["vertex"] for x in chk["wrong_owner"] if x["zone"] not in zones)}
    return doc


def main(argv):
    product, sha, out = argv[0], argv[1], Path(argv[2])
    zones = ("end",)
    sides = ("Left", "Right")
    if "--zones" in argv:
        zones = tuple(argv[argv.index("--zones") + 1].split(","))
    if "--side" in argv:
        sides = (argv[argv.index("--side") + 1],)
    repo = Path(__file__).resolve().parents[2]
    snap = CD.load(repo / "builds" / "_avatar" / "_component-snapshots" / sha)
    pin = CM.for_snapshot(repo, product, snap)
    if pin is None:
        raise SystemExit("REFUSED: candidate %s has no pinned component membership" % sha[:12])
    doc = prepare(snap, pin, "Lord_Z_Base_Body", {"Left": "hand_left", "Right": "hand_right"}, zones, sides)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({s: {k: v.get(k) for k in ("refused", "rows_prepared", "wrong_owner_not_in_requested_zones")} for s, v in doc["sides"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
