"""Re-smooth the UpperArm/LowerArm split around the corrected elbow -- and
nothing else.

Replay R1 (2026-09-26). The elbow joint placement (`lord_z_arm_joint_correction`,
Gary-kept) left the split between the two arm bones ROUGH from one vertex to
the next: the mean 1-ring deviation of the LowerArm fraction is 0.076 on
candidate 16e0b1eb against 0.015 on the Sept 8 body, and every face that newly
flips at flex 90/120 contains one of those outlier vertices
(builds/_work/lord-z-replay-r1/diagnosis-16e0b1eb/findings.json, defect 3).
That is a WEIGHTING defect: the joint is where Gary kept it and no vertex moves.

What this stage does, per side:

  * scope: vertices whose UpperArm + LowerArm mass exceeds `--mass-min`
    within `--band-mm` of the elbow along the shoulder->wrist chord;
  * the fraction f = LowerArm / (UpperArm + LowerArm) is Laplacian-smoothed
    over the mesh edges (neighbours outside the scope hold their values), and
    each `--bin-mm` station bin is then shifted back to its ORIGINAL mean, so
    the smoothing removes vertex-to-vertex noise without moving the blend;
    repeated until the mean 1-ring deviation reaches `--target`;
  * the pair mass (UpperArm + LowerArm) is re-split, not re-scaled: it is
    preserved to float32 precision, and the measured change is REPORTED (it is
    not byte-identical -- s(1-f) + s f is rounded on storage).

It REFUSES unless every coordinate and every (vertex, group) weight OUTSIDE the
permitted pairs -- that side's UpperArm and LowerArm on that side's scope
vertices, and nothing else -- is byte-identical, and the pair mass and row sum
of every scope vertex moved by no more than 1e-5.

    blender -b --python blender_scripts/authoring/arm/elbow_weight_smooth.py -- \
        --subject <rigged.blend> --out <dir> [--band-mm 45 --mass-min 0.3 \
        --bin-mm 5 --target 0.03 --alpha 0.5]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-elbow-weight-smooth/1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ring_deviation(f, members, nbrs):
    """Mean |f_v - mean(f of v's neighbours)| over `members` (index array)."""
    dev = []
    for v in members:
        n = nbrs[v]
        if len(n):
            dev.append(abs(f[v] - float(np.mean(f[n]))))
    return float(np.mean(dev)) if dev else 0.0


def smooth_fraction(f, members, nbrs, bins, alpha=0.5, target=0.03, max_rounds=200):
    """Jacobi smoothing of f on `members`, each bin re-centred to its original
    mean after every round. `nbrs[v]` lists neighbours with a defined f.
    Returns (new f, rounds, deviation before, deviation after, worst bin shift)."""
    f = np.asarray(f, dtype=np.float64).copy()
    orig = f.copy()
    members = np.asarray(members, dtype=np.int64)
    before = ring_deviation(f, members, nbrs)
    labels = {b: members[bins == b] for b in np.unique(bins)}
    rounds = 0
    while rounds < max_rounds and ring_deviation(f, members, nbrs) > target:
        new = f.copy()
        for v in members:
            n = nbrs[v]
            if len(n):
                new[v] = (1.0 - alpha) * f[v] + alpha * float(np.mean(f[n]))
        for idx in labels.values():
            new[idx] += float(orig[idx].mean() - new[idx].mean())
        f = np.clip(new, 0.0, 1.0)
        rounds += 1
    worst = max((abs(float(f[idx].mean() - orig[idx].mean())) for idx in labels.values()), default=0.0)
    return f, rounds, before, ring_deviation(f, members, nbrs), worst


def monotone_profile(rel, f, bin_m):
    """F(station): the per-bin mean fraction, made monotone non-decreasing by
    pool-adjacent-violators (LowerArm grows distally), linearly interpolated
    between bin centres and held flat beyond the outer bins."""
    rel = np.asarray(rel, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    bins = np.floor(rel / bin_m).astype(np.int64)
    keys = np.unique(bins)
    centres = np.array([(k + 0.5) * bin_m for k in keys])
    means = [float(f[bins == k].mean()) for k in keys]
    weights = [int((bins == k).sum()) for k in keys]
    blocks = [[m, w, 1] for m, w in zip(means, weights)]
    merged = []
    for b in blocks:
        merged.append(b)
        while len(merged) > 1 and merged[-2][0] > merged[-1][0]:
            m2, w2, n2 = merged.pop()
            m1, w1, n1 = merged.pop()
            merged.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    iso = []
    for m, _w, n in merged:
        iso += [m] * n
    return np.interp(rel, centres, np.asarray(iso)), centres, np.asarray(means), np.asarray(iso)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _digests(me, permitted):
    """Coordinates, and every (vertex, group) weight NOT in `permitted` -- a set
    of exact (vertex index, group index) pairs the stage may change."""
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    h = hashlib.sha256()
    sums = np.zeros(len(me.vertices))
    for v in me.vertices:
        for g in v.groups:
            sums[v.index] += g.weight
            if (v.index, g.group) in permitted:
                continue
            h.update(np.array([v.index, g.group], dtype=np.int64).tobytes())
            h.update(np.array([g.weight], dtype=np.float32).tobytes())
    return {"coordinates": hashlib.sha256(co.tobytes()).hexdigest(), "weights_outside_permitted_pairs": h.hexdigest()}, sums


def main() -> int:
    import bpy
    a = _args()
    subject, out = Path(a["subject"]).resolve(), Path(a["out"]).resolve()
    band = float(a.get("band_mm", 45.0)) / 1000.0
    mass_min = float(a.get("mass_min", 0.3))
    bin_m = float(a.get("bin_mm", 5.0)) / 1000.0
    target = float(a.get("target", 0.03))
    alpha = float(a.get("alpha", 0.5))
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    me = body.data
    M = np.array(body.matrix_world)
    co = np.array([M[:3, :3] @ np.array(v.co) + M[:3, 3] for v in me.vertices])
    R = np.array(rig.matrix_world)
    head = {b.name: R[:3, :3] @ np.array(b.head_local) + R[:3, 3] for b in rig.data.bones}
    nb = [[] for _ in range(len(me.vertices))]
    for e in me.edges:
        i, j = e.vertices
        nb[i].append(j)
        nb[j].append(i)
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "parameters": {"band_mm": band * 1000, "mass_min": mass_min, "bin_mm": bin_m * 1000,
                             "target": target, "alpha": alpha,
                             "mode": a.get("mode", "laplacian"),
                             "bin_tolerance": float(a.get("bin_tolerance", 0.02))},
              "sides": {}, "refusals": []}
    scope_all, permitted = set(), set()
    plan = []
    for side in ("Left", "Right"):
        ua, la = body.vertex_groups.get(side + "UpperArm"), body.vertex_groups.get(side + "LowerArm")
        if ua is None or la is None or side + "Hand" not in head:
            report["refusals"].append("%s arm groups or bones are missing" % side)
            continue
        w_ua = np.zeros(len(me.vertices))
        w_la = np.zeros(len(me.vertices))
        for v in me.vertices:
            for g in v.groups:
                if g.group == ua.index:
                    w_ua[v.index] = g.weight
                elif g.group == la.index:
                    w_la[v.index] = g.weight
        mass = w_ua + w_la
        axis = head[side + "Hand"] - head[side + "UpperArm"]
        axis /= np.linalg.norm(axis)
        rel = (co - head[side + "LowerArm"]) @ axis
        members = np.where((mass > mass_min) & (np.abs(rel) <= band))[0]
        if len(members) == 0:
            report["refusals"].append("%s: no vertex in scope" % side)
            continue
        f = np.where(mass > 1e-9, w_la / np.maximum(mass, 1e-12), 0.0)
        nbrs = [np.array([j for j in nb[v] if mass[j] > 1e-9], dtype=np.int64) for v in range(len(me.vertices))]
        bins = np.floor(rel[members] / bin_m).astype(np.int64)
        if a.get("mode", "laplacian") == "station":
            # the blend as a monotone function of chord station, through the
            # measured bin means: the vertex-to-vertex noise goes, the profile stays
            F, centres, means, iso = monotone_profile(rel[members], f[members], bin_m)
            f2 = f.copy()
            f2[members] = np.clip(F, 0.0, 1.0)
            dev0 = ring_deviation(f, members, nbrs)
            dev1 = ring_deviation(f2, members, nbrs)
            rounds = 0
            worst = max(abs(float(f2[members][bins == k].mean() - f[members][bins == k].mean()))
                        for k in np.unique(bins))
            report.setdefault("profiles", {})[side] = {
                "bin_centre_mm": [round(c * 1000, 1) for c in centres],
                "bin_mean": [round(float(m), 4) for m in means], "monotone": [round(float(m), 4) for m in iso]}
        else:
            f2, rounds, dev0, dev1, worst = smooth_fraction(f, members, nbrs, bins, alpha, target)
        plan.append((ua, la, members, mass, f2))
        scope_all |= set(int(i) for i in members)
        permitted |= {(int(v), ua.index) for v in members} | {(int(v), la.index) for v in members}
        report["sides"][side] = {"scope_vertices": int(len(members)), "rounds": rounds,
                                 "ring_deviation_before": round(dev0, 5), "ring_deviation_after": round(dev1, 5),
                                 "worst_bin_mean_shift": round(worst, 6),
                                 "max_fraction_change": round(float(np.abs(f2[members] - f[members]).max()), 5)}
        # The deviation target is a PROXY: on this body the measured blend is
        # steep (up to 0.18 per 5 mm bin), so a pure noise removal plateaus
        # near 0.035-0.040 without widening the joint. It must improve and is
        # reported; the deformation itself is judged by the arm pose board.
        report["sides"][side]["target_reached"] = dev1 <= target
        if not dev1 < dev0:
            report["refusals"].append("%s: 1-ring deviation did not improve (%.4f -> %.4f)" % (side, dev0, dev1))
        if worst > float(a.get("bin_tolerance", 0.02)):
            report["refusals"].append("%s: a station bin's mean moved %.4f" % (side, worst))
    before, sums0 = _digests(me, permitted)
    for ua, la, members, mass, f2 in plan:
        for v in members:
            s, fv = float(mass[v]), float(f2[v])
            ua.add([int(v)], s * (1.0 - fv), "REPLACE")
            la.add([int(v)], s * fv, "REPLACE")
    me.update()
    after, sums1 = _digests(me, permitted)
    pair_change = 0.0
    for ua, la, members, mass, _f2 in plan:
        for v in members:
            now = sum(g.weight for g in me.vertices[int(v)].groups if g.group in (ua.index, la.index))
            pair_change = max(pair_change, abs(now - float(mass[v])))
    report["pair_mass_max_change"] = pair_change
    report["pair_mass_is"] = "preserved to float32 precision (measured above), not byte-identical"
    report["permitted_pairs"] = len(permitted)
    if pair_change > 1e-5:
        report["refusals"].append("a pair mass changed by %.2e" % pair_change)
    report["unchanged"] = {k: before[k] == after[k] for k in before}
    report["row_sum_max_change"] = float(np.abs(sums1 - sums0).max())
    for k, ok in report["unchanged"].items():
        if not ok:
            report["refusals"].append("%s changed" % k)
    if report["row_sum_max_change"] > 1e-5:
        report["refusals"].append("a row sum changed by %.2e" % report["row_sum_max_change"])
    if not report["refusals"]:
        blend = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            blend, stage="arm elbow_weight_smooth", extra={"report": str(out / "elbow_weight_smooth.json")}))
        report["output"] = {"path": blend.as_posix(), "sha256": _sha(blend)}
    (out / "elbow_weight_smooth.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sides": report["sides"], "refusals": report["refusals"]}))
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
