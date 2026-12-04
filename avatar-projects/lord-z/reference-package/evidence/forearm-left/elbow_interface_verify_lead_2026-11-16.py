"""Lead verification of Codex's three z4m elbow sections (builds/_audit/codex-z4m-elbow-interface-20261116/sections.json) by a separately written method.
Read-only: archived arrays of the unchanged z4m candidate; no application.  Run with python -B from the coordinating checkout.
Method here (differs from Codex's edge-crossing walk): every triangle is cut by the plane into a segment; segments are chained by matching end points; the loop that encloses
the joint axis is kept; perimeter = sum of segment lengths; width and depth = extents along the principal axes of the loop in the plane."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("C:/Projects/vrchat-avatar-factory")
DIAG = ROOT / "builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m"
CODEX = ROOT / "builds/_audit/codex-z4m-elbow-interface-20261116"
Z4M = "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


codex = json.loads((CODEX / "sections.json").read_text(encoding="utf-8"))
out = {"codex_files": {"sections.json": sha(CODEX / "sections.json"), "measure_elbow.py": sha(CODEX / "measure_elbow.py")}, "checks": {}}
# 1. identity: every input hash Codex recorded is what is on disk now, and the candidate is the unchanged z4m
now = {p: sha(p) for p in codex["inputs_sha256"]}
out["checks"]["input_hashes_match_disk"] = now == codex["inputs_sha256"]
out["checks"]["candidate_is_z4m"] = codex["candidate_sha256"] == Z4M and sha(DIAG / "z4m_COPY_DIAGNOSTIC.blend") == Z4M
pkg = json.loads(Path("avatar-projects/lord-z/reference-package/forearm-left.json").read_text(encoding="utf-8"))
out["checks"]["package_candidate_is_z4m"] = pkg["candidate"]["sha256"] == Z4M
survey = json.loads((DIAG / "lineage_survey.json").read_text(encoding="utf-8-sig"))["z4m"]
elbow = np.array(survey["joints_m"]["LeftLowerArm"], float)
hand = np.array(survey["joints_m"]["LeftHand"], float)
axis = (hand - elbow) / np.linalg.norm(hand - elbow)
out["joint"] = {"elbow_m": elbow.tolist(), "wrist_m": hand.tolist(), "span_mm": round(float(np.linalg.norm(hand - elbow) * 1000), 2),
                "upper_arm_joint_m": survey["joints_m"].get("LeftUpperArm") or survey["joints_m"].get("LeftArm")}
out["checks"]["origin_and_axis_match_codex"] = bool(np.allclose(elbow, codex["origin_m"]) and np.allclose(axis, codex["axis_towards_wrist"]))
recorded = next(m["value_mm"] for m in pkg["dimensions"]["measurements"] if m["name"] == "elbow_to_wrist_length")
out["checks"]["span_matches_package_elbow_to_wrist_length"] = abs(out["joint"]["span_mm"] - recorded) < 0.2
d = np.load(DIAG / "arr_z4m.npz")
V, T = d["rest"].astype(float), d["tri"].astype(np.int64)


def section(offset_mm):
    o = elbow + axis * offset_mm / 1000.0
    s = (V - o) @ axis
    tri_s = s[T]
    cut = (tri_s.min(1) < 0) & (tri_s.max(1) > 0)
    segs = []
    for t, ts in zip(T[cut], tri_s[cut]):
        pts = []
        for i in range(3):
            a, b = i, (i + 1) % 3
            if ts[a] * ts[b] < 0:
                pts.append(V[t[a]] + (V[t[b]] - V[t[a]]) * (ts[a] / (ts[a] - ts[b])))
        if len(pts) == 2:
            segs.append((pts[0], pts[1]))
    key = lambda p: tuple(np.round(p * 1e6).astype(np.int64))  # noqa: E731
    adj = {}
    for a, b in segs:
        ka, kb = key(a), key(b)
        if ka == kb:
            continue
        adj.setdefault(ka, set()).add(kb)
        adj.setdefault(kb, set()).add(ka)
    seen, loops = set(), []
    for start in adj:
        if start in seen:
            continue
        comp, stack = [], [start]
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            comp.append(k)
            stack += list(adj[k] - seen)
        loops.append(comp)
    best = None
    for comp in loops:
        if any(len(adj[k]) != 2 for k in comp):
            continue                                         # open or branching: not a closed section
        order, prev, cur = [], None, comp[0]
        while cur not in order:
            order.append(cur)
            nxt = [k for k in adj[cur] if k != prev]
            prev, cur = cur, nxt[0]
        P = np.array(order, float) / 1e6
        rel = P - o
        rel -= np.outer(rel @ axis, axis)
        ang = np.unwrap(np.arctan2(rel @ np.cross(axis, [0, 1.0, 0]), rel @ np.cross(axis, np.cross(axis, [0, 1.0, 0]))))
        wind = abs((ang[-1] - ang[0]) / (2 * np.pi))
        if wind > 0.8 and (best is None or np.abs(rel).max() < best[2]):
            best = (P, len(order), float(np.abs(rel).max()))
    P = best[0]
    per = float(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum() * 1000)
    c = P - P.mean(0)
    c -= np.outer(c @ axis, axis)
    w, v = np.linalg.eigh(c.T @ c)
    ext = np.ptp(c @ v[:, [2, 1]], axis=0) * 1000
    return {"offset_mm_towards_wrist": offset_mm, "points": best[1], "width_mm": round(float(ext[0]), 2), "depth_mm": round(float(ext[1]), 2), "perimeter_mm": round(per, 2),
            "side": "upper-arm side of the joint" if offset_mm < 0 else ("at the joint" if offset_mm == 0 else "forearm side of the joint")}


rows, worst = [], 0.0
for st in codex["stations"]:
    mine = section(st["offset_mm_towards_wrist"])
    diff = {k: round(mine[k] - st["closed_contour"][k], 3) for k in ("width_mm", "depth_mm", "perimeter_mm")}
    worst = max(worst, max(abs(x) for x in diff.values()))
    rows.append({"lead": mine, "codex": st["closed_contour"], "lead_minus_codex_mm": diff, "points_equal": mine["points"] == st["closed_contour"]["unique_hits"]})
out["stations"] = rows
out["checks"]["three_sections_agree_within_0.2_mm"] = worst <= 0.2
out["worst_difference_mm"] = round(worst, 3)
out["checks"]["sections_span_both_sides_of_the_joint"] = [r["lead"]["offset_mm_towards_wrist"] for r in rows] == [-10, 0, 10]
old = {i["name"]: i for i in pkg["dimensions"]["interfaces"]}["elbow"]["values"]
out["checks"]["joint_section_matches_the_package_value"] = abs(rows[1]["lead"]["width_mm"] - old["width_mm"]) < 0.2 and abs(rows[1]["lead"]["perimeter_mm"] - old["girth_mm"]) < 0.2
out["all_checks_pass"] = all(v is True for v in out["checks"].values())
print(json.dumps(out, indent=1))
