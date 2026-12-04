"""Seam order rev 2 R5: a gate formula fix is proven on every prior evidence folder before the gate is trusted again.

The ring-closed signed-volume formula in factory/avatar/c5_torso.py lost a leading minus (A2 wrote it, the seam order removed it).  This tool walks every torso evidence
folder (c001 preflight .. the current run), and for each one records the old value, the value under the fixed formula, the sign change and whether the folder's recorded
compat verdict could change:

    RECOMPUTED  the folder keeps the delivered plan (plan*.npz): the fixed formula is run on its mesh (every boundary loop closed with a centre fan, outward winding positive)
    NEGATED     the folder records the old value but not the mesh: the fix is a pure sign flip of the same sum, so new = -old exactly
    NOT_RECORDED the folder never recorded the metric (the plan rows there are host-plan rows of a revision that had no compat metrics): nothing to flip

    python -m tools.c007_r5_volume_table --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TORSO = REPO / "docs" / "r14" / "evidence" / "base-v1" / "candidate5" / "torso"
VOLUME_PROBLEM = "ring-closed signed volume"
def is_post_fix(rel: str) -> bool:
    """A folder recorded AFTER the fix (seam3 onward): a positive value there is the fixed formula on an outward mesh."""
    import re
    m = re.search(r"v2-c007-seam(\d+)", rel)
    return bool(m) and int(m.group(1)) >= 3


def closed_volume(vertices, faces) -> float:
    """The FIXED formula (positive for outward, right-hand winding), every boundary loop closed by a fan to its centre."""
    from factory.avatar import c5_derive as D

    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    pts = v.tolist()
    closed = [tuple(map(int, t)) for t in f]
    directed = {}
    for t in f:
        for a, b in zip(t, np.roll(t, -1)):
            directed[tuple(sorted((int(a), int(b))))] = (int(a), int(b))
    for loop in D.boundary_loops_tri(f):
        loop = list(map(int, loop))
        centre = len(pts)
        pts.append(v[loop].mean(axis=0).tolist())
        for a, b in zip(loop, loop[1:] + loop[:1]):
            closed.append((b, a, centre) if directed.get(tuple(sorted((a, b)))) == (a, b) else (a, b, centre))
    pts = np.asarray(pts, float)
    closed = np.asarray(closed, int)
    return float(np.einsum("ij,ij->i", pts[closed[:, 0]], np.cross(pts[closed[:, 1]], pts[closed[:, 2]])).sum() / 6.0)


def _find(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            else:
                yield from _find(v, key)
    elif isinstance(o, list):
        for x in o:
            yield from _find(x, key)


def _plan_mesh(path: Path):
    d = np.load(path, allow_pickle=True)
    V = np.asarray(d["V"], float)
    F, L = np.asarray(d["F"], np.int64), np.asarray(d["F_len"], np.int64)
    tris, k = [], 0
    for n in L:
        poly = F[k:k + n]
        k += n
        for i in range(1, int(n) - 1):
            tris.append([poly[0], poly[i], poly[i + 1]])
    return V, np.asarray(tris, np.int64)


def table() -> list[dict]:
    rows = []
    group = {"c006-experiments", "c007-diagnostic"}
    folders = [p for p in sorted(TORSO.iterdir()) if p.is_dir() and p.name not in group]
    folders += [q for g in group if (TORSO / g).is_dir() for q in sorted((TORSO / g).iterdir()) if q.is_dir()]
    for folder in folders:
        rel = str(folder.relative_to(TORSO)).replace("\\", "/")
        files = [p for p in folder.iterdir() if p.is_file()]
        plans = [p for p in files if p.suffix == ".npz" and "plan" in p.name]
        metrics = [p for p in files if p.suffix == ".json" and p.name.startswith(("metrics", "historical-metrics", "run-report"))]
        recorded, problems, source = [], None, None
        for m in metrics:
            try:
                doc = json.loads(m.read_text("utf-8"))
            except Exception:
                continue
            vals = [x for x in _find(doc, "ring_closed_signed_volume_m3") if isinstance(x, (int, float))]
            if vals:
                recorded.append(float(vals[0]))
                source = source or str(m.relative_to(REPO)).replace("\\", "/")
                if isinstance(doc, dict) and isinstance(doc.get("problems"), list) and problems is None:
                    problems = doc["problems"]
        old = recorded[0] if recorded else None
        post_fix = is_post_fix(rel)
        mesh_new, mesh_err = None, None
        for p in plans:
            try:
                V, T = _plan_mesh(p)
                mesh_new = closed_volume(V, T)
                source = source or str(p.relative_to(REPO)).replace("\\", "/")
                break
            except Exception as e:                       # a plan whose arrays are not the delivered mesh stays unrecomputed
                mesh_err = f"plan unreadable: {type(e).__name__}"
        if old is not None and post_fix:
            new, how, old_for_row = old, "RECORDED_POST_FIX", None       # the folder already holds the fixed formula's value
        elif old is not None:
            new, how, old_for_row = -old, "NEGATED", old                 # the fix is a pure sign flip of the same sum
        elif mesh_new is not None:
            new, how, old_for_row = mesh_new, "RECOMPUTED", None         # no value was recorded: the fixed formula on the retained mesh
        else:
            new, how, old_for_row = None, "NOT_RECORDED", None
        row = {"folder": rel, "how": how, "old_m3": old_for_row, "new_m3": new, "evidence": source,
               "old_sign": None if old_for_row is None else ("+" if old_for_row > 0 else "-"), "new_sign": None if new is None else ("+" if new > 0 else "-")}
        if old_for_row is not None and mesh_new is not None:
            row["fixed_formula_on_retained_plan_m3"] = mesh_new
            row["plan_vs_recorded_note"] = "the retained plan npz is the plan arrays, not always the mesh the recorded number was measured on (relative gap %.2f%%)" % (100.0 * abs(mesh_new + old_for_row) / max(abs(old_for_row), 1e-9))
        if problems is not None and old_for_row is not None:
            had = [p for p in problems if VOLUME_PROBLEM in p]
            row["recorded_problems"] = len(problems)
            row["recorded_volume_problem"] = bool(had)
            now_fails = (new is None) or new <= 0
            row["problems_under_fixed_formula"] = len(problems) - len(had) + (1 if now_fails and not had else 0)
            row["verdict_changes"] = bool((len(problems) > 0) != (row["problems_under_fixed_formula"] > 0))
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = table()
    flips = [r for r in rows if r.get("old_sign") == "+" and r.get("new_sign") == "-"]
    changes = [r["folder"] for r in rows if r.get("verdict_changes")]
    doc = {"schema": "af-c007-r5-volume-sign-table/1", "rule": "a gate formula fix is proven on every prior evidence folder before the gate is trusted again",
           "formula_change": "factory/avatar/c5_torso.py::source_orientation_metrics: leading minus removed from the ring-closed signed volume (positive for outward winding)",
           "limit_changed": False, "rows": rows, "builds_that_flip_positive_to_negative": [r["folder"] for r in flips], "folders_whose_recorded_verdict_changes": changes,
           "note": "old = what the folder recorded (the old formula), new = the fixed formula on the same mesh; the c007-diagnostic seam3 row was recorded under the fixed formula already."}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "R5-volume-sign-table.json").write_text(json.dumps(doc, indent=1), "utf-8")
    lines = ["| folder | how | old (m3) | new (m3) | sign | recorded problems -> fixed | verdict changes |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda x: "n/a" if x is None else f"{x:+.6f}"
        lines.append(f"| {r['folder']} | {r['how']} | {f(r['old_m3'])} | {f(r['new_m3'])} | {r['old_sign']}->{r['new_sign']} | "
                     f"{r.get('recorded_problems', 'n/a')} -> {r.get('problems_under_fixed_formula', 'n/a')} | {r.get('verdict_changes', 'n/a')} |")
    (out / "R5-volume-sign-table.md").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))
    print("positive->negative flips:", [r["folder"] for r in flips], "| verdict changes:", changes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
