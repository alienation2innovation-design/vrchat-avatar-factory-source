"""Overnight region report: collects the rows of one or more diagnostic builds of a Part B region into `docs/handoffs/overnight/<region>-report.md` (row table per build, reds by location, pins, shas, board path).

    python -m tools.region_report --region upper-arms-elbows --iterations v1-upper-arms-elbows1 v1-upper-arms-elbows2 [--finding "text" ...] [--decision "text" ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import region_defs as RD  # noqa: E402


def collect(region, it):
    jd = RD.job_dir(region, it)
    ed = RD.evidence_dir(region, it)
    man = json.loads((ed / "manifest.json").read_text("utf-8"))
    met = json.loads((jd / "metrics-delivered.json").read_text("utf-8"))["metrics"]
    z = np.load(jd / "delivered.npz")
    V, F = z["V"], z["F"].reshape(-1, 3)
    rings = json.loads((jd / "build" / f"rings-{it}.json").read_text("utf-8"))
    tri = V[F]
    L = np.stack([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], 1)
    ratio = L.max(1) / np.maximum(L.min(1), 1e-12)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    per_ring = {}
    for nm, d in rings.items():
        on = np.isin(F, d["loop"]).any(1)
        per_ring[nm] = {"faces": int(on.sum()), "ratio_max": float(ratio[on].max()), "over4": int((ratio[on] > 4).sum())}
    tiny = [{"at": np.round(tri[k].mean(0), 3).tolist(), "mm2": round(float(area[k]) * 1e6, 3)} for k in np.flatnonzero(area < 1e-7)]
    pr = json.loads((ed / "prescreen.json").read_text("utf-8"))
    return {"it": it, "man": man, "met": met, "per_ring": per_ring, "tiny": tiny, "prescreen": pr, "board": str((ed / "board" / "BOARD.png").relative_to(REPO)).replace("\\", "/")}


def row(b):
    m = b["met"]
    gz = {k: round(v["fraction"], 3) for k, v in (m.get("grazing") or {}).items()}
    sd = m.get("strip_dihedral") or {}
    return [("triangles", m["triangles"]), ("source->candidate p90 (mm)", round(m["source_to_candidate_p90_mm"], 2)), ("candidate->source p90 (mm)", round(m["candidate_to_source_p90_mm"], 2)),
            ("silhouette p95 (mm)", round(m["silhouette"]["p95_mm"], 2)), ("symmetry build-introduced p95 (mm)", round(m["symmetry"]["p95_mm"], 2)), ("ring-adjacent ratio max", round(m["edge_ratio_max_ring_faces"], 2) if m["edge_ratio_max_ring_faces"] else None),
            ("tiny faces", m["tiny_faces"]), ("strip dihedral p95 / max (deg)", f"{sd.get('p95_deg', 0):.1f} / {sd.get('max_deg', 0):.1f}"), ("grazing fractions at 40 deg", gz), ("components", m["connected_components"]),
            ("prescreen", f"{b['prescreen']['verdict']} ({b['prescreen']['judge_state']})")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--iterations", nargs="+", required=True)
    ap.add_argument("--finding", action="append", default=[])
    ap.add_argument("--decision", action="append", default=[])
    ap.add_argument("--note", action="append", default=[])
    a = ap.parse_args(argv)
    builds = [collect(a.region, it) for it in a.iterations]
    last = builds[-1]
    params = json.loads((REPO / f"contracts/source/lord-z-{a.region}-parameters.json").read_text("utf-8"))["parameters"]
    out = [f"# {a.region} - overnight report", "", f"Builds: {', '.join(a.iterations)} (DIAGNOSTIC, not queued, not promotable). Latest candidate sha256 `{last['man']['candidate']['sha256']}`. Board: `{last['board']}`.", ""]
    out += ["## Pins", ""] + [f"- {p['name']}: neighbour candidate `{p['candidate_sha256'][:12]}`, ring sha256 `{p['ring_sha256'][:12]}` ({p['ring_vertices']} vertices), export `{Path(p['export_path']).name}`" for p in params["input_pins"]] + [""]
    out += ["## Rows", "", "| row | " + " | ".join(b["it"] for b in builds) + " |", "|---|" + "---|" * len(builds)]
    names = [k for k, _ in row(builds[0])]
    for i, k in enumerate(names):
        out.append(f"| {k} | " + " | ".join(str(row(b)[i][1]) for b in builds) + " |")
    out += ["", "## Gate problems (latest)", ""] + [f"- {x}" for x in (last["man"]["gate_problems"] or ["none: every gate row green"])] + [""]
    out += ["## Reds by location (latest)", ""]
    for nm, r in last["per_ring"].items():
        out.append(f"- ring {nm}: {r['faces']} ring-adjacent faces, ratio max {r['ratio_max']:.2f}, {r['over4']} faces over 4")
    out.append("- tiny faces: " + ("; ".join(f"{t['at']} ({t['mm2']} mm2)" for t in last["tiny"]) if last["tiny"] else "none"))
    out += ["", "## Landmarks and construction", "", "```json", json.dumps({k: v for k, v in params["landmarks"].items()}, default=lambda o: None)[:1800], "```", ""]
    if a.note:
        out += ["## Notes", ""] + [f"- {x}" for x in a.note] + [""]
    if a.finding:
        out += ["## Findings for the Lead", ""] + [f"- {x}" for x in a.finding] + [""]
    if a.decision:
        out += ["## Gary must decide", ""] + [f"- {x}" for x in a.decision] + [""]
    p = REPO / "docs/handoffs/overnight" / f"{a.region}-report.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(out) + "\n", "utf-8")
    print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
