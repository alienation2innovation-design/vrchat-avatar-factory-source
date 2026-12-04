"""Neck-shoulders DIAGNOSTIC build and board (opening order A3): one host build of the plan, rendered through the read-only `views` profile, then prescreen and judges.

    python -m tools.ns_diagnostic_build --label v1-ns1 [--skip-board] [--skip-prescreen]

No Blender writer runs: the neck-shoulders writer path (a `writer_gate` profile, a pipeline DAG node and a Blender package script) does not exist, and this order does not create it.  The candidate is the
host mesh as a hash-bound `delivered.npz`; Blender only renders it (read-only, gated `views` profile, leased).  The result is labelled DIAGNOSTIC_NOT_PROMOTABLE and is never queued.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import automated_judge, neck_build as NB, neck_region as N, region_gates, torso_board as TB  # noqa: E402
from tools import ns_host_plan as HP  # noqa: E402

EVIDENCE = REPO / "docs/r14/evidence/base-v1/candidate5/neck-shoulders"
WORK = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/neck-shoulders")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_npz(path, V, F):
    F = np.asarray(F, np.int32)
    np.savez(path, V=np.asarray(V, np.float64), F=F.ravel(), F_len=np.full(len(F), 3, np.int32))
    return sha(path)


def views_for(plan_objs):
    rv, rf, loops, named, ring_rows, ring_pts, head_plane, alloc = plan_objs
    c_head, n_head = np.asarray(head_plane[0], float), np.asarray(head_plane[1], float)
    zc = 1.40
    full = [0, 0.03, zc]
    v = TB.v
    eye_head = (c_head + 6.0 * n_head).tolist()
    return [v("full_front", [0, -6, zc], full, 0.62), v("full_back", [0, 6, zc], full, 0.62), v("side_left", [-6, 0.03, zc], full, 0.62),
            v("q34_left", [-3.5, -3.5, zc], full, 0.62), v("q34_right", [3.5, -3.5, zc], full, 0.62),
            v("close_neck_front", [0, -6, 1.47], [0, 0.03, 1.47], 0.32), v("close_neck_back", [0, 6, 1.47], [0, 0.03, 1.47], 0.32),
            v("close_head_ring", eye_head, c_head.tolist(), 0.24),
            v("close_shoulder_left", [-4.0, 0.05, 1.30], [-0.26, 0.05, 1.30], 0.34), v("close_shoulder_right", [4.0, 0.05, 1.30], [0.26, 0.05, 1.30], 0.34),
            v("close_girdle_front", [0, -6, 1.27], [0, 0, 1.27], 0.46), v("close_girdle_back", [0, 6, 1.27], [0, 0, 1.27], 0.46)]


def legend():
    return [
        "DIAGNOSTIC BUILD. This is the neck-shoulders region only, built on the host from the exact-cut source region and rendered read-only. It is evidence and a visual check of the construction, not a candidate: it is not queued, promoted or published, and its host plan is not all green.",
        "Top row: the approved Meshy source surface of this region (exposed skin between the torso's upper girdle and the head, out to the shoulder planes). Second row: the delivered candidate geometry. Cameras and lighting match across rows. There is no baked-normal row: the normal map is baked once, at assembly.",
        "FOUR EDGES ARE DECLARED OPEN RINGS and are expected to look like cut edges, not defects: the LOWER ring is the torso's upper girdle (shared vertex for vertex with the queued torso candidate; the jagged look of that edge belongs to the torso, which owns it); the TOP ring is the neck/head interface; the two SIDE rings are the shoulder/arm interfaces, each cut by a plane PERPENDICULAR TO THE LOCAL ARM AXIS (axis fitted on the source's deltoid-to-upper-arm band, plane through the earlier ring's centroid), not a vertical x plane. Judge the surface between them.",
        "Under the rows, the silhouette strip is red where the candidate has geometry the source row does not, or the reverse. It means something only where both rows define the same region.",
        "Deliberately missing: head, arms, torso below the girdle, legs, tail, clothing and accessories (collar and necklace are garments; the source above the girdle is exposed skin, so no authored gap is declared).",
    ]


def prescreen(board_dir, keys, out_dir):
    prompt = ("You are a strict visual QA prescreen for the GEOMETRY of a clean nude 3D avatar neck-and-shoulders region (DIAGNOSTIC build). Each image (use the Read tool on every file) is a view panel with TWO identical-camera rows "
              "from top to bottom: SOURCE clay of the exact extracted source surface of this region, CANDIDATE clay (geometry only), then a silhouette-difference strip. There is no baked normal map on this board: it is baked once, later, over the whole assembled body, so do not judge or mention normal-map detail. "
              "FOUR EDGES ARE DECLARED OPEN RINGS (interfaces with neighbouring regions) and must not be failed for being open or for looking like cut edges: the lower ring (torso girdle, owned by the torso), the top ring (neck/head interface) and the two side rings (shoulder/arm interfaces). "
              "Judge the CANDIDATE row against the source row between those rings: are the trapezius, clavicle line, deltoid caps and neck cylinder preserved, with no torn or creased bands, hard rectangular steps, folds, spikes or crumpled geometry, and no flattened or missing anatomy? "
              "A visible crease, tear, step, spike or fold in the surface is a FAIL; softness alone is a note. Files:\n" + "\n".join(str(Path(board_dir) / f"{k}.png") for k in keys) +
              "\nAnswer with at most 8 lines of reasons, then a FINAL line that is exactly `PRESCREEN_PASS` or `PRESCREEN_FAIL`.")
    files = [str(Path(board_dir) / f"{k}.png") for k in keys]
    log = Path(out_dir) / "prescreen.log"
    cli = shutil.which("claude")
    code, text = None, ""
    try:
        if not cli:
            raise FileNotFoundError("claude CLI was not found on PATH")
        r = subprocess.run(["claude", "-p", prompt, "--allowedTools", "Read", "--add-dir", str(board_dir), "--output-format", "text"], capture_output=True, text=True, timeout=1200, cwd=str(out_dir), stdin=subprocess.DEVNULL)
        code, text = r.returncode, (r.stdout or "") or (r.stderr or "")
    except Exception as exc:                                       # noqa: BLE001
        text = f"unavailable: {exc}"
    log.write_text(text, "utf-8")
    last = [l.strip() for l in text.strip().splitlines() if l.strip()][-1:] or [""]
    verdict = last[0].strip("` ") if last[0].strip("` ") in ("PRESCREEN_PASS", "PRESCREEN_FAIL") else "PRESCREEN_UNAVAILABLE"
    first = {"judge": "neck-shoulders-prescreen", "family": "anthropic", "verdict": verdict, "verdict_source": "claude-cli"}
    from factory.avatar.judges import grok
    second = grok.judge(prompt, files)
    return {"verdict": verdict, "reasons": text.strip()[-1800:], "log": str(log), "log_sha256": sha(log), "images": keys, "cli_exit_code": code, "cli_found": bool(cli),
            "judges": [first, second], "judge_state": automated_judge.aggregate([first, second]),
            "note": "A vision-model prescreen never satisfies the visual gate; it runs on the geometry-only row against the source row."}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="v1-ns1")
    ap.add_argument("--skip-board", action="store_true")
    ap.add_argument("--skip-prescreen", action="store_true")
    a = ap.parse_args(argv)
    ev = EVIDENCE / f"diag-{a.label}"
    work = WORK / a.label
    ev.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    plan_result, objs, ctx = HP.plan(EVIDENCE)
    rv, rf, loops, named, ring_rows, ring_pts, head_plane, alloc = objs
    built = NB.build_candidate_cut_first(rv, rf, loops, master=ctx["master"], params=ctx["params"], input_ring_points=ring_pts, allocation=alloc)
    V, F = built["vertices"], built["faces"]
    src_npz, cand_npz = work / "source-region.npz", work / "delivered.npz"
    src_sha, cand_sha = save_npz(src_npz, rv, rf), save_npz(cand_npz, V, F)
    m = N.neck_metrics(V, F, rv, rf, allocation_window=alloc["window"], input_ring_points=ring_pts)
    problems = region_gates.problems("neck-shoulders", m)
    report = {"schema": "af-neck-shoulders-diagnostic/1", "label": a.label, "status": "DIAGNOSTIC_NOT_PROMOTABLE", "writer": "none: host build, Blender only renders (read-only views profile)",
              "torso_candidate_pin": plan_result["input_ring_pin"], "host_plan_verdict": plan_result["verdict"], "candidate_npz": str(cand_npz), "candidate_sha256": cand_sha, "source_region_npz": str(src_npz),
              "source_region_sha256": src_sha, "construction": built["report"], "metrics": m, "gate_problems": problems, "gate_row_count": len(problems)}
    (ev / "build-report.json").write_text(json.dumps(report, indent=1, default=float), "utf-8")
    print(json.dumps({"candidate_sha256": cand_sha, "faces": int(len(F)), "gate_problems": problems}, indent=1))
    if a.skip_board:
        return 0
    views = views_for(objs)
    raw = work / "board_work"
    for row, npz in (("source", src_npz), ("cand_geo", cand_npz)):
        spec = {"mode": "source", "master_npz": str(npz), "views": views, "out": str(raw / "raw" / row), "res": list(TB.RES), "samples": 32}
        TB.render(REPO, f"ns-{a.label}-{row}", spec, raw / "progress", raw / f"render-{row}.log")
    board = ev / "board"
    files = TB.compose(raw, views, board, f"neck-shoulders {a.label} (DIAGNOSTIC)")
    manifest = {"candidate": f"neck-shoulders {a.label}", "status": "DIAGNOSTIC_NOT_PROMOTABLE", "views": views, "files": files, "rows": [r for r, _ in TB.ROWS], "what_you_are_looking_at": legend(),
                "candidate_sha256": cand_sha, "source_region_sha256": src_sha}
    (board / "board.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    print("BOARD", board / "BOARD.png")
    if a.skip_prescreen:
        return 0
    keys = ["full_front", "full_back", "close_neck_front", "close_neck_back", "close_shoulder_left", "close_shoulder_right", "close_head_ring", "close_girdle_front"]
    res = prescreen(board, keys, ev)
    (ev / "prescreen.json").write_text(json.dumps(res, indent=1), "utf-8")
    print(json.dumps({"prescreen": res["verdict"], "judge_state": res["judge_state"], "judges": res["judges"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
