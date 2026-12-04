"""Part C step 4: the DIAGNOSTIC full-body assembly (hands absent).

    python -m tools.base_v1_assembly_build --iteration asm-v1-diag [--parts parts.json] [--skip-writer]

Joins the newest consistent diagnostic candidate of every region into one welded mesh (pinned rings coincide exactly), measures every join, bakes the normal map ONCE over the whole assembled body
through the single Blender writer (profile `assembly`, label DIAGNOSTIC), runs the assembly bake rows (`build_order.assembly_bake_problems`: invalid normals, reach, `normal_map_step` limit 10 deg) and
the per-join normal-map step, renders the matched source-over-candidate board (front, back, both sides, one close-up per join) and writes the evidence folder.  Nothing is promoted, queued or approved."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory import source_authority  # noqa: E402
from factory.avatar import assembly_join as AJ  # noqa: E402
from factory.avatar import build_order, region_defs as RD, torso_board as TB  # noqa: E402

BASE = RD.BUILDS
DEFAULT_PARTS = {"torso": ("torso-back-pelvis", "v2-c007-rings"), "neck-shoulders": ("neck-shoulders", "v1-ns4"), "head": ("head-face-ears", "v1-head-face-ears2"),
                 "upper-arms": ("upper-arms-elbows", "v1-upper-arms-elbows2"), "forearms": ("forearms-wrists", "v1-forearms-wrists3"), "thighs": ("thighs-knees", "v1-thighs-knees4"),
                 "lower-legs": ("lower-legs-ankles-feet", "v1-lower-legs-ankles-feet4"), "tail": ("tail", "v1-tail3")}
EXPECTED_JOINS = ["torso|neck-shoulders", "torso|thighs", "torso|tail", "neck-shoulders|head", "neck-shoulders|upper-arms", "upper-arms|forearms", "thighs|lower-legs"]
EXPECTED_OPEN = 2                     # the two wrist rings: hands are absent in the diagnostic and the openings are declared
GARMENT_MASK_MM = 5.0                 # Part D D1: candidate-only area further than this from any exposed-skin source is reported as covered_by_garment (mm2), not as a silhouette red
BAKE = {"resolution": 4096, "hit_resolution": 2048, "angle_limit_deg": 66.0, "island_margin": 0.002, "feather_px": 16, "whole_torso": True, "cage_extrusion_m": 0.004, "max_ray_distance_m": 0.01, "margin_px": 16}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def part_record(name, region, it):
    jd = BASE / region / "jobs" / it
    st = json.loads((jd / "state.json").read_text("utf-8"))
    cand = st["steps"]["build"]["result"]["blend_sha256"]
    src = jd / "build" / (f"source-region-{it}.npz" if region != "torso-back-pelvis" else f"exposed-skin-source-{it}.npz")
    return {"name": name, "region": region, "iteration": it, "export_path": str(jd / "delivered.npz"), "export_sha256": sha(jd / "delivered.npz"), "candidate_sha256": cand,
            "source_region_path": str(src), "source_region_sha256": sha(src), "label": st.get("diagnostic") and "DIAGNOSTIC" or "CANDIDATE"}


def union_npz(paths, out):
    vs, fs, base = [], [], 0
    for p in paths:
        z = np.load(p)
        v, f = z["V"].astype(np.float32), z["F"].reshape(-1, 3).astype(np.int64)
        vs.append(v)
        fs.append(f + base)
        base += len(v)
    V, F = np.vstack(vs), np.vstack(fs)
    np.savez(out, V=V, F=F.astype(np.int32).ravel(), F_len=np.full(len(F), 3, np.int32))
    return len(F)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--parts", default=None, help="JSON {part: [region, iteration]} overriding the defaults")
    ap.add_argument("--skip-writer", action="store_true", help="geometry and join rows only (no Blender)")
    a = ap.parse_args(argv)
    it = a.iteration
    spec_parts = json.loads(a.parts) if a.parts else DEFAULT_PARTS
    jd = BASE / "assembly" / "jobs" / it
    jd.mkdir(parents=True, exist_ok=True)
    ev = REPO / "docs/r14/evidence/base-v1/candidate5/assembly/diagnostic" / it
    ev.mkdir(parents=True, exist_ok=True)
    out = BASE / "assembly" / f"lord-z-assembly-{it}.blend"
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists (never overwrite a kept build)")
    t0 = time.time()
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    parts = [part_record(n, r, i) for n, (r, i) in spec_parts.items()]
    P = {}
    for p in parts:
        z = np.load(p["export_path"])
        P[p["name"]] = (z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64))
    asm = AJ.assemble(P)
    rows = AJ.join_rows(asm, declared_open={})
    join_problems = AJ.join_problems(rows, expected_joins=EXPECTED_JOINS, expected_open=EXPECTED_OPEN)
    V, F = asm["vertices"], asm["faces"]
    plan = jd / f"plan-{it}.npz"
    np.savez(plan, V=V.astype(np.float32), F=F.astype(np.int32).ravel(), F_len=np.full(len(F), 3, np.int32), face_part=asm["face_part"].astype(np.int16))
    from factory.avatar import neck_region as N
    open_loops = N.boundary_loops(F)
    open_loops = sorted(open_loops, key=lambda lp: float(V[np.asarray(lp)][:, 0].mean()))
    ring_names = ["wrist-right", "wrist-left"]
    rings_json = jd / f"rings-{it}.json"
    rings_json.write_text(json.dumps({ring_names[i]: {"loop": [int(x) for x in lp]} for i, lp in enumerate(open_loops)}), "utf-8")
    body_source = jd / f"body-source-{it}.npz"
    bake_paths = [BASE / "torso-back-pelvis" / "jobs" / spec_parts["torso"][1] / "build" / f"exposed-skin-bake-source-{spec_parts['torso'][1]}.npz"] + [Path(p["source_region_path"]) for p in parts if p["name"] != "torso"]
    n_bake = union_npz(bake_paths, body_source)
    view_source = jd / f"view-source-{it}.npz"
    union_npz([Path(p["source_region_path"]) for p in parts], view_source)
    summary = {"iteration": it, "parts": [{k: v for k, v in p.items() if k not in ("source_region_path",)} for p in parts], "weld": asm["weld_report"], "join_rows": {k: {x: y for x, y in v.items() if x != "vertex_ids"} for k, v in rows["joins"].items()},
               "open_rings": rows["open_rings"], "boundary_edges": rows["boundary_edges"], "join_problems": join_problems, "triangles": int(len(F)), "vertices": int(len(V)), "bake_source_faces": n_bake}
    (ev / "joins.json").write_text(json.dumps(summary, indent=1, default=float), "utf-8")
    print(json.dumps({"joins": summary["join_rows"], "join_problems": join_problems, "triangles": len(F), "open": [o["centre"] for o in rows["open_rings"]]}, indent=1, default=float), flush=True)
    if a.skip_writer:
        return 0
    from tools.base_v1_segment_build import pinned_blender
    bake = dict(BAKE, source_skin_npz=str(body_source), source_skin_sha256=sha(body_source))
    wspec = {"region": "assembly", "object_name": "Assembled_Body", "capture_z": 1.0, "plan_npz": str(plan), "plan_sha256": sha(plan), "rings_json": str(rings_json), "out": str(out), "progress_dir": str(jd / "progress"),
             "task_id": "r15-final-assembly", "source_sha256": authority["glb_sha256"], "status_label": "DIAGNOSTIC_NOT_PROMOTABLE",
             "not_label": "DIAGNOSTIC full-body assembly without hands: never approved, queued, promoted or published", "bake": bake}
    wspec_p = jd / f"writer-spec-{it}.json"
    wspec_p.write_text(json.dumps(wspec, indent=1), "utf-8")
    runner = jd / f"writer-runner-{it}.py"
    runner.write_text("import subprocess,sys\nsys.exit(subprocess.run([%r,'-b','--factory-startup','--python-exit-code','1','--python',%r,'--',%r]).returncode)\n"
                      % (TB.pinned_blender(REPO), str(REPO / "blender_scripts/authoring/base_v1_torso_package.py"), str(wspec_p)))
    pipe = json.loads((REPO / "contracts/pipeline/lord-z-components.json").read_text("utf-8"))
    deps = next(t["depends_on"] for t in pipe["tasks"] if t["task_id"] == "r15-final-assembly")
    launch = {"profile": "assembly", "task_id": "r15-final-assembly", "source_sha256": authority["glb_sha256"], "sources": [{"role": "assembly_source", "path": str(authority["glb_path"]), "sha256": authority["glb_sha256"]}],
              "metrics": {"assembly": True}, "parts": [{k: p[k] for k in ("name", "export_path", "export_sha256", "candidate_sha256", "label")} for p in parts], "pin_tasks": deps,
              "diagnostic": True, "label": "DIAGNOSTIC", "diagnostic_problems": join_problems}
    from factory.avatar import writer_progress as WP
    run_spec = {"repo_root": str(REPO), "product": "lord-z", "candidate_name": f"assembly {it} (DIAGNOSTIC, hands absent, not promotable)", "writer_cmd": [sys.executable, str(runner)], "progress_dir": str(jd / "progress"),
                "input_path": str(authority["glb_path"]), "stage": "base_v1_assembly", "operation": f"assembly-{it}", "output_path": str(out), "log_path": str(jd / f"writer-{it}.log"), "max_gap_s": 600.0, "start_grace_s": 300.0,
                "enforce": True, "launch": launch, "preamble": WP.gate_lines(join_problems, ok_row="joins")}
    run_p = jd / f"run-{it}.json"
    run_p.write_text(json.dumps(run_spec, indent=1, default=str))
    from factory.supervisor.lease import WriterLease
    with WriterLease(REPO, holder=f"assembly-build:{it}"):                      # capacity one: the assembly writer holds the Blender lease like every region writer (Part D D4 census)
        r = subprocess.run([sys.executable, "-m", "factory.avatar.writer_progress", "run", "--spec", str(run_p)], cwd=str(REPO))
    if r.returncode != 0 or not out.is_file():
        raise SystemExit(f"assembly writer failed (exit {r.returncode}); see {jd / f'writer-{it}.log'}")
    rep = json.loads(Path(str(out) + ".report.json").read_text("utf-8"))
    # ---- the bake rows on the ONE bake ----------------------------------------------------------------------------------------------------------------
    from PIL import Image, ImageDraw
    from factory.avatar import c007_seamless as C007
    from scipy.spatial import cKDTree
    b = rep["uv_and_bake"]["bake"]
    uvz = np.load(b["hit_evidence"]["uv_npz"])
    UV, FL = uvz["UV"], uvz["F_len"]
    hres = b["hit_resolution"]
    hm = np.array(Image.open(b["hitmask_png"]).convert("L")) > 127
    im = Image.new("L", (hres, hres), 0)
    dr = ImageDraw.Draw(im)
    o = 0
    for n in FL:
        dr.polygon([(float(u) * (hres - 1), (1.0 - float(v)) * (hres - 1)) for u, v in UV[o:o + n]], fill=255)
        o += n
    isl = np.array(im) > 0
    reach = float((isl & hm).sum()) / max(1, int(isl.sum()))
    cont = C007.normal_map_discontinuity(V.astype(float), F, UV, np.array(Image.open(b["normal_png"]).convert("RGB")))
    mids = np.asarray(cont.pop("over_limit_edge_midpoints"))
    per_join = {}
    for name, j in rows["joins"].items():
        pts = V[np.asarray(j["vertex_ids"])]
        near = int((cKDTree(pts).query(mids)[0] < 0.003).sum()) if len(mids) else 0
        per_join[name] = {"normal_map_step_edges_over_limit_within_3mm": near}
    bake_row = {"invalid_normal_fraction": float(b["invalid_normal_fraction"]), "wrap_bound_reached_fraction": reach, "normal_map_step": {"edges_over_limit": int(cont.get("edges_over_limit", 0)), "max_step_deg": cont.get("max_step_deg")}}
    bake_problems = build_order.assembly_bake_problems(bake_row)
    # ---- the board ------------------------------------------------------------------------------------------------------------------------------------
    work = jd / "board_work"
    lo, hi = V.min(0), V.max(0)
    cen = ((lo + hi) / 2).tolist()
    ortho = round(float((hi - lo).max()) * 1.12, 3)
    views = [TB.v("full_front", [cen[0], -8, cen[2]], cen, ortho), TB.v("full_back", [cen[0], 8, cen[2]], cen, ortho), TB.v("left_side", [8, cen[1], cen[2]], cen, ortho), TB.v("right_side", [-8, cen[1], cen[2]], cen, ortho)]
    for name, j in rows["joins"].items():
        c = np.asarray(j["centre"], float)
        back = "tail" in name
        views.append(TB.v("join_" + name.replace("|", "__"), [c[0], 6 if back else -6, c[2]], c.tolist(), 0.42))
    for oi, opn in enumerate(rows["open_rings"]):
        c = np.asarray(opn["centre"], float)
        views.append(TB.v(f"open_wrist_{oi}", [c[0] + (6 if c[0] > 0 else -6), c[1], c[2]], c.tolist(), 0.30))
    TB.render_rows(REPO, work, view_source, out, views, modes=("source", "cand_geo"))
    bdir = ev / "board"
    files = TB.compose(work, views, bdir, f"assembly {it} (DIAGNOSTIC, hands absent)", garment_mask_mm=GARMENT_MASK_MM)
    legend = ["DIAGNOSTIC full-body assembly of the newest consistent diagnostic candidate of each region (hands ABSENT): " + ", ".join(f"{p['name']} {p['iteration']} {p['candidate_sha256'][:8]}" for p in parts) + ".",
              "GARMENT MASK (Part D D1): the complement of the exposed-skin source dilated 5 mm; candidate-only area inside it (the pelvis and anywhere the source is clothed) is drawn teal and reported as covered_by_garment mm2, not red; the silhouette p95 is measured outside it.  The two wrist openings are DECLARED and left open (no hands in this assembly); they are the only open rings.  Top row: the union of the source regions; second row: the assembled candidate (geometry only); strip: silhouette difference.",
              "One normal bake over the whole assembled body (M9).  Not approved, queued, promoted or published; it rests on diagnostic parts (the shoulder asymmetry hold HOLD-NS-SOURCE-ASYMMETRY applies to neck-shoulders, upper arms, forearms and head)."]
    man = {"schema": "af-assembly-diagnostic/1", "iteration": it, "status": "DIAGNOSTIC_NOT_PROMOTABLE", "candidate": {"path": str(out), "sha256": sha(out), "triangles": int(len(F)), "vertices": int(len(V))},
           "parts": summary["parts"], "weld": asm["weld_report"], "join_rows": summary["join_rows"], "per_join_normal_map_step": per_join, "join_problems": join_problems, "bake": {k: v for k, v in b.items() if k != "hit_evidence"} | {"reach": reach},
           "assembly_bake_rows": bake_row, "assembly_bake_problems": bake_problems, "normal_map_continuity": {k: v for k, v in cont.items() if not isinstance(v, (list, np.ndarray))}, "board": {"dir": str(bdir.relative_to(REPO)).replace("\\", "/"), "files": files, "legend": legend},
           "open_rings": rows["open_rings"], "seconds": round(time.time() - t0, 1)}
    (ev / "manifest.json").write_text(json.dumps(man, indent=1, default=float), "utf-8")
    print(json.dumps({"candidate_sha256": man["candidate"]["sha256"], "bake_rows": bake_row, "bake_problems": bake_problems, "join_problems": join_problems, "per_join_step": per_join, "board": str(bdir / "BOARD.png")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
