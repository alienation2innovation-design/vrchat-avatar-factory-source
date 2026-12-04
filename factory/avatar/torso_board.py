"""The matched board of a torso package candidate (torso spec directive rev 3, section 3).

For every view the SAME camera, framing, scale, lighting rig and background are used for two rows (bake-at-assembly order, 2026-10-19: a region board judges geometry and silhouette):
    1. source clay                     the exact extracted exposed-skin source region used by derivation
    2. candidate clay (geometry only)  the DELIVERED .blend, normal map not connected  - what the geometry carries
and an overlay strip under each view: the silhouette-difference heat map, source vs candidate.
The "clay + baked normal" row is not on the board: a normal bake has edges wherever the baked surface ends, regions end at region boundaries and the body does not, so the map is baked once, at assembly.
Each view panel and each raw row is a hashed PNG; `BOARD.png` is the composite; camera matrix + sensor per view are recorded.  The frozen relief gate still measures the rendered rows (source vs geometry+normal) in the declared
anatomical rectangles; that measurement render (`RELIEF_ROW`) is not shown on the board and no judge sees it.  Rendering goes through the gated read-only `views` profile so Blender work stays visible and leased.  No verified board -> the run failed.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from factory.blender_locator import locate_blender

RENDER_SCRIPT = "blender_scripts/qa/base_v1_torso_board_render.py"
RES = (900, 1000)
BG = (92, 92, 97)
ROWS = (("source", "SOURCE clay (extracted exposed-skin derivation region)"), ("cand_geo", "CANDIDATE clay - geometry only"))
RELIEF_ROW = "cand_normal"          # rendered for the frozen relief gate only; never composed into a board


class BoardSourceRefused(RuntimeError):
    pass


def pinned_blender(repo_root, locator=locate_blender) -> str:
    """Resolve and version-check the sole Blender pin before writing a runner."""
    return str(locator(Path(repo_root) / "config" / "factory.toml").exe)


def v(name, eye, at, ortho):
    return {"name": name, "eye": eye, "at": at, "ortho": ortho}


def relief_rects(source_parameters=None):
    if source_parameters is None:
        raise BoardSourceRefused("board relief rectangles require a source-bound parameter set")
    return {name: tuple(row["value"]) for name, row in
            source_parameters["parameters"]["relief_rectangles_rendered"].items()}


def view_list(tail_center, source_parameters=None):
    """Views are defined ONCE here from the source's landmarks (navel z 1.085, chest z 1.20, pelvis z 0.80, torso extent z 0.70-1.26, tail socket from the delivered ring) and reused for every row."""
    tx, ty, tz = tail_center
    if source_parameters is None:
        raise BoardSourceRefused("board review views require a source-bound parameter set")
    from factory.avatar import torso_source_parameters as SP
    full = float(SP.value(source_parameters, "review_views", "full_center_z_m"))
    chest = float(SP.value(source_parameters, "review_views", "chest_center_z_m"))
    abdomen = float(SP.value(source_parameters, "review_views", "abdomen_center_z_m"))
    oblique = float(SP.value(source_parameters, "review_views", "oblique_center_z_m"))
    back = float(SP.value(source_parameters, "review_views", "back_center_z_m"))
    pelvis = float(SP.value(source_parameters, "review_views", "pelvis_center_z_m"))
    return [v("full_front", [0, -6, full], [0, 0, full], 0.70), v("full_back", [0, 6, full], [0, 0, full], 0.70),
            v("q34_left", [-3.5, -3.5, full], [0, 0, full], 0.70), v("q34_right", [3.5, -3.5, full], [0, 0, full], 0.70),
            v("close_chest", [0, -6, chest], [0, 0, chest], 0.26), v("close_abdomen_navel", [0, -6, abdomen], [0, 0, abdomen], 0.22),
            v("close_obliques_front", [0, -6, oblique], [0, 0, oblique], 0.30),
            v("close_obliques_left", [-4.6, -4.0, oblique], [-0.06, 0, oblique], 0.24), v("close_obliques_right", [4.6, -4.0, oblique], [0.06, 0, oblique], 0.24),
            v("close_lower_back", [0, 6, back], [0, 0, back], 0.34), v("close_pelvis", [0, -6, pelvis], [0, 0, pelvis], 0.50),
            v("close_tail_socket", [-1.6, ty + 3.2, tz], [tx, ty, tz], 0.26)]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate_source_region(source_region, *, repo_root=None,
                           authority_resolver=None) -> dict:
    """Fail closed unless row one is the exact source-surface extraction."""
    from factory import source_authority
    resolver = authority_resolver or source_authority.resolve
    try:
        authority = resolver("lord-z", repo_root=repo_root)
    except Exception as exc:
        raise BoardSourceRefused(f"board source refused by source authority: {exc}") from exc
    if not isinstance(source_region, dict) or source_region.get("kind") != "EXTRACTED_EXPOSED_SKIN":
        raise BoardSourceRefused("board source must be an EXTRACTED_EXPOSED_SKIN contract, not the full master")
    required = ("path", "sha256", "source_master_sha256", "face_ids_sha256",
                "derivation_receipt", "derivation_receipt_sha256")
    missing = [k for k in required if not source_region.get(k)]
    if missing:
        raise BoardSourceRefused(f"board source contract missing {missing}")
    path, receipt_path = Path(source_region["path"]), Path(source_region["derivation_receipt"])
    if not path.is_file() or sha(path) != source_region["sha256"]:
        raise BoardSourceRefused("extracted source-region sha256 does not match its bytes")
    if not receipt_path.is_file() or sha(receipt_path) != source_region["derivation_receipt_sha256"]:
        raise BoardSourceRefused("source derivation receipt sha256 does not match its bytes")
    try:
        receipt = json.loads(receipt_path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BoardSourceRefused(f"source derivation receipt is unreadable: {exc}") from exc
    expected = {
        "method": "SOURCE_SURFACE_RETOPOLOGY",
        "source_master_sha256": source_region["source_master_sha256"],
        "extracted_skin_npz_sha256": source_region["sha256"],
        "face_ids_sha256": source_region["face_ids_sha256"],
    }
    bad = [k for k, v in expected.items() if receipt.get(k) != v]
    if bad:
        raise BoardSourceRefused(f"source derivation receipt does not bind {bad}")
    if source_region["source_master_sha256"] != authority["glb_sha256"]:
        raise BoardSourceRefused(
            "board source does not match resolved source authority: "
            f"given {source_region['source_master_sha256']}, resolved {authority['glb_sha256']}"
        )
    return {k: source_region[k] for k in required} | {"kind": "EXTRACTED_EXPOSED_SKIN"}


def render(repo_root, tag, spec, progress_dir, log_path, script=RENDER_SCRIPT):
    """One gated read-only Blender run (views profile)."""
    spec_p = Path(spec["out"]).parent / f"spec-{tag}.json"
    spec_p.parent.mkdir(parents=True, exist_ok=True)
    spec_p.write_text(json.dumps(spec), "utf-8")
    runner = spec_p.with_suffix(".py")
    blender = pinned_blender(repo_root)
    runner.write_text("import subprocess,sys\nsys.exit(subprocess.run([%r,'-b','--factory-startup','--python-exit-code','1','--python',%r,'--',%r]).returncode)\n"
                      % (blender, str(Path(repo_root) / script), str(spec_p)), "utf-8")
    run = {"repo_root": str(repo_root), "product": "lord-z", "candidate_name": f"torso board {tag} (read-only render)", "writer_cmd": [sys.executable, str(runner)],
           "progress_dir": str(Path(progress_dir) / tag), "input_path": str(spec_p), "stage": "base_v1_c5_torso_views", "operation": f"torso-board-{tag}", "output_path": None,
           "log_path": str(log_path), "max_gap_s": 3600.0, "start_grace_s": 600.0, "enforce": False,
           "launch": {"profile": "views", "task_id": None, "sources": [], "metrics": {"read_only": True}}}
    rj = spec_p.with_name(f"run-{tag}.json")
    rj.write_text(json.dumps(run, indent=1), "utf-8")
    r = subprocess.run([sys.executable, "-m", "factory.avatar.writer_progress", "run", "--spec", str(rj)], cwd=str(repo_root), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"board render {tag} failed: {r.stdout[-400:]} {r.stderr[-400:]}")


def render_rows(repo_root, work, master_npz, blend, views, modes=("source", "cand_geo", "cand_normal")):
    work = Path(work)
    for mode in modes:
        spec = {"mode": mode, "views": views, "out": str(work / "raw" / mode), "res": list(RES), "samples": 32}
        spec.update({"master_npz": str(master_npz)} if mode == "source" else {"blend": str(blend)})
        render(repo_root, mode, spec, work / "progress", work / f"render-{mode}.log")
        missing = [x["name"] for x in views if not (work / "raw" / mode / f"{x['name']}.png").is_file()]
        if missing:
            raise RuntimeError(f"board render {mode} produced no image for {missing} (a Blender exit 0 is not proof)")
    if "cand_geo" in modes and RELIEF_ROW in modes:
        for vw in views:                  # the relief measurement render must still be a visible bake, or the frozen gate measures a black image
            require_visible_normal_row(load_rgba(work / "raw" / "cand_geo" / f"{vw['name']}.png"), load_rgba(work / "raw" / RELIEF_ROW / f"{vw['name']}.png"))


def load_rgba(p):
    from PIL import Image
    return np.array(Image.open(p).convert("RGBA"))


def over_bg(rgba):
    a = rgba[..., 3:4].astype(float) / 255.0
    return (rgba[..., :3] * a + np.array(BG) * (1 - a)).astype(np.uint8)


def heat_map(src_rgba, cand_rgba, ortho, garment_mask_mm=None):
    """Silhouette difference: for every pixel in exactly one silhouette, its distance (mm) to the other silhouette, coloured blue (0) -> red (>= 10 mm); returns (RGB image, stats)."""
    from scipy.ndimage import distance_transform_edt
    sa, ca = src_rgba[..., 3] > 127, cand_rgba[..., 3] > 127
    mm_per_px = ortho / RES[1] * 1000.0
    d_to_src = distance_transform_edt(~sa) * mm_per_px          # distance of a pixel to the source silhouette
    d_to_cand = distance_transform_edt(~ca) * mm_per_px
    only_c, only_s = ca & ~sa, sa & ~ca
    covered = np.zeros(sa.shape, bool)
    if garment_mask_mm is not None:
        # Part D D1: the garment mask is the complement of the exposed-skin source dilated by `garment_mask_mm`; candidate-only area inside it is covered by a garment (the source has no skin there), reported in mm2, never red
        covered = only_c & (d_to_src > float(garment_mask_mm))
        only_c = only_c & ~covered
    val = np.zeros(sa.shape)
    val[only_c] = d_to_src[only_c]
    val[only_s] = d_to_cand[only_s]
    t = np.clip(val / 10.0, 0, 1)
    img = np.zeros(sa.shape + (3,), np.uint8)
    img[...] = BG
    both = sa & ca
    img[both] = (60, 60, 64)
    img[covered] = (70, 98, 112)                                        # garment-covered: a neutral teal, not part of the heat scale
    m = only_c | only_s
    img[m, 0] = (255 * np.clip(2 * t[m], 0, 1)).astype(np.uint8)
    img[m, 1] = (255 * (1 - np.abs(2 * t[m] - 1))).astype(np.uint8)
    img[m, 2] = (255 * np.clip(1 - 2 * t[m], 0, 1)).astype(np.uint8)
    n = max(1, int(ca.sum()))
    stats_extra = {} if garment_mask_mm is None else {"covered_by_garment_mm2": round(float(covered.sum()) * mm_per_px ** 2, 1), "garment_mask": f"complement of the exposed-skin source dilated {garment_mask_mm} mm"}
    return img, {**stats_extra, "candidate_only_px_fraction": round(float(only_c.sum()) / n, 4), "source_only_px_fraction_of_candidate": round(float(only_s.sum()) / n, 4),
                 "candidate_only_p95_mm": round(float(np.percentile(val[only_c], 95)), 2) if only_c.any() else 0.0, "units": "mm; the source includes the garments the nude candidate does not, so source-only pixels are expected under cloth"}


def relief_image_metrics(src_rgba, cand_rgba, view, rect, sigma_mm=6.0):
    """Rendered-relief measurement: the high-pass luminance (what the eye reads as muscle relief) of the SOURCE row vs the CANDIDATE geometry+normal row inside one anatomical rectangle, same camera and lighting:
    RMS ratio (candidate / source) and Pearson correlation.  Only pixels where both are opaque and which lie inside the rectangle count."""
    from scipy.ndimage import binary_erosion, gaussian_filter
    _, xlo, xhi, zlo, zhi = rect
    H, W = RES[1], RES[0]
    ortho = view["ortho"]
    zc, xc = view["at"][2], view["at"][0]
    yy, xx = np.mgrid[0:H, 0:W]
    X = xc + (xx - W / 2.0 + 0.5) / H * ortho
    Z = zc - (yy - H / 2.0 + 0.5) / H * ortho
    inside = (np.abs(X) >= xlo) & (np.abs(X) <= xhi) & (Z >= zlo) & (Z <= zhi)
    opaque = binary_erosion((src_rgba[..., 3] > 250) & (cand_rgba[..., 3] > 250), iterations=6)
    m = inside & opaque
    lum = lambda a: (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).astype(float)
    sg = sigma_mm / (ortho / H * 1000.0)
    hs, hc = lum(src_rgba), lum(cand_rgba)
    hs, hc = hs - gaussian_filter(hs, sg), hc - gaussian_filter(hc, sg)
    if m.sum() < 500:
        return {"n_px": int(m.sum()), "rms_ratio": None, "corr": None}
    a, b = hs[m], hc[m]
    rs, rc = float(np.sqrt(np.mean(a ** 2))), float(np.sqrt(np.mean(b ** 2)))
    corr = float(np.corrcoef(a, b)[0, 1]) if rs > 0 and rc > 0 else 0.0
    return {"n_px": int(m.sum()), "source_rms": round(rs, 3), "candidate_rms": round(rc, 3), "rms_ratio": round(rc / rs, 3) if rs > 0 else None, "corr": round(corr, 3)}


def require_visible_normal_row(cand_geo, cand_normal, minimum_ratio=0.15):
    """Refuse a normal-map row that is effectively black over its candidate."""
    cand_geo = np.asarray(cand_geo)
    cand_normal = np.asarray(cand_normal)
    mask = (cand_geo[..., 3] > 127) & (cand_normal[..., 3] > 127)
    if not mask.any():
        raise RuntimeError("cand_normal luminance cannot be measured: candidate mask is empty")
    weights = np.asarray((0.2126, 0.7152, 0.0722))
    geo_lum = (cand_geo[..., :3] @ weights)[mask].mean()
    normal_lum = (cand_normal[..., :3] @ weights)[mask].mean()
    ratio = float(normal_lum / max(float(geo_lum), 1e-9))
    if ratio < minimum_ratio:
        raise RuntimeError(
            f"cand_normal luminance ratio {ratio:.6f} < {minimum_ratio} of cand_geo; "
            "a black normal row is a failed board")
    return ratio


def relief_image_gate_inputs(work, views, row="cand_normal", source_row="source",
                             source_parameters=None):
    """{band: metrics} from the rendered rows under `work` (gate source row vs `row`)."""
    by = {x["name"]: x for x in views}
    out = {}
    for band, rect in relief_rects(source_parameters).items():
        vw = by[rect[0]]
        s = load_rgba(Path(work) / "raw" / source_row / f"{vw['name']}.png")
        c = load_rgba(Path(work) / "raw" / row / f"{vw['name']}.png")
        out[band] = relief_image_metrics(s, c, vw, rect)
    return out


def compose(work, views, out_dir, label, garment_mask_mm=None):
    """Per-view panels (2 rows + overlay strip), BOARD.png, raw rows; everything hashed.  Raises when an image is missing."""
    from PIL import Image, ImageDraw
    work, out_dir = Path(work), Path(out_dir)
    (out_dir / "rows").mkdir(parents=True, exist_ok=True)
    cams = {m: json.loads((work / "raw" / m / "cameras.json").read_text("utf-8")) for m, _ in ROWS}
    for vw in views:
        a, b = (cams[m][vw["name"]] for m, _ in ROWS)
        if not (a["matrix_world"] == b["matrix_world"] and a["ortho_scale"] == b["ortho_scale"]):
            raise RuntimeError(f"camera mismatch between the rows of {vw['name']}")
    files, panels, W = {}, [], 600
    for vw in views:
        rgba = {m: load_rgba(work / "raw" / m / f"{vw['name']}.png") for m, _ in ROWS}
        for m, _ in ROWS:
            rp = out_dir / "rows" / f"{vw['name']}__{m}.png"
            Image.fromarray(over_bg(rgba[m])).resize((600, 667)).save(rp, optimize=True)
            files[f"rows/{rp.name}"] = {"sha256": sha(rp), "view": vw["name"], "row": m}
        heat, stats = heat_map(rgba["source"], rgba["cand_geo"], vw["ortho"], garment_mask_mm)
        tiles = []
        for m, t in ROWS:
            im = Image.fromarray(over_bg(rgba[m])).resize((W, int(W * RES[1] / RES[0])))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, W, 22], fill=(15, 15, 15))
            d.text((6, 5), f"{vw['name']}  |  {t if m == 'source' else t.replace('CANDIDATE', label)}", fill=(255, 255, 255))
            tiles.append(im)
        hm = Image.fromarray(heat).resize((W, int(W * RES[1] / RES[0])))
        d = ImageDraw.Draw(hm)
        d.rectangle([0, 0, W, 22], fill=(15, 15, 15))
        d.text((6, 5), f"silhouette difference source vs candidate (blue 0 mm -> red >=10 mm): cand-only p95 {stats['candidate_only_p95_mm']} mm, source-only (cloth) {stats['source_only_px_fraction_of_candidate']}", fill=(255, 255, 255))
        panel = Image.new("RGB", (W, sum(t.height for t in tiles) + hm.height // 2))
        y = 0
        for t in tiles:
            panel.paste(t, (0, y))
            y += t.height
        panel.paste(hm.resize((W, hm.height // 2)), (0, y))                # the overlay strip under the view
        pp = out_dir / f"{vw['name']}.png"
        panel.save(pp, optimize=True)
        files[pp.name] = {"sha256": sha(pp), "view": vw["name"], "row": "panel", "silhouette_difference": stats,
                          "camera": {"matrix_world": cams["source"][vw["name"]]["matrix_world"], "ortho_scale": cams["source"][vw["name"]]["ortho_scale"], "sensor_resolution_px": list(RES),
                                     "sun_direction": cams["source"][vw["name"]]["sun_direction"]}}
        panels.append(panel)
    cols, cw = 4, 450
    scaled = [p.resize((cw, int(p.height * cw / p.width))) for p in panels]
    rows_ = [scaled[i:i + cols] for i in range(0, len(scaled), cols)]
    board = Image.new("RGB", (cols * cw, sum(max(p.height for p in r) for r in rows_)), BG)
    y = 0
    for r in rows_:
        for i, p in enumerate(r):
            board.paste(p, (i * cw, y))
        y += max(p.height for p in r)
    if str(label).startswith("DIAGNOSTIC"):
        from PIL import ImageDraw as _Draw
        banner = Image.new("RGB", (board.width, 44), (150, 20, 20))
        _Draw.Draw(banner).text((10, 15), f"{label}  -  NOT A CANDIDATE: a diagnostic build of a host plan that is not all green. Never queued, promoted or published.", fill=(255, 255, 255))
        framed = Image.new("RGB", (board.width, board.height + 44), BG)
        framed.paste(banner, (0, 0))
        framed.paste(board, (0, 44))
        board = framed
    bp = out_dir / "BOARD.png"
    board.save(bp, optimize=True)
    files["BOARD.png"] = {"sha256": sha(bp), "view": "all", "row": "composite"}
    return files


def what_you_are_looking_at(*, chain="c007", diagnostic=False, authored_zones=()):
    """The board renderer's own legend for this build (build order W3; patch note 003).  Plain language, never zipped to the images."""
    items = [
        "This is the torso-back-pelvis region only, not an assembled avatar. Grey or empty areas belong to other regions or have no approved source surface.",
        "Top row: the extracted exposed-skin surface of the approved Meshy source. Second row: the delivered candidate geometry. There is no baked-normal row: the normal map is baked once, at assembly, over the whole body. Cameras and lighting match across rows.",
        "Under the rows, the silhouette strip is red where the candidate has geometry the source row does not, or the reverse. It means something only where both rows define the same region.",
    ]
    if chain == "c007":
        items.append("The skin under the source's shorts is not copied: the shorts are cloth, so that zone is DERIVED from the shorts' raw cloth as a smooth offset surface inside it, and joined to the exposed skin by one thin authored loft band at the hem.")
        items.append("Deliberately missing: head, neck and shoulders, arms and hands, legs and feet, tail, clothing and accessories.")
    if diagnostic:
        items.insert(0, "DIAGNOSTIC BUILD. The host plan behind this mesh is not all green, so this is evidence for the director and a visual check of the construction, not a candidate. It is not queued, promoted or published and cannot be promoted.")
    if authored_zones:
        items.append("Zones present: " + ", ".join(map(str, authored_zones)) + ".")
    return items


def build_board(repo_root, work, source_region, blend, tail_center, out_dir,
                label, *, authority_resolver=None, source_parameters=None, legend=None):
    source_region = validate_source_region(
        source_region, repo_root=repo_root,
        authority_resolver=authority_resolver)
    views = view_list(tail_center, source_parameters)
    render_rows(repo_root, work, source_region["path"], blend, views)
    files = compose(work, views, out_dir, label)
    relief = relief_image_gate_inputs(
        work, views, source_parameters=source_parameters)
    manifest = {"candidate": label, "views": views, "files": files, "relief_rendered": relief, "what_you_are_looking_at": list(legend or []),
                "rows": [m for m, _ in ROWS], "relief_measurement_row": RELIEF_ROW, "source_region": source_region,
                "gate_source_row": "source is the same extracted exposed-skin region bound by the source-derivation receipt; garment-covered and undefined areas are neutral/transparent and cannot influence the comparison"}
    (Path(out_dir) / "board.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    return manifest
