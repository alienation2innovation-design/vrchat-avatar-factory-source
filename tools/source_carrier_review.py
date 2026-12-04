"""Product-neutral DIAGNOSTIC Blender review of a source-preserving carrier against its approved source: matched pairs at identical cameras DERIVED from this avatar's own source geometry
(factory.carrier.review_cameras), ONE avatar visible at a time, clean textured views first, then clay, then wireframe.  Review copies only; nothing is authored; never a production input.

    python -m tools.source_carrier_review --product P --lineage L --source S.glb --source-sha256 H --candidate C.glb --label NAME [--shades textured,clay,wire] [--print-tour]

UNREGISTERED (Codex reviews the extraction first).  Coverage is checked with ``python -m factory.qa.carrier_visual_coverage <evidence.json>``; coverage is what was captured, never a verdict."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.carrier import review_cameras as RC  # noqa: E402
from factory.qa import face_fidelity as FF  # noqa: E402


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def build_tour(cams, shades, label):
    tour = []

    def add(id_, lab, color, show, shade, cam):
        tour.append({"id": id_, "label": lab, "color": color, "show": show, "shade": shade, "cam": cam, "overlay": False, "synthetic": False, "partner": None})
        return len(tour) - 1
    names = {"source": ("APPROVED SOURCE", "source"), "carrier": (label, "carrier")}
    for shade in shades:
        if shade == "wire":
            for n, cam in cams:
                add(f"{shade}-{n}", f"{label} | wireframe (clay + edges) | {cam['name']}", "carrier", ["carrier"], "wire", cam)
            continue
        for n, cam in cams:
            ids = []
            for k in ("source", "carrier"):
                nm, col = names[k]
                ids.append(add(f"{shade}-{n}-{k}", f"{nm} | {shade} | {cam['name']}", col, [k], shade, cam))
            tour[ids[0]]["partner"], tour[ids[1]]["partner"] = ids[1], ids[0]
    return tour


def copy_verified(path, sha, copies, name):
    copies.mkdir(parents=True, exist_ok=True)
    dst = copies / f"{sha[:12]}-{name}.glb"
    if not dst.is_file() or sha_file(dst) != sha:
        shutil.copyfile(path, dst)
    if sha_file(dst) != sha:
        raise SystemExit(f"REFUSED: review copy of {name} is not byte-identical")
    return {"path": str(dst), "sha256": sha, "origin": str(path)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True)
    ap.add_argument("--lineage", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--source-sha256", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--shades", default="textured,clay,wire")
    ap.add_argument("--note", default="")
    ap.add_argument("--print-tour", action="store_true")
    a = ap.parse_args(argv)
    if sha_file(a.source) != a.source_sha256:
        raise SystemExit("REFUSED: the source does not match its bound sha256")
    pos = FF.load_glb_mesh(a.source)["positions"]
    cams = RC.cameras(pos)
    shades = [s for s in a.shades.split(",") if s]
    tour = build_tour(cams, shades, a.label)
    if a.print_tour:
        print(len(tour), "views")
        return 0
    cand_sha = sha_file(a.candidate)
    copies = REPO / "builds" / "_preview" / a.product / "carrier-review-copies"
    objects = {"source": copy_verified(a.source, a.source_sha256, copies, "source"), "carrier": copy_verified(a.candidate, cand_sha, copies, a.label.replace(" ", "_"))}
    ov = REPO / "builds" / "_preview" / a.product / "no_overlay.json"
    ov.write_text(json.dumps({"camera_frame": {"right": [1, 0, 0], "up": [0, 1, 0], "forward": [0, 0, -1]}, "pixel_mm": 1.0, "pixels": []}), "utf-8")
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    banner = ["DIAGNOSTIC / NOT A PRODUCTION CANDIDATE  -  read-only review copies, no avatar authoring has occurred",
              f"{a.label}  |  cameras derived from this avatar's own source  |  numeric checks do not clear a visible defect  |  live visibility is not approval" + (f"  |  {a.note}" if a.note else ""),
              f"APPROVED SOURCE  sha256 {a.source_sha256}", f"{a.label}  sha256 {cand_sha}",
              "keys: T toggle source/candidate  |  Right/Left next/previous view  |  one avatar visible at a time, identical cameras"]
    ident = lp.identity(product=a.product, lineage=a.lineage, app="BLENDER", kind="DIAGNOSTIC", candidate_path=objects["carrier"]["path"], candidate_sha256=cand_sha, source_path=objects["source"]["path"],
                        source_sha256=a.source_sha256, stage="source_carrier_review", operation_id=f"carrier-review-{a.label.replace(' ', '-')}", app_project_path=str(REPO))
    ident["phase4"] = {"phase4_commit": head, "banner_lines": banner, "objects": objects, "source": {"sha256": a.source_sha256}, "carrier": {"sha256": cand_sha},
                       "overlay": {"path": str(ov), "sha256": sha_file(ov)}, "tour": tour, "core_count": len(tour), "final_index": next(i for i, t in enumerate(tour) if t["shade"] == "textured" and t["show"] == ["carrier"]),   # the viewer ends on the complete clean TEXTURED candidate
                       "cameras_file_sha256": hashlib.sha256(json.dumps(cams, sort_keys=True).encode()).hexdigest(), "ledger_sha256": None}
    r = lp.publish(REPO, ident, view_script=REPO / "blender_scripts/qa/phase4_diagnostic_view.py")
    print(json.dumps({k: r[k] for k in ("preview_id", "state", "pid", "queued", "opened", "message") if k in r}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
