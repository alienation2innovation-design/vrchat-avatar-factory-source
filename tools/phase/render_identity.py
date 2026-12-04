"""AC-2.5 (L-78 finished as a refusing path): which renders may satisfy a production visual-evidence slot.

A board is PRODUCTION only when it was rendered from the candidate's own body blend WITH its full material stack (albedo + baked normal image textures that exist on disk) and every piece WITH its baked albedo and normal.
A flat-clay NPZ body, or a piece drawn in one colour, is a labelled DIAGNOSTIC: it is written as `*.DIAGNOSTIC.png` and its identity record says `satisfies_production_evidence: false`.

  spec_problems(spec)                        why a render spec cannot be a PRODUCTION board (empty = it may)
  build_identity(spec, files, renderer)      the identity record written next to the boards: candidate/component hashes, texture hashes, renderer mode, camera per view, each image's sha256
  board_problems(identity, piece_sha256, evidence_sha256)   why a recorded board cannot satisfy a production evidence slot (used by the SR-16 queue)

`tools/phase/render_board.py` is the launcher that applies spec_problems BEFORE Blender starts, and writes the identity after.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

PRODUCTION = "PRODUCTION_FULL_MATERIAL"
DIAGNOSTIC = "DIAGNOSTIC"


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def spec_problems(spec) -> list:
    out = []
    mode = spec.get("mode", "production")
    if mode == "diagnostic":
        return out                                                    # always allowed, always labelled
    if mode != "production":
        return ["unknown render mode %r (production or diagnostic)" % mode]
    bb = spec.get("body_blend")
    if not bb:
        out.append("production render without body_blend: a bare-geometry body (an NPZ drawn as flat clay) misrepresents a normal-mapped LOD (L-78); name the candidate's body blend, or render with mode=diagnostic")
    elif not Path(bb).is_file():
        out.append("body_blend %r does not exist" % bb)
    for i, pc in enumerate(spec.get("pieces", [])):
        for k in ("albedo", "normal"):
            if not pc.get(k):
                out.append("piece %d (%s) has no %s texture: a one-colour piece is a diagnostic" % (i, Path(pc.get("npz", "?")).name, k))
            elif not Path(pc[k]).is_file():
                out.append("piece %d: %s %r does not exist" % (i, k, pc[k]))
        if not pc.get("npz") or not Path(pc["npz"]).is_file():
            out.append("piece %d: geometry %r does not exist" % (i, pc.get("npz")))
    if not spec.get("pieces"):
        out.append("a board with no pieces shows no candidate")
    return out


def build_identity(spec, files, renderer, body_textures=()):
    mode = PRODUCTION if (spec.get("mode", "production") == "production" and not spec_problems(spec)) else DIAGNOSTIC
    comp = []
    for pc in spec.get("pieces", []):
        comp.append({"npz": pc.get("npz"), "npz_sha256": sha256_file(pc["npz"]) if pc.get("npz") and Path(pc["npz"]).is_file() else None,
                     "albedo": pc.get("albedo"), "normal": pc.get("normal"),
                     "albedo_sha256": sha256_file(pc["albedo"]) if pc.get("albedo") and Path(pc["albedo"]).is_file() else None,
                     "normal_sha256": sha256_file(pc["normal"]) if pc.get("normal") and Path(pc["normal"]).is_file() else None})
    bb = spec.get("body_blend")
    return {"schema": "af-render-identity/2", "mode": mode, "satisfies_production_evidence": mode == PRODUCTION, "renderer": renderer,
            "body": {"blend": bb, "blend_sha256": sha256_file(bb) if bb and Path(bb).is_file() else None, "npz": spec.get("body"),
                     "npz_sha256": sha256_file(spec["body"]) if spec.get("body") and Path(spec["body"]).is_file() else None,
                     "textures": [{"path": t, "sha256": sha256_file(t)} for t in body_textures if Path(t).is_file()]},
            "components": comp, "views": [{"name": v["name"], "file": files[v["name"]], "sha256": sha256_file(files[v["name"]]), "camera": {k: v.get(k) for k in ("target", "dir", "dist", "ortho_scale")},
                                            "reference": {"path": v["reference"], "sha256": sha256_file(v["reference"])} if v.get("reference") else None} for v in spec.get("views", []) if v["name"] in files],
            "resolution": spec.get("res")}


def board_problems(identity, piece_sha256, evidence_sha256) -> list:
    """Why a recorded board cannot satisfy a production evidence slot."""
    if not identity:
        return ["no render identity record beside the board"]
    out = []
    if identity.get("mode") != PRODUCTION or not identity.get("satisfies_production_evidence"):
        out.append("the board is %s, not %s: a diagnostic cannot satisfy a production evidence slot" % (identity.get("mode"), PRODUCTION))
    if not (identity.get("body") or {}).get("blend_sha256"):
        out.append("the board names no body blend hash")
    if not any(c.get("npz_sha256") == piece_sha256 for c in identity.get("components") or []):
        out.append("the board's components do not include the piece that was fitted (piece sha256 not found)")
    if not any(v.get("sha256") == evidence_sha256 for v in identity.get("views") or []):
        out.append("the evidence image is not one of the views the identity recorded (sha256 mismatch)")
    return out
