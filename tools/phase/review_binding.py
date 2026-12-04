"""Resolve visual reviews to live candidate, renderer view and approved reference bytes.

These receipts establish provenance, not visual judgment or cryptographic trust in
the renderer. Legacy unbound reviews remain history and cannot authorize work.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_ref(path):
    p = Path(path).resolve()
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def checked(ref, repo, what):
    if not isinstance(ref, dict) or not ref.get("path") or not ref.get("sha256"):
        raise ValueError("%s requires a path and sha256" % what)
    p = Path(ref["path"])
    p = p if p.is_absolute() else Path(repo) / p
    if not p.is_file() or file_ref(p)["sha256"] != ref["sha256"]:
        raise ValueError("%s missing or changed: %s" % (what, p))
    return p.resolve()


def _same(a, b, repo, what):
    if checked(a, repo, what) != checked(b, repo, what) or a["sha256"] != b["sha256"]:
        raise ValueError("%s does not match its renderer binding" % what)


def _render(identity_ref, render_view, rec, repo):
    identity = json.loads(checked(identity_ref, repo, "render identity").read_text(encoding="utf-8"))
    if identity.get("schema") != "af-render-identity/2":
        raise ValueError("unsupported render identity")
    mode = identity.get("mode")
    if mode not in ("DIAGNOSTIC", "PRODUCTION_FULL_MATERIAL"):
        raise ValueError("unsupported render mode")
    components = [c for c in identity.get("components", []) if c.get("npz_sha256") == rec["candidate_sha256"]]
    if not components:
        raise ValueError("render identity does not contain this candidate")
    for c in identity.get("components", []):
        checked({"path": c.get("npz"), "sha256": c.get("npz_sha256")}, repo, "rendered candidate")
        for kind in ("albedo", "normal"):
            if mode == "PRODUCTION_FULL_MATERIAL" or c.get(kind):
                checked({"path": c.get(kind), "sha256": c.get(kind + "_sha256")}, repo, "rendered material " + kind)
    body = identity.get("body") or {}
    for kind in ("blend", "npz"):
        if body.get(kind) or (mode == "PRODUCTION_FULL_MATERIAL" and kind == "blend"):
            checked({"path": body.get(kind), "sha256": body.get(kind + "_sha256")}, repo, "rendered body " + kind)
    for texture in body.get("textures", []):
        checked(texture, repo, "body material")
    views = [v for v in identity.get("views", []) if v.get("name") == render_view]
    if len(views) != 1:
        raise ValueError("render view missing or ambiguous")
    v = views[0]
    if render_view not in (rec["view"], "full_" + rec["view"], "solo_" + rec["view"]):
        raise ValueError("review view does not match rendered view")
    camera = v.get("camera") or {}
    direction = camera.get("dir")
    if not isinstance(direction, list) or len(direction) != 3 or not camera.get("ortho_scale") or not camera.get("dist"):
        raise ValueError("render view has no complete camera")
    x, y, _ = direction
    # Current renderer uses one fixed body coordinate frame. Reject a front
    # camera simply relabelled as back/side; distinct labels are not coverage.
    valid = {"front": y < 0 and abs(x) < abs(y) * .5,
             "back": y > 0 and abs(x) < abs(y) * .5,
             "side": abs(x) > 0 and abs(y) < abs(x) * .5,
             "threeq": x != 0 and y != 0 and .5 <= abs(x / y) <= 2}
    if rec["view"] in valid and not valid[rec["view"]]:
        raise ValueError("render camera does not cover the claimed view")
    _same(v.get("reference"), rec["reference_image"], repo, "reference image")
    image = {"path": v.get("file"), "sha256": v.get("sha256")}
    checked(image, repo, "rendered image")
    return image, identity.get("mode")


def validate(rec, repo):
    """Raise on unbound/stale evidence, including when read from the ledger."""
    from tools.phase import coarse_review as CR
    if rec.get("component") != "trousers" or rec.get("view") not in CR.REFERENCES:
        raise ValueError("no approved reference binding for this component/view")
    approved = Path(CR.REFERENCES[rec["view"]])
    approved = approved if approved.is_absolute() else Path(repo) / approved
    _same(rec["reference_image"], file_ref(approved), repo, "approved reference")
    if rec["reference_image"]["sha256"] == rec["evidence_image"]["sha256"]:
        raise ValueError("candidate evidence cannot be its own reference")
    evidence = rec.get("render_evidence")
    p = checked(evidence, repo, "render_evidence")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") == "af-review-sheet/1":
        if doc.get("view") != rec["view"] or doc.get("candidate_sha256") != rec["candidate_sha256"]:
            raise ValueError("review sheet is for another candidate/view")
        _same(doc.get("image"), rec["evidence_image"], repo, "review sheet")
        _same(doc.get("reference"), rec["reference_image"], repo, "sheet reference")
        renders = doc.get("renders", [])
        if {r.get("view") for r in renders} != {"solo_" + rec["view"], "full_" + rec["view"]} or len(renders) != 2:
            raise ValueError("review sheet must bind isolated and assembled renders")
        images = {}
        for r in renders:
            image, _ = _render(r.get("identity"), r.get("view"), rec, repo)
            images[r["view"].split("_", 1)[0]] = checked(image, repo, "rendered image")
        from PIL import Image, ImageChops
        expected = CR.compose_sheet(approved, images["solo"], images["full"])
        with Image.open(checked(rec["evidence_image"], repo, "review sheet")) as image:
            actual = image.convert("RGB")
        if actual.size != expected.size or ImageChops.difference(actual, expected).getbbox() is not None:
            raise ValueError("review sheet pixels do not contain the bound reference and rendered views")
        return "DIAGNOSTIC"
    else:
        image, mode = _render(evidence, rec.get("render_view"), rec, repo)
        _same(image, rec["evidence_image"], repo, "evidence image")
        return mode
