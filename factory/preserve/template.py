# factory/preserve/template.py
"""The neutral anatomical template (spec 4.3): provenance, the resolver-bound
approval, and the loop-anchored fit.

ONE neutral full-body template, factory-authored or licensed, sealed, with
every one of the seventeen loops and the five subdomain face arrays. It is
approved when -- and only when -- `factory.visualapproval.resolve_visual_approval`
answers VERIFIED_APPROVAL at GATE-LZ-TEMPLATE-ANATOMY-VISUAL for its exact
digest: a live, VERIFIED `decided` row by Gary whose two ceremony receipts
rehash. No file under contracts/templates/ is an approval.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from factory.components import runner
from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused
from factory.preserve import formats, mesh
from factory.preserve.distance import TriangleIndex
from factory.preserve.refusals import refuse

MANIFEST_SCHEMA = "af-preserve-anatomy-template/1"
RECEIPT_SCHEMA = "af-preserve-template-receipt/1"
TEMPLATE_GATE = "GATE-LZ-TEMPLATE-ANATOMY-VISUAL"
TEMPLATE_COMPONENT = "template-anatomy"
REQUIRED_LOOPS = ("crotch", "hip", "waist", "chest", "neck_base", "shoulder_left", "shoulder_right", "elbow_left",
                  "elbow_right", "wrist_left", "wrist_right", "thigh_root_left", "thigh_root_right", "knee_left",
                  "knee_right", "ankle_left", "ankle_right")
SUBDOMAINS = {"torso": ("crotch", "hip", "waist", "chest", "neck_base", "thigh_root_left", "thigh_root_right"),
              "arm_left": ("shoulder_left", "elbow_left", "wrist_left"),
              "arm_right": ("shoulder_right", "elbow_right", "wrist_right"),
              "leg_left": ("thigh_root_left", "knee_left", "ankle_left"),
              "leg_right": ("thigh_root_right", "knee_right", "ankle_right")}
REQUIRED_BOARDS = ("review/clay_front.png", "review/clay_back.png", "review/clay_left.png", "review/clay_right.png")


@dataclass(frozen=True, slots=True)
class Template:
    name: str
    version: str
    candidate_id: str
    V: np.ndarray
    F: np.ndarray
    loops: dict
    faces: dict
    digest: str
    manifest_path: str


@dataclass(frozen=True, slots=True)
class TemplateFit:
    template_digest: str
    subdomain: str
    vertex_ids: np.ndarray
    V_fit: np.ndarray
    F: np.ndarray
    loop_transforms: dict
    contained: bool
    digest: str


def _resolve(repo_root: Path, p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(repo_root) / p


def load_template(manifest_path: Path, repo_root: Path) -> Template:
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        refuse("TEMPLATE_NOT_APPROVED", f"{manifest_path} is absent")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        refuse("TEMPLATE_NOT_APPROVED", f"{manifest_path} is not a template manifest")
    try:
        sealed.verify_digest(doc)
    except FidelityRefused as exc:
        refuse("TEMPLATE_NOT_APPROVED", f"template manifest is not sealed: {exc}")
    prov = doc.get("provenance") or {}
    if prov.get("derived_from_generated_source") is not False:
        refuse("TEMPLATE_NOT_APPROVED", "a template derived from a generated source is not neutral "
               "(spec 4.3: a fused shell carries the garment's silhouette)")
    if (doc.get("claims") or {}).get("reproduces_absent_anatomy") is not False:
        refuse("TEMPLATE_NOT_APPROVED", "a template may not claim to reproduce absent anatomy")
    package = doc.get("package") or {}
    arrays, meta = formats.read_package(_resolve(repo_root, package.get("path", "")))
    if meta["digest"] != package.get("digest"):
        refuse("TEMPLATE_NOT_APPROVED", "template package digest does not match its manifest")
    cid = str(doc.get("candidate_id") or "")
    if not cid.startswith("lord-z-template-") or not cid.endswith(meta["digest"][:8]):
        refuse("TEMPLATE_NOT_APPROVED", f"candidate_id {cid!r} is not bound to package digest {meta['digest'][:8]}")
    loops = {k: np.asarray(v, dtype=np.int64) for k, v in arrays.items() if k.startswith("loop_")}
    faces = {k[len("faces_"):]: np.asarray(v, dtype=np.int64) for k, v in arrays.items() if k.startswith("faces_")}
    missing = [f"loop_{n}" for n in REQUIRED_LOOPS if f"loop_{n}" not in loops]
    if missing:
        refuse("TEMPLATE_NOT_APPROVED", f"template lacks loops {missing}; the full-body template declares all "
               f"{len(REQUIRED_LOOPS)} and none is inferred", missing=missing)
    missing_faces = [f"faces_{n}" for n in SUBDOMAINS if n not in faces]
    if missing_faces:
        refuse("TEMPLATE_NOT_APPROVED", f"template lacks subdomain face arrays {missing_faces}",
               missing=missing_faces)
    return Template(doc["name"], doc["version"], cid, np.asarray(arrays["V"], dtype=np.float64),
                    np.asarray(arrays["F"], dtype=np.int64), loops, faces, doc["digest"], manifest_path.as_posix())


def load_template_receipt(path: Path, repo_root: Path) -> runner.IterationReceipt:
    """The authoring receipt as the runner's receipt VALUE, every member rehashed."""
    path = Path(path)
    if not path.is_file():
        refuse("TEMPLATE_REQUEST_INVALID", f"{path} is absent")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != RECEIPT_SCHEMA:
        refuse("TEMPLATE_REQUEST_INVALID", f"{path} is not a template receipt")
    try:
        sealed.verify_digest(doc)
    except FidelityRefused as exc:
        refuse("TEMPLATE_REQUEST_INVALID", f"template receipt is not sealed: {exc}")
    manifest = _resolve(repo_root, doc["manifest_path"])
    if not manifest.is_file() or hashlib.sha256(manifest.read_bytes()).hexdigest() != doc["manifest_sha256"]:
        refuse("TEMPLATE_REQUEST_INVALID", "the manifest does not rehash to its receipt")
    template = load_template(manifest, repo_root)
    if template.digest != doc["template_digest"] or template.candidate_id != doc["candidate_id"]:
        refuse("TEMPLATE_REQUEST_INVALID", "the receipt names another template")
    staging = _resolve(repo_root, doc["staging_root"])
    for rel, m in doc["members"].items():
        f = staging / Path(*rel.split("/"))
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != m["sha256"]:
            refuse("TEMPLATE_REQUEST_INVALID", f"member {rel} does not rehash to the template receipt", member=rel)
    for rel in REQUIRED_BOARDS:
        if rel not in doc["members"]:
            refuse("TEMPLATE_REQUEST_INVALID", f"the template staging carries no board {rel}", member=rel)
    present = set((doc.get("technical") or {}).get("loops", {}).get("present") or [])
    absent = [f"loop_{n}" for n in REQUIRED_LOOPS if f"loop_{n}" not in present]
    if absent:
        refuse("TEMPLATE_REQUEST_INVALID", f"the technical review does not list {absent}; one full-body template, "
               f"one technical review of all {len(REQUIRED_LOOPS)} loops", absent=absent)
    return runner.IterationReceipt(
        path=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), component_id=TEMPLATE_COMPONENT,
        sequence=0, iteration_id=doc["iteration_id"], candidate_id=doc["candidate_id"],
        candidate_sha256=doc["template_digest"], input_sha256=doc["package"]["digest"],
        plan_sha256=doc["manifest_sha256"], foundation_sha256="0" * 64, staging_root=doc["staging_root"],
        members=doc["members"], technical=doc["technical"], parent_receipt_path=None, defect_path=None,
        producer_git_sha=doc["producer_git_sha"], document=doc)


def require_approved(template: Template, repo_root: Path) -> dict:
    """The one question, asked of the one resolver. Nothing else approves a template."""
    from factory import visualapproval
    answer = visualapproval.resolve_visual_approval(repo_root, "lord-z", TEMPLATE_GATE,
                                                    template.candidate_id, template.digest)
    if answer["resolution"] != visualapproval.VERIFIED_APPROVAL:
        refuse("TEMPLATE_NOT_APPROVED", f"template {template.name} {template.version} ({template.digest[:16]}) "
               f"is {answer['resolution']} at {TEMPLATE_GATE}: {answer.get('why')}",
               resolution=answer["resolution"], gate=TEMPLATE_GATE, candidate_id=template.candidate_id,
               candidate_sha256=template.digest)
    return answer


def _similarity(src: np.ndarray, dst: np.ndarray):
    """Umeyama: scale s, rotation R, translation t with dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3)
    d[2] = np.sign(np.linalg.det(U @ Vt)) or 1.0
    R = U @ np.diag(d) @ Vt
    var = (xs ** 2).sum() / len(src)
    s = float((S * d).sum() / var) if var > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def fit_hidden_anatomy(template: Template, exposed_loops: dict, garment_envelope, absence_regions,
                       *, subdomain: str, ease_m: float, absence_region_points: dict | None = None) -> TemplateFit:
    """Fit ONE subdomain of the full-body template to the exposed loops (the
    authority: the fit is exact on them); loops without a counterpart are
    interpolated along the subdomain's axis, read from the template. Pure
    geometry: the caller asks `require_approved` before any fit of a real
    template becomes a draft (`drafts.construct_missing_surface_draft`)."""
    if subdomain not in SUBDOMAINS:
        refuse("TEMPLATE_LOOP_UNANCHORED", f"{subdomain!r} is not a subdomain of the full-body template "
               f"{sorted(SUBDOMAINS)}", subdomain=subdomain)
    order = SUBDOMAINS[subdomain]
    foreign = sorted(set(exposed_loops) - set(order))
    if foreign:
        refuse("TEMPLATE_LOOP_UNANCHORED", f"exposed loops {foreign} are not loops of subdomain {subdomain!r} "
               f"(its loops are {list(order)})", subdomain=subdomain, foreign=foreign)
    anchored = {n: np.asarray(exposed_loops[n], dtype=np.float64) for n in order if n in exposed_loops}
    if len(anchored) < 2:
        refuse("TEMPLATE_LOOP_UNANCHORED", f"{len(anchored)} loop(s) of subdomain {subdomain!r} anchored; at least "
               f"two exposed loops are needed", anchored=sorted(anchored), subdomain=subdomain)
    # the subdomain: its faces re-indexed locally, its axis read from its first and last loop
    F_sub = template.F[template.faces[subdomain]]
    vertex_ids = np.unique(F_sub)
    local = {int(g): i for i, g in enumerate(vertex_ids)}
    F_local = np.vectorize(local.__getitem__)(F_sub) if F_sub.size else np.zeros((0, 3), np.int64)
    V_sub = template.V[vertex_ids]
    c0 = template.V[template.loops[f"loop_{order[0]}"]].mean(axis=0)
    c1 = template.V[template.loops[f"loop_{order[-1]}"]].mean(axis=0)
    axis = (c1 - c0) / max(float(np.linalg.norm(c1 - c0)), 1e-12)
    axial = {n: float(((template.V[template.loops[f"loop_{n}"]] - c0) @ axis).mean()) for n in order}
    transforms = {}
    for n, dst in anchored.items():
        src = template.V[template.loops[f"loop_{n}"]]
        if dst.ndim != 2 or dst.shape[1] != 3 or len(src) != len(dst):
            refuse("TEMPLATE_LOOP_UNANCHORED", f"exposed loop {n!r} has {len(dst)} points, template {len(src)}",
                   loop=n)
        transforms[n] = _similarity(src, dst)
    keys = sorted(transforms, key=lambda n: axial[n])
    zs = np.array([axial[n] for n in keys])
    V_fit = np.empty_like(V_sub)
    for i, p in enumerate(V_sub):
        z = float((p - c0) @ axis)
        j = int(np.clip(np.searchsorted(zs, z) - 1, 0, len(keys) - 2)) if len(keys) > 1 else 0
        a, b = keys[j], keys[min(j + 1, len(keys) - 1)]
        w = 0.0 if zs[-1] == zs[0] or a == b else float(np.clip((z - axial[a]) / (axial[b] - axial[a]), 0, 1))
        sa, Ra, ta = transforms[a]
        sb, Rb, tb = transforms[b]
        pa = sa * Ra @ p + ta
        pb = sb * Rb @ p + tb
        V_fit[i] = (1 - w) * pa + w * pb
    anchored_local = {n: np.array([local[int(v)] for v in template.loops[f"loop_{n}"]]) for n in anchored}
    for n, dst in anchored.items():
        V_fit[anchored_local[n]] = dst                     # exact on the authority
    env = TriangleIndex(np.asarray(garment_envelope.V, dtype=np.float64),
                        np.asarray(garment_envelope.F, dtype=np.int64))
    dist, face, _, closest = env.closest(V_fit)
    normals = mesh.face_normals(garment_envelope.V, garment_envelope.F)[face]
    signed = np.einsum("ij,ij->i", V_fit - closest, normals)
    anchored_idx = np.concatenate(list(anchored_local.values()))
    on_anchor = np.zeros(len(V_fit), dtype=bool)
    on_anchor[anchored_idx] = True
    # anchored loops sit ON exposed source by construction (they are the
    # transition to it); containment is asked of every other fitted vertex
    outside = (signed > -ease_m) & ~on_anchor
    if outside.any():
        refuse("TEMPLATE_EXCEEDS_ENVELOPE", f"{int(outside.sum())} fitted vertex(es) are outside the "
               f"garment envelope minus {ease_m * 1000:g} mm ease", vertices=np.flatnonzero(outside).tolist()[:200])
    # the fit must MEET the absence regions it is meant to close: every
    # absence-region point lies within ease of some fitted boundary vertex
    boundary = np.unique(mesh.boundary_edges(F_local)) if len(F_local) else np.zeros(0, np.int64)
    for region in absence_regions:
        pts = (absence_region_points or {}).get(region.region_id)
        if pts is None or boundary.size == 0:
            refuse("TEMPLATE_OUTSIDE_ABSENCE_REGION",
                   f"absence region {region.region_id!r} has no points to meet, or the template "
                   f"has no boundary loop", region=region.region_id)
        d = np.linalg.norm(np.asarray(pts, dtype=np.float64)[:, None, :] - V_fit[boundary][None, :, :],
                           axis=2).min(axis=1)
        if d.max() > ease_m:
            refuse("TEMPLATE_OUTSIDE_ABSENCE_REGION",
                   f"the fit is {d.max() * 1000:.2f} mm from absence region {region.region_id!r}",
                   region=region.region_id, max_mm=float(d.max() * 1000))
    digest = sealed.digest_of({"schema": "af-preserve-template-fit/1", "template_digest": template.digest,
                               "subdomain": subdomain,
                               "loops": {n: {"s": s, "t": list(map(float, t))} for n, (s, R, t) in transforms.items()},
                               "ease_m": ease_m,
                               "V_fit_sha256": hashlib.sha256(np.ascontiguousarray(V_fit).tobytes()).hexdigest()})
    return TemplateFit(template.digest, subdomain, vertex_ids, V_fit, F_local,
                       {n: (s, R, t) for n, (s, R, t) in transforms.items()}, True, digest)
