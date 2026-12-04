"""What this provider is allowed to condition on, and the proof of it.

The model consumes images. Which images is a rights question before it
is an engineering one, so this module is the only place in the provider
that turns a reference into a file path, and it refuses rather than
fails when the answer is no.

TWO SOURCES, ONE GATE

1. The multi-view pack produced by the reference lane
   (`reference_pack.json`). Preferred: it carries derived crops, alpha
   cuts and a back view that this provider has no business deriving.
2. A local fallback built from the FROZEN RC1G head crops when that pack
   has not landed. It is deliberately smaller -- head views only, no back
   view -- and it says so in its own record rather than pretending to be
   the pack.

Both go through the same refusal check, and neither may read
`assets/` by hand. `factory.rc1.reference.build_package_from_manifest`
is the one door; it cannot return the EXCLUDED_FROM_DESIGN_TARGET image
on any code path, and every pack must PROVE by hash that the excluded
image was not an input.

A higher similarity score never overrides an originality constraint.
Nothing in this module ranks anything, and nothing downstream of it may
read a refusal as a score.
"""

from __future__ import annotations

import json
from pathlib import Path

#: The conditioning slots the multi-view shape model understands. Order
#: is the model's, not ours, and it is recorded so a later provider that
#: names them differently does not silently reorder anything.
CONDITIONING_ROLES = ("front", "left", "back", "right")

#: WHAT "left" MEANS HERE -- derived, not assumed.
#:
#: A coordinate is meaningless without its view, and a mis-assigned slot
#: produces a plausible mesh that is wrong in a way no metric catches.
#: So this is read out of the upstream preprocessor rather than guessed:
#:
#:     view order: front, front clockwise 90, back, front clockwise 270
#:     {'front': 0, 'left': 1, 'back': 2, 'right': 3}
#:
#: Working that through in this project's frame (+Z up, +X = character
#: left, character faces -Y in the front view):
#:
#:   * the character's left side points along +X;
#:   * "clockwise 90" seen from above (+Z looking down) sends +Y -> +X
#:     -> -Y -> -X, so a point at +X moves to -Y;
#:   * -Y is where the camera is.
#:
#: Therefore slot "left" shows the character's LEFT side, and RC1G's
#: SHEET_PROFILE -- "the character's LEFT profile, facing the viewer's
#: right" -- belongs in it. Anatomical, matching the house rule.
#:
#: If a produced mesh ever comes back mirrored, THIS is the first thing
#: to re-derive; it is written down so that re-derivation is a reading
#: rather than an experiment.
SLOT_CONVENTION = {
    "source": "hy3dgen/shapegen/preprocessors.py, MVImageProcessorV2",
    "verbatim": "view order: front, front clockwise 90, back, "
                "front clockwise 270",
    "conclusion": "slot 'left' shows the character's LEFT side "
                  "(anatomical), so SHEET_PROFILE maps to 'left'",
    "confidence": "MEASURED (read from upstream source, not inferred "
                  "from output)",
}

#: The rights block, carried verbatim. These are TWO gates: authorisation
#: to run a generator on our own source art says nothing about whether
#: the produced character may be sold. Do not compress them into one.
RIGHTS_BLOCK = {
    "reference_ownership": "OWNED_ORIGINAL",
    "exact_reproduction": False,
    "neural_reconstruction_authorization":
        "allowed from owned project reference",
    "commercial_clearance":
        "PENDING - Beeruz protected-character + naming review (LB-17)",
}

PACK_FILENAME = "reference_pack.json"


class ReferenceRefusal(RuntimeError):
    """The provider will not run on the references it was handed.

    A refusal is a first-class outcome and is not a failure. It carries
    every reason at once so one run answers the whole question.
    """

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


# ---------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------

def pack_refusals(pack: dict, *, root=None) -> list[str]:
    """Every reason this pack may not be conditioned on. All at once.

    The check that matters is the third one: an input view whose hash
    appears in the pack's own excluded list. A pack that both declares
    an exclusion and then feeds the excluded image is the exact failure
    this gate exists for, and it is not detectable downstream.
    """
    reasons = []
    if not isinstance(pack, dict):
        return [f"reference pack is {type(pack).__name__}, not an object"]

    excluded = pack.get("excluded_views_proven_absent")
    if not isinstance(excluded, list) or not excluded:
        reasons.append(
            "reference pack does not prove any exclusion: "
            "excluded_views_proven_absent is missing or empty, so the "
            "pack cannot show the EXCLUDED_FROM_DESIGN_TARGET image was "
            "not an input")
        excluded = []

    excluded_hashes = set()
    for item in excluded:
        if isinstance(item, dict) and isinstance(item.get("sha256"), str):
            excluded_hashes.add(item["sha256"])
        elif isinstance(item, str):
            excluded_hashes.add(item)

    views = pack.get("views")
    if not isinstance(views, dict) or not views:
        reasons.append("reference pack declares no views")
        views = {}

    rights = pack.get("rights")
    if not isinstance(rights, dict):
        reasons.append("reference pack carries no rights block")
    else:
        for field, expected in RIGHTS_BLOCK.items():
            if field not in rights:
                reasons.append(f"rights block is missing {field!r}")
            elif rights[field] != expected:
                reasons.append(
                    f"rights block field {field!r} is {rights[field]!r}, "
                    f"expected {expected!r}; this provider will not "
                    f"reinterpret a rights record")

    root = Path(root) if root is not None else None
    for name in sorted(views):
        view = views[name]
        if not isinstance(view, dict):
            reasons.append(f"view {name!r} is not an object")
            continue
        source_sha = view.get("source_sha256")
        if isinstance(source_sha, str) and source_sha in excluded_hashes:
            reasons.append(
                f"view {name!r} derives from {source_sha}, which this "
                f"pack itself lists as EXCLUDED_FROM_DESIGN_TARGET; the "
                f"excluded image may never be an input")
        sha = view.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            reasons.append(f"view {name!r} has no usable sha256")
        if sha in excluded_hashes:
            reasons.append(
                f"view {name!r} IS the excluded image ({sha})")
        rel = view.get("path")
        if not isinstance(rel, str) or not rel:
            reasons.append(f"view {name!r} has no path")
            continue
        if root is not None:
            path = root / rel
            if not path.exists():
                reasons.append(f"view {name!r} is missing at {path}")
    return reasons


def load_pack(path, *, root=None) -> dict:
    """Read a pack and refuse on any violation, all at once."""
    path = Path(path)
    if not path.exists():
        raise ReferenceRefusal([f"reference pack absent at {path}"])
    try:
        pack = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ReferenceRefusal(
            [f"reference pack at {path} is not valid JSON: {exc}"]) from exc
    reasons = pack_refusals(pack, root=root or path.parent)
    if reasons:
        raise ReferenceRefusal(reasons)
    return pack


def conditioning_paths(pack: dict, *, root) -> dict:
    """role -> {"image": path, "mask": path or None}.

    Two shapes are accepted because two lanes produce them. The
    reference lane emits a ready `<view>_rgba.png`; this provider's own
    fallback emits an RGB crop plus a separate single-channel mask,
    because the factory's PNG writer is RGB-only and the runtime
    interpreter is the one that has an imaging library. Composition
    happens there, once, rather than in two places.

    Missing roles are simply absent. The multi-view model accepts a
    subset, and inventing a back view from a front one is exactly the
    hallucination the back view exists to prevent.
    """
    root = Path(root)
    out = {}
    for role in CONDITIONING_ROLES:
        view = pack.get("views", {}).get(role)
        if not isinstance(view, dict):
            continue
        rgba = view.get("rgba_path")
        if rgba:
            out[role] = {"image": root / rgba, "mask": None}
            continue
        rel = view.get("path")
        if not rel:
            continue
        mask = view.get("mask_path")
        out[role] = {
            "image": root / rel,
            "mask": (root / mask) if mask else None,
        }
    return out


# ---------------------------------------------------------------------
# The fallback, used only while the reference lane has not landed
# ---------------------------------------------------------------------

FALLBACK_ROLE_VIEWS = {
    # The turnaround frontal is small (170x182) but it is the cleanest
    # TRUE frontal. The close-up is four times the resolution and is
    # near-frontal WITH A SLIGHT TURN -- feeding it as "front" tilts
    # every conditioned view, so resolution loses to correctness here.
    "front": "SHEET_FRONT",
    # The character's LEFT profile, facing the viewer's right. This is
    # exactly the model's "left" slot -- see SLOT_CONVENTION, which
    # derives that from the upstream preprocessor rather than assuming
    # it.
    "left": "SHEET_PROFILE",
}

#: Deliberately absent, and why. Turnaround figure 3 IS a back view; the
#: reference lane owns deriving its crop, and a crop nobody measured is
#: not something this lane may invent.
FALLBACK_ROLES_ABSENT = {
    "back": "turnaround figure 3 is a back view but RC1G froze no crop "
            "for it; deriving that rectangle belongs to the reference "
            "lane. Conditioning proceeds without it, which means the "
            "model infers the back of the head.",
    "right": "the sheet carries no right-profile view; the turnaround "
             "shows the character's LEFT profile only.",
}


#: An alternative mapping: the close-up alone, as a single view.
#:
#: The close-up is roughly 2.5x the linear resolution of the turnaround
#: frontal, but it is near-frontal WITH A SLIGHT TURN. Feeding it as the
#: "front" of a MULTI-view set would put a turned head against a true
#: profile and ask the model to reconcile two cameras that do not agree.
#: Used ALONE that conflict does not arise, so this trades multi-view
#: coverage for resolution -- a different bet, not a better one, and the
#: pack records which bet it made.
FALLBACK_ROLE_VIEWS_CLOSEUP = {"front": "SHEET_CLOSEUP"}


def _roles_absent(role_views: dict) -> dict:
    """Which conditioning slots this pack does not fill, and why.

    Every absent role carries a reason. An absent back view is the
    difference between a modelled back and an invented one, so it is
    recorded on the pack rather than noticed later by whoever is
    puzzled by the result.
    """
    absent = {role: reason for role, reason in FALLBACK_ROLES_ABSENT.items()
              if role not in role_views}
    for role in CONDITIONING_ROLES:
        if role in role_views or role in absent:
            continue
        absent[role] = (
            f"no {role} view is supplied by this pack; the model infers "
            f"that side")
    return absent


def build_fallback_pack(out_dir, *, repo_root=None,
                        role_views=None, note=None) -> dict:
    """Build a minimal conditioning pack from the FROZEN RC1G crops.

    Every pixel still comes through `build_package_from_manifest`, so
    the exclusion gate is the same one; what is smaller is the coverage,
    not the rights path.

    The alpha cut reuses the RC1G reference SUBJECT masks, which were
    measured for these exact crops and already have the jewelry, the
    joint and the smoke plume resolved. That is the honest cut available
    to this lane -- it is head anatomy only, and it stops at a measured
    head/neck cut, which this record states rather than hides.
    """
    import numpy as np

    from factory.rc1 import reference as R
    from factory.rc1.pngio import write_png
    from factory.rc1g import silhouettes as S
    from factory.rc1g import views as V
    from factory.rc1g.contracts import ViewId

    repo_root = Path(repo_root) if repo_root is not None \
        else Path(V.REPO_ROOT)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    registry = json.loads(
        (repo_root / "assets" / "REGISTRY.json").read_text(
            encoding="utf-8"))
    record_paths = ["assets/REGISTRY.json",
                    "assets/reference/lord-beeruz/MANIFEST.json"]
    rights = R.derive_rights_from_registry(
        registry, "lord-beeruz-references", record_paths)
    package = R.build_package_from_manifest(
        repo_root / "assets" / "reference" / "lord-beeruz" / "MANIFEST.json",
        rights, campaign="beeruz-neural-n1")

    targets = R.design_target_views(package)
    excluded = R.excluded_views(package)
    if not excluded:
        raise ReferenceRefusal([
            "the reference package lists no EXCLUDED_FROM_DESIGN_TARGET "
            "entry, so this pack cannot prove the exclusion held"])
    target_hashes = {entry["sha256"] for entry in targets}
    excluded_hashes = {entry["sha256"] for entry in excluded}
    if target_hashes & excluded_hashes:
        raise ReferenceRefusal([
            "design_target_views returned an excluded hash: "
            f"{sorted(target_hashes & excluded_hashes)}"])

    sheet_sha = V.SHEET_SHA256
    if sheet_sha not in target_hashes:
        raise ReferenceRefusal([
            f"the frozen sheet {sheet_sha} is not among the permitted "
            f"design targets {sorted(target_hashes)}"])

    role_views = dict(role_views or FALLBACK_ROLE_VIEWS)
    views = {}
    for role, view_name in role_views.items():
        view = ViewId[view_name]
        rgb = S.crop_rgb(view)                    # float RGB in [0, 1]
        # The COMMITTED mask, not a fresh extraction: this pack must be
        # bound to the evidence RC1G actually reviewed.
        masks = S.load_masks(view)
        subject = masks["masks"]["subject"].astype(bool)
        height, width = subject.shape

        raw_path = out_dir / f"{role}.png"
        mask_file = out_dir / f"{role}_mask.png"
        write_png(raw_path, rgb)
        write_png(mask_file, subject.astype(np.float64))

        rect = V.view_crop(view)
        views[role] = {
            "view_id": view_name,
            "crop": dict(rect) if isinstance(rect, dict) else rect,
            "crop_origin": "FROZEN in factory/rc1g/views.py; inherited "
                           "verbatim, not derived by this lane",
            "path": raw_path.name,
            "mask_path": mask_file.name,
            "sha256": _sha256(raw_path),
            "mask_sha256": _sha256(mask_file),
            "alpha_cut": True,
            "alpha_cut_mask_digest": S.mask_digest(view),
            "alpha_cut_method":
                "factory.rc1g.silhouettes SUBJECT mask, "
                f"{S.SILHOUETTES_VERSION}. Head anatomy only, stopping "
                "at the measured head/neck cut; jewelry outside the "
                "head outline is excluded and jewelry inside it is not.",
            "subject": "head",
            "source_sha256": sheet_sha,
            "pixels": [int(width), int(height)],
        }

    pack = {
        "pack_version": "afgen-hunyuan-fallback-pack-0.1.0",
        "provenance": "FALLBACK. Built by the runtime lane from the "
                      "FROZEN RC1G head crops because the reference "
                      "lane's pack had not landed. It is NOT that pack "
                      "and must not be recorded as one.",
        "sheet_sha256": sheet_sha,
        "sheet_size": list(V.SHEET_SIZE),
        "subject": "head",
        "views": views,
        "roles_absent": {
            role: reason
            for role, reason in _roles_absent(role_views).items()
        },
        "role_views": dict(role_views),
        "slot_convention": dict(SLOT_CONVENTION),
        "conditioning_note": note,
        "rights": dict(RIGHTS_BLOCK),
        "rights_source": "factory.rc1.reference.derive_rights_from_"
                         "registry(assets/REGISTRY.json, "
                         "lord-beeruz-references)",
        "excluded_views_proven_absent": [
            {"path": entry["path"], "sha256": entry["sha256"],
             "classification": entry["classification"]}
            for entry in excluded
        ],
        "reference_package_digest": R.package_digest(package),
    }
    reasons = pack_refusals(pack, root=out_dir)
    if reasons:
        raise ReferenceRefusal(reasons)
    (out_dir / PACK_FILENAME).write_text(
        json.dumps(pack, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n", encoding="utf-8", newline="\n")
    return pack


def _sha256(path) -> str:
    import hashlib

    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()
