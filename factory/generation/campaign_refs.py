"""AF-C1 — a campaign's reference images: resolved, ordered, pinned, shown.

A campaign file names a generator, a policy and a spend ceiling. This
module answers the one question that has to be settled *before* any of
that matters: **exactly which pixels are we about to hand over, in
exactly what order?**

It is the layer between two things that already exist and are not
allowed to change here:

  * ``factory.generation.reference.build_pack`` — the ONE door to a
    reference pixel. It globs nothing, it reads ``MANIFEST.json`` only
    through the tracked package, and it cannot return the
    ``EXCLUDED_FROM_DESIGN_TARGET`` image on any code path. This module
    **consumes** it and never re-implements a line of it;
  * the frozen remote seam, which asks for ``ordered_view_digests`` and
    means *ordered*.

WHY ORDER IS A REFUSAL AND NOT A DETAIL
---------------------------------------

``request_fingerprint`` hashes the view digests **in send order**,
because for a multi-view request the first image is the primary view.
Sorting that list would map two genuinely different generations onto
one fingerprint — and a fingerprint is how this system answers "have I
already paid for this?" after a reboot. So nothing here sorts an
ordered list, ever, and index 0 is checked to be a front view rather
than assumed to be one.

WHY A DIGEST MISMATCH IS A REFUSAL AND NOT A WARNING
-----------------------------------------------------

``expected_view_digests`` pins the bytes Gary looked at when he
approved the campaign. If a rebuilt crop hashes differently, then the
generator is about to be shown pixels nobody reviewed. That is the
quiet failure this pin exists to stop, and the honest response is to
stop, not to log.

NOTHING HERE RESIZES, PADS, LETTERBOXES OR NORMALISES
------------------------------------------------------

Not the crops that are sent, and not the crops on the contact sheet.
Every panel on the sheet is at native pixel scale, which is also *why*
the four views are guaranteed to be at one scale: they are crops of one
sheet and no resampling exists anywhere on the path. The vertical
registration the pack already achieves is **asserted here a second
time**, independently, and a pack that breaks it is refused rather than
stretched into agreement.

NEUTRALITY
----------

This module lives under ``factory/`` and is therefore scanned for
vendor names. It contains none, knows no endpoint, and has no opinion
about which generator is being fed. Everything provider-shaped arrives
as data, from the campaign file. That asymmetry is deliberate: the
campaign, not the code, chooses the generator.

WHAT THIS MODULE APPROVES
--------------------------

Nothing. It proves that a named, ordered, hash-pinned set of images is
the set that was approved, and draws a picture of them so a human can
disagree. ``TECHNICAL_PASS`` is not ``VISUAL_PASS``.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from factory.generation.reference import EXCLUDED_SHA256
from factory.rc1.contracts import RC1Error, digest, file_digest
from factory.rc1.pngio import read_png, write_png

__all__ = [
    "CAMPAIGN_REFS_VERSION",
    "CAMPAIGN_SCHEMA_RELATIVE",
    "SEND_VARIANT",
    "MIN_VIEWS",
    "MAX_VIEWS",
    "DEFAULT_CAPS",
    "CampaignError",
    "CampaignRefused",
    "ResolvedView",
    "ResolvedReferences",
    "repo_root",
    "campaign_path",
    "load_campaign",
    "campaign_refusals",
    "resolve_pack_builder",
    "resolve_references",
    "reference_order_record",
    "redacted_image_line",
    "contact_sheet_layout",
    "contact_sheet_image",
    "write_contact_sheet",
]

CAMPAIGN_REFS_VERSION = "afgen-campaign-refs-0.1.0"
CAMPAIGN_SCHEMA_RELATIVE = "schema/af-campaign-0.1.0.schema.json"

#: The variant that is SENT. The RGBA crops carry a real subject mask,
#: so the concept-sheet backdrop never reaches the generator. The
#: 3-channel `raw` variant exists for eyeballing and is never the
#: payload; sending it would teach the generator that the character has
#: a rectangle of paper welded to his shoulder.
SEND_VARIANT = "rgba"

MIN_VIEWS = 1
MAX_VIEWS = 4

#: OUR caps, recorded as ours. A vendor that documents no request size
#: limit has not granted an unlimited one; it has simply not told us,
#: and a bound we invented must never be recorded as a bound it
#: published. Measured against the BASE64 length, because base64 is
#: what actually travels and it is 4/3 of the file.
DEFAULT_CAPS: Mapping[str, Any] = {
    "max_image_base64_bytes": 8 * 1024 * 1024,
    "max_request_base64_bytes": 20 * 1024 * 1024,
    "source": "OURS",
    "note": ("self-imposed. The provider documents no request-size "
             "limit of its own, so these are recorded as ours and are "
             "never attributed to it."),
}

#: The 3x5 bitmap font is inherited, not re-invented:
#: ``factory.generation.conditioning._GLYPHS``. A board that needs a
#: font file is a board that cannot be produced on a machine without
#: one, and the repository already settled that argument. Two glyphs
#: the inherited table does not carry are added here because view ids
#: contain underscores and a label reading "FIGURE FRONT" when the id
#: is ``figure_front`` is a label that lies about an identifier.
INHERITED_FONT = "factory.generation.conditioning._GLYPHS"


class CampaignError(RC1Error):
    """The caller used this module wrongly. Not a campaign problem."""


class CampaignRefused(Exception):
    """The campaign's references cannot be sent, and here is every
    reason at once.

    Same shape as the frozen seam's :class:`SpendRefused`, and for the
    same reason ``validate.py`` gives: an operator who has to run a
    command four times to find four problems starts disabling checks.
    """

    def __init__(self, reasons: Iterable[str] | str) -> None:
        if isinstance(reasons, str):
            reasons = [reasons]
        self.reasons: tuple[str, ...] = tuple(str(r) for r in reasons)
        if not self.reasons:
            raise ValueError("a refusal must carry at least one reason")
        super().__init__("; ".join(self.reasons))


# ---------------------------------------------------------------------
# Loading and validating the campaign file
# ---------------------------------------------------------------------


def repo_root() -> Path:
    """The checkout this module belongs to."""
    return Path(__file__).resolve().parents[2]


def campaign_path(name_or_path, *, root=None) -> Path:
    """A campaign id or a path, resolved to a file.

    Ids are looked up in ``agents/campaigns/``; anything with a
    separator or a ``.json`` suffix is taken as a path. An id that does
    not resolve is an error naming the directory that was searched,
    because "campaign not found" without the search location is the
    least useful message a CLI can print.
    """
    root = Path(root) if root is not None else repo_root()
    value = str(name_or_path)
    candidate = Path(value)
    if candidate.suffix == ".json" or "/" in value or "\\" in value:
        return candidate if candidate.is_absolute() else (root / candidate)
    return root / "agents" / "campaigns" / f"{value}.json"


def _schema(root: Path) -> dict:
    path = root / CAMPAIGN_SCHEMA_RELATIVE
    if not path.is_file():
        raise CampaignError(f"the campaign schema is missing at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _schema_errors(campaign: Mapping[str, Any], root: Path) -> list[str]:
    """EVERY schema violation, not the first one."""
    try:
        import jsonschema                              # noqa: PLC0415
    except ImportError:                                # pragma: no cover
        return ["jsonschema is not installed; a campaign cannot be "
                "validated and is therefore refused"]
    validator = jsonschema.Draft202012Validator(_schema(root))
    errors = []
    for error in sorted(validator.iter_errors(campaign),
                        key=lambda e: list(e.absolute_path)):
        where = "/".join(str(p) for p in error.absolute_path) or "(root)"
        errors.append(f"campaign schema: {where}: {error.message}")
    return errors


def campaign_refusals(campaign: Mapping[str, Any], *, root=None) -> list[str]:
    """Every reason this campaign file may not be run, in one pass.

    Schema first, then the semantic rules a JSON Schema cannot state:
    slot ids unique, view ids unique, the send order within bounds, and
    a batch limit that can actually cover the slots it declares.
    """
    root = Path(root) if root is not None else repo_root()
    if not isinstance(campaign, Mapping):
        return [f"campaign: must be a JSON object; got "
                f"{type(campaign).__name__}"]

    errors = _schema_errors(campaign, root)

    candidates = campaign.get("candidates")
    if isinstance(candidates, Sequence) and not isinstance(candidates, str):
        seen: dict[str, int] = {}
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, Mapping):
                continue
            slot_id = candidate.get("slot_id")
            if not isinstance(slot_id, str):
                continue
            if slot_id in seen:
                errors.append(
                    f"campaign.candidates[{index}].slot_id: {slot_id!r} is "
                    f"already used by candidates[{seen[slot_id]}]. A slot id "
                    f"is the unit that must never be paid for twice; two "
                    f"slots sharing one id would share one ledger record and "
                    f"one of the two generations would be invisible")
            else:
                seen[slot_id] = index

    reference = campaign.get("reference")
    if isinstance(reference, Mapping):
        ordered = reference.get("ordered_view_ids")
        if isinstance(ordered, Sequence) and not isinstance(ordered, str):
            count = len(ordered)
            if not MIN_VIEWS <= count <= MAX_VIEWS:
                errors.append(
                    f"campaign.reference.ordered_view_ids: {count} view(s); "
                    f"a request carries between {MIN_VIEWS} and {MAX_VIEWS}")
            duplicates = sorted({v for v in ordered if isinstance(v, str)
                                 and ordered.count(v) > 1})
            for view_id in duplicates:
                errors.append(
                    f"campaign.reference.ordered_view_ids: {view_id!r} "
                    f"appears more than once. Sending one image twice is a "
                    f"different request from sending it once and is never "
                    f"what an operator meant")

    limits = campaign.get("limits")
    if isinstance(limits, Mapping) and isinstance(candidates, Sequence) \
            and not isinstance(candidates, str):
        batch_limit = limits.get("batch_limit")
        if isinstance(batch_limit, int) and not isinstance(batch_limit, bool) \
                and batch_limit >= 1 and len(candidates) > batch_limit:
            errors.append(
                f"campaign.limits.batch_limit is {batch_limit} but "
                f"{len(candidates)} candidate slot(s) are declared; the "
                f"campaign could never run to completion and the operator "
                f"should say which of the two numbers is wrong")

    return errors


def load_campaign(name_or_path, *, root=None) -> dict:
    """Read and fully validate a campaign file.

    Refuses with every reason at once. A campaign that does not load is
    never partially usable: the file is the only place a provider, a
    policy and a spend ceiling are chosen together.
    """
    root = Path(root) if root is not None else repo_root()
    path = campaign_path(name_or_path, root=root)
    if not path.is_file():
        raise CampaignRefused(
            f"no campaign file at {path}. Campaign ids resolve to "
            f"{root / 'agents' / 'campaigns'}")
    try:
        campaign = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CampaignRefused(f"{path} is not valid JSON: {exc}") from exc
    errors = campaign_refusals(campaign, root=root)
    if errors:
        raise CampaignRefused(errors)
    campaign = dict(campaign)
    campaign["_source_path"] = str(path)
    return campaign


# ---------------------------------------------------------------------
# The pack builder — resolved by name, never guessed
# ---------------------------------------------------------------------


def resolve_pack_builder(spec: str) -> Callable[..., dict]:
    """``"package.module:function"`` -> the callable.

    The campaign names the door to reference pixels and this function
    opens exactly that one. It does not fall back to a default builder:
    a campaign whose declared builder is missing has a broken record of
    where its pixels came from, and quietly substituting another door
    would destroy the only provenance that matters.
    """
    if not isinstance(spec, str) or ":" not in spec:
        raise CampaignRefused(
            f"reference.pack_builder must be 'module:function'; got {spec!r}")
    module_name, _, attribute = spec.partition(":")
    try:
        module = import_module(module_name)
    except ImportError as exc:
        raise CampaignRefused(
            f"reference.pack_builder {spec!r}: cannot import "
            f"{module_name!r}: {exc}") from exc
    builder = getattr(module, attribute, None)
    if not callable(builder):
        raise CampaignRefused(
            f"reference.pack_builder {spec!r}: {module_name}.{attribute} is "
            f"not callable")
    return builder


# ---------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedView:
    """One image, in its send position, with the numbers behind it."""

    index: int
    view_id: str
    family: str
    path: Path
    sha256: str
    file_bytes: int
    base64_bytes: int
    width: int
    height: int
    channels: int
    alpha_cut: bool
    alpha_cut_reason: str
    alpha_coverage: float
    crop: Mapping[str, int]
    is_front: bool
    # Optional original art, measured separately from the payload copy/crop.
    # Trailing defaults preserve existing positional construction. Neither
    # field participates in reference_digest() or the paid request identity.
    source_path: str = ""
    source_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "view_id": self.view_id,
            "family": self.family,
            "path": self.path.name,
            "sha256": self.sha256,
            "file_bytes": self.file_bytes,
            "base64_bytes": self.base64_bytes,
            "size": [self.width, self.height],
            "channels": self.channels,
            "alpha_cut": self.alpha_cut,
            "alpha_cut_reason": self.alpha_cut_reason,
            "alpha_coverage": self.alpha_coverage,
            "crop": dict(self.crop),
            "is_front": self.is_front,
        }


@dataclass(frozen=True)
class ResolvedReferences:
    """The ordered, verified payload — and the evidence for every claim."""

    campaign_id: str
    pack_dir: Path
    pack_content_digest: str
    sheet_sha256: str
    variant: str
    views: tuple[ResolvedView, ...]
    registration: Mapping[str, Any]
    caps: Mapping[str, Any]
    excluded_proof: Mapping[str, Any]
    pinned: bool

    @property
    def ordered_view_ids(self) -> tuple[str, ...]:
        return tuple(v.view_id for v in self.views)

    @property
    def ordered_view_digests(self) -> tuple[str, ...]:
        return tuple(v.sha256 for v in self.views)

    @property
    def total_base64_bytes(self) -> int:
        return sum(v.base64_bytes for v in self.views)

    @property
    def total_file_bytes(self) -> int:
        return sum(v.file_bytes for v in self.views)

    def image_bytes(self) -> tuple[bytes, ...]:
        """The payload itself, read in send order. Held in memory only."""
        return tuple(v.path.read_bytes() for v in self.views)

    def reference_digest(self) -> str:
        """A PORTABLE identity for this set of images.

        Deliberately NOT the pack's own ``content_digest``. That value
        includes ``reference_gate.package_digest``, which is computed
        over a package carrying ABSOLUTE filesystem paths, so it moves
        when the checkout moves. A slot fingerprint built on it would
        change when the repository is renamed — and the fingerprint's
        entire job is to still answer "have I already paid for this?"
        after a reboot, a move or a re-clone.

        Everything hashed here is content: the source sheet's hash, the
        send order, and the bytes actually sent.
        """
        return digest({
            "reference_digest_version": CAMPAIGN_REFS_VERSION,
            "variant": self.variant,
            "sheet_sha256": self.sheet_sha256,
            "ordered": [
                {"view_id": v.view_id,
                 "sha256": v.sha256,
                 "file_bytes": v.file_bytes,
                 "size": [v.width, v.height],
                 "crop": {k: int(v.crop[k])
                          for k in ("x0", "y0", "x1", "y1")}}
                for v in self.views],
            "excluded_view_digests": sorted(
                self.excluded_proof.get("checked_digests", [])),
        })


def _pack_view(pack: Mapping[str, Any], view_id: str) -> Mapping[str, Any] | None:
    for entry in pack.get("views", ()):
        if entry.get("view") == view_id:
            return entry
    return None


def _is_front(entry: Mapping[str, Any]) -> bool:
    """Is this pack view a front view?

    Read from the pack, never from the position it was placed in. A
    figure view records which turnaround figure it is; a head view is
    named for its direction. Anything else is not a front view, and
    saying so is the point.
    """
    if entry.get("figure") == "front":
        return True
    name = str(entry.get("view", ""))
    return name.split("_")[-1] == "front"


def _registration(views: Sequence[ResolvedView]) -> dict:
    """Measure the vertical registration; do not assume it.

    Grouped by family. Crops of one sheet are already at one scale —
    nothing resamples anywhere on this path — so what is actually being
    asserted is that comparable crops share ONE vertical span, which is
    what lets a consumer pad them onto one canvas without changing the
    character's height in any of them.

    A family whose views disagree is a refusal. Stretching them into
    agreement is the exact failure this check exists to prevent.
    """
    families: dict[str, list[ResolvedView]] = {}
    for view in views:
        families.setdefault(view.family, []).append(view)

    per_family = {}
    violations = []
    for family, members in sorted(families.items()):
        spans = sorted({(int(v.crop["y0"]), int(v.crop["y1"]))
                        for v in members})
        heights = sorted({v.height for v in members})
        entry = {
            "views": [v.view_id for v in members],
            "spans": [{"y0": y0, "y1": y1} for y0, y1 in spans],
            "heights": heights,
            "widths": [v.width for v in members],
            "shares_one_span": len(spans) == 1,
        }
        if len(spans) == 1:
            entry["y0"], entry["y1"] = spans[0]
            entry["height"] = spans[0][1] - spans[0][0]
        else:
            violations.append(
                f"reference registration: the {family!r} views "
                f"{[v.view_id for v in members]} do not share one vertical "
                f"span - measured {entry['spans']}. Refusing rather than "
                f"resizing: a consumer that padded these onto one canvas "
                f"would place the character at a different height in each "
                f"view, and nothing downstream would announce it")
        per_family[family] = entry

    all_spans = sorted({(int(v.crop["y0"]), int(v.crop["y1"]))
                        for v in views})
    return {
        "per_family": per_family,
        "all_views_share_one_span": len(all_spans) == 1,
        "all_spans": [{"y0": y0, "y1": y1} for y0, y1 in all_spans],
        "resampling": "none",
        "native_scale": True,
        "why_scale_is_guaranteed": (
            "every view is a crop of ONE source sheet and no step in "
            "the pack builder or in this module resizes, pads or "
            "letterboxes anything, so all crops are at sheet scale by "
            "construction rather than by correction"),
        "violations": violations,
    }


def resolve_references(campaign: Mapping[str, Any], pack_dir, *,
                       pack: Mapping[str, Any] | None = None,
                       builder: Callable[..., dict] | None = None,
                       caps: Mapping[str, Any] | None = None,
                       build: bool = True,
                       **builder_kwargs: Any) -> ResolvedReferences:
    """Turn ``reference.ordered_view_ids`` into the ordered payload.

    Every refusal reason is collected and raised together. The checks,
    and what each one is actually protecting:

    * **unknown view** — a typo in a campaign must not silently send
      three images where four were meant;
    * **count outside 1..4** — the request shape;
    * **``alpha_cut: false``** when ``require_alpha_cut`` — an unmarked
      bad cut teaches the generator that the character has a rectangle
      of concept sheet welded to his shoulder;
    * **pack-vs-disk digest** — the file on disk is the file the pack
      says it wrote;
    * **disk-vs-``expected_view_digests``** — the bytes are the bytes
      that were approved. A mismatch is a REFUSAL. Generating from
      different pixels than the ones a human signed off is precisely
      the quiet failure the pin exists to stop;
    * **the excluded image** — proven absent by hash, twice over;
    * **payload caps** — measured on the base64 length, which is what
      travels;
    * **vertical registration** — measured per family, refused when
      broken;
    * **index 0 is a front view** — read from the pack, not assumed
      from the position.
    """
    pack_dir = Path(pack_dir)
    reference = campaign.get("reference") or {}
    ordered = list(reference.get("ordered_view_ids") or [])
    caps = dict(caps or DEFAULT_CAPS)

    if pack is None:
        if not build:
            raise CampaignError("resolve_references(build=False) needs a pack")
        builder = builder or resolve_pack_builder(
            reference.get("pack_builder", ""))
        pack = builder(pack_dir, **builder_kwargs)

    reasons: list[str] = []

    if not MIN_VIEWS <= len(ordered) <= MAX_VIEWS:
        reasons.append(
            f"reference.ordered_view_ids: {len(ordered)} view(s) requested; "
            f"a request carries between {MIN_VIEWS} and {MAX_VIEWS}")

    available = [str(v.get("view")) for v in pack.get("views", ())]
    expected = dict(reference.get("expected_view_digests") or {})
    require_alpha = bool(reference.get("require_alpha_cut"))
    excluded_declared = list(
        (campaign.get("rights") or {}).get("excluded_view_digests") or [])
    excluded_checked = sorted(set(excluded_declared) | {EXCLUDED_SHA256})

    views: list[ResolvedView] = []
    for index, view_id in enumerate(ordered):
        entry = _pack_view(pack, view_id)
        if entry is None:
            reasons.append(
                f"reference.ordered_view_ids[{index}]: the pack has no view "
                f"named {view_id!r}; it carries {sorted(available)}")
            continue

        outputs = (entry.get("outputs") or {}).get(SEND_VARIANT)
        if not outputs:
            reasons.append(
                f"{view_id}: the pack declares no {SEND_VARIANT!r} variant; "
                f"only the variant carrying a real subject mask is sent")
            continue

        path = pack_dir / str(outputs["path"])
        if not path.is_file():
            reasons.append(f"{view_id}: {path} is missing from the built pack")
            continue

        on_disk = file_digest(path)
        recorded = str(outputs.get("sha256"))
        if on_disk != recorded:
            reasons.append(
                f"{view_id}: the file on disk hashes to {on_disk[:8]} but the "
                f"pack recorded {recorded[:8]}; the pack and its own outputs "
                f"disagree, so neither can be trusted as evidence")

        pinned_digest = expected.get(view_id)
        if pinned_digest is not None and pinned_digest != on_disk:
            reasons.append(
                f"{view_id}: expected_view_digests pins {pinned_digest[:8]} "
                f"and the rebuilt crop is {on_disk[:8]}. REFUSING. This is "
                f"not a warning: generating from different pixels than the "
                f"ones that were approved is the failure this pin exists to "
                f"stop, and it is invisible in every artifact downstream")

        alpha_ok = bool(entry.get("alpha_cut"))
        if require_alpha and not alpha_ok:
            reasons.append(
                f"{view_id}: require_alpha_cut is set and this view reports "
                f"alpha_cut false ({entry.get('alpha_cut_reason')}). An "
                f"unmarked bad cut sends the concept-sheet backdrop to the "
                f"generator as if it were part of the character")

        if on_disk in excluded_checked:
            reasons.append(
                f"{view_id}: hashes to an EXCLUDED image ({on_disk[:8]}); it "
                f"may never be an input to a generation")

        # A builder may declare original art separately from its output. Do
        # not label the payload/crop hash as the original's hash: they can
        # differ. Relative source paths are explicitly pack-relative.
        source_path = ""
        source_sha256 = ""
        declared_source = entry.get("source_path")
        declared_source_sha = entry.get("source_sha256")
        if declared_source:
            try:
                source = Path(declared_source)
                source = (source if source.is_absolute() else pack_dir / source).resolve()
                source_sha256 = file_digest(source)
                source_path = str(source)
            except (OSError, TypeError, ValueError) as exc:
                reasons.append(f"{view_id}: source_path is not a readable file ({type(exc).__name__})")
            if declared_source_sha is not None and declared_source_sha != source_sha256:
                reasons.append(f"{view_id}: source_sha256 disagrees with the source file")
            if source_sha256 in excluded_checked:
                reasons.append(f"{view_id}: source file hashes to an EXCLUDED image")
        elif declared_source_sha is not None:
            reasons.append(f"{view_id}: source_sha256 has no source_path to verify")

        raw = path.read_bytes()
        size = list(outputs.get("size") or [0, 0])
        views.append(ResolvedView(
            index=index,
            view_id=view_id,
            family=str(entry.get("family", "unknown")),
            path=path,
            sha256=on_disk,
            file_bytes=len(raw),
            base64_bytes=len(base64.b64encode(raw)),
            width=int(size[0]),
            height=int(size[1]),
            channels=int(outputs.get("channels", 4)),
            alpha_cut=alpha_ok,
            alpha_cut_reason=str(entry.get("alpha_cut_reason", "")),
            alpha_coverage=float(entry.get("alpha_coverage", 0.0)),
            crop={k: int(v) for k, v in (entry.get("crop") or {}).items()
                  if isinstance(v, int)},
            is_front=_is_front(entry),
            source_path=source_path,
            source_sha256=source_sha256,
        ))

    unknown_pins = sorted(set(expected) - set(ordered))
    if unknown_pins:
        reasons.append(
            f"reference.expected_view_digests pins {unknown_pins}, which are "
            f"not in ordered_view_ids; a pin on a view that is never sent "
            f"protects nothing and hides the fact that the pinned view was "
            f"dropped")

    if views and not views[0].is_front:
        reasons.append(
            f"reference.ordered_view_ids[0] is {views[0].view_id!r}, which "
            f"the pack does not describe as a front view. Index 0 is the "
            f"AUTHORITATIVE front view for a multi-view request; putting "
            f"another view there is a different request that would look like "
            f"this one in every report")

    registration = _registration(views)
    reasons.extend(registration["violations"])

    over_image = [v for v in views
                  if v.base64_bytes > caps["max_image_base64_bytes"]]
    for view in over_image:
        reasons.append(
            f"{view.view_id}: base64 payload {view.base64_bytes} bytes "
            f"exceeds our per-image cap of {caps['max_image_base64_bytes']} "
            f"({caps['source']})")
    total_b64 = sum(v.base64_bytes for v in views)
    if total_b64 > caps["max_request_base64_bytes"]:
        reasons.append(
            f"total base64 payload {total_b64} bytes exceeds our per-request "
            f"cap of {caps['max_request_base64_bytes']} ({caps['source']})")

    # The pack's own proof, re-read rather than restated. `build_pack`
    # raises if an excluded entry reached it; this checks that the proof
    # is present and says what it is supposed to say, so a pack built by
    # some future builder cannot pass by simply omitting the section.
    proof_entries = list(pack.get("excluded_views_proven_absent") or ())
    sent = {v.sha256 for v in views}
    excluded_proof = {
        "checked_digests": excluded_checked,
        "canonical_excluded": EXCLUDED_SHA256,
        "declared_by_campaign": sorted(excluded_declared),
        "pack_proof_entries": [
            {"path": e.get("path"), "sha256": e.get("sha256"),
             "classification": e.get("classification"),
             "appears_in_design_targets": e.get("appears_in_design_targets"),
             "appears_as_any_view_source": e.get("appears_as_any_view_source")}
            for e in proof_entries],
        "excluded_intersects_payload": sorted(sent & set(excluded_checked)),
        "sheet_sha256_is_excluded": bool(
            str((pack.get("sheet") or {}).get("sha256")) in excluded_checked),
        "what_this_proves": (
            "by hash, that the EXCLUDED_FROM_DESIGN_TARGET image is "
            "neither a source of any view in the pack nor one of the "
            "images about to be sent"),
    }
    if not any(str(e.get("sha256")) == EXCLUDED_SHA256 for e in proof_entries):
        reasons.append(
            f"the pack carries no proof entry for the excluded image "
            f"{EXCLUDED_SHA256[:8]}; the proof this campaign is required to "
            f"make cannot be made")
    for entry in proof_entries:
        if entry.get("appears_in_design_targets") or \
                entry.get("appears_as_any_view_source"):
            reasons.append(
                f"the pack reports that excluded image "
                f"{str(entry.get('sha256'))[:8]} reached it")
    if excluded_proof["sheet_sha256_is_excluded"]:
        reasons.append("the pack's source sheet IS an excluded image")

    if reasons:
        raise CampaignRefused(reasons)

    return ResolvedReferences(
        campaign_id=str(campaign.get("campaign_id", "")),
        pack_dir=pack_dir,
        pack_content_digest=str(pack.get("content_digest", "")),
        sheet_sha256=str((pack.get("sheet") or {}).get("sha256", "")),
        variant=SEND_VARIANT,
        views=tuple(views),
        registration=registration,
        caps=caps,
        excluded_proof=excluded_proof,
        pinned=bool(expected),
    )


def redacted_image_line(view: ResolvedView) -> str:
    """How an image appears in a printed request. Never as bytes."""
    return (f"<{view.view_id} sha256:{view.sha256[:8]} · "
            f"{view.file_bytes} bytes>")


def reference_order_record(resolved: ResolvedReferences) -> dict:
    """The committed statement of what will be sent, and in what order."""
    return {
        "what": ("the ordered, hash-pinned set of reference images a "
                 "campaign will send, and the evidence behind every "
                 "claim about them"),
        "schema_version": CAMPAIGN_REFS_VERSION,
        "campaign_id": resolved.campaign_id,
        "variant": resolved.variant,
        "variant_why": (
            "the RGBA crops carry a real subject mask, so the "
            "concept-sheet backdrop never reaches the generator"),
        "ordering": (
            "SEMANTIC, never sorted. Index 0 is the authoritative front "
            "view. request_fingerprint hashes these digests in this "
            "order, so a reordered pack is a different request and gets "
            "a different fingerprint"),
        "pack_content_digest": resolved.pack_content_digest,
        "pack_content_digest_caveat": (
            "NOT portable. The pack's content_digest includes "
            "reference_gate.package_digest, which is computed over a "
            "package carrying absolute filesystem paths, so it differs "
            "between two checkouts of the same commit. It is recorded "
            "as an observation and is NOT what pins this request"),
        "reference_digest": resolved.reference_digest(),
        "reference_digest_is": (
            "the portable, content-addressed identity of this ordered "
            "image set: source sheet hash + send order + the bytes "
            "actually sent. This is what a slot fingerprint uses"),
        "source_sheet_sha256": resolved.sheet_sha256,
        "pinned_by_campaign": resolved.pinned,
        "views": [v.to_dict() for v in resolved.views],
        "ordered_view_ids": list(resolved.ordered_view_ids),
        "ordered_view_digests": list(resolved.ordered_view_digests),
        "redacted_request_images": [redacted_image_line(v)
                                    for v in resolved.views],
        "payload": {
            "image_count": len(resolved.views),
            "total_file_bytes": resolved.total_file_bytes,
            "total_base64_bytes": resolved.total_base64_bytes,
            "caps": dict(resolved.caps),
        },
        "registration": dict(resolved.registration),
        "excluded_proof": dict(resolved.excluded_proof),
        "resizing": ("none. No step in this module resizes, pads, "
                     "letterboxes or normalises any crop, and none may "
                     "be added"),
        "approves": "NOTHING. Gary is the visual gate.",
    }


# ---------------------------------------------------------------------
# The contact sheet — what Gary looks at before a credit is spent
# ---------------------------------------------------------------------

_INK = (18, 18, 22)
_DIM = (108, 108, 118)
_PAPER = (244, 244, 246)
_AMBER = (150, 96, 8)
_RULE = (196, 122, 20)
_CHECK_A = (216, 216, 222)
_CHECK_B = (188, 188, 196)

_CHECK_PX = 8
_MARGIN = 28
_GUTTER = 24
_HEADER = 104
_LABEL = 84
_CAPTION = 132
_SCALE = 2
_LINE = 4 * _SCALE + 6          # advance + leading for a 3x5 font row


def _glyphs() -> dict:
    """The inherited font, plus the two characters it does not carry."""
    from factory.generation import conditioning       # noqa: PLC0415
    table = dict(conditioning._GLYPHS)                # noqa: SLF001
    table.setdefault("_", ("000", "000", "000", "000", "111"))
    table.setdefault("#", ("101", "111", "101", "111", "101"))
    return table


def _text(canvas: np.ndarray, x: int, y: int, message: str, *,
          scale: int = _SCALE, colour=_INK) -> int:
    """Draw a 3x5 bitmap string. Returns the x cursor after it.

    Local rather than inherited only because the glyph TABLE needed two
    additions and the table is the expensive part; the renderer is
    twelve lines and clipping is this module's business.
    """
    table = _glyphs()
    cursor = int(x)
    height, width = canvas.shape[:2]
    for char in str(message):
        glyph = table.get(char) or table.get(char.upper()) or table[" "]
        for row, bits in enumerate(glyph):
            for col, bit in enumerate(bits):
                if bit != "1":
                    continue
                y0 = int(y) + row * scale
                x0 = cursor + col * scale
                if 0 <= y0 <= height - scale and 0 <= x0 <= width - scale:
                    canvas[y0:y0 + scale, x0:x0 + scale] = colour
        cursor += 4 * scale
    return cursor


def _checkerboard(height: int, width: int) -> np.ndarray:
    """The plate a transparent pixel shows. A bad cut becomes VISIBLE
    here rather than merely reported in a field nobody reads."""
    rows = (np.arange(height) // _CHECK_PX)[:, None]
    cols = (np.arange(width) // _CHECK_PX)[None, :]
    odd = ((rows + cols) % 2).astype(bool)
    out = np.empty((height, width, 3), dtype=np.uint8)
    out[...] = np.asarray(_CHECK_A, dtype=np.uint8)
    out[odd] = np.asarray(_CHECK_B, dtype=np.uint8)
    return out


def _composite_native(path: Path) -> np.ndarray:
    """One crop over the checkerboard, at NATIVE pixel scale.

    No resampling. That is not an optimisation, it is the guarantee:
    the sheet cannot misrepresent the relative scale of four crops it
    never rescaled.
    """
    image = read_png(path)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise CampaignError(f"{path} is not an RGB or RGBA PNG")
    colour = image[:, :, :3].astype(np.float64)
    if image.shape[2] == 4:
        alpha = image[:, :, 3].astype(np.float64)[:, :, None] / 255.0
    else:
        alpha = np.ones(colour.shape[:2] + (1,), dtype=np.float64)
    plate = _checkerboard(colour.shape[0], colour.shape[1]).astype(np.float64)
    return np.rint(colour * alpha + plate * (1.0 - alpha)).astype(np.uint8)


def contact_sheet_layout(resolved: ResolvedReferences) -> dict:
    """Where everything goes. One place, so a test can check the sheet
    says what it claims rather than merely checking that it has ink on
    it.

    Every panel is placed at its NATIVE size. There is no fit-to-width,
    no scale factor and no letterbox anywhere in this function, which
    is why the sheet cannot misrepresent the relative scale of crops it
    never rescaled.
    """
    if not resolved.views:
        raise CampaignError("a contact sheet needs at least one view")
    widths = [v.width for v in resolved.views]
    row_h = max(v.height for v in resolved.views)

    header_lines = _header_lines(resolved)
    caption_lines = _caption_lines(resolved)
    text_width = max(len(line) for line in header_lines + caption_lines)

    body_w = sum(widths) + _GUTTER * (len(widths) - 1)
    width = max(2 * _MARGIN + body_w,
                2 * _MARGIN + text_width * 4 * _SCALE)
    height = _HEADER + row_h + _LABEL + _CAPTION + 2 * _MARGIN
    top = _MARGIN + _HEADER
    bottom = top + row_h

    panels = []
    x = _MARGIN
    for view in resolved.views:
        panels.append({
            "view_id": view.view_id,
            "x": x, "y": top,
            "width": view.width, "height": view.height,
            "label_x": x,
            "label_y": bottom + 12,
            "lines": [line for line, _ in _label_lines(view)],
        })
        x += view.width + _GUTTER

    return {
        "size": [width, height],
        "panel_top": top,
        "panel_bottom": bottom,
        "header": {"x": _MARGIN, "y": _MARGIN, "lines": header_lines},
        "caption": {"x": _MARGIN,
                    "y": height - _MARGIN - _CAPTION + 12,
                    "lines": caption_lines},
        "panels": panels,
        "line_advance": _LINE,
        "text_scale": _SCALE,
        "rule_rows": [top - 3, bottom + 1],
        "scale": "native - no resampling anywhere in this layout",
    }


def contact_sheet_image(resolved: ResolvedReferences) -> np.ndarray:
    """The sheet, as an RGB array. Pure numpy, no Blender, no font file.

    Deterministic by construction: no timestamp, no path, no random
    number and no iteration-order dependence reaches a pixel.
    """
    layout = contact_sheet_layout(resolved)
    width, height = layout["size"]

    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[...] = np.asarray(_PAPER, dtype=np.uint8)

    y = layout["header"]["y"]
    for index, line in enumerate(layout["header"]["lines"]):
        _text(canvas, layout["header"]["x"], y, line,
              colour=_INK if index == 0 else _DIM)
        y += _LINE

    # Registration rules first, panels on top. What stays visible is
    # exactly the part that crosses the gutters and margins -- which is
    # the proof that the crops start and end on the same row.
    for row in layout["rule_rows"]:
        canvas[row:row + 2, _MARGIN // 2:width - _MARGIN // 2] = _RULE

    for view, spec in zip(resolved.views, layout["panels"]):
        panel = _composite_native(view.path)
        h, w = panel.shape[:2]
        if (h, w) != (spec["height"], spec["width"]):
            raise CampaignError(
                f"{view.view_id}: the pack declares {spec['width']}x"
                f"{spec['height']} and the file is {w}x{h}")
        x, top = spec["x"], spec["y"]
        canvas[top - 1:top + h + 1, x - 1:x + w + 1] = (
            _DIM if view.alpha_cut else _AMBER)
        canvas[top:top + h, x:x + w] = panel

        label_y = spec["label_y"]
        for line, colour in _label_lines(view):
            _text(canvas, spec["label_x"], label_y, line, colour=colour)
            label_y += _LINE

    y = layout["caption"]["y"]
    for line in layout["caption"]["lines"]:
        colour = _AMBER if line.startswith("THIS SHEET APPROVES") else _DIM
        _text(canvas, layout["caption"]["x"], y, line, colour=colour)
        y += _LINE
    return canvas


def _header_lines(resolved: ResolvedReferences) -> list[str]:
    return [
        "AF-C1 REFERENCE CONTACT SHEET",
        f"CAMPAIGN {resolved.campaign_id.upper()}",
        ("SEND ORDER IS LEFT TO RIGHT. INDEX 0 IS THE AUTHORITATIVE "
         "FRONT VIEW."),
        (f"{len(resolved.views)} IMAGES, {resolved.variant.upper()}, AT "
         f"NATIVE PIXEL SCALE - NOTHING RESIZED, PADDED OR STRETCHED"),
    ]


def _label_lines(view: ResolvedView) -> list[tuple]:
    return [
        (f"[{view.index}] {view.view_id.upper()}", _INK),
        (f"{view.width} X {view.height} PX", _DIM),
        (f"SHA256 {view.sha256[:8].upper()}", _DIM),
        (f"ALPHA CUT {str(view.alpha_cut).upper()}",
         _DIM if view.alpha_cut else _AMBER),
        (f"CROP Y {view.crop.get('y0')}-{view.crop.get('y1')}", _DIM),
    ]


def _caption_lines(resolved: ResolvedReferences) -> list[str]:
    figure = resolved.registration["per_family"].get("figure") or {}
    span = (f"Y0={figure.get('y0')} Y1={figure.get('y1')} "
            f"({figure.get('height')} PX TALL)"
            if figure.get("shares_one_span") else "MIXED - SEE THE RECORD")
    return [
        f"PACK CONTENT DIGEST {resolved.pack_content_digest.upper()}",
        f"PORTABLE REFERENCE DIGEST {resolved.reference_digest().upper()}",
        f"SOURCE SHEET SHA256 {resolved.sheet_sha256.upper()}",
        f"COMMON VERTICAL SPAN {span}",
        (f"PAYLOAD {resolved.total_file_bytes} BYTES "
         f"({resolved.total_base64_bytes} BASE64) OVER "
         f"{len(resolved.views)} IMAGES"),
        ("THIS SHEET APPROVES NOTHING. IT IS THE PICTURE TO DISAGREE "
         "WITH BEFORE A CREDIT IS SPENT."),
    ]


def write_contact_sheet(resolved: ResolvedReferences, path) -> dict:
    """Write the sheet and return the record that describes it."""
    path = Path(path)
    image = contact_sheet_image(resolved)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, image)
    return {
        "what": ("the reference crops, in send order, each labelled and "
                 "hash-stamped, with transparency shown as a "
                 "checkerboard so a bad cut is visible rather than "
                 "merely reported"),
        "path": str(path),
        "sha256": file_digest(path),
        "bytes": path.stat().st_size,
        "size": [int(image.shape[1]), int(image.shape[0])],
        "font": INHERITED_FONT + " (+ '_' and '#')",
        "renderer": "pure numpy; no Blender, no font file, no resampling",
        "deterministic": ("no timestamp, path, hostname or random number "
                          "reaches a pixel, so two runs are byte-identical"),
        "panel_scale": "native - every panel is the crop at 1:1",
        "approves": "NOTHING.",
    }
