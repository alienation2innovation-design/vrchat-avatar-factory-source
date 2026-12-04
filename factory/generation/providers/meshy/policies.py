"""Named request policies, including frozen legacy and 7.1 preservation policies.

A POLICY IS NOT A CONFIG
-----------------------
Named, versioned, digested policies. Never one ambiguous settings
object that different callers fill in differently, because then "what
produced this candidate?" is answered by reading a diff. Every
generation records exactly which policy produced it, by id, version and
digest.

**Every field actually sent is recorded, including ones equal to the
vendor's default.** "We did not send it" and "we sent the default"
answer differently the day the vendor changes a default — which is
precisely the situation ``should_remesh`` is in right now.

THE THREE STRUCTURAL REFUSALS
-----------------------------
These are not warnings and there is no flag to switch them off:

The historical policies and their records retain the August 2026 decisions
below. The two 7.1 preservation policies cite October 2026 documentation,
pin standard geometry explicitly and reject all field overrides. Although
the current endpoint documents deprecated ultra_mode, these policies do not
use it and do not purchase an Ultra pass.

1. **A generation payload that omits ``should_remesh`` cannot be
   built.** The two endpoint pages contradict each other about the
   default for our exact configuration (evidence §8). If the
   multi-image reading is right, omitting it silently remeshes the mesh
   we are buying *precisely because we want it raw*, and nothing in the
   response would announce it. So it is always sent, always ``false``.

2. **``ultra_mode`` cannot be attached to a multi-image request.** It
   is documented on ``image-to-3d`` only and is NOT LISTED on
   ``multi-image-to-3d`` (evidence §9). Sending an undocumented field
   to a paid endpoint risks the worst failure mode available: silently
   ignored, while our provenance claims we used it, poisoning every
   later comparison.

3. **An alias is never sent.** ``ai_model`` goes out as the exact
   ``meshy-7``. If a policy is handed an alias it is resolved, and BOTH
   the requested and the sent value are recorded — an alias is a moving
   target and destroys provenance.

IMAGES
------
Data URIs only. Reference art for a protected character is never
published to a public URL to fetch a mesh. The vendor documents **no**
size limit (evidence §12, AMBIGUITY 4), so this module imposes its own
— 8 MB per image, 20 MB per request — and every refusal says out loud
that these are OUR limits, not the vendor's.

Order is semantic: **index 0 is the authoritative FRONT view** for
``meshy-7``, quoted in the evidence file, and it is the reason
``CandidateSlot.ordered_view_digests`` is a sequence rather than a set.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from factory.generation.contracts import (
    GenerationMode,
    GenerationRefusal,
    RefusalCode,
    Subject,
)
from factory.rc1.contracts import canonical_json, digest

from .endpoints import (
    DOCS_VERSION,
    DOCS_VERSION_71,
    Endpoint,
    MODEL_ALIASES,
    MODEL_MESHY_7,
    MODEL_MESHY_71,
    MODEL_SMART_TOPOLOGY,
    resolve_model,
)

#: OUR limit, not the vendor's. Applied to the base64 data URI, because
#: that is what actually travels.
MAX_IMAGE_BYTES = 8 * 1024 * 1024

#: OUR limit, not the vendor's. Applied to the serialised request body.
MAX_REQUEST_BYTES = 20 * 1024 * 1024

#: The vendor's documented input formats.
ACCEPTED_IMAGE_MIME = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
}

#: Index 0 is the primary (front) view for ``meshy-7``. Quoted in
#: ``C1-API-EVIDENCE.md`` §12; the whole ordering discipline rests on it.
FRONT_VIEW_INDEX = 0

__all__ = [
    "MAX_IMAGE_BYTES", "MAX_REQUEST_BYTES", "FRONT_VIEW_INDEX",
    "PolicyViolation", "RequestPolicy", "BuiltPayload",
    "POLICIES", "policy", "policy_records", "slot_policy_id",
    "POLICY_SLOT_IDS",
    "build_payload", "build_data_uri", "sniff_mime", "payload_refusals",
    "CapabilityProbe", "CAPABILITY_PROBES", "probe", "probe_records",
    "LIVE1_POLICY_ID", "HAND_HIGH_QUALITY", "ARM_HIGH_QUALITY",
    "PRESERVE_71_FULL_FIGURE", "PRESERVE_71_HAND",
    "preserve_policy_refusals",
]

LIVE1_POLICY_ID = "MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE"


class PolicyViolation(GenerationRefusal):
    """A payload that must not be built. Carries every reason at once."""

    def __init__(self, reasons: Sequence[str]) -> None:
        super().__init__(list(reasons), RefusalCode.INVALID_REQUEST)


# ---------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------


def sniff_mime(data: bytes) -> str | None:
    """The image type from its magic bytes, or ``None`` if unaccepted.

    Sniffed rather than declared. A caller that says "png" about a
    ``.webp`` renamed by a file manager would otherwise get a 400 from
    a paid endpoint instead of a refusal here.
    """
    if not isinstance(data, (bytes, bytearray)):
        return None
    blob = bytes(data)
    for magic, mime in ACCEPTED_IMAGE_MIME.items():
        if blob.startswith(magic):
            return mime
    return None


def build_data_uri(data: bytes) -> str:
    """A base64 data URI. The only way an image reaches this vendor."""
    mime = sniff_mime(data)
    if mime is None:
        raise PolicyViolation([
            "image: only PNG and JPEG are accepted by this endpoint; the "
            "bytes supplied match neither magic number"])
    return f"data:{mime};base64," + base64.b64encode(bytes(data)).decode(
        "ascii")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


# ---------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class RequestPolicy:
    """One named, versioned, digested way to ask for a generation."""

    policy_id: str
    version: str
    endpoint: Endpoint
    mode: GenerationMode
    subject: Subject
    #: Every field this policy sends, exactly as it sends it.
    fields: Mapping[str, Any]
    #: field -> the one-line reason it is absent ON PURPOSE.
    omitted: Mapping[str, str]
    min_images: int
    max_images: int
    #: False for a policy that is DEFINED but must not run this wave.
    callable_this_wave: bool
    #: The published price for one call under this policy, or UNKNOWN.
    projected_credits: int | None
    #: True only for the one policy LIVE-1 uses.
    is_live1: bool = False
    #: Fields a caller may supply per request (never policy state).
    per_request_fields: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    # Keep existing policy digests frozen while new policies cite newer docs.
    docs_version: str = DOCS_VERSION

    @property
    def is_multi_image(self) -> bool:
        return self.endpoint is Endpoint.MULTI_IMAGE_TO_3D

    @property
    def is_generation(self) -> bool:
        """Does this policy buy a NEW mesh from images?

        ``remesh`` costs credits too, but it transforms a mesh we
        already own, so the ``should_remesh`` rule does not apply to it.
        """
        return self.endpoint in (Endpoint.MULTI_IMAGE_TO_3D,
                                 Endpoint.IMAGE_TO_3D)

    def record(self) -> dict[str, Any]:
        """The policy as data. This is what the digest is taken over."""
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "docs_version": self.docs_version,
            "endpoint": self.endpoint.value,
            "mode": self.mode.value,
            "subject": self.subject.value,
            "fields_sent": dict(sorted(self.fields.items())),
            "fields_omitted_on_purpose": dict(sorted(self.omitted.items())),
            "per_request_fields": list(self.per_request_fields),
            "min_images": int(self.min_images),
            "max_images": int(self.max_images),
            "front_view_index": FRONT_VIEW_INDEX,
            "callable_this_wave": bool(self.callable_this_wave),
            "is_live1_policy": bool(self.is_live1),
            "projected_credits": self.projected_credits,
            "our_size_limits": {
                "max_image_bytes": MAX_IMAGE_BYTES,
                "max_request_bytes": MAX_REQUEST_BYTES,
                "whose": "OURS. The vendor documents no size limit "
                         "(C1-API-EVIDENCE AMBIGUITY 4)",
            },
            "notes": list(self.notes),
        }

    def digest(self) -> str:
        return digest(self.record())

    def with_fields(self, **overrides: Any) -> "RequestPolicy":
        """A variant. Version is the caller's problem, not a default.

        Deliberately does not bump the version for you: a policy whose
        fields changed but whose version did not is a provenance lie,
        and making that a manual act is how it stays visible.
        """
        merged = dict(self.fields)
        merged.update(overrides)
        return RequestPolicy(
            policy_id=self.policy_id, version=self.version,
            endpoint=self.endpoint, mode=self.mode, subject=self.subject,
            fields=merged, omitted=dict(self.omitted),
            min_images=self.min_images, max_images=self.max_images,
            callable_this_wave=self.callable_this_wave,
            projected_credits=self.projected_credits, is_live1=self.is_live1,
            per_request_fields=self.per_request_fields, notes=self.notes,
            docs_version=self.docs_version)


_MULTI_IMAGE_OMISSIONS = {
    "ultra_mode": "NOT LISTED on the multi-image endpoint (evidence §9); "
                  "sending an undocumented field to a paid endpoint could "
                  "be silently ignored while provenance claims we used it",
    "topology": "meaningless without a remesh, and should_remesh is false",
    "target_polycount": "meaningless without a remesh, and should_remesh "
                        "is false",
    "decimation_mode": "meaningless without a remesh, and should_remesh "
                       "is false",
    "texture_prompt": "a second conditioning channel we have not evaluated",
    "texture_image_url": "a second conditioning channel we have not "
                         "evaluated",
    "texture_image_urls": "a second conditioning channel we have not "
                          "evaluated",
    "model_type": "NOT LISTED on the multi-image endpoint (evidence §10)",
    "input_task_id": "this policy creates a task from images, not from an "
                     "existing one",
    "origin_at": "not used; the factory owns its own framing",
    "save_pre_remeshed_model": "meaningless without a remesh",
}

#: The LIVE-1 policy. The exact field list is frozen in the lane brief.
MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE = RequestPolicy(
    policy_id=LIVE1_POLICY_ID,
    version="1.0.0",
    endpoint=Endpoint.MULTI_IMAGE_TO_3D,
    mode=GenerationMode.MULTI_VIEW,
    subject=Subject.FULL_FIGURE,
    fields={
        "ai_model": MODEL_MESHY_7,
        "should_texture": True,
        "enable_pbr": True,
        "texture_resolution": "4k",
        "image_enhancement": True,
        "remove_lighting": True,
        "should_remesh": False,
        "pose_mode": "a-pose",
        "target_formats": ["glb"],
        "alpha_thumbnail": True,
        "multi_view_thumbnails": True,
        "moderation": False,
        "auto_size": False,
    },
    omitted=_MULTI_IMAGE_OMISSIONS,
    min_images=1, max_images=4,
    callable_this_wave=True,
    projected_credits=30,
    is_live1=True,
    notes=(
        "image_urls carries 4 base64 data URIs in the campaign's send "
        "order; index 0 is the authoritative FRONT view for meshy-7.",
        "remove_lighting=true: the multi-image page states meshy-7 "
        "supports it, and a VRChat avatar is lit in-world, so baked "
        "highlights in the base colour are a defect either way "
        "(evidence AMBIGUITY 3).",
        "should_remesh=false is sent EXPLICITLY because the two endpoint "
        "pages disagree about the default for meshy-7 (AMBIGUITY 2).",
    ),
)

#: Head crops. Diagnostic, and NOT the LIVE-1 policy.
HEAD_HIGH_QUALITY = RequestPolicy(
    policy_id="MESHY_HEAD_HIGH_QUALITY",
    version="1.0.0",
    endpoint=Endpoint.MULTI_IMAGE_TO_3D,
    mode=GenerationMode.MULTI_VIEW,
    subject=Subject.HEAD,
    fields={
        "ai_model": MODEL_MESHY_7,
        "should_texture": True,
        "enable_pbr": True,
        "texture_resolution": "4k",
        "image_enhancement": True,
        "remove_lighting": True,
        "should_remesh": False,
        # Empty, not absent: a head crop has no full-body pose to
        # request, and sending "" records that we made that choice.
        "pose_mode": "",
        "target_formats": ["glb"],
        "alpha_thumbnail": True,
        "multi_view_thumbnails": True,
        "moderation": False,
        "auto_size": False,
    },
    omitted=_MULTI_IMAGE_OMISSIONS,
    min_images=1, max_images=4,
    callable_this_wave=True,
    projected_credits=30,
    notes=(
        "DIAGNOSTIC, not LIVE-1. A head generated from crops is a "
        "different sample from a head that arrived on a full figure, and "
        "the two must never be compared as if they were the same run.",
    ),
)

#: Hand views. A PART, like the head crop, and NOT the LIVE-1 policy.
HAND_HIGH_QUALITY = RequestPolicy(
    policy_id="MESHY_HAND_HIGH_QUALITY",
    version="1.0.0",
    endpoint=Endpoint.MULTI_IMAGE_TO_3D,
    mode=GenerationMode.MULTI_VIEW,
    subject=Subject.HAND,
    fields={
        "ai_model": MODEL_MESHY_7,
        "should_texture": True,
        "enable_pbr": True,
        "texture_resolution": "4k",
        "image_enhancement": True,
        "remove_lighting": True,
        "should_remesh": False,
        # Empty, not absent, for the same reason as the head crop: a
        # hand has no full-body pose to request, and sending "" records
        # that the choice was made rather than forgotten.
        "pose_mode": "",
        "target_formats": ["glb"],
        "alpha_thumbnail": True,
        "multi_view_thumbnails": True,
        "moderation": False,
        "auto_size": False,
    },
    omitted=_MULTI_IMAGE_OMISSIONS,
    min_images=1, max_images=4,
    callable_this_wave=True,
    projected_credits=30,
    notes=(
        "Field-for-field the head policy with a different subject. That "
        "is deliberate: the head is the only PART this factory has ever "
        "generated successfully, and copying its request rather than "
        "inventing one keeps the hand on the method that worked.",
        "SUBJECT MATTERS TO THE LEDGER, not to the vendor. The request "
        "body is identical either way; recording it as HAND is what "
        "stops a hand sample being compared against a head sample "
        "later.",
        "NOT LIVE-1, and it inherits no spend authorisation from it. "
        "Defining a policy authorises nothing -- a call needs a "
        "campaign, a ceiling, a confirm token and an empty "
        "submit_refusals().",
    ),
)

#: Arm views. A PART, like the head crop and the hand, and NOT LIVE-1.
ARM_HIGH_QUALITY = RequestPolicy(
    policy_id="MESHY_ARM_HIGH_QUALITY",
    version="1.0.0",
    endpoint=Endpoint.MULTI_IMAGE_TO_3D,
    mode=GenerationMode.MULTI_VIEW,
    subject=Subject.ARM,
    fields={
        "ai_model": MODEL_MESHY_7,
        "should_texture": True,
        "enable_pbr": True,
        "texture_resolution": "4k",
        "image_enhancement": True,
        "remove_lighting": True,
        "should_remesh": False,
        # Empty, not absent, for the same reason as the head crop and
        # the hand: one arm has no full-body pose to request, and
        # sending "" records that the choice was made rather than
        # forgotten.
        "pose_mode": "",
        "target_formats": ["glb"],
        "alpha_thumbnail": True,
        "multi_view_thumbnails": True,
        "moderation": False,
        "auto_size": False,
    },
    omitted=_MULTI_IMAGE_OMISSIONS,
    min_images=1, max_images=4,
    callable_this_wave=True,
    projected_credits=30,
    notes=(
        "Field-for-field the HAND policy with a different subject, and the "
        "hand policy was field-for-field the head's. That chain is "
        "deliberate: the head and the hand are the only PARTS this factory "
        "has ever generated successfully, and copying the request that "
        "worked rather than inventing one keeps the arm on the method that "
        "worked.",
        "ONE SIDE PER CALL. The left and right arms are separate subjects "
        "and separate campaigns. Nothing here mirrors an arm, because a "
        "mirrored measurement is not a measurement -- the fabricated Left "
        "thumb that was mirrored onto the Right is the recorded reason.",
        "SUBJECT MATTERS TO THE LEDGER, not to the vendor. The request body "
        "is identical either way; recording it as ARM is what stops an arm "
        "sample being compared against a hand or a full-figure sample later.",
        "NOT LIVE-1, and it inherits no spend authorisation from it. "
        "Defining a policy authorises nothing -- a call needs a campaign, a "
        "ceiling, a confirm token and an empty submit_refusals().",
    ),
)

CUFF_HIGH_QUALITY = RequestPolicy(
    policy_id="MESHY_CUFF_HIGH_QUALITY",
    version="1.0.0",
    endpoint=ARM_HIGH_QUALITY.endpoint,
    mode=ARM_HIGH_QUALITY.mode,
    subject=Subject.CUFF,
    fields=dict(ARM_HIGH_QUALITY.fields),
    omitted=dict(ARM_HIGH_QUALITY.omitted),
    min_images=1, max_images=4,
    callable_this_wave=True,
    projected_credits=30,
    notes=(
        "The REQUEST BODY IS MESHY_ARM_HIGH_QUALITY's, field for field "
        "(tested). Only the policy id and the subject differ, so the ledger "
        "can tell a cuff sample from an arm sample and the arm digest stays "
        "frozen.",
        "FAIL-CLOSED BY CONSTRUCTION. Defining this policy authorises nothing. "
        "provider.validate_plan (which submit() runs before it opens a "
        "socket) routes every plan under this policy through "
        "factory.generation.cuff_gate: it refuses without a recorded Gary "
        "approval of the exact reference bytes, without an exact credit "
        "authorisation and confirm token, for more than one side per task, "
        "for a slot whose side the authorisation does not name, and for a "
        "second submission.",
        "ONE SIDE PER TASK. Left and right are separate subjects and "
        "separate slots. Nothing mirrors a cuff, an image or a mesh.",
        "NO AUTOMATIC RETRY. A second attempt is a new slot under a new, "
        "separate authorisation.",
    ),
)

#: The single-reference fallback. The one place ``ultra_mode`` is legal.
SINGLE_IMAGE_HIGH_QUALITY = RequestPolicy(
    policy_id="MESHY_SINGLE_IMAGE_HIGH_QUALITY",
    version="1.0.0",
    endpoint=Endpoint.IMAGE_TO_3D,
    mode=GenerationMode.SINGLE_IMAGE,
    subject=Subject.FULL_FIGURE,
    fields={
        "ai_model": MODEL_MESHY_7,
        "should_texture": True,
        "enable_pbr": True,
        "texture_resolution": "4k",
        "should_remesh": False,
        "target_formats": ["glb"],
        # Documented on THIS endpoint, default false. Sent explicitly at
        # its default so provenance says "we chose off", not "we forgot".
        "ultra_mode": False,
    },
    omitted={
        "remove_lighting": "the image-to-3d page states it is supported "
                           "only for meshy-6, and this policy sends "
                           "meshy-7; the multi-image page disagrees "
                           "(AMBIGUITY 3), so it is omitted here and a "
                           "capability probe is left open",
        "model_type": "reserved for the smart-topology policy",
        "target_polycount": "meaningless without a remesh or "
                            "smart-topology",
        "topology": "meaningless without a remesh",
        "input_task_id": "this policy creates a task from an image",
    },
    min_images=1, max_images=1,
    callable_this_wave=True,
    projected_credits=30,
    notes=(
        "FALLBACK, used when exactly one good reference exists. N3 "
        "measured that a single hi-res view fed ALONE is the only "
        "conditioning that produced a solid, so this is not a lesser "
        "policy, it is a different experiment.",
        "Its field set is limited to what C1-API-EVIDENCE attests for "
        "image-to-3d. Multi-image fields were NOT carried across "
        "without evidence that this endpoint documents them.",
        "ultra_mode is +5 credits (35 total) when enabled; the "
        "projected_credits recorded here is for the default, off.",
    ),
)

#: DEFINED, NEVER CALLED THIS WAVE.
REMESH = RequestPolicy(
    policy_id="MESHY_REMESH",
    version="1.0.0",
    endpoint=Endpoint.REMESH,
    mode=GenerationMode.MULTI_VIEW,
    subject=Subject.FULL_FIGURE,
    fields={"target_formats": ["glb"]},
    omitted={
        "topology": "not chosen; nothing has been remeshed and no "
                    "evidence exists to choose from",
        "target_polycount": "not chosen; see topology",
        "resize_height": "the factory owns its own scale normalisation",
    },
    min_images=0, max_images=0,
    callable_this_wave=False,
    projected_credits=5,
    per_request_fields=("input_task_id",),
    notes=(
        "DEFINED SO THE POST-CHAMPION STAGE HAS IT. Never called before "
        "Gary's visual gate. Remeshing the shape oracle is the exact "
        "thing should_remesh=false exists to prevent.",
    ),
)

#: DEFINED, NEVER CALLED THIS WAVE.
SMART_TOPOLOGY = RequestPolicy(
    policy_id="MESHY_SMART_TOPOLOGY",
    version="1.0.0",
    endpoint=Endpoint.IMAGE_TO_3D,
    mode=GenerationMode.SINGLE_IMAGE,
    subject=Subject.FULL_FIGURE,
    fields={
        "model_type": "smart-topology",
        "ai_model": MODEL_SMART_TOPOLOGY,
        "target_polycount": 4000,
        "should_remesh": False,
        "target_formats": ["glb"],
    },
    omitted={
        "ultra_mode": "documented for meshy-7; this policy sends a "
                      "smart-topology model",
        "should_texture": "not evaluated for this model",
        "enable_pbr": "not evaluated for this model",
    },
    min_images=1, max_images=1,
    callable_this_wave=False,
    projected_credits=None,
    notes=(
        "DEFINED, NEVER CALLED THIS WAVE.",
        "Smart Topology is model_type, NOT a remesh option, and it is "
        "listed on image-to-3d only. A multi-image champion therefore "
        "CANNOT have smart topology applied to it directly (evidence "
        "§10). Nobody should discover that while holding an approved "
        "champion.",
        "projected_credits is UNKNOWN: the published price list has no "
        "smart-topology line, and UNKNOWN is not 0.",
    ),
)

_PRESERVE_71_FIELDS = {
    "ai_model": MODEL_MESHY_71,
    "geometry_resolution": "standard",
    "should_texture": True,
    "enable_pbr": True,
    "texture_resolution": "4k",
    "image_enhancement": False,
    "remove_lighting": True,
    "should_remesh": False,
    "target_formats": ["glb"],
    "alpha_thumbnail": True,
    "multi_view_thumbnails": True,
    "moderation": True,
    "auto_size": False,
}
_PRESERVE_71_OMISSIONS = {
    "ultra_mode": "deprecated; geometry_resolution explicitly selects standard",
    "topology": "no remesh requested",
    "target_polycount": "no remesh requested; output triangle count is not promised",
    "decimation_mode": "no remesh requested",
    "texture_prompt": "approved images are the only conditioning input",
    "texture_image_url": "approved images are the only conditioning input",
    "texture_image_urls": "approved images are the only conditioning input",
    "input_task_id": "reference bytes are hash-bound locally",
    "origin_at": "factory measures and places the model; auto_size is false",
    "save_pre_remeshed_model": "no remesh requested",
}

PRESERVE_71_FULL_FIGURE = RequestPolicy(
    policy_id="MESHY_71_PRESERVE_FULL_FIGURE", version="1.0.0",
    endpoint=Endpoint.MULTI_IMAGE_TO_3D, mode=GenerationMode.MULTI_VIEW,
    subject=Subject.FULL_FIGURE,
    fields={**_PRESERVE_71_FIELDS, "pose_mode": "a-pose"},
    omitted=_PRESERVE_71_OMISSIONS, min_images=1, max_images=4,
    callable_this_wave=True, projected_credits=30, docs_version=DOCS_VERSION_71,
    notes=("Exact 7.1 pin; standard geometry and 4k PBR textures. No Ultra, "
           "remesh or auto-rig operation is purchased.",
           "Image enhancement is disabled; lighting removal is explicit. "
           "This requests appearance preservation, not a guarantee of likeness.",
           "No emission map is produced by Meshy 7.1. Approval and spending "
           "authority remain candidate- and campaign-specific."),
)
PRESERVE_71_HAND = RequestPolicy(
    policy_id="MESHY_71_PRESERVE_HAND", version="1.0.0",
    endpoint=Endpoint.MULTI_IMAGE_TO_3D, mode=GenerationMode.MULTI_VIEW,
    subject=Subject.HAND,
    fields={**_PRESERVE_71_FIELDS, "pose_mode": ""},
    omitted=_PRESERVE_71_OMISSIONS, min_images=1, max_images=4,
    callable_this_wave=True, projected_credits=30, docs_version=DOCS_VERSION_71,
    notes=("A separately generated hand; no full-body pose is applied.",
           "Exact 7.1 pin; standard geometry and 4k PBR textures. No Ultra, "
           "remesh or auto-rig operation is purchased.",
           "Generation does not establish digit anatomy, wrist fit or motion; "
           "those require inspection of the actual result."),
)
_PRESERVE_71 = (PRESERVE_71_FULL_FIGURE, PRESERVE_71_HAND)


def preserve_policy_refusals(policy_id: str, endpoint: Endpoint,
                             fields: Mapping[str, Any]) -> list[str]:
    """The priced preservation policies are exact, not override templates.

    Called both before construction and independently at the submit boundary.
    Canonical JSON also distinguishes booleans from numeric lookalikes.
    Historical policies retain their existing construction semantics.
    """
    chosen = next((p for p in _PRESERVE_71
                   if p.policy_id.lower() == policy_id.lower()), None)
    if chosen is None:
        return []
    if endpoint != chosen.endpoint or canonical_json(fields) != canonical_json(chosen.fields):
        return [f"policy {chosen.policy_id!r} requires its exact pinned fields "
                "and endpoint; aliases and field overrides are unsupported. "
                "Define a reviewed, priced policy for a different request"]
    return []


POLICIES: Mapping[str, RequestPolicy] = {
    p.policy_id: p for p in (
        MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE,
        HEAD_HIGH_QUALITY,
        HAND_HIGH_QUALITY,
        ARM_HIGH_QUALITY,
        CUFF_HIGH_QUALITY,
        SINGLE_IMAGE_HIGH_QUALITY,
        REMESH,
        SMART_TOPOLOGY,
        *_PRESERVE_71,
    )
}


def policy(policy_id: str) -> RequestPolicy:
    """One policy by id. Refuses an unknown id rather than defaulting."""
    found = POLICIES.get(policy_id)
    if found is None:
        raise PolicyViolation([
            f"no request policy is named {policy_id!r}; defined policies "
            f"are {', '.join(sorted(POLICIES))}"])
    return found


def slot_policy_id(policy_obj: "RequestPolicy | str") -> str:
    """The id a :class:`CandidateSlot` may carry for this policy.

    The frozen contract's id pattern is lowercase
    (``^[a-z0-9][a-z0-9._-]{1,62}$``) and the policy ids in this lane's
    brief are uppercase constants. Those are two naming worlds, and the
    bridge between them is published here as ONE function rather than
    left to each caller to lowercase in passing — a slot whose
    ``policy_id`` does not map back to a named policy is a fingerprint
    nobody can explain.

    Both values are recorded: the policy record keeps the uppercase id,
    ``policy_records.json`` publishes this mapping, and the slot carries
    the slug.
    """
    raw = policy_obj if isinstance(policy_obj, str) else policy_obj.policy_id
    return str(raw).lower()


#: policy id -> the slug a slot carries. Published so the campaign lane
#: and this provider cannot disagree about a fingerprint input.
POLICY_SLOT_IDS: Mapping[str, str] = {
    pid: pid.lower() for pid in POLICIES
}


def policy_records() -> dict[str, Any]:
    """The lane's ``policy_records.json``."""
    return {
        "what": "every named request policy this provider can send, with "
                "every field it sends and every field it omits on purpose",
        "docs_version": DOCS_VERSION,
        "live1_policy_id": LIVE1_POLICY_ID,
        "rules_that_cannot_be_switched_off": [
            "a generation payload that omits should_remesh cannot be built",
            "ultra_mode cannot be attached to a multi-image request",
            "ai_model is sent as an exact model id; an alias is resolved "
            "and both values are recorded",
            "images travel as base64 data URIs only, never as public URLs",
        ],
        "policies": {pid: {**POLICIES[pid].record(),
                           "policy_digest": POLICIES[pid].digest(),
                           "slot_policy_id": POLICY_SLOT_IDS[pid]}
                     for pid in sorted(POLICIES)},
        "slot_policy_ids": dict(sorted(POLICY_SLOT_IDS.items())),
        "why_slot_policy_ids_exist": (
            "remote_contract's id pattern is lowercase "
            "(^[a-z0-9][a-z0-9._-]{1,62}$) and these policy ids are "
            "uppercase constants. The bridge is published here as one "
            "mapping so a CandidateSlot's policy_id always maps back to "
            "a named policy; a fingerprint input nobody can explain is "
            "worse than a naming mismatch"),
        "approves": "NOTHING. Defining a policy is not authorising a call.",
    }


# ---------------------------------------------------------------------
# Payload construction
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class BuiltPayload:
    """A payload ready to POST, plus the record of what it contains.

    ``payload`` holds the data URIs and is passed straight to the
    transport. ``record()`` holds digests and sizes and is the only
    thing that may be written down — an image data URI in a ledger is
    two megabytes of protected-character art in a git-adjacent file.
    """

    policy_id: str
    policy_version: str
    policy_digest: str
    endpoint: Endpoint
    payload: Mapping[str, Any]
    image_digests: tuple[str, ...]
    image_raw_bytes: tuple[int, ...]
    image_data_uri_bytes: tuple[int, ...]
    image_mimes: tuple[str, ...]
    payload_bytes: int
    ai_model_requested: str
    ai_model_sent: str
    ai_model_was_alias: bool
    fields_sent: Mapping[str, Any] = field(default_factory=dict)

    @property
    def front_view_digest(self) -> str | None:
        return (self.image_digests[FRONT_VIEW_INDEX]
                if self.image_digests else None)

    def record(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "policy_digest": self.policy_digest,
            "endpoint": self.endpoint.value,
            "fields_sent": dict(sorted(self.fields_sent.items())),
            "ai_model_requested": self.ai_model_requested,
            "ai_model_sent": self.ai_model_sent,
            "ai_model_was_alias": bool(self.ai_model_was_alias),
            "image_count": len(self.image_digests),
            "ordered_image_digests": list(self.image_digests),
            "front_view_index": FRONT_VIEW_INDEX,
            "front_view_digest": self.front_view_digest,
            "image_raw_bytes": list(self.image_raw_bytes),
            "image_data_uri_bytes": list(self.image_data_uri_bytes),
            "image_mimes": list(self.image_mimes),
            "images_travel_as": "base64 data URIs; reference art for a "
                                "protected character is never published "
                                "to a public URL to fetch a mesh",
            "payload_bytes": int(self.payload_bytes),
            "payload_digest": digest(self.fields_sent),
        }


def _image_field(policy_obj: RequestPolicy) -> str:
    return "image_urls" if policy_obj.is_multi_image else "image_url"


def build_payload(policy_obj: RequestPolicy, images: Sequence[bytes] = (),
                  *, extra: Mapping[str, Any] | None = None,
                  allow_defined_but_uncalled: bool = False) -> BuiltPayload:
    """Build ONE request body, refusing with every reason at once.

    ``extra`` may only supply fields the policy declares in
    ``per_request_fields`` (``input_task_id``, for instance). It can
    never introduce a field the policy did not name, because that is
    how an undocumented field reaches a paid endpoint.
    """
    reasons: list[str] = []
    extra = dict(extra or {})

    if not policy_obj.callable_this_wave and not allow_defined_but_uncalled:
        reasons.append(
            f"policy {policy_obj.policy_id!r} is DEFINED BUT NOT CALLABLE "
            f"this wave; building its payload requires "
            f"allow_defined_but_uncalled=True and that flag is for proving "
            f"the shape in a test, never for sending")

    fields = dict(policy_obj.fields)
    reasons.extend(preserve_policy_refusals(
        policy_obj.policy_id, policy_obj.endpoint, fields))

    # --- rule 1: should_remesh is structural -------------------------
    if policy_obj.is_generation and "should_remesh" not in fields:
        reasons.append(
            f"policy {policy_obj.policy_id!r} omits should_remesh. The two "
            f"endpoint pages contradict each other about its default for "
            f"meshy-7 (C1-API-EVIDENCE AMBIGUITY 2); omitting it may "
            f"silently remesh the mesh we are buying precisely because we "
            f"want it raw. It is always sent explicitly")
    elif policy_obj.is_generation and fields.get("should_remesh") is not False:
        reasons.append(
            f"policy {policy_obj.policy_id!r} sends should_remesh="
            f"{fields.get('should_remesh')!r}; this wave sends false, "
            f"always, on every endpoint and for every model")

    # --- rule 2: ultra_mode is single-image only ---------------------
    if policy_obj.is_multi_image and "ultra_mode" in fields:
        reasons.append(
            f"policy {policy_obj.policy_id!r} would attach ultra_mode to a "
            f"multi-image request. ultra_mode is documented on image-to-3d "
            f"ONLY and is NOT LISTED on multi-image-to-3d (evidence §9); a "
            f"capability probe must say otherwise before it is sent")
    if policy_obj.is_multi_image and "ultra_mode" in extra:
        reasons.append(
            "ultra_mode cannot be supplied per-request to a multi-image "
            "policy either; the endpoint does not document it")

    # --- rule 3: no alias goes on the wire ---------------------------
    requested = fields.get("ai_model")
    resolved, was_alias = (requested, False)
    if policy_obj.is_generation or "ai_model" in fields:
        if not isinstance(requested, str) or not requested:
            reasons.append(
                f"policy {policy_obj.policy_id!r} must name an exact "
                f"ai_model; got {requested!r}")
            resolved, was_alias = "", False
        else:
            resolved, was_alias = resolve_model(requested)
            fields["ai_model"] = resolved

    # --- per-request fields ------------------------------------------
    for key in sorted(extra):
        if key not in policy_obj.per_request_fields:
            reasons.append(
                f"field {key!r} is not declared in policy "
                f"{policy_obj.policy_id!r}'s per_request_fields "
                f"({', '.join(policy_obj.per_request_fields) or 'none'}); "
                f"this provider does not invent fields for a paid endpoint")
        else:
            fields[key] = extra[key]

    # --- images ------------------------------------------------------
    if not isinstance(images, Sequence) or isinstance(images, (bytes, str)):
        reasons.append("images must be a sequence of image byte strings, in "
                       "SEND ORDER; index 0 is the authoritative front view")
        images = ()
    count = len(images)
    if count < policy_obj.min_images or count > policy_obj.max_images:
        reasons.append(
            f"policy {policy_obj.policy_id!r} accepts "
            f"{policy_obj.min_images}-{policy_obj.max_images} image(s); "
            f"{count} were supplied")

    digests: list[str] = []
    raw_sizes: list[int] = []
    uri_sizes: list[int] = []
    mimes: list[str] = []
    data_uris: list[str] = []
    for index, blob in enumerate(images):
        if not isinstance(blob, (bytes, bytearray)) or not blob:
            reasons.append(f"images[{index}]: expected non-empty image bytes; "
                           f"got {type(blob).__name__}")
            continue
        mime = sniff_mime(blob)
        if mime is None:
            reasons.append(
                f"images[{index}]: only PNG and JPEG are accepted; these "
                f"bytes match neither magic number")
            continue
        uri = f"data:{mime};base64," + base64.b64encode(bytes(blob)).decode(
            "ascii")
        if len(uri) > MAX_IMAGE_BYTES:
            reasons.append(
                f"images[{index}]: the base64 data URI is {len(uri)} bytes, "
                f"over OUR {MAX_IMAGE_BYTES}-byte per-image limit. The "
                f"vendor documents NO size limit (AMBIGUITY 4); this "
                f"ceiling is ours")
        digests.append(_sha256(blob))
        raw_sizes.append(len(blob))
        uri_sizes.append(len(uri))
        mimes.append(mime)
        data_uris.append(uri)

    if reasons:
        raise PolicyViolation(reasons)

    body = dict(fields)
    if policy_obj.max_images > 0:
        if policy_obj.is_multi_image:
            body[_image_field(policy_obj)] = list(data_uris)
        else:
            body[_image_field(policy_obj)] = data_uris[0]

    payload_bytes = len(canonical_json(body).encode("utf-8"))
    if payload_bytes > MAX_REQUEST_BYTES:
        raise PolicyViolation([
            f"the request body is {payload_bytes} bytes, over OUR "
            f"{MAX_REQUEST_BYTES}-byte per-request limit. The vendor "
            f"documents NO size limit (AMBIGUITY 4); this ceiling is ours"])

    return BuiltPayload(
        policy_id=policy_obj.policy_id,
        policy_version=policy_obj.version,
        policy_digest=policy_obj.digest(),
        endpoint=policy_obj.endpoint,
        payload=body,
        image_digests=tuple(digests),
        image_raw_bytes=tuple(raw_sizes),
        image_data_uri_bytes=tuple(uri_sizes),
        image_mimes=tuple(mimes),
        payload_bytes=payload_bytes,
        ai_model_requested=(requested if isinstance(requested, str) else ""),
        ai_model_sent=(resolved if isinstance(resolved, str) else ""),
        ai_model_was_alias=bool(was_alias),
        fields_sent=dict(fields),
    )


def payload_refusals(endpoint: Endpoint,
                     payload: Mapping[str, Any]) -> list[str]:
    """Every reason this BODY must not be POSTed, checked independently.

    :func:`build_payload` enforces the rules while constructing a
    payload from a policy. This function enforces the same rules on a
    payload that already exists, whoever built it — because a
    :class:`~factory.generation.remote_contract.SubmissionPlan` can be
    assembled anywhere, and the last line of defence before a paid POST
    must not be the same code that produced the thing it is checking.
    """
    reasons: list[str] = []
    if not isinstance(payload, Mapping):
        return [f"the request body must be a mapping; got "
                f"{type(payload).__name__}"]

    endpoint = Endpoint(endpoint)
    is_multi = endpoint is Endpoint.MULTI_IMAGE_TO_3D
    is_generation = endpoint in (Endpoint.MULTI_IMAGE_TO_3D,
                                 Endpoint.IMAGE_TO_3D)

    if is_generation:
        if "should_remesh" not in payload:
            reasons.append(
                "the request body omits should_remesh. The two endpoint "
                "pages contradict each other about its default for "
                "meshy-7 (C1-API-EVIDENCE AMBIGUITY 2); omitting it may "
                "silently remesh the mesh we are buying precisely because "
                "we want it raw")
        elif payload.get("should_remesh") is not False:
            reasons.append(
                f"the request body sends should_remesh="
                f"{payload.get('should_remesh')!r}; this wave sends false, "
                f"always")
        model = payload.get("ai_model")
        if not isinstance(model, str) or not model:
            reasons.append(f"the request body must name an exact ai_model; "
                           f"got {model!r}")
        elif model in ("latest",) or model in MODEL_ALIASES:
            reasons.append(
                f"the request body sends ai_model={model!r}, which is an "
                f"alias. An alias is a moving target and destroys "
                f"provenance; resolve it and record both values")

    if is_multi and "ultra_mode" in payload:
        reasons.append(
            "the request body attaches ultra_mode to a multi-image "
            "request. It is documented on image-to-3d ONLY and is NOT "
            "LISTED on multi-image-to-3d (evidence §9)")

    field_name = "image_urls" if is_multi else "image_url"
    if endpoint in (Endpoint.MULTI_IMAGE_TO_3D, Endpoint.IMAGE_TO_3D):
        raw = payload.get(field_name)
        images = raw if isinstance(raw, (list, tuple)) else (
            [raw] if raw is not None else [])
        if not images:
            reasons.append(f"the request body carries no {field_name}")
        if is_multi and len(images) > 4:
            reasons.append(
                f"the request body carries {len(images)} images; the "
                f"endpoint accepts 1-4")
        if not is_multi and isinstance(raw, (list, tuple)):
            reasons.append("image-to-3d takes a single image_url, not a "
                           "list")
        for index, value in enumerate(images):
            if not isinstance(value, str) or not value:
                reasons.append(f"{field_name}[{index}]: expected a base64 "
                               f"data URI string")
                continue
            if not value.startswith("data:"):
                reasons.append(
                    f"{field_name}[{index}] is not a data URI. Reference "
                    f"art for a protected character is NEVER published to "
                    f"a public URL to fetch a mesh")
                continue
            if not any(value.startswith(f"data:{mime};base64,")
                       for mime in sorted(set(ACCEPTED_IMAGE_MIME.values()))):
                reasons.append(
                    f"{field_name}[{index}] is a data URI of an "
                    f"unaccepted type; only PNG and JPEG are accepted")
            if len(value) > MAX_IMAGE_BYTES:
                reasons.append(
                    f"{field_name}[{index}] is {len(value)} bytes, over "
                    f"OUR {MAX_IMAGE_BYTES}-byte per-image limit. The "
                    f"vendor documents NO size limit (AMBIGUITY 4)")

    try:
        body_bytes = len(canonical_json(payload).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        reasons.append(f"the request body is not JSON-serialisable: {exc}")
    else:
        if body_bytes > MAX_REQUEST_BYTES:
            reasons.append(
                f"the request body is {body_bytes} bytes, over OUR "
                f"{MAX_REQUEST_BYTES}-byte per-request limit. The vendor "
                f"documents NO size limit (AMBIGUITY 4)")

    return reasons


# ---------------------------------------------------------------------
# Capability probes
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class CapabilityProbe:
    """One question the documentation could not answer.

    Every probe starts and stays ``UNKNOWN`` in this lane, because this
    lane makes no live call. That is the point: a probe is a *place to
    put an observation*, and an empty one is honest evidence that the
    question is still open — not a gap somebody forgot.
    """

    probe_id: str
    question: str
    docs_evidence: str
    how_it_would_be_answered: str
    requires_live_call: bool = True
    blocked_reason: str | None = None
    observed: Any = None
    observed_source: str | None = None

    @property
    def status(self) -> str:
        if self.observed is not None:
            return "OBSERVED"
        if self.blocked_reason is not None:
            return "BLOCKED_BY_POLICY"
        return "UNKNOWN"

    def observe(self, observed: Any, *, source: str) -> "CapabilityProbe":
        """Record what a LIVE run actually saw. Never called in a lane."""
        if self.blocked_reason is not None:
            raise PolicyViolation([
                f"probe {self.probe_id!r} is blocked by policy "
                f"({self.blocked_reason}); it cannot be observed without "
                f"first changing the policy that blocks it"])
        return CapabilityProbe(
            probe_id=self.probe_id, question=self.question,
            docs_evidence=self.docs_evidence,
            how_it_would_be_answered=self.how_it_would_be_answered,
            requires_live_call=self.requires_live_call,
            blocked_reason=self.blocked_reason,
            observed=observed, observed_source=source)

    def record(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "question": self.question,
            "docs_evidence": self.docs_evidence,
            "how_it_would_be_answered": self.how_it_would_be_answered,
            "requires_live_call": bool(self.requires_live_call),
            "blocked_reason": self.blocked_reason,
            "observed": self.observed,
            "observed_source": self.observed_source,
            "status": self.status,
        }


CAPABILITY_PROBES: tuple[CapabilityProbe, ...] = (
    CapabilityProbe(
        probe_id="should_remesh_honoured_multi_image",
        question="Does multi-image-to-3d honour should_remesh=false for "
                 "meshy-7, or does it remesh anyway?",
        docs_evidence="AMBIGUITY 2. The image-to-3d page says the default "
                      "is false for meshy-6/7; the multi-image page is read "
                      "as true for meshy-7. The two pages disagree about "
                      "our exact configuration.",
        how_it_would_be_answered="Compare the returned mesh's triangle "
                                 "count and topology against what an "
                                 "un-remeshed generation looks like, and "
                                 "check whether model_urls carries "
                                 "pre_remeshed_glb.",
    ),
    CapabilityProbe(
        probe_id="remove_lighting_supported_multi_image_meshy7",
        question="Does multi-image-to-3d accept remove_lighting for "
                 "meshy-7, and does it change the base colour?",
        docs_evidence="AMBIGUITY 3. The multi-image page says meshy-6, "
                      "meshy-7 or latest; the image-to-3d page says "
                      "meshy-6 only.",
        how_it_would_be_answered="A 400 would say it is rejected. A 2xx "
                                 "says it was accepted; whether it did "
                                 "anything is answered by the base colour "
                                 "map, not by the status code.",
    ),
    CapabilityProbe(
        probe_id="ultra_mode_on_multi_image",
        question="Does multi-image-to-3d accept ultra_mode at all?",
        docs_evidence="§9. NOT LISTED in the multi-image parameter table. "
                      "Documented on image-to-3d only, +5 credits.",
        how_it_would_be_answered="It cannot be answered by sending it: the "
                                 "dangerous outcome is that it is silently "
                                 "ignored while provenance claims we used "
                                 "it. It needs a vendor statement or a "
                                 "documentation change.",
        blocked_reason="this provider REFUSES to attach ultra_mode to a "
                       "multi-image request",
    ),
    CapabilityProbe(
        probe_id="refetch_mints_fresh_asset_urls",
        question="Does re-fetching a task mint fresh signed asset URLs, or "
                 "return the same expiring ones?",
        docs_evidence="AMBIGUITY 1. The Asset Retention page states a "
                      "3-day maximum and does not say whether re-fetching "
                      "refreshes the URLs.",
        how_it_would_be_answered="Fetch the same task twice, some minutes "
                                 "apart, and compare expires_at and the "
                                 "signature query parameters.",
    ),
    CapabilityProbe(
        probe_id="max_data_uri_size",
        question="What is the largest base64 data URI this API accepts?",
        docs_evidence="AMBIGUITY 4. No maximum data-URI or file size is "
                      "documented anywhere.",
        how_it_would_be_answered="Only by bisecting against the live API, "
                                 "which costs credits per attempt. Until "
                                 "then this provider imposes OUR OWN "
                                 f"limits ({MAX_IMAGE_BYTES} bytes per "
                                 f"image, {MAX_REQUEST_BYTES} per request) "
                                 "and says so in every refusal.",
    ),
    CapabilityProbe(
        probe_id="first_image_is_front",
        question="Is image_urls[0] genuinely used as the primary front "
                 "view for meshy-7?",
        docs_evidence="§12, quoted: \"For meshy-7 (or latest), the first "
                      "image is used as the primary (front) view.\" The "
                      "whole ordering discipline rests on this sentence.",
        how_it_would_be_answered="Generate once with the documented order "
                                 "and once with the front view moved, and "
                                 "compare which one matches the reference "
                                 "front silhouette. That is two paid "
                                 "generations and is Gary's decision.",
    ),
    CapabilityProbe(
        probe_id="consumed_credits_reported",
        question="Does a SUCCEEDED task report consumed_credits, and does "
                 "it match the published price list?",
        docs_evidence="§3 lists consumed_credits on the task object; §7 "
                      "publishes 30 credits for our configuration.",
        how_it_would_be_answered="Read consumed_credits off the first "
                                 "SUCCEEDED task and compare it with the "
                                 "balance delta across the call. UNKNOWN "
                                 "stays None; it never becomes 0.",
    ),
)


def probe(probe_id: str) -> CapabilityProbe:
    for entry in CAPABILITY_PROBES:
        if entry.probe_id == probe_id:
            return entry
    raise PolicyViolation([
        f"no capability probe is named {probe_id!r}; defined probes are "
        f"{', '.join(p.probe_id for p in CAPABILITY_PROBES)}"])


def probe_records(probes: Sequence[CapabilityProbe] | None = None
                  ) -> dict[str, Any]:
    """The lane's ``capability_probes.json``."""
    entries = tuple(probes) if probes is not None else CAPABILITY_PROBES
    return {
        "what": "the questions the vendor's documentation could not "
                "answer, and what a LIVE run would have to observe to "
                "close each one",
        "docs_version": DOCS_VERSION,
        "observed_by_this_lane": 0,
        "why_nothing_is_observed": (
            "this lane made no live call. netguard refuses egress from a "
            "worktree, from a test session and from an assistant session, "
            "and the root conftest blocks every non-loopback socket. An "
            "empty probe is honest evidence that a question is still "
            "open, not a gap somebody forgot"),
        "probes": [entry.record() for entry in entries],
        "counts": {
            "UNKNOWN": sum(1 for e in entries if e.status == "UNKNOWN"),
            "BLOCKED_BY_POLICY": sum(1 for e in entries
                                     if e.status == "BLOCKED_BY_POLICY"),
            "OBSERVED": sum(1 for e in entries if e.status == "OBSERVED"),
        },
        "approves": "NOTHING.",
    }
