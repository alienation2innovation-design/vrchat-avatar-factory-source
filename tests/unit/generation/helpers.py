"""Builders for well-formed AFGEN contract objects.

Kept out of ``conftest.py`` so test modules can import them plainly.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_MESH = REPO_ROOT / "tests" / "fixtures" / "afgen" / "fixture_head.glb"

#: The committed fixture's digest, quoted from the wave design contract.
#: A round-trip through the provider must reproduce it exactly.
FIXTURE_MESH_SHA256 = (
    "51678d017b7d893d072d08798053032d12d96fdd4007b30ed84340b02c665e28")

# Well-formed but arbitrary digests, for the places where the contract
# needs *a* hash-bound identity and the bytes are irrelevant.
PACK_DIGEST = "1" * 64
VIEW_FRONT_DIGEST = "a" * 64
VIEW_PROFILE_DIGEST = "b" * 64
EXCLUDED_DIGEST = "c" * 64


def make_pack(**overrides):
    """A valid two-view reference pack handle."""
    from factory.generation.contracts import ReferencePackRef
    kwargs = dict(
        pack_id="beeruz-n1",
        pack_digest=PACK_DIGEST,
        view_ids=("front", "profile"),
        view_digests={"front": VIEW_FRONT_DIGEST,
                      "profile": VIEW_PROFILE_DIGEST},
        excluded_view_digests=(EXCLUDED_DIGEST,),
        rights_mode="OWNED_ORIGINAL",
        exact_reproduction=False,
        reconstruction_authorized=True,
    )
    kwargs.update(overrides)
    return ReferencePackRef(**kwargs)


def make_request(**overrides):
    """A valid multi-view request against :func:`make_pack`."""
    from factory.generation.contracts import (
        Budget, GenerationMode, GenerationRequest, Subject)
    kwargs = dict(
        request_id="beeruz-n1-req",
        reference_pack=make_pack(),
        mode=GenerationMode.MULTI_VIEW,
        subject=Subject.HEAD,
        seed=1234,
        params={"fixture": {"steps": 2}},
        budget=Budget(max_seconds=30.0, max_vram_gb=12.0, max_candidates=1),
    )
    kwargs.update(overrides)
    return GenerationRequest(**kwargs)


def request_mapping(**overrides) -> dict:
    """The same request as a plain mapping, for ``from_mapping``."""
    payload = {
        "request_id": "beeruz-n1-req",
        "reference_pack": {
            "pack_id": "beeruz-n1",
            "pack_digest": PACK_DIGEST,
            "view_ids": ["front", "profile"],
            "view_digests": {"front": VIEW_FRONT_DIGEST,
                             "profile": VIEW_PROFILE_DIGEST},
            "excluded_view_digests": [EXCLUDED_DIGEST],
            "rights_mode": "OWNED_ORIGINAL",
            "exact_reproduction": False,
            "reconstruction_authorized": True,
        },
        "mode": "multi_view",
        "subject": "head",
        "seed": 1234,
        "params": {"fixture": {"steps": 2}},
        "budget": {"max_seconds": 30.0, "max_vram_gb": 12.0,
                   "max_candidates": 1},
    }
    payload.update(overrides)
    return payload


def make_candidate(**overrides):
    """A minimally-complete candidate artifact."""
    from factory.generation.contracts import CandidateArtifact, utc_now
    kwargs = dict(
        candidate_id="beeruz-n1-a",
        mesh_path=Path("builds/_agents/x/beeruz-n1-a.glb"),
        mesh_sha256=FIXTURE_MESH_SHA256,
        vert_count=684,
        face_count=1352,
        provider="fixture",
        provider_version="afgen-fixture-provider-0.1.0",
        model_ids=("afgen-fixture-head-1.0.0",),
        weights_digests={"fixture_head.glb": FIXTURE_MESH_SHA256},
        seed=1234,
        generator_params_digest="d" * 64,
        reference_pack_digest=PACK_DIGEST,
        reference_views_used=("front", "profile"),
        excluded_views_proven_absent=(EXCLUDED_DIGEST,),
        licence_key="afgen-fixture-internal",
        commercial_use_cleared=False,
        usable_as_training_data=False,
        generated_utc=utc_now(),
        wall_seconds=0.5,
    )
    kwargs.update(overrides)
    return CandidateArtifact(**kwargs)
