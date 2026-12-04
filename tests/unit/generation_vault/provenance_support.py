"""A realistic provenance factory, built from MEASURED vault outcomes.

Nothing here invents a hash. Every file entry is the sha256 and byte
count the downloader actually computed, and every ``source_url`` is
``RedactedUrl.to_dict()`` — host plus path digest — because that is the
only shape the record accepts.

The rights block is the wave's, verbatim in intent: Beeruz is an owned
original, exact reproduction is false, reconstruction from our own art
is authorised, and **commercial use is not cleared**. Those are two
gates and this file keeps them two.
"""

from __future__ import annotations

import hashlib
import platform
import sys
from typing import Any

from factory.generation.contracts import utc_now
from factory.generation.provenance import ProvenanceRecord, build_provenance
from factory.generation.vault import artifacts_block

#: A digest-shaped constant, so a fixture never has to invent one that
#: happens not to match the schema's pattern.
def sha_of(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


#: The image a rights decision put out of scope. Restated as a literal
#: rather than imported so this fixture does not couple the vault lane to
#: the reference module; the binding to the REAL constant is asserted in
#: ``test_rights.py``, which is where it belongs.
EXCLUDED_VIEW_SHA256 = ("9eac8bfff422355f8a9bb8c599680ac5e9b60a18632679d"
                        "4142985cf732cdf2c")

ORDERED_VIEW_IDS = ("sheet_front", "sheet_profile", "sheet_back",
                    "sheet_three_quarter_figure")


def default_rights() -> dict:
    return {
        "licence_key": "owned-original-lord-beeruz",
        "rights_mode": "OWNED_ORIGINAL",
        "exact_reproduction": False,
        "reconstruction_authorized": True,
        # Two gates, never one. A paid plan authorises RUNNING the
        # generator; it says nothing about selling the character.
        "commercial_use_cleared": False,
        "usable_as_training_data": False,
        "plan_context": "paid_subscription_user_declared",
        "plan_context_source": "user_declaration",
        "plan_declared_utc": "2026-08-29T00:00:00Z",
        "plan_declared_by": "gary",
        "api_key_fingerprint": None,
    }


def make_provenance_factory(*, provider: str = "loopback-fixture",
                            remote_task_id: str = "task-abc",
                            generated_utc: str | None = None,
                            rights: dict | None = None,
                            policy_parameters: dict | None = None,
                            review: dict | None = None,
                            run_environment: dict | None = None,
                            extra_top: dict | None = None):
    """A callable the vault invokes AFTER the artifacts are on disk."""

    def _factory(outcome: Any) -> ProvenanceRecord:
        # Derived from the checksum manifest, not hand-assembled from the
        # download list: that is what makes checksums.json and
        # provenance.json agree by construction.
        artifacts = artifacts_block(outcome)
        # A pinned clock is offered so the committed evidence artifact
        # stops churning on the wall clock. Production passes nothing and
        # gets the real time, which is the whole point of the field.
        stamp = generated_utc if generated_utc is not None else utc_now()
        return build_provenance(
            generated_utc=stamp,
            provider=provider,
            provider_version="0.1.0",
            model_ids=["fixture-model-1"],
            endpoint="generate_multi_image",
            remote_task_id=remote_task_id,
            campaign_id="afgen-c1-vault-selftest",
            slot_id="slot-0",
            policy={
                "policy_id": "full-figure-high-quality",
                "policy_version": "0.1.0",
                "policy_digest": sha_of("policy"),
                "request_fingerprint": sha_of("fingerprint"),
                "payload_digest": sha_of("payload"),
                "seed": 7,
                "subject": "full_figure",
                "mode": "shape_and_texture",
                "parameters": policy_parameters or {
                    "should_remesh": False,
                    "remove_lighting": True,
                    "texture_resolution": "2K",
                },
            },
            reference={
                "pack_id": "lord-beeruz-turnaround",
                "pack_digest": sha_of("pack"),
                "ordered_view_ids": list(ORDERED_VIEW_IDS),
                "ordered_view_digests": [sha_of(v) for v in ORDERED_VIEW_IDS],
                "source_hashes": {
                    "assets/reference/lord-beeruz/sheet.png": sha_of("sheet"),
                },
                "excluded_view_digests": [EXCLUDED_VIEW_SHA256],
                "exclusion_proven": True,
            },
            artifacts=artifacts,
            rights=rights if rights is not None else default_rights(),
            timing={
                "vaulted_utc": stamp,
                "remote_expires_ms": outcome.expires_ms,
            },
            cost={
                # UNKNOWN, and never rendered as 0. "we do not know what
                # this cost" and "this cost nothing" are different
                # sentences and only one of them is safe to believe.
                "consumed_credits": None,
                "projected_credits": 30,
            },
            review=review,
            run_environment=run_environment or {
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "local_accelerator": None,
            },
            factory_commit="0000000000000000000000000000000000000000",
            docs_version="vendor-docs-2026-08-28",
            **(extra_top or {}),
        )

    return _factory
