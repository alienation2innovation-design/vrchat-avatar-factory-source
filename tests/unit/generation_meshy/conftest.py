"""Shared plumbing for the hosted-provider tests.

The fake key here is **not** a real key and never was. It has the
vendor's documented prefix so that the key-shape checks pass on the
happy path, and its body is the literal word ``notarealkey`` repeated,
so that a grep of this repository for a leaked credential finds this
file and nothing else.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from factory.generation.providers.meshy.provider import MeshyProvider
from factory.generation.providers.meshy.transport import (
    Transport,
    TransportConfig,
)
from factory.generation.remote_contract import Secret

from .mockserver import MockApi

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "meshy"

#: A fake key with the documented prefix. Never valid anywhere.
FAKE_KEY = "msy_notarealkey_notarealkey_notarealkey_0000"


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def fixture_json(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


#: A 1x1 PNG, built byte by byte so no binary blob is committed and the
#: magic number the sniffer checks is visible in the source.
PNG_1X1 = bytes([
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
    0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
    0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
    0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
    0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00,
    0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
    0x42, 0x60, 0x82,
])

#: A minimal JPEG header. Only the magic number matters to the sniffer.
JPEG_STUB = bytes([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46,
                   0x49, 0x46, 0x00, 0x01]) + b"\x00" * 32 + \
    bytes([0xFF, 0xD9])


def four_views() -> tuple[bytes, ...]:
    """Four DISTINGUISHABLE images, so an order test can actually fail.

    Four copies of the same PNG would hash identically and a test that
    "proved" ordering with them would prove nothing.
    """
    return tuple(PNG_1X1 + b"\x00" * (index + 1) for index in range(4))


@pytest.fixture
def api():
    """A running loopback mock of the vendor's API."""
    server = MockApi()
    base_url = server.start()
    server.base_url = base_url
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def transport(api):
    """A transport pointed at the mock, with no real sleeping."""
    return Transport(
        config=TransportConfig(base_url=api.base_url, timeout_seconds=5.0,
                               submit_timeout_seconds=5.0, max_attempts=3,
                               backoff_base_seconds=0.001,
                               backoff_cap_seconds=0.004,
                               stream_silence_seconds=1.0),
        api_key=Secret(FAKE_KEY, label="MESHY_API_KEY"),
        sleep=lambda _seconds: None,
        rng=random.Random(1234),
    )


@pytest.fixture
def provider(transport):
    return MeshyProvider(transport=transport, now_utc=lambda: "2026-08-29T00:00:00Z")
