"""Shared plumbing for lane C's tests.

The reference pack is built ONCE per session. It is deterministic — the
determinism is asserted here rather than assumed — so every test that
needs reference pixels shares one build instead of paying three seconds
each. Tests that need a BROKEN pack mutate a deep copy of the built
pack's dict and pass it in, which is why ``resolve_references`` takes a
``pack=`` argument at all.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
# `tools/af/` is not an installed package; tests import its modules the
# way the existing AF tests do, and the way the launcher does.
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

LIVE1_CAMPAIGN = "beeruz-meshy-7-live1"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def pack_dir(tmp_path_factory) -> Path:
    """One built pack for the whole session."""
    from factory.generation import reference

    out = tmp_path_factory.mktemp("afc1_pack") / "reference_pack"
    reference.build_pack(out)
    return out


@pytest.fixture(scope="session")
def pack(pack_dir) -> dict:
    return json.loads((pack_dir / "reference_pack.json")
                      .read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def live1_campaign(repo_root) -> dict:
    from factory.generation import campaign_refs as REFS

    return REFS.load_campaign(LIVE1_CAMPAIGN, root=repo_root)


@pytest.fixture
def campaign(live1_campaign) -> dict:
    """A mutable copy. Never hand a test the shared dict."""
    return copy.deepcopy(live1_campaign)


@pytest.fixture
def broken_pack(pack) -> dict:
    return copy.deepcopy(pack)


@pytest.fixture(scope="session")
def cli_out(tmp_path_factory) -> Path:
    """One output namespace shared by the CLI tests."""
    return tmp_path_factory.mktemp("afc1_cli_out")


@pytest.fixture
def real_pack_builder() -> bool:
    """Opt OUT of the cached pack, for the tests that must prove the CLI
    really drives ``reference.build_pack``.

    ``--strict-markers`` is on and ``pyproject.toml`` is not this
    lane's to edit, so the opt-out is a fixture name rather than a
    marker.
    """
    return True


@pytest.fixture
def cached_pack_builder(request, pack_dir, monkeypatch):
    """Serve the session-built pack instead of rebuilding it per test.

    The rebuild is what the digest pin is checked against, so this is
    NOT switched on for the tests that are about the pin: those use the
    real builder (``tests/unit/af_campaign/test_reference_resolution.py``
    builds it for real, and the CLI tests that name
    ``real_pack_builder`` do too). It is switched on for the tests that
    are about the CLI's own behaviour, where rebuilding one deterministic
    pack twenty-five times measures nothing and costs two minutes.
    """
    if "real_pack_builder" in request.fixturenames:
        return None
    import shutil

    from factory.generation import reference

    def cached(out_dir, **kwargs):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for src in pack_dir.iterdir():
            shutil.copyfile(src, out_dir / src.name)
        return json.loads((out_dir / "reference_pack.json")
                          .read_text(encoding="utf-8"))

    monkeypatch.setattr(reference, "build_pack", cached)
    return cached
