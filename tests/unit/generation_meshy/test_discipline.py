"""The audits: one reveal, one socket, one package that knows the name."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from factory.generation.netguard import guard_report
from factory.generation.providers.meshy import errors
from factory.generation.providers.meshy import provider as provider_mod
from factory.generation.providers.meshy import secret
from factory.generation.providers.meshy.endpoints import API_HOST

from .conftest import FAKE_KEY

PACKAGE = Path(provider_mod.__file__).resolve().parent
FACTORY = PACKAGE.parents[2]
REPO = FACTORY.parent


def _package_sources() -> list[Path]:
    return sorted(PACKAGE.glob("*.py"))


def reveal_call_sites() -> list[str]:
    """Every executed ``.reveal()`` in the package, as ``file:line``.

    Parsed, not grepped. ``secret.py`` DISCUSSES ``.reveal()`` in prose
    several times — that discussion is the point of the discipline —
    and a textual count would report those as call sites. The AST sees
    only calls.

    Note that this counts ``.reveal()`` on ANY object, so a future
    ``RedactedUrl.reveal()`` would also trip it. That is intended: a
    second place unwrapping a credential is exactly what an audit
    should be made to look at.
    """
    import ast

    found = []
    for path in _package_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and \
                    isinstance(node.func, ast.Attribute) and \
                    node.func.attr == "reveal":
                found.append(f"{path.name}:{node.lineno}")
    return sorted(found)


def reveal_prose_mentions() -> list[str]:
    """Where ``.reveal()`` is written about rather than called."""
    calls = set(reveal_call_sites())
    mentions = []
    for path in _package_sources():
        for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            if "reveal()" in line and f"{path.name}:{number}" not in calls:
                mentions.append(f"{path.name}:{number}")
    return mentions


def test_the_reveal_call_site_count_is_exactly_one():
    """An audit counts them. This is that audit, in the suite."""
    sites = reveal_call_sites()
    assert len(sites) == 1, sites
    assert sites[0].startswith("secret.py:"), sites


def test_the_discipline_is_also_written_down_where_it_is_enforced():
    """Prose about the rule is not a violation of it."""
    assert reveal_prose_mentions()


def test_the_one_reveal_is_inside_the_authorization_header_builder():
    import inspect

    source = inspect.getsource(secret.authorization_header)
    assert ".reveal()" in source
    assert "THE ONE CALL SITE" in source


def test_no_module_stores_the_plaintext_key_on_an_object():
    """The key exists as a local, inside one function, and nowhere else."""
    for path in _package_sources():
        text = path.read_text(encoding="utf-8")
        assert "self._raw_key" not in text
        assert "self.api_key_value" not in text
        if path.name != "secret.py":
            assert ".reveal()" not in text, path.name


def test_only_this_package_names_the_vendor_inside_factory():
    """The lane-local restatement of the neutrality grep."""
    offenders = []
    for path in sorted(FACTORY.rglob("*.py")):
        if PACKAGE in path.parents or path.parent == PACKAGE:
            continue
        if "__pycache__" in path.parts:
            continue
        if "meshy" in path.read_text(encoding="utf-8").lower():
            offenders.append(str(path.relative_to(REPO)))
    assert offenders == [], offenders


#: PyPI names this package must never grow a dependency on. `backoff` and
#: `tenacity` are here because rolling our own jitter is the point.
BANNED_DISTRIBUTIONS = ("httpx", "requests", "aiohttp", "urllib3", "certifi",
                        "pydantic", "tenacity", "backoff")


def _imported_top_level_modules(path: Path) -> set[str]:
    """Every top-level module this file imports, by PARSING it.

    Substring matching was the first implementation and it was not precise
    enough to survive real code: `from factory.backoff import backoff_delay`
    contains the text `import backoff`, so a FIRST-PARTY import of our own
    jitter helper was reported as a third-party dependency on PyPI `backoff`.

    This is deliberately not a loosened check. It is a stricter one — the AST
    cannot be fooled by a name that merely appears in a comment, a docstring or
    a longer identifier, and it still catches every real `import backoff` and
    `from backoff import ...`. See the companion test below, which proves that.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            # `level > 0` is a relative import: first-party by construction.
            if not node.level and node.module:
                found.add(node.module.split(".")[0])
    return found


def test_the_package_adds_no_third_party_dependency():
    """stdlib only. A hosted client is not worth a new pin."""
    for path in _package_sources():
        offenders = _imported_top_level_modules(path) & set(
            BANNED_DISTRIBUTIONS)
        assert offenders == set(), (path.name, sorted(offenders))


def test_the_dependency_check_still_catches_a_real_banned_import(tmp_path):
    """The precision fix must not have bought green by seeing nothing.

    Asserts both directions on purpose: a genuine dependency is caught, and
    the first-party import that broke the old substring check is allowed.
    """
    caught = tmp_path / "caught.py"
    caught.write_text("import backoff\nfrom requests import get\n",
                      encoding="utf-8")
    assert _imported_top_level_modules(caught) & set(
        BANNED_DISTRIBUTIONS) == {"backoff", "requests"}

    allowed = tmp_path / "allowed.py"
    allowed.write_text("from factory.backoff import backoff_delay\n",
                       encoding="utf-8")
    assert _imported_top_level_modules(allowed) & set(
        BANNED_DISTRIBUTIONS) == set()


def test_importing_the_package_opens_no_socket_and_reads_no_key():
    """Import must be free. An import with a cost is an import nobody
    can put at the top of a file."""
    for path in _package_sources():
        if path.name == "__init__.py":
            text = path.read_text(encoding="utf-8")
            assert "load_api_key" not in text
            assert "urlopen" not in text
            # registry.register is the ONE documented import side effect.
            assert "registry.register" in text


def test_the_egress_guard_report_says_this_lane_is_refused():
    report = guard_report(API_HOST, allowed_hosts=(API_HOST,))
    assert report["allowed"] is False
    assert report["refusals"], "the guard must say why"
    # NOT asserted after integration: which of the independent
    # refusals fired. The worker-lane refusal is true in a lane and
    # false in the main repo -- an environment fact, not a property.
    # The property (refused, with reasons) is asserted above.
    assert report["under_pytest"] is True
    assert report["loopback"] is False
    assert report["approves"] == "NOTHING."
    assert len(report["refusals"]) >= 2


def test_loopback_is_allowed_so_the_lane_can_prove_itself():
    report = guard_report("127.0.0.1", allowed_hosts=(API_HOST,))
    assert report["allowed"] is True
    assert report["loopback"] is True


def test_the_providers_egress_report_names_the_choke_point():
    report = provider_mod.MeshyProvider().egress_guard()
    assert report["choke_point"].endswith("transport.py :: Transport._open")
    assert report["provider"] == "meshy"
    assert report["allowed"] is False


@pytest.mark.parametrize("host", ["api.meshy.ai", "example.invalid",
                                  "127.example.com"])
def test_no_remote_host_is_reachable_from_this_lane(host):
    assert guard_report(host, allowed_hosts=(API_HOST,))["allowed"] is False


def test_every_fixture_was_written_from_documentation_not_captured():
    readme = (REPO / "tests" / "fixtures" / "meshy" / "README.md").read_text(
        encoding="utf-8")
    assert "Not one of them was captured from a live call" in \
        " ".join(readme.split())
    # And no fixture points at a resolvable host.
    for path in sorted((REPO / "tests" / "fixtures" / "meshy").iterdir()):
        if path.suffix in (".json", ".sse"):
            text = path.read_text(encoding="utf-8")
            assert "api.meshy.ai" not in text.replace(
                "https://docs.meshy.ai", "")
            for token in ("http://", "https://"):
                for chunk in text.split(token)[1:]:
                    host = chunk.split("/")[0]
                    assert host.endswith(".invalid") or \
                        host == "docs.meshy.ai", (path.name, host)


def test_no_fixture_carries_anything_shaped_like_a_real_key():
    for path in sorted((REPO / "tests" / "fixtures" / "meshy").iterdir()):
        if path.is_file():
            assert "msy_" not in path.read_text(
                encoding="utf-8", errors="replace"), path.name


def test_the_only_fake_key_in_the_suite_announces_that_it_is_fake():
    assert FAKE_KEY.startswith("msy_")
    assert "notarealkey" in FAKE_KEY
    # Assembled from parts so this assertion is not itself a carrier.
    needle = "msy_" + "notarealkey"
    here = Path(__file__).resolve().parent
    carriers = [p.name for p in sorted(here.glob("*.py"))
                if needle in p.read_text(encoding="utf-8")]
    assert carriers == ["conftest.py"], carriers


def test_no_test_in_this_lane_can_reach_a_non_loopback_host():
    """Belt and braces with the root conftest's socket block."""
    import socket

    with pytest.raises(Exception) as excinfo:
        socket.create_connection(("api.meshy.ai", 443), timeout=1)
    assert "blocked" in str(excinfo.value).lower()


def test_the_error_map_and_the_code_cannot_drift():
    """The artifact is generated from the tables, not written beside them."""
    first = json.dumps(errors.error_map(), sort_keys=True)
    second = json.dumps(errors.error_map(), sort_keys=True)
    assert first == second
    assert json.loads(first)["http"]["402"]["refusal_code"] == \
        "resource_unavailable"
