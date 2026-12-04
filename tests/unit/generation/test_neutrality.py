"""THE test of this lane: the factory must not know any generator's name.

If a provider name can be found under ``factory/`` outside
``factory/generation/providers/``, then swapping the stack costs more
than registering a different name, and the seam this lane exists to
build does not exist.
"""

from __future__ import annotations

import json

import pytest

from . import neutrality
from .neutrality import (
    NEGATIVE_CONTROLS,
    POSITIVE_CONTROLS,
    PROVIDER_NAMES,
    PROVIDER_PATTERNS,
    REQUIRED_NAMES,
    scan,
    scan_text,
    write_report,
)

OUTPUT = (neutrality.REPO_ROOT / "builds" / "_agents" / "afgen-provider-core"
          / "neutrality_grep.json")


def test_no_provider_name_appears_under_factory_outside_providers():
    report = scan()
    assert report.violations == [], (
        "provider names leaked outside factory/generation/providers/:\n"
        + "\n".join(f"  {v.path}:{v.line} [{v.name}] {v.excerpt}"
                    for v in report.violations))


def test_the_scan_actually_walked_the_tree():
    """A scanner that silently walks nothing passes every assertion."""
    report = scan()
    assert report.scanned_files > 20, report.scanned_files
    assert report.scanned_bytes > 100_000, report.scanned_bytes
    assert report.unreadable == []


def test_the_provider_package_subtree_is_the_only_exemption():
    report = scan()
    assert report.exempt_files >= 1
    assert neutrality.EXEMPT_ROOT.is_dir()
    assert neutrality.EXEMPT_ROOT.relative_to(neutrality.SCAN_ROOT)


def test_the_name_list_cannot_be_quietly_shortened():
    assert REQUIRED_NAMES.issubset(set(PROVIDER_NAMES))
    for required in ("hunyuan", "trellis", "sf3d", "tencent", "stability",
                     "meshy"):
        assert required in PROVIDER_NAMES
        assert PROVIDER_PATTERNS[required]
        assert required in POSITIVE_CONTROLS


@pytest.mark.parametrize("planted", sorted(REQUIRED_NAMES))
def test_the_scanner_catches_a_planted_name(planted):
    """Positive control: prove every pattern actually detects.

    A pattern that matches nothing would make the whole scan pass
    vacuously; this is the test that stops that.
    """
    hits = scan_text(POSITIVE_CONTROLS[planted])
    assert [h.name for h in hits] == [planted], hits
    assert hits[0].line == 1


@pytest.mark.parametrize("name", sorted(REQUIRED_NAMES))
def test_the_scanner_does_not_fire_on_declared_false_positives(name):
    """Negative control: a narrowed pattern stays narrowed, and a
    widened one is caught here rather than by a red suite next wave."""
    for sample in NEGATIVE_CONTROLS[name]:
        assert scan_text(sample) == [], (name, sample)


def test_only_the_documented_name_is_narrowed():
    """Four of the five are coined words and must stay bare substrings;
    only the one that is also English prose is matched in vendor form."""
    for name in ("hunyuan", "trellis", "sf3d", "tencent", "meshy"):
        assert PROVIDER_PATTERNS[name] == name
    assert PROVIDER_PATTERNS["stability"] != "stability"
    assert "ai" in PROVIDER_PATTERNS["stability"]


def test_the_scanner_catches_a_name_in_a_non_python_file(tmp_path):
    """It scans every file, not just ``*.py`` — a name in a JSON table
    is exactly as much of a coupling as a name in an import."""
    root = tmp_path / "factory"
    (root / "data").mkdir(parents=True)
    (root / "data" / "models.json").write_text(
        json.dumps({"default": "TRELLIS-2"}), encoding="utf-8")
    report = scan(root, exempt=root / "generation" / "providers")
    assert [v.name for v in report.violations] == ["trellis"]


def test_a_name_inside_a_provider_package_is_allowed(tmp_path):
    root = tmp_path / "factory"
    exempt = root / "generation" / "providers" / "somemodel"
    exempt.mkdir(parents=True)
    (exempt / "provider.py").write_text("MODEL = 'hunyuan3d-2mv'\n",
                                        encoding="utf-8")
    report = scan(root, exempt=root / "generation" / "providers")
    assert report.violations == []
    assert report.exempt_files == 1


def test_the_evidence_artifact_is_written(tmp_path):
    """The neutrality grep is a required output, not just a green dot.

    Written to a TEMP path. It used to write `OUTPUT` -- the real,
    finished `builds/_agents/afgen-provider-core/neutrality_grep.json`
    -- on every run. Regenerating the lane artifact is a deliberate
    script-time act, not a side effect of asserting the writer works.
    """
    out = tmp_path / "neutrality_grep.json"
    payload = write_report(out)
    assert out.is_file()
    assert payload["clean"] is True
    assert payload["violations"] == []
    assert set(payload["names_searched"]) == set(PROVIDER_NAMES)
    assert payload["case_sensitive"] is False
    assert payload["scanned_files"] > 20
    # The one narrowing is declared in the evidence, not hidden in a list.
    narrowed = payload["narrowed_patterns"]["stability"]
    assert "orbitalsensitivity.py:274" in narrowed["reason"]
    assert narrowed["pattern"] == PROVIDER_PATTERNS["stability"]
