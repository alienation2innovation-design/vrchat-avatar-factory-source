"""Read the Unity Test Framework evidence for a ported C# harness.

The four harnesses under tests/csharp (pinch_controls, runtime_surface,
tpose_reference, twist_helpers) used to be LAUNCHED from pytest as standalone
executables; Windows Smart App Control blocks those (CodeIntegrity
3077/3118). Their expectations now run inside the signed Unity editor as
EditMode tests (unity/tests/, `python -m tools.af.unity_tests <lineage>`),
and these wrappers NEVER launch anything: they read the latest receipt
(builds/_avatar/<avatar>/unity-tests.json -> unity-tests-<UTC>.json) and the
NUnit XML it names, and require that

  * every ported test of the harness (EXPECTED-TESTS.txt, by namespace) is
    present in that XML and Passed;
  * the run is not older than the code it claims to cover: every relevant
    bridge file, test source and fixture has the sha256 the receipt bound
    (tools.af.unity_tests.code_binding), and a file the receipt did not
    bind must be older than the results file.

No evidence is never green: the wrapper FAILS with PENDING.
"""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
LINEAGE = "lord-z-replay-r1"
PENDING = "PENDING: run python -m tools.af.unity_tests " + LINEAGE
EXPECTED = REPO / "unity" / "tests" / "EXPECTED-TESTS.txt"

#: harness -> (test namespace, test source dirs, bridge files, fixture paths)
HARNESSES = {
    "tpose_reference": ("AfBridgeTests.TPoseReference", ("TPoseReference", "Frozen"),
                        ("TPoseSolver.cs", "Json.cs", "TPoseReference.cs", "Assemble.cs", "Manifest.cs"),
                        ("tests/csharp/tpose_reference/fixture", "tests/fixtures/humanoid_reference")),
    "pinch_controls": ("AfBridgeTests.PinchControls", ("PinchControls", "Frozen", "Mirror"),
                       ("MotionProbe.cs", "Json.cs", "RigPose.cs"),
                       ("tests/csharp/pinch_controls/fixture",)),
    "runtime_surface": ("AfBridgeTests.RuntimeSurface", ("RuntimeSurface",),
                        ("MotionProbe.cs", "Json.cs", "Manifest.cs"), ()),
    "twist_helpers": ("AfBridgeTests.TwistHelpers", ("TwistHelpers",),
                      ("MotionProbe.cs", "HelperConstraints.cs", "Json.cs", "Manifest.cs"),
                      ("tests/fixtures/twist_helpers",)),
    # not a port: the synthetic known-answer round-trip harness (package B5)
    "humanoid_roundtrip": ("AfBridgeTests.HumanoidRoundTrip", ("HumanoidRoundTrip",), ("Json.cs",), ()),
    # not a port: B7's synthetic twist-limit experiment (TwistLimitTests.cs, same directory)
    "humanoid_twist_limits": ("AfBridgeTests.HumanoidTwistLimits", ("HumanoidRoundTrip",), ("Json.cs",), ()),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evidence_dir() -> Path:
    manifest = json.loads((REPO / "manifests" / (LINEAGE + ".json")).read_text(encoding="utf-8"))
    return REPO / "builds" / "_avatar" / manifest["avatar"]["id"]


def expected_for(harness: str) -> list:
    ns = HARNESSES[harness][0] + "."
    names = [ln.strip() for ln in EXPECTED.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.strip().startswith("#") and ln.strip().startswith(ns)]
    assert names, "no ported tests for %s in %s" % (harness, EXPECTED)
    return names


def relevant_files(harness: str) -> list:
    _, dirs, bridge, fixtures = HARNESSES[harness]
    tests = REPO / "unity" / "tests"
    files = [REPO / "unity" / "bridge" / b for b in bridge]
    files += [tests / "AvatarFactory.Bridge.Tests.asmdef", EXPECTED]
    for d in ("Support",) + tuple(dirs):
        files += sorted(p for p in (tests / d).rglob("*") if p.is_file())
    for f in fixtures:
        files += sorted(p for p in (REPO / f).rglob("*") if p.is_file())
    return files


def latest_receipt() -> dict:
    pointer = _evidence_dir() / "unity-tests.json"
    if not pointer.is_file():
        pytest.fail(PENDING + " (no %s)" % pointer)
    ptr = json.loads(pointer.read_text(encoding="utf-8"))
    if "latest" not in ptr:
        pytest.fail(PENDING + " (%s predates per-run receipts: schema %s)" % (pointer, ptr.get("schema")))
    path = Path(ptr["latest"])
    if not path.is_file():
        pytest.fail(PENDING + " (the receipt %s is missing)" % path)
    return json.loads(path.read_text(encoding="utf-8"))


def require_passed(harness: str) -> dict:
    """The latest receipt, once the harness's ported tests are proved on it."""
    receipt = latest_receipt()
    results = Path(receipt.get("results") or "")
    if not results.is_file():
        pytest.fail(PENDING + " (the latest run wrote no results: %s, verdict %s)"
                    % (results, receipt.get("verdict")))
    cases = {tc.get("fullname") or tc.get("name"): tc.get("result")
             for tc in ET.parse(results).getroot().iter("test-case")}
    expected = expected_for(harness)
    missing = [n for n in expected if n not in cases]
    if missing:
        pytest.fail(PENDING + " (%d ported %s test(s) absent from %s, e.g. %s)"
                    % (len(missing), harness, results.name, missing[:5]))
    failed = [(n, cases[n]) for n in expected if (cases[n] or "").split("(")[0] != "Passed"]
    assert not failed, "ported %s tests did not pass in %s: %s" % (harness, results.name, failed[:10])

    bound = (receipt.get("code") or {}).get("sources") or {}
    produced = results.stat().st_mtime
    stale = []
    for f in relevant_files(harness):
        rel = f.relative_to(REPO).as_posix()
        if rel in bound:
            if bound[rel] != _sha(f):
                stale.append(rel + " (changed since the run)")
        elif f.stat().st_mtime >= produced:
            stale.append(rel + " (not bound by the receipt and newer than the results)")
    if stale:
        pytest.fail(PENDING + " (the latest Unity run predates the code it would cover: %s)" % stale[:10])
    return receipt
