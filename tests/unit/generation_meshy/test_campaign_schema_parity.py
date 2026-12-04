"""The campaign files on disk must satisfy the campaign schema.

WHY THIS EXISTS. On 2026-09-15 two arm campaigns were declared "send-ready"
after being validated against the POLICY -- image count, subject, ceilings --
and against their image digests, and never once against
`schema/af-campaign-0.1.0.schema.json`. Gary approved them, ran both commands,
and both were refused at the schema with nine classes of error.

Nothing was spent, because the refusal happened before the network call. But
"validated" had been claimed for a check that was never run, and the cheapest
possible test would have caught every one of them.

THE ROOT DEFECT WAS AN ENUM DRIFT. `Subject.ARM` was added to
`factory.generation.contracts` and NOT to the schema's `subject` enum, so the
Python side happily built a campaign the JSON side could never accept. Two
declarations of the same closed set, maintained by hand, in different files.
`test_subject_enum_matches_the_schema` is the guard.
"""
from __future__ import annotations

import json
import pathlib

import pytest

jsonschema = pytest.importorskip("jsonschema")

from factory.generation.contracts import Subject   # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SCHEMA_PATH = REPO_ROOT / "schema" / "af-campaign-0.1.0.schema.json"
CAMPAIGN_DIR = REPO_ROOT / "agents" / "campaigns"


def _schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _campaigns():
    """Every campaign the operator could actually run.

    `.WITHDRAWN.` files are renamed off their id on purpose so they
    cannot be resolved, and they are not required to validate.
    """
    return sorted(p for p in CAMPAIGN_DIR.glob("*.json")
                  if ".WITHDRAWN." not in p.name)


def test_subject_enum_matches_the_schema():
    """One closed set, declared twice. They must agree.

    This is the exact drift that refused the first arm submission: the
    Python enum gained `arm` and the schema did not.
    """
    schema_subjects = set(_schema()["properties"]["subject"]["enum"])
    python_subjects = {s.value for s in Subject}
    assert schema_subjects == python_subjects, (
        "the campaign schema's subject enum and "
        "factory.generation.contracts.Subject have drifted apart; a campaign "
        "the Python side can build and the JSON side cannot accept is "
        "refused only when somebody tries to spend money on it")


@pytest.mark.parametrize("path", _campaigns(), ids=lambda p: p.name)
def test_every_campaign_file_satisfies_the_schema(path):
    """No campaign on disk may be one the operator cannot run."""
    errors = sorted(
        jsonschema.Draft7Validator(_schema()).iter_errors(
            json.loads(path.read_text(encoding="utf-8"))),
        key=lambda e: list(e.path))
    assert not errors, "\n".join(
        "%s: %s" % (list(e.path) or ["(root)"], e.message) for e in errors)


def test_the_arm_campaigns_carry_a_resolvable_pack_builder():
    """`pack_builder` is required, and a name that does not import is
    a refusal nobody sees until the paid path runs."""
    from factory.generation.campaign_refs import resolve_pack_builder

    for name in ("zyvrax-arm-left-1", "zyvrax-arm-right-1"):
        campaign = json.loads(
            (CAMPAIGN_DIR / ("%s.json" % name)).read_text(encoding="utf-8"))
        spec = campaign["reference"]["pack_builder"]
        assert callable(resolve_pack_builder(spec)), spec


def test_the_arm_campaigns_send_four_views_front_first():
    """Four cardinal views per side, front at index 0, sides disjoint."""
    seen = {}
    for name, side in (("zyvrax-arm-left-1", "left"),
                       ("zyvrax-arm-right-1", "right")):
        campaign = json.loads(
            (CAMPAIGN_DIR / ("%s.json" % name)).read_text(encoding="utf-8"))
        ids = campaign["reference"]["ordered_view_ids"]
        assert ids == ["%s_%s" % (side, v)
                       for v in ("front", "lateral", "back", "medial")], ids
        assert ids[0].endswith("_front"), (
            "index 0 must be a front view; meshy-7 uses image_urls[0] as the "
            "primary front view")
        digests = campaign["reference"]["expected_view_digests"]
        assert set(digests) == set(ids)
        seen[side] = set(digests.values())

    # THE SIDES MAY NOT SHARE A SINGLE IMAGE. Left and right are
    # independent subjects; one byte in common would mean a mirrored or
    # substituted view had reached a request.
    assert not (seen["left"] & seen["right"]), (
        "the two arm campaigns share an image digest, which means a view was "
        "mirrored or substituted between sides")
