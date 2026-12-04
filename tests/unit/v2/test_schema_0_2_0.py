"""AT-M1A-SPEC — schema 0.2.0 + the versioned validator registry, and
the permanent v0.1.0 validation regression."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from factory.cli import main
from factory.validate import SUPPORTED_VERSIONS, load_schema, validate_spec_data

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
V1_GOLDEN = REPO_ROOT / "specs" / "examples" / "robot-buddy.json"
V2_SPECS = [
    REPO_ROOT / "specs" / "internal" / "base-feminine.json",
    REPO_ROOT / "specs" / "internal" / "base-masculine.json",
    REPO_ROOT / "specs" / "internal" / "base-androgynous.json",
]


def load_v2() -> dict:
    return json.loads(V2_SPECS[0].read_text(encoding="utf-8"))


def test_registry_supports_both_versions():
    assert SUPPORTED_VERSIONS == ("0.1.0", "0.2.0")
    assert load_schema("0.1.0")["title"] == "Avatar Spec v0.1.0"
    assert load_schema("0.2.0")["title"] == "Avatar Spec v0.2.0"


def test_all_three_internal_bases_are_valid(capsys):
    for spec_path in V2_SPECS:
        exit_code = main(["validate", str(spec_path)])
        output = json.loads(capsys.readouterr().out)
        assert exit_code == 0, (spec_path, output)
        assert output == {"status": "valid"}


def test_v1_golden_still_validates_unchanged(capsys):
    exit_code = main(["validate", str(V1_GOLDEN)])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output == {"status": "valid"}


def test_unknown_version_fails_with_supported_list():
    spec = load_v2()
    spec["spec_version"] = "0.3.0"
    errors = validate_spec_data(spec)
    assert any(
        "spec_version" in e["path"] and "0.1.0" in e["message"] and "0.2.0" in e["message"]
        for e in errors
    )


def test_v2_requires_figure_and_new_body_fields():
    for field in ("figure", "waist", "chest"):
        spec = load_v2()
        del spec["body"][field]
        errors = validate_spec_data(spec)
        assert any(field in e["message"] for e in errors), field


def test_v2_figure_enum_is_closed():
    spec = load_v2()
    spec["body"]["figure"] = "heroic"
    errors = validate_spec_data(spec)
    assert any("figure" in e["path"] for e in errors)


def test_v2_rejects_v1_skeleton_and_vice_versa():
    spec = load_v2()
    spec["skeleton"] = "vrchat-humanoid-basic"
    assert any("skeleton" in e["path"] for e in validate_spec_data(spec))

    v1 = json.loads(V1_GOLDEN.read_text(encoding="utf-8"))
    v1["skeleton"] = "vrchat-humanoid-v2"
    assert any("skeleton" in e["path"] for e in validate_spec_data(v1))


def test_v2_features_must_be_empty():
    spec = load_v2()
    spec["features"] = [{"type": "antenna", "material": "skin", "params": {"scale": 1.0}}]
    errors = validate_spec_data(spec)
    assert any("features" in e["path"] for e in errors)


def test_v2_out_of_range_values_fail_not_clamped():
    spec = load_v2()
    spec["body"]["waist"] = 3.0
    spec["body"]["height_m"] = 0.1
    errors = validate_spec_data(spec)
    paths = json.dumps(errors)
    assert "waist" in paths and "height_m" in paths


def test_v2_reserved_keys_rejected():
    for key in ("face", "hair", "clothing", "components", "physbones"):
        spec = load_v2()
        spec[key] = {}
        errors = validate_spec_data(spec)
        assert any(key in e["path"] and "reserved" in e["message"] for e in errors), key


def test_v2_unknown_keys_rejected_at_every_level():
    spec = load_v2()
    spec["body"]["bust"] = 1.0
    spec["wings"] = True
    errors = validate_spec_data(spec)
    blob = json.dumps(errors)
    assert "bust" in blob and "wings" in blob


def test_v2_duplicate_and_dangling_materials_fail():
    spec = load_v2()
    spec["materials"].append(copy.deepcopy(spec["materials"][0]))
    assert any("duplicate" in e["message"] for e in validate_spec_data(spec))

    spec = load_v2()
    spec["parts"]["head"] = "chrome"
    assert any("chrome" in e["message"] for e in validate_spec_data(spec))


def test_sweep_bounds_match_the_schema():
    """The body-mesh sweep must cover exactly the schema's numeric bounds."""
    from test_body_mesh import BOUNDS

    schema_body = load_schema("0.2.0")["properties"]["body"]["properties"]
    for field, (low, high) in BOUNDS.items():
        assert schema_body[field]["minimum"] == low, field
        assert schema_body[field]["maximum"] == high, field
