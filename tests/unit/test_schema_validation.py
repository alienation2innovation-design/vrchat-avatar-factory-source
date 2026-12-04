"""AT-1 — spec validation accepts/rejects correctly.

Every rejection fixture must produce exit 1 with machine-readable JSON
listing every violation (path + message). Nothing is ever clamped.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from factory.cli import main
from factory.validate import load_schema, validate_spec_data

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GOLDEN_SPEC = REPO_ROOT / "specs" / "examples" / "robot-buddy.json"


def load_golden() -> dict:
    return json.loads(GOLDEN_SPEC.read_text(encoding="utf-8"))


def run_validate(tmp_path, capsys, spec: dict):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    exit_code = main(["validate", str(spec_path)])
    output = json.loads(capsys.readouterr().out)
    return exit_code, output


def error_blob(output: dict) -> str:
    return json.dumps(output["errors"])


def test_schema_loads_and_is_itself_valid():
    schema = load_schema()
    assert schema["title"] == "Avatar Spec v0.1.0"


def test_golden_spec_is_valid(capsys):
    exit_code = main(["validate", str(GOLDEN_SPEC)])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output == {"status": "valid"}


def test_validate_does_not_mutate_the_input_file(tmp_path, capsys):
    spec = load_golden()
    spec["body"]["height_m"] = 3.5
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    before = spec_path.read_bytes()
    main(["validate", str(spec_path)])
    capsys.readouterr()
    assert spec_path.read_bytes() == before


def test_missing_required_field_fails(tmp_path, capsys):
    spec = load_golden()
    del spec["body"]
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert output["status"] == "invalid"
    assert "body" in error_blob(output)


def test_out_of_bounds_height_fails_not_clamped(tmp_path, capsys):
    spec = load_golden()
    spec["body"]["height_m"] = 3.5
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("height_m" in e["path"] for e in output["errors"])


def test_out_of_bounds_metallic_fails(tmp_path, capsys):
    spec = load_golden()
    spec["materials"][0]["metallic"] = 1.5
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("metallic" in e["path"] for e in output["errors"])


def test_unknown_top_level_key_fails(tmp_path, capsys):
    spec = load_golden()
    spec["wings"] = True
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert "wings" in error_blob(output)


def test_unknown_nested_key_fails(tmp_path, capsys):
    spec = load_golden()
    spec["body"]["tail_length"] = 1.0
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert "tail_length" in error_blob(output)


def test_wrong_spec_version_fails(tmp_path, capsys):
    spec = load_golden()
    spec["spec_version"] = "9.9.9"
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("spec_version" in e["path"] for e in output["errors"])


def test_invalid_enum_values_fail(tmp_path, capsys):
    spec = load_golden()
    spec["skeleton"] = "dragon-quadruped"
    spec["body"]["build"] = "muscular"
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("skeleton" in e["path"] for e in output["errors"])
    assert any("build" in e["path"] for e in output["errors"])


def test_unknown_feature_type_fails(tmp_path, capsys):
    spec = load_golden()
    spec["features"] = [{"type": "wings", "material": "chassis", "params": {"scale": 1.0}}]
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("features" in e["path"] for e in output["errors"])


def test_dangling_part_material_reference_fails(tmp_path, capsys):
    spec = load_golden()
    spec["parts"]["head"] = "gold-trim"
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("parts.head" in e["path"] and "gold-trim" in e["message"] for e in output["errors"])


def test_dangling_feature_material_reference_fails(tmp_path, capsys):
    spec = load_golden()
    spec["features"][0]["material"] = "gold-trim"
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("features" in e["path"] and "gold-trim" in e["message"] for e in output["errors"])


def test_duplicate_material_names_fail(tmp_path, capsys):
    spec = load_golden()
    spec["materials"].append(copy.deepcopy(spec["materials"][0]))
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("duplicate material name 'chassis'" in e["message"] for e in output["errors"])


def test_reserved_key_rejected_with_targeted_message(tmp_path, capsys):
    spec = load_golden()
    spec["physbones"] = {"tail": {}}
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    assert any("physbones" in e["path"] and "M1" in e["message"] for e in output["errors"])


def test_empty_materials_array_fails(tmp_path, capsys):
    spec = load_golden()
    spec["materials"] = []
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1


def test_all_violations_reported_at_once(tmp_path, capsys):
    spec = load_golden()
    spec["body"]["height_m"] = 3.5
    spec["wings"] = True
    spec["parts"]["head"] = "gold-trim"
    exit_code, output = run_validate(tmp_path, capsys, spec)
    assert exit_code == 1
    blob = error_blob(output)
    assert "height_m" in blob
    assert "wings" in blob
    assert "gold-trim" in blob
    assert len(output["errors"]) >= 3


def test_unparseable_json_is_invalid(tmp_path, capsys):
    spec_path = tmp_path / "broken.json"
    spec_path.write_text("{not json", encoding="utf-8")
    exit_code = main(["validate", str(spec_path)])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert output["status"] == "invalid"


def test_validate_spec_data_returns_empty_for_valid():
    assert validate_spec_data(load_golden()) == []
