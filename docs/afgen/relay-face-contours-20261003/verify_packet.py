"""Read-only verification of retained preparation evidence, not anatomy or rig QA."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((HERE / "provenance.json").read_text(encoding="utf-8"))
    root = Path(manifest["root"])
    assert manifest["acceptance_gate"] is False
    assert manifest["anatomical_eye_pivots"] is None
    for row in manifest["inputs"]:
        if row["role"] != "parser_at_packet_retention":
            assert sha(root / row["path"]) == row["sha256"], row["role"]
    for row in manifest["retained_files"]:
        retained = HERE / row["retained_file"]
        original = root / row["original_path"]
        assert sha(retained) == row["retained_sha256"], retained
        assert sha(original) == row["original_sha256"], original
        if retained.suffix == ".json":
            assert json.loads(retained.read_text(encoding="utf-8")) == json.loads(
                original.read_text(encoding="utf-8")
            ), retained
        else:
            assert retained.read_text(encoding="utf-8") == original.read_text(
                encoding="utf-8"
            ), retained
            compile(retained.read_text(encoding="utf-8"), str(retained), "exec")
    historic = json.loads((HERE / "source-check-record.json").read_text(encoding="utf-8"))
    originals = {
        Path(row["original_path"]).name: row["original_sha256"]
        for row in manifest["retained_files"]
    }
    for name, value in historic["bindings"].items():
        assert originals[name] == value, name
    for row in manifest["live_captures"]:
        assert sha(HERE / row["retained_file"]) == row["sha256"], row
        assert sha(root / row["original_path"]) == row["sha256"], row
    assert historic["acceptance_gate"] is False
    assert historic["source_postflight_sha256"] == manifest["inputs"][0]["sha256"]
    print(json.dumps({
        "status": "PACKET_BINDINGS_AND_COPY_RELATIONSHIPS_VERIFIED",
        "retained_files": len(manifest["retained_files"]),
        "root_live_capture_copies": len(manifest["live_captures"]),
        "source_sha256": historic["source_postflight_sha256"],
        "acceptance_gate": False,
        "geometry_rederived_by_this_script": False,
        "live_viewer_state_rederived": False,
    }, indent=2))


if __name__ == "__main__":
    main()
