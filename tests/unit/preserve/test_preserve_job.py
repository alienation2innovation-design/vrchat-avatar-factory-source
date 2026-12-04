# tests/unit/preserve/test_preserve_job.py
import json
from pathlib import Path

import pytest


def _job(tmp_path: Path, **over) -> Path:
    doc = {"schema": "af-preserve-blender-job/1", "action": "probe",
           "repo_root": str(tmp_path), "source_sha256": "a" * 64,
           "inputs": {"scene": "x.blend"}, "outputs": {"package": "out/pkg"}}
    doc.update(over)
    p = tmp_path / "job.json"
    p.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
    return p


def test_load_job_round_trip(tmp_path: Path):
    from blender_scripts.authoring.preserve import job as J
    doc = J.load_job(_job(tmp_path))
    assert doc["action"] == "probe" and doc["outputs"]["package"] == "out/pkg"


@pytest.mark.parametrize("over", [{"schema": "wrong"}, {"action": "author"},
                                  {"inputs": None}, {"source_sha256": "short"}])
def test_defective_jobs_exit(tmp_path: Path, over):
    from blender_scripts.authoring.preserve import job as J
    with pytest.raises(SystemExit):
        J.load_job(_job(tmp_path, **over))


def test_job_path_from_argv():
    from blender_scripts.authoring.preserve import job as J
    assert J.job_path_from_argv(["blender", "-b", "--", "--job", "C:/x/job.json"]) == Path("C:/x/job.json")
    with pytest.raises(SystemExit):
        J.job_path_from_argv(["blender", "-b"])
