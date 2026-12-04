# blender_scripts/authoring/preserve_assemble_stage.py
"""Stage: candidate package -> one .blend. The ONLY preserve stage that saves.

Face and point attributes carried into the blend: `owner_domain` (INT FACE,
the ownership domain), `origin_face` (INT POINT, the source face a vertex came
from), `semantic_class` (INT POINT, Amendment 4) and `preserve_state` (INT
FACE, 0 = protected source, 1 = authored draft) when the package declares
them.

The save is VERIFIED by reopening the file that was written and reading the
attributes back. A stage that saves, hashes and reports ok has measured
nothing about the bytes a downstream reader will open.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("preserve_assemble_stage")

import numpy as np  # noqa: E402
import bpy  # noqa: E402

from blender_scripts.authoring.preserve import bpyio, job as J  # noqa: E402
from factory.preserve import formats  # noqa: E402
from blender_scripts.authoring import stage_report  # noqa: E402


def _verify_saved(blend: Path, arrays: dict) -> None:
    """Reopen the SAVED FILE and read every attribute back. This is the only
    thing in the stage that measures the artefact rather than the intent, and
    it costs no extra process."""
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    obj = bpy.data.objects.get("PRESERVE_candidate")
    if obj is None:
        raise J.JobError(f"{blend} carries no PRESERVE_candidate object")
    counts = (len(obj.data.vertices), len(obj.data.polygons))
    expect_counts = (len(arrays["V"]), len(arrays["F"]))
    if counts != expect_counts:
        raise J.JobError(f"saved blend holds {counts} verts/faces, the package holds {expect_counts}")
    checks = [("owner_domain", "FACE", arrays["owner_face"]), ("origin_face", "POINT", arrays["origin_face"])]
    if "semantic" in arrays:
        checks.append(("semantic_class", "POINT", arrays["semantic"]))
    if "face_state" in arrays:
        checks.append(("preserve_state", "FACE", arrays["face_state"]))
    for name, domain, expected in checks:
        attr = obj.data.attributes.get(name)
        if attr is None or attr.domain != domain or attr.data_type != "INT":
            raise J.JobError(f"saved blend carries no INT {domain} attribute {name!r} "
                             f"(found {None if attr is None else (attr.domain, attr.data_type)})")
        got = np.empty(len(attr.data), dtype=np.int32)
        attr.data.foreach_get("value", got)
        want = np.asarray(expected, dtype=np.int32)
        if got.shape != want.shape or not np.array_equal(got, want):
            raise J.JobError(f"attribute {name!r} did not survive the save "
                             f"({got.shape} vs {want.shape})")


def main() -> None:
    job = J.load_job(J.job_path_from_argv())
    arrays, meta = formats.read_package(Path(job["inputs"]["candidate"]))
    blend = Path(job["outputs"]["blend"])
    if blend.exists():
        raise J.JobError(f"{blend} exists; a candidate is never overwritten")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = bpyio.object_from_arrays("PRESERVE_candidate", arrays["V"], arrays["F"],
                                   {"owner_domain": arrays["owner_face"]})
    attr = obj.data.attributes.new("origin_face", "INT", "POINT")
    attr.data.foreach_set("value", np.asarray(arrays["origin_face"], dtype=np.int32))
    if "semantic" in arrays:                     # Amendment 4: the source's class per vertex, read from origin faces
        attr = obj.data.attributes.new("semantic_class", "INT", "POINT")
        attr.data.foreach_set("value", np.asarray(arrays["semantic"], dtype=np.int32))
    if "face_state" in arrays:                   # 0 = protected source, 1 = authored draft
        attr = obj.data.attributes.new("preserve_state", "INT", "FACE")
        attr.data.foreach_set("value", np.asarray(arrays["face_state"], dtype=np.int32))
    obj["preserve_package_digest"] = meta["digest"]
    obj["preserve_source_sha256"] = meta["source_sha256"]
    blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    _verify_saved(blend, arrays)
    h = hashlib.sha256(blend.read_bytes()).hexdigest()
    blend.with_suffix(".blend.sha256").write_text(h + "\n", encoding="utf-8", newline="\n")
    stage_report.write_stage_report(blend, stage="preserve_assemble_stage",
                                    extra={"preserve_package_digest": meta["digest"],
                                           "preserve_source_sha256": meta["source_sha256"]})


main()
