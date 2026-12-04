"""AT-S1 — canonical base ingestion determinism + in-Blender reopen.

Two bounded real-Blender launches:
  1. the full ingestion pipeline re-run from the immutable staging
     bundle into a temp dir — its output must be BYTE-IDENTICAL to the
     committed m1a-r4 STAGE archive (history/m1a-r4/), and the
     host-side promotion chain run on that fresh stage must reproduce
     the committed CANONICAL m1a-r6 artifacts byte-identically (the
     complete source-to-canonical reproducibility contract),
  2. an in-Blender rebuild of the canonical mesh from the committed
     data, saved and reopened, re-verifying counts + topology hash.

A skipped test here is never a pass; conftest.py skips the module only
when the pinned Blender executable is absent. The staging bundle is
required (it is preserved, immutable, outside git).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.blender_locator import locate_blender

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PRODUCTION_BASE = (
    REPO_ROOT / "blender_scripts" / "builder" / "v2" / "data" / "production_base"
)
INGEST_SCRIPT = REPO_ROOT / "blender_scripts" / "authoring" / "ingest_base.py"
STAGING_BLEND = (
    REPO_ROOT
    / "builds"
    / "_adoption"
    / "human-base-meshes-v1.4.1"
    / "extracted"
    / "human-base-meshes-bundle-v1.4.1"
    / "human_base_meshes_bundle.blend"
)

pytestmark = pytest.mark.blender

@pytest.fixture(scope="module")
def blender_exe():
    return locate_blender(REPO_ROOT / "config" / "factory.toml").exe


@pytest.fixture(scope="module")
def reingested(blender_exe, tmp_path_factory):
    if not STAGING_BLEND.is_file():
        pytest.skip("staging bundle not present on this machine (never faked)")
    out_dir = tmp_path_factory.mktemp("s1-reingest")
    # landmarks are frozen authored data consumed (not regenerated) by ingestion
    (out_dir / "landmarks.json").write_bytes(
        (PRODUCTION_BASE / "landmarks.json").read_bytes()
    )
    result = subprocess.run(
        [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python",
            str(INGEST_SCRIPT),
            "--",
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        timeout=1200,
    )
    return out_dir, result


def test_ingestion_reruns_clean(reingested):
    _, result = reingested
    assert result.returncode == 0, result.stdout + result.stderr
    assert "INGEST OK" in result.stdout


def test_ingestion_is_byte_identical_to_the_committed_r4_stage(reingested):
    out_dir, _ = reingested
    stage = PRODUCTION_BASE / "history" / "m1a-r4"
    for name in ("base_body.json", "symmetry_map.json", "provenance.json"):
        committed = (stage / name).read_bytes()
        regenerated = (out_dir / name).read_bytes()
        assert regenerated == committed, (
            f"{name} drifted from the committed m1a-r4 stage archive"
        )


def test_promotion_chain_on_the_fresh_stage_reproduces_canonical(reingested):
    """Host-side promotion run on the FRESHLY re-ingested stage (not
    the archive) must reproduce the committed canonical bytes — the
    end-to-end source-to-canonical proof."""
    import sys
    sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
    from builder.v2 import base_data, promotion

    out_dir, _ = reingested
    docs = promotion.promote(out_dir)
    for name, key in (
        ("base_body.json", "base_body"),
        ("symmetry_map.json", "symmetry_map"),
        ("provenance.json", "provenance"),
        ("weights.json", "weights"),
        ("weight_provenance.json", "weight_provenance"),
    ):
        committed = (PRODUCTION_BASE / name).read_bytes()
        regenerated = base_data.canonical_json_bytes(docs[key]) + b"\n"
        assert regenerated == committed, (
            f"{name}: the promotion chain on a fresh ingestion drifted "
            "from the committed canonical data"
        )


REOPEN_SNIPPET = r"""
import json, sys
from pathlib import Path
import bpy

repo = Path(sys.argv[sys.argv.index("--") + 1])
out = Path(sys.argv[sys.argv.index("--") + 2])
sys.path.insert(0, str(repo / "blender_scripts"))
from builder.v2 import base_data, mesh_checks

base = base_data.load_base_body()

def snapshot(mesh):
    faces = [tuple(p.vertices) for p in mesh.polygons]
    return {
        "verts": len(mesh.vertices),
        "faces": len(faces),
        "loops": len(mesh.loops),
        "uv_layers": [l.name for l in mesh.uv_layers],
        "topology_hash": mesh_checks.topology_hash(faces),
    }

mesh = bpy.data.meshes.new("CanonicalBody")
mesh.from_pydata([tuple(v) for v in base["verts"]], [], [tuple(f) for f in base["faces"]])
mesh.update()
uv = mesh.uv_layers.new(name=base["uv"]["layer"])
for i, pair in enumerate(base["uv"]["uvs"]):
    uv.uv[i].vector = pair
obj = bpy.data.objects.new("CanonicalBody", mesh)
bpy.context.collection.objects.link(obj)
built = snapshot(mesh)

blend = out / "canonical_reopen.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend))
bpy.ops.wm.open_mainfile(filepath=str(blend))
reopened = snapshot(bpy.data.objects["CanonicalBody"].data)

(out / "reopen_result.json").write_text(
    json.dumps({"built": built, "reopened": reopened}), encoding="utf-8"
)
"""


def test_canonical_mesh_survives_blender_reopen(blender_exe, tmp_path):
    script = tmp_path / "reopen_check.py"
    script.write_text(REOPEN_SNIPPET, encoding="utf-8")
    result = subprocess.run(
        [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python",
            str(script),
            "--",
            str(REPO_ROOT),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads((tmp_path / "reopen_result.json").read_text(encoding="utf-8"))
    expected = {
        "verts": 11211,
        "faces": 11212,
        "loops": 44842,
        "uv_layers": ["UVMap"],
        "topology_hash": "44231daddc0b862e83829b3f971188b90c"
                         "717bfa3822ad6a8d40b91f7d487585",
    }
    assert payload["built"] == expected
    assert payload["reopened"] == expected
