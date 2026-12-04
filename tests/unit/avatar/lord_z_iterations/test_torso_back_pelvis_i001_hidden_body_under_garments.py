"""torso-back-pelvis i001: the body under the garments.

The focused test for defect `hidden-body-under-garments` (Gary's
CHANGE_AGAIN on i000, 2026-09-11). RED while the correction module is
absent; GREEN only when the module at the defect packet's derived path
declares the packet's mask digest, plans the hidden body from the
master's skin texels and the region rule alone, and describes what it
changed and what it leaves to the garment components.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tests" / "unit" / "avatar")):
    if p not in sys.path:
        sys.path.insert(0, p)

from blender_scripts.authoring.lord_z import body_core as BC  # noqa: E402

MODULE = "blender_scripts.authoring.lord_z.iterations.torso_back_pelvis.i001_hidden_body_under_garments"
SELECTOR = REPO_ROOT / "runtime" / "lord-z" / "corrections" / "torso-back-pelvis.json"


def _module():
    return importlib.import_module(MODULE)


def test_the_correction_module_exists_at_the_derived_path():
    module = _module()
    assert module.COMPONENT_ID == "torso-back-pelvis"
    assert module.SEQUENCE == 1
    assert module.SLUG == "hidden-body-under-garments"


def test_the_module_declares_the_defect_packets_mask_digest():
    module = _module()
    digest = module.MUTABLE_MASK_SHA256
    assert isinstance(digest, str) and len(digest) == 64
    if not SELECTOR.is_file():
        pytest.skip("no correction selector in this checkout; the digest is "
                    "checked against the packet by the runner before any run")
    selector = json.loads(SELECTOR.read_text("utf-8"))
    packet_path = selector.get("defect_packet_path") or selector.get("defect_path")
    if not packet_path:
        pytest.skip("the selector names no defect packet yet")
    packet = json.loads(Path(packet_path).read_text("utf-8"))
    if packet.get("next_sequence") != 1:
        pytest.skip("the open packet is a later iteration's; this digest was "
                    "verified by the runner when i001 ran")
    assert digest == packet["mutable_mask_sha256"]
    assert module.__file__.replace("\\", "/").endswith(packet["iteration_module_path"])


def test_apply_takes_the_context_and_the_lent_operators_only():
    module = _module()
    sig = inspect.signature(module.apply)
    assert list(sig.parameters) == ["context", "job", "ops", "staging"]
    assert all(sig.parameters[k].kind is inspect.Parameter.KEYWORD_ONLY
               for k in ("job", "ops", "staging"))
    source = inspect.getsource(module)
    assert "bpy.ops" not in source              # the operators are lent, never driven
    assert "contracts/attachment" not in source


def _clothed_torso(rings=30, segs=48, radius=0.15):
    pts, rgb = [], []
    for i in range(rings):
        z = -0.4 + 0.9 * i / (rings - 1)
        for j in range(segs):
            a = 2 * np.pi * j / segs
            garment = (-0.1 < z < 0.2) and (np.sin(a) < -0.3)
            r = radius + (0.03 if garment else 0.0)
            pts.append([r * np.cos(a), r * np.sin(a), z])
            rgb.append([0.1, 0.3, 0.1] if garment else [0.35, 0.25, 0.37])
    return np.asarray(pts), np.asarray(rgb)


def test_the_plan_reconstructs_the_body_under_the_cloth_from_skin_and_region_only():
    module = _module()
    pts, rgb = _clothed_torso()
    region = np.ones(pts.shape[0], dtype=bool)
    region[pts[:, 2] > 0.4] = False               # the neck is not the torso's
    plan = module.plan_hidden_body(pts, rgb, region, z_from=-0.4, z_to=0.4,
                                   clamp_x_above_z=None, clamp_x_m=None)
    assert plan["skin_vertices"] > 0 and plan["garment_vertices"] > 0
    verts, tris = plan["vertices"], plan["triangles"]
    assert verts[:, 2].max() <= 0.4 + 1e-9 and verts[:, 2].min() >= -0.4 - 1e-9
    report = BC.require_manifold_sheet(tris, verts.shape[0], expected_loops=2)
    assert report["boundary_loops"] == 2
    # under the vest the body sits inside the cloth; elsewhere it is the skin
    mid = verts[np.abs(verts[:, 2] - 0.05) < 0.03]
    front = mid[mid[:, 1] < -0.05]
    back = mid[mid[:, 1] > 0.05]
    assert np.linalg.norm(front[:, :2], axis=1).max() < 0.18 - 0.01
    assert abs(np.linalg.norm(back[:, :2], axis=1).mean() - 0.15) < 0.01
    assert plan["rule"] and plan["inset_m"] > 0
    assert plan["skin_colour_rgb"] is not None


def test_the_change_is_described_and_the_garments_are_left_to_their_components():
    module = _module()
    described = module.describe_change()
    assert any("hidden" in c.lower() or "under" in c.lower() for c in described["changed"])
    left = " ".join(described["remains"]).lower()
    for garment in ("vest", "medallion", "sash", "waistband", "trousers", "panel"):
        assert garment in left, garment
    assert described["excluded_components"] == ["upper-garments", "trousers-sash-panels",
                                                "accessories"]
