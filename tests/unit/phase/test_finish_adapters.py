"""The finish-route adapters (tools/phase/finish_methods.py) and their registrations.

A method is only executable when its adapter imports AND its writer script exists AND the writer is registered in contracts/pipeline/writer-gate.json AND (for a writer that declares an invariant profile) the profile is one the
invariants module knows.  Each adapter must refuse a prepared job that leaves a Lord Z value to a default, and a texture-only writer may declare only an atlas output."""
import importlib
import json
from pathlib import Path

import pytest

from tools.phase import finish_methods as FM, writer_invariants as WI

REPO = Path(__file__).resolve().parents[3]
METHODS = json.loads((REPO / "contracts/pipeline/repair-methods.json").read_text(encoding="utf-8"))
GATE = json.loads((REPO / "contracts/pipeline/writer-gate.json").read_text(encoding="utf-8"))
ADAPTER_SCRIPT = {"yoke_rebuild": "yoke_author", "hem_weave": "tail_hem_weave", "lid_texel_fill": "lid_sheet_texel", "lid_rim_flush": "lid_rim_flush", "albedo_despeckle": "albedo_despeckle",
                  "tongue_present": "tongue_present", "key_spike_smooth": "key_spike_smooth", "weight_smooth": "garment_weight_smooth"}


def _entries():
    return GATE["scripts"]


@pytest.mark.parametrize("method,script", sorted(ADAPTER_SCRIPT.items()))
def test_every_implemented_method_resolves_to_a_registered_existing_writer(method, script):
    target = METHODS["implemented"][method]
    module, func = target.split(":")
    assert callable(getattr(importlib.import_module(module), func))
    path = "tools/phase/%s.py" % script
    assert (REPO / path).is_file()
    entry = _entries().get(path)
    assert entry is not None, "%s is not in the writer gate registry" % path
    prof = entry.get("post_invariants_profile")
    if prof is not None:
        assert prof in WI.PROFILES


@pytest.mark.parametrize("method,missing_one_of", [("lid_rim_flush", {"object": "x"}), ("albedo_despeckle", {"object": "o", "atlas": "a", "out_atlas": "b"}), ("tongue_present", {"object": "o", "tongue": [1, 2]}),
                                                   ("key_spike_smooth", {"object": "o"}), ("weight_smooth", {"garment": "g", "body": "b"})])
def test_adapters_refuse_a_job_that_leaves_values_to_defaults(method, missing_one_of, tmp_path):
    fn = getattr(FM, method)
    with pytest.raises(ValueError, match="explicitly declare"):
        fn(dict(missing_one_of, blend=str(tmp_path / "in.blend"), report=str(tmp_path / "r.json"), out_blend=str(tmp_path / "o.blend")))


def test_key_spike_smooth_needs_keys_unless_basis_mode(tmp_path):
    base = {"object": "o", "region": [0, 1], "blend": str(tmp_path / "in.blend"), "report": str(tmp_path / "r.json"), "out_blend": str(tmp_path / "o.blend")}
    with pytest.raises(ValueError, match="keys"):
        FM.key_spike_smooth(dict(base))
    # basis_mode needs no key list: it gets as far as the input check (the blend does not exist) instead of the explicit-parameter refusal
    with pytest.raises(FileNotFoundError):
        FM.key_spike_smooth(dict(base, basis_mode=True))


def test_run_writer_refuses_a_job_with_no_new_output(tmp_path):
    (tmp_path / "in.blend").write_bytes(b"x")
    spec = {"blend": str(tmp_path / "in.blend"), "report": str(tmp_path / "r.json")}
    with pytest.raises(ValueError, match="new output"):
        FM.run_writer("tools/phase/lid_rim_flush.py", spec, "t", repo_root=REPO)


def test_a_texture_only_job_may_declare_only_an_atlas_and_must_not_reuse_an_existing_output(tmp_path):
    (tmp_path / "in.blend").write_bytes(b"x")
    (tmp_path / "atlas.png").write_bytes(b"png")
    out = tmp_path / "new.png"
    out.write_bytes(b"already here")
    spec = {"blend": str(tmp_path / "in.blend"), "report": str(tmp_path / "r.json"), "atlas": str(tmp_path / "atlas.png"), "out_atlas": str(out)}
    with pytest.raises(ValueError, match="already exists"):
        FM.run_writer("tools/phase/albedo_despeckle.py", spec, "t", repo_root=REPO)


def test_unknown_item_classes_are_in_the_policy_with_executable_methods():
    for cls, method in (("eyelid_geometry", "lid_rim_flush"), ("skin_texture", "albedo_despeckle"), ("mouth_interior", "tongue_present"), ("cloth_weights", "weight_smooth")):
        assert method in METHODS[cls]["allowed"]["*"]
        assert METHODS["implemented"][method]
