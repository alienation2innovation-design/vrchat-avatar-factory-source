"""Host controls for the synthetic bake probe; these never launch Blender."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from blender_scripts.qa import normal_transfer_probe as probe


def snapshot():
    return {"vertices": [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]],
            "triangles": [[0, 1, 2]], "uv": [[0., 0.], [1., 0.], [1., 1.]]}


def pixels(direction):
    rgb = (np.asarray(direction) + 1.) / 2.
    return np.tile(np.r_[rgb, 1.], (64, 64, 1))


def observe(name, direction=None, after=None):
    before = snapshot()
    return probe.evaluate_case(name, pixels(direction if direction is not None
                                           else probe.expected_direction(name)),
                               before, before if after is None else after)


def test_expected_tangent_frames_are_independent_analytic_controls():
    assert probe.expected_direction("flat") == (0., 0., 1.)
    assert probe.expected_direction("map_off") == (0., 0., 1.)
    assert probe.expected_direction("tilted") == (.36, .48, .8)
    assert probe.expected_direction("rotated_uv") == (-.48, .36, .8)
    assert probe.expected_direction("mirrored_uv") == (-.36, .48, .8)


@pytest.mark.parametrize("name", ["tilted", "rotated_uv", "mirrored_uv"])
def test_constructed_uv_basis_matches_analytic_direction(name):
    # Derive dP/du and dP/dv independently from the actual fixture's UV corners.
    uv = np.asarray(probe.UVS[name if name in probe.UVS else "identity"])
    dp = np.array([[2., 0., 0.], [2., 2., 0.]])
    tangent, bitangent = np.linalg.solve(uv[[1, 2]] - uv[0], dp)
    tangent /= np.linalg.norm(tangent)
    bitangent /= np.linalg.norm(bitangent)
    world = np.array([.36, .48, .8])
    assert np.allclose([world @ tangent, world @ bitangent, world[2]],
                       probe.expected_direction(name))


def test_all_correct_frames_pass_only_the_synthetic_hypothesis():
    result = probe.evaluate_suite([observe(name) for name in probe.CASES])
    assert result["status"] == "SYNTHETIC_TRANSFER_OBSERVED"
    assert result["acceptance_gate"] is False
    assert result["runtime_acceptance"] == "UNVERIFIED"
    assert result["source_shader_detail_on_off_angle_degrees"] > 36.


@pytest.mark.parametrize("name", ["tilted", "rotated_uv", "mirrored_uv"])
def test_vertex_normal_only_bake_fails(name):
    assert not observe(name, (0., 0., 1.))["passed"]


@pytest.mark.parametrize("name", ["rotated_uv", "mirrored_uv"])
def test_copying_original_map_without_tangent_reexpression_fails(name):
    assert not observe(name, (.36, .48, .8))["passed"]


def test_every_addressed_sample_must_pass_not_just_mean():
    image = pixels((0., 0., 1.))
    image[24, 24, :3] = 0.
    row = probe.evaluate_case("flat", image, snapshot(), snapshot())
    assert not row["passed"]
    assert row["bad_sample_count"] == 1
    assert [24, 24] in row["bad_sample_addresses_xy"]


def test_eight_bit_normal_quantization_is_accepted():
    image = np.round(pixels((.36, .48, .8)) * 255.) / 255.
    assert probe.evaluate_case("tilted", image, snapshot(), snapshot())["passed"]


@pytest.mark.parametrize("damage", ["uv", "vertices"])
def test_post_bake_geometry_or_uv_mutation_fails(damage):
    changed = copy.deepcopy(snapshot())
    changed[damage][0][0] += .000001
    assert not observe("flat", after=changed)["passed"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.2, 1.2])
def test_nonfinite_or_out_of_range_pixels_refused(bad):
    image = pixels((0., 0., 1.))
    image[24, 24, 0] = bad
    with pytest.raises(ValueError):
        probe.evaluate_case("flat", image, snapshot(), snapshot())


def test_wrong_image_dimensions_refused():
    with pytest.raises(ValueError):
        probe.evaluate_case("flat", np.zeros((16, 16, 4)), snapshot(), snapshot())


def test_missing_or_duplicate_case_refuses_a_suite_verdict():
    cases = [observe(name) for name in probe.CASES]
    with pytest.raises(ValueError):
        probe.evaluate_suite(cases[:-1])
    with pytest.raises(ValueError):
        probe.evaluate_suite(cases + [cases[0]])


def test_unchanged_map_on_off_is_not_transfer_evidence():
    cases = [observe(name) for name in probe.CASES]
    cases[2] = observe("map_off", (.36, .48, .8))
    result = probe.evaluate_suite(cases)
    assert result["status"] == "SYNTHETIC_TRANSFER_NOT_OBSERVED"
    assert result["source_shader_detail_on_off_angle_degrees"] < .0001


def test_missing_launcher_lease_refused_before_output_creation(tmp_path, monkeypatch):
    monkeypatch.delenv("AF_BLENDER_TRANSACTION", raising=False)
    out = tmp_path / "not-created"
    with pytest.raises(Exception, match="transaction"):
        probe.prepare_output(out)
    assert not out.exists()


def test_foreign_source_binding_refused_before_output_creation(tmp_path, monkeypatch):
    # Host-only check of the existing cooperative token contract, no Blender run.
    monkeypatch.setenv("AF_BLENDER_TRANSACTION", "host-test-only")
    monkeypatch.setenv("AF_TRANSACTION_SOURCE", str(tmp_path / "avatar.glb"))
    out = tmp_path / "not-created"
    with pytest.raises(ValueError, match="synthetic probe script"):
        probe.prepare_output(out)
    assert not out.exists()


def test_output_is_new_and_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_BLENDER_TRANSACTION", "host-test-only")
    monkeypatch.setenv("AF_TRANSACTION_SOURCE", str(Path(probe.__file__).resolve()))
    out = tmp_path / "fresh"
    proof = probe.prepare_output(out)
    assert out.is_dir()
    assert proof["source_kind"] == "SYNTHETIC_PROBE_CODE"
    sentinel = out / "keep.txt"
    sentinel.write_text("unchanged")
    with pytest.raises(FileExistsError):
        probe.prepare_output(out)
    assert sentinel.read_text() == "unchanged"


def test_launcher_resolves_probe_and_accepts_attested_script_source():
    from tools import lb_qa
    script = Path(probe.__file__).resolve()
    assert lb_qa.resolve_stage("normal_transfer_probe").resolve() == script
    assert lb_qa.validate_source_binding(script, source_path=script,
                                         passthrough=[]).resolve() == script


@pytest.mark.parametrize("kernel_error", [False, True])
def test_failed_probe_records_failure_and_raises(tmp_path, monkeypatch, kernel_error):
    monkeypatch.setenv("AF_BLENDER_TRANSACTION", "host-test-only")
    monkeypatch.setenv("AF_TRANSACTION_SOURCE", str(Path(probe.__file__).resolve()))

    def failed_run(*_args):
        if kernel_error:
            raise RuntimeError("injected kernel execution failure")
        return probe.evaluate_suite([observe(name, (0., 0., 1.)) for name in probe.CASES])

    # This tests failure plumbing only; it never substitutes a successful bake.
    monkeypatch.setattr(probe, "run_blender", failed_run)
    out = tmp_path / "failed-probe"
    with pytest.raises(RuntimeError):
        probe.main(["--out-dir", str(out)])
    report = json.loads((out / "report.json").read_text())
    assert report["acceptance_gate"] is False
    assert report["runtime_acceptance"] == "UNVERIFIED"
    assert report["status"] == ("PROBE_ERROR" if kernel_error else "SYNTHETIC_TRANSFER_NOT_OBSERVED")


def test_unleased_cli_exits_nonzero_without_importing_blender(tmp_path):
    env = dict(os.environ)
    env.pop("AF_BLENDER_TRANSACTION", None)
    out = tmp_path / "absent"
    proc = subprocess.run([sys.executable, "-B", str(Path(probe.__file__).resolve()),
                           "--out-dir", str(out)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "was not launched inside a transaction" in proc.stderr
    assert "No module named 'bpy'" not in proc.stderr
    assert not out.exists()
