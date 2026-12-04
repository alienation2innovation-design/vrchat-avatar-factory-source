"""No old approval or partial measurement may authorize a different arm rig."""
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import bridge


def write(root, name, value):
    path = root / name
    path.write_text(json.dumps(value), encoding="utf-8")
    return ref(path)


def ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def evidence(tmp_path):
    for name in ("source.blend", "neutral.blend", "checkpoint.blend", "screen.png"):
        (tmp_path / name).write_bytes(name.encode())
    source, neutral, checkpoint = [ref(tmp_path / name) for name in
                                    ("source.blend", "neutral.blend", "checkpoint.blend")]
    targets = {"schema": "af-explicit-arm-targets/1", "source_sha256": source["sha256"],
               "shoulder_method": "Measured each shoulder on this surface",
               "flexion_direction_method": "Authored anterior direction on each arm",
               "sides": {}}
    measures = {"source_sha256": source["sha256"], "sides": {}}
    sides = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        s, e, w = [sign, 0, 2], [sign * 2, 0, 2], [sign * 3, 0, 2]
        targets["sides"][side] = {"elbow_world_m": e, "shoulder_cursor_world_m": s,
                                    "flexion_direction_world": [0, -1, 0]}
        measures["sides"][side] = {"shoulder": {"centre_world_m": s},
                                      "bones": {side + "LowerArm": {"tail": w}}}
        sides[side] = {"shoulder_m": s, "elbow_m": e, "wrist_m": w,
                       "hinge_world": [0, 0, -sign]}
    target_ref = write(tmp_path, "targets.json", targets)
    measures["targets_sha256"] = target_ref["sha256"]
    author = {"schema": "af-explicit-arm-chain/1", "source": source, "output": neutral,
              "targets": target_ref, "measurements": write(tmp_path, "measurements.json", measures),
              "sides": sides, "refusals": [],
              "meshes": {"Body": {"surface_data_unchanged": True, "neutral_max_delta_m": 0.0}}}
    check = {"schema": "af-arm-chain-checkpoint/1", "candidate": neutral,
             "output": {"blend": checkpoint["path"], "sha256": checkpoint["sha256"]},
             "refusals": [], "frames": [], "shoulder_frames": []}
    for frame, angle in enumerate((None, 30, 60, 90, 120), 1):
        check["frames"].append({"frame": frame, "target_deg": angle,
                                 "sides": {s: {"absolute_flexion_deg": angle or 0,
                                                "elbow_drift_mm": 0, "wrist_arc_residual_mm": 0,
                                                "cuff_rigid_residual_mm": 0}
                                           for s in ("Left", "Right")}})
    for frame, label in ((6, "SHOULDER ABDUCT 45"), (7, "SHOULDER FORWARD 45 ELBOW 90")):
        check["shoulder_frames"].append({"frame": frame, "label": label,
                                          "central_chest_max_displacement_mm": 0,
                                          "sides": {s: {"elbow_arc_residual_mm": 0,
                                                         "wrist_arc_residual_mm": 0,
                                                         "shoulder_region_edges_over_3x": 0}
                                                    for s in ("Left", "Right")}})
    approval = {"schema": "af-arm-visual-approval/1", "verdict": "APPROVED", "scope": "arm_mechanics",
                "candidate_sha256": neutral["sha256"], "checkpoint_sha256": checkpoint["sha256"],
                "reviewer": "User", "user_words": "I approve these arms", "recorded_at": "2026-09-29T23:30:00Z",
                "evidence": ref(tmp_path / "screen.png")}
    process = {"schema": "af-arm-mechanics-process/1", "candidate": neutral,
               "authoring": write(tmp_path, "author.json", author),
               "checkpoint": write(tmp_path, "check.json", check),
               "visual_approval": write(tmp_path, "approval.json", approval), "prepared_exports": []}
    manifest = {"avatar": {"id": "another-avatar", "blend_source": neutral["path"]},
                "rig": {"animation_type": "Humanoid"}, "unity": {"project": "unity"},
                "arm_mechanics": write(tmp_path, "process.json", process)}
    return tmp_path, manifest, process


def update(evidence, key, mutate):
    root, manifest, process = evidence
    path = Path(process[key]["path"])
    data = json.loads(path.read_text())
    mutate(data)
    process[key] = write(root, path.name, data)
    manifest["arm_mechanics"] = write(root, "process.json", process)


@pytest.mark.parametrize("verb", ["assemble", "build", "test", "publish-preflight", "publish-upload"])
def test_missing_arm_process_refuses_before_unity_or_writes(tmp_path, verb):
    manifest = {"avatar": {"id": "new-avatar"}, "rig": {"animation_type": "Humanoid"},
                "unity": {"project": "unity"}}
    with pytest.raises(bridge.BridgeError, match="arm mechanics.*missing"):
        bridge.run(tmp_path, manifest, verb=verb)
    assert not (tmp_path / "builds").exists()


def test_valid_exact_candidate_has_process_receipt_not_motion_certificate(evidence):
    from factory.limbs.armprocess import require_arm_process
    root, manifest, _ = evidence
    result = require_arm_process(root, manifest, verb="assemble")
    assert result["status"] == "ARM_PROCESS_VERIFIED"
    assert result["candidate_sha256"] == ref(root / "neutral.blend")["sha256"]


@pytest.mark.parametrize("key,mutate,reason", [
    ("authoring", lambda d: d["sides"].pop("Right"), "Right"),
    ("authoring", lambda d: d["refusals"].append("joint moved"), "refusals"),
    ("authoring", lambda d: d["meshes"]["Body"].update(surface_data_unchanged=False), "neutral"),
    ("authoring", lambda d: d["meshes"]["Body"].update(neutral_max_delta_m=0.01), "neutral"),
    ("authoring", lambda d: d["sides"]["Left"].update(hinge_world=[0, 0, 1]), "hinge"),
    ("authoring", lambda d: d["sides"]["Left"].update(wrist_m=[99, 0, 0]), "wrist"),
    ("checkpoint", lambda d: d["frames"].pop(), "120"),
    ("checkpoint", lambda d: d["shoulder_frames"].pop(), "combined"),
    ("checkpoint", lambda d: d["frames"][2]["sides"].pop("Left"), "Left"),
    ("checkpoint", lambda d: d["frames"][3]["sides"]["Right"].update(absolute_flexion_deg=3), "flexion"),
    ("checkpoint", lambda d: d["frames"][3]["sides"]["Right"].update(elbow_drift_mm=float("nan")), "finite"),
    ("checkpoint", lambda d: d["shoulder_frames"][1]["sides"]["Left"].update(shoulder_region_edges_over_3x=1), "stretch"),
    ("visual_approval", lambda d: d.update(candidate_sha256="a" * 64), "candidate"),
    ("visual_approval", lambda d: d.update(checkpoint_sha256="a" * 64), "checkpoint"),
    ("visual_approval", lambda d: d.update(verdict="NUMERIC_PASS"), "approval"),
    ("visual_approval", lambda d: d.pop("user_words"), "user_words"),
])
def test_records_cannot_substitute_for_current_complete_evidence(evidence, key, mutate, reason):
    from factory.limbs.armprocess import ArmProcessError, require_arm_process
    update(evidence, key, mutate)
    with pytest.raises(ArmProcessError, match=reason):
        require_arm_process(evidence[0], evidence[1], verb="test")


@pytest.mark.parametrize("name", ["neutral.blend", "checkpoint.blend", "screen.png", "targets.json"])
def test_actual_files_are_rehashed_including_approval_evidence(evidence, name):
    from factory.limbs.armprocess import ArmProcessError, require_arm_process
    root, manifest, _ = evidence
    (root / name).write_bytes(b"changed after record")
    with pytest.raises(ArmProcessError, match="sha256"):
        require_arm_process(root, manifest, verb="build")


def test_manifest_source_cannot_silently_be_another_candidate(evidence):
    from factory.limbs.armprocess import ArmProcessError, require_arm_process
    root, manifest, _ = evidence
    manifest["avatar"]["blend_source"] = str(root / "source.blend")
    with pytest.raises(ArmProcessError, match="blend_source"):
        require_arm_process(root, manifest, verb="assemble")


def prepared(evidence):
    root, manifest, process = evidence
    path = root / "prepared.blend"
    path.write_bytes(b"prepared")
    report = {"schema": "af-prune-material-slots/1", "subject": process["candidate"],
              "output": ref(path), "refusals": [],
              "unchanged": {k: True for k in ("coordinates", "uv_layers", "weights", "face_material_names")},
              "arm_mechanics_preservation": {"before": "a" * 64, "after": "a" * 64, "reloaded": "a" * 64}}
    process["prepared_exports"] = [write(root, "prepared.json", report)]
    manifest["arm_mechanics"] = write(root, "process.json", process)
    manifest["avatar"]["blend_source"] = str(path)
    return report


def test_prepared_derivative_requires_exact_preserving_report_chain(evidence):
    from factory.limbs.armprocess import require_arm_process
    prepared(evidence)
    result = require_arm_process(evidence[0], evidence[1], verb="assemble")
    assert result["export_source_sha256"] == ref(evidence[0] / "prepared.blend")["sha256"]


@pytest.mark.parametrize("mutation", [
    lambda d: d.pop("arm_mechanics_preservation"),
    lambda d: d["arm_mechanics_preservation"].update(after="b" * 64),
    lambda d: d["arm_mechanics_preservation"].update(reloaded="b" * 64),
    lambda d: d["subject"].update(sha256="b" * 64),
    lambda d: d["unchanged"].update(weights=False),
])
def test_old_partial_or_mutating_preparation_cannot_inherit_approval(evidence, mutation):
    from factory.limbs.armprocess import ArmProcessError, require_arm_process
    report = prepared(evidence)
    mutation(report)
    root, manifest, process = evidence
    process["prepared_exports"] = [write(root, "prepared.json", report)]
    manifest["arm_mechanics"] = write(root, "process.json", process)
    with pytest.raises(ArmProcessError):
        require_arm_process(root, manifest, verb="test")


def test_diagnostics_and_nonhumanoid_builds_do_not_invent_human_arm_requirements(tmp_path):
    from factory.limbs.armprocess import require_arm_process
    human = {"rig": {"animation_type": "Humanoid"}}
    for verb in ("inspect", "motion-probe", "play-probe", "describe"):
        assert require_arm_process(tmp_path, human, verb=verb) is None
    assert require_arm_process(tmp_path, {"rig": {"animation_type": "Generic"}}, verb="assemble") is None
