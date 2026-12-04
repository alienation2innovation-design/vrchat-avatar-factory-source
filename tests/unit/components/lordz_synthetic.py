"""Synthetic contract trees for the component tests.

The production `contracts/components/lord-z/` tree is GENERATED from a
real Blender measurement (plan Task 4, Step 4) and is not required
here: every rule is proved on a synthetic foundation with plausible
numbers, written under tmp_path in the exact layout the loaders read.
"""
from __future__ import annotations

import json
from pathlib import Path

from factory.components import catalog


def synthetic_foundation_doc() -> dict:
    """A complete, schema-valid foundation with made-up measurements."""
    stations = {
        "head-neck": 1.78, "neck-torso": 1.62, "shoulder-left": 1.60,
        "shoulder-right": 1.60, "elbow-left": 1.30, "elbow-right": 1.30,
        "wrist-left": 1.02, "wrist-right": 1.02, "hip-left": 0.95,
        "hip-right": 0.95, "knee-left": 0.55, "knee-right": 0.55,
        "tail-root": 0.98,
    }
    interfaces = {}
    for iid, spec in catalog.INTERFACE_SPECS.items():
        row = {
            "kind": spec.kind,
            "between": list(spec.between),
            "owner": spec.owner,
            "protected_band_m": 0.025,
        }
        if spec.kind == "seam":
            row["station"] = {"z_m": stations[iid], "method": "synthetic",
                              "confidence": "HIGH"}
            row["plane_normal"] = [0.0, 0.0, 1.0]
            row["perimeter_m"] = 0.3
            row["local_frame"] = {"origin_m": [0.0, 0.0, stations[iid]],
                                  "x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0],
                                  "z": [0.0, 0.0, 1.0]}
        else:
            row["station"] = {"z_m": "UNMEASURED", "method": "attachment",
                              "confidence": "UNMEASURED"}
            row["plane_normal"] = "UNMEASURED"
            row["perimeter_m"] = "UNMEASURED"
            row["local_frame"] = "UNMEASURED"
        interfaces[iid] = row
    return {
        "schema": catalog.FOUNDATION_SCHEMA,
        "avatar_id": "lord-z",
        "lineage_id": "lord-z-full-rebuild-v1",
        "units": "m",
        "measurement": {
            "receipt_path": "builds/_avatar/lord-z/foundation/synthetic/measurement-receipt.json",
            "receipt_sha256": "1" * 64,
            "sources": [{"source_id": "meshy-full-body/model.glb",
                         "sha256": "2" * 64}],
        },
        "coordinate_system": {
            "blender": {"up": "+Z", "forward": "-Y", "handedness": "right"},
            "unity": {"up": "+Y", "forward": "+Z", "handedness": "left"},
            "conversion": "FBX export: -Z forward, Y up",
        },
        "rest_pose": {"convention": "as-generated A-pose; re-rested to T-pose at rig_weights",
                      "measured_arm_abduction_deg": "UNMEASURED"},
        "scale": {"raw_height_m": 1.9, "target_stature_m": 2.1,
                  "scale_factor": 2.1 / 1.9,
                  "why": "synthetic"},
        "chirality": {"character_left_is": "+X",
                      "verified_by": "synthetic",
                      "left_hand_derivation": "reflection of the right source about x = c_x"},
        "skeleton_roots": {"hips_m": [0.0, 0.0, 1.0]},
        "components": list(catalog.COMPONENT_IDS),
        "dependencies": {k: list(v) for k, v in catalog.DEPENDENCIES.items()},
        "interfaces": interfaces,
        "protected_regions": {
            cid: {"bands": [f"{iid}:band" for iid in catalog.interfaces_of(cid)]}
            for cid in catalog.COMPONENT_IDS
        },
        "surface_ownership": {cid: list(catalog.OWNED_SURFACES[cid])
                              for cid in catalog.COMPONENT_IDS},
        "underlying_body_coverage": {
            "upper-garments": {"body_regions": ["torso", "upper-arms"],
                               "status": "TO_BE_AUTHORED"},
            "trousers-sash-panels": {"body_regions": ["pelvis", "thighs", "lower-legs"],
                                     "status": "TO_BE_AUTHORED"},
        },
        "review_cameras": {"front": {"position_m": [0.0, -4.0, 1.05],
                                     "look_at_m": [0.0, 0.0, 1.05],
                                     "focal_mm": 50}},
        "budgets": {"triangles": 70000, "materials": 4,
                    "texture_memory_mb": 75, "bones": 150,
                    "blendshapes": 120},
        "unmeasured": ["rest_pose.measured_arm_abduction_deg"],
    }


def write_contract_tree(root: Path, foundation_doc: dict | None = None) -> Path:
    doc = foundation_doc or synthetic_foundation_doc()
    base = root / "contracts" / "components" / "lord-z"
    (base / "plans").mkdir(parents=True, exist_ok=True)
    fpath = base / "foundation.json"
    fpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    digest = catalog.foundation_digest_of(doc)
    for cid, plan in catalog.derive_plans(doc, digest).items():
        (base / "plans" / f"{cid}.json").write_text(
            json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (base / "assembly.json").write_text(
        json.dumps(catalog.derive_assembly(doc, digest), indent=2) + "\n",
        encoding="utf-8")
    return root


# --- shared fakes for the runner, review, visual and CLI tests ------------------------

import io  # noqa: E402


class FakeGit:
    """The three git facts the runner binds, without a repository."""

    def __init__(self, head="c" * 40, tracked=(), dirty=False):
        self.head = head
        self.tracked = set(tracked)
        self.dirty = dirty

    def head_sha(self):
        return self.head

    def is_tracked(self, rel):
        return rel in self.tracked

    def tracked_tree_dirty(self):
        return self.dirty


def fake_producer(job):
    """Stands in for the guarded Blender author: writes a candidate,
    boards and technical results into the staging the job names."""
    staging = Path(job["staging"])
    (staging / "candidate.blend").write_bytes(
        b"BLEND:" + job["component"].encode() + b":" + job["iteration"].encode())
    (staging / "review").mkdir()
    (staging / "review" / "front-clay.png").write_bytes(b"PNG1")
    (staging / "review" / "front-textured.png").write_bytes(b"PNG2")
    (staging / "technical.json").write_text(json.dumps(
        fake_technical_rows(staging)), encoding="utf-8")
    return {"ok": True, "transaction_attestation": "PASS",
            "run_id": "fake", "returncode": 0, **fake_boundary(job)}


def fake_boundary(job) -> dict:
    """What the launch boundary adds for a geometry stage: the STAGE's
    receipt, where the job says (inside the staging), and the source
    postflight's verdict on it. Synthetic, like the attestation: the real
    boundary is proved in test_runner_stage_receipt.py against a real child."""
    Path(job["receipt"]).write_text(json.dumps({
        "schema": "af-test-stage-receipt/1", "synthetic": True,
        "operation_id": job.get("operation_id"), "action": job.get("action")}),
        encoding="utf-8")
    return {"derivation": "SOURCE_SURFACE_RETOPOLOGY",
            "source_postflight": {"verdict": "PASS", "problems": []}}


def fake_technical_rows(staging: Path) -> dict:
    """Technical rows for a synthetic candidate, EVERY one evidence-bound:
    `runner.run_iteration` refuses a row that is the bare word PASS (Plan 2
    Task 12), and `review.inspect` refuses a `matched_review` row without
    a sealed CLEAR visual-regression report (Task 11). The evidence says
    `af-test-evidence/1` / `synthetic: True` so nothing can mistake it for
    a measurement."""
    from factory.fidelity import sealed
    rows = {}
    for stage in catalog.TECHNICAL_STAGES:
        doc = sealed.seal({"schema": "af-test-evidence/1", "stage": stage,
                           "verdict": "PASS", "synthetic": True})
        rel = f"evidence-{stage}.json"
        (staging / rel).write_text(json.dumps(doc), encoding="utf-8", newline="\n")
        rows[stage] = {"stage": stage, "status": "PASS", "instrument": "test.evidence",
                       "evidence_path": rel, "evidence_sha256": doc["digest"]}
    report = sealed.seal({"schema": "af-preserve-visual-regression-report/1",
                          "verdict": "VISUAL_REGRESSION_CLEAR", "synthetic": True,
                          "per_camera": {}, "per_region": {}, "rgb_evidence": []})
    (staging / "visual-regression.json").write_text(
        json.dumps(report), encoding="utf-8", newline="\n")
    rows["matched_review"] = {"stage": "matched_review", "status": "PASS",
                              "instrument": "preserve.visualgate",
                              "evidence_path": "visual-regression.json",
                              "evidence_sha256": report["digest"]}
    return rows


class Tty(io.StringIO):
    def isatty(self):
        return True


class TrackedGit:
    """Everything is committed at HEAD, byte for byte."""

    def __init__(self, repo):
        self.repo = repo

    def tracked_at_head(self, rel):
        return (self.repo / rel).is_file()

    def head_blob_contains(self, rel, needle):
        return needle in (self.repo / rel).read_text("utf-8")


class UntrackedGit(TrackedGit):
    def tracked_at_head(self, rel):
        return False


ORDINARY = [{"pid": 1, "name": "python.exe"}, {"pid": 2, "name": "pwsh.exe"},
            {"pid": 3, "name": "WindowsTerminal.exe"}, {"pid": 4, "name": "explorer.exe"}]
