"""Opt-in Relay Blink provenance and transport, never runtime acceptance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

class BlinkError(ValueError):
    pass


def _need(value, message):
    if not value:
        raise BlinkError("Relay Blink: " + message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, "duplicate JSON key " + key)
        result[key] = value
    return result


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(manifest, repo_root):
    """Join exact export/rig files; return an absolute, derived Editor binding.

    Report pins use their producer's path frame: receipt-local candidates and
    proofs, repo-relative profiles and their inputs. This verifies the producer
    evidence, not Unity's interpretation or VRChat's automatic blink behavior.
    """
    _need("relay_blink_binding" not in manifest, "caller-supplied binding refused")
    declaration = (manifest.get("unity") or {}).get("relay_blink_frames")
    if declaration is None and "relay_blink_frames" not in (manifest.get("unity") or {}):
        return None
    # NumPy is a DCC extra. Legacy manifests must not acquire that dependency.
    from factory.dcc import relay_blink_frames as frames
    _need((manifest.get("avatar") or {}).get("id") == "relay", "foreign avatar")
    _need(isinstance(declaration, dict) and set(declaration) == {
        "export_receipt", "renderer", "output_mesh_asset"}, "exact declaration required")
    _need(declaration["renderer"] == "Relay_Body", "unsupported renderer")
    output = declaration["output_mesh_asset"]
    _need(isinstance(output, str) and re.fullmatch(
        r"Assets/AvatarFactory/Derived/RelayBlink/relay/[A-Za-z0-9_-]+\.asset", output),
        "fresh derived Relay mesh path required")
    eye = (manifest.get("descriptor") or {}).get("eye_look") or {}
    _need(eye.get("enabled") is True and eye.get("eyelid_type") == "Blendshapes"
          and eye.get("eyelids_mesh") == "Relay_Body" and eye.get("blink_blend_shape") == "Blink",
          "descriptor must bind Relay_Body Blink")
    root = Path(repo_root).resolve()
    files = {}

    def pin(value, base, role=None):
        _need(isinstance(value, dict) and set(value) == {"path", "sha256"}, "exact path/SHA pin required")
        _need(isinstance(value["path"], str) and value["path"] and
              isinstance(value["sha256"], str) and re.fullmatch("[0-9a-f]{64}", value["sha256"]),
              "invalid file pin")
        path = (base / value["path"]).resolve()
        _need(path.is_file() and _sha(path) == value["sha256"], "missing/changed input: " + str(path))
        if role:
            files[role] = dict(role=role, path=path.as_posix(), sha256=value["sha256"])
        return path

    def read(value, base, role):
        path = pin(value, base, role)
        data = json.loads(path.read_text("utf-8"), object_pairs_hook=_object)
        _need(isinstance(data, dict), "object record required: " + role)
        return data, path

    def same(value, base, target):
        _need(pin(value, base) == target, "cross-record input mismatch")

    def identity(data, schema):
        _need(data.get("schema") == schema and data.get("product") == "relay"
              and data.get("lineage_id") == "relay-v1", "foreign/unsupported " + schema)

    def proof(receipt, receipt_path, candidate, role):
        data, path = read((receipt.get("source_consumption") or {}).get("proof"), receipt_path.parent, role)
        _need(data.get("schema") == "af-source-consumption-proof/1"
              and isinstance(receipt.get("operation_id"), str) and receipt["operation_id"]
              and data.get("operation_id") == receipt["operation_id"]
              and isinstance(receipt.get("action"), str) and receipt["action"]
              and data.get("action") == receipt["action"], "proof operation mismatch")
        same(data.get("candidate"), path.parent, candidate)
        return data.get("diagnostics") or {}, path

    try:
        receipt, receipt_path = read(declaration["export_receipt"], root, "export_receipt")
        status = "FBX_GEOMETRY_VERIFIED_MATERIAL_DELIVERY_PENDING"
        _need(receipt.get("schema") == "af-relay-export-receipt/1" and receipt.get("status") == status
              and receipt.get("acceptance_gate") is False, "unverified export receipt")
        fbx = pin(receipt.get("candidate"), receipt_path.parent, "source_fbx")
        _need(fbx.suffix.lower() == ".fbx" and fbx == (root / manifest["source_assets"]["fbx"]).resolve(),
              "manifest source differs from export candidate")
        report, report_path = read(receipt.get("export_report"), receipt_path.parent, "export_report")
        identity(report, "af-relay-export-report/2")
        _need(report.get("status") == status and report.get("acceptance_gate") is False
              and report.get("geometry_round_trip_clean") is True, "unverified export geometry")
        exported = report.get("export") or {}
        same({k: exported.get(k) for k in ("path", "sha256")}, report_path.parent, fbx)
        _need(type(exported.get("bytes")) is int and exported["bytes"] == fbx.stat().st_size,
              "export byte count mismatch")
        profile, _ = read(report.get("export_profile"), root, "export_profile")
        identity(profile, "af-relay-export-profile/3")
        _need(profile.get("material_delivery") == "SOURCE_SIDECAR", "unsupported material delivery")
        blend = pin(profile.get("input_scene"), root, "source_blend")
        _need(blend.suffix.lower() == ".blend", "rigged Blend required")
        same(dict(path=report.get("source_blend"), sha256=report.get("source_sha256")), root, blend)
        rig_receipt, rig_receipt_path = read(profile.get("rig_receipt"), root, "rig_receipt")
        _need(rig_receipt.get("schema") == "af-relay-rig-receipt/1"
              and rig_receipt.get("status") == "RIG_BASELINE_FOR_INSPECTION"
              and rig_receipt.get("acceptance_gate") is False, "unverified rig receipt")
        same(rig_receipt.get("candidate"), rig_receipt_path.parent, blend)
        rig_report, rig_report_path = read(profile.get("rig_report"), root, "rig_report")
        identity(rig_report, "af-relay-rig-report/1")
        _need(rig_report.get("saved_reload_verified") is True
              and rig_report.get("original_materials_unchanged") is True, "unverified rig preservation")
        same(report.get("rig_report"), root, rig_report_path)
        same(rig_receipt.get("rig_report"), rig_receipt_path.parent, rig_report_path)
        rig_profile, _ = read(rig_receipt.get("rig_profile"), root, "rig_profile")
        identity(rig_profile, "af-relay-rig-profile/2")
        diagnostics, proof_path = proof(rig_receipt, rig_receipt_path, blend, "rig_proof")
        same(diagnostics.get("report"), proof_path.parent, rig_report_path)
        _need(diagnostics.get("rig_profile_sha256") == files["rig_profile"]["sha256"], "rig profile proof mismatch")
        diagnostics, proof_path = proof(receipt, receipt_path, fbx, "export_proof")
        same(diagnostics.get("export_report"), proof_path.parent, report_path)
        _need(diagnostics.get("source_postflight_sha256") == files["source_blend"]["sha256"], "export source proof mismatch")
        contract = frames.validate(report.get("blink_frame_contract"))
        _need(all(data.get("blink_frame_contract") == contract for data in (profile, rig_report, rig_profile)),
              "Blink coordinate contracts differ")
        shapes = (profile.get("meshes") or {}).get("Relay_Body", [])
        _need(isinstance(shapes, list) and all(isinstance(n, str) for n in shapes)
              and len(shapes) == len(set(shapes)) and set(frames.NAMES) <= set(shapes)
              and {n for n in shapes if n.startswith("AF_Blink")} == set(frames.NAMES[:-1]), "unexpected Blink source inventory")
        origin = report.get("blink_frame_source") or {}
        _need(origin.get("json_pointer") == "/blink_frame_contract", "unsupported Blink source pointer")
        same(origin.get("report"), root, rig_report_path)
        observed = report.get("blink_frame_export") or {}
        same(observed.get("source_scene"), root, blend)
        _need(observed.get("coordinate_verification") == "BIJECTIVE_ORIENTED_RENDERED_CORNERS_AND_WORLD_DELTAS"
              and observed.get("runtime_binding") == "NOT_BOUND" and observed.get("acceptance_gate") is False,
              "unsupported export coordinate interpretation")
        hashes = observed.get("fbx_observed_local_coordinate_sha256")
        _need(isinstance(hashes, dict) and set(hashes) == set(frames.NAMES)
              and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()),
              "missing FBX coordinate observations")
        # Export may compact unused rows. Its observed local hashes intentionally
        # are NOT compared to the rig's whole-array Blender coordinate hashes.
        binding = dict(schema="af-relay-blink-binding/1", product="relay", lineage_id="relay-v1",
                       renderer="Relay_Body", output_mesh_asset=output, source_contract=contract,
                       files=[files[k] for k in sorted(files)])
        lines = [binding[k] for k in ("schema", "product", "lineage_id", "renderer", "output_mesh_asset")]
        lines += [f"{r['weight']}|{r['source_shape']}|{r['coordinate_sha256']}" for r in contract["frames"]]
        lines += [f"{r['role']}|{r['path']}|{r['sha256']}" for r in binding["files"]]
        binding["digest"] = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
        # Refuse an input changing during evidence collection, too.
        for item in binding["files"]:
            _need(_sha(Path(item["path"])) == item["sha256"], "input changed during binding")
        return binding
    except (OSError, ValueError, KeyError, TypeError, frames.Refused) as exc:
        if isinstance(exc, BlinkError):
            raise
        raise BlinkError("Relay Blink: cannot verify binding: " + str(exc)) from exc
