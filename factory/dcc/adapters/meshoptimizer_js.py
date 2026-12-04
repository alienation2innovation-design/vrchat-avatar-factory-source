"""Evaluation-only meshoptimizer JS/WASM index reduction through the DCC gateway.

This has no registry entry or production route. A local evaluation caller seals
all inputs (six, or seven for the explicit seam experiment) in an exchange,
probes Node, prepares once, and invokes through
gateway.attempt. verify_from_attempt checks an invocation without sealing or
claiming a production/visual verdict. No vertex compaction or surface matching.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from factory.dcc import gltf, gltfcheck
from factory.dcc.capabilities import ToolPin
from factory.dcc.model import DccContractError

CAPABILITY = "meshoptimizer-js"
SOURCE_COMMIT = "9d9890c73011d75920af614485296d1e03e95448"
LIBRARY_SHA256 = "c77634874ca565e1445bbb140c1a626ae8f4c71d7fa69e332806955fb1337824"
PACKAGE_SHA256 = "25ab31c7544e8f8d05dbdb3955cd89189dcaea860039538c348295df2bb6effb"
RUNNER = Path(__file__).with_name("meshoptimizer_js_runner.mjs")
SETTINGS_SCHEMA = "af-meshoptimizer-js-settings/3"
EXPERIMENT_SETTINGS_SCHEMA = "af-meshoptimizer-js-settings/4"
EXPERIMENT_DOMAIN = "geometry_seam_experiment"
SEAM_MASK_SCHEMA = "af-meshoptimizer-js-experimental-seam-mask/1"
SEAM_DIMENSIONS = ("base_color_linear_abs", "metallic_abs", "roughness_abs", "normal_degrees")
SEAM_UNVERIFIED = ["mip_filtering", "tangent_space_normal_map", "unsampled_surface"]
BOUNDARY_SETTINGS_SCHEMA = "af-meshoptimizer-js-settings/2"
LEGACY_SETTINGS_SCHEMA = "af-meshoptimizer-js-settings/1"
PROTECTION_SCHEMA = "af-meshoptimizer-js-protection/1"
REPORT_SCHEMA = "af-meshoptimizer-js-report/1"
ROLES = {"input": "scene", "protection": "protection", "settings": "settings",
         "library": "library", "runner": "runner", "package": "package"}
ENVIRONMENT = ("SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "PATHEXT", "COMSPEC")


def _need(ok, message):
    if not ok:
        raise DccContractError(message)


def sha256_file(path):
    """Pure byte hashing; numerical helpers must not import host exchange schema."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Settings:
    target_triangles: int
    target_error: float = 0.01
    normal_weight: float = 1.0
    uv_weight: float = 1.0
    preserve_uv_boundaries: bool = False
    solver_domain: str = "geometry"
    position_weight: float = 1.0
    seam_mask_sha256: str | None = None

    def __post_init__(self):
        _need(type(self.target_triangles) is int and self.target_triangles > 0,
              "target_triangles must be a positive integer")
        _need(type(self.preserve_uv_boundaries) is bool, "preserve_uv_boundaries must be boolean")
        _need(self.solver_domain in ("geometry", "uv_chart", EXPERIMENT_DOMAIN), "unsupported solver_domain")
        experiment = self.solver_domain == EXPERIMENT_DOMAIN
        _need((experiment and isinstance(self.seam_mask_sha256, str) and
               re.fullmatch(r"[0-9a-f]{64}", self.seam_mask_sha256) and not self.preserve_uv_boundaries)
              or (not experiment and self.seam_mask_sha256 is None), "experimental seam mask binding/domain invalid")
        _need(self.solver_domain != "uv_chart" or self.preserve_uv_boundaries,
              "uv_chart requires preserve_uv_boundaries")
        for name, high in (("target_error", 1), ("normal_weight", 100), ("uv_weight", 100), ("position_weight", 100)):
            value = getattr(self, name)
            _need(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= high,
                  f"{name} must be finite in [0, {high}]")

    def to_document(self):
        fields = asdict(self)
        experiment = self.solver_domain == EXPERIMENT_DOMAIN
        if not experiment:
            fields.pop("seam_mask_sha256")
        return {"schema": EXPERIMENT_SETTINGS_SCHEMA if experiment else SETTINGS_SCHEMA,
                "use_scope": "EVALUATION_ONLY", **fields,
                "flags": ["LockBorder", "Permissive"] if experiment else ["LockBorder"]}

    @classmethod
    def from_document(cls, doc):
        fields = ("target_triangles", "target_error", "normal_weight", "uv_weight")
        _need(isinstance(doc, dict) and doc.get("schema") in (EXPERIMENT_SETTINGS_SCHEMA, SETTINGS_SCHEMA, BOUNDARY_SETTINGS_SCHEMA, LEGACY_SETTINGS_SCHEMA), "unsupported settings schema")
        experiment = doc["schema"] == EXPERIMENT_SETTINGS_SCHEMA
        if doc["schema"] != LEGACY_SETTINGS_SCHEMA:
            fields += ("preserve_uv_boundaries",)
        if doc["schema"] in (SETTINGS_SCHEMA, EXPERIMENT_SETTINGS_SCHEMA):
            fields += ("solver_domain", "position_weight")
        if experiment:
            fields += ("seam_mask_sha256",)
        _need(isinstance(doc, dict) and set(doc) == set(fields) | {"schema", "use_scope", "flags"}, "unsupported settings shape")
        _need(doc["use_scope"] == "EVALUATION_ONLY" and doc["flags"] == (["LockBorder", "Permissive"] if experiment else ["LockBorder"]), "unsupported settings scope/flags")
        _need((doc.get("solver_domain") == EXPERIMENT_DOMAIN) == experiment, "experimental mode requires schema 4")
        return cls(**{key: doc[key] for key in fields})


def _version_reader(argv):
    import subprocess
    from factory.dcc import invocation
    return subprocess.run(argv, capture_output=True, text=True, shell=False, timeout=60,
                          env=invocation.filtered_environment(ENVIRONMENT))


def prepare(repo_root, exchange_path, node_pin: ToolPin, *, attempt_id: str,
            library_sha256: str, runner_sha256: str, registry_path, roles=None):
    """Probe READY, then bind the fixed runner and explicitly required inputs.

    The ToolPin identifies Node's exact version and executable SHA, not the JS
    library's version. library_sha256 must match our audited official v1.2.
    No process other than the bounded Node version probe starts here.
    """
    # Host-only orchestration needs jsonschema; Blender's pure repair callers do
    # not. Keep real imports at this boundary, without stubs or optional fallback.
    from factory.dcc import adapter, gateway, invocation
    from factory.dcc.exchange import read_exchange_record, verify_exchange
    _need(isinstance(node_pin, ToolPin) and node_pin.capability == CAPABILITY and
          node_pin.technology_id == "meshoptimizer" and node_pin.mode == "UNATTENDED" and
          node_pin.use_scope == "EVALUATION_ONLY" and node_pin.version_args == ("--version",) and
          re.fullmatch(r"\d+\.\d+\.\d+", node_pin.required_version or ""), "evaluation-only exact Node pin required")
    _need(library_sha256 == LIBRARY_SHA256, "unsupported library hash")
    _need(runner_sha256 == sha256_file(RUNNER), "fixed runner hash mismatch")
    root = Path(repo_root).resolve()
    manifest = invocation.contained(root, exchange_path, "exchange")
    verify_exchange(root, manifest)
    exchange = read_exchange_record(root, manifest)
    # Settings are sealed before deciding whether this explicit mode needs its
    # seventh input; legacy exchanges do not silently consume a seam mask.
    supplied_roles = ROLES if roles is None else roles
    setting = Settings.from_document(json.loads(exchange.file(supplied_roles.get("settings", "settings")).read_text(encoding="utf-8")))
    expected_roles = {**ROLES, **({"seam_mask": "seam_mask"} if setting.solver_domain == EXPERIMENT_DOMAIN else {})}
    role_map = dict(expected_roles if roles is None else roles)
    _need(set(role_map) == set(expected_roles) and len(set(role_map.values())) == len(expected_roles), "exact distinct input roles required")
    files = {key: exchange.file(role) for key, role in role_map.items()}
    _need(exchange.manifest["tool_capability"] == CAPABILITY and
          exchange.manifest["tool_version_required"] == node_pin.required_version and
          exchange.manifest["parent_candidate_sha256"] == sha256_file(files["input"]),
          "exchange capability/version/source-parent contradicts requested attempt")
    _need(sha256_file(files["runner"]) == runner_sha256, "sealed fixed runner copy hash mismatch")
    _need(sha256_file(files["library"]) == LIBRARY_SHA256, "sealed library hash mismatch")
    _need(sha256_file(files["package"]) == PACKAGE_SHA256, "sealed package hash mismatch")
    if setting.solver_domain == EXPERIMENT_DOMAIN:
        _need(sha256_file(files["seam_mask"]) == setting.seam_mask_sha256, "sealed seam mask hash mismatch")
        doc, binary = gltf._read_container(files["input"])
        positions = gltfcheck.read_accessor(doc, [binary], doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"], "positions")
        experimental_seam_flags(json.loads(files["seam_mask"].read_text(encoding="utf-8")),
                                _indices(doc, binary), positions, set(), sha256_file(files["input"]))
    observed = adapter.probe(node_pin, registry_path, runner=_version_reader)
    _need(observed.ready and observed.identity == "MATCH", f"Node capability not READY with matching bytes: {observed.observation.reasons}")

    def argv(attempt):
        result = [str(node_pin.exe), str(files["runner"])]
        for key in ("input", "protection", "settings", "library", "package"):
            result.extend(("--" + key, str(files[key]), "--" + key + "-sha256", sha256_file(files[key])))
        if "seam_mask" in files:
            result.extend(("--seam-mask", str(files["seam_mask"]), "--seam-mask-sha256", sha256_file(files["seam_mask"])))
        result.extend(("--runner-sha256", runner_sha256,
                       "--output", str(attempt.path / "work" / "simplified.glb"),
                       "--report", str(attempt.path / "work" / "report.json")))
        return result

    return gateway.prepare(root, manifest, node_pin, attempt_id=attempt_id,
                           invocation=gateway.InvocationSpec(argv=argv,
                           outputs={"simplified_scene": "simplified.glb", "report": "report.json"},
                           inputs=tuple(role_map.values()), environment_allowlist=ENVIRONMENT,
                           timeout_s=1800))


def _indices(doc, binary):
    prim = doc["meshes"][0]["primitives"][0]
    data = gltfcheck.read_accessor(doc, [binary], prim["indices"], "indices")
    _need(len(data) > 0 and len(data) % 3 == 0 and np.isfinite(data).all() and
          (data == np.floor(data)).all(), "invalid triangle indices")
    return data.astype(np.int64).reshape(-1, 3)


def geometric_topology(indices, positions, *, context="unspecified", _affected_rows=None):
    """Independent exact-position incidence check; open boundaries are allowed.

    This does not weld or mutate attributes. Signed zero is numeric-equal in
    np.unique, matching JS. No tolerance, self-intersection or bow-tie test.
    """
    indices = np.asarray(indices)
    positions = np.asarray(positions)
    _need(indices.ndim == 2 and indices.shape[1] == 3 and len(indices) > 0 and
          np.issubdtype(indices.dtype, np.integer) and positions.ndim == 2 and
          positions.shape[1] == 3 and np.isfinite(positions).all() and
          (indices >= 0).all() and (indices < len(positions)).all(), "invalid geometric topology input")
    unique_positions, labels = np.unique(positions, axis=0, return_inverse=True)
    faces = labels[indices]
    _, face_first, face_labels, face_counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_inverse=True, return_counts=True)
    duplicate_count = int(np.sum(face_counts * (face_counts - 1) // 2))
    triangles = positions[indices].astype(np.float64)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    degenerate = np.flatnonzero(~np.any(cross != 0, axis=1))
    edges = np.sort(np.concatenate((faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]])), axis=1)
    unique_edges, edge_labels, edge_counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    bad_edges = np.flatnonzero(edge_counts > 2)
    counts = {"geometric_edges": len(unique_edges), "boundary_edges": int(np.sum(edge_counts == 1)),
              "overused_edges": len(bad_edges), "duplicate_face_pairs": duplicate_count,
              "degenerate_faces": len(degenerate)}
    if len(bad_edges) or duplicate_count or len(degenerate):
        if _affected_rows is not None:
            _affected_rows.update(map(int, degenerate))
            _affected_rows.update(map(int, np.flatnonzero(face_counts[face_labels] > 1)))
            _affected_rows.update(map(int, np.flatnonzero(edge_counts[edge_labels] > 2) % len(faces)))
        selected = {int(edge): [] for edge in bad_edges[:256]}
        for flat in np.flatnonzero(np.isin(edge_labels, list(selected))):
            rows = selected[int(edge_labels[flat])]
            if len(rows) < 16:
                rows.append(int(flat % len(faces)))
        details = [{"positions": unique_positions[unique_edges[edge]].tolist(),
                    "incident_face_count": int(edge_counts[edge]), "source_face_rows": sorted(rows),
                    "source_vertex_triples": indices[sorted(rows)].tolist(),
                    "rows_truncated": int(edge_counts[edge]) > len(rows)}
                   for edge, rows in selected.items()]
        diagnostic = {"schema": "af-meshoptimizer-js-geometric-refusal/1", "status": "REFUSED",
                      "acceptance_gate": False, "context": context,
                      "equivalence": "EXACT_FINITE_POSITION_SIGNED_ZERO_EQUAL", "counts": counts,
                      "overused_edges": details,
                      "duplicate_face_examples": [{"first_row": int(first), "face_count": int(count)}
                                                  for first, count in zip(face_first[face_counts > 1][:256], face_counts[face_counts > 1][:256])],
                      "degenerate_faces": degenerate[:256].tolist(),
                      "truncated": len(bad_edges) > 256 or int(np.sum(face_counts > 1)) > 256 or len(degenerate) > 256}
        error = DccContractError(f"geometric topology refused ({context}): {counts}")
        error.diagnostic = diagnostic
        raise error
    return counts


def _uv_signs(indices, uv):
    triangles = uv[indices]
    ab, ac = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    left, right = ab[:, 0] * ac[:, 1], ab[:, 1] * ac[:, 0]
    areas = left - right
    signs = np.sign(areas).astype(np.int8)
    # Conservative roundoff bound only. Resolve uncertain determinants using
    # exact rational arithmetic on the original finite float32 values.
    uncertain = np.flatnonzero(np.abs(areas) <= 8 * np.finfo(np.float64).eps * (np.abs(left) + np.abs(right)))
    for row in uncertain:
        a, b, c = [[Fraction(float(value)) for value in point] for point in triangles[row]]
        exact = (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])
        signs[row] = 1 if exact > 0 else -1 if exact < 0 else 0
    return signs, areas


def uv_orientation(source_indices, output_indices, uv, *, context="output"):
    """Source-relative UV sign check using original render-index incidence.

    Never welds UV wedges or assigns a dominant chart. Mixed, zero-source and
    unused-vertex cases remain explicitly unverified. No chart coverage claim.
    """
    uv = np.asarray(uv, dtype=np.float64)
    _need(uv.ndim == 2 and uv.shape[1] == 2 and len(uv) > 0 and np.isfinite(uv).all() and
          (np.abs(uv) <= np.finfo(np.float32).max).all() and
          np.array_equal(uv, uv.astype(np.float32).astype(np.float64)), "finite exact float32 UV rows required")
    source_indices, output_indices = np.asarray(source_indices), np.asarray(output_indices)
    for indices in (source_indices, output_indices):
        _need(indices.ndim == 2 and indices.shape[1] == 3 and len(indices) > 0 and
              np.issubdtype(indices.dtype, np.integer) and (indices >= 0).all() and
              (indices < len(uv)).all(), "invalid UV orientation indices")
    before, _ = _uv_signs(source_indices, uv)
    after, areas = _uv_signs(output_indices, uv)
    bits = np.where(before < 0, 1, np.where(before > 0, 2, 4)).astype(np.uint8)
    masks = np.zeros(len(uv), dtype=np.uint8)
    np.bitwise_or.at(masks, source_indices.reshape(-1), np.repeat(bits, 3))
    corners = masks[output_indices]
    combined = np.bitwise_or.reduce(corners, axis=1)
    known = np.all(corners != 0, axis=1)
    expected = np.where(known & (combined == 1), -1, np.where(known & (combined == 2), 1, 0))
    collapse = (after == 0) & known & ((combined & 4) == 0)
    reversed_faces = (after != 0) & (expected != 0) & (after != expected)
    ambiguous = ~collapse & (expected == 0)
    counts = {}
    for prefix, signs in (("source", before), ("output", after)):
        for name, sign in (("positive", 1), ("negative", -1), ("degenerate", 0)):
            counts[prefix + "_" + name] = int(np.sum(signs == sign))
    counts.update(reversed_triangles=int(np.sum(reversed_faces)), new_degenerate_triangles=int(np.sum(collapse)),
                  ambiguous_triangles=int(np.sum(ambiguous)))

    def details(rows):
        return [{"row": int(row), "source_vertex_triple": output_indices[row].tolist(),
                 "uv": uv[output_indices[row]].tolist(), "corner_source_sign_masks": corners[row].tolist(),
                 "expected_sign": int(expected[row]) if expected[row] else None,
                 "observed_sign": int(after[row]), "signed_double_area_approx": float(areas[row]),
                 "finding": "NEW_DEGENERATE" if collapse[row] else "REVERSED" if reversed_faces[row] else "AMBIGUOUS_SOURCE_INCIDENCE"}
                for row in rows[:256]]

    defects = np.flatnonzero(collapse | reversed_faces)
    ambiguous_rows = np.flatnonzero(ambiguous)
    report = {"schema": "af-meshoptimizer-js-uv-orientation/1",
              "status": "REFUSED" if len(defects) else "UNVERIFIED_AMBIGUOUS" if len(ambiguous_rows) else "NO_NEW_UV_ORIENTATION_DEFECT_DETECTED",
              "acceptance_gate": False, "context": context, "counts": counts,
              "examples": details(defects), "ambiguous_examples": details(ambiguous_rows),
              "truncated": len(defects) > 256, "ambiguous_truncated": len(ambiguous_rows) > 256,
              "source_rule": "RETAINED_RENDER_VERTEX_INCIDENT_SIGNS_NEGATIVE_1_POSITIVE_2_ZERO_4",
              "what_this_does_not_measure": "UV chart containment/coverage, stretch, tangent frames, sampled texture fidelity or visual approval."}
    if len(defects):
        error = DccContractError(f"UV orientation refused ({context}): {counts}")
        error.diagnostic = report
        raise error
    return report


def _render_edges(indices, vertex_count):
    indices = np.asarray(indices)
    _need(indices.ndim == 2 and indices.shape[1] == 3 and len(indices) > 0 and
          np.issubdtype(indices.dtype, np.integer) and (indices >= 0).all() and
          (indices < vertex_count).all(), "invalid UV boundary indices")
    directed = np.stack((indices[:, [0,1]], indices[:, [1,2]], indices[:, [2,0]]), axis=1).reshape(-1, 2)
    _, first, counts = np.unique(np.sort(directed, axis=1), axis=0, return_index=True, return_counts=True)
    return directed[first], first // 3, counts


def _derive_uv_boundaries(indices, positions):
    positions = np.asarray(positions)
    _need(positions.ndim == 2 and positions.shape[1] == 3 and len(positions) > 0 and
          np.isfinite(positions).all(), "finite UV boundary positions required")
    edges, rows, counts = _render_edges(indices, len(positions))
    edges, rows = edges[counts == 1], rows[counts == 1]
    vertices = np.unique(edges)
    keys = {tuple(p) for p in positions[vertices]}
    return {"edges": edges, "rows": rows, "position_keys": keys, "vertex_count": len(positions),
            "counts": {"source_boundary_edges": len(edges), "source_boundary_vertices": len(vertices),
                       "boundary_locked_positions": len(keys),
                       "boundary_locked_render_vertices": sum(tuple(p) in keys for p in positions)}}


def _check_uv_boundaries(source, output_indices, context="output"):
    edges, _, occurrences = _render_edges(output_indices, source["vertex_count"])
    output = {tuple(sorted(edge)): (edge.tolist(), int(count)) for edge, count in zip(edges, occurrences)}
    counts = {**source["counts"], "preserved_edges": 0, "missing_edges": 0, "reversed_edges": 0, "nonboundary_edges": 0}
    examples = []
    for edge, row in zip(source["edges"], source["rows"]):
        other = output.get(tuple(sorted(edge)))
        finding = "MISSING" if other is None else "NO_LONGER_BOUNDARY" if other[1] != 1 else "REVERSED" if other[0][0] != edge[0] else None
        counts[{"MISSING": "missing_edges", "NO_LONGER_BOUNDARY": "nonboundary_edges", "REVERSED": "reversed_edges", None: "preserved_edges"}[finding]] += 1
        if finding and len(examples) < 256:
            examples.append({"source_edge": edge.tolist(), "source_face_row": int(row),
                             "output_incident_faces": other[1] if other else 0,
                             "output_first_edge": other[0] if other else None, "finding": finding})
    defects = counts["missing_edges"] + counts["reversed_edges"] + counts["nonboundary_edges"]
    report = {"schema": "af-meshoptimizer-js-uv-boundaries/1", "enabled": True,
              "status": "REFUSED" if defects else "PRESERVED", "acceptance_gate": False,
              "context": context, "counts": counts, "examples": examples, "truncated": defects > len(examples),
              "source_rule": "SINGLE_INCIDENCE_RENDER_INDEX_EDGE_RETAINED_WITH_DIRECTION",
              "what_this_does_not_measure": "UV chart interiors, stretch, triangle overlap, texture fidelity or visual approval."}
    if defects:
        error = DccContractError(f"UV boundary preservation refused ({context}): {counts}")
        error.diagnostic = report
        raise error
    return report


def uv_boundaries(source_indices, output_indices, positions, *, context="output"):
    """Recheck original render boundary edges; do not weld or rewrite UVs."""
    return _check_uv_boundaries(_derive_uv_boundaries(source_indices, positions), output_indices, context)


def _disabled_uv_boundaries():
    return {"schema": "af-meshoptimizer-js-uv-boundaries/1", "enabled": False, "status": "DISABLED", "acceptance_gate": False}


def experimental_seam_flags(mask, indices, positions, frozen_positions, source_sha256):
    """Validate a diagnostic hypothesis mask; independently derive native flags.

    Finite measurements are supplied evidence, not recomputed shader results.
    Missing/ambiguous incidence protects by default. Protect(2) is not Lock(1).
    """
    _need(isinstance(mask, dict) and set(mask) == {"schema", "source_sha256", "acceptance_gate", "claim",
          "unverified_dimensions", "provenance", "excluded_face_ids", "edge_samples", "counts"}, "invalid seam mask shape")
    _need(mask["schema"] == SEAM_MASK_SCHEMA and mask["source_sha256"] == source_sha256 and
          mask["acceptance_gate"] is False and mask["claim"] == "FINITE_SAMPLES_ONLY_NOT_VERIFIED_CONTINUITY" and
          mask["unverified_dimensions"] == SEAM_UNVERIFIED, "seam mask source/claim mismatch")
    provenance = mask["provenance"]
    _need(isinstance(provenance, dict) and set(provenance) == {"measurement_sha256", "sampler_sha256", "fractions", "tolerances"}, "invalid seam provenance")
    for key in ("measurement_sha256", "sampler_sha256"):
        _need(isinstance(provenance[key], str) and re.fullmatch(r"[0-9a-f]{64}", provenance[key]), "invalid seam provenance hash")
    fractions, tolerances = provenance["fractions"], provenance["tolerances"]
    _need(isinstance(fractions, list) and 3 <= len(fractions) <= 256 and all(type(v) in (int,float) and math.isfinite(v) and 0 <= v <= 1 for v in fractions) and fractions == sorted(set(fractions)) and fractions[0] == 0 and fractions[-1] == 1, "invalid seam sampling fractions")
    def measures(value):
        return isinstance(value, dict) and set(value) == set(SEAM_DIMENSIONS) and all(type(value[k]) in (int,float) and math.isfinite(value[k]) and 0 <= value[k] <= (180 if k == "normal_degrees" else 1) for k in SEAM_DIMENSIONS)
    _need(measures(tolerances), "invalid seam comparison tolerances")
    excluded = mask["excluded_face_ids"]
    _need(isinstance(excluded, list) and all(type(f) is int and 0 <= f < len(indices) for f in excluded) and excluded == sorted(set(excluded)), "invalid excluded faces")
    boundaries = _derive_uv_boundaries(indices, positions)
    groups = {}
    key_at = lambda v: tuple(positions[v])
    for edge, face in zip(boundaries["edges"], boundaries["rows"]):
        key = tuple(sorted(key_at(v) for v in edge))
        groups.setdefault(key, []).append((tuple(sorted(map(int,edge))), int(face)))
    pairs = {tuple(row[0] for row in sorted(rows)): (key, [row[1] for row in sorted(rows)])
             for key, rows in groups.items() if len(rows) == 2}
    supplied = mask["edge_samples"]
    _need(isinstance(supplied, list) and len(supplied) <= len(pairs), "invalid seam sample count")
    declared = {"edge_samples": len(supplied), "measured": 0, "sampled_match": 0,
                "observed_difference": 0, "unverified": 0, "excluded_faces": len(excluded)}
    matched, observed, seen = set(), set(), set()
    for row in supplied:
        _need(isinstance(row, dict) and set(row) == {"render_edges", "source_faces", "status", "max_deltas"}, "invalid seam edge row")
        edges = row["render_edges"]
        _need(isinstance(edges, list) and len(edges) == 2 and all(isinstance(e, list) and len(e) == 2 and all(type(v) is int and 0 <= v < len(positions) for v in e) and e[0] < e[1] for e in edges), "invalid seam render edges")
        pair = tuple(tuple(e) for e in edges)
        _need(pair == tuple(sorted(pair)) and pair in pairs and pair not in seen, "unknown/duplicate seam edge pair")
        key, faces = pairs[pair]
        _need(row["source_faces"] == faces and all(type(v) is int for v in row["source_faces"]), "seam source face/domain mismatch")
        seen.add(pair)
        if row["status"] == "MEASURED":
            _need(measures(row["max_deltas"]), "invalid seam measured deltas")
            declared["measured"] += 1
            good = all(row["max_deltas"][k] <= tolerances[k] for k in SEAM_DIMENSIONS)
            declared["sampled_match" if good else "observed_difference"] += 1
            (matched if good else observed).add(key)
        else:
            _need(row["status"] == "UNVERIFIED" and row["max_deltas"] is None, "invalid unverified seam row")
            declared["unverified"] += 1
    _need(mask["counts"] == declared and all(type(v) is int for v in mask["counts"].values()), "seam counts disagree")
    used = np.unique(indices)
    position_rows = {}
    for v in used:
        position_rows.setdefault(key_at(v), []).append(int(v))
    seam_positions = {key for key, rows in position_rows.items() if len(rows) > 1}
    seam_positions.update(p for key in groups for p in key)
    bad = {p for key in groups if key not in matched for p in key}
    candidate = {p for key in matched for p in key} - bad
    excluded_positions = {key_at(v) for v in indices[excluded].reshape(-1)}
    candidate -= excluded_positions
    protect = (seam_positions - candidate) | excluded_positions
    flags = np.array([1 if key_at(v) in frozen_positions else 2 if key_at(v) in protect else 0 for v in range(len(positions))], dtype=np.uint8)
    counts = {"source_boundary_edges": len(boundaries["edges"]), "source_seam_pairs": len(pairs),
              "sampled_match_pairs": len(matched), "observed_difference_pairs": len(observed),
              "missing_or_unverified_pairs": len(pairs)-len(matched)-len(observed),
              "ambiguous_boundary_groups": sum(len(rows) != 2 for rows in groups.values()),
              "candidate_positions": len(candidate-frozen_positions),
              "candidate_used_render_vertices": int(sum(key_at(v) in candidate and flags[v] == 0 for v in used)),
              "protected_used_render_vertices": int(np.sum(flags[used] == 2)),
              "fully_locked_used_render_vertices": int(np.sum(flags[used] == 1))}
    report = {"schema": "af-meshoptimizer-js-experimental-seams/1", "acceptance_gate": False,
              "production_seam_permission": False, "claim": mask["claim"], "unverified_dimensions": SEAM_UNVERIFIED,
              "provenance": provenance, "declared_counts": declared, "counts": counts,
              "native_flags": {"lock": 1, "protect": 2, "candidate_unprotected": 0},
              "native_flags_sha256": hashlib.sha256(flags.tobytes()).hexdigest()}
    return flags, report


def locked_vertex_retention(source_indices, output_indices, locks):
    """Require every source-used locked render ID, excluding unused source rows."""
    used = np.unique(source_indices)
    locked = used[np.asarray(locks, dtype=bool)[used]]
    missing = np.setdiff1d(locked, np.unique(output_indices), assume_unique=True)
    report = {"schema": "af-meshoptimizer-js-lock-retention/1",
              "status": "REFUSED" if len(missing) else "PRESERVED", "acceptance_gate": False,
              "source_used_locked_vertices": len(locked), "retained_locked_vertices": len(locked)-len(missing),
              "missing_count": len(missing), "missing_render_ids": missing[:256].tolist(),
              "truncated": len(missing) > 256}
    if len(missing):
        error = DccContractError("output dropped source-used locked render vertices")
        error.diagnostic = report
        raise error
    return report


def _source_charts(indices, vertex_count):
    """Reconstruct original render connectivity; never join by UV/XYZ proximity."""
    parent = list(range(vertex_count))
    def find(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex
    for face in indices:
        a = find(int(face[0]))
        for value in face[1:]:
            b = find(int(value))
            parent[max(a, b)] = min(a, b)
            a = min(a, b)
    groups = {}
    for row, face in enumerate(indices):
        groups.setdefault(find(int(face[0])), []).append(row)
    return [np.asarray(rows, dtype=np.int64) for rows in sorted(groups.values(), key=lambda rows: rows[0])]


def _chart_targets(counts, budget):
    targets = [int(n > 0) for n in counts]
    capacity = [max(0, n-1) for n in counts]
    total = sum(capacity)
    left = max(0, budget-sum(targets))
    if not total:
        return targets
    remainders = []
    for i, count in enumerate(capacity):
        quotient, remainder = divmod(left*count, total)
        targets[i] += quotient
        remainders.append((-remainder, i))
    left = budget-sum(targets)
    for _, i in sorted(remainders):
        if left > 0 and targets[i] < counts[i]:
            targets[i] += 1
            left -= 1
    return targets


def _index_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<u4").tobytes()).hexdigest()


def restore_uv_chart_topology(source, proposal, positions, frozen_ids):
    """Independent deterministic chart-source restoration; never runs a solver."""
    source, proposal, positions = np.asarray(source), np.asarray(proposal), np.asarray(positions)
    geometric_topology(source, positions, context="restoration-source")
    _need(proposal.ndim == 2 and proposal.shape[1] == 3 and len(proposal) > 0 and
          np.issubdtype(proposal.dtype, np.integer) and (proposal >= 0).all() and
          (proposal < len(positions)).all(), "invalid chart proposal indices")
    _need(isinstance(frozen_ids, list) and all(type(f) is int and 0 <= f < len(source) for f in frozen_ids)
          and frozen_ids == sorted(set(frozen_ids)), "invalid restoration frozen IDs")
    groups = _source_charts(source, len(positions))
    frozen = set(frozen_ids)
    original = [source[[int(f) for f in g if int(f) not in frozen]].reshape(-1,3) for g in groups]
    owner = np.full(len(positions), -1, dtype=np.int64)
    for chart_id, group in enumerate(groups):
        owner[np.unique(source[group])] = chart_id
    prefix = source[frozen_ids]
    _need(np.array_equal(proposal[:len(prefix)], prefix), "restoration frozen prefix changed")
    remaining = proposal[len(prefix):]
    labels = owner[remaining]
    _need(np.all(labels >= 0) and np.all(labels == labels[:,:1]) and
          np.all(labels[1:,0] >= labels[:-1,0]), "proposal crosses/orders charts")
    current = [remaining[labels[:,0] == i] for i in range(len(groups))]
    _need(all(len(p) <= len(s) and bool(len(p)) == bool(len(s)) for p,s in zip(current,original)),
          "proposal exceeds/omits chart source")
    restored, passes = set(), []
    indices = np.concatenate([prefix, *current])
    while True:
        affected = set()
        try:
            topology = geometric_topology(indices, positions, context="restoration-output", _affected_rows=affected)
            break
        except DccContractError as error:
            if not hasattr(error, "diagnostic") or not affected:
                raise
            implicated = sorted({int(owner[indices[row,0]]) for row in affected})
            newly = [i for i in implicated if not np.array_equal(current[i],original[i])]
            _need(newly and len(passes) < len(groups), "topology restoration made no monotone progress")
            before_count = len(indices)
            for i in newly:
                _need(i not in restored, "repeated chart restoration")
                restored.add(i)
                current[i] = original[i]
            indices = np.concatenate([prefix, *current])
            counts = error.diagnostic["counts"]
            passes.append({"pass":len(passes)+1,"before_triangles":before_count,"after_triangles":len(indices),
                "counts":counts,"reason_types":[reason for key,reason in (
                    ("duplicate_face_pairs","DUPLICATE_GEOMETRIC_FACE"),
                    ("overused_edges","OVERUSED_GEOMETRIC_EDGE"),
                    ("degenerate_faces","DEGENERATE_GEOMETRIC_FACE")) if counts[key]],
                "implicated_chart_ids":implicated,"newly_restored_chart_ids":newly})
    return indices, {"schema":"af-meshoptimizer-js-chart-topology-restoration/1","enabled":True,
        "status":"RESTORED" if restored else "UNCHANGED","acceptance_gate":False,
        "source_chart_count":len(groups),"proposal_triangles":len(proposal),"proposal_indices_sha256":_index_digest(proposal),
        "restored_chart_ids":sorted(restored),"restored_chart_count":len(restored),
        "pass_count":len(passes),"passes":passes,"final_topology":topology}


def _verify_chart_report(result, old_indices, indices, positions, uv, frozen_ids, locked_positions, setting):
    """Measure chart identities/counts/locks and retained rows without trusting the runner.

    Reported library error is only checked finite; it cannot be recomputed
    without executing the solver. This is not source-surface postflight.
    """
    common = {"solver_domain": setting.solver_domain,
              "uv_weight_usage": "SCORED", "position_weight_usage": "UNUSED",
              "charts": [], "position_normalization": None, "chart_target_policy": None,
              "source_surface_postflight": None, "topology_restoration": None}
    if setting.solver_domain != "uv_chart":
        if setting.solver_domain == EXPERIMENT_DOMAIN:
            common["source_surface_postflight"] = "EXPERIMENTAL_SEAMS_REQUIRE_APPEARANCE_AND_SOURCE_SURFACE_POSTFLIGHT"
        return common
    common.update(uv_weight_usage="UNUSED", position_weight_usage="SCORED",
                  chart_target_policy="ONE_MINIMUM_THEN_CAPACITY_LARGEST_REMAINDER",
                  source_surface_postflight="UV_CHART_REQUIRES_SOURCE_SURFACE_POSTFLIGHT")
    minimum = np.min(positions.astype(np.float64), axis=0)
    span = float(np.max(np.max(positions.astype(np.float64), axis=0)-minimum))
    _need(math.isfinite(span) and span > 0, "invalid source position normalization")
    common["position_normalization"] = {"offset": minimum.tolist(), "span": span}
    groups = _source_charts(old_indices, len(positions))
    vertices = [np.unique(old_indices[g]) for g in groups]
    frozen = set(frozen_ids)
    complements = [np.asarray([f for f in rows if int(f) not in frozen], dtype=np.int64) for rows in groups]
    targets = _chart_targets([len(rows) for rows in complements], setting.target_triangles-len(frozen))
    owner = np.full(len(positions), -1, dtype=np.int64)
    for chart_id, used in enumerate(vertices):
        owner[used] = chart_id
    remaining = indices[len(frozen_ids):]
    ownership = owner[remaining]
    _need(np.all(ownership >= 0) and np.all(ownership == ownership[:, :1]), "output crosses original chart identities")
    chart_ids = ownership[:, 0]
    _need(np.all(chart_ids[1:] >= chart_ids[:-1]), "output chart order changed")
    counts = np.bincount(chart_ids, minlength=len(groups))
    supplied = result.get("charts")
    _need(isinstance(supplied, list) and len(supplied) == len(groups), "invalid chart report count")
    rows, proposals, offset = [], [], 0
    for chart_id, (faces, used, complement, count) in enumerate(zip(groups, vertices, complements, counts)):
        count = int(count)
        output = remaining[offset:offset+count]
        offset += count
        duplicate_uv = len(np.unique(uv[used], axis=0)) != len(used)
        reason = "ALL_FACES_FROZEN" if not len(complement) else "DUPLICATE_UV_IDENTITIES" if duplicate_uv else None
        _need(isinstance(supplied[chart_id], dict), "invalid chart report row")
        restored = supplied[chart_id].get("retained_reason") == "GLOBAL_GEOMETRIC_TOPOLOGY_CONFLICT"
        payload = supplied[chart_id].get("attempted_complement_indices")
        if restored:
            _need(reason is None and isinstance(payload, list) and 0 < len(payload) <= len(complement)*3 and
                  len(payload)%3 == 0 and all(type(v) is int and 0 <= v < len(positions) for v in payload),
                  "invalid restored-chart attempted indices")
            attempted = np.asarray(payload,dtype=np.uint32).reshape(-1,3)
            _need(np.isin(attempted,used).all(), "attempted indices cross source chart")
            _need(np.array_equal(output,old_indices[complement]), "restored source chart changed")
        else:
            _need(payload is None, "unexpected attempted index payload")
            attempted = output
        proposals.append(attempted)
        if reason:
            _need(np.array_equal(output, old_indices[complement]), "retained source chart changed")
            error = scale = None
        else:
            _need(0 < count <= len(complement), "invalid chart output count")
            _need(isinstance(supplied[chart_id], dict), "invalid chart report row")
            error = supplied[chart_id].get("library_result_error")
            _need(type(error) in (int, float) and math.isfinite(error) and error >= 0,
                  "invalid chart library error")
            # WASM simplifyScale subtracts float32 extrema and returns float32.
            scale = float(np.float32(np.ptp(uv[used].astype(np.float64), axis=0).max()))
            _need(math.isfinite(scale) and scale > 0, "invalid chart UV scale")
        locked = [int(v) for v in used if tuple(positions[v]) in locked_positions]
        frozen_count = len(faces)-len(complement)
        rows.append({"chart_id": chart_id, "source_face_ids_sha256": _index_digest(faces),
                     "source_vertex_ids_sha256": _index_digest(used),
                     "source_indices_sha256": _index_digest(old_indices[faces]),
                     "input_triangles": len(faces), "input_vertices": len(used),
                     "frozen_triangles": frozen_count, "complement_triangles": len(complement),
                     "target_complement_triangles": targets[chart_id], "output_complement_triangles": count,
                     "actual_triangles": frozen_count+count, "target_shortfall": max(0, count-targets[chart_id]),
                     "locked_render_vertices": len(locked), "locked_source_vertex_ids_sha256": _index_digest(locked),
                     "output_indices_sha256": _index_digest(output),
                     "retained_reason": "GLOBAL_GEOMETRIC_TOPOLOGY_CONFLICT" if restored else reason,
                     "attempted_complement_triangles": len(attempted), "attempted_indices_sha256": _index_digest(attempted),
                     "attempted_complement_indices": attempted.reshape(-1).tolist() if restored else None,
                     "library_result_applies_to": "NO_LIBRARY_CALL" if error is None else "ATTEMPTED_COMPLEMENT",
                     "library_result_error": error, "library_scale": scale, "stop_reason": "UNKNOWN",
                     "error_domain": "CHART_UV_RELATIVE_PLUS_WEIGHTED_NORMALIZED_XYZ_NORMAL"})
    common["charts"] = rows
    proposal = np.concatenate([old_indices[frozen_ids], *proposals])
    expected_indices, restoration = restore_uv_chart_topology(old_indices,proposal,positions,list(frozen_ids))
    _need(np.array_equal(expected_indices,indices), "output differs from deterministic chart restoration")
    declared_restored = [i for i,row in enumerate(rows) if row["retained_reason"] == "GLOBAL_GEOMETRIC_TOPOLOGY_CONFLICT"]
    _need(declared_restored == restoration["restored_chart_ids"], "restored chart reason lacks replay evidence")
    common["topology_restoration"] = restoration
    return common


def verify_files(source, output, report, protection, settings, *, seam_mask=None):
    """Independent limited byte/frozen-face/report check; never a full verdict.

    The library result_error is reported, checked finite, not independently
    recomputed. Untouched source bytes are literal equality, not sampled tests.
    """
    paths = [Path(p) for p in (source, output, report, protection, settings)]
    source, output, report, protection, settings = paths
    b, bbin = gltf._read_container(source)
    a, abin = gltf._read_container(output)
    _need(bbin is not None and abin is not None, "self-contained GLB required")
    _need(abin[:len(bbin)] == bbin, "original BIN bytes changed")
    expected = copy.deepcopy(b)
    _need(len(a["accessors"]) == len(b["accessors"]) + 1 and len(a["bufferViews"]) == len(b["bufferViews"]) + 1, "append-only accessor/view required")
    expected["bufferViews"].append(a["bufferViews"][-1])
    expected["accessors"].append(a["accessors"][-1])
    expected["meshes"][0]["primitives"][0]["indices"] = len(b["accessors"])
    expected["buffers"][0]["byteLength"] = len(abin)
    _need(a == expected, "original JSON semantics changed outside appended indices")
    indices = _indices(a, abin)
    _need(a["accessors"][-1] == {"bufferView": len(b["bufferViews"]), "componentType": 5125,
                                 "count": indices.size, "type": "SCALAR"}, "appended accessor invalid")
    _need(a["bufferViews"][-1] == {"buffer": 0, "byteOffset": len(bbin),
                                  "byteLength": indices.size * 4, "target": 34963} and
          len(abin) == len(bbin) + indices.size * 4, "appended index buffer invalid")
    positions = gltfcheck.read_accessor(b, [bbin], b["meshes"][0]["primitives"][0]["attributes"]["POSITION"], "positions")
    _need((indices >= 0).all() and (indices < len(positions)).all(), "output index bounds invalid")
    triangles = positions[indices]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    _need((np.any(cross != 0, axis=1)).all() and len(np.unique(np.sort(indices, axis=1), axis=0)) == len(indices), "output degenerate/duplicate triangle")
    old_indices = _indices(b, bbin)
    source_topology = geometric_topology(old_indices, positions, context="input")
    output_topology = geometric_topology(indices, positions, context="output")
    uv = gltfcheck.read_accessor(b, [bbin], b["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"], "uv")
    uv_result = uv_orientation(old_indices, indices, uv)
    protected = json.loads(protection.read_text(encoding="utf-8"))
    _need(set(protected) == {"schema", "source_sha256", "face_ids"} and protected["schema"] == PROTECTION_SCHEMA and protected["source_sha256"] == sha256_file(source), "protection source/schema mismatch")
    ids = protected["face_ids"]
    _need(isinstance(ids, list) and all(type(f) is int and 0 <= f < len(old_indices) for f in ids) and ids == sorted(set(ids)), "invalid protected face IDs")
    _need(np.array_equal(indices[:len(ids)], old_indices[ids]), "frozen triangles changed")
    setting_doc = json.loads(settings.read_text(encoding="utf-8"))
    setting = Settings.from_document(setting_doc)
    _need((seam_mask is not None) == (setting.solver_domain == EXPERIMENT_DOMAIN), "seam mask supplied outside explicit experiment or missing")
    _need(len(ids) <= setting.target_triangles <= len(old_indices), "target/frozen count invalid")
    locked_positions = {tuple(p) for p in positions[old_indices[ids]].reshape(-1, 3)}
    boundary_result = _disabled_uv_boundaries()
    if setting.preserve_uv_boundaries:
        boundaries = _derive_uv_boundaries(old_indices, positions)
        boundary_result = _check_uv_boundaries(boundaries, indices)
        locked_positions.update(boundaries["position_keys"])
    lock_mask = np.asarray([tuple(p) in locked_positions for p in positions], dtype=bool)
    locks = int(np.count_nonzero(lock_mask))
    lock_retention = locked_vertex_retention(old_indices, indices, lock_mask)
    seam_result = None
    if seam_mask is not None:
        _need(sha256_file(seam_mask) == setting.seam_mask_sha256, "seam mask hash mismatch")
        _, seam_result = experimental_seam_flags(json.loads(Path(seam_mask).read_text(encoding="utf-8")),
            old_indices, positions, locked_positions, sha256_file(source))
        seam_result["mask_sha256"] = sha256_file(seam_mask)
    result = json.loads(report.read_text(encoding="utf-8"))
    measured = {"schema": REPORT_SCHEMA, "use_scope": "EVALUATION_ONLY", "acceptance_gate": False,
                "source_commit": SOURCE_COMMIT, "library_version": "1.2.0", "source_sha256": sha256_file(source),
                "output_sha256": sha256_file(output), "protection_sha256": sha256_file(protection),
                "settings_sha256": sha256_file(settings), "settings": setting_doc,
                "library_sha256": LIBRARY_SHA256, "package_sha256": PACKAGE_SHA256,
                "runner_sha256": sha256_file(RUNNER), "input_triangles": len(old_indices),
                "actual_triangles": len(indices), "target_triangles": setting.target_triangles,
                "target_shortfall": max(0, len(indices)-setting.target_triangles), "frozen_triangles": len(ids),
                "locked_render_vertices": locks, "locked_positions": len(locked_positions),
                "source_topology": source_topology, "output_topology": output_topology, "uv_orientation": uv_result,
                "uv_boundary_preservation": boundary_result,
                "locked_vertex_retention": lock_retention,
                "experimental_seams": seam_result,
                "original_bin_bytes": len(bbin), "original_bin_sha256": hashlib.sha256(bbin).hexdigest()}
    measured.update(_verify_chart_report(result, old_indices, indices, positions, uv, ids, locked_positions, setting))
    def same_measurement(key, value):
        actual = result.get(key)
        if key == "uv_orientation":
            # JS serializes some large float32 values as decimal integers.
            # Compare those diagnostic JSON numbers in their IEEE-754 domain,
            # rather than treating Python's arbitrary-precision int as source.
            actual = json.loads(json.dumps(actual), parse_int=float)
            value = json.loads(json.dumps(value), parse_int=float)
        return actual == value
    _need(all(same_measurement(k, value) for k, value in measured.items()), "report disagrees with measured files")
    error, scale = result.get("library_result_error"), result.get("library_scale")
    if setting.solver_domain == "uv_chart":
        _need(error is None and scale is None, "UV chart errors/scales must be reported per chart")
    else:
        _need(type(error) in (float, int) and math.isfinite(error) and error >= 0, "invalid reported library error")
        _need(type(scale) in (float, int) and math.isfinite(scale) and scale > 0, "invalid report scale or unsupported stop-reason claim")
    _need(result.get("stop_reason") == "UNKNOWN", "invalid report scale or unsupported stop-reason claim")
    _need(len(ids) <= len(indices) <= len(old_indices), "output count outside source bounds")
    if setting.solver_domain == "uv_chart":
        # This is independently computed, never read from the runner's report.
        # The runner output is provisional until both full chart domains and
        # local source-relative 3D surfaces have been checked. No bypass flag.
        from factory.dcc.uv_surface import validate_surface
        result = dict(result)
        result["independent_source_surface_postflight"] = validate_surface(
            old_indices, indices, positions, uv, max_distance_ratio=.001,
            verify_planar=True)
    return result


def verify_from_attempt(repo_root, attempt_path):
    """Reverify invocation receipts and files without requiring a sealed return."""
    from factory.dcc import invocation
    from factory.dcc.exchange import verify_exchange
    root = Path(repo_root).resolve()
    receipt = invocation.verify_receipt(root, attempt_path)
    _need(receipt["outcome"] == invocation.COMPLETED, "attempt did not complete")
    plan = invocation.load_plan(root, attempt_path)
    _need(plan.capability == CAPABILITY and plan.technology_id == "meshoptimizer", "wrong attempt capability/technology")
    verify_exchange(root, plan.input_manifest_path)
    _need(sha256_file(plan.input_manifest_path) == plan.input_manifest_sha256, "exchange manifest changed after preparation")
    # Generic plans do not persist ToolPin.use_scope. The sealed settings and
    # measured report below independently restrict this check to evaluation.
    for row in plan.inputs:
        _need(sha256_file(root / row.path) == row.sha256, "declared input changed")
    argv = list(plan.argv)
    def arg(key):
        return argv[argv.index("--" + key) + 1]
    _need(sha256_file(argv[1]) == sha256_file(RUNNER) and
          sha256_file(arg("library")) == LIBRARY_SHA256 and sha256_file(arg("package")) == PACKAGE_SHA256,
          "attempt did not use fixed runner/upstream library")
    return verify_files(arg("input"), arg("output"), arg("report"), arg("protection"), arg("settings"),
                        seam_mask=arg("seam-mask") if "--seam-mask" in argv else None)
