"""Bound source comparison at the next-writer boundary.

This checks inspection evidence, not visual quality. Capture receipts attribute
what the operator actually inspected; pixels alone cannot prove model identity.
Native source postflight is rerun. The supplied inventory is a DECLARATION to
check for consistency, never independent proof of all changed domains/channels.
Actual mutation coverage is limited to the native postflight and its concrete
measured checks. Comparison completeness and open technical defects are separate
from the existing readiness gates, aesthetic approval and runtime evidence.

Registration: PROJECT.source_comparison.raw_source_ids lists allowed original
Meshy roles, distinct from derivatives. Required roles derive from the writer's
source_ids/appearance_source_ids plus explicit comparison_raw_source_ids for
derived-only inputs. Each applicable writer carries an
inline comparison_obligation; paths in its file pins resolve against repo_root.
The pinned scope contains named source/object/domain/indices/channels entries.
Required rows bind raw-source neutral or parent-candidate named poses, views,
render modes and measured landmarks. The review pins an attributed inventory,
native job/receipt, and two capture receipts per row. Those receipts pin image,
asset and imported scene bytes plus camera/pose/render state and operator/time.
An import differing from the asset also needs an original-object import receipt.
See tests/unit/qa/test_source_comparison.py::packet for the complete finite
schema example. These test fixture bytes are not avatar inspection evidence.

INITIAL_RAW_SOURCE is the first-import admission, not prior review: PROJECT
must register EXACT_SOURCE_EXTRACTION of one original raw source and exactly
the declared source objects. Its output still starts REVIEW_REQUIRED.
An inherited defect outside this writer's scope uses protected:true and empty
scope_ids, while retaining required comparison row_ids. It remains OPEN and
cannot authorize a correction or be resolved by this out-of-scope operation.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

from factory.qa import reviewevidence as RE
from factory.visualqa import rendercoverage as RC

OBLIGATION_SCHEMA = "af-source-comparison-obligation/1"
SCOPE_SCHEMA = "af-source-comparison-scope/1"
INVENTORY_SCHEMA = "af-source-comparison-inventory/1"
CAPTURE_SCHEMA = "af-source-comparison-capture/1"
REVIEW_SCHEMA = "af-source-comparison-review/1"
CHANNELS = {"position", "topology", "uv", "material", "normal", "shape"}
FAILURE_CLASSES = {"IDENTITY", "SCOPE", "CAPTURE", "OBSERVATION", "DEFECT", "REVIEW_MISSING"}
LIMITS = ["Checks source/candidate identity, recorded comparison coverage and attributed observations; not visual defect recognition.",
          "Capture metadata attributes the original renderer to its operator; decoded pixels alone do not prove scene identity.",
          "Inventory is declared scope, not proof of every actual mutation. Mutation coverage is only the rerun native postflight and its concrete measured checks, with that derivation's own limits.",
          "Technical inspection does not grant aesthetic, runtime, promotion, publication or human-test approval."]


class ComparisonError(ValueError):
    def __init__(self, category, message):
        assert category in FAILURE_CLASSES
        self.category = category
        super().__init__(category + ": " + message)


def need(ok, category, message):
    if not ok:
        raise ComparisonError(category, message)


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def pin_identity(pin):
    return {k: pin.get(k) for k in ("path", "sha256")}


def pinned(root, pin, label, category="IDENTITY"):
    need(isinstance(pin, dict) and nonblank(pin.get("path")) and sha(pin.get("sha256")), category, label + " needs path/sha256")
    path = Path(pin["path"])
    path = path if path.is_absolute() else Path(root) / path
    got, _ = RE.hash_file(path)
    need(got == pin["sha256"], category, label + " missing or changed bytes")
    return path


def document(root, pin, label, category="IDENTITY"):
    path = pinned(root, pin, label, category)
    # Bind the bytes parsed as well as the earlier filesystem check.
    try:
        data = path.read_bytes()
        need(hashlib.sha256(data).hexdigest() == pin["sha256"], category, label + " changed during read")
        doc = json.loads(data)
    except (OSError, ValueError) as exc:
        raise ComparisonError(category, label + " unreadable: " + str(exc)) from exc
    need(isinstance(doc, dict), category, label + " must be an object")
    return doc


def indexed(rows, category, label):
    need(isinstance(rows, list), category, label + " must be a list")
    need(all(isinstance(r, dict) and nonblank(r.get("id")) for r in rows), category, label + " needs named rows")
    out = {r["id"]: r for r in rows}
    need(len(out) == len(rows), category, label + " has duplicate IDs")
    return out


def names(values, category, label, *, allow_empty=False):
    need(isinstance(values, list) and (allow_empty or bool(values))
         and all(nonblank(v) for v in values) and len(set(values)) == len(values), category, label + " needs unique names")
    return set(values)


def indices(value):
    return (isinstance(value, list) and bool(value)
            and all(type(v) is int and v >= 0 for v in value) and len(set(value)) == len(value))


def _defect_scope(defect, scope):
    protected = defect.get("protected", False)
    need(type(protected) is bool, "DEFECT", "protected must be an explicit boolean")
    if protected:
        need(defect.get("scope_ids") == [], "DEFECT", "protected defect has no authorized edit scope")
    else:
        need(names(defect.get("scope_ids"), "DEFECT", "defect scope") <= scope.keys(), "DEFECT", "unknown defect scope")


def _scope(root, ob):
    doc = document(root, ob.get("scope"), "scope", "SCOPE")
    need(doc.get("schema") == SCOPE_SCHEMA, "SCOPE", "scope schema")
    entries = indexed(doc.get("entries"), "SCOPE", "scope entries")
    need(bool(entries), "SCOPE", "empty scope")
    source_ids = {r["id"] for r in ob["raw_sources"] + ob["input_derivatives"]}
    for entry in entries.values():
        need(entry.get("source_id") in source_ids and nonblank(entry.get("object")), "SCOPE", "unknown scope source/object")
        need(entry.get("domain") in {"VERTEX", "FACE", "OBJECT", "ADDED_SURFACE"}, "SCOPE", "unknown domain")
        need(entry.get("indices") == ["*"] if entry["domain"] == "OBJECT" else indices(entry.get("indices")),
             "SCOPE", "scope indices must bind the original domain (OBJECT uses ['*'])")
        need(names(entry.get("channels"), "SCOPE", "channels") <= CHANNELS, "SCOPE", "unknown channel")
    return entries


def validate_obligation(root, ob):
    try:
        return _validate_obligation(root, ob)
    except ComparisonError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        raise ComparisonError("IDENTITY", "malformed obligation: " + str(exc)) from exc


def _validate_obligation(root, ob):
    need(isinstance(ob, dict) and ob.get("schema") == OBLIGATION_SCHEMA, "IDENTITY", "obligation schema")
    need(nonblank(ob.get("product_id")) and nonblank(ob.get("lineage_id")), "IDENTITY", "product/lineage missing")
    raw = indexed(ob.get("raw_sources"), "IDENTITY", "raw sources")
    derivatives = indexed(ob.get("input_derivatives"), "IDENTITY", "input derivatives")
    need(bool(raw) and not (raw.keys() & derivatives.keys()), "IDENTITY", "raw Meshy and derivative roles must be distinct")
    need(not ({s["sha256"] for s in raw.values()} & {s["sha256"] for s in derivatives.values()}), "IDENTITY", "raw source relabelled as derivative")
    for label, pin in [("parent", ob.get("parent")), ("registration", ob.get("registration")),
                       *[("source " + k, v) for k, v in {**raw, **derivatives}.items()]]:
        pinned(root, pin, label)
    need(ob["parent_use"].get("mode") in {"PRODUCTION_PARENT", "CORRECTIVE_DIAGNOSTIC", "INITIAL_RAW_SOURCE"}, "IDENTITY", "unsupported parent use")
    scope = _scope(root, ob)
    rows = indexed(ob.get("required_rows"), "CAPTURE", "required rows")
    for row in rows.values():
        need(row.get("basis") in {"RAW_SOURCE", "PARENT"}, "CAPTURE", "unsupported comparison basis")
        pose = row.get("pose")
        need(isinstance(pose, dict) and nonblank(pose.get("name")) and isinstance(pose.get("state"), dict), "CAPTURE", "pose must include its actual state")
        if row["basis"] == "RAW_SOURCE":
            need(row.get("source_id") in raw, "IDENTITY", "comparison needs raw source, not remesh")
            need(pose == {"name": "neutral", "state": {}}, "CAPTURE", "unrigged raw source cannot have an authored pose")
        else:
            need(row.get("source_id") == "parent", "IDENTITY", "parent row source")
        need(row.get("coverage") in {"WHOLE_CHARACTER", "CHANGED_REGION"}, "CAPTURE", "unknown coverage")
        need(row.get("view") in {"front", "back", "side", "oblique", "top", "bottom"}, "CAPTURE", "unknown view")
        need(row.get("render_mode") in {"textured", "clay", "wireframe"}, "CAPTURE", "unknown render mode")
        landmarks = row.get("landmarks")
        need(isinstance(landmarks, dict) and bool(landmarks) and all(
            isinstance(p, list) and len(p) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in p)
            for p in landmarks.values()), "CAPTURE", "measured coverage landmarks missing")
    for coverage in ("WHOLE_CHARACTER", "CHANGED_REGION"):
        need(any(r["basis"] == "RAW_SOURCE" and r["coverage"] == coverage for r in rows.values()), "CAPTURE", "raw source neutral " + coverage + " comparison missing")
    need(set(raw) <= {r["source_id"] for r in rows.values()}, "CAPTURE", "a raw source has no comparison")
    defects = indexed(ob.get("open_defects"), "DEFECT", "open defects")
    for defect in defects.values():
        need(nonblank(defect.get("observation")), "DEFECT", "blank defect")
        need(names(defect.get("row_ids"), "DEFECT", "defect rows") <= rows.keys(), "DEFECT", "unknown defect row")
        _defect_scope(defect, scope)
    need(isinstance(ob.get("parent_use"), dict), "IDENTITY", "parent use must be explicit")
    if ob["parent_use"]["mode"] == "INITIAL_RAW_SOURCE":
        need(set(ob["parent_use"]) == {"mode"}, "IDENTITY", "initial source admission carries no prior approval/review")
        need(len(raw) == 1 and not derivatives, "IDENTITY", "initial admission needs one raw source and no derivatives")
        need(ob["parent"] == pin_identity(next(iter(raw.values()))), "IDENTITY", "initial parent is not the exact original raw source")
        need(all(r["basis"] == "RAW_SOURCE" for r in rows.values()), "CAPTURE", "initial unrigged source comparisons must be raw neutral")
        need(all(s["domain"] == "OBJECT" and set(s["channels"]) == CHANNELS for s in scope.values()),
             "SCOPE", "initial exact import scope must cover complete original objects and channels")
    return scope, rows, defects


def bind_project(root, project, writer, ob, subject_sha256):
    """Bind only PROJECT-registered sources/lineage and the job's actual parent."""
    scope, _, _ = validate_obligation(root, ob)
    need(ob["product_id"] == project.get("product_id") and ob["lineage_id"] == project.get("lineage_id"), "IDENTITY", "foreign obligation product/lineage")
    need(subject_sha256 == ob["parent"]["sha256"], "IDENTITY", "job subject differs from comparison parent")
    registry = project.get("source_comparison") or {}
    registered_raw = names(registry.get("raw_source_ids"), "IDENTITY", "registered raw source IDs")
    selected = set(writer.get("source_ids", [])) | set(writer.get("appearance_source_ids", []))
    required_raw = selected & registered_raw
    if "comparison_raw_source_ids" in writer:
        extra = names(writer["comparison_raw_source_ids"], "IDENTITY", "writer raw source roles")
        need(extra <= registered_raw, "IDENTITY", "writer raw role absent from allowed PROJECT registry")
        required_raw |= extra
    need(bool(required_raw), "IDENTITY", "derived-only writer must declare comparison_raw_source_ids")
    need({r["id"] for r in ob["raw_sources"]} == required_raw, "IDENTITY", "raw source roles differ from writer inputs/scope declarations")
    sources = indexed(project.get("sources"), "IDENTITY", "PROJECT sources")
    for src in ob["raw_sources"] + ob["input_derivatives"]:
        got = sources.get(src["id"], {})
        need(got.get("kind") == "3d" and pin_identity(got) == pin_identity(src), "IDENTITY", "source pin differs from PROJECT: " + src["id"])
    need(set(writer.get("source_ids", [])) <= {s["id"] for s in ob["raw_sources"] + ob["input_derivatives"]}, "IDENTITY", "writer input absent from comparison")
    if ob["parent_use"]["mode"] == "INITIAL_RAW_SOURCE":
        raw = ob["raw_sources"][0]
        src = sources[raw["id"]]
        provider = str(src.get("provider", "")).casefold()
        need(writer.get("status") == "SCHEDULABLE" and writer.get("derivation") == "EXACT_SOURCE_EXTRACTION"
             and writer.get("source_ids") == [raw["id"]] and not writer.get("appearance_source_ids"),
             "IDENTITY", "initial admission requires PROJECT EXACT_SOURCE_EXTRACTION of one raw source")
        need("meshy" in provider and not any(word in provider for word in ("remesh", "derivative"))
             and src.get("role") not in {"component", "candidate", "derivative", "remesh"} and not src.get("candidate_receipt"),
             "IDENTITY", "initial source must be original Meshy generation, not remesh/derived candidate")
        objects = names(writer.get("objects"), "SCOPE", "initial construction objects")
        declared = [entry["object"] for entry in scope.values()]
        need(set(declared) == objects and len(declared) == len(objects)
             and objects <= (src.get("objects") or {}).keys(), "SCOPE", "initial scope differs from PROJECT construction objects")
    return json.loads(json.dumps(ob))


def _inventory(root, ob, candidate, pin, scope):
    """Declaration consistency only; does not establish actual mutation coverage."""
    inv = document(root, pin, "change inventory", "SCOPE")
    need(inv.get("schema") == INVENTORY_SCHEMA and inv.get("candidate") == candidate
         and inv.get("parent") == ob["parent"] and inv.get("scope_sha256") == ob["scope"]["sha256"], "SCOPE", "inventory identity/scope mismatch")
    need(nonblank(inv.get("producer")), "SCOPE", "inventory producer missing")
    pinned(root, inv.get("proof"), "native compiler proof", "SCOPE")
    need(isinstance(inv.get("changes"), list), "SCOPE", "inventory changes missing")
    for change in inv["changes"]:
        need(isinstance(change, dict), "SCOPE", "malformed change")
        entry = scope.get(change.get("scope_id"), {})
        need(bool(entry) and all(change.get(k) == entry[k] for k in ("source_id", "object", "domain")), "SCOPE", "change outside declared object/domain")
        need(change.get("channel") in entry["channels"], "SCOPE", "change outside declared channel")
        ids = change.get("indices")
        need(ids == ["*"] if entry["domain"] == "OBJECT" else indices(ids) and set(ids) <= set(entry["indices"]), "SCOPE", "change outside declared indices")
    need(isinstance(inv.get("protected"), list) and bool(inv["protected"]), "SCOPE", "protected inventory absent")
    for protected in inv["protected"]:
        need(isinstance(protected, dict) and nonblank(protected.get("object")) and protected.get("channel") in CHANNELS
             and sha(protected.get("before_sha256")) and protected["before_sha256"] == protected.get("after_sha256"), "SCOPE", "protected channel changed or unmeasured")
    need(isinstance(inv.get("measurement_limits"), list) and bool(inv["measurement_limits"])
         and all(nonblank(v) for v in inv["measurement_limits"]), "SCOPE", "inventory measurement limits absent")
    return inv


def _native_postflight(root, ob, candidate, rec, inventory):
    """Use the existing producer verifier, never a caller's numeric PASS field."""
    from factory.qa import sourcegate as G
    native = rec.get("native_postflight")
    need(isinstance(native, dict), "SCOPE", "original native job/receipt required")
    job = document(root, native.get("job"), "native job", "SCOPE")
    receipt = document(root, native.get("receipt"), "native receipt", "SCOPE")
    need(job.get("derivation") not in (None, "READ_ONLY") and digest(job.get("comparison_obligation")) == digest(ob),
         "SCOPE", "native writer did not bind this comparison obligation")
    need((job.get("avatar_id") or job.get("product")) == ob["product_id"]
         and job.get("lineage_id") == ob["lineage_id"]
         and (job.get("subject") or {}).get("sha256") == ob["parent"]["sha256"], "SCOPE", "foreign native job parent/product/lineage")
    need(nonblank(job.get("staging")), "SCOPE", "native staging missing")
    staging = Path(job["staging"])
    staging = staging if staging.is_absolute() else Path(root) / staging
    need(staging.resolve() == pinned(root, native["receipt"], "native receipt", "SCOPE").resolve().parent,
         "SCOPE", "native receipt not in original staging")
    path, failures = G._artifact(receipt.get("candidate"), staging, "candidate", None)
    need(not failures and path == pinned(root, candidate, "candidate").resolve(), "SCOPE", "native receipt candidate mismatch")
    # Face construction evidence is in its report; hand/geometry stages carry
    # a dedicated proof. The inventory cannot point at an unrelated JSON file.
    proof_refs = [receipt.get("proof"), receipt.get("report"), (receipt.get("source_consumption") or {}).get("proof")]
    proof_path = pinned(root, inventory["proof"], "inventory native proof", "SCOPE").resolve()
    bound = False
    for ref in proof_refs:
        if isinstance(ref, dict):
            path, failures = G._artifact(ref, staging, "native proof", None)
            bound |= not failures and path == proof_path
    need(bound, "SCOPE", "declared inventory does not reference this producer's proof/report")
    failures = G.postflight({**job, "repo_root": str(root)}, receipt, staging, started=None)
    need(not failures, "SCOPE", "native postflight refused: " + "; ".join(failures))
    # Reconstruction can be expensive; rehash the bound artifacts once more
    # before returning an authorization decision to the next writer.
    for label, pin in (("native job", native["job"]), ("native receipt", native["receipt"]),
                       ("candidate", candidate), ("native proof", inventory["proof"])):
        pinned(root, pin, label, "SCOPE")
    validate_obligation(root, ob)


def _coverage(camera, landmarks):
    need(isinstance(camera, dict), "CAPTURE", "camera missing")
    if camera.get("type") == "ORTHO":
        failures = RC._camera_refusals(camera)
        need(not failures, "CAPTURE", "; ".join(failures))
        frame = RC.camera_frame(camera)
        need(frame is not None, "CAPTURE", "camera roll is unbound")
        half = RC.window_half_extents(camera)
        for point in landmarks.values():
            offset = [p - t for p, t in zip(point, camera["target"])]
            need(all(abs(sum(a*b for a, b in zip(offset, axis))) <= extent
                     for axis, extent in zip(frame, half)), "CAPTURE", "required landmark outside camera")
    elif camera.get("type") == "PERSP":
        failures = RC._perspective_refusals(camera)
        need(not failures, "CAPTURE", "; ".join(failures))
        width, height = camera["resolution"]
        for point in landmarks.values():
            projected = RC.project_point(camera, point)
            need(projected is not None and 0 <= projected[0] < width and 0 <= projected[1] < height,
                 "CAPTURE", "required landmark outside camera")
    else:
        raise ComparisonError("CAPTURE", "unsupported camera type")


def _capture(root, pin, expected, row, ob):
    cap = document(root, pin, "capture receipt", "CAPTURE")
    need(cap.get("schema") == CAPTURE_SCHEMA and cap.get("asset") == pin_identity(expected), "CAPTURE", "capture asset mismatch")
    pinned(root, cap["asset"], "capture asset", "CAPTURE")
    pinned(root, cap.get("import"), "capture imported asset", "CAPTURE")
    if cap["import"] != cap["asset"]:
        binding = document(root, cap.get("import_binding"), "capture import binding", "CAPTURE")
        need(binding.get("schema") == "af-source-comparison-import/1"
             and binding.get("asset") == cap["asset"] and binding.get("import") == cap["import"]
             and binding.get("geometry_policy") == "ORIGINAL"
             and nonblank(binding.get("operator")), "CAPTURE", "foreign or replacement import")
        names(binding.get("objects"), "CAPTURE", "imported original objects")
    need(cap.get("renderer_mode") == "ORIGINAL", "CAPTURE", "capture must inspect original renderer")
    need(nonblank(cap.get("operator")), "CAPTURE", "capture operator missing")
    try:
        stamp = datetime.fromisoformat(cap.get("captured_utc", "").replace("Z", "+00:00"))
        need(stamp.tzinfo is not None, "CAPTURE", "capture time needs timezone")
    except (ValueError, TypeError):
        raise ComparisonError("CAPTURE", "capture time missing or invalid") from None
    need(cap.get("registration_sha256") == ob["registration"]["sha256"], "CAPTURE", "capture registration mismatch")
    need(digest(cap.get("pose")) == digest(row["pose"]) and cap.get("view") == row["view"], "CAPTURE", "capture pose/view mismatch")
    render = cap.get("render_state")
    need(isinstance(render, dict) and render.get("mode") == row["render_mode"]
         and all(nonblank(render.get(k)) for k in ("lighting", "background", "normal_policy"))
         and type(render.get("exposure")) in (float, int) and math.isfinite(render["exposure"]), "CAPTURE", "render state incomplete")
    _coverage(cap.get("camera"), row["landmarks"])
    image_pin = cap.get("image")
    path = pinned(root, image_pin, "capture image", "CAPTURE")
    record, failures, array = RE.open_image(path)
    need(not failures and record.get("sha256") == image_pin["sha256"], "CAPTURE", "capture pixels fail decoding/hash: " + "; ".join(failures))
    need([record["width"], record["height"]] == cap["camera"]["resolution"], "CAPTURE", "capture resolution mismatch")
    failures = RC.emptiness_refusals_of(RC.measure_emptiness_array(array))
    need(not failures, "CAPTURE", "blank/unreadable capture: " + "; ".join(failures))
    return cap


def evaluate(root, obligation, candidate, review=None):
    """Derive REVIEW_REQUIRED/REVIEW_COMPLETE, independently of open defects.

    `review` is a file pin, never a PASS string. All input files are rehashed on
    every call; stale reviews cannot authorize a different candidate or scope.
    """
    ob = obligation
    unresolved = {r.get("id") for r in ob.get("open_defects", []) if isinstance(r, dict) and nonblank(r.get("id"))} if isinstance(ob, dict) else set()
    result = {"comparison_state": "REVIEW_REQUIRED", "scope_state": "DECLARED_ONLY", "source_comparison_complete": False,
              "mutation_coverage": "EXISTING_NATIVE_POSTFLIGHT_AND_ITS_MEASURED_CHECKS_ONLY",
              "unresolved_technical_defects": sorted(unresolved), "refusals": [], "measurement_limits": list(LIMITS)}
    try:
        scope, rows, defects = validate_obligation(root, ob)
        pinned(root, candidate, "candidate")
        need(review is not None, "REVIEW_MISSING", "exact candidate requires attributed source comparison")
        rec = document(root, review, "comparison review")
        need(rec.get("schema") == REVIEW_SCHEMA and rec.get("product_id") == ob["product_id"]
             and rec.get("lineage_id") == ob["lineage_id"] and rec.get("obligation_digest") == digest(ob)
             and rec.get("candidate") == candidate, "IDENTITY", "review belongs to a different candidate/obligation")
        inventory = _inventory(root, ob, candidate, rec.get("inventory"), scope)
        result["measurement_limits"] += inventory["measurement_limits"]
        observed = indexed(rec.get("rows"), "OBSERVATION", "observed rows")
        need(observed.keys() == rows.keys(), "OBSERVATION", "required comparison rows differ")
        raw = {s["id"]: s for s in ob["raw_sources"]}
        new = indexed(rec.get("new_defects"), "DEFECT", "new defects")
        need(not (new.keys() & defects.keys()), "DEFECT", "new defect overwrites prior defect")
        unresolved.update(new)
        capture_pins = []
        for defect in new.values():
            need(nonblank(defect.get("observation")) and names(defect.get("row_ids"), "DEFECT", "new defect rows") <= rows.keys(),
                 "DEFECT", "new defect has no bound observation")
            _defect_scope(defect, scope)
        for rid, row in rows.items():
            seen = observed[rid]
            need(nonblank(seen.get("reviewer")) and nonblank(seen.get("observation")), "OBSERVATION", "row needs reviewer and nonblank observation: " + rid)
            need(not seen.get("inherited_from"), "OBSERVATION", "inherited observation cannot replace exact review")
            reference = raw[row["source_id"]] if row["basis"] == "RAW_SOURCE" else ob["parent"]
            a = _capture(root, seen.get("reference"), reference, row, ob)
            b = _capture(root, seen.get("candidate"), candidate, row, ob)
            capture_pins.extend([seen["reference"], seen["candidate"], a["image"], b["image"]])
            for cap in (a, b):
                if cap["import"] != cap["asset"]:
                    capture_pins.extend([cap["import"], cap["import_binding"]])
            need(all(digest(a[k]) == digest(b[k]) for k in ("camera", "pose", "view", "render_state", "registration_sha256")), "CAPTURE", "unmatched capture pair: " + rid)
            found = names(seen.get("defect_ids"), "DEFECT", "observed defects", allow_empty=True)
            need(found <= (defects.keys() | new.keys()), "DEFECT", "unregistered observed defect")
            unresolved.update(found)
        resolutions = indexed(rec.get("defect_results"), "DEFECT", "defect results")
        need(resolutions.keys() == defects.keys(), "DEFECT", "every prior defect needs an explicit disposition")
        for did, resolution in resolutions.items():
            need(resolution.get("status") in {"OPEN", "RESOLVED"} and nonblank(resolution.get("reviewer"))
                 and nonblank(resolution.get("observation")), "DEFECT", "invalid defect disposition")
            rids = names(resolution.get("row_ids"), "DEFECT", "resolution rows")
            need(rids <= rows.keys() and set(defects[did]["row_ids"]) <= rids, "DEFECT", "resolution misses original defect comparison")
            if resolution["status"] == "RESOLVED":
                need(not defects[did].get("protected", False), "DEFECT", "protected defect cannot be resolved by this out-of-scope operation")
                need(candidate["sha256"] != ob["parent"]["sha256"] and any(rows[r]["basis"] == "PARENT" for r in rids), "DEFECT", "resolution needs matched comparison of exact new repair")
                need(all(did not in seen["defect_ids"] for seen in observed.values()), "DEFECT", "resolved defect is still observed")
                unresolved.discard(did)
        _native_postflight(root, ob, candidate, rec, inventory)
        pinned(root, review, "comparison review")
        pinned(root, rec["inventory"], "declared inventory", "SCOPE")
        for pin in capture_pins:
            pinned(root, pin, "capture evidence after native verification", "CAPTURE")
        result["comparison_state"] = "REVIEW_COMPLETE"
        # Completeness is finite: required matched observations and native
        # verification. It is not universal defect absence or readiness.
        result["source_comparison_complete"] = True
    except ComparisonError as exc:
        result["refusals"].append({"class": exc.category, "message": str(exc)})
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        result["refusals"].append({"class": "IDENTITY", "message": "malformed comparison evidence: " + str(exc)})
    result["unresolved_technical_defects"] = sorted(unresolved)
    return result


def require_parent_use(root, obligation, *, work=None):
    """Production adoption requires completed review; repair is explicitly scoped."""
    ob = obligation
    scope, _, defects = validate_obligation(root, ob)
    use = ob["parent_use"]
    if use.get("mode") == "INITIAL_RAW_SOURCE":
        # The launcher supplies work re-derived from PROJECT, never the job's
        # self-declared derivation or construction source. bind_project has
        # already verified the raw registry, provider and original objects.
        need(isinstance(work, dict) and work.get("derivation") == "EXACT_SOURCE_EXTRACTION"
             and digest(work.get("comparison_obligation")) == digest(ob),
             "IDENTITY", "initial admission requires PROJECT-derived exact extraction work")
        cs = work.get("construction_source") or {}
        raw = ob["raw_sources"][0]
        need(cs.get("id") == raw["id"] and cs.get("sha256") == raw["sha256"]
             and pinned(root, cs, "initial construction source").resolve() == pinned(root, raw, "original raw source").resolve()
             and set(cs.get("objects", [])) == {entry["object"] for entry in scope.values()}
             and not cs.get("appearance_sources"), "SCOPE", "initial work differs from exact raw construction scope")
        return {"mode": "INITIAL_RAW_SOURCE", "comparison_state": "REVIEW_REQUIRED",
                "source_comparison_complete": False, "unresolved_technical_defects": sorted(defects)}
    if use.get("mode") == "CORRECTIVE_DIAGNOSTIC":
        selected = names(use.get("defect_ids"), "DEFECT", "corrective defects")
        selected_scope = names(use.get("scope_ids"), "SCOPE", "corrective scope")
        need(selected <= defects.keys(), "DEFECT", "corrective defect is not recorded")
        need(not any(defects[d].get("protected", False) for d in selected), "DEFECT", "protected defect cannot be selected for correction")
        allowed = {s for d in selected for s in defects[d]["scope_ids"]}
        need(selected_scope == scope.keys() and selected_scope <= allowed, "SCOPE", "corrective scope enables unrelated changes")
        need(nonblank(use.get("reason")), "DEFECT", "corrective reason missing")
        return {"mode": "CORRECTIVE_DIAGNOSTIC", "source_comparison_complete": False,
                "unresolved_technical_defects": sorted(defects)}
    need(use.get("mode") == "PRODUCTION_PARENT", "IDENTITY", "unsupported parent use")
    prior = document(root, use.get("obligation"), "parent obligation")
    current_raw = {r["id"]: r for r in ob["raw_sources"]}
    prior_raw = indexed(prior.get("raw_sources"), "IDENTITY", "parent raw source roles")
    need(prior.get("product_id") == ob["product_id"] and prior.get("lineage_id") == ob["lineage_id"]
         and all(current_raw.get(k) == v for k, v in prior_raw.items()), "IDENTITY", "parent review has foreign source/product/lineage")
    result = evaluate(root, prior, ob["parent"], use.get("review"))
    need(result["source_comparison_complete"] and not result["unresolved_technical_defects"],
         "REVIEW_MISSING", "parent comparison obligation unsatisfied: " + json.dumps(result, sort_keys=True))
    return {"mode": "PRODUCTION_PARENT", **result}
