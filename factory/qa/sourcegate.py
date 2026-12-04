"""POSTFLIGHT source-consumption proof for a visible-region writer.

The preflight (factory/chronicle/iteration.py + factory/avatar/project.py)
proves a launch was AUTHORISED to consume a construction source, and that the
job reaching the stage carries exactly the canonical work the plan bound. A
declaration is not consumption: after the stage exits 0, this gate reads the
ARTIFACTS it left and proves it consumed that source.

    problems = postflight(job, receipt_doc, staging_dir, started=t0)

An empty list passes; anything else fails the launch and the candidate is not
adoptable. It runs at the SHARED launch boundary (`tools/lb_qa.run_stage`),
so every Lord Z caller -- the components CLI and the component runner --
gets it, not only one wrapper.

WHAT IS READ, AND WHAT IS NOT (record_not_live
`declared_consumption_is_not_proof`). The receipt is a record of what the
stage SAYS. It is used only to find two files and to be checked against them:

  * `receipt.candidate {path, sha256}` and
    `receipt.source_consumption.proof {path, sha256}` -- each must resolve
    INSIDE the staging, exist, re-hash to the digest the receipt binds, and
    (given `started`) be no older than the launch;
  * the PROOF (schema `af-source-consumption-proof/1`) must name this
    operation and action, the candidate the receipt binds, the bound
    construction source (sha256; every bound object) and EXACTLY the bound
    appearance set, and carry, for every bound object, the raw distance
    samples in both directions with honest sampling counts;
  * the samples are recomputed here (numpy percentile, default linear) and
    compared with the JOB's bound acceptance -- never with a tolerance the
    receipt carries. A NaN or inf sample is a problem (it used to pass,
    because `nan > tol` is False);
  * when the job's acceptance binds `appearance`, every bound object's
    `appearance_samples.uv_offset_texels` (one finite value per candidate
    face-interior sample, `atlas_px` an int > 0) is recomputed into the
    displaced-area fraction mean(samples > uv_offset_texels) and compared
    with the bound max_area_fraction;
  * the receipt's `source_consumption.summary` must agree with the
    recomputation (and `summary[obj].appearance.area_fraction_over`, when
    declared) -- a receipt that declares numbers its proof does not support
    is a problem, not a result.

The proof's `diagnostics` block is free-form and is NEVER read here.

A READ_ONLY action consumes no source; its rule is that it must not have
written a .blend outside `snapshots/`.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

GEOMETRY = ("EXACT_SOURCE_EXTRACTION", "SOURCE_SURFACE_TRANSFER", "SOURCE_SURFACE_RETOPOLOGY")
PROOF_SCHEMA = "af-source-consumption-proof/1"

#: How far an artifact's mtime may sit before the launch start and still be
#: this launch's (filesystem timestamp granularity, not tolerance for reuse).
MTIME_SLACK_S = 2.0
#: How far a receipt's declared summary may sit from the recomputation.
SUMMARY_TOLERANCE_MM = 1e-3
#: ... and its declared displaced-area fraction, when it declares one.
APPEARANCE_SUMMARY_TOLERANCE = 1e-4

#: direction -> the proof's sample key and its sampling-count keys
DIRECTIONS = {
    "candidate_to_source": ("candidate_to_source_mm", "candidate_vertices",
                            "candidate_face_interior", "candidate_vertex_count"),
    "source_to_candidate": ("source_to_candidate_mm", "source_vertices",
                            "source_face_interior", "source_vertex_count"),
}


def _blends_written(staging) -> list:
    root = Path(staging)
    if not root.is_dir():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.blend")
                  if "snapshots" not in p.relative_to(root).parts)


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _artifact(block, staging, what, started):
    """(resolved path | None, problems) for a {path, sha256} artifact the
    receipt names: inside the staging, present, re-hashing to the binding,
    and not older than the launch."""
    if not isinstance(block, dict) or not block.get("path") or not block.get("sha256"):
        return None, [f"the receipt names no {what} {{path, sha256}}"]
    root = Path(staging).resolve()
    raw = Path(str(block["path"]))
    path = (raw if raw.is_absolute() else root / raw).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        return None, [f"the {what} {block['path']} is outside the staging {root}"]
    if not path.is_file():
        return None, [f"the {what} {block['path']} is missing from the staging"]
    got = _sha_file(path)
    want = str(block["sha256"]).lower()
    problems = []
    if got != want:
        problems.append(f"the {what} {block['path']} hashes {got[:12]}, the receipt "
                        f"binds {want[:12]}: replaced after the receipt, or never "
                        f"the one measured")
    if started is not None and path.stat().st_mtime < started - MTIME_SLACK_S:
        problems.append(f"the {what} {block['path']} is older than the launch: it "
                        f"was left by an earlier run, not produced by this one")
    return (path if not problems else None), problems


def _samples(values, obj, direction):
    """(float list | None, problems) -- every sample a finite number >= 0."""
    if not isinstance(values, list) or not values:
        return None, [f"{obj} {direction}: the proof carries no samples"]
    if not all(_is_num(v) for v in values):
        return None, [f"{obj} {direction}: a sample is not a number"]
    bad = sum(1 for v in values if not math.isfinite(v))
    if bad:
        return None, [f"{obj} {direction}: {bad} nonfinite sample(s) (NaN/inf) -- "
                      f"a measurement that is not a number passes no threshold"]
    neg = sum(1 for v in values if v < 0)
    if neg:
        return None, [f"{obj} {direction}: {neg} negative sample(s) in an unsigned "
                      f"distance"]
    return [float(v) for v in values], []


def _stats(values) -> dict:
    import numpy as np
    arr = np.asarray(values, dtype=float)
    return {"p50_mm": float(np.percentile(arr, 50)),
            "p99_mm": float(np.percentile(arr, 99)),
            "max_mm": float(arr.max()), "n": int(arr.size)}


def _object(obj, row, acceptance, declared) -> list:
    """Problems with one bound object's proof row."""
    if not isinstance(row, dict):
        return [f"{obj}: the proof has no per_object entry for a bound source object"]
    problems = []
    corr = (acceptance or {}).get("correspondence") or {}
    floor = corr.get("min_face_interior_samples")
    if not isinstance(row.get("candidate_object"), str) or not row["candidate_object"]:
        problems.append(f"{obj}: the proof names no candidate_object")
    for key in ("candidate_vertex_count", "source_vertex_count"):
        if not (_is_int(row.get(key)) and row[key] > 0):
            problems.append(f"{obj}: {key} is {row.get(key)!r}, not an int > 0")
    ids = row.get("source_face_ids")
    if not (isinstance(ids, list) and ids and all(_is_int(i) for i in ids)):
        problems.append(f"{obj}: no source face ids survived into the result")
    sampling = row.get("sampling") if isinstance(row.get("sampling"), dict) else {}
    samples = row.get("samples") if isinstance(row.get("samples"), dict) else {}
    summary = declared.get(obj) if isinstance(declared, dict) else None
    for direction, (skey, vkey, fkey, count_key) in DIRECTIONS.items():
        verts, interior = sampling.get(vkey), sampling.get(fkey)
        if not (_is_int(verts) and verts == row.get(count_key)):
            problems.append(f"{obj}: sampling.{vkey} {verts!r} != {count_key} "
                            f"{row.get(count_key)!r} -- every vertex is measured, "
                            f"nothing excluded")
        if not _is_int(interior):
            problems.append(f"{obj}: sampling.{fkey} is {interior!r}, not an int")
        elif _is_int(floor) and interior < floor:
            problems.append(f"{obj}: sampling.{fkey} {interior} is below the bound "
                            f"min_face_interior_samples {floor}")
        values, bad = _samples(samples.get(skey), obj, direction)
        problems += bad
        if values is None:
            continue
        if _is_int(verts) and _is_int(interior) and len(values) != verts + interior:
            problems.append(f"{obj} {direction}: {len(values)} samples, the sampling "
                            f"declares {verts} vertices + {interior} face-interior")
            continue
        got = _stats(values)
        limits = corr.get(direction) if isinstance(corr.get(direction), dict) else {}
        for key in ("p99_mm", "max_mm"):
            limit = limits.get(key)
            if _is_num(limit) and got[key] > limit:
                problems.append(f"{obj} {direction}: {key} {got[key]:.4f} exceeds the "
                                f"bound {limit} ({key} recomputed from the proof's "
                                f"{got['n']} samples)")
        said = summary.get(direction) if isinstance(summary, dict) else None
        if not isinstance(said, dict):
            problems.append(f"{obj} {direction}: the receipt's summary declares "
                            f"nothing for a measured object")
            continue
        if said.get("n") != got["n"] or not _is_int(said.get("n")):
            problems.append(f"{obj} {direction}: the receipt's summary n "
                            f"{said.get('n')!r} is not the proof's {got['n']}")
        for key in ("p50_mm", "p99_mm", "max_mm"):
            v = said.get(key)
            if not (_is_num(v) and math.isfinite(v)
                    and abs(v - got[key]) <= SUMMARY_TOLERANCE_MM):
                problems.append(f"{obj} {direction}: the receipt's summary {key} "
                                f"{v!r} is not what its proof recomputes to "
                                f"({got[key]:.4f})")
    appearance = (acceptance or {}).get("appearance")
    if isinstance(appearance, dict):
        problems += _appearance(obj, row, appearance, sampling, summary)
    return problems


def _appearance(obj, row, appearance, sampling, summary) -> list:
    """The bound UV-displacement acceptance, recomputed from the proof's raw
    per-face-interior-sample texel offsets: fraction = mean(samples >
    uv_offset_texels), strictly greater, against max_area_fraction."""
    block = row.get("appearance_samples")
    if not isinstance(block, dict):
        return [f"{obj}: the job binds an appearance acceptance and the proof "
                f"carries no appearance_samples for it"]
    problems = []
    atlas = block.get("atlas_px")
    if not (_is_int(atlas) and atlas > 0):
        problems.append(f"{obj}: appearance_samples.atlas_px is {atlas!r}, not an "
                        f"int > 0")
    values, bad = _samples(block.get("uv_offset_texels"), obj, "appearance uv_offset_texels")
    problems += bad
    if values is None:
        return problems
    interior = sampling.get("candidate_face_interior")
    if len(values) != interior:
        return problems + [f"{obj} appearance: {len(values)} uv_offset_texels samples, "
                           f"not one per candidate_face_interior sample ({interior!r})"]
    threshold = appearance.get("uv_offset_texels")
    limit = appearance.get("max_area_fraction")
    if not (_is_num(threshold) and _is_num(limit)):
        return problems                    # the acceptance problem is already named
    fraction = sum(1 for v in values if v > threshold) / len(values)
    if fraction > limit:
        problems.append(f"{obj} appearance: displaced area fraction {fraction:.4g} "
                        f"(samples over {threshold} texels) exceeds the bound "
                        f"max_area_fraction {limit}")
    said = (summary.get("appearance") if isinstance(summary, dict) else None)
    if said is not None:
        v = said.get("area_fraction_over") if isinstance(said, dict) else None
        if not (_is_num(v) and math.isfinite(v)
                and abs(v - fraction) <= APPEARANCE_SUMMARY_TOLERANCE):
            problems.append(f"{obj} appearance: the receipt's summary "
                            f"area_fraction_over {v!r} is not what its proof "
                            f"recomputes to ({fraction:.6f})")
    return problems


def postflight(job: dict, receipt, staging, *, started=None) -> list:
    """Problems with what the stage actually consumed, or []."""
    job = job or {}
    derivation = job.get("derivation")
    from factory.avatar import project as P
    try:
        P.canonical_work(job)  # Reject a multi-source payload hidden under an old derivation.
    except P.ProjectError as exc:
        return [str(exc)]
    if derivation == P.NS.DERIVATION:
        return P.NS.postflight(job, receipt, staging, started)
    if derivation == P.FF.DERIVATION:
        return P.FF.postflight(job, receipt, staging, started)
    if derivation == P.FH.DERIVATION:
        return P.FH.postflight(job, receipt, staging, started)
    if derivation == P.ASSEMBLY:
        return _diagnostic_assembly(job, receipt, staging, started)
    if derivation is None:
        return ["the job carries no derivation: the launch did not state its work"]
    if derivation == "READ_ONLY":
        written = _blends_written(staging)
        return ["a READ_ONLY action wrote %s" % written] if written else []
    if derivation == "TARGET_AUTHORING":
        return _target_authoring(job, receipt, staging, started)
    if derivation == "RECIPE_REPLAY":
        return _recipe_replay(job, receipt, staging, started)
    if derivation not in GEOMETRY:
        return ["unknown derivation %r" % derivation]

    problems = []
    from factory.avatar import project as P
    acceptance = job.get("acceptance")
    bad = P.acceptance_problems(acceptance)
    if bad:
        problems.append("the job binds no valid acceptance, so nothing can be "
                        "accepted: " + "; ".join(bad))
    bound = job.get("construction_source") or {}
    operation = job.get("operation_id")
    if not operation:
        problems.append("the job carries no operation_id: a receipt cannot be "
                        "tied to this launch")
    if not isinstance(receipt, dict) or not receipt:
        return problems + ["the stage supplied no receipt: a declared source is not "
                           "a consumed one"]
    if receipt.get("operation_id") != operation or not operation:
        problems.append(f"stale receipt: operation_id {receipt.get('operation_id')!r} "
                        f"is not this launch's {operation!r}")
    if receipt.get("action") != job.get("action"):
        problems.append(f"the receipt is for action {receipt.get('action')!r}, not "
                        f"{job.get('action')!r}")

    candidate, bad = _artifact(receipt.get("candidate"), staging, "candidate", started)
    problems += bad
    consumption = receipt.get("source_consumption")
    if not isinstance(consumption, dict):
        return problems + ["the receipt carries no source_consumption block: a "
                           "declared source is not a consumed one"]
    proof_path, bad = _artifact(consumption.get("proof"), staging,
                                "consumption proof", started)
    problems += bad
    if proof_path is None:
        return problems
    try:
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return problems + [f"the consumption proof is not readable JSON: {exc}"]
    if not isinstance(proof, dict):
        return problems + ["the consumption proof is not an object"]

    if proof.get("schema") != PROOF_SCHEMA:
        problems.append(f"the proof schema is {proof.get('schema')!r}, not "
                        f"{PROOF_SCHEMA!r}")
    if proof.get("operation_id") != operation or not operation:
        problems.append(f"the proof's operation_id {proof.get('operation_id')!r} is "
                        f"not this launch's {operation!r}")
    if proof.get("action") != job.get("action"):
        problems.append(f"the proof is for action {proof.get('action')!r}")
    pc = proof.get("candidate") if isinstance(proof.get("candidate"), dict) else {}
    rc = receipt.get("candidate") if isinstance(receipt.get("candidate"), dict) else {}
    if not pc.get("sha256") or str(pc.get("sha256")).lower() != str(rc.get("sha256")).lower():
        problems.append(f"the proof measured candidate {str(pc.get('sha256'))[:12]}, "
                        f"the receipt binds {str(rc.get('sha256'))[:12]}")
    cs = proof.get("construction_source") if isinstance(proof.get("construction_source"), dict) else {}
    if str(cs.get("sha256")).lower() != str(bound.get("sha256")).lower() \
            or not bound.get("sha256"):
        problems.append(f"the proof consumed construction source "
                        f"{str(cs.get('sha256'))[:12]}, not the bound "
                        f"{str(bound.get('sha256'))[:12]}")
    objects = list(bound.get("objects") or [])
    if not objects:
        problems.append("the job binds no construction source objects")
    missing = sorted(set(objects) - set(cs.get("objects") or []))
    if missing:
        problems.append(f"bound source objects {missing} were not consumed")
    apps = proof.get("appearance_sources")
    got_apps = sorted(str(a.get("sha256")).lower() for a in apps
                      if isinstance(a, dict)) if isinstance(apps, list) else None
    want_apps = sorted(str(a.get("sha256")).lower()
                       for a in bound.get("appearance_sources") or [])
    if got_apps != want_apps:
        problems.append(f"the proof's appearance sources {got_apps} are not the bound "
                        f"appearance set {want_apps}: substituted appearance data")

    per_object = proof.get("per_object") if isinstance(proof.get("per_object"), dict) else {}
    summary = consumption.get("summary")
    for obj in objects:
        problems += _object(obj, per_object.get(obj), acceptance, summary)
    return problems


def _append_snapshot(before, after, row):
    """Compare measured input/output arrays and no-mechanics state, not a PASS flag."""
    from factory.avatar import project as P
    hashes = {"positions", "triangle_indices", "loop_uv", "corner_normals", "materials"}
    fields = hashes | {"vertex_count", "triangle_count", "matrix_world", "modifiers",
                       "vertex_groups", "shape_keys", "animation"}
    if not isinstance(before, dict) or not isinstance(after, dict) or set(before) != fields or set(after) != fields:
        return ["append preservation needs both complete measured snapshots"]
    problems = []
    for name, snapshot in (("before", before), ("after", after)):
        if not all(isinstance(snapshot[k], str) and P._SHA.fullmatch(snapshot[k]) for k in hashes):
            problems.append(name + " snapshot has invalid attribute/appearance hashes")
        if not (_is_int(snapshot["vertex_count"]) and snapshot["vertex_count"] == row["source_vertex_count"]
                and _is_int(snapshot["triangle_count"]) and snapshot["triangle_count"] == len(row["source_face_ids"])):
            problems.append(name + " snapshot counts differ from the bound whole imported object")
        if not P._identity(snapshot["matrix_world"]):
            problems.append(name + " transformed geometry is not an identity append")
        if not (snapshot["modifiers"] == [] and type(snapshot["vertex_groups"]) is int
                and snapshot["vertex_groups"] == 0 and type(snapshot["shape_keys"]) is int
                and snapshot["shape_keys"] == 0 and snapshot["animation"] is False):
            problems.append(name + " snapshot carries unsupported mechanics/modifiers")
    # JSON comparison keeps boolean and numeric claims distinct.
    if json.dumps(before, sort_keys=True) != json.dumps(after, sort_keys=True):
        problems.append("append changed source attributes, appearance or scene-frame state")
    return problems


def _diagnostic_assembly(job, receipt, staging, started):
    """Two separately pinned whole-source proofs for one fresh diagnostic scene.

    This never certifies fit, attachment, anatomy, motion or rendered appearance.
    The stage must measure the arrays; this host gate checks the bound evidence.
    """
    from factory.avatar import project as P
    bound = job.get("construction_source")
    root = job.get("repo_root") or Path(__file__).resolve().parents[2]
    try:
        rows = P.verify_assembly_sources(bound, repo_root=root,
            product=job.get("avatar_id") or job.get("product"), lineage_id=job.get("lineage_id"))
    except (P.ProjectError, ValueError, TypeError, KeyError) as exc:
        return ["assembly source binding refused: " + str(exc)]
    if job.get("avatar_id") and job.get("product") and job["avatar_id"] != job["product"]:
        return ["assembly job product declarations disagree"]
    bad = P.acceptance_problems(job.get("acceptance"))
    if bad:
        return ["assembly acceptance invalid: " + "; ".join(bad)]
    if job.get("appearance_authority") is not None:
        return ["diagnostic assembly cannot substitute appearance authority"]
    operation = job.get("operation_id")
    if not operation or not isinstance(receipt, dict):
        return ["assembly requires this operation's receipt"]
    problems = []
    if (receipt.get("schema") != "af-diagnostic-assembly-receipt/1"
            or receipt.get("operation_id") != operation or receipt.get("action") != job.get("action")):
        problems.append("assembly receipt schema/operation/action mismatch")
    if (receipt.get("operation") != "APPEND_IDENTITY" or receipt.get("status") != "DIAGNOSTIC_SCENE_ONLY"
            or receipt.get("acceptance_gate") is not False):
        problems.append("unsupported assembly operation or acceptance claim")
    candidate, bad = _artifact(receipt.get("candidate"), staging, "candidate", started)
    problems += bad
    if candidate is not None:
        input_paths = []
        for inp in bound["inputs"]:
            for pin in (inp, *(inp["prepared"][k] for k in ("scene", "report", "proof", "receipt"))):
                p = Path(pin["path"])
                input_paths.append((p if p.is_absolute() else Path(root) / p).resolve())
        if candidate in input_paths:
            problems.append("assembly output aliases an immutable input")
        if candidate.suffix.lower() != ".blend":
            problems.append("assembly output is not a Blender scene")
        if sorted(_blends_written(staging)) != [str(candidate.relative_to(Path(staging).resolve()))]:
            problems.append("assembly wrote unexpected Blender scenes")
    expected_outputs = [i["output_object"] for i in bound["inputs"]]
    if receipt.get("output_objects") != expected_outputs:
        problems.append("assembly output object inventory differs from the two bound meshes")
    sources = receipt.get("sources")
    if not isinstance(sources, dict) or set(sources) != set(rows):
        return problems + ["assembly must supply exactly one source-keyed proof set for each bound input"]
    proof_paths = set()
    for inp in bound["inputs"]:
        sid, obj = inp["id"], inp["objects"][0]
        by_object = sources[sid]
        if not isinstance(by_object, dict) or set(by_object) != {obj}:
            problems.append(sid + ": missing or extra source object proof")
            continue
        entry = by_object[obj]
        if not isinstance(entry, dict) or set(entry) != {"proof", "summary"}:
            problems.append(sid + ": malformed proof binding")
            continue
        path, bad = _artifact(entry["proof"], staging, sid + " preservation proof", started)
        problems += bad
        if path is None:
            continue
        if path in proof_paths or path == candidate:
            problems.append(sid + ": colliding proof artifacts")
        proof_paths.add(path)
        try:
            proof = P._read_json(path)
        except P.ProjectError as exc:
            problems.append(str(exc))
            continue
        if (proof.get("schema") != "af-diagnostic-append-proof/1" or proof.get("operation_id") != operation
                or proof.get("action") != job.get("action") or proof.get("candidate") != receipt.get("candidate")):
            problems.append(sid + ": preservation proof does not name this exact new output/operation")
        if (proof.get("source_id") != sid or proof.get("source_object") != obj or proof.get("input") != inp):
            problems.append(sid + ": proof raw source/import chain/object mismatch")
        if proof.get("status") != "DIAGNOSTIC_SCENE_ONLY" or proof.get("acceptance_gate") is not False:
            problems.append(sid + ": preservation proof makes an unsupported acceptance claim")
        measured = proof.get("measurement")
        qualified = sid + "/" + obj
        problems += _object(qualified, measured, job["acceptance"], {qualified: entry["summary"]})
        if not isinstance(measured, dict):
            continue
        if measured.get("candidate_object") != inp["output_object"]:
            problems.append(sid + ": wrong appended object")
        prior = rows[sid]
        for key in ("candidate_vertex_count", "source_vertex_count", "source_face_ids", "preservation"):
            if measured.get(key) != prior.get(key):
                problems.append(sid + ": source import " + key + " was not preserved")
        samples = measured.get("samples") or {}
        if any(v != 0 for key in ("candidate_to_source_mm", "source_to_candidate_mm") for v in samples.get(key, [])):
            problems.append(sid + ": nonzero geometry movement is not exact identity assembly")
        append = proof.get("append_preservation") or {}
        problems += [sid + ": " + p for p in _append_snapshot(append.get("before"), append.get("after"), prior)]
    return problems


def _canon(value):
    return json.loads(json.dumps(value, sort_keys=True))


def _recipe_replay(job, receipt, staging, started) -> list:
    """RECIPE_REPLAY: recomputed from ARTIFACTS, never from the receipt's word.

    For every family the job's bound recipe names, in order: the family ran
    the bound code commit; every bound stage left a job file inside the
    staging whose parameters, minus the family's declared rebinding keys,
    EQUAL the bound parameters; the first family consumed the job's subject
    (the approved source) and every later family's jobs bind the previous
    family's deliverable by path and sha256; each deliverable re-hashes; the
    candidate is the last deliverable; a production stage PASSED and a QA
    stage's outcome is reported. Appearance is not assessed here."""
    problems = []
    operation = job.get("operation_id")
    if not operation:
        problems.append("the job carries no operation_id: a receipt cannot be tied to this launch")
    if not isinstance(receipt, dict) or not receipt:
        return problems + ["the stage supplied no receipt"]
    if receipt.get("operation_id") != operation or not operation:
        problems.append(f"stale receipt: operation_id {receipt.get('operation_id')!r} "
                        f"is not this launch's {operation!r}")
    if receipt.get("action") != job.get("action"):
        problems.append(f"the receipt is for action {receipt.get('action')!r}, not {job.get('action')!r}")
    candidate, bad = _artifact(receipt.get("candidate"), staging, "candidate", started)
    problems += bad
    recipe = ((job.get("acceptance") or {}).get("recipe") or {})
    bound_families = recipe.get("families") or []
    if not bound_families:
        return problems + ["the job binds no recipe families"]
    rr = receipt.get("recipe_replay")
    if not isinstance(rr, dict):
        return problems + ["the receipt carries no recipe_replay block"]
    source_sha = (job.get("construction_source") or {}).get("sha256")
    subject = job.get("subject") if isinstance(job.get("subject"), dict) else {}
    if not subject.get("sha256") or subject.get("sha256") != source_sha:
        problems.append("a recipe replay's subject must be its bound approved source")
    master = rr.get("source_guard") or {}
    if not (master.get("before") == master.get("after") == source_sha):
        problems.append("the approved source was not proved unchanged before and after the replay")
    ran = {f.get("family"): f for f in (rr.get("families") or []) if isinstance(f, dict)}
    previous = None      # (resolved path, sha256) of the previous deliverable
    last = None
    for fam in bound_families:
        name = fam.get("family")
        got = ran.get(name)
        if got is None:
            problems.append(f"bound recipe family {name!r} did not run")
            break
        if str(got.get("code_commit") or "") != str(fam.get("code_commit")):
            problems.append(f"family {name!r} ran code {got.get('code_commit')!r}, the recipe "
                            f"binds {fam.get('code_commit')!r}")
        rebind = set(fam.get("rebinding_keys") or []) | {"stage"}
        by_stage = {s.get("stage"): s for s in (got.get("stages") or []) if isinstance(s, dict)}
        for bs in fam.get("stages") or []:
            sname = bs.get("stage")
            rs = by_stage.get(sname)
            if rs is None:
                problems.append(f"{name}.{sname} did not run")
                continue
            path, bad = _artifact(rs.get("job"), staging, f"{name}.{sname} job", started)
            problems += bad
            if path is None:
                continue
            try:
                stage_job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                problems.append(f"{name}.{sname} job is not readable JSON: {exc}")
                continue
            if stage_job.get("stage") != sname:
                problems.append(f"{name}.{sname} job is for stage {stage_job.get('stage')!r}")
            params = {k: v for k, v in stage_job.items() if k not in rebind}
            if _canon(params) != _canon(bs.get("params") or {}):
                extra = sorted(set(params) ^ set(bs.get("params") or {}))
                changed = sorted(k for k in set(params) & set(bs.get("params") or {})
                                 if _canon(params[k]) != _canon(bs["params"][k]))
                problems.append(f"{name}.{sname} ran parameters that are not the recipe's "
                                f"(added/removed {extra}, changed {changed})")
            if previous is not None:
                in_path = Path(str(stage_job.get("input_blend") or ""))
                if (stage_job.get("input_sha256") != previous[1]
                        or not in_path.is_file() or in_path.resolve() != previous[0]):
                    problems.append(f"{name}.{sname} did not bind the previous family's "
                                    f"deliverable {previous[1][:12]}")
            outcome = rs.get("stage_outcome")
            if bs.get("role") == "production" and outcome != "PASS":
                problems.append(f"production stage {name}.{sname} is {outcome!r}, not PASS")
            if outcome not in ("PASS", "FAIL", "UNMEASURED"):
                problems.append(f"{name}.{sname} reports no outcome")
        deliverable, bad = _artifact(got.get("deliverable"), staging,
                                     f"{name} deliverable", started)
        problems += bad
        if deliverable is not None and Path(deliverable).name != fam.get("deliverable"):
            problems.append(f"family {name!r} delivered {Path(deliverable).name}, the recipe "
                            f"names {fam.get('deliverable')!r}")
        if previous is None and (got.get("input") or {}).get("sha256") != source_sha:
            problems.append(f"the first family {name!r} did not consume the approved source")
        if deliverable is None:
            break
        previous = (Path(deliverable).resolve(), str(got["deliverable"]["sha256"]).lower())
        last = previous
    if last is not None and candidate is not None and Path(candidate).resolve() != last[0]:
        problems.append("the receipt's candidate is not the last family's deliverable")
    return problems


def _target_authoring(job, receipt, staging, started) -> list:
    """TARGET_AUTHORING: the output exists and re-hashes; the bound component
    and its objects, the parent and the governing target are the ones the
    plan bound; every authoring operation is declared with its scope. No
    automatic acceptance: appearance is Gary's, and nothing here reports it."""
    problems = []
    operation = job.get("operation_id")
    if not operation:
        problems.append("the job carries no operation_id: a receipt cannot be tied to this launch")
    if not isinstance(receipt, dict) or not receipt:
        return problems + ["the stage supplied no receipt"]
    if receipt.get("operation_id") != operation or not operation:
        problems.append(f"stale receipt: operation_id {receipt.get('operation_id')!r} "
                        f"is not this launch's {operation!r}")
    if receipt.get("action") != job.get("action"):
        problems.append(f"the receipt is for action {receipt.get('action')!r}, not {job.get('action')!r}")
    _cand, bad = _artifact(receipt.get("candidate"), staging, "candidate", started)
    problems += bad
    ta = receipt.get("target_authoring")
    if not isinstance(ta, dict):
        return problems + ["the receipt carries no target_authoring block"]
    bound = job.get("construction_source") or {}
    comp = ta.get("components") or {}
    if comp.get("sha256") != bound.get("sha256"):
        problems.append("the consumed component %s is not the bound %s"
                        % (str(comp.get("sha256"))[:12], str(bound.get("sha256"))[:12]))
    missing = sorted(set(bound.get("objects") or []) - set(comp.get("objects_used") or []))
    if missing:
        problems.append("bound component objects %s were not used" % missing)
    auth = job.get("appearance_authority") or {}
    if not auth.get("sha256"):
        problems.append("the job binds no appearance authority")
    elif (ta.get("appearance_authority") or {}).get("sha256") != auth.get("sha256"):
        problems.append("the receipt's appearance authority is not the bound target %s"
                        % str(auth.get("sha256"))[:12])
    subject = job.get("subject") if isinstance(job.get("subject"), dict) else {}
    if subject.get("sha256") and (ta.get("parent") or {}).get("sha256") != subject.get("sha256"):
        problems.append("the receipt's parent is not the job's subject")
    ops = ta.get("operations")
    if not isinstance(ops, list) or not ops:
        problems.append("no authoring operation is declared")
    else:
        for k, op in enumerate(ops):
            if not (isinstance(op, dict) and str(op.get("name") or "").strip()
                    and str(op.get("scope") or "").strip()):
                problems.append("operation %d is not declared with a name and a scope" % k)
    return problems
