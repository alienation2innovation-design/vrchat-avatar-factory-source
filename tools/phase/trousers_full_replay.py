"""Complete upstream trousers replay, with no writer gate or mesh/texture files.

Use the s6t_make arguments plus --report PATH. This runs run_t(dry_run=True),
then the real final-candidate detectors against its in-memory sources. Exit zero
means required replay geometry qualifies; it is neither a launch authorization
nor visual, bake, assembly or runtime approval. Failed/incomplete runs exit one.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from tools.phase import budget_ledger as BL
from tools.phase import postfit_replay_acceptance as PRA
from tools.phase import s6t_checks as CK
from tools.phase import s6t_make as MK
from tools.phase import s6t_run as T

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "af-trousers-full-replay/1"
KIND = "FULL_UPSTREAM_REPLAY_NO_GEOMETRY_FILES"
REQUIRED_CODE = tuple(name for name in PRA.CODE_FILES if name.startswith("tools/phase/")) + (
    "tools/phase/trousers_full_replay.py", "tools/phase/s6_profile.py", "tools/phase/garment_support.py",
    "tools/phase/s6_garment_derive.py", "tools/phase/s2_garment_derive.py", "tools/phase/repair_launch_gate.py",
)


def _json(value):
    return json.dumps(value, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def _bind(paths):
    return {name: {"path": str(Path(path).resolve()), "sha256": PRA.sha256_file(path)} for name, path in paths.items()}


def invocation_fingerprint(kw):
    """Bind every run_t input before mutation; output location is not geometry.

    Signature defaults make omitted options explicit. JSON normalizes tuple/list
    representation; unknown arguments and non-finite numbers fail closed.
    """
    bound = inspect.signature(T.run_t).bind(**kw)
    bound.apply_defaults()
    parameters = {key: value for key, value in bound.arguments.items() if key not in ("out", "dry_run", "preflight")}
    def encode(value):
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError("unsupported invocation value: " + type(value).__name__)
    data = json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False, default=encode)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def input_paths(kw, repo_root=None):
    from tools.phase import b2_sheet_profile as SHEET
    repo = Path(repo_root or REPO)
    paths = {"generation": kw["glb"], "body": kw["body_npz"], "body_parts": T.body_parts.__defaults__[0],
             "source_binding": repo / T.S6.BINDING.relative_to(REPO), "allocation": repo / BL.ALLOCATION,
             "sheet_contract": repo / SHEET.CONTRACT}
    sheet = json.loads(Path(paths["sheet_contract"]).read_text(encoding="utf-8"))
    paths["sheet_image"] = repo / sheet["image"]["path"]
    intent = kw.get("intent") or {}
    # The input record path is carried by the real intent-plan receipt block.
    paths["intent"] = repo / intent["path"]
    plan_binding = intent["plan_binding"]
    paths["component_plan"] = repo / plan_binding["component_plan"]
    for name in plan_binding["intent_records"]:
        paths["intent:" + name] = repo / name
    if kw.get("lobes"):
        paths["lobe_seeds"] = kw["lobes"]["seeds"]
    return paths


def code_paths(repo_root=None):
    repo = Path(repo_root or REPO)
    return {p.relative_to(repo).as_posix(): p for p in sorted((repo / "tools/phase").glob("*.py"))}


def authorization_snapshot(repo_root=None):
    """Bind the existing Lead-owned declaration; never open or modify a cycle."""
    from tools.phase import repair_launch_gate as RLG
    repo = Path(repo_root or REPO)
    binding = RLG.binding_for("tools/phase/s6t_run.py", repo)
    if not binding:
        raise ValueError("full replay has no current repair-ledger binding")
    authority = {key: binding[key] for key in ("product", "component", "lineage")}
    authority["binding"] = {"path": RLG.BINDING, "sha256": PRA.sha256_file(repo / RLG.BINDING)}
    disposition = binding["disposition"]["path"]
    authority["disposition"] = {"path": disposition, "sha256": PRA.sha256_file(repo / disposition)}
    return authority


def _topology(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as mesh:
        V, F = mesh["V"].astype(float), mesh["F"]
    _, _, G = T.weld_map(V, F)
    edges = np.sort(np.vstack([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    tri = V[F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    cap = BL.allocation_for("trousers")["delivery_tris"]
    return {"triangles": len(F), "allocation_delivery_tris": cap, "within_allocation": bool(len(F) <= cap),
            "finite": bool(np.isfinite(V).all()), "non_manifold_edges": int((counts > 2).sum()),
            "degenerate_faces": int((area < 1e-12).sum()), "boundary_loop_sizes": sorted(len(x) for x in T.SH.boundary_loops(G))}


def required_gate_values(measurements):
    """The strict gate values of the stage-defined inventory (PRA.REQUIRED) from a measurement record, shared by the full replay's qualification and the local checks (tools/phase/local_checks): True only when the gate flag, the measured
    detail (T2 per side) and the unmeasured inventory all agree; None for an unmeasured gate; False otherwise.  Returns ({gate: True / False / None}, [gates that are not True])."""
    gates = (measurements or {}).get("gates") or {}
    unmeasured = (measurements or {}).get("unmeasured")
    unmeasured = unmeasured if isinstance(unmeasured, list) else []
    failed, strict = [], {}
    for name in PRA.REQUIRED:
        detail = (measurements or {}).get("T4_push" if name == "T4_push_cap" else name) or {}
        passed = PRA._measured_pass(detail)
        if name == "T2_cuff_rings":
            passed = set(detail) == {"L", "R"} and all(PRA._measured_pass(v) and v.get("status") not in ("FAIL", "UNMEASURED") for v in detail.values())
        ok = gates.get(name) is True and passed and detail.get("status") not in ("FAIL", "UNMEASURED") and name not in unmeasured
        if not ok:
            failed.append(name)
        strict[name] = True if ok else (None if (name not in gates or name in unmeasured or detail.get("status") == "UNMEASURED") else False)
    return strict, failed


def assess(report, repo=None):
    """Qualification for the single production attempt of new upstream construction, with no old-prefit claim.  Two parts, kept apart in the result:
      geometry_qualified   every required geometry measurement, binding and topology check passes (the checks below);
      qualified_for_attempt  geometry_qualified AND repair_cycle.stage_status() says QUALIFIED_FOR_ATTEMPT: the COMPLETE required-gate inventory (PRA.REQUIRED) in strict True / False / None form, and the visual review REVIEWED for exactly this
                           candidate's bytes in the registry (tools/phase/visual_review).  A candidate with no review, a review of other bytes or an open serious defect is not qualified, whatever the numbers.
    `repo` selects the registry checkout (default: this one)."""
    from tools.phase import repair_cycle as RC
    problems = []
    if report.get("schema") != SCHEMA or report.get("replay_completed") is not True:
        problems.append("full upstream replay incomplete")
    if report.get("bindings_unchanged") is not True or not report.get("inputs") or not report.get("code"):
        problems.append("input/code binding missing or changed during replay")
    measurements = report.get("measurements") or {}
    gates = measurements.get("gates") or {}
    unmeasured = measurements.get("unmeasured")
    if not isinstance(unmeasured, list):
        problems.append("unmeasured inventory missing")
        unmeasured = []
    strict, failed = required_gate_values(measurements)
    if failed:
        problems.append("required geometry measurements failed or missing: " + ", ".join(failed))
    if set(gates) - set(PRA.REQUIRED) - set(PRA.LATER_STAGE):
        problems.append("unclassified geometry gates")
    if (measurements.get("intent_binding") or {}).get("status") != "BOUND":
        problems.append("measurement intent is not bound")
    receipt = report.get("receipt") or {}
    digest = report.get("candidate_in_memory_sha256")
    measured = measurements.get("candidate") or {}
    if (not PRA.is_hex(digest) or digest != receipt.get("npz_sha256") or digest != measured.get("npz_sha256")
            or measured.get("derivation_sha256") != report.get("receipt_sha256")
            or (measurements.get("T5_fidelity", {}).get("candidate") or {}).get("sha256") != digest):
        problems.append("final candidate/receipt measurement binding missing or inconsistent")
    stages = receipt.get("deformation_integrity") or []
    if (not {"profile", "source-fit", "post-fit"}.issubset({row.get("stage") for row in stages})
            or any(row.get("pass") is not True for row in stages)):
        problems.append("complete stage integrity checks missing or failed")
    steps = ((receipt.get("fit") or {}).get("displacement") or {}).get("steps") or []
    if not steps or any((row.get("integrity") or {}).get("pass") is not True for row in steps):
        problems.append("post-fit operation integrity missing or failed")
    topo = report.get("topology") or {}
    tris, cap = topo.get("triangles"), topo.get("allocation_delivery_tris")
    if (topo.get("finite") is not True or topo.get("within_allocation") is not True or topo.get("non_manifold_edges") != 0
            or topo.get("degenerate_faces") != 0 or type(tris) is not int or type(cap) is not int or not 0 < tris <= cap):
        problems.append("final topology or allocation failed or missing")
    geometry_ok = not problems
    status = None
    if PRA.is_hex(digest):
        try:
            status = RC.stage_status("replay", strict, digest, inventory=PRA.REQUIRED, later_stage=PRA.LATER_STAGE, repo=repo, lineage=CK.VISUAL_LINEAGE, component="trousers")
        except RC.RepairCycleError as exc:
            problems.append("stage status refused: " + str(exc))
        else:
            if status["overall"] != "QUALIFIED_FOR_ATTEMPT" and geometry_ok:
                problems.append("stage status %s: %s" % (status["overall"], "; ".join(status["visual_problems"]) or "numeric readiness " + status["numeric_readiness"]))
    else:
        problems.append("no candidate digest: the visual review cannot be bound")
    return {"qualified_for_attempt": bool(geometry_ok and status is not None and status["overall"] == "QUALIFIED_FOR_ATTEMPT" and not problems), "geometry_qualified": geometry_ok,
            "problems": problems, "failed_required_gates": failed, "stage_status": status, "later_stage_gates": {key: gates.get(key) for key in PRA.LATER_STAGE}}


def recorded_problems(event, binding, repo_root, *, invocation_sha256=None, require_invocation=False):
    """Check pinned evidence against current inputs, implementation and disposition.

    Read-only status checks evidence. A launch also requires the fingerprint that
    run_t computes from its actual inputs before mutating them.
    """
    repo = Path(repo_root)
    subject = PRA._dict(event.get("subject"))
    problems = PRA._file_problems(repo, subject, "replay evidence")
    if problems:
        return problems
    path = Path(subject["path"])
    try:
        report = json.loads((path if path.is_absolute() else repo / path).read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            return ["replay evidence is not a JSON object"]
        problems += assess(report, repo)["problems"]  # Ignore the saved qualification summary; the visual review is read from THIS checkout's registry for the report's candidate bytes.
        if report.get("kind") != KIND:
            problems.append("full replay execution kind missing")
        authority = PRA._dict(report.get("authorization"))
        if any(authority.get(key) != binding.get(key) for key in ("product", "component", "lineage")):
            problems.append("replay belongs to a different product, component or lineage")
        from tools.phase import repair_launch_gate as RLG
        for key, expected in (("binding", RLG.BINDING), ("disposition", binding["disposition"]["path"])):
            ref = PRA._dict(authority.get(key))
            if ref.get("path") != expected:
                problems.append("replay does not bind the current " + key)
            problems += PRA._file_problems(repo, {"path": expected, "sha256": ref.get("sha256")}, "replay " + key)
        disposition = json.loads((repo / binding["disposition"]["path"]).read_text(encoding="utf-8"))
        if disposition.get("replay_schema") != SCHEMA:
            problems.append("current disposition does not declare the full replay schema")
        if any(disposition.get(key) != binding.get(key) for key in ("product", "component", "lineage")):
            problems.append("current disposition identity differs from the binding")

        kw = PRA._dict(report.get("parameters"))
        saved_invocation = report.get("invocation_sha256")
        if not PRA.is_hex(saved_invocation) or invocation_fingerprint(kw) != saved_invocation:
            problems.append("replay invocation digest missing or inconsistent with its parameters")
        if require_invocation and (not PRA.is_hex(invocation_sha256) or invocation_sha256 != saved_invocation):
            problems.append("writer invocation is missing or differs from the qualifying full replay")
        if kw.get("piece") != "trousers" or not PRA._dict(kw.get("hybrid")).get("source_fit"):
            problems.append("full replay production parameters missing")
        inputs = PRA._dict(report.get("inputs"))
        expected_inputs = input_paths(kw, repo)
        for name in sorted(set(expected_inputs) | set(inputs)):
            ref = PRA._dict(inputs.get(name))
            expected = expected_inputs.get(name)
            if expected is None or not isinstance(ref.get("path"), str) or Path(ref["path"]).resolve() != Path(expected).resolve():
                problems.append("replay input path missing or inconsistent: " + name)
            problems += PRA._file_problems(repo, ref, "replay input " + name)
        code = PRA._dict(report.get("code"))
        expected_code = set(code_paths(repo)) | set(REQUIRED_CODE)
        if not isinstance(report.get("git_head"), str) or not report["git_head"]:
            problems.append("replay code version missing")
        for name in sorted(expected_code | set(code)):
            if name not in expected_code:
                problems.append("unexpected replay code entry: " + name)
            # Always inspect this checkout's implementation, never an old path from the report.
            problems += PRA._file_problems(repo, {"path": name, "sha256": PRA._dict(code.get(name)).get("sha256")}, "replay code " + name)

        receipt = PRA._dict(report.get("receipt"))
        if hashlib.sha256(_json(receipt).encode("utf-8")).hexdigest() != report.get("receipt_sha256"):
            problems.append("replay receipt digest differs from the measured receipt")
        measured = PRA._dict(PRA._dict(report.get("measurements")).get("candidate"))
        if receipt.get("piece") != "trousers" or measured.get("piece") != "trousers":
            problems.append("replay receipt and measurements do not identify trousers")
        generation = PRA._dict(inputs.get("generation"))
        if receipt.get("source_sha256") != generation.get("sha256") or Path(receipt.get("source_path", "")).resolve() != Path(generation.get("path", "")).resolve():
            problems.append("replay receipt generation does not match the input")
        for key, param in (("generation", "glb"), ("body", "body_npz")):
            if Path(kw.get(param, "")).resolve() != Path(PRA._dict(inputs.get(key)).get("path", "")).resolve():
                problems.append("replay parameter does not match " + key)
        intent = PRA._dict(receipt.get("intent"))
        if kw.get("intent") != intent or intent.get("sha256") != PRA._dict(inputs.get("intent")).get("sha256"):
            problems.append("replay receipt intent does not match the parameters and input")
        plan = PRA._dict(intent.get("plan_binding"))
        if plan.get("component_plan_sha256") != PRA._dict(inputs.get("component_plan")).get("sha256"):
            problems.append("replay component-plan digest does not match the input")
        landmarks = PRA._dict(PRA._dict(report.get("measurements")).get("landmarks"))
        if not all(type(landmarks.get(key)) in (int, float) and np.isfinite(landmarks[key]) for key in ("z_cuff", "z_crotch", "leg")):
            problems.append("measured body landmarks missing or invalid")
        else:
            from tools.phase import intent_plan as IP
            current = IP.verify_receipt_intent(receipt, lm=landmarks, repo_root=repo)
            if current.get("status") != "BOUND":
                problems.append("current intent does not bind the replay receipt: " + "; ".join(current.get("reasons", [])))
            else:
                for key, ref in (("generation", current["intent"]["authority"]["source"]), ("body", current["intent"]["identity"]["body"])):
                    got = PRA._dict(inputs.get(key))
                    if got.get("sha256") != ref.get("sha256") or Path(got.get("path", "")).resolve() != Path(ref.get("path", "")).resolve():
                        problems.append("replay " + key + " is not the current intent's input")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        problems.append("invalid or incomplete full replay evidence: " + str(exc))
    return problems


def code_digest(repo_root=None):
    """One digest of the implementation a replay binds (every file of code_paths): a local step recorded for other code does not vouch for this replay."""
    paths = code_paths(repo_root)
    return hashlib.sha256(_json({name: PRA.sha256_file(Path(p)) for name, p in sorted(paths.items())}).encode("utf-8")).hexdigest()


def local_evidence_problems(kw, repo_root=None):
    """Why this invocation may not be spent as a full replay yet ([] = it may): a full replay VERIFIES a candidate whose complete gate inventory (T12 included) was already measured locally, accepted by the repair loop's decision and recorded for exactly
    this invocation and code (tools/phase/repair_step).  Called by the CLI and by replay_and_keep before any geometry runs."""
    from tools.phase import repair_step as RS
    return RS.replay_readiness("trousers", invocation_fingerprint(kw), code_digest(repo_root), repo_root, product="lord-z", lineage="lord-z/base-v1/clothing-ready/ship")


def replay(kw):
    """Read inputs, run the whole writer in memory, then measure its exact bytes."""
    report = {"schema": SCHEMA, "kind": KIND, "replay_completed": False,
              "parameters": json.loads(_json(kw)), "execution": "s6t_run.run_t(dry_run=True); no writer gate, no geometry or texture output"}
    try:
        if not kw.get("intent") or not (kw.get("hybrid") or {}).get("source_fit"):
            raise ValueError("full replay requires bound intent and the source-fit stage")
        report["invocation_sha256"] = invocation_fingerprint(kw)
        paths = input_paths(kw)
        implementations = code_paths()
        report["authorization"] = authorization_snapshot()
        report["inputs"], report["code"] = _bind(paths), _bind(implementations)
        report["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        result = T.run_t(**kw, dry_run=True)
        receipt, artifacts = result["receipt"], result["artifacts"]
        data = artifacts["trousers.npz"]
        receipt_bytes = _json(receipt).encode("utf-8")
        report.update(receipt=receipt, receipt_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
                      candidate_in_memory_sha256=hashlib.sha256(data).hexdigest(),
                      artifact_hashes={name: hashlib.sha256(blob).hexdigest() for name, blob in artifacts.items()})
        report["measurements"] = CK.evaluate(Path(kw["out"]), receipt, data, derivation_bytes=receipt_bytes,
                                             in_memory_sources=artifacts, body_npz=kw["body_npz"])
        report["topology"] = _topology(data)
        report["bindings_unchanged"] = (report["inputs"] == _bind(paths) and report["code"] == _bind(implementations)
                                         and report["authorization"] == authorization_snapshot())
        report["replay_completed"] = True
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if hasattr(exc, "report"):
            report["error"]["detail"] = exc.report
    report["qualification"] = assess(report)
    return report


def main(argv=None):
    parser = MK.make_parser()
    parser.description = __doc__
    parser.add_argument("--report", required=True, help="fresh JSON report path; existing reports are never overwritten")
    args = parser.parse_args(argv)
    target = Path(args.report)
    if target.exists():
        parser.error("report already exists; choose a fresh report path")
    try:
        if args.finish_from_prefit or args.preflight or args.stop_after_source or args.stop_after_hv:
            raise ValueError("full replay refuses saved-prefit and partial-stage modes")
        kw = MK.build_run_args(args)
        refused = local_evidence_problems(kw)
        if refused:
            raise ValueError("full replay refused, no complete local check accepted for this invocation and code: " + "; ".join(refused))
        report = replay(kw)
    except (Exception, MK.IntentConflict) as exc:
        report = {"schema": SCHEMA, "replay_completed": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
        report["qualification"] = assess(report)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(_json(report) + "\n")
    print(_json({"report": str(target), "replay_completed": report["replay_completed"], "qualification": report["qualification"]}))
    return 0 if report["qualification"]["qualified_for_attempt"] else 1


if __name__ == "__main__":
    sys.exit(main())
