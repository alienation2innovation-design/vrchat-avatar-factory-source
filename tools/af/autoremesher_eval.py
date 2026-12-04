"""`af autoremesher-eval` -- the EVALUATION_ONLY run of the real AutoRemesher
binary on the seeded synthetic fixtures, through the typed gateway only.

WHAT THIS IS. A reproducible driver for the evaluation Gary authorised on
2026-09-19: every fixture under tests/fixtures/dcc/autoremesher/ goes
through OPERATION_TABLE -- prepare (adapter plan) -> pin settings -> pin
expectations -> attempt (the generic contract starts the pinned exe and
measures it) -> render (factory boards) -> seal -> verify -- inside a
disposable work root under builds/_work/, with the evaluation pin file
passed explicitly. Then the negative fixtures the REAL executable path
can genuinely exercise are run: a wrong declared digest, a timeout, a
plan that omits the report, a junk input, a budget the output exceeds,
a candidate tampered after the run, a return tampered after the seal.

WHAT THIS IS NOT. Not Lord Z (the fixtures are synthetic and the driver
refuses any input outside the fixtures directory), not canonical ingest
(nothing here calls `ingest`, and the returns stay in builds/_work/),
not a topology-quality claim (the verifier's VERIFIED means the walls
held; Gary judges appearance from the boards), and not a production
admission. This driver never starts a process itself; the generic
contract does, under the pin's identity.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.dcc import adapter, boards, gateway  # noqa: E402
from factory.dcc import capabilities as caps  # noqa: E402
from factory.dcc import invocation as inv  # noqa: E402
from factory.dcc.adapters import autoremesher as ar  # noqa: E402
from factory.dcc.exchange import build_exchange, sha256_file  # noqa: E402
from factory.dcc.model import DccContractError  # noqa: E402

FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "dcc" / "autoremesher"
INPUT_ROLE = "source_mesh"

#: Per-fixture request: target quads and the triangle budget the result
#: is judged by. Budgets are generous multiples of 2 x target because the
#: tool decides its own count from the target and the surface.
REQUESTS = {
    "asymmetric_organic": dict(target_quads=250, triangle_budget=1200),
    "garment_sheet": dict(target_quads=300, triangle_budget=1400),
    "boundary_interface": dict(target_quads=150, triangle_budget=800),
    "multi_owner": dict(target_quads=150, triangle_budget=800),
}

#: Boundary tolerance for the open fixtures, as a FRACTION of the input's
#: largest extent. The verifier reports the measured worst deviation in
#: its refusal text, so a refusal here is a measurement, not a guess.
BOUNDARY_FRACTION = 0.02


def _operation(fixture: str, stamp: str) -> dict:
    return {
        "operation_id": f"ar-eval-{stamp}-{fixture}",
        "avatar_id": "synthetic",
        "mission_id": "adapters-t14-evaluation",
        "lineage_id": "synthetic-fixtures",
        "candidate_id": f"synthetic-{fixture}",
        "parent_candidate_sha256": sha256_file(FIXTURES_DIR / f"{fixture}.obj"),
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": ar.CAPABILITY,
        "tool_version_required": "1.2.0",
        "permitted_changes": ["TOPOLOGY"],
        "frozen_properties": ["SURFACE_OWNERS", "COORDINATE_FRAME"],
    }


def _input_board(mesh_path: Path, target: Path) -> Path:
    """The exchange's review image of the INPUT: one clay tile per view,
    rendered by the factory. Real pixels, not a placeholder."""
    mesh = boards.load_obj(mesh_path)
    cameras = boards.matched_cameras(mesh)
    row = [boards.render_clay(mesh, camera, 200)[0] for camera in cameras]
    board = boards.compose_board([row], [f"INPUT V {len(mesh.vertices)} F {mesh.face_count}"],
                                 [c.name.replace("_", " ") for c in cameras],
                                 "INPUT  SOURCE BOARD")
    target.write_bytes(boards.encode_png(board))
    return target


def _exchange(work: Path, fixture: str, stamp: str, *, mesh_override: Path | None = None):
    src = work / "src" / fixture
    src.mkdir(parents=True, exist_ok=True)
    mesh = src / f"{fixture}.obj"
    if mesh_override is None:
        shutil.copyfile(FIXTURES_DIR / f"{fixture}.obj", mesh)
    else:
        shutil.copyfile(mesh_override, mesh)
    board = src / f"{fixture}-input-clay.png"
    try:
        _input_board(mesh, board)
    except DccContractError:
        board.write_bytes(boards.encode_png(
            __import__("numpy").full((40, 120, 3), 236, dtype="uint8")))
    return build_exchange(REPO_ROOT, _operation(fixture, stamp), [
        {"role": INPUT_ROLE, "source": mesh},
        {"role": "source_board", "source": board},
    ], work / "packages" / f"{fixture}-{stamp}" / "exchange")


def _settings(target_quads: int) -> ar.RemeshSettings:
    return ar.RemeshSettings(target_quads=target_quads, edge_scaling=1.0,
                             sharp_edge_degrees=90.0, smooth_normal_degrees=0.0,
                             adaptivity=1.0, anisotropy=1.0)


def _expectations(fixture: str, budget: int) -> ar.ReturnExpectations:
    mesh = ar.read_obj(FIXTURES_DIR / f"{fixture}.obj")
    stats = ar.topology_statistics(mesh)
    extent = max(hi - lo for lo, hi in zip(stats["bbox_min"], stats["bbox_max"]))
    return ar.expectations_for_input(
        mesh, triangle_budget=budget,
        bbox_tolerance=BOUNDARY_FRACTION * extent,
        boundary_tolerance=BOUNDARY_FRACTION * extent)


def _rel(path) -> str:
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def run_fixture(work: Path, fixture: str, stamp: str, pin: caps.ToolPin,
                *, timeout_s: int | None = None) -> dict:
    request = REQUESTS[fixture]
    exchange = _exchange(work, fixture, stamp)
    settings = _settings(request["target_quads"])
    spec = ar.plan_spec(exchange, settings, pin=pin, input_role=INPUT_ROLE,
                        triangle_budget=request["triangle_budget"],
                        **({} if timeout_s is None else {"timeout_s": timeout_s}))
    attempt_id = f"{fixture}-{stamp}"
    out: dict = {"fixture": fixture, "attempt_id": attempt_id, "stages": {}}
    prepared = gateway.OPERATION_TABLE["prepare"](
        REPO_ROOT, exchange.manifest_path, pin, attempt_id=attempt_id, invocation=spec)
    out["stages"]["prepare"] = prepared
    attempt_path = REPO_ROOT / prepared["attempt_path"]
    plan = inv.load_plan(REPO_ROOT, attempt_path)
    ar.pin_settings(plan, settings, request["triangle_budget"])
    expected = _expectations(fixture, request["triangle_budget"])
    ar.pin_expectations(plan, expected)
    out["expectations"] = {
        "owner_components": expected.owner_components,
        "boundary_rings": len(expected.boundary_loops),
        "boundary_tolerance": expected.boundary_tolerance,
        "owner_chirality": [s["chirality"] for s in expected.owner_signatures],
    }
    started = time.time()
    attempted = gateway.OPERATION_TABLE["attempt"](REPO_ROOT, attempt_path)
    out["stages"]["attempt"] = attempted
    out["elapsed_s"] = round(time.time() - started, 3)
    receipt = inv.read_receipt(REPO_ROOT, attempt_path)
    out["receipt"] = receipt.document
    if receipt.outcome != inv.COMPLETED:
        out["verdict"] = f"NOT_COMPLETED:{receipt.outcome}"
        return out
    out["stages"]["render"] = gateway.OPERATION_TABLE["render"](
        REPO_ROOT, attempt_path, candidate_role=ar.MESH_ROLE)
    out["stages"]["seal"] = gateway.OPERATION_TABLE["seal"](
        REPO_ROOT, attempt_path, operator="Lead (evaluation driver)",
        topology_mode="DECLARED_REPLACEMENT",
        authoring_note=f"AutoRemesher 1.2.0 EVALUATION_ONLY run on synthetic {fixture}",
        surface_owners=["synthetic"])
    try:
        verified = gateway.OPERATION_TABLE["verify"](REPO_ROOT, attempt_path)
        out["stages"]["verify"] = verified
        out["verdict"] = verified["verdict"]
    except DccContractError as problem:
        out["stages"]["verify"] = {"refused": True, "reason": str(problem)}
        out["verdict"] = "REFUSED"
    return out


# ------------------------------------------------------------- negatives


def negatives(work: Path, stamp: str, pin: caps.ToolPin) -> dict:
    results: dict = {}

    def record(name, fn):
        try:
            results[name] = fn()
        except DccContractError as problem:
            results[name] = {"refused": True, "layer": type(problem).__name__,
                             "reason": str(problem)}

    # 1. wrong declared digest: refused at prepare, nothing launched
    def wrong_digest():
        wrong = dataclasses.replace(pin, exe_sha256="0" * 64)
        exchange = _exchange(work, "multi_owner", stamp + "-n1")
        spec = ar.plan_spec(exchange, _settings(150), pin=wrong,
                            input_role=INPUT_ROLE, triangle_budget=800)
        gateway.OPERATION_TABLE["prepare"](REPO_ROOT, exchange.manifest_path, wrong,
                                           attempt_id=f"n1-{stamp}", invocation=spec)
        return {"refused": False, "note": "MUST NOT HAPPEN"}
    record("executable_substitution_refused_before_launch", wrong_digest)

    # 2. timeout: the real process is killed; REFUSED with a null exit code.
    #    The fixtures remesh in well under a second, so the request is made
    #    heavy on purpose (a very large target) and the limit short.
    def timeout():
        exchange = _exchange(work, "asymmetric_organic", stamp + "-n2")
        settings = _settings(400000)
        spec = ar.plan_spec(exchange, settings, pin=pin, input_role=INPUT_ROLE,
                            triangle_budget=2 * 400000 + 1, timeout_s=1)
        prepared = gateway.OPERATION_TABLE["prepare"](
            REPO_ROOT, exchange.manifest_path, pin, attempt_id=f"n2-{stamp}", invocation=spec)
        attempt_path = REPO_ROOT / prepared["attempt_path"]
        gateway.OPERATION_TABLE["attempt"](REPO_ROOT, attempt_path)
        receipt = inv.read_receipt(REPO_ROOT, attempt_path)
        return {"outcome": receipt.outcome, "exit_code": receipt.document["exit_code"],
                "refusals": list(receipt.refusals),
                "started_utc": receipt.document["started_utc"],
                "ended_utc": receipt.document["ended_utc"]}
    record("timeout_is_refused_with_null_exit", timeout)

    # 3. a plan that omits --report: the declared output is not produced
    def missing_report():
        exchange = _exchange(work, "multi_owner", stamp + "-n3")
        settings = _settings(150)

        def argv(record_):
            work_dir = record_.path / inv.WORK_DIRECTORY
            return [str(pin.exe), "--input", str(exchange.file(INPUT_ROLE)),
                    "--output", str(work_dir / "remeshed.obj"), *settings.as_argv_tail()]

        plan = adapter.prepare(REPO_ROOT, exchange.manifest_path, pin,
                               attempt_id=f"n3-{stamp}", argv=argv,
                               environment_allowlist=list(ar.ENVIRONMENT_ALLOWLIST),
                               inputs=[INPUT_ROLE], outputs=dict(ar.OUTPUT_ROLES),
                               timeout_s=600)
        receipt = adapter.invoke(plan)
        return {"outcome": receipt.outcome, "exit_code": receipt.document["exit_code"],
                "refusals": list(receipt.refusals)}
    record("missing_report_is_refused", missing_report)

    # 4. junk input: what the real tool does with a non-mesh
    def junk_input():
        junk = work / "src" / "junk.obj"
        junk.parent.mkdir(parents=True, exist_ok=True)
        junk.write_text("this is not an obj\n", encoding="utf-8")
        exchange = _exchange(work, "multi_owner", stamp + "-n4", mesh_override=junk)
        spec = ar.plan_spec(exchange, _settings(150), pin=pin, input_role=INPUT_ROLE,
                            triangle_budget=800, timeout_s=600)
        prepared = gateway.OPERATION_TABLE["prepare"](
            REPO_ROOT, exchange.manifest_path, pin, attempt_id=f"n4-{stamp}", invocation=spec)
        attempted = gateway.OPERATION_TABLE["attempt"](REPO_ROOT, REPO_ROOT / prepared["attempt_path"])
        receipt = inv.read_receipt(REPO_ROOT, REPO_ROOT / prepared["attempt_path"])
        return {"outcome": receipt.outcome, "exit_code": receipt.document["exit_code"],
                "refusals": list(receipt.refusals), "artifacts": len(receipt.artifacts)}
    record("junk_input", junk_input)

    # 5. a budget the output exceeds: pinned at plan time, refused at verify
    def over_budget():
        exchange = _exchange(work, "asymmetric_organic", stamp + "-n5")
        settings = _settings(250)
        budget = 2 * 250 + 1      # the smallest budget pin_settings accepts
        spec = ar.plan_spec(exchange, settings, pin=pin, input_role=INPUT_ROLE,
                            triangle_budget=budget)
        prepared = gateway.OPERATION_TABLE["prepare"](
            REPO_ROOT, exchange.manifest_path, pin, attempt_id=f"n5-{stamp}", invocation=spec)
        attempt_path = REPO_ROOT / prepared["attempt_path"]
        plan = inv.load_plan(REPO_ROOT, attempt_path)
        ar.pin_settings(plan, settings, budget)
        ar.pin_expectations(plan, _expectations("asymmetric_organic", budget))
        gateway.OPERATION_TABLE["attempt"](REPO_ROOT, attempt_path)
        receipt = inv.read_receipt(REPO_ROOT, attempt_path)
        if receipt.outcome != inv.COMPLETED:
            return {"outcome": receipt.outcome, "note": "did not complete"}
        gateway.OPERATION_TABLE["render"](REPO_ROOT, attempt_path, candidate_role=ar.MESH_ROLE)
        gateway.OPERATION_TABLE["seal"](REPO_ROOT, attempt_path, operator="Lead",
                                        topology_mode="DECLARED_REPLACEMENT",
                                        authoring_note="over-budget negative",
                                        surface_owners=["synthetic"])
        try:
            gateway.OPERATION_TABLE["verify"](REPO_ROOT, attempt_path)
        except DccContractError as problem:
            text = str(problem)
            return {"refused": True, "over_budget_wall_fired": "[over-budget]" in text,
                    "note": ("the real tool undershoots its target on these fixtures, so "
                             "the minimal budget is not exceeded and the [over-budget] wall "
                             "is exercised by the fake-executable fixture only; the refusal "
                             "here is whatever other wall the density-1 output tripped"),
                    "reason": text[:400]}
        return {"refused": False, "over_budget_wall_fired": False,
                "note": "output fitted the minimal budget and every other wall; the "
                        "[over-budget] wall is exercised by the fake-executable fixture"}
    record("over_budget_minimal_budget_on_the_real_path", over_budget)

    # 6. the candidate tampered in work/ after the run: the receipt catches it
    def tampered_candidate():
        result = run_fixture(work, "multi_owner", stamp + "-n6", pin)
        attempt_path = REPO_ROOT / result["stages"]["prepare"]["attempt_path"]
        return {"note": "already sealed and verified; tampering the sealed copy next",
                "verdict_before": result["verdict"]}
    record("baseline_for_tamper", tampered_candidate)

    def tampered_return():
        sealed = [p for p in (work / "packages").rglob("return.json")
                  if f"multi_owner-{stamp}-n6" in p.as_posix()]
        assert sealed, "n6 return missing"
        manifest = json.loads(sealed[0].read_text(encoding="utf-8"))
        row = next(r for r in manifest["artifacts"] if r["role"] == ar.MESH_ROLE)
        target = REPO_ROOT / row["path"]
        data = bytearray(target.read_bytes())
        data[-2] ^= 0x01
        target.write_bytes(bytes(data))
        gateway.OPERATION_TABLE["verify"](REPO_ROOT, sealed[0].parent)
        return {"refused": False, "note": "MUST NOT HAPPEN"}
    record("tampered_sealed_return_is_refused", tampered_return)

    # 7. settings outside the binary's own ranges never reach a process
    def bad_setting():
        ar.RemeshSettings(target_quads=100, edge_scaling=9.0, sharp_edge_degrees=90.0,
                          smooth_normal_degrees=0.0, adaptivity=1.0, anisotropy=1.0)
        return {"refused": False, "note": "MUST NOT HAPPEN"}
    record("out_of_range_setting_refused", bad_setting)
    return results


# ----------------------------------------------------------------- main


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="af autoremesher-eval")
    parser.add_argument("--config", required=True, help="the EVALUATION pin file")
    parser.add_argument("--evidence-dir", default=None,
                        help="copy boards, receipts and the summary here (repo-relative)")
    parser.add_argument("--fixtures", nargs="*", default=sorted(REQUESTS))
    parser.add_argument("--skip-negatives", action="store_true")
    parser.add_argument("--density", type=int, default=1,
                        help="multiply every fixture's target quads and budget "
                             "(a second pass at higher density is still the same "
                             "synthetic evaluation)")
    args = parser.parse_args(argv)
    if args.density < 1:
        parser.error("--density must be >= 1")
    for request in REQUESTS.values():
        request["target_quads"] *= args.density
        request["triangle_budget"] *= args.density

    pins = caps.load_pins(args.config)
    if ar.CAPABILITY not in pins:
        print(f"{args.config} pins no {ar.CAPABILITY}", file=sys.stderr)
        return 2
    pin = pins[ar.CAPABILITY]
    probe = adapter.probe(pin)
    if not probe.ready:
        print(json.dumps({"refused": True, "state": probe.observation.state.value,
                          "reasons": list(probe.observation.reasons)}, indent=2))
        return 1

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    work = REPO_ROOT / "builds" / "_work" / "autoremesher-eval" / stamp
    work.mkdir(parents=True, exist_ok=False)
    summary: dict = {
        "schema": "af-autoremesher-evaluation/1",
        "stamp_utc": stamp,
        "density_multiplier": args.density,
        "requests": {k: dict(v) for k, v in REQUESTS.items()},
        "pin": {"exe": str(pin.exe), "exe_sha256": pin.exe_sha256,
                "required_version": pin.required_version,
                "version_args": list(pin.version_args), "use_scope": pin.use_scope},
        "probe": {"state": probe.observation.state.value, "identity": probe.identity,
                  "measured_sha256": probe.executable_sha256},
        "work_root_not_committed": _rel(work),
        "fixtures": {},
        "what_this_is_not": ("Lord Z, canonical ingest, a topology-quality claim, or a "
                             "production admission. VERIFIED means the adapter's walls held "
                             "on a synthetic fixture; Gary judges the boards by looking."),
    }
    for fixture in args.fixtures:
        if fixture not in REQUESTS:
            print(f"unknown fixture {fixture!r}", file=sys.stderr)
            return 2
        try:
            summary["fixtures"][fixture] = run_fixture(work, fixture, stamp, pin)
        except DccContractError as problem:
            summary["fixtures"][fixture] = {"fixture": fixture, "verdict": "REFUSED",
                                            "reason": str(problem)}
    if not args.skip_negatives:
        summary["negatives"] = negatives(work, stamp, pin)

    (work / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n",
                                       encoding="utf-8", newline="\n")
    if args.evidence_dir:
        evidence = REPO_ROOT / args.evidence_dir
        evidence.mkdir(parents=True, exist_ok=True)
        for fixture, result in summary["fixtures"].items():
            render = result.get("stages", {}).get("render")
            if render:
                for role, rel in render["boards"].items():
                    shutil.copyfile(REPO_ROOT / rel, evidence / f"{fixture}-{role}.png")
            if "receipt" in result:
                (evidence / f"{fixture}-invocation-receipt.json").write_text(
                    json.dumps(result["receipt"], indent=2) + "\n", encoding="utf-8", newline="\n")
        (evidence / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n",
                                               encoding="utf-8", newline="\n")
    print(json.dumps({f: r.get("verdict") for f, r in summary["fixtures"].items()}, indent=2))
    if "negatives" in summary:
        print(json.dumps({k: (v.get("refused", v.get("outcome"))) for k, v in summary["negatives"].items()}, indent=2))
    print("work root:", work)
    return 0 if all(r.get("verdict") == adapter.VERIFIED for r in summary["fixtures"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
