"""`af gltfpack-eval` -- the EVALUATION_ONLY campaign of the real gltfpack
binary on the seeded synthetic fixtures, through the typed gateway only,
driven by an IMMUTABLE preflight manifest.

WHAT THIS IS. The one synthetic-fixture campaign Gary authorised on
2026-09-20 (docs/r14/MESHOPTIMIZER-EVALUATION.md section 7). The
preflight manifest was written BEFORE the first execution and its sha256
is checked here; every -si/-se pair, every enabled and prohibited switch
and every fixture come from it, so nothing is tuned after a result is
seen. Each fixture goes prepare (adapter plan) -> pin settings -> pin
expectations (protection map + scene inventory, from the input) ->
attempt (the generic contract starts the pinned exe and measures it
before and after) -> render (factory boards) -> seal -> verify (generic
first, then the protection walls, then the scene-inventory walls). Then
the negatives the REAL executable path can produce.

WHAT THIS IS NOT. Not Lord Z, not a user asset, not a canonical
candidate, not a build, not publishing, not redistribution, not a native
CLI, not quantisation, not permissive mode, not production. A refused
output is a successful gate, not a successful optimisation. Visible
silhouette or form damage is a board judgement, recorded separately.
This driver never starts a process itself; the generic contract does,
under the pin's identity, and the version probe runs the pin's own
`-v`.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.dcc import adapter, boards, gateway  # noqa: E402
from factory.dcc import capabilities as caps  # noqa: E402
from factory.dcc import invocation as inv  # noqa: E402
from factory.dcc.adapters import meshoptimizer as me  # noqa: E402
from factory.dcc.exchange import build_exchange, sha256_file  # noqa: E402
from factory.dcc.model import DccContractError  # noqa: E402

INPUT_ROLE = "source_mesh"
FORBIDDEN_ROOTS = ("builds/", "candidates/", "assets/", "lord", "Lord")


def _runner(argv):
    """The version probe: the pin's own `-v`, both streams captured."""
    return subprocess.run(list(argv), capture_output=True, text=True, timeout=60, shell=False)


def _load_manifest(path: Path) -> dict:
    text = path.read_bytes()
    digest = hashlib.sha256(text).hexdigest()
    recorded = path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
    if digest != recorded:
        raise SystemExit(f"preflight manifest {path} hashes to {digest}, recorded {recorded}; "
                         f"the manifest was edited after it was sealed -- STOP")
    manifest = json.loads(text.decode("utf-8"))
    if manifest.get("schema") != "af-gltfpack-eval-preflight/1":
        raise SystemExit("not a preflight manifest")
    return manifest


def _settings(fixture: dict) -> me.SimplifySettings:
    return me.SimplifySettings(ratio=float(fixture["si"]), error=float(fixture["se"]))


def _check_argv_against_manifest(argv, manifest: dict) -> None:
    tail = [a for a in argv[1:]]
    for flag in manifest["settings"]["prohibited"]:
        if flag in tail:
            raise SystemExit(f"prohibited switch {flag} in argv -- STOP")
    for flag in manifest["settings"]["enabled"]:
        if flag not in tail:
            raise SystemExit(f"required switch {flag} missing from argv -- STOP")


def _input_board(mesh_path: Path, target: Path) -> None:
    mesh = boards.load_mesh(mesh_path)
    cameras = boards.matched_cameras(mesh)
    row = [boards.render_clay(mesh, camera, 200)[0] for camera in cameras]
    board = boards.compose_board([row], [f"INPUT V {len(mesh.vertices)} F {mesh.face_count}"],
                                 [c.name.replace("_", " ") for c in cameras], "INPUT  SOURCE BOARD")
    target.write_bytes(boards.encode_png(board))


def _operation(name: str, stamp: str, source: Path) -> dict:
    return {
        "operation_id": f"gp-eval-{stamp}-{name}",
        "avatar_id": "synthetic", "mission_id": "adapters-t15-evaluation",
        "lineage_id": "synthetic-fixtures", "candidate_id": f"synthetic-{name}",
        "parent_candidate_sha256": sha256_file(source),
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED", "units": "METERS",
        "tool_capability": me.CAPABILITY, "tool_version_required": "1.2",
        "permitted_changes": ["TOPOLOGY"],
        "frozen_properties": ["SURFACE_OWNERS", "COORDINATE_FRAME", "MATERIAL_ASSIGNMENT"],
    }


def _exchange(work: Path, name: str, source: Path, stamp: str):
    if any(part in str(source) for part in FORBIDDEN_ROOTS):
        raise SystemExit(f"refusing input outside the synthetic fixtures: {source}")
    src = work / "src" / name
    src.mkdir(parents=True, exist_ok=True)
    mesh = src / source.name
    shutil.copyfile(source, mesh)
    board = src / f"{name}-input-clay.png"
    _input_board(mesh, board)
    return build_exchange(REPO_ROOT, _operation(name, stamp, source), [
        {"role": INPUT_ROLE, "source": mesh},
        {"role": "source_board", "source": board},
    ], work / "packages" / f"{name}-{stamp}" / "exchange")


def _rel(path) -> str:
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def run_fixture(work: Path, name: str, fixture: dict, stamp: str, pin: caps.ToolPin,
                manifest: dict, *, timeout_s: int | None = None) -> dict:
    source = REPO_ROOT / fixture["file"]
    if sha256_file(source) != fixture["sha256"]:
        raise SystemExit(f"fixture {name} changed since the manifest was sealed -- STOP")
    exchange = _exchange(work, name, source, stamp)
    settings = _settings(fixture)
    budget = int(fixture["triangle_budget"])
    spec = me.plan_spec(exchange, settings, pin=pin, input_role=INPUT_ROLE, triangle_budget=budget,
                        **({} if timeout_s is None else {"timeout_s": timeout_s}))
    attempt_id = f"{name}-{stamp}"
    out: dict = {"fixture": name, "attempt_id": attempt_id, "si": fixture["si"], "se": fixture["se"],
                 "triangle_budget": budget, "stages": {}}
    prepared = gateway.OPERATION_TABLE["prepare"](
        REPO_ROOT, exchange.manifest_path, pin, attempt_id=attempt_id, invocation=spec)
    out["stages"]["prepare"] = prepared
    _check_argv_against_manifest(prepared["argv"], manifest)
    out["argv"] = list(prepared["argv"])
    attempt_path = REPO_ROOT / prepared["attempt_path"]
    plan = inv.load_plan(REPO_ROOT, attempt_path)
    me.pin_settings(plan, settings, budget, input_role=INPUT_ROLE)
    expected = me.expectations_for_exchange(
        exchange, INPUT_ROLE, triangle_budget=budget, settings=settings,
        frozen_regions={k: set(v) for k, v in fixture["frozen_regions"].items()},
        priority_regions={k: set(v) for k, v in fixture["priority_regions"].items()},
        fold_regions={k: set(v) for k, v in fixture["fold_regions"].items()})
    me.pin_expectations(plan, expected)
    out["expectations"] = {"input_triangles": expected.input_triangles,
                           "target_triangles": expected.target_triangles,
                           "owner_components": expected.owner_components,
                           "scene_inventory_pinned": expected.input_inventory is not None}
    started = time.time()
    attempted = gateway.OPERATION_TABLE["attempt"](REPO_ROOT, attempt_path)
    out["elapsed_s"] = round(time.time() - started, 3)
    out["stages"]["attempt"] = attempted
    receipt = inv.read_receipt(REPO_ROOT, attempt_path)
    out["receipt"] = receipt.document
    out["stdout"] = (attempt_path / inv.ADAPTER_DIRECTORY / inv.STDOUT_NAME).read_text(
        encoding="utf-8", errors="replace")[-2000:]
    out["stderr"] = (attempt_path / inv.ADAPTER_DIRECTORY / inv.STDERR_NAME).read_text(
        encoding="utf-8", errors="replace")[-2000:]
    if receipt.outcome != inv.COMPLETED:
        out["verdict"] = f"NOT_COMPLETED:{receipt.outcome}"
        return out
    out["output_hashes"] = {row.role: row.sha256 for row in receipt.artifacts}
    out["stages"]["render"] = gateway.OPERATION_TABLE["render"](
        REPO_ROOT, attempt_path, candidate_role=me.SCENE_ROLE)
    out["stages"]["seal"] = gateway.OPERATION_TABLE["seal"](
        REPO_ROOT, attempt_path, operator="Lead (evaluation driver)",
        topology_mode="DECLARED_REPLACEMENT",
        authoring_note=f"gltfpack 1.2 EVALUATION_ONLY run on synthetic {name}",
        surface_owners=list(expected.owner_components))
    try:
        verified = gateway.OPERATION_TABLE["verify"](REPO_ROOT, attempt_path)
        out["stages"]["verify"] = verified
        out["verdict"] = verified["verdict"]
    except DccContractError as problem:
        out["stages"]["verify"] = {"refused": True, "reason": str(problem)}
        out["verdict"] = "REFUSED"
        out["walls"] = sorted({w.split("]")[0] + "]" for w in str(problem).split("; ") if w.startswith("[")})
    return out


def negatives(work: Path, stamp: str, pin: caps.ToolPin, manifest: dict) -> dict:
    results: dict = {}

    def record(name, fn):
        try:
            results[name] = fn()
        except (DccContractError, SystemExit) as problem:
            results[name] = {"refused": True, "layer": type(problem).__name__, "reason": str(problem)[:600]}

    two = manifest["fixtures"]["two_owners"]
    source = REPO_ROOT / two["file"]

    def wrong_digest():
        wrong = dataclasses.replace(pin, exe_sha256="0" * 64)
        exchange = _exchange(work, "two_owners", source, stamp + "-n1")
        spec = me.plan_spec(exchange, _settings(two), pin=wrong, input_role=INPUT_ROLE,
                            triangle_budget=int(two["triangle_budget"]))
        gateway.OPERATION_TABLE["prepare"](REPO_ROOT, exchange.manifest_path, wrong,
                                           attempt_id=f"n1-{stamp}", invocation=spec)
        return {"refused": False, "note": "MUST NOT HAPPEN"}
    record("executable_substitution_refused_before_launch", wrong_digest)

    def timeout():
        big = manifest["fixtures"]["folded_cuff"]
        exchange = _exchange(work, "folded_cuff", REPO_ROOT / big["file"], stamp + "-n2")
        spec = me.plan_spec(exchange, _settings(big), pin=pin, input_role=INPUT_ROLE,
                            triangle_budget=int(big["triangle_budget"]), timeout_s=1)
        prepared = gateway.OPERATION_TABLE["prepare"](REPO_ROOT, exchange.manifest_path, pin,
                                                      attempt_id=f"n2-{stamp}", invocation=spec)
        attempt_path = REPO_ROOT / prepared["attempt_path"]
        gateway.OPERATION_TABLE["attempt"](REPO_ROOT, attempt_path)
        receipt = inv.read_receipt(REPO_ROOT, attempt_path)
        return {"outcome": receipt.outcome, "exit_code": receipt.document["exit_code"],
                "refusals": list(receipt.refusals),
                "note": "gltfpack is fast; a 1 s limit may not be reached on a synthetic fixture"}
    record("timeout_with_a_1s_limit", timeout)

    def missing_report():
        exchange = _exchange(work, "two_owners", source, stamp + "-n3")
        settings = _settings(two)

        def argv(record_):
            work_dir = record_.path / inv.WORK_DIRECTORY
            tail = [a for a in settings.as_argv_tail()]
            return [str(pin.exe), "-i", str(exchange.file(INPUT_ROLE)),
                    "-o", str(work_dir / "simplified.glb"), *tail]

        plan = adapter.prepare(REPO_ROOT, exchange.manifest_path, pin, attempt_id=f"n3-{stamp}",
                               argv=argv, environment_allowlist=list(me.ENVIRONMENT_ALLOWLIST),
                               inputs=[INPUT_ROLE], outputs=dict(me.OUTPUT_ROLES), timeout_s=600)
        receipt = adapter.invoke(plan)
        return {"outcome": receipt.outcome, "exit_code": receipt.document["exit_code"],
                "refusals": list(receipt.refusals)}
    record("missing_report_is_refused", missing_report)

    def junk_input():
        junk = work / "src" / "junk.obj"
        junk.parent.mkdir(parents=True, exist_ok=True)
        junk.write_text("this is not an obj\n", encoding="utf-8")
        src = work / "src" / "junk"
        src.mkdir(parents=True, exist_ok=True)
        mesh = src / "junk.obj"
        shutil.copyfile(junk, mesh)
        board = src / "junk-board.png"
        board.write_bytes(boards.encode_png(__import__("numpy").full((40, 120, 3), 236, dtype="uint8")))
        exchange = build_exchange(REPO_ROOT, _operation("junk", stamp + "-n4", junk), [
            {"role": INPUT_ROLE, "source": mesh}, {"role": "source_board", "source": board}],
            work / "packages" / f"junk-{stamp}" / "exchange")
        spec = me.plan_spec(exchange, _settings(two), pin=pin, input_role=INPUT_ROLE,
                            triangle_budget=800, timeout_s=600)
        prepared = gateway.OPERATION_TABLE["prepare"](REPO_ROOT, exchange.manifest_path, pin,
                                                      attempt_id=f"n4-{stamp}", invocation=spec)
        attempt_path = REPO_ROOT / prepared["attempt_path"]
        gateway.OPERATION_TABLE["attempt"](REPO_ROOT, attempt_path)
        receipt = inv.read_receipt(REPO_ROOT, attempt_path)
        return {"outcome": receipt.outcome, "exit_code": receipt.document["exit_code"],
                "refusals": list(receipt.refusals), "artifacts": len(receipt.artifacts),
                "stderr": (attempt_path / inv.ADAPTER_DIRECTORY / inv.STDERR_NAME).read_text(
                    encoding="utf-8", errors="replace")[-300:]}
    record("junk_input", junk_input)

    def tampered_return():
        result = run_fixture(work, "two_owners", two, stamp + "-n6", pin, manifest)
        attempt_path = REPO_ROOT / result["stages"]["prepare"]["attempt_path"]
        manifest_path = attempt_path / "return.json"
        if not manifest_path.is_file():
            return {"note": "the baseline did not seal", "verdict": result["verdict"]}
        sealed = json.loads(manifest_path.read_text(encoding="utf-8"))
        row = next(r for r in sealed["artifacts"] if r["role"] == me.SCENE_ROLE)
        target = REPO_ROOT / row["path"]
        data = bytearray(target.read_bytes())
        data[-1] ^= 0x01
        target.write_bytes(bytes(data))
        gateway.OPERATION_TABLE["verify"](REPO_ROOT, attempt_path)
        return {"refused": False, "note": "MUST NOT HAPPEN", "baseline_verdict": result["verdict"]}
    record("tampered_sealed_return_is_refused", tampered_return)

    def prohibited_settings():
        outcomes = {}
        for label, kwargs in (("permissive", {"permissive": True}), ("quantize", {"quantize": True}),
                              ("unlock_borders", {"lock_borders": False}),
                              ("merge_nodes", {"keep_nodes": False})):
            try:
                me.SimplifySettings(ratio=0.5, error=0.01, **kwargs)
                outcomes[label] = "ACCEPTED -- MUST NOT HAPPEN"
            except DccContractError as problem:
                outcomes[label] = f"refused: {str(problem)[:120]}"
        return outcomes
    record("prohibited_settings_refused_at_construction", prohibited_settings)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="af gltfpack-eval")
    parser.add_argument("--config", required=True, help="the EVALUATION pin file (outside the repo)")
    parser.add_argument("--manifest", required=True, help="the sealed preflight manifest")
    parser.add_argument("--evidence-dir", default=None)
    parser.add_argument("--skip-negatives", action="store_true")
    args = parser.parse_args(argv)

    manifest = _load_manifest(Path(args.manifest))
    pins = caps.load_pins(args.config)
    pin = pins[me.CAPABILITY]
    if pin.exe_sha256 != sha256_file(pin.exe):
        raise SystemExit("the pinned executable's bytes are not the declared digest -- STOP")
    probe = adapter.probe(pin, runner=_runner)
    if not probe.ready:
        print(json.dumps({"refused": True, "state": probe.observation.state.value,
                          "reasons": list(probe.observation.reasons)}, indent=2))
        return 1
    if probe.observation.observed_version != manifest["tool"]["required_version_output"].split()[-1]:
        raise SystemExit(f"observed version {probe.observation.observed_version!r} is not 1.2 -- STOP")

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    work = REPO_ROOT / "builds" / "_work" / "gltfpack-eval" / stamp
    work.mkdir(parents=True, exist_ok=False)
    summary: dict = {
        "schema": "af-gltfpack-evaluation/1",
        "stamp_utc": stamp,
        "preflight_manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "pin": {"exe": str(pin.exe), "exe_sha256": pin.exe_sha256,
                "required_version": pin.required_version, "version_args": list(pin.version_args)},
        "probe": {"state": probe.observation.state.value, "identity": probe.identity,
                  "observed_version": probe.observation.observed_version,
                  "measured_sha256": probe.executable_sha256},
        "work_root_not_committed": _rel(work),
        "fixtures": {},
        "what_this_is_not": ("Lord Z, a canonical candidate, a topology-quality claim or a production "
                             "admission. VERIFIED means every wall held on a synthetic fixture; a "
                             "refusal is the gate working; Gary judges the boards by looking."),
    }
    for name, fixture in manifest["fixtures"].items():
        try:
            summary["fixtures"][name] = run_fixture(work, name, fixture, stamp, pin, manifest)
        except DccContractError as problem:
            summary["fixtures"][name] = {"fixture": name, "verdict": "REFUSED", "reason": str(problem)}
    if not args.skip_negatives:
        summary["negatives"] = negatives(work, stamp, pin, manifest)

    (work / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n",
                                       encoding="utf-8", newline="\n")
    if args.evidence_dir:
        evidence = REPO_ROOT / args.evidence_dir
        evidence.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.manifest, evidence / "preflight-manifest.json")
        for name, result in summary["fixtures"].items():
            render = result.get("stages", {}).get("render")
            if render:
                for role, rel in render["boards"].items():
                    shutil.copyfile(REPO_ROOT / rel, evidence / f"{name}-{role}.png")
            if "receipt" in result:
                (evidence / f"{name}-invocation-receipt.json").write_text(
                    json.dumps(result["receipt"], indent=2) + "\n", encoding="utf-8", newline="\n")
        (evidence / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n",
                                               encoding="utf-8", newline="\n")
    print(json.dumps({f: (r.get("verdict"), r.get("walls")) for f, r in summary["fixtures"].items()}, indent=1))
    if "negatives" in summary:
        print(json.dumps({k: (v.get("refused", v.get("outcome", v))) for k, v in summary["negatives"].items()},
                         indent=1, default=str))
    print("work root:", work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
