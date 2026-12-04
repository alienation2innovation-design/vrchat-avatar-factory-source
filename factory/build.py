"""Build orchestrator: validated spec in, immutable build directory out.

Order of gates, all before Blender ever launches:
validate -> licensing -> Blender pin verification -> immutable dir
creation -> exact spec snapshot. Then one headless Blender subprocess
runs blender_scripts/entry.py; its stdout/stderr become build.log; the
manifest is written last, pass or fail. Nothing here ever writes into
a pre-existing build directory (dirs are created exist_ok=False and
every artifact is opened exclusive-create).
"""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from factory import licensing, manifest
from factory.blender_locator import (
    DEFAULT_CONFIG_PATH,
    BlenderInfo,
    BlenderLocatorError,
    locate_blender,
)
from factory.supervisor.lease import WriterLease, transaction_env
from factory.validate import validate_spec_data

REPO_ROOT = Path(__file__).resolve().parent.parent
ENTRY_SCRIPT = REPO_ROOT / "blender_scripts" / "entry.py"

# Test-only failure-injection hook (AT-7b). Inert unless this env var is
# set; the injected error is explicitly labeled in error.json so a real
# failure can never be mistaken for an injected one.
INJECT_FAULT_ENV = "FACTORY_INJECT_FAULT"


class BuildRefused(Exception):
    """The build was refused before Blender launched; no artifacts exist."""

    def __init__(self, errors: list[dict[str, str]]):
        self.errors = errors
        super().__init__("; ".join(e["message"] for e in errors))


def _asset_references(spec: dict) -> list[str]:
    # Schema 0.1.0 cannot express external asset references, so this is
    # always empty in M0 — but the licensing gate stays wired in the
    # build path as the enforcement point future schemas plug into.
    return []


def _default_runner(cmd: list[str], env=None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, timeout=600, env=env)


def _builds_root_from_config(config_path: str | Path) -> Path:
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    builds_dir = config.get("paths", {}).get("builds_dir", "builds")
    root = Path(builds_dir)
    return root if root.is_absolute() else REPO_ROOT / root


def run_build(
    spec_path: str | Path,
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    builds_root: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = _default_runner,
    locate: Callable[..., BlenderInfo] = locate_blender,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Run one build. Returns a machine-readable result dict.

    Raises BuildRefused for every pre-Blender refusal (invalid spec,
    licensing, pin failure, existing build dir); a refused build leaves
    no artifacts on disk.
    """
    raw = Path(spec_path).read_bytes()
    try:
        spec = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BuildRefused([{"path": "$", "message": f"not parseable as UTF-8 JSON: {exc}"}]) from None
    from factory.limbs import armdiagnostic   # viewer-only artifacts never build
    why = armdiagnostic.diagnostic_refusal(REPO_ROOT, spec)
    if why:
        raise BuildRefused([{"path": "$", "message": "diagnostic review artifact, refused: " + why}])

    errors = validate_spec_data(spec)
    if errors:
        raise BuildRefused(errors)

    try:
        licensing.check_asset_references(_asset_references(spec))
    except licensing.LicensingError as exc:
        raise BuildRefused([{"path": "$", "message": m} for m in exc.errors]) from None

    try:
        blender = locate(config_path)
    except BlenderLocatorError as exc:
        raise BuildRefused([{"path": "$", "message": str(exc)}]) from None

    avatar_id = spec["avatar"]["id"]
    spec_sha256 = manifest.sha256_bytes(raw)
    stamp = now().strftime("%Y%m%dT%H%M%S.%fZ")
    root = Path(builds_root) if builds_root is not None else _builds_root_from_config(config_path)
    build_dir = root / avatar_id / f"{stamp}-{spec_sha256[:8]}"

    build_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        build_dir.mkdir(exist_ok=False)
    except FileExistsError:
        raise BuildRefused(
            [{
                "path": "$",
                "message": f"build directory already exists: {build_dir}; "
                "builds are immutable and are never overwritten",
            }]
        ) from None

    with open(build_dir / "spec.json", "xb") as handle:
        handle.write(raw)

    cmd = [
        str(blender.exe),
        "--background",
        "--factory-startup",
        "--python-exit-code", "1", "--python",
        str(ENTRY_SCRIPT),
        "--",
        "--spec",
        str(build_dir / "spec.json"),
        "--out",
        str(build_dir),
    ]
    inject = os.environ.get(INJECT_FAULT_ENV)
    if inject:
        cmd += ["--inject-fault", inject]

    # THE LAUNCHER OWNS THE TRANSACTION, and this is the launcher.
    #
    # `entry.py` calls `save_as_mainfile` twice and was the LAST of 73
    # sanctioned writers with no owned transaction -- and it could not
    # be fixed from `tools/`, because its only launcher is this
    # function. Worse, `census.launchers()` globbed `tools/` alone, so
    # this launcher was not merely unleased, it was INVISIBLE: the
    # autonomy report could not name the one writer it could not
    # account for.
    #
    # The lease spans the WHOLE subprocess deliberately. Blender opens
    # the .blend before entry.py's first line and flushes after its
    # last, so a lease taken inside the script would protect the middle
    # of the transaction and leave both ends open.
    #
    # Everything after this block -- the log, the report read, the
    # synthesised error.json, the manifest -- runs on files this process
    # already owns, after Blender has exited. It is deliberately OUTSIDE
    # the lease: holding a capacity-1 resource while writing local JSON
    # blocks the next build for no benefit, and the failure path must
    # run whether or not the lease is still held.
    with WriterLease(REPO_ROOT, holder=f"build:{avatar_id}"):
        completed = runner(cmd, env=transaction_env(os.environ))
    log = (
        b"$ " + " ".join(cmd).encode("utf-8") + b"\n\n"
        + (completed.stdout or b"")
        + b"\n--- stderr ---\n"
        + (completed.stderr or b"")
        + b"\n--- exit code: " + str(completed.returncode).encode() + b" ---\n"
    )
    with open(build_dir / "build.log", "xb") as handle:
        handle.write(log)

    report = None
    report_path = build_dir / "report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = None
    passed = completed.returncode == 0 and report is not None and report.get("status") == "pass"

    if passed:
        fingerprint = report["structural_fingerprint"]
        manifest.write_manifest(
            build_dir,
            status="PASS",
            avatar_id=avatar_id,
            spec_sha256=spec_sha256,
            blender=blender,
            structural_fingerprint=fingerprint,
        )
        return {
            "status": "pass",
            "build_dir": str(build_dir),
            "spec_sha256": spec_sha256,
            "structural_fingerprint": fingerprint,
        }

    # Failed build: entry.py normally wrote error.json; if Blender died
    # before it could, synthesize one so failures are always explicit.
    error_path = build_dir / "error.json"
    if not error_path.is_file():
        tail = log[-2000:].decode("utf-8", errors="replace")
        with open(error_path, "xb") as handle:
            handle.write(
                json.dumps(
                    {
                        "stage": "subprocess",
                        "error_type": "BlenderProcessFailure",
                        "message": (
                            f"Blender exited {completed.returncode} without writing error.json"
                            if report is None
                            else "Blender wrote a non-pass report"
                        ),
                        "log_tail": tail,
                        "injected": False,
                    },
                    indent=2,
                ).encode("utf-8")
            )
    manifest.write_manifest(
        build_dir,
        status="FAILED",
        avatar_id=avatar_id,
        spec_sha256=spec_sha256,
        blender=blender,
        structural_fingerprint=None,
    )
    error = json.loads(error_path.read_text(encoding="utf-8"))
    return {
        "status": "failed",
        "build_dir": str(build_dir),
        "spec_sha256": spec_sha256,
        "error": error,
    }
