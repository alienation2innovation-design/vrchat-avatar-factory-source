"""Immutable, hash-listed evidence RUNS for the motion sweeps.

Gary (2026-09-29): "Preserve evidence in fresh run directories. Reports
must reference exact hashes and distinguish historical measurements from
reruns; overwritten master evidence cannot silently support old claims."

`tools/lb_motion.py measure` used to write into one flat directory per
artifact, so a rerun replaced the files an earlier certificate had been
issued from and nothing said so. Now:

    <evidence base>/runs/<run_id>/          one measure run, written once
    <evidence base>/runs/<run_id>/RUN-MANIFEST.json
                                            sha256 of every file in the run,
                                            the blend sha256, run id, the
                                            hashes of the code that measured
    <evidence base>/runs-history.jsonl      APPEND-ONLY, one line per run
    <evidence base>/CURRENT-RUN.json        the run `certify` reads

A run directory is never written into twice (`create_run` refuses), and
`CURRENT-RUN.json` is a pointer that names a run id AND the sha256 of
that run's manifest, so a run whose files were edited after the fact no
longer matches and is REJECTED rather than read. A flat directory with no
pointer is still readable and is reported `legacy_unversioned`.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path

RUNS_SUBDIR = "runs"
MANIFEST_NAME = "RUN-MANIFEST.json"
POINTER_NAME = "CURRENT-RUN.json"
HISTORY_NAME = "runs-history.jsonl"
SCHEMA = "af-motion-evidence-run/1"
POINTER_SCHEMA = "af-motion-evidence-run-pointer/1"

VERSIONED = "versioned_run"
LEGACY = "legacy_unversioned"

#: The code that produces motion evidence, hashed into every run so a
#: reader can tell two runs apart by more than their timestamps.
TOOL_FILES = (
    "tools/lb_motion.py",
    "factory/motion/sweep.py",
    "factory/motion/gates.py",
    "factory/motion/runs.py",
    "blender_scripts/authoring/motion/run_sweeps.py",
    "blender_scripts/authoring/motion/common.py",
    "blender_scripts/authoring/motion/eye_sweep.py",
    "blender_scripts/authoring/motion/arm_sweep.py",
    "blender_scripts/authoring/motion/hand_sweep.py",
)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path, doc):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def new_run_id() -> str:
    """Sortable and collision-proof: a UTC second plus a random suffix,
    so two runs started in one second are still two directories."""
    return (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            + "-" + uuid.uuid4().hex[:6])


def runs_dir(base) -> Path:
    return Path(base) / RUNS_SUBDIR


def create_run(base, run_id=None) -> Path:
    """Make a FRESH run directory under *base*, or refuse.

    `mkdir(exist_ok=False)` is the whole refusal: an existing run
    directory is evidence someone may already cite, and writing into it
    would change what that citation means.
    """
    run_id = run_id or new_run_id()
    if not run_id or "/" in run_id or "\\" in run_id or run_id in (".", ".."):
        raise SystemExit(f"REFUSED: {run_id!r} is not a usable run id")
    path = runs_dir(base) / run_id
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir(exist_ok=False)
    except FileExistsError:
        raise SystemExit(
            f"REFUSED: evidence run {path} already exists. A run "
            f"directory is written once; a rerun gets a new run id.")
    return path


def code_hashes(repo_root) -> dict:
    out = {}
    for rel in TOOL_FILES:
        path = Path(repo_root) / rel
        out[rel] = sha256_file(path) if path.is_file() else None
    return out


def _files_of(run_dir: Path) -> dict:
    files = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != MANIFEST_NAME:
            files[path.relative_to(run_dir).as_posix()] = sha256_file(path)
    return files


def finalize_run(base, run_dir, run_id, repo_root, blend_sha256,
                 target_kind, avatar_id, artifact, ok, extra=None) -> dict:
    """Write the run's manifest, append it to the history and, if the run
    succeeded, move the pointer to it. The run directory is not written
    to again after this. A FAILED run is recorded in the history and does
    not become current: a failed rerun must not displace the evidence a
    certificate was issued from."""
    run_dir = Path(run_dir)
    manifest = {
        "schema": SCHEMA,
        "run_id": run_id,
        "avatar_id": avatar_id,
        "artifact": artifact,
        "target_kind": target_kind,
        "blend_sha256": blend_sha256,
        "ok": bool(ok),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": code_hashes(repo_root),
        "files": _files_of(run_dir),
    }
    if extra:
        manifest["extra"] = extra
    manifest_path = run_dir / MANIFEST_NAME
    _write_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)
    row = {"run_id": run_id, "manifest_sha256": manifest_sha,
           "blend_sha256": blend_sha256, "ok": bool(ok),
           "run_dir": f"{RUNS_SUBDIR}/{run_id}",
           "finished_utc": manifest["finished_utc"]}
    base = Path(base)
    with open(base / HISTORY_NAME, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    if ok:
        _write_json(base / POINTER_NAME, dict(row, schema=POINTER_SCHEMA))
    return dict(row, manifest_path=manifest_path.as_posix(),
                current=bool(ok))


def history(base) -> list:
    path = Path(base) / HISTORY_NAME
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                rows.append({"unreadable_line": line[:80]})
    return rows


def verify_run(run_dir, expect_manifest_sha256=None) -> list:
    """Every way a run directory no longer matches its manifest."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"{run_dir.name}: no {MANIFEST_NAME}"]
    problems = []
    if expect_manifest_sha256 is not None \
            and sha256_file(manifest_path) != expect_manifest_sha256:
        problems.append(f"{MANIFEST_NAME} hashes to "
                        f"{sha256_file(manifest_path)[:12]}, the pointer "
                        f"recorded {str(expect_manifest_sha256)[:12]}")
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA \
            or not isinstance(manifest.get("files"), dict):
        return problems + [f"{MANIFEST_NAME} is not a {SCHEMA} document"]
    if manifest.get("run_id") != run_dir.name:
        problems.append(f"manifest names run {manifest.get('run_id')!r}, "
                        f"directory is {run_dir.name!r}")
    actual = _files_of(run_dir)
    for rel, sha in sorted(manifest["files"].items()):
        if rel not in actual:
            problems.append(f"{rel} is listed and missing")
        elif actual[rel] != sha:
            problems.append(f"{rel} changed after the run was closed")
    for rel in sorted(set(actual) - set(manifest["files"])):
        problems.append(f"{rel} is in the run directory and not in its manifest")
    return problems


def resolve(base) -> dict:
    """What an evidence base directory holds, for a reader.

    kind:
      * `versioned_run`   - CURRENT-RUN.json names a run; `run_dir` is it.
        `problems` non-empty means the run FAILED verification and must
        not be read.
      * `legacy_unversioned` - no pointer; the flat files are the evidence.
      * `absent` - no such directory.
    """
    base = Path(base)
    if not base.is_dir():
        return {"kind": "absent", "base": base, "run_dir": None,
                "problems": []}
    pointer = _read_json(base / POINTER_NAME)
    if (base / POINTER_NAME).exists():
        if not isinstance(pointer, dict) or not pointer.get("run_id"):
            return {"kind": VERSIONED, "base": base, "run_dir": None,
                    "run_id": None, "manifest_sha256": None,
                    "problems": [f"{POINTER_NAME} is unreadable"]}
        run_id = str(pointer["run_id"])
        run_dir = runs_dir(base) / run_id
        problems = ([] if run_dir.is_dir()
                    else [f"pointer names run {run_id}, which is absent"])
        if not problems:
            problems = verify_run(run_dir, pointer.get("manifest_sha256"))
        manifest = _read_json(run_dir / MANIFEST_NAME) or {}
        return {"kind": VERSIONED, "base": base, "run_dir": run_dir,
                "run_id": run_id,
                "manifest_sha256": pointer.get("manifest_sha256"),
                "blend_sha256": manifest.get("blend_sha256"),
                "problems": problems}
    return {"kind": LEGACY, "base": base, "run_dir": None,
            "problems": []}


def effective_dir(base) -> Path:
    """The directory whose flat files a reader should use for *base*: the
    current run when there is a valid one, else *base* itself (legacy)."""
    found = resolve(base)
    if found["kind"] == VERSIONED and found["run_dir"] and not found["problems"]:
        return found["run_dir"]
    return Path(base)


def has_flat_records(base) -> bool:
    """Whether *base* itself holds loose evidence records (a legacy
    filing, or a Unity filing made beside the runs)."""
    base = Path(base)
    if not base.is_dir():
        return False
    for path in base.glob("*.json"):
        if path.name == POINTER_NAME:
            continue
        return True
    return False


# --------------------------------------------------------------------
# Unity filings (Gary, 2026-09-30)
# --------------------------------------------------------------------
#
# The Unity sweep (`unity_humanoid_sweep.json`) and the Unity rest facts
# (`facts.json`, `factory.motion.rigpose_facts`) used to be written FLAT
# into the evidence directory and overwritten by every rerun. They are
# now filed the way `lb_motion measure` files a run, in a SEPARATE base
# `<evidence base>/unity-filings/` so that a Unity filing never displaces
# the Blender run that CURRENT-RUN.json names (one pointer cannot name
# both, and a Unity rerun must not make the Blender sweeps unreadable):
#
#     <base>/unity-filings/runs/<run_id>/     written once
#     <base>/unity-filings/runs/<run_id>/RUN-MANIFEST.json
#         extra.unity_filing = {candidate_sha256, imported_fbx_sha256,
#                               assemble_report_sha256,
#                               probe_report_sha256, carried_from, ...}
#     <base>/unity-filings/runs-history.jsonl append-only
#     <base>/unity-filings/CURRENT-RUN.json   pointer + manifest sha256
#
# A filing REPLACES a file it names and CARRIES FORWARD (copies, hashed
# into the new manifest) the files of the previous current run for the
# same candidate, so the current run alone is the whole Unity evidence.
# Earlier runs are never opened for writing.

UNITY_SUBDIR = "unity-filings"
UNITY_KEY = "unity_filing"
#: what a legacy flat directory may seed a first versioned filing with
UNITY_LEGACY_NAMES = ("facts.json", "unity_humanoid_sweep.json")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class RunRefused(ValueError):
    """A filing that would not be bound to what it was measured on."""


def unity_base(base) -> Path:
    return Path(base) / UNITY_SUBDIR


def unity_binding(manifest) -> dict:
    extra = (manifest or {}).get("extra") if isinstance(manifest, dict) else None
    binding = (extra or {}).get(UNITY_KEY) if isinstance(extra, dict) else None
    return binding if isinstance(binding, dict) else {}


def unity_binding_problems(run_dir, candidate_sha256) -> list:
    """Why a Unity filing run may not be read as evidence for this
    candidate: its manifest must bind THIS candidate sha256 (twice: the
    run's blend hash and the filing block) and carry full-length FBX and
    report digests. A directory name or a pointer is not that binding."""
    manifest = _read_json(Path(run_dir) / MANIFEST_NAME)
    if not isinstance(manifest, dict):
        return [f"{Path(run_dir).name}: no readable manifest"]
    binding = unity_binding(manifest)
    if not binding:
        return [f"{Path(run_dir).name}: not a Unity filing (no extra.{UNITY_KEY})"]
    problems = []
    if manifest.get("blend_sha256") != candidate_sha256:
        problems.append("run blend_sha256 is "
                        f"{str(manifest.get('blend_sha256'))[:12]!r}, not the candidate")
    if binding.get("candidate_sha256") != candidate_sha256:
        problems.append("filing candidate_sha256 is "
                        f"{str(binding.get('candidate_sha256'))[:12]!r}, not the candidate")
    if not _HEX64.match(str(binding.get("imported_fbx_sha256") or "")):
        problems.append("filing names no imported FBX sha256")
    if not (_HEX64.match(str(binding.get("assemble_report_sha256") or ""))
            or _HEX64.match(str(binding.get("probe_report_sha256") or ""))):
        problems.append("filing names no assemble/probe report sha256")
    return problems


def _dump(doc) -> bytes:
    if isinstance(doc, (bytes, bytearray)):
        return bytes(doc)
    if isinstance(doc, str):
        return doc.encode("utf-8")
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")


def current_unity_file(base, name, candidate_sha256=None):
    """The file *name* of the CURRENT Unity filing under *base*, else the
    legacy flat file, else None. A current run that fails verification or
    binds another candidate is not read (None: the caller starts empty
    rather than merging into evidence that no longer verifies)."""
    found = resolve(unity_base(base))
    if found["kind"] == VERSIONED:
        if found["problems"] or found["run_dir"] is None:
            return None
        if candidate_sha256 is not None and unity_binding_problems(
                found["run_dir"], candidate_sha256):
            return None
        path = found["run_dir"] / name
        return path if path.is_file() else None
    path = Path(base) / name
    return path if path.is_file() else None


def file_unity_run(base, repo_root, files, *, candidate_sha256,
                   imported_fbx_sha256, assemble_report_sha256=None,
                   probe_report_sha256=None, avatar_id, artifact,
                   extra=None, run_id=None) -> dict:
    """File *files* ({relative name: dict|str|bytes}) as a fresh Unity
    filing run under *base*, or refuse. See the block comment above."""
    for label, value in (("candidate_sha256", candidate_sha256),
                         ("imported_fbx_sha256", imported_fbx_sha256)):
        if not _HEX64.match(str(value or "")):
            raise RunRefused(f"a Unity filing is bound to a full {label}; "
                             f"got {value!r}")
    for label, value in (("assemble_report_sha256", assemble_report_sha256),
                         ("probe_report_sha256", probe_report_sha256)):
        if value is not None and not _HEX64.match(str(value)):
            raise RunRefused(f"{label} must be a full sha256; got {value!r}")
    if assemble_report_sha256 is None and probe_report_sha256 is None:
        raise RunRefused("a Unity filing is bound to the report it was "
                         "read from (assemble or probe sha256); got neither")
    base = Path(base)
    ub = unity_base(base)
    carried, carried_from, seeded_legacy, not_carried = {}, None, [], None
    prev = resolve(ub)
    if prev["kind"] == VERSIONED:
        if prev["problems"] or prev["run_dir"] is None:
            not_carried = ("previous run failed verification: "
                           + "; ".join(prev["problems"]))
        elif unity_binding_problems(prev["run_dir"], candidate_sha256):
            not_carried = "previous run binds another candidate"
        else:
            carried_from = prev["run_id"]
            for rel in _files_of(prev["run_dir"]):
                if rel not in files:
                    carried[rel] = (prev["run_dir"] / rel).read_bytes()
    else:
        for name in UNITY_LEGACY_NAMES:
            flat = base / name
            if name not in files and flat.is_file():
                carried[name] = flat.read_bytes()
                seeded_legacy.append(name)
    run_id = run_id or new_run_id()
    ub.mkdir(parents=True, exist_ok=True)
    run_dir = create_run(ub, run_id)
    for rel, doc in list(files.items()) + list(carried.items()):
        target = run_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as handle:
            handle.write(_dump(doc))
    block = {"candidate_sha256": candidate_sha256,
             "imported_fbx_sha256": imported_fbx_sha256,
             "assemble_report_sha256": assemble_report_sha256,
             "probe_report_sha256": probe_report_sha256,
             "filed": sorted(files), "carried": sorted(carried),
             "carried_from": carried_from,
             "seeded_from_legacy_flat": seeded_legacy,
             "not_carried": not_carried}
    payload = {UNITY_KEY: block}
    if extra:
        payload.update(extra)
    closed = finalize_run(ub, run_dir, run_id, repo_root, candidate_sha256,
                          "unity_filing", avatar_id, artifact, True,
                          extra=payload)
    return dict(closed, run_dir=run_dir, run_id=run_id, base=ub,
                filing=block)
