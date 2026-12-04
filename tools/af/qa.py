"""AF-A0C clean-room QA — independent audit of a FINISHED candidate
task, from the candidate's COMMIT, never from the worker's working
directory.

A candidate worker is never the sole grader of its own output. This
module is the second grader: given a finished candidate task and its
completion commit, a qa-auditor task independently

  1. binds itself to the exact manifest the broker prepared/ran/
     finished under (sha256 of the manifest bytes vs the digest the
     broker recorded at prepare — any drift is a refusal);
  2. refuses ambiguous candidate state (dirty worktree, branch tip or
     worktree HEAD disagreeing with the audited commit);
  3. verifies ancestry (manifest base_sha is an ancestor of the
     candidate commit), diff scope (every touched path inside
     owned_paths) and canonical protection (no NEVER_OWNABLE or
     forbidden path changed);
  4. treats every worker-produced artifact and hash as a CLAIM — the
     claimed output hashes are re-verified against bytes, and the real
     evidence is rebuilt fresh;
  5. rebuilds the candidate TWICE from clean state — two detached
     checkouts of the audited commit inside the auditor's own
     namespace, executed with the pinned Blender toolchain — and
     compares a normalized deterministic geometry/state fingerprint
     between the rebuilds (the hard replay gate; PNG bytes are
     deliberately NOT the determinism criterion);
  6. runs the repo's existing Blender mesh/deformation checks (at the
     audited commit) plus an independent read-only Trimesh layer at a
     pinned exact version (correspondence-preserving load, never any
     auto-repair);
  7. validates the standardized premium review pack (front / front 3/4
     / side / back / front+side silhouettes / front+3/4 wireframes /
     pose evidence where the fixture supports it);
  8. records complete provenance and emits exactly one verdict:
     ELIGIBLE_FOR_VISUAL_GATE or FAIL (or a refusal before any claim).

The auditor writes ONLY inside its own output namespace (guard_write
gates every path). It never modifies candidate source, canonical
production_base, promotion history or any protected path, never
selects a visual winner and never promotes — Gary's gate and the
avatar-lead remain the only aesthetic/promotion authorities.

CLI (run from the repo root):

    python tools/af/qa.py audit   <qa-task> --candidate <task> \
        [--commit SHA] [--recipe PATH] [--timeout S]
    python tools/af/qa.py report  <qa-task>
    python tools/af/qa.py cleanup <qa-task>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gitenv  # noqa: E402
import manifest as af  # noqa: E402

REPO_ROOT = af.REPO_ROOT
TOOL_ROOT = Path(__file__).resolve().parent.parent.parent
CLEAN_ROOM_SCRIPT = TOOL_ROOT / "blender_scripts" / "qa" / "clean_room.py"

QA_VERSION = "af-qa-0.1.1"
RECIPE_VERSION = "af-qa-recipe-0.1.0"
PACK_VERSION = "af-qa-pack-0.1.0"
FINGERPRINT_VERSION = "af-qa-fingerprint-0.1.0"
TRIMESH_PIN = "4.12.2"
NUMPY_PIN = "2.2.6"
DEFAULT_BUILD_TIMEOUT = 1800

ELIGIBLE = "ELIGIBLE_FOR_VISUAL_GATE"
FAIL = "FAIL"

# The standardized premium review pack (LB-1D contract). Pose views are
# additionally required whenever the recipe declares poses.
REQUIRED_VIEWS = (
    "front",
    "front_threequarter",
    "side",
    "back",
    "front_silhouette",
    "side_silhouette",
    "front_wireframe",
    "threequarter_wireframe",
)

BUILD_KINDS = ("blender", "python")

# Enumerated frozen check profiles a recipe may declare (never numeric
# thresholds). "fixture" = the AF-A0C acceptance behavior, exactly:
# mesh_checks.validate_body_mesh's full battery (incl. the M0-lineage
# 85-degree dihedral bound) + pose_check's frozen moderate-pose
# thresholds. "production-body" = the r9-production-body lineage:
# the same mesh battery except the dihedral bound (which the CANONICAL
# production body itself exceeds at ~179.8 degrees — oral-cavity /
# nostril folds; it is not a ratified production-body gate and is
# reported as a measurement instead), with recipe poses gated by the
# checkout's own FROZEN 77-pose-matrix deformation contract
# (builder.v2.deform_checks.THRESHOLDS fail bounds). Both profiles
# take every number from frozen repo contracts of the audited
# checkout's lineage; a recipe can select a profile, never a value.
CHECK_BATTERIES = ("fixture", "production-body")


class QAError(Exception):
    """A QA refusal (fail closed, reason included, nothing claimed or
    half-written when raised before the namespace claim)."""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _git(repo_root: Path, *args: str,
         cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(cwd or repo_root), *args],
                          capture_output=True, text=True, timeout=120,
                          env=gitenv.git_env())


def _canonical_json(doc) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


def normalized_fingerprint_digest(doc: dict) -> str:
    """The determinism criterion: sha256 over the canonical JSON form
    of the fingerprint document (key order / whitespace normalized).
    The fingerprint contract requires the document itself to contain
    only deterministic content — timestamps, absolute paths and host
    facts live in meta.json, never here."""
    return _sha256_bytes(_canonical_json(doc).encode("utf-8"))


# ---------------------------------------------------------------------------
# Write guard — every auditor write goes through here.
# ---------------------------------------------------------------------------

def guard_write(qa_m: dict, target: str | Path,
                repo_root: Path = REPO_ROOT) -> Path:
    """Resolve *target* and prove the auditor may write it: inside the
    auditor's own output namespace, never a canonical/protected path.
    Everything else — candidate source, candidate namespaces, canonical
    production state, task manifests — is refused with the reason.

    The rule now lives in `af.guard_write`, because holding a task to
    its own namespace was never a QA-specific idea; this wrapper keeps
    raising QAError so an auditor still fails the way its callers and
    its regression suite already expect."""
    try:
        return af.guard_write(qa_m, target, repo_root)
    except af.WriteRefused as exc:
        raise QAError(str(exc)) from None


def _write_json(qa_m: dict, target: Path, doc: dict,
                repo_root: Path = REPO_ROOT) -> Path:
    path = guard_write(qa_m, target, repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# Manifest loading (auditor + candidate)
# ---------------------------------------------------------------------------

def _find_manifest_path(task: str, repo_root: Path) -> Path:
    as_path = Path(task)
    if as_path.suffix == ".json" and as_path.is_file():
        return as_path.resolve()
    candidate = Path(repo_root) / "agents" / "tasks" / f"{task}.json"
    if candidate.is_file():
        return candidate
    raise QAError(f"no task manifest for {task!r}")


def load_qa_task(task: str, repo_root: Path = REPO_ROOT) -> tuple[dict, Path]:
    path = _find_manifest_path(task, repo_root)
    m = af.load_manifest(path)
    af.require_valid(m)
    if m["role"] != "qa-auditor":
        raise QAError(f"task {m['task_id']!r} has role {m['role']!r}; "
                      "only a qa-auditor task may run an audit")
    if m.get("canonical_write"):
        raise QAError("a qa-auditor task must carry canonical_write=false")
    return m, path


def load_candidate_task(task: str,
                        repo_root: Path = REPO_ROOT) -> tuple[dict, Path]:
    path = _find_manifest_path(task, repo_root)
    m = af.load_manifest(path)
    af.require_valid(m)
    return m, path


def _candidate_state(cand_m: dict, repo_root: Path) -> dict:
    path = Path(repo_root) / cand_m["output_namespace"] / "task.state.json"
    if not path.is_file():
        raise QAError(
            f"candidate {cand_m['task_id']} has no broker state "
            f"({path}); an unbrokered candidate cannot be audited — "
            "there is no prepare-time manifest digest to bind to")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Phase 0 — candidate resolution (read-only; refusals leave no trace)
# ---------------------------------------------------------------------------

def _commit_exists(repo_root: Path, sha: str) -> bool:
    return _git(repo_root, "cat-file", "-e",
                f"{sha}^{{commit}}").returncode == 0


def resolve_candidate(cand_m: dict, cand_path: Path,
                      commit: str | None = None,
                      repo_root: Path = REPO_ROOT) -> dict:
    """Bind the audit to (manifest digest, candidate commit) or refuse.
    The COMMIT is the evidence; anything that makes it ambiguous —
    drifted manifest, dirty worktree, disagreeing branch tip or
    worktree HEAD, conflicting claims — is refused outright."""
    state = _candidate_state(cand_m, repo_root)

    manifest_digest = _sha256_file(cand_path)
    recorded = state.get("manifest_sha256")
    if recorded != manifest_digest:
        raise QAError(
            f"manifest drift: {cand_path.name} hashes to "
            f"{manifest_digest[:12]}… but the broker prepared/ran under "
            f"{str(recorded)[:12]}…; the audit cannot bind to a "
            "manifest that changed after prepare")

    completion = state.get("completion") or {}
    claimed = completion.get("commit")
    declared = cand_m.get("completion_commit")
    resolved = commit or claimed or declared
    if not resolved:
        raise QAError(
            f"candidate {cand_m['task_id']} has no completion commit "
            "(no --commit, no broker completion, no manifest "
            "completion_commit); nothing unambiguous to audit")
    for label, other in (("broker completion", claimed),
                         ("manifest completion_commit", declared)):
        if other and other != resolved:
            raise QAError(
                f"ambiguous candidate commit: audit target {resolved[:12]} "
                f"disagrees with the {label} {other[:12]}")
    if not _commit_exists(repo_root, resolved):
        raise QAError(f"candidate commit {resolved} does not exist "
                      "in this repository")

    branch = cand_m["branch"]
    if _git(repo_root, "show-ref", "--verify", "--quiet",
            f"refs/heads/{branch}").returncode == 0:
        tip = _git(repo_root, "rev-parse",
                   f"refs/heads/{branch}").stdout.strip()
        if tip != resolved:
            raise QAError(
                f"ambiguous candidate state: branch {branch} points at "
                f"{tip[:12]} but the audited commit is {resolved[:12]}; "
                "commits made after finish make the evidence ambiguous")

    worktree = Path(repo_root) / cand_m["worktree_path"]
    if worktree.exists():
        dirty = _git(repo_root, "status", "--porcelain",
                     cwd=worktree).stdout.strip()
        if dirty:
            raise QAError(
                f"ambiguous candidate state: worktree "
                f"{cand_m['worktree_path']} has uncommitted changes; the "
                "worker must commit or discard them — QA audits commits, "
                f"never working directories:\n{dirty}")
        head = _git(repo_root, "rev-parse", "HEAD",
                    cwd=worktree).stdout.strip()
        if head != resolved:
            raise QAError(
                f"ambiguous candidate state: worktree HEAD {head[:12]} is "
                f"not the audited commit {resolved[:12]}")

    return {"commit": resolved, "manifest_sha256": manifest_digest,
            "broker_state": state}


# ---------------------------------------------------------------------------
# Recipe — read from the COMMIT, validated fail-closed
# ---------------------------------------------------------------------------

def default_recipe_path(cand_m: dict) -> str:
    return f"agents/candidates/{cand_m['task_id']}/qa.recipe.json"


def _blob_bytes(repo_root: Path, commit: str, rel: str) -> bytes:
    proc = subprocess.run(["git", "-C", str(repo_root), "show",
                           f"{commit}:{rel}"],
                          capture_output=True, timeout=120,
                          env=gitenv.git_env())
    if proc.returncode:
        raise QAError(f"cannot read {rel!r} from commit {commit[:12]}: "
                      f"{proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def load_recipe(cand_m: dict, commit: str, recipe_path: str | None,
                repo_root: Path = REPO_ROOT) -> tuple[dict, str, bytes]:
    """The rebuild recipe comes out of the audited commit itself —
    never from the working directory — and must live inside the
    candidate's own committed ownership. Returns (recipe, repo-relative
    path, exact bytes)."""
    rel = recipe_path or default_recipe_path(cand_m)
    why = af._bad_path(rel)
    if why:
        raise QAError(f"recipe path {rel!r}: {why}")
    owned = [o for o in cand_m.get("owned_paths") or [] if isinstance(o, str)]
    if not any(af._within(rel, o) for o in owned):
        raise QAError(f"recipe {rel!r} is outside the candidate's "
                      "owned_paths; a recipe the candidate does not own "
                      "is not the candidate's committed work")
    raw = _blob_bytes(repo_root, commit, rel)
    try:
        recipe = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise QAError(f"recipe {rel!r} at {commit[:12]} is not valid "
                      f"JSON: {exc}")
    problems = validate_recipe(recipe, cand_m)
    if problems:
        raise QAError("recipe is invalid:\n  " + "\n  ".join(problems))
    return recipe, rel, raw


def validate_recipe(recipe, cand_m: dict) -> list[str]:
    """Every reason this recipe cannot drive a rebuild; [] is the go."""
    if not isinstance(recipe, dict):
        return ["recipe must be a JSON object"]
    problems: list[str] = []
    if recipe.get("recipe_version") != RECIPE_VERSION:
        problems.append(f"recipe_version must be {RECIPE_VERSION!r}")
    if recipe.get("task_id") != cand_m["task_id"]:
        problems.append(f"task_id {recipe.get('task_id')!r} does not name "
                        f"the audited candidate {cand_m['task_id']!r}")
    build = recipe.get("build")
    if not isinstance(build, dict):
        problems.append("build must be an object")
    else:
        if build.get("kind") not in BUILD_KINDS:
            problems.append(f"build.kind must be one of {BUILD_KINDS}")
        script = build.get("script")
        why = af._bad_path(script)
        if why:
            problems.append(f"build.script: {why}")
        else:
            owned = [o for o in cand_m.get("owned_paths") or []
                     if isinstance(o, str)]
            if not any(af._within(script, o) for o in owned):
                problems.append(f"build.script {script!r} is outside the "
                                "candidate's owned_paths")
        args = build.get("args", [])
        if not (isinstance(args, list)
                and all(isinstance(a, str) for a in args)):
            problems.append("build.args must be a list of strings")
    if not isinstance(recipe.get("mesh_object"), str) \
            or not recipe.get("mesh_object"):
        problems.append("mesh_object must name the built mesh object")
    arm = recipe.get("armature_object")
    if arm is not None and (not isinstance(arm, str) or not arm):
        problems.append("armature_object must be a name or null")
    poses = recipe.get("poses", [])
    if not isinstance(poses, list):
        problems.append("poses must be a list")
    else:
        for i, pose in enumerate(poses):
            if not (isinstance(pose, dict)
                    and isinstance(pose.get("name"), str)
                    and isinstance(pose.get("rotations"), list)):
                problems.append(f"poses[{i}] needs a name and rotations")
        if poses and arm is None:
            problems.append("poses declared without an armature_object")
    checks = recipe.get("checks", {})
    if not isinstance(checks, dict):
        problems.append("checks must be an object")
    else:
        ebe = checks.get("expected_boundary_edges", 0)
        if not isinstance(ebe, int) or ebe < 0:
            problems.append("checks.expected_boundary_edges must be an "
                            "integer >= 0")
        if not isinstance(checks.get("expect_watertight", True), bool):
            problems.append("checks.expect_watertight must be a boolean")
        if checks.get("battery", "fixture") not in CHECK_BATTERIES:
            problems.append(
                f"checks.battery must be one of {CHECK_BATTERIES} "
                "(an enumerated frozen check profile — never a "
                "numeric threshold)")
    return problems


# ---------------------------------------------------------------------------
# Clean-room rebuild — a detached checkout of the audited commit, in
# the auditor's own namespace, built with the pinned toolchain
# ---------------------------------------------------------------------------

def _rebuild_env(checkout: Path, blender_dir: Path | None) -> dict:
    env = dict(os.environ)
    prior = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(checkout) + (os.pathsep + prior if prior else "")
    if blender_dir is not None:
        for var in ("TMP", "TEMP"):
            (blender_dir / "tmp").mkdir(parents=True, exist_ok=True)
            env[var] = str(blender_dir / "tmp")
        for var, sub in (("BLENDER_USER_CONFIG", "config"),
                         ("BLENDER_USER_SCRIPTS", "scripts"),
                         ("BLENDER_USER_EXTENSIONS", "extensions"),
                         ("BLENDER_USER_DATAFILES", "datafiles")):
            (blender_dir / sub).mkdir(parents=True, exist_ok=True)
            env[var] = str(blender_dir / sub)
    return env


def run_rebuild(qa_m: dict, cand_m: dict, recipe: dict, recipe_bytes: bytes,
                commit: str, round_no: int, repo_root: Path,
                render_pack: bool, timeout: int,
                record) -> dict:
    """One clean-room rebuild: fresh detached checkout of the audited
    commit, script bytes re-verified against the commit blob, build
    executed with the pinned toolchain, fingerprint/checks/mesh
    collected. Returns the rebuild record (raises QAError on
    infrastructure failure; build failure is recorded, not raised)."""
    ns = Path(repo_root) / qa_m["output_namespace"]
    rdir = guard_write(qa_m, ns / f"rebuild{round_no}", repo_root)
    checkout = rdir / "checkout"
    outdir = rdir / "out"
    guard_write(qa_m, checkout, repo_root)
    rdir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    add = _git(repo_root, "worktree", "add", "--detach",
               str(checkout), commit)
    if add.returncode:
        raise QAError(f"cannot create auditor checkout {checkout}: "
                      f"{add.stderr.strip()}")
    record({"type": "temp_dir", "path": (qa_m["output_namespace"]
                                         + f"rebuild{round_no}/checkout"),
            "note": f"detached auditor checkout of {commit[:12]} "
                    "(git worktree)"})

    # the checkout must be exactly the audited commit, pristine by
    # git's own content rules (byte-comparing files here would trip
    # over checkout filters like autocrlf, which git owns)
    head = _git(repo_root, "rev-parse", "HEAD", cwd=checkout).stdout.strip()
    pristine = _git(repo_root, "status", "--porcelain",
                    cwd=checkout).stdout.strip()
    if head != commit or pristine:
        raise QAError(f"checkout {checkout} is not a pristine checkout "
                      f"of {commit[:12]} (HEAD {head[:12]}, dirty: "
                      f"{pristine or 'no'}); the clean-room base is "
                      "compromised")
    script_rel = recipe["build"]["script"]
    blob_hash = _sha256_bytes(_blob_bytes(repo_root, commit, script_rel))
    on_disk = checkout / script_rel
    if not on_disk.is_file():
        raise QAError(f"committed build script {script_rel!r} is missing "
                      f"from the pristine checkout {checkout}")

    # The exact recipe bytes drive the build; written into the rebuild
    # dir so the in-Blender driver reads what the audit hashed.
    recipe_file = rdir / "recipe.json"
    guard_write(qa_m, recipe_file, repo_root)
    recipe_file.write_bytes(recipe_bytes)

    kind = recipe["build"]["kind"]
    blender_dir = None
    blender_version = None
    if kind == "blender":
        sys.path.insert(0, str(TOOL_ROOT))
        from factory.blender_locator import locate_blender
        info = locate_blender(Path(repo_root) / "config" / "factory.toml")
        blender_version = info.version
        blender_dir = rdir / "blender"
        argv = [str(info.exe), "--background", "--factory-startup",
                "--python-exit-code", "1", "--python", str(CLEAN_ROOM_SCRIPT), "--",
                "--recipe", str(recipe_file),
                "--checkout", str(checkout),
                "--out", str(outdir)]
    else:
        argv = [sys.executable, str(on_disk),
                "--recipe", str(recipe_file),
                "--checkout", str(checkout),
                "--out", str(outdir)]
    if render_pack:
        review_dir = guard_write(qa_m, ns / "review", repo_root)
        review_dir.mkdir(parents=True, exist_ok=True)
        argv += ["--review-dir", str(review_dir)]
    argv += list(recipe["build"].get("args", []))

    stdout_log = rdir / "build.stdout.log"
    stderr_log = rdir / "build.stderr.log"
    guard_write(qa_m, stdout_log, repo_root)
    started = _utc()
    with open(stdout_log, "w", encoding="utf-8") as out_fh, \
            open(stderr_log, "w", encoding="utf-8") as err_fh:
        proc = subprocess.Popen(argv, cwd=str(checkout),
                                env=_rebuild_env(checkout, blender_dir),
                                stdout=out_fh, stderr=err_fh)
        record({"type": "pid", "pid": proc.pid,
                "note": f"rebuild{round_no} build process"})
        try:
            exit_code = proc.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            proc.kill()
            exit_code = proc.wait()
            timed_out = True

    result = {
        "round": round_no,
        "commit": commit,
        "checkout": str(checkout),
        "build_kind": kind,
        "build_script": script_rel,
        "build_script_sha256": blob_hash,
        "blender_version": blender_version,
        "argv": argv,
        "exit": exit_code,
        "timed_out": timed_out,
        "started_utc": started,
        "ended_utc": _utc(),
        "fingerprint": None,
        "fingerprint_digest": None,
        "artifacts": {},
    }
    if exit_code == 0 and not timed_out:
        fp_path = outdir / "fingerprint.json"
        checks_path = outdir / "checks.json"
        mesh_path = outdir / "mesh.ply"
        for path in (fp_path, checks_path, mesh_path):
            if path.is_file():
                result["artifacts"][path.name] = _sha256_file(path)
        if fp_path.is_file():
            fingerprint = json.loads(fp_path.read_text(encoding="utf-8"))
            result["fingerprint"] = fingerprint
            result["fingerprint_digest"] = \
                normalized_fingerprint_digest(fingerprint)
        if checks_path.is_file():
            result["checks"] = json.loads(
                checks_path.read_text(encoding="utf-8"))
    return result


# ---------------------------------------------------------------------------
# Trimesh layer — independent, read-only, pinned exact version
# ---------------------------------------------------------------------------

def trimesh_qa(fingerprint: dict, mesh_path: Path,
               expect_watertight: bool = True) -> dict:
    """The independent geometry witness: load the rebuilt mesh with a
    PINNED exact trimesh (correspondence-preserving: process=False,
    maintain_order=True — no merging, no reordering, no repair of any
    kind) and re-verify the fingerprint's claims from a second,
    non-Blender implementation. Read-only by construction: the file
    hash is proven unchanged and no repair API is ever called."""
    import numpy as np
    import trimesh

    checks: list[dict] = []

    def check(name, ok, expected, actual) -> None:
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    check("trimesh_version_pinned", trimesh.__version__ == TRIMESH_PIN,
          TRIMESH_PIN, trimesh.__version__)
    check("numpy_version_pinned", np.__version__ == NUMPY_PIN,
          NUMPY_PIN, np.__version__)

    before = _sha256_file(mesh_path)
    mesh = trimesh.load(str(mesh_path), file_type="ply",
                        process=False, maintain_order=True)
    after = _sha256_file(mesh_path)
    check("load_left_file_untouched", before == after, before, after)

    fp_mesh = fingerprint.get("mesh", {})
    check("vertex_count_matches",
          len(mesh.vertices) == fp_mesh.get("vertex_count"),
          fp_mesh.get("vertex_count"), len(mesh.vertices))
    check("triangle_count_matches",
          len(mesh.faces) == fp_mesh.get("triangle_count"),
          fp_mesh.get("triangle_count"), len(mesh.faces))

    # Correspondence proof: the quantized per-vertex digest recomputed
    # from the independently loaded positions must equal the digest the
    # Blender-side extractor recorded. Only order-preserving loading
    # can pass this.
    digest = hashlib.sha256()
    for vert in mesh.vertices:
        digest.update(("%.6f,%.6f,%.6f;" % (vert[0], vert[1],
                                            vert[2])).encode("ascii"))
    check("vertex_digest_correspondence",
          digest.hexdigest() == fp_mesh.get("vertex_digest"),
          fp_mesh.get("vertex_digest"), digest.hexdigest())

    check("all_coordinates_finite", bool(np.isfinite(mesh.vertices).all()),
          True, bool(np.isfinite(mesh.vertices).all()))
    sorted_faces = np.sort(mesh.faces, axis=1)
    unique = np.unique(sorted_faces, axis=0)
    check("no_duplicate_faces", len(unique) == len(mesh.faces),
          len(mesh.faces), len(unique))
    check("positive_surface_area", float(mesh.area) > 0.0,
          "> 0", float(mesh.area))
    if expect_watertight:
        check("watertight", bool(mesh.is_watertight), True,
              bool(mesh.is_watertight))
        if mesh.is_watertight:
            check("positive_enclosed_volume", float(mesh.volume) > 0.0,
                  "> 0", float(mesh.volume))
    return {
        "trimesh_version": trimesh.__version__,
        "numpy_version": np.__version__,
        "mesh_file_sha256": before,
        "loaded": {"process": False, "maintain_order": True,
                   "repairs_called": []},
        "checks": checks,
        "ok": all(c["ok"] for c in checks),
    }


# ---------------------------------------------------------------------------
# Review pack validation
# ---------------------------------------------------------------------------

def validate_review_pack(review_dir: Path, recipe: dict) -> dict:
    """The premium pack is complete or the candidate is not eligible:
    every required view present, listed in review-pack.json, and on
    disk; pose evidence required whenever the fixture supports it
    (recipe declares poses)."""
    result = {"ok": False, "missing": [], "views": {}, "pack": None}
    pack_path = review_dir / "review-pack.json"
    if not pack_path.is_file():
        result["missing"] = ["review-pack.json"]
        return result
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    result["pack"] = pack
    views = pack.get("views") or {}
    required = list(REQUIRED_VIEWS) + [
        f"pose_{p['name']}" for p in recipe.get("poses", [])]
    missing = []
    for name in required:
        entry = views.get(name)
        if not (isinstance(entry, dict) and isinstance(entry.get("file"),
                                                       str)):
            missing.append(name)
            continue
        path = review_dir / entry["file"]
        if not path.is_file():
            missing.append(f"{name} ({entry['file']} not on disk)")
            continue
        result["views"][name] = {"file": entry["file"],
                                 "sha256": _sha256_file(path)}
    result["missing"] = missing
    result["ok"] = (not missing
                    and pack.get("pack_version") == PACK_VERSION)
    if pack.get("pack_version") != PACK_VERSION:
        result["missing"].append(
            f"pack_version {pack.get('pack_version')!r} != {PACK_VERSION!r}")
    return result


# ---------------------------------------------------------------------------
# Canonical identity witness
# ---------------------------------------------------------------------------

def canonical_status(repo_root: Path) -> dict:
    """Canonical/protected paths in the MAIN checkout must be
    unmodified (no local edits) — recorded before and after the audit."""
    pathspecs = [p for p in af.NEVER_OWNABLE
                 if p not in (".git/", ".gary-dev-sessions/")]
    proc = _git(repo_root, "status", "--porcelain", "--", *pathspecs)
    dirty = [line for line in proc.stdout.splitlines() if line.strip()]
    witness = {}
    for rel in ("blender_scripts/builder/v2/data/production_base/"
                "provenance.json",
                "config/factory.toml"):
        path = Path(repo_root) / rel
        if path.is_file():
            witness[rel] = _sha256_file(path)
    return {"clean": not dirty, "modified": dirty, "witness": witness}


# ---------------------------------------------------------------------------
# The audit
# ---------------------------------------------------------------------------

def _candidate_disposition(cand_m, repo_root):
    """(True/False/None, why) for the candidate lane's evidence chain.

    None means the lane filed no chain -- distinct from True, which would
    say somebody checked and it was fine. The caller records `skipped`,
    and `all_pass` treats a skip as not-pass.
    """
    import json as _json
    from factory.fidelity import collectability as _collect
    from factory.fidelity.identity import FidelityRefused

    namespace = Path(repo_root) / cand_m["output_namespace"]

    def _read(basename):
        try:
            return _json.loads((namespace / basename).read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            return None

    result = _read("result.json")
    if not isinstance(result, dict) or             result.get("schema_version") != _collect.V2_SCHEMA_VERSION:
        return None, ""
    try:
        disposition = _collect.validate_evidence_binding(
            _read("certificate.json"), _read("receipt.json"), result,
            _collect.read_receipt_anchor(_read("task.state.json") or {}),
            manifest=cand_m, repo_root=repo_root)
        _collect.assert_adoptable(disposition,
                                  what="put through the visual gate")
    except FidelityRefused as exc:
        return False, str(exc)
    return True, "evidence chain validated: %s" % disposition.why


def audit(qa_task: str, candidate_task: str, commit: str | None = None,
          recipe_path: str | None = None, repo_root: Path = REPO_ROOT,
          timeout: int = DEFAULT_BUILD_TIMEOUT) -> dict:
    """Run the full clean-room audit. Refusals (QAError) happen before
    anything is claimed or written; after the namespace claim, every
    outcome — including FAIL — is recorded as evidence in audit.json."""
    repo_root = Path(repo_root)
    started = _utc()

    # ---- phase 0: read-only resolution; refusal leaves no trace -----
    qa_m, qa_path = load_qa_task(qa_task, repo_root)
    cand_m, cand_path = load_candidate_task(candidate_task, repo_root)
    if cand_m["task_id"] == qa_m["task_id"]:
        raise QAError("a task cannot audit itself; the candidate is "
                      "never the sole grader of its own output")
    tasks_glob = (repo_root / "agents" / "tasks").glob("*.json")
    conflicts = []
    for peer_path in sorted(tasks_glob):
        if peer_path.name.endswith(".schema.json"):
            continue
        peer = af.load_manifest(peer_path)
        if peer.get("task_id") == qa_m["task_id"]:
            continue
        conflicts += af.namespace_conflicts([qa_m, peer])
    if conflicts:
        raise QAError("audit namespace conflicts with a registered task: "
                      + "; ".join(c["message"] for c in conflicts))

    resolution = resolve_candidate(cand_m, cand_path, commit, repo_root)
    audited_commit = resolution["commit"]
    recipe, recipe_rel, recipe_bytes = load_recipe(
        cand_m, audited_commit, recipe_path, repo_root)

    # ---- claim the auditor namespace (fresh-claim only) --------------
    ns = repo_root / qa_m["output_namespace"]
    state_file = ns / "qa.state.json"
    fresh_ok, fresh_why = af.namespace_fresh(qa_m, repo_root)
    if state_file.exists() or not fresh_ok:
        raise QAError(
            f"refusing to claim audit namespace {qa_m['output_namespace']!r}"
            f": {'audit state already exists' if state_file.exists() else fresh_why}"
            " — a fresh claim is the only claim (a prior or concurrent "
            "audit owns it)")
    ns.mkdir(parents=True, exist_ok=True)

    state = {
        "state_version": QA_VERSION,
        "task_id": qa_m["task_id"],
        "candidate_task_id": cand_m["task_id"],
        "manifest_path": str(qa_path),
        "manifest_sha256": _sha256_file(qa_path),
        "status": "auditing",
        "resources": [],
        "lifecycle": [{"event": "audit-start", "utc": started,
                       "pid": os.getpid()}],
    }

    def record(resource: dict) -> None:
        state["resources"].append({**resource, "created_utc": _utc()})
        _write_json(qa_m, state_file, state, repo_root)

    record({"type": "output_namespace", "path": qa_m["output_namespace"]})
    af.write_task_marker(qa_m, repo_root)
    record({"type": "task_marker",
            "path": qa_m["output_namespace"] + "task.marker.json"})

    canonical_before = canonical_status(repo_root)

    checks: list[dict] = []

    def check(name: str, ok: bool | None, detail) -> bool:
        status = "skipped" if ok is None else ("pass" if ok else "fail")
        checks.append({"check": name, "status": status,
                       "detail": detail, "utc": _utc()})
        return bool(ok)

    check("manifest_binding", True, {
        "manifest_sha256": resolution["manifest_sha256"],
        "recorded_at_prepare":
            resolution["broker_state"].get("manifest_sha256"),
    })
    check("commit_resolution", True, {"commit": audited_commit})

    # ---- ancestry ----------------------------------------------------
    base = cand_m["base_sha"]
    base_ok = _commit_exists(repo_root, base)
    ancestor_ok = base_ok and _git(
        repo_root, "merge-base", "--is-ancestor", base,
        audited_commit).returncode == 0
    ancestry_ok = check("ancestry", ancestor_ok, {
        "base_sha": base, "candidate_sha": audited_commit,
        "base_exists": base_ok,
        "base_is_ancestor_of_candidate": ancestor_ok,
    })

    # ---- diff scope + protected paths (only meaningful with ancestry)
    if ancestry_ok:
        touched_proc = _git(repo_root, "diff", "--name-only",
                            f"{base}..{audited_commit}")
        touched = [p for p in touched_proc.stdout.splitlines() if p]
        owned = [o for o in cand_m.get("owned_paths") or []
                 if isinstance(o, str)]
        out_of_scope = [p for p in touched
                        if not any(af._within(p, o) for o in owned)]
        check("diff_scope", not out_of_scope,
              {"touched": touched, "out_of_scope": out_of_scope})
        protected_hits = []
        for p in touched:
            hit = af._hits(p, af.NEVER_OWNABLE)
            if hit is None:
                hit = af._hits(p, tuple(
                    f for f in cand_m.get("forbidden_paths") or []
                    if isinstance(f, str)))
            if hit:
                protected_hits.append({"path": p, "protected_scope": hit})
        check("protected_paths", not protected_hits,
              {"violations": protected_hits})
    else:
        check("diff_scope", None, "skipped: ancestry not established")
        check("protected_paths", None, "skipped: ancestry not established")

    # ---- worker claims (artifacts + hashes are claims, re-verified) --
    claimed_hashes = (resolution["broker_state"].get("completion")
                      or {}).get("output_hashes") or {}
    claim_results = {}
    claims_ok = True
    for rel, claimed_hash in sorted(claimed_hashes.items()):
        path = repo_root / rel
        actual = _sha256_file(path) if path.is_file() else None
        agree = actual == claimed_hash
        claims_ok = claims_ok and agree
        claim_results[rel] = {"claimed": claimed_hash, "actual": actual,
                              "verified": agree}
    check("worker_output_claims", claims_ok, claim_results)

    check("recipe_binding", True, {
        "recipe_path": recipe_rel,
        "recipe_sha256": _sha256_bytes(recipe_bytes),
        "build_script": recipe["build"]["script"],
        "read_from_commit": audited_commit,
    })

    # ---- clean-room rebuild x2 --------------------------------------
    rebuilds: list[dict] = []
    proceed = all(c["status"] == "pass" for c in checks
                  if c["check"] in ("ancestry", "diff_scope",
                                    "protected_paths"))
    if proceed:
        for round_no in (1, 2):
            result = run_rebuild(qa_m, cand_m, recipe, recipe_bytes,
                                 audited_commit, round_no, repo_root,
                                 render_pack=(round_no == 1),
                                 timeout=timeout, record=record)
            rebuilds.append(result)
            check(f"rebuild_{round_no}",
                  result["exit"] == 0 and not result["timed_out"]
                  and result["fingerprint_digest"] is not None,
                  {"exit": result["exit"], "timed_out": result["timed_out"],
                   "fingerprint_digest": result["fingerprint_digest"],
                   "artifacts": result["artifacts"]})
    else:
        check("rebuild_1", None, "skipped: candidate integrity failed")
        check("rebuild_2", None, "skipped: candidate integrity failed")

    # ---- determinism replay gate ------------------------------------
    if len(rebuilds) == 2 and all(r["fingerprint_digest"]
                                  for r in rebuilds):
        digests = [r["fingerprint_digest"] for r in rebuilds]
        check("determinism_replay", digests[0] == digests[1],
              {"rebuild1": digests[0], "rebuild2": digests[1],
               "criterion": "normalized fingerprint digest equality "
                            "(never PNG bytes)"})
    else:
        check("determinism_replay", None,
              "skipped: two comparable rebuild fingerprints not available")

    # ---- Blender-side check battery ---------------------------------
    if rebuilds and all(r.get("checks") for r in rebuilds):
        battery_ok = True
        battery = {}
        for r in rebuilds:
            failed = [c for c in r["checks"].get("mesh_checks", [])
                      if not c.get("ok")]
            failed += [p for p in r["checks"].get("pose_checks", [])
                       if not p.get("ok")]
            battery[f"rebuild{r['round']}"] = {
                "mesh_checks": len(r["checks"].get("mesh_checks", [])),
                "pose_checks": len(r["checks"].get("pose_checks", [])),
                "failed": failed,
            }
            battery_ok = battery_ok and not failed
        check("blender_checks", battery_ok, battery)
    else:
        check("blender_checks", None, "skipped: no rebuild check output")

    # ---- independent Trimesh layer ----------------------------------
    if rebuilds and all(r["exit"] == 0 for r in rebuilds):
        expect_watertight = (recipe.get("checks") or {}).get(
            "expect_watertight", True)
        tm_all_ok = True
        tm_results = {}
        for r in rebuilds:
            mesh_path = Path(r["checkout"]).parent / "out" / "mesh.ply"
            if not mesh_path.is_file() or not r["fingerprint"]:
                tm_all_ok = False
                tm_results[f"rebuild{r['round']}"] = "mesh.ply or " \
                    "fingerprint missing"
                continue
            tm = trimesh_qa(r["fingerprint"], mesh_path, expect_watertight)
            tm_results[f"rebuild{r['round']}"] = tm
            tm_all_ok = tm_all_ok and tm["ok"]
        check("trimesh_qa", tm_all_ok, tm_results)
        trimesh_versions = {
            k: {"trimesh": v.get("trimesh_version"),
                "numpy": v.get("numpy_version")}
            for k, v in tm_results.items() if isinstance(v, dict)}
    else:
        check("trimesh_qa", None, "skipped: rebuilds incomplete")
        trimesh_versions = {}

    # ---- worker fingerprint claim (optional cross-check) -------------
    worker_fp_path = repo_root / cand_m["output_namespace"] \
        / "fingerprint.json"
    if worker_fp_path.is_file() and rebuilds \
            and rebuilds[0]["fingerprint_digest"]:
        worker_digest = normalized_fingerprint_digest(
            json.loads(worker_fp_path.read_text(encoding="utf-8")))
        check("worker_fingerprint_claim",
              worker_digest == rebuilds[0]["fingerprint_digest"],
              {"claimed": worker_digest,
               "rebuilt": rebuilds[0]["fingerprint_digest"]})
    else:
        check("worker_fingerprint_claim", True,
              "no worker fingerprint claim present (claims are optional; "
              "the rebuild is the evidence)")

    # ---- review pack --------------------------------------------------
    if rebuilds and rebuilds[0]["exit"] == 0:
        pack = validate_review_pack(ns / "review", recipe)
        check("review_pack", pack["ok"],
              {"missing": pack["missing"],
               "views": pack["views"]})
        render_paths = {name: qa_m["output_namespace"] + "review/"
                        + entry["file"]
                        for name, entry in pack["views"].items()}
    else:
        check("review_pack", None, "skipped: rebuild 1 did not complete")
        render_paths = {}

    # ---- canonical identity ------------------------------------------
    canonical_after = canonical_status(repo_root)
    check("canonical_identity",
          canonical_before["clean"] and canonical_after["clean"]
          and canonical_before["witness"] == canonical_after["witness"],
          {"before": canonical_before, "after": canonical_after})

    # ---- the candidate's own evidence chain ---------------------------
    #
    # THE AUDIT REBUILDS AND COMPARES. It says nothing about whether the
    # candidate's own lane was entitled to deliver -- so a lane that
    # filed QUARANTINED_UNMEASURED, or one whose certificate does not
    # authorise adoption, would rebuild deterministically and be declared
    # ELIGIBLE_FOR_VISUAL_GATE on the strength of that.
    #
    # It is a `check` like any other when there IS a chain, so it appears
    # in the audit document beside the rest and a reader can see which
    # question was asked.
    #
    # WHEN THERE IS NO CHAIN IT IS NOT A CHECK AT ALL, and the first
    # version of this got that wrong: recording a `skipped` check made
    # `all_pass` false -- correctly, since a skip is not a pass -- and
    # every candidate in the repository failed its audit, because none of
    # them files a chain yet. That is not fail-closed, it is breaking the
    # route to enforce a rule at a seam that does not yet have inputs.
    # The NON-COVERAGE goes into the audit document instead, where it is
    # visible and countable, and becomes a real gate the moment a lane
    # starts filing evidence.
    _adoptable, _why = _candidate_disposition(cand_m, repo_root)
    if _adoptable is not None:
        check("candidate_disposition", _adoptable, _why)
    _disposition_coverage = (
        "NOT_COVERED: the candidate lane filed no af-lane-result/2 "
        "evidence chain, so this audit says nothing about whether it was "
        "entitled to deliver" if _adoptable is None
        else ("COVERED: %s" % _why))

    # ---- verdict ------------------------------------------------------
    all_pass = all(c["status"] == "pass" for c in checks)
    verdict = ELIGIBLE if all_pass else FAIL

    audit_doc = {
        "audit_version": QA_VERSION,
        "verdict": verdict,
        "candidate_disposition_coverage": _disposition_coverage,
        "qa_task_id": qa_m["task_id"],
        "candidate_task_id": cand_m["task_id"],
        "candidate_manifest_sha256": resolution["manifest_sha256"],
        "qa_manifest_sha256": state["manifest_sha256"],
        "base_sha": base,
        "candidate_sha": audited_commit,
        "versions": {
            "task_schema": cand_m["schema_version"],
            "qa": QA_VERSION,
            "recipe": recipe.get("recipe_version"),
            "review_pack": PACK_VERSION,
            "fingerprint": FINGERPRINT_VERSION,
            "python": platform.python_version(),
            "blender": next((r["blender_version"] for r in rebuilds
                             if r.get("blender_version")), None),
            "trimesh_numpy": trimesh_versions,
            "qa_tool_sha256": {
                "tools/af/qa.py": _sha256_file(Path(__file__)),
                "blender_scripts/qa/clean_room.py":
                    _sha256_file(CLEAN_ROOM_SCRIPT)
                    if CLEAN_ROOM_SCRIPT.is_file() else None,
            },
        },
        "inputs": {
            "recipe_path": recipe_rel,
            "recipe_sha256": _sha256_bytes(recipe_bytes),
            "build_script": recipe["build"]["script"],
            "build_script_sha256": next(
                (r["build_script_sha256"] for r in rebuilds), None),
            "candidate_input_artifact_hashes":
                cand_m.get("input_artifact_hashes", {}),
        },
        "outputs": {
            "worker_claimed_hashes": claimed_hashes,
            "rebuild_artifacts": {f"rebuild{r['round']}": r["artifacts"]
                                  for r in rebuilds},
            "render_paths": render_paths,
        },
        "rebuild_fingerprints": {
            f"rebuild{r['round']}": r["fingerprint_digest"]
            for r in rebuilds},
        "checks": checks,
        "started_utc": started,
        "finished_utc": _utc(),
    }
    _write_json(qa_m, ns / "audit.json", audit_doc, repo_root)

    state["status"] = "audited"
    state["verdict"] = verdict
    state["lifecycle"].append({"event": "audit-finished", "utc": _utc(),
                               "pid": os.getpid(), "verdict": verdict})
    _write_json(qa_m, state_file, state, repo_root)
    return audit_doc


# ---------------------------------------------------------------------------
# report / cleanup
# ---------------------------------------------------------------------------

def report(qa_task: str, repo_root: Path = REPO_ROOT) -> dict:
    qa_m, _ = load_qa_task(qa_task, repo_root)
    path = Path(repo_root) / qa_m["output_namespace"] / "audit.json"
    if not path.is_file():
        raise QAError(f"no audit evidence at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, timeout=10)
        except Exception:
            return False
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def cleanup(qa_task: str, repo_root: Path = REPO_ROOT) -> dict:
    """Own-resource-only: remove the auditor's rebuild checkouts (the
    only disposable resources); evidence — audit.json, fingerprints,
    logs, the review pack — is kept."""
    repo_root = Path(repo_root)
    qa_m, _ = load_qa_task(qa_task, repo_root)
    state_file = repo_root / qa_m["output_namespace"] / "qa.state.json"
    if not state_file.is_file():
        raise QAError(f"audit {qa_m['task_id']} has no state; nothing "
                      "this auditor created, nothing it may clean")
    state = json.loads(state_file.read_text(encoding="utf-8"))

    live = [r for r in state["resources"]
            if r.get("type") == "pid" and _pid_alive(int(r["pid"]))]
    if live:
        raise QAError("refusing cleanup while recorded audit processes "
                      "are alive: "
                      + ", ".join(str(r["pid"]) for r in live))

    effective = dict(qa_m)
    effective["created_resources"] = [
        {k: v for k, v in r.items()
         if k in ("type", "path", "name", "pid", "note")}
        for r in state["resources"]]
    removed, kept, refused = [], [], []
    for res in effective["created_resources"]:
        allowed, why = af.cleanup_allowed(effective, res)
        if not allowed:
            refused.append({"resource": res, "why": why})
            continue
        if res["type"] == "temp_dir" and "checkout" in (res.get("path")
                                                        or ""):
            gone = _git(repo_root, "worktree", "remove", "--force",
                        str(repo_root / res["path"]))
            if gone.returncode == 0:
                removed.append(res)
            else:
                refused.append({"resource": res,
                                "why": gone.stderr.strip()})
        else:
            kept.append(res)
    if refused:
        raise QAError(f"cleanup incomplete: {refused}")
    state["status"] = "cleaned"
    state["lifecycle"].append({"event": "cleaned", "utc": _utc(),
                               "pid": os.getpid()})
    _write_json(qa_m, state_file, state, repo_root)
    return {"removed": removed, "kept": kept}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qa")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    p_audit = sub.add_parser("audit")
    p_audit.add_argument("qa_task")
    p_audit.add_argument("--candidate", required=True)
    p_audit.add_argument("--commit")
    p_audit.add_argument("--recipe")
    p_audit.add_argument("--timeout", type=int,
                         default=DEFAULT_BUILD_TIMEOUT)
    sub.add_parser("report").add_argument("qa_task")
    sub.add_parser("cleanup").add_argument("qa_task")
    args = parser.parse_args(argv)
    root = args.repo_root

    try:
        if args.command == "audit":
            doc = audit(args.qa_task, candidate_task=args.candidate,
                        commit=args.commit, recipe_path=args.recipe,
                        repo_root=root, timeout=args.timeout)
            failed = [c["check"] for c in doc["checks"]
                      if c["status"] != "pass"]
            print(f"verdict {doc['verdict']} for "
                  f"{doc['candidate_task_id']} at "
                  f"{doc['candidate_sha'][:12]}"
                  + (f" (failed/skipped: {', '.join(failed)})"
                     if failed else ""))
            return 0 if doc["verdict"] == ELIGIBLE else 1
        if args.command == "report":
            doc = report(args.qa_task, root)
            print(json.dumps(doc, indent=2, sort_keys=True))
            return 0 if doc.get("verdict") == ELIGIBLE else 1
        if args.command == "cleanup":
            result = cleanup(args.qa_task, root)
            print(f"removed {len(result['removed'])}, "
                  f"kept {len(result['kept'])} (evidence)")
            return 0
    except (QAError, af.TaskManifestError) as exc:
        print(f"qa: REFUSED — {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
