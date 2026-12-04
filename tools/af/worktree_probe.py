"""AF-A0A capability probes: worktree isolation, worker imports/tests,
Blender namespacing — driven by a real agent-task manifest and the
own-resource-only cleanup rules.

Usage (from the repo root, host interpreter):
    python tools/af/worktree_probe.py run       # worktree + import/test probe
    python tools/af/worktree_probe.py blender   # namespaced Blender probe
    python tools/af/worktree_probe.py cleanup   # own-resource-only cleanup

Everything the probes learn is appended to
builds/_agents/<task-id>/evidence.json (gitignored runtime namespace;
durable conclusions are copied into docs/af-a0a-evidence.md by hand).
No canonical artifact is read for writing, ever.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gitenv  # noqa: E402
import manifest as af_manifest  # noqa: E402

REPO_ROOT = af_manifest.REPO_ROOT
TASK_ID = "af-a0a-worktree-probe"
MANIFEST_PATH = REPO_ROOT / "agents" / "tasks" / f"{TASK_ID}.json"

# Canonical identity witnesses: byte-hashes of the production revision
# pointer and the canonical body, taken before and after every probe.
CANONICAL_WITNESSES = (
    "blender_scripts/builder/v2/data/production_base/provenance.json",
    "blender_scripts/builder/v2/data/production_base/base_body.json",
)


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(cmd: list[str], cwd: Path, env: dict | None = None,
         timeout: int = 900) -> dict:
    merged = gitenv.git_env()
    if env:
        merged.update(env)
    proc = subprocess.run(cmd, cwd=str(cwd), env=merged,
                          capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "cwd": str(cwd), "extra_env": env or {},
            "exit": proc.returncode,
            "stdout_tail": proc.stdout.strip().splitlines()[-8:],
            "stderr_tail": proc.stderr.strip().splitlines()[-8:]}


def _git(*args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(cwd),
                          capture_output=True, text=True, timeout=120,
                          env=gitenv.git_env())


def _load() -> dict:
    m = af_manifest.load_manifest(MANIFEST_PATH)
    af_manifest.require_valid(m)
    return m


def _namespace(m: dict) -> Path:
    ns = REPO_ROOT / m["output_namespace"]
    ns.mkdir(parents=True, exist_ok=True)
    return ns


def _record(m: dict, key: str, payload: dict) -> Path:
    path = _namespace(m) / "evidence.json"
    evidence = {}
    if path.is_file():
        evidence = json.loads(path.read_text(encoding="utf-8"))
    evidence[key] = payload
    evidence["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime())
    path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def _canonical_state() -> dict[str, str]:
    return {rel: _sha256(REPO_ROOT / rel) for rel in CANONICAL_WITNESSES}


def probe_run() -> int:
    m = _load()
    wt = REPO_ROOT / m["worktree_path"]
    results: dict = {"task_id": m["task_id"], "checks": []}

    def check(name: str, ok: bool, detail) -> None:
        results["checks"].append({"name": name, "ok": bool(ok),
                                  "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    before_status = _git("status", "--porcelain").stdout
    before_canonical = _canonical_state()

    fresh_ok, fresh_why = af_manifest.namespace_fresh(m, REPO_ROOT)
    check("namespace ownership", True,
          fresh_why if fresh_ok else f"pre-owned: {fresh_why}")
    sha_state, sha_why = af_manifest.base_sha_status(m["base_sha"], REPO_ROOT)
    check("base sha fresh", sha_state == "ok", sha_why)

    # 1. worktree creation under the proposed project-scoped root
    add = _git("worktree", "add", m["worktree_path"], "-b", m["branch"],
               m["base_sha"])
    check("git worktree add", add.returncode == 0,
          (add.stdout + add.stderr).strip().splitlines()[-3:])
    if add.returncode:
        _record(m, "run", results)
        return 1

    # 2. repo discovery from inside the worktree
    top = _git("rev-parse", "--show-toplevel", cwd=wt)
    check("repo discovery in worktree",
          Path(top.stdout.strip()).resolve() == wt.resolve(),
          top.stdout.strip())
    wt_status = _git("status", "--porcelain", cwd=wt).stdout
    check("worktree checkout clean", wt_status.strip() == "",
          wt_status.strip().splitlines()[:5])

    # 3. the main checkout must not see the worktree (gitignored)
    after_status = _git("status", "--porcelain").stdout
    check("main checkout status unchanged", after_status == before_status,
          {"new_lines": sorted(set(after_status.splitlines())
                               - set(before_status.splitlines()))})

    # 4. import resolution — the editable-install hazard, measured
    probe_cmd = [sys.executable, "-c",
                 "import factory, sys; print(factory.__file__)"]
    plain = _run(probe_cmd, cwd=wt)
    subdir = _run(probe_cmd, cwd=wt / "tests")
    pinned = _run(probe_cmd, cwd=wt / "tests",
                  env={"PYTHONPATH": str(wt)})

    def resolved(r: dict) -> str:
        return r["stdout_tail"][-1] if r["exit"] == 0 and r["stdout_tail"] \
            else "<import failed>"

    check("import from worktree cwd", resolved(plain).startswith(str(wt)),
          resolved(plain))
    check("import hazard from subdir (expected: canonical checkout)",
          resolved(subdir).startswith(str(REPO_ROOT / "factory")),
          resolved(subdir))
    check("PYTHONPATH pin resolves to worktree",
          resolved(pinned).startswith(str(wt)), resolved(pinned))

    # 5. pytest collection isolation at the canonical root
    collect = _run([sys.executable, "-m", "pytest", "--collect-only", "-q"],
                   cwd=REPO_ROOT)
    leaked = [l for l in collect["stdout_tail"] if "worktrees" in l]
    check("root pytest ignores worktrees/", collect["exit"] == 0
          and not leaked, {"leaked": leaked})

    # 6. the unit suite runs from the worktree, imports pinned to it
    suite = _run([sys.executable, "-m", "pytest", "tests/unit", "-q"],
                 cwd=wt, env={"PYTHONPATH": str(wt)})
    check("worktree unit suite", suite["exit"] == 0, suite["stdout_tail"])

    # 7. canonical identity witnesses unchanged
    after_canonical = _canonical_state()
    check("canonical witnesses byte-identical",
          after_canonical == before_canonical, after_canonical)
    expected = m.get("input_artifact_hashes", {})
    mismatched = {rel: h for rel, h in expected.items()
                  if after_canonical.get(rel, _sha256(REPO_ROOT / rel)) != h}
    check("manifest input hashes match", not mismatched, mismatched)

    af_manifest.write_task_marker(m, REPO_ROOT)
    check("task marker written", af_manifest.read_task_marker(
        m, REPO_ROOT) is not None, str(af_manifest.task_marker_path(m,
                                                                    REPO_ROOT)))

    results["ok"] = all(c["ok"] for c in results["checks"])
    path = _record(m, "run", results)
    print(f"{'PASS' if results['ok'] else 'FAIL'} — evidence at {path}")
    return 0 if results["ok"] else 1


def probe_blender() -> int:
    m = _load()
    ns = _namespace(m)
    config = tomllib.loads((REPO_ROOT / "config" / "factory.toml")
                           .read_text(encoding="utf-8"))
    exe = Path(config["blender"]["exe"])
    results: dict = {"exe": str(exe)}
    if not exe.is_file():
        results["ok"] = False
        results["reason"] = "pinned Blender executable not present; " \
                            "probe skipped, never faked"
        _record(m, "blender", results)
        print("SKIP — pinned Blender absent")
        return 1

    temp_dir = ns / "blender-temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    out_json = ns / "blender_probe.json"
    log_out = ns / "blender_probe.stdout.log"
    log_err = ns / "blender_probe.stderr.log"
    script = ns / "blender_probe_script.py"
    script.write_text(
        "import bpy, json, sys, tempfile\n"
        "out = sys.argv[sys.argv.index('--') + 1]\n"
        "doc = {'blender_version': list(bpy.app.version),\n"
        "       'version_string': bpy.app.version_string,\n"
        "       'tempdir': tempfile.gettempdir()}\n"
        "with open(out, 'w', encoding='utf-8') as fh:\n"
        "    json.dump(doc, fh, indent=2, sort_keys=True)\n",
        encoding="utf-8")

    env = dict(os.environ)
    env["TMP"] = env["TEMP"] = str(temp_dir)
    proc = subprocess.Popen(
        [str(exe), "--background", "--factory-startup",
         "--python", str(script), "--", str(out_json)],
        cwd=str(REPO_ROOT), env=env,
        stdout=open(log_out, "w", encoding="utf-8"),
        stderr=open(log_err, "w", encoding="utf-8"))
    results["pid"] = proc.pid
    try:
        exit_code = proc.wait(timeout=300)  # timeout owned by this task
    except subprocess.TimeoutExpired:
        proc.kill()  # our recorded PID, our timeout, our kill
        exit_code = -1
        results["timed_out"] = True
    results["exit"] = exit_code

    doc = {}
    if out_json.is_file():
        doc = json.loads(out_json.read_text(encoding="utf-8"))
    results["output"] = doc
    pinned = config["blender"]["required_version"]
    results["version_ok"] = doc.get("version_string", "").startswith(pinned)
    results["temp_namespaced"] = str(temp_dir).lower() in \
        str(doc.get("tempdir", "")).lower()
    results["ok"] = (exit_code == 0 and results["version_ok"]
                     and results["temp_namespaced"])
    path = _record(m, "blender", results)
    print(f"{'PASS' if results['ok'] else 'FAIL'} — evidence at {path}")
    return 0 if results["ok"] else 1


def probe_cleanup() -> int:
    """Remove the probe worktree and branch — but ONLY through the
    own-resource-only gate; the evidence namespace is kept."""
    m = _load()
    ok = True
    for res in m.get("created_resources", []):
        allowed, why = af_manifest.cleanup_allowed(m, res)
        if not allowed:
            print(f"refused {res}: {why}")
            ok = False
            continue
        if res["type"] == "worktree":
            gone = _git("worktree", "remove", "--force", res["path"])
            print(f"worktree remove {res['path']}: exit {gone.returncode}")
            ok = ok and gone.returncode == 0
        elif res["type"] == "branch":
            gone = _git("branch", "-D", res["name"])
            print(f"branch -D {res['name']}: exit {gone.returncode}")
            ok = ok and gone.returncode == 0
        # namespace/log/marker/temp resources are evidence — kept.
    _record(m, "cleanup", {"ok": ok})
    return 0 if ok else 1


def main() -> int:
    actions = {"run": probe_run, "blender": probe_blender,
               "cleanup": probe_cleanup}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        print("usage: python tools/af/worktree_probe.py "
              f"{{{'|'.join(actions)}}}")
        return 2
    return actions[sys.argv[1]]()


if __name__ == "__main__":
    raise SystemExit(main())
