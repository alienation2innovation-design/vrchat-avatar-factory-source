"""Lord Z Replay R1 -- re-execute the September 8 production recipe.

    python -m tools.af.lord_z_replay recipe [--timeout S]

Gary, 2026-09-26: a faithful replay of the first successful Lord Z recipe
(LB-VR1 master -> LB-PC1 retopology -> LB-RIG1 -> LB-FACE1) on the cached
original master, in a SEPARATE candidate lineage (`lord-z-replay-r1`).

This is a thin host-side sequence over what already exists -- it is not a new
orchestrator:

  * each stage runs through its own family launcher (`tools/lb_retopo.py`,
    `tools/lb_rig.py`, `tools/lb_face.py`), so the capacity-1 writer lease,
    the parent/child attestation, the frozen-artefact guards and the
    return-code/announcement join are the launchers', unchanged;
  * authority is `tools/lb_qa.require_lord_z_authority` (an OPEN writer
    iteration whose plan binds action `replay-r1-recipe` and the master) and
    the verdict is `tools/lb_qa.source_postflight` (derivation RECIPE_REPLAY,
    `factory/qa/sourcegate._recipe_replay`), both BEFORE and AFTER as for
    every Lord Z launch;
  * the recipe -- each family's code commit, the three sha-pinned common.py
    overlays that carry the job-bound input, and every stage's exact
    parameters with where they came from -- is the project package's
    (`avatar-projects/lord-z/PROJECT.json` writer `replay-r1-recipe`), never
    this file's.

WHAT "FAITHFUL" MEANS HERE. The stage code is a `git archive` of the family's
freeze commit, not today's tree (several retopology stages have changed since
the freeze). Each family consumes its predecessor's EXACT deliverable by path
and sha256 (`input_blend`/`input_sha256`, verified inside Blender by
`lb_retopo.common.bound_input`). Every stage log must show the code it loaded
came from its snapshot (`<<<LBCODE>>>`), or the run is refused.

It writes only under `builds/_work/lord-z-replay-r1/` into a directory that
must not exist yet. It never writes a historical directory, never promotes,
and certifies what was DONE -- appearance is Gary's.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle import iteration as LI  # noqa: E402
from factory.components import catalog  # noqa: E402

RECIPE_ACTION = "replay-r1-recipe"
CANDIDATE_LINEAGE = "lord-z-replay-r1"
REPLAY_ROOT = REPO_ROOT / "builds" / "_work" / CANDIDATE_LINEAGE
MASTER_SOURCE_ID = "meshy-master-blend"
CODE_MARKER, MARKER_END = "<<<LBCODE>>>", "<<<END>>>"

#: family -> (launcher module, snapshot package dirs, input-dir job key).
#: The input-dir key is the launcher's informational pointer to its
#: predecessor; a replay rebinds it to the replay's own predecessor so the
#: job never names a historical directory it did not read.
FAMILIES = {
    "retopo": ("tools.lb_retopo", ("lb_retopo",), None),
    "rig": ("tools.lb_rig", ("lb_retopo", "lb_rig"), "frozen_dir"),
    "face": ("tools.lb_face", ("lb_retopo", "lb_rig", "lb_face"), "rig_dir"),
}


class ReplayError(SystemExit):
    """The replay cannot proceed honestly; nothing further is launched."""


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path, root) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


# --- the recipe, from the package ---------------------------------------------

def recipe_work(repo_root=REPO_ROOT) -> dict:
    """The canonical work the package derives for the recipe action now."""
    from factory.avatar import project as P
    proj = P.load_project(repo_root, catalog.AVATAR_ID)
    master = P.source(proj, MASTER_SOURCE_ID)
    return P.work_request(proj, RECIPE_ACTION, repo_root=repo_root,
                          subject_sha256=master["sha256"])


def build_job(staging: Path, operation_id: str, repo_root=REPO_ROOT) -> dict:
    """The Lord Z job for the whole recipe launch, stamped from the package."""
    from factory.avatar import project as P
    proj = P.load_project(repo_root, catalog.AVATAR_ID)
    master = P.source(proj, MASTER_SOURCE_ID)
    job = {
        "schema": "af-lord-z-replay-job/1",
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "candidate_lineage": CANDIDATE_LINEAGE,
        "action": RECIPE_ACTION,
        "operation_id": operation_id,
        "subject": {"path": master["path"], "sha256": master["sha256"]},
        "repo_root": str(repo_root),
        "staging": str(staging),
        "receipt": str(staging / "receipt.json"),
    }
    return LI.stamp_work(repo_root, job)


# --- code snapshots ---------------------------------------------------------

def snapshot_code(family: dict, dest: Path, repo_root=REPO_ROOT) -> dict:
    """`git archive` the family's packages at its bound commit into `dest`,
    then lay the sha-pinned overlays over it. Returns {relpath: sha256} of
    every file in the snapshot. Refuses an overlay whose working-tree bytes
    are not the ones the recipe pins."""
    commit = family["code_commit"]
    # a family may name its own snapshot paths (the hand family runs scripts
    # from several packages); the Sept 8 families snapshot their lb_* packages
    paths = family.get("snapshot_paths") or [
        f"blender_scripts/authoring/{p}" for p in FAMILIES[family["family"]][1]]
    proc = subprocess.run(["git", "archive", "--format=tar", commit, *paths],
                          cwd=repo_root, capture_output=True)
    if proc.returncode != 0:
        raise ReplayError(f"git archive {commit} failed: "
                          f"{proc.stderr.decode(errors='replace')[:400]}")
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        tar.extractall(dest, filter="data")
    for rel, want in sorted((family.get("overlay") or {}).items()):
        src = Path(repo_root) / rel
        got = sha256_file(src) if src.is_file() else None
        if got != want:
            raise ReplayError(
                f"overlay {rel} hashes {str(got)[:12]}, the recipe pins "
                f"{want[:12]}: the input-binding code changed since the recipe "
                f"was bound; re-bind it in the project package, never here")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    # data paths (the master, the historical dirs the guards re-hash) resolve
    # from the repository, never from inside the snapshot (lb_retopo.common
    # `_data_root`); the first replay attempt failed exactly there
    (dest / ".af-code-snapshot.json").write_text(json.dumps(
        {"data_root": str(Path(repo_root).resolve()), "code_commit": commit,
         "family": family["family"]}, indent=2), encoding="utf-8")
    return {_rel(p, dest): sha256_file(p)
            for p in sorted(dest.rglob("*.py"))}


def code_path_from_log(log_path) -> str | None:
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    if CODE_MARKER not in text:
        return None
    return text.split(CODE_MARKER, 1)[1].split(MARKER_END, 1)[0].strip()


# --- the run ------------------------------------------------------------------

def run_family(family: dict, out_dir: Path, code_dir: Path, input_blend,
               input_sha, *, run_id: str, timeout: int, source=None) -> dict:
    """Run one bound family, in recipe order. Stops at the first production
    stage that does not PASS (the next stage would consume a bad output)."""
    import importlib
    name = family["family"]
    launcher_name, _packages, input_dir_key = FAMILIES[name]
    launcher = importlib.import_module(launcher_name)
    stage_dir = code_dir / "blender_scripts" / "authoring" / f"lb_{name}"
    rebinding = {"candidate_lineage": CANDIDATE_LINEAGE}
    if input_blend is not None:
        rebinding.update(input_blend=Path(input_blend).as_posix(),
                         input_sha256=input_sha)
        rebinding[input_dir_key] = Path(input_blend).parent.as_posix()
    undeclared = sorted(set(rebinding) - set(family["rebinding_keys"]))
    if undeclared:
        raise ReplayError(f"family {name!r} would rebind {undeclared}, which the "
                          f"recipe does not declare")
    record = {"family": name, "code_commit": family["code_commit"],
              "overlay": family.get("overlay") or {},
              # the FIRST family consumes the approved source itself, which its
              # launcher re-hashes around every stage (checked below per stage);
              # attempt 2 left this None and its postflight rightly refused
              "input": ({"path": Path(input_blend).as_posix(), "sha256": input_sha}
                        if input_blend is not None else
                        {"path": Path(source[0]).as_posix(), "sha256": source[1]}
                        if source else None),
              "stages": [], "deliverable": None, "halted": None}
    for bs in family["stages"]:
        stage = bs["stage"]
        overrides = dict(bs["params"])
        overrides.update(rebinding)
        result = launcher.run_stage(stage, out_dir, overrides, timeout, True,
                                    run_id, stage_dir=stage_dir)
        job_path = out_dir / "_jobs" / f"{stage}.job.json"
        code = code_path_from_log(result["log"])
        entry = {"stage": stage, "role": bs["role"],
                 "job": {"path": job_path.as_posix(),
                         "sha256": sha256_file(job_path)},
                 "stage_outcome": result.get("stage_outcome"),
                 "stage_returncode": result.get("stage_returncode"),
                 "stage_outcome_decided_by": result.get("stage_outcome_decided_by"),
                 "announced": result.get("announced"),
                 "code_path": code,
                 "log": result["log"]}
        if "master_sha256_before" in result:
            entry["source_sha256_before"] = result["master_sha256_before"]
            entry["source_sha256_after"] = result["master_sha256_after"]
        record["stages"].append(entry)
        if source and "master_sha256_before" in result and not (
                result["master_sha256_before"] == result["master_sha256_after"]
                == source[1]):
            record["halted"] = f"{name}.{stage} did not read the bound source unchanged"
            break
        snapshot_root = code_dir.resolve().as_posix()
        if code is None or not Path(code).resolve().as_posix().startswith(snapshot_root):
            record["halted"] = (f"{name}.{stage} loaded its code from {code!r}, "
                                f"not the snapshot {snapshot_root}")
            entry["stage_outcome"] = "FAIL"
            break
        if bs["role"] == "production" and entry["stage_outcome"] != "PASS":
            record["halted"] = f"production stage {name}.{stage} is {entry['stage_outcome']}"
            break
    if record["halted"] is None:
        deliverable = out_dir / family["deliverable"]
        if not deliverable.is_file():
            record["halted"] = f"family {name!r} left no {family['deliverable']}"
        else:
            record["deliverable"] = {"path": deliverable.as_posix(),
                                     "sha256": sha256_file(deliverable)}
    return record


def run_recipe(*, timeout: int = 7200, repo_root=REPO_ROOT) -> dict:
    from tools import lb_qa
    from factory.avatar import project as P
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    staging = REPLAY_ROOT / f"recipe-{run_id}"
    if staging.exists():
        raise ReplayError(f"{staging} exists; a replay never writes into an "
                          f"existing directory")
    operation_id = f"lord-z-replay-r1-{run_id}"
    staging.mkdir(parents=True)
    job = build_job(staging, operation_id, repo_root)
    job_path = staging / "job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    # FAIL CLOSED before any Blender process exists
    authority = lb_qa.require_lord_z_authority("lord_z_replay", ["--job", str(job_path)],
                                               repo_root)
    started = time.time()
    master = P.source(P.load_project(repo_root, catalog.AVATAR_ID), MASTER_SOURCE_ID)
    master_path = Path(repo_root) / master["path"]
    before = sha256_file(master_path)
    families, previous = [], None
    for family in job["acceptance"]["recipe"]["families"]:
        name = family["family"]
        code_dir = staging / "_code" / name
        manifest = snapshot_code(family, code_dir, repo_root)
        (staging / "_code" / f"{name}.manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        record = run_family(family, staging / name, code_dir,
                            previous[0] if previous else None,
                            previous[1] if previous else None,
                            run_id=run_id, timeout=timeout,
                            source=None if previous else (master_path, before))
        families.append(record)
        if record["halted"]:
            break
        previous = (record["deliverable"]["path"], record["deliverable"]["sha256"])
    after = sha256_file(master_path)
    last = families[-1].get("deliverable") if families else None
    receipt = {
        "schema": "af-lord-z-replay-receipt/1",
        "operation_id": operation_id, "action": RECIPE_ACTION,
        "candidate_lineage": CANDIDATE_LINEAGE,
        "writer_iteration": authority.get("iteration_id") if authority else None,
        "candidate": last,
        "recipe_replay": {"source_guard": {"before": before, "after": after},
                          "families": families},
        "not_a_verdict": "certifies what was executed and consumed; appearance, "
                         "promotion and publishing are separate human decisions",
    }
    (staging / "receipt.json").write_text(json.dumps(receipt, indent=2),
                                          encoding="utf-8")
    postflight = lb_qa.source_postflight(job, started)
    result = {"staging": staging.as_posix(), "operation_id": operation_id,
              "halted": next((f["halted"] for f in families if f["halted"]), None),
              "candidate": last, "source_postflight": postflight,
              "stages": [{"family": f["family"], "stage": s["stage"], "role": s["role"],
                          "stage_outcome": s["stage_outcome"],
                          "stage_returncode": s["stage_returncode"]}
                         for f in families for s in f["stages"]]}
    (staging / "result.json").write_text(json.dumps(result, indent=2),
                                         encoding="utf-8")
    return result


# --- CLI stages (the hand family) under the same lease and attestation -------

def run_cli_stage(script: Path, args: list, *, out_dir: Path, stage: str, run_id: str,
                  source_path=None, timeout: int = 7200, repo_root=REPO_ROOT,
                  lane_prefix: str = "lord_z_replay",
                  launcher: str = "tools/af/lord_z_replay.py") -> dict:
    """Run one argv-driven Blender stage exactly as the family launchers do:
    capacity-1 WriterLease across the subprocess, `attest.spawn_blender`
    parent/child attestation, and the stdout kept as the stage log.
    `lane_prefix`/`launcher` only LABEL the lease and the attestation (the
    generic `tools/af/region_family.py` names itself); nothing else varies."""
    from factory.supervisor import attest
    from factory.supervisor.lease import WriterLease
    from tools.lb_retopo import blender_exe
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attest_dir = out_dir / "_attest"
    started = time.time()
    with WriterLease(repo_root, holder=lane_prefix + ":" + stage):
        proc, _parent, child_path = attest.spawn_blender(
            blender_exe=blender_exe(), script=Path(script), args=[str(x) for x in args],
            run_id=run_id, lane=lane_prefix + ":" + stage, stage=stage,
            launcher=launcher, source_path=source_path,
            out_dir=attest_dir, repo_root=repo_root, timeout=timeout, python_exit_code=17)
    attestation = attest.verify_paths(attest_dir / f"{stage}.parent-attestation.json", child_path)
    log = out_dir / "_logs" / f"{stage}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"$ {script} {' '.join(str(x) for x in args)}\nrc={proc.returncode}\n"
                   f"--- stdout ---\n{proc.stdout_text}\n", encoding="utf-8")
    return {"stage": stage, "script": Path(script).as_posix(), "returncode": proc.returncode,
            "seconds": round(time.time() - started, 1), "log": log.as_posix(),
            "transaction_attestation": attestation["transaction_attestation"],
            "lease_held_across_subprocess": attestation["lease_held_across_subprocess"]}


# --- reproducibility: the replay against the historical run --------------------

def _leaves(value, prefix=""):
    """{dotted path: number|str|bool} of a JSON document's scalar leaves."""
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(_leaves(v, f"{prefix}{k}."))
    elif isinstance(value, list) and len(value) <= 64:
        for i, v in enumerate(value):
            out.update(_leaves(v, f"{prefix}{i}."))
    elif isinstance(value, (int, float, bool, str)) or value is None:
        out[prefix[:-1]] = value
    return out


#: Leaves that legitimately differ between any two runs: where they ran, when,
#: how long they took, and the hashes/paths of files that embed those facts.
_VOLATILE = ("seconds", "wall_seconds", "path", "blend", "sheet", "sheets",
             "contact_sheet", "wireframe_sheet", "images", "out_dir", "utc",
             "frozen", "bound_input", "log", "board", "proxy_blend")


def _volatile(path: str) -> bool:
    parts = path.split(".")
    return any(p in _VOLATILE or p.endswith("_seconds") or p.endswith("_path")
               for p in parts)


def compare_reports(historical: Path, replay: Path, *, rel_tol=1e-6) -> dict:
    """Every non-volatile scalar the historical stage report states, against the
    replay's. Numbers compare with a relative tolerance; nothing is averaged."""
    h = _leaves(json.loads(historical.read_text(encoding="utf-8")))
    r = _leaves(json.loads(replay.read_text(encoding="utf-8")))
    same, differs, only_h, only_r = 0, [], [], []
    for key in sorted(set(h) | set(r)):
        if _volatile(key):
            continue
        if key not in r:
            only_h.append(key)
            continue
        if key not in h:
            only_r.append(key)
            continue
        a, b = h[key], r[key]
        if (isinstance(a, (int, float)) and isinstance(b, (int, float))
                and not isinstance(a, bool) and not isinstance(b, bool)):
            if abs(a - b) <= rel_tol * max(1.0, abs(a), abs(b)):
                same += 1
            else:
                differs.append({"key": key, "historical": a, "replay": b})
        elif a == b:
            same += 1
        elif all(isinstance(v, str) and (":\\" in v or ":/" in v or v.startswith("/"))
                 for v in (a, b)) and Path(a).name == Path(b).name:
            continue           # the same file in a different run directory
        else:
            differs.append({"key": key, "historical": a, "replay": b})
    return {"historical": historical.as_posix(), "replay": replay.as_posix(),
            "identical_leaves": same, "differing": differs,
            "only_historical": only_h, "only_replay": only_r}


def compare_images(historical: Path, replay: Path) -> dict:
    """Byte identity, then pixel statistics on the raw channels."""
    import numpy as np
    from PIL import Image
    out = {"historical": historical.as_posix(), "replay": replay.as_posix(),
           "historical_sha256": sha256_file(historical),
           "replay_sha256": sha256_file(replay)}
    out["byte_identical"] = out["historical_sha256"] == out["replay_sha256"]
    a = np.asarray(Image.open(historical)).astype(np.float64)
    b = np.asarray(Image.open(replay)).astype(np.float64)
    out["shape"] = {"historical": list(a.shape), "replay": list(b.shape)}
    if a.shape != b.shape:
        out["comparable"] = False
        return out
    scale = 65535.0 if a.max() > 255 or b.max() > 255 else 255.0
    diff = np.abs(a - b) / scale
    per_px = diff.max(axis=-1) if diff.ndim == 3 else diff
    out.update(comparable=True,
               mean_abs_diff=round(float(diff.mean()), 6),
               p99_abs_diff=round(float(np.percentile(per_px, 99)), 6),
               max_abs_diff=round(float(per_px.max()), 6),
               fraction_pixels_over_2_of_255=round(float((per_px > 2 / 255).mean()), 6))
    return out


HISTORICAL = {"retopo": "0.2.0-pc-retopo", "rig": "0.3.0-pc-rig", "face": "0.4.0-pc-face"}


def compare_replay(staging: Path, repo_root=REPO_ROOT) -> dict:
    """The replay's stage reports and atlas against the historical run.
    READ-ONLY; a difference is reported, never corrected or hidden."""
    staging = Path(staging)
    base = Path(repo_root) / "builds" / "_work" / "lord-beeruz"
    out = {"schema": "af-lord-z-replay-comparison/1", "staging": staging.as_posix(),
           "reports": {}, "textures": {}, "deliverables": {}}
    receipt = json.loads((staging / "receipt.json").read_text(encoding="utf-8"))
    for fam in receipt["recipe_replay"]["families"]:
        name = fam["family"]
        hdir, rdir = base / HISTORICAL[name], staging / name
        for st in fam["stages"]:
            hr, rr = hdir / f"{st['stage']}.json", rdir / f"{st['stage']}.json"
            if hr.is_file() and rr.is_file():
                out["reports"][f"{name}.{st['stage']}"] = compare_reports(hr, rr)
            else:
                out["reports"][f"{name}.{st['stage']}"] = {
                    "compared": False, "historical_exists": hr.is_file(),
                    "replay_exists": rr.is_file()}
        if fam.get("deliverable"):
            frozen = json.loads((hdir / "FROZEN.json").read_text(encoding="utf-8"))
            hist_sha = next((v["sha256"] for k, v in frozen["files"].items()
                             if k.endswith(".blend")), None)
            out["deliverables"][name] = {"historical_sha256": hist_sha,
                                         "replay_sha256": fam["deliverable"]["sha256"],
                                         "byte_identical": hist_sha == fam["deliverable"]["sha256"]}
    for png in sorted((base / "0.2.0-pc-retopo" / "textures").glob("*.png")):
        mine = staging / "retopo" / "textures" / png.name
        out["textures"][png.name] = (compare_images(png, mine) if mine.is_file()
                                     else {"replay_exists": False})
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("recipe", help="run the bound recipe end to end")
    p.add_argument("--timeout", type=int, default=7200,
                   help="per-stage Blender timeout, seconds")
    st = sub.add_parser("stage", help="run one argv-driven stage under the lease "
                                      "(requires an OPEN Lord Z writer iteration)")
    st.add_argument("script")
    st.add_argument("--out", required=True)
    st.add_argument("--source-path")
    st.add_argument("rest", nargs=argparse.REMAINDER)
    c = sub.add_parser("compare", help="read-only: a replay against the historical run")
    c.add_argument("staging")
    c.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "stage":
        # a writer without a live iteration is refused, as at every Lord Z launch
        LI.require_open(REPO_ROOT, catalog.AVATAR_ID, kind="writer")
        rest = args.rest[1:] if args.rest and args.rest[0] == "--" else args.rest
        result = run_cli_stage(Path(args.script), rest, out_dir=Path(args.out),
                               stage=Path(args.script).stem,
                               run_id=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                               source_path=args.source_path)
        print(json.dumps(result, indent=2))
        return 0 if result["returncode"] == 0 else 1
    if args.cmd == "compare":
        result = compare_replay(Path(args.staging))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        summary = {k: (len(v.get("differing", [])) if v.get("differing") is not None
                       else "not compared") for k, v in result["reports"].items()}
        print(json.dumps({"reports_differing_leaves": summary,
                          "deliverables": result["deliverables"],
                          "textures": {k: {kk: v.get(kk) for kk in
                                           ("byte_identical", "mean_abs_diff",
                                            "fraction_pixels_over_2_of_255")}
                                       for k, v in result["textures"].items()}},
                         indent=2))
        return 0
    if args.cmd == "recipe":
        result = run_recipe(timeout=args.timeout)
        print(json.dumps(result, indent=2))
        ok = (result["halted"] is None
              and result["source_postflight"]["verdict"] == "PASS")
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
