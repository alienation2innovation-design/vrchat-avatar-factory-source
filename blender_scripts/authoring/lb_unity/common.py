"""Shared machinery for the Lord Beeruz Unity export (LB-UNITY1).

Derives from the FROZEN 0.4.0-pc-face. Nothing here writes into any
frozen directory, and ``tools/lb_unity.py`` re-hashes all eight frozen
artefacts before and after every stage.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_retopo import common as retopo  # noqa: E402
from blender_scripts.authoring.lb_face import common as face  # noqa: E402

WORK = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
FACE_DIR = WORK / "0.4.0-pc-face"

#: The ORIGINAL PC master. Still frozen, still hashed before and after
#: every stage, and never written. It is the record of what was
#: published and worn, which is what makes the measured defects in it
#: evidence rather than an anecdote.
FROZEN_FACE_BLEND = FACE_DIR / "lord-beeruz-0.4.0-pc-face.blend"

RIG_DIR = WORK / "0.3.0-pc-rig"
RETOPO_DIR = WORK / "0.2.0-pc-retopo"
FROZEN_DIRS = (RETOPO_DIR, RIG_DIR, FACE_DIR)

#: WHICH MASTER IS CURRENT. Gary's instruction after the arm, hand and
#: finger forensics was to fix at source and unfreeze the PC master.
#: "Unfreeze" is done by SUCCESSION, not by overwriting: a corrected
#: master is written beside the frozen one and this pointer says which
#: is current, what it supersedes, and why. Deleting the pointer
#: reverts every downstream stage to the frozen original in one step.
CURRENT_MASTER_POINTER = WORK / "CURRENT-PC-MASTER.json"


def current_master() -> Path:
    """The PC master downstream stages should read.

    The frozen original unless a pointer names a successor. A pointer
    that names a file which is not there is an error, not a reason to
    quietly fall back -- silently building from the wrong master is the
    failure this whole mechanism exists to prevent.
    """
    if not CURRENT_MASTER_POINTER.is_file():
        return FROZEN_FACE_BLEND
    record = json.loads(
        CURRENT_MASTER_POINTER.read_text(encoding="utf-8"))
    named = Path(record["current"])
    if not named.is_absolute():
        named = REPO_ROOT / named
    if not named.is_file():
        raise SystemExit(
            f"{CURRENT_MASTER_POINTER.name} names a master that does "
            f"not exist: {named}")
    return named


#: OPT-IN CANDIDATE SOURCE. Names a blend the derivative chains should
#: build from INSTEAD of the pointer, without moving the pointer.
#:
#: WHY THIS EXISTS AND WHY IT IS SHAPED LIKE THIS. The derivative chains
#: read `current_master()`, so a PC candidate cannot be taken to Unity or
#: Quest until it is promoted -- and promotion is the last step, after a
#: human has looked at the thing. That ordering made four derivative
#: gates permanently UNMEASURED on any candidate: a build could not be
#: evidenced until it was accepted, and could not be accepted without
#: evidence.
#:
#: The rule this mechanism actually protects is in `current_master`'s own
#: docstring: "silently building from the wrong master is the failure
#: this whole mechanism exists to prevent". SILENTLY. So the override is
#: opt-in, never a fallback, and it FAILS CLOSED four ways: the variable
#: must name a file that exists; that file must have a sibling stage
#: report; the report must declare an output sha256; and that sha must
#: equal the file's actual hash. A candidate that cannot prove what it
#: is does not get built from.
#:
#: It never promotes anything. CURRENT-PC-MASTER is not read, not
#: written, and not consulted when this is set.
CANDIDATE_ENV = "LB_CANDIDATE_MASTER"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_master():
    """The declared candidate and its stage report, or None.

    Returns `(path, report)`. Raises SystemExit rather than falling back,
    because a fallback here is exactly the silent wrong-master build.
    """
    raw = (os.environ.get(CANDIDATE_ENV) or "").strip().strip('"')
    if not raw:
        return None
    named = Path(raw)
    if not named.is_absolute():
        named = REPO_ROOT / named
    if not named.is_file():
        raise SystemExit(
            f"{CANDIDATE_ENV} names a candidate that does not exist: "
            f"{named}. Refusing to fall back to the master pointer -- a "
            f"declared candidate that is absent is an error, not a "
            f"reason to build something else.")
    report_path = named.with_suffix(".json")
    if not report_path.is_file():
        raise SystemExit(
            f"{CANDIDATE_ENV} names {named.name} but there is no stage "
            f"report beside it at {report_path.name}. A candidate with "
            f"no provenance cannot be identified, so it is refused.")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(
            f"{report_path.name} is not readable JSON: {exc}") from None
    declared = str(((report.get("output") or {}).get("sha256")) or "")
    if not declared:
        raise SystemExit(
            f"{report_path.name} declares no output.sha256, so it cannot "
            f"vouch for {named.name}.")
    actual = _sha256(named)
    if declared != actual:
        raise SystemExit(
            f"PROVENANCE MISMATCH: {named.name} hashes to {actual[:12]} "
            f"but {report_path.name} declares {declared[:12]}. The "
            f"candidate on disk is not the candidate that was measured.")
    return named, report


_CANDIDATE = candidate_master()

#: What every downstream stage reads. The declared candidate when one is
#: given, otherwise the pointer. Unchanged for every ordinary build.
FACE_BLEND = _CANDIDATE[0] if _CANDIDATE else current_master()

#: What a derivative must SAY it came from. Stages embed this so an
#: artifact is never ambiguous about whether it descends from the
#: promoted master or from a candidate that was never promoted.
MASTER_PROVENANCE = {
    "derives_from": "candidate" if _CANDIDATE else "master",
    "source_blend": str(FACE_BLEND),
    "source_sha256": _sha256(FACE_BLEND) if FACE_BLEND.is_file() else None,
    "stage": (_CANDIDATE[1].get("stage") if _CANDIDATE else None),
    "candidate_env": CANDIDATE_ENV if _CANDIDATE else None,
    "current_master_pointer_moved": False,
}

ARMATURE = face.ARMATURE
SHELL = face.SHELL
EYE_L, EYE_R = face.EYE_L, face.EYE_R
TEETH_UP, TEETH_LO, TONGUE = face.TEETH_UP, face.TEETH_LO, face.TONGUE
MESH_ORDER = face.MESH_ORDER

job_from_argv = retopo.job_from_argv
write_json = retopo.write_json
announce = retopo.announce
verts_array = retopo.verts_array
world_bounds = retopo.world_bounds
triangle_count = retopo.triangle_count


def open_face() -> dict:
    """Open what this run actually descends from, read-only.

    That is `FACE_BLEND`: the declared candidate when one is given,
    otherwise the current PC master. See `current_master` and
    `candidate_master`.

    IT USED TO OPEN `current_master()` UNCONDITIONALLY, AND THAT
    MISLABELLED EVERY CANDIDATE RUN. `FACE_BLEND` already resolved the
    candidate and `MASTER_PROVENANCE` already recorded the candidate's
    path and sha256, so a candidate export read the PROMOTED MASTER's
    geometry while stamping the artifact with the CANDIDATE's
    provenance. An artifact that misstates its own source is the defect
    this whole candidate mechanism exists to prevent, and it defeated it
    from the inside.

    It also broke the determinism check that sits beside it.
    `u0_export` exports once from `open_face()` and then re-opens
    `FACE_BLEND` to export a second time and compare, because
    "deterministic" is a claim that has to be checked. With the two
    resolving differently, that comparison ran across TWO DIFFERENT
    BLENDS: it would report non-determinism that does not exist, or --
    if the two happened to agree -- certify a determinism it never
    tested.

    `tests/unit/motion/test_candidate_master.py` did assert that the
    pointer is not consulted while a candidate is held, but only around
    `candidate_master()`. The right guarantee at the wrong seam. It is
    now asserted here too.
    """
    import bpy

    source = FACE_BLEND
    if not source.is_file():
        raise SystemExit(f"source blend missing: {source}")
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    missing = [n for n in MESH_ORDER if n not in bpy.data.objects]
    if missing:
        raise SystemExit(f"{source} is missing objects: {missing}")
    return {name: bpy.data.objects[name] for name in MESH_ORDER}


def refuse_frozen(path) -> Path:
    """Guard every write. The frozen directories are not ours."""
    path = Path(path).resolve()
    for frozen in FROZEN_DIRS:
        frozen = frozen.resolve()
        if frozen == path or frozen in path.parents:
            raise SystemExit(
                f"refusing to write inside a frozen directory: {path}")
    if path == retopo.MASTER_BLEND.resolve():
        raise SystemExit("refusing to write the approved 0.1.0 master")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def source_textures() -> dict:
    """{file name: path} of the atlas the export must ship.

    The frozen 0.2.0 textures for a historical run. A replay binds its OWN
    atlas in the job (`source_textures`: name -> {path, sha256}), each
    re-hashed here: comparing a replay's shipped maps against the 0.2.0
    originals would test the wrong bytes."""
    bound = retopo._JOB.get("source_textures")
    if bound:
        out = {}
        for name, entry in sorted(bound.items()):
            path = Path(entry["path"])
            if not path.is_file() or _sha256(path) != entry["sha256"]:
                raise SystemExit(f"bound texture {name} is missing or does "
                                 f"not hash to {str(entry['sha256'])[:12]}")
            out[name] = path
        return out
    return {Path(relative).name: RETOPO_DIR / relative
            for relative in frozen_manifests()["0.2.0-pc-retopo"]["files"]
            if relative.startswith("textures/")}


def frozen_manifests() -> dict:
    if retopo._JOB.get("source_textures"):
        # a replay export binds its own atlas; the frozen dirs are still
        # re-hashed by tools/lb_unity.py around every stage, and the REPORT
        # states what this run derives from instead of 0.2.0's manifest
        return {"derives_from": MASTER_PROVENANCE,
                "source_textures": retopo._JOB["source_textures"]}
    return {
        directory.name: json.loads(
            (directory / "FROZEN.json").read_text(encoding="utf-8"))
        for directory in FROZEN_DIRS
    }
