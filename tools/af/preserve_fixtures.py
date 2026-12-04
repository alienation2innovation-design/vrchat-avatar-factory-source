# tools/af/preserve_fixtures.py
"""Extract the three local Lord Z certification fixtures (Plan 2 Task 14).

    python tools\\af\\preserve_fixtures.py --all
    python tools\\af\\preserve_fixtures.py --fixture lordz-i004-torso

Each fixture is a content-addressed array package under
`builds/_fixtures/preserve/<id>/package`, bound by a sealed
`af-preserve-fixture-manifest/1` under
`tests/fixtures/preserve/lordz/<id>/MANIFEST.json`. The manifest is what the
repository carries; the package is local, and `certfixtures.require_all`
refuses CERTIFICATION_FIXTURES_ABSENT wherever it is not.

THREE FIXTURES, TWO BLENDER RUNS.

  `lordz-source-torso`  the torso crop of the Plan 1 probe package, cut HOST
                        side by the committed `torso-crop.json` face ids. The
                        probe package IS the source measurement; re-probing
                        the scene to crop it would be a second measurement of
                        the same bytes, and `certfixtures.ORIGINAL_KINDS`
                        carries "package" for exactly this.
  `lordz-pc1-torso`     the `lb_region == torso` faces of the frozen PC1
                        shell, through the probe stage (one leased run).
  `lordz-i004-torso`    the single mesh of the i004 candidate, whole, through
                        the probe stage (one leased run).

NOTHING IS TYPED THAT CAN BE READ. The source hash comes from the committed
source-import pin, the PC1 shell's object name from `lb_retopo.common`, the
torso region code from the same table that WROTE the attribute -- checked
against the region names the PC1 run itself recorded in `s0_proxy.json`, so a
code that names no region the subject carries stops here rather than in
Blender. Every original is hashed before AND after its run, and a manifest is
refused if the two differ: this script opens immutable artefacts read-only and
has to be able to prove it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blender_scripts.authoring.lb_retopo import common as lbc  # noqa: E402
from factory.fidelity import sealed  # noqa: E402
from factory.preserve import formats  # noqa: E402
from factory.preserve.refusals import refuse  # noqa: E402

MANIFEST_SCHEMA = "af-preserve-fixture-manifest/1"
JOB_SCHEMA = "af-preserve-blender-job/1"
STAGE = "preserve_probe_stage"
STORE = "builds/_fixtures/preserve"
MANIFESTS = "tests/fixtures/preserve/lordz"

SOURCE_PIN = "contracts/components/lord-z/source-import.json"
PROBE_PACKAGE = "builds/_preserve/probe/lord-z-full-body"
TORSO_CROP = "contracts/preserve/lord-z/torso-crop.json"
PC1_BLEND = "builds/_work/lord-beeruz/0.2.0-pc-retopo/lord-beeruz-0.2.0-pc-retopo.blend"
PC1_S0_PROXY = "builds/_work/lord-beeruz/0.2.0-pc-retopo/s0_proxy.json"
I004_CANDIDATE = ("builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming/"
                  "20260912T0857294316-torso-back-pelvis-i004/candidate.blend")
I004_RECEIPT = "builds/_avatar/lord-z/runs/20260912T0857294316/torso-back-pelvis/iteration-receipt.json"

FIXTURES = ("lordz-source-torso", "lordz-pc1-torso", "lordz-i004-torso")
DIRECTIONS = 64
PROBE_TIMEOUT_S = 7200


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args) -> str:
    out = subprocess.run(("git", *args), cwd=str(REPO_ROOT), capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def _provenance() -> dict:
    """What produced this fixture, by hash as well as by commit -- the tree is
    routinely dirty while a task is being executed, and a commit alone would
    describe code that is not the code that ran."""
    return {"script": "tools/af/preserve_fixtures.py",
            "commit": _git("rev-parse", "HEAD") or None,
            "tree_dirty": bool(_git("status", "--porcelain")),
            "script_sha256": _sha(Path(__file__).resolve()),
            "stage_sha256": _sha(REPO_ROOT / "blender_scripts" / "authoring" / f"{STAGE}.py")}


def _source_sha256() -> str:
    """The protected source every fixture is measured against, from the pin."""
    pin = json.loads((REPO_ROOT / SOURCE_PIN).read_text("utf-8"))
    return pin["sources"][0]["sha256"]


def _torso_region_id() -> int:
    """The `lb_region` code for the torso, from the table that WROTE it.

    `lb_retopo.common.REGIONS` is the authority: `s0_proxy.set_int_attribute
    (proxy, "lb_region", region)` labels with those ids and `s1_scaffold` /
    `s3_limbs` carry them onto the shell. `s0_proxy.json`'s `region_counts`
    is this run's own record of which region NAMES it produced, so a name the
    subject never carried is refused here rather than in Blender."""
    rid = lbc.REGION_ID.get("torso")
    if rid is None:
        refuse("CERTIFICATION_FIXTURES_ABSENT", "lb_retopo.common.REGIONS names no torso region",
               regions=sorted(lbc.REGION_ID))
    counts = json.loads((REPO_ROOT / PC1_S0_PROXY).read_text("utf-8"))["region_counts"]
    if not counts.get("torso"):
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"the PC1 run recorded no torso vertices in {PC1_S0_PROXY}", region_counts=counts)
    return int(rid)


def _store(fixture_id: str) -> Path:
    return REPO_ROOT / Path(*STORE.split("/")) / fixture_id


def _refuse_existing(fixture_id: str, replace: bool) -> Path:
    """builds/ is immutable. A fixture is extracted once; replacing one is a
    deliberate act, and it is still never an edit in place."""
    out = _store(fixture_id) / "package"
    if (out.with_suffix(".npz").exists() or out.with_suffix(".json").exists()) and not replace:
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"{out.as_posix()} already exists; builds/ is immutable. Pass --replace only if you "
               f"mean to re-extract it, and re-commit the manifest that binds its digest",
               fixture=fixture_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _run_probe(fixture_id: str, job: dict, out: Path) -> dict:
    """One leased Blender run. The job file is `probe-job.json`: a file named
    `package.json` would be the output package's own sidecar."""
    from tools import lb_qa
    job_path = out.parent / "probe-job.json"
    job_path.write_text(json.dumps(job, indent=1, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    result = lb_qa.run_stage(STAGE, ["--job", str(job_path)], timeout=PROBE_TIMEOUT_S, quiet=False)
    if not result.get("ok"):
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"the probe stage refused the {fixture_id} extraction", fixture=fixture_id,
               result={k: v for k, v in result.items() if k != "stdout"})
    return result


# --------------------------------------------------------------------------- #
#  the three extractions
# --------------------------------------------------------------------------- #

def extract_source_torso(replace: bool) -> dict:
    """HOST side: the torso crop of the Plan 1 probe package.

    Every one of the probe's six arrays is carried across, re-indexed
    consistently, so the crop reads exactly like a probe package of the torso
    -- a fixture that dropped `reachable` or `source_face` would be a
    different measurement wearing the same name."""
    fixture_id = "lordz-source-torso"
    out = _refuse_existing(fixture_id, replace)
    sidecar = REPO_ROOT / Path(*PROBE_PACKAGE.split("/"))
    sidecar = sidecar.with_suffix(".json")
    if not sidecar.is_file():
        refuse("CERTIFICATION_FIXTURES_ABSENT", f"the Plan 1 probe package {PROBE_PACKAGE} is absent here",
               fixture=fixture_id)
    before = _sha(sidecar)
    arrays, meta = formats.read_package(REPO_ROOT / Path(*PROBE_PACKAGE.split("/")))
    crop = json.loads((REPO_ROOT / TORSO_CROP).read_text("utf-8"))
    if crop["probe_digest"] != meta["digest"]:
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"{TORSO_CROP} binds probe digest {crop['probe_digest']}, the local package is "
               f"{meta['digest']}", fixture=fixture_id)
    faces = np.asarray(crop["face_ids"], dtype=np.int64)
    if hashlib.sha256(np.ascontiguousarray(faces).tobytes()).hexdigest() != crop["sha256"]:
        # the contract seals its own face-id array; a crop is only that crop
        refuse("CERTIFICATION_FIXTURES_ABSENT", f"{TORSO_CROP}'s face ids do not hash to its sha256",
               fixture=fixture_id)
    F_all = arrays["F"]
    if faces.min() < 0 or faces.max() >= len(F_all):
        refuse("CERTIFICATION_FIXTURES_ABSENT", "the crop names faces the probe package does not carry",
               fixture=fixture_id, faces=int(len(F_all)))
    F = F_all[faces]
    used = np.unique(F)
    remap = -np.ones(len(arrays["V"]), dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    cropped = {"V": arrays["V"][used], "F": remap[F], "rgb": arrays["rgb"][used],
               "face_class": arrays["face_class"][faces], "reachable": arrays["reachable"][faces],
               "source_face": arrays["source_face"][faces]}
    if len(cropped["F"]) != crop["faces"] or len(cropped["V"]) != crop["vertices"]:
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"the crop declares {crop['faces']} faces / {crop['vertices']} vertices, the cut gives "
               f"{len(cropped['F'])} / {len(cropped['V'])}", fixture=fixture_id)
    digest = formats.write_package(out, cropped, {
        "kind": "preserve-probe-crop", "source_sha256": meta["source_sha256"],
        "scene_sha256": meta["scene_sha256"], "object": meta["object"],
        "weld_distance_m": meta["weld_distance_m"], "directions": meta["directions"],
        "basecolor_image": meta["basecolor_image"],
        "proxy_vs_source_max_m": meta["proxy_vs_source_max_m"],
        "blender_version": meta["blender_version"],
        "crop_of_digest": meta["digest"], "crop_contract": TORSO_CROP,
        "crop_face_ids_sha256": crop["sha256"], "crop_rule": crop["rule"]})
    after = _sha(sidecar)
    if after != before:
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"the probe package sidecar changed during the crop ({before} -> {after})",
               fixture=fixture_id)
    return {"fixture_id": fixture_id, "digest": digest,
            "original": {"path": sidecar.relative_to(REPO_ROOT).as_posix(), "sha256": after,
                         "kind": "package"},
            "job": {"host": True, "crop": TORSO_CROP, "probe_digest": meta["digest"],
                    "face_ids_sha256": crop["sha256"], "faces": int(len(cropped["F"])),
                    "vertices": int(len(cropped["V"]))}}


def extract_pc1_torso(replace: bool) -> dict:
    """The `lb_region == torso` faces of the frozen PC1 shell."""
    fixture_id = "lordz-pc1-torso"
    out = _refuse_existing(fixture_id, replace)
    blend = REPO_ROOT / Path(*PC1_BLEND.split("/"))
    if not blend.is_file():
        refuse("CERTIFICATION_FIXTURES_ABSENT", f"the frozen PC1 blend {PC1_BLEND} is absent here",
               fixture=fixture_id)
    before = _sha(blend)
    job = {"schema": JOB_SCHEMA, "action": "probe", "repo_root": str(REPO_ROOT),
           "source_sha256": _source_sha256(),
           "inputs": {"scene": str(blend), "scene_sha256": before,
                      "object": lbc.SHELL_OBJECT,
                      # resolved from the object's OWN material, never named
                      "basecolor_image": None,
                      # PC1 is already welded; a zero weld moves nothing and the
                      # stage proves it with proxy_vs_source_max_m
                      "weld_distance_m": 0.0, "directions": DIRECTIONS,
                      "face_ids": None,
                      "face_attribute_filter": {"name": "lb_region", "value": _torso_region_id()}},
           "outputs": {"package": str(out)}}
    _run_probe(fixture_id, job, out)
    after = _sha(blend)
    if after != before:
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"{PC1_BLEND} changed during the probe ({before} -> {after}); it is opened read-only",
               fixture=fixture_id)
    _arrays, meta = formats.read_package(out)
    return {"fixture_id": fixture_id, "digest": meta["digest"],
            "original": {"path": PC1_BLEND, "sha256": after, "kind": "blend"},
            "job": job}


def extract_i004_torso(replace: bool) -> dict:
    """The single mesh object of the i004 candidate, whole."""
    fixture_id = "lordz-i004-torso"
    out = _refuse_existing(fixture_id, replace)
    blend = REPO_ROOT / Path(*I004_CANDIDATE.split("/"))
    if not blend.is_file():
        refuse("CERTIFICATION_FIXTURES_ABSENT", f"the i004 candidate {I004_CANDIDATE} is absent here",
               fixture=fixture_id)
    receipt = REPO_ROOT / Path(*I004_RECEIPT.split("/"))
    before = _sha(blend)
    if receipt.is_file():
        # the candidate is a MEMBER of the immutable receipt; the fixture is of
        # that candidate or of nothing
        members = json.loads(receipt.read_text("utf-8"))["members"]
        want = members["candidate.blend"]["sha256"]
        if before != want:
            refuse("CERTIFICATION_FIXTURES_ABSENT",
                   f"the i004 candidate hashes {before}, its receipt binds {want}", fixture=fixture_id)
    job = {"schema": JOB_SCHEMA, "action": "probe", "repo_root": str(REPO_ROOT),
           "source_sha256": _source_sha256(),
           "inputs": {"scene": str(blend), "scene_sha256": before,
                      # null: THE mesh of the scene. The stage refuses if the
                      # candidate ever carries more than one.
                      "object": None,
                      # false: MEASURED, not assumed. i004_source_bound_torso.py:805-823
                      # gives the candidate a flat LZ_skin Principled material and samples
                      # the master's sRGB map on the SOURCE side only (lines 710-725), so
                      # this subject has no base-colour map and never had one. The stage
                      # refuses the declaration if it finds an sRGB image anyway.
                      "basecolor_image": False,
                      "weld_distance_m": 0.0, "directions": DIRECTIONS, "face_ids": None},
           "outputs": {"package": str(out)}}
    _run_probe(fixture_id, job, out)
    after = _sha(blend)
    if after != before:
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"{I004_CANDIDATE} changed during the probe ({before} -> {after}); it is opened read-only",
               fixture=fixture_id)
    _arrays, meta = formats.read_package(out)
    return {"fixture_id": fixture_id, "digest": meta["digest"],
            "original": {"path": I004_CANDIDATE, "sha256": after, "kind": "blend"},
            "job": job}


EXTRACTORS = {"lordz-source-torso": extract_source_torso,
              "lordz-pc1-torso": extract_pc1_torso,
              "lordz-i004-torso": extract_i004_torso}


def _write_manifest(record: dict) -> Path:
    fixture_id = record["fixture_id"]
    job = dict(record["job"])
    inputs = job.get("inputs")
    if isinstance(inputs, dict):
        # absolute machine paths are not provenance; the repo-relative original
        # is already bound by hash in `original`
        job["inputs"] = {k: v for k, v in inputs.items() if k != "scene"}
        job.pop("repo_root", None)
        job.pop("outputs", None)
    doc = sealed.seal({"schema": MANIFEST_SCHEMA, "fixture_id": fixture_id,
                       "original": record["original"],
                       "package": {"path": f"{STORE}/{fixture_id}/package", "digest": record["digest"]},
                       "extraction": {**_provenance(), "job": job}})
    path = REPO_ROOT / Path(*MANIFESTS.split("/")) / fixture_id / "MANIFEST.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all", action="store_true", help="extract every fixture")
    ap.add_argument("--fixture", action="append", choices=FIXTURES, default=[])
    ap.add_argument("--replace", action="store_true",
                    help="re-extract a fixture whose package already exists")
    args = ap.parse_args(argv)
    wanted = list(FIXTURES) if args.all else list(args.fixture)
    if not wanted:
        ap.error("name --all or at least one --fixture")
    from factory.preserve import certfixtures
    written = []
    for fixture_id in wanted:
        record = EXTRACTORS[fixture_id](args.replace)
        path = _write_manifest(record)
        manifest = certfixtures.load(path)
        report = certfixtures.verify(manifest, REPO_ROOT)
        written.append({"fixture_id": fixture_id, "manifest": path.relative_to(REPO_ROOT).as_posix(),
                        "package_digest": record["digest"], "original_sha256": record["original"]["sha256"],
                        "verify": report})
        print(json.dumps(written[-1], indent=1))
    certfixtures.require_all([REPO_ROOT / Path(*MANIFESTS.split("/")) / f / "MANIFEST.json"
                              for f in wanted], REPO_ROOT)
    print(f"{len(written)} fixture(s) extracted and bound")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
