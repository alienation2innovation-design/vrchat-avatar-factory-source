"""Recompilation-DURING-PLAYBACK test for AF Review's lifecycle (drives the RUNNING editor; never a second editor; no lease).

    python recompile_test.py --scenario held|tour|invalid-camera|removed|inflight [--cycles N (1..10)] [--baseline ID ...] [--restore]

Per scenario: verify the editor is idle (no command queued or running: wait for others' commands to drain and record any in-flight ids),
set up a state with the four candidates current/canda/gesture/normalmap (+ any others already loaded), take BEFORE evidence (lifecycle
op, rehash, screenshot, and -- for every scenario but `tour` -- STRUCTURED NUMERIC `inspect` snapshots of the neutral pose and of the held pose),
make a whitespace-only change to a comment in Assets/AFReview/Runtime/AFReviewLayers.cs, ask the editor to recompile (`recompile` op), wait for
the reload, then take AFTER evidence and compare; scan the editor log written since the start for NullReference / IndexOutOfRange /
ArgumentOutOfRange with AFReview frames. `--restore` reverts the script byte-for-byte and recompiles.

NUMERIC CHECKS (labels and screenshots are presentation; these are the evidence), all ROOT-RELATIVE, tolerances in TOL below:
  * neutral baseline healthy BEFORE the first reload (same-FBX baseline restDelta ~ 0, neutral strain ~ 0, hips near the root, translation invariance)
  * held pose geometry (muscles, body pose, bone transforms, blendshapes, bind baseline) identical before vs after each reload
  * neutral return (`state Neutral` after the reload) identical to the pre-reload neutral: a held pose recaptured as neutral FAILS here
  * the explicitly designated PLAIN baseline (muscle-driven, same FBX AND same Humanoid signature; default baseline-nm) keeps restDelta ~ 0; controller-driven
    candidates (gesture) are compared only with THEIR OWN earlier reading, with the controller still driving and settled (the recorded 1.9527 / 1.4578 drifts FAIL)
  * malformed / empty / non-finite / duplicated evidence FAILS (validate_snapshot), it never compares as equal; every renderer needs BOTH a blendshape and a bind record
  * NEUTRAL HEALTH is measured against the solved READBACK of the freshly SET neutral (restReadback), not against the desired command (restMuscles): the Humanoid solver
    does not return exactly what it was given (~0.03 here). The desired command stays immutable (restImmutable/restSha) and is compared across reloads separately, so a held
    pose recaptured as neutral changes BOTH arrays and still fails neutral_return, while tolerances are not loosened
  * controller-driven candidates keep their controller AND Humanoid identity (controller asset + sha, animator controller name, avatar asset, Humanoid signature) across the reload
  * wait_idle never calls a running command abandoned because of its age; a timeout refuses without recompiling and never requeues: reattach to the id with review_cmd --wait-id
  * repeated reloads (`held` runs 2 cycles by default) do not accumulate drift: every cycle is compared with the ORIGINAL before-state
Evidence goes to out/recompile/<scenario>/ (json + logs + shots + inspect_*.json). Exit 0 = every check passed.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import REPO, TOOLS, PROJECT, WORK  # noqa: E402
HERE = WORK
from tools.af.unity_review import review_cmd as rc  # noqa: E402

SCRIPT = PROJECT / "Assets/AFReview/Runtime/AFReviewLayers.cs"
ORIG = HERE / "out/recompile/AFReviewLayers.cs.original"
LOG = HERE / "unity-gui.log"
CMD = rc.CMD
# The visible test set: current + its PLAIN muscle-driven same-rig baseline (both need measured strain) + the controller-driven `gesture` variant + `canda`.
FOUR = ["current", "baseline-nm", "gesture", "canda"]
DEFAULT_BASELINES = ["baseline-nm"]
MAX_CYCLES = 10
IDLE_TIMEOUT = 900.0            # seconds; real inspect commands take >2 minutes on a cold cache
CMD_TIMEOUT = 120.0
INSPECT_TIMEOUT = 900.0
MIN_TILE_PX = 200
QUAT_NORM_TOL = 1e-3
REQUIRED_BONES = ["Hips", "Head", "LeftUpperArm", "LeftLowerArm", "LeftHand", "RightUpperArm", "RightLowerArm", "RightHand"]
# mirror of InspectBones in AFReviewCommands.cs: every one must be either sampled or DECLARED absent (absentBones)
SAMPLED_BONES = ["Hips", "Spine", "Chest", "UpperChest", "Neck", "Head", "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand", "LeftIndexProximal", "LeftThumbProximal", "LeftLittleProximal",
                 "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand", "RightIndexProximal", "RightThumbProximal", "RightLittleProximal",
                 "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot"]
BAD = re.compile(r"(NullReferenceException|IndexOutOfRangeException|ArgumentOutOfRangeException)[^\n]*\n((?:[^\n]*\n){0,14})")
INSPECT_SCHEMA = "af-review-inspect/1"
HELD_POSE, HELD_GESTURE = "Elbow 120", 1      # Elbow 120 + native Fist (gesture id 1 on both hands)

# Tolerances for numeric comparison. Muscles are normalised (about -1..1); positions are metres, ROOT-RELATIVE; angles are degrees.
# Same-state readings of the same candidate repeat to ~1e-5, so these are generous against noise and tiny against the defects
# (the recorded rest drift is 1.9527 muscle units; the translation defect is metres).
TOL = {"muscle": 2e-3, "pos_m": 2e-3, "rot_deg": 0.25, "blendshape": 0.01, "strain": 2e-3, "rest_delta": 2e-3, "round_trip_m": 0.01, "hips_near_root_m": 0.5, "held_min": 0.05}


def log_size():
    with open(LOG, "rb") as f:
        f.seek(0, 2)
        return f.tell()


def log_since(offset):
    with open(LOG, "rb") as f:
        f.seek(offset)
        return f.read().decode("utf-8", "replace")


def queue_state():
    """(queued command files, running command files that have NO result yet). A running file whose <id>.result.json exists is settled: either it finished
    (the rename to .done is pending) or the lifecycle answered it with an INTERRUPTED receipt. Age plays NO part: a command that has been running for ten
    minutes is running."""
    queued = sorted(p.name for p in CMD.glob("*.json") if not p.name.endswith(".result.json") and ".rejected-" not in p.name)
    running = []
    for p in sorted(CMD.glob("*.json.running")):
        stem = p.name[:-len(".json.running")]
        if not (CMD / (stem + ".result.json")).exists():
            running.append(p.name)
    return queued, running


class EditorBusy(SystemExit):
    pass


def wait_idle(timeout=IDLE_TIMEOUT):
    """Others (Codex, root) may be driving this editor. Idle means NO queued command and NO running command without a result (see queue_state). Nothing is
    ever inferred from a file's age, nothing is cancelled, killed or requeued. On timeout this REFUSES (exit != 0) so that no recompile happens under someone
    else's command; the ids are named so the owner can reattach (review_cmd --wait-id <id>)."""
    t0 = time.time()
    seen = set()
    last = ([], [])
    while time.time() - t0 < timeout:
        queued, running = queue_state()
        last = (queued, running)
        seen.update(queued + running)
        if not queued and not running:
            return sorted(seen)
        time.sleep(1)
    ages = {n: int(time.time() - (CMD / n).stat().st_mtime) for n in last[0] + last[1] if (CMD / n).exists()}
    raise EditorBusy("editor not idle after %ds: not recompiling under someone else's command. queued/running (age s, informational only): %s. Nothing was cancelled or requeued; "
                     "wait for those ids (python -m tools.af.unity_review.review_cmd --wait-id <id>) and retry." % (timeout, ages or sorted(seen)))


def submit_and_wait(ops, label, total_timeout, slice_timeout=60.0):
    """Submit ONCE and wait for that id, reattaching across wait slices. A slow command (cold inspect) is never resubmitted; the returned result may be an
    error result (status != ok) which the caller interprets. Raises EditorBusy-style SystemExit only when the total budget is spent, naming the live id."""
    cid = rc.submit(ops, cmd_dir=CMD, label=label)
    deadline = time.time() + total_timeout
    while True:
        try:
            return rc.wait_result(cid, cmd_dir=CMD, timeout=max(0.2, min(slice_timeout, deadline - time.time()))), cid
        except rc.CommandTimeout:
            if time.time() >= deadline:
                raise SystemExit("command %s (%s) has no result after %ds. It was NOT cancelled and NOT resubmitted: reattach with "
                                 "python -m tools.af.unity_review.review_cmd --wait-id %s" % (label, cid, total_timeout, cid))


def cmd(ops, label, timeout=CMD_TIMEOUT):
    budget = max(timeout, INSPECT_TIMEOUT) if any(o.get("op") == "inspect" for o in ops) else timeout
    r, _ = submit_and_wait(ops, label, budget)
    if r.get("status") != "ok":
        raise SystemExit("command %s failed: %s" % (label, r.get("error")))
    return r


def facts(res):
    d = {}
    for n in res["notes"]:
        k, _, v = n.partition("=")
        d[k] = v
    return d


def lifecycle(label):
    return facts(cmd([{"op": "lifecycle"}], label))


# ---------------------------------------------------------------- numeric evidence: pure functions (host-testable, no editor)
#
# EVERY evaluator validates the snapshot STRUCTURE first (validate_snapshot). Missing, empty, duplicated, non-finite or inconsistent evidence is a
# FAILURE of the evidence, never an empty comparison that passes. Only then are numbers compared.

class SnapshotInvalid(ValueError):
    pass


def load_inspect(res):
    """The one `inspect` JSON a command result points at. Refuses a missing file, several files, bad JSON or another schema."""
    paths = [Path(f) for f in res.get("files", []) if Path(f).parent.name == "inspect" and str(f).endswith(".json")]
    if len(paths) != 1:
        raise ValueError("expected exactly one inspect file in the result, found %d (%s)" % (len(paths), res.get("files")))
    snap = json.loads(paths[0].read_text(encoding="utf-8"))
    if not isinstance(snap, dict) or snap.get("schema") != INSPECT_SCHEMA:
        raise ValueError("inspect schema %r is not %r" % (snap.get("schema") if isinstance(snap, dict) else type(snap).__name__, INSPECT_SCHEMA))
    snap["_path"] = str(paths[0])
    return snap


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _vec(v, n):
    return isinstance(v, list) and len(v) == n and all(_num(x) for x in v)


def _quat(q):
    return _vec(q, 4) and abs(math.sqrt(sum(x * x for x in q)) - 1.0) <= QUAT_NORM_TOL


def vmax(a, b):
    """Largest absolute component difference. Infinite (= fails every limit) on a length mismatch, a missing side, or ANY non-finite element anywhere
    (Python's max() ignores a NaN that is not first, so finiteness is tested explicitly)."""
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or len(a) != len(b) or len(a) == 0:
        return math.inf
    if not all(_num(x) for x in a) or not all(_num(x) for x in b):
        return math.inf
    return max(abs(x - y) for x, y in zip(a, b))


def vdist(a, b):
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or len(a) != len(b) or len(a) == 0:
        return math.inf
    if not all(_num(x) for x in a) or not all(_num(x) for x in b):
        return math.inf
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def qang(a, b):
    """Angle in degrees between two unit quaternions (sign-insensitive). Infinite for anything that is not a finite, normalised quaternion."""
    if not _quat(a) or not _quat(b):
        return math.inf
    dot = min(1.0, abs(sum(x * y for x, y in zip(a, b))))
    return math.degrees(2.0 * math.acos(dot))


def validate_snapshot(snap):
    """Structural validity of an `inspect` snapshot. Returns a list of problems (empty = well-formed). Checks: finite numbers, vector / quaternion /
    muscle dimensions, unit quaternions, non-empty UNIQUE candidate / bone / renderer inventories, required Humanoid bones (hips, head, both arms;
    optional bones must be DECLARED absent), explicit authored blendshape arrays of the same length (a mesh with zero blendshapes is fine),
    bind inventory consistent with the renderer inventory, and selected / drawn / visible / active counts that agree."""
    P = []

    def bad(m):
        if len(P) < 60:
            P.append(m)

    if not isinstance(snap, dict) or snap.get("schema") != INSPECT_SCHEMA:
        return ["not an %s snapshot" % INSPECT_SCHEMA]
    insts = snap.get("insts")
    if not isinstance(insts, list) or not insts:
        return ["no candidates in the snapshot (empty inventory)"]
    mc = snap.get("muscleCount")
    if not isinstance(mc, int) or isinstance(mc, bool) or mc <= 0:
        bad("muscleCount %r is not a positive integer" % (mc,))
        mc = None
    ids = []
    for k, i in enumerate(insts):
        if not isinstance(i, dict) or not isinstance(i.get("id"), str) or not i["id"]:
            bad("candidate #%d has no id" % k)
            continue
        ids.append(i["id"])
    for cid in sorted({x for x in ids if ids.count(x) > 1}):
        bad("duplicate candidate id %r" % cid)
    if "current" not in ids:
        bad("no 'current' candidate")
    for i in insts:
        if not isinstance(i, dict) or not isinstance(i.get("id"), str) or not i["id"]:
            continue
        cid = i["id"]

        def f(m, cid=cid):
            bad("%s: %s" % (cid, m))
        for key in ("visible", "active", "viaLayer", "inTransition", "sameFbxAsPrimary"):
            if not isinstance(i.get(key), bool):
                f("%s is not a boolean" % key)
        for key in ("humanSig", "driveKind", "animatorController", "layerNote", "controllerAsset", "controllerSha", "avatarAsset", "restSha"):
            if not isinstance(i.get(key), str):
                f("%s is missing" % key)
        if not i.get("restSha"):
            f("restSha (fingerprint of the desired neutral command) is empty")
        if i.get("restImmutable") is not True:
            f("restImmutable is %r: the desired authored neutral command was rewritten after construction" % (i.get("restImmutable"),))
        if not i.get("humanSig"):
            f("empty humanSig (no Humanoid signature)")
        if i.get("driveKind") not in ("muscle", "gesture-layer"):
            f("driveKind %r is not muscle|gesture-layer" % (i.get("driveKind"),))
        if (i.get("driveKind") == "gesture-layer") != (i.get("viaLayer") is True):
            f("driveKind %r disagrees with viaLayer %r" % (i.get("driveKind"), i.get("viaLayer")))
        if i.get("viaLayer") is True and not i.get("animatorController"):
            f("viaLayer without an animator controller")
        if i.get("viaLayer") is True and not i.get("controllerAsset"):
            f("viaLayer without a controller asset identity")
        if i.get("fbxSha") is not None and not isinstance(i.get("fbxSha"), str):
            f("fbxSha is not a string")
        for key in ("humanScale", "roundTripDelta", "restDeltaVsPrimary", "musclesVsRestMax", "musclesVsReadbackMax"):
            if not _num(i.get(key)) or i[key] < 0:
                f("%s %r is not a finite non-negative number" % (key, i.get(key)))
        if _num(i.get("humanScale")) and i["humanScale"] <= 0:
            f("humanScale must be positive")
        for key in ("rootPos", "rootScale", "bodyPos"):
            if not _vec(i.get(key), 3):
                f("%s is not a finite 3-vector: %r" % (key, i.get(key)))
        for key in ("rootRot", "bodyRot"):
            if not _quat(i.get(key)):
                f("%s is not a finite unit quaternion: %r" % (key, i.get(key)))
        for key in ("muscles", "restMuscles", "restReadback"):
            v = i.get(key)
            if not isinstance(v, list) or not v or not all(_num(x) for x in v):
                f("%s is empty, missing or non-finite" % key)
            elif mc is not None and len(v) != mc:
                f("%s has %d values, expected %d" % (key, len(v), mc))
        # bones
        bones = i.get("bones")
        absent = i.get("absentBones")
        if not isinstance(bones, list) or not bones:
            f("no bone transforms")
            bones = []
        if not isinstance(absent, list) or not all(isinstance(x, str) for x in absent):
            f("absentBones is missing")
            absent = []
        names = []
        for b in bones:
            if not isinstance(b, dict) or not isinstance(b.get("bone"), str):
                f("a bone record has no name")
                continue
            names.append(b["bone"])
            if not _vec(b.get("p"), 3):
                f("bone %s position is not a finite 3-vector" % b["bone"])
            if not _quat(b.get("q")):
                f("bone %s rotation is not a finite unit quaternion" % b["bone"])
        for n in sorted({x for x in names if names.count(x) > 1}):
            f("duplicate bone %s" % n)
        for n in REQUIRED_BONES:
            if n not in names:
                f("required Humanoid bone %s is missing" % n)
        if set(names) & set(absent):
            f("bones both present and declared absent: %s" % sorted(set(names) & set(absent)))
        if set(names) | set(absent) != set(SAMPLED_BONES):
            f("bone inventory %s is not the sampled set (present + declared absent)" % sorted(set(SAMPLED_BONES) ^ (set(names) | set(absent))))
        if set(absent) & set(REQUIRED_BONES):
            f("a required bone is declared absent")
        # renderers / blendshapes
        bs = i.get("blendshapes")
        if not isinstance(bs, list) or not bs:
            f("no renderer inventory (blendshapes list is empty)")
            bs = []
        if isinstance(i.get("smrTotal"), int) and i["smrTotal"] != len(bs):
            f("smrTotal %r != %d renderer records" % (i["smrTotal"], len(bs)))
        if not isinstance(i.get("smrTotal"), int) or i["smrTotal"] <= 0:
            f("smrTotal %r is not a positive integer" % (i.get("smrTotal"),))
        paths = []
        for r in bs:
            if not isinstance(r, dict) or not isinstance(r.get("smr"), str) or not r["smr"]:
                f("a renderer record has no stable path")
                continue
            paths.append(r["smr"])
            w, au = r.get("w"), r.get("authored")
            if not isinstance(w, list) or not isinstance(au, list) or not all(_num(x) for x in w) or not all(_num(x) for x in au):
                f("renderer %s blendshape arrays are missing or non-finite" % r["smr"])
            elif len(w) != len(au):
                f("renderer %s has %d blendshape weights but %d authored values" % (r["smr"], len(w), len(au)))
        for p in sorted({x for x in paths if paths.count(x) > 1}):
            f("duplicate renderer path %s" % p)
        for key in ("msTotal",):
            if i.get(key) is not None and (not _num(i[key]) or i[key] < 0):
                f("%s %r is not a finite non-negative number" % (key, i[key]))
        # bind inventory
        bind = i.get("bind")
        if not isinstance(bind, list):
            f("bind inventory is missing")
            bind = []
        bpaths = []
        for b in bind:
            if not isinstance(b, dict) or not isinstance(b.get("smr"), str):
                f("a bind record has no renderer path")
                continue
            bpaths.append(b["smr"])
            for key in ("msEdges", "msBake", "msStrain"):
                if b.get(key) is not None and (not _num(b[key]) or b[key] < 0):
                    f("bind %s %s %r is not a finite non-negative number" % (b["smr"], key, b[key]))
            for key in ("verts", "edges"):
                if not isinstance(b.get(key), int) or isinstance(b.get(key), bool) or b[key] <= 0:
                    f("bind %s %s %r is not a positive integer" % (b["smr"], key, b.get(key)))
            for key in ("centroid", "size"):
                if not _vec(b.get(key), 3):
                    f("bind %s %s is not a finite 3-vector" % (b["smr"], key))
            if not _num(b.get("edgeMean")) or b["edgeMean"] <= 0:
                f("bind %s edgeMean is not a positive finite number" % b["smr"])
            if not b.get("skipped"):
                for key in ("strainMaxDev", "strainMeanDev"):
                    if not _num(b.get(key)) or b[key] < 0:
                        f("bind %s %s %r is not a finite non-negative number" % (b["smr"], key, b.get(key)))
        for p in sorted({x for x in bpaths if bpaths.count(x) > 1}):
            f("duplicate bind path %s" % p)
        # the mesh inventory must correspond EXACTLY: a renderer without a bind record is a deformation that would silently go unmeasured
        for p in sorted(set(paths) - set(bpaths)):
            f("renderer %s has a blendshape record but NO bind record (its deformation would be unmeasured)" % p)
        for p in sorted(set(bpaths) - set(paths)):
            f("bind record %s has no renderer record" % p)
        if i.get("active") is False:
            for b in bind:
                if isinstance(b, dict) and not b.get("skipped"):
                    f("bind %s claims a measured strain on an INACTIVE candidate (skipped must say so)" % b.get("smr"))
    # selection counts, consistent with the instances
    for key in ("selected", "drawn", "cap"):
        if not isinstance(snap.get(key), int) or isinstance(snap.get(key), bool):
            bad("%s %r is not an integer" % (key, snap.get(key)))
    if all(isinstance(snap.get(k), int) for k in ("selected", "drawn", "cap")):
        vis = [i for i in insts if isinstance(i, dict) and i.get("visible") is True]
        if snap["selected"] < 1 or snap["drawn"] < 1:
            bad("selected %d / drawn %d: nothing is selected or drawn" % (snap["selected"], snap["drawn"]))
        if snap["selected"] != snap["drawn"]:
            bad("%d candidates selected but %d drawn" % (snap["selected"], snap["drawn"]))
        if snap["selected"] > snap["cap"]:
            bad("%d selected exceeds the cap %d" % (snap["selected"], snap["cap"]))
        if len(vis) != snap["selected"]:
            bad("selected=%d but %d candidates have visible=true" % (snap["selected"], len(vis)))
        for i in vis:
            if i.get("active") is not True:
                bad("%s is selected (visible) but not active: it is not drawn" % i.get("id"))
    for key in ("msBuild", "msSettle"):
        if snap.get(key) is not None and (not _num(snap[key]) or snap[key] < 0):
            bad("%s %r is not a finite non-negative number" % (key, snap[key]))
    if not _num(snap.get("minTileContentPx")) or snap["minTileContentPx"] <= 0:
        bad("minTileContentPx %r is not a positive number" % (snap.get("minTileContentPx"),))
    return P


def _invalid(label, problems):
    return {"ok": False, "problems": ["%s: INVALID EVIDENCE: %s" % (label, p) for p in problems], "metrics": {}, "baselines": []}


def by_id(snap):
    return {i["id"]: i for i in snap["insts"]}


def diff_inst(a, b):
    """Worst-case differences between two readings of one candidate (both already validated). Keys: muscles, restMuscles, bodyPos, bodyRot, bonePos,
    boneRot, blendshape, bindCentroid, bindSize, bindEdgeMean, bindStrain (+ the name of the worst bone)."""
    d = {"muscles": vmax(a.get("muscles"), b.get("muscles")), "restMuscles": vmax(a.get("restMuscles"), b.get("restMuscles")), "restReadback": vmax(a.get("restReadback"), b.get("restReadback")),
         "bodyPos": vdist(a.get("bodyPos"), b.get("bodyPos")), "bodyRot": qang(a.get("bodyRot"), b.get("bodyRot")),
         "bonePos": 0.0, "boneRot": 0.0, "blendshape": 0.0, "bindCentroid": 0.0, "bindSize": 0.0, "bindEdgeMean": 0.0, "bindStrain": 0.0}
    ab, bb = {x["bone"]: x for x in a["bones"]}, {x["bone"]: x for x in b["bones"]}
    if set(ab) != set(bb):
        d["bonePos"] = math.inf
        d["worstBone"] = "bone set differs: %s" % sorted(set(ab) ^ set(bb))
    for name in sorted(set(ab) & set(bb)):
        p, r = vdist(ab[name]["p"], bb[name]["p"]), qang(ab[name]["q"], bb[name]["q"])
        if not p <= d["bonePos"]:
            d["bonePos"], d["worstBone"] = p, name
        if not r <= d["boneRot"]:
            d["boneRot"] = r
    am, bm = {x["smr"]: x for x in a["blendshapes"]}, {x["smr"]: x for x in b["blendshapes"]}
    if set(am) != set(bm):
        d["blendshape"] = math.inf
    for name in set(am) & set(bm):
        if not am[name]["w"] and not bm[name]["w"]:
            continue                                                     # a mesh with zero blendshapes: nothing to compare (and nothing to hide)
        d["blendshape"] = max(d["blendshape"], vmax(am[name]["w"], bm[name]["w"]))
    ai, bi = {x["smr"]: x for x in a["bind"]}, {x["smr"]: x for x in b["bind"]}
    if set(ai) != set(bi):
        d["bindCentroid"] = math.inf
    for name in set(ai) & set(bi):
        x, y = ai[name], bi[name]
        d["bindCentroid"] = max(d["bindCentroid"], vdist(x["centroid"], y["centroid"]))
        d["bindSize"] = max(d["bindSize"], vmax(x["size"], y["size"]))
        d["bindEdgeMean"] = max(d["bindEdgeMean"], abs(x["edgeMean"] - y["edgeMean"]))
        if bool(x.get("skipped")) != bool(y.get("skipped")):
            d["bindStrain"] = math.inf                                   # strain measured on one side only: not comparable
        elif not x.get("skipped"):
            d["bindStrain"] = max(d["bindStrain"], abs(x["strainMaxDev"] - y["strainMaxDev"]))
    return d


_LIMIT_OF = {"muscles": "muscle", "restMuscles": "muscle", "restReadback": "muscle", "bodyPos": "pos_m", "bodyRot": "rot_deg", "bonePos": "pos_m", "boneRot": "rot_deg",
             "blendshape": "blendshape", "bindCentroid": "pos_m", "bindSize": "pos_m", "bindEdgeMean": "pos_m", "bindStrain": "strain"}


def compare_snapshots(a, b, label, require=("current",), allow_missing=(), tol=None):
    """Same state read twice (e.g. before / after a reload). Both snapshots must be well-formed. Every candidate of `a` must reappear in `b` (except
    allow_missing), keep its drive kind and Humanoid signature, and match within tol. A controller-driven candidate is compared against ITS OWN earlier
    reading with its real controller still driving, and only when its Animator had SETTLED (no transition) and reports the same layer state.
    Returns {"ok", "problems", "metrics"}."""
    tol = tol or TOL
    pa, pb = validate_snapshot(a), validate_snapshot(b)
    if pa or pb:
        return _invalid(label, ["first snapshot: " + p for p in pa] + ["second snapshot: " + p for p in pb])
    ia, ib = by_id(a), by_id(b)
    problems, metrics = [], {}
    for req in require:
        if req not in ia or req not in ib:
            problems.append("%s: required candidate %r is not in both snapshots" % (label, req))
    for cid in sorted(ia):
        if cid not in ib:
            if cid not in allow_missing:
                problems.append("%s: candidate %r disappeared" % (label, cid))
            continue
        x, y = ia[cid], ib[cid]
        # identity must survive the reload even when the pose numbers match: drive kind, Humanoid signature + avatar asset, FBX, and (controller-driven) the
        # controller asset / sha / animator controller name. restSha instead guards mutation WITHIN an instance (validate_snapshot requires
        # restImmutable). A fresh HumanPose read after reload can differ by sub-micro float rounding with the identical solved pose;
        # compare the actual restMuscles/restReadback arrays below at the existing tolerance, not their bitwise hashes across instances.
        for key in ("driveKind", "humanSig", "avatarAsset", "fbxSha", "animatorController", "controllerAsset", "controllerSha"):
            if x.get(key) != y.get(key):
                problems.append("%s: %s %s changed %r -> %r" % (label, cid, key, x.get(key), y.get(key)))
        if x["viaLayer"] or y["viaLayer"]:
            for which, r in (("first", x), ("second", y)):
                if r["inTransition"]:
                    problems.append("%s: %s controller-driven pose was still in an Animator transition in the %s reading (not settled)" % (label, cid, which))
            if x["layerNote"] != y["layerNote"]:
                problems.append("%s: %s layer state changed %r -> %r" % (label, cid, x["layerNote"], y["layerNote"]))
        d = diff_inst(x, y)
        metrics[cid] = d
        for key, limit in _LIMIT_OF.items():
            if not d[key] <= tol[limit]:           # NaN and inf fail too
                extra = " (worst bone %s)" % d.get("worstBone") if key == "bonePos" else ""
                problems.append("%s: %s %s differs by %s > %s%s" % (label, cid, key, d[key], tol[limit], extra))
    return {"ok": not problems, "problems": problems, "metrics": metrics}


def baseline_ineligibility(cur, b):
    """Why candidate `b` is NOT a valid neutral-equivalent baseline of `cur` (empty list = eligible): it must be plain muscle-driven (no Animator controller)
    and share BOTH the FBX and the Humanoid signature (same FBX alone does not prove the same import limits)."""
    why = []
    if b["viaLayer"] or b["driveKind"] != "muscle" or b["animatorController"]:
        why.append("it is driven by an Animator controller (%s), so its neutral is the controller's Idle, not the authored bind" % (b["animatorController"] or "viaLayer"))
    if b["humanSig"] != cur["humanSig"]:
        why.append("its Humanoid signature %r differs from current's %r" % (b["humanSig"], cur["humanSig"]))
    if not cur.get("fbxSha") or not b.get("fbxSha") or cur["fbxSha"].lower() != b["fbxSha"].lower():
        why.append("it does not share current's FBX (%r vs %r)" % (b.get("fbxSha"), cur.get("fbxSha")))
    return why


def _measured_problems(i, label):
    p = []
    if not i["active"]:
        p.append("%s: %s is not active/drawn, so its strain is UNMEASURED" % (label, i["id"]))
    if not i["bind"]:
        p.append("%s: %s has no bind inventory: UNMEASURED" % (label, i["id"]))
    for b in i["bind"]:
        if b.get("skipped"):
            p.append("%s: %s/%s strain was skipped (%s): UNMEASURED" % (label, i["id"], b["smr"], b["skipped"]))
    return p


def neutral_health(snap, label, baselines=DEFAULT_BASELINES, tol=None):
    """Invariants of a NEUTRAL reading that hold for a healthy baseline and fail for the two known defects: the recaptured-pose rest drift (a plain
    same-rig baseline's restDelta ~ 1.9527) and the doubled root translation (hips metres from the root). Neutral equivalence with `current` is asserted
    ONLY for the explicitly named plain muscle-driven, same-signature baseline(s), which MUST exist, be drawn, and have measured strain. Every other
    candidate (controller-driven or a different rig) is checked for placement only; its own before/after stability is compare_snapshots' job."""
    tol = tol or TOL
    bad = validate_snapshot(snap)
    if bad:
        return _invalid(label, bad)
    problems = []
    insts = by_id(snap)
    cur = insts["current"]
    baselines = list(baselines or [])
    if not baselines:
        problems.append("%s: UNMEASURED: no baseline candidate was designated" % label)
    problems += _measured_problems(cur, label)
    cur_bones = {b["bone"]: b for b in cur["bones"]}
    eligible = []
    for bid in baselines:
        b = insts.get(bid)
        if b is None:
            problems.append("%s: the required baseline %r is not loaded: UNMEASURED" % (label, bid))
            continue
        why = baseline_ineligibility(cur, b)
        if why:
            problems.append("%s: %r does not qualify as the plain same-rig baseline: %s" % (label, bid, "; ".join(why)))
            continue
        eligible.append(bid)
        problems += _measured_problems(b, label)
    shared = ["current"] + eligible
    for i in snap["insts"]:
        cid = i["id"]
        if cid in shared and not i["musclesVsReadbackMax"] <= tol["muscle"]:
            problems.append("%s: %s is not at neutral: applied muscles differ from the solved readback of its fresh neutral by %s" % (label, cid, i["musclesVsReadbackMax"]))
        if not i["roundTripDelta"] <= tol["round_trip_m"]:
            problems.append("%s: %s pose round trip moved the hips by %s m" % (label, cid, i["roundTripDelta"]))
        hips = next(b for b in i["bones"] if b["bone"] == "Hips")
        if max(abs(hips["p"][0]), abs(hips["p"][2])) > tol["hips_near_root_m"]:
            problems.append("%s: %s hips are not near its root (root-relative %s): root translation applied twice" % (label, cid, hips["p"]))
        if cid in shared:
            for b in i["bind"]:
                if not b.get("skipped") and not b["strainMaxDev"] <= tol["strain"]:
                    problems.append("%s: %s/%s neutral strain max deviation %s > %s (bind baseline is not the neutral surface)" % (label, cid, b["smr"], b["strainMaxDev"], tol["strain"]))
        if cid in eligible:
            if not i["restDeltaVsPrimary"] <= tol["rest_delta"]:
                problems.append("%s: baseline %s restDelta %s > %s against current" % (label, cid, i["restDeltaVsPrimary"], tol["rest_delta"]))
            rb = vmax(i["restReadback"], cur["restReadback"])
            if not rb <= tol["muscle"]:
                problems.append("%s: baseline %s fresh-neutral readback differs from current's by %s > %s" % (label, cid, rb, tol["muscle"]))
            have = {b["bone"]: b for b in i["bones"]}
            for name, c in cur_bones.items():
                o = have.get(name)
                dist = vdist(o["p"], c["p"]) if o else math.inf
                if not dist <= tol["pos_m"]:
                    problems.append("%s: baseline %s bone %s root-relative position differs from current by %s m" % (label, cid, name, dist))
                    break
    return {"ok": not problems, "problems": problems, "baselines": eligible}


def held_applied(snap, label, tol=None):
    """A held-pose reading must actually BE posed, or comparing two neutral readings would pass vacuously."""
    tol = tol or TOL
    bad = validate_snapshot(snap)
    if bad:
        return _invalid(label, bad)
    cur = by_id(snap)["current"]
    if not cur["musclesVsReadbackMax"] >= tol["held_min"]:
        return {"ok": False, "problems": ["%s: 'current' is not visibly posed (applied muscles differ from its fresh-neutral readback by %s < %s): the held pose was not in effect or the neutral was recaptured as the pose"
                                            % (label, cur["musclesVsReadbackMax"], tol["held_min"])]}
    return {"ok": True, "problems": []}


def selection_health(snap, label):
    """Selected must equal drawn, be positive and within the cap, agree with the per-candidate flags, and every drawn tile must be big enough to read."""
    bad = validate_snapshot(snap)
    if bad:
        return _invalid(label, bad)
    problems = []
    if snap["minTileContentPx"] < MIN_TILE_PX:
        problems.append("%s: smallest drawn tile content is %.0f px (< %d): unreadable" % (label, snap["minTileContentPx"], MIN_TILE_PX))
    return {"ok": not problems, "problems": problems}


def evaluate_numeric(neutral_pre, held_pre, held_post, neutral_post, cycle, baselines=DEFAULT_BASELINES, allow_missing=()):
    """All numeric checks for ONE reload cycle. held_pre / neutral_pre are the ORIGINAL before-state (so cycle 2 is compared with the original, not with cycle 1)."""
    tag = "cycle%d" % cycle
    results = {
        "held_pose_geometry_" + tag: compare_snapshots(held_pre, held_post, "held-pose " + tag, allow_missing=allow_missing),
        "neutral_return_" + tag: compare_snapshots(neutral_pre, neutral_post, "neutral-return " + tag, allow_missing=allow_missing),
        "neutral_health_" + tag: neutral_health(neutral_post, "neutral after reload " + tag, baselines),
        "held_pose_was_applied_" + tag: held_applied(held_post, "held pose after reload " + tag),
    }
    return results


def timing_report(snap, top=5):
    """Bounded summary of where an `inspect` spent its time (per candidate, slowest renderers): input to profiling, never to a verdict."""
    rows = []
    for i in snap.get("insts", []):
        if isinstance(i, dict) and _num(i.get("msTotal")):
            slow = sorted(((b.get("msEdges", 0) + b.get("msBake", 0) + b.get("msStrain", 0), b.get("smr")) for b in i.get("bind", []) if isinstance(b, dict)), reverse=True)[:2]
            rows.append({"id": i["id"], "msTotal": i["msTotal"], "slowest_renderers": slow})
    rows.sort(key=lambda r: -r["msTotal"])
    return {"msBuild": snap.get("msBuild"), "msSettle": snap.get("msSettle"), "slowest": rows[:top]}


def preflight_before(neutral_pre, held_pre, baselines=DEFAULT_BASELINES):
    """Conditions that must hold BEFORE the first reload; if they do not, the procedure stops without touching the script."""
    return {"neutral_health_before": neutral_health(neutral_pre, "neutral before reload", baselines),
            "held_pose_was_applied_before": held_applied(held_pre, "held pose before reload"),
            "selection_before": selection_health(held_pre, "selection before reload")}


def validate_cycles(scenario, cycles):
    """Resolve and validate the cycle count BEFORE any live mutation. Arbitrary counts 1..MAX_CYCLES are supported (a unique whitespace touch per cycle)."""
    if cycles is None:
        cycles = 2 if scenario == "held" else 1
    if not isinstance(cycles, int) or isinstance(cycles, bool) or not 1 <= cycles <= MAX_CYCLES:
        raise SystemExit("--cycles %r is not supported: use an integer 1..%d" % (cycles, MAX_CYCLES))
    if cycles > 1 and scenario != "held":
        raise SystemExit("--cycles > 1 is only supported for the held scenario")
    return cycles


def touch_size(scenario, cycle):
    """Distinct whitespace size for every (scenario, cycle): the script always really changes, for any cycle count."""
    return {"held": 1, "tour": 2, "invalid-camera": 3, "removed": 4, "inflight": 5}[scenario] + 10 * (cycle - 1)


# ---------------------------------------------------------------- editor procedure

def base_ops(scenario):
    ops = [{"op": "ui", "value": "panel-on"}, {"op": "show", "ids": FOUR}, {"op": "view", "inst": "current", "mode": "lit", "wire": "off", "tex_off": "off", "bs_off": "off"},
           {"op": "view", "inst": "baseline-nm", "mode": "lit", "wire": "off"},
           {"op": "view", "inst": "canda", "mode": "flat", "wire": "off"}, {"op": "view", "inst": "gesture", "mode": "normals", "wire": "off"}]
    return ops


def held_op():
    return {"op": "state", "pose": HELD_POSE, "side": "Both", "camera": "Elbow crease R", "left": HELD_GESTURE, "right": HELD_GESTURE}


def neutral_op():
    return {"op": "state", "pose": "Neutral (bind)", "side": "Both", "camera": "Front"}


def inspect_ops(name, frames=12):
    """Wait for the pose to be applied by LateUpdate, then write <out>/inspect/<name>.json (the op itself also waits until no Animator transition is running)."""
    return [{"op": "wait", "frames": frames}, {"op": "inspect", "inst": "all", "name": name}]


def setup(scenario):
    ops = base_ops(scenario)
    if scenario == "tour":
        ops += [{"op": "cam", "name": "Front"}, {"op": "tour", "weight": 30.0}]
    else:
        ops += [held_op()]
    cmd(ops, "lc-setup")


def pristine(data):
    """The script without the test's own change (trailing spaces on the FIRST comment line)."""
    first, sep, rest = data.partition(b"\n")
    return first.rstrip(b" ") + sep + rest


def touch(n):
    data = SCRIPT.read_bytes()
    base = pristine(data)
    ORIG.parent.mkdir(parents=True, exist_ok=True)
    ORIG.write_bytes(base)            # ALWAYS re-snapshot: a stale copy of an older script version must never be "restored" over newer work
    first, sep, rest = base.partition(b"\n")
    SCRIPT.write_bytes(first + b" " * (n + 1) + sep + rest)      # whitespace at the end of the FIRST (comment) line only


def restore():
    SCRIPT.write_bytes(ORIG.read_bytes())


def save_inspect(out, name, snap):
    src = Path(snap["_path"])
    if src.is_file():
        shutil.copyfile(src, out / ("inspect_%s.json" % name))


def reload_once(scenario, cycle, n_touch, off):
    """Trigger one script reload and return (after_result, inflight_id) once the lifecycle re-initialised."""
    touch(n_touch)
    inflight_id = None
    if scenario == "inflight" and cycle == 1:
        # a long command is running when the reload hits: it must be ANSWERED (interrupted), never lost
        inflight_id = rc.new_id("lc-inflight")
        tmp = CMD / (inflight_id + ".tmp")
        tmp.write_text(json.dumps({"id": inflight_id, "ops": [{"op": "recompile", "value": "now"}, {"op": "wait", "frames": 100000}]}), encoding="utf-8")
        tmp.replace(CMD / (inflight_id + ".json"))
    else:
        cmd([{"op": "recompile"}], "lc-recompile")
    # wait for the editor to come back with a HIGHER generation... the counter restarts per domain, so wait for the state to be valid AND the log to show the re-init
    t0 = time.time()
    while time.time() - t0 < 300:
        seg = log_since(off)
        if "lifecycle: initialised" in seg:
            ops = [{"op": "lifecycle"}, {"op": "rehash"}, {"op": "info"}] + inspect_ops("%s_held_post%d" % (scenario, cycle)) + [{"op": "shot", "name": "lc_%s_after%d" % (scenario, cycle), "ui": True}]
            for attempt in range(3):
                # ONE submission per attempt, waited for by id. A new attempt is made ONLY after the editor's own INTERRUPTED receipt (a further reload
                # answered the command without running it); a slow or timed-out command is reattached, never resubmitted.
                r, cid = submit_and_wait(ops, "lc-after", INSPECT_TIMEOUT)
                if r.get("status") == "ok":
                    return r, inflight_id
                if "INTERRUPTED" not in str(r.get("error")):
                    raise SystemExit("command lc-after (%s) failed: %s" % (cid, r.get("error")))
                time.sleep(3)
            raise SystemExit("lc-after was interrupted by a reload three times")
        time.sleep(3)
    raise SystemExit("no reinitialisation seen within 300 s")


def run(scenario, cycles=None, baselines=DEFAULT_BASELINES, idle_timeout=IDLE_TIMEOUT):
    cycles = validate_cycles(scenario, cycles)      # refused BEFORE anything is sent to the editor
    if not baselines:
        raise SystemExit("--baseline needs at least one candidate id")
    strong = scenario != "tour"
    out = HERE / "out/recompile" / scenario
    out.mkdir(parents=True, exist_ok=True)
    inflight_others = wait_idle(idle_timeout)
    report = {"scenario": scenario, "cycles": cycles, "baselines_designated": list(baselines), "tolerances": TOL, "other_commands_seen_and_drained": inflight_others,
              "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    neutral_pre = held_pre = None
    if strong:
        neutral_pre = load_inspect(cmd(base_ops(scenario) + [neutral_op()] + inspect_ops("%s_neutral_pre" % scenario), "lc-neutral-pre"))
        held_pre = load_inspect(cmd([held_op()] + inspect_ops("%s_held_pre" % scenario), "lc-held-pre"))
        save_inspect(out, "neutral_pre", neutral_pre)
        save_inspect(out, "held_pre", held_pre)
        pre = preflight_before(neutral_pre, held_pre, baselines)
        if not all(r["ok"] for r in pre.values()):
            # the BEFORE state is already unusable evidence: stop here, the script was not touched and nothing was reloaded
            report["checks"] = {"numeric_" + k: v["ok"] for k, v in pre.items()}
            report["numeric_problems"] = {k: v["problems"] for k, v in pre.items() if v["problems"]}
            report["passed"] = False
            report["aborted_before_reload"] = True
            (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
            print(json.dumps({"scenario": scenario, "passed": False, "aborted_before_reload": True, "numeric_problems": report["numeric_problems"]}, indent=1))
            return 1
    else:
        setup(scenario)
    if scenario == "invalid-camera":
        cmd([{"op": "inject", "value": "snapshot-camera-invalid"}], "lc-inject")
    if scenario == "removed":
        cmd([{"op": "inject", "value": "unload", "name": "canda"}], "lc-inject")
    time.sleep(2.5)
    before = cmd([{"op": "lifecycle"}, {"op": "rehash"}, {"op": "shot", "name": "lc_%s_before" % scenario, "ui": True}], "lc-before")
    bf = facts(before)
    (out / "before.json").write_text(json.dumps(before, indent=1), encoding="utf-8")
    numeric, bad_all, lifecycle_lines = {}, [], []
    after = inflight_id = None
    for cycle in range(1, cycles + 1):
        off = log_size()
        a, iid = reload_once(scenario, cycle, touch_size(scenario, cycle), off)
        time.sleep(1.5)
        seg = log_since(off)
        if cycle == 1:
            after, inflight_id = a, iid
            (out / "editor_log_excerpt.txt").write_text("\n".join(l for l in seg.splitlines() if "AFReview" in l or "Tundra" in l or "Reloading assemblies" in l or "Exception" in l)[:60000], encoding="utf-8")
            (out / "after.json").write_text(json.dumps(a, indent=1), encoding="utf-8")
        bad_all += [m.group(0)[:500] for m in BAD.finditer(seg) if "AFReview" in m.group(0)]
        lifecycle_lines += [l for l in seg.splitlines() if "lifecycle:" in l]
        if strong:
            held_post = load_inspect(a)
            save_inspect(out, "held_post%d" % cycle, held_post)
            neutral_post = load_inspect(cmd([neutral_op()] + inspect_ops("%s_neutral_post%d" % (scenario, cycle)), "lc-neutral-post"))
            save_inspect(out, "neutral_post%d" % cycle, neutral_post)
            numeric.update(evaluate_numeric(neutral_pre, held_pre, held_post, neutral_post, cycle, baselines, allow_missing=("canda",) if scenario == "removed" else ()))
            numeric["selection_cycle%d" % cycle] = selection_health(held_post, "selection after reload %d" % cycle)
            if cycle < cycles:
                cmd([held_op()] + inspect_ops("%s_held_repeat%d" % (scenario, cycle)), "lc-rehold")      # the next reload must also hit a HELD pose
    if strong:
        numeric.update(pre)
    checks = {}
    checks["log_no_null_index_range_from_AFReview"] = not bad_all
    checks["state_valid_after"] = "valid=True" in after["notes"][0]
    b, a = before["notes"], after["notes"]
    bl = {n.partition("=")[0]: n.partition("=")[2] for n in b}
    al = {n.partition("=")[0]: n.partition("=")[2] for n in a}
    want_cam = "Front" if scenario in ("invalid-camera",) else bl["camera"].split(" index")[0]
    # a running tour re-aims the camera with its steps: for it, only a valid bookmark is required
    checks["camera_restored_or_defaulted"] = (re.search(r"index=(\d+)/(\d+)", al["camera"]) is not None and int(re.search(r"index=(\d+)/", al["camera"]).group(1)) < int(re.search(r"/(\d+)", al["camera"]).group(1))) if scenario == "tour" else al["camera"].startswith(want_cam)
    cand_b = bl["candidates"].split(",")
    cand_a = al["candidates"].split(",")
    if scenario == "removed":
        checks["removed_candidate_gone_others_kept"] = not any(c.startswith("canda") for c in cand_a) and all(any(c.split(":")[0] == x.split(":")[0] for x in cand_b) for c in cand_a)
        checks["warning_shown_for_missing_candidate"] = "canda" in al.get("warnings", "")
    else:
        checks["candidates_and_view_modes_restored"] = sorted(cand_a) == sorted(cand_b)   # load order may differ; the SET with each view mode must not
    if scenario == "tour":
        checks["tour_restored"] = "tourMode=True" in al["pose"] and float(re.search(r"tourT=([\d.]+)", al["pose"]).group(1)) >= float(re.search(r"tourT=([\d.]+)", bl["pose"]).group(1))   # the tour may have paused at an observed-symptom stop
    elif scenario == "inflight":
        pass
    else:
        checks["held_pose_restored"] = al["pose"].split("tourT")[0] == bl["pose"].split("tourT")[0]     # presentation label only; the numeric checks below are the evidence
    if scenario == "invalid-camera":
        checks["warning_shown_for_camera"] = "NoSuchCamera" in al.get("warnings", "") or "no longer exists" in al.get("warnings", "")
    checks["identity_all_match_after"] = "MISMATCH" not in al["identity"]
    checks["command_channel_answers_fresh_command"] = al.get("commandChannel") == "True"
    checks["editor_playing_not_paused"] = "editor=playing:True paused:False" in a
    for name, r in numeric.items():
        checks["numeric_" + name] = r["ok"]
    if inflight_id:
        rp = CMD / (inflight_id + ".result.json")
        t1 = time.time()
        while not rp.exists() and time.time() - t1 < 20:
            time.sleep(0.5)
        checks["inflight_command_answered_not_lost"] = rp.exists() and "INTERRUPTED" in rp.read_text(encoding="utf-8")
        report["inflight_id"] = inflight_id
        report["inflight_result"] = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    report["checks"] = checks
    report["numeric_problems"] = {k: v["problems"] for k, v in numeric.items() if v["problems"]}
    report["numeric_metrics"] = {k: v["metrics"] for k, v in numeric.items() if "metrics" in v}
    report["exceptions_from_AFReview"] = bad_all
    report["log_lifecycle_lines"] = lifecycle_lines
    report["before_after_state"] = {"before": bl, "after": al}
    report["passed"] = all(checks.values())
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"scenario": scenario, "passed": report["passed"], "checks": checks, "numeric_problems": report["numeric_problems"]}, indent=1))
    return 0 if report["passed"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["held", "tour", "invalid-camera", "removed", "inflight"])
    ap.add_argument("--cycles", type=int, default=None, help="reload cycles 1..%d (held: default 2, each compared with the ORIGINAL before-state)" % MAX_CYCLES)
    ap.add_argument("--baseline", nargs="+", default=DEFAULT_BASELINES, help="plain muscle-driven candidate ids built from the same FBX AND Humanoid signature as current; must be loaded")
    ap.add_argument("--idle-timeout", type=float, default=IDLE_TIMEOUT, help="seconds to wait for other commands to drain; on expiry the run REFUSES (never recompiles, never cancels)")
    ap.add_argument("--restore", action="store_true", help="revert the script byte-for-byte and recompile")
    a = ap.parse_args()
    if a.restore:
        restore()
        cmd([{"op": "recompile"}], "lc-restore")
        print("restored", hashlib.sha256(SCRIPT.read_bytes()).hexdigest() == hashlib.sha256(ORIG.read_bytes()).hexdigest())
        return 0
    if not a.scenario:
        ap.error("--scenario is required unless --restore")
    return run(a.scenario, a.cycles, a.baseline, a.idle_timeout)


if __name__ == "__main__":
    sys.exit(main())
