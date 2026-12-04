"""`face` ops for the running AF Review editor: validation and the standard review sequence.

    python -m tools.af.unity_review.face_ops --print                 # the ops of the full face review, as JSON
    python -m tools.af.unity_review.face_ops --send [--inst current] # send it to the running editor, one command per step

The ops are EDITOR EMULATION of what the assembled descriptor and its generated FX controller ask for (see
unity/review/AFReview/Runtime/AFReviewFace.cs). They are not the VRChat runtime, and a clean result here is not a headset
result. The editor refuses a candidate whose descriptor binds no viseme renderer or no Eye Look, so running this against the
old normal-map preview FAILS, by design, instead of showing a face that cannot move.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from factory.avatar.facial import VISEME_LABELS  # noqa: E402

GAZES = ("center", "left", "right", "up", "down", "reset")
FACE_CAMERAS = ("Face close", "Eyes close", "Mouth close")
FACE_KEYS = {"op", "inst", "name", "viseme", "gaze", "amount", "blink", "camera", "value"}


class FaceOpError(ValueError):
    pass


def _unit(op: dict, key: str) -> None:
    value = op.get(key)
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise FaceOpError("face op %r must be a number in [0, 1], got %r" % (key, value))


def validate_face_op(op: dict) -> dict:
    """Raise FaceOpError for a malformed `face` op; return it unchanged otherwise. Non-face ops are not this module's business."""
    if not isinstance(op, dict) or op.get("op") != "face":
        raise FaceOpError("not a face op: %r" % (op,))
    extra = sorted(set(op) - FACE_KEYS)
    if extra:
        raise FaceOpError("unknown face op field(s): %s" % ", ".join(extra))
    if op.get("value") not in (None, "reset"):
        raise FaceOpError("face op 'value' only accepts 'reset', got %r" % (op["value"],))
    viseme = op.get("viseme")
    if viseme is not None:
        text = str(viseme).strip()
        if not text or (text.isdigit() and not 0 <= int(text) <= 14):
            raise FaceOpError("unknown viseme %r (slot 0-14, %s, a shape name from the descriptor, or reset)" % (viseme, " ".join(VISEME_LABELS)))
    gaze = op.get("gaze")
    if gaze is not None and gaze not in GAZES:
        raise FaceOpError("unknown gaze %r (%s)" % (gaze, ", ".join(GAZES)))
    for key in ("amount", "blink"):
        _unit(op, key)
    camera = op.get("camera")
    if camera is not None and camera not in FACE_CAMERAS:
        raise FaceOpError("unknown face camera %r (%s)" % (camera, ", ".join(FACE_CAMERAS)))
    if not any(op.get(k) is not None for k in ("viseme", "gaze", "amount", "blink", "value")):
        raise FaceOpError("face op requests nothing (viseme, gaze, amount, blink or value:reset)")
    return op


def validate_ops(ops: list) -> list:
    """Validate the `face` ops among `ops` (others pass through untouched). Called by review_cmd.submit before anything is written."""
    for op in ops:
        if isinstance(op, dict) and op.get("op") == "face":
            validate_face_op(op)
    return ops


def review_sequence(inst: str | None = None) -> list[list[dict]]:
    """The full face review as an ordered list of steps (each step = one command): reset, camera, all 15 viseme slots, neutral, gaze, blink, restore.

    Every step is a self-contained command so a refusal (a candidate that cannot speak) stops the sequence at the step that says why.
    Steps are tagged by their `name`, which is also the file name of the structured record under <out>/face/ and of the screenshot.
    """
    target = {"inst": inst} if inst else {}
    steps: list[list[dict]] = [[dict(op="face", value="reset", name="face-00-reset-start", **target)]]
    steps.append([{"op": "cam", "name": "Mouth close"}, {"op": "wait", "frames": 4}])
    for i, label in enumerate(VISEME_LABELS):
        name = "face-v%02d-%s" % (i, label)
        steps.append([dict(op="face", viseme=str(i), name=name, **target), {"op": "wait", "frames": 3}, {"op": "shot", "name": name}])
    steps.append([dict(op="face", viseme="reset", name="face-v-neutral", **target), {"op": "wait", "frames": 3}, {"op": "shot", "name": "face-v-neutral"}])
    steps.append([{"op": "cam", "name": "Eyes close"}, {"op": "wait", "frames": 4}])
    for gaze in ("center", "left", "right", "up", "down"):
        name = "face-gaze-%s" % gaze
        steps.append([dict(op="face", gaze=gaze, amount=1.0, name=name, **target), {"op": "wait", "frames": 3}, {"op": "shot", "name": name}])
    for blink in (0.5, 1.0):
        name = "face-blink-%s" % ("half" if blink == 0.5 else "full")
        steps.append([dict(op="face", gaze="center", blink=blink, name=name, **target), {"op": "wait", "frames": 3}, {"op": "shot", "name": name}])
    steps.append([dict(op="face", value="reset", name="face-99-reset-end", **target)])
    for step in steps:
        validate_ops(step)
    return steps


def check_records(directory, expected_prefab: str) -> list[str]:
    """Problems in the structured `face` records an operator captured: wrong prefab, identity mismatch, an unresolved problem, or an unrestored reset.

    Records are written by the editor to <out>/face/<name>.json. This binds them to the EXACT prefab asset and refuses emulation records that
    do not say what they are.
    """
    out: list[str] = []
    files = sorted(Path(directory).glob("*.json"))
    if not files:
        return ["no face records in %s" % directory]
    for path in files:
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("schema") != "af-review-face/1":
            out.append("%s: not an af-review-face/1 record" % path.name)
            continue
        if "EDITOR EMULATION" not in (rec.get("kind") or ""):
            out.append("%s: the record does not label itself editor emulation" % path.name)
        if rec.get("request") != "reset":
            if rec.get("prefabAsset") != expected_prefab:
                out.append("%s: prefab %r is not the expected %r" % (path.name, rec.get("prefabAsset"), expected_prefab))
            if rec.get("identityMatch") is not True:
                out.append("%s: identity did not MATCH" % path.name)
        if rec.get("problems"):
            out.append("%s: unresolved problems: %s" % (path.name, "; ".join(rec["problems"])))
        if rec.get("request") == "reset" and rec.get("restoredOk") is not True:
            out.append("%s: reset did not restore authored weights / neutral eyes" % path.name)
        if (rec.get("request") or "").startswith("viseme=") and rec.get("lipSyncBound") is not True:
            out.append("%s: viseme record on a candidate whose descriptor lip sync is not bound" % path.name)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inst", default=None, help="candidate id (default: the review's current candidate)")
    ap.add_argument("--print", action="store_true", dest="show")
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--check-records", metavar="DIR", default=None, help="validate the face records in DIR (needs --prefab)")
    ap.add_argument("--prefab", default=None, help="the exact expected prefab asset path")
    a = ap.parse_args(argv)
    if a.check_records:
        if not a.prefab:
            ap.error("--check-records needs --prefab")
        bad = check_records(a.check_records, a.prefab)
        print(json.dumps({"problems": bad}, indent=1))
        return 1 if bad else 0
    steps = review_sequence(a.inst)
    if a.show or not a.send:
        print(json.dumps(steps, indent=1))
        return 0
    from tools.af.unity_review import review_cmd
    for n, ops in enumerate(steps):
        out = review_cmd.send(ops, timeout=a.timeout, label="face%02d" % n)
        print(json.dumps({"step": n, "status": out.get("status"), "error": out.get("error"), "notes": out.get("notes")}))
        if out.get("status") != "ok":
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
