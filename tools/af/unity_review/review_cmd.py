"""Drive the RUNNING AF Review editor (no new Unity, no lease): drop a command file, wait for ITS result.

    python review_cmd.py '[{"op":"state","pose":"Elbow 120","camera":"Elbow crease L"},{"op":"view","inst":"all","mode":"flat"},{"op":"shot","name":"x"}]'
    python review_cmd.py --ops-file ops.json [--id my-label]

Ops (see Assets/AFReview/Runtime/AFReviewCommands.cs): state{pose,side,left,right,weight,camera,yaw,pitch,zoom},
pose, cam{name | dir,dist,bone,side}, view{inst:all|id, mode:lit|albedo|flat|smooth|normals|uv|backface|weight|strain,
tex_off/bs_off/wire/layer:on|off, bone}, show{ids}, focus{name}, repro{name}, compare{name}, record{name,ids(views)}, scan, reloaddata,
rehash, humansig, stats, wait{frames}, ui{value:hide|show|panel-off|panel-on}, info, shot{name,w,h,ui},
face{viseme:0-14|sil..ou|vrc.v_*|reset, gaze:center|left|right|up|down|reset, amount, blink, camera, inst, name | value:reset}
(face = EDITOR EMULATION of the descriptor/FX mapping, validated here by tools.af.unity_review.face_ops before anything is sent).

PROTOCOL (one command = one id = one file pair; nothing is shared between commands):
  cmd/<id>.json            the command, written atomically (<id>.tmp then rename)
  cmd/<id>.result.json     the editor's answer, named by the FILE's id, written atomically and complete
  cmd/consumed/            where THIS client archives the command and result it consumed
The id is `<label or c HHMMSS>-<random nonce>`: two commands never share one, even in the same second. The client refuses an id that
already has any trace (command, running, archived, result), waits only for ITS result, and raises a clear error if the result carries
another id. The editor never overwrites an unread result: a command whose result name is taken is rejected, unrun, with its own file.
"""
import argparse
import json
import re
import secrets
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import WORK  # noqa: E402
from tools.af.unity_review.face_ops import FaceOpError, validate_ops  # noqa: E402
CMD = WORK / "out" / "cmd"
ID_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


class CommandError(RuntimeError):
    pass


class IdCollision(CommandError):
    pass


class WrongResult(CommandError):
    pass


def new_id(label=None):
    return "%s-%s" % (label or time.strftime("c%H%M%S"), secrets.token_hex(3))


def traces(cmd_dir, cid):
    """Every file that says this id has been used."""
    cmd_dir = Path(cmd_dir)
    names = [cid + ".json", cid + ".json.running", cid + ".json.done", cid + ".result.json", cid + ".tmp"]
    found = [cmd_dir / n for n in names if (cmd_dir / n).exists()]
    consumed = cmd_dir / "consumed"
    found += [consumed / n for n in names if (consumed / n).exists()]
    return found


class CommandTimeout(TimeoutError):
    """No result within the wait. The command is NOT cancelled and NOT known to have failed: it may still be running (a cold-cache inspect takes minutes).
    `cid` is its id: reattach with wait_result(cid), never resubmit the same work under a new id while this one is unresolved."""

    def __init__(self, cid, timeout):
        super().__init__("no result for %r within %ds: is the review editor in Play Mode? (the command is NOT cancelled; reattach with wait_result(%r) or `review_cmd --wait-id %s`, do not resubmit it)" % (cid, timeout, cid, cid))
        self.cid = cid
        self.timeout = timeout


def submit(ops, cmd_dir=CMD, cid=None, label=None):
    """Write one command (atomically) and return its id. Raises IdCollision / CommandError; nothing is sent in that case."""
    cmd_dir = Path(cmd_dir)
    try:
        validate_ops(ops)
    except FaceOpError as exc:
        raise CommandError("refused before sending: %s" % exc) from exc
    cid = cid or new_id(label)
    if not ID_RX.fullmatch(cid):
        raise CommandError("bad command id %r" % cid)
    cmd_dir.mkdir(parents=True, exist_ok=True)
    used = traces(cmd_dir, cid)
    if used:
        raise IdCollision("command id %r is already used (%s): a stale or foreign result could be mistaken for the answer. Use a fresh id."
                          % (cid, ", ".join(p.name for p in used)))
    tmp = cmd_dir / (cid + ".tmp")
    tmp.write_text(json.dumps({"id": cid, "ops": ops}), encoding="utf-8", newline="\n")
    tmp.replace(cmd_dir / (cid + ".json"))
    return cid


def wait_result(cid, cmd_dir=CMD, timeout=180.0, poll=0.3):
    """Wait for THE result of command `cid` (reattachable: call again after a CommandTimeout). Also finds a result this client already archived under
    cmd/consumed. Raises CommandTimeout (command left untouched), IdCollision (editor rejected it), WrongResult."""
    cmd_dir = Path(cmd_dir)
    res_path = cmd_dir / (cid + ".result.json")
    archived = cmd_dir / "consumed" / (cid + ".result.json")
    t0 = time.time()
    while True:
        rejected = sorted(cmd_dir.glob(cid + ".rejected-*.result.json"))
        if rejected:
            raise IdCollision("the editor rejected command %r: %s" % (cid, json.loads(rejected[0].read_text(encoding="utf-8")).get("error")))
        for path in (res_path, archived):
            if path.exists():
                time.sleep(0.05)
                try:
                    out = json.loads(path.read_text(encoding="utf-8"))
                except ValueError:
                    time.sleep(poll)
                    continue
                if out.get("id") != cid:
                    raise WrongResult("result file %s answers command %r, not %r" % (path.name, out.get("id"), cid))
                if path == res_path:
                    archive = cmd_dir / "consumed"
                    archive.mkdir(exist_ok=True)
                    for n in (cid + ".result.json", cid + ".json.done"):
                        if (cmd_dir / n).exists():
                            shutil.move(str(cmd_dir / n), str(archive / n))
                return out
        if time.time() - t0 >= timeout:
            raise CommandTimeout(cid, timeout)
        time.sleep(poll)


def send(ops, cmd_dir=CMD, cid=None, timeout=180.0, poll=0.3, label=None):
    """Write one command and return the parsed result for THAT command. Raises IdCollision / WrongResult / CommandTimeout (a TimeoutError carrying .cid)."""
    cid = submit(ops, cmd_dir, cid, label)
    return wait_result(cid, cmd_dir, timeout, poll)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ops", nargs="?")
    ap.add_argument("--ops-file")
    ap.add_argument("--id", default=None, help="a label; a random nonce is always appended")
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--wait-id", default=None, help="reattach to an already submitted command id (after a timeout) instead of sending a new one")
    a = ap.parse_args(argv)
    try:
        if a.wait_id:
            out = wait_result(a.wait_id, timeout=a.timeout)
        else:
            ops = json.loads(Path(a.ops_file).read_text(encoding="utf-8") if a.ops_file else a.ops)
            out = send(ops, timeout=a.timeout, label=a.id)
    except (CommandError, TimeoutError) as exc:
        print("ERROR: %s" % exc)
        return 2
    print(json.dumps(out, indent=1))
    return 0 if out.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
