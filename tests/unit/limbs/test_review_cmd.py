"""The review command channel: one command = one id = one file pair; a stale or foreign result is never mistaken for the answer."""
import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "tools/af/unity_review/review_cmd.py"
# the review tooling is TRACKED (tools/af/unity_review): a clean checkout runs these
spec = importlib.util.spec_from_file_location("review_cmd", SRC)
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def fake_editor(cmd_dir, stop, delay=0.05, mislabel=None):
    """Answers every <id>.json with <id>.result.json (id = the FILE's id), like the editor's poller."""
    cmd_dir = Path(cmd_dir)
    while not stop.is_set():
        for f in sorted(cmd_dir.glob("*.json")):
            if f.name.endswith(".result.json"):
                continue
            stem = f.stem
            if (cmd_dir / (stem + ".result.json")).exists():
                continue
            doc = json.loads(f.read_text(encoding="utf-8"))
            time.sleep(delay)
            out = {"id": mislabel or stem, "status": "ok", "notes": ["ran " + doc["ops"][0]["op"]]}
            (cmd_dir / (stem + ".result.tmp")).write_text(json.dumps(out), encoding="utf-8")
            (cmd_dir / (stem + ".result.tmp")).replace(cmd_dir / (stem + ".result.json"))
            f.replace(cmd_dir / (stem + ".json.done"))
        time.sleep(0.02)


@pytest.fixture
def editor(tmp_path):
    stop = threading.Event()
    threads = []

    def start(**kw):
        t = threading.Thread(target=fake_editor, args=(tmp_path, stop), kwargs=kw, daemon=True)
        t.start()
        threads.append(t)

    yield tmp_path, start
    stop.set()
    for t in threads:
        t.join(2)


def test_ids_are_unique_even_in_the_same_second():
    ids = {rc.new_id() for _ in range(500)}
    assert len(ids) == 500
    assert len({rc.new_id("x") for _ in range(50)}) == 50


def test_two_concurrent_commands_get_their_own_results(editor):
    cmd, start = editor
    start()
    got = {}

    def run(tag):
        got[tag] = rc.send([{"op": tag}], cmd_dir=cmd, timeout=10, poll=0.02)

    threads = [threading.Thread(target=run, args=(t,)) for t in ("info", "scan")]
    [t.start() for t in threads]
    [t.join(15) for t in threads]
    assert got["info"]["notes"] == ["ran info"] and got["scan"]["notes"] == ["ran scan"]
    assert got["info"]["id"] != got["scan"]["id"]
    # consumed results and commands are archived, not left to be confused with the next command
    assert not list(cmd.glob("*.result.json")) and len(list((cmd / "consumed").glob("*.result.json"))) == 2


def test_a_stale_result_for_the_same_id_is_refused_not_returned(tmp_path):
    (tmp_path / "old-1.result.json").write_text(json.dumps({"id": "old-1", "status": "ok", "notes": ["STALE"]}), encoding="utf-8")
    with pytest.raises(rc.IdCollision, match="already used"):
        rc.send([{"op": "info"}], cmd_dir=tmp_path, cid="old-1", timeout=1)
    assert not (tmp_path / "old-1.json").exists()          # nothing was sent


def test_an_archived_id_cannot_be_reused(editor):
    cmd, start = editor
    start()
    rc.send([{"op": "info"}], cmd_dir=cmd, cid="job-1", timeout=10, poll=0.02)
    with pytest.raises(rc.IdCollision):
        rc.send([{"op": "info"}], cmd_dir=cmd, cid="job-1", timeout=1)


def test_a_result_answering_another_command_is_a_clear_error(editor):
    cmd, start = editor
    start(mislabel="someone-else")
    with pytest.raises(rc.WrongResult, match="someone-else"):
        rc.send([{"op": "info"}], cmd_dir=cmd, cid="mine-1", timeout=10, poll=0.02)


def test_an_editor_rejection_surfaces_as_a_collision_error(tmp_path):
    def reject():
        time.sleep(0.2)
        (tmp_path / "r-1.rejected-abc.result.json").write_text(json.dumps({"id": "r-1", "status": "error", "error": "COMMAND ID COLLISION: r-1"}), encoding="utf-8")
    threading.Thread(target=reject, daemon=True).start()
    with pytest.raises(rc.IdCollision, match="COLLISION"):
        rc.send([{"op": "info"}], cmd_dir=tmp_path, cid="r-1", timeout=5, poll=0.05)


def test_timeout_is_explicit(tmp_path):
    with pytest.raises(TimeoutError, match="Play Mode"):
        rc.send([{"op": "info"}], cmd_dir=tmp_path, timeout=0.3, poll=0.05)


def test_bad_ids_are_refused(tmp_path):
    for bad in ("../x", "a b"):
        with pytest.raises(rc.CommandError):
            rc.send([], cmd_dir=tmp_path, cid=bad, timeout=1)
