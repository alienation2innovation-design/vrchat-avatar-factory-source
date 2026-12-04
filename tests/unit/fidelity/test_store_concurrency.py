"""Write-once has to survive two writers arriving at the same moment.

THE DEFECT THIS FILE EXISTS TO PIN DOWN. The first `ContextStore.put`
checked `path.exists()` and then wrote through a temporary file and
`os.replace`. Between the check and the replace there is a window, and
`os.replace` OVERWRITES -- so two processes that both find the address
free will both write, and the second silently destroys the first.

That is not a theoretical race. Wave lanes are launched in parallel by
design (`tools/af/wave.py` spawns them), receipts are written at finish,
and `builds/` is immutable by project rule -- a rule that a
last-writer-wins store quietly does not implement.

The repair is to let the OPERATING SYSTEM decide who created the file:
one atomic create-if-absent, which exactly one caller can win. Everyone
else takes the losing branch and compares content, which is where the
existing idempotence and disagreement rules already live.

REAL PROCESSES, NOT THREADS. A thread test would share the interpreter's
own state and could pass against an implementation that only holds a
lock in memory. `builds/` is written by separate `subprocess.Popen`
workers, so the test uses separate processes too.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from factory.fidelity import sealed, store as S
from factory.fidelity.identity import FidelityRefused

REPO = Path(__file__).resolve().parents[3]


def _record(marker):
    body = {"schema": "af-synthetic-record/1", "marker": marker,
            "utc": "2026-09-09T00:00:00Z"}
    body["digest"] = sealed.digest_of(body)
    return body


WRITER = textwrap.dedent(
    """
    import json, sys, time
    sys.path.insert(0, sys.argv[1])
    from factory.fidelity.store import ContextStore
    root, address, body, gate = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    record = json.loads(body)
    # Every writer waits on the same wall-clock instant, so they collide
    # rather than politely queueing.
    target = float(gate)
    while time.time() < target:
        pass
    try:
        ContextStore(root).put_at(address, record)
        print("WROTE")
    except Exception as exc:
        print("REFUSED %s" % type(exc).__name__)
    """
)


def _spawn(root, address, record, gate):
    return subprocess.Popen(
        [sys.executable, "-c", WRITER, str(REPO), str(root), address,
         json.dumps(record), "%.6f" % gate],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_two_concurrent_first_writers_cannot_both_win(tmp_path):
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: both processes find the
    address free, both write, and the loser's bytes are gone with no
    error anywhere.

    `put_at` is used rather than `put` so the two writers deliberately
    aim at the SAME address with DIFFERENT content -- content addressing
    would otherwise separate them and the race would never be exercised.
    """
    import time
    root = tmp_path / "contexts"
    root.mkdir(parents=True)
    address = "b" * 64
    gate = time.time() + 1.5
    procs = [_spawn(root, address, _record("writer-%d" % i), gate)
             for i in range(6)]
    outs = [p.communicate() for p in procs]
    verdicts = [o[0].strip() for o in outs]
    assert all(v for v in verdicts), "a writer produced no verdict: %r" % outs
    wrote = [v for v in verdicts if v == "WROTE"]
    assert len(wrote) == 1, (
        "%d writers believed they created the record. Exactly one may: the "
        "rest must take the losing branch and compare content. verdicts=%r"
        % (len(wrote), verdicts))

    stored = json.loads((root / ("%s.json" % address)).read_text(
        encoding="utf-8"))
    assert stored["marker"].startswith("writer-")
    assert sealed.digest_of({k: v for k, v in stored.items()
                             if k != "digest"}) == stored["digest"]


def test_a_partially_written_record_is_refused_rather_than_returned(tmp_path):
    """The cost of create-if-absent is that a crash can leave a truncated
    file. It must fail LOUDLY on read rather than resolve to something."""
    store = S.ContextStore(tmp_path / "contexts")
    record = _record("intact")
    store.put(record)
    path = tmp_path / "contexts" / ("%s.json" % record["digest"])
    path.write_text(path.read_text(encoding="utf-8")[:20], encoding="utf-8")
    with pytest.raises(Exception):
        store.get(record["digest"])


def test_an_identical_reseal_is_idempotent(tmp_path):
    """BOUNDARY. Retry-after-timeout is normal; it must not be an error."""
    store = S.ContextStore(tmp_path / "contexts")
    record = _record("intact")
    first = store.put(record)
    before = first.read_bytes()
    second = store.put(record)
    assert first == second
    assert first.read_bytes() == before


def test_a_differing_write_to_a_taken_address_refuses(tmp_path):
    store = S.ContextStore(tmp_path / "contexts")
    address = "c" * 64
    store.put_at(address, _record("first"))
    with pytest.raises(FidelityRefused, match="different content"):
        store.put_at(address, _record("second"))
