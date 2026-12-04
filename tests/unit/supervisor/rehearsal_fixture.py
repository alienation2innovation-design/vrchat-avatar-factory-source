"""A rehearsal's chronicle, built honestly, so a test can then break it.

WHY THIS IS A FILE AND NOT A COPY-PASTE. Two suites need the same
corroborating log: `test_rehearsal.py`, which checks that the
reconstruction can say NO, and `test_supervisor_certification.py`, which
checks that a receipt nothing corroborates does not certify anything.
Two hand-maintained copies of a fixture is two chances for one of them
to drift into agreeing with the code it is supposed to contradict.

Every event carries a real subject digest over a real file, because
`chronicle.event.build` refuses a VERIFIED event with no
`subject.sha256` -- and it is right to. A fixture that had to weaken
that rule to exist would be testing a chronicle nobody runs.
"""
from __future__ import annotations

from factory.chronicle.proposal import sha256_file
from factory.chronicle.writer import Chronicle
from factory.supervisor import rehearsal as R

AVATAR = "lord-zyvrax"


def _subject(root, name, text="fixture"):
    path = root / "builds" / "_rehearsal" / "_fixture" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_bytes(text.encode("utf-8"))
    return {"path": path.as_posix(), "sha256": sha256_file(path)}


def seed(root, *, lanes=(R.BLENDER_LANE, R.HOST_LANE, R.DOOMED_LANE,
                         R.REFILL_LANE),
         inject_failure=True, refill=True, capacity_probe=True,
         lease=True, worktree_preserved=True, human_asked=False,
         duplicate_launch=False, forbidden_event=False,
         restart_recovery=True, restart_relaunched=False,
         blender_delivered=True, run_id="fixture-run",
         classification="EXTERNAL_BLOCKER"):
    """Append one rehearsal's worth of events. Returns the chronicle.

    Every knob turns ONE fact off, so a test can name exactly which
    absence it is proving is fatal.
    """
    chronicle = Chronicle(root, AVATAR)

    def key(*parts):
        return ":".join(("rehearsal", run_id) + parts)

    for name in lanes:
        chronicle.append(
            "lane_launched", actor_type="supervisor", status="VERIFIED",
            logical_key=key(name, "worktree"),
            rehearsal_run=run_id,
        subject=_subject(root, f"{name}.git", name),
            lane=name, worktree=f".worktrees/rehearsal-{name}",
            worktree_head="0" * 12,
            resource="blender" if name == R.BLENDER_LANE else "host",
            human_asked=human_asked or None,
            why="a lane identity that is a string is not an identity")

    if duplicate_launch and lanes:
        # Same logical_key, DIFFERENT subject bytes -- so the event id
        # differs and the append is not deduplicated. This is what a
        # supervisor launching one task twice actually leaves behind.
        chronicle.append(
            "lane_launched", actor_type="supervisor", status="VERIFIED",
            logical_key=key(lanes[0], "worktree"),
            rehearsal_run=run_id,
        subject=_subject(root, f"{lanes[0]}.git.again", "again"),
            lane=lanes[0], worktree=f".worktrees/rehearsal-{lanes[0]}",
            worktree_head="1" * 12, resource="host",
            why="the same lane, launched a second time")

    if lease:
        chronicle.append(
            "lease_acquired", actor_type="supervisor", status="VERIFIED",
            logical_key=key(R.BLENDER_LANE, "lease"),
            rehearsal_run=run_id,
        subject=_subject(root, "lease", "lease"),
            lane=R.BLENDER_LANE, resource="blender", capacity=1,
            canonical=True, acquired_utc="2026-09-05T00:00:00Z",
            why="the launcher owns the whole open-mutate-save cycle")

    if capacity_probe:
        chronicle.append(
            "note", actor_type="supervisor", status="VERIFIED",
            logical_key=key("capacity-probe"),
            rehearsal_run=run_id,
        subject=_subject(root, "probe", "probe"),
            lane="capacity-probe", resource="blender",
            second_holder_refused=True, probe_result="REFUSED",
            why="capacity 1 is only meaningful while somebody holds it")

    if restart_recovery:
        chronicle.append(
            "note", actor_type="supervisor", status="VERIFIED",
            logical_key=key("restart-recovery"),
            rehearsal_run=run_id,
        subject=_subject(root, "cold-read", "cold"),
            lane="restart-recovery",
            recovered_lanes=sorted(lanes),
            expected_lanes=sorted(lanes),
            recovered_every_lane=True,
            relaunched_nothing=not restart_relaunched,
            lease_owner_still_visible=lease,
            why="a restart reconstructs its lanes from the log alone")

    if inject_failure:
        chronicle.append(
            "backend_unavailable", actor_type="supervisor",
            status="VERIFIED",
            logical_key=key(R.DOOMED_LANE, "backend"),
            rehearsal_run=run_id,
        subject=_subject(root, "partial-state", "partial"),
            lane=R.DOOMED_LANE, classification=classification,
            killed_pid=1, exit_code=1,
            worktree=f".worktrees/rehearsal-{R.DOOMED_LANE}",
            worktree_preserved=worktree_preserved,
            partial_state_preserved=True, blocks="this lane only",
            why="a killed worker blocks ITS lane")

    chronicle.append(
        "lane_collected", actor_type="supervisor", status="VERIFIED",
        logical_key=key(R.BLENDER_LANE, "collected"),
        rehearsal_run=run_id,
        subject=_subject(root, "measurement", "measurement"),
        lane=R.BLENDER_LANE, exit_code=0 if blender_delivered else 17,
        outcome="DELIVERED" if blender_delivered else "FAILED",
        evidence={"measurement": "measurement.json",
                  "sha256": "0" * 64} if blender_delivered else None,
        held_lease_throughout=True,
        why="real Blender work, read-only on the source, into scratch")

    chronicle.append(
        "lane_collected", actor_type="supervisor", status="VERIFIED",
        logical_key=key(R.HOST_LANE, "collected"),
        rehearsal_run=run_id,
        subject=_subject(root, "census", "census"),
        lane=R.HOST_LANE, exit_code=0, outcome="DELIVERED",
        continued_while_blender_held=True,
        continued_while_backend_down=inject_failure or None,
        why="host-side work is independent of the geometry lease")

    if refill:
        chronicle.append(
            "lane_launched", actor_type="supervisor", status="VERIFIED",
            logical_key=key(R.REFILL_LANE, "refill"),
            rehearsal_run=run_id,
        subject=_subject(root, "refill.git", "refill"),
            lane=R.REFILL_LANE, resource="host",
            became_ready_because=f"{R.HOST_LANE} completed",
            launched_while_lane_failed=R.DOOMED_LANE,
            launched_while_blender_held=R.BLENDER_LANE,
            human_asked=human_asked or None,
            why="capacity freed by a finished lane is refilled immediately")

    if lease:
        chronicle.append(
            "lease_released", actor_type="supervisor", status="VERIFIED",
            logical_key=key(R.BLENDER_LANE, "lease-released"),
            rehearsal_run=run_id,
        subject=_subject(root, "lease", "lease"),
            lane=R.BLENDER_LANE, resource="blender",
            released_utc="2026-09-05T00:01:00Z",
            why="the transaction ends when the subprocess does")

    if forbidden_event:
        chronicle.append(
            "promoted", actor_type="supervisor", status="VERIFIED",
            logical_key=key("promoted-something"),
            rehearsal_run=run_id,
        subject=_subject(root, "promoted", "promoted"),
            lane=R.BLENDER_LANE,
            why="a rehearsal that promoted is not a rehearsal")

    return chronicle
