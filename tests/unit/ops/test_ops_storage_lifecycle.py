"""One storage reservation per repair job (factory/storage.py open_lifecycle), opened by finish-repair and keyed by the operation id: the Blender writer is its first
phase, the Unity import that verifies the successor joins it, and it is closed at the job's recorded outcome.  Real entry point (registry.call("finish-repair")),
Blender stubbed as in test_ops_recovery.py; every disk reading is a fixture."""
import pytest

from factory import storage as ST
from factory.ops import operations as OPS, ownership as OWN
from tests.unit.ops.test_ops_recovery import PRODUCT, cat, world  # noqa: F401 - fixture

ROOMY = {"free_bytes": 500 * 2 ** 30, "items": {}}


def live(repo):
    return ST.reservations(repo)["live"]


def test_a_repair_holds_one_reservation_from_its_writer_to_the_recorded_outcome_and_the_unity_phase_joins_it(world):  # noqa: F811
    seen = []
    world.during = lambda: seen.append([(r["key"], r["need_gb"], [h["phase"] for h in r["holders"]]) for r in live(world.repo)])
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "OK" and doc["stage"] == "AWAITING_VERIFICATION"
    assert seen == [[(doc["operation_id"], 2.5, ["blender-writer"])]]                                      # while the writer ran: one reservation, keyed by the operation id
    after = live(world.repo)
    assert len(after) == 1 and after[0]["key"] == doc["operation_id"] and after[0]["holders"] == []       # the writer ended; the job keeps its space for the Unity import
    assert after[0]["need_gb"] == 2.5                                                                      # exactly what the Unity verification still needs: the writer's output is on disk, not reserved again
    assert after[0]["phases"][0]["phase"] == "blender-writer" and after[0]["phases"][0]["t_end"] is not None
    unity = ST.reserve(world.repo, "ship-chain x (export,project,build)", 2.5, measured=ROOMY, key=doc["operation_id"], sample_s=0)
    assert isinstance(unity, ST.Phase) and sum(r["need_gb"] for r in live(world.repo)) == 2.5              # joined, not added
    unity.release(measured=ROOMY)
    rep = ST.close_lifecycle(world.repo, doc["operation_id"], "retained", measured=ROOMY)
    assert [p["phase"] for p in rep["phases"]] == ["blender-writer", "ship-chain x (export,project,build)"] and rep["outcome"] == "retained" and live(world.repo) == []
    again = world.call("finish-repair", job=world.job)                                                     # a repeated request reads the recorded outcome and reserves nothing
    assert again["stage"] == "AWAITING_VERIFICATION" and live(world.repo) == [] and len(world.launches) == 1


def test_a_rejected_repair_releases_its_reservation_at_once(world):  # noqa: F811
    world.behave = "regress"
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "FAILED" and cat(doc) == "REGRESSION_REJECTED" and live(world.repo) == []
    rep = ST.lifecycle_report(world.repo, doc["operation_id"])
    assert rep["outcome"] == "repair_failed" and [p["phase"] for p in rep["phases"]] == ["blender-writer"]


def test_a_job_the_disk_budget_refuses_starts_nothing_and_leaves_nothing_behind(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(OPS.B, "storage_measure", lambda repo: {"free_bytes": int(21.0 * 2 ** 30), "items": {}})          # 21 GB free: under the floor plus this job
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "REFUSED" and cat(doc) == "RESOURCE_SHORTAGE" and "floor" in doc["failure"]["detail"]
    assert world.launches == [] and not world.receipt.exists() and live(world.repo) == []
    d = OWN.launch_dir(world.repo, PRODUCT)
    assert not d.is_dir() or not list(d.glob("*.json"))                                                    # no launch registration is left either


def test_a_writer_killed_mid_run_leaves_a_reservation_that_expires_instead_of_holding_space_for_ever(world):  # noqa: F811
    world.behave = "die-mid"
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job)
    rec = live(world.repo)
    assert len(rec) == 1 and rec[0]["holders"][0]["phase"] == "blender-writer"                              # this process "is" the dead dispatcher, so it still counts as held
    gone = lambda pid, started: False
    import time
    assert ST.reservations(world.repo, alive=gone, now=time.time() + ST.LIFE_HOLD_S + 1)["live"] == []    # with its process gone it reserves nothing after the bounded hold
