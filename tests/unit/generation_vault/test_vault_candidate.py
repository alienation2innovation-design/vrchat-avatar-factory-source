"""SUCCEEDED_REMOTE -> VAULTED, and every way it legitimately does not.

``vault_candidate`` is the only function in this lane that moves a
state, and every move it reports goes through the frozen
``check_transition``. So these tests are as much about the states it
REFUSES to reach as the one it reaches.
"""

from __future__ import annotations

import hashlib
import json
import time

import pytest

from factory.generation import vault as V
from factory.generation.remote_contract import RemoteState

from . import support
from .provenance_support import make_provenance_factory
from .support import RecordingDriver, Served, item, loopback_server, snapshot


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _routes(mesh: bytes) -> dict:
    return {
        "/model.glb": Served(mesh),
        "/base_color.png": Served(b"base" * 64),
        "/front.png": Served(b"thumb" * 32),
    }


def _plan(base: str, mesh: bytes) -> list:
    return [
        item(base, "/model.glb", name="candidate.glb", kind="mesh",
             expected_sha256=_sha(mesh)),
        item(base, "/base_color.png", name="base_color.png", kind="pbr",
             expected_sha256=_sha(b"base" * 64)),
        item(base, "/front.png", name="front.png", kind="thumbnail",
             expected_sha256=_sha(b"thumb" * 32)),
    ]


# ---------------------------------------------------------------------
# The whole move
# ---------------------------------------------------------------------


def test_a_clean_run_reaches_VAULTED_with_everything_in_place(layout, fetcher,
                                                              mesh_glb):
    future = int(time.time() * 1000) + 3 * 24 * 3600 * 1000
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot(expires_ms=future)],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher,
            provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.VAULTED, outcome.reasons
    assert outcome.vaulted is True
    assert outcome.retrieve_calls == 1

    # The layout in the brief.
    assert (layout.vault_dir / "model.glb").read_bytes() == mesh_glb
    assert (layout.vault_dir / "textures" / "base_color.png").is_file()
    assert (layout.vault_dir / "thumbnails" / "front.png").is_file()
    assert layout.checksums_path.is_file()
    assert layout.provenance_path.is_file()
    assert layout.is_complete() is True

    # ...and nothing half-written anywhere in it.
    assert list(layout.vault_dir.rglob("*.part")) == []


def test_pre_finalize_import_hook_is_included_in_vault_integrity(layout,
                                                                 fetcher,
                                                                 mesh_glb):
    called = []

    def bind_source(outcome):
        called.append(outcome.layout.vault_dir)
        path = outcome.layout.vault_dir / "source-authority.json"
        path.write_text('{"disposition":"SOURCE_AUTHORITY"}\n', "utf-8")

    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory(),
            pre_finalize_hook=bind_source)

    assert called == [layout.vault_dir]
    assert outcome.state is RemoteState.VAULTED
    assert "source-authority.json" in outcome.checksums["files"]
    assert V.verify_vault(layout)["verified"] is True


def test_checksums_cover_every_artifact_and_say_what_they_do_not(layout,
                                                                 fetcher,
                                                                 mesh_glb):
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.VAULTED
    checksums = json.loads(layout.checksums_path.read_text(encoding="utf-8"))
    on_disk = {
        str(p.relative_to(layout.vault_dir)).replace("\\", "/")
        for p in layout.vault_dir.rglob("*") if p.is_file()}
    covered = set(checksums["files"])
    assert covered == on_disk - set(checksums["excluded"])
    assert set(checksums["excluded"]) >= {"checksums.json", "provenance.json"}
    assert "written AFTER this file" in checksums["excluded_why"]

    for relative, entry in checksums["files"].items():
        raw = (layout.vault_dir / relative).read_bytes()
        assert entry["sha256"] == _sha(raw)
        assert entry["bytes"] == len(raw)


def test_the_provenance_records_the_measured_hashes_not_asserted_ones(
        layout, fetcher, mesh_glb):
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mesh_glb)])
        V.vault_candidate(driver=driver, remote_task_id="task-abc",
                          layout=layout, fetcher=fetcher,
                          provenance_factory=make_provenance_factory())

    record = json.loads(layout.provenance_path.read_text(encoding="utf-8"))
    assert record["artifacts"]["mesh_sha256"] == _sha(mesh_glb)
    assert record["artifacts"]["mesh_bytes"] == len(mesh_glb)
    assert record["artifacts"]["mesh_validated"] is True
    assert record["artifacts"]["mesh_vertices"] == 8
    assert record["review"]["visual_pass"] == "PENDING"
    assert record["rights"]["commercial_use_cleared"] is False
    assert record["cost"]["consumed_credits"] is None
    names = {f["name"] for f in record["artifacts"]["files"]}
    # Everything the checksum manifest covers, which is the three
    # downloads PLUS the validation report the vault wrote itself.
    assert names == {"model.glb", "textures/base_color.png",
                     "thumbnails/front.png", V.GLB_VALIDATION_FILENAME}


# ---------------------------------------------------------------------
# retrieve-before-download, always
# ---------------------------------------------------------------------


def test_retrieve_happens_before_a_single_byte_is_fetched(layout, mesh_glb):
    order: list[str] = []
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mesh_glb)],
                                 events=order)
        real = V.http_fetcher(timeout=10.0)

        def _tracked(url):
            order.append(f"fetch:{url.path}")
            return real(url)

        V.vault_candidate(driver=driver, remote_task_id="task-abc",
                          layout=layout, fetcher=_tracked,
                          provenance_factory=make_provenance_factory())

    assert order[0] == "retrieve"
    assert order[1] == "download_plan"
    assert all(step.startswith("fetch:") for step in order[2:])


def test_the_FRESHEST_urls_are_used_because_it_re_retrieves(layout,
                                                            mesh_glb):
    """AMBIGUITY 1: the vendor does not document whether re-fetching a
    task mints new URLs. Re-fetching first is correct under either
    answer, and this is the case where it MATTERS: the stale plan points
    at a route that no longer serves."""
    stale = _routes(mesh_glb)
    fresh = {f"/fresh{k}": v for k, v in stale.items()}
    with loopback_server(fresh) as base:
        stale_plan = _plan(base, mesh_glb)              # points at /model.glb
        fresh_plan = [
            item(base, "/fresh/model.glb", name="candidate.glb", kind="mesh",
                 expected_sha256=_sha(mesh_glb)),
            item(base, "/fresh/base_color.png", name="base_color.png",
                 kind="pbr", expected_sha256=_sha(b"base" * 64)),
            item(base, "/fresh/front.png", name="front.png", kind="thumbnail",
                 expected_sha256=_sha(b"thumb" * 32)),
        ]
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[fresh_plan, stale_plan])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=V.http_fetcher(timeout=10.0),
            provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.VAULTED, outcome.reasons
    assert driver.retrieve_calls == ["task-abc"]


# ---------------------------------------------------------------------
# Expiry is a REFUSAL
# ---------------------------------------------------------------------


def test_an_expired_retention_window_is_ASSETS_EXPIRED_and_downloads_nothing(
        layout, fetcher, mesh_glb):
    now = 1_800_000_000_000
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot(expires_ms=now - 1)],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, now_ms=now,
            provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.ASSETS_EXPIRED
    assert outcome.state.terminal is True
    assert outcome.state.fail_closed is True
    assert driver.plan_calls == [], "it did not even ask for a plan"
    assert outcome.downloads == ()
    assert not layout.vault_dir.exists()
    joined = " ".join(outcome.reasons)
    assert "refusal, not a retry" in joined
    assert "Gary's decision" in joined


def test_expiry_exactly_now_is_expired_because_the_race_is_already_lost(
        layout, fetcher, mesh_glb):
    now = 1_800_000_000_000
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot(expires_ms=now)],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, now_ms=now,
            provenance_factory=make_provenance_factory())
    assert outcome.state is RemoteState.ASSETS_EXPIRED


def test_an_unknown_expiry_is_not_treated_as_expired(layout, fetcher,
                                                     mesh_glb):
    """``expires_ms=None`` means the vendor did not tell us. UNKNOWN is
    not a deadline, and refusing on it would strand a live task."""
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot(expires_ms=None)],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher,
            provenance_factory=make_provenance_factory())
    assert outcome.state is RemoteState.VAULTED


# ---------------------------------------------------------------------
# A failed download self-loops. It is free, and it is not VAULTED.
# ---------------------------------------------------------------------


def test_a_failed_download_is_SUCCEEDED_DOWNLOAD_PENDING_not_VAULTED(
        layout, fetcher, mesh_glb):
    routes = _routes(mesh_glb)
    routes["/base_color.png"] = Served(b"corrupted")
    with loopback_server(routes) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.SUCCEEDED_DOWNLOAD_PENDING
    assert outcome.state.terminal is False
    assert not layout.provenance_path.exists()
    assert not layout.checksums_path.exists()
    assert layout.is_complete() is False
    assert "costs nothing and touches no paid call" in " ".join(
        outcome.reasons)


def test_the_self_loop_is_a_legal_transition_and_recovers(layout, fetcher,
                                                          mesh_glb):
    routes = _routes(mesh_glb)
    routes["/base_color.png"] = Served(b"corrupted")
    with loopback_server(routes) as base:
        plan = _plan(base, mesh_glb)
        driver = RecordingDriver(snapshots=[snapshot()], plans=[plan])
        state = RemoteState.SUCCEEDED_REMOTE
        for _ in range(3):
            outcome = V.vault_candidate(
                driver=driver, remote_task_id="task-abc", layout=layout,
                fetcher=fetcher, entry_state=state,
                provenance_factory=make_provenance_factory())
            state = outcome.state
            assert state is RemoteState.SUCCEEDED_DOWNLOAD_PENDING

        routes["/base_color.png"] = Served(b"base" * 64)
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, entry_state=state,
            provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.VAULTED, outcome.reasons
    assert driver.retrieve_calls == ["task-abc"] * 4


def test_a_local_disk_failure_is_FAILED_LOCAL_not_a_free_retry(layout,
                                                               fetcher,
                                                               mesh_glb):
    blocked = item("http://127.0.0.1:1", "/model.glb", name="candidate.glb",
                   kind="mesh")
    layout.part_path(blocked).mkdir(parents=True)
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.FAILED_LOCAL
    assert "OUR disk, not the network" in " ".join(outcome.reasons)


# ---------------------------------------------------------------------
# A corrupt mesh: FAILED_LOCAL, bytes KEPT
# ---------------------------------------------------------------------


def test_a_corrupt_glb_fails_local_and_the_bytes_are_kept(layout, fetcher):
    corrupt = support.build_glb()[:-96]
    routes = _routes(corrupt)
    with loopback_server(routes) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, corrupt)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.FAILED_LOCAL
    assert outcome.glb_validation["valid"] is False
    # KEPT. Bad output is evidence, and a mesh deleted for being bad
    # cannot be diagnosed.
    kept = layout.vault_dir / "model.glb"
    assert kept.is_file() and kept.read_bytes() == corrupt
    # ...with the reasons beside it.
    report = json.loads((layout.vault_dir / V.GLB_VALIDATION_FILENAME
                         ).read_text(encoding="utf-8"))
    assert report["valid"] is False and report["reasons"]
    # ...and no provenance, because nothing completed.
    assert not layout.provenance_path.exists()
    assert layout.is_complete() is False


def test_a_mesh_with_a_reported_non_triangle_primitive_still_vaults(layout,
                                                                    fetcher):
    mixed = support.build_glb(extra_primitive_mode=1)
    with loopback_server(_routes(mixed)) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mixed)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.VAULTED, outcome.reasons
    assert outcome.glb_validation["all_primitives_triangles"] is False
    record = json.loads(layout.provenance_path.read_text(encoding="utf-8"))
    notes = record["artifacts"]["mesh_validation_notes"]
    assert any("REPORTED here rather than silently dropped" in n
               for n in notes), notes


# ---------------------------------------------------------------------
# Immutability and entry states
# ---------------------------------------------------------------------


def test_a_complete_vault_is_immutable(layout, fetcher, mesh_glb):
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mesh_glb)])
        first = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())
        assert first.state is RemoteState.VAULTED
        before = layout.provenance_path.read_bytes()

        second = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())

    assert second.state is RemoteState.FAILED_LOCAL
    assert "immutable once complete" in " ".join(second.reasons)
    assert layout.provenance_path.read_bytes() == before


@pytest.mark.parametrize("illegal", [
    RemoteState.PREPARED, RemoteState.AUTHORIZED, RemoteState.SUBMITTING,
    RemoteState.SUBMITTED, RemoteState.IN_PROGRESS, RemoteState.VAULTED,
    RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
])
def test_the_vault_runs_only_from_the_two_states_that_mean_remote_success(
        layout, illegal):
    driver = RecordingDriver(snapshots=[snapshot()], plans=[[]])
    with pytest.raises(V.VaultRefused) as excinfo:
        V.vault_candidate(driver=driver, remote_task_id="task-abc",
                          layout=layout, entry_state=illegal)
    assert "SUCCEEDED_REMOTE or SUCCEEDED_DOWNLOAD_PENDING" in \
        str(excinfo.value)
    assert driver.retrieve_calls == []


def test_an_empty_download_plan_is_a_defect_not_an_empty_success(layout,
                                                                 fetcher):
    driver = RecordingDriver(snapshots=[snapshot()], plans=[[]])
    outcome = V.vault_candidate(driver=driver, remote_task_id="task-abc",
                                layout=layout, fetcher=fetcher)
    assert outcome.state is RemoteState.FAILED_LOCAL
    assert "not an empty success" in " ".join(outcome.reasons)


def test_artifacts_without_provenance_are_never_VAULTED(layout, fetcher,
                                                        mesh_glb):
    """Every byte is down, hashed and promoted -- and it is still not
    local completion, because nobody could account for it."""
    with loopback_server(_routes(mesh_glb)) as base:
        driver = RecordingDriver(snapshots=[snapshot()],
                                 plans=[_plan(base, mesh_glb)])
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=None)

    assert all(d.ok for d in outcome.downloads)
    assert outcome.state is RemoteState.SUCCEEDED_DOWNLOAD_PENDING
    assert layout.checksums_path.is_file()
    assert not layout.provenance_path.exists()
    assert "bytes nobody can account for" in " ".join(outcome.reasons)


def test_a_provider_shaped_dict_from_retrieve_is_refused(layout, fetcher):
    class SloppyDriver:
        provider_name = "sloppy"

        def retrieve(self, task_id):
            return {"status": "SUCCEEDED", "model_urls": {}}

        def download_plan(self, snap):
            return ()

    with pytest.raises(V.VaultRefused) as excinfo:
        V.vault_candidate(driver=SloppyDriver(), remote_task_id="task-abc",
                          layout=layout, fetcher=fetcher)
    assert "RemoteTaskSnapshot" in str(excinfo.value)
