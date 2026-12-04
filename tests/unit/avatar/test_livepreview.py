import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import livepreview as lp


def _file(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p, hashlib.sha256(data).hexdigest()


def _ident(root, name="hand", data=b"candidate-A", app="BLENDER", kind="REVIEW_ONLY", **over):
    c, ch = _file(root / "builds" / "_work" / "relay-v1" / name / "hand.blend", data)
    s, sh = _file(root / "src" / "model.glb", b"meshy-source")
    kw = dict(product="relay", lineage="relay-v1", app=app, kind=kind, candidate_path=c,
              candidate_sha256=ch, source_path=s, source_sha256=sh, stage="relay_hand_integrate",
              operation_id="op-" + name, app_project_path=str(root))
    kw.update(over)
    return lp.identity(**kw)


class Rec:
    def __init__(self):
        self.commands = []

    def __call__(self, command):
        self.commands.append(command)
        return 4242


never_busy = lambda root, app: False


def test_meshy_result_opens_exact_task_viewer(tmp_path):
    ident = _ident(tmp_path, app="MESHY", viewer_url="https://example.invalid/task/abc")
    rec = Rec()
    out = lp.publish(tmp_path, ident, launcher=rec, busy=never_busy)
    assert out["state"] == "CURRENT" and rec.commands[0][-1] == "https://example.invalid/task/abc"
    assert lp.status(tmp_path, "relay")["live_preview_current"][0]["app"] == "MESHY"


def test_blender_result_opens_exact_candidate_not_parent_or_diagnostic(tmp_path):
    parent = _ident(tmp_path, "parent", b"parent-bytes")
    child = _ident(tmp_path, "child", b"child-bytes")
    rec = Rec()
    lp.publish(tmp_path, parent, launcher=rec, busy=never_busy)
    out = lp.publish(tmp_path, child, launcher=rec, busy=never_busy)
    opened = rec.commands[-1][1]
    assert hashlib.sha256(open(opened, "rb").read()).hexdigest() == child["candidate_sha256"]
    assert child["candidate_sha256"] != parent["candidate_sha256"]
    assert out["state"] == "CURRENT"
    banner = json.loads(open(opened.replace(".view.blend", ".identity.json")).read())["banner"]
    assert child["candidate_sha256"] in banner and parent["candidate_sha256"] not in banner


def test_candidate_replacement_marks_earlier_preview_stale(tmp_path):
    first = lp.publish(tmp_path, _ident(tmp_path, "a", b"one"), launcher=Rec(), busy=never_busy)
    lp.publish(tmp_path, _ident(tmp_path, "b", b"two"), launcher=Rec(), busy=never_busy)
    states = {r["preview_id"]: r["state"] for r in lp.previews(tmp_path, "relay")}
    assert states[first["preview_id"]] == "STALE"
    assert len(lp.current_previews(tmp_path, "relay")) == 1


def test_writer_start_and_failure_preserve_previous_current(tmp_path):
    prev = lp.publish(tmp_path, _ident(tmp_path, "a", b"one"), launcher=Rec(), busy=never_busy)
    key = lp.note_writer_started(tmp_path, "relay", "relay-v1", "relay_hand_integrate")
    assert [r["preview_id"] for r in lp.current_previews(tmp_path, "relay")] == [prev["preview_id"]]
    lp.note_writer_failed(tmp_path, "relay", key, "stage exit 1")
    assert [r["preview_id"] for r in lp.current_previews(tmp_path, "relay")] == [prev["preview_id"]]


def test_failed_open_never_becomes_current_and_keeps_previous(tmp_path):
    prev = lp.publish(tmp_path, _ident(tmp_path, "a", b"one"), launcher=Rec(), busy=never_busy)

    def boom(command):
        raise OSError("no display")
    out = lp.publish(tmp_path, _ident(tmp_path, "b", b"two"), launcher=boom, busy=never_busy)
    states = {r["preview_id"]: r["state"] for r in lp.previews(tmp_path, "relay")}
    assert states[out["preview_id"]] == "AVAILABLE" and states[prev["preview_id"]] == "CURRENT"
    assert "fallback_command" in json.dumps(lp.events(tmp_path, "relay"))


def test_queued_successor_keeps_previous_current(tmp_path):
    prev = lp.publish(tmp_path, _ident(tmp_path, "a", b"one"), launcher=Rec(), busy=never_busy)
    lp.publish(tmp_path, _ident(tmp_path, "b", b"two"), launcher=Rec(), busy=lambda r, a: True)
    assert [r["preview_id"] for r in lp.current_previews(tmp_path, "relay")] == [prev["preview_id"]]


def test_predecessor_goes_stale_only_after_successor_current(tmp_path):
    prev = lp.publish(tmp_path, _ident(tmp_path, "a", b"one"), launcher=Rec(), busy=never_busy)
    new = lp.publish(tmp_path, _ident(tmp_path, "b", b"two"), launcher=Rec(), busy=never_busy)
    seq = [(e["event"], e["preview_id"]) for e in lp.events(tmp_path, "relay")]
    assert seq.index(("CURRENT", new["preview_id"])) < seq.index(("STALE", prev["preview_id"]))


def test_failed_successor_leaves_unchanged_predecessor_current(tmp_path):
    prev = lp.publish(tmp_path, _ident(tmp_path, "a", b"one"), launcher=Rec(), busy=never_busy)

    def boom(command):
        raise OSError("viewer failed")
    lp.publish(tmp_path, _ident(tmp_path, "b", b"two"), launcher=boom, busy=never_busy)
    (row,) = lp.current_previews(tmp_path, "relay")
    assert row["preview_id"] == prev["preview_id"] and lp.candidate_drift(row) is False
    assert lp.status(tmp_path, "relay")["corrupt"] == []


def test_predecessor_whose_own_bytes_changed_is_corrupt_and_reported(tmp_path):
    ident = _ident(tmp_path, "a", b"one")
    out = lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy)
    open(ident["candidate_path"], "wb").write(b"bytes no longer match the bound sha")
    assert lp.current_previews(tmp_path, "relay") == []
    st = lp.status(tmp_path, "relay")
    assert st["live_preview_current"] == [] and st["corrupt"][0]["preview_id"] == out["preview_id"]
    assert "NO LONGER MATCH" in st["corrupt"][0]["problem"]


def test_reused_pid_is_never_closed(tmp_path):
    import os
    me = {"identity": {"app": "BLENDER"}, "pid": os.getpid(), "proc_start": 12345}
    assert lp.terminate(me) is False  # right pid, wrong creation time/image: refuse
    assert lp.proc_start(os.getpid()) is not None


def test_writer_start_closes_viewer_only_through_recorded_identity(tmp_path, monkeypatch):
    out = lp.publish(tmp_path, _ident(tmp_path), launcher=Rec(), busy=never_busy)
    assert lp.previews(tmp_path, "relay")[0]["viewer_open"] is True
    monkeypatch.setattr(lp, "viewer_identity_ok", lambda r: False)  # already gone / pid reused
    res = lp.release_blender_for_writer(tmp_path, "relay")
    assert res == [{"preview_id": out["preview_id"], "closed": True, "blocked": False}]
    (row,) = lp.current_previews(tmp_path, "relay")  # preview and evidence stay CURRENT
    assert row["viewer_open"] is False


def test_unverifiable_open_viewer_blocks_the_writer(tmp_path, monkeypatch):
    lp.publish(tmp_path, _ident(tmp_path), launcher=Rec(), busy=never_busy)
    monkeypatch.setattr(lp, "viewer_identity_ok", lambda r: True)
    monkeypatch.setattr(lp, "terminate", lambda r: False)
    assert lp.release_blender_for_writer(tmp_path, "relay")[0]["blocked"] is True


def test_review_only_candidate_is_refused_until_designated(tmp_path):
    ident = _ident(tmp_path, "a", b"scene")
    lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy)
    with pytest.raises(lp.PreviewRefused, match="not a designated production input"):
        lp.require_production_inputs(tmp_path, "relay", {ident["candidate_sha256"]}, where="relay_rig")
    lp.designate_production(tmp_path, "relay", ident["candidate_sha256"], by="lead", reason="reviewed")
    lp.require_production_inputs(tmp_path, "relay", {ident["candidate_sha256"]}, where="relay_rig")


def test_lb_qa_downstream_gate_refuses_review_only_inputs(tmp_path, monkeypatch):
    from factory.chronicle import lessons as LL
    from tools import lb_qa
    ident = _ident(tmp_path, "a", b"scene")
    lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy)
    monkeypatch.setattr(LL, "product_scope", lambda root, product: {"product": "relay"})
    job = {"construction_source": {"input_scene": {"path": "x", "sha256": ident["candidate_sha256"]}}}
    for stage in sorted(lp.DOWNSTREAM_STAGES):
        with pytest.raises(SystemExit, match="REFUSED.*not a designated production input"):
            lb_qa.require_product_authority(stage, (), repo_root=tmp_path, product="relay", job=job)


def test_unity_handoff_refuses_review_only_fbx(tmp_path):
    from factory.avatar import bridge
    fbx = tmp_path / "relay.fbx"
    fbx.write_bytes(b"fbx")
    ident = _ident(tmp_path, "fbxcand", b"fbx", app="BLENDER")
    ident["candidate_sha256"] = lp.sha256_file(fbx)
    lp._append(tmp_path, "relay", {"event": "PREPARING", "preview_id": "pv-x", "identity": ident})
    lp._append(tmp_path, "relay", {"event": "CURRENT", "preview_id": "pv-x"})
    manifest = {"avatar": {"id": "relay"}, "source_assets": {"fbx": str(fbx)}}
    with pytest.raises(bridge.BridgeError, match="not a designated production input"):
        bridge.run(tmp_path, manifest, verb="inspect")


def test_truncated_ledger_line_does_not_break_state(tmp_path):
    out = lp.publish(tmp_path, _ident(tmp_path), launcher=Rec(), busy=never_busy)
    with open(lp._ledger(tmp_path, "relay"), "a") as f:
        f.write('{"event": "CURR')
    assert [r["preview_id"] for r in lp.current_previews(tmp_path, "relay")] == [out["preview_id"]]


def test_receipt_not_written_by_this_run_is_not_published(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    (staging / "receipt.json").write_text("{}")
    assert lp.after_stage(tmp_path, stage="s", staging=staging, started=4102444800) is None


def test_meshy_url_is_not_passed_through_a_shell(tmp_path):
    ident = _ident(tmp_path, app="MESHY", viewer_url="https://example.invalid/t?a=1&calc")
    assert lp.open_command(ident)[0] == "startfile"


def test_unity_queues_only_while_the_unity_lease_is_held(tmp_path, monkeypatch):
    from factory.supervisor import lease as L
    seen = {}

    class Held:                                                          # another process holds the Unity writer lease
        def __init__(self, root, **kw):
            seen.update(kw)

        def __enter__(self):
            raise L.LeaseError("held")

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(L, "WriterLease", Held)
    rec = Rec()
    out = lp.publish(tmp_path, _ident(tmp_path, "u", b"unity", app="UNITY"), launcher=rec)
    assert seen["resource"] == "unity" and out["queued"] is True and rec.commands == []      # a held Unity lease queues the preview and opens no competing Editor

    class Free:
        def __init__(self, root, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(L, "WriterLease", Free)
    rec2 = Rec()
    out2 = lp.publish(tmp_path, _ident(tmp_path, "v", b"unity2", app="UNITY"), launcher=rec2)
    assert not out2.get("queued") and len(rec2.commands) == 1             # no lease held: the viewer opens


def test_the_unity_command_opens_the_exact_prefab_with_the_identity_banner(tmp_path):
    ident = _ident(tmp_path, "w", b"unity3", app="UNITY")
    ident.update(unity_prefab="Assets/P/Rt.prefab", frame_toggle="Toggle_banner_off")
    cmd = lp.open_command(ident, unity_exe="Unity", identity_file=tmp_path / "x.identity.json")
    assert cmd[cmd.index("-executeMethod") + 1] == "AFPreview.Open" and cmd[cmd.index("-afPrefab") + 1] == "Assets/P/Rt.prefab"
    assert cmd[cmd.index("-afIdentityText") + 1].endswith("x.identity.json") and cmd[cmd.index("-afFrameToggle") + 1] == "Toggle_banner_off"


def test_diagnostic_is_labelled_and_never_a_production_input(tmp_path):
    ident = _ident(tmp_path, "d", b"diag", kind="DIAGNOSTIC")
    assert lp.banner(ident).startswith("*** DIAGNOSTIC COPY - NOT THE PRODUCTION CANDIDATE")
    with pytest.raises(lp.PreviewRefused, match="cannot be a production input"):
        lp.require_production_input(ident)
    with pytest.raises(lp.PreviewRefused):
        lp.require_production_input(_ident(tmp_path, "r", b"rev", kind="REVIEW_ONLY"))
    lp.require_production_input(_ident(tmp_path, "p", b"prod", kind="PRODUCTION"))


def test_lease_conflict_queues_without_launching(tmp_path):
    rec = Rec()
    out = lp.publish(tmp_path, _ident(tmp_path), launcher=rec, busy=lambda r, a: True)
    assert out["queued"] is True and rec.commands == []
    assert lp.status(tmp_path, "relay")["queued"] == [out["preview_id"]]


def test_unity_preview_reports_matching_hashes(tmp_path):
    fbx, fh = _file(tmp_path / "Assets" / "relay.fbx", b"fbx-bytes")
    prefab, _ = _file(tmp_path / "Assets" / "relay.prefab", b"prefab")
    ok = lp.verify_unity_match(fbx_path=fbx, fbx_sha256=fh, prefab_path=prefab, imported_fbx_sha256=fh)
    assert ok["matches"] is True
    bad = lp.verify_unity_match(fbx_path=fbx, fbx_sha256=fh, prefab_path=prefab, imported_fbx_sha256="0" * 64)
    assert bad["matches"] is False
    rec = Rec()
    out = lp.publish(tmp_path, _ident(tmp_path, "u", b"unity", app="UNITY"), launcher=rec, busy=never_busy)
    assert "-projectPath" in rec.commands[0] and out["state"] == "CURRENT"


def test_closing_viewer_never_touches_stage_receipt(tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"status":"PREPARED_REVIEW_REQUIRED","acceptance_gate":false}')
    before = receipt.read_bytes()
    out = lp.publish(tmp_path, _ident(tmp_path), launcher=Rec(), busy=never_busy)
    lp.close(tmp_path, "relay", out["preview_id"])
    assert receipt.read_bytes() == before
    assert lp.status(tmp_path, "relay")["live_preview_current"] == []


def test_failed_launch_reports_exact_candidate_command_and_screenshot_fallback(tmp_path):
    def boom(command):
        raise OSError("no display")
    ident = _ident(tmp_path)
    out = lp.publish(tmp_path, ident, launcher=boom, busy=never_busy)
    assert out["opened"] is False and ident["candidate_sha256"] in out["message"]
    assert "Win+PrtScn" in out["message"]


def test_identity_refuses_hash_mismatch(tmp_path):
    with pytest.raises(lp.PreviewRefused, match="does not match"):
        _ident(tmp_path, candidate_sha256="0" * 64)


def test_preview_refuses_missing_or_hash_mismatched_dependencies_before_ledger(tmp_path):
    missing = tmp_path / "missing-normal.png"
    with pytest.raises(lp.PreviewRefused, match="dependency.*does not exist"):
        _ident(tmp_path, dependencies=[{"role": "normal_map", "path": str(missing),
                                       "sha256": "0" * 64, "target_name": "body-normal.png"}])
    normal, nh = _file(tmp_path / "body-normal.png", b"normal")
    with pytest.raises(lp.PreviewRefused, match="dependency.*sha256"):
        _ident(tmp_path, dependencies=[{"role": "normal_map", "path": str(normal),
                                       "sha256": "0" * 64, "target_name": "body-normal.png"}])
    assert not (tmp_path / "builds" / "_preview" / "relay" / "ledger.jsonl").exists()


def test_blender_review_copy_carries_all_declared_dependencies_with_hashes(tmp_path):
    normal, nh = _file(tmp_path / "textures" / "body-normal.png", b"normal")
    base, bh = _file(tmp_path / "textures" / "body-base.png", b"base")
    ident = _ident(tmp_path, dependencies=[
        {"role": "normal_map", "path": str(normal), "sha256": nh, "target_name": "body-normal.png"},
        {"role": "base_color", "path": str(base), "sha256": bh, "target_name": "body-base.png"},
    ])
    rec = Rec()
    out = lp.publish(tmp_path, ident, launcher=rec, busy=never_busy)
    view = Path(rec.commands[-1][1])
    identity_path = view.with_name(out["preview_id"] + ".identity.json")
    saved = json.loads(identity_path.read_text("utf-8"))
    assert [(x["role"], x["sha256"]) for x in saved["review_dependencies"]] == [
        ("normal_map", nh), ("base_color", bh)]
    for dep in saved["review_dependencies"]:
        copied = view.parent / dep["target_name"]
        assert copied.is_file()
        assert hashlib.sha256(copied.read_bytes()).hexdigest() == dep["sha256"]


def test_required_visible_bake_must_pass_before_preview_becomes_current(tmp_path):
    normal, nh = _file(tmp_path / "body-normal.png", b"normal")
    ident = _ident(tmp_path, dependencies=[
        {"role": "normal_map", "path": str(normal), "sha256": nh,
         "target_name": "body-normal.png"},
    ])
    ident["visible_bake_required"] = True
    rec = Rec()
    failed = lp.publish(
        tmp_path, ident, launcher=rec, busy=never_busy,
        evidence_waiter=lambda *_a, **_k: {
            "visible_bake": {"status": "FAIL", "capture": "material.png",
                             "capture_sha256": "c" * 64,
                             "missing_texture_fraction": 0.25,
                             "dependency_sha256": {"normal_map": nh}},
        })
    assert failed["state"] == "AVAILABLE" and failed["opened"] is False
    assert "missing-texture" in failed["message"]
    assert lp.status(tmp_path, "relay")["live_preview_current"] == []

    passed = lp.publish(
        tmp_path, ident, launcher=rec, busy=never_busy,
        evidence_waiter=lambda *_a, **_k: {
            "visible_bake": {"status": "PASS", "capture": "material.png",
                             "capture_sha256": "d" * 64,
                             "missing_texture_fraction": 0.0,
                             "dependency_sha256": {"normal_map": nh}},
        })
    assert passed["state"] == "CURRENT"
    assert passed["visible_bake"]["capture_sha256"] == "d" * 64


def test_banner_states_live_visibility_is_not_approval(tmp_path):
    assert "NOT APPROVAL" in lp.banner(_ident(tmp_path))


# --- stale/rejected candidates can never be presented as current work -----------------------------
import shutil
from pathlib import Path as _P

_REPO = _P(__file__).resolve().parents[3]
_V4 = "121230c6dbc13c7227503b7fdd67ef4a28bd9f1c30c1838a6cf1aec7128cd9d8"   # Gary screenshot 935
_REJECTED_FACES = {_V4, "ac972d4e8739faa4342a5380772bf7d4cf64925d7f021762899de4ab54cb8a1a",
                   "1975405668a17c3fb728d964b37653c1b8190f92c7e2c75285a0f7ce0d3f1a56"}


def _with_rulings(tmp_path, *shas):
    d = tmp_path / "avatar-projects" / "relay"
    d.mkdir(parents=True, exist_ok=True)
    (d / "candidate-rulings.json").write_text(json.dumps({"rulings": [
        {"sha256": s, "label": "x", "ruling": "REJECTED", "basis": "test"} for s in shas]}))


def test_real_rulings_cover_every_rejected_face_including_screenshot_935():
    ruled = lp.rulings(_REPO, "relay")
    assert _REJECTED_FACES <= set(ruled) and all(ruled[s]["ruling"] == "REJECTED" for s in _REJECTED_FACES)


def test_rejected_candidate_cannot_be_presented_as_review_only_current_work(tmp_path):
    ident = _ident(tmp_path, "v4", b"obsolete face")
    _with_rulings(tmp_path, ident["candidate_sha256"])
    with pytest.raises(lp.PreviewRefused, match="may only be previewed as DIAGNOSTIC"):
        lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy)
    with pytest.raises(lp.PreviewRefused):
        lp.publish(tmp_path, dict(ident, kind="PRODUCTION"), launcher=Rec(), busy=never_busy)


def test_rejected_candidate_diagnostic_is_labelled_and_never_displaces_current_work(tmp_path):
    good = _ident(tmp_path, "good", b"current face")
    cur = lp.publish(tmp_path, good, launcher=Rec(), busy=never_busy)
    bad = _ident(tmp_path, "v4", b"obsolete face", kind="DIAGNOSTIC")
    _with_rulings(tmp_path, bad["candidate_sha256"])
    d = lp.publish(tmp_path, bad, launcher=Rec(), busy=never_busy)
    st = lp.status(tmp_path, "relay")
    assert [r["preview_id"] for r in lp.current_previews(tmp_path, "relay")] == [cur["preview_id"]]
    assert st["diagnostic_open_not_current_work"][0]["ruling"] == "REJECTED"
    banner = json.loads(open(lp._ledger(tmp_path, "relay").with_name(d["preview_id"] + ".identity.json")).read())["banner"]
    assert "REJECTED CANDIDATE - EVIDENCE ONLY, NOT CURRENT WORK" in banner and "DIAGNOSTIC COPY" in banner


def test_candidate_outside_the_dependency_chain_is_diagnostic_only(tmp_path):
    ident = _ident(tmp_path, "mystery", b"unregistered")
    staging = tmp_path / "builds" / "_work" / "relay-v1" / "functional-face-real"
    staging.mkdir(parents=True)
    (staging / "face.blend").write_bytes(b"registered one")
    (staging / "receipt.json").write_text(json.dumps({"action": "relay-functional-face-prepare", "operation_id": "o",
        "candidate": {"path": "face.blend", "sha256": hashlib.sha256(b"registered one").hexdigest()}}))
    with pytest.raises(lp.PreviewRefused, match="not a verified candidate"):
        lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy)


def test_frontier_is_derived_from_verified_unruled_receipts_and_reports_none_when_ambiguous(tmp_path):
    def build(name, data):
        d = tmp_path / "builds" / "_work" / "relay-v1" / name
        d.mkdir(parents=True)
        (d / "face.blend").write_bytes(data)
        (d / "receipt.json").write_text(json.dumps({"action": "relay-functional-face-prepare", "operation_id": name,
            "candidate": {"path": "face.blend", "sha256": hashlib.sha256(data).hexdigest()}}))
        return hashlib.sha256(data).hexdigest()
    old = build("functional-face-old", b"old")
    new = build("functional-face-new", b"new")
    assert lp.derive_frontier(tmp_path, "relay", "relay-v1")["current_face"] is None   # two unruled: ambiguous
    _with_rulings(tmp_path, old)
    f = lp.derive_frontier(tmp_path, "relay", "relay-v1")
    assert f["current_face"]["sha256"] == new and f["refused"][0]["sha256"] == old
    open(tmp_path / "builds/_work/relay-v1/functional-face-new/face.blend", "wb").write(b"tampered")
    assert lp.derive_frontier(tmp_path, "relay", "relay-v1")["current_face"] is None   # bytes no longer verify


@pytest.mark.skipif(not list((_REPO / "builds/_work/relay-v1").glob("*/face*.blend")), reason="no local relay face builds (binary outputs are reclaimed by the retention policy; records stay)")
def test_real_relay_chain_has_no_current_face_until_a_new_one_exists():
    f = lp.derive_frontier(_REPO, "relay", "relay-v1")
    assert f["current_face"] is None and {x["sha256"] for x in f["refused"]} >= _REJECTED_FACES


def test_glb_mapping_preview_opens_without_a_file_argument_and_states_its_mode(tmp_path):
    c, ch = _file(tmp_path / "model.glb", b"glb bytes")
    s, sh = _file(tmp_path / "src.glb", b"glb bytes")
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC", candidate_path=c,
                        candidate_sha256=ch, source_path=s, source_sha256=sh, stage="relay_eye_map",
                        operation_id="map-1", app_project_path=str(tmp_path), mode="eye_mapping",
                        overlay=str(tmp_path / "eye-overlay.json"))
    cmd = lp.open_command(ident, blender_exe="blender", identity_file=tmp_path / "x.identity.json")
    assert cmd[0] == "blender" and not any(str(a).endswith(".glb") for a in cmd)   # imported by the viewer script
    assert "MODE eye_mapping (read-only; no Blink deformation)" in lp.banner(ident)
    out = lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy, blender_exe="no-such-blender")  # never spawns Blender in tests
    assert out["state"] == "CURRENT"
    assert not any(p.name.endswith(".view.blend") for p in lp._ledger(tmp_path, "relay").parent.iterdir())


# ---- stale rejected views and DIAGNOSTIC_WIP previews (Gary 2026-10-12) ------------------------------------------------------------
def test_a_rejected_preview_is_closed_with_its_disposition_when_anything_new_opens(tmp_path, monkeypatch):
    old = _ident(tmp_path, "wrapproto", b"rejected wrap prototype", kind="DIAGNOSTIC")
    old_pub = lp.publish(tmp_path, old, launcher=Rec(), busy=never_busy)
    _with_rulings(tmp_path, old["candidate_sha256"])
    assert [x["preview_id"] for x in lp.status(tmp_path, "relay")["stale_rejected_on_screen"]] == [old_pub["preview_id"]]
    monkeypatch.setattr(lp, "terminate", lambda r: True)
    new = lp.publish(tmp_path, _ident(tmp_path, "next", b"new work", kind="DIAGNOSTIC"), launcher=Rec(), busy=never_busy)
    rows = {r["preview_id"]: r for r in lp.previews(tmp_path, "relay")}
    assert rows[old_pub["preview_id"]]["state"] == "CLOSED" and rows[old_pub["preview_id"]]["disposition"] == "CLOSED_REJECTED_STALE_VIEW"
    assert lp.status(tmp_path, "relay")["stale_rejected_on_screen"] == [] and rows[new["preview_id"]]["state"] == "CURRENT"


def test_an_unruled_preview_is_never_closed_by_the_stale_rejected_sweep(tmp_path):
    cur = lp.publish(tmp_path, _ident(tmp_path, "ok", b"fine"), launcher=Rec(), busy=never_busy)
    assert lp.close_rejected_stale(tmp_path, "relay") == []
    assert [r["preview_id"] for r in lp.current_previews(tmp_path, "relay")] == [cur["preview_id"]]


def test_a_host_side_task_over_twenty_minutes_without_a_visible_update_is_due_a_wip_preview():
    assert lp.WIP_AFTER_SECONDS == 20 * 60
    assert not lp.wip_due(0, None, 19 * 60)
    assert lp.wip_due(0, None, 21 * 60)
    assert not lp.wip_due(0, 20 * 60, 21 * 60)            # a visible update since the start resets the clock
    assert lp.wip_due(0, 10 * 60, 31 * 60)


def test_a_wip_preview_states_its_phase_and_the_event_for_the_next_update_and_never_implies_approval(tmp_path):
    for bad in ({"phase": "", "next_visible_update": "x"}, {"phase": "p", "next_visible_update": " "}, {"phase": "p"}):
        with pytest.raises(lp.PreviewRefused, match="must state"):
            lp.publish(tmp_path, _ident(tmp_path, "w", b"wip", kind="DIAGNOSTIC", ) | {"wip": bad}, launcher=Rec(), busy=never_busy)
    with pytest.raises(lp.PreviewRefused, match="must be of kind DIAGNOSTIC"):
        lp.publish(tmp_path, _ident(tmp_path, "w2", b"wip2") | {"wip": lp.wip_declaration("retopology", "next capture")}, launcher=Rec(), busy=never_busy)
    with pytest.raises(lp.PreviewRefused, match="never implies approval"):
        lp.publish(tmp_path, _ident(tmp_path, "w3", b"wip3", kind="DIAGNOSTIC") | {"wip": lp.wip_declaration("p", "n"), "approved": True}, launcher=Rec(), busy=never_busy)
    ok = lp.publish(tmp_path, _ident(tmp_path, "w4", b"wip4", kind="DIAGNOSTIC") | {"wip": lp.wip_declaration("host-side retopology", "the 30-second capture after the surface pass")},
                    launcher=Rec(), busy=never_busy)
    assert ok["state"] == "CURRENT"


def test_a_wip_preview_never_displaces_current_candidate_work(tmp_path):
    good = lp.publish(tmp_path, _ident(tmp_path, "good", b"candidate"), launcher=Rec(), busy=never_busy)
    lp.publish(tmp_path, _ident(tmp_path, "wip", b"wip bytes", kind="DIAGNOSTIC") | {"wip": lp.wip_declaration("phase", "next")}, launcher=Rec(), busy=never_busy)
    assert [r["preview_id"] for r in lp.current_previews(tmp_path, "relay")] == [good["preview_id"]]


def test_a_unity_viewer_is_closed_only_through_its_recorded_identity(monkeypatch):
    preview = {"identity": {"app": "UNITY"}, "pid": 4321, "proc_start": 111}
    calls = []
    monkeypatch.setattr(lp.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or type("R", (), {"stdout": "unity.exe", "returncode": 0})())
    monkeypatch.setattr(lp, "proc_start", lambda pid: 222)                       # the pid was reused by another process
    assert lp.terminate(preview, grace_seconds=0) is False and not any(c[0] == "taskkill" for c in calls)
    monkeypatch.setattr(lp, "proc_start", lambda pid: 111)
    state = {"alive": True}
    monkeypatch.setattr(lp, "_image_is", lambda pid, name: state["alive"])

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[0] == "taskkill":
            state["alive"] = False                                               # it honoured the polite request
        return type("R", (), {"stdout": "", "returncode": 0})()
    monkeypatch.setattr(lp.subprocess, "run", fake_run)
    assert lp.terminate(preview, grace_seconds=2) is True
    assert [c for c in calls if c[0] == "taskkill"] == [["taskkill", "/PID", "4321"]]      # asked, never forced


def test_a_unity_viewer_carries_the_candidates_declared_editor_switch_and_refuses_any_other(tmp_path):
    """2026-11-22: the z4s review Editor was opened without --burst-disable-compilation, which every batch job of that candidate carries."""
    ident = {"app": "UNITY", "app_project_path": "P", "candidate_path": "c.blend", "unity_prefab": "Assets/x.prefab"}
    cmd = lp.open_command(ident, unity_exe="Unity", editor_flags=["--burst-disable-compilation"])
    assert cmd[:3] == ["Unity", "--burst-disable-compilation", "-projectPath"]
    assert lp.open_command(ident, unity_exe="Unity")[:2] == ["Unity", "-projectPath"]              # control: none declared, none added
    with pytest.raises(ValueError):
        lp.open_command(ident, unity_exe="Unity", editor_flags=["-executeMethod"])


def test_the_viewers_compile_preflight_starts_from_the_same_editor_prefix_as_the_viewer(tmp_path, monkeypatch):
    """Review of b9d14ecc: the visible Editor carried the candidate's switch, its compile preflight (also an Editor run of the candidate) did not."""
    ident = {"app": "UNITY", "app_project_path": "P", "candidate_path": "c.blend", "unity_prefab": "Assets/x.prefab"}
    with_flag = lp.open_command(ident, unity_exe="Unity", editor_flags=["--burst-disable-compilation"])
    assert lp.editor_prefix(with_flag) == ["Unity", "--burst-disable-compilation"]
    assert lp.editor_prefix(lp.open_command(ident, unity_exe="Unity")) == ["Unity"]                  # control: no flag declared, none invented
    seen = {}
    from tools.runtime_probe import unity_run
    monkeypatch.setattr(unity_run, "viewer_preflight", lambda editor_cmd, project, work, **kw: seen.update(cmd=list(editor_cmd), project=project))
    lp._unity_viewer_gate(tmp_path, ident, with_flag, tmp_path)
    assert seen == {"cmd": ["Unity", "--burst-disable-compilation"], "project": "P"}
