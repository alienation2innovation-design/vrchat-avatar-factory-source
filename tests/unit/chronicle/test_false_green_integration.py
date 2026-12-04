"""Cross-slice integration (Lead): what the eye-author export WRITES is what the assembly schema VALIDATES, what packet_guard READS and what the
consumers REFUSE. Each worker tested its own side with its own fixtures; these tests join them.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.unit.qa import test_eye_author_focused_packet as EA

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def written(tmp_path):
    """A real REGION_ONLY packet exactly as the eye-author exporter writes it (GLB marker + sidecar), then finalised like a completed run."""
    from factory.dcc import relay_eye_author_export as X
    out = tmp_path / "eye-author-run"
    out.mkdir()
    glb = out / "relay-eye-author.glb"
    sha = X.write_author_glb(glb, EA._face("Relay_RegionWindow"), [EA._eye("Relay_RightEye")], EA._interface(tmp_path), None, ["Blink"], "t",
                             packet=EA._packet(("right",)))
    X.update_sidecar(glb, result_kind="FOCUSED_DIAGNOSTIC_PASS")
    return {"glb": glb, "sha": sha, "dir": out}


def test_the_exporters_sidecar_validates_against_the_assembly_schema(written):
    from factory.qa import face_assembly as FA
    side = json.loads((written["dir"] / "region-packet.json").read_text("utf-8"))
    assert FA.validate(side, "region-packet") == [], FA.validate(side, "region-packet")


def test_the_exporters_glb_marker_validates_against_the_assembly_schema(written):
    from factory.qa import face_assembly as FA, packet_guard as PG
    mark = PG.read_marker(written["glb"])
    assert mark and FA.validate(mark, "region-packet") == [], FA.validate(mark or {}, "region-packet")


def test_the_guard_reads_the_exporters_packet_and_every_consumer_family_refuses_it(written):
    from factory.iterate import guard as G
    from factory.qa import packet_guard as PG
    assert PG.read_marker(written["glb"])["authored_sides"] == ["right"]
    with pytest.raises(PG.RegionOnlyRefused):
        PG.assert_not_region_only(written["glb"])
    with pytest.raises(G.FastLoopRefused, match="REGION_ONLY"):
        G.assert_certifiable(str(written["glb"]))
    # the packet holds no whole-face node: assembly refuses it as a baseline, as a whole face, and by inventory
    from factory.qa import face_assembly as FA
    names = FA.glb_node_names(written["glb"])
    assert "Relay_Body" not in names and "Relay_LeftEye" not in names
    assert any("Relay_LeftEye" in p for p in FA.assembly_problems(names, baseline=None, operation="BASELINE_CONSTRUCTION"))


def test_the_packet_is_never_an_eligible_candidate_and_its_hash_is_not_designatable(written, tmp_path):
    from factory.qa import packet_guard as PG
    out = PG.candidate_eligibility(tmp_path, "relay", written["glb"])
    assert out["eligible"] is False and any("REGION_ONLY" in r for r in out["reasons"])


def test_the_publisher_opens_the_exporters_packet_only_as_a_labelled_region_diagnostic(written, tmp_path, monkeypatch):
    from tools import relay_eye_author_preview as pub
    # build the run directory around the REAL exported GLB (not a synthetic one)
    import shutil
    run = tmp_path / "pub-run"
    run.mkdir()
    shutil.copy(written["glb"], run / "relay-eye-author.glb")
    shutil.copy(written["dir"] / "region-packet.json", run / "region-packet.json")
    eye = lambda s: {"pivot": [s * .03, .82, .03], "forward": [0, 0, 1], "up": [0, 1, 0], "opening_centre": [s * .036, .82, .045], "axis": [s * 1.0, 0, 0],
                     "look_limits_deg": {"up": 15, "down": 10, "inward": 20, "outward": 20}}
    (run / "eye-author-views.json").write_text(json.dumps({"eyes": {"left": eye(1), "right": eye(-1)}}), encoding="utf-8")
    repo = tmp_path / "repo"
    reg = repo / ".local/relay-normal-surface-20261004T020643Z"
    reg.mkdir(parents=True)
    (reg / "body-point.json").write_text(json.dumps({"acceptance": {"normal_surface": {"target_to_source_gltf": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}}}), encoding="utf-8")
    from tests.unit.chronicle.region_glb import make_glb
    src = tmp_path / "meshy-source.glb"
    monkeypatch.setattr(pub, "SOURCE", src)
    monkeypatch.setattr(pub, "SOURCE_SHA", make_glb(src, ["Meshy_Source"]))
    monkeypatch.setattr(pub, "REPO", repo)
    calls = []
    monkeypatch.setattr(pub.lp, "publish", lambda r, ident: calls.append(ident) or {"preview_id": "pv-x", "state": "CURRENT"})
    assert pub.main([str(run), "--glb", "relay-eye-author.glb", "--only-side", "right"]) == 0
    ident = calls[0]
    assert ident["kind"] == "DIAGNOSTIC" and ident.get("incomplete_assembly")
    assert not any(r["name"] == "Authored face" for r in ident["region"])


# ------------------------------------------------------------------ R4 with the REAL committed rulings (live join, keyed by artifact hash)

REJECTED_EYE = ["9b97fde0", "610ff75a", "e243db57", "cceb8b65", "9f03d8ed"]
REJECTED_FACE = {"v5": "ac972d4e8739faa4342a5380772bf7d4cf64925d7f021762899de4ab54cb8a1a",
                 "v6": "1975405668a17c3fb728d964b37653c1b8190f92c7e2c75285a0f7ce0d3f1a56"}


@pytest.mark.parametrize("name", REJECTED_EYE)
def test_each_rejected_eye_candidate_is_refused_by_hash_through_the_live_rulings(name):
    from factory.qa import packet_guard as PG
    sha = json.loads((REPO / f"tests/fixtures/relay/eye_must_fail_{name}.json").read_text("utf-8"))["candidate_sha256"]
    why = PG.sha_ineligibility(REPO, "relay", sha)
    assert any(r.startswith("REJECTED") for r in why), why


@pytest.mark.parametrize("name,sha", sorted(REJECTED_FACE.items()))
def test_the_forbidden_baseline_substitutes_are_refused_by_hash_through_the_live_rulings(name, sha):
    from factory.qa import packet_guard as PG
    assert any(r.startswith("REJECTED") for r in PG.sha_ineligibility(REPO, "relay", sha))


def test_designating_the_rejected_9f03d8ed_hash_is_refused(tmp_path):
    """The designation consumer joins the same rulings: copy the committed rulings file into a scratch repo and try to designate the exact rejected hash."""
    from factory.avatar import livepreview as lp
    sha = json.loads((REPO / "tests/fixtures/relay/eye_must_fail_9f03d8ed.json").read_text("utf-8"))["candidate_sha256"]
    dest = tmp_path / "avatar-projects" / "relay"
    dest.mkdir(parents=True)
    (dest / "candidate-rulings.json").write_bytes((REPO / "avatar-projects/relay/candidate-rulings.json").read_bytes())
    with pytest.raises(lp.PreviewRefused, match="REJECTED"):
        lp.designate_production(tmp_path, "relay", sha, by="gary", reason="designate the rejected false green")


@pytest.mark.parametrize("stage", ["relay_rig_measure", "relay_rig", "relay_export", "relay_scene_assembly"])
def test_a_downstream_stage_refuses_identical_rejected_bytes_even_with_no_marker_and_no_preview_record(stage, monkeypatch):
    """9f03d8ed carries no marker (it predates the packet type): the live ruling join ALONE must refuse it.

    HERMETIC: the real repository may hold a preview ledger that records these bytes (the main checkout does), and then the older preview-record guard
    refuses first with a different message. To test the ruling join itself, that earlier guard is disabled explicitly; a second assertion below proves the
    stage is refused in the unmodified environment too, whichever guard fires first."""
    from factory.avatar import livepreview as _LP
    from tools import lb_qa
    sha = json.loads((REPO / "tests/fixtures/relay/eye_must_fail_9f03d8ed.json").read_text("utf-8"))["candidate_sha256"]
    job = {"product": "relay", "inputs": {"candidate_sha256": sha}}
    with pytest.raises(SystemExit, match="REFUSED"):                      # unmodified environment: some guard refuses
        lb_qa.require_product_authority(stage, [], REPO, "relay", job=job)
    monkeypatch.setattr(_LP, "require_production_inputs", lambda *a, **k: None)   # isolate the ruling join from the preview-record guard
    with pytest.raises(SystemExit, match="REJECTED"):
        lb_qa.require_product_authority(stage, [], REPO, "relay", job=job)


def test_ruling_refusals_never_refuse_an_unknown_hash():
    from factory.qa import packet_guard as PG
    assert PG.sha_ruling_refusals(REPO, "relay", "f" * 64) == []
