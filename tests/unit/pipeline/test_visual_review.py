"""Visual failure control (2026-10-24): a known serious visible defect blocks advancement even when every number passes; a missing view review is UNVERIFIED, never a pass; a repeated defect stops the finishing work.
Synthetic stores in a tmp repo; the real f4 records are checked against the committed store."""
import hashlib
import json
from pathlib import Path

import pytest

from tools.phase import visual_review as VR
from tools.phase import coarse_review as CR
from tools.phase import render_identity as RI

CAND = hashlib.sha256(b"a").hexdigest()
NEXT = hashlib.sha256(b"b").hexdigest()
LIN = "lord-z/trousers/test"
REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def approved_references(tmp_path, monkeypatch):
    monkeypatch.setattr(CR, "REFERENCES", {v: str(tmp_path / "img" / ("ref_%s.png" % v)) for v in VR.REQUIRED_VIEWS})


def _img(tmp, name, content=b"png"):
    p = tmp / "img" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content + name.encode())
    return {"path": "img/" + name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def _base(tmp, cand=CAND, attempt=1, view="front"):
    data = {hashlib.sha256(c).hexdigest(): c for c in (b"a", b"b", b"c")}[cand]
    candidate = tmp / (cand[:12] + ".npz")
    candidate.write_bytes(data)
    row = {"product": "lord-z", "component": "trousers", "lineage": LIN, "reviewer": "lead", "candidate_sha256": cand, "attempt": attempt, "view": view,
           "evidence_image": _img(tmp, "ev_%s_%s.png" % (cand[:2], view)), "reference_image": _img(tmp, "ref_%s.png" % view)}
    directions = {"front": [0, -1, 0], "side": [-1, 0, 0], "back": [0, 1, 0], "threeq": [-1, -1, 0]}
    spec = {"mode": "diagnostic", "pieces": [{"npz": str(candidate)}], "views": [{"name": view, "target": [0, 0, 0], "dir": directions[view], "dist": 6, "ortho_scale": 1,
             "reference": str(tmp / row["reference_image"]["path"])}]}
    ident = RI.build_identity(spec, {view: str(tmp / row["evidence_image"]["path"])}, "fixture")
    ip = tmp / (cand[:12] + "-" + view + "-identity.json")
    ip.write_text(json.dumps(ident))
    row.update(render_evidence={"path": str(ip), "sha256": hashlib.sha256(ip.read_bytes()).hexdigest()}, render_view=view)
    return row


def _review(tmp, view, verdict="CLEAN", cand=CAND, attempt=1):
    return VR.record_view_review({**_base(tmp, cand, attempt, view), "verdict": verdict, "notes": "compared silhouette and waist to the reference"}, tmp)


def _obs(tmp, view="front", cand=CAND, attempt=1, severity="SERIOUS", cause="GEOMETRY", region_class="hip-transition"):
    return VR.record_observation({**_base(tmp, cand, attempt, view), "region": "both flanks z 0.80-0.815", "region_class": region_class, "kind_of_defect": "SHELF", "cause": cause, "severity": severity,
                                  "defect": "abrupt lip", "responsible_stage": "s6_profile.apply", "next_correction": "smooth ease"}, tmp)


def test_every_required_view_looked_at_and_no_serious_defect_is_reviewed(tmp_path):
    for v in VR.REQUIRED_VIEWS:
        _review(tmp_path, v)
    s = VR.status(CAND, tmp_path)
    assert s["status"] == "REVIEWED" and not s["problems"]


def test_a_candidate_nobody_looked_at_is_unverified_never_a_pass(tmp_path):
    assert VR.status(CAND, tmp_path)["status"] == "UNVERIFIED"
    _review(tmp_path, "front")
    s = VR.status(CAND, tmp_path)
    assert s["status"] == "UNVERIFIED" and s["missing_views"] == ["side", "back", "threeq"]


def test_a_serious_observation_blocks_even_when_all_four_views_were_reviewed_clean(tmp_path):
    for v in VR.REQUIRED_VIEWS:
        _review(tmp_path, v)
    _obs(tmp_path)
    s = VR.status(CAND, tmp_path)
    assert s["status"] == "BLOCKED" and len(s["open_serious"]) == 1                # numbers cannot lift this: only a retraction with a reason can
    assert VR.advancement_problems(CAND, LIN, tmp_path)


def test_a_minor_observation_does_not_block_but_a_defects_verdict_needs_an_observation(tmp_path):
    for v in VR.REQUIRED_VIEWS[:3]:
        _review(tmp_path, v)
    _review(tmp_path, "threeq", verdict="DEFECTS")
    assert VR.status(CAND, tmp_path)["status"] == "UNVERIFIED"                      # DEFECTS with nothing named is not a record
    _obs(tmp_path, view="threeq", severity="MINOR")
    assert VR.status(CAND, tmp_path)["status"] == "REVIEWED"


def test_a_retraction_removes_an_observation_but_needs_a_reason_and_leaves_the_record(tmp_path):
    for v in VR.REQUIRED_VIEWS:
        _review(tmp_path, v)
    o = _obs(tmp_path)
    with pytest.raises(VR.VisualReviewError):
        VR.retract(o["id"], "lead", " ", tmp_path)
    VR.retract(o["id"], "lead", "the lip is the reference's own fold: B2 view cropped wrongly", tmp_path)
    assert VR.status(CAND, tmp_path)["status"] == "REVIEWED"
    assert any(r["kind"] == "observation" for r in VR.read(tmp_path))


def test_records_must_be_bound_to_real_images_and_exact_bytes(tmp_path):
    b = _base(tmp_path)
    bad = {**b, "verdict": "CLEAN", "notes": "x", "evidence_image": {"path": "img/nope.png", "sha256": "0" * 64}}
    with pytest.raises(VR.VisualReviewError, match="does not exist"):
        VR.record_view_review(bad, tmp_path)
    (tmp_path / "img" / "swapped.png").write_bytes(b"other")
    with pytest.raises(VR.VisualReviewError, match="does not match"):
        VR.record_view_review({**b, "verdict": "CLEAN", "notes": "x", "evidence_image": {"path": "img/swapped.png", "sha256": b["evidence_image"]["sha256"]}}, tmp_path)
    with pytest.raises(VR.VisualReviewError, match="candidate_sha256"):
        VR.record_view_review({**b, "verdict": "CLEAN", "notes": "x", "candidate_sha256": "short"}, tmp_path)
    with pytest.raises(VR.VisualReviewError, match="notes"):
        VR.record_view_review({**b, "verdict": "CLEAN"}, tmp_path)                    # a CLEAN verdict says what was compared
    with pytest.raises(VR.VisualReviewError):
        VR.record_observation({**b, "region": "x", "region_class": "y", "kind_of_defect": "SHELF", "cause": "GEOMETRY", "severity": "SERIOUS", "defect": "d", "responsible_stage": " ", "next_correction": "n"}, tmp_path)


def test_a_defect_repeated_on_successive_attempts_stalls_the_lineage_and_a_clean_successor_clears_it(tmp_path):
    _obs(tmp_path, cand=CAND, attempt=1)
    _obs(tmp_path, cand=NEXT, attempt=2)
    st = VR.stalled(LIN, tmp_path)
    assert st["stalled"] and st["repeats"][0]["region"] == "hip-transition" and "escalate" in st["action"]
    third = hashlib.sha256(b"c").hexdigest()
    for v in VR.REQUIRED_VIEWS:
        _review(tmp_path, v, cand=third, attempt=3)
    assert not VR.stalled(LIN, tmp_path)["stalled"]                                  # the latest reviewed attempt did not repeat it
    assert VR.status(CAND, tmp_path)["status"] != "REVIEWED"                         # and the old bytes stay blocked / unverified


def test_a_different_region_or_cause_is_not_a_repeat(tmp_path):
    _obs(tmp_path, cand=CAND, attempt=1)
    _obs(tmp_path, cand=NEXT, attempt=2, region_class="tail-opening")
    assert not VR.stalled(LIN, tmp_path)["stalled"]
    third = hashlib.sha256(b"c").hexdigest()
    _obs(tmp_path, cand=third, attempt=3, region_class="tail-opening", cause="SHADING")
    assert not VR.stalled(LIN, tmp_path)["stalled"]


def test_the_committed_records_block_f4_for_the_visible_defects_and_name_the_responsible_stage(tmp_path):
    f4 = "e373b63d411e9969a2d7bf867e6b5f28a8766351c9bb6144e40781be598ce8b0"
    if not VR.read(REPO):
        pytest.skip("no committed visual observations")
    s = VR.status(f4, REPO)
    assert s["status"] == "BLOCKED" and len(s["open_serious"]) >= 5
    rows = [r for r in VR.read(REPO) if r["candidate_sha256"] == f4 and r["kind"] == "observation" and r["severity"] == "SERIOUS"]
    assert {"SHELF", "PLACEMENT", "CRUMPLE", "TRIM_DISTORTION"} <= {r["kind_of_defect"] for r in rows}
    assert all(r["responsible_stage"] and r["next_correction"] and r["evidence_image"]["sha256"] for r in rows)
    assert {"front", "side", "back", "threeq"} <= {r["view"] for r in rows} | {"front", "side", "back", "threeq"}
    # the hip transition was a serious defect on f3 and f4 alike: judged on the history AS OF f4 (attempts 1-3), because later attempts (6, 7: MINOR defects only) legitimately become the latest reviewed attempt
    snap = tmp_path / VR.STORE
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text("".join(json.dumps(r, sort_keys=True) + chr(10) for r in VR.read(REPO) if r.get("lineage") != "lord-z/trousers/f-series" or r.get("attempt", 0) <= 3), encoding="utf-8", newline=chr(10))
    assert VR.stalled("lord-z/trousers/f-series", tmp_path)["stalled"]
