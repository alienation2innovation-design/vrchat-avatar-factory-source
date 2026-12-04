"""The CUFF policy is fail-closed: generation needs a DERIVED NEEDS_NEW_MESHY_SOURCE state and Gary's consent, wrap references are rejected, no spend without an exact grant."""
import copy
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from factory.generation.contracts import Subject
from factory.generation.providers.meshy import cuff_gate as G, policies
from factory.generation.remote_contract import CandidateSlot

ROOT = Path(__file__).resolve().parents[3]
PACKET = G.load_packet(ROOT)
LEFT = "cuff-left-a"
V3 = "6e923f05fe336080d6db06b2839d22aa4acbe02f5e66906408e51cdf84d90851"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def hypothetical_repo(tmp_path: Path):
    """A repo in which candidate04 REQUIRES visible form the source lacks (derived NEEDS_NEW_MESHY_SOURCE), Gary has opened generation,
    and a fresh wrap-free reference is approved: the only state that may spend.  The real packet never reaches it.
    """
    p = copy.deepcopy(PACKET)
    contract = tmp_path / "contracts/reference/lord-z-final-target.json"
    contract.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "contracts/reference/lord-z-final-target.json", contract)
    for key in ("census_path", "source_features_path"):
        dst = tmp_path / p["source_census"][key]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / p["source_census"][key], dst)
    files = {}
    for name in ("sheet", "view0", "view1"):
        b = f"hypothetical wrap-free {name}".encode()
        f = tmp_path / "ref" / f"{name}.png"
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(b)
        files[name] = (f"ref/{name}.png", _sha(b))
    p["generation"] = {"state": G.STATE_NEEDS_NEW, "status": "OPEN"}
    p["reference"] = {"current": {"id": "v6", "path": files["sheet"][0], "sha256": files["sheet"][1], "status": G.APPROVED_STATUS,
                                  "approval": {"by": "Gary", "utc": "2026-10-13T00:00:00Z", "sha256": files["sheet"][1]},
                                  "views": [{"id": "view0", "path": files["view0"][0], "sha256": files["view0"][1]},
                                            {"id": "view1", "path": files["view1"][0], "sha256": files["view1"][1]}]}}
    p["placement_checkpoint"] = {"status": "ACCEPTED_BY_GARY"}
    p["spend"]["authorized"] = True
    p["spend"]["require_confirm_token"] = "TOKEN-A"
    p["spend"]["grant"] = {"by": "Gary", "utc": "2026-10-13T00:00:00Z", "slot_id": LEFT, "side": "Left", "tasks": 1, "credits": 30}
    return p


@dataclass
class _Plan:
    slot: object
    payload: dict


def plan_for(p, slot_id=LEFT, digests=None, policy_slot="meshy_cuff_high_quality", subject="cuff"):
    pol = policies.policy("MESHY_CUFF_HIGH_QUALITY")
    ds = tuple(digests or [v["sha256"] for v in p["reference"]["current"]["views"]])
    slot = CandidateSlot(campaign_id="lord-z-cuff-1", slot_id=slot_id, provider="meshy", policy_id=policy_slot,
                         policy_version=pol.version, policy_digest=pol.digest(), reference_pack_digest="1" * 64,
                         ordered_view_digests=ds, subject=subject, mode="multi_view", seed=1)
    return _Plan(slot, {"image_urls": ["x"] * len(ds)})


@dataclass
class _Auth:
    max_credits: int
    max_tasks: int


def test_the_cuff_policy_sends_the_arm_request_body_and_leaves_the_arm_digest_alone():
    arm, cuff = policies.policy("MESHY_ARM_HIGH_QUALITY"), policies.policy("MESHY_CUFF_HIGH_QUALITY")
    assert dict(cuff.fields) == dict(arm.fields) and cuff.endpoint == arm.endpoint and cuff.mode == arm.mode
    assert cuff.subject is Subject.CUFF and cuff.projected_credits == 30 and cuff.digest() != arm.digest()
    assert arm.digest() == "f30220b2944c87f1fc7cf64b755628dfb0459dc6adcde5c1ddc1d2a7959fc9cb"
    assert policies.slot_policy_id(cuff) == G.CUFF_POLICY_SLOT_ID


def test_the_real_packet_cannot_spend_whatever_anyone_records_on_it():
    bad = G.plan_refusals(_real_plan(), ROOT, PACKET)
    assert any("not OPEN" in x for x in bad) and any("placement checkpoint is 'PENDING_REVIEW'" in x for x in bad) and any("no approved reference exists" in x for x in bad)
    assert any("spend.authorized" in x for x in bad) and any("no recorded spend grant" in x for x in bad)
    assert any("spend.authorized" in x for x in bad) and any("no recorded spend grant" in x for x in bad)


def _real_plan():
    pol = policies.policy("MESHY_CUFF_HIGH_QUALITY")
    slot = CandidateSlot(campaign_id="lord-z-cuff-1", slot_id=LEFT, provider="meshy", policy_id=policies.slot_policy_id(pol),
                         policy_version=pol.version, policy_digest=pol.digest(), reference_pack_digest="1" * 64,
                         ordered_view_digests=(V3,), subject="cuff", mode="multi_view", seed=1)
    return _Plan(slot, {"image_urls": ["x"]})


def test_a_rejected_wrap_reference_cannot_authorize_generation_even_with_a_full_grant(tmp_path):
    p = hypothetical_repo(tmp_path)
    rej = next(r for r in p["rejected_references"] if r["id"] == "v3")
    p["reference"]["current"].update(id="v3", sha256=V3, status="REJECTED_WRONG_DESIGN")
    probs = G.reference_refusals(p, tmp_path)
    assert any("REJECTED_WRONG_DESIGN" in x for x in probs), probs
    p = hypothetical_repo(tmp_path)
    p["reference"]["current"]["sha256"] = rej["sha256"]               # a rejected sheet's bytes, with an approval word
    p["reference"]["current"]["approval"]["sha256"] = rej["sha256"]
    assert any("REJECTED_WRONG_DESIGN" in x for x in G.reference_refusals(p, tmp_path))


def test_the_one_state_that_may_spend_is_a_wrap_free_reference_open_generation_and_an_exact_grant(tmp_path):
    p = hypothetical_repo(tmp_path)
    assert G.plan_refusals(plan_for(p), tmp_path, p) == []


def test_unauthorized_generation_refuses_even_when_everything_else_is_in_order(tmp_path):
    p = hypothetical_repo(tmp_path)
    p["generation"]["status"] = "UNAUTHORIZED"
    assert any("not OPEN" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))


def test_an_opened_generation_is_refused_when_the_derived_state_says_the_source_is_usable(tmp_path):
    p = hypothetical_repo(tmp_path)
    for s_ in p["feasibility"]["sides"].values():                         # a source that DOES carry every required form
        for r_ in s_["target_geometry_requirements"]:
            r_["source_counterpart"] = r_["source_counterpart"] or "band_form"
        s_["unresolved_visible_form"] = []
    probs = G.plan_refusals(plan_for(p), tmp_path, p)
    assert any("existing source can carry the approved appearance" in x for x in probs) and any("derives 'EXISTING_SOURCE_USABLE'" in x for x in probs)


def test_generation_without_feasibility_evidence_is_refused_not_assumed(tmp_path):
    p = hypothetical_repo(tmp_path)
    p.pop("feasibility")
    assert any("without source-to-target feasibility evidence" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))


def test_a_leaf_legacy_appearance_or_a_promoted_geometry_source_is_refused_by_the_gate(tmp_path):
    p = hypothetical_repo(tmp_path)
    p["appearance_record"] = {"appearance_source_sha256": ["3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c"],
                              "leaf_scan": {"performed": True, "method": "authority_hash_match", "hits": 0}}
    assert any("legacy leaf source" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))
    p = hypothetical_repo(tmp_path)
    p["appearance_record"]["leaf_scan"]["method"] = "green_area"
    assert any("colour or green-area statistics" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))
    p = hypothetical_repo(tmp_path)
    next(a for a in p["authority"] if a["role"] == "CURRENT_APPEARANCE_AUTHORITY")["sha256"] = "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c"
    assert any("promoted from geometry-only" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))
    p = hypothetical_repo(tmp_path)
    p["open_questions_for_gary"] = ["Is the green leaf motif acceptable?"]
    assert any("reopens the settled no-leaf ruling" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))


def test_a_packet_that_carries_a_wrap_or_unobserved_feature_is_refused_by_the_gate(tmp_path):
    p = hypothetical_repo(tmp_path)
    p["source_geometry_features"].append({"id": "pale_wrap", "kind": "geometry", "evidence": ["x"]})
    assert any("was not observed" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))
    p = hypothetical_repo(tmp_path)
    p["geometry_requirements"]["extra"] = "a pale wrap under the cuff"
    assert any("wrap/spacer" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))
    p = hypothetical_repo(tmp_path)
    p["authority"].append({"role": "APPEARANCE_BRIEF", "path": "briefs/lord-z-wrist-cuff-reset-2026-09-25.md"})
    assert any("never appearance authority" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))


def test_a_tampered_census_is_caught_by_rehashing(tmp_path):
    p = hypothetical_repo(tmp_path)
    (tmp_path / p["source_census"]["census_path"]).write_text("{}", "utf-8")
    assert any("no longer matches" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))


def test_a_status_word_alone_is_not_an_approval(tmp_path):
    p = hypothetical_repo(tmp_path)
    p["reference"]["current"]["approval"] = None
    assert any("no approval record" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))
    p = hypothetical_repo(tmp_path)
    p["reference"]["current"]["approval"]["sha256"] = "0" * 64
    assert any("different bytes" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))


def test_spending_without_a_recorded_grant_or_token_is_refused(tmp_path):
    p = hypothetical_repo(tmp_path)
    p["spend"].update(authorized=False, require_confirm_token=None, grant=None)
    probs = G.plan_refusals(plan_for(p), tmp_path, p)
    assert any("spend.authorized" in x for x in probs) and any("confirm token" in x for x in probs) and any("no recorded spend grant" in x for x in probs)


@pytest.mark.parametrize("over,needle", [({"credits": 60}, "60"), ({"credits": 29}, "29"), ({"tasks": 2}, "2 task"),
                                         ({"side": "Right"}, "Right"), ({"slot_id": "cuff-right-a"}, "cuff-right-a"), ({"by": ""}, "no by")])
def test_a_grant_that_is_not_exactly_this_slot_one_task_thirty_credits_is_refused(tmp_path, over, needle):
    p = hypothetical_repo(tmp_path)
    p["spend"]["grant"].update(over)
    assert any(needle in x for x in G.plan_refusals(plan_for(p), tmp_path, p)), over


def test_submitting_both_sides_from_a_one_side_authorization_is_refused(tmp_path):
    p = hypothetical_repo(tmp_path)
    assert G.side_refusals(p, LEFT, ["Left"]) == []
    assert any("exactly one side" in x for x in G.side_refusals(p, LEFT, ["Left", "Right"]))
    assert any("Right" in x for x in G.side_refusals(p, LEFT, ["Right"]))
    assert any("not a cuff slot" in x for x in G.plan_refusals(plan_for(p, slot_id="cuff-right-a"), tmp_path, p)), "there is no right slot at all"


def test_the_driver_authorization_must_be_exact_and_the_token_must_match(tmp_path):
    p = hypothetical_repo(tmp_path)

    def refusals(auth, token="TOKEN-A", sides=("Left",), attempts=0):
        return G.spend_refusals(p, LEFT, requested_sides=list(sides), authorization=auth, supplied_token=token, submit_attempts=attempts)

    assert refusals(_Auth(30, 1)) == []
    assert any("exactly 30" in x for x in refusals(_Auth(60, 1)))
    assert any("exactly 1" in x for x in refusals(_Auth(30, 2)))
    assert any("token" in x for x in refusals(_Auth(30, 1), token="nope"))
    assert any("no spend authorisation" in x for x in refusals(None))
    assert any("exactly one side" in x for x in refusals(_Auth(30, 1), sides=("Left", "Right")))
    assert any("already submitted" in x for x in refusals(_Auth(30, 1), attempts=1))


def test_only_the_approved_views_in_the_approved_order_can_be_sent_and_rejected_sheets_never(tmp_path):
    p = hypothetical_repo(tmp_path)
    views = [v["sha256"] for v in p["reference"]["current"]["views"]]
    assert any("approved order" in x for x in G.plan_refusals(plan_for(p, digests=list(reversed(views))), tmp_path, p))
    assert any("approved order" in x for x in G.plan_refusals(plan_for(p, digests=[V3] + views[1:]), tmp_path, p))
    q = copy.deepcopy(p)
    q["reference"]["current"]["views"][0]["sha256"] = V3
    assert any("superseded" in x or "no longer match" in x for x in G.reference_refusals(q, tmp_path))
    q = copy.deepcopy(p)
    q["reference"]["current"]["views"][1]["sha256"] = "0" * 64
    assert any("no longer match" in x for x in G.reference_refusals(q, tmp_path))


def test_a_missing_packet_refuses_rather_than_spending_without_it(tmp_path):
    assert any("cannot be read" in x for x in G.plan_refusals(plan_for(hypothetical_repo(tmp_path)), tmp_path))


def test_the_policy_gate_runs_inside_submit_validation_and_other_policies_are_untouched(tmp_path):
    src = (ROOT / "factory/generation/providers/meshy/provider.py").read_text("utf-8")
    assert "cuff_gate.plan_refusals(plan)" in src.split("def validate_plan")[1].split("def submit")[0]
    other = plan_for(hypothetical_repo(tmp_path), policy_slot="meshy_arm_high_quality", subject="arm")
    assert G.plan_refusals(other, ROOT, PACKET) == []


def test_nothing_in_the_shipped_packet_is_authorized_or_submitted():
    assert PACKET["submittable"] is False and PACKET["spend"]["authorized"] is False and PACKET["spend"]["require_confirm_token"] is None
    assert PACKET["spend"].get("grant") is None and PACKET["spend"]["credits_spent"] == 0
    assert PACKET["generation"]["status"] == "UNAUTHORIZED" and PACKET["generation"]["state"] == "NEEDS_NEW_MESHY_SOURCE"
    base = ROOT / "avatar-projects/lord-z/generation-packets/cuff-1"
    assert not (base / "LEFT-REQUEST.json").exists() and not (base / "COST-RECEIPT-ESTIMATE.json").exists(), "generation preparation is stopped"
    req = json.loads((base / "superseded-v6-generation-prep/LEFT-REQUEST.json").read_text("utf-8"))
    assert req["submitted"] is False and req["network_calls_made"] == 0


def test_no_generation_before_the_placement_checkpoint_is_accepted(tmp_path):
    p = hypothetical_repo(tmp_path)
    assert G.plan_refusals(plan_for(p), tmp_path, p) == []
    p["placement_checkpoint"] = {"status": "PENDING_REVIEW"}
    assert any("placement checkpoint" in x and "ACCEPTED_BY_GARY" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))
    p.pop("placement_checkpoint")
    assert any("placement checkpoint" in x for x in G.plan_refusals(plan_for(p), tmp_path, p))
