"""Milestone 3: the repair bound with simultaneous final-state revalidation (tools/phase/repair_bound.py).

Two layers.  (1) The ledger's LOGIC on a stub revalidator and a tiny mesh (fast, no files): the 2+1 budget, the paid-route refusal, the escalation packet, stale-measurement refusal (record_not_live), the typed INFEASIBLE.  (2) The
ACCEPTANCE fixtures on the real Lord Z body with the real M2 checks as the revalidator: a clearance improvement that lowers the waist, one that grows a side bulge, one that moves a gem, one that reverses an overlap are each
REJECTED for the specific constraint they break while the checkpoint stays put; a repair that fixes the defect and keeps all six is ACCEPTED.  Files outside the repository skip the second layer; nothing passes without them.
"""
import copy
import types

import numpy as np
import pytest

from tests.unit.pipeline import intent_fixtures as XF
from tests.unit.pipeline import trousers_fixtures as X
from tools.phase import intent_checks as IC
from tools.phase import repair_bound as RB
from tools.phase import s6_hybrid as HY
from tools.phase import trousers_instruments as TI
from tools.phase.repair_bound import Candidate, RepairLedger, RepairRequest

needs_body = pytest.mark.skipif(not X.real_available(), reason="the Lord Z body (C:/s/z1/lod-z2.npz, C:/s/y1/lod-r4.npz) is absent")


# ============================================================ layer 1: logic on a stub =========================================================================================================
def tri(shift=0.0):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float) + np.array([0, 0, shift])
    return Candidate(V, np.array([[0, 1, 2], [1, 3, 2]]), "stub")


class Stub:
    """A revalidator whose verdicts the test controls; it always names the bytes it was given unless `stale` is set."""

    def __init__(self):
        self.fail = set()
        self.stale = set()
        self.calls = []
        self.na = set()

    def __call__(self, cand):
        self.calls.append(cand.sha256)
        out = {}
        for c in ("anchors", "envelope", "openings", "layer_order", "rigidity"):
            sha = "0" * 64 if c in self.stale else cand.sha256
            if c in self.na:
                out[c] = {"status": "NOT_APPLICABLE", "reason": "the record declares none", "candidate_sha256": sha}
            else:
                out[c] = {"status": "FAIL" if c in self.fail else "PASS", "candidate_sha256": sha, "reason": "stub"}
        return out


def ledger(stub=None, base=None, cap=8.0, **kw):
    stub = stub or Stub()
    base = base or tri()
    masks = lambda cand: {"all": np.ones(len(cand.V), bool)}          # noqa: E731
    return RepairLedger("lord-z", "trousers-sash-panels", "i" * 64, "lord-z-full-rebuild-v1", baseline=base, revalidate=stub, displacement_zones=masks, displacement_cap_mm=cap, **kw), stub


def nudge(mm, which=None):
    def f(cand):
        V = cand.V.copy()
        V[:, 2] += mm / 1000.0
        return Candidate(V, cand.F, cand.label)
    return f


def test_a_baseline_that_passes_all_six_is_the_first_checkpoint():
    led, stub = ledger()
    assert led.baseline_ok and led.checkpoint is led.baseline and set(led.baseline_measurements) == set(RB.CONSTRAINTS)
    assert all(m["candidate_sha256"] == led.baseline.sha256 for m in led.baseline_measurements.values())
    stub.fail = {"openings"}
    led2, _ = ledger(stub)
    assert not led2.baseline_ok and led2.checkpoint is None


def test_an_accepted_repair_measures_all_six_on_its_final_bytes_and_becomes_the_checkpoint():
    led, stub = ledger()
    r = led.attempt(RepairRequest("local", nudge(2.0), stage="fit", description="lift 2 mm"))
    assert r.status == RB.ACCEPTED and led.checkpoint is r.trial.candidate and led.local_used == 1
    assert set(r.measurements) == set(RB.CONSTRAINTS) and all(m["candidate_sha256"] == r.trial.sha256 for m in r.measurements.values())
    assert r.measurements["cumulative_displacement"]["status"] == "PASS" and r.measurements["cumulative_displacement"]["max_net_mm"] == pytest.approx(2.0)
    assert stub.calls[-1] == r.trial.sha256                                  # the revalidator saw the final bytes


def test_a_rejected_trial_is_kept_apart_and_the_checkpoint_does_not_move():
    led, stub = ledger()
    stub.fail = {"layer_order"}
    r = led.attempt(RepairRequest("local", nudge(1.0), stage="fit"))
    assert r.status == RB.REJECTED and led.checkpoint is led.baseline and led.trials[-1] is r.trial
    assert [f["constraint"] for f in r.trial.failing] == ["layer_order"]
    stub.fail = set()
    seen = []

    def repair(cand):
        seen.append(cand.sha256)
        return nudge(2.0)(cand)

    led.attempt(RepairRequest("local", repair))
    assert seen == [led.baseline.sha256]                                      # the next repair starts from the checkpoint, never from the failed trial


def test_a_requested_nochange_repair_is_a_rejected_attempt_not_a_pass():
    led, _ = ledger()
    r = led.attempt(RepairRequest("local", lambda cand: Candidate(cand.V.copy(), cand.F.copy(), "x")))
    assert r.status == RB.REJECTED and "NO_CHANGE" in r.reason and led.local_used == 1


def test_cumulative_displacement_is_the_ledgers_own_gate_over_the_whole_accepted_lineage():
    led, _ = ledger(cap=8.0)
    assert led.attempt(RepairRequest("local", nudge(5.0))).status == RB.ACCEPTED           # net 5, path 5
    r = led.attempt(RepairRequest("local", nudge(5.0)))                                    # net 10, path 10 against the ORIGINAL bytes
    assert r.status == RB.REJECTED and r.measurements["cumulative_displacement"]["status"] == "FAIL" and r.measurements["cumulative_displacement"]["max_net_mm"] == pytest.approx(10.0)
    assert led.checkpoint.V[0, 2] == pytest.approx(0.005)                                  # the rejected trial did not enter the ledger


def test_a_topology_change_cannot_be_measured_for_displacement_and_never_passes():
    led, _ = ledger()
    r = led.attempt(RepairRequest("local", lambda cand: Candidate(np.vstack([cand.V, [[2, 2, 0.0]]]), cand.F, "x")))
    assert r.status == RB.REJECTED and r.measurements["cumulative_displacement"]["status"] == "UNMEASURED"


def test_unmeasured_constraints_never_accept_and_a_missing_one_is_unmeasured():
    class Missing(Stub):
        def __call__(self, cand):
            out = super().__call__(cand)
            del out["openings"]
            return out

    led, _ = ledger(Missing())
    assert not led.baseline_ok and led.baseline_measurements["openings"]["status"] == "UNMEASURED"
    led2, _ = ledger(cap=None)                                                # no displacement cap given: that constraint is UNMEASURED
    assert led2.baseline_measurements["cumulative_displacement"]["status"] == "UNMEASURED" and not led2.baseline_ok


def test_not_applicable_needs_its_reason_and_never_covers_all_six():
    stub = Stub()
    stub.na = {"rigidity"}
    led, _ = ledger(stub)
    assert led.baseline_ok and led.baseline_measurements["rigidity"]["status"] == "NOT_APPLICABLE"

    class NoReason(Stub):
        def __call__(self, cand):
            out = super().__call__(cand)
            out["rigidity"] = {"status": "NOT_APPLICABLE", "candidate_sha256": cand.sha256}
            return out

    assert not ledger(NoReason())[0].baseline_ok


# ------------------------------------------------------------ record_not_live: stale measurements ---------------------------------------------------------------------------------------------
def test_a_measurement_that_names_other_bytes_is_stale_and_is_never_used():
    sha = tri().sha256
    fresh, stale, missing = RB.validate_measurements(sha, {"anchors": {"status": "PASS", "candidate_sha256": sha}, "envelope": {"status": "PASS", "candidate_sha256": "f" * 64}, "openings": {"status": "PASS"}})
    assert set(fresh) == {"anchors"} and {s["constraint"] for s in stale} == {"envelope", "openings"} and "layer_order" in missing


def test_a_revalidator_answering_for_earlier_bytes_cannot_accept_a_repair():
    led, stub = ledger()
    stub.stale = {"anchors"}
    r = led.attempt(RepairRequest("local", nudge(1.0)))
    assert r.status == RB.REJECTED and r.measurements["anchors"]["status"] == "UNMEASURED" and r.measurements["anchors"].get("stale") is True


def test_final_only_mutation_invalidates_the_measurements_taken_before_it():
    led, stub = ledger()
    benign = nudge(1.0)
    pre = led.measure(benign(led.working), led._disp)                          # measured on the bytes after the repair stage ...
    late = ("post_fit", nudge(2.0))                                           # ... and then a later stage moves them
    r = led.attempt(RepairRequest("local", benign, stage="fit", stages=[late], claimed_measurements=pre))
    assert r.status == RB.INVALID_STALE and led.checkpoint is led.baseline and led.trials[-1].status == RB.INVALID_STALE
    assert {s["constraint"] for s in r.trial.stale} == set(RB.CONSTRAINTS) and r.trial.stale[0]["measured_sha256"] != r.trial.sha256
    # the same claims on the bytes they describe are fresh
    led2, _ = ledger()
    pre2 = led2.measure(benign(led2.working), led2._disp)
    assert led2.attempt(RepairRequest("local", benign, claimed_measurements=pre2)).status == RB.ACCEPTED


# ------------------------------------------------------------ the 2 + 1 budget and the evidence packet ---------------------------------------------------------------------------------------
def test_the_third_local_repair_is_refused_and_escalates_with_the_evidence_packet():
    led, stub = ledger()
    stub.fail = {"anchors"}
    r1 = led.attempt(RepairRequest("local", nudge(1.0), stage="shaping", description="a"))
    stub.fail = {"envelope", "layer_order"}
    r2 = led.attempt(RepairRequest("local", nudge(2.0), stage="fit", description="b"))
    assert (r1.status, r2.status) == (RB.REJECTED, RB.REJECTED)
    ran = []
    r3 = led.attempt(RepairRequest("local", lambda c: ran.append(1) or nudge(3.0)(c), stage="fit"))
    assert r3.status == RB.ESCALATE and ran == [] and led.local_used == 2 and len(led.trials) == 2          # the repair was not run
    p = r3.packet
    assert p["schema"] == RB.SCHEMA and p["status"] == "ESCALATE" and p["reason"] == "LOCAL_REPAIR_BUDGET_EXHAUSTED" and p["paid_retry_authority"] is False
    assert (p["product"], p["component"], p["lineage"], p["intent_sha256"]) == ("lord-z", "trousers-sash-panels", "lord-z-full-rebuild-v1", "i" * 64)
    assert p["candidate_sha256s"]["baseline"] == led.baseline.sha256 and p["candidate_sha256s"]["trials"] == [r1.trial.sha256, r2.trial.sha256] and p["candidate_sha256s"]["checkpoint"] == led.baseline.sha256
    assert [a["failing_constraints"][0]["constraint"] for a in p["attempts"]] == ["anchors", "envelope"] and {f["constraint"] for f in p["attempts"][1]["failing_constraints"]} == {"envelope", "layer_order"}
    assert p["earliest_responsible_stage"] == "registration"                                 # anchors map to registration, the earliest stage any failure points at
    assert p["last_valid_checkpoint"] == {"label": "baseline", "candidate_sha256": led.baseline.sha256}
    assert p["budget"] == {"local_used": 2, "local_max": 2, "route_used": 0, "route_max": 1} and p["refusals"][-1]["code"] == "BUDGET_EXHAUSTED"


def test_one_authorized_route_reconsideration_remains_after_two_local_repairs_then_everything_escalates():
    led, stub = ledger()
    stub.fail = {"openings"}
    led.attempt(RepairRequest("local", nudge(1.0)))
    led.attempt(RepairRequest("local", nudge(2.0)))
    r = led.attempt(RepairRequest("route", nudge(0.5), route="sheet-profile-lattice-waist", authorized_by="Lead", basis=["f4 round: gate_table.md"], stage="shaping"))
    assert r.status == RB.REJECTED and led.route_used == 1                                   # it ran (and failed): the allowance is spent
    assert led.attempt(RepairRequest("route", nudge(0.4), route="again", authorized_by="Lead")).status == RB.ESCALATE
    assert led.attempt(RepairRequest("local", nudge(0.4))).status == RB.ESCALATE
    assert led.remaining() == {"local": 0, "route": 0}


def test_a_route_reconsideration_needs_a_named_authority_and_no_unrun_track_basis():
    led, _ = ledger()
    assert led.attempt(RepairRequest("route", nudge(1.0), route="alt")).status == RB.REFUSED                                              # no authority
    assert "ROUTE_NOT_AUTHORIZED" in led.refusals[-1]["code"]
    r = led.attempt(RepairRequest("route", nudge(1.0), route="alt", authorized_by="Lead", basis=["PRX-5 says so"]))
    assert r.status == RB.REFUSED and led.refusals[-1]["code"] == "UNRUN_TRACK_BASIS"
    assert led.route_used == 0 and led.local_used == 0


@pytest.mark.parametrize("kw", [dict(paid=True), dict(credits=5), dict(route="meshy-regenerate"), dict(tags=["generation"]), dict(route="spend-credits-retry")])
def test_a_paid_or_generation_route_is_refused_and_costs_no_attempt(kw):
    led, _ = ledger()
    ran = []
    r = led.attempt(RepairRequest("local", lambda c: ran.append(1) or nudge(1.0)(c), **kw))
    assert r.status == RB.REFUSED and "PAID_ROUTE_REFUSED" in r.reason and ran == [] and led.local_used == 0 and led.trials == []
    assert led.paid_retry_authority is False


def test_a_ledger_cannot_be_given_paid_retry_authority():
    with pytest.raises(ValueError):
        ledger(intent={"qualification": {"repair_limits": {"paid_retry_authority": True}}})


def test_budgets_are_read_from_the_intent_record():
    it = IC.load_intent("trousers")
    assert it["qualification"]["repair_limits"]["local_repairs_max"] == 2 and it["qualification"]["repair_limits"]["route_reconsiderations_max"] == 1
    led, _ = ledger(intent=it)
    assert (led.local_max, led.route_max) == (2, 1)


# ------------------------------------------------------------ INFEASIBLE: the conflicting constraints are named, the target is not relaxed -------------------------------------------------------
def test_lipschitz_feasibility_on_small_bands():
    z = np.linspace(0, 1, 11)
    ok = [RB.Band("a", z, lo=np.full(11, 1.0)), RB.Band("b", z, hi=np.full(11, 2.0))]
    assert RB.lipschitz_feasibility(ok, 0.5) is None
    pointwise = [RB.Band("a", z, lo=np.full(11, 3.0)), RB.Band("b", z, hi=np.full(11, 2.0))]
    r = RB.lipschitz_feasibility(pointwise)
    assert r.status == RB.INFEASIBLE and {c["constraint"] for c in r.conflicts} == {"a", "b"} and r.conflicts[0]["gap"] == pytest.approx(1.0)
    step_lo = np.where(z < 0.5, 5.0, np.nan)
    step_hi = np.where(z >= 0.5, 3.0, np.nan)
    bands = [RB.Band("lower zone floor", z, lo=step_lo), RB.Band("upper zone cap", z, hi=step_hi)]
    assert RB.lipschitz_feasibility(bands) is None                            # disjoint in z: pointwise fine
    r = RB.lipschitz_feasibility(bands, slope=1.0)                            # 2.0 of step over 0.1 of height at slope 1: needs 0.2
    assert r is not None and {c["constraint"] for c in r.conflicts} == {"lower zone floor", "upper zone cap"} and r.z == pytest.approx(0.5)
    assert RB.lipschitz_feasibility(bands, slope=30.0) is None


def test_an_infeasible_request_is_answered_infeasible_without_running_or_relaxing_anything():
    led, _ = ledger()
    z = np.linspace(0, 1, 11)
    bands = [RB.Band("T14 sheet profile", z, lo=np.where(z < 0.5, 0.20, np.nan)), RB.Band("fitted cap", z, hi=np.where(z >= 0.5, 0.15, np.nan))]
    ran = []
    r = led.attempt(RepairRequest("local", lambda c: ran.append(1) or nudge(1.0)(c), bands=bands, slope=0.1))
    assert r.status == RB.INFEASIBLE and ran == [] and led.local_used == 0
    assert {c["constraint"] for c in r.infeasible.conflicts} == {"T14 sheet profile", "fitted cap"} and r.packet["status"] == RB.INFEASIBLE and r.packet["infeasible"]["z"] == pytest.approx(0.5)
    assert r.packet["reason"] == "INFEASIBLE_REQUEST" and "never relaxes a constraint" in r.packet["next"]
    # the same request with a band that can be met proceeds
    ok = [RB.Band("T14 sheet profile", z, lo=np.where(z < 0.5, 0.20, np.nan)), RB.Band("fitted cap", z, hi=np.where(z >= 0.5, 0.35, np.nan))]
    assert led.attempt(RepairRequest("local", nudge(1.0), bands=ok, slope=0.1)).status == RB.ACCEPTED


# ============================================================ layer 2: acceptance fixtures on the real body =======================================================================================
@pytest.fixture(scope="module")
def world():
    it = IC.load_intent("trousers")
    case = XF.build_cases(it)[0]
    gem_intent = copy.deepcopy(it)
    gem_intent["regions"].append({"id": "gem", "behavior_classes": ["rigid"], "zone_kind": "rigid", "construction": "RIGID_SOURCE_FAITHFUL", "rigid_dimensions": {}, "constraints": []})
    V, F, idx = XF.add_rigid_blob(case)
    return types.SimpleNamespace(case=case, intent=gem_intent, V=V, F=F, idx=idx, ref=V[idx].copy(), shell_n=len(case.V))


def make_ledger(w, V=None, F=None):
    base = Candidate(w.V if V is None else V, w.F if F is None else F, "baseline")
    reval = RB.standard_revalidator(w.intent, w.case.BV, w.case.BF, w.case.parts, rigid_regions={"gem": {"idx": w.idx, "reference_V": w.ref, "expect_seated": True}})
    masks = lambda cand: RB.fitted_zone_masks(w.intent, cand, w.case.BV, w.case.BF, w.case.parts)          # noqa: E731
    return RepairLedger("lord-z", "trousers-sash-panels", IC.intent_sha256(w.intent), "lord-z-full-rebuild-v1", baseline=base, revalidate=reval, displacement_zones=masks,
                        displacement_cap_mm=RB.displacement_cap_mm(w.intent), intent=w.intent)


def failing_names(res):
    return {f["constraint"] for f in res.trial.failing}


@needs_body
def test_the_known_good_garment_with_its_gem_passes_all_six_together(world):
    led = make_ledger(world)
    assert led.baseline_ok, RB._failing(led.baseline_measurements)
    m = led.baseline_measurements
    assert {c: m[c]["status"] for c in RB.CONSTRAINTS} == {c: "PASS" for c in RB.CONSTRAINTS}
    assert m["rigidity"]["parts"]["gem"]["translation_mm"] < 1e-6 and m["cumulative_displacement"]["max_net_mm"] == 0.0
    assert len({v["candidate_sha256"] for v in m.values()}) == 1 and m["anchors"]["candidate_sha256"] == led.baseline.sha256


def _lower_rim(w, drop_m):
    def f(cand):
        V = cand.V.copy()
        zr = w.case.lm["z_cuff"] + XF.RIM_LEG * w.case.lm["leg"] + XF.DESIGNED_OFFSET_M
        V[:w.shell_n][V[:w.shell_n, 2] > zr - 1e-4, 2] -= drop_m
        return Candidate(V, cand.F, cand.label)
    return f


def _grow_bulge(w, extra_m):
    def f(cand):
        ns = types.SimpleNamespace(V=cand.V[:w.shell_n], F=cand.F[cand.F.max(1) < w.shell_n], lm=w.case.lm)
        V = cand.V.copy()
        V[:w.shell_n] = XF.widen_billow(ns, extra_m)[0]
        return Candidate(V, cand.F, cand.label)
    return f


def _move_gem(mm):
    def f(w):
        def g(cand):
            V = cand.V.copy()
            V[w.idx] += np.array([mm / 1000.0, 0.0, 0.0])
            return Candidate(V, cand.F, cand.label)
        return g
    return f


def _reverse_overlap(w, m):
    def f(cand):
        V = cand.V.copy()
        n = HY.vertex_normals(V[:w.shell_n], cand.F[cand.F.max(1) < w.shell_n])
        V[:w.shell_n] -= n * m
        return Candidate(V, cand.F, cand.label)
    return f


@needs_body
def test_a_clearance_improvement_that_lowers_the_waist_is_rejected_on_anchors(world):
    led = make_ledger(world)
    r = led.attempt(RepairRequest("local", _lower_rim(world, 0.02), stage="fit", description="push the rim down to clear the belly"))
    assert r.status == RB.REJECTED and "anchors" in failing_names(r) and led.checkpoint is led.baseline
    a = r.measurements["anchors"]
    assert a["parts"]["waistband"]["status"] == "FAIL" and a["parts"]["waistband"]["sectors_below_floor"] > 0


@needs_body
def test_a_clearance_improvement_that_grows_a_side_bulge_is_rejected_on_the_envelope(world):
    led = make_ledger(world)
    r = led.attempt(RepairRequest("local", _grow_bulge(world, 0.025), stage="shaping"))
    assert r.status == RB.REJECTED and failing_names(r) == {"envelope"} and led.checkpoint is led.baseline
    w = r.measurements["envelope"]["parts"]["width"]
    assert w["status"] == "FAIL" and w["heights_over_upper"] > 10 and r.measurements["cumulative_displacement"]["status"] == "PASS"      # the billow is outside the fitted zone's cap


@needs_body
def test_a_repair_that_moves_a_gem_is_rejected_on_rigidity_alone(world):
    led = make_ledger(world)
    r = led.attempt(RepairRequest("local", _move_gem(3.0)(world), stage="repair", description="nudge the gem clear of the fold"))
    assert r.status == RB.REJECTED and failing_names(r) == {"rigidity"}
    g = r.measurements["rigidity"]["parts"]["gem"]
    assert g["translation_mm"] == pytest.approx(3.0, abs=0.01) and any("off its seat" in p for p in g["problems"]) and led.checkpoint is led.baseline


@needs_body
def test_a_repair_that_reverses_an_overlap_is_rejected_on_layer_order(world):
    led = make_ledger(world)
    r = led.attempt(RepairRequest("local", _reverse_overlap(world, 0.007), stage="fit", description="tighten to remove the standoff"))
    assert r.status == RB.REJECTED and "layer_order" in failing_names(r) and led.checkpoint is led.baseline
    assert r.measurements["layer_order"]["max_penetration_mm"] > 1.0 and r.measurements["cumulative_displacement"]["status"] == "PASS"       # 7 mm < the 8 mm cap: only the order broke


@needs_body
def test_final_only_mutation_of_a_gem_invalidates_the_green_measured_before_it(world):
    led = make_ledger(world)
    benign = _grow_bulge(world, 0.0005)
    pre = led.measure(benign(led.working), led._disp)
    assert all(pre[c]["status"] == "PASS" for c in RB.CONSTRAINTS)                    # green on the bytes after the repair stage ...
    r = led.attempt(RepairRequest("local", benign, stages=[("final_pass", _move_gem(3.0)(world))], claimed_measurements=pre))
    assert r.status == RB.INVALID_STALE and "rigidity" in failing_names(r) and led.checkpoint is led.baseline            # ... and the final bytes fail rigidity


@needs_body
def test_two_failed_local_repairs_then_a_third_escalates_with_real_evidence(world):
    led = make_ledger(world)
    led.attempt(RepairRequest("local", _lower_rim(world, 0.02), stage="fit"))
    led.attempt(RepairRequest("local", _grow_bulge(world, 0.025), stage="shaping"))
    r = led.attempt(RepairRequest("local", _move_gem(3.0)(world), stage="repair"))
    assert r.status == RB.ESCALATE
    p = r.packet
    assert p["candidate_sha256s"]["baseline"] == led.baseline.sha256 and len(p["candidate_sha256s"]["trials"]) == 2 and p["last_valid_checkpoint"]["candidate_sha256"] == led.baseline.sha256
    assert "anchors" in {f["constraint"] for f in p["attempts"][0]["failing_constraints"]} and "envelope" in {f["constraint"] for f in p["attempts"][1]["failing_constraints"]}
    assert p["earliest_responsible_stage"] == "registration" and p["paid_retry_authority"] is False


@needs_body
def test_a_repair_that_fixes_the_defect_and_keeps_all_six_is_accepted(world):
    bad = _grow_bulge(world, 0.03)(Candidate(world.V, world.F))                       # the defective starting point: a 30 mm side bulge
    led = make_ledger(world, bad.V, bad.F)
    assert not led.baseline_ok and led.checkpoint is None and "envelope" in {f["constraint"] for f in RB._failing(led.baseline_measurements)}

    def fix(cand):                                                                    # a local repair: take the bulge out again (the billow is outside the fitted zone's cap)
        return Candidate(world.V.copy(), world.F, "fixed")

    r = led.attempt(RepairRequest("local", fix, stage="shaping", description="remove the side bulge"))
    assert r.status == RB.ACCEPTED, RB._failing(r.measurements)
    assert all(r.measurements[c]["status"] == "PASS" for c in RB.CONSTRAINTS) and led.checkpoint is r.trial.candidate
    assert led.working is r.trial.candidate and led.trials == [r.trial] and r.measurements["cumulative_displacement"]["max_net_mm"] == 0.0       # the billow moved; the fitted zone did not


@needs_body
def test_the_f4_design_conflict_is_reported_infeasible_with_its_two_constraints_and_not_relaxed(world):
    c = world.case
    lm = {"z_cuff": c.lm["z_cuff"], "leg": c.lm["leg"]}
    led = make_ledger(world)
    ran = []
    bands = RB.sheet_vs_cap_bands(c.BV, c.BF, c.parts, lm, 0.806)                      # f4's zone start (hybrid z_zero .806): the sheet band up to it, the 8 mm cap from it
    r = led.attempt(RepairRequest("route", lambda cand: ran.append(1) or cand, route="zone-start-0.806", authorized_by="Lead", bands=bands, slope=TI.SLOPE_LIMIT))
    assert r.status == RB.INFEASIBLE and ran == [] and led.route_used == 0
    names = [x["constraint"] for x in r.infeasible.conflicts]
    assert names[0].startswith("T14 sheet profile") and names[1].startswith("fitted-zone cap") and 0.80 < r.infeasible.z < 0.82
    assert r.infeasible.conflicts[0]["gap"] > 0.006                                    # the sheet's lower edge stands >= 6 mm outside the cap at the zone start: a shelf, whatever the repair
    # the closest zone start (0.70-0.71, the e2 dev run) still misses by the T14/T7 step the f4 round measured; widening the CAP (not the ledger's business) is what would make it feasible
    gaps = {zs: RB.lipschitz_feasibility(RB.sheet_vs_cap_bands(c.BV, c.BF, c.parts, lm, zs), TI.SLOPE_LIMIT).conflicts[0]["gap"] for zs in (0.60, 0.68, 0.705, 0.72, 0.806)}
    assert min(gaps, key=gaps.get) == 0.705 and gaps[0.705] < 0.0035 and gaps[0.806] > gaps[0.705] and gaps[0.60] > gaps[0.806]
    assert RB.lipschitz_feasibility(RB.sheet_vs_cap_bands(c.BV, c.BF, c.parts, lm, 0.705, cap_mm=12.0), TI.SLOPE_LIMIT) is None


# ============================================================ layer 1b: the allowance is durable, keyed by (product, component, lineage) ==========================================================
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

from tools.phase.repair_bound import AttemptStore  # noqa: E402

KEY = ("lord-z", "trousers", "lord-z/base-v1/clothing-ready/ship")
H1, H2 = "1" * 64, "2" * 64


def dledger(store_path, intent_sha=H1, events=None, baseline_seq=100, stub=None, **kw):
    """A ledger rebuilt from the SAME records: a new object, the same store file and Chronicle events (a process restart)."""
    stub = stub or Stub()
    stub.fail = stub.fail or {"openings"}                                # every attempt fails, so only the allowance moves
    masks = lambda cand: {"all": np.ones(len(cand.V), bool)}           # noqa: E731
    ev = (lambda: list(events)) if events is not None else None
    return RepairLedger(*KEY[:2], intent_sha, KEY[2], baseline=tri(), revalidate=stub, displacement_zones=masks, displacement_cap_mm=8.0, store=AttemptStore(store_path),
                        chronicle_events=ev, baseline_seq=baseline_seq if ev else None, **kw)


def run_started(seq, script="tools/phase/s6t_run.py", tag="a"):
    return {"seq": seq, "event_type": "run_started", "run_id": "%s-%s-%d" % (script, tag, seq), "logical_key": "run:%s-%s-%d" % (script, tag, seq)}


def test_a_restart_from_the_same_records_keeps_the_counts(tmp_path):
    sp = tmp_path / "s.jsonl"
    led = dledger(sp)
    led.attempt(RepairRequest("local", nudge(1.0)))
    led.attempt(RepairRequest("local", nudge(2.0)))
    assert led.local_used == 2
    led2 = dledger(sp)                                                      # a new object: nothing in memory survives
    assert led2.local_used == 2 and led2.remaining() == {"local": 0, "route": 1} and led2.trials == []
    ran = []
    r = led2.attempt(RepairRequest("local", lambda c: ran.append(1) or nudge(3.0)(c)))
    assert r.status == RB.ESCALATE and ran == []
    text = sp.read_bytes().decode("utf-8")
    assert text.count("attempt_started") == 2 and "\r" not in text          # LF-only JSONL, one write-ahead row per attempt


def test_the_attempt_is_written_before_the_repair_runs(tmp_path):
    sp = tmp_path / "s.jsonl"
    led = dledger(sp)

    def crash(cand):
        assert dledger(sp).local_used == 1                                  # a second process already sees the attempt in flight
        raise RuntimeError("writer died")

    with pytest.raises(RuntimeError):
        led.attempt(RepairRequest("local", crash))
    assert dledger(sp).local_used == 1                                      # and it stays consumed after the crash


def test_an_intent_hash_change_is_the_route_reconsideration_and_never_zeroes_the_counts(tmp_path):
    sp = tmp_path / "s.jsonl"
    led = dledger(sp, H1)
    led.attempt(RepairRequest("local", nudge(1.0)))
    assert (led.local_used, led.route_used) == (1, 0)
    led2 = dledger(sp, H2)                                                  # the intent changed (the waistband determination)
    assert (led2.local_used, led2.route_used) == (1, 1) and led2.remaining() == {"local": 1, "route": 0}
    assert led2.attempt(RepairRequest("route", nudge(1.0), route="alt", authorized_by="Lead")).status == RB.ESCALATE          # the single reconsideration is spent
    assert dledger(sp, H2).route_used == 1                                  # a restart on the new hash does not add another event
    assert led2.attempt(RepairRequest("local", nudge(1.0))).status == RB.REJECTED and led2.local_used == 2
    pk = led2.attempt(RepairRequest("local", nudge(1.0))).packet
    d = pk["durable"]
    assert d["intent_hash_history"] == [H1, H2] and len(d["route_events"]) == 1 and d["route_events"][0]["cause"] == "INTENT_HASH_CHANGE"
    assert [a["intent_hash"] for a in d["attempts_recorded"]] == [H1, H2]    # each attempt records the intent hash it ran under


def test_chronicle_run_started_rows_after_the_declared_baseline_are_counted_without_double_counting(tmp_path):
    ev = [run_started(50), run_started(101), run_started(105), run_started(110, script="tools/other_writer.py"), {"seq": 120, "event_type": "note", "run_id": "tools/phase/s6t_run.py-n-120"}]
    sp = tmp_path / "s.jsonl"
    led = dledger(sp, events=ev)
    assert led.local_used == 2 and led.remaining() == {"local": 0, "route": 1}          # the row before the baseline, another writer and a note do not count
    ev.append(run_started(130))                                              # another process launched a run: the next recount sees it
    assert dledger(sp, events=ev).local_used == 3
    ev2 = [run_started(101)]                                                 # a ledger attempt that launches the same writer run is ONE attempt
    led2 = dledger(tmp_path / "t.jsonl", events=ev2)
    led2.attempt(RepairRequest("local", nudge(1.0), run_id=ev2[0]["run_id"]))
    assert led2.local_used == 1
    led2.record_geometry_rerun("c3r", "post-fit repost")                     # a geometry-writing rerun without a run_started row counts
    assert led2.local_used == 2
    with pytest.raises(ValueError):                                          # counting Chronicle rows needs a declared baseline
        RepairLedger(*KEY[:2], H1, KEY[2], baseline=tri(), revalidate=Stub(), chronicle_events=lambda: [], baseline_seq=None)


def exhausted(tmp_path, name="s.jsonl", ev=None):
    sp = tmp_path / name
    ev = [] if ev is None else ev
    led = dledger(sp, events=ev)
    led.attempt(RepairRequest("local", nudge(1.0)))
    led.attempt(RepairRequest("local", nudge(2.0)))
    led = dledger(sp, H2, events=ev)                                          # the intent change spends the reconsideration
    assert led.remaining() == {"local": 0, "route": 0} and led._state()["exhausted"]
    return sp, led


def disposition(tmp_path, parent, **over):
    doc = {"schema": RB.DISPOSITION_SCHEMA, "product": KEY[0], "component": KEY[1], "lineage": KEY[2], "parent_ledger": {"id": parent, "status": "EXHAUSTED"},
           "allowance": {"local_repairs_remaining": 1, "reconsiderations_remaining": 0, "paid_retry": False}}
    for k, v in over.items():
        if v is None:
            doc.pop(k, None)
        else:
            doc[k] = v
    p = tmp_path / ("disp-%d.json" % len(list(tmp_path.glob("disp-*.json"))))
    p.write_text(json.dumps(doc, indent=1), encoding="utf-8", newline="\n")
    return p


NOTE = {"seq": 200, "event_type": "note", "logical_key": "r6-disposition-test"}


def test_an_exhausted_ledger_refuses_every_attempt_without_a_disposition(tmp_path):
    sp, led = exhausted(tmp_path)
    ran = []
    for kind in ("local", "route"):
        r = led.attempt(RepairRequest(kind, lambda c: ran.append(1) or nudge(1.0)(c), route="x", authorized_by="Lead"))
        assert r.status == RB.ESCALATE and "EXHAUSTED_NO_DISPOSITION" in r.reason and r.packet["reason"] == "ALLOWANCE_EXHAUSTED_NO_DISPOSITION"
    assert ran == [] and led.refusals[-1]["code"] == "EXHAUSTED_NO_DISPOSITION" and dledger(sp, H2).remaining() == {"local": 0, "route": 0}


def test_a_valid_disposition_allows_exactly_n_more_and_records_the_link(tmp_path):
    ev = [dict(NOTE)]
    sp, led = exhausted(tmp_path, ev=ev)
    old = led.ledger_id
    p = disposition(tmp_path, old)
    r = led.apply_disposition(p, logical_key="r6-disposition-test")
    assert r.status == RB.APPLIED and led.ledger_id != old and led.remaining() == {"local": 1, "route": 0}
    assert led.attempt(RepairRequest("local", nudge(1.0))).status == RB.REJECTED          # exactly one more ...
    r2 = led.attempt(RepairRequest("local", nudge(2.0)))
    assert r2.status == RB.ESCALATE                                                       # ... and then it is exhausted again
    d = r2.packet["durable"]
    assert d["parent_ledger_id"] == old and d["cycle"] == 1 and d["disposition"] == str(p) and d["store_durable"] is True
    row = next(x for x in led._rows() if x["kind"] == "disposition")
    assert row["parent_ledger_id"] == old and row["chronicle_logical_key"] == "r6-disposition-test" and row["file_sha256"] and row["local_repairs_remaining"] == 1
    led3 = dledger(sp, H2, events=ev)                                                     # a restart reconstructs the NEW cycle from the records alone
    assert led3.ledger_id == led.ledger_id and led3.local_used == 1 and led3.remaining() == {"local": 0, "route": 0}
    assert led3.apply_disposition(p, logical_key="r6-disposition-test").status == RB.REFUSED          # one disposition authorizes one cycle
    p.write_text(p.read_text(encoding="utf-8").replace('"local_repairs_remaining": 1', '"local_repairs_remaining": 5'), encoding="utf-8", newline="\n")
    led4 = dledger(sp, H2, events=ev)                                                     # record_not_live: an edited disposition authorizes nothing (fail closed)
    assert led4.ledger_id == old and led4._state()["exhausted"]


def test_chronicle_runs_after_a_dispositions_note_count_against_the_new_cycle(tmp_path):
    ev = [dict(NOTE)]
    sp, led = exhausted(tmp_path, ev=ev)
    assert led.apply_disposition(disposition(tmp_path, led.ledger_id), logical_key="r6-disposition-test").status == RB.APPLIED
    ev.append(run_started(201))                                                           # a writer run started in cycle 2 by another process
    assert led.local_used == 1 and led.remaining()["local"] == 0
    assert led.attempt(RepairRequest("local", nudge(1.0))).status == RB.ESCALATE


@pytest.mark.parametrize("name,over,why", [
    ("paid flag", dict(allowance={"local_repairs_remaining": 1, "reconsiderations_remaining": 0, "paid_retry": True}), "paid"),
    ("paid authority top level", dict(paid_retry_authority=True), "paid"),
    ("credits", dict(credits=5), "credit"),
    ("generation", dict(allowance={"local_repairs_remaining": 1, "reconsiderations_remaining": 0, "meshy_generation": "allowed"}), "meshy"),
    ("no parent link", dict(parent_ledger=None), "parent"),
    ("empty parent link", dict(parent_ledger={"id": ""}), "parent"),
    ("wrong parent", dict(parent_ledger={"id": "some-other-ledger"}), "not the current ledger"),
    ("no allowance", dict(allowance=None), "stated as integers"),
    ("allowance without reconsiderations", dict(allowance={"local_repairs_remaining": 1}), "stated as integers"),
    ("allowance not an int", dict(allowance={"local_repairs_remaining": "2", "reconsiderations_remaining": 0}), "stated as integers"),
    ("allowance of nothing", dict(allowance={"local_repairs_remaining": 0, "reconsiderations_remaining": 0}), "authorizes nothing"),
    ("another lineage", dict(lineage="lord-z/another"), "lineage"),
    ("another component", dict(component="sash"), "component"),
    ("wrong schema", dict(schema="af-other/1"), "schema"),
])
def test_a_defective_or_over_granting_disposition_is_refused_and_the_ledger_stays_exhausted(tmp_path, name, over, why):
    sp, led = exhausted(tmp_path, ev=[dict(NOTE)])
    r = led.apply_disposition(disposition(tmp_path, led.ledger_id, **over), logical_key="r6-disposition-test")
    assert r.status == RB.REFUSED and re.search(why, r.reason, re.I), r.reason
    assert led._state()["exhausted"] and led.attempt(RepairRequest("local", nudge(1.0))).status == RB.ESCALATE


def test_a_disposition_must_be_bound_to_a_chronicle_note_and_only_when_the_allowance_is_exhausted(tmp_path):
    sp, led = exhausted(tmp_path, ev=[dict(NOTE)])
    assert "no Chronicle note" in led.apply_disposition(disposition(tmp_path, led.ledger_id), logical_key="a-note-that-does-not-exist").reason
    sp2, led2 = exhausted(tmp_path, "s2.jsonl", ev=[dict(NOTE, disposition_sha256="f" * 64)])
    assert "not these bytes" in led2.apply_disposition(disposition(tmp_path, led2.ledger_id), logical_key="r6-disposition-test").reason
    q = disposition(tmp_path, "placeholder")                                              # bound by the note's evidence_path naming the file, as the repository's own record does
    sp3, led3 = exhausted(tmp_path, "s3.jsonl", ev=[dict(NOTE, evidence_path=q.name)])
    q = disposition(tmp_path, led3.ledger_id)
    assert led3.apply_disposition(q).status == RB.REFUSED                                 # q is a different file than the note names
    good = tmp_path / "named.json"
    good.write_bytes(q.read_bytes())
    sp4, led4 = exhausted(tmp_path, "s4.jsonl", ev=[dict(NOTE, evidence_path="named.json")])
    good.write_text(json.dumps({**json.loads(q.read_text(encoding="utf-8")), "parent_ledger": {"id": led4.ledger_id}}), encoding="utf-8", newline="\n")
    assert led4.apply_disposition(good).status == RB.APPLIED
    fresh = dledger(tmp_path / "f.jsonl", events=[dict(NOTE)])                           # a ledger that is not exhausted cannot buy more attempts with a disposition
    r = fresh.apply_disposition(disposition(tmp_path, fresh.ledger_id), logical_key="r6-disposition-test")
    assert r.status == RB.REFUSED and "not exhausted" in r.reason


REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_DISP = REPO_ROOT / "docs" / "r14" / "evidence" / "f4" / "r6-disposition-cycle-2.json"


@pytest.mark.skipif(not ((REPO_ROOT / "chronicle" / "lord-z" / "events.jsonl").is_file() and REAL_DISP.is_file()), reason="the Chronicle or the cycle-2 disposition record is absent")
def test_the_f_series_is_exhausted_from_the_real_chronicle_and_the_real_disposition_opens_cycle_2(tmp_path):
    events = RB.chronicle_events_provider(REPO_ROOT)
    s6t = [e for e in events() if e.get("event_type") == "run_started" and str(e.get("run_id", "")).startswith("tools/phase/s6t_run.py")]
    assert len([e for e in s6t if 571 < e["seq"] <= 610]) == 30                # 30 rows + the 2 declared reposts = the 32 derivations of r6-reconciliation.md
    if not any(e.get("logical_key") == "r6-disposition-cycle-2-2026-10-24" for e in events()):
        pytest.skip("the Chronicle note binding the disposition is absent")
    stub = Stub()
    stub.fail = {"openings"}
    led = RepairLedger("lord-z", "trousers", H1, "lord-z/base-v1/clothing-ready/ship", baseline=tri(), revalidate=stub, displacement_zones=lambda c: {"all": np.ones(len(c.V), bool)}, displacement_cap_mm=8.0,
                       store=AttemptStore(tmp_path / "real.jsonl"), chronicle_events=events, baseline_seq=571, ledger_id="f-series-2026-10-24")
    assert led.local_used >= 30 and not led._state()["exhausted"]              # 30 local derivations, but the route reconsideration is not yet on record ...
    led.record_route_event("f3 registration route (r6-reconciliation.md: uniform-height -> landmark registration)")          # ... r6-reconciliation.md declares it used at f3
    assert led._state()["exhausted"]
    assert led.attempt(RepairRequest("local", nudge(1.0))).status == RB.ESCALATE
    r = led.apply_disposition(REAL_DISP, logical_key="r6-disposition-cycle-2-2026-10-24")
    assert r.status == RB.APPLIED, r.reason
    st = led._state()
    assert st["cycle"]["parent"] == "f-series-2026-10-24" and (st["local_cap"], st["route_cap"]) == (2, 0)
    assert led.apply_disposition(REAL_DISP, logical_key="r6-disposition-cycle-2-2026-10-24").status == RB.REFUSED
