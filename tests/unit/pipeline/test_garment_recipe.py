"""GA-3/GA-4, S6-T3, AC-5: the garment production recipe 2.2.0 (proposed, not reusable) is valid, resolves for garment work, is backed by the trousers replay fixture, and the dead methods are retired on the register."""
import json
from pathlib import Path

from factory import recipes as R

REPO = Path(__file__).resolve().parents[3]
REC = REPO / "contracts" / "recipes" / "garment-production.json"
FX = REPO / "contracts" / "recipes" / "fixtures" / "garment-production-trousers-replay.json"
NEED = ["design-authority", "allocation", "generation", "segmentation", "fidelity", "fit", "hybrid-fit-law", "ring-pieces", "semantic-layers", "openings-and-rims", "clearance", "bakes", "judge-and-queue", "assembly-and-runtime"]


def test_recipe_is_valid_and_has_the_fourteen_steps_in_order():
    d = json.loads(REC.read_text(encoding="utf-8"))
    assert R.problems(REPO, d) == []
    assert d["version"] == "2.2.0" and [s["id"] for s in d["steps"]] == NEED
    assert d["verdicts"] == []
    assert len(d["retired_steps"]["steps"]) == 19 and "retired" in d["retired_steps"]["note"]
    kf = " ".join(f["what"] for f in d["known_failures"])
    for needle in ("point cloud", "push-fitting", "half-garment", "tail-root", "multiplicative", "rim vertex", "tangent-normal", "lobe off a fused generation", "winding", "layered hanging sheet", "two vertices on one source sample", "sampled"):
        assert needle in kf, needle


def test_garment_plans_resolve_the_recipe():
    got = [r["recipe_id"] for r in R.applicable(REPO, text="plan the trousers garment fit")]
    assert "garment-production" in got
    assert "garment-production" in [r["recipe_id"] for r in R.applicable(REPO, regions=["trousers"])]


def test_replay_fixture_matches_the_recorded_trousers_numbers():
    fx = json.loads(FX.read_text(encoding="utf-8"))
    det = json.loads((REPO / "docs/r14/evidence/s6/trousers/detectors.json").read_text(encoding="utf-8"))
    rcp = json.loads((REPO / "docs/r14/evidence/s6/trousers/trousers.derivation.json").read_text(encoding="utf-8"))
    ex = fx["expected"]
    assert all(det["gates"].values()) and det["gates"] == ex["gates"]
    assert det["T5_fidelity"]["p95_mm"] <= ex["p95_mm_max"] and det["T5_fidelity"]["max_mm"] <= ex["max_mm_max"]
    assert abs(det["T5_fidelity"]["p95_mm"] - ex["recorded_p95_mm"]) < 1e-3 and abs(det["T5_fidelity"]["max_mm"] - ex["recorded_max_mm"]) < 1e-3
    assert det["T1_rim_census"]["loops"] == ex["loops"] and det["clearance_map"]["min_clearance_mm"] >= ex["min_clearance_mm_min"]
    assert rcp["fit"]["required_push_max_mm"] <= ex["push_cap_mm"] and rcp["triangles"] == ex["triangles_recorded"]
    assert fx["inputs"]["source_sha256"] == rcp["source_sha256"] and fx["inputs"]["profile_params"] == rcp["profile"]["params"]
    assert ex["deviations_open"], "the fixture records the open visual deviations of S6-T3, not a clean pass"


def test_dead_methods_are_retired_on_the_register_and_the_doctor_list():
    rows = {r["id"]: r for r in json.loads((REPO / "contracts/pipeline/programs.json").read_text(encoding="utf-8"))["rows"]}
    for k in ("garment-method-proxy-offset", "garment-method-harmonic-billow"):
        assert rows[k]["status"] == "ABANDONED" and rows[k]["kind"] != "program" or rows[k]["status"] == "ABANDONED"
    doc = (REPO / "docs/sculpt-master/automation-doctor.md").read_text(encoding="utf-8")
    assert "RH-14" in doc and "RH-17" in doc and "RH-18" in doc


def test_rounds_per_piece_are_tracked_in_trend():
    t = json.loads((REPO / "docs/metrics/trend.json").read_text(encoding="utf-8"))
    g = t["campaigns"][0]["garment_rounds_per_piece"]
    assert g["trousers"]["rounds"] >= 3 and "S6-T2" in g["trousers"]["note"]


def test_every_fmea_row_is_owned_by_exactly_one_recipe_stage_and_unmeasured_rows_are_declared():
    fm = json.loads((REPO / "contracts/recipes/fmea/garment-failure-modes.json").read_text(encoding="utf-8"))
    d = json.loads(REC.read_text(encoding="utf-8"))
    owned = [r for st in d["steps"] for r in st.get("fmea_rows", [])]
    assert sorted(owned) == sorted(r["id"] for r in fm["rows"]) and len(owned) == len(set(owned)) == 37
    stage_ids = {st["id"] for st in d["steps"]}
    assert all(r["owner_stage"] in stage_ids for r in fm["rows"])
    for st in d["steps"]:
        assert set(st["fmea_rows"]) == {r["id"] for r in fm["rows"] if r["owner_stage"] == st["id"]}
    unmeasured = [r for r in fm["rows"] if r["state_after_ac2_ac3"].startswith("UNMEASURED")]
    assert len(unmeasured) >= 8 and all(r["severity"] in ("C", "H", "M") for r in fm["rows"])      # the freeze is honest: rows no check covers are listed, not hidden
    assert "NOT yet reusable" in d["status"] or "not reusable" in d["status"]


def test_capability_table_sits_beside_the_recipe_and_marks_nothing_verified():
    """Order 2026-10-24 R4: method states live beside the recipe (one state machine); nothing has been qualified, so nothing is VERIFIED_FOR_PROFILE."""
    from factory.components import intent as I
    cap = I.load_capabilities(REPO)
    rec = json.loads(REC.read_text(encoding="utf-8"))
    assert cap["recipe_id"] == rec["recipe_id"] == "garment-production" and cap["recipe_version_bound"] == rec["version"]
    assert I.capability_problems(cap, REPO) == []
    assert {r["state"] for r in cap["routes"]} == {"EXPERIMENTAL"} and all(r["qualification"] is None for r in cap["routes"])
    assert cap["promotion_requires"] == ["profile", "synthetic_test", "chronicle_seq", "learning_loop_entry"]
    assert cap["gate_basis_forbidden_tracks"] == ["PRX-4", "PRX-5", "PRX-6", "PRX-7", "PRX-8", "PRX-9"]
    # the recipe loader still sees only recipes: the table is a sibling directory like fmea/ and fixtures/
    assert all(p.name != "garment-capabilities.json" for p in REC.parent.glob("*.json"))
    assert R.problems(REPO, rec) == []


def test_capability_table_rejects_a_verified_state_without_a_qualification_record():
    import copy
    from factory.components import intent as I
    cap = copy.deepcopy(I.load_capabilities(REPO))
    cap["routes"][0]["state"] = "VERIFIED_FOR_PROFILE"
    assert any("no qualification record" in p for p in I.capability_problems(cap, REPO))
