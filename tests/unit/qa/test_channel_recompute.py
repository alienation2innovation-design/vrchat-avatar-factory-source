"""The receipt reader RECOMPUTES every verdict-bearing channel metric from the exact candidate GLB and the exact source GLB (face_fidelity.measure_channel_numbers = the pure function the
measurement tool uses); stored channel numbers are never trusted.  Synthetic textured sphere world only; nothing here is Relay evidence.

* the pure-function tests run the REAL factory.qa.face_carrier_bake.measure_channels on a real source and two real carriers;
* the full-reader test drives face_records.fidelity_receipt_problems on a complete optimized_carrier receipt built with the live scratch-repo harness of test_face_records_live
  (scaffold operation registry, real source GLB, real carrier GLB carrying a real-shaped registration).  The synthetic camera/appearance captures of that harness are not the
  carrier's real views; the channel evidence is the real measurement.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_appearance as APP
from factory.qa import face_carrier_bake as CB
from factory.qa import face_fidelity as FF
from factory.qa import face_records as FR
from tests.unit.qa import fidelity_fixtures as X
from tests.unit.qa import test_class_hashed_limits as H
from tests.unit.qa import test_face_records_live as TL
from tests.unit.qa.test_face_carrier_bake import CC, write_source

OC = FF.CLASS_OPTIMIZED_CARRIER


_REAL_MEASURE = FF.measure_channel_numbers
_MEMO = {}


@pytest.fixture(autouse=True)
def _memoised_real_measurement(monkeypatch):
    """The REAL pure function, memoised per (source, candidate bytes, matrix) so the parametrised cases do not re-run the same 200k-sample measurement (a test-speed device only)."""
    def memo(source_path, candidate_path, *, matrix=None, equivalence=None, surface=None):
        key = (FF._file_sha(source_path), FF._file_sha(candidate_path), None if matrix is None else np.asarray(matrix).tobytes(), json.dumps(equivalence, sort_keys=True, default=str))
        if key not in _MEMO:
            _MEMO[key] = _REAL_MEASURE(source_path, candidate_path, matrix=matrix, equivalence=equivalence, surface=surface)
        return dict(_MEMO[key])
    monkeypatch.setattr(FF, "measure_channel_numbers", memo)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("chan")
    src = write_source(d / "src.glb")
    S = CB.SourceSurface.from_glb(src)
    st = CB.Settings(max_distance=0.25, atlas_size=512, normal_mode="stored", gutter_texels=4)
    rec = CB.reconstruct(S, CB.decimate_cluster(S, target_vertices=300, seed=1), st)
    pack = CC.Pack(rec, S.single_material())
    src_sha = FF._file_sha(src)
    meta = {"relay_face_metadata": X.registration_meta(src_sha)}
    good, bad = d / "good.glb", d / "bad.glb"
    pack.emit(good, meta)
    CC.d_normals_own(pack.clone()).emit(bad, meta)                          # same registration, same hashes of its own bytes - different channel content
    ng, nb = FF.measure_channel_numbers(src, good), FF.measure_channel_numbers(src, bad)
    return {"dir": d, "src": src, "src_sha": src_sha, "good": good, "bad": bad, "ng": ng, "nb": nb}


def _contract_for(world, *, slack=0.5):
    """An optimized_carrier class whose channel limits admit the GOOD carrier (recomputed numbers + slack) and whose zero-emission fact is derived from this world's source."""
    fact = APP.derive_zero_emission_fact(world["src"])
    c = H.complete_contract(fact)
    mx = c["threshold_classes"][OC]["channel_thresholds"]["max"]
    for k in FF.CHANNEL_LIMIT_KEYS:
        if k != "emissive_loss_fraction":
            mx[k] = world["ng"][k] + slack
    return c


def _doc(world, cand, meas, root):
    sel = FF.select_threshold_class(_contract_for(world), OC)
    csha = FF._file_sha(cand)
    ch = {"tool": FF.CHANNEL_TOOL, "limits_sha256": FF._canon_sha(sel["channel_thresholds"]), "candidate_sha256": csha, "source_sha256": world["src_sha"],
          "n_samples": FF.CHANNEL_SAMPLES, "seed": FF.CHANNEL_SEED, "material_equivalence_sha256": FF._canon_sha({}), "measurements": dict(meas)}
    return sel, {"candidate": {"path": Path(cand).relative_to(root).as_posix(), "sha256": csha}, "source": {"sha256": world["src_sha"]},
                 "evidence": {"channels": ch, "registration": {"matrix": np.eye(4).tolist()}}}


def test_the_two_real_carriers_measure_differently(world):
    assert world["ng"] != world["nb"]
    assert any(abs(world["ng"][k] - world["nb"][k]) > 1e-6 for k in FF.CHANNEL_LIMIT_KEYS)
    assert FF.measure_channel_numbers(world["src"], world["good"]) == world["ng"]                    # deterministic


def test_the_reader_accepts_numbers_that_the_exact_candidate_really_measures(world):
    sel, doc = _doc(world, world["good"], world["ng"], world["dir"])
    assert FF.channel_evidence_problems(doc, sel, repo_root=world["dir"], source_path=world["src"], equivalence={}) == []


def test_must_fail__internally_consistent_receipt_whose_candidate_bytes_measure_differently(world):
    """Every hash binds the BAD candidate's bytes; the stored channel numbers are the GOOD carrier's and are within every limit - but the BAD candidate does not measure them."""
    sel, doc = _doc(world, world["bad"], world["ng"], world["dir"])
    assert doc["candidate"]["sha256"] == doc["evidence"]["channels"]["candidate_sha256"] == FF._file_sha(world["bad"])          # hashes are consistent
    assert all(doc["evidence"]["channels"]["measurements"][k] <= sel["channel_thresholds"]["max"][k] for k in FF.CHANNEL_LIMIT_KEYS if k != "emissive_loss_fraction")   # the stored numbers pass
    probs = FF.channel_evidence_problems(doc, sel, repo_root=world["dir"], source_path=world["src"], equivalence={})
    assert any("is not what the exact candidate measures" in m for m in probs)


@pytest.mark.parametrize("key", FF.CHANNEL_LIMIT_KEYS)
def test_must_fail__any_single_stored_channel_number_that_differs_from_the_recomputed_one(world, key):
    meas = dict(world["ng"])
    meas[key] = meas[key] + 1e-3
    sel, doc = _doc(world, world["good"], meas, world["dir"])
    probs = FF.channel_evidence_problems(doc, sel, repo_root=world["dir"], source_path=world["src"], equivalence={})
    assert any(f"channel {key} stored" in m and "recomputed" in m for m in probs)


def test_the_verdict_is_judged_on_the_recomputed_numbers_not_the_stored_ones(world):
    """The stored numbers are tightened to pass while the real carrier is over a limit: the recomputed number is what fails."""
    c = _contract_for(world)
    c["threshold_classes"][OC]["channel_thresholds"]["max"]["normal_angle_p99_deg"] = world["ng"]["normal_angle_p99_deg"] - 0.5 if world["ng"]["normal_angle_p99_deg"] > 0.5 else -0.0
    sel = FF.select_threshold_class(c, OC)
    if sel["channel_thresholds"]["max"]["normal_angle_p99_deg"] >= world["ng"]["normal_angle_p99_deg"]:
        pytest.skip("synthetic world has no headroom to tighten normal_angle_p99_deg")
    _s, doc = _doc(world, world["good"], world["ng"], world["dir"])
    doc["evidence"]["channels"]["limits_sha256"] = FF._canon_sha(sel["channel_thresholds"])
    probs = FF.channel_evidence_problems(doc, sel, repo_root=world["dir"], source_path=world["src"], equivalence={})
    assert any("normal_angle_p99_deg" in m and "exceeds the frozen limit" in m for m in probs)


def test_must_fail__bytes_on_disk_that_are_not_the_bound_bytes_cannot_be_recomputed(world, tmp_path):
    sel, doc = _doc(world, world["good"], world["ng"], world["dir"])
    doc["candidate"]["sha256"] = "0" * 64
    probs = FF.channel_evidence_problems(doc, sel, repo_root=world["dir"], source_path=world["src"], equivalence={})
    assert any("not the receipt's bound bytes" in m for m in probs)
    assert any("cannot be recomputed" in m for m in FF.channel_evidence_problems(doc, sel))                              # no files given at all: UNMEASURED, never a pass


def test_must_fail__pinned_sample_parameters_and_equivalence(world):
    sel, doc = _doc(world, world["good"], world["ng"], world["dir"])
    for k, v in (("n_samples", 1000), ("seed", 8), ("material_equivalence_sha256", "1" * 64)):
        d2 = copy.deepcopy(doc)
        d2["evidence"]["channels"][k] = v
        assert FF.channel_evidence_problems(d2, sel, repo_root=world["dir"], source_path=world["src"], equivalence={})


def test_the_tool_and_the_reader_share_one_pinned_sample():
    assert CC.SAMPLES == FF.CHANNEL_SAMPLES and CC.SEED_CHANNEL == FF.CHANNEL_SEED


# ---------------------------------------------------------------- the FULL reader (face_records.fidelity_receipt_problems)
def _oc_appearance(fact):
    a = copy.deepcopy(X.APPEARANCE_THRESHOLDS)
    for k, sect in APP.NA_SECTION.items():
        a[sect].pop(k, None)
    a["matched_view_max"].pop("emissive_loss_fraction", None)
    a["not_applicable"] = {k: APP.na_entry("not meaningful for a re-baked carrier") for k in APP.NA_SECTION}
    a["source_facts"] = {APP.FACT_ZERO_EMISSION: fact}
    return a


@pytest.fixture
def oc_repo(world, tmp_path, monkeypatch):
    src_bytes = Path(world["src"]).read_bytes()
    fact = APP.derive_zero_emission_fact(world["src"])
    app = _oc_appearance(fact)
    block = {"thresholds": TL.THRESHOLDS, "appearance_thresholds": app, "local_defect_thresholds": TL.LOCAL_THRESHOLDS,
             "channel_thresholds": {"max": {**{k: world["ng"][k] + 0.5 for k in FF.CHANNEL_LIMIT_KEYS}, "emissive_loss_fraction": FF.CHANNEL_FACT_LIMIT}}}
    monkeypatch.setattr(TL, "SRC_BYTES", src_bytes)
    monkeypatch.setattr(TL, "SRC", world["src_sha"])
    monkeypatch.setattr(TL, "CLS", OC)
    monkeypatch.setattr(TL, "APPEARANCE_THRESHOLDS", app)
    monkeypatch.setattr(TL, "_class_block", lambda thresholds=TL.THRESHOLDS: block)
    repo = TL.build_repo(tmp_path, monkeypatch)
    doc = {"schema": "af-visual-identity/1", "status": "OPERATIONAL", "operational_use": "ALLOWED", "source": {"path": TL.SRC_PATH, "sha256": world["src_sha"]},
           "missing_for_operational_use": [], "threshold_classes": {FF.CLASS_SOURCE_COPY: None, OC: block}}
    (repo / FR.CONTRACT).write_text(json.dumps(doc), encoding="utf-8")
    return repo, block


def _candidate_in(repo, src_file, name):
    p = repo / "builds/_work/relay-v1" / name / "face.glb"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(Path(src_file).read_bytes())
    return p


def _receipt(repo, block, cand, stored, name):
    csha = hashlib.sha256(cand.read_bytes()).hexdigest()
    man = TL._manifest(repo, start=TL.SRC, end=TL.SRC)                    # the harness default arguments were bound to its own fake source hash
    base = TL._fidelity_receipt(repo, cand, csha, name="probe.json", record=False, manifest=man)
    ev = json.loads(base.read_text("utf-8"))["evidence"]
    ev["channels"] = {"tool": FF.CHANNEL_TOOL, "limits_sha256": FF._canon_sha(block["channel_thresholds"]), "candidate_sha256": csha, "source_sha256": TL.SRC,
                      "n_samples": FF.CHANNEL_SAMPLES, "seed": FF.CHANNEL_SEED, "material_equivalence_sha256": FF._canon_sha({}), "measurements": dict(stored)}
    return TL._fidelity_receipt(repo, cand, csha, name=name, evidence=ev, manifest=man)


def test_full_reader__a_consistent_optimized_carrier_receipt_holds_and_a_candidate_swap_does_not(world, oc_repo):
    repo, block = oc_repo
    # the registration the reader applies is the candidate's OWN metadata: give both candidates the same real-shaped one (identity, this source)
    for name, src in (("good", world["good"]), ("bad", world["bad"])):
        _candidate_in(repo, src, name)
    good_c, bad_c = repo / "builds/_work/relay-v1/good/face.glb", repo / "builds/_work/relay-v1/bad/face.glb"
    ok = _receipt(repo, block, good_c, world["ng"], "fid-good.json")
    assert FR.fidelity_receipt_problems(repo, "relay", ok)[2] == []                                  # the same numbers, measured from THIS candidate: the full reader holds
    # all hashes (candidate, source, channel evidence, class, limits, operation record) bind the BAD candidate; the stored channel numbers are the GOOD carrier's
    forged = _receipt(repo, block, bad_c, world["ng"], "fid-forged.json")
    problems = FR.fidelity_receipt_problems(repo, "relay", forged)[2]
    assert any("is not what the exact candidate measures" in m for m in problems), problems
    honest = _receipt(repo, block, bad_c, world["nb"], "fid-honest-bad.json")          # honest numbers for the degraded carrier: they match, and the recomputed verdict FAILS the hashed limits
    hp = FR.fidelity_receipt_problems(repo, "relay", honest)[2]
    assert not any("is not what the exact candidate measures" in m for m in hp)
    assert any("channel normal_angle_p95_deg" in m and "exceeds the frozen limit" in m for m in hp), hp
