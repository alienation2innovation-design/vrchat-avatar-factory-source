"""Full replay traverses the writer's path while keeping geometry bytes in memory."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.phase import s6t_run as T
from tools.phase import s6t_checks as CK
from tests.unit.pipeline.test_final_trousers_fidelity import candidate


def _small_production_path(monkeypatch, tmp_path):
    """Replace costly mesh operations, preserving run_t's actual sequencing and IO."""
    from tools.phase import s6_hybrid as HY, writer_gate as WG
    V = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 1.]])
    F = np.tile([[0, 1, 2]], (600, 1))
    glb, body = tmp_path / "generation.glb", tmp_path / "body.npz"
    glb.write_bytes(b"generation")
    np.savez(body, V=V + [10, 0, 0], F=F)
    monkeypatch.setattr(T.S6, "load_generation", lambda _: (V.copy(), F.copy(), np.zeros((3, 2)), Image.new("RGB", (2, 2))))
    monkeypatch.setattr(T.S6, "body_leg_centre_y", lambda _: 0.)
    monkeypatch.setattr(T, "body_parts", lambda: {"tail": np.zeros(3, bool)})
    monkeypatch.setattr(T.SH, "open_generation", lambda W, G, *a: (np.ones(len(G), bool), {}))
    monkeypatch.setattr(T.GS, "with_upper_legs", lambda V, F, p: (p, 0.8))
    monkeypatch.setattr(T.PR, "build", lambda *a, **k: {"models": {"test": {"f": np.ones(1)}}})
    monkeypatch.setattr(T.PR, "apply", lambda W, _: W + [0., .002, 0.])
    monkeypatch.setattr(HY, "BodyOffset", lambda *a, **k: object())
    monkeypatch.setattr(HY, "enforce_standoff", lambda W, *a, **k: (W, {}))
    monkeypatch.setattr(T.SH, "tail_profile", lambda *a: [])
    monkeypatch.setattr(T.SH, "prune_peninsulas", lambda G, keep: keep)
    monkeypatch.setattr(T.SH, "fill_small_holes", lambda F, _: (F, []))
    monkeypatch.setattr(T.D, "ColumnInside", lambda *a: type("Outside", (), {"inside": lambda _, P: np.zeros(len(P), bool)})())
    monkeypatch.setattr(T.D, "surface_samples", lambda V, *a, **k: V)
    monkeypatch.setattr(T, "source_fit", lambda V, F, *a, **k: (V + [.003, 0., 0.], {"clearance": {}, "moved_max_mm": 3.}))
    monkeypatch.setattr(T, "retopologise", lambda V, F, *a, **kw: (V + [0., 0., .004], F, {}, {}, None, {}))
    monkeypatch.setattr(T, "run_post", lambda V, F, *a: (V + [0., .005, 0.], {"within_cap": True, "displacement": {"steps": [], "pass": True}}))
    calls = []
    monkeypatch.setattr(WG, "begin", lambda *a, **k: calls.append(k))
    kw = dict(piece="trousers", out=tmp_path / "output", glb=glb, body_npz=body, budget=10500,
              hybrid={"off_m": .0038, "z_full": .95, "z_zero": .78, "source_fit": True})
    return kw, calls


def test_full_dry_run_reaches_source_fit_retopology_and_postfit_without_materializing_files(monkeypatch, tmp_path):
    kw, calls = _small_production_path(monkeypatch, tmp_path)
    result = T.run_t(**kw, dry_run=True)
    assert calls == []
    assert not kw["out"].exists()
    artifacts = result["artifacts"]
    assert set(artifacts) == {"trousers.source.npz", "trousers_source_albedo.png", "trousers.fitted_source.npz", "trousers.prefit.npz", "trousers.npz"}
    source = np.load(io.BytesIO(artifacts["trousers.source.npz"]))["V"]
    fitted = np.load(io.BytesIO(artifacts["trousers.fitted_source.npz"]))["V"]
    prefit = np.load(io.BytesIO(artifacts["trousers.prefit.npz"]))["V"]
    final = np.load(io.BytesIO(artifacts["trousers.npz"]))["V"]
    ordered = lambda V: V[np.lexsort((V[:, 2], V[:, 1], V[:, 0]))]
    assert np.allclose(ordered(fitted), ordered(source + [.003, 0., 0.]))
    assert np.allclose(prefit, fitted + [0., 0., .004])
    assert np.allclose(final, prefit + [0., .005, 0.])
    assert result["receipt"]["npz_sha256"] == hashlib.sha256(artifacts["trousers.npz"]).hexdigest()
    assert [r["stage"] for r in result["receipt"]["deformation_integrity"]] == ["profile", "standoff-snap", "source-fit", "post-fit"]


def test_writer_and_full_dry_run_produce_the_same_mesh_bytes_and_receipt_bindings(monkeypatch, tmp_path):
    from tools.phase import trousers_full_replay as FULL
    kw, calls = _small_production_path(monkeypatch, tmp_path)
    dry = T.run_t(**kw, dry_run=True)
    live = T.run_t(**kw)
    assert len(calls) == 1
    assert calls[0]["invocation_sha256"] == FULL.invocation_fingerprint(kw)
    for name, data in dry["artifacts"].items():
        assert (kw["out"] / name).read_bytes() == data
    assert live["geometry_sources"] == dry["receipt"]["geometry_sources"]
    assert live["npz_sha256"] == dry["receipt"]["npz_sha256"]


@pytest.mark.parametrize("operation", ["source_fit", "run_post"])
def test_full_replay_failure_stops_without_any_mesh_or_texture_file(monkeypatch, tmp_path, operation):
    kw, calls = _small_production_path(monkeypatch, tmp_path)
    def fail(*a, **k):
        raise T.DI.DeformationError({"stage": "source-fit", "pass": False, "problems": ["fixture damage"]})
    monkeypatch.setattr(T, operation, fail)
    with pytest.raises(T.DI.DeformationError):
        T.run_t(**kw, dry_run=True)
    assert calls == [] and not kw["out"].exists()


@pytest.mark.parametrize("partial", ["stop_after_source", "stop_after_hv"])
def test_full_dry_run_refuses_a_partial_stage_request_before_the_writer_gate(monkeypatch, tmp_path, partial):
    kw, calls = _small_production_path(monkeypatch, tmp_path)
    kw["hybrid"][partial] = True
    with pytest.raises(ValueError, match="complete"):
        T.run_t(**kw, dry_run=True)
    assert calls == [] and not kw["out"].exists()


def test_real_final_fidelity_measures_memory_bytes_without_reading_a_generated_reference(candidate):
    directory, receipt = candidate
    path = directory / "trousers.fitted_source.npz"
    data = path.read_bytes()
    path.unlink()
    result = CK.final_fidelity(directory / "not-written.npz", receipt,
                               candidate_bytes=data, in_memory_sources={path.name: data})
    assert result["pass"] is True and result["max_mm"] == pytest.approx(0, abs=1e-10)
    assert not path.exists() and not (directory / "not-written.npz").exists()


@pytest.mark.record_not_live
def test_memory_measurement_cannot_fall_back_to_a_stale_passing_disk_reference(candidate):
    directory, receipt = candidate
    data = (directory / "trousers.fitted_source.npz").read_bytes()
    result = CK.final_fidelity(directory / "not-written.npz", receipt, candidate_bytes=data, in_memory_sources={})
    assert result["status"] == "UNMEASURED" and result["pass"] is False


def test_evaluate_accepts_memory_sources_and_explicit_body_with_real_fidelity(candidate):
    directory, receipt = candidate
    fitted = directory / "trousers.fitted_source.npz"
    data = fitted.read_bytes()
    fitted.unlink()
    body = directory / "body.npz"
    CK.BODY = str(directory / "body-not-used.npz")
    result = CK.evaluate(directory / "absent", receipt, data,
                         derivation_bytes=json.dumps(receipt).encode(),
                         body_npz=body, in_memory_sources={"trousers.fitted_source.npz": data})
    assert result["gates"]["T5_fidelity"] is True
    assert result["gates"]["T16_tail_opening"] is False
    assert not (directory / "absent").exists()


def _qualified_full_report():
    from tools.phase import trousers_full_replay as FULL
    from tools.phase import postfit_replay_acceptance as PRA
    digest = "a" * 64
    checks = {name: {"pass": True, "samples": 1} for name in PRA.REQUIRED}
    checks["T4_push"] = checks.pop("T4_push_cap")
    checks["T2_cuff_rings"] = {side: {"pass": True, "samples": 1} for side in ("L", "R")}
    checks["T5_fidelity"]["candidate"] = {"sha256": digest}
    checks.update(gates={name: True for name in PRA.REQUIRED}, unmeasured=[], intent_binding={"status": "BOUND"},
                  candidate={"npz_sha256": digest, "derivation_sha256": "b" * 64})
    checks["gates"].update({name: False for name in PRA.LATER_STAGE})
    return {"schema": FULL.SCHEMA, "replay_completed": True, "bindings_unchanged": True, "inputs": {"source": "bound"}, "code": {"profile": "bound"},
            "candidate_in_memory_sha256": digest, "receipt_sha256": "b" * 64, "measurements": checks,
            "receipt": {"npz_sha256": digest, "deformation_integrity": [{"stage": name, "pass": True} for name in ("profile", "source-fit", "post-fit")],
                        "fit": {"displacement": {"steps": [{"stage": "example", "integrity": {"pass": True}}]}}},
            "topology": {"triangles": 12, "allocation_delivery_tris": 20, "within_allocation": True, "finite": True, "non_manifold_edges": 0, "degenerate_faces": 0}}


def test_full_qualification_requires_no_reproduction_of_the_rejected_old_prefit(tmp_path):
    from tools.phase import trousers_full_replay as FULL
    report = _qualified_full_report()
    result = FULL.assess(report, tmp_path)                                  # an empty registry: the geometry is complete, nothing was ever looked at
    assert result["geometry_qualified"] is True
    assert result["qualified_for_attempt"] is False and result["stage_status"]["overall"] == "NOT_QUALIFIED_VISUAL_UNVERIFIED"
    assert result["later_stage_gates"]["visual_review"] is False
    assert "reproduction" not in report


@pytest.mark.record_not_live
@pytest.mark.parametrize("change", [
    lambda r: r["measurements"]["gates"].update(T15_transition_defects=False),
    lambda r: r["measurements"].pop("T5_fidelity"),
    lambda r: r.update(replay_completed=False),
    lambda r: r.update(bindings_unchanged=False),
    lambda r: r["receipt"].update(deformation_integrity=[]),
    lambda r: r["receipt"]["fit"]["displacement"].update(steps=[]),
    lambda r: r["measurements"]["candidate"].update(npz_sha256="c" * 64),
    lambda r: r["topology"].update(non_manifold_edges=1),
])
def test_full_replay_red_missing_or_incomplete_evidence_cannot_qualify(change):
    from tools.phase import trousers_full_replay as FULL
    report = _qualified_full_report()
    change(report)
    assert FULL.assess(report)["qualified_for_attempt"] is False


def test_full_cli_refuses_partial_mode_and_writes_only_a_failed_json_report(tmp_path):
    from tools.phase import trousers_full_replay as FULL
    path = tmp_path / "failure.json"
    assert FULL.main(["--report", str(path), "--preflight"]) == 1
    report = json.loads(path.read_text())
    assert report["replay_completed"] is False
    assert report["qualification"]["qualified_for_attempt"] is False
    assert list(tmp_path.iterdir()) == [path]


def test_full_report_binds_exact_bytes_and_rejects_inputs_changed_during_measurement(monkeypatch, tmp_path):
    from tools.phase import trousers_full_replay as FULL
    kw, calls = _small_production_path(monkeypatch, tmp_path)
    kw["intent"] = {"fixture": "bound"}
    source = Path(kw["glb"])
    monkeypatch.setattr(FULL, "input_paths", lambda _: {"generation": source, "body": kw["body_npz"]})
    def measure(directory, receipt, data, *, derivation_bytes, in_memory_sources, body_npz):
        source.write_bytes(b"changed during replay")
        checks = _qualified_full_report()["measurements"]
        checks["candidate"] = {"npz_sha256": hashlib.sha256(data).hexdigest(), "derivation_sha256": hashlib.sha256(derivation_bytes).hexdigest()}
        checks["T5_fidelity"]["candidate"] = {"sha256": checks["candidate"]["npz_sha256"]}
        return checks
    monkeypatch.setattr(FULL.CK, "evaluate", measure)
    report = FULL.replay(kw)
    assert report["replay_completed"] is True, report.get("error")
    assert report["bindings_unchanged"] is False
    assert report["qualification"]["qualified_for_attempt"] is False
    assert "tools/phase/s6_profile.py" in report["code"] and "tools/phase/garment_support.py" in report["code"]
    assert report["candidate_in_memory_sha256"] == report["receipt"]["npz_sha256"]
    assert not kw["out"].exists() and calls == []
