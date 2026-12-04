"""The whole-avatar carrier baseline is DERIVED from the trusted-operation framework, the live candidate and source, and Gary's bound console verdict - never from a loose verification file or a handwritten verdict
(record_not_live / must-fail).  Scratch repository on the test_face_records_live scaffold: a REGISTERED scaffold `carrier` tool, a project package, a candidate, parameters, evidence and a matched-view coverage manifest.
The REAL registry stays empty (asserted below); nothing here is Relay evidence."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from factory.avatar import carrier_baseline as CBL
from factory.chronicle.writer import Chronicle
from factory.qa import carrier_visual_coverage as VC
from factory.qa import face_records as FR
from factory.qa import operation_ledger as OL
from tests.unit.qa import test_face_records_live as T

REPO = Path(__file__).resolve().parents[3]
PRODUCT = "relay"
BASE = "builds/_work/relay-v1/carrier"
CAND_BYTES = b"carrier-candidate-bytes"
CAND = hashlib.sha256(CAND_BYTES).hexdigest()


class Tty:
    def __init__(self, text=""):
        self._t = text

    def isatty(self):
        return True

    def readline(self):
        return self._t

    def write(self, x):
        return len(x)

    def flush(self):
        pass


CONSOLE = dict(env={}, ancestry=[])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(root, rel, data):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return p


class World:
    def __init__(self, root):
        self.root = root
        self.n = 0

    # ---------------------------------------------------------------- project package (the REAL Relay package shape, source swapped for the scratch source)
    def project(self, mutate=None):
        doc = json.loads((REPO / "avatar-projects/relay/PROJECT.json").read_text("utf-8"))
        for s in doc["sources"]:
            if s["id"] == "meshy_figure_raw_v1":
                s["path"], s["sha256"] = T.SRC_PATH, T.SRC
        if mutate:
            mutate(doc)
        write(self.root, "avatar-projects/relay/PROJECT.json", json.dumps(doc))

    # ---------------------------------------------------------------- one verified carrier operation
    def operation(self, name="op", *, operation_id=None, cand_bytes=CAND_BYTES, evidence_over=None, mode="ledger", tool_version="1"):
        self.n += 1
        oid = operation_id or f"op-carrier-{self.n}"
        cand = write(self.root, f"{BASE}/{name}/candidate.glb", cand_bytes)
        csha = sha(cand)
        par = write(self.root, f"{BASE}/{name}/carrier-parameters.json", json.dumps({"status": "COMPLETE", "n": self.n}))
        tool = FR.registered_tools(self.root, "carrier")[0] if FR.registered_tools(self.root, "carrier") else {"name": "x", "code_files": [T.TOOL_FILES["carrier"]], "stage": CBL.REGISTERED_STAGE}
        code = OL.code_sha(self.root, tool)
        ev = {"schema": CBL.EVIDENCE_SCHEMA, "product": PRODUCT, "ok": True, "candidate_sha256": csha, "source_sha256": T.SRC, "recipe_version": tool_version, "tool_code_sha256": code,
              "support": {"materials": "SINGLE_MATERIAL_ONLY"}, "preflight_from_file": {"violated": []},
              "parameter_binding": {"file_sha256": sha(par), "status": "COMPLETE", "recipe_version": tool_version, "parameters_sha256": "9" * 64, "tool_code_sha256": code}}
        ev.update(evidence_over or {})
        evp = write(self.root, f"{BASE}/{name}/verify.json", json.dumps(ev))
        inputs = [T._item(self.root, "candidate", cand), T._item(self.root, "source", T.SRC_PATH), T._item(self.root, "parameters", par)]
        outputs = [T._item(self.root, "evidence", evp)]
        T._complete(self.root, "carrier", inputs=inputs, outputs=outputs, parameters={"recipe_version": tool_version}, name=f"{name}.op.json", operation_id=oid, mode=mode, version=tool_version)
        return {"oid": oid, "cand": cand, "csha": csha, "par": par, "evidence": evp}

    # ---------------------------------------------------------------- matched visual coverage manifest bound to a candidate and the source
    def coverage(self, csha, name="cov", source=None, drop=None):
        d = Path(self.root) / BASE / name
        d.mkdir(parents=True, exist_ok=True)
        ev = {"steps": [], "capture_sha256": {}, "source_sha256": source or T.SRC, "carrier_sha256": csha}
        i = 0
        for shade in VC.SHADES:
            for cam in VC.REQUIRED_CAMERAS:
                for who in (("carrier",) if shade == "wire" else ("source", "carrier")):
                    if drop and (shade, cam, who) == drop:
                        continue
                    i += 1
                    fname = f"{i:03d}.png"
                    Image.new("RGB", (4, 4), (i % 250, 3, 3)).save(d / fname)
                    ev["steps"].append({"file": fname, "camera": cam, "shade": shade, "shows": [who]})
                    ev["capture_sha256"][fname] = sha(d / fname)
        p = d / "evidence.json"
        p.write_text(json.dumps(ev), "utf-8")
        return p

    # ---------------------------------------------------------------- Gary's verdict, with or without the live bindings
    def gary(self, csha, bindings, verdict=FR.APPROVE, *, actor="gary", status="VERIFIED", admitted_by="lead"):
        self.n += 1
        return Chronicle(self.root, PRODUCT).append(
            FR.EVENT, actor_type=actor, status=status, subject={"sha256": csha}, logical_key=f"verdict:{FR.GATE_CARRIER}:{csha}:{verdict}:{self.n}", kind="verdict", gate=FR.GATE_CARRIER,
            evidence_source="RUNTIME_LOG", bindings=bindings, decision={"verdict": verdict, "by": "Gary Barrios", "utc": "2026-10-11T00:00:00Z", "scope": "test"}, admitted_by=admitted_by)[0]

    def bindings(self, op, cov, **over):
        b = {"candidate_sha256": op["csha"], "source_sha256": T.SRC, "evidence_sha256": sha(op["evidence"]), "lineage": "relay-v1", "operation_id": op["oid"],
             "coverage_manifest_path": cov.relative_to(self.root).as_posix(), "coverage_manifest_sha256": sha(cov)}
        b.update(over)
        return b


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.setitem(T.TOOL_FILES, "carrier", "scaffold_tools/carrier.py")
    monkeypatch.setitem(T.STAGES, "carrier", CBL.REGISTERED_STAGE)
    root = T.build_repo(tmp_path, monkeypatch)
    world = World(root)
    world.project()
    return world


def state(w):
    return CBL.status(w.root, PRODUCT)


def ready_world(w):
    op = w.operation()
    cov = w.coverage(op["csha"])
    w.gary(op["csha"], w.bindings(op, cov))
    return op, cov


# ------------------------------------------------------------------------------------------------ the positive walk, every step through the framework
def test_the_walk_reaches_a_ready_baseline_only_through_the_operation_the_candidate_the_source_and_a_bound_verdict(w):
    assert state(w)["state"] == "REQUIRED_MISSING"
    with pytest.raises(CBL.BaselineRefused):
        CBL.require_baseline(w.root, PRODUCT, where="relay_rig")
    op = w.operation()
    st = state(w)
    assert st["state"] == "VERIFIED_PENDING_VISUAL", st                       # a numeric verification is never ready
    with pytest.raises(CBL.BaselineRefused):
        CBL.require_baseline(w.root, PRODUCT, where="relay_eye_author")
    cov = w.coverage(op["csha"])
    w.gary(op["csha"], w.bindings(op, cov))
    assert CBL.require_baseline(w.root, PRODUCT, where="relay_rig")["state"] == "BASELINE_READY"
    w.gary(op["csha"], w.bindings(op, cov), FR.REJECT)
    assert state(w)["state"] == "VISUAL_FAIL"                                  # the newest verdict wins


def test_the_console_ceremony_is_the_only_writer_and_binds_the_live_state(w):
    op = w.operation()
    cov = w.coverage(op["csha"])
    with pytest.raises(FR.RecordRefused):
        CBL.record_visual_verdict(w.root, PRODUCT, op["cand"], cov, interactive=False)
    out = CBL.record_visual_verdict(w.root, PRODUCT, op["cand"], cov, interactive=True, stdin=Tty("APPROVE_VISUAL abc123\n"), stdout=Tty(), challenge="abc123", **CONSOLE)
    assert out["resolution"] == "VERIFIED_APPROVAL"
    assert state(w)["state"] == "BASELINE_READY"
    assert not hasattr(CBL, "record_verdict") and not hasattr(CBL, "record_verified"), "the handwritten verdict / verification writers are gone"


# ------------------------------------------------------------------------------------------------ must-fail: handwritten evidence
def test_must_fail__a_handwritten_verification_and_a_handwritten_gary_verdict_establish_nothing(w):
    ledger = w.root / "avatar-projects/relay/carrier-baseline.jsonl"            # the OLD loose ledger: a verification path + sha, and a verdict by="Gary"
    ledger.write_text(json.dumps({"event": "VERIFIED", "candidate_sha256": CAND, "source_sha256": T.SRC, "verification_path": "x.json", "verification_sha256": "0" * 64}) + "\n"
                      + json.dumps({"event": "VISUAL_VERDICT", "candidate_sha256": CAND, "verdict": "PASS", "by": "Gary", "reason": "looks good"}) + "\n", "utf-8")
    assert state(w)["state"] == "REQUIRED_MISSING"
    with pytest.raises(CBL.BaselineRefused):
        CBL.require_baseline(w.root, PRODUCT, where="relay_rig")


def test_must_fail__a_plain_operation_record_without_a_canonical_launcher_row_is_not_evidence(w):
    w.operation(mode="no_ledger")                                                # record file + invocation + halves exist, but no canonical completion row
    assert state(w)["state"] == "REQUIRED_MISSING"
    w.operation(mode="bypass")                                                   # a forged canonical row appended WITHOUT the writer's checks (no launched-by-this-process pair)
    st = state(w)
    assert st["state"] in ("UNVERIFIED_OPERATION", "VERIFIED_PENDING_VISUAL") and st["state"] != "BASELINE_READY"


def test_must_fail__an_unregistered_tool_makes_the_operation_unverified(w):
    op = w.operation()
    cov = w.coverage(op["csha"])
    w.gary(op["csha"], w.bindings(op, cov))
    assert state(w)["state"] == "BASELINE_READY"
    T.write_registry(w.root, tools=[])                                           # emptying the registry voids a recorded completion
    st = state(w)
    assert st["state"] == "UNVERIFIED_OPERATION" and "no reviewed, pinned carrier tool" in st["reason"]


def test_the_real_registry_stays_empty_so_no_real_carrier_baseline_can_exist():
    assert json.loads((REPO / "contracts/assembly/trusted-operations.json").read_text("utf-8"))["tools"] == []
    for product in ("relay", "lord-z"):
        assert CBL.status(REPO, product)["state"] == "REQUIRED_MISSING"


# ------------------------------------------------------------------------------------------------ must-fail: candidate
def test_must_fail__a_missing_moved_or_changed_candidate_is_not_ready(w):
    op, cov = ready_world(w)
    assert state(w)["state"] == "BASELINE_READY"
    op["cand"].write_bytes(CAND_BYTES + b"!")                                    # changed after verification
    st = state(w)
    assert st["state"] in ("STALE", "UNVERIFIED_OPERATION") and "changed" in st["reason"], st      # the operation ledger re-hashes its inputs; the baseline layer re-hashes again
    op["cand"].write_bytes(CAND_BYTES)
    assert state(w)["state"] == "BASELINE_READY"
    moved = op["cand"].with_name("moved.glb")
    op["cand"].rename(moved)                                                     # moved
    st = state(w)
    assert st["state"] in ("STALE", "UNVERIFIED_OPERATION") and "missing" in st["reason"], st


def test_must_fail__no_candidate_path_is_refused_and_relative_paths_resolve_against_repo_root(w, monkeypatch, tmp_path):
    sha_, why = CBL.candidate_problems(w.root, PRODUCT, None)
    assert sha_ is None and "no candidate path" in why[0]
    op = w.operation()
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)                                                      # the process cwd is NOT the repo: a repository-relative path must still resolve
    rel = op["cand"].relative_to(w.root).as_posix()
    sha_, why = CBL.candidate_problems(w.root, PRODUCT, rel, expected_sha=op["csha"])
    assert sha_ == op["csha"] and why == []
    assert CBL.candidate_problems(w.root, PRODUCT, rel + ".gone")[0] is None


def test_must_fail__a_ruled_candidate_is_never_a_baseline(w):
    op, _ = ready_world(w)
    assert state(w)["state"] == "BASELINE_READY"
    T._rule(w.root, op["csha"], "SUPERSEDED")
    st = state(w)
    assert st["state"] in ("STALE", "UNVERIFIED_OPERATION") and ("standing refusal ruling" in st["reason"] or "not eligible" in st["reason"]), st
    T._rule(w.root, op["csha"], "REJECTED")
    assert state(w)["state"] in ("STALE", "UNVERIFIED_OPERATION")


# ------------------------------------------------------------------------------------------------ must-fail: source authority
def test_must_fail__a_missing_or_changed_source_voids_the_baseline(w):
    ready_world(w)
    assert state(w)["state"] == "BASELINE_READY"
    (w.root / T.SRC_PATH).write_bytes(T.SRC_BYTES + b"x")
    st = state(w)
    assert st["state"] in ("STALE", "UNVERIFIED_OPERATION"), st      # the ledger re-hashes the operation's source input; the baseline layer re-resolves it again
    (w.root / T.SRC_PATH).unlink()
    assert state(w)["state"] in ("STALE", "UNVERIFIED_OPERATION")


def test_must_fail__a_superseded_source_or_a_source_that_is_a_known_candidate_voids_the_baseline(w):
    ready_world(w)
    T._rule(w.root, T.SRC, "SUPERSEDED")
    st = state(w)
    assert st["state"] in ("STALE", "UNVERIFIED_OPERATION") and ("superseded or refused source authority" in st["reason"] or "standing refusal ruling" in st["reason"]), st
    (w.root / "avatar-projects/relay/candidate-rulings.json").unlink()
    w.project(lambda d: d.setdefault("candidates", {}).update({"all_known": [T.SRC]}))
    assert state(w)["state"] in ("STALE", "UNVERIFIED_OPERATION")


def test_the_source_is_the_writers_source_not_the_first_3d_entry_and_must_be_approved(w):
    other = hashlib.sha256(b"a different but earlier 3d source").hexdigest()

    def earlier(d):
        d["sources"].insert(0, {"id": "decoy_3d", "kind": "3d", "path": "builds/decoy.glb", "sha256": other, "authority": "decoy", "applicable_regions": ["whole-character"], "objects": {}})
    w.project(earlier)
    src = CBL.resolve_approved_source(w.root, PRODUCT)
    assert src["id"] == "meshy_figure_raw_v1" and src["sha256"] == T.SRC

    def unapproved(d):
        d["source_approval"]["source_ids"] = ["meshy_hand_raw_v1"]
    w.project(unapproved)
    with pytest.raises(CBL.BaselineRefused, match="source_approval"):
        CBL.resolve_approved_source(w.root, PRODUCT)

    def two_writers(d):
        d["writers"]["second-body-import"] = copy.deepcopy(d["writers"]["relay-source-import-body"])
    w.project(two_writers)
    with pytest.raises(CBL.BaselineRefused, match="exactly one"):
        CBL.resolve_approved_source(w.root, PRODUCT)


def test_must_fail__the_operation_must_have_consumed_the_current_approved_source(w):
    op = w.operation()
    cov = w.coverage(op["csha"])
    w.gary(op["csha"], w.bindings(op, cov))
    other = hashlib.sha256(b"newer approved source").hexdigest()
    (w.root / T.SRC_PATH).write_bytes(b"newer approved source")
    w.project(lambda d: [s.update({"sha256": other}) for s in d["sources"] if s["id"] == "meshy_figure_raw_v1"])
    st = state(w)
    assert st["state"] in ("STALE", "UNVERIFIED_OPERATION") and st["state"] != "BASELINE_READY"


# ------------------------------------------------------------------------------------------------ must-fail: lineage and current chain
def test_must_fail__a_foreign_or_superseded_lineage_voids_the_baseline(w, monkeypatch):
    ready_world(w)
    assert state(w)["state"] == "BASELINE_READY"
    monkeypatch.setattr(FR, "scope", lambda repo_root, product: {"product": "relay", "lineage": "relay-v2"})
    st = state(w)
    assert st["state"] in ("STALE", "UNVERIFIED_OPERATION") and st["state"] != "BASELINE_READY"


# ------------------------------------------------------------------------------------------------ must-fail: the evidence itself
@pytest.mark.parametrize("over,why", [
    ({"ok": False}, "not ok"),
    ({"preflight_from_file": {"violated": ["island_census"]}}, "not ok"),
    ({"candidate_sha256": "1" * 64}, "not bound to this candidate"),
    ({"source_sha256": "2" * 64}, "not bound to this candidate"),
    ({"recipe_version": "9"}, "recipe version"),
    ({"tool_code_sha256": "3" * 64}, "recipe version or tool code hash"),
    ({"support": {}}, "single-material"),
])
def test_must_fail__evidence_that_is_failing_unbound_or_from_another_recipe_or_code_is_never_ready(w, over, why):
    op = w.operation(evidence_over=over)
    cov = w.coverage(op["csha"])
    w.gary(op["csha"], w.bindings(op, cov))
    st = state(w)
    assert st["state"] != "BASELINE_READY" and why in st["reason"], st


@pytest.mark.parametrize("pb", [{"status": "INCOMPLETE_DIAGNOSTIC"}, {"file_sha256": "4" * 64}, {"recipe_version": "0"}, {"tool_code_sha256": "5" * 64}, {"parameters_sha256": "x"}])
def test_must_fail__parameters_that_are_incomplete_or_not_the_ones_consumed_are_never_ready(w, pb):
    probe = w.operation(name="probe")
    base = json.loads(probe["evidence"].read_text("utf-8"))["parameter_binding"]
    base.update(pb)
    op = w.operation(evidence_over={"parameter_binding": base})
    cov = w.coverage(op["csha"], name="cov2")
    w.gary(op["csha"], w.bindings(op, cov))
    # a different parameter file hash than the evidence cites is also covered by {'file_sha256'}; every variant must leave the newest candidate not ready
    assert all(c["state"] != "BASELINE_READY" for c in state(w)["candidates"] if c["operation_id"] == op["oid"])


# ------------------------------------------------------------------------------------------------ must-fail: the visual verdict
@pytest.mark.parametrize("how", ["actor", "reported", "other_candidate", "no_bindings", "foreign_source", "foreign_evidence", "foreign_operation", "foreign_lineage"])
def test_must_fail__only_a_verified_console_verdict_with_live_bindings_establishes_a_visual_pass(w, how):
    op = w.operation()
    cov = w.coverage(op["csha"])
    b = w.bindings(op, cov)
    if how == "actor":
        w.gary(op["csha"], b, actor="lead")
    elif how == "reported":
        w.gary(op["csha"], b, status="REPORTED")
    elif how == "other_candidate":
        w.gary("e" * 64, b)
    elif how == "no_bindings":
        w.gary(op["csha"], None)
    else:
        key = {"foreign_source": "source_sha256", "foreign_evidence": "evidence_sha256", "foreign_operation": "operation_id", "foreign_lineage": "lineage"}[how]
        w.gary(op["csha"], {**b, key: "f" * 64 if key.endswith("sha256") else "other"})
    assert state(w)["state"] in ("VERIFIED_PENDING_VISUAL", "STALE"), how
    assert state(w)["state"] != "BASELINE_READY"


def test_must_fail__a_changed_or_incomplete_or_foreign_coverage_manifest_voids_the_approval(w):
    op, cov = ready_world(w)
    assert state(w)["state"] == "BASELINE_READY"
    next(cov.parent.glob("001.png")).write_bytes(b"not the capture")             # a capture no longer hashes
    assert state(w)["state"] == "STALE"
    other = w.coverage(op["csha"], name="cov-missing", drop=("clay", "head_face", "source"))
    w.gary(op["csha"], w.bindings(op, other))
    st = state(w)
    assert st["state"] == "STALE" and "coverage is incomplete" in st["reason"]
    foreign = w.coverage("a" * 64, name="cov-foreign")                            # captured for another candidate
    w.gary(op["csha"], w.bindings(op, foreign))
    st = state(w)
    assert st["state"] == "STALE" and "different candidate" in st["reason"]
    srcforeign = w.coverage(op["csha"], name="cov-src", source="b" * 64)
    w.gary(op["csha"], w.bindings(op, srcforeign))
    assert "different source" in state(w)["reason"]


def test_the_ceremony_refuses_without_a_complete_coverage_manifest(w):
    op = w.operation()
    bad = w.coverage(op["csha"], drop=("textured", "chest_and_zipper", "carrier"))
    with pytest.raises(CBL.BaselineRefused, match="coverage"):
        CBL.record_visual_verdict(w.root, PRODUCT, op["cand"], bad, interactive=True, stdin=Tty("APPROVE_VISUAL abc123\n"), stdout=Tty(), challenge="abc123", **CONSOLE)


# ------------------------------------------------------------------------------------------------ the explicit stage policy
@pytest.mark.parametrize("stage", ["relay_eye_author", "relay_hand_author", "relay_rig", "relay_export", "relay_scene_assembly", "unity_pose_replay", "lord_z_arm_assemble", "skin_export", "mesh_export"])
def test_known_downstream_stages_require_the_baseline(stage):
    assert CBL.stage_requires_baseline(stage, REPO)


@pytest.mark.parametrize("stage", ["relay_rig_preview", "preview_rig", "relay_rig_diagnostic", "census_rig", "carrier_rig", "relay_rig_probe", "relay_eye_author_baseline", "baseline_export", "carrier_unity_probe",
                                   "relay_rig2", "brand_new_stage", "", None, "  ", "phase4_diagnostic_view ", "PHASE4_DIAGNOSTIC_VIEW"])
def test_must_fail__a_renamed_unlisted_or_exemption_colliding_stage_cannot_bypass_the_gate(stage):
    assert CBL.stage_requires_baseline(stage, REPO), stage


def test_only_exact_registered_diagnostic_intake_and_carrier_stages_are_exempt():
    for stage in ("phase4_diagnostic_view", "relay_source_import", "ingest_base", CBL.REGISTERED_STAGE, "qa_body_audit"):
        assert not CBL.stage_requires_baseline(stage, REPO), stage


def test_an_unreadable_stage_policy_fails_closed(tmp_path):
    assert CBL.stage_requires_baseline("phase4_diagnostic_view", tmp_path)
    (tmp_path / "contracts").mkdir()
    (tmp_path / "contracts/carrier-baseline-stage-policy.json").write_text("{not json", "utf-8")
    assert CBL.stage_requires_baseline("phase4_diagnostic_view", tmp_path)
    assert "cannot be read" in CBL.stage_policy(tmp_path)["problem"]


def test_every_launcher_stage_is_classified_and_no_authoring_stage_is_exempt():
    from tools import lb_qa
    doc = json.loads((REPO / CBL.STAGE_POLICY).read_text("utf-8"))
    listed = set(doc["read_only_diagnostic"]["stages"]) | set(doc["source_intake"]["stages"]) | set(doc["requires_baseline_listed"]["stages"])
    stages = {f.stem for d in lb_qa.STAGE_DIRS for f in Path(d).glob("*.py") if f.stem != "__init__"}
    assert not stages - listed, f"unclassified launcher stages (they fail closed, but classify them): {sorted(stages - listed)[:10]}"
    exempt = set(doc["read_only_diagnostic"]["stages"]) | set(doc["source_intake"]["stages"])
    assert not exempt & set(doc["requires_baseline_listed"]["stages"])
    import re
    assert not [s for s in exempt if re.search(r"(rig|export|unity|weights?_|author|build|bake|retopo|attach|assemble|integrate|prepare|repair)", s) and not s.endswith(("_probe", "_census", "_board", "_render", "_view"))]


def test_the_launcher_gate_uses_the_exact_policy_and_blocks_a_renamed_stage():
    src = (REPO / "tools/lb_qa.py").read_text("utf-8")
    assert "_CB.stage_requires_baseline(stage, repo_root)" in src and "_CB.authorize_stage(" in src and "STAGE_PATTERN" not in (REPO / "factory/avatar/carrier_baseline.py").read_text("utf-8")
