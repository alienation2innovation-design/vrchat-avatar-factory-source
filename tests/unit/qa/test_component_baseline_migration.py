"""The COMPONENT-authority compatibility path of the universal baseline gate, as a TWO-STATE design (a legacy component-built avatar such as Lord Z has no single whole-character source):

  REPAIR_BASE_READY  exact candidate + live component authority + known-defect inventory + frozen regions + scoped repair plan.  Authorizes ONLY the declared corrective Blender writers (and diagnostic previews).  Never Unity, export,
                     certification, human testing, promotion or publication.  A constrained repair state: not an exemption, not a visual PASS.
  BASELINE_READY     verified final candidate + a complete attribution table + complete matched coverage + Gary's bound console verdict.

Same trusted-operation ledger, fail closed, REAL registry empty.  Scratch repository on the test_face_records_live scaffold."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import carrier_baseline as CBL
from factory.avatar import component_baseline as CB
from factory.qa import face_records as FR
from factory.qa import operation_ledger as OL
from tests.unit.qa import test_carrier_baseline_authority as A
from tests.unit.qa import test_face_records_live as T

REPO = Path(__file__).resolve().parents[3]
KIND, REPAIR = CBL.KIND_COMPONENTS, CBL.KIND_REPAIR
BASE = "builds/_work/relay-v1/components"
CAND_BYTES = b"component-built candidate"
SRC_IDS = ["meshy_figure_raw_v1", "meshy_hand_raw_v1", "meshy_body_budget_v1", "meshy_hand_budget_v1"]
BYTES = {sid: f"component source {sid}".encode() for sid in SRC_IDS}
TARGET_BYTES = b"final target image"
sha, write = A.sha, A.write
FROZEN = ["head", "body", "garments", "ornaments"]


def sh(b):
    return hashlib.sha256(b).hexdigest()


def table(csha, info, *, over=None, parts=None):
    """A correct attribution table over 3 objects (1700 faces), recomputed by the checker."""
    s = info["sources"]
    mu = {"material": "M0", "uv": "IDENTITY"}

    def src(pid, region, obj, rng, sid):
        return {"id": pid, "kind": "source", "region": region, "object": obj, "face_ranges": [rng], "face_count": rng[1] - rng[0], "face_digest": sh(pid.encode()), "source_id": sid, "source_sha256": s[sid],
                "source_identity": f"{sid}:{pid}", "material_uv": mu}
    p = parts or [src("p-head", "head", "Body", [0, 300], "meshy_figure_raw_v1"), src("p-body", "body", "Body", [300, 600], "meshy_figure_raw_v1"), src("p-arms", "arms", "Body", [600, 1000], "meshy_figure_raw_v1"),
                  src("p-hands", "hands", "Hands", [0, 400], "meshy_hand_raw_v1"), src("p-garm", "garments", "Garment", [0, 290], "meshy_body_budget_v1"),
                  {"id": "p-orn", "kind": "transition", "region": "ornaments", "object": "Garment", "transition_id": "orn", "face_ranges": [[290, 300]], "face_count": 10, "face_digest": sh(b"orn"), "material_uv": mu}]
    t = {"schema": CB.ATTRIBUTION_SCHEMA, "candidate_sha256": csha, "objects": [{"name": "Body", "faces": 1000}, {"name": "Hands", "faces": 400}, {"name": "Garment", "faces": 300}], "total_faces": 1700,
         "partitions": p, "overlaps": 0, "unattributed_faces": 0, "union_faces": 1700}
    t.update(over or {})
    return t


class CWorld(A.World):
    def project(self, mutate=None):
        doc = json.loads((REPO / "avatar-projects/relay/PROJECT.json").read_text("utf-8"))
        doc["writers"].pop("relay-source-import-body")                                                     # NO single whole-character source writer
        for s in doc["sources"]:
            if s["id"] in SRC_IDS:
                path = f"builds/_work/comp/{s['id']}.glb"
                write(self.root, path, BYTES[s["id"]])
                s["path"], s["sha256"] = path, sh(BYTES[s["id"]])
        write(self.root, "assets/reference/relay/final.png", TARGET_BYTES)
        doc["sources"].append({"id": "final_target", "kind": "2d", "path": "assets/reference/relay/final.png", "sha256": sh(TARGET_BYTES), "authority": "scratch", "applicable_regions": ["whole-character"], "objects": {}})
        doc["targets"] = ["final_target"]
        write(self.root, "assets/reference/relay/decoy.png", b"decoy target")
        doc["sources"].append({"id": "decoy_target", "kind": "2d", "path": "assets/reference/relay/decoy.png", "sha256": sh(b"decoy target"), "authority": "scratch", "applicable_regions": ["whole-character"], "objects": {}})
        self.contract()
        doc["source_approval"]["source_ids"] = list(SRC_IDS)
        if mutate:
            mutate(doc)
        write(self.root, "avatar-projects/relay/PROJECT.json", json.dumps(doc))

    def contract(self, **over):
        """The canonical rank-one target contract (contracts/reference/<product>-final-target.json)."""
        doc = {"schema": "scratch", "avatar_id": "relay", "lineage_id": "relay-v1", "hierarchy": [{"rank": 1, "sha256": sh(TARGET_BYTES), "path": "assets/reference/relay/final.png"},
                                                                                              {"rank": 2, "sha256": sh(b"decoy target"), "path": "assets/reference/relay/decoy.png"}]}
        doc.update(over)
        write(self.root, "contracts/reference/relay-final-target.json", json.dumps(doc))

    def authority(self, name, csha, over=None):
        chain = write(self.root, f"{BASE}/{name}/chain-evidence.json", json.dumps({"supporting": True}))
        doc = {"schema": CB.COMPONENT_SCHEMA, "product": "relay", "lineage": "relay-v1", "candidate_sha256": csha, "construction_sources": list(SRC_IDS), "appearance_target": "final_target",
               "chain_evidence": [{"path": f"{BASE}/{name}/chain-evidence.json", "sha256": sha(chain)}],
               "transitions": [{"id": "orn", "region": "ornaments", "object": "Garment", "max_faces": 40}],
               "regions": {"head": {"source": "meshy_figure_raw_v1"}, "body": {"source": "meshy_figure_raw_v1"}, "arms": {"source": "meshy_figure_raw_v1"}, "hands": {"source": "meshy_hand_raw_v1"},
                           "garments": {"source": "meshy_body_budget_v1"}, "ornaments": {"transition": "orn"}}}
        doc.update(over or {})
        return write(self.root, f"{BASE}/{name}/authority.json", json.dumps(doc))

    def info(self, auth, csha):
        info, problems = CB.authority_check(self.root, "relay", {"product": "relay", "lineage": "relay-v1"}, {"path": auth.relative_to(self.root).as_posix(), "sha256": sha(auth)}, csha)
        return info if not problems else None

    def operation(self, name="op", *, kind=KIND, evidence_over=None, auth_over=None, mode="ledger", table_over=None, parts=None, no_table=False, plan_over=None, version="1"):
        self.n += 1
        oid = f"op-comp-{self.n}"
        cand = write(self.root, f"{BASE}/{name}/candidate.glb", CAND_BYTES)
        csha = sha(cand)
        auth = self.authority(name, csha, auth_over)
        info = self.info(auth, csha)
        tool = FR.registered_tools(self.root, kind)[0]
        code = OL.code_sha(self.root, tool)
        inputs = [T._item(self.root, "candidate", cand), T._item(self.root, "authority", auth)]
        ev = {"ok": True, "candidate_sha256": csha, "authority_sha256": sha(auth), "recipe_version": version, "tool_code_sha256": code, "preflight": {"violated": []}}
        if kind == KIND:
            ev["schema"] = CBL.COMPONENT_EVIDENCE_SCHEMA
        else:
            plan = {"schema": CB.REPAIR_PLAN_SCHEMA, "candidate_sha256": csha, "authority_sha256": sha(auth), "writers": ["lord_z_wrist_correction"], "repair_regions": ["hands", "arms"],
                    "frozen_regions": list(FROZEN), "defects": [{"id": "d1", "kind": "broken_wrist_seam", "region": "hands", "status": "OPEN"}, {"id": "d2", "kind": "inner_elbow_self_intersection", "region": "arms", "status": "OPEN"}]}
            if info and info.get("motif_authority_sha256"):          # a project with an appearance policy: every repair plan binds the motif authority and forbids leaf preservation
                plan["appearance"] = {"motif_authority_sha256": info["motif_authority_sha256"], "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS", "preserved_appearance": []}
            plan.update(plan_over or {})
            pp = write(self.root, f"{BASE}/{name}/repair-plan.json", json.dumps(plan))
            inputs.append(T._item(self.root, "repair_plan", pp))
            ev.update({"schema": CBL.REPAIR_EVIDENCE_SCHEMA, "repair_plan_sha256": sha(pp), "frozen_region_digests": {r: sh(r.encode()) for r in FROZEN}})
        if not no_table and info is not None:
            ev["attribution"] = table(csha, info, over=table_over, parts=parts)
        ev.update(evidence_over or {})
        evp = write(self.root, f"{BASE}/{name}/verify.json", json.dumps(ev))
        T._complete(self.root, kind, inputs=inputs, outputs=[T._item(self.root, "evidence", evp)], parameters={}, name=f"{name}.op.json", operation_id=oid, mode=mode, version=version)
        return {"oid": oid, "cand": cand, "csha": csha, "auth": auth, "evidence": evp, "info": info}

    def ccoverage(self, op, name="cov", *, over=None, drop=None):
        viewer = self.coverage(op["csha"], name=name, drop=drop)
        info = op["info"]
        doc = {"schema": CB.COVERAGE_SCHEMA, "candidate_sha256": op["csha"], "authority_sha256": info["authority_sha256"], "component_sources_digest": info["component_sources_digest"],
               "appearance_target_sha256": info["appearance_target_sha256"], "reference_contract_sha256": info["reference_contract_sha256"], "motif_authority_sha256": info["motif_authority_sha256"], "captures": {"path": viewer.relative_to(self.root).as_posix(), "sha256": sha(viewer)}}
        doc.update(over or {})
        return write(self.root, f"{BASE}/{name}/coverage.json", json.dumps(doc))

    def cbindings(self, op, cov, **over):
        i = op["info"]
        b = {"candidate_sha256": op["csha"], "evidence_sha256": sha(op["evidence"]), "lineage": "relay-v1", "operation_id": op["oid"], "authority_sha256": i["authority_sha256"],
             "component_sources_digest": i["component_sources_digest"], "appearance_target_sha256": i["appearance_target_sha256"], "reference_contract_sha256": i["reference_contract_sha256"], "motif_authority_sha256": i["motif_authority_sha256"],
             "coverage_manifest_path": cov.relative_to(self.root).as_posix(), "coverage_manifest_sha256": sha(cov)}
        b.update(over)
        return b


@pytest.fixture
def w(tmp_path, monkeypatch):
    for kind, stage in ((KIND, "component_baseline_verify"), (REPAIR, "component_repair_base_inspect")):
        monkeypatch.setitem(T.TOOL_FILES, kind, f"scaffold_tools/{kind}.py")
        monkeypatch.setitem(T.STAGES, kind, stage)
    root = T.build_repo(tmp_path, monkeypatch)
    write(root, "contracts/carrier-baseline-stage-policy.json", (REPO / "contracts/carrier-baseline-stage-policy.json").read_text("utf-8"))
    world = CWorld(root)
    world.project()
    return world


def rjob(w, op, **over):
    """The repair job contract: the primary candidate declared by role, plus auxiliary sources only as the plan binds them."""
    job = {"repair": {"primary_candidate": {"path": op["cand"].relative_to(w.root).as_posix(), "sha256": op["csha"]}, "auxiliary": []}, "evidence": {"sha256": op["csha"]}}
    job.update(over)
    return job


def st(w):
    return CBL.status(w.root, "relay")


def ready(w, **kw):
    op = w.operation(**kw)
    cov = w.ccoverage(op)
    w.gary(op["csha"], w.cbindings(op, cov))
    return op, cov


# ------------------------------------------------------------------------------------------------ BASELINE_READY (the final state)
def test_a_component_built_avatar_with_no_single_source_reaches_ready_only_through_the_ledger_the_authority_the_table_and_a_bound_verdict(w):
    assert st(w)["state"] == "REQUIRED_MISSING"
    with pytest.raises(CBL.BaselineRefused):
        CBL.resolve_approved_source(w.root, "relay")                                       # no single whole-character source: the carrier path correctly cannot apply
    op = w.operation()
    assert st(w)["state"] == "VERIFIED_PENDING_VISUAL", st(w).get("reason")
    cov = w.ccoverage(op)
    out = CBL.record_visual_verdict(w.root, "relay", op["cand"], cov, interactive=True, stdin=A.Tty("APPROVE_VISUAL abc123\n"), stdout=A.Tty(), challenge="abc123", **A.CONSOLE)
    assert out["resolution"] == "VERIFIED_APPROVAL"
    assert CBL.require_baseline(w.root, "relay", where="relay_rig")["state"] == "BASELINE_READY"


def test_must_fail__a_handwritten_authority_without_a_canonical_operation_and_the_empty_real_registry(w):
    op = w.operation(mode="no_ledger")
    w.gary(op["csha"], w.cbindings(op, w.ccoverage(op)))
    assert st(w)["state"] == "REQUIRED_MISSING"
    assert json.loads((REPO / "contracts/assembly/trusted-operations.json").read_text("utf-8"))["tools"] == []
    assert CBL.status(REPO, "lord-z")["state"] == "REQUIRED_MISSING"


def test_must_fail__an_unregistered_tool_voids_a_ready_component_baseline(w):
    ready(w)
    assert st(w)["state"] == "BASELINE_READY"
    T.write_registry(w.root, tools=[])
    assert st(w)["state"] == "UNVERIFIED_OPERATION"


# ------------------------------------------------------------------------------------------------ REPAIR_BASE_READY (the constrained repair state)
def test_must_fail__repairing_a_known_defective_legacy_candidate_is_not_a_baseline(w):
    op = w.operation(kind=REPAIR)
    s = st(w)
    assert s["state"] == "REPAIR_BASE_READY", s.get("reason")
    with pytest.raises(CBL.BaselineRefused):
        CBL.require_baseline(w.root, "relay", where="relay_rig")
    assert CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=rjob(w, op))["authority"] == "REPAIR_BASE_READY"
    assert st(w)["state"] != "BASELINE_READY"
    w.gary(op["csha"], w.cbindings(op, w.ccoverage(op)))                             # a verdict cannot upgrade a repair base: it is not a verified final candidate
    assert st(w)["state"] != "BASELINE_READY"


@pytest.mark.parametrize("stage", ["relay_export", "unity_pose_replay", "relay_scene_assembly", "mesh_export", "skin_export", "lord_z_arm_assemble", "certify_avatar", "human_test", "publish_avatar",
                                   "unlisted_new_stage", "lord_z_wrist_correction "])
def test_must_fail__a_repair_base_never_authorizes_unity_export_certification_human_test_or_an_unlisted_stage(w, stage):
    op = w.operation(kind=REPAIR)
    with pytest.raises(CBL.BaselineRefused):
        CBL.authorize_stage(w.root, "relay", stage, job=rjob(w, op))


def test_must_fail__a_repair_writer_needs_the_plans_exact_candidate_and_a_listed_writer(w):
    op = w.operation(kind=REPAIR)
    with pytest.raises(CBL.BaselineRefused, match="declares primary candidate sha256"):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=rjob(w, {**op, "csha": "a" * 64}))            # another candidate
    with pytest.raises(CBL.BaselineRefused, match="live REPAIR_BASE_READY plans name writer"):
        CBL.authorize_stage(w.root, "relay", "lord_z_weight_region_repair", job=rjob(w, op))       # a registered repair writer the plan did not name
    with pytest.raises(CBL.BaselineRefused):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job={})


@pytest.mark.parametrize("over,why", [({"writers": ["relay_export"]}, "not registered corrective repair writers"), ({"writers": []}, "no exact corrective writers"),
                                       ({"frozen_regions": ["head"]}, "partition the required regions"), ({"repair_regions": []}, "partition the required regions"),
                                       ({"defects": []}, "known-defect inventory"), ({"defects": [{"id": "x", "kind": "k", "region": "head", "status": "OPEN"}]}, "outside the declared repair regions"),
                                       ({"candidate_sha256": "e" * 64}, "not bound to this candidate"), ({"writers": "lord_z_wrist_correction"}, "no exact corrective writers"),
                                       ({"defects": "none"}, "known-defect inventory")])
def test_must_fail__a_repair_plan_without_exact_writers_inventory_or_frozen_regions_is_not_a_repair_base(w, over, why):
    w.operation(kind=REPAIR, plan_over=over)
    s = st(w)
    assert s["state"] != "REPAIR_BASE_READY" and why in s["reason"], s


def test_must_fail__a_repair_base_whose_evidence_lacks_the_frozen_region_digests_is_nothing(w):
    w.operation(kind=REPAIR, evidence_over={"frozen_region_digests": {"head": "0" * 64}})
    assert st(w)["state"] != "REPAIR_BASE_READY"


# ------------------------------------------------------------------------------------------------ the derived component set and approvals
def test_must_fail__an_authority_that_omits_a_required_component_source_refuses(w):
    w.operation(auth_over={"construction_sources": ["meshy_figure_raw_v1", "meshy_body_budget_v1", "meshy_hand_budget_v1"]})      # omits the required hand source
    s = st(w)
    assert s["state"] in ("STALE", "UNVERIFIED_OPERATION") and "omits required component sources" in s["reason"], s


def test_must_fail__a_project_source_without_applicable_source_approval_refuses(w):
    w.operation()
    w.project(lambda d: d["source_approval"].update({"source_ids": [x for x in SRC_IDS if x != "meshy_hand_raw_v1"]}))
    s = st(w)
    assert s["state"] == "STALE" and "source_approval" in s["reason"], s


def test_the_required_set_is_derived_from_the_project_not_the_manifest(w):
    project = json.loads((w.root / "avatar-projects/relay/PROJECT.json").read_text("utf-8"))
    assert {"meshy_figure_raw_v1", "meshy_hand_raw_v1"} <= CB.required_source_ids(project)
    assert "final_target" not in CB.required_source_ids(project)                         # a 2D target is not a construction source


@pytest.mark.parametrize("regions", [{"head": {"source": "meshy_figure_raw_v1"}},
                                      {"head": {"source": "meshy_figure_raw_v1"}, "body": {"source": "meshy_figure_raw_v1"}, "arms": {"source": "meshy_figure_raw_v1"},
                                       "hands": {"source": "meshy_hand_raw_v1"}, "garments": {"source": "meshy_body_budget_v1"}},       # no ornament authority
                                      {"head": {"source": "meshy_figure_raw_v1"}, "body": {"source": "nope"}, "arms": {"source": "meshy_figure_raw_v1"},
                                       "hands": {"source": "meshy_hand_raw_v1"}, "garments": {"source": "meshy_body_budget_v1"}, "ornaments": {"transition": "orn"}},
                                      {"head": {"source": "meshy_figure_raw_v1"}, "body": {"source": "meshy_figure_raw_v1"}, "arms": {"source": "meshy_figure_raw_v1"},
                                       "hands": {"transition": "ghost"}, "garments": {"source": "meshy_body_budget_v1"}, "ornaments": {"transition": "orn"}}])
def test_must_fail__a_missing_head_body_hand_garment_ornament_or_transition_authority_refuses(w, regions):
    w.operation(auth_over={"regions": regions})
    s = st(w)
    assert s["state"] in ("STALE", "UNVERIFIED_OPERATION") and "region" in s["reason"], s


@pytest.mark.parametrize("auth_over", [{"construction_sources": "meshy_figure_raw_v1"}, {"construction_sources": [1, 2]}, {"chain_evidence": "x"}, {"chain_evidence": [1, {"path": 3}]},
                                        {"chain_evidence": [{"path": "missing.json", "sha256": "0" * 64}]}, {"regions": ["head"]}, {"transitions": "orn"}, {"transitions": [{"id": "orn"}]},
                                        {"candidate_sha256": 5}, {"appearance_target": None}, {"schema": "af-component-baseline-authority/1"}])
def test_must_fail__malformed_authority_and_chain_evidence_fail_closed_without_crashing(w, auth_over):
    w.operation(auth_over=auth_over)
    s = st(w)
    assert s["state"] in ("STALE", "UNVERIFIED_OPERATION") and s["state"] != "BASELINE_READY", s


def test_the_authority_names_the_rank_one_target(w):
    w.operation(auth_over={"appearance_target": "meshy_figure_raw_v1"})
    assert "rank-1 target" in st(w)["reason"]


# ------------------------------------------------------------------------------------------------ the attribution table is recomputed, never trusted
def info_for(w):
    op = w.operation()
    return op, op["info"]


def test_a_correct_attribution_table_has_no_problems(w):
    op, info = info_for(w)
    assert CB.attribution_problems(table(op["csha"], info), info, op["csha"]) == []


@pytest.mark.parametrize("how,why", [("overlap", "more than one partition"), ("gap", "appear in no partition"), ("duplicate_id", "duplicated"), ("scalar_lie", "differs from the recomputation"),
                                      ("wrong_count", "claims"), ("unknown_source", "not a live authority source"), ("stale_source_hash", "current hash"), ("wrong_region_source", "authority maps it"),
                                      ("unbounded_transition", "above its declared bound"), ("too_much_transition", "above the declared bound"), ("undeclared_transition", "not declared"),
                                      ("no_identity", "source face/region identity"), ("no_material_uv", "material/UV identity"), ("bad_range", "malformed face ranges"), ("no_digest", "face digest"),
                                      ("other_candidate", "different candidate bytes"), ("missing_region", "no partition covers")])
def test_must_fail__overlapping_missing_duplicate_or_unbounded_attribution_is_refused(w, how, why):
    op, info = info_for(w)
    t = table(op["csha"], info)
    P = t["partitions"]
    if how == "overlap":
        P[1]["face_ranges"], P[1]["face_count"] = [[250, 600]], 350
        t["overlaps"] = 50
    elif how == "gap":
        P[2]["face_ranges"], P[2]["face_count"] = [[600, 900]], 300
    elif how == "duplicate_id":
        P[1]["id"] = P[0]["id"]
    elif how == "scalar_lie":
        P[2]["face_ranges"], P[2]["face_count"] = [[600, 900]], 300                    # 100 faces are in no partition...
        t["unattributed_faces"], t["union_faces"] = 0, 1700                           # ...but the scalar claims zero
    elif how == "wrong_count":
        P[0]["face_count"] = 299
    elif how == "unknown_source":
        P[0]["source_id"] = "invented_source"
    elif how == "stale_source_hash":
        P[0]["source_sha256"] = "0" * 64
    elif how == "wrong_region_source":
        P[3]["source_id"], P[3]["source_sha256"] = "meshy_figure_raw_v1", info["sources"]["meshy_figure_raw_v1"]
    elif how == "unbounded_transition":
        P[5]["face_ranges"], P[5]["face_count"] = [[250, 300]], 50
        P[4]["face_ranges"], P[4]["face_count"] = [[0, 250]], 250
    elif how == "too_much_transition":
        info = {**info, "transitions": {"orn": {**info["transitions"]["orn"], "max_faces": 10_000}}}
        P[5]["face_ranges"], P[5]["face_count"] = [[0, 300]], 300
        P[4]["face_ranges"], P[4]["face_count"] = [[0, 10]], 10
    elif how == "undeclared_transition":
        P[5]["transition_id"] = "anything"
    elif how == "no_identity":
        P[0]["source_identity"] = ""
    elif how == "no_material_uv":
        P[0]["material_uv"] = {"material": "M0"}
    elif how == "bad_range":
        P[0]["face_ranges"] = [[500, 5000]]
    elif how == "no_digest":
        P[0]["face_digest"] = "x"
    elif how == "other_candidate":
        t["candidate_sha256"] = "d" * 64
    elif how == "missing_region":
        t["partitions"] = [p for p in P if p["region"] != "ornaments"]
        t["unattributed_faces"], t["union_faces"] = 10, 1690
    got = CB.attribution_problems(t, info, op["csha"])
    assert got and any(why in g for g in got), (how, got)


def test_must_fail__scalar_zero_without_an_attribution_table_is_refused(w):
    w.operation(no_table=True, evidence_over={"unattributed_faces": 0})
    s = st(w)
    assert s["state"] == "STALE" and "no attribution table" in s["reason"]


def test_must_fail__an_operation_whose_written_table_overlaps_is_never_ready(w):
    op = w.operation()
    info = op["info"]
    t = table(op["csha"], info)
    t["partitions"][1]["face_ranges"], t["partitions"][1]["face_count"] = [[250, 600]], 350
    w.operation(name="op-bad", parts=t["partitions"], table_over={"overlaps": 50})
    bad = [c for c in st(w).get("candidates", []) if c["operation_id"] != op["oid"]]
    assert st(w)["state"] == "AMBIGUOUS" or any(c["state"] == "STALE" for c in bad)


# ------------------------------------------------------------------------------------------------ coverage has its own authority fields
@pytest.mark.parametrize("over", [{"authority_sha256": "1" * 64}, {"component_sources_digest": "2" * 64}, {"appearance_target_sha256": "3" * 64}, {"candidate_sha256": "4" * 64}])
def test_must_fail__component_coverage_bound_to_other_authority_fields_is_refused(w, over):
    op = w.operation()
    cov = w.ccoverage(op, over=over)
    w.gary(op["csha"], w.cbindings(op, cov))
    s = st(w)
    assert s["state"] == "STALE" and "is not the live" in s["reason"], s


def test_must_fail__component_coverage_using_a_fake_source_sha256_is_refused(w):
    op = w.operation()
    viewer = w.coverage(op["csha"], name="legacy", source="b" * 64)                   # carrier-style evidence: only source_sha256 / carrier_sha256
    cov = write(w.root, f"{BASE}/legacy/cov.json", json.dumps({"source_sha256": "b" * 64, "carrier_sha256": op["csha"]}))
    w.gary(op["csha"], w.cbindings(op, cov))
    s = st(w)
    assert s["state"] == "STALE" and "af-component-coverage/1" in s["reason"], s
    cov2 = write(w.root, f"{BASE}/legacy/cov2.json", json.dumps({"schema": CB.COVERAGE_SCHEMA, "source_sha256": op["info"]["component_sources_digest"], "candidate_sha256": op["csha"],
                                                              "captures": {"path": viewer.relative_to(w.root).as_posix(), "sha256": sha(viewer)}}))
    w.gary(op["csha"], w.cbindings(op, cov2))
    assert st(w)["state"] == "STALE"                                                  # a digest stuffed into source_sha256 is not the authority fields


def test_must_fail__incomplete_or_foreign_captures_void_the_component_approval(w):
    op, cov = ready(w)
    assert st(w)["state"] == "BASELINE_READY"
    incomplete = w.ccoverage(op, name="cov-inc", drop=("clay", "head_face", "source"))
    w.gary(op["csha"], w.cbindings(op, incomplete))
    s = st(w)
    assert s["state"] == "STALE" and "coverage is incomplete" in s["reason"]
    foreign = w.coverage("a" * 64, name="cov-foreign")
    covf = write(w.root, f"{BASE}/cov-foreign/coverage.json", json.dumps({"schema": CB.COVERAGE_SCHEMA, "candidate_sha256": op["csha"], "authority_sha256": op["info"]["authority_sha256"],
                                                                         "component_sources_digest": op["info"]["component_sources_digest"], "appearance_target_sha256": op["info"]["appearance_target_sha256"], "reference_contract_sha256": op["info"]["reference_contract_sha256"],
                                                                         "captures": {"path": foreign.relative_to(w.root).as_posix(), "sha256": sha(foreign)}}))
    w.gary(op["csha"], w.cbindings(op, covf))
    assert "different candidate bytes" in st(w)["reason"]


# ------------------------------------------------------------------------------------------------ ambiguity
def test_must_fail__two_live_operations_for_one_candidate_with_different_authority_are_ambiguous(w):
    a = w.operation(name="opA")
    b = w.operation(name="opB", auth_over={"chain_evidence": []})                    # same candidate bytes, different authority manifest
    assert a["csha"] == b["csha"] and a["info"]["authority_sha256"] != b["info"]["authority_sha256"]
    s = st(w)
    assert s["state"] == "AMBIGUOUS" and "refuses to select one" in s["reason"]
    with pytest.raises(CBL.BaselineRefused, match="live operations|refusing to select one"):
        CBL.record_visual_verdict(w.root, "relay", a["cand"], w.ccoverage(a), interactive=True, stdin=A.Tty("APPROVE_VISUAL abc123\n"), stdout=A.Tty(), challenge="abc123", **A.CONSOLE)
    with pytest.raises(CBL.BaselineRefused):
        CBL.require_baseline(w.root, "relay", where="relay_rig")


# ------------------------------------------------------------------------------------------------ the rest of the live joins
def test_must_fail__a_changed_missing_ruled_or_candidate_component_source_voids_the_baseline(w):
    ready(w)
    assert st(w)["state"] == "BASELINE_READY"
    f = w.root / "builds/_work/comp/meshy_hand_raw_v1.glb"
    f.write_bytes(BYTES["meshy_hand_raw_v1"] + b"x")
    assert st(w)["state"] in ("STALE", "UNVERIFIED_OPERATION")
    f.write_bytes(BYTES["meshy_hand_raw_v1"])
    assert st(w)["state"] == "BASELINE_READY"
    T._rule(w.root, sh(BYTES["meshy_figure_raw_v1"]), "SUPERSEDED")
    s = st(w)
    assert s["state"] in ("STALE", "UNVERIFIED_OPERATION") and "SUPERSEDED" in s["reason"]
    (w.root / "avatar-projects/relay/candidate-rulings.json").unlink()
    w.project(lambda d: d.update({"candidates": {"all_known": [sh(BYTES["meshy_hand_raw_v1"])]}}))
    s = st(w)
    assert s["state"] in ("STALE", "UNVERIFIED_OPERATION") and ("recorded candidate" in s["reason"] or "candidate" in s["reason"])


def test_must_fail__a_missing_changed_or_ruled_candidate_voids_the_component_baseline(w):
    op, _ = ready(w)
    op["cand"].write_bytes(CAND_BYTES + b"!")
    assert st(w)["state"] in ("STALE", "UNVERIFIED_OPERATION")
    op["cand"].write_bytes(CAND_BYTES)
    T._rule(w.root, op["csha"], "REJECTED")
    assert st(w)["state"] in ("STALE", "UNVERIFIED_OPERATION")


@pytest.mark.parametrize("over,why", [({"ok": False}, "not ok"), ({"authority_sha256": "1" * 64}, "component authority"), ({"candidate_sha256": "2" * 64}, "component authority"),
                                       ({"schema": "x"}, "af-component-baseline-verification/2"), ({"tool_code_sha256": "3" * 64}, "tool code hash")])
def test_must_fail__evidence_that_is_failing_or_unbound_is_never_ready(w, over, why):
    ready(w, evidence_over=over)
    s = st(w)
    assert s["state"] != "BASELINE_READY" and why in s["reason"], s


@pytest.mark.parametrize("how", ["foreign_digest", "foreign_authority", "foreign_target", "no_bindings", "legacy_conversational_file"])
def test_must_fail__only_a_console_verdict_bound_to_the_live_authority_components_and_target_counts(w, how):
    op = w.operation()
    cov = w.ccoverage(op)
    b = w.cbindings(op, cov)
    if how == "foreign_digest":
        w.gary(op["csha"], {**b, "component_sources_digest": "f" * 64})
    elif how == "foreign_authority":
        w.gary(op["csha"], {**b, "authority_sha256": "f" * 64})
    elif how == "foreign_target":
        w.gary(op["csha"], {**b, "appearance_target_sha256": "f" * 64})
    elif how == "no_bindings":
        w.gary(op["csha"], None)
    else:
        write(w.root, "docs/arm-v4-visual-approval.json", json.dumps({"verdict": "APPROVED", "candidate_sha256": op["csha"], "reviewer": "Gary Barrios"}))
    assert st(w)["state"] in ("VERIFIED_PENDING_VISUAL", "STALE")
    assert st(w)["state"] != "BASELINE_READY"


def test_the_committed_stage_policy_keeps_repair_writers_apart_from_downstream_stages():
    pol = CBL.stage_policy(REPO)
    assert pol["problem"] is None and pol["repair_writers"] and not pol["repair_writers"] & pol["never_repair"] and not pol["repair_writers"] & set(pol["exempt"])
    assert {"relay_export", "unity_pose_replay", "relay_scene_assembly", "mesh_export", "skin_export"} <= pol["never_repair"]
    for stage in pol["never_repair"] | {"certify_avatar", "human_test"}:
        assert CBL.stage_requires_baseline(stage, REPO)
