"""The canonical per-avatar project package (factory/avatar/project.py).

Generic over the canonical id: a second, synthetic avatar resolves through
the same code. Every refusal a launcher relies on has a negative here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import project as P

REPO = Path(__file__).resolve().parents[3]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


ACCEPTANCE = {"correspondence": {
    "meaning": "unsigned nearest-surface distance in millimetres, both directions",
    "candidate_to_source": {"p99_mm": 0.5, "max_mm": 1.0},
    "source_to_candidate": {"p99_mm": 0.8, "max_mm": 2.0},
    "min_face_interior_samples": 20000}}


def _acc(**over):
    doc = json.loads(json.dumps(ACCEPTANCE))
    doc["correspondence"].update(over)
    return doc


def _package(root: Path, pid="kestrel", aliases=("kestrel-old",), writers=None, sources=None):
    src = root / "sources" / "model.blend"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"a 3d source")
    img = root / "sources" / "target.png"
    img.write_bytes(b"a 2d image")
    doc = {
        "schema": P.SCHEMA, "product_id": pid, "aliases": list(aliases),
        "sources": sources if sources is not None else [
            {"id": "mesh", "kind": "3d", "provider": "fixture", "path": "sources/model.blend",
             "sha256": _sha(b"a 3d source"), "authority": "fixture approval",
             "applicable_regions": ["forearms-wrists"], "objects": {"Cuff_Left": {"faces": 10}}},
            {"id": "target", "kind": "2d", "provider": "fixture", "path": "sources/target.png",
             "sha256": _sha(b"a 2d image"), "authority": "fixture target",
             "applicable_regions": ["whole-character"], "objects": {}},
        ],
        "targets": ["target"], "candidates": {"parent": "0" * 64, "refused": [], "rollback": []},
        "writers": writers if writers is not None else {
            "cuff-pilot": {"region": "forearms-wrists", "derivation": "SOURCE_SURFACE_RETOPOLOGY",
                           "status": "SCHEDULABLE", "source_ids": ["mesh"], "objects": ["Cuff_Left"],
                           "acceptance": ACCEPTANCE},
            "old-cuff": {"region": "forearms-wrists", "derivation": "SOURCE_SURFACE_TRANSFER",
                         "status": "REFUSED", "source_ids": ["mesh"], "why": "procedural"},
            "survey": {"region": "forearms-wrists", "derivation": "READ_ONLY", "status": "READ_ONLY"},
            "paint-from-image": {"region": "forearms-wrists", "derivation": "SOURCE_SURFACE_TRANSFER",
                                 "status": "SCHEDULABLE", "source_ids": ["target"], "objects": [],
                                 "acceptance": ACCEPTANCE},
        },
        "open_defects": [],
    }
    path = root / "avatar-projects" / pid / "PROJECT.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


@pytest.fixture
def root(tmp_path):
    _package(tmp_path)
    return tmp_path


def test_the_canonical_id_and_every_alias_resolve_to_one_package(root):
    for token in ("kestrel", "Kestrel", "kestrel-old", "KESTREL OLD"):
        assert P.load_project(root, token)["product_id"] == "kestrel"


def test_an_unknown_token_refuses(root):
    with pytest.raises(P.ProjectError, match="no project package claims"):
        P.load_project(root, "someone-else")


def test_an_alias_two_packages_claim_refuses(root):
    _package(root, pid="harrier", aliases=("kestrel-old",))
    with pytest.raises(P.ProjectError, match="claimed by 2 packages"):
        P.load_project(root, "kestrel-old")


def test_a_required_product_without_a_package_refuses(tmp_path):
    with pytest.raises(P.ProjectError, match="must have a project package"):
        P.load_project(tmp_path, "lord-z")


def test_a_schedulable_writer_returns_its_bound_work(root):
    proj = P.load_project(root, "kestrel")
    w = P.work_request(proj, "cuff-pilot", repo_root=root)
    assert w["derivation"] == "SOURCE_SURFACE_RETOPOLOGY"
    assert w["construction_source"]["sha256"] == _sha(b"a 3d source")
    assert w["construction_source"]["objects"] == ["Cuff_Left"]


def test_an_unregistered_writer_refuses(root):
    proj = P.load_project(root, "kestrel")
    with pytest.raises(P.ProjectError, match="default-deny"):
        P.work_request(proj, "never-registered", repo_root=root)


def test_a_refused_writer_refuses_with_its_reason(root):
    proj = P.load_project(root, "kestrel")
    with pytest.raises(P.ProjectError, match="REFUSED.*procedural"):
        P.work_request(proj, "old-cuff", repo_root=root)


def test_a_stale_source_hash_refuses(root):
    (root / "sources" / "model.blend").write_bytes(b"edited bytes")
    proj = P.load_project(root, "kestrel")
    with pytest.raises(P.ProjectError, match="stale or wrong bytes"):
        P.work_request(proj, "cuff-pilot", repo_root=root)


def test_a_missing_source_refuses(root):
    (root / "sources" / "model.blend").unlink()
    proj = P.load_project(root, "kestrel")
    with pytest.raises(P.ProjectError, match="missing"):
        P.work_request(proj, "cuff-pilot", repo_root=root)


def test_a_2d_image_is_never_a_geometry_source(root):
    proj = P.load_project(root, "kestrel")
    with pytest.raises(P.ProjectError, match="never a geometry source"):
        P.work_request(proj, "paint-from-image", repo_root=root)


def test_the_candidate_is_never_its_own_source(root):
    proj = P.load_project(root, "kestrel")
    with pytest.raises(P.ProjectError, match="own design source"):
        P.work_request(proj, "cuff-pilot", repo_root=root, subject_sha256=_sha(b"a 3d source"))


def test_a_source_object_absent_from_the_record_refuses(root):
    proj = P.load_project(root, "kestrel")
    with pytest.raises(P.ProjectError, match="carries no object"):
        P.work_request(proj, "cuff-pilot", repo_root=root, objects=["Cuff_Right"])


def test_a_read_only_action_binds_no_source(root):
    proj = P.load_project(root, "kestrel")
    w = P.work_request(proj, "survey", repo_root=root)
    assert w["derivation"] == "READ_ONLY" and w["construction_source"] is None


def test_a_refused_writer_without_a_why_is_an_invalid_package(tmp_path):
    _package(tmp_path, writers={"x": {"region": "r", "derivation": "SOURCE_SURFACE_TRANSFER",
                                      "status": "REFUSED", "source_ids": ["mesh"]}})
    with pytest.raises(P.ProjectError, match="without a why"):
        P.load_project(tmp_path, "kestrel")


# --- the real Lord Z package ------------------------------------------

LORD_Z_ALIASES = ("lord-z", "lord-beeruz", "lord-beerus", "lord-zyvrax", "lord-zythrax",
                  "lord-z-v1", "Lord Z", "Lord Zyvrax")


@pytest.mark.parametrize("token", LORD_Z_ALIASES)
def test_every_lord_z_name_resolves_to_the_one_package(token):
    assert P.load_project(REPO, token)["product_id"] == "lord-z"


def test_the_legacy_procedural_cuff_routes_are_unschedulable():
    proj = P.load_project(REPO, "lord-z")
    for action in ("wrist-cuff-rebuild", "wrist-separate-cuff", "wrist-clay-silhouette",
                   "wrist-corrected-candidate", "wrist-silhouette-sweep", "meshy-cuff-transfer"):
        with pytest.raises(P.ProjectError, match="REFUSED|HISTORICAL"):
            P.work_request(proj, action, repo_root=REPO)


def test_the_lord_z_package_records_every_approved_source_with_a_full_hash():
    proj = P.load_project(REPO, "lord-z")
    ids = {s["id"]: s for s in proj["sources"]}
    assert ids["meshy-master-glb"]["sha256"].startswith("54cde75e")
    assert ids["meshy-master-blend"]["sha256"].startswith("7f6fdab0")
    assert ids["meshy-arm-extract-2-2-1"]["sha256"].startswith("3d54e77e")
    assert "MeshyCuff_Left" in ids["meshy-arm-extract-2-2-1"]["objects"]


# --- acceptance: the tolerances AND their meaning are part of the binding -----

def _with_writer_acceptance(root, acceptance, *, drop=False):
    doc = _package(root)
    w = doc["writers"]["cuff-pilot"]
    if drop:
        w.pop("acceptance")
    else:
        w["acceptance"] = acceptance
    path = root / "avatar-projects" / "kestrel" / "PROJECT.json"
    path.write_text(json.dumps(doc), encoding="utf-8")


BAD_ACCEPTANCE = [
    ("missing", None),
    ("not a dict", "0.5 mm"),
    ("empty meaning", _acc(meaning="")),
    ("blank meaning", _acc(meaning="   ")),
    ("no direction", {"correspondence": {k: v for k, v in ACCEPTANCE["correspondence"].items()
                                         if k != "source_to_candidate"}}),
    ("nan p99", _acc(candidate_to_source={"p99_mm": float("nan"), "max_mm": 1.0})),
    ("inf max", _acc(source_to_candidate={"p99_mm": 0.8, "max_mm": float("inf")})),
    ("zero p99", _acc(candidate_to_source={"p99_mm": 0, "max_mm": 1.0})),
    ("negative max", _acc(source_to_candidate={"p99_mm": 0.8, "max_mm": -2.0})),
    ("bool threshold", _acc(candidate_to_source={"p99_mm": True, "max_mm": 1.0})),
    ("string threshold", _acc(candidate_to_source={"p99_mm": "0.5", "max_mm": 1.0})),
    ("p99 above max", _acc(candidate_to_source={"p99_mm": 1.5, "max_mm": 1.0})),
    ("zero interior samples", _acc(min_face_interior_samples=0)),
    ("fractional interior samples", _acc(min_face_interior_samples=2.5)),
    ("bool interior samples", _acc(min_face_interior_samples=True)),
] + [(f"appearance {why}", {**ACCEPTANCE, "appearance": block}) for why, block in (
    ("not a dict", "8 texels"),
    ("empty meaning", {"meaning": "", "uv_offset_texels": 8.0, "max_area_fraction": 0.01}),
    ("no meaning", {"uv_offset_texels": 8.0, "max_area_fraction": 0.01}),
    ("nan offset", {"meaning": "m", "uv_offset_texels": float("nan"), "max_area_fraction": 0.01}),
    ("zero offset", {"meaning": "m", "uv_offset_texels": 0, "max_area_fraction": 0.01}),
    ("bool offset", {"meaning": "m", "uv_offset_texels": True, "max_area_fraction": 0.01}),
    ("no fraction", {"meaning": "m", "uv_offset_texels": 8.0}),
    ("zero fraction", {"meaning": "m", "uv_offset_texels": 8.0, "max_area_fraction": 0}),
    ("fraction over one", {"meaning": "m", "uv_offset_texels": 8.0, "max_area_fraction": 1.5}),
    ("inf fraction", {"meaning": "m", "uv_offset_texels": 8.0,
                      "max_area_fraction": float("inf")}),
)]


@pytest.mark.parametrize("why,acceptance", BAD_ACCEPTANCE, ids=[b[0] for b in BAD_ACCEPTANCE])
def test_a_geometry_writer_with_an_invalid_acceptance_is_an_invalid_package(tmp_path, why,
                                                                           acceptance):
    _with_writer_acceptance(tmp_path, acceptance, drop=acceptance is None)
    with pytest.raises(P.ProjectError, match="acceptance"):
        P.load_project(tmp_path, "kestrel")


def test_work_request_refuses_an_invalid_acceptance_even_unvalidated(root):
    proj = P.load_project(root, "kestrel")
    proj["writers"]["cuff-pilot"]["acceptance"] = _acc(meaning="")
    with pytest.raises(P.ProjectError, match="acceptance"):
        P.work_request(proj, "cuff-pilot", repo_root=root)


def test_an_appearance_block_is_optional_and_valid_when_well_formed():
    assert P.acceptance_problems(ACCEPTANCE) == []
    full = {**ACCEPTANCE, "appearance": {"meaning": "uv displacement", "uv_offset_texels": 8.0,
                                         "max_area_fraction": 1.0}}
    assert P.acceptance_problems(full) == []


def test_a_geometry_writer_returns_its_acceptance(root):
    w = P.work_request(P.load_project(root, "kestrel"), "cuff-pilot", repo_root=root)
    assert w["acceptance"] == ACCEPTANCE


def test_a_read_only_writer_returns_no_acceptance(root):
    w = P.work_request(P.load_project(root, "kestrel"), "survey", repo_root=root)
    assert w["acceptance"] is None


# --- canonical work: ONE normaliser -------------------------------------------

def _work():
    return {"product": "kestrel", "action": "cuff-pilot", "region": "forearms-wrists",
            "derivation": "SOURCE_SURFACE_RETOPOLOGY",
            "construction_source": {
                "id": "mesh", "path": "sources/model.blend", "sha256": "ab" * 32,
                "objects": ["Cuff_Right", "Cuff_Left"],
                "appearance_sources": [
                    {"id": "z-master", "path": "sources/z.blend", "sha256": "cd" * 32},
                    {"id": "a-master", "path": "sources/a.blend", "sha256": "ef" * 32}]},
            "acceptance": json.loads(json.dumps(ACCEPTANCE))}


def test_canonical_work_has_exactly_the_five_work_fields():
    got = P.canonical_work(_work())
    assert sorted(got) == ["acceptance", "appearance_authority", "construction_source", "derivation", "region"]
    assert got["appearance_authority"] is None           # only target-authoring writers bind one
    cs = got["construction_source"]
    assert cs["objects"] == ["Cuff_Left", "Cuff_Right"]
    assert [a["id"] for a in cs["appearance_sources"]] == ["a-master", "z-master"]
    assert all(sorted(a) == ["id", "path", "sha256"] for a in cs["appearance_sources"])


def test_canonical_work_normalises_path_spelling_and_hash_case(tmp_path):
    a = _work()
    b = _work()
    b["construction_source"]["path"] = str(tmp_path / "sources" / "model.blend")
    b["construction_source"]["sha256"] = ("ab" * 32).upper()
    b["construction_source"]["appearance_sources"][0]["path"] = "sources\\z.blend"
    b["construction_source"]["appearance_sources"][0]["extra"] = "ignored"
    b["construction_source"]["objects"].reverse()
    assert P.canonical_work(b, repo_root=tmp_path) == P.canonical_work(a, repo_root=tmp_path)
    assert P.work_digest(b, repo_root=tmp_path) == P.work_digest(a, repo_root=tmp_path)


def test_work_digest_changes_with_every_bound_field():
    base = P.work_digest(_work())
    edits = [
        lambda w: w.update(region="upper-arms-elbows"),
        lambda w: w.update(derivation="SOURCE_SURFACE_TRANSFER"),
        lambda w: w["construction_source"].update(id="other"),
        lambda w: w["construction_source"].update(path="sources/other.blend"),
        lambda w: w["construction_source"].update(sha256="00" * 32),
        lambda w: w["construction_source"].update(objects=["Cuff_Left"]),
        lambda w: w["construction_source"]["appearance_sources"][0].update(path="x.blend"),
        lambda w: w["construction_source"]["appearance_sources"][0].update(sha256="11" * 32),
        lambda w: w["acceptance"]["correspondence"].update(meaning="signed distance"),
        lambda w: w["acceptance"]["correspondence"]["candidate_to_source"].update(p99_mm=0.6),
        lambda w: w.update(acceptance=None),
    ]
    for edit in edits:
        w = _work()
        edit(w)
        assert P.work_digest(w) != base


def test_read_only_work_canonicalises_to_no_source_and_no_acceptance():
    got = P.canonical_work({"region": "whole-character", "derivation": "READ_ONLY",
                            "construction_source": None})
    assert got == {"region": "whole-character", "derivation": "READ_ONLY",
                   "construction_source": None, "acceptance": None, "appearance_authority": None}


# --- the real Lord Z package: the Lead's acceptance, set before measuring -----

def test_the_cuff_source_pilot_binds_the_leads_acceptance():
    proj = P.load_project(REPO, "lord-z")
    corr = proj["writers"]["cuff-source-pilot"]["acceptance"]["correspondence"]
    assert corr["candidate_to_source"] == {"p99_mm": 0.5, "max_mm": 1.0}
    assert corr["source_to_candidate"] == {"p99_mm": 0.8, "max_mm": 2.0}
    assert corr["min_face_interior_samples"] == 20000
    assert "BOTH directions" in corr["meaning"] and "nothing excluded" in corr["meaning"]
    assert "numpy's default linear interpolation" in corr["meaning"]


def test_the_cuff_source_pilot_binds_the_leads_appearance_acceptance():
    w = P.load_project(REPO, "lord-z")["writers"]["cuff-source-pilot"]
    assert w["acceptance"]["appearance"] == {
        "meaning": "UV displacement: at every candidate face-interior sample, the distance "
                   "in texels (of the bound appearance source's base-colour atlas, its larger "
                   "side) between the candidate's own UV and the source's UV at the nearest "
                   "source surface point; the fraction of samples over the threshold is the "
                   "area fraction whose texture is displaced",
        "uv_offset_texels": 8.0, "max_area_fraction": 0.01}
    assert "211058Z" in w["acceptance_provenance"]


def test_every_schedulable_lord_z_geometry_writer_declares_acceptance():
    proj = P.load_project(REPO, "lord-z")
    geometry = [a for a, w in proj["writers"].items()
                if w["status"] == "SCHEDULABLE" and w["derivation"] in P.GEOMETRY_DERIVATIONS]
    assert geometry == ["cuff-source-pilot"]
    for action in geometry:
        assert P.acceptance_problems(proj["writers"][action].get("acceptance")) == [], action


# --- TARGET_AUTHORING (Gary 2026-09-25): the target governs appearance -----

def _authoring(root, **over):
    w = {"region": "forearms-wrists", "derivation": "TARGET_AUTHORING", "status": "SCHEDULABLE",
         "source_ids": ["mesh"], "objects": ["Cuff_Left"], "appearance_authority_id": "target"}
    w.update(over)
    doc = _package(root, writers={"cuff-target": w})
    return P.load_project(root, doc["product_id"])


def test_target_authoring_binds_the_governing_target_by_hash(tmp_path):
    work = P.work_request(_authoring(tmp_path), "cuff-target", repo_root=tmp_path)
    assert work["appearance_authority"]["id"] == "target"
    assert work["appearance_authority"]["sha256"] == _sha(b"a 2d image")
    assert work["acceptance"] is None                      # appearance is judged, not thresholded
    assert P.canonical_work(work)["appearance_authority"]["sha256"] == _sha(b"a 2d image")


def test_target_authoring_without_an_appearance_authority_refuses(tmp_path):
    with pytest.raises(P.ProjectError, match="appearance_authority_id"):
        P.work_request(_authoring(tmp_path, appearance_authority_id=None), "cuff-target", repo_root=tmp_path)


def test_a_3d_model_cannot_be_the_appearance_authority(tmp_path):
    with pytest.raises(P.ProjectError, match="approved 2D reference"):
        P.work_request(_authoring(tmp_path, appearance_authority_id="mesh"), "cuff-target", repo_root=tmp_path)


def test_a_stale_target_refuses(tmp_path):
    proj = _authoring(tmp_path)
    (tmp_path / "sources" / "target.png").write_bytes(b"edited")
    with pytest.raises(P.ProjectError, match="stale or wrong bytes"):
        P.work_request(proj, "cuff-target", repo_root=tmp_path)


def test_a_changed_authority_is_a_work_difference(tmp_path):
    a = P.canonical_work(P.work_request(_authoring(tmp_path), "cuff-target", repo_root=tmp_path))
    b = json.loads(json.dumps(a))
    b["appearance_authority"]["sha256"] = "0" * 64
    assert P.first_difference(a, b) == "appearance_authority"


def _component_package(root, *, role="component", receipt="builds/x/receipt.json", derivation="TARGET_AUTHORING"):
    doc = _package(root)
    comp = root / "sources" / "rejected.blend"
    comp.write_bytes(b"a rejected candidate")
    doc["sources"].append({"id": "rejected", "kind": "3d", "provider": "fixture", "path": "sources/rejected.blend",
                           "sha256": _sha(b"a rejected candidate"), "authority": "REFUSED; material only",
                           "role": role, "candidate_receipt": receipt,
                           "applicable_regions": ["forearms-wrists"], "objects": {"Cuff_Left": {}}})
    doc["candidates"]["all_known"] = [_sha(b"a rejected candidate")]
    w = {"region": "forearms-wrists", "derivation": derivation, "status": "SCHEDULABLE",
         "source_ids": ["rejected"], "objects": ["Cuff_Left"], "appearance_authority_id": "target"}
    if derivation != "TARGET_AUTHORING":
        w["acceptance"] = ACCEPTANCE
    doc["writers"] = {"w": w}
    path = root / "avatar-projects" / "kestrel" / "PROJECT.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return P.load_project(root, "kestrel")


def test_target_authoring_may_consume_a_declared_component_candidate(tmp_path):
    work = P.work_request(_component_package(tmp_path), "w", repo_root=tmp_path)
    assert work["construction_source"]["id"] == "rejected"


@pytest.mark.parametrize("kw", [{"role": None}, {"receipt": ""}, {"derivation": "SOURCE_SURFACE_RETOPOLOGY"}])
def test_a_recorded_candidate_is_never_a_source_otherwise(tmp_path, kw):
    with pytest.raises(P.ProjectError, match="recorded candidate"):
        P.work_request(_component_package(tmp_path, **kw), "w", repo_root=tmp_path)
