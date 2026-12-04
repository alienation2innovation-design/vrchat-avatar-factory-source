"""Shared fixtures for the reference-package layer (factory/avatar/reference_package.py): made-up avatars only.  Imported by the reference-package tests and by the writer-path tests
(preservation gate, finish route) that now need a package before an appearance-altering writer may start."""
import hashlib
import json
import shutil
from pathlib import Path

from factory.avatar import reference_package as RP, region_mechanics as RM

REPO = Path(__file__).resolve().parents[3]
VIEWS = ("front", "back", "outer", "inner")
GARMENT_VIEWS = ("front", "back", "side", "fitted_on_body")
LAYERS = ("rest_appearance", "blender_motion", "unity_transfer", "vrchat_runtime")


def sha_of(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def put(repo, rel, data):
    p = Path(repo) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return {"path": rel, "sha256": sha_of(p)}


def contracts(root):
    for rel in (RP.CONTRACT, RM.CONTRACT):
        (Path(root) / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, Path(root) / rel)


def demonstration_record(repo, pkg, recipe):
    """a complete af-method-demonstration/1 record of `recipe` on the package's own avatar, region and candidate: the RESULT exists as a file, the inspected result images are
    views of a native render of that result (not the package's reference images), and an author and an independent reviewer accepted it"""
    key = "recipe_id" if recipe.get("recipe_id") else "description"
    tag = "%s-%s" % (pkg["product_id"], pkg["region"])
    result = put(repo, "demo/%s-result.blend" % tag, ("result geometry of %s on %s" % (recipe[key], tag)).encode())
    views = [v["view"] for v in pkg["visual_references"]]
    shots = [dict(put(repo, "demo/%s-result-%s.png" % (tag, v), ("render of the result of %s, %s" % (tag, v)).encode()), view=v, role="result") for v in views]
    native = put(repo, "demo/%s-render.json" % tag, {"schema": RP.RENDER_IDENTITY_SCHEMA, "mode": "PRODUCTION_FULL_MATERIAL", "body": {"blend": result["path"], "blend_sha256": result["sha256"]},
                                                     "views": [{"name": s["view"], "file": s["path"], "sha256": s["sha256"]} for s in shots]})
    return {"schema": RP.DEMONSTRATION_SCHEMA, "method": {key: recipe[key]}, "product_id": pkg["product_id"], "region": pkg["region"], "input_sha256": pkg["candidate"]["sha256"],
            "result": {**result, "applied": False},
            "inspected": {"images": shots + [{"path": v["path"], "sha256": v["sha256"], "view": v["view"], "role": "reference"} for v in pkg["visual_references"]],
                          "render_identity": native,
                          "reviews": [{"reviewer": {"id": "author-session", "kind": "author"}, "verdict": "ACCEPTED", "notes": "the surface reads correctly in every view"},
                                      {"reviewer": {"id": "reviewer-session", "kind": "independent"}, "verdict": "ACCEPTED", "notes": "compared with the references; no defect found"}]}}


def bind_demonstration(repo, pkg, mutate=None, index=0, raw=None):
    """(re)write the demonstration record of recipe `index` and bind it by hash; `mutate(record)` edits it first, `raw` writes those bytes instead of a record"""
    recipe = pkg["recipes"][index]
    rel = "evidence/%s-%s-demonstration.json" % (pkg["product_id"], pkg["region"])
    if raw is None:
        doc = demonstration_record(repo, pkg, recipe)
        if mutate:
            mutate(doc)
        raw = json.dumps(doc).encode()
    recipe["evidence"] = put(repo, rel, raw)
    return recipe["evidence"]


def bind_plan(repo, pkg, index=0, mutate=None):
    """bind a COMPLETE qualification plan (PLAN_READY) to recipe `index`: the visible forms it must produce, each supported by the package's own references; its protected
    interfaces and permitted scope; its review criteria; no missing evidence.  The least a region needs before work on it starts (requirement method_plan_ready)."""
    recipe, d = pkg["recipes"][index], pkg["dimensions"]
    recipe.setdefault("method_class", "sculpt_from_references")
    views = [v["view"] for v in pkg["visual_references"]]
    name = {"recipe_id": recipe["recipe_id"]} if recipe.get("recipe_id") else {"description": recipe["description"]}
    doc = {"schema": RP.QUALIFICATION_SCHEMA, "status": RP.PLAN_STATUS, "product_id": pkg["product_id"], "region": pkg["region"], "method": name, "method_class": recipe["method_class"],
           "input": {"candidate_sha256": pkg["candidate"]["sha256"]}, "fits": {"measurement": d["measurements"][0]["name"], "value_mm": d["measurements"][0]["value_mm"]},
           "protected_interfaces": [i["name"] for i in d["interfaces"]], "permitted_scope": {"may_change": list(d["may_change"]), "must_not_change": list(d["protected"])},
           "evidence_kinds": {"surface_geometry": {"in_scope": True, "evidence_required": ["clay views of the target"]},
                              "normal_map_detail": {"in_scope": True, "evidence_required": ["the same views with the normal map on"]},
                              "joint_placement": {"in_scope": False, "why_out_of_scope": "joints are frozen"},
                              "deformation": {"in_scope": False, "why_out_of_scope": "rest form first"}},
           "expected_visible_result": [{"form": "one broad mass", "where": views[0], "supported_by": ["ref-" + views[0]]}],
           "matched_views": {v: ["ref-" + v] for v in views},
           "review_criteria": {"author_review": True, "independent_review": True, "accept_only_if": ["each form can be pointed to"], "reject_if": ["a wrapping ridge", "a featureless tube"]},
           "preservation_checks": ["the candidate still hashes the same", "nothing outside the permitted span moved"], "not_a_repeat_of": {}}
    if mutate:
        mutate(doc)
    recipe["qualification"] = put(repo, "evidence/%s-%s-plan-%d.json" % (pkg["product_id"], pkg["region"], index), doc)
    return recipe["qualification"]


def measured_interface(repo, product, region, name, neighbour, girth_mm, candidate_sha256, stations=None):
    """an interface measured together with its neighbour, the way the checker credits it: a PRIMARY measurement of this product, region, side, interface, neighbour and
    candidate; a section record that summarises it, names it as its primary and declares the frame, with a station on each side of the joint; and every reported value naming
    its station"""
    stations = stations or [(-10.0, girth_mm + 2.0), (0.0, girth_mm), (10.0, girth_mm - 2.0)]
    ident = {"product_id": product, "region": region, "side": next((x for x in ("left", "right") if region.endswith("-" + x)), None), "interface": name, "neighbour_region": neighbour,
             "candidate_sha256": candidate_sha256, "frame": {"origin": "%s joint" % name, "offset_key": "offset_mm", "negative_side": neighbour, "positive_side": region},
             "stations": [{"offset_mm": o, "width_mm": 60.0, "depth_mm": 50.0, "girth_mm": g} for o, g in stations]}
    primary = put(repo, "evidence/%s-%s-%s-measurement.json" % (product, region, name), {"schema": RP.INTERFACE_MEASUREMENT_SCHEMA, **ident})
    ev = put(repo, "evidence/%s-%s-%s-sections.json" % (product, region, name), {"schema": RP.INTERFACE_SECTIONS_SCHEMA, **ident, "primary": primary, "sources": [primary]})
    return {"name": name, "neighbour_region": neighbour, "protected": True, "measured_together_with_neighbour": True,
            "values": {"station_%d" % i: {"offset_mm": o, "girth_mm": g} for i, (o, g) in enumerate(stations)},
            "measured_on_sha256": candidate_sha256, "measured": {"by": "fixture", "evidence": [ev]}}


def good_package(repo, product="avatar-a", region="forearm-left", region_type="limb_segment", views=VIEWS, candidate_sha256=None):
    """a package that is complete for its candidate: every needed view bound, landmarks found on the candidate with evidence, both interfaces measured together with their
    neighbours, a recipe demonstrated by a complete demonstration record, all four mechanics layers, and a proportion check that covers only interfaces measured together"""
    cand = candidate_sha256 or sha_of(Path(repo) / "assets/candidate.blend")
    src = {"product_id": product, "asset_sha256": cand}
    ev = put(repo, "evidence/%s-%s-measure.json" % (product, region), {"measured_on": cand, "region": region})
    pkg = {
        "schema": RP.SCHEMA, "product_id": product, "region": region, "region_type": region_type, "candidate": {"id": "A", "sha256": cand},
        "visual_references": [dict(put(repo, "refs/%s-%s-%s.png" % (product, region, v), ("%s %s %s image" % (product, region, v)).encode()), id="ref-" + v, view=v, pose="neutral",
                                   orientation="upright", source="design sheet", provenance="made for this avatar", permitted_use="design_authority",
                                   neighbouring_interfaces=["elbow", "wrist"]) for v in views],
        "references_3d": [dict(put(repo, "refs/source.glb", b"generated source of this character"), id="source", license="generated for this product",
                               permitted_use="source_of_this_character", may_be_imported_into_candidate=True)],
        "landmarks": [{"name": "widest_girth", "kind": "observed_surface", "status": "MEASURED", "evidence": ev, "uncertainty_mm": 1.0, "source": src},
                      {"name": "ulna_line", "kind": "inferred_internal", "status": "MEASURED", "evidence": ev, "uncertainty_mm": 3.0, "source": src}],
        "dimensions": {"measurements": [{"name": "length", "value_mm": 167.0, "measured_on_sha256": cand}, {"name": "taper_ratio", "value_mm": 0.62, "measured_on_sha256": cand}],
                       "interfaces": [measured_interface(repo, product, region, "elbow", "upper-arm-left" if region == "elbow-left" else "elbow-left", 210.0, cand), measured_interface(repo, product, region, "wrist", "hand-left", 130.0, cand)],
                       "may_change": ["mid_girth"], "protected": ["length"]},
        "recipes": [{"recipe_id": "segment-surface", "status": "demonstrated", "limitations": "rest form only"},
                    {"description": "relax along the bone", "status": "research_suggestion", "limitations": "untested here"}],
        "mechanics_evidence": [dict(ev, layer=layer, note="fixture") for layer in LAYERS],
        "examples": [{"id": "old-target", "kind": "rejected", "by": "Owner", "subject_sha256": "9" * 64, "views": ["front"], "reason": "rope-like", "rulings_path": None}],
        "retained": {"region_mechanics": [region]},
        "proportion_checks": [{"name": "wrist_to_hand", "verdict": "PASS", "covers_interfaces": ["wrist"], "evidence": ev}],
    }
    bind_demonstration(repo, pkg)
    return pkg


def repair_only_package(repo, product, region, candidate_sha256, region_type="garment"):
    """the LEAST a scoped repair needs: this avatar's region, this candidate, one usable visual reference.  No landmarks, dimensions, recipe or mechanics evidence: it does not
    meet target_development or applied_authoring, which is the point of the fixtures that use it."""
    return {"schema": RP.SCHEMA, "product_id": product, "region": region, "region_type": region_type, "candidate": {"id": "A", "sha256": candidate_sha256},
            "visual_references": [dict(put(repo, "refs/%s-%s-front.png" % (product, region), ("%s %s front" % (product, region)).encode()), id="ref-front", view="front",
                                       permitted_use="design_authority")],
            "references_3d": [], "landmarks": [], "dimensions": {"measurements": [], "interfaces": [], "may_change": [], "protected": []}, "recipes": [], "mechanics_evidence": [],
            "examples": [], "proportion_checks": []}


def write_package(repo, pkg, product=None, region=None):
    p = RP.record_path(repo, product or pkg["product_id"], region or pkg["region"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(pkg), encoding="utf-8")
    return p


def install(repo, product, region, candidate_sha256, *, complete=True, region_type="garment"):
    """contracts plus a written package for one region of a made-up avatar; `complete` False writes the repair-only package.  Returns the package path."""
    contracts(repo)
    pkg = (good_package(repo, product, region, region_type, GARMENT_VIEWS if region_type == "garment" else VIEWS, candidate_sha256) if complete
           else repair_only_package(repo, product, region, candidate_sha256, region_type))
    return write_package(repo, pkg)
