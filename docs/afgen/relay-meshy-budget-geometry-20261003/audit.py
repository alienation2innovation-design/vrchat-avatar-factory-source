"""Read-only topology and sampled registration of the two acquired task GLBs."""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from factory.dcc import gltfcheck
from factory.dcc.adapters.meshoptimizer_js import geometric_topology, _uv_signs
from factory.preserve.distance import TriangleIndex

HERE = Path(__file__).resolve().parent
RECEIPT = ROOT / ".local/relay-export-recovery-20261003/download-receipt.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    doc, buf = gltfcheck.load_document(path)
    assert len(doc["nodes"]) == len(doc["meshes"]) == 1
    assert doc["nodes"][0]["mesh"] == 0 and not doc["nodes"][0].get("children")
    assert np.array_equal(gltfcheck._local_matrix(doc["nodes"][0]), np.eye(4))
    assert len(doc["meshes"][0]["primitives"]) == 1
    p = doc["meshes"][0]["primitives"][0]
    assert p.get("mode", 4) == 4
    a = {k: gltfcheck.read_accessor(doc, buf, v, k) for k, v in p["attributes"].items()}
    f = gltfcheck.read_accessor(doc, buf, p["indices"], "indices").astype(np.int64).reshape(-1, 3)
    assert np.isfinite(a["POSITION"]).all()
    return a, f, gltfcheck.inventory(path)


def summarize(values):
    a = np.asarray(values)
    finite = a[np.isfinite(a)]
    return {"count": len(a), "finite_count": len(finite), "outside_search_bound": int((~np.isfinite(a)).sum()),
            "min": float(finite.min()) if len(finite) else None,
            "p50": float(np.percentile(finite, 50)) if len(finite) else None,
            "p95": float(np.percentile(finite, 95)) if len(finite) else None,
            "p99": float(np.percentile(finite, 99)) if len(finite) else None,
            "max": float(finite.max()) if len(finite) else None}


def topology(v, f, context):
    try:
        report = {"status": "NO_EDGE_INCIDENCE_DUPLICATE_OR_DEGENERACY_DEFECT_DETECTED",
                  "counts": geometric_topology(f, v, context=context)}
    except Exception as exc:
        if not hasattr(exc, "diagnostic"):
            raise
        report = exc.diagnostic
    # Independent oriented geometric edge incidence, no tolerance welding.
    _, labels = np.unique(v, axis=0, return_inverse=True)
    w = labels[f]
    edges = np.concatenate((w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]))
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    signs = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    sums = np.bincount(inverse, weights=signs)
    report["two_incident_edges_with_same_winding"] = int(np.sum((counts == 2) & (np.abs(sums) == 2)))
    report["unverified"] = ["vertex-link bow ties", "nonadjacent self-intersections"]
    return report


def sample(v, f, n, seed):
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(f), n, p=area / area.sum())
    u = np.sqrt(rng.random(n)); w = rng.random(n)
    bary = np.stack((1-u, u*(1-w), u*w), axis=1)
    return (tri[rows] * bary[:, :, None]).sum(1), rows, bary


def similarity(x, y):
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    u, s, vt = np.linalg.svd(xc.T @ yc)
    correction = np.ones(3)
    correction[2] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(correction) @ vt
    scale = float(np.sum(s * correction) / np.sum(xc * xc))
    assert scale > 0 and np.linalg.det(rotation) > .999999
    translation = ym - scale * xm @ rotation
    return scale, rotation, translation


def face_normals(v, f):
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    lengths = np.linalg.norm(n, axis=1)
    return n / np.maximum(lengths[:, None], 1e-30)


def correspondence(index, points, rows, bary, bound, query_normals, reference_normals):
    distances, faces, hit_bary, closest = index.closest(points, max_m=bound)
    valid = faces >= 0
    dots = np.sum(query_normals[valid] * reference_normals[faces[valid]], axis=1)
    return {"distance_asset_units": summarize(distances),
            "geometric_normal_dot": summarize(dots), "negative_normal_dot_count": int(np.sum(dots < 0)),
            "addresses": [{"query_face": int(rows[i]), "query_barycentric": bary[i].tolist(),
                           "query_position": points[i].tolist(), "hit_face": int(faces[i]),
                           "hit_barycentric": hit_bary[i].tolist(), "hit_position": closest[i].tolist(),
                           "distance": float(distances[i]) if np.isfinite(distances[i]) else None}
                          for i in range(len(points))]}


def uv_summary(a, f):
    if "TEXCOORD_0" not in a:
        return {"status": "MISSING"}
    uv = a["TEXCOORD_0"]
    signs, _ = _uv_signs(f, uv)
    edges = np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {"bounds": [uv.min(0).tolist(), uv.max(0).tolist()],
            "negative_faces": int(np.sum(signs < 0)), "positive_faces": int(np.sum(signs > 0)),
            "degenerate_faces": int(np.sum(signs == 0)), "render_index_boundary_edges": int(np.sum(counts == 1)),
            "attributes": sorted(a), "cross_file_orientation_comparison": "UNVERIFIED_NEW_UV_LAYOUT_NO_RETAINED_INDEX_JOIN"}


if (HERE / "report.json").exists():
    raise FileExistsError("audit output already exists")
rows = json.loads(RECEIPT.read_text())["requests"]
out = {"schema": "relay-web-remesh-geometry-audit/1", "created_utc": datetime.now(timezone.utc).isoformat(),
       "acceptance_gate": False, "model_mutations": 0, "optimizer_invocations": 0,
       "receipt_sha256": digest(RECEIPT), "script_sha256": digest(__file__), "components": []}
for row in rows:
    started = time.time()
    name = row["component"]
    assert digest(row["source_path"]) == row["source_sha256"]
    assert digest(row["output_path"]) == row["download"]["sha256"]
    sa, sf, si = load(row["source_path"]); ta, tf, ti = load(row["output_path"])
    sv, tv = sa["POSITION"], ta["POSITION"]
    result = {"component": name, "source_path": row["source_path"], "source_sha256": row["source_sha256"],
              "target_path": row["output_path"], "target_sha256": row["download"]["sha256"],
              "both_node_transforms_identity": True, "geometry_join": "explicit single node/mesh/primitive, no named correspondence claim",
              "source": {"vertices": len(sv), "triangles": len(sf), "bounds": [sv.min(0).tolist(), sv.max(0).tolist()],
                         "topology": topology(sv, sf, name+" source"), "uv": uv_summary(sa, sf), "inventory": si},
              "target": {"vertices": len(tv), "triangles": len(tf), "bounds": [tv.min(0).tolist(), tv.max(0).tolist()],
                         "topology": topology(tv, tf, name+" target"), "uv": uv_summary(ta, tf), "inventory": ti}}
    print(json.dumps({"component": name, "topology": {k:result[k]["topology"]["counts"] for k in ("source","target")}}), flush=True)
    source_index = TriangleIndex(sv, sf)
    longest = np.ptp(sv, axis=0).max()
    bound = longest * .1
    fit, fit_rows, fit_bary = sample(tv, tf, 256, 20261003)
    scale = float(np.ptp(sv, axis=0).max() / np.ptp(tv, axis=0).max())
    rotation = np.eye(3)
    translation = (sv.min(0)+sv.max(0))/2 - scale*(tv.min(0)+tv.max(0))/2
    seed = {"scale": scale, "translation": translation.tolist(), "rotation": rotation.tolist(),
            "purpose": "bbox initialization only, not accepted registration"}
    fits = []
    for iteration in range(4):
        transformed = scale * fit @ rotation + translation
        distance, faces, bary, closest = source_index.closest(transformed, max_m=bound)
        assert np.isfinite(distance).all()
        scale, rotation, translation = similarity(fit, closest)
        fits.append({"iteration": iteration, "nearest_surface_residual_before_update": summarize(distance),
                     "scale": scale, "translation": translation.tolist(), "rotation": rotation.tolist()})
    holdout, hold_rows, hold_bary = sample(tv, tf, 512, 20261004)
    sn, tn = face_normals(sv, sf), face_normals(tv, tf)
    after = scale * holdout @ rotation + translation
    registration = {"mapping": "source_position = scale * target_position @ row_rotation + translation",
                    "fit": "4 deterministic point-to-triangle similarity ICP updates, 256 area-weighted target samples",
                    "held_out": "512 new area-weighted samples in each direction, seed20261004 /20261005",
                    "search_domain": "ALL triangles via factory.preserve.distance.TriangleIndex",
                    "search_bound_asset_units": bound, "bbox_initialization": seed, "iterations": fits,
                    "target_to_source_scale": scale, "row_rotation": rotation.tolist(), "translation": translation.tolist(),
                    "rotation_degrees_from_identity": float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2,-1,1)))),
                    "unregistered_target_to_source": correspondence(source_index, holdout, hold_rows, hold_bary, bound, tn[hold_rows], sn),
                    "registered_target_to_source": correspondence(source_index, after, hold_rows, hold_bary, bound, tn[hold_rows] @ rotation, sn)}
    transformed_v = scale * tv @ rotation + translation
    target_index = TriangleIndex(transformed_v, tf)
    sp, spr, spb = sample(sv, sf, 512, 20261005)
    registration["registered_source_to_target"] = correspondence(target_index, sp, spr, spb, bound, sn[spr], tn @ rotation)
    registration["limits"] = ["sampled local alignment, not global registration proof or approved authoring transform",
                               "no anatomy landmark or wrist fit validation", "no whole-surface Hausdorff guarantee",
                               "units are original asset coordinates; donor hand still needs physical sizing"]
    result["registration"] = registration
    result["seconds"] = time.time() - started
    (HERE / (name+".json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    out["components"].append(result)
    print(json.dumps({"component":name,"seconds":result["seconds"],"scale":scale,"translation":translation.tolist(),
                      "rotation_degrees":registration["rotation_degrees_from_identity"],
                      "target_to_source":registration["registered_target_to_source"]["distance_asset_units"],
                      "source_to_target":registration["registered_source_to_target"]["distance_asset_units"]}), flush=True)
(HERE / "report.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf-8")
print(json.dumps({"report":str(HERE / "report.json"),"sha256":digest(HERE / "report.json")}), flush=True)
