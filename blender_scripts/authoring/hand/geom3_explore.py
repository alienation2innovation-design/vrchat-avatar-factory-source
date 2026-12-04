"""geom3 exploration (READ ONLY): hand vertex sets, boundary, dihedral distribution at rest."""
import json, math, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import bpy, numpy as np
from blender_scripts.authoring.hand.hr_probe import load

argv = sys.argv[sys.argv.index("--") + 1:]
blend, regions_p, out = argv[:3]
regions = json.load(open(regions_p, encoding="utf-8"))
anatomy, arm, mesh, skin = load(blend, "lord-z")
d = mesh.data
n = len(d.vertices)
co = np.array([v.co[:] for v in d.vertices])
lab = {int(k): v for k, v in regions["labels"].items()}
hv = set(lab)
res = {"n_verts": n, "n_polys": len(d.polygons), "tris": sum(len(p.vertices) - 2 for p in d.polygons),
       "hand_verts": len(hv), "mesh_matrix_world": [list(r) for r in mesh.matrix_world]}
# boundary: hand verts with a neighbour outside
nb = {}
for e in d.edges:
    a, b = e.vertices; nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
bnd = sorted(v for v in hv if any(w not in hv for w in nb[v]))
res["boundary_count"] = len(bnd)
res["boundary_z_range_mm"] = [float(co[bnd, 2].min() * 1000), float(co[bnd, 2].max() * 1000)]
# which hand polys
hp = regions["frozen_reference"]["hand_polygons"]
res["hand_polys"] = len(hp)
res["poly_sizes"] = {str(k): sum(1 for p in hp if len(d.polygons[p].vertices) == k) for k in (3, 4, 5)}
# edge lengths / dihedral at rest over hand polys
edges = {}
for p in hp:
    vs = d.polygons[p].vertices
    for i in range(len(vs)):
        a, b = vs[i], vs[(i + 1) % len(vs)]
        edges.setdefault((min(a, b), max(a, b)), []).append(p)
el = [np.linalg.norm(co[a] - co[b]) * 1000 for (a, b) in edges]
res["edges"] = len(edges); res["mean_edge_mm"] = float(np.mean(el))
dh = []
for (a, b), ps in edges.items():
    if len(ps) == 2:
        n1, n2 = d.polygons[ps[0]].normal, d.polygons[ps[1]].normal
        dh.append(math.degrees(n1.angle(n2)))
dh = np.array(dh)
res["interior_edges"] = len(dh)
res["dihedral_gt25_frac"] = float((dh > 25).mean())
res["dihedral_pcts"] = {p: float(np.percentile(dh, p)) for p in (50, 75, 90, 95, 99)}
# vertex groups / materials
res["vertex_groups"] = len(mesh.vertex_groups)
res["materials"] = [m.name if m else None for m in d.materials]
res["shape_keys"] = [k.name for k in d.shape_keys.key_blocks] if d.shape_keys else []
res["uv_layers"] = [u.name for u in d.uv_layers]
# label-wise vertex z extents
import collections
ext = {}
for l in sorted(set(lab.values())):
    ids = [v for v, x in lab.items() if x == l]
    ext[l] = {"n": len(ids), "min_mm": (co[ids].min(0) * 1000).round(1).tolist(), "max_mm": (co[ids].max(0) * 1000).round(1).tolist()}
res["label_extent_mm"] = ext
res["bones"] = {b.name: {"head": [round(x * 1000, 2) for x in b.head_local], "tail": [round(x * 1000, 2) for x in b.tail_local]}
                for b in arm.data.bones if any(k in b.name for k in ("Hand", "Little", "Middle", "Ring", "Index"))}
res["armature_matrix_world"] = [list(r) for r in arm.matrix_world]
# other mesh objects
res["objects"] = [(o.name, o.type) for o in bpy.data.objects]
Path(out).parent.mkdir(parents=True, exist_ok=True)
open(out, "w", newline="\n").write(json.dumps(res, indent=1))
print("<<<EXPLORE>>>" + json.dumps({k: res[k] for k in ("n_verts", "tris", "hand_verts", "boundary_count", "mean_edge_mm", "dihedral_gt25_frac", "dihedral_pcts")}) + "<<<END>>>")
