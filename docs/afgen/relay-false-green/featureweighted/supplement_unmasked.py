"""Phase 3: add the three UNMASKED depth-deviation numbers to the cached checkpoints of ALREADY BUILT controls, into a NEW cache directory (the Phase 2 cache is never touched).
Each number is face_fidelity.unmasked_deviation(source capture, candidate capture) of the same carrier GLB under the same frozen cameras: the function view_metrics itself calls.
usage: python supplement_unmasked.py <part> <nparts>"""
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
import numpy as np  # noqa: E402
from factory.qa import face_fidelity as FF  # noqa: E402
from tools import relay_fidelity_calibrate as C  # noqa: E402

SP = Path(r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad")
R = Path(r"C:\Projects\vrchat-avatar-factory")
D = R / "builds/_work/relay-v1/eye-topology-20261007T145716Z"
OUT, CACHE_IN, CACHE_OUT = SP / "wb2-out", SP / "wb2-cache", SP / "wb3-cache"
part, nparts = int(sys.argv[1]), int(sys.argv[2])
ctx, built, prop = C.real_context(str(WT), str(R / "builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb"), str(D / "repaired-working-mesh.glb"), str(D / "eye-topology.json"),
                                  str(WT / "docs/afgen/relay-baseline/registration-record-proposal.json"), str(WT / "docs/afgen/relay-baseline/operational-contract-proposal.json"), cache_dir=OUT)
src = C.Source(ctx, str(WT), OUT)
files = sorted(f for f in CACHE_IN.glob("*.json") if not f.name.startswith("b-"))
done = 0
for k, f in enumerate(files):
    if k % nparts != part:
        continue
    row = json.loads(f.read_text("utf-8"))
    glb = OUT / str(row.get("glb") or "")
    if not row.get("glb_sha256") or not glb.is_file() or C.sha_file(glb) != row["glb_sha256"] or "unmasked_depth_dev_max_norm" in (row.get("agg") or {}):
        continue
    if "FW3" in str(row.get("glb")):
        continue                                   # the contaminated held-out of Phase 2 is not part of Phase 3
    mesh = FF.load_glb_mesh(glb)
    cams = row["geometry"]["cameras"]
    for c in ctx.cams:
        n = c["name"]
        r = FF.rasterize(mesh, ctx.norm[n])
        sarr, _ = FF.read_fcap(src.dir / src.geo_img[n]["file"])
        cams[n].update(FF.unmasked_deviation(sarr, {"depth": r["depth"]}, ctx.norm[n]["length_scale"]))
    for key in FF.UNMASKED_METRICS:
        row["agg"][key] = max(m[key] for m in cams.values())
    (CACHE_OUT / f.name).write_text(json.dumps(row, sort_keys=True), encoding="utf-8")
    done += 1
    print("supplemented", row["glb"], {k2: round(row["agg"][k2], 5) for k2 in FF.UNMASKED_METRICS}, flush=True)
print("DONE", done)
