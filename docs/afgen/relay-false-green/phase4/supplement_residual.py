"""Phase 4: add the six detrended local-residual numbers (factory.qa.face_local_residual, called through face_fidelity.view_metrics' own function) to the cached rows of ALREADY BUILT controls, into a NEW cache
directory (the Phase 3 cache is never touched).  Same GLB bytes, same frozen cameras, same transition masks; the numbers are exactly what view_metrics(px_world=...) reports.
usage: python supplement_residual.py <part> <nparts>"""
import json
import shutil
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
import numpy as np  # noqa: E402
from factory.qa import face_fidelity as FF  # noqa: E402
from factory.qa import face_local_residual as LR  # noqa: E402
from tools import relay_fidelity_calibrate as C  # noqa: E402

SP = Path(r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad")
R = Path(r"C:\Projects\vrchat-avatar-factory")
D = R / "builds/_work/relay-v1/eye-topology-20261007T145716Z"
OUT, CACHE_IN, CACHE_OUT = SP / "wb2-out", SP / "wb3-cache", SP / "wb4-cache"
RETIRED = ("FW3", "FW4")
part, nparts = int(sys.argv[1]), int(sys.argv[2])
CACHE_OUT.mkdir(exist_ok=True)
ctx, built, prop = C.real_context(str(WT), str(R / "builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb"), str(D / "repaired-working-mesh.glb"), str(D / "eye-topology.json"),
                                  str(WT / "docs/afgen/relay-baseline/registration-record-proposal.json"), str(WT / "docs/afgen/relay-baseline/operational-contract-proposal.json"), cache_dir=OUT)
src = C.Source(ctx, str(WT), OUT)
files = sorted(CACHE_IN.glob("*.json"))
done = skipped = 0
for k, f in enumerate(files):
    if k % nparts != part:
        continue
    if f.name.startswith("b-"):
        if not (CACHE_OUT / f.name).exists():
            shutil.copyfile(f, CACHE_OUT / f.name)               # build records are carried over unchanged
        continue
    row = json.loads(f.read_text("utf-8"))
    glb = OUT / str(row.get("glb") or "")
    if not row.get("glb_sha256") or not glb.is_file() or C.sha_file(glb) != row["glb_sha256"] or any(r in str(row.get("glb")) for r in RETIRED):
        skipped += 1
        continue
    if "resid_inward_max_mm" in (row.get("agg") or {}):
        continue
    mesh = FF.load_glb_mesh(glb)
    cams = row["geometry"]["cameras"]
    for c in ctx.cams:
        n = c["name"]
        cam = ctx.norm[n]
        r = FF.rasterize(mesh, cam)
        sarr, _ = FF.read_fcap(src.dir / src.geo_img[n]["file"])
        carr = {"depth": r["depth"], "normal": r["normal"], "material": r["material"]}
        cams[n].update(LR.measure(sarr, carr, FF.pixel_world(cam, sarr["depth"]), cam["length_scale"], ctx.masks[n], defect_norm=FF.UNMASKED_DEFECT_NORM))
    for key in FF.RESIDUAL_METRICS:
        row["agg"][key] = max(m[key] for m in cams.values())
    (CACHE_OUT / f.name).write_text(json.dumps(row, sort_keys=True), encoding="utf-8")
    done += 1
    print("supplemented", row["glb"], {k2: round(row["agg"][k2], 4) for k2 in FF.RESIDUAL_METRICS}, flush=True)
print("DONE", done, "skipped", skipped)
