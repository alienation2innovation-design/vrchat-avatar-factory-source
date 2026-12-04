"""Read-only host verification; emits measurements, never candidate geometry."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from tools.phase import s6_profile as PR, s6t_shape as SHP, silhouette as SIL
from tools.phase.garment_support import trousers_support, CLOTH_PARTS
from tools.phase.s6t_run import body_parts


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


base = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle2/a2")
body_path = Path("C:/s/z1/lod-z2.npz")
mask_path = Path("C:/s/y1/lod-r4.npz")
paths = [body_path, mask_path, base / "trousers.source.npz", base / "trousers.derivation.json"]
before = {str(p): sha(p) for p in paths}
body = np.load(body_path)
BV, BF = body["V"].astype(float), body["F"]
parts = body_parts(str(mask_path))
support = trousers_support(BV, parts)
full_mask = np.logical_or.reduce([parts[name] for name in CLOTH_PARTS])
cloth_mask = np.logical_or.reduce([support[name] for name in CLOTH_PARTS])
zs = np.array([0.866, 0.868, 0.870])
old = SIL.slice_extents(BV, BF[full_mask[BF].all(1)], zs)
new = SIL.slice_extents(BV, BF[cloth_mask[BF].all(1)], zs)
saved = np.load(base / "trousers.source.npz")
receipt = json.loads((base / "trousers.derivation.json").read_text())
cfg = receipt["registration"]["shape_cfg"]
landmarks = receipt["registration"]["landmarks"]
targets = SHP.build_targets(zs, saved["V"].astype(float), BV, parts,
                            saved["V"].astype(float), landmarks["z_crotch"],
                            landmarks["z_cuff"], ease=cfg["ease"], BF=BF,
                            shell_F=saved["F"])
assert np.allclose(targets["body"][:, 2], new["ymax"])
assert old["ymax"][1] > 0.22 and new["ymax"][1] < 0.10
try:
    PR.build(saved["V"].astype(float), BV, parts, receipt["profile"]["params"])
except PR.ProfileSupportError as exc:
    evidence = exc.support
    measured = evidence["z_centres"][evidence["measured_rows"]]
    missing = evidence["z_centres"][evidence["active_rows"] &
                                     ~(evidence["measured_rows"] | evidence["interpolated_rows"])]
    refusal = {"message": str(exc), "highest_measured_leg_row_m": float(measured.max()),
               "first_unsupported_active_row_m": float(missing.min()),
               "last_unsupported_active_row_m": float(missing.max())}
else:
    raise AssertionError("the saved configuration still accepted unsupported body samples")
assert before == {str(p): sha(p) for p in paths}
report = {"kind": "DIAGNOSTIC_HOST_SUPPORT_VERIFICATION", "inputs_sha256": before,
          "z_m": zs.tolist(), "old_body_rear_mm": (old["ymax"] * 1000).tolist(),
          "corrected_body_rear_mm": (new["ymax"] * 1000).tolist(),
          "corrected_shape_target_rear_mm": (targets["tgt"][:, 2] * 1000).tolist(),
          "excluded_cloth_support_vertices": int((full_mask & ~cloth_mask).sum()),
          "profile_refusal": refusal, "inputs_unchanged": True,
          "candidate_geometry_written": False}
out = Path(__file__).with_name("saved-support-verification.json")
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
