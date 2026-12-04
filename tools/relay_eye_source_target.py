"""Derive the SOURCE-MATCHED Relay eye target from the ORIGINAL Meshy model (host only, read only, deterministic).

    python -m tools.relay_eye_source_target [--side right] [--out contracts/eye/relay-eye-source-target-v1.json] [--check]

The target is measured on the original Meshy eye seen through the SAME matched camera / registration as the live preview (tools.relay_eye_boundary SOURCE, PARAMS,
REGISTRATION; the source-to-budget matrix `world["M"]`, scale `world["scale"]`; the eye frame of the reviewed topology interface).  It is NOT derived from any candidate.  The
measurement functions are the ones that measure candidates (factory.qa.eye_local_checks.target_metrics), so a value and its target are always like for like.

The contract is hash-bound by the frozen contract (author_rules.source_target_sha256): a candidate's tolerances can never be loosened to fit it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factory.dcc import relay_eye_author as A  # noqa: E402
from factory.dcc import relay_eye_author_build as B  # noqa: E402
from factory.dcc import relay_eye_boundary as E  # noqa: E402
from factory.dcc import relay_eye_procedural as PR  # noqa: E402
from factory.dcc.relay_eye_params import Tracked  # noqa: E402
from factory.qa import eye_local_checks as LC  # noqa: E402
from tools import relay_eye_boundary as T  # noqa: E402

CONTRACT = ROOT / "contracts/eye/relay-eye-source-target-v1.json"
DESIGN_RULES = ROOT / "contracts/eye/relay-eye-author-frozen-v11.json"          # the iris / pupil design fit procedure (design_* rules) is frozen there and unchanged in v12
INTERFACE = ROOT / "builds/_work/relay-v1/eye-topology-20261007T145716Z"

# Parameters of the MEASUREMENT (part of the contract; a candidate is measured with exactly these).
METHOD = dict(canthus_scales_mm=[1.5, 3.0], canthus_window_mm=5.0, wedge_chroma_min=45.0, tip_exclude_mm=1.5, band_samples=21, dark_max=110, band_max_mm=30.0,
              lower_strip_mm=[0.3, 1.5], sclera_lum_min=120.0, sclera_chroma_max=45.0, seam_samples=21, halo_from_mm=3.0, halo_to_mm=7.0, halo_base_from_mm=11.0, halo_base_to_mm=14.0)

# Tolerances, SOURCE-DERIVED and never loosened to fit a candidate.  Each carries its basis.
TOLERANCES = dict(
    aspect_rel=0.05,                    # Codex 2026-10-08: aspect no looser than 5 %
    area_rel=0.08,                      # about the sawtooth / registration uncertainty of the painted outline (IoU of the authored outline to the painted one is ~0.92-0.98)
    axis_angle_deg=3.0,                 # the principal axis of the almond; the painted outline is angled ~5 deg
    canthus_position_mm=1.0,            # 2.8 % of the 35.2 mm aperture width
    canthus_angle_deg=(12.0, 10.0),     # interior angle at the 1.5 mm / 3 mm scale
    canthus_continuity_extra_deg=8.0,   # the upper and lower rims must converge at least as continuously as the source (+8 deg)
    wedge_area_mm2=1.5,                 # the source has no filled wedge at either canthus (0.0 mm2)
    band_rel=0.25,                      # local thickness of the thick upper black band, per sample, relative
    band_abs_mm=0.8,                    # ... or this absolute floor (about 8 pixels), whichever is larger
    band_angle_deg=(3.0, 4.0),          # lower edge / upper edge angle of the band
    iris_fraction_abs=0.04,             # visible iris fraction of the aperture width
    iris_occlusion_abs=0.10,            # occlusion of the iris disc by the upper band
    sclera_delta_e=12.0,                # grey-white sclera each side of the iris
    lower_dark_extra=0.03,              # no black ring around the lower lid: dark fraction of the strip below the margin <= source + 0.03
    seam_end_ratio_max=0.85,            # Blink 100: the closed stripe must thin toward both ends (mean of the two outer samples / median of the middle <= 0.85).  The source band's own
                                        # ends are at 0.2-0.6 in the neutral projection; the closed lid shows the band face-on (thicker), so the limit is a shape limit, not a copy.
    halo_p99_de=5.0,                    # skin discoloration around the band / seam
)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_view(side="right"):
    world = E.load_world(T.SOURCE, T.SOURCE_SHA, T.TARGET, T.TARGET_SHA, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)
    iface = A.load_interface(INTERFACE)
    S = B.State(iface)
    params = json.load(open(T.PARAMS))
    loop0 = np.array(iface["openings"][side]["mesh_vertex_indices"], np.int64)
    hint = np.array(params["eyes"][side]["axis"], float)
    o, a, u, n = A.eye_frame(S.P, loop0, hint, S.patch_tris)
    Em = np.stack([a, u, n])
    xy = ((iface["P"][loop0] - o) @ Em.T)[:, :2]
    panel, mask, ch = A.eye_texture_panel(world, o, Em, xy)
    img = np.clip(ch["rgb"], 0, 255)[::-1]
    fz = json.loads(DESIGN_RULES.read_text("utf-8"))
    rules = Tracked("author_rules", {k: (tuple(v) if isinstance(v, list) else v) for k, v in fz["author_rules"].items()})
    design = PR.fit_design(panel, mask, world["scale"], rules=rules)
    return dict(world=world, iface=iface, o=o, E=Em, loop=loop0, xy=xy, mask=mask, img=img, design=design, params=params)


def circle_px(design, sc):
    return ((design["centre_xy_mm"][0] / 1e3 * sc + 0.04) / 1e-4 - 0.5, (0.04 - design["centre_xy_mm"][1] / 1e3 * sc) / 1e-4 - 0.5, design["radius_mm"] / 1e3 * sc / 1e-4)


def derive(side="right"):
    sv = source_view(side)
    sc = sv["world"]["scale"]
    px = 1e-4 / sc * 1e3
    cp = circle_px(sv["design"], sc)
    m = LC.target_metrics(sv["img"], sv["mask"], cp, sv["design"]["pupil_ratio"], px, METHOD)
    # which end is the inner canthus: the loop tip nearer the face midline (world x of the two eye origins' mean)
    oth = "left" if side == "right" else "right"
    P = sv["iface"]["P"]
    o_oth = P[np.array(sv["iface"]["openings"][oth]["mesh_vertex_indices"], np.int64)].mean(0)
    mid_x = 0.5 * (sv["o"][0] + o_oth[0])
    tip_l = sv["loop"][int(np.argmin(sv["xy"][:, 0]))]
    tip_r = sv["loop"][int(np.argmax(sv["xy"][:, 0]))]
    inner = "left" if abs(P[tip_l][0] - mid_x) < abs(P[tip_r][0] - mid_x) else "right"
    seam = LC.band_profile(sv["img"], sv["mask"], px, METHOD["tip_exclude_mm"], int(METHOD["seam_samples"]), METHOD["dark_max"], METHOD["band_max_mm"])
    t = np.array(seam["t"])
    th = np.array(seam["thickness_mm"])
    mid = float(np.median(th[(t >= 0.2) & (t <= 0.8)]))
    ends = dict(left=float(th[t <= 0.05 + 1e-9].mean() / mid), right=float(th[t >= 0.95 - 1e-9].mean() / mid))
    doc = dict(
        schema="af-relay-eye-source-target/1", version="relay-eye-source-target/1", side=side,
        note="Measured on the ORIGINAL Meshy eye (never on a candidate). Local coordinates: millimetres of the eye frame (x along the eye axis, y up), origin = centroid of the reviewed opening loop; "
             "1 pixel = 0.1 source mm = 1e-4/scale budget mm.  Tolerances are source-derived; a candidate is judged against them unchanged.",
        provenance=dict(source=dict(path=str(T.SOURCE.relative_to(ROOT)).replace("\\", "/"), sha256=T.SOURCE_SHA, actual_sha256=_sha(T.SOURCE)),
                        params=dict(path=str(Path(T.PARAMS).relative_to(ROOT)).replace("\\", "/"), sha256=sv["world"]["params_sha256"]),
                        registration=dict(path=str(Path(T.REGISTRATION).relative_to(ROOT)).replace("\\", "/"), sha256=sv["world"]["registration_sha256"]),
                        interface_dir=str(INTERFACE.relative_to(ROOT)).replace("\\", "/"), interface_glb_sha256=_sha(INTERFACE / "repaired-working-mesh.glb"),
                        camera=dict(kind="orthographic along the eye forward axis of the reviewed interface frame", half_m_source=0.04, pixel_m_source=1e-4, scale=sc,
                                    source_to_budget_matrix=[[float(x) for x in r] for r in sv["world"]["M"]], pixel_mm_budget=px,
                                    renderer="factory.dcc.relay_eye_boundary.render_chart via factory.dcc.relay_eye_author.eye_texture_panel (same as the live preview source view)"),
                        eye_origin_world_m=[float(x) for x in sv["o"]], eye_axes_world=dict(a=[float(x) for x in sv["E"][0]], up=[float(x) for x in sv["E"][1]], forward=[float(x) for x in sv["E"][2]]),
                        measured_by="tools/relay_eye_source_target.py using factory/qa/eye_local_checks.target_metrics (the function that measures candidates)"),
        aperture_polygon_mm=[[float(x) * 1e3, float(y) * 1e3] for x, y in sv["xy"]],
        inner_canthus=inner, outer_canthus=("right" if inner == "left" else "left"),
        iris_design=dict(centre_xy_mm=sv["design"]["centre_xy_mm"], radius_mm=sv["design"]["radius_mm"], pupil_ratio=sv["design"]["pupil_ratio"],
                         basis="analysis-by-synthesis fit of the painted iris (factory.dcc.relay_eye_procedural.fit_design, design_* rules of frozen v11/v12)", circle_px=list(cp)),
        metrics=m, closed_seam_end_ratio=ends, closed_seam_basis="information only: end thickness / median thickness of the SOURCE band in its neutral projection (the two outer samples / median of t in [0.2,0.8]); the gate is tolerances.seam_end_ratio_max",
        method=METHOD, tolerances={k: (list(v) if isinstance(v, tuple) else v) for k, v in TOLERANCES.items()})
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="right")
    ap.add_argument("--out", default=str(CONTRACT))
    ap.add_argument("--check", action="store_true", help="re-derive and compare with the committed contract (exit 1 on a difference)")
    args = ap.parse_args(argv)
    doc = derive(args.side)
    text = json.dumps(doc, indent=1)
    out = Path(args.out)
    if args.check:
        cur = json.loads(out.read_text("utf-8"))
        return 0 if cur == json.loads(text) else 1
    out.write_text(text, "utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
