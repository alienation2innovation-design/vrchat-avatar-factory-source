"""Run the S6-T trousers derivation end to end: python -m tools.phase.s6t_make [--out DIR] [--budget N] [--intent contracts/components/lord-z/intent/trousers.json].  Calls s6t_run.run_t (registered writer); the bake, the detectors and the renders are separate verbs (s2_bake via Blender, s6t_checks).

--intent (2026-10-24): the zone and placement parameters (the lobe band cut height, the hybrid law heights, the shape ease, no waistband strip / lattice) come ONLY from tools/phase/intent_plan.writer_plan (the approved intent record, loaded through the component plan); an explicit CLI flag that
names one of them and disagrees is REFUSED (IntentConflict), because a writer parameter must not redefine the region that decides its own acceptance.  The receipt gains an `intent` block that is an ECHO.  Without --intent nothing changes (the historical f-series configuration)."""
from __future__ import annotations

import argparse
import json

from tools.phase import s6t_run as T


class IntentConflict(SystemExit):
    """An explicit flag contradicts the approved intent plan (exit code 2, message names every conflict)."""

    def __init__(self, conflicts):
        super().__init__(2)
        self.conflicts = list(conflicts)
        self.message = "intent plan conflict: " + "; ".join(self.conflicts)

    def __str__(self):
        return self.message

GLB = "C:/Projects/vrchat-avatar-factory/builds/_vault/generation/meshy/01a15d6f-029e-7704-b008-0ffb38f1f7a6/model.glb"
OUT = "C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-s6"
BODY = "C:/s/z1/lod-z2.npz"


def make_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--glb", default=GLB)
    ap.add_argument("--budget", type=int, default=10500, help="decimation target; the delivered count is this plus refinement and must stay inside the piece's allocation (contracts/budget/lord-z-allocation.json)")
    ap.add_argument("--lobe-seeds", default=None, help="T6: layer seeds (s6_lobes seeds); with --z-band the sash band and the hanging drape are cut off the trousers")
    ap.add_argument("--intent", default=None, help="path of the approved intent record (contracts/components/lord-z/intent/trousers.json): zone/placement parameters come from its derived plan; a conflicting explicit flag is refused")
    ap.add_argument("--z-band", type=float, default=None, help="lobe band cut height (m); default 0.915; REFUSED with --intent unless equal to the plan")
    ap.add_argument("--hybrid-off", type=float, default=None, help="hybrid fit law: the fitted zone's standoff from the body (m); with --hybrid-full / --hybrid-zero the waist and hips are body-derived")
    ap.add_argument("--hybrid-full", type=float, default=None, help="height (m) at and above which the surface is the body offset (default 0.78; plan-owned with --intent)")
    ap.add_argument("--hybrid-zero", type=float, default=None, help="height (m) at and below which the surface keeps the generation's billow (default 0.68; plan-owned with --intent)")
    ap.add_argument("--h0", type=float, default=None, help="hybrid: a wall within h0 (m) of the innermost layer is flattened onto the offset surface")
    ap.add_argument("--h1", type=float, default=None, help="hybrid: a layer more than h1 (m) above the innermost keeps its full height")
    ap.add_argument("--snap", type=float, nargs=2, default=None, help="hybrid: standoffs (m) below which the wall is snapped to the offset and above which a layer keeps its height")
    ap.add_argument("--eps", type=float, default=None, help="hybrid: layers above the wall are compressed with this slope (0 collapses them onto the offset surface; they must not)")
    ap.add_argument("--source-fit", action="store_true", help="hybrid: place the rims and repair the clearance on the fitted source shell (before the retopology), so the post-retopology stages move little (T9)")
    ap.add_argument("--hybrid-pel-lo", type=float, default=None, help="f3: height (m) where the hugging pelvis ring family starts to take over from the leg family (default 0.70)")
    ap.add_argument("--hybrid-leg-hi", type=float, default=None, help="f3: height (m) where the leg ring family ends (default 0.78)")
    ap.add_argument("--registration", choices=("legacy", "landmark-legacyxy", "landmark-uniform", "landmark-piecewise"), default="legacy", help="f3: landmark = vertical registration by cuff bottom + body crotch (tools/phase/s6t_landmarks); xy scale legacy or uniform")
    ap.add_argument("--waist-ext", action="store_true", help="f3: construct the PROVISIONAL waistband strip from the band cut up to the landmark rim (tools/phase/s6t_waist)")
    ap.add_argument("--row-m", type=float, default=0.008)
    ap.add_argument("--profile-over", default=None, help="f3: JSON of profile parameter overrides (z_smooth, th_dilate, clear_m, clear_ramp=[[z,m],...] knots, ...)")
    ap.add_argument("--env-cap", default=None, help="f3: billow envelope knots 'z:E,z:E,...' (m): the garment may stand off the body at most E(z) (smoothstep between knots, no cap below the first)")
    ap.add_argument("--layer-cap", default=None, help="f3: 'T0,z0,z1' (m): layers above the wall are kept 1:1 up to ~T0 and compressed beyond (flat relief, no hanging flaps), faded in over z0..z1")
    ap.add_argument("--lattice", action="store_true", help="f4: the PROVISIONAL waist strip continues the diamond lattice (own texture patch; tools/phase/s6t_waist.lattice_strip)")
    ap.add_argument("--shape-profile", action="store_true", help="f4: shape the billow to the approved sheet profile (tools/phase/s6t_shape)")
    ap.add_argument("--shape-z", default=None, help="f4: 'in0,in1,out0,out1' fade heights of the shaping (default 0.36,0.50,0.78,0.88)")
    ap.add_argument("--notch-hold", action="store_true", help="f4: hold the tail-notch rim fixed through the floors that follow its rim rule")
    ap.add_argument("--midline", action="store_true", help="f4: keep the walls between the legs out of the |x|<=10 mm slab below the crotch apex (T12)")
    ap.add_argument("--tol-ramp", default=None, help="f4: heights 'a,b' over which the lateral target goes from the sheet to the lower edge of its tolerance (default 0.66,0.76)")
    ap.add_argument("--pw", default=None, help="f4: piecewise registration 'z_a,w1,w2' (default 0.30,0.40,0.30)")
    ap.add_argument("--crotch-offset", type=float, default=0.0, help="f4: land the generation's crotch this far (m) from the body crotch (negative = below): the garment crotch passes UNDER the body apex")
    ap.add_argument("--finish-from-prefit", default=None, help="post-fit completion: finish from this saved prefit (its sha256 must equal --expect-prefit-sha) without repeating upstream construction; needs --upstream-dir (the attempt that saved it) and a FRESH --out")
    ap.add_argument("--expect-prefit-sha", default=None)
    ap.add_argument("--upstream-dir", default=None)
    ap.add_argument("--dry-run", action="store_true", help="with --finish-from-prefit: the complete replay in memory (no writer gate, nothing written)")
    ap.add_argument("--preflight", action="store_true", help="cycle 3: run the fit chain IN MEMORY under the same guards (no writer gate, no ledger row, no geometry file) and print every stage's refusals; a host diagnostic, never a candidate")
    ap.add_argument("--stop-after-hv", action="store_true")
    ap.add_argument("--stop-after-source", action="store_true")
    return ap


PLAN_OWNED = ("z_band", "hybrid_full", "hybrid_zero", "hybrid_pel_lo", "hybrid_leg_hi", "waist_ext", "lattice", "shape_z", "hybrid_off")


def intent_conflicts(a, plan):
    """Every explicit zone/placement flag that disagrees with the plan.  A flag equal to the plan is redundant, not a conflict; a boolean strip flag always conflicts (the plan builds no strip)."""
    h = plan["hybrid"]
    want = {"z_band": plan["z_band"], "hybrid_full": h["z_full"], "hybrid_zero": h["z_zero"], "hybrid_pel_lo": h["z_pel_lo"], "hybrid_leg_hi": h["z_leg_hi"], "hybrid_off": h["off_m"]}
    out = []
    for k, v in want.items():
        got = getattr(a, k)
        if got is not None and abs(float(got) - float(v)) > 1e-9:
            out.append("--%s %s contradicts the intent plan (%s)" % (k.replace("_", "-"), got, v))
    for k in ("waist_ext", "lattice"):
        if getattr(a, k):
            out.append("--%s contradicts the intent plan (it builds no constructed waistband strip)" % k.replace("_", "-"))
    if a.shape_z is not None:
        out.append("--shape-z contradicts the intent plan (the shape fade heights are plan-owned)")
    return out


def build_run_args(a, repo_root=None):
    """Pure: the run_t keyword arguments for parsed arguments `a`.  With --intent the zone/placement parameters are the plan's (after the conflict check) and the receipt echo block is attached; without it, the historical f-series
    configuration exactly.  Nothing is launched here (the writer gate is inside run_t)."""
    block = None
    plan = None
    if a.intent:
        from tools.phase import intent_plan as IP
        root = repo_root or IP.REPO
        rel = str(a.intent).replace("\\", "/")
        r0 = str(root).replace("\\", "/").rstrip("/") + "/"
        if rel.startswith(r0):
            rel = rel[len(r0):]
        plan, bound = IP.writer_plan(root, intent_rel=rel)
        conflicts = intent_conflicts(a, plan)
        norm = lambda x: str(x).replace("\\", "/")                      # noqa: E731
        if norm(a.glb) != norm(bound["intent"]["authority"]["source"]["path"]):
            conflicts.append("--glb %s is not the record's Meshy source %s (its sha256 was checked, this file's was not)" % (a.glb, bound["intent"]["authority"]["source"]["path"]))
        if norm(BODY) != norm(bound["intent"]["identity"]["body"]["path"]):
            conflicts.append("the writer's body %s is not the record's body %s" % (BODY, bound["intent"]["identity"]["body"]["path"]))
        if conflicts:
            raise IntentConflict(conflicts)
        block = IP.receipt_block(plan, bound)
        z_band, h = plan["z_band"], plan["hybrid"]
        hyb_off, hyb_full, hyb_zero, pel_lo, leg_hi = h["off_m"], h["z_full"], h["z_zero"], h["z_pel_lo"], h["z_leg_hi"]
        cycle3 = {k: h[k] for k in ("leg_fade", "pel_fade", "pel_fit_zero", "normal_smooth_m", "source_fit_law", "post_fit_law", "pre_port_clearance", "pre_port_root_margin_m", "env_floor", "flap_flatten", "crotch_lift", "outline_match", "refine_limit_mm", "lobe_flatten_field_smooth_m", "shard_relax", "rim_smooth", "env_field_cell_m", "guard_scope") if k in h}
        waist_ext = lattice = False
        profile = True
    else:
        z_band = 0.915 if a.z_band is None else a.z_band
        hyb_off = a.hybrid_off
        hyb_full = 0.78 if a.hybrid_full is None else a.hybrid_full
        hyb_zero = 0.68 if a.hybrid_zero is None else a.hybrid_zero
        pel_lo, leg_hi = a.hybrid_pel_lo, a.hybrid_leg_hi
        cycle3 = {}
        waist_ext, lattice, profile = a.waist_ext, a.lattice, a.shape_profile
    reg = None if a.registration == "legacy" else {"xy": "legacy" if a.registration.endswith("legacyxy") else "uniform"}
    if reg and a.registration.endswith("piecewise"):
        reg["crotch_offset_m"] = a.crotch_offset
        reg["piecewise"] = dict(zip(("z_a", "w1", "w2"), (float(x) for x in a.pw.split(",")))) if a.pw else True
    po = json.loads(a.profile_over) if a.profile_over else None
    if plan:
        policy = plan["profile"]["axis_policy"]
        po = dict(po or {})
        if po.get("axis_policy", policy) != policy or (po.get("pelvis") or {}).get("axis_policy", policy) != policy:
            raise IntentConflict(["--profile-over axis_policy contradicts the intent plan's garment frame"])
        po["axis_policy"] = policy
    if po and "clear_ramp" in po:
        po["clear_ramp"] = tuple(tuple(k) for k in po["clear_ramp"])
    hybrid = {"off_m": hyb_off, "z_full": hyb_full, "z_zero": hyb_zero, **({"h0_m": a.h0} if a.h0 else {}), **({"h1_m": a.h1} if a.h1 else {}), "stop_after_source": a.stop_after_source,
              **({"z_pel_lo": pel_lo} if pel_lo is not None else {}), **({"z_leg_hi": leg_hi} if leg_hi is not None else {}), "source_fit": a.source_fit, "stop_after_hv": a.stop_after_hv,
              **({"snap": tuple(a.snap)} if a.snap else {}), **({"eps": a.eps} if a.eps is not None else {}), **cycle3} if hyb_off else None
    shape_cfg = ({"profile": profile, "notch_hold": a.notch_hold, "midline": a.midline, **({"tol_ramp": tuple(float(x) for x in a.tol_ramp.split(","))} if a.tol_ramp else {}),
                  **({"z_in": tuple(float(x) for x in a.shape_z.split(",")[:2]), "z_out": tuple(float(x) for x in a.shape_z.split(",")[2:])} if a.shape_z else {}),
                  **({"z_out": tuple(plan["shape"]["z_out"]), "ease": dict(plan["shape"]["ease"])} if plan else {})} if (profile or a.notch_hold or a.midline) else None)
    env = {"knots": [tuple(float(x) for x in k.split(':')) for k in a.env_cap.split(',')], "layer_cap": tuple(float(x) for x in a.layer_cap.split(',')) if a.layer_cap else None} if a.env_cap else None
    return dict(piece="trousers", out=a.out, glb=a.glb, budget=a.budget, body_npz=BODY, lobes={"seeds": a.lobe_seeds, "z_band": z_band} if a.lobe_seeds else None, hybrid=hybrid, reg=reg,
                ext={"row_m": a.row_m, "lattice": lattice} if waist_ext else None, shape_cfg=shape_cfg, profile_over=po, env=env, intent=block)


def main(argv=None):
    a = make_parser().parse_args(argv)
    if a.finish_from_prefit:
        kw = build_run_args(a)
        keep = ("lobes", "hybrid", "reg", "ext", "profile_over", "env", "shape_cfg", "intent")
        r = T.finish_from_prefit(a.finish_from_prefit, a.expect_prefit_sha, a.upstream_dir, kw["out"], kw["glb"], kw["budget"], kw["body_npz"], dry_run=a.dry_run, **{k: kw[k] for k in keep})
        print(json.dumps({"dry_run": r["dry_run"], "reproduction": r["repro"], "triangles": len(r["loF"]), "npz": r.get("npz"), "fit_within_cap": r["fit"]["within_cap"]}, indent=1, default=float))
        return r
    if a.preflight:
        r = T.preflight(**build_run_args(a))
        print(json.dumps({"preflight": True, "refusals": [{"stage": x["stage"], "problems": x["problems"], "flatten_zone_collapsed_faces": x.get("flatten_zone_collapsed_faces")} for x in r["refusals"]],
                          "tail_port_faces": r["tail_port_faces"], "faces_kept": r["faces_kept"]}, indent=1, default=float))
        return r
    r = T.run_t(**build_run_args(a))
    print({k: r[k] for k in ("triangles", "elapsed_s")} if "triangles" in r else r)
    return r


if __name__ == "__main__":
    main()
