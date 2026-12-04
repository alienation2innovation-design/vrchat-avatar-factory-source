"""SUPPLEMENT (the gate requires an observation naming every DEFECTS view): records only the side/threeq/front observations missing from record_cycle3_a3.py first pass.  Original: Record the coarse-shape reviews of the cycle-3 post-fit completion from the ACTUAL clay sheets the Lead viewed on 2026-10-25.

python docs/r14/evidence/f4/visual-regression/record_cycle3_a3.py PREFIT_COARSE_DIR FINAL_SHAPE_DIR
  PREFIT_COARSE_DIR  cycle3/a2/coarse-review   (sheets for the prefit b8da7158...)
  FINAL_SHAPE_DIR    cycle3/a3-finish/final-shape-review   (sheets for the final 295a74cd...)
The sheets are copied to docs/handoffs/renders/cycle3/{a2,a3}/ and bound by their af-review-sheet/1 sidecars (the sidecar is copied beside, paths rewritten by hash only).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, ".")
from tools.phase import visual_review as VR   # noqa: E402

pre_dir, fin_dir = Path(sys.argv[1]), Path(sys.argv[2])
PACK = "assets/reference/lord-z/outfit-packs/void-pharaoh-v1/"
REFS = {"front": PACK + "refined/B2_trousers.jpg", "back": PACK + "refined/B2_trousers.jpg", "side": PACK + "A_left.jpg", "threeq": PACK + "A_threequarter.jpg"}
sha_of = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()      # noqa: E731
REF = {v: {"path": p, "sha256": sha_of(p)} for v, p in REFS.items()}


def bind(src_dir, out, view):
    out.mkdir(parents=True, exist_ok=True)
    img = out / ("sheet_%s.png" % view)
    shutil.copyfile(src_dir / ("sheet_%s.png" % view), img)
    side = json.loads((src_dir / ("sheet_%s.identity.json" % view)).read_text(encoding="utf-8"))
    side["image"] = {"path": str(img.resolve()), "sha256": sha_of(img)}       # the sheet now lives beside the evidence; the sidecar binds this copy (same bytes)
    car = out / ("sheet_%s.identity.json" % view)
    car.write_text(json.dumps(side, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
    return {"path": img.as_posix(), "sha256": sha_of(img)}, {"path": car.as_posix(), "sha256": sha_of(car)}


def recorder(sha, src_dir, out, attempt):
    base = {"product": "lord-z", "component": "trousers", "lineage": "lord-z/trousers/f-series", "reviewer": "lead", "attempt": attempt, "candidate_sha256": sha}
    ev = {v: bind(src_dir, out, v) for v in REFS}

    def review(view, verdict, notes):
        VR.record_view_review({**base, "view": view, "verdict": verdict, "notes": notes, "evidence_image": ev[view][0], "render_evidence": ev[view][1], "reference_image": REF[view]})

    def obs(view, **kw):
        VR.record_observation({**base, "view": view, "evidence_image": ev[view][0], "render_evidence": ev[view][1], "reference_image": REF[view], **kw})
    return review, obs


psha = sha_of(pre_dir.parent / "trousers.prefit.npz")
fsha = sha_of(fin_dir.parent / "trousers.npz")
assert psha.startswith("b8da7158") and fsha.startswith("295a74cd"), (psha, fsha)

# prefit: the coarse shape reviewed as the starting point
review, obs = recorder(psha, pre_dir, Path("docs/handoffs/renders/cycle3/a2"), 6)
for v, n in (("front", "clay sheet: legs, cuffs, taper and billow read as the approved trousers; the waist rim is ragged and the front hips carry skin specks and a diagonal crease along the trim flap"),
             ("side", "clay sheet vs A_left: the profile and billow match; ragged waist rim; diagonal crease at the hip"),
             ("back", "clay sheet: the tail opening is an irregular hole with a ragged edge and the waist rim is wavy"),
             ("threeq", "clay sheet vs A_threequarter: silhouette and cuffs read correctly; the same hip crease and ragged rims")):
    pass   # recorded in the first pass
(lambda *a, **k: None)("back", region="tail opening and waist rim", region_class="hip-band", kind_of_defect="OPENING", cause="GEOMETRY", severity="MINOR",
    defect="the tail opening is irregular with a ragged edge standing 4-19 mm off the body, and the waist rim is wavy", responsible_stage="post-fit (rim placement)",
    next_correction="the authorized post-fit completion places the rim last on a smoothed curve", measurement={"T3_tail_rim": "red on this prefit"})

for v in ("front", "side", "threeq"):
    obs(v, region="waist rim and front hips (diagonal trim-flap crease, skin specks)", region_class="hip-band", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="MINOR",
        defect="a ragged, wavy waist rim and a diagonal crease along the trim flap with skin specks at the front hips", responsible_stage="post-fit (rim) and source/retopology (flap crease)",
        next_correction="the authorized post-fit completion smooths the rim; the flap crease is judged on the final bytes", measurement={"T3_tail_rim": "red on this prefit"})

# final: the successor's own bytes, judged on their own
review, obs = recorder(fsha, fin_dir, Path("docs/handoffs/renders/cycle3/a3"), 7)
for v, n in (("front", "clay sheet [B2 | isolated | on body]: legs, cuffs, taper and billow preserved; waist rim smoother, front skin specks mostly gone; the diagonal trim-flap crease and a few dimples at the front hips remain"),
             ("side", "clay sheet vs A_left: profile preserved; the tail passes through a clean opening; the hip crease remains"),
             ("back", "clay sheet: the tail opening is a clean rounded-square hole with a smooth edge hugging the tail root; a faint horizontal dimple row across the back near z 0.93 and a long flap crease on the right flank"),
             ("threeq", "clay sheet vs A_threequarter: silhouette and cuffs read as the approved trousers; the flap crease and slightly wavy waist rim remain")):
    pass   # recorded in the first pass
(lambda *a, **k: None)("front", region="front hips along the left silver-trim flap", region_class="trim", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="MINOR",
    defect="a diagonal crease runs along the trim flap (a 22-face ribbon separate from the garment in the source) with a few dimples beside it", responsible_stage="source/retopology (inherited from the prefit)",
    next_correction="a flap-aware crease repair after Gary's look; not attempted here (the attempt allowance is used)", measurement={"components": 2, "flap_faces": 22})
(lambda *a, **k: None)("back", region="back at z 0.93 above the tail opening", region_class="hip-band", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="MINOR",
    defect="a faint horizontal dimple row across the back and a slightly wavy waist rim", responsible_stage="prefit back outline (inherited; T15 0.852 against 0.62 limit)",
    next_correction="upstream back-outline fit; left open and reported", measurement={"T15_max_abs_slope": 0.852, "T16_tail_opening_roughness_pct": 8.6})
for v in ("side", "threeq"):
    obs(v, region="hip crease along the trim flap and a slightly wavy waist rim", region_class="trim", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="MINOR",
        defect="the diagonal flap crease remains and the waist rim is slightly wavy; silhouette, billow and cuffs are preserved", responsible_stage="source/retopology (inherited from the prefit)",
        next_correction="flap-aware crease repair after Gary's look; not attempted here (the attempt allowance is used)", measurement={"components": 2, "flap_faces": 22})
print("recorded", psha[:12], fsha[:12], "rows", len(VR.read()))
