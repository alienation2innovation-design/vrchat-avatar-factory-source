"""Record the visible rejection of f4 (and the two earlier attempts of the lineage) as candidate-bound observations, from the ACTUAL rendered boards viewed by the Lead on 2026-10-24.

Run from the repo root:  python docs/r14/evidence/f4/visual-regression/record_f4_observations.py   (idempotent: refuses to run twice)
The boards are the 4-up matched boards (B2 sheet | D | f3 | f4) under builds/_work/.../pieces-f4/boards-compare/; copies are committed under docs/handoffs/renders/f4/.
"""
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, ".")
from tools.phase import visual_review as VR   # noqa: E402

SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/boards-compare")
OUT = Path("docs/handoffs/renders/f4")
PACK = "assets/reference/lord-z/outfit-packs/void-pharaoh-v1/"
F4 = "e373b63d411e9969a2d7bf867e6b5f28a8766351c9bb6144e40781be598ce8b0"
F3 = "ef043554be6fdd5c3edfa9536ed4d5557c3cd0621251c4a4b62e91ffe1c3577d"
D = "6737d9169bb638c3644d3b59c23232e37bc58c2f1827b8c17789558d374e19ce"
LIN = "lord-z/trousers/f-series"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def img(src):
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / Path(src).name
    if not dst.exists():
        shutil.copyfile(src, dst)
    return {"path": dst.as_posix(), "sha256": sha(dst)}


def ref(rel):
    return {"path": PACK + rel, "sha256": sha(PACK + rel)}


if VR.read():
    sys.exit("observations already recorded")

EV = {"front": img(SHIP / "cmp4_solo_front.png"), "side": img(SHIP / "cmp4_solo_side.png"), "back": img(SHIP / "cmp4_solo_back.png"), "threeq": img(SHIP / "cmp4_solo_threeq.png"),
      "full_front": img(SHIP / "cmp4_full_front.png"), "tail": img(SHIP / "cmp4_tail_back.png")}
REF = {"front": ref("refined/B2_trousers.jpg"), "back": ref("refined/B2_trousers.jpg"), "side": ref("A_left.jpg"), "threeq": ref("A_threequarter.jpg"), "tail": ref("A_back.jpg")}
BASE = {"product": "lord-z", "component": "trousers", "lineage": LIN, "reviewer": "lead"}


def review(cand, attempt, view, verdict, notes, ev=None):
    VR.record_view_review({**BASE, "candidate_sha256": cand, "attempt": attempt, "view": view, "verdict": verdict, "notes": notes, "evidence_image": ev or EV[view], "reference_image": REF[view]})


def obs(cand, attempt, view, **kw):
    ev = kw.pop("ev", None)
    VR.record_observation({**BASE, "candidate_sha256": cand, "attempt": attempt, "view": view, "evidence_image": ev or EV[view], "reference_image": REF[view], **kw})


# ---------------- f4 (attempt 3) ----------------
for v, note in (("front", "matched 4-up board B2 | D | f3 | f4, trousers only, front; compared silhouette, volume, transition, waist and trim to the B2 sheet"),
                ("side", "matched board vs the pack's fitted left view A_left (B2 has no side view); compared depth profile and transitions"),
                ("back", "matched board B2 back | D | f3 | f4; compared silhouette, tail opening, flaps and trim"),
                ("threeq", "matched board vs the pack's A_threequarter; compared the hip transition and the waist tube")):
    review(F4, 3, v, "DEFECTS", note)
obs(F4, 3, "front", region="both flanks z 0.80-0.815 (hip to waist)", region_class="hip-transition", kind_of_defect="SHELF", cause="GEOMETRY", severity="SERIOUS",
    defect="abrupt lip on both flanks: the half-width drops 24 mm in 15 mm of height (218.6 -> 194.5, slope -1.87) and the flank hangs out as a ledge above the hip; B2 tapers gently from hip to waist with no step",
    responsible_stage="s6_profile.apply (leg/pelvis ring-family position lerp over 0.795-0.83, +42 mm overshoot at z 0.81), then s6t_shape fade_out 0.806-0.815 and the hybrid law z_zero .806 -> z_full .815 (stage-trace/)",
    next_correction="intent-bound smooth ease 0.78 -> 0.95 (no fade, slope <= 0.62), ring-family window and hybrid law moved to the fitted zone",
    measurement={"gate": "T15_transition_defects", "L": -1.82, "R": -1.69, "worst_z": 0.81}, notes="T11 passed this candidate because its range stopped at z 0.80 and it gated excess over a reference")
obs(F4, 3, "front", region="waist tube z 0.95-1.0656 above the shelf", region_class="waist-placement", kind_of_defect="PLACEMENT", cause="GEOMETRY", severity="SERIOUS",
    defect="a tall plain dark tube (the constructed waist strip) rises 10-42 mm above where the approved pack puts the top of the black band; the trousers read as high-waisted columns, not the pack's low wrap",
    responsible_stage="rim target: s6t_landmarks RIM_R navel + 7 mm (superseded assumption) and s6t_waist strip", next_correction="rim 1.012 at the source band cut, no constructed strip (intent anchors)",
    measurement={"gate": "T13 band clause", "rim_above_band_top_mm": [10, 42]})
obs(F4, 3, "side", region="mid-height z 0.80-0.83, front and back faces", region_class="hip-transition", kind_of_defect="SHELF", cause="GEOMETRY", severity="SERIOUS",
    defect="visible step across the side view at hip height: depth falls from 268 mm to 208 mm over 30 mm (slope -2.7) and the surface above is a column; the pack's side view shows a continuous easing",
    responsible_stage="s6_profile.apply (depth after the profile fit drops 5.7 mm/mm) and the shape table's depth target", next_correction="depth target ramps raw -> body + hug over the same 0.78-0.95 interval",
    measurement={"gate": "T15_transition_defects", "B": -2.09, "worst_z": 0.81})
obs(F4, 3, "back", region="tail opening and the flaps beside it, z 0.80-0.95", region_class="tail-opening", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="SERIOUS", ev=EV["tail"],
    defect="ragged, crumpled edges around the tail opening and along the hip flaps; a torn horizontal ledge at both hips",
    responsible_stage="inherited from the layered folded flaps of the generation and amplified by decimation and layer_cap (stage-trace/tail_rough.json: plane-fit residual p90 0.578 -> 0.683 -> 0.807 mm; edges over 60 deg 7.2% -> 15.2%)",
    next_correction="opening-roughness gate against the source, protect the flap topology through decimation", measurement={"gate": "opening_defects", "p90_mm": 0.807, "source_p90_mm": 0.578})
obs(F4, 3, "back", region="gold trim along the flap edges", region_class="trim", kind_of_defect="TRIM_DISTORTION", cause="GEOMETRY", severity="SERIOUS",
    defect="the gold flap trim is torn and smeared into streaks where the layers were compressed; B2 shows a crisp continuous border",
    responsible_stage="s6t_envelope layer_cap compression of thin layered vertices (not gold-specific; stage-trace/ trim p95 neighbour discontinuity 10.6 mm gold vs 8.4 mm other)", next_correction="trim layers excluded from layer_cap compression or compressed as one slab")
obs(F4, 3, "threeq", region="hip ring all round and the waist column", region_class="hip-transition", kind_of_defect="SHELF", cause="GEOMETRY", severity="SERIOUS",
    defect="a ledge ring runs around the hip with a straight column above it: the garment is a balloon with a chimney, not a balloon that narrows into the waist as in the pack",
    responsible_stage="same as the front shelf (hybrid law ramp 9 mm wide)", next_correction="see the front shelf")
obs(F4, 3, "front", region="whole garment surface", region_class="appearance", kind_of_defect="TEXTURE", cause="TEXTURE", severity="MINOR", ev=EV["full_front"],
    defect="the cloth reads dark and matte with a coarse lattice; B2 is bright emerald with a fine weave and sheen. Diagnosed separately from the geometry: finishing work, not spent on a failed coarse shape",
    responsible_stage="bake / albedo atlas (trousers_albedo.png) and material setup", next_correction="after the coarse shape is accepted: albedo contrast and weave detail from the source texture")
obs(F4, 3, "front", region="inner legs between the thighs z 0.49-0.83", region_class="crotch-bridge", kind_of_defect="OTHER", cause="GEOMETRY", severity="MINOR",
    defect="ragged web between the legs; the allowed crotch bridge should read as clean cloth, T12 measures the lowest midline cloth at 0.487",
    responsible_stage="retopology of the generation's thigh billow filling the midline slab", next_correction="T12 against the B2 crotch profile (unchanged)")

# ---------------- earlier attempts of the lineage (loop guard) ----------------
review(D, 1, "front", "DEFECTS", "Gary's verdict relayed 2026-10-24: 'The pants have big bulges out the sides. The pants are so far down the waist.'; the matched board confirms both")
obs(D, 1, "front", region="hips and sides z 0.60-0.78", region_class="hip-transition", kind_of_defect="SHELF", cause="GEOMETRY", severity="SERIOUS",
    defect="hoop ledge out of the sides (lateral 247 mm at z 0.72 against the sheet's 232 and the body's 200) with a cliff above it (slope -2.2)", responsible_stage="s6_profile leg-family envelope", next_correction="shape to the sheet profile (done in f4)")
obs(D, 1, "front", region="waist rim z 0.897", region_class="waist-placement", kind_of_defect="PLACEMENT", cause="GEOMETRY", severity="SERIOUS",
    defect="rim 0.161 m below the navel and 79-91 mm below the pack's band hem: bare skin under the band", responsible_stage="registration z_top 1.02 and the planar z_band cut", next_correction="landmark registration (done in f3)")
review(F3, 2, "front", "DEFECTS", "matched board B2 | D | f3 | f4 front: shelves gone laterally, waist at the navel, but a tall plain tube; back ledge")
obs(F3, 2, "back", region="hip level at the back z 0.79-0.87", region_class="hip-transition", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="SERIOUS", ev=EV["back"],
    defect="ragged ledge with fringe across the back at hip height, torn flaps beside the tail port (back slope 3.7 at z 0.85)", responsible_stage="s6t_envelope layer_cap and flap compression", next_correction="layer handling (f4 reduced it, did not remove it)")
print("recorded", len(VR.read()), "rows")
