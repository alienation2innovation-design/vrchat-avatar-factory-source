"""Source-to-target feasibility for the Lord Z cuff: can the Meshy cuff carry the exact candidate04 appearance?

No network, no credits.  Reads the Blender outputs of `blender_scripts/qa/lordz_cuff_feasibility_views.py`
(candidate04 appearance sampled in UV, source and candidate views) and the source ring measurement, writes the hash-bound
`feasibility.json` plus montages into the evidence directory.  The state itself is DERIVED by
`cuff_gate.feasibility_state`, never typed in.

    python tools/lordz_cuff_feasibility.py --work <dir with the Blender outputs> [--repo <worktree>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EVID = "docs/r14/evidence/lord-z-sale/cuff-feasibility-20261012"
CENSUS_DIR = "docs/r14/evidence/lord-z-sale/cuff-source-census-20261012"
#: what candidate04 shows on the cuff (read from its textured views, both sides): all of it is material on a smooth coarse band
TARGET_MATERIAL = [
    ("black_band_ground", "the black ground of the band"),
    ("gold_edge_lines", "thin gold lines along both rims (painted; the source supplies the rim rings under them)"),
    ("central_faceted_green_diamond", "the faceted green diamond with its dots; texture and flat normals, no modeled relief"),
    ("crescent_ornaments", "the two gold crescents flanking the diamond"),
    ("side_gems", "the two small green gems flanking the diamond"),
]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def panel(rings, rim, band_len):
    """The ring-free panel (mm from the band's distal rim) between the two source rings that bracket the band centre."""
    centre = rim + band_len / 2
    rs = sorted(rings, key=lambda r: r["station_mm"])
    below = [r for r in rs if r["station_mm"] < centre]
    above = [r for r in rs if r["station_mm"] >= centre]
    a, b = below[-1], above[0]
    return [round(a["station_mm"] + a["width_mm"] / 2 - rim, 2), round(b["station_mm"] - b["width_mm"] / 2 - rim, 2)], (a, b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--repo", default=str(ROOT))
    a = ap.parse_args(argv)
    repo, work = Path(a.repo), Path(a.work)
    from PIL import Image
    from factory.generation.providers.meshy import cuff_gate as G

    out_dir = repo / EVID
    out_dir.mkdir(parents=True, exist_ok=True)
    feats = json.loads((repo / CENSUS_DIR / "source-features.json").read_text("utf-8"))
    census = json.loads((repo / CENSUS_DIR / "census.json").read_text("utf-8"))
    sides = {}
    for side in ("Left", "Right"):
        app = json.loads((work / f"candidate-{side}-appearance.json").read_text("utf-8"))
        f = feats[side]
        rim = float(f["clean_range_mm"][0])
        rings = [{"station_mm": round(r["station_mm"], 2), "width_mm": round(r["width_mm"], 2), "height_mm": round(r["height_mm"], 2)} for r in f["rings"]]
        pan, (ra, rb) = panel(rings, rim, app["band_length_mm"])
        gem, motif = app["green_gem_zone_mm_p1_p99"], app["motif_zone_mm_from_distal_rim_p1_p99"]
        sides[side] = {
            "candidate04_band_length_mm": app["band_length_mm"], "candidate04_motif_zone_mm": motif, "candidate04_green_gem_zone_mm": gem,
            "candidate04_geometry": f"coarse band of {app['faces']} faces in the body mesh; no ring or diamond relief in its clay or wireframe views",
            "source_clean_range_mm": f["clean_range_mm"], "source_rim_station_mm": rim, "source_rings": rings,
            "source_panel_rings": [ra["station_mm"], rb["station_mm"]], "source_panel_mm_from_rim": pan,
            "gem_zone_margin_mm": {"distal": round(gem[0] - pan[0], 2), "proximal": round(pan[1] - gem[1], 2)},
            "texture_over_ring_mm": {"distal": round(max(0.0, pan[0] - motif[0]), 2), "proximal": round(max(0.0, motif[1] - pan[1]), 2),
                                     "meaning": "crescent tips laid over the raised ring relief; material over relief, not required form; checked visually in the next candidate"},
            "ragged_rim_bands_mm_source_defect": f["ragged_rim_bands_mm"],
            "target_geometry_requirements": [
                {"id": "band_form", "why": "candidate04 is worn on a short fitted band", "source_counterpart": "band_form" if f.get("clean_range_mm") else None},
                {"id": "layered_ring_structure", "why": "modeled layered rings (the source's raised ring bands are form evidence only; Codex: the smoothed ridges are weak)",
                 "source_counterpart": "raised_ring_bands" if len(rings) >= 3 else None},
                # Codex 2026-10-12 NO-GO of cuff candidate 1: a high-quality cuff needs the ornament as MODELED geometry; the source has none of it and
                # Blender (mechanics only) may not invent it; flat texture relief cannot stand in for it
                {"id": "modeled_gold_edge_rims", "why": "clean modeled gold rims at both ends (the source rims are ragged defects)", "source_counterpart": None},
                {"id": "modeled_faceted_diamond_with_raised_bezel", "why": "the central Astral Diamond as a faceted gem in a raised bezel", "source_counterpart": None},
                {"id": "modeled_side_gems", "why": "two restrained side gems", "source_counterpart": None},
                {"id": "modeled_gold_crescent_structure", "why": "the gold crescents flanking the diamond", "source_counterpart": None}],
            "material_features": [{"id": i, "what": w, "realisation": "material"} for i, w in TARGET_MATERIAL],
            "unresolved_visible_form": ["Astral Diamond ornament exists in the source only as flat material (candidate04) / absent geometry"],
            "candidate04_class_fractions_negative_control_note": app["colour_fraction"],
        }
    feas = {"schema": "af-cuff-feasibility/1", "sides": sides}
    state, why = G.feasibility_state(feas)
    feas.update({"derived_state": state, "reasons": why, "derived_by": "factory.generation.providers.meshy.cuff_gate.feasibility_state",
                 "ruling_2026_10_12": "EXISTING_SOURCE_USABLE_FOR_COMPLETE_CUFF is false: the Meshy source is usable only for band proportions, wrist fit and ring-form evidence; it lacks the modeled Astral Diamond form, and Blender mechanics-only work cannot invent it",
                 "feasibility_candidate_1": "cuff candidate 1 (retopology + candidate04 appearance overlay) is preserved as DIAGNOSTIC_FEASIBILITY_NO_GO: bell flare, smoothed rings, decal ornament, inherited ragged edges",
                 "conditions_for_the_next_candidate": [
                     "a cuff-only generation (one cuff, never mirrored) whose OWN 3D result has the ornament as modeled geometry, inspected before any Blender work",
                     "Blender then does retopology, fit, UVs, weights and deformation only; no redesign, no invented ornament",
                     "sit at the wrist per the placement rule and show it on the approved hands in matched textured, clay and wireframe views"],
                 "ragged_rims": "source defect (census ragged_rim_bands_mm); faithful cleanup is required and neither rim is a target feature",
                 "source_green_motif": "legacy leaf appearance: negative control only; neither preserved nor consulted for the target",
                 "inputs": {"source_features_sha256": sha(repo / CENSUS_DIR / "source-features.json"), "census_sha256": sha(repo / CENSUS_DIR / "census.json")}})
    # montages (copies of the Blender renders, 320 px per view)
    W = 320
    for who, kinds in (("source", ("clay", "wire")), ("candidate", ("textured", "clay", "wire"))):
        for side in ("Left", "Right"):
            im = Image.new("RGB", (W * 4, W * len(kinds)))
            for r, k in enumerate(kinds):
                for c, az in enumerate(("az000", "az090", "az180", "az270")):
                    im.paste(Image.open(work / f"{who}-{side}-{k}-{az}.png").convert("RGB").resize((W, W)), (c * W, r * W))
            name = f"{who if who == 'source' else 'candidate04'}-{side}-{'-'.join(kinds)}.png"
            im.save(out_dir / name, optimize=True)
            feas.setdefault("montages", {})[name] = sha(out_dir / name)
    for n in ("candidate-Left-appearance.json", "candidate-Right-appearance.json", "source-Left-profile.json", "source-Right-profile.json",
              "candidate-Left-profile.json", "candidate-Right-profile.json"):
        shutil.copy(work / n, out_dir / n)
        feas.setdefault("blender_outputs", {})[n] = sha(out_dir / n)
    feas["tool"] = "blender_scripts/qa/lordz_cuff_feasibility_views.py"
    (out_dir / "feasibility.json").write_text(json.dumps(feas, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps({"state": state, "reasons": why, "feasibility_sha256": sha(out_dir / "feasibility.json"),
                      "panels": {s: sides[s]["source_panel_mm_from_rim"] for s in sides}, "gem_margins": {s: sides[s]["gem_zone_margin_mm"] for s in sides},
                      "texture_over_ring": {s: sides[s]["texture_over_ring_mm"] for s in sides}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
