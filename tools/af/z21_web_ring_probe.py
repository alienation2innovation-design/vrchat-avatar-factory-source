"""The thumb-little web ring, measured. Lead-owned, read-only, host-side.

WHY THIS EXISTS. z21 exhausted every weight lever the scope ruling
allows and left the Right hand at 8 FORBIDDEN_OUTSIDE_COLLAR crossings,
then escalated three options: (A) bounded geometric clearance on the
Right band, (B) re-derive the Right collar consistently with the Left's,
(C) a target ruling. This probe answers A and B by measurement instead
of by choosing between them.

WHAT IT MEASURES, in one pass, with every number reproduced rather than
quoted:

  1. COLLAR DERIVATION SYMMETRY. Both sides' collars are re-derived from
     their own frac=0 rest frame and compared to the frozen allowance by
     `canonical_sha256`. If the digests match, the two collars came from
     one rule and option B has nothing to repair.
  2. WHY THE RIGHT HAS NO index COLLAR. The rest-frame ATTACHMENT rows
     are counted per `attachment_digit` on each hand. A collar the rule
     never seeded is an INPUT difference, not a derivation difference.
  3. THE RESIDUAL, LOCATED. The frozen Right profile is rebuilt and its
     weight digest checked against `g-frozen-controls.json` before any
     conclusion is drawn from it, then the surviving crossings are
     reduced to their distinct triangle pairs.
  4. THE WEB RING. Every triangle bridging `thumb_body` and `little` is
     listed, and the digit fraction of its thumb-side vertices is
     reported at full precision on BOTH hands.

WHAT IT MAY NOT DO. It never writes a weight, never poses Blender, never
edits geometry and never scores a candidate it authored. It is a
measurement of the shipped candidate only.

WHERE IT RUNS. CORRECTED 2026-09-07: this used to say the modules were
not in `m1` and had to be reached in the z21 worktree. That was true when
it was written and stopped being true at the merge (`09357d6`), which
brought `factory.motion.pinchfeasibility` and the z21 tools into `m1`.
It now runs from the main checkout and reproduces every figure
identically. The report still records the file each module was actually
imported from, because the point was never which checkout was expected --
it was that a report should say which bytes answered it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys


def _sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _git(cwd, *args):
    try:
        out = subprocess.run(("git", *args), cwd=str(cwd), check=True,
                             capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def collect():
    from tools.af import z21_collar_override as zco
    from tools.af import z25_evaluated_feasibility as z25
    import tools.af.z21_ring_transition as rt
    from factory.motion import pinchfeasibility as pf
    from factory.motion import topology

    repo, lead = zco.REPO, zco.LEAD
    probe_sha = _sha256(lead / "posed-hand.json")
    pads_sha = _sha256(repo / "docs/r14/evidence/z24-pad-coordinates"
                              "/pad-coordinates.json")
    geom_sha = _sha256(repo / "tests/fixtures/motion"
                              "/zyvrax-thumb-pinch-geometry-8.4.0.json")
    loaded = zco._load()
    coarse, _deform, pads, geom, _cfg, allow = loaded
    frozen = json.loads((repo / "docs/r14/evidence/z21-thumb-cause"
                                "/g-frozen-controls.json").read_bytes())

    report = {
        "schema": "af-z21-web-ring/1",
        "read_only": True,
        "producer": "tools/af/z21_web_ring_probe.py",
        "producer_sha256": _sha256(pathlib.Path(__file__).resolve()),
        "modules_imported_from": {
            "factory.motion.pinchfeasibility": pf.__file__,
            "tools.af.z21_ring_transition": rt.__file__,
        },
        "module_source_tree": str(repo),
        "module_source_commit": _git(repo, "rev-parse", "HEAD"),
        "module_source_branch": _git(repo, "rev-parse", "--abbrev-ref",
                                     "HEAD"),
        "inputs": {
            "posed_hand_sha256": probe_sha,
            "pads_sha256": pads_sha,
            "geometry_sha256": geom_sha,
            "candidate_sha256": allow.get("candidate_sha256"),
            "allowance_rest_source_sha256": allow.get("rest_source_sha256"),
        },
        "input_digests_match_allowance": {
            "rest_source": probe_sha == allow.get("rest_source_sha256"),
            "pads": pads_sha == allow.get("pads_sha256"),
            "geometry": geom_sha == allow.get("geometry_sha256"),
        },
        "sides": {},
    }

    for side in ("Left", "Right"):
        subject = z25._subject(coarse, pads, geom, side,
                               probe_sha256=probe_sha, pads_sha256=pads_sha)
        rest = [row for row in subject["frames"]
                if float(row["frac"]) == 0.0][0]
        measured = pf.analyse_collisions(
            subject["faces"], rest["positions_mm"],
            subject["vertex_region"], subject["vertex_fraction"])

        seams = {}
        for row in measured["intersections"] or []:
            if str(row.get("classification") or "").startswith("ATTACHMENT_"):
                key = str(row.get("attachment_digit"))
                seams[key] = seams.get(key, 0) + 1

        measured["frac"] = 0.0
        derived = pf.build_collar_allowance(
            measured, subject["faces"], subject["vertex_region"],
            subject["vertex_fraction"])
        frozen_side = allow["sides"][side]

        spec = rt.PROPOSED[side]
        prep = rt._prepare(loaded, side, spec["hops"])
        subject2, _chains, joints, allowance, p0, editable, nbrs = prep
        after = rt.smooth(p0, editable, nbrs, spec["strength"],
                          spec["iterations"])
        digest = rt.weight_digest(after)
        scored = rt.measure(subject2, joints, after, allowance, side)
        residual = {k: v for k, v in scored["forbidden"].items()
                    if v["thumb_present"]}

        pairs = {}
        for (pair_key, frac), row in residual.items():
            entry = pairs.setdefault(str(pair_key),
                                     {"frames": [], "digit": row["digit"],
                                      "vertices": row["vertices"]})
            entry["frames"].append(frac)

        region = subject["vertex_region"]
        fraction = subject["vertex_fraction"]
        web_triangles = []
        web_thumb_side = set()
        for item in topology.triangulate(subject["faces"]):
            vertices = [int(v) for v in item[0]]
            regions = {region.get(v) for v in vertices}
            if "thumb_body" in regions and "little" in regions:
                web_triangles.append([
                    {"vertex": v, "region": region.get(v),
                     "fraction": fraction.get(v)} for v in vertices])
                web_thumb_side.update(
                    v for v in vertices if region.get(v) == "thumb_body")
        ring = sorted(fraction[v] for v in web_thumb_side
                      if v in fraction and fraction[v] is not None)
        all_thumb = sorted(
            fraction[v] for v in fraction
            if region.get(v) == "thumb_body" and fraction[v] is not None)

        report["sides"][side] = {
            "rest_attachment_rows_by_digit": seams,
            "collar_counts_rederived": derived["counts"],
            "collar_counts_frozen": frozen_side["counts"],
            "collar_canonical_sha256_matches_frozen": (
                derived.get("canonical_sha256")
                == frozen_side.get("canonical_sha256")),
            "frozen_profile": {"cap_baseline": rt.BASELINE[side],
                               "transition": spec},
            "weight_digest": digest,
            "weight_digest_matches_frozen": (
                digest == frozen[side]["weight_digest"]),
            "thumb_involved": len(residual),
            "thumb_involved_recorded": (
                frozen[side]["measured"]["thumb_involved"]),
            "residual_distinct_triangle_pairs": pairs,
            "web": {
                "bridging_triangle_count": len(web_triangles),
                "thumb_side_vertex_count": len(web_thumb_side),
                "thumb_side_fraction_min": ring[0] if ring else None,
                "thumb_side_fraction_max": ring[-1] if ring else None,
                "thumb_side_fraction_spread": (
                    (ring[-1] - ring[0]) if ring else None),
                "thumb_side_all_above_cut": (
                    bool(ring) and ring[0] > pf.DISTAL_FRACTION),
                "cut": pf.DISTAL_FRACTION,
                "triangles": web_triangles,
            },
            "thumb_body_fraction_range": {
                "count": len(all_thumb),
                "distinct": len(set(all_thumb)),
                "min": all_thumb[0] if all_thumb else None,
                "max": all_thumb[-1] if all_thumb else None,
            },
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    report = collect()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8", newline="\n")
    for side, row in report["sides"].items():
        print("=== {0}".format(side))
        print("   rest attachment rows by digit: {0}".format(
            row["rest_attachment_rows_by_digit"]))
        print("   collar re-derived {0} / frozen {1} / canonical match "
              "{2}".format(row["collar_counts_rederived"],
                           row["collar_counts_frozen"],
                           row["collar_canonical_sha256_matches_frozen"]))
        print("   weight digest matches frozen: {0}   thumb_involved {1} "
              "(recorded {2})".format(row["weight_digest_matches_frozen"],
                                      row["thumb_involved"],
                                      row["thumb_involved_recorded"]))
        web = row["web"]
        print("   web: {0} bridging triangles, {1} thumb-side vertices, "
              "fraction {2:.9f}..{3:.9f} spread {4:.3e}, all above the "
              "{5} cut: {6}".format(
                  web["bridging_triangle_count"],
                  web["thumb_side_vertex_count"],
                  web["thumb_side_fraction_min"],
                  web["thumb_side_fraction_max"],
                  web["thumb_side_fraction_spread"], web["cut"],
                  web["thumb_side_all_above_cut"]))
    print("wrote {0}".format(args.json))
    return 0


if __name__ == "__main__":
    sys.exit(main())
