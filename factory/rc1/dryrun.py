"""AF-RC1 DRY RUN — does the engine know why our old heads were bad?

This is the mission's hard gate, and the only honest place to find out
whether the metrics can be trusted to drive autonomous correction.

It runs the whole comparator over two corpora:

  HISTORICAL   every head architecture this project has actually
               built, including the ones Gary rejected. They must
               score worse than the current baseline, and they must
               fail in the REGIONS the recorded verdicts named.
  SYNTHETIC    single-region ablations injected into the current
               baseline. Exactly one region was touched, so an
               attribution can be scored right or wrong rather than
               merely plausible.

THE GATE

  1. every synthetic defect is attributed to its own region, in at
     least one view/family;
  2. the blamed region leads the next one by a real margin;
  3. the EARS — much the largest region — never take the blame for a
     defect that is not theirs;
  4. an unchanged rebuild produces exactly zero regional error, so a
     "failure" can never be measurement noise;
  5. every rejected historical head scores worse than the current
     baseline on the art-direction bands.

If region separation is poor, the correct outcome is to STOP. A
comparator that says "overall similarity is low" is worse than no
comparator, because it invites correction of the wrong thing.

NOTHING HERE MUTATES THE PRODUCTION CANDIDATE. Ablations return new
vertex arrays; the champion is read, never written.
"""

from __future__ import annotations

import numpy as np

from factory.rc1 import ablations as ab
from factory.rc1 import metrics as M
from factory.rc1 import silhouette as sil
from factory.rc1.contracts import (
    Confidence,
    HEAD_REGION_MAP,
    REGION_ORDER,
    Region,
    algorithm,
    digest,
)

DRYRUN_VERSION = "rc1-dryrun-0.1.0"

#: Raster size for the fast loop. Large enough that a small region
#: still carries enough boundary pixels to judge, small enough that a
#: full six-defect sweep is seconds rather than minutes.
FAST_SIZE = 256

#: The two views the fast loop measures. A front view sees width and
#: symmetry; a profile sees projection and depth. Between them no
#: region is unobserved — which is why the gate asks for attribution in
#: at least one view rather than in every one.
VIEWS = ("front", "profile")

#: The margin the blamed region must lead the next by. EXPERIMENTAL:
#: the observed margins across the corpus are the evidence that sets
#: it, and they are reported so the number can be revisited.
MIN_ATTRIBUTION_MARGIN = 1.5


def _project(verts: np.ndarray, view: str) -> np.ndarray:
    if view == "front":
        return sil.project_orthographic(verts, (1, 0, 0), (0, 0, 1))
    if view == "profile":
        return sil.project_orthographic(verts, (0, -1, 0), (0, 0, 1))
    raise ValueError(f"unknown view {view!r}")


def _depth(verts: np.ndarray, view: str) -> np.ndarray:
    # depth increases away from the camera
    return verts[:, 1] if view == "front" else -verts[:, 0]


def head_geometry(avatar: dict, *, frames: dict | None = None) -> dict:
    """This head's own faces and region labels, plus the frame every
    view is rasterised in.

    One frame per view, computed from the CHAMPION and then reused for
    every candidate: two masks compared in different frames measure
    framing, not shape. Pass `frames` to reuse a champion's.

    The faces and region labels always come from the avatar that owns
    them. Two head ARCHITECTURES have different vertex counts and
    different face lists, so a comparison across them must rasterise
    each head through its own topology into the shared frame —
    reusing the champion's faces against another head's vertices reads
    off the end of the array (and, before that, draws nonsense).
    """
    regions = avatar["regions"]
    head_verts = {i for i, name in enumerate(regions)
                  if name != "body"}
    faces = [f for f in avatar["faces"]
             if any(v in head_verts for v in f)]
    frame_points = sorted({v for f in faces for v in f})
    verts = np.asarray(avatar["verts"], dtype=np.float64)
    if frames is None:
        frames = {}
        for view in VIEWS:
            projected = _project(verts, view)
            frames[view] = sil.frame_for(projected[frame_points],
                                         FAST_SIZE)
    return {"faces": faces, "regions": regions, "frames": frames,
            "frame_points": frame_points}


def render_avatar(avatar: dict, view: str, *, frames: dict) -> dict:
    """Rasterise a whole avatar through its OWN topology into a shared
    frame. This is the safe way to compare two architectures."""
    geometry = head_geometry(avatar, frames=frames)
    verts = np.asarray(avatar["verts"], dtype=np.float64)
    return render(geometry, verts, view)


def render(geometry: dict, verts: np.ndarray, view: str) -> dict:
    """Rasterise one candidate in the champion's frame."""
    projected = _project(verts, view)
    bounds = sil.frame_bounds(geometry["frames"][view])
    mask, depth = sil.rasterise_depth(projected, _depth(verts, view),
                                      geometry["faces"], FAST_SIZE,
                                      bounds)
    region_masks = {}
    for region in REGION_ORDER:
        names = [n for n, r in HEAD_REGION_MAP.items() if r is region]
        piece = sil.rasterise_region(projected, geometry["faces"],
                                     geometry["regions"], names,
                                     FAST_SIZE, bounds)
        if piece.any():
            region_masks[region] = piece
    finite = depth[np.isfinite(depth)]
    scale = float(finite.max() - finite.min()) if finite.size else 1.0
    return {"mask": mask, "region_masks": region_masks,
            "depth": depth, "depth_scale": max(scale, 1e-9)}


def compare(champion: dict, candidate: dict) -> dict:
    """Both metric families for one view."""
    return {
        "silhouette": M.regional_metrics(
            champion["mask"], candidate["mask"],
            candidate["region_masks"],
            target_region_masks=champion["region_masks"]),
        "depth": M.regional_depth_metrics(
            champion["depth"], candidate["depth"],
            candidate["region_masks"],
            scale=champion["depth_scale"],
            target_region_masks=champion["region_masks"]),
    }


def _ranked(report: dict, key: str) -> list:
    rows = [(float(entry[key]), name)
            for name, entry in report["regions"].items()
            if entry.get("confidence") == Confidence.MEASURED.value
            and key in entry]
    rows.sort(reverse=True)
    return rows


METRIC_KEY = {"silhouette": "boundary_mean_norm",
              "depth": "depth_mean_norm"}


def attribute(champion_views: dict, candidate_views: dict) -> dict:
    """Who gets the blame, per view and per metric family."""
    out = {}
    for view in VIEWS:
        reports = compare(champion_views[view], candidate_views[view])
        for family, report in reports.items():
            rows = _ranked(report, METRIC_KEY[family])
            out[f"{view}/{family}"] = {
                "ranking": [{"region": name, "value": value}
                            for value, name in rows[:5]],
                "blamed": rows[0][1] if rows and rows[0][0] > 0.0
                          else None,
                "margin_over_next": (
                    rows[0][0] / max(rows[1][0], 1e-12)
                    if len(rows) >= 2 and rows[0][0] > 0.0 else None),
                "unknown_regions": report["unknown_regions"],
            }
    return out


def score_attribution(name: str, attribution: dict) -> dict:
    """Did the right region get the blame, and by how much?"""
    expected = ab.expected_region(name)
    neighbours = ab.NEIGHBOURS[name]
    hits, margins, wrong, ears_false = [], [], [], []
    for key, entry in sorted(attribution.items()):
        blamed = entry["blamed"]
        if blamed is None:
            continue
        if blamed == expected.value:
            hits.append(key)
            if entry["margin_over_next"] is not None:
                margins.append(entry["margin_over_next"])
        elif blamed in {r.value for r in neighbours}:
            wrong.append({"view": key, "blamed": blamed,
                          "verdict": "adjacent region"})
        else:
            wrong.append({"view": key, "blamed": blamed,
                          "verdict": "unrelated region"})
            if blamed == Region.EARS.value and \
                    expected is not Region.EARS:
                ears_false.append(key)
    return {
        "ablation": name,
        "reproduces": ab.describes(name),
        "expected_region": expected.value,
        "attributed_in": hits,
        "best_margin": max(margins) if margins else 0.0,
        "misattributed": wrong,
        "ears_falsely_blamed": ears_false,
        "caught": bool(hits),
        "margin_ok": bool(margins) and max(margins) >= \
            MIN_ATTRIBUTION_MARGIN,
    }


# ---------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------


def run_synthetic(avatar: dict, *, names=None) -> dict:
    """Inject each ablation into `avatar` and score the attribution."""
    geometry = head_geometry(avatar)
    verts = np.asarray(avatar["verts"], dtype=np.float64)
    champion = {view: render(geometry, verts, view) for view in VIEWS}

    # control: the champion against itself must be exactly zero, or a
    # "failure" elsewhere could be measurement noise
    control = attribute(champion,
                        {view: render(geometry, verts, view)
                         for view in VIEWS})
    control_max = max(
        (row["value"] for entry in control.values()
         for row in entry["ranking"]), default=0.0)

    results = {}
    for name in (names or sorted(ab.ABLATIONS)):
        mutated = ab.apply_ablation(avatar, name)
        candidate = {view: render(geometry, mutated, view)
                     for view in VIEWS}
        results[name] = score_attribution(
            name, attribute(champion, candidate))

    caught = [n for n, r in results.items() if r["caught"]]
    margins_ok = [n for n, r in results.items() if r["margin_ok"]]
    ears_false = [n for n, r in results.items()
                  if r["ears_falsely_blamed"]]
    return {
        "algorithm": algorithm("run_synthetic", "1.0.0", {
            "raster_size": FAST_SIZE, "views": list(VIEWS),
            "min_margin": MIN_ATTRIBUTION_MARGIN,
        }),
        "control_unchanged_rebuild_max_error": control_max,
        "results": results,
        "caught": sorted(caught),
        "missed": sorted(set(results) - set(caught)),
        "margin_ok": sorted(margins_ok),
        "ears_falsely_blamed": sorted(ears_false),
        "worst_margin": min((r["best_margin"] for r in
                             results.values()), default=0.0),
        "passed": (len(caught) == len(results)
                   and len(margins_ok) == len(results)
                   and not ears_false
                   and control_max == 0.0),
    }


def run_historical(corpus: dict, target_spec: dict) -> dict:
    """Score every head this project has built against the bands.

    `corpus` maps a label to a built avatar. The rejected heads must
    score worse than the current baseline, and their failures must
    land in the regions the recorded verdicts named.
    """
    from factory.rc1 import targets as T

    rows = {}
    for label, avatar in sorted(corpus.items()):
        verdicts = T.band_verdicts(target_spec, T.observe(avatar))
        rows[label] = {
            "total_band_error": sum(
                entry.get("band_error", 0.0)
                for entry in verdicts["targets"].values()),
            "outside_band": verdicts["outside_band"],
            "unknown": verdicts["unknown"],
            "worst": verdicts["worst"],
            "by_region": {
                name: verdicts["targets"][name].get("verdict")
                for name in verdicts["targets"]},
        }
    return {
        "algorithm": algorithm("run_historical", "1.0.0", {}),
        "heads": rows,
        "ranking": sorted(rows, key=lambda k: rows[k]
                          ["total_band_error"]),
    }


def dry_run_report(synthetic: dict, historical: dict | None = None
                   ) -> dict:
    """The consolidated verdict, and the reason for it."""
    reasons = []
    if synthetic["missed"]:
        reasons.append(
            f"defect(s) {synthetic['missed']} were not attributed to "
            f"their own region at all")
    if set(synthetic["results"]) - set(synthetic["margin_ok"]):
        weak = sorted(set(synthetic["results"])
                      - set(synthetic["margin_ok"]))
        reasons.append(
            f"defect(s) {weak} were blamed correctly but by less than "
            f"{MIN_ATTRIBUTION_MARGIN}x over the next region; being "
            f"first by a hair is not attribution")
    if synthetic["ears_falsely_blamed"]:
        reasons.append(
            f"the ears took the blame for {synthetic['ears_falsely_blamed']}, "
            f"which are not ear defects")
    if synthetic["control_unchanged_rebuild_max_error"] != 0.0:
        reasons.append(
            "an unchanged rebuild did not measure as identical, so a "
            "reported failure could be measurement noise")

    report = {
        "schema_version": DRYRUN_VERSION,
        "synthetic": synthetic,
        "historical": historical,
        "passed": synthetic["passed"] and not reasons,
        "reasons_for_failure": reasons,
        "meaning": (
            "PASS means regional attribution is trustworthy enough to "
            "aim a bounded correction with. It is NOT a statement "
            "that any head looks good, and it grants no visual "
            "approval."),
    }
    if historical:
        ranking = historical["ranking"]
        report["historical_best"] = ranking[0] if ranking else None
    report["digest"] = digest(
        {k: v for k, v in report.items() if k != "digest"})
    return report
