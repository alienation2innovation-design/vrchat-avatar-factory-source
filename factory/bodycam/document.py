"""Everything this package can state, as one digested artefact.

Plus the ONE measurement that decides whether shipping the recipe is
worth anything: how many of Gary's thirty cells actually become
certifiable.

That measurement is why this module exists rather than the report just
asserting a number. `factory/packet/` is READ-ONLY to this lane, so the
count is obtained by driving the packet's own `driver.packet()` with
this package's recipe substituted for the refusal — a temporary, scoped
substitution that is undone in a `finally`, never a patch to the file.
The driver is the thing that decides certifiability, so asking the
driver is the only answer that is evidence rather than reasoning.

WHAT IT FOUND, AND IT CORRECTS THIS LANE'S BRIEF

The brief says the body half is blocked by the missing camera and NOT
by the rejected-artefact column, and offers as proof that
`--region deltoid` moves the certifiable count from 6 to 6. The same
experiment run the other way round gives the same answer: a grounded
body camera, with routing left as it is, ALSO moves the count from 6 to
6. Both blockers are real and they are AND-ed, so testing either one
alone exonerates the other by construction.
"""

from __future__ import annotations

import hashlib
import json

from factory.bodycam import recipe, sources

DOCUMENT_VERSION = "af-bodycam-document-0.1.0"

#: The regions the packet routes a BODY cell through. Not transcribed:
#: `region_effect()` sweeps every region the packet declares and reports
#: which ones move the count, so a region list edited elsewhere shows up
#: here as a different row rather than as a stale constant.
__all__ = ["DOCUMENT_VERSION", "digest", "region_effect",
           "certifiability_delta", "body_camera_document"]


def digest(body) -> str:
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"),
                   default=str).encode("utf-8")).hexdigest()


def _grounded_recipe_shim():
    """`cameras.recipe_for_view`, with the four body refusals replaced
    by this package's grounded recipe.

    Returns the callable; the caller installs and removes it. Nothing
    under `factory/packet/` is written.
    """
    from factory.packet import cameras

    real = cameras.recipe_for_view

    def shim(view: str) -> dict:
        record = real(view)
        if record.get("grounded"):
            return record
        return recipe.recipe_for_body_view(view)

    return cameras, real, shim


def _certifiable(region_focus=None) -> dict:
    from factory.packet import driver
    census = driver.packet(region_focus=region_focus)["census"]
    return {
        "count": census["certifiable_cell_count"],
        "cells": list(census["cells_with_a_certifiable_pair"]),
        "ungrounded_camera_cells": len(
            census.get("ungrounded_camera_cells", [])),
    }


def region_effect() -> dict:
    """Every region the packet declares, with and without the camera.

    The negative control for the headline claim. If the camera were the
    only blocker, the `with_camera` column would move for every region
    including the ones that route a body cell nowhere; if the region
    were the only blocker, the `baseline` column would move. Neither
    does, which is what makes the conjunction the finding rather than an
    interpretation.
    """
    from factory.packet.contracts import BriefRegion

    cameras, real, shim = _grounded_recipe_shim()
    rows = {}
    try:
        for region in [r.value for r in BriefRegion]:
            cameras.recipe_for_view = real
            base = _certifiable(region)
            cameras.recipe_for_view = shim
            withcam = _certifiable(region)
            rows[region] = {
                "baseline_certifiable": base["count"],
                "with_body_camera_certifiable": withcam["count"],
                "delta": withcam["count"] - base["count"],
            }
    finally:
        cameras.recipe_for_view = real
    return rows


def certifiability_delta(region_focus: str = "deltoid") -> dict:
    """The 2x2. Four runs of the packet's own driver, no reasoning."""
    cameras, real, shim = _grounded_recipe_shim()
    try:
        cameras.recipe_for_view = real
        neither = _certifiable(None)
        region_only = _certifiable(region_focus)
        cameras.recipe_for_view = shim
        camera_only = _certifiable(None)
        both = _certifiable(region_focus)
    finally:
        cameras.recipe_for_view = real

    body_cells = sorted(c for c in both["cells"] if c.startswith("body:"))
    still_refused = sorted(
        c for c in _all_body_cells() if c not in set(both["cells"]))
    return {
        "region_focus_used": region_focus,
        "neither": neither,
        "region_only": region_only,
        "camera_only": camera_only,
        "both": both,
        "body_cells_unlocked": body_cells,
        "body_cells_still_refused": still_refused,
        "verdict": (
            "CONJUNCTIVE. The camera alone moves the certifiable count "
            f"from {neither['count']} to {camera_only['count']} and the "
            f"region alone from {neither['count']} to "
            f"{region_only['count']}; together they move it to "
            f"{both['count']}. The brief's `--region deltoid` result of "
            "6 to 6 is therefore not evidence that routing is innocent — "
            "it is what two AND-ed blockers look like when either one is "
            "tested with the other still standing. Shipping this recipe "
            "on its own changes Gary's packet by zero cells."),
        "what_it_does_not_unlock": (
            "the four `body:*:arms_down` cells stay refused, and not "
            "for a camera reason: `arms_down` drives an axis no contract "
            "declares, so `deformharness.reachability` returns "
            "BLOCKED_CONTRACT for every rigged leg. That is the packet "
            "driver's finding 3 and it is the Lead's, via "
            "contracts/anatomy/lord-zyvrax.json."),
    }


def _all_body_cells() -> list:
    from factory.motion.deformharness import BODY_POSES
    from factory.packet.contracts import BODY_VIEWS
    return [f"body:{v}:{p}" for v in BODY_VIEWS for p in BODY_POSES]


def body_camera_document() -> dict:
    body = {
        "schema": "af-bodycam-document/1",
        "version": DOCUMENT_VERSION,
        "lane": "z14-body-camera",
        "source_digests": sources.source_digests(),
        "verification": recipe.verify_body_recipe(),
        "certifiability": certifiability_delta(),
        "region_sweep": region_effect(),
        "three_quarter": {
            "camera_can_be_grounded": True,
            "camera_grounding": (
                "the exact bisector of two grounded world directions, "
                "zero free parameters, 45.000 deg to each"),
            "may_be_certified_against_artwork": False,
            "why_not": recipe.recipe_for_body_view("three_quarter")[
                "why_not_certifiable_against_artwork"],
            "rendered_is_not_certified": (
                "RENDERED and CERTIFIED are different claims and this "
                "column is the place they would be blurred. A 3/4 board "
                "is a real picture a human can judge silhouette and "
                "structure from, and it is not evidence against the "
                "concept sheet, in any region, ever."),
        },
        "renders_nothing": (
            "no Blender is opened, no .blend is read, no bpy is "
            "imported."),
        "authors_no_geometry": True,
        "approves": "nothing. Gary is the visual gate.",
    }
    body["document_digest"] = digest(
        {k: v for k, v in body.items() if k != "document_digest"})
    return body
