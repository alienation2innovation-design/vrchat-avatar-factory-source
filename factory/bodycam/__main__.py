"""`python -m factory.bodycam <verb>`.

    verify      run every grounding check and print the working
    recipe     print one view's recipe, or all four
    delta      how many of Gary's thirty cells the camera unlocks
    document   the whole artefact, digested

Exit 0 when the recipe grounds, 1 when a grounding check fails, 2 on a
usage error. A grounding failure exits NON-ZERO on purpose: the whole
point of this package is that a body recipe can be falsified, and a
verifier that reports its own failure as success would be the false
green this project has already paid for three times.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m factory.bodycam")
    parser.add_argument(
        "verb", choices=("verify", "recipe", "delta", "document"))
    parser.add_argument("--view", default=None,
                        help="one of front/three_quarter/side/back")
    parser.add_argument("--region", default="deltoid",
                        help="the region focus `delta` routes through")
    parser.add_argument("--quiet", action="store_true",
                        help="print the summary lines, not the JSON")
    args = parser.parse_args(argv)

    from factory.bodycam import document, recipe

    try:
        if args.verb == "verify":
            body = recipe.verify_body_recipe()
        elif args.verb == "recipe":
            if args.view:
                body = recipe.recipe_for_body_view(args.view)
            else:
                body = {v: recipe.recipe_for_body_view(v)
                        for v in recipe.BODY_VIEW_ORDER}
        elif args.verb == "delta":
            body = document.certifiability_delta(region_focus=args.region)
        else:
            body = document.body_camera_document()
    except recipe.BodyCamError as exc:
        print(f"BODY_RECIPE_UNGROUNDED: {exc}", file=sys.stderr)
        return 1

    if args.quiet and args.verb == "verify":
        for view, record in body["views"].items():
            r = record["recipe"]
            print(f"{view:14s} ortho {r['ortho_scale_m']:.6f} m  "
                  f"{r['resolution'][0]}x{r['resolution'][1]}  "
                  f"{r['mm_per_px']:.4f} mm/px  "
                  f"fill {record['framing']['width_fill']:.3f}w "
                  f"{record['framing']['height_fill']:.3f}h")
        print(f"verdict        {body['verdict']}")
        print("approves       nothing. Gary is the visual gate.")
        return 0

    print(json.dumps(body, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
