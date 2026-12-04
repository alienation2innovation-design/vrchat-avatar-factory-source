"""The connector blueprint: what a human and a worker both have to see.

Gary's direction names it: cut plane, ordered seam loop with NUMBERED
vertices, local coordinate axes, bone and joint landmarks, overlap and
collar boundaries, protected geometry, circumference and dimensions, UV
and weighting boundaries.

WHY IT IS DRAWN FROM THE JSON AND NOT RENDERED IN BLENDER. The
blueprint's job is to show what the connector ARTIFACT says, so that a
disagreement between the artifact and the geometry is visible rather
than hidden. A picture rendered from the mesh would show the mesh and
would agree with itself no matter what the connector recorded.

It emits SVG, which is text: it diffs, it scales, and it needs no
plotting library this repo does not have.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

W, H = 1180, 760
PAD = 60


def _esc(text):
    return html.escape(str(text))


def _digest(connector, authority):
    """A bound authority's digest, or a legible absence.

    Never a KeyError and never a blank: a blueprint with an empty cell
    where a digest belongs is read as "no digest was needed here".
    """
    block = connector.get(authority)
    if not isinstance(block, dict):
        return "UNBOUND"
    sha = block.get("sha256")
    if not isinstance(sha, str) or not sha:
        return "UNBOUND"
    return sha[:16] + "..."


def _scale(points, box):
    """Fit (x, y) points into a box, returning a mapping function."""
    x0, y0, x1, y1 = box
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    k = min(x1 - x0, y1 - y0) / span
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    def to_px(p):
        # SVG y grows downward; the connector's +v grows up.
        return (mx + (p[0] - cx) * k, my - (p[1] - cy) * k)

    return to_px, k


def render(connector):
    """Return the blueprint as an SVG string."""
    loop = connector["seam_loop"]
    local = loop["local_coordinates"]
    count = loop["vertex_count"]
    dims = connector["dimensions"]
    collar = connector["collar"]
    mask = connector["transition_mask"]
    frame = connector["frame"]
    anatomy = frame.get("anatomy") or {}

    flat = [(p[0], p[1]) for p in local]
    to_px, k = _scale(flat, (PAD, PAD + 30, PAD + 470, PAD + 500))

    out = []
    add = out.append
    add('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
        'viewBox="0 0 %d %d" font-family="ui-monospace,Menlo,Consolas,'
        'monospace">' % (W, H, W, H))
    add('<rect width="%d" height="%d" fill="#12141a"/>' % (W, H))
    add('<text x="%d" y="34" fill="#e8e6e3" font-size="19">%s</text>'
        % (PAD, _esc(connector["connector_id"])))
    add('<text x="%d" y="54" fill="#8b93a7" font-size="12">CANONICAL '
        'INTERFACE &#8212; the body defines it; the replacement '
        'terminates in an exact copy</text>' % PAD)

    # ---- panel 1: the seam loop, looking down the limb axis ---------
    add('<text x="%d" y="%d" fill="#8b93a7" font-size="12">SEAM LOOP, '
        'viewed along +normal (distal). %d vertices.</text>'
        % (PAD, PAD + 18, count))

    origin_px = to_px((0.0, 0.0))
    for radius_mm in (20, 40, 60):
        add('<circle cx="%.2f" cy="%.2f" r="%.2f" fill="none" '
            'stroke="#242833" stroke-width="1"/>'
            % (origin_px[0], origin_px[1], radius_mm / 1000.0 * k))

    path = " ".join(
        ("M" if i == 0 else "L") + "%.2f %.2f" % to_px(p)
        for i, p in enumerate(flat))
    add('<path d="%s Z" fill="#1b2740" stroke="#4d9de0" '
        'stroke-width="2"/>' % path)

    for i, p in enumerate(flat):
        x, y = to_px(p)
        first = (i == 0)
        add('<circle cx="%.2f" cy="%.2f" r="%s" fill="%s"/>'
            % (x, y, "5" if first else "2.6",
               "#ffd166" if first else "#4d9de0"))
        # Number every vertex if the ring is small, else every fifth,
        # plus vertex zero always: an unlabelled ring cannot be checked
        # against the part's, which is the whole point of the drawing.
        if first or count <= 32 or i % 5 == 0:
            nx, ny = to_px((p[0] * 1.13, p[1] * 1.13))
            add('<text x="%.2f" y="%.2f" fill="%s" font-size="%s" '
                'text-anchor="middle">%d</text>'
                % (nx, ny + 3, "#ffd166" if first else "#6f7a92",
                   "12" if first else "9", i))

    # local axes
    for label, vec, colour in (("+u", (1.0, 0.0), "#e07a5f"),
                               ("+v", (0.0, 1.0), "#81b29a")):
        tip = (vec[0] * 0.055, vec[1] * 0.055)
        tx, ty = to_px(tip)
        add('<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f" stroke="%s" '
            'stroke-width="1.6"/>' % (origin_px[0], origin_px[1], tx, ty,
                                      colour))
        add('<text x="%.2f" y="%.2f" fill="%s" font-size="12">%s</text>'
            % (tx + 6, ty + 4, colour, label))

    thumb = anatomy.get("thumb")
    if thumb:
        uv = thumb["direction_local_uv"]
        norm = math.hypot(uv[0], uv[1]) or 1.0
        tip = (uv[0] / norm * 0.072, uv[1] / norm * 0.072)
        tx, ty = to_px(tip)
        add('<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f" stroke="#c77dff"'
            ' stroke-width="2" stroke-dasharray="5 3"/>'
            % (origin_px[0], origin_px[1], tx, ty))
        add('<text x="%.2f" y="%.2f" fill="#c77dff" font-size="11">thumb '
            '(%s)</text>' % (tx + 6, ty + 4, _esc(thumb["bone"])))

    add('<text x="%d" y="%d" fill="#8b93a7" font-size="11">vertex 0 is '
        'the loop vertex whose angle about +normal is closest to '
        '+u</text>' % (PAD, PAD + 522))
    add('<text x="%d" y="%d" fill="#8b93a7" font-size="11">a shifted '
        'anchor rotates every correspondence by a constant and still '
        'passes a count check</text>' % (PAD, PAD + 540))

    # ---- panel 2: the elevation, showing the collar and the zones ---
    left = 600
    top = PAD + 40
    band = 300
    add('<text x="%d" y="%d" fill="#8b93a7" font-size="12">ELEVATION '
        'along the limb axis</text>' % (left, PAD + 18))

    lo = mask["from_station_m"] * 1000.0
    hi = mask["to_station_m"] * 1000.0
    total = (hi - lo)
    span_px = 380.0
    body_px = 110.0

    def station_px(mm):
        return left + body_px + (mm - lo) / (total or 1.0) * span_px

    zones = [
        (lo - 46.0, lo, "#2a2f3d", "#8b93a7", "BODY, FROZEN"),
        (lo, hi, "#1b2740", "#4d9de0", "COLLAR / ADAPTER  %.0f mm"
         % collar["overlap_depth_mm"]),
        (hi, hi + 46.0, "#2b2233", "#c77dff", "APPROVED HAND, FROZEN"),
    ]
    for a, b, fill, stroke, label in zones:
        x0, x1 = station_px(a), station_px(b)
        add('<rect x="%.2f" y="%d" width="%.2f" height="%d" fill="%s" '
            'stroke="%s" stroke-width="1.5"/>'
            % (x0, top, x1 - x0, band * 0.36, fill, stroke))
        add('<text x="%.2f" y="%d" fill="%s" font-size="10" '
            'text-anchor="middle">%s</text>'
            % ((x0 + x1) / 2.0, top + band * 0.36 + 16, stroke,
               _esc(label)))

    seam_x = station_px(lo)
    add('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#ffd166" '
        'stroke-width="2.5"/>' % (seam_x, top - 14, seam_x,
                                  top + band * 0.36 + 26))
    add('<text x="%.2f" y="%d" fill="#ffd166" font-size="11" '
        'text-anchor="middle">CANONICAL SEAM</text>'
        % (seam_x, top - 20))

    for level in range(collar["rings"] + 1):
        x = station_px(lo + total * level / collar["rings"])
        add('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#33507a" '
            'stroke-width="1"/>' % (x, top, x, top + band * 0.36))
    add('<text x="%.2f" y="%d" fill="#6f7a92" font-size="10">%d collar '
        'rings, %.2f mm apart</text>'
        % (station_px(lo) + 4, top + band * 0.36 - 8, collar["rings"],
           collar["ring_spacing_mm"]))

    # ---- the numbers ------------------------------------------------
    rows = [
        ("region / side", "%s / %s" % (connector["region"],
                                       connector["side"])),
        ("bones", "%s -> %s" % (connector["bones"]["parent"],
                                connector["bones"]["child"])),
        ("station", "%.1f mm from %s head"
         % (frame["bone_relative"]["station_m"] * 1000.0,
            frame["bone_relative"]["bone"])),
        ("seam vertices", str(count)),
        ("circumference", "%.3f mm" % dims["circumference_mm"]),
        ("principal", "%.2f x %.2f mm" % tuple(dims["principal_mm"])),
        ("collar depth", "%.1f mm" % collar["overlap_depth_mm"]),
        ("outward follows order",
         str(loop["winding"]["outward_follows_stored_order"])),
        ("seam weights", "%d rows, normalised"
         % len(loop.get("weights") or [])),
        ("shape keys at seam",
         str(len(loop.get("shape_key_participation") or {}))),
        # TWO AUTHORITIES, NEVER ONE "BODY" (ruling 3). This printed a
        # single "body digest" read straight off `connector
        # ["source_body"]["sha256"]`, unguarded -- so the blueprint
        # reproduced the exact ambiguity the receipt is now forbidden to
        # carry, and crashed outright on a receipt that did not have it.
        # THE GUARD IS THE FIX, NOT THE FIELD NAMES. This read
        # `connector["source_body"]["sha256"]` unguarded and raised a
        # KeyError on any receipt without it. It was briefly changed to
        # print a two-authority split; that model is REJECTED
        # (`quarantine/unauthorized-m4-2026-09-16/INCIDENT.md`), so the
        # row is back to the field the ratified schema defines -- and it
        # is still guarded, because a blueprint that crashes on an
        # unexpected receipt tells the reader nothing, and one with a
        # blank cell where a digest belongs reads as "no digest was
        # needed here".
        ("body digest", _digest(connector, "source_body")),
        ("content digest", connector["content_digest"][:16] + "..."),
    ]
    y = top + band * 0.36 + 60
    add('<text x="%d" y="%.2f" fill="#8b93a7" font-size="12">RECORDED'
        '</text>' % (left, y))
    y += 20
    for label, value in rows:
        add('<text x="%d" y="%.2f" fill="#6f7a92" font-size="11">%s</text>'
            % (left, y, _esc(label)))
        add('<text x="%d" y="%.2f" fill="#e8e6e3" font-size="11">%s</text>'
            % (left + 190, y, _esc(value)))
        y += 17

    add('</svg>')
    return "\n".join(out)


def write(connector_path, out_path):
    connector = json.loads(Path(connector_path).read_text(encoding="utf-8"))
    svg = render(connector)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(svg, encoding="utf-8", newline="\n")
    return out_path


if __name__ == "__main__":
    import sys
    print(write(sys.argv[1], sys.argv[2]))
