"""Read-only: the LIVE per-digit crease census of both assembled hands.

The Blender gate run refuses at the FIRST digit that fails, so one run
names one digit. This probe measures every digit of both hands with the
same options, then replays `landmark_record.joint_signature` -- the gate
itself, not a copy of it -- against each digit's own accepted minima, so
the refusal payload the ruling asks for (digit, detected stations,
prominence values, missing expected joint) exists for all ten.

Run it with the pinned Blender, from the repository root:

    blender --background --factory-startup --python-exit-code 17 \n        --python docs/r14/evidence/lord-z-digit-measurement/live_crease_census.py

Nothing is written to the subject. `measure_tube` is wrapped only to
stop the FIRST failure from hiding the other nine; the wrapper passes
`joint_windows=None` so the measurement is untouched and the gate is
applied afterwards, by the real function, to the real minima.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for extra in (str(REPO), str(REPO / "blender_scripts" / "authoring"),
              str(REPO / "blender_scripts" / "authoring" / "connector")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import lord_z_digit_rig as st            # noqa: E402
from factory.handmap import landmark_record as lr   # noqa: E402

ARGS = {
    "subject": "builds/_work/lord-z-expedited/0.4.7-right-correction/corrected.blend",
    "left": "builds/_work/lord-z-expedited/0.2.1-connectors/left/connector.json",
    "right": "builds/_work/lord-z-expedited/0.2.1-connectors/right/connector.json",
    "left-correction": "builds/_work/lord-z-expedited/0.4.3-left-correction/correction.json",
    "right-correction": "builds/_work/lord-z-expedited/0.4.7-right-correction/correction.json",
    "source": "builds/_vault/generation/meshy/01a08351-4993-74aa-a001-507c767c2df9/model.glb",
    "part": "builds/_work/lord-z-expedited/0.3.2-hand-bake/hand4a-baked.glb",
    "part-side": "Right",
    "part-scale-mm": "142.758714",
    "stations": "240",
    "prominence-mm": "1.0",
    "smooth-stations": "7",
    "selection": "most_distal",
    "joint-windows": "docs/r14/evidence/lord-z-digit-measurement/joint-windows.json",
}

options = st.measurement_options(ARGS)
windows = options.pop("joint_windows")
wsource = options.pop("joint_windows_source")

digest = st.sha256_of(ARGS["subject"])
bpy.ops.wm.open_mainfile(filepath=ARGS["subject"], load_ui=False)
body = bpy.data.objects["Beeruz_Body"]
mesh = body.data
points = np.empty((len(mesh.vertices), 3), dtype=np.float64)
mesh.vertices.foreach_get("co", points.ravel())
adj = st.adjacency(mesh)

real_measure = lr.measure_tube
captured = []


def wrapper(pts, tris, edges, tube, **kw):
    captured.append(tube)
    kw["joint_windows"] = None
    kw["joint_windows_source"] = None
    try:
        return real_measure(pts, tris, edges, tube, **kw)
    except lr.JointMinimaError as exc:
        tube.unmeasured = str(exc)
        return None


out = {"subject": ARGS["subject"], "subject_sha256": digest,
       "options": {k: v for k, v in options.items() if k != "profile_mesh"},
       "joint_windows_source": wsource,
       "windows_t": {d: {j: list(w) for j, w in windows[d].items()}
                     for d in lr.DIGITS},
       "sides": {}}

for side, key in (("Left", "left"), ("Right", "right")):
    connector = json.loads((REPO / ARGS[key]).read_text(encoding="utf-8"))
    report = {}
    side_options = dict(options)
    side_options["profile_mesh"] = st.place_source(
        ARGS, connector, side, points, adj, report)
    del captured[:]
    lr.measure_tube = wrapper
    try:
        st.measure_side(mesh, adj, points, connector, side, digest,
                        {"regions": {}}, side_options)
    except Exception as exc:                       # rows need interiors
        note = "%s: %s" % (type(exc).__name__, exc)
    else:
        note = None
    finally:
        lr.measure_tube = real_measure

    digits = {}
    for tube in captured:
        prof = tube.profile or {}
        stations = int(prof.get("stations", 0))
        floor = prof.get("prominence_floor_m")
        rule = prof.get("prominence_rule")
        minima = prof.get("minima", [])
        accepted = [(m["station_index"], m["perimeter_m"], m["prominence_m"])
                    for m in minima if m["accepted"]]
        row = {
            "stations": stations,
            "valid_stations": prof.get("valid_stations"),
            "length_mm": round(float(prof.get("length_m", 0.0)) * 1000.0, 4),
            "median_perimeter_mm": round(
                float(prof.get("median_perimeter_m", 0.0)) * 1000.0, 4),
            "prominence_floor_mm": None if floor is None else round(floor * 1000.0, 6),
            "prominence_rule": rule,
            "profile_source": prof.get("profile_source"),
            "minima": [{"station_index": m["station_index"],
                        "t": round(lr.station_t(m["station_index"], stations), 6),
                        "perimeter_mm": round(m["perimeter_m"] * 1000.0, 4),
                        "prominence_mm": round(m["prominence_m"] * 1000.0, 4),
                        "accepted": bool(m["accepted"])}
                       for m in minima],
            "unmeasured": getattr(tube, "unmeasured", None),
        }
        try:
            lr.joint_signature(tube, windows[tube.name], accepted, stations,
                               floor, rule, source=wsource)
        except lr.JointMinimaError as exc:
            payload = dict(exc.measurement)
            payload.pop("profile", None)
            payload["detected_prominence_mm"] = [
                round(p * 1000.0, 4)
                for p in payload.get("detected_prominence_m", [])]
            for d in payload.get("detected", []):
                d["perimeter_mm"] = round(d["perimeter_m"] * 1000.0, 4)
                d["prominence_mm"] = round(d["prominence_m"] * 1000.0, 4)
            row["verdict"] = "REFUSED"
            row["message"] = str(exc)
            row["payload"] = payload
        else:
            row["verdict"] = "CLASSIFIED"
            row["signature"] = tube.signature
        digits[tube.name] = row
        print("%-5s %-7s %s %s" % (side, tube.name, row["verdict"],
                                   row.get("message", "")[:120]))
    out["sides"][side] = {"digits": digits, "produce_side_note": note}

(HERE / "live-crease-census.json").write_text(
    json.dumps(out, indent=2, sort_keys=True, default=float) + "\n",
    encoding="utf-8", newline="\n")
print("CREASE_PROBE_OK")
