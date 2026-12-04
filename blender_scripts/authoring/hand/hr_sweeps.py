"""Hand-only sweep: the hand half of run_sweeps.py, and nothing else.

Stage args: --blend <path> --out <dir> --generation <sha12>
            [--avatar lord-z]

Runs `hand_sweep.run` (graded curl), `run_gestures`, `run_opposition`
through the SAME `deform.HandSkin` measure closures `run_sweeps.run`
builds, then evaluates every gate that reads a `hands.*` fact against
the merged facts. It exists so a hand repair can be measured
before/after without the arm and eye sweeps, whose harness belongs to
other lanes and may be mid-edit. The reports it writes have the same
schema as run_sweeps's, so `certify` could read them.

The blend is opened in memory and never saved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.hand.hr_probe import load  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep  # noqa: E402
from factory.motion.gates import GATE_LIBRARY  # noqa: E402


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--generation", required=True)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    static = skin.static_facts()
    static.pop("strays", None)

    def measure_curl(_s, _d, grade, _leg):
        row = dict(static)
        row.update(skin.measure(at_rest=(float(grade) == 0.0)))
        return row

    def measure_gesture(_s, gesture, _closed):
        row = dict(static)
        row.update(skin.measure(at_rest=(gesture in ("neutral", "open")),
                                is_fist=(gesture == "fist")))
        return row

    def measure_probe(_s, _p, _closed):
        row = dict(static)
        row.update(skin.measure())
        return row

    curl = hand_sweep.run(a.avatar, out, a.generation, armature.name,
                          REPO_ROOT, measure=measure_curl)
    gestures = hand_sweep.run_gestures(a.avatar, out, a.generation,
                                       armature.name, REPO_ROOT,
                                       measure=measure_gesture)
    opposition = hand_sweep.run_opposition(a.avatar, out, a.generation,
                                           armature.name, REPO_ROOT,
                                           measure=measure_probe)
    merged = {}
    for report in (curl, gestures, opposition):
        for key, value in report["facts"]["hands"].items():
            merged.setdefault(key, value)
    # per-report worst where the same fact is in several sweeps
    verdicts = {}
    for name, gate in sorted(GATE_LIBRARY.items()):
        if not any(need.startswith("hands.") for need in gate.needs):
            continue
        per = {}
        for label, report in (("curl", curl), ("gestures", gestures),
                              ("opposition", opposition)):
            row = gate.evaluate(report["facts"])
            if row["status"] != "UNMEASURED":
                per[label] = {k: row.get(k) for k in (
                    "status", "measured", "limit", "basis")}
        verdicts[name] = per
    summary = {"blend": a.blend, "generation": a.generation,
               "static": static,
               "facts": {"curl": curl["facts"]["hands"],
                         "gestures": gestures["facts"]["hands"],
                         "opposition": opposition["facts"]["hands"]},
               "gate_verdicts_by_sweep": verdicts}
    (out / "hand_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    print("<<<HRSWEEPS>>>" + json.dumps(verdicts, default=str) + "<<<END>>>")


if __name__ == "__main__":
    main()
