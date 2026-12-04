"""Rim-gate report (factory.qa.face_rim_gates): (1) the declared open-aperture controls, expected vs measured gates; (2) each carrier GLB given on the command line against the interface's validated apertures.
Host only.  usage: python rimreport.py <out.json> [name=carrier.glb ...]"""
import json
import sys
import tempfile
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from factory.qa import face_rim_gates as G  # noqa: E402
from tests.unit.qa import rim_fixtures as W  # noqa: E402

R = Path(r"C:\Projects\vrchat-avatar-factory")
TOPO = R / "builds/_work/relay-v1/eye-topology-20261007T145716Z/eye-topology.json"
out = {"spec_sha256": G.spec_sha256(), "spec_status": G.GATE_SPEC["status"], "controls": {}, "carriers": {}}
with tempfile.TemporaryDirectory() as td:
    for name, expected in W.EXPECTED.items():
        w = W.write_world(Path(td) / name[:2], name)
        res = G.measure(w["carrier"], w["topology"])
        failed = sorted({g for s in G.SIDES for g, v in res["gates"][s].items() if not v["pass"]})
        out["controls"][name] = {"expected_failed_gates": sorted(expected), "measured_failed_gates": failed, "as_expected": sorted(expected) == failed,
                                 "per_gate": {s: {g: v["pass"] for g, v in res["gates"][s].items()} for s in G.SIDES}}
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    try:
        res = G.measure(path, TOPO)
        out["carriers"][name] = {"carrier": path, "per_gate": {s: {g: {"pass": v["pass"], "violations": v["violations"]} for g, v in res["gates"][s].items()} for s in G.SIDES},
                                 "numbers": {s: {k: res["sides"][s][k] for k in res["sides"][s] if not isinstance(res["sides"][s][k], (list, dict))} for s in G.SIDES}}
    except Exception as exc:                                                    # noqa: BLE001 - reported, never hidden
        out["carriers"][name] = {"carrier": path, "refused": f"{type(exc).__name__}: {exc}"}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True, default=str), encoding="utf-8")
print(json.dumps({k: v["as_expected"] for k, v in out["controls"].items()}, indent=0))
for n, c in out["carriers"].items():
    print(n, c.get("refused") or {s: [g for g, v in c["per_gate"][s].items() if not v["pass"]] for s in c["per_gate"]})
