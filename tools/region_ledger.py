"""Overnight ledger entries for one Part B region: the declared budget deviation (when budget.json disagrees with the density window) and the region handover event.

    python -m tools.region_ledger --region upper-arms-elbows --iteration v1-upper-arms-elbows2 --headline "..."
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import region_defs as RD  # noqa: E402
from factory.chronicle.writer import Chronicle  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--headline", required=True)
    a = ap.parse_args(argv)
    budget = json.loads((REPO / "contracts/components/lord-z/budget.json").read_text("utf-8"))
    row = next((r for r in budget["rows"] if r["component_id"] == a.region), None)
    params = json.loads((REPO / f"contracts/source/lord-z-{a.region}-parameters.json").read_text("utf-8"))["parameters"]
    win = params["allocation"]["window"]
    man_p = RD.evidence_dir(a.region, a.iteration) / "manifest.json"
    man = json.loads(man_p.read_text("utf-8"))
    c = Chronicle(REPO, "lord-z")
    out = {}
    if row and not (win[0] <= row["triangles"] <= win[1]):
        ev, _ = c.append("note", actor_type="lead", status="REPORTED", logical_key=f"deviation:{a.region}:triangle-allocation-vs-budget-json-20261019",
                         headline=f"DECLARED DEVIATION (overnight order): contracts/components/lord-z/budget.json allocates {a.region} {row['triangles']} triangles; it is built against the density window {win[0]}-{win[1]} (target {params['allocation']['target_tris']}, "
                                  f"edge {params['allocation']['target_edge_m'] * 1000:.2f} mm) from neck_region.allocation_from_neighbour (the torso's frozen triangles-per-m2 window on this region's source area). The contract file is NOT edited; Gary confirms the contract update.",
                         label="DECLARED_DEVIATION_PENDING_GARY", contract="contracts/components/lord-z/budget.json", stale_value=row["triangles"], density_window=win, scope=f"overnight {a.region}", no_second_writer=True)
        out["deviation"] = ev["seq"]
    ev, _ = c.append("note", actor_type="lead", status="REPORTED", logical_key=f"handover:overnight:{a.region}:{a.iteration}",
                     headline=f"OVERNIGHT {a.region} {a.iteration}: {a.headline}", label="DIAGNOSTIC_NOT_PROMOTABLE", candidate_sha256=man["candidate"]["sha256"], scope=f"overnight {a.region}", no_second_writer=True,
                     subject={"path": str(man_p.relative_to(REPO)).replace("\\", "/"), "sha256": hashlib.sha256(man_p.read_bytes()).hexdigest()})
    out["handover"] = ev["seq"]
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
