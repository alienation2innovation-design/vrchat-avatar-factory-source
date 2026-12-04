"""Compare required-gate measurements of replay reports.  python -B gate_table.py A.json B.json ..."""
import json, sys
KEYS = {"T4_push": ("required_push_max_mm",), "T5_fidelity": ("p95_mm", "max_mm"), "T7_fitted_standoff": ("max_mm",), "T8_outer_envelope": ("outer_max_mm", "samples_over_outer_limit"), "T10b_sample_excess": ("excess_max_mm", "samples_over_cap"),
        "T15_transition_defects": ("max_abs_slope", "worst_direction", "worst_z", "pinches", "ledges"), "T12_crotch_profile": ("join_z_m",), "T16_tail_opening": ("pass",)}
for p in sys.argv[1:]:
    d = json.load(open(p))
    m = d["measurements"]
    print(p.split("/")[-1], "failed:", d["qualification"]["failed_required_gates"])
    for k, f in KEYS.items():
        x = m.get(k, {})
        print("   %-24s pass=%s " % (k, x.get("pass")), {a: (round(x[a], 3) if isinstance(x.get(a), float) else x.get(a)) for a in f})
    t9 = m["T9_cumulative_displacement"]["zones"]
    print("   T9", {z: round(v["max_net_mm"], 1) for z, v in t9.items()})
