"""Read-only, exact plane sections of the saved trousers lineage. Writes no mesh."""
import hashlib
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.phase import silhouette, trousers_instruments

BASE = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle3/a3-finish")
EXPECTED = "e4a135bcbb83fd49e379aa2f0616397d4f6494be3ffcbc4fbcefa0e3959f9a9a"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis-policy", choices=("body", "preserve_garment"))
    parser.add_argument("--output-stem", default="saved-shape-sections")
    args = parser.parse_args()
    assert sha(BASE / "trousers.npz") == EXPECTED
    receipt = json.loads((BASE / "trousers.derivation.json").read_text())
    zs = np.arange(.285, 1.006, .005)
    raw = trousers_instruments.aligned_raw_source(receipt)
    assert raw is not None, "original generation/registration did not verify"
    from tools.phase import s6t_run as run, s6_shell as shell, s6_profile as profile, garment_support
    bd = np.load("C:/s/z1/lod-z2.npz")
    BV, BF = bd["V"].astype(float), bd["F"]
    parts, crotch = garment_support.with_upper_legs(BV, BF, run.body_parts())
    W, inverse, G = run.weld_map(*raw)
    keep, _ = shell.open_generation(W, G, receipt["registration"]["anchors"], None)
    used = np.unique(G[keep])
    parameters = dict(receipt["profile"]["params"])
    if args.axis_policy:
        parameters["axis_policy"] = args.axis_policy
    model = profile.build(W[used], BV, parts, parameters, BF=BF)
    fitted = W.copy()
    fitted[used] = profile.apply(W[used], model)
    report = {"kind": "READ_ONLY_SAVED_GEOMETRY_SECTIONS", "candidate_sha256": EXPECTED,
              "z_m": zs.tolist(), "stages": {}, "note": "Exact outer plane sections; ornaments are included. No aesthetic acceptance threshold or replacement geometry is inferred."}
    report["provenance"] = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__),
            ROOT / "tools/phase/s6_profile.py", ROOT / "tools/phase/s6t_shape.py",
            ROOT / "tools/phase/s6t_run.py", ROOT / "tools/phase/garment_support.py",
            ROOT / "tools/phase/silhouette.py", ROOT / "tools/phase/trousers_instruments.py"]},
        "receipt_sha256": sha(BASE / "trousers.derivation.json"),
        "body_sha256": sha("C:/s/z1/lod-z2.npz")}
    report["profile_parameters"] = parameters
    report["profile_axes"] = {}
    for name, family in model["models"].items():
        report["profile_axes"][name] = {
            "z_m": (family["z0"] + (np.arange(family["nz"]) + .5) * profile.BIN).tolist(),
            "body_axis_mm": (family["ax_b"] * 1000).tolist(),
            "garment_axis_mm": (family["ax_g"] * 1000).tolist(),
            "axis_transfer_mm": ((family.get("ax_fit", family["ax_b"]) - family["ax_g"]) * 1000).tolist()}
    stage_inputs = [("registered_generation", None, raw), ("replayed_profile_only", None, (fitted, G[keep]))] + [
        (name, BASE / name, None) for name in
        ("trousers.source.npz", "trousers.fitted_source.npz", "trousers.prefit.npz", "trousers.npz")]
    for name, path, arrays in stage_inputs:
        if arrays is None:
            with np.load(path) as data:
                arrays = data["V"], data["F"]
        V, F = arrays
        ext = silhouette.slice_extents(V, F, zs)
        report["stages"][name] = {
            "path": str(path or receipt["source_path"]), "sha256": sha(path or receipt["source_path"]),
            "identity_scope": "saved file bytes" if path else "original input file bytes; transformed arrays exist only in memory",
            "triangles": len(F), "extents_mm": {k: np.round(v * 1000, 4).tolist() for k, v in ext.items()}}
        print(name, "sectioned", flush=True)
    final = report["stages"]["trousers.npz"]["extents_mm"]
    report["difference_to_final_mm"] = {}
    for name, row in report["stages"].items():
        report["difference_to_final_mm"][name] = {}
        for bounds in ((.30, .70), (.70, 1.00)):
            mask = (zs >= bounds[0]) & (zs <= bounds[1])
            report["difference_to_final_mm"][name][str(bounds)] = {
                k: float(np.nanmax(np.abs(np.asarray(v)[mask] - np.asarray(final[k])[mask])))
                for k, v in row["extents_mm"].items()}
    out = Path(__file__).with_name(args.output_stem + ".json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["difference_to_final_mm"], indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 8), sharey=True)
    series = [("registered_generation", "Registered Meshy source", "#64748b"),
              ("replayed_profile_only", "After profile fitting", "#d97706"),
              ("trousers.npz", "Baked candidate", "#be123c")]
    for name, label, color in series:
        ext = report["stages"][name]["extents_mm"]
        axes[0].plot(-np.asarray(ext["ymin"]), zs, color=color, label=label)
        axes[1].plot(ext["ymax"], zs, color=color, label=label)
    for name, color in (("L", "#2563eb"), ("R", "#059669")):
        f = report["profile_axes"][name]
        axes[2].plot(np.asarray(f["axis_transfer_mm"])[:, 1], f["z_m"], color=color, label=name + " leg")
    for ax, title, xlabel in zip(axes, ("Front outline", "Back outline", "Forced forward/back axis transfer"),
                                ("Extent (mm)", "Extent (mm)", "Applied centre shift (mm)")):
        ax.set(title=title, xlabel=xlabel, ylim=(.28, .77))
        ax.grid(alpha=.2)
        ax.legend(loc="best", fontsize=8)
    axes[0].set_ylabel("Body-frame height (m)")
    heading = "Fitting correction probe — one stage only" if args.axis_policy == "preserve_garment" else "Why the legs acquire waves: fitting moves cloth rows onto the body's changing axis"
    fig.suptitle(heading + "\nMeasurements only — no new candidate and no visual approval", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out.with_name("wave-origin.png" if args.output_stem == "saved-shape-sections" else args.output_stem + ".png"), dpi=140)


if __name__ == "__main__":
    main()
