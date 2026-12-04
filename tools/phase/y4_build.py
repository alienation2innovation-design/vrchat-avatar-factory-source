"""Y4 driver: build every Void Pharaoh garment piece on the finished body, gate it, write the pieces + textures + the assemble spec for tools/phase/s8_assemble.py (via tools/phase/ship_chain.py --pieces).

    python -m tools.phase.y4_build <out_dir> [--body-npz C:/s/y1/lod-r4.npz]

Pieces and materials (Unity slot order): cloth_green (trousers, brocade albedo + normal), cloth_black (sash, tails), cloth_panel (front panel, sigil albedo), gold (rope, panel frame, collar, bands, bezels, hoops),
gem (emeralds).  The vest (pack B6) is NOT built: a labelled blockout stays a separate approval.

Gates written to <out_dir>/gates.json (all hard):
  per piece: exact clearance to the body >= 2.0 mm (vertices + face centres), 0 self crossings, 0 crossings with the body;
  cloth on the trousers: >= 3.0 mm from the trouser shell, 0 crossings with it;
  union: 0 crossings between any two garment pieces except the declared seated pairs (gem in its bezel);
  trousers: garment_independence <= tools.phase.garment_independence.INDEPENDENCE_MAX, curvature-variance smoothness not worse than the K1 shell it was derived from;
  budget: garment triangles; total with the 35,090-triangle body must stay under the PC Good limit (70,000) in the dated contract.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import self_intersection as SI  # noqa: E402
from tools.phase import garment_independence as GI  # noqa: E402
from tools.phase import surface_distance as SD, y4_cloth as CLOTH, y4_garments as GAR, y4_jewelry as JEW, y4_textures as TEX  # noqa: E402

SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
HAREM = SHIP / "pieces-r3" / "harem.npz"
HOOPS = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/garments/j5k")
SEATED = {("armband_left_gem", "armband_left_bezel"), ("armband_right_gem", "armband_right_bezel"), ("wrist_left_gem", "wrist_left_bezel"), ("wrist_right_gem", "wrist_right_bezel"),
          ("ankle_left_gem", "ankle_left_bezel"), ("ankle_right_gem", "ankle_right_bezel"), ("gorget_gems", "gorget_bezels"), ("forehead_gem", "forehead_bezel")}
BODY_TRIS = 35090
GOOD_LIMIT = 70000


def merge(parts):
    Vs, Fs, base = [], [], 0
    for V, F in parts:
        Vs.append(V)
        Fs.append(F + base)
        base += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def curvature_std(V, F):
    h, _ = GI.curvature_field(V, F)
    bnd = GAR.GS.boundary_mask(F, len(V))
    h = np.where(bnd, np.nan, h)
    return float(np.nanstd(h))


def main(argv=None):
    from tools.phase import writer_gate
    writer_gate.begin(__file__)            # STOP S1: retired shell writer; refuses unless AF_PROXY_TOOL=1
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--body-npz", default="C:/s/y1/lod-r4.npz")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    body = GAR.load_body(a.body_npz)
    BV, BF = body
    TEX.main([str(out / "textures")])
    pieces = {}
    # trousers
    t = GAR.trousers(body, str(HAREM))
    shell = t["_shell"]
    pieces["trousers"] = {"V": t["V"], "F": t["F"], "UV": t["UV"], "material": "cloth_green"}
    # cloth
    s = CLOTH.sash(body, shell)
    c = s.pop("_centre")
    s.pop("_polar")
    pieces["sash"] = s
    ta = CLOTH.tails(body, shell, c)
    pol = ta.pop("_polar")
    paths = ta.pop("_paths")
    pieces["sash_tails"] = ta
    pieces["sash_rope"] = CLOTH.rope(body, shell, c, pol, paths)
    pan, rim = CLOTH.panel(body, shell)
    pieces["panel"] = pan
    pieces["panel_rim"] = rim
    # jewelry
    pieces.update(JEW.bands(body))
    pieces.update(JEW.gorget(body))
    pieces.update(JEW.forehead())
    for n in ("ear-hoop-left-v1", "ear-hoop-right-v1"):
        z = np.load(HOOPS / (n + ".npz"))
        pieces[n.replace("-v1", "").replace("-", "_")] = {"V": z["V"].astype(float), "F": z["F"].reshape(-1, 3).astype(np.int64), "material": "gold"}
    # ---- gates
    md = SD.MeshDistance(BV, BF, per_face=6)
    mds = SD.MeshDistance(*shell, per_face=6)
    base_cross = SI.census(BV, BF)["crossing_pairs"]
    sh_cross = SI.census(*shell)["crossing_pairs"]
    rep = {"pieces": {}, "union": {}, "budget": {}}
    cloth_on_shell = {"sash", "sash_tails", "sash_rope", "panel"}
    for name, p in pieces.items():
        V, F = p["V"], p["F"]
        if name == "trousers":                                   # the UV-split copy is geometrically the shell; judge the shell (coincident seam vertices read as crossings)
            V, F = shell
        d = np.concatenate([md.distance(V), md.distance(V[F].mean(axis=1))]) * 1000
        own = SI.census(V, F)["crossing_pairs"]
        both = SI.census(np.vstack([BV, V]), np.vstack([BF, F + len(BV)]))["crossing_pairs"] - base_cross - own
        row = {"tris": int(len(p["F"])), "material": p["material"], "body_clearance_min_mm": round(float(d.min()), 2), "self_crossings": int(own), "body_crossings": int(both)}
        ok = d.min() >= 2.0 and own == 0 and both == 0
        if name in cloth_on_shell:
            ds = np.concatenate([mds.distance(V), mds.distance(V[F].mean(axis=1))]) * 1000
            xs = SI.census(np.vstack([shell[0], V]), np.vstack([shell[1], F + len(shell[0])]))["crossing_pairs"] - sh_cross - own
            row.update({"trouser_clearance_min_mm": round(float(ds.min()), 2), "trouser_crossings": int(xs)})
            ok = ok and ds.min() >= 3.0 and xs == 0
        if name == "trousers":
            ind = GI.garment_independence(shell[0], shell[1], BV, BF)[0]
            k1 = np.load(HAREM)
            cs_new, cs_k1 = curvature_std(*shell), curvature_std(k1["V"].astype(float), k1["F"].reshape(-1, 3).astype(np.int64))
            row.update({"independence": round(float(ind), 3), "independence_max": GI.INDEPENDENCE_MAX, "curvature_std": round(cs_new, 3), "curvature_std_k1": round(cs_k1, 3)})
            from tools.phase import y4_trouser_rings as RINGS
            wg = RINGS.waviness_gate(shell[0])
            row.update({"ring_waviness_worst": round(wg["worst_waviness"], 4), "ring_waviness_max": wg["max_waviness"], "ring_dev_to_B2_profile_mm": round(wg["worst_dev_mm"], 2), "ring_dev_max_mm": wg["max_dev_mm"], "rings_read": wg["rings"]})
            ok = ok and ind <= GI.INDEPENDENCE_MAX and cs_new <= cs_k1 and wg["pass"]
        row["pass"] = bool(ok)
        rep["pieces"][name] = row
    # union crossings
    names = list(pieces)
    allV, allF = merge([(pieces[n]["V"], pieces[n]["F"]) for n in names])
    own_sum = sum(rep["pieces"][n]["self_crossings"] for n in names)
    union_cross = None
    # declared seated pairs are the only allowed contacts: count crossings between every OTHER pair
    cross_pairs = []
    for i, ni in enumerate(names):
        for nj in names[i + 1:]:
            if (ni, nj) in SEATED or (nj, ni) in SEATED:
                continue
            Vi, Fi = shell if ni == "trousers" else (pieces[ni]["V"], pieces[ni]["F"])
            Vj, Fj = shell if nj == "trousers" else (pieces[nj]["V"], pieces[nj]["F"])
            lo, hi = np.minimum(Vi.min(0), Vj.min(0)), np.maximum(Vi.max(0), Vj.max(0))
            if (Vi.min(0) > Vj.max(0) + 0.002).any() or (Vj.min(0) > Vi.max(0) + 0.002).any():
                continue
            x = SI.census(np.vstack([Vi, Vj]), np.vstack([Fi, Fj + len(Vi)]))["crossing_pairs"] - rep["pieces"][ni]["self_crossings"] - rep["pieces"][nj]["self_crossings"]
            if x:
                cross_pairs.append((ni, nj, int(x)))
    rep["union"] = {"crossing_pairs_excluding_seated": cross_pairs, "pass": not cross_pairs}
    tris = sum(len(p["F"]) for p in pieces.values())
    rep["budget"] = {"garment_triangles": int(tris), "body_triangles": BODY_TRIS, "total": int(tris + BODY_TRIS), "pc_good_limit": GOOD_LIMIT, "pass": bool(tris + BODY_TRIS <= GOOD_LIMIT)}
    rep["all_pass"] = bool(all(r["pass"] for r in rep["pieces"].values()) and rep["union"]["pass"] and rep["budget"]["pass"])
    # ---- write pieces + assemble spec
    pdir = out / "pieces"
    pdir.mkdir(exist_ok=True)
    spec_pieces = []
    for name, p in pieces.items():
        data = {"V": p["V"], "F": p["F"]}
        if "UV" in p:
            data["UV"] = p["UV"]
        np.savez(pdir / (name + ".npz"), **data)
        spec_pieces.append({"npz": str((pdir / (name + ".npz")).resolve()).replace("\\", "/"), "name": name, "material": p["material"]})
    tex = (out / "textures").resolve()
    spec = {"albedo": str(SHIP / "textures-r3" / "albedo-SW2.png").replace("\\", "/"), "normal": str(SHIP / "textures-r3" / "body-normal-lod.png").replace("\\", "/"),
            "label": "skin SW2 (final); Void Pharaoh garments (pack approved by Gary 2026-10-20, chronicle gary:void-pharaoh-pack-approval-2026-10-20); vest not built",
            "pieces": spec_pieces,
            "materials": {"cloth_green": {"color": [0.08, 0.30, 0.18], "rough": 0.8, "albedo": str(tex / "trousers_albedo.png").replace("\\", "/"), "normal": str(tex / "trousers_normal.png").replace("\\", "/")},
                          "cloth_black": {"color": [0.03, 0.03, 0.035], "rough": 0.9},
                          "cloth_panel": {"color": [0.03, 0.03, 0.035], "rough": 0.85, "albedo": str(tex / "panel_albedo.png").replace("\\", "/")},
                          "gold": {"color": [0.85, 0.62, 0.18], "metallic": 1.0, "rough": 0.3},
                          "gem": {"color": [0.06, 0.55, 0.3], "rough": 0.12}}}
    (out / "assemble.template.json").write_text(json.dumps(spec, indent=1), encoding="utf-8", newline="\n")
    (out / "gates.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"all_pass": rep["all_pass"], "budget": rep["budget"], "union": rep["union"], "failing": [n for n, r in rep["pieces"].items() if not r["pass"]]}, indent=1))
    return rep


if __name__ == "__main__":
    main()
