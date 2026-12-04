"""Add a DIAGNOSTIC candidate variant to the AF Review (viewer-only; NOT an assemble, build or test).

    python builds/_work/arm-v4-lanes/unity-review/add_variant.py --name fist-limits --blend <blend> --fbx <fbx> \
        [--label "fist limits"] [--purpose "..."] [--human-limits <json>] [--textures <dir>]
    python builds/_work/arm-v4-lanes/unity-review/add_variant.py --name canda --label candA --purpose "..." \
        --blend builds/_work/arm-v4-lanes/elbow-fix/candA/candidate.blend --from-blend     # prepares + exports the FBX first

What it does (all inside the review project's Assets/AFReview/Variants/<name>/):
  1. hashes the blend and FBX, copies the FBX and its textures in, writes `diagnostic-manifest.json` (a COPY of
     manifests/lord-z-arm-v4.json, read-only source, marked diagnostic_only, aimed at the variant folder, with
     rig.human_limits optionally overridden), and the receipt `receipt.json` (diagnostic_only=true) through
     factory.limbs.armprocess verb `diagnostic-review`;
  2. writes `request.json` last. An open review editor imports it within ~1 s (AFReviewDiagnostic.cs builds the Humanoid
     viewer prefab with the assembly's own humanoid builder) and the running review picks the candidate up within 2 s.
     With no editor on the project it runs the import headless under the Unity lease (queues behind other lanes).
The variant is UNAPPROVED and every delivery gate refuses it (factory build, factory test, human-test, certify-release,
publish staging, af-avatar assemble). Names are immutable: a new content gets a new name.

--human-limits: a JSON list (or {"human_limits": [...]}) of {human, dof, min, max[, center|shift, why]} entries in the
manifest's own schema; entries replace the base manifest's entry for the same (human, dof) and the rest are kept.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import REPO, TOOLS, PROJECT, WORK  # noqa: E402
from factory.limbs import armdiagnostic, armprocess  # noqa: E402

HERE = WORK
TEMPLATE = "manifests/lord-z-arm-v4.json"          # read-only; the current candidate's own humanoid description


def write_lf(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def load_limits(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = doc["human_limits"] if isinstance(doc, dict) else doc
    if not isinstance(entries, list) or not entries:
        raise SystemExit("--human-limits must hold a non-empty list")
    for e in entries:
        if not (isinstance(e, dict) and isinstance(e.get("human"), str) and isinstance(e.get("dof"), int) and 0 <= e["dof"] <= 2):
            raise SystemExit("bad human_limits entry: %r" % (e,))
    return entries


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--label")
    ap.add_argument("--blend", required=True, help="the candidate blend this FBX was made from (hashed, never modified)")
    ap.add_argument("--fbx", help="the candidate FBX (Unity export)")
    ap.add_argument("--from-blend", action="store_true", help="prepare + export the FBX from --blend first (export_variant_fbx.py)")
    ap.add_argument("--purpose", default="diagnostic review of an unapproved candidate in the original Unity renderer")
    ap.add_argument("--prepared-blend", help="the prepared derivative the FBX was exported from (recorded in the receipt)")
    ap.add_argument("--gesture-controller", help="a Gesture-layer .controller this variant carries (+ .meta); the review can PLAY THE FIST VIA THE LAYER")
    ap.add_argument("--gesture-clips", nargs="*", default=[], help="the clips (.anim) the controller references (their .meta files are copied too so GUIDs hold)")
    ap.add_argument("--gesture-note", default="", help="a label shown in the variant's banner beside the layer drive")
    ap.add_argument("--gesture-report", help="the lane's assemble report naming the controller (recorded in the receipt)")
    ap.add_argument("--normal-maps", nargs="*", default=[], help="texture file names imported as NormalMap / sRGB off in THIS variant's copy only")
    ap.add_argument("--note", default="", help="a label shown in the identity banner")
    ap.add_argument("--as-imported", metavar="REASON", help="OPT OUT of the default normal-map correction (a deliberate as-imported reference); the reason is recorded in the receipt")
    ap.add_argument("--human-limits")
    ap.add_argument("--textures", help="directory of the textures the FBX names (default: <fbx stem>.fbm beside it)")
    ap.add_argument("--manifest", default=TEMPLATE)
    ap.add_argument("--timeout", type=int, default=900, help="seconds to wait for the import")
    a = ap.parse_args(argv)

    if not armdiagnostic.NAME_RE.fullmatch(a.name) or a.name in armdiagnostic.RESERVED_NAMES:
        raise SystemExit("bad variant name %r (lowercase [a-z0-9-], 2-41 chars, not reserved)" % a.name)
    blend = Path(a.blend).resolve()
    if not blend.is_file():
        raise SystemExit("blend not found: %s" % blend)
    prepared = None
    if a.from_blend:
        if a.fbx:
            raise SystemExit("--from-blend and --fbx are exclusive")
        r = subprocess.run([sys.executable, str(TOOLS / "export_variant_fbx.py"), "--name", a.name, "--blend", str(blend)],
                           cwd=REPO, capture_output=True, text=True)
        sys.stderr.write(r.stderr)
        if r.returncode != 0:
            raise SystemExit("export failed (%d)" % r.returncode)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        fbx, prepared = Path(out["fbx"]), Path(out["prepared_blend"])
        textures_dir = Path(out["fbm"])
    else:
        if not a.fbx:
            raise SystemExit("--fbx is required (or --from-blend)")
        fbx = Path(a.fbx).resolve()
        textures_dir = Path(a.textures).resolve() if a.textures else fbx.with_suffix("").parent / (fbx.stem + ".fbm")
    if not fbx.is_file():
        raise SystemExit("fbx not found: %s" % fbx)
    if a.prepared_blend:
        prepared = Path(a.prepared_blend).resolve()
    # The wall's FBX rule refuses a manifest whose source FBX has these exact bytes. A variant that shares its FBX with a factory
    # manifest is legitimate ONLY when something else makes it different (its own humanoid limits or a Gesture controller): then the
    # receipt records `shared_fbx_with` and the FBX rule stands down for it (the path/flag rules still refuse the variant itself).
    mine = armdiagnostic.sha256_file(fbx)
    shared = []
    for other in sorted((REPO / "manifests").glob("*.json")):
        try:
            src = (json.loads(other.read_text(encoding="utf-8")).get("source_assets") or {}).get("fbx")
        except (OSError, ValueError):
            continue
        if src and (REPO / src).is_file() and armdiagnostic.sha256_file(REPO / src) == mine:
            shared.append(other.name)
    if shared and a.as_imported and not (a.human_limits or a.gesture_controller):
        raise SystemExit("this FBX is byte-identical to %s's source FBX and the variant changes nothing else (no --human-limits, no "
                         "--gesture-controller, and the normal-map correction is opted out): the current candidate is already in the review." % ", ".join(shared))
    manifest_path = (REPO / a.manifest).resolve()
    base = json.loads(manifest_path.read_text(encoding="utf-8"))

    rel_root = "%s/%s" % (armdiagnostic.VARIANTS_REL, a.name)
    vdir = PROJECT / rel_root
    if vdir.exists():
        raise SystemExit("%s exists: variant names are immutable; use a new --name" % vdir)
    vdir.mkdir(parents=True)

    # --- the FBX and its textures, copied in (flat, like the factory's own staging) ---
    dst_fbx = vdir / (a.name + ".fbx")
    shutil.copy2(fbx, dst_fbx)
    if armdiagnostic.sha256_file(dst_fbx) != armdiagnostic.sha256_file(fbx):
        raise SystemExit("copied FBX differs from the source")
    from_fbm, filled = [], []
    if textures_dir.is_dir():
        for t in sorted(p for p in textures_dir.iterdir() if p.is_file()):
            shutil.copy2(t, vdir / t.name)
            from_fbm.append(t.name)
    for tex in (base.get("source_assets") or {}).get("textures") or []:      # names the current candidate imports and this FBX folder lacks
        src = REPO / tex
        if src.is_file() and not (vdir / src.name).exists():
            shutil.copy2(src, vdir / src.name)
            filled.append(src.name)
    textures = {"from_fbx_folder": from_fbm, "filled_from_current_candidate": filled,
                "note": "filled names are the current candidate's textures for images the variant's blend stores at unresolved paths"}

    # --- the manifest COPY (diagnostic only; never a factory manifest) ---
    m = json.loads(json.dumps(base))
    for key in ("publish", "arm_mechanics", "provenance", "verification", "gesture_layer"):
        m.pop(key, None)
    m["diagnostic_only"] = True
    m["diagnostic_note"] = "viewer-only copy of %s for the AF Review diagnostic import; not a factory manifest" % a.manifest
    m["avatar"] = dict(m.get("avatar") or {}, id=a.name, name=a.label or a.name, blend_source=None)
    m["avatar"].pop("blend_source")
    u = m.setdefault("unity", {})
    u["import_root"] = rel_root
    u["prefab"] = "%s/%s.prefab" % (rel_root, a.name)
    u.pop("scene", None)
    m["source_assets"] = {"fbx": "%s/%s.fbx" % (rel_root, a.name), "fbx_as": a.name + ".fbx",
                          "textures": ["%s/%s" % (rel_root, n) for n in from_fbm + filled]}
    override = None
    if a.human_limits:
        override = load_limits(a.human_limits)
        keep = [e for e in (m.get("rig", {}).get("human_limits") or [])
                if not any(e.get("human") == o["human"] and e.get("dof") == o["dof"] for o in override)]
        m.setdefault("rig", {})["human_limits"] = keep + override
    gesture = None
    if a.gesture_controller:
        ctrl = Path(a.gesture_controller).resolve()
        if not ctrl.is_file():
            raise SystemExit("gesture controller not found: %s" % ctrl)
        gdir = vdir / "Gesture"
        gdir.mkdir()
        copied = []
        for src in [ctrl] + [Path(c).resolve() for c in a.gesture_clips]:
            if not src.is_file():
                raise SystemExit("gesture asset not found: %s" % src)
            shutil.copy2(src, gdir / src.name)
            meta = Path(str(src) + ".meta")
            if meta.is_file():
                shutil.copy2(meta, gdir / meta.name)     # the GUIDs the controller's references use
            copied.append({"asset": "%s/Gesture/%s" % (rel_root, src.name), "source": str(src), "sha256": armdiagnostic.sha256_file(src)})
        gesture = {"controller_asset": "%s/Gesture/%s" % (rel_root, ctrl.name),
                   "controller": {"path": str(ctrl), "sha256": armdiagnostic.sha256_file(ctrl)}, "files": copied,
                   "report": ({"path": str(Path(a.gesture_report).resolve()), "sha256": armdiagnostic.sha256_file(Path(a.gesture_report))} if a.gesture_report else None),
                   "note": a.gesture_note or "snapshot of the lane's Gesture layer; the review plays it through an Animator when 'via layer' is on"}
    # DEFAULT: the importer corrects every texture bound as _BumpMap in this variant (NormalMap, sRGB off). The receipt records the textures we can
    # name before Unity runs (explicit --normal-maps plus any copied texture whose name says "normal"); Unity's own scan of the materials is
    # authoritative and is written to import-result.json (normal_map_textures).
    normal_list = [] if a.as_imported else sorted(set(a.normal_maps) | {n for n in from_fbm + filled if "normal" in n.lower()})
    write_lf(vdir / "diagnostic-manifest.json", json.dumps(m, indent=2) + "\n")

    # --- the receipt, through the sanctioned verb ---
    receipt = armdiagnostic.make_receipt(
        name=a.name, blend=blend, fbx=fbx, source="add_variant.py", purpose=a.purpose, review_project=(PROJECT.relative_to(REPO).as_posix() if PROJECT.is_relative_to(REPO) else str(PROJECT)),
        manifest_template={"path": a.manifest, "sha256": armdiagnostic.sha256_file(manifest_path)}, human_limits=override,
        imported_fbx="%s/%s.fbx" % (rel_root, a.name), label=a.label, prepared_blend=prepared, textures=textures,
        shared_fbx_with=shared, gesture_layer=gesture, note=a.note or None, normal_map_textures=normal_list,
        normal_map_policy="as-imported" if a.as_imported else "default", normal_map_reason=a.as_imported)
    info = armdiagnostic.write_receipt(vdir / "receipt.json", receipt)
    gate = armprocess.require_arm_process(REPO, base, verb="diagnostic-review", diagnostic_receipt=vdir / "receipt.json")
    print(json.dumps({"receipt": info, "gate": gate["status"], "banner": gate["banner"]}), flush=True)
    write_lf(vdir / "request.json", json.dumps({"name": a.name, "requested_utc": receipt["created_utc"]}) + "\n")

    # --- import: the open editor does it; otherwise run it headless under the lease ---
    from factory.avatar import editor_lock
    result = vdir / "import-result.json"
    st = editor_lock.observe(PROJECT, HERE)
    if not st.may_launch:
        print("an editor holds the review project: it imports request.json itself (waiting up to %ds)" % a.timeout, flush=True)
        t0 = time.time()
        while time.time() - t0 < a.timeout and not result.exists():
            time.sleep(1.0)
    else:
        print("no editor on the project: importing headless (queues for the Unity lease)", flush=True)
        rc = subprocess.run([sys.executable, str(TOOLS / "run_headless.py"), "AFReview.Diagnostic.ImportPending", "--candidate", str(fbx), "--expect", str(result)], cwd=REPO).returncode
        print("headless rc", rc, flush=True)
    if not result.exists():
        print(json.dumps({"variant": a.name, "status": "PENDING", "why": "no import-result.json yet; the editor will import request.json when it next polls"}))
        return 2
    res = json.loads(result.read_text(encoding="utf-8"))
    print(json.dumps({"variant": a.name, "status": "IMPORTED" if res.get("ok") else "IMPORT_FAILED", "prefab": res.get("prefab"),
                      "mapped_bones": res.get("mapped_bones"), "error": res.get("error"),
                      "humanoid_reference_mode": res.get("humanoid_reference_mode")}))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
