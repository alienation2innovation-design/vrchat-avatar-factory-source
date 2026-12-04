"""Coverage adapters for the obligation kinds that had none (lord-z, 2026-11-05): `toggle`, `rig_movement`, `export_budget`.  Registered through the mission's own registry (avatar-projects/lord-z/mission-adapters.json `modules`; the mission audits and activates them on a real candidate); each has the adapter signature
(repo, spec, cfg) -> [produced paths, coverage row id] and writes ONE typed `af-evidence/1` MEASUREMENT for ITS obligation on the exact candidate.

What is measured, and where:
- toggle:<name>|toggle      the shape `Toggle_<name>_off` on the imported renderers (tools/phase/shape_function_check: the item collapses to a speck, no half-moved triangle, no other renderer moves) AND the FX controller driving it in
                            Play mode (the chain's controller-only simulation: OFF -> weight 100, ON -> 0, every other toggle untouched) AND the FX build's own verify lines.
- face_visemes|rig_movement the descriptor's viseme setup read back from the prefab (AFFace: mode, mesh, 15 shapes, none missing) AND every non-silent viseme shape moving vertices of that mesh on the imported renderer.
- blink_and_gaze|rig_movement Blink / Blink_L / Blink_R moving the lids (left and right on opposite sides), the eye-look setup read back (enableEyeLook, both eye transforms driven by the Humanoid eye muscles), the gaze sweep returning to neutral.
- export|export_budget      the VRChat SDK's own performance statistics of the assembled prefab, recomputed against the dated rank contract (contracts/vrchat/performance-ranks-*.json); never a number from memory.

What none of this is: the VRChat client.  Microphone lip sync, client blinking and eye look, the expression menu, Quest: those stay `waiting_human` runtime items, and an Editor PASS here never clears them.

The Unity pass these read (`capture_shapes`) is one batch PoseDump on the candidate's own project; it needs the project free (close the live preview first -- the chain's close_current_unity_preview) and is reused once bound."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from factory.avatar import coverage as CV
from factory.supervisor.lease import builds_root
from tools.phase import shape_function_check as SFC

OTHER_SHAPES = ("Blink", "Blink_L", "Blink_R", "LookUp", "LookDown")


def _h():
    from tools.phase import lord_z_mission_handlers as H  # noqa: PLC0415  (the handlers import this module's adapters)
    return H


def _ctx(repo, spec, cfg):
    H = _h()
    product, tag, cand_sha, _ = H._candidate(repo, spec)
    avatar = spec["avatar_id"]
    root = Path(cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory"))
    proj = root / "builds" / "_unity" / avatar
    work = builds_root(repo) / "_avatar" / avatar
    exp = H._jload(Path(repo) / "avatar-projects" / product / "ship" / ("export-%s.json" % tag)) or {}
    fbx = proj / "Assets" / "LordZ" / "Model" / "lord-z.fbx"
    if exp.get("source_sha256") != cand_sha or not fbx.is_file() or H._sha(fbx) != (exp.get("export") or {}).get("sha256"):
        raise RuntimeError("the project's imported FBX is not the recorded export of this candidate (%s)" % avatar)
    return {"H": H, "product": product, "tag": tag, "cand": cand_sha, "avatar": avatar, "proj": proj, "work": work, "fbx": fbx, "fbx_sha": H._sha(fbx), "evid_base": work / "evidence" / "shape-function",
            "evid": H.current_dir(work / "evidence" / "shape-function")}


def _toggle_items(repo, product):
    return sorted(o["item"].split(":", 1)[1] for o in CV.obligations(repo, product)[0] if o["kind"] == "toggle" and ":" in o["item"])


def _toggle_contract(repo, product):
    """The product's declaration of which assemble pieces each toggle hides (contracts/components/<product>/ship-toggles.json): which toggles are left/right pairs, which have no geometry at all, and which renderer is the
    delivery mesh every vertex of which a toggle must own.  Absent = no declaration (the geometric rules still apply)."""
    p = Path(repo) / "contracts" / "components" / product / "ship-toggles.json"
    d = _h()._jload(p) or {}
    d["_path"] = str(p.relative_to(Path(repo))).replace("\\", "/") if p.is_file() else None
    return d


def capture_shapes(repo, spec, cfg):
    """One batch PoseDump of the candidate's runtime prefab with every toggle, viseme and blink/look shape driven alone at 100; then the numpy reduction.  Reused when bound to this candidate and this imported FBX."""
    c = _ctx(repo, spec, cfg)
    H, evid = c["H"], c["evid"]
    dump, out = evid / "dump", evid / "shape-function.json"
    bound = H._jload(evid / "params.json") or {}
    face = H._jload(c["work"] / "captures" / "face" / "face.json") or {}
    rt = "Assets/LordZ/Prefabs/LordZ_Ship_%s_rt.prefab" % c["tag"]

    def reduce():
        tc = _toggle_contract(repo, c["product"])
        paired = ["Toggle_%s_off" % t for t, pieces in (tc.get("toggles") or {}).items() if any(x.endswith("_left") or "_left_" in x for x in pieces) and any(x.endswith("_right") or "_right_" in x for x in pieces)]
        res = SFC.measure(dump, body=face.get("face_mesh"), delivery=[tc["delivery_mesh"]] if tc.get("delivery_mesh") else None, paired=paired)
        res["toggle_contract"] = {"path": tc.get("_path"), "paired": paired, "delivery_mesh": tc.get("delivery_mesh")}
        res.update({"candidate_sha256": c["cand"], "imported_fbx_sha256": c["fbx_sha"], "prefab": rt, "avatar_id": c["avatar"]})
        out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
        return out, c
    now = H.unity_assembly(cfg, c["avatar"])
    was = bound.get("configuration") if isinstance(bound.get("configuration"), dict) else None
    if (dump / "meta.json").is_file() and bound.get("candidate_sha256") == c["cand"] and bound.get("imported_fbx_sha256") == c["fbx_sha"] \
            and was is not None and now is not None and was.get("assembly_sha256") == now.get("assembly_sha256"):
        c["configuration"] = now                                    # the raw assembly is byte-identical to the one the dump was taken on (same assembly_sha256), so its binding is the current one
        return reduce() if cfg.get("recompute_reduction") or not out.is_file() else (out, c)       # the DUMP is the bound Unity evidence (this candidate, this imported FBX, this Unity assembly); the numpy reduction can be redone from it
    # a dump of another assembly, or one that never recorded its assembly, stays where it is (records cite it); the new dump and everything reduced from it go to a new sibling directory
    evid = H.fresh_dir(c["evid_base"])
    c["evid"] = evid
    dump, out = evid / "dump", evid / "shape-function.json"
    visemes = list(face.get("descriptor_viseme_shapes") or [])
    if not visemes:
        raise RuntimeError("no face.json viseme list for %s (the chain's face capture group)" % c["avatar"])
    toggles = ["Toggle_%s_off" % t for t in _toggle_items(repo, c["product"])]
    poses = SFC.spec_poses(toggles, visemes, [s for s in OTHER_SHAPES if s in (face.get("blendshapes") or [])])
    from tools.phase import pose_spec  # noqa: PLC0415
    from tools.runtime_probe import unity_run  # noqa: PLC0415
    evid.mkdir(parents=True, exist_ok=True)
    spec_path = evid / "pose-spec.json"
    spec_path.write_text(json.dumps({"poses": poses}, indent=1), encoding="utf-8", newline="\n")
    (c["proj"] / "Assets" / "Editor").mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(repo) / "tools" / "phase" / "PoseDump.cs.txt", c["proj"] / "Assets" / "Editor" / "PoseDump.cs")
    env = dict(os.environ, AF_POSE_SPEC=str(spec_path), AF_POSE_OUT=str(dump), AF_POSE_PREFAB=rt, AF_POSE_SHAPES=pose_spec.shapes_env(poses), UNITY_BATCH="1", AF_AVATAR_ID=c["avatar"], AF_OPERATION="shape-function-posedump")
    r = unity_run.run_project_job(c["proj"], "PoseDump.Run", evid / "posedump.log", [], batch=True, timeout=int(cfg.get("capture_timeout", 1800)), env=env, candidate=c["fbx"], outputs=[dump / "meta.json"],
                                  identity={"avatar_id": c["avatar"], "candidate_sha256": c["cand"], "operation": "shape-function-posedump"})
    if r.get("status") != "COMPLETED":
        raise RuntimeError("the shape-function PoseDump did not complete: %s %s" % (r.get("cause"), (r.get("errors") or [])[:3]))
    c["configuration"] = H.unity_assembly(cfg, c["avatar"])                                         # the assembly this dump was taken on, recorded with it
    (evid / "params.json").write_text(json.dumps({"candidate_sha256": c["cand"], "imported_fbx_sha256": c["fbx_sha"], "poses": [p["name"] for p in poses], "configuration": c["configuration"]}), encoding="utf-8", newline="\n")
    H.set_current(c["evid_base"], evid, "shape dump of %s on the current Unity assembly" % c["cand"][:12])
    return reduce()


def _write(c, oid, verdict, measured, sources, note, fname):
    H = c["H"]
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "product": c["product"], "obligation": oid, "item": oid.split("|")[0],
           "subject": {"candidate_sha256": c["cand"], "avatar_id": c["avatar"], "imported_fbx_sha256": c["fbx_sha"]},
           **({"configuration": c["configuration"]} if c.get("configuration") else {}),
           "source": sources, "covers": {oid: {"verdict": verdict, "measured": measured}},
           "scope": "Editor measurement on the exact prefab's imported renderers; not the VRChat client (lip sync, blinking, eye look, menu and Quest stay runtime items)", "note": note}
    out = c["evid"] / fname
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    row = CV.record(c["repo"], {"product": c["product"], "candidate_sha256": c["cand"], "obligation": oid, "evidence": {"path": str(out), "sha256": H._sha(out)}, "tool": "tools/phase/function_adapters.%s" % c["fn"]})
    return [str(out), row["id"], verdict]


def _ref(H, p):
    p = Path(p)
    return {"path": str(p).replace("\\", "/"), "sha256": H._sha(p)} if p.is_file() else {"path": str(p).replace("\\", "/"), "sha256": None}


def measure_toggle(repo, spec, cfg):
    oid = spec["defect_id"]
    name = oid.split("|")[0].split(":", 1)[1]
    sf_path, c = capture_shapes(repo, spec, cfg)
    c.update(repo=repo, fn="measure_toggle")
    H = c["H"]
    sf = H._jload(sf_path)
    shape = "Toggle_%s_off" % name
    row = (sf["shapes"].get("tog_" + shape) or {})
    problems = list(row.get("problems") or ([] if row else ["no measurement row for %s" % shape]))
    # the controller: the chain's Play-mode controller-only simulation of THIS build, and the FX build's own verify lines
    sim = H._jload(c["work"] / "regression" / "sim" / "playsim.json") or {}
    steps = {s["step"].split("  [")[0].strip(): s for s in sim.get("steps") or []}
    off, on = steps.get("11 Toggle_%s OFF" % name), next((s for k, s in steps.items() if k.startswith("11 Toggle_%s ON" % name)), None)
    ctrl = {"simulation": "controller-only Play mode (no Humanoid avatar on the clone)", "off_step_nonzero": (off or {}).get("Toggles_off_nonzero"), "off_step_max": (off or {}).get("Toggles_off_max"),
            "on_step_nonzero": (on or {}).get("Toggles_off_nonzero"), "on_step_max": (on or {}).get("Toggles_off_max")}
    if not off or off.get("Toggles_off_nonzero") != shape or float(off.get("Toggles_off_max") or 0) != 100.0:
        problems.append("controller simulation: OFF does not drive exactly %s to 100" % shape)
    if not on or on.get("Toggles_off_nonzero") or float(on.get("Toggles_off_max") or 0) != 0.0:
        problems.append("controller simulation: ON does not return every toggle shape to 0")
    tt = (c["work"] / "toggles.txt").read_text(encoding="utf-8", errors="replace") if (c["work"] / "toggles.txt").is_file() else ""
    build_lines = [l.strip() for l in tt.splitlines() if re.match(r"verify %s (Off|On): " % re.escape(name), l.strip())]
    if sorted(build_lines) != sorted(["verify %s Off: weight 100 (expected 100)" % name, "verify %s On: weight 0 (expected 0)" % name]):
        problems.append("FX build verify lines for %s are missing or not as expected" % name)
    verdict = "PASS" if not problems else ("UNMEASURED" if not row.get("applied") and not off else "FAIL")
    tc = _toggle_contract(repo, c["product"])
    pieces = (tc.get("toggles") or {}).get(name)
    if pieces == [] and not row.get("applied") and not off:
        # the product's own contract declares this toggle id to have NO geometry in the ship: there is nothing to hide and nothing to measure.  NOT_APPLICABLE is not PASS and does not cover the obligation.
        verdict, problems = "NOT_APPLICABLE", ["%s declares no piece for %r (%s); no shape, no controller layer and no geometry exist for it" % (tc.get("_path"), name, str(tc.get("note") or "")[:160])]
    measured = {"shape": shape, "contract_pieces": pieces, "delivery_partition": (sf.get("delivery_partition") or {}),
                "geometry": {k: row.get(k) for k in ("applied", "renderers_moved", "moved_vertices", "max_displacement_mm", "per_renderer")}, "controller": ctrl, "fx_build_verify": build_lines, "problems": problems}
    return _write(c, oid, verdict, measured, {"shape_function": _ref(H, sf_path), "playsim": _ref(H, c["work"] / "regression" / "sim" / "playsim.json"), "toggles_txt": _ref(H, c["work"] / "toggles.txt")},
                  "the item -- every vertex this toggle owns plus any geometry no toggle owns that mirrors, adjoins or lies nearest to it -- leaves at most 1 cm2 exposed at full weight, a declared left/right pair owns both sides, no other renderer moves, and the FX controller drives exactly this shape", "toggle-%s.json" % name)


def capture_gestures(repo, spec, cfg):
    """One batch PoseDump of the runtime prefab in the finger-gesture set (tools/phase/gesture_stretch.pose_spec: peace, point, rock, open, fist on each hand) with the IMPORTED weights read back.
    Reused only when bound to this candidate, this imported FBX and this Unity assembly; a dump of anything else is set aside and made again.  Returns (dump dir, context)."""
    from tools.phase import gesture_stretch as GS  # noqa: PLC0415
    c = _ctx(repo, spec, cfg)
    H = c["H"]
    base = c["work"] / "evidence" / "hand-gestures"
    evid = H.current_dir(base)
    dump = evid / "dump"
    bound = H._jload(evid / "params.json") or {}
    now = H.unity_assembly(cfg, c["avatar"])
    was = bound.get("configuration") if isinstance(bound.get("configuration"), dict) else None
    if (dump / "meta.json").is_file() and bound.get("candidate_sha256") == c["cand"] and bound.get("imported_fbx_sha256") == c["fbx_sha"] and was is not None and now is not None \
            and was.get("assembly_sha256") == now.get("assembly_sha256"):
        c["configuration"] = now                                    # the raw assembly is byte-identical to the one the dump was taken on (same assembly_sha256), so its binding is the current one
        return dump, c
    evid = H.fresh_dir(base)                                      # an earlier dump stays where it is
    dump = evid / "dump"
    from tools.runtime_probe import unity_run  # noqa: PLC0415
    evid.mkdir(parents=True, exist_ok=True)
    spec_path = evid / "pose-spec.json"
    spec_path.write_text(json.dumps({"poses": GS.pose_spec()}, indent=1), encoding="utf-8", newline="\n")
    (c["proj"] / "Assets" / "Editor").mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(repo) / "tools" / "phase" / "PoseDump.cs.txt", c["proj"] / "Assets" / "Editor" / "PoseDump.cs")
    rt = "Assets/LordZ/Prefabs/LordZ_Ship_%s_rt.prefab" % c["tag"]
    env = dict(os.environ, AF_POSE_SPEC=str(spec_path), AF_POSE_OUT=str(dump), AF_POSE_PREFAB=rt, AF_POSE_WEIGHTS="1", UNITY_BATCH="1", AF_AVATAR_ID=c["avatar"], AF_OPERATION="hand-gesture-posedump")
    r = unity_run.run_project_job(c["proj"], "PoseDump.Run", evid / "posedump.log", [], batch=True, timeout=int(cfg.get("capture_timeout", 1800)), env=env, candidate=c["fbx"], outputs=[dump / "meta.json"],
                                  identity={"avatar_id": c["avatar"], "candidate_sha256": c["cand"], "operation": "hand-gesture-posedump"})
    if r.get("status") != "COMPLETED":
        raise RuntimeError("the hand-gesture PoseDump did not complete: %s %s" % (r.get("cause"), (r.get("errors") or [])[:3]))
    c["configuration"] = H.unity_assembly(cfg, c["avatar"])
    (evid / "params.json").write_text(json.dumps({"candidate_sha256": c["cand"], "imported_fbx_sha256": c["fbx_sha"], "poses": [p["name"] for p in GS.pose_spec()], "configuration": c["configuration"]}), encoding="utf-8", newline="\n")
    H.set_current(base, evid, "hand-gesture dump of %s on the current Unity assembly" % c["cand"][:12])
    return dump, c


def _gesture_result(repo, spec, cfg):
    from tools.phase import gesture_stretch as GS  # noqa: PLC0415
    dump, c = capture_gestures(repo, spec, cfg)
    face = c["H"]._jload(c["work"] / "captures" / "face" / "face.json") or {}
    res = GS.measure(dump, body=face.get("face_mesh") or "Lord_Z_Base_Body")
    out = dump.parent / "gesture-stretch.json"
    res.update({"candidate_sha256": c["cand"], "imported_fbx_sha256": c["fbx_sha"], "avatar_id": c["avatar"]})
    out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    return res, out, dump, c


def criterion_hand_gestures(repo, spec, cfg, row=None):
    """Criterion measurer for `hand_edges_over_3x_max` (lz-finger-webs): {metrics, tool, configuration, produced}.  An incomplete gesture set yields no metric."""
    res, out, dump, c = _gesture_result(repo, spec, cfg)
    return {"metrics": dict(res["metrics"]), "tool": "tools/phase/gesture_stretch.py on a Unity PoseDump (imported renderer, imported weights) of the exact build", "configuration": c.get("configuration"),
            "produced": [str(out)], "detail": {k: v["hand_edges_over_3x"] for k, v in res["poses"].items()}}


def _measure_hand_gestures(repo, spec, cfg, side):
    oid = spec["defect_id"]
    res, out, dump, c = _gesture_result(repo, spec, cfg)
    c.update(repo=repo, fn="measure_rig_movement")
    H = c["H"]
    from tools.phase import gesture_stretch as GS  # noqa: PLC0415
    rows = {g: res["poses"].get("%s_%s" % (g, side[0])) for g in GS.GESTURES}
    problems = ["%s: gesture %s is missing from the dump" % (side, g) for g, r in rows.items() if r is None and g in GS.CRITERION_GESTURES]
    worst = max((r["hand_edges_over_3x"] for g, r in rows.items() if r is not None and g in GS.CRITERION_GESTURES), default=0)
    if worst > 0:
        problems.append("%s hand: up to %d edges longer than 3x their rest length when neighbouring fingers part" % (side, worst))
    measured = {"side": side, "hand_edges_over_3x_max": worst, "gestures": rows, "hand": res["hands"].get(side), "problems": problems}
    note = "no %s-hand edge is longer than 3x its rest length in peace, point or rock on the imported renderer (open and fist are reported, not judged); which finger a vertex belongs to is judged on the blend (tools/phase/finger_ownership.py)" % side.lower()
    return _write(c, oid, "PASS" if not problems else "FAIL", measured, {"gesture_stretch": str(out), "sha256": H._sha(out), "dump_meta_sha256": H._sha(dump / "meta.json")}, note,
                  "rig-%s.json" % oid.split("|")[0])


def measure_rig_movement(repo, spec, cfg):
    oid = spec["defect_id"]
    item = oid.split("|")[0]
    if item.startswith("leg_direction:"):
        raise ValueError("leg direction needs an independent profile and bound AFLegs/AFGarment bone captures; the face adapter cannot verify it")
    if item in ("hand_gestures_left", "hand_gestures_right"):
        return _measure_hand_gestures(repo, spec, cfg, "Left" if item.endswith("left") else "Right")
    sf_path, c = capture_shapes(repo, spec, cfg)
    c.update(repo=repo, fn="measure_rig_movement")
    H = c["H"]
    sf = H._jload(sf_path)
    face_p = c["work"] / "captures" / "face" / "face.json"
    face = H._jload(face_p) or {}
    mesh = face.get("face_mesh")
    problems, measured = [], {}
    min_v, min_mm = int(cfg.get("rig_min_moved_vertices", 20)), float(cfg.get("rig_min_displacement_mm", 1.0))

    def moved(pose):
        r = sf["shapes"].get(pose) or {}
        pr = (r.get("per_renderer") or {}).get(mesh) or {}
        return {"moved_vertices": pr.get("moved_vertices", 0), "max_displacement_mm": pr.get("max_displacement_mm", 0.0), "centroid": pr.get("rest_centroid"), "other_renderers_moved": [x for x in r.get("renderers_moved") or [] if x != mesh]}
    if item == "face_visemes":
        vis = list(face.get("descriptor_viseme_shapes") or [])
        measured["descriptor"] = {"lipSync": face.get("descriptor_lipSync"), "viseme_mesh": face.get("descriptor_viseme_mesh"), "shapes": len(vis), "missing_on_mesh": face.get("descriptor_viseme_shapes_missing_on_mesh")}
        if face.get("descriptor_lipSync") != "VisemeBlendShape" or len(vis) != 15 or face.get("descriptor_viseme_shapes_missing_on_mesh"):
            problems.append("the descriptor's viseme setup is not 15 blend shapes present on the mesh")
        measured["visemes"] = {}
        for v in vis:
            m = moved("vis_" + v)
            measured["visemes"][v] = m
            silent = v.endswith("sil")
            if not silent and (m["moved_vertices"] < min_v or m["max_displacement_mm"] < min_mm):
                problems.append("%s moves %d vertices by at most %.2f mm" % (v, m["moved_vertices"], m["max_displacement_mm"]))
            if m["other_renderers_moved"]:
                problems.append("%s also moves %s" % (v, ", ".join(m["other_renderers_moved"])))
        note = "every non-silent viseme shape of the descriptor moves at least %d vertices of %s by at least %.1f mm on the imported renderer; the silent viseme may be the rest mouth" % (min_v, mesh, min_mm)
    elif item == "blink_and_gaze":
        b, bl, br = moved("shape_Blink"), moved("shape_Blink_L"), moved("shape_Blink_R")
        measured["blink"] = {"Blink": b, "Blink_L": bl, "Blink_R": br}
        for n, m in (("Blink", b), ("Blink_L", bl), ("Blink_R", br)):
            if m["moved_vertices"] < min_v or m["max_displacement_mm"] < min_mm:
                problems.append("%s moves %d vertices by at most %.2f mm" % (n, m["moved_vertices"], m["max_displacement_mm"]))
        if bl["centroid"] and br["centroid"] and b["centroid"]:
            side = lambda q: q[0] - b["centroid"][0]
            measured["blink"]["left_right_offsets_m"] = [round(side(bl["centroid"]), 4), round(side(br["centroid"]), 4)]
            if side(bl["centroid"]) * side(br["centroid"]) >= 0:
                problems.append("Blink_L and Blink_R do not act on opposite sides")
        measured["eye_look"] = {"enableEyeLook": face.get("descriptor_enableEyeLook"), "eye_muscles_moved_transforms": face.get("eye_muscles_moved_transforms"), "eye_muscles_moved_ears": face.get("eye_muscles_moved_ears"),
                                "configured_rotations": face.get("gaze2_configured_rotations_deg_from_straight"), "return_to_neutral": face.get("gaze2_return_to_neutral"), "speech_blink_trace_nonzero": face.get("speech_blink_trace_nonzero")}
        if face.get("descriptor_enableEyeLook") is not True or int(face.get("eye_muscles_moved_count") or 0) != 2 or face.get("eye_muscles_moved_ears"):
            problems.append("eye look is not enabled with exactly the two eye transforms driven")
        back = " ".join(face.get("gaze2_return_to_neutral") or [])
        residual = [float(x) for x, _u in re.findall(r"(-?\d+(?:\.\d+)?) (deg|mm)", back)]
        measured["eye_look"]["return_residuals"] = residual
        if not residual or max(abs(x) for x in residual) > 0.05:
            problems.append("the gaze sweep does not return to neutral: %s" % back[:160])
        if face.get("speech_blink_trace_nonzero"):
            problems.append("Blink is non-zero during the speech sequence")
        note = "Blink/Blink_L/Blink_R move the lids of %s (left and right on opposite sides), eye look is enabled with both eye transforms driven by the Humanoid eye muscles and returns to neutral" % mesh
    else:
        raise RuntimeError("no rig-movement definition for item %r" % item)
    measured["problems"] = problems
    return _write(c, oid, "PASS" if not problems else "FAIL", measured, {"shape_function": _ref(H, sf_path), "face_json": _ref(H, face_p)}, note, "rig-%s.json" % item)


def measure_export_budget(repo, spec, cfg):
    oid = spec["defect_id"]
    c = _ctx(repo, spec, cfg)
    c.update(repo=repo, fn="measure_export_budget")
    H = c["H"]
    stamp = H._jload(c["work"] / "assemble-assembly.json") if (c["work"] / "assemble-assembly.json").is_file() else None
    if isinstance(stamp, dict) and stamp.get("classes") and stamp.get("model_sha256") == c["fbx_sha"]:        # the assembly the adopt report was made on (written by the chain's adopt step); absent on older candidates -> the evidence is unbound
        c["configuration"] = {"assembly_sha256": stamp["assembly_sha256"], "classes": stamp["classes"]}
    rep_p = c["work"] / "assemble-report.json"
    rep = H._jload(rep_p) or {}
    perf = ((rep.get("validation") or {}).get("performance") or {})
    m = perf.get("measured") or {}
    contracts = sorted((Path(repo) / "contracts" / "vrchat").glob("performance-ranks-*.json"))
    if not contracts:
        raise RuntimeError("no dated VRChat performance-rank contract")
    con = H._jload(contracts[-1])
    import datetime  # noqa: PLC0415
    age = (datetime.date.today() - datetime.date.fromisoformat(con["verified"])).days
    tiers, pc = con["tiers"], con["pc"]
    problems = []
    if (rep.get("af_run") or {}).get("candidate_sha256") != c["fbx_sha"]:
        problems.append("the assembly report is not of this candidate's imported FBX")
    if age > int(con.get("reverify_after_days", 90)):
        problems.append("the rank contract was verified %d days ago (re-verify before citing)" % age)
    if perf.get("scored_as_mobile") is not False or not perf.get("stats_initialized"):
        problems.append("the SDK statistics were not initialised against the Windows thresholds")

    def tier(metric, value):
        for t, lim in zip(tiers, pc[metric]):
            if value <= lim:
                return t
        return con["above_poor"]
    mine = {"triangles": tier("triangles", int(m.get("polyCount", 10 ** 9))), "skinned_meshes": tier("skinned_meshes", int(m.get("skinnedMeshCount", 99))), "material_slots": tier("material_slots", int(m.get("materialCount", 99))),
            "bones": tier("bones", int(m.get("boneCount", 9999))), "texture_memory_mb": tier("texture_memory_mb", float(m.get("textureMegabytes", 9999))), "animators": tier("animators", int(m.get("animatorCount", 99)))}
    order = tiers + [con["above_poor"]]
    worst = max(mine.values(), key=order.index)
    sdk = perf.get("overall_rating")
    limit = pc["triangles"][-1]
    if int(m.get("polyCount", 10 ** 9)) > limit:
        problems.append("%s triangles exceed the %d limit" % (m.get("polyCount"), limit))
    if sdk not in tiers:
        problems.append("the SDK's overall rating is %r" % sdk)
    if sdk in order and order.index(worst) > order.index(sdk):
        problems.append("the contract puts a counted metric at %s, worse than the SDK's overall %s" % (worst, sdk))
    measured = {"sdk_overall_rating": sdk, "sdk_categories_not_excellent": {x["category"]: x["rating"] for x in perf.get("categories") or [] if x["rating"] not in ("Excellent", "None")},
                "counts": {k: m.get(k) for k in ("polyCount", "skinnedMeshCount", "materialCount", "boneCount", "textureMegabytes", "animatorCount", "contactCount")}, "tier_by_contract": mine, "worst_counted_tier": worst,
                "triangle_limit": limit, "triangle_headroom": limit - int(m.get("polyCount", 0)), "contract": {"path": str(contracts[-1].relative_to(Path(repo))).replace("\\", "/"), "page_dated": con["page_dated"], "verified": con["verified"], "age_days": age},
                "build_target": perf.get("build_target"), "problems": problems}
    return _write(c, oid, "PASS" if not problems else "FAIL", measured, {"assemble_report": _ref(H, rep_p), "contract": _ref(H, contracts[-1])},
                  "the SDK's own Windows statistics of the assembled prefab are inside the worst non-blocking PC tier of the dated contract and agree with it per counted metric; Android/Quest is a different budget and is not measured here", "export-budget.json")
