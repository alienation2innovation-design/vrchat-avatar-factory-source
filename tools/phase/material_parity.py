"""Compare what the Blender exporter handed to Unity with what Unity actually imported (the LordZShip.Readback document) and with the route's EXPECTED bindings.  Pure function of two documents + an expectation; avatar-agnostic.

    compare(export_report, readback, expect) -> {ok, problems[], checks[]}

export_report: tools/phase/s8_export.py report (`object_facts`: per mesh object material slot names, triangles per slot, UV layers, custom normals).
readback:      LordZShip.Readback JSON (model importer policy; per renderer: mesh submesh triangle counts and channels; per slot material, shader, textures with importer settings, floats).
expect:        {"model_importer": {key: value}, "renderers": {renderer: {slot: {"material", "shader", "textures": {prop: {"type", "sRGB", ...}}, "floats": {prop: value}}}}}.  A texture property not listed for a slot must be absent
               (an accidental map is as wrong as a lost one); a listed property must exist and match every key given.  A "floats" property must exist in the readback and match within 0.005 (scalar material
               state such as _Glossiness/_Metallic is part of the approved look: the build script re-asserts it, the readback reports it, and parity refuses a drifted value).

Missing evidence is a problem (UNVERIFIED is not PASS).  The deliberate import policy (e.g. blend-shape normals None) is checked as an EXPECTATION, never overwritten."""
from __future__ import annotations


def _chk(checks, problems, name, ok, detail):
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    if not ok:
        problems.append("%s: %s" % (name, detail))


def compare(export_report, readback, expect):
    checks, problems = [], []
    if not isinstance(export_report, dict) or not export_report.get("object_facts"):
        _chk(checks, problems, "export_facts", False, "the export report carries no object_facts (UNVERIFIED)")
        facts = {}
    else:
        facts = export_report["object_facts"]
    if not isinstance(readback, dict) or not readback.get("renderers"):
        _chk(checks, problems, "unity_readback", False, "the Unity readback carries no renderers (UNVERIFIED)")
        return {"ok": False, "problems": problems, "checks": checks}
    mi = readback.get("model_importer") or {}
    for k, want in ((expect or {}).get("model_importer") or {}).items():
        _chk(checks, problems, "model_importer.%s" % k, mi.get(k) == want, "imported %r, the route's policy is %r" % (mi.get(k), want))
    by_name = {r["name"]: r for r in readback["renderers"]}
    exp_r = (expect or {}).get("renderers") or {}
    for name, f in facts.items():
        if not f or name == "Armature":
            continue
        r = by_name.get(name)
        if r is None:
            _chk(checks, problems, "renderer.%s" % name, False, "exported mesh object has no skinned renderer in the Unity prefab")
            continue
        slots = r.get("slots") or []
        _chk(checks, problems, "slots.%s" % name, len(slots) == len(f["material_slots"]), "Unity %d slots, exporter %d (%s)" % (len(slots), len(f["material_slots"]), f["material_slots"]))
        sub = (r.get("mesh") or {}).get("triangles_per_submesh") or []
        _chk(checks, problems, "triangles_per_slot.%s" % name, list(sub) == list(f["triangles_per_slot"]), "Unity submeshes %s, exporter per-slot %s" % (sub, f["triangles_per_slot"]))
        mesh = r.get("mesh") or {}
        _chk(checks, problems, "channels.%s" % name, bool(mesh.get("has_uv0")) and bool(mesh.get("has_normals")), "uv0 %s, normals %s" % (mesh.get("has_uv0"), mesh.get("has_normals")))
        for i, sl in enumerate(slots):
            _chk(checks, problems, "material_bound.%s.%d" % (name, i), sl.get("material") not in (None, "null", "") and "Default" not in str(sl.get("material")), "slot %d holds %r" % (i, sl.get("material")))
        for si, e in (exp_r.get(name) or {}).items():
            si = int(si)
            if si >= len(slots):
                _chk(checks, problems, "expected_slot.%s.%d" % (name, si), False, "no such slot in Unity")
                continue
            sl = slots[si]
            if "material" in e:
                _chk(checks, problems, "material.%s.%d" % (name, si), sl.get("material") == e["material"], "bound %r, expected %r" % (sl.get("material"), e["material"]))
            if "shader" in e:
                _chk(checks, problems, "shader.%s.%d" % (name, si), sl.get("shader") == e["shader"], "shader %r, expected %r" % (sl.get("shader"), e["shader"]))
            tex = sl.get("textures") or {}
            want = e.get("textures") or {}
            for prop, req in want.items():
                t = tex.get(prop)
                if t is None:
                    _chk(checks, problems, "texture.%s.%d.%s" % (name, si, prop), False, "expected map missing (%s)" % prop)
                    continue
                for key, v in req.items():
                    _chk(checks, problems, "texture.%s.%d.%s.%s" % (name, si, prop, key), t.get(key) == v, "%s=%r, expected %r (%s)" % (key, t.get(key), v, t.get("asset")))
            extra = sorted(set(tex) - set(want))
            if "textures" in e:
                _chk(checks, problems, "no_extra_maps.%s.%d" % (name, si), not extra, "unexpected maps bound: %s" % extra if extra else "none")
            fl = sl.get("floats") or {}
            for prop, v in (e.get("floats") or {}).items():
                got = fl.get(prop)
                ok = isinstance(got, (int, float)) and abs(float(got) - float(v)) <= 0.005
                _chk(checks, problems, "float.%s.%d.%s" % (name, si, prop), ok, "%s=%r, expected %r (±0.005)" % (prop, got, v))
    return {"ok": not problems, "problems": problems, "checks": checks}
