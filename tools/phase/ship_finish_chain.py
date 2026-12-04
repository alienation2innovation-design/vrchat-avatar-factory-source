"""The tracked successor chain: a repaired Blender candidate -> FBX -> a CLEAN Unity project -> build, toggles, FX controller, runtime prep, adopt -> captures -> regression.  It replaces the per-tag scratch scripts.

    python -m tools.phase.ship_finish_chain --avatar lord-z --tag z3d --parent z3c --blend <successor.blend> [--albedo A.png] [--normal N.png] [--stages export,project,build,captures,regression]

Every stage is idempotent (a stage whose declared output exists is skipped), verified from the job's own completion marker (status COMPLETED, never a grep of a log), and bound to the successor's inputs: the export stage hashes the blend it
read, the project stage copies exactly the exported FBX (hash-checked after the copy), and the capture stages run in that project, so `factory.avatar.capture_chain` can prove candidate -> export -> import -> capture afterwards.
Blender runs only through the capacity-one queue (factory.avatar.blender_lock); Unity only through tools.runtime_probe.unity_run (its writer lease, compile preflight and run identity).  The parent project, its blend and its captures are never
touched: the successor is a fresh project cloned from the parent's tooling and import cache.  Avatar-agnostic: product specifics (FX spec, texture names, prefab names) come from avatar-projects/<avatar>/ship/chain.json.

chain.json = {fx_spec: path with {tag} placeholders, textures: {body_albedo, body_normal} destination names, model_asset: "Assets/LordZ/Model/lord-z.fbx", prefab_stem: "LordZ_Ship", toggle_prefab..., face_mesh, stills_poses, osc_params}"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CANONICAL = Path(os.environ.get("AF_CANONICAL_ROOT", "C:/Projects/vrchat-avatar-factory"))
BLENDER = os.environ.get("AF_BLENDER", r"C:\Tools\Blender\4.5.12\blender.exe")
STAGES = ("export", "project", "build", "readback", "captures", "regression")
SHOWTHROUGH_POSES = "half_crouch_out,crouch_out,deep_crouch_out,lcrouch_out,rcrouch_out,crouch_in,frog_squat,lfrog_squat,rfrog_squat,lfrog_half,rfrog_half"       # knees-out (and knees-in) squats: AFGarment's outPose table
PROXY_DIR = "Packages/com.vrchat.avatars/Samples/AV3 Demo Assets/Animation/ProxyAnim"
FX_CONTROLLER = "Assets/LordZ/Fx/FX_Combined.controller"                 # the controller whose contact drivers set the garment correctives in every dumped pose
EXPORT_RECEIPT = "af-ship-export-receipt/1"
PROJECT_RECEIPT = "af-ship-project-receipt/1"

# `LordZShip.Build`'s `CreateFromThisModel` reimport leaves the Humanoid Avatar on its raw modelled bind pose; a
# product that needs a calibrated reference (lord-z: SHIP-R6, docs/handoffs/SHIP-R6-REPORT-2026-10-21.md --
# every successor since z2qe-clean silently lost it, measured in arm-import-review-20261101.json) declares it in
# its OWN avatar-projects/<avatar>/ship/chain.json#/arm_reference.  Never a chain-wide default: an avatar with no
# such record gets nothing applied here (`recover_arm_reference` below), and a different avatar's record is never
# read for this one -- see tests/unit/phase/test_ship_finish_chain.py's isolation test.


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class ChainError(RuntimeError):
    pass


def default_unity_runner(project, method, log, args, env, candidate=None, outputs=()):
    """One Unity job through the factory's own runner; returns the parsed completion status line.  `candidate` (the imported model the job consumes) and `outputs` (files it must write) are bound by the
    runner: the job counts only when its status is COMPLETED -- a completion marker of THIS run, or declared outputs written during it for the unchanged candidate."""
    cmd = [sys.executable, "-m", "tools.runtime_probe.unity_run", str(project), method, str(log), *[str(a) for a in args]]
    env = dict(env)
    if candidate:
        env["AF_CANDIDATE_PATH"] = str(candidate)
    if outputs:
        env["AF_OUTPUTS"] = json.dumps([str(o) for o in outputs])
    limit = int(os.environ.get("AF_CHAIN_UNITY_TIMEOUT", "1500"))
    try:
        r = subprocess.run(cmd, cwd=str(REPO), env={**os.environ, **env}, capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        # a stalled Editor must not hold the lease and the chain for hours: record WHERE it stalled (the Editor log's last lines; a long 'Initial Refresh' is an asset re-import, not a hang) and stop the job's own processes
        tail = ""
        try:
            tail = "".join(Path(log).read_text(encoding="utf-8", errors="replace").splitlines(True)[-4:])
        except OSError:
            pass
        subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*-projectPath %s*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" % str(project).replace("'", "''")], capture_output=True, timeout=60)
        return {"ok": False, "returncode": None, "status": {"status": "STALLED"}, "done": None, "unbound": False, "tail": "STALLED after %d s; the Editor log ends: %s" % (limit, tail.strip()[-200:])}
    status = None
    out = r.stdout or ""
    i = out.rfind(chr(10) + "{")
    try:
        status = json.loads(out[i + 1:] if i >= 0 else out)
    except ValueError:
        status = None
    done = None
    for a in range(len(args)):
        if str(args[a]) == "-afCaptureOut":
            try:
                done = json.loads((Path(args[a + 1]) / "DONE.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                done = None
    st = (status or {}).get("status")
    # EXITED_CLEAN_UNBOUND is a diagnostic, never a success (audit 2026-11-05 finding 4): a clean exit with no marker and no bound output ties the run to nothing.  It used to be waved through when the log
    # held no C# error; every chain job now declares a marker or outputs, so COMPLETED is the only passing status.
    ok = r.returncode == 0 and st == "COMPLETED" and ((done or {}).get("status") == "COMPLETED" if done is not None else True)
    return {"ok": ok, "returncode": r.returncode, "status": status, "done": done, "unbound": st == "EXITED_CLEAN_UNBOUND", "tail": ((r.stdout or "") + (r.stderr or ""))[-400:]}


def _accepts(fn, name):
    import inspect
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())


def default_blender_runner(blend, script, args, label):
    from factory.avatar import blender_lock as BL
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1"] + ([str(blend)] if blend else []) + ["--python", str(script), "--"] + [str(a) for a in args]
    r = BL.run_registered(cmd, label, wait=True, capture_output=True, text=True)
    return {"ok": r.returncode == 0, "returncode": r.returncode, "tail": ((r.stdout or "") + (r.stderr or ""))[-400:]}


class Chain:
    def __init__(self, repo, avatar, tag, parent, blend, albedo=None, normal=None, unity_runner=default_unity_runner, blender_runner=default_blender_runner, canonical=CANONICAL, log=print, object_names=None):
        self.repo, self.avatar, self.tag, self.parent = Path(repo), avatar, tag, parent
        self.cfg = json.loads((self.repo / "avatar-projects" / avatar / "ship" / "chain.json").read_text(encoding="utf-8"))
        self.canonical = Path(canonical)
        self.ship = self.canonical / "builds" / "_work" / "base-v1" / "clothing-ready" / "ship"
        self.blend = Path(blend)
        self.albedo, self.normal = (Path(albedo) if albedo else None), (Path(normal) if normal else None)
        self.object_names = dict(object_names or {})                # {route object name: name in this blend}; passed to the exporter, which renames in memory only
        self.fbx = self.ship / ("lord-z-asm-v5i-ship-%s.fbx" % tag)
        self.cdir = self.ship / ("chain-%s" % tag)
        self.proj = self.canonical / "builds" / "_unity" / ("%s-ship-%s" % (avatar, tag))
        self.pproj = self.canonical / "builds" / "_unity" / ("%s-ship-%s" % (avatar, parent))
        self.avatar_id = "%s-ship-%s" % (avatar, tag)
        self.work = self.repo / "builds" / "_avatar" / self.avatar_id
        self.unity_runner, self.blender_runner, self.log = unity_runner, blender_runner, log
        self.prefab = "Assets/LordZ/Prefabs/%s_%s.prefab" % (self.cfg.get("prefab_stem", "LordZ_Ship"), tag)
        self.rt_prefab = self.prefab.replace(".prefab", "_rt.prefab")

    # ---- helpers ------------------------------------------------------------------------------------------------------------------------------------------------------
    def arm_reference(self):
        """the calibration record that applies to THIS candidate: its own avatar-projects/<avatar>/ship/arm-reference-<tag>.json when it declares one (a candidate whose arm
        joints differ from the product's needs its own measured reference roll: the product's value was solved for the product's skeleton), otherwise the product's
        chain.json#/arm_reference.  A candidate record must carry the same fields and say how its values were measured (`source`)."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("arm-reference-%s.json" % self.tag)
        if not f.is_file():
            return self.cfg.get("arm_reference")
        cal = json.loads(f.read_text(encoding="utf-8"))
        missing = [k for k in ("roll_left_deg", "roll_right_deg", "tolerance_deg", "roundtrip_max_deg", "source") if k not in cal]
        if missing:
            raise ChainError("%s lacks %s" % (f.name, ", ".join(missing)))
        self.log("  armref: using this candidate's own record %s (roll %s / %s)" % (f.name, cal["roll_left_deg"], cal["roll_right_deg"]))
        return cal

    def normals_source(self):
        """The version THIS candidate's body normals are carried from at export, when it declares one: avatar-projects/<avatar>/ship/export-normals-<tag>.json
        {blend, sha256, body, armature, why}.  None when absent (the blend's own stored normals are exported, as before).  The file must be the recorded bytes."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("export-normals-%s.json" % self.tag)
        if not f.is_file():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        missing = [k for k in ("blend", "sha256", "body", "armature", "why") if not d.get(k)]
        if missing:
            raise ChainError("%s lacks %s" % (f.name, ", ".join(missing)))
        if not Path(d["blend"]).is_file() or sha(d["blend"]) != d["sha256"]:
            raise ChainError("%s names a normals source that is missing or is not the recorded bytes" % f.name)
        self.log("  export: body normals carried from %s (%s)" % (Path(d["blend"]).name, d["sha256"][:12]))
        return {k: d[k] for k in ("blend", "sha256", "body", "armature")}

    CONCEAL_KEYS = ("toggle", "shape", "reach_m", "hem_inner_m", "hem_outer_m", "max_depth_m", "thickness_fraction")

    def conceal_source(self):
        """Body shape keys THIS candidate has made at export to pull garment-concealed skin inward (tools/phase/s8_export.py, conceal_under), when it declares them:
        avatar-projects/<avatar>/ship/export-conceal-<tag>.json {"conceal_under": [{toggle, shape, reach_m, hem_inner_m, hem_outer_m, max_depth_m, thickness_fraction}], "why"}.
        None when absent.  The settings are part of what the exported bytes are: reuse compares them (as it does the normals source)."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("export-conceal-%s.json" % self.tag)
        if not f.is_file():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        items = d.get("conceal_under")
        if not d.get("why") or not isinstance(items, list) or not items:
            raise ChainError("%s needs a non-empty conceal_under list and a why" % f.name)
        out = []
        for it in items:
            missing = [k for k in self.CONCEAL_KEYS if it.get(k) in (None, "")]
            if missing:
                raise ChainError("%s: an entry lacks %s" % (f.name, ", ".join(missing)))
            item = dict({k: it[k] for k in self.CONCEAL_KEYS}, **({"fill_passes": int(it["fill_passes"])} if it.get("fill_passes") else {}))
            zones = it.get("hem_zones")
            if zones is not None:                                                 # optional per-hem taper (2026-11-22): open edges below a height use their own taper
                if not isinstance(zones, list) or not zones or any(not isinstance(z, dict) or sorted(z) != ["below_height_m", "hem_inner_m", "hem_outer_m"] for z in zones):
                    raise ChainError("%s: hem_zones must be a list of {below_height_m, hem_inner_m, hem_outer_m}" % f.name)
                if any(not (0 <= float(z["hem_inner_m"]) < float(z["hem_outer_m"])) for z in zones):
                    raise ChainError("%s: a hem zone needs 0 <= hem_inner_m < hem_outer_m" % f.name)
                item["hem_zones"] = [{k: float(z[k]) for k in ("below_height_m", "hem_inner_m", "hem_outer_m")} for z in zones]
            if it.get("closed_shell") is not None:                              # a closed solid band (a sash): see tools/phase/s8_export.py
                if it["closed_shell"] is not True:
                    raise ChainError("%s: closed_shell is either true or absent" % f.name)
                if item.get("fill_passes"):
                    raise ChainError("%s: fill_passes is not defined for a closed_shell piece" % f.name)
                item["closed_shell"] = True
            out.append(item)
        if len({i["toggle"] for i in out}) != len(out):
            raise ChainError("%s: one entry per piece (a toggle is named twice)" % f.name)
        self.log("  export: concealed skin pulled in under %s" % ", ".join(i["toggle"] for i in out))
        return out

    @classmethod
    def _conceal_identity(cls, cu):
        """the settings that change the exported bytes, in one comparable form; None = no such shape key"""
        if not cu:
            return None
        return [dict({k: (float(i[k]) if k not in ("toggle", "shape") else str(i[k])) for k in cls.CONCEAL_KEYS}, fill_passes=int(i.get("fill_passes") or 0),
                     **({"hem_zones": [{k: float(z[k]) for k in ("below_height_m", "hem_inner_m", "hem_outer_m")} for z in i["hem_zones"]]} if i.get("hem_zones") else {}),
                     **({"closed_shell": True} if i.get("closed_shell") else {})) for i in cu]

    def seam_source(self):
        """Garment pieces whose seam twins THIS candidate closes at export (tools/phase/s8_export.py, seam_twins; tools/phase/seam_twins.py):
        avatar-projects/<avatar>/ship/export-seams-<tag>.json {"seam_twins": [{"toggle": piece, "uv_jump": tiles}], "why"}.  None when absent.  Part of what the
        exported bytes are: reuse compares it, as it does the normals source and the concealment."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("export-seams-%s.json" % self.tag)
        if not f.is_file():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        items = d.get("seam_twins")
        if not d.get("why") or not isinstance(items, list) or not items:
            raise ChainError("%s needs a non-empty seam_twins list and a why" % f.name)
        out = []
        for it in items:
            if not isinstance(it, dict) or not it.get("toggle") or sorted(set(it) - {"toggle", "uv_jump"}):
                raise ChainError("%s: an entry is {toggle, [uv_jump]}" % f.name)
            j = float(it.get("uv_jump", 2.0))
            if not j > 1.0:
                raise ChainError("%s: uv_jump must exceed one tile" % f.name)
            out.append({"toggle": str(it["toggle"]), "uv_jump": j})
        if len({i["toggle"] for i in out}) != len(out):
            raise ChainError("%s: one entry per piece (a toggle is named twice)" % f.name)
        self.log("  export: seam twins closed on %s" % ", ".join(i["toggle"] for i in out))
        return out

    @staticmethod
    def _seam_identity(st):
        """None = no seam repair; else [{toggle, uv_jump}] in one comparable form"""
        if not st:
            return None
        return [{"toggle": str(i["toggle"]), "uv_jump": float(i.get("uv_jump", 2.0))} for i in st]

    def hide_slots(self):
        """Toggles whose Off state ALSO swaps the piece's own material slot to a material that draws nothing (unity/review/AFCapture/AFToggles.cs, -afHideSlot), when THIS
        candidate declares them: avatar-projects/<avatar>/ship/toggle-hide-<tag>.json {"hide_slot": [toggle id, ...], "why"}.  [] when absent.  The toggle tool refuses
        a piece that is not exactly one material slot, and verifies both clips by sampling them."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("toggle-hide-%s.json" % self.tag)
        if not f.is_file():
            return []
        d = json.loads(f.read_text(encoding="utf-8"))
        ids = d.get("hide_slot")
        if not d.get("why") or not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i or "," in i or " " in i for i in ids) or len(set(ids)) != len(ids):
            raise ChainError("%s needs a why and a non-empty hide_slot list of distinct toggle ids" % f.name)
        self.log("  toggles: Off also hides the material slot of %s" % ", ".join(ids))
        return list(ids)

    def shader_sources(self):
        """Shader texts THIS candidate installs over the ones cloned from its parent project: avatar-projects/<avatar>/ship/shaders-<tag>.json
        {"shaders": {"<Name>.shader": {"source": repo path, "sha256": of that file}}, "why"}.  {} when absent (the parent's shaders are kept as cloned).  The source
        must be the recorded bytes and must declare the same Shader name as the file it replaces is known by."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("shaders-%s.json" % self.tag)
        if not f.is_file():
            return {}
        d = json.loads(f.read_text(encoding="utf-8"))
        items = d.get("shaders")
        if not d.get("why") or not isinstance(items, dict) or not items:
            raise ChainError("%s needs a why and a non-empty shaders map" % f.name)
        out = {}
        for name, it in items.items():
            src = self.repo / str((it or {}).get("source") or "")
            if not name.endswith(".shader") or "/" in name or "\\" in name or not src.is_file() or sha(src) != (it or {}).get("sha256"):
                raise ChainError("%s: %s must name a .shader file and a repository source with its recorded sha256" % (f.name, name))
            out[name] = src.read_bytes()
        self.log("  project: shader text installed for %s" % ", ".join(sorted(out)))
        return out

    CLOTH_MATERIALS = ("LordZ_ClothBlack", "LordZ_ClothGreen", "LordZ_ClothPanel")

    def double_sided_source(self):
        """Cloth materials THIS candidate has drawn from both sides (tools/phase/LordZShip.cs.txt, -afDoubleSided): avatar-projects/<avatar>/ship/material-shaders-<tag>.json
        {"double_sided": ["LordZ_ClothGreen", ...], "shader": {"name": "AFStandardDoubleSided.shader", "sha256": of the shader text the project must hold}, "why"}.
        [] when absent (every cloth material is Unity Standard).  Only the cloth materials may be named: never the body, the gold or the gem."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("material-shaders-%s.json" % self.tag)
        if not f.is_file():
            return []
        d = json.loads(f.read_text(encoding="utf-8"))
        names, sh = d.get("double_sided"), d.get("shader") or {}
        if (not d.get("why") or not isinstance(names, list) or not names or len(set(names)) != len(names) or any(n not in self.CLOTH_MATERIALS for n in names)
                or set(d) - {"double_sided", "shader", "why", "changed_from", "to_check"} or sh.get("name") != "AFStandardDoubleSided.shader" or not isinstance(sh.get("sha256"), str) or len(sh["sha256"]) != 64):
            raise ChainError("%s needs a why, the shader {name: AFStandardDoubleSided.shader, sha256} and double_sided: a non-empty list of distinct cloth materials (%s)" % (f.name, ", ".join(self.CLOTH_MATERIALS)))
        self._double_sided_shader_sha = sh["sha256"]
        return sorted(names)

    def material_expectation(self):
        """The route's expected bindings for THIS candidate: chain.json's material_expect, with the expected SHADER of each slot whose material this candidate declares
        double-sided set to AF/StandardDoubleSided.  Nothing else is relaxed: the slot's material, textures, importer settings and floats are compared as before, and a
        cloth slot that is double-sided WITHOUT a declaration still fails."""
        exp = json.loads(json.dumps(self.cfg.get("material_expect") or {}))
        ds = set(self.double_sided_source())
        for slots in (exp.get("renderers") or {}).values():
            for sl in (slots.values() if isinstance(slots, dict) else slots):
                if isinstance(sl, dict) and sl.get("material") in ds:
                    sl["shader"] = "AF/StandardDoubleSided"
        return exp

    def require_double_sided_shader(self, declared):
        """BEFORE LordZShip.Build touches a material: a candidate that declares double-sided cloth must find the declared shader bytes in its project, or nothing is built."""
        if not declared:
            return
        shp = self.proj / "Assets" / "LordZ" / "Shaders" / "AFStandardDoubleSided.shader"
        if not shp.is_file() or sha(shp) != self._double_sided_shader_sha:
            raise ChainError("the candidate binds the double-sided shader text %s but the project holds %s: nothing was built" % (self._double_sided_shader_sha[:12], sha(shp)[:12] if shp.is_file() else "no such file"))

    def check_double_sided(self, declared):
        """After LordZShip.Build: the project's shader text is the declared bytes and the build's own report names exactly the declared materials."""
        rp = self.proj / "ship-report.json"
        got = None
        if rp.is_file():
            try:
                got = sorted(x for x in str(json.loads(rp.read_text(encoding="utf-8")).get("double_sided_cloth_materials") or "").split(",") if x)
            except ValueError:
                got = None
        if not declared:
            if got:
                raise ChainError("the build drew %s from both sides but this candidate declares none" % ", ".join(got))
            return
        shp = self.proj / "Assets" / "LordZ" / "Shaders" / "AFStandardDoubleSided.shader"
        if not shp.is_file() or sha(shp) != self._double_sided_shader_sha:
            raise ChainError("the candidate binds the double-sided shader text %s but the project holds %s" % (self._double_sided_shader_sha[:12], sha(shp)[:12] if shp.is_file() else "no such file"))
        if got != list(declared):
            raise ChainError("the candidate declares %s drawn from both sides but the build reports %s" % (", ".join(declared), ", ".join(got) if got else "none (or no report)"))

    def back_cull_source(self):
        """The body's back-face mask THIS candidate has painted at export (tools/phase/s8_export.py, back_cull_mask): avatar-projects/<avatar>/ship/export-backcull-<tag>.json
        {"back_cull_mask": {"attribute", "bones_containing": [...], "min_weight"}, "why"}.  None when absent.  Part of what the exported bytes are: reuse compares it."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("export-backcull-%s.json" % self.tag)
        if not f.is_file():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        it = d.get("back_cull_mask")
        if not d.get("why") or not isinstance(it, dict) or not it.get("attribute") or not isinstance(it.get("bones_containing"), list) or not it["bones_containing"] or any(not isinstance(w, str) or not w for w in it["bones_containing"]):
            raise ChainError("%s needs a why and back_cull_mask {attribute, bones_containing: [words], [min_weight]}" % f.name)
        mw = float(it.get("min_weight", 0.5))
        if not 0.0 < mw <= 1.0:
            raise ChainError("%s: min_weight must be in (0, 1]" % f.name)
        self.log("  export: body back-face mask %s on bones containing %s" % (it["attribute"], ", ".join(it["bones_containing"])))
        return {"attribute": str(it["attribute"]), "bones_containing": [str(w) for w in it["bones_containing"]], "min_weight": mw}

    @staticmethod
    def _back_cull_identity(bc):
        if not bc:
            return None
        return {"attribute": str(bc["attribute"]), "bones_containing": [str(w) for w in bc["bones_containing"]], "min_weight": float(bc.get("min_weight", 0.5))}

    def normal_repair_source(self):
        """Hand (or other named-region) corner normals THIS candidate repairs at export (tools/phase/s8_export.py, normal_repair):
        avatar-projects/<avatar>/ship/export-normalfix-<tag>.json {"normal_repair": {"bones_containing": [...], "min_weight", "min_dot"}, "why"}.  None when absent."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("export-normalfix-%s.json" % self.tag)
        if not f.is_file():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        it = d.get("normal_repair")
        if not d.get("why") or not isinstance(it, dict) or not isinstance(it.get("bones_containing"), list) or not it["bones_containing"] or any(not isinstance(w, str) or not w for w in it["bones_containing"]):
            raise ChainError("%s needs a why and normal_repair {bones_containing: [words], [min_weight], [min_dot]}" % f.name)
        mw, md = float(it.get("min_weight", 0.5)), float(it.get("min_dot", 0.0))
        if not 0.0 < mw <= 1.0 or not -1.0 <= md <= 0.5:
            raise ChainError("%s: min_weight must be in (0, 1] and min_dot in [-1, 0.5]" % f.name)
        self.log("  export: corner normals repaired on bones containing %s" % ", ".join(it["bones_containing"]))
        return {"bones_containing": [str(w) for w in it["bones_containing"]], "min_weight": mw, "min_dot": md}

    @staticmethod
    def _normal_repair_identity(nr):
        if not nr:
            return None
        return {"bones_containing": [str(w) for w in nr["bones_containing"]], "min_weight": float(nr.get("min_weight", 0.5)), "min_dot": float(nr.get("min_dot", 0.0))}

    def rigid_attach_source(self):
        """Small hard ornaments THIS candidate attaches rigidly to the skin at export (tools/phase/s8_export.py, rigid_attach):
        avatar-projects/<avatar>/ship/export-rigid-<tag>.json {"rigid_attach": [{"toggle": piece}], "why"}.  None when absent."""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("export-rigid-%s.json" % self.tag)
        if not f.is_file():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        items = d.get("rigid_attach")
        def _bad(i):
            if not isinstance(i, dict) or not isinstance(i.get("toggle"), str) or not i["toggle"] or set(i) - {"toggle", "hang_from", "move_mm", "place"}:
                return True
            pl = i.get("place")
            if pl is not None:
                def _vec(v):
                    return isinstance(v, list) and len(v) == 3 and all(not isinstance(x, bool) and isinstance(x, (int, float)) for x in v)
                if (i.get("hang_from") is not None or i.get("move_mm") is not None or not isinstance(pl, dict) or set(pl) != {"left", "right"}
                        or any(not isinstance(s, dict) or set(s) != {"centre_m", "normal"} or not _vec(s["centre_m"]) or not _vec(s["normal"]) or sum(x * x for x in s["normal"]) < 0.25 for s in pl.values())
                        or pl["left"]["centre_m"][0] >= 0 or pl["right"]["centre_m"][0] <= 0):
                    return True                                             # both sides declared in full, each on its own side, never combined with another move
            m = i.get("move_mm")
            if m is not None and (i.get("hang_from") is not None or not isinstance(m, dict) or not m or set(m) - {"out", "up", "back"}
                                  or any(isinstance(v, bool) or not isinstance(v, (int, float)) or abs(v) > 40.0 for v in m.values())):
                return True                                                 # a declared move is small (z5l's 73 mm buried the hoops) and never combined with hang_from
            h = i.get("hang_from")
            if h is None:
                return False
            return (not isinstance(h, dict) or set(h) - {"bones_containing", "min_weight", "through_mm"} or not isinstance(h.get("bones_containing"), list) or not h["bones_containing"]
                    or any(not isinstance(w, str) or not w for w in h["bones_containing"]) or not 0.0 < float(h.get("min_weight", 0.5)) <= 1.0 or not 0.0 <= float(h.get("through_mm", 3.0)) <= 20.0)
        if not d.get("why") or not isinstance(items, list) or not items or any(_bad(i) for i in items):
            raise ChainError("%s needs a why and rigid_attach [{toggle, [hang_from: {bones_containing, [min_weight], [through_mm]}] or [move_mm: {out, up, back} each within 40]}]" % f.name)
        if len({i["toggle"] for i in items}) != len(items):
            raise ChainError("%s: a toggle is named twice" % f.name)
        self.log("  export: rigidly attached to the skin: %s" % ", ".join(i["toggle"] for i in items))
        return self._rigid_identity(items)

    @staticmethod
    def _rigid_identity(ra):
        """[{toggle, [hang_from normalised]}] or None: the hang is part of what the exported bytes are"""
        if not ra:
            return None
        out = []
        for i in ra:
            row = {"toggle": str(i["toggle"])}
            h = i.get("hang_from")
            if h:
                row["hang_from"] = {"bones_containing": [str(w) for w in h["bones_containing"]], "min_weight": float(h.get("min_weight", 0.5)), "through_mm": float(h.get("through_mm", 3.0))}
            m = i.get("move_mm")
            if m:
                row["move_mm"] = {k: float(m.get(k, 0.0)) for k in ("out", "up", "back")}
            pl = i.get("place")
            if pl:
                row["place"] = {s: {"centre_m": [float(x) for x in pl[s]["centre_m"]], "normal": [float(x) for x in pl[s]["normal"]]} for s in ("left", "right")}
            out.append(row)
        return out

    def editor_flags(self):
        """Editor switches THIS candidate declares for its Unity runs: avatar-projects/<avatar>/ship/editor-flags-<tag>.json {"flags": [...], "why": "..."}; none when absent"""
        f = self.repo / "avatar-projects" / self.avatar / "ship" / ("editor-flags-%s.json" % self.tag)
        if not f.is_file():
            return []
        flags = json.loads(f.read_text(encoding="utf-8")).get("flags") or []
        from tools.runtime_probe import unity_run as UR
        bad = [x for x in flags if x not in UR.EDITOR_FLAGS_ALLOWED]
        if bad:
            raise ChainError("%s declares Editor flags that are not allowed: %s" % (f.name, ", ".join(bad)))
        return list(flags)

    def model(self):
        return self.proj / self.cfg.get("model_asset", "Assets/LordZ/Model/lord-z.fbx")

    def unity(self, method, name, args, batch=True, quit_=False, env=None, expect=(), outputs=()):
        """Run one Unity method in the successor's project.  `outputs`: files outside the asset tree the job must WRITE (bound by the runner to this run and to the imported model; an earlier copy is renamed
        aside first).  `expect`: assets it must leave in the project -- they must exist AND have been written by this run (a clean no-op that leaves an older file is a failure, not a pass)."""
        logp = self.work / "chain-logs" / ("%s.log" % name)
        logp.parent.mkdir(parents=True, exist_ok=True)
        e = {"UNITY_BATCH": "1" if batch else "0", "AF_AVATAR_ID": self.avatar_id, "AF_OPERATION": name, **({"UNITY_QUIT": "1"} if quit_ else {}), **(env or {})}
        flags = self.editor_flags()
        if flags:
            e["AF_UNITY_EDITOR_FLAGS"] = " ".join(flags)                 # this candidate's Editor runs carry them on every launch (tools.runtime_probe.unity_run.editor_flags: a closed list)
        started = time.time()
        kw = {}
        if _accepts(self.unity_runner, "outputs"):
            kw = {"candidate": (self.model() if self.model().is_file() else None), "outputs": [str(o) for o in outputs]}
        # A job with a storage lifecycle: EVERY Unity call is a phase of it, also one made outside Chain.run (the controller repair's mid-raise run), assessed against the disk as it is now.
        phase, key = None, storage_key(self.cfg)
        if key:
            from factory import storage as _st
            try:
                phase = _st.reserve(self.repo, "unity:%s" % name, float(self.cfg.get("preflight_disk_gb", 2.5)), key=key, bud={**_st.budget(self.repo), "floor_gb": float(self.cfg.get("disk_floor_gb", 20.0))})
            except _st.StorageRefused as exc:
                raise ChainError("unity job %s refused by the disk budget: %s" % (name, exc))
        try:
            res = self.unity_runner(self.proj, method, logp, args, e, **kw)
        finally:
            if phase is not None:
                phase.release()
        self.log("  unity %-18s %s" % (name, "ok" if res["ok"] else "FAILED " + str(res.get("tail", ""))[-160:]))
        if not res["ok"]:
            raise ChainError("unity job %s failed: %s" % (name, str(res.get("tail", ""))[-300:]))
        if res.get("unbound"):
            raise ChainError("unity job %s exited clean but nothing binds it to this run or candidate (EXITED_CLEAN_UNBOUND is not a success)" % name)
        for item in list(expect) + list(outputs):
            p = self.proj / item if not Path(str(item)).is_absolute() else Path(str(item))
            if not p.exists():
                raise ChainError("unity job %s left no %s" % (name, item))
            if p.is_file() and p.stat().st_mtime < started - 2.0:
                raise ChainError("unity job %s left a STALE %s (written %.0f s before the job started, not by it)" % (name, item, started - p.stat().st_mtime))
        return res

    # ---- stages -------------------------------------------------------------------------------------------------------------------------------------------------------
    def export_record_path(self):
        return self.repo / "avatar-projects" / self.avatar / "ship" / ("export-%s.json" % self.tag)

    @staticmethod
    def _normals_identity(nf):
        """What of a normals source changes the exported bytes: the source file's sha256 and the two source objects.  None = the export carries no normals from another file.
        Accepts the declaration ({sha256, body, armature}) and the exporter's report / a receipt ({source_sha256, source_body, source_armature})."""
        if not isinstance(nf, dict):
            return None
        return {"sha256": nf.get("sha256", nf.get("source_sha256")), "body": nf.get("body", nf.get("source_body")), "armature": nf.get("armature", nf.get("source_armature"))}

    def _export_bound(self, nf=None, cu=None, st=None, bc=None, nr=None, ra=None):
        """Why the existing FBX may be reused for THIS blend and THIS normals requirement, or None.  Two receipts count: the chain's own (chain-<tag>/export-receipt.json) and the
        product's tracked export record (export-<tag>.json); each must name this blend's sha256 as its source and this FBX's sha256 as its output, AND the same normals
        dependency as the candidate declares now: absent on both sides, or the same source bytes, body and armature (review R1 at 898658d3: reuse used to look at the blend
        and the FBX only, so adding, changing or removing a normals source left the old FBX accepted).  A receipt that binds blend and FBX but another normals dependency
        is a REFUSAL (ChainError), never a reason to try the weaker record.  A tracked record written before it carried the dependency (no `normals_from` key) binds an
        export only when the candidate declares none: it cannot vouch for one.  A bare file that exists binds nothing."""
        blend_sha, fbx_sha = sha(self.blend), sha(self.fbx)
        want = self._normals_identity(nf)
        want_cu = self._conceal_identity(cu)
        want_st = self._seam_identity(st)
        want_bc = self._back_cull_identity(bc)
        want_nr = self._normal_repair_identity(nr)
        want_ra = self._rigid_identity(ra)

        def conceal_ok(d, where):
            """the same rule as the normals source: a receipt or record that binds blend and FBX but another concealment (or none where one is declared) is a REFUSAL.
            The seam repair is held to it too (a record written before the key existed says none)."""
            had_ra = self._rigid_identity(d.get("rigid_attach"))
            if had_ra != want_ra:
                raise ChainError("%s was exported with %s (%s), but the candidate now declares %s: a stale export is never reused or overwritten -- use a new tag" %
                                 (self.fbx.name, "no rigid attachment" if had_ra is None else "rigid attachment %s" % json.dumps(had_ra), where, "none" if want_ra is None else json.dumps(want_ra)))
            had_nr = self._normal_repair_identity(d.get("normal_repair"))
            if had_nr != want_nr:
                raise ChainError("%s was exported with %s (%s), but the candidate now declares %s: a stale export is never reused or overwritten -- use a new tag" %
                                 (self.fbx.name, "no normal repair" if had_nr is None else "normal repair %s" % json.dumps(had_nr), where, "none" if want_nr is None else json.dumps(want_nr)))
            had_bc = self._back_cull_identity(d.get("back_cull_mask"))
            if had_bc != want_bc:
                raise ChainError("%s was exported with %s (%s), but the candidate now declares %s: a stale export is never reused or overwritten -- use a new tag" %
                                 (self.fbx.name, "no back-face mask" if had_bc is None else "back-face mask %s" % json.dumps(had_bc), where, "none" if want_bc is None else json.dumps(want_bc)))
            had_st = self._seam_identity(d.get("seam_twins"))
            if had_st != want_st:
                raise ChainError("%s was exported with %s (%s), but the candidate now declares %s: a stale export is never reused or overwritten -- use a new tag" %
                                 (self.fbx.name, "no seam repair" if had_st is None else "seam repair %s" % json.dumps(had_st), where, "none" if want_st is None else json.dumps(want_st)))
            had = self._conceal_identity(d.get("conceal_under"))
            if had != want_cu:
                raise ChainError("%s was exported with %s (%s), but the candidate now declares %s: a stale export is never reused or overwritten -- use a new tag" %
                                 (self.fbx.name, "no concealed-skin shape" if had is None else "concealed-skin settings %s" % json.dumps(had), where,
                                  "none" if want_cu is None else json.dumps(want_cu)))
        words = lambda x: "no normals source" if x is None else "normals from %s (%s / %s)" % (str(x.get("sha256"))[:12], x.get("body"), x.get("armature"))
        rc = self.cdir / "export-receipt.json"
        if rc.is_file():
            d = json.loads(rc.read_text(encoding="utf-8"))
            if (d.get("source_blend") or {}).get("sha256") == blend_sha and (d.get("fbx") or {}).get("sha256") == fbx_sha:
                had = self._normals_identity(d.get("normals_from"))
                if had != want:
                    raise ChainError("%s was exported with %s, but the candidate now declares %s: a stale export is never reused or overwritten -- use a new tag" % (self.fbx.name, words(had), words(want)))
                conceal_ok(d, "chain receipt")
                return "chain receipt"
        rec = self.export_record_path()
        if rec.is_file():
            d = json.loads(rec.read_text(encoding="utf-8"))
            if d.get("source_sha256") == blend_sha and (d.get("export") or {}).get("sha256") == fbx_sha:
                if "normals_from" not in d:
                    if want is not None:
                        raise ChainError("%s is bound to this blend only by a tracked record that does not say which normals it was exported with, and the candidate declares %s: "
                                         "that record cannot vouch for it -- use a new tag" % (self.fbx.name, words(want)))
                    conceal_ok(d, "tracked record")
                    return "tracked export record"
                had = self._normals_identity(d.get("normals_from"))
                if had != want:
                    raise ChainError("%s was exported with %s (tracked record), but the candidate now declares %s: a stale export is never reused or overwritten -- use a new tag" % (self.fbx.name, words(had), words(want)))
                conceal_ok(d, "tracked record")
                return "tracked export record"
        return None

    def export(self):
        nf = self.normals_source()                                   # validated BEFORE any reuse: a declared source that is missing or is not the recorded bytes stops here
        cu = self.conceal_source()
        st = self.seam_source()
        bc = self.back_cull_source()
        nr = self.normal_repair_source()
        ra = self.rigid_attach_source()
        if self.fbx.exists():
            how = self._export_bound(nf, cu, st, bc, nr, ra)
            if how is None:
                raise ChainError("%s exists but no receipt binds it to this blend (%s): a stale export is never reused or overwritten -- use a new tag" % (self.fbx.name, sha(self.blend)[:12]))
            self.log("  export: %s is bound to this blend by its %s (skipped)" % (self.fbx.name, how))
            return
        self.cdir.mkdir(parents=True, exist_ok=True)
        spec = self.cdir / "export.spec.json"
        spec.write_text(json.dumps(dict({"blend": str(self.blend), "out_fbx": str(self.fbx), "report": str(self.cdir / "export.json")}, **({"object_names": self.object_names} if self.object_names else {}),
                                        **({"normals_from": nf} if nf else {}), **({"conceal_under": cu} if cu else {}), **({"seam_twins": st} if st else {}), **({"back_cull_mask": bc} if bc else {}), **({"normal_repair": nr} if nr else {}), **({"rigid_attach": ra} if ra else {})), indent=1), encoding="utf-8", newline="\n")
        r = self.blender_runner(self.blend, self.repo / "tools" / "phase" / "s8_export.py", [spec], "export-%s" % self.tag)
        if not r["ok"] or not self.fbx.is_file():
            raise ChainError("the Blender export failed: %s" % r["tail"][-300:])
        rep = json.loads((self.cdir / "export.json").read_text(encoding="utf-8"))
        if rep["sha256"] != sha(self.fbx):
            raise ChainError("the export report does not match the exported file")
        blend_sha = sha(self.blend)
        src = (rep.get("source_blend") or {}).get("sha256")
        if src is not None and src != blend_sha:
            raise ChainError("the export read another blend (%s) than the one given (%s)" % (src[:12], blend_sha[:12]))
        receipt = {"schema": EXPORT_RECEIPT, "avatar_id": self.avatar_id, "tag": self.tag, "source_blend": {"path": str(self.blend).replace("\\", "/"), "sha256": blend_sha},
                   "fbx": {"path": str(self.fbx).replace("\\", "/"), "sha256": rep["sha256"], "bytes": rep.get("bytes")}, "report": {"path": str(self.cdir / "export.json").replace("\\", "/"), "sha256": sha(self.cdir / "export.json")},
                   "source_named_by_exporter": src is not None, "tool": "tools/phase/s8_export.py via tools/phase/ship_finish_chain.py"}
        if self.object_names:
            receipt["object_names"] = self.object_names
        if nf:
            if not isinstance(rep.get("normals_from"), dict) or rep["normals_from"].get("source_sha256") != nf["sha256"]:
                raise ChainError("the candidate declares a normals source but the export report does not say it was used")
            if self._normals_identity(rep["normals_from"]) != self._normals_identity(nf):
                raise ChainError("the export report names other source objects (%s / %s) than the candidate declares (%s / %s)" % (rep["normals_from"].get("source_body"), rep["normals_from"].get("source_armature"), nf["body"], nf["armature"]))
            receipt["normals_from"] = rep["normals_from"]
        if cu:
            if self._conceal_identity(rep.get("conceal_under")) != self._conceal_identity(cu):
                raise ChainError("the candidate declares concealed-skin shapes but the export report does not say they were made with those settings")
            receipt["conceal_under"] = rep["conceal_under"]
        if st:
            if self._seam_identity(rep.get("seam_twins")) != self._seam_identity(st):
                raise ChainError("the candidate declares a seam repair but the export report does not say it was made with those settings")
            receipt["seam_twins"] = rep["seam_twins"]
        if bc:
            if self._back_cull_identity(rep.get("back_cull_mask")) != self._back_cull_identity(bc):
                raise ChainError("the candidate declares a back-face mask but the export report does not say it was painted with those settings")
            receipt["back_cull_mask"] = rep["back_cull_mask"]
        if nr:
            if self._normal_repair_identity(rep.get("normal_repair")) != self._normal_repair_identity(nr):
                raise ChainError("the candidate declares a normal repair but the export report does not say it was made with those settings")
            receipt["normal_repair"] = rep["normal_repair"]
        if ra:
            if self._rigid_identity(rep.get("rigid_attach")) != self._rigid_identity(ra):
                raise ChainError("the candidate declares a rigid attachment but the export report does not say it was made")
            receipt["rigid_attach"] = rep["rigid_attach"]
        (self.cdir / "export-receipt.json").write_text(json.dumps(receipt, indent=1), encoding="utf-8", newline="\n")
        rec = self.export_record_path()
        if not rec.is_file() and rec.parent.is_dir():              # the product's tracked record (read by the live preview) is written by the chain, not by hand
            pf = self.ship / ("lord-z-asm-v5i-ship-%s.fbx" % self.parent)
            rec.write_text(json.dumps({"schema": "af-ship-export-record/1", "avatar_id": self.avatar_id, "tag": self.tag, "export": receipt["fbx"], "source_blend": receipt["source_blend"]["path"],
                                       "source_sha256": blend_sha, "tool": receipt["tool"], "report": receipt["report"]["path"],
                                       "normals_from": self._normals_identity(receipt.get("normals_from")),          # null = none; the key is always written, so reuse can tell "none" from "not recorded"
                                       "conceal_under": self._conceal_identity(receipt.get("conceal_under")),
                                       "seam_twins": self._seam_identity(receipt.get("seam_twins")),
                                       "back_cull_mask": self._back_cull_identity(receipt.get("back_cull_mask")),
                                       "normal_repair": self._normal_repair_identity(receipt.get("normal_repair")),
                                       "rigid_attach": self._rigid_identity(receipt.get("rigid_attach")),
                                       "parent": {"tag": self.parent, "fbx_sha256": sha(pf) if pf.is_file() else None}}, indent=1) + "\n", encoding="utf-8", newline="\n")

    def _project_inputs(self):
        """What a project of this successor must have been cloned from: the exported FBX and the replacement textures of this run."""
        d = {"fbx_sha256": sha(self.fbx), "albedo_sha256": sha(self.albedo) if self.albedo else None, "normal_sha256": sha(self.normal) if self.normal else None, "parent": self.parent}
        ds = self.double_sided_source()
        if ds:
            d["double_sided_materials"] = ds                         # only when declared, so projects cloned before the option existed still match
        return d

    def project(self):
        if (self.proj / "Assets" / "LordZ" / "Model" / "lord-z.fbx").is_file() and sha(self.proj / "Assets" / "LordZ" / "Model" / "lord-z.fbx") == sha(self.fbx):
            want = self._project_inputs()
            rc = self.proj / "chain-project-receipt.json"
            if rc.is_file():
                got = json.loads(rc.read_text(encoding="utf-8")).get("inputs") or {}
                diff = [k for k in want if got.get(k) != want[k]] + [k for k in got if k not in want]      # a declaration made, changed or WITHDRAWN after the clone
                if diff:
                    raise ChainError("%s holds this export but was cloned with other inputs (%s): refusing to reuse or overwrite a project -- use a new tag" % (self.proj.name, ", ".join(diff)))
            else:                                                  # a project made before receipts existed: the replacement textures are compared file by file
                for src, names in ((self.albedo, self.cfg["textures"]["albedo"]), (self.normal, self.cfg["textures"]["normal"])):
                    for dest in (names if src is not None else []):
                        if not (self.proj / dest).is_file() or sha(self.proj / dest) != sha(src):
                            raise ChainError("%s holds this export but %s is not the replacement texture given to this run: refusing to reuse or overwrite a project -- use a new tag" % (self.proj.name, dest))
            self.log("  project: %s holds this export and these textures (skipped)" % self.proj.name)
            return
        if self.proj.exists():
            raise ChainError("%s exists but does not hold this export: refusing to overwrite a project" % self.proj)
        P, S = self.proj, self.pproj
        (P / "Assets" / "LordZ").mkdir(parents=True)
        for d in ("Packages", "ProjectSettings"):
            shutil.copytree(S / d, P / d)
        for d in ("XR", "AvatarFactory", "Editor", "AFCapture"):
            shutil.copytree(S / "Assets" / d, P / "Assets" / d)
            if (S / "Assets" / (d + ".meta")).is_file():
                shutil.copy2(S / "Assets" / (d + ".meta"), P / "Assets" / (d + ".meta"))
        for d in ("Textures", "Model", "Shaders"):
            if not (S / "Assets" / "LordZ" / d).is_dir():
                if d == "Shaders":
                    raise ChainError("the parent project has no Assets/LordZ/Shaders: the double-sided body shader would be lost (the z3q..z3x regression); seed it before cloning")
                continue
            shutil.copytree(S / "Assets" / "LordZ" / d, P / "Assets" / "LordZ" / d)
            if (S / "Assets" / "LordZ" / (d + ".meta")).is_file():
                shutil.copy2(S / "Assets" / "LordZ" / (d + ".meta"), P / "Assets" / "LordZ" / (d + ".meta"))
        shutil.copy2(S / "Assets" / "LordZ.meta", P / "Assets" / "LordZ.meta")
        if (S / "Library").is_dir() and self.cfg.get("copy_library", True):
            shutil.copytree(S / "Library", P / "Library")                                 # pure import cache; with copy_library false the first Unity job re-imports (bounded by the job timeout) and the successor costs ~1.3 GB less
        (P / "Assets" / "LordZ" / "Model" / "lord-z.fbx.meta").unlink(missing_ok=True)
        for src, names in ((self.albedo, self.cfg["textures"]["albedo"]), (self.normal, self.cfg["textures"]["normal"])):
            if src is not None:
                for dest in names:
                    shutil.copy2(src, P / dest)
        shutil.copy2(self.fbx, P / "Assets" / "LordZ" / "Model" / "lord-z.fbx")
        if sha(P / "Assets" / "LordZ" / "Model" / "lord-z.fbx") != sha(self.fbx):
            raise ChainError("the imported asset differs from the export after the copy")
        for name, text in self.shader_sources().items():          # a candidate's own shader text replaces the cloned file's bytes; its .meta (the guid materials point at) stays
            dst = P / "Assets" / "LordZ" / "Shaders" / name
            if not dst.is_file() or not Path(str(dst) + ".meta").is_file():
                raise ChainError("the candidate declares shader %s but the cloned project has no such shader (with its .meta) to replace" % name)
            dst.write_bytes(text)
        shaders = {str(f.relative_to(P)).replace("\\", "/"): sha(f) for f in sorted((P / "Assets" / "LordZ" / "Shaders").rglob("*")) if f.is_file()} if (P / "Assets" / "LordZ" / "Shaders").is_dir() else {}
        (P / "chain-project-receipt.json").write_text(json.dumps({"schema": PROJECT_RECEIPT, "avatar_id": self.avatar_id, "tag": self.tag, "inputs": self._project_inputs(), "shaders": shaders}, indent=1),
                                                      encoding="utf-8", newline="\n")
        self.log("  project: cloned %s -> %s" % (S.name, P.name))

    def build(self):
        P = self.proj
        ds = self.double_sided_source()
        self.require_double_sided_shader(ds)                         # a stale shader or a changed declaration refuses before anything in the project is written
        shutil.copy2(self.repo / "tools" / "phase" / "LordZShip.cs.txt", P / "Assets" / "Editor" / "LordZShip.cs")
        self.sync_capture_tools()
        self.unity("LordZShip.Build", "build", (["-afDoubleSided", ",".join(ds)] if ds else []), quit_=True, expect=["Assets/LordZ/Prefabs/%s.prefab" % self.cfg.get("prefab_stem", "LordZ_Ship")], outputs=[self.proj / "ship-report.json"])
        self.check_double_sided(ds)
        self.recover_arm_reference()
        self.reference_pose()
        hide = self.hide_slots()
        hide_args = ["-afHideSlot", ",".join(hide)] if hide else []
        self.unity("AFToggles.Build", "toggles", ["-afPrefab", "Assets/LordZ/Prefabs/%s.prefab" % self.cfg.get("prefab_stem", "LordZ_Ship"), "-afOutPrefab", "Assets/LordZ/Prefabs/%s_Toggles.prefab" % self.cfg.get("prefab_stem", "LordZ_Ship"),
                                                    "-afToggleDir", "Assets/LordZ/Toggles", "-afReport", self.work / "toggles.txt", *hide_args], expect=["Assets/LordZ/Prefabs/%s_Toggles.prefab" % self.cfg.get("prefab_stem", "LordZ_Ship")],
                   outputs=[self.work / "toggles.txt"])
        if hide:                                                     # the tool's own report must say each declared slot was verified in both states
            said = (self.work / "toggles.txt").read_text(encoding="utf-8", errors="replace")
            missing = [i for i in hide if ("verify hide %s Off" % i) not in said or ("verify hide %s On" % i) not in said]
            if missing:
                raise ChainError("the toggle tool did not report a verified hidden slot for %s" % ", ".join(missing))
        fx_src = self.repo / self.cfg["fx_spec"]
        fx_tag = fx_src.with_name("%s-%s%s" % (fx_src.stem, self.tag, fx_src.suffix))      # a candidate with its OWN drivers (shapes its parent does not have) declares fx-spec-<tag>.json beside the product spec
        if fx_tag.is_file():
            fx_src = fx_tag
            self.log("  fx: using this candidate's own spec %s" % fx_tag.name)
        fx = json.loads(fx_src.read_text(encoding="utf-8").replace("{tag}", self.tag))
        fx["report"] = str(self.work / "fx.txt")
        fxp = self.work / "fx-spec.json"
        fxp.write_text(json.dumps(fx, indent=1), encoding="utf-8", newline="\n")
        self.unity("AFFx.Build", "fx", ["-afFxSpec", fxp], batch=False, expect=[self.prefab, "Assets/LordZ/Fx/FX_Combined.controller"], outputs=[self.work / "fx.txt"])
        self.unity("AFRuntimePrep.Run", "rtprep", ["-afPrefab", self.prefab, "-afOutPrefab", self.rt_prefab, "-afOscParams", ",".join(self.cfg["osc_params"]), "-afReport", self.work / "rtprep.txt"], quit_=True, expect=[self.rt_prefab],
                   outputs=[self.work / "rtprep.txt"])
        self.adopt()

    def recover_arm_reference(self):
        """`LordZShip.Build`'s CreateFromThisModel reimport just gave the FBX a fresh, uncalibrated Humanoid Avatar
        (its own modelled bind pose). If this avatar declares an `arm_reference` calibration (lord-z does; an
        avatar that does not is left untouched -- no chain-wide default), reapply it before anything downstream
        (toggles, FX, adopt) reads this Avatar, then READ BACK the exact successor's resulting Avatar and the
        PoseDump bind/rest roundtrip and verify both against the declared record (`factory.limbs.arm_reference_verify`)
        -- finding tpose-skeleton.json or a mock call is not verification."""
        cal = self.arm_reference()
        if not cal:
            self.log("  armref: %s declares no arm_reference calibration (skipped)" % self.avatar)
            return None
        from factory.limbs import arm_reference_verify as V
        from tools.phase import pose_spec, roundtrip_gate
        for name in ("TPoseSkeleton", "PoseDump"):
            shutil.copy2(self.repo / "tools" / "phase" / (name + ".cs.txt"), self.proj / "Assets" / "Editor" / (name + ".cs"))
        # explicit on every run so an inherited diagnostic env var (AF_TPOSE/AF_STALE left set by an earlier scratch eval in this same shell) can never
        # silently change a production build: these two keys are always sent, never left to TPoseSkeleton.cs's own env-unset default.
        self.unity("TPoseSkeleton.Run", "armref", [], quit_=True,
                   env={"AF_TPOSE": "1", "AF_STALE": "0", "AF_ROLL_L": str(cal["roll_left_deg"]), "AF_ROLL_R": str(cal["roll_right_deg"]),
                        "AF_ROLL_LOWER_L": str(cal.get("lower_roll_left_deg", 0.0)), "AF_ROLL_LOWER_R": str(cal.get("lower_roll_right_deg", 0.0)),
                        # always sent (empty = off), like the keys above: a value left in the shell can never reach a build whose record does not declare it
                        "AF_HAND_KNUCKLE_ELEV_L": "" if cal.get("hand_knuckle_elev_left_deg") is None else str(cal["hand_knuckle_elev_left_deg"]),
                        "AF_HAND_KNUCKLE_ELEV_R": "" if cal.get("hand_knuckle_elev_right_deg") is None else str(cal["hand_knuckle_elev_right_deg"]),
                        "AF_HANDS_REFERENCE": str(cal.get("hands_reference") or ""),
                        "AF_LEGS_REFERENCE": str(cal.get("legs_reference") or ""),
                        "AF_LEGS_FRACTION": str(cal.get("legs_reference_fraction", 1.0)),
                        **{"AF_ROLL_%s_%s" % (seg.upper(), sd[0]): str((cal.get("leg_roll_deg") or {}).get(sd + seg, 0.0)) for seg in ("UpperLeg", "LowerLeg", "Foot") for sd in ("Left", "Right")}},
                   outputs=[self.proj / n for n in ("tpose-skeleton.json", "imported-arm-frames.json", "applied-arm-frames.json", "reimported-arm-frames.json")])
        spec = self.work / "armref-pose-spec.json"
        spec.write_text(json.dumps({"poses": pose_spec.poses()}), encoding="utf-8", newline="\n")
        dump = self.work / "armref-dump"
        self.unity("PoseDump.Run", "armref-posedump", [], env={"AF_POSE_SPEC": str(spec), "AF_POSE_OUT": str(dump)}, outputs=[dump / "meta.json"])
        tpose_skeleton = json.loads((self.proj / "tpose-skeleton.json").read_text(encoding="utf-8"))
        human_before = json.loads((self.proj / "human-mapping-post-build.json").read_text(encoding="utf-8")) if (self.proj / "human-mapping-post-build.json").is_file() else []
        imported_frames = json.loads((self.proj / "imported-arm-frames.json").read_text(encoding="utf-8"))
        applied_frames = json.loads((self.proj / "applied-arm-frames.json").read_text(encoding="utf-8"))
        meta = json.loads((dump / "meta.json").read_text(encoding="utf-8"))
        roundtrip = roundtrip_gate.check_dump(meta)
        human_after_reimport = tpose_skeleton.get("human_after_reimport")
        report = V.verify(cal, tpose_skeleton, human_before, roundtrip=roundtrip, imported_frames=imported_frames, applied_frames=applied_frames,
                           human_after_reimport=human_after_reimport)
        # what the record asked of the hands and legs must be what the script reports it did (a declared option that silently did nothing is a failure, not a pass)
        for side, key in (("Left", "hand_knuckle_elev_left_deg"), ("Right", "hand_knuckle_elev_right_deg")):
            if cal.get(key) is not None:
                got = ((tpose_skeleton.get("hand_knuckle_elev") or {}).get(side) or {}).get("after_deg")
                if got is None or abs(float(got) - float(cal[key])) > 0.5:
                    report["ok"] = False
                    report["problems"].append("%s hand reference: asked for a knuckle line at %s degrees, the import reports %s" % (side, cal[key], got))
        if (cal.get("hands_reference") or "") != (tpose_skeleton.get("hands_reference") or ""):
            report["ok"] = False
            report["problems"].append("hands reference: asked for %r, the import reports %r" % (cal.get("hands_reference"), tpose_skeleton.get("hands_reference")))
        elif cal.get("hands_reference"):
            for side in ("Left", "Right"):
                got = (tpose_skeleton.get("hands_reference_applied") or {}).get(side) or {}
                if got.get("hand_off_forearm_after_deg") is None or abs(float(got["hand_off_forearm_after_deg"])) > 0.5 or abs(float(got.get("knuckle_elev_after_deg", 99.0))) > 3.0:
                    report["ok"] = False
                    report["problems"].append("%s hand reference: asked for a hand straight along the forearm with a level knuckle line, the import reports %s" % (side, got or None))
        report["hands_reference"] = tpose_skeleton.get("hands_reference")
        report["hands_reference_applied"] = tpose_skeleton.get("hands_reference_applied")
        if (cal.get("legs_reference") or "") != (tpose_skeleton.get("legs_reference") or ""):
            report["ok"] = False
            report["problems"].append("legs reference: asked for %r, the import reports %r" % (cal.get("legs_reference"), tpose_skeleton.get("legs_reference")))
        for bone, want in (cal.get("leg_roll_deg") or {}).items():
            got = (tpose_skeleton.get("applied_leg_roll_deg") or {}).get(bone)
            if got is None or abs(float(got) - float(want)) > 1e-3:
                report["ok"] = False
                report["problems"].append("%s reference roll: asked for %s degrees, the import reports %s" % (bone, want, got))
        if cal.get("legs_reference") and abs(float(tpose_skeleton.get("legs_fraction", -1)) - float(cal.get("legs_reference_fraction", 1.0))) > 1e-6:
            report["ok"] = False
            report["problems"].append("legs reference fraction: asked for %s, the import reports %s" % (cal.get("legs_reference_fraction", 1.0), tpose_skeleton.get("legs_fraction")))
        report["applied_leg_roll_deg"] = tpose_skeleton.get("applied_leg_roll_deg")
        report["roundtrip_table"] = roundtrip.get("table")
        report["hand_knuckle_elev"] = tpose_skeleton.get("hand_knuckle_elev")
        report["legs_reference"] = tpose_skeleton.get("legs_reference")
        (self.work / "armref-verify.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        self.log("  armref: %s" % ("verified" if report["ok"] else "FAILED: " + "; ".join(report["problems"])))
        if not report["ok"]:
            raise ChainError("arm reference calibration did not verify on %s: %s" % (self.avatar_id, "; ".join(report["problems"])))
        return report

    def adopt(self):
        from factory.avatar import bridge
        from factory.recipes import learning
        from tools.runtime_probe import unity_run
        diag = learning.production_refusals(self.proj)
        if diag:                                                  # a qualification copy may be exported, imported, built, read back and captured; it is never assembled into a candidate
            raise ChainError("adopt refused: " + "; ".join(diag))
        bridge.sync_bridge(self.repo, self.proj)
        out = self.work / "assemble-report.json"
        res = unity_run.run_project_job(self.proj, "AvatarFactory.Bridge.AdoptAssemble", self.work / "chain-logs" / "adopt.log", ["-afManifest", str(self.repo / "manifests" / ("%s.json" % self.avatar_id)), "-afOut", str(out)],
                                        batch=True, timeout=1500, repo=self.repo, candidate=self.proj / "Assets/LordZ/Model/lord-z.fbx", outputs=[out], identity={"avatar_id": self.avatar_id, "operation": "adopt-assemble"})
        d = json.loads(out.read_text(encoding="utf-8"))
        if res.get("status") != "COMPLETED" or d.get("result") != "PASS":
            raise ChainError("adopt/assemble did not pass: %s %s" % (res.get("status"), d.get("errors")))
        ident = self.assembly()
        if ident is not None:                                                  # the assembly the SDK statistics and the adopted prefab were made on (read by the export-budget measurement)
            (self.work / "assemble-assembly.json").write_text(json.dumps({"assembly_sha256": ident["assembly_sha256"], "classes": ident["classes"], "model_sha256": sha(self.model())}, indent=1), encoding="utf-8", newline="\n")

    def sync_capture_tools(self):
        """Install the repository's capture scripts through tools.phase.capture_tools.install (the one mechanism that also writes AFToolStamp, the digest the compiled code
        must carry).  2026-11-19: this used to copy the scripts and leave an inherited stamp as it was; a project cloned from its parent then carried the parent's digest
        over newer scripts, the stills job refused (correctly) and the face job, which did not check, reported COMPLETED on the same mismatch.  Nothing is rewritten when
        the installed bytes and the stamp already agree, so an unchanged project is not recompiled."""
        from tools.phase import capture_tools as CT
        src = self.repo / "unity" / "review" / "AFCapture"
        names = sorted(f.name for f in src.glob("*.cs") if f.name != CT.STAMP)
        if self.capture_tool_problems() or any(CT._sha((src / n).read_bytes()) != CT.installed(self.proj).get(n) for n in names):
            ident = CT.install(self.repo, self.proj, names)
            self.log("  capture tools: installed with stamp %s" % ident["stamp"][:12])
        bad = self.capture_tool_problems()
        if bad:
            raise ChainError("capture tools are not installed consistently: %s" % "; ".join(bad))

    def capture_tool_identity(self):
        """what is installed NOW: {installed: {name: sha256}, stamp: the digest those scripts must compile with}"""
        from tools.phase import capture_tools as CT
        now = CT.installed(self.proj)
        return {"installed": now, "stamp": CT.stamp_digest(now)}

    def capture_tool_problems(self):
        """[] when the project's generated stamp names the digest of the scripts installed beside it"""
        from tools.phase import capture_tools as CT
        f = CT.editor_dir(self.proj) / CT.STAMP
        if not f.is_file():
            return ["no %s is installed" % CT.STAMP]
        want = self.capture_tool_identity()["stamp"]
        return [] if ('"%s"' % want) in f.read_text(encoding="utf-8") else ["%s does not carry the digest of the installed scripts (%s)" % (CT.STAMP, want)]

    def capture_identity_problems(self, marker):
        """[] when a job's completion marker shows it loaded and was compiled from exactly the scripts installed now"""
        from tools.phase import capture_tools as CT
        ident = self.capture_tool_identity()
        return self.capture_tool_problems() + CT.loaded_problems(marker.get("capture_tools_loaded"), ident) + CT.compiled_problems(marker.get("compiled_tools"), ident)

    def captures(self):
        self.sync_capture_tools()
        caps = self.work / "captures"
        common = ["-afPrefab", self.rt_prefab, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off"]
        def done(grp):
            # captures of one successor are made once -- but a group is REUSED only when its marker is of this avatar, this project and this imported model, and the Unity assembly it was taken on is the
            # assembly as it is now (a marker alone, or one naming another candidate, binds nothing).  A group that does not qualify is set aside under a .stale name (never deleted) and made again.
            why = self.capture_group_problems(caps / grp)
            if not why:
                self.log("  captures: %s complete for this candidate and assembly (skipped)" % grp)
                return True
            if (caps / grp).exists():
                stamp, k = time.strftime("%Y%m%dT%H%M%S"), 0
                aside = caps / ("%s.stale-%s" % (grp, stamp))
                while aside.exists():
                    k += 1
                    aside = caps / ("%s.stale-%s-%d" % (grp, stamp, k))
                (caps / grp).rename(aside)
                self.log("  captures: %s not reusable (%s); set aside as %s" % (grp, "; ".join(why)[:200], aside.name))
            return False

        def made(grp):
            # a job that reports COMPLETED with other code than is installed has not produced evidence: refuse here, at execution, and leave its folder to be set aside
            mk = caps / grp / "DONE.json"
            try:
                d = json.loads(mk.read_text(encoding="utf-8")) if mk.is_file() else {}
            except ValueError:
                d = {}
            if d.get("status") == "COMPLETED":
                why = self.capture_identity_problems(d)
                if why:
                    raise ChainError("capture %s reported COMPLETED with unverified tools: %s" % (grp, "; ".join(why)[:400]))
            ident = self.assembly()
            if ident is not None:
                (caps / grp / "assembly.json").write_text(json.dumps({"assembly_sha256": ident["assembly_sha256"], "classes": ident["classes"], "model_sha256": sha(self.model())}, indent=1), encoding="utf-8", newline="\n")
        if not done("face"):
            self.unity("AFFace.Run", "face", ["-afCaptureOut", caps / "face", "-afScene", "Assets/LordZ/%s_%s_rt.unity" % (self.cfg.get("prefab_stem", "LordZ_Ship"), self.tag), "-afFaceMesh", self.cfg.get("face_mesh", "Lord_Z_Base_Body"), "-afGaze", "2"], batch=False)
            made("face")
        if not done("stills"):
            self.unity("AFGarment.Run", "stills", ["-afCaptureOut", caps / "stills", *common, "-afPoses", self.cfg["stills_poses"], "-afFrames", "10", "-afSeqKeys", self.cfg["seq_keys"]], batch=False)
            made("stills")
        if not done("hires"):
            self.unity("AFGarment.Run", "hires", ["-afCaptureOut", caps / "hires", *common, "-afPoses", "rest", "-afWholeHalf", "1.05", "-afWholeY", "1.03", "-afCollar", "1", "-afCollarHalf", "0.34", "-afCollarClose", "0.13", "-afCollarToggle", self.cfg.get("collar_toggle", "Toggle_collar_off"), "-afNoClose", "1"], batch=False)
            made("hires")

    def assembly(self):
        from factory.avatar import capture_chain as CC
        return CC.assembly_identity(self.proj, self.cfg.get("asset_root", "Assets/LordZ"))

    def capture_group_problems(self, group):
        """[] when a capture group may be reused for this successor; otherwise why not."""
        m = Path(group) / "DONE.json"
        if not m.is_file():
            return ["no completion marker"]
        try:
            d = json.loads(m.read_text(encoding="utf-8")) or {}
        except ValueError:
            return ["unreadable completion marker"]
        probs = []
        if d.get("status") != "COMPLETED":
            probs.append("marker status %s" % d.get("status"))
        if d.get("avatar_id") != self.avatar_id:
            probs.append("marker is of %s" % d.get("avatar_id"))
        if str(d.get("project") or "").replace("\\", "/").rstrip("/").lower() != str(self.proj).replace("\\", "/").rstrip("/").lower():
            probs.append("marker is of another project")
        a = Path(group) / "assembly.json"
        rec = json.loads(a.read_text(encoding="utf-8")) if a.is_file() else None
        if rec is None:
            probs.append("the group does not record the assembly it was captured on")
        else:
            if not self.model().is_file() or rec.get("model_sha256") != sha(self.model()):
                probs.append("captured from another imported model")
            cur = self.assembly()
            if cur is None or rec.get("assembly_sha256") != cur["assembly_sha256"]:
                probs.append("the Unity assembly changed since the capture")
        probs += self.capture_identity_problems(d)             # the tools that ran must be the tools installed now (loaded bytes, compiled stamp, no failed compile)
        return probs

    def regression(self):
        reg = self.work / "regression"
        common = ["-afPrefab", self.rt_prefab, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off"]
        self.unity("AFGarment.Run", "walk", ["-afCaptureOut", reg / "walk", *common, "-afPoses", "rest,w0,w1,w2,w3,w4,w5,lsit,rsit", "-afFrames", "6", "-afSeqKeys", "rest,w0,w1,w2,w3,w4,w5,w0,rest,lsit,rest,rsit,rest,lcrouch,rest", "-afDump", reg / "walk" / "dump"], batch=False)
        self.leg_direction()
        self.unity("AFControllerAudit.Run", "audit", ["-afController", "Assets/LordZ/Fx/FX_Combined.controller", "-afCaptureOut", reg / "audit", "-afPrefab", self.rt_prefab])
        self.unity("AFSimPlay.Start", "sim", ["-afController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPrefab", self.rt_prefab, "-afCaptureOut", reg / "sim"], batch=False)
        self.pose_dump()

    def pose_dump(self):
        """The cloth pose dump of this candidate (straight bends, the knees-out and frog squats, the client's crouch clip) with its inputs receipt, then the
        skin-through-cloth measurement.  Its own step so an existing candidate can be measured again without repeating the walk, audit and simulation passes."""
        reg = self.work / "regression"
        common = ["-afPrefab", self.rt_prefab, "-afFxController", FX_CONTROLLER, "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off"]
        from tools.phase import skin_showthrough as SS
        (reg / "dump" / SS.INPUTS_RECEIPT).unlink(missing_ok=True)                   # a receipt of an earlier dump never survives into this one
        before = self._dump_inputs()
        self.unity("AFGarment.Run", "pose-dump", ["-afCaptureOut", reg / "dump", *common, "-afPoses", "rest,crouch,sit,lhip90,rhip90,lcrouch," + SHOWTHROUGH_POSES + ",proxy_crouch_still", "-afProxyDir", PROXY_DIR, "-afProxyClips", "crouch_still",
                                                      "-afNoImages", "1", "-afDump", reg / "dump" / "dump"], batch=False)
        try:
            SS.write_inputs_receipt(reg / "dump", before, self._dump_inputs())      # ties THIS run to the prefab, controller, model and .meta it posed (review R2a at 2b009d8e)
        except (OSError, ValueError) as exc:
            self.log("  pose dump: no inputs receipt (%s)" % exc)
        self.skin_showthrough()

    def _dump_inputs(self):
        meta = Path(str(self.model()) + ".meta")
        ident = lambda rel, path: {"path": str(rel).replace(chr(92), "/"), "sha256": sha(path) if Path(path).is_file() else None}  # noqa: E731
        return {"model": ident(self.model(), self.model()), "meta": ident(meta, meta), "prefab": ident(self.rt_prefab, self.proj / self.rt_prefab), "controller": ident(FX_CONTROLLER, self.proj / FX_CONTROLLER)}

    def skin_showthrough(self):
        """Covered skin seen THROUGH cloth in every dumped pose of this import (tools/phase/skin_showthrough.py): <work>/skin-showthrough.json.
        Bound (review R2 at f25d0cb1) to what was measured: the model and its .meta, the runtime prefab the dump posed (outfit, renderers, corrective bindings), the
        controller that drives the correctives, the measurement's settings and version, and the dump run itself (every dump file hashed as it is read, the dump
        tool's report and run record).  A clean verdict needs every required pose measured.  It does not stop the chain; the human-test gate validates the record
        against the current files and refuses a motion or release judgement while it FAILS or is unverified.  Editor poses only: a clean result is not a runtime PASS."""
        from tools.phase import skin_showthrough as SS
        dump = self.work / "regression" / "dump" / "dump"
        out = self.work / "skin-showthrough.json"
        inputs = {}
        try:
            ev = SS.dump_evidence(dump)                                 # hashed BEFORE measuring: these are the bytes the numbers come from
            # what the dump posed comes from the receipt the dump step wrote around its own run, never from hashing the files as they are now (review R2a): an older
            # dump of a since-changed outfit then has other inputs than the current ones, and the gate refuses it
            rp = dump.parent / SS.INPUTS_RECEIPT
            inputs = (json.loads(rp.read_text(encoding="utf-8")).get("inputs") or {}) if rp.is_file() else {}
            res = SS.measure(dump)
            pics = self.work / "skin-showthrough"
            pics.mkdir(parents=True, exist_ok=True)
            for pz, r in res["poses"].items():
                if r["through_cloth"]["worst_view"]:
                    SS.render(dump, res, pz, pics / ("%s_%s.png" % (pz, r["through_cloth"]["worst_view"])))
            rec = SS.build_record(res, inputs=inputs, dump=ev)
        except Exception as exc:  # noqa: BLE001 - a dump that cannot be read is unverified, never passed
            rec = {"schema": SS.SCHEMA, "poses": {}, "inputs": inputs, "verdict": {"status": "NOT_MEASURED", "limit_cm2": SS.LIMIT_CM2, "problems": ["%s: %s" % (type(exc).__name__, str(exc)[:300])]}}
        rec["avatar_id"] = self.avatar_id
        out.write_text(json.dumps(rec, indent=1), encoding="utf-8", newline=chr(10))
        self.log("  skin through cloth: %s" % rec["verdict"]["status"])
        for b in rec["verdict"]["problems"]:
            self.log("    " + b)
        # the second record (opening or penetration) belongs to exactly this first record: an older one never survives a new measurement, and it is made only when
        # the first record FAILS (tools/phase/skin_opening.py; minutes of CPU).  It changes nothing in the first record; the gate decides what it is worth.
        op = self.work / "skin-opening.json"
        op.unlink(missing_ok=True)
        if rec["verdict"]["status"] == "FAIL" and self.cfg.get("skin_opening", True):
            try:
                from tools.phase import skin_opening as SO
                doc = SO.build(self.work)
                op.write_text(json.dumps(doc, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
                state, why = SO.resolve(rec, out, doc)
                self.log("  opening or penetration: %s (%s)" % (state, why[:300]))
            except Exception as exc:  # noqa: BLE001 - no second record: the first record's FAIL stands
                self.log("  opening or penetration: no record (%s: %s)" % (type(exc).__name__, str(exc)[:200]))
        return rec

    def reference_pose(self):
        """Signed audit of the Humanoid reference pose this build just stored (factory.limbs.reference_pose_audit): hand side, palm direction, left/right agreement, knee
        behind the leg line.  Runs for EVERY avatar on the import's own .meta, after the arm reference (if any) was reapplied.  Written to <work>/reference-pose-audit.json and
        bound to the .meta's sha256.  A structural failure stops the build; an import that cannot be audited is recorded UNVERIFIED, never as a pass."""
        from factory.limbs import reference_pose_audit as RP
        meta = Path(str(self.proj / self.cfg.get("model_asset", "Assets/LordZ/Model/lord-z.fbx")) + ".meta")
        out = self.work / "reference-pose-audit.json"
        self.work.mkdir(parents=True, exist_ok=True)
        try:
            limits = (self.arm_reference() or {}).get("reference_pose_limits") if hasattr(self, "arm_reference") else None
            rep = RP.audit_meta_file(meta, limits=limits)
        except (OSError, RP.AuditError) as exc:
            rep = {"schema": RP.SCHEMA, "result": "UNVERIFIED", "ok": False, "problems": [], "why_unverified": str(exc), "runtime_ik": RP.RUNTIME}
        rep["avatar_id"] = self.avatar_id
        rep["stance_against_model"] = RP.stance_against_model_file(meta, meta.with_suffix(""))          # sideways stance of the stored reference against the model's own bind
        out.write_text(json.dumps(rep, indent=1), encoding="utf-8", newline=chr(10))
        self.log("  reference pose: %s%s" % (rep["result"], (" (" + rep.get("why_unverified", "") + ")") if rep["result"] == "UNVERIFIED" else ""))
        self.log("  stance against the model: %s %s" % (rep["stance_against_model"]["state"], "; ".join(rep["stance_against_model"].get("problems") or []) or rep["stance_against_model"].get("why") or ""))
        for f in rep.get("findings") or []:
            self.log("    %s %s" % (f["level"], f["detail"]))
        if rep["result"] == "FAIL":
            raise ChainError("the Humanoid reference pose of %s is structurally wrong: %s" % (self.avatar_id, "; ".join(rep["problems"])))
        return rep

    def leg_direction(self):
        """Signed knee direction of every pose of the walk pass just made (the garment report measures the knee unsigned): <work>/regression/walk/leg-direction.json.
        A flexed knee that points backward or sideways stops the chain.  Editor poses only: not VRChat locomotion or runtime IK."""
        from factory.limbs import reference_pose_audit as RP
        gj = self.work / "regression" / "walk" / "garment.json"
        out = gj.with_name("leg-direction.json")
        if not gj.is_file():
            self.log("  leg direction: UNVERIFIED (no garment.json)")
            return None
        rep = RP.leg_directions_file(gj)
        rep["avatar_id"] = self.avatar_id
        meta = Path(str(self.model()) + ".meta")
        rep["bound"].update({"model_sha256": sha(self.model()) if self.model().is_file() else None, "meta_sha256": sha(meta) if meta.is_file() else None})
        out.write_text(json.dumps(rep, indent=1), encoding="utf-8", newline=chr(10))
        self.log("  leg direction: %s" % rep["result"])
        for n in rep["notes"]:
            self.log("    NOTE " + n)
        if not rep["ok"]:
            raise ChainError("knee direction failed on %s: %s" % (self.avatar_id, "; ".join(rep["problems"])[:800]))
        return rep

    def readback(self):
        """What Unity actually imported and will render (LordZShip.Readback on the runtime prefab), compared with the Blender export report and the route's expected bindings (tools/phase/material_parity.py).  Written to
        <work>/material-readback.json and <work>/material-parity.json; a failed parity raises (the successor is not clean)."""
        from tools.phase import material_parity as MP
        expect = self.material_expectation()                         # the declaration is read, and the declared shader bytes required, BEFORE any file is written or the Editor is launched
        self.require_double_sided_shader(self.double_sided_source())
        shutil.copy2(self.repo / "tools" / "phase" / "LordZShip.cs.txt", self.proj / "Assets" / "Editor" / "LordZShip.cs")
        out = self.work / "material-readback.json"
        out.unlink(missing_ok=True)
        self.unity("LordZShip.Readback", "readback", ["-afPrefab", self.rt_prefab, "-afOut", out], quit_=True, outputs=[out])
        export = json.loads((self.cdir / "export.json").read_text(encoding="utf-8"))
        res = MP.compare(export, json.loads(out.read_text(encoding="utf-8")), expect)
        (self.work / "material-parity.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline=chr(10))
        if not res["ok"]:
            raise ChainError("material parity failed: %s" % "; ".join(res["problems"])[:600])

    def run(self, stages):
        pf = capacity_preflight(cfg=self.cfg)
        if not pf["ok"]:
            raise ChainError("capacity preflight refused the launch: %s" % pf["why"])
        self.log("preflight ok: %s" % pf["why"])
        # The run RESERVES its estimated peak for as long as it lasts: a second job measuring free space meanwhile sees it as taken (factory/storage.py).
        from factory import storage as _st
        need = float((self.cfg or {}).get("preflight_disk_gb", 2.5))
        try:
            # AF_STORAGE_KEY names the repair job this run verifies (its operation id): the run is then a PHASE of that job's one reservation and is not counted a second time.
            hold = _st.reserve(self.repo, "ship-chain %s (%s)" % (self.avatar_id, ",".join(stages)), need, bud={**_st.budget(self.repo), "floor_gb": float((self.cfg or {}).get("disk_floor_gb", 20.0))},
                               key=storage_key(self.cfg))
        except _st.StorageRefused as exc:
            raise ChainError("capacity preflight refused the launch: %s" % exc)
        delta = None
        try:
            delta = _st.JobDelta(self.repo, "ship-chain %s (%s)" % (self.avatar_id, ",".join(stages)), [self.proj, self.work, self.cdir])     # what THIS run wrote, so later growth is attributable
        except Exception:  # noqa: BLE001 - attribution must never stop a build
            pass
        failed = True
        try:
            for s in stages:
                self.log("stage %s" % s)
                getattr(self, s)()
            failed = False
        finally:
            if delta is not None:
                try:
                    row = delta.close("failed" if failed else "finished")
                    self.log("storage: this run's folders %+.2f GB, volume %+.2f GB, unattributed %+.2f GB" % (row["own_growth_gb"], -row["volume_lost_gb"], row["unattributed_gb"]))
                except Exception:  # noqa: BLE001
                    pass
            if isinstance(hold, _st.Phase) and (self.cfg or {}).get("storage_keep_open"):
                hold.release()                                                 # more Unity phases of this job follow: its amount stays reserved
            elif isinstance(hold, _st.Phase):
                hold.release(next_need_gb=0.0)                                 # a phase of a repair job: what it wrote is on disk; the job reserves nothing more and stays open for its closing report
            else:
                hold.release()
                swept = _st._auto_sweep(self.repo, "after ship-chain %s (%s)" % (self.avatar_id, "failed" if failed else "finished"))   # a standalone run: caches the policy calls cold go now
                self.log("cache sweep after the run: %s, %s files removed" % ((swept or {}).get("state"), (swept or {}).get("deleted_files", 0)))
            try:
                _st.observe(self.repo, _st.measure(self.repo))                 # one observation per run: growth is attributable afterwards
            except Exception:  # noqa: BLE001
                pass
        return {"avatar_id": self.avatar_id, "fbx": str(self.fbx), "fbx_sha256": sha(self.fbx) if self.fbx.is_file() else None, "project": str(self.proj), "work": str(self.work)}


def install_review_scripts(repo, proj) -> dict:
    """Copy unity/review/AFCapture/*.cs into the project's Assets/AFCapture/Editor (the same sync the captures stage does) and report what changed.
    Returns {name: 'installed' | 'updated' | 'unchanged'}; a script that is missing from the project after this is a bug, not a preview."""
    import hashlib as _h
    src = Path(repo) / "unity" / "review" / "AFCapture"
    ed = Path(proj) / "Assets" / "AFCapture" / "Editor"
    ed.mkdir(parents=True, exist_ok=True)
    out = {}
    for f in sorted(src.glob("*.cs")):
        dst = ed / f.name
        if not dst.exists():
            shutil.copy2(f, dst); out[f.name] = "installed"
            meta = dst.with_name(dst.name + ".meta")
            if not meta.exists():
                # Unity's own MonoImporter meta: without it a batchmode compile first builds the OLD scripts (which already reference the new type),
                # fails, and only then imports the new file -- the preflight reads that first failure as fatal (measured on the review window, 2026-11-03).
                import uuid as _u
                meta.write_text("fileFormatVersion: 2\nguid: %s\nMonoImporter:\n  externalObjects: {}\n  serializedVersion: 2\n  defaultReferences: []\n  executionOrder: 0\n  icon: {instanceID: 0}\n  userData: \n  assetBundleName: \n  assetBundleVariant: \n" % _u.uuid4().hex, encoding="utf-8")
        elif _h.sha256(dst.read_bytes()).hexdigest() != _h.sha256(f.read_bytes()).hexdigest():
            shutil.copy2(f, dst); out[f.name] = "updated"
        else:
            out[f.name] = "unchanged"
    return out


def declared_editor_flags(repo, product, tag):
    """avatar-projects/<product>/ship/editor-flags-<tag>.json -> its flags, checked against the closed list; [] when the candidate declares none"""
    f = Path(repo) / "avatar-projects" / product / "ship" / ("editor-flags-%s.json" % tag)
    if not f.is_file():
        return []
    flags = json.loads(f.read_text(encoding="utf-8")).get("flags") or []
    from tools.runtime_probe import unity_run as UR
    bad = [x for x in flags if x not in UR.EDITOR_FLAGS_ALLOWED]
    if bad:
        raise ChainError("%s declares Editor flags that are not allowed: %s" % (f.name, ", ".join(bad)))
    return list(flags)


def publish_verified_preview(product, lineage, tag, *, frame_toggle=None, region=None, repo=None, stage="verified-candidate"):
    """Open the EXACT verified candidate in a persistent Unity Editor through the EXISTING live-preview machinery (factory.avatar.livepreview.publish ->
    unity/review/AFCapture/AFPreview.Open: identity banner from the ledger, region framing, stays open, changes no asset).  Call this only AFTER the gate
    kept the candidate — a failed or rolled-back successor never publishes, so the last verified preview stays CURRENT (the ledger's own rule)."""
    repo = Path(repo or REPO)
    from factory.avatar import bridge
    from factory.avatar import livepreview as LP
    exp = json.loads((repo / "avatar-projects" / product / "ship" / ("export-%s.json" % tag)).read_text(encoding="utf-8"))
    avatar = "%s-ship-%s" % (product, tag)
    proj = CANONICAL / "builds" / "_unity" / avatar
    prefab = "Assets/LordZ/Prefabs/LordZ_Ship_%s_rt.prefab" % tag                               # the chain's own rt-prefab naming (rtprep stage)
    if not (proj / prefab).is_file():
        raise ChainError("no runtime prefab for the preview: %s" % (proj / prefab))
    # The preview runs the review scripts (AFPreview, AFReviewWindow, AFCapture...) FROM THE PROJECT.  Only the captures stage used to install them, so a
    # preview published after a script change (the review window, 2026-11-03) ran the project's older copy and the window never appeared: the receipt it
    # writes (`<preview>.review_window.json`) is what proves the controls exist on THIS preview, never the launch.  Install before every launch.
    installed = install_review_scripts(repo, proj)
    # the review window's playback definitions: the SAME muscle poses PoseDump/AFCapture measure (tools/phase/pose_spec.py), written beside the preview ledger
    from tools.phase import pose_spec as PS
    from factory.supervisor.lease import builds_root
    pose_file = builds_root(repo) / "_preview" / product / ("preview-poses-%s.json" % tag)
    pose_file.parent.mkdir(parents=True, exist_ok=True)
    pose_file.write_text(json.dumps({"poses": PS.review_poses()}), encoding="utf-8")
    ident = LP.identity(product=product, lineage=lineage, app="UNITY", kind="REVIEW_ONLY",
                        candidate_path=exp["source_blend"], candidate_sha256=exp["source_sha256"],
                        source_path=exp["export"]["path"], source_sha256=exp["export"]["sha256"],
                        stage=stage, operation_id="preview-" + tag, app_project_path=str(proj),
                        unity_prefab=prefab, frame_toggle=frame_toggle, region=region, pose_spec=pose_file)
    from factory.avatar import regional_authority as RA
    ident = dict(ident, composition=RA.partial_composition(                                      # the z2-era ship-preview precedent: the regional garment-rebuild policy is not COMPLETE for the ship line, so a ship preview is honestly PARTIAL and approves nothing
        ["the regional garment-rebuild policy is not COMPLETE for the ship lineage (generated garments, default route)",
         "a verified-candidate review preview; visual approval is Gary's and is recorded elsewhere, never from this viewer"],
        label="PARTIAL: ship candidate %s, verified-candidate review preview; approval stays Gary's" % tag))
    editor = bridge.find_editor(repo)["path"]
    flags = declared_editor_flags(repo, product, tag)                                           # the candidate's own Editor switches: the viewer is one of its Editor runs
    return LP.publish(repo, ident, unity_exe=editor, editor_flags=flags)                        # publish manages the Editor log itself (its launch window reads it)


def close_current_unity_preview(product, reason, *, repo=None):
    """Close the open Unity viewer BEFORE a job that needs the Editor/project exclusively, recording the reason in the preview ledger (the caller republises
    the verified candidate afterward — restore is the next publish_verified_preview call, automatic in the completion path)."""
    repo = Path(repo or REPO)
    from factory.avatar import livepreview as LP
    closed = []
    for r in LP.current_previews(repo, product, app="UNITY"):
        LP.terminate(r)
        closed.append(LP.close(repo, product, r["preview_id"], disposition="TEMPORARY_CLOSURE_FOR_JOB", reason=reason))
    return closed


def storage_key(cfg=None):
    """The storage lifecycle this run belongs to: the operation id of the repair job it verifies (cfg["storage_key"], else AF_STORAGE_KEY), or None for a run of its own."""
    return (cfg or {}).get("storage_key") or os.environ.get("AF_STORAGE_KEY") or None


def capacity_preflight(cfg=None, free_gb=None, avail_ram_gb=None, _sweep=True):
    """Estimated peak requirements of ONE successor chain run, checked BEFORE anything launches (Gary's storage directive, 2026-10-30): a regenerated
    Unity Library (~1.2 GB measured on z3j..z3l) + exported blend/fbx + captures + archive staging, over the 20 GB retention floor.  Pure when given
    numbers; reads the live machine otherwise.  Refusing here is a capacity stop, never a reason to restart a repair."""
    cfg = cfg or {}
    need_gb = float(cfg.get("preflight_disk_gb", 2.5))        # 1.2 Library + ~0.5 export/captures + ~0.8 archive-staging headroom
    floor_gb = float(cfg.get("disk_floor_gb", 20.0))
    need_ram_gb = float(cfg.get("preflight_ram_gb", 4.0))     # Unity batch peaked ~1.8 GB working set; 4 available keeps the host out of the reaper's range
    shared = None
    if free_gb is None:
        # the LIVE check goes through the shared budget (factory/storage.py): other running jobs' reservations are subtracted and an external writer that is
        # running (VRChat's cache) can refuse a launch the floor alone would allow.  With injected numbers the function stays pure, as before.
        try:
            from factory import storage as _st
            shared = _st.preflight(REPO, need_gb, bud={**_st.budget(REPO), "floor_gb": floor_gb}, key=storage_key(cfg))
            free_gb = shared["numbers"]["free_gb"]
        except Exception:  # noqa: BLE001 - the budget file or the process list unreadable: fall back to the plain reading, never to "ok"
            import shutil as _sh
            free_gb = _sh.disk_usage("C:/").free / 2 ** 30
    if avail_ram_gb is None:
        from factory import storage as _st
        avail_ram_gb = _st.available_ram_gb()
        if avail_ram_gb is None:                                  # unknown is never enough
            return {"ok": False, "why": "available RAM cannot be read: an unknown reading is not enough memory; nothing was started", "free_gb": round(free_gb, 2), "avail_ram_gb": None}
        adm = _st.ram_admission(REPO, "AFGarment.Run", False, available=avail_ram_gb)      # the live check: what the windowed Unity jobs measurably need, plus the running Studio stack
        if not adm["ok"]:
            return {"ok": False, "why": adm["why"], "free_gb": round(free_gb, 2), "avail_ram_gb": round(avail_ram_gb, 2), "memory": adm["numbers"]}
    if shared is not None and not shared["ok"] and _sweep:
        # 2026-11-23: before a capacity refusal, cool the caches the cold-cache policy allows (factory/storage_sweep.py) and measure again.  The floor is unchanged.
        from factory import storage as _st
        swept = _st._auto_sweep(REPO, "ship-chain capacity preflight: %s" % shared["why"])
        if swept and swept.get("state") != "DISABLED":                           # anything but a sweep that never started: measure again, do not infer
            again = capacity_preflight(cfg=cfg, avail_ram_gb=avail_ram_gb, _sweep=False)
            return again if again["ok"] else {**again, "why": "%s (cache sweep: %s, %s files removed)" % (again["why"], swept.get("state"), swept.get("deleted_files", 0))}
        shared = {**shared, "why": "%s (cache sweep: %s, %s files removed)" % (shared["why"], (swept or {}).get("state"), (swept or {}).get("deleted_files", 0))}
    if shared is not None and not shared["ok"]:
        return {"ok": False, "why": shared["why"], "free_gb": round(free_gb, 2), "level": shared["level"]}
    if free_gb < floor_gb + need_gb:
        return {"ok": False, "why": "disk %.1f GB free < floor %.0f + estimated run peak %.1f GB: reclaim (cache retirement / archive release) before launching; python -m factory.storage status lists each retention manifest and whether it is current" % (free_gb, floor_gb, need_gb),
                "free_gb": round(free_gb, 2)}
    if avail_ram_gb is not None and avail_ram_gb < need_ram_gb:
        return {"ok": False, "why": "available RAM %.1f GB < %.1f GB: close heavy processes before launching (serial heavy work)" % (avail_ram_gb, need_ram_gb),
                "free_gb": round(free_gb, 2)}
    out = {"ok": True, "why": "disk %.1f GB free (floor %.0f + %.1f needed), RAM %s GB available" % (free_gb, floor_gb, need_gb, "%.1f" % avail_ram_gb),
           "free_gb": round(free_gb, 2)}
    if shared is not None:
        out["level"] = shared["level"]
        if shared["level"] != "OK":
            out["why"] += "; storage level %s: %s" % (shared["level"], shared["why"])
    return out


def retire_after_disposition(product, tag, repo=None, log=print):
    """The ONLY caller of retire_grandparent_library in the finish route.  Retirement of older Unity Library caches advances when, and only when, `tag` carries a
    durably recorded RETAINED disposition in its own ship pointer (factory.recipes.learning.record_disposition).  A successor that was imported and not yet judged,
    one that was rejected, and one that failed before it got a pointer advance nothing.  What stays kept: the retained successor, the candidate it succeeds (the
    rollback), and everything the retention rules protect.  Prepares a manifest; deletes nothing.  {advanced, why, ...}."""
    from factory.recipes import learning as _ln
    root = Path(repo) if repo else REPO
    d = _ln.disposition(root, product, tag)
    if d is None:
        return {"advanced": False, "why": "%s has no ship pointer: nothing was retained, so nothing is retired" % tag}
    if d["state"] == _ln.NOT_RETAINED:
        # A rejection keeps nothing more, but the rejected project's own regenerable cache becomes listable: refresh the manifest now instead of waiting for the next RETAINED
        # (until 2026-11-20 nothing did, and the only manifest on disk predated three candidates).  The succession's keep set is unchanged; nothing is deleted.
        return {"advanced": False, "why": "%s is %s: the succession does not advance; the retention manifest was refreshed so its regenerable cache is listed" % (tag, d["state"]),
                **retire_grandparent_library(None, None, log=log, product=product, repo=root)}
    if d["state"] != _ln.RETAINED:
        return {"advanced": False, "why": "%s is %s: retirement advances only for a successor recorded RETAINED" % (tag, d["state"] or "not yet judged (no disposition recorded)")}
    parent = d["succeeds_tag"]
    pd = _ln.disposition(root, product, parent) if parent else None
    if parent and pd is not None and pd["state"] == _ln.NOT_RETAINED:
        return {"advanced": False, "why": "%s succeeds %s, which is recorded rejected: the succession is inconsistent, so nothing is retired" % (tag, parent)}
    return {"advanced": True, "why": "%s is recorded RETAINED; %s stays as its rollback" % (tag, parent), **retire_grandparent_library(tag, parent, log=log, product=product, repo=root)}


def retire_grandparent_library(current_tag, parent_tag, log=print, product="lord-z", repo=None):
    """PREPARE (never perform) the retirement of regenerable Unity Library caches once a successor is accepted: writes the product's current retention manifest
    through the existing cache-only guards (tools.disk_reclaim_unity_library.plan via factory.storage.retention_plan: kept / held by an Editor / not rebuildable /
    link => refused with its reason) and reports what a PERSON can reclaim with the existing script.  Until 2026-11-06 this function deleted the files itself and
    had no caller; it chose the grandparent by matching blend hashes (ambiguous when two candidates share a blend, and blind to rejected successors) and was
    hard-wired to one product.  Deletion stays the person-run step (CLAUDE.md build retention).  Returns {manifest, reclaimable_gb, projects, refused}; a failure is
    logged, never raised (retention must not fail the owning job)."""
    from factory import storage as _st
    root = Path(repo) if repo else REPO
    try:
        m = _st.retention_plan(root, product, extra_keep=["%s-ship-%s" % (product, t) for t in (current_tag, parent_tag) if t])
        out = CANONICAL / "builds" / "_preserve" / "reclaim" / ("retention-%s-current.json" % product)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(m, indent=1), encoding="utf-8", newline=chr(10))
    except Exception as exc:  # noqa: BLE001
        log("retention manifest not written: %r" % (exc,))
        return {"manifest": None, "why": repr(exc)}
    log("retention: %.2f GB of regenerable Unity caches in %d superseded or rejected projects can be reclaimed by a person (%s); %d projects kept or refused"
        % (m["totals"]["delete_gb"], len(m["per_project"]), out, len(m["refused"])))
    return {"manifest": str(out), "reclaimable_gb": m["totals"]["delete_gb"], "projects": sorted(m["per_project"]), "refused": m["refused"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--avatar", default="lord-z")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--albedo")
    ap.add_argument("--normal")
    ap.add_argument("--object-names", help="json file {route object name: name in this blend} for a candidate saved under its own object names (renamed in memory at export only)")
    ap.add_argument("--stages", default=",".join(STAGES))
    a = ap.parse_args(argv)
    stages = [s for s in a.stages.split(",") if s]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit("unknown stage(s): %s" % bad)
    print(json.dumps(Chain(REPO, a.avatar, a.tag, a.parent, a.blend, a.albedo, a.normal, object_names=(json.loads(Path(a.object_names).read_text(encoding="utf-8")) if a.object_names else None)).run(stages), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
