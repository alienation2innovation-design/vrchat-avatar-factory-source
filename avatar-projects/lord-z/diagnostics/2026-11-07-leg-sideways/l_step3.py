"""A-priori profile (written before the twist-zero capture exists), the AFGarment twist-zero option, and the matched z4m / z4i runs."""
import hashlib, json, shutil, sys
from pathlib import Path
repo = Path(".").resolve(); B = Path(r"C:/Projects/vrchat-avatar-factory/builds"); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
M = repo / "avatar-projects/lord-z/motion"; M.mkdir(parents=True, exist_ok=True)
basis = M / "leg-direction-basis.md"
if not basis.exists():
    basis.write_text("""# Lord Z leg direction basis (Lead, 2026-11-07; not a Gary ruling)

Independent of any capture of the candidate under review.

- **Design:** the approved references (`assets/reference/lord-z/outfit-packs/void-pharaoh-v1/A_left.jpg`, `A_threequarter.jpg`, `refined/B2_trousers.jpg`) show a standing character whose legs hang forward-facing. Gary's requirement of 2026-11-07 rejects legs moving sideways.
- **Anatomy, general:** a knee is a hinge. The shin swings backward in the leg's own sagittal plane, whose axis is close to the pelvis's left-right axis.
- **Hinge axis:** pelvis X. The rig's rest pelvis rotation makes world lateral equal pelvis X to three decimals (read from the imported rig's bind, not from a pose).
- **Limits, Lead judgement, not measured from this avatar and not anatomy data:** at most 15 degrees between the bend plane's normal and the hinge, signed flexion between 3 and 165 degrees. They are set before the twist-zero capture exists and are not to be widened to make a capture pass.

These limits check bend direction at declared samples only. They do not establish hip placement, foot contact, skin deformation, appearance or VRChat runtime behaviour.
""", encoding="utf-8", newline="\n")
limits = {"hinge_axis": [1.0, 0.0, 0.0], "max_off_axis_deg": 15.0, "min_signed_flexion_deg": 3.0, "max_signed_flexion_deg": 165.0, "direction_min_bend_deg": 2.0}
prof = M / "leg-direction-profile.json"
if not prof.exists():
    prof.write_text(json.dumps({"schema": "af-leg-direction-profile/1", "version": 1, "basis": {"path": basis.relative_to(repo).as_posix(), "sha256": sha(basis)}, "required_samples": ["pose:w0", "pose:w1", "pose:w2", "pose:w3", "pose:w4", "pose:w5", "pose:sit", "pose:crouch"], "chains": {"Left": limits, "Right": limits}}, indent=1) + "\n", encoding="utf-8", newline="\n")
print("profile", sha(prof)[:16])
p = repo / "unity/review/AFCapture/AFGarment.cs"; raw = p.read_bytes(); crlf = b"\r\n" in raw; s = raw.decode().replace("\r\n", "\n")
if "afZeroLegTwist" not in s:
    a = '''        log["solve_base"] = solveBasePath == "" ? "the avatar's rest muscles" : solveBasePath;
'''
    n = '''        if (AFCapture.Arg("-afZeroLegTwist", "0") == "1")                                                       // the same poses with the leg twist muscles at zero on both sides: rest holds twist no animation commands
        {
            solveBase = (float[])solveBase.Clone();
            for (int k = 0; k < names.Length; k++) if (names[k].Contains("Leg Twist")) solveBase[k] = 0f;
        }
        log["solve_base"] = (solveBasePath == "" ? "the avatar's rest muscles" : solveBasePath) + (AFCapture.Arg("-afZeroLegTwist", "0") == "1" ? ", leg twist muscles zero" : "");
'''
    assert s.count(a) == 1; s = s.replace(a, n)
    a = '''{ "rest", rest.muscles }, { "zero", ZeroLegs(rest.muscles) }'''
    n = '''{ "rest", rest.muscles }, { "stand", solved(0, 0, 0, 0) }, { "zero", ZeroLegs(rest.muscles) }'''
    assert s.count(a) == 1; s = s.replace(a, n)
    p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode())
from factory.avatar import capture_chain as CC
from tools.phase.ship_finish_chain import default_unity_runner
poses = "rest,stand,w0,w1,w2,w3,w4,w5,lknee90,rknee90,lsit,rsit,sit,crouch,lcrouch,lhip30,lhip45,lhip60,lhip90,rhip30,rhip45,rhip60,rhip90"
keys = "stand,w0,w1,w2,w3,w4,w5,w0,stand,lsit,stand,rsit,stand,sit,stand,crouch,stand,lhip60,stand"
for av, prefab, fbxp in (("lord-z-ship-z4m", "Assets/LordZ/Prefabs/LordZ_Ship_z4m_rt.prefab", None), ("lord-z-ship-z4i-fxdiag", "Assets/LordZ/Prefabs/LordZ_Ship_z4i_rt.prefab", None)):
    proj = B / "_unity" / av; work = B / "_avatar" / av; before = CC.assembly_identity(proj)
    for f in ("AFLegs.cs", "AFGarment.cs", "AFLegAxis.cs"):
        shutil.copy(repo / "unity/review/AFCapture" / f, proj / "Assets/AFCapture/Editor" / f)
    for view in ("front", "side", "threeq"):
        d = work / "leg-qualification" / ("twist-zero-" + view); d.mkdir(parents=True, exist_ok=True)
        args = ["-afCaptureOut", d, "-afPrefab", prefab, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off", "-afZeroLegTwist", "1",
                "-afPoses", poses if view == "front" else "stand", "-afFrames", "8", "-afSeqKeys", keys, "-afSeqView", view, "-afNoClose", "0" if view == "front" else "1"] + (["-afDump", d / "dump"] if view == "front" else [])
        res = default_unity_runner(proj, "AFGarment.Run", work / "chain-logs" / ("leg-twist-zero-%s.log" % view), args, {"UNITY_BATCH": "0", "AF_AVATAR_ID": av, "AF_OPERATION": "leg-twist-zero-" + view}, candidate=proj / "Assets/LordZ/Model/lord-z.fbx", outputs=[str(d / "garment.json")])
        print(av, view, res.get("ok"), str(res.get("message") or res.get("reason") or "")[:300], flush=True)
        if not res.get("ok"):
            sys.exit(1)
    after = CC.assembly_identity(proj)
    print(av, "assembly unchanged", before["classes"] == after["classes"], flush=True)
