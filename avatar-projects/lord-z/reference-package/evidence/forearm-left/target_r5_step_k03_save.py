"""Write ONLY the two R5 display objects to a NEW file inside FOREARM_TARGET_R5.  The session and the opened z4m copy are not saved.  ARGS: name=<new file name>"""
import hashlib
NS = globals()
OUT = D / "FOREARM_TARGET_R5"
p = OUT / str(ARGS.get("name", "forearm_target_r5_DIAGNOSTIC_NOT_APPLIED.blend"))
assert not p.exists(), "never overwrites"
tgt_, cur_ = NS.get("K_TGT_BUILT") or NS["K_TGT"], NS.get("K_CUR_BUILT") or NS["K_CUR"]
assert tgt_.name == "PROPOSED_FOREARM_TARGET_R5_NOT_APPLIED" and cur_.name == "CURRENT_z4m_ARM_R5_DISPLAY_CROP", "save only the objects built in this session, not read-back copies"
bpy.data.libraries.write(str(p), {tgt_, cur_}, fake_user=True)
(OUT / ("saved_%s.json" % p.stem)).write_text(json.dumps({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "objects": [tgt_.name, cur_.name], "session_saved": False}, indent=1))
