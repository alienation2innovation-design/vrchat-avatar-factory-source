// AF Review -- command channel and screenshot capture.
// A repair lane (or a verification script) drops  <afReviewOut>/cmd/<id>.json  into the running review editor:
//   {"id":"x","ops":[{"op":"state","pose":"Elbow 120","side":"Both","camera":"Elbow crease L"},
//                    {"op":"view","inst":"all","mode":"flat","wire":"on"},
//                    {"op":"show","ids":["current","canda"]},{"op":"shot","name":"elbow120_flat","ui":false}]}
// and reads <id>.result.json. Ops: state, pose, cam, view, show, focus, repro, scan, wait, shot, ui, info, inspect (structured numeric state -> <afReviewOut>/inspect/<name>.json).
// Nothing here writes outside <afReviewOut>.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace AFReview
{
    [Serializable] public class CmdOp
    {
        public string op, name, side, inst, mode, bump, tex_off, bs_off, wire, layer, bone, pose, camera, value; public string[] ids; public float[] dir; public float dist;
        public int left = -99, right = -99, w = 1000, h = 900, frames = 4; public float weight = -1f, yaw = -999f, pitch = -999f, zoom = -1f; public bool ui;
        // `face` op (AFReviewFace.cs): viseme = 0-14 | sil..ou | vrc.v_* | reset; gaze = center|left|right|up|down|reset; amount/blink 0..1 (-1 = unchanged)
        public string viseme, gaze; public float amount = -1f, blink = -1f;
    }
    [Serializable] public class CmdFile { public string id; public List<CmdOp> ops = new List<CmdOp>(); }
    // `inspect` output (schema af-review-inspect/1): everything ROOT-RELATIVE, so a candidate's placement never changes a number. Consumed by tools/af/unity_review/recompile_test.py.
    [Serializable] public class XfRec { public string bone; public float[] p, q; }
    // `smr` is a STABLE UNIQUE renderer path relative to the candidate root (name[siblingIndex]/...), never a bare display name; `name` is the display name.
    [Serializable] public class BsRec { public string smr, name; public float[] w, authored; }
    [Serializable] public class BindRec { public string smr, skipped; public int verts, edges; public float[] centroid, size; public float edgeMean, strainMaxDev, strainMeanDev; public float msEdges, msBake, msStrain; }   // ms*: bounded per-renderer timings
    [Serializable] public class InstInspect
    {
        public string id, fbxSha, humanSig, driveKind, animatorController, layerNote, controllerAsset, controllerSha, avatarAsset, restSha; public bool visible, active, sameFbxAsPrimary, viaLayer, inTransition, restImmutable;
        public int smrTotal; public string[] absentBones;      // driveKind: "muscle" (plain) | "gesture-layer" (a real Animator controller drives the fingers); absentBones: sampled bones the rig does not have
        public float humanScale, roundTripDelta, restDeltaVsPrimary, musclesVsRestMax, musclesVsReadbackMax, msTotal;   // musclesVsRestMax: vs the desired command (informational); musclesVsReadbackMax: vs the solved readback of the fresh neutral (the health measure)
        public float[] rootPos, rootRot, rootScale, bodyPos, bodyRot, muscles, restMuscles, restReadback;
        public List<XfRec> bones = new List<XfRec>(); public List<BsRec> blendshapes = new List<BsRec>(); public List<BindRec> bind = new List<BindRec>();
    }
    [Serializable] public class InspectFile
    {
        public string schema = "af-review-inspect/1", utc, pose, camera; public int selected, drawn, cap, generation, muscleCount; public float minTileContentPx, msBuild, msSettle;
        public List<InstInspect> insts = new List<InstInspect>();
    }
    [Serializable] public class CmdResult { public string id, status, error, utc; public List<string> files = new List<string>(), notes = new List<string>(); }

    public partial class AFReviewRig
    {
        string cmdDir; bool cmdBusy; float nextCmdPoll;
        public string OutDir { get { return Arg("-afReviewOut") ?? Path.Combine(Application.dataPath, "../Temp/AFReviewOut"); } }

        internal void StartCommandChannel()
        {
            try { cmdDir = Path.Combine(OutDir, "cmd"); Directory.CreateDirectory(cmdDir); log.Add("command channel: " + cmdDir); }
            catch (Exception e) { Debug.LogWarning("[AFReview] command channel unavailable: " + e.Message); cmdDir = null; }
        }

        // A command file <id>.json is answered by <id>.result.json, named by the FILE's id (never by a field inside it).
        // A result that is still unread is never overwritten: a command whose result name is taken is REJECTED with its own
        // uniquely named result file, and consumed files are archived under cmd/consumed by the client.
        void PollCommands()
        {
            if (cmdDir == null || cmdBusy || Time.unscaledTime < nextCmdPoll) return;
            nextCmdPoll = Time.unscaledTime + 0.3f;
            string pick = null;
            try { pick = Directory.GetFiles(cmdDir, "*.json").Where(f => !f.EndsWith(".result.json") && !f.Contains(".rejected-")).OrderBy(f => f).FirstOrDefault(); }
            catch (Exception e) { Debug.LogWarning("[AFReview] command folder unreadable: " + e.Message); return; }
            if (pick == null) return;
            var stem = Path.GetFileNameWithoutExtension(pick);
            var resultPath = Path.Combine(cmdDir, stem + ".result.json");
            var running = pick + ".running"; var nonce = DateTime.UtcNow.Ticks.ToString("x");
            try
            {
                if (File.Exists(resultPath) || File.Exists(running) || File.Exists(pick + ".done"))
                {
                    var rej = new CmdResult { id = stem, status = "error", utc = DateTime.UtcNow.ToString("o"), error = "COMMAND ID COLLISION: '" + stem + "' already has a result, a running command or an archived command; nothing was run. Use a fresh id." };
                    File.WriteAllText(Path.Combine(cmdDir, stem + ".rejected-" + nonce + ".result.json"), JsonUtility.ToJson(rej, true) + "\n", new UTF8Encoding(false));
                    File.Move(pick, Path.Combine(cmdDir, stem + ".rejected-" + nonce + ".json.done"));
                    return;
                }
                File.Move(pick, running);
            }
            catch (Exception e) { Debug.LogWarning("[AFReview] could not claim command " + stem + ": " + e.Message); return; }
            StartCoroutine(RunCommandFile(running, pick));
        }

        // Commands that were running when scripts reloaded lost their coroutine. Answer each with an explicit error: never lost silently.
        internal List<string> RecoverInterruptedCommands()
        {
            var ids = new List<string>();
            if (cmdDir == null) return ids;
            foreach (var f in Directory.GetFiles(cmdDir, "*.json.running"))
            {
                var stem = Path.GetFileName(f); stem = stem.Substring(0, stem.Length - ".json.running".Length);
                var resultPath = Path.Combine(cmdDir, stem + ".result.json");
                if (!File.Exists(resultPath))
                {
                    var r = new CmdResult { id = stem, status = "error", utc = DateTime.UtcNow.ToString("o"), error = "INTERRUPTED: AF Review reloaded its scripts (and reinitialised) while this command was running; it was not completed and was not retried. Send it again." };
                    var tmp = Path.Combine(cmdDir, stem + ".result.tmp");
                    File.WriteAllText(tmp, JsonUtility.ToJson(r, true) + "\n", new UTF8Encoding(false)); File.Move(tmp, resultPath);
                    ids.Add(stem);
                }
                var done = Path.Combine(cmdDir, stem + ".json.done");
                if (File.Exists(done)) done = Path.Combine(cmdDir, stem + ".interrupted-" + DateTime.UtcNow.Ticks.ToString("x") + ".json.done");
                File.Move(f, done);
            }
            if (ids.Count > 0) Debug.LogWarning("[AFReview] lifecycle: commands interrupted by the reload and answered with an error: " + string.Join(", ", ids.ToArray()));
            return ids;
        }

        bool pendingRecompile;

        IEnumerator RunCommandFile(string running, string original)
        {
            cmdBusy = true;
            var stem = Path.GetFileNameWithoutExtension(original);
            var res = new CmdResult { id = stem, status = "ok", utc = DateTime.UtcNow.ToString("o") };
            CmdFile file = null;
            try { file = JsonUtility.FromJson<CmdFile>(File.ReadAllText(running)); if (!string.IsNullOrEmpty(file.id) && file.id != stem) res.notes.Add("id field '" + file.id + "' differs from the file name; the result is filed under the FILE name '" + stem + "'"); }
            catch (Exception e) { res.status = "error"; res.error = "bad command file: " + e.Message; }
            if (file != null)
                foreach (var op in file.ops)
                {
                    var it = ExecOp(op, res);
                    bool more = true;
                    while (more)
                    {
                        try { more = it.MoveNext(); }
                        catch (Exception e) { res.status = "error"; res.error = "op " + op.op + ": " + e; more = false; break; }
                        if (more) yield return it.Current;
                    }
                    if (res.status == "error") break;
                }
            try
            {
                var tmp = Path.Combine(cmdDir, stem + ".result.tmp");
                File.WriteAllText(tmp, JsonUtility.ToJson(res, true) + "\n", new UTF8Encoding(false));
                File.Move(tmp, Path.Combine(cmdDir, stem + ".result.json"));   // appears atomically, complete
                File.Move(running, Path.Combine(cmdDir, stem + ".json.done"));
            }
            catch (Exception e) { Debug.LogWarning("[AFReview] command result write for '" + stem + "': " + e.Message); }
            cmdBusy = false;
            if (pendingRecompile)
            {
                pendingRecompile = false;
#if UNITY_EDITOR
                AssetDatabase.Refresh(); UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
#endif
            }
        }

        static bool? Tri(string s) { return s == "on" ? true : s == "off" ? false : (bool?)null; }

        IEnumerator ExecOp(CmdOp op, CmdResult res)
        {
            if (!ready) throw new Exception("AF Review is reinitialising (" + Status() + "): command not run");
            switch (op.op)
            {
                case "state":
                case "pose":
                {
                    var side = string.IsNullOrEmpty(op.side) ? "Both" : op.side; var pose = op.pose ?? op.name ?? "Neutral (bind)";
                    int gl = op.left != -99 ? op.left : (op.op == "state" ? -1 : cur.gl), gr = op.right != -99 ? op.right : (op.op == "state" ? -1 : cur.gr);
                    if (op.weight >= 0) gestWeight = op.weight;
                    var st = MakeState(pose, side, gl, gr); st.gw = gestWeight;
                    Hold(st, pose + " [" + side + "]" + (gl >= 0 || gr >= 0 ? " gesture L" + gl + " R" + gr + " w" + gestWeight.ToString("0.00") : ""), op.camera);
                    if (op.yaw > -900f) yaw = op.yaw; if (op.pitch > -900f) pitch = op.pitch; if (op.zoom > 0) zoom = op.zoom;
                    res.notes.Add("held " + curLabel);
                    break;
                }
                case "cam":
                    if (op.dir != null && op.dir.Length == 3)
                    {
                        // a custom bookmark: dir = (outward-for-side, up, forward) in avatar-local terms, framed on `bone`
                        var cd = cams.FirstOrDefault(x => x.name == "custom");
                        if (cd == null) { cd = new CamDef { name = "custom" }; cams.Add(cd); }
                        HumanBodyBones hb; if (!Enum.TryParse(op.bone ?? "LeftLowerArm", out hb)) hb = HumanBodyBones.LeftLowerArm;
                        cd.bone = hb; cd.bone2 = HumanBodyBones.LastBone; cd.offset = Vector3.zero; cd.dir = new Vector3(op.dir[0], op.dir[1], op.dir[2]); cd.dist = op.dist > 0 ? op.dist : 0.7f;
                        cd.side = string.IsNullOrEmpty(op.side) ? (hb.ToString().StartsWith("Right") ? "Right" : "Left") : (op.side == "none" ? null : op.side);
                        SetCam(cams.IndexOf(cd));
                    }
                    else SetCam(CamIndex(op.name ?? op.camera)); if (op.yaw > -900f) yaw = op.yaw; if (op.pitch > -900f) pitch = op.pitch; if (op.zoom > 0) zoom = op.zoom;
                    res.notes.Add("camera " + cams[camIndex].name); break;
                case "face": FaceOp(op, res); yield return null; yield return null; break;
                case "view":
                {
                    var targets = (string.IsNullOrEmpty(op.inst) || op.inst == "all") ? insts : insts.Where(i => i.id == op.inst).ToList();
                    if (targets.Count == 0) throw new Exception("no such instance: " + op.inst);
                    foreach (var n in targets)
                    {
                        if (!string.IsNullOrEmpty(op.mode)) n.mode = ModeIndex(op.mode);
                        if (!string.IsNullOrEmpty(op.bump)) n.bump = BumpIndex(op.bump);
                        var t = Tri(op.tex_off); if (t.HasValue) n.texOff = t.Value; t = Tri(op.bs_off); if (t.HasValue) n.bsOff = t.Value; t = Tri(op.wire); if (t.HasValue) n.wire = t.Value; t = Tri(op.layer); if (t.HasValue && n.controller != null) n.viaLayer = t.Value;
                        if (!string.IsNullOrEmpty(op.bone)) n.weightBone = op.bone;
                    }
                    res.notes.Add("view -> " + string.Join(", ", targets.Select(n => n.id + ":" + ModeNames[n.mode] + (n.texOff ? "+texOff" : "") + (n.bump != 0 ? "+bump:" + BumpNames[n.bump] : "") + (n.bsOff ? "+bsOff" : "") + (n.wire ? "+wire" : "")).ToArray()));
                    break;
                }
                case "show":
                {
                    if (op.ids != null && op.ids.Length > 0) { var why = SetVisible(op.ids); if (why != null) throw new Exception("show refused: " + why); }
                    yield return null; yield return null;          // let LateUpdate lay the tiles out, so `drawn` below is what is really on screen
                    res.notes.Add("visible: " + string.Join(",", insts.Where(n => n.visible).Select(n => n.id).ToArray()) + " | selected=" + SelectedCount + " drawn=" + tiles.Count + " cap=" + MaxVisible);
                    if (SelectedCount != tiles.Count) throw new Exception("selected " + SelectedCount + " but drawn " + tiles.Count);
                    break;
                }
                case "focus":
                {
                    var note = FocusCandidate(op.name ?? ""); if (!note.StartsWith("focus=")) throw new Exception(note);
                    yield return null; yield return null;
                    res.notes.Add(note + " | selected=" + SelectedCount + " drawn=" + tiles.Count + " drawnIds=" + string.Join(",", tiles.Select(t => t.inst.id).ToArray()));
                    break;
                }
                case "repro":
                {
                    int i = repros.repros.FindIndex(r => r.id == op.name); if (i < 0) throw new Exception("no repro " + op.name); HoldRepro(i); res.notes.Add("repro " + op.name); break;
                }
                case "stats":
                {
                    var n = string.IsNullOrEmpty(op.inst) ? Focus : Find(op.inst); if (n == null) throw new Exception("no such instance");
                    ComputeStrain(n);
                    foreach (var s in n.smrs)
                    {
                        if (s.sharedMesh == null || !n.vbuf.ContainsKey(s)) continue;
                        var buf = n.vbuf[s]; int nv = s.sharedMesh.vertexCount; float mn = 9, mx = -9, sum = 0; int over = 0;
                        for (int v = 0; v < nv; v++) { mn = Mathf.Min(mn, buf[v]); mx = Mathf.Max(mx, buf[v]); sum += Mathf.Abs(buf[v]); if (Mathf.Abs(buf[v]) > 0.17f) over++; }
                        res.notes.Add(n.id + "/" + s.name + " strain t(log2 ratio/0.585): min " + mn.ToString("0.000") + " max " + mx.ToString("0.000") + " mean|t| " + (sum / Mathf.Max(1, nv)).ToString("0.0000") + " verts with |ratio|>1.125 or <0.89: " + over + "/" + nv);
                    }
                    break;
                }
                case "bumpinfo": foreach (var n in insts) res.notes.Add(n.id + " " + BumpReport(n)); break;
                case "rehash": RehashAll(); res.notes.Add("identity re-hashed for " + insts.Count + " instances"); break;
                case "humansig": foreach (var n in insts) res.notes.Add(n.id + " humanoid description: " + HumanSig(n)); break;
                case "compare":
                {
                    int i = compares.compare.FindIndex(c => c.id == op.name); if (i < 0) throw new Exception("no compare entry " + op.name); HoldCompare(i); res.notes.Add("compare " + op.name); break;
                }
                case "record": { var it2 = DoRecord(op, res); while (it2.MoveNext()) yield return it2.Current; break; }
                case "reloaddata": LoadDataFiles(); res.notes.Add("compare/pending reloaded: " + compares.compare.Count + " compare entries, " + pendings.pending.Count + " pending"); break;
                case "lifecycle":
                    res.notes.Add("state=" + lc.State + " valid=" + ready + " generation=" + lc.Generation + " reason=" + lc.Reason.Split('\n')[0]);
                    res.notes.Add("candidates=" + string.Join(",", insts.Select(n => n.id + (n.visible ? "" : "(hidden)") + ":" + ModeNames[n.mode] + (n.texOff ? "+texOff" : "") + (n.wire ? "+wire" : "") + (n.viaLayer ? "+layer" : "")).ToArray()));
                    res.notes.Add("camera=" + cams[camIndex].name + " index=" + camIndex + "/" + cams.Count + " yaw=" + yaw.ToString("0") + " pitch=" + pitch.ToString("0") + " zoom=" + zoom.ToString("0.00"));
                    res.notes.Add("pose=" + curLabel + " tourMode=" + tourMode + " tourT=" + tourT.ToString("0.0") + " playing=" + playing + " focus=" + Focus.id + " viewAll=" + viewAll);
                    res.notes.Add("identity=" + string.Join(",", insts.Select(n => n.id + ":" + (n.AllMatch ? "MATCH" : "MISMATCH")).ToArray()));
                    res.notes.Add("warnings=" + string.Join(" | ", lc.Warnings.ToArray()) + " interrupted=" + string.Join(",", lc.Interrupted.ToArray()));
                    res.notes.Add("commandChannel=" + (cmdDir != null));
                    res.notes.Add("sdkDynamics=" + lc.SdkNote);
                    res.notes.Add("selection=selected:" + SelectedCount + " drawn:" + tiles.Count + " cap:" + MaxVisible + " loaded:" + insts.Count);
#if UNITY_EDITOR
                    res.notes.Add("editor=playing:" + EditorApplication.isPlaying + " paused:" + EditorApplication.isPaused);
#endif
                    break;
                case "recompile":
                    if (op.value == "now")
                    {
                        // immediately, WITHOUT waiting for this command to finish: the reload interrupts it (the next Initialize answers it with an INTERRUPTED error)
#if UNITY_EDITOR
                        AssetDatabase.Refresh(); UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
#endif
                        res.notes.Add("script recompile requested NOW (this command is expected to be interrupted)");
                    }
                    else { pendingRecompile = true; res.notes.Add("script recompile will be requested when this result is written; expect a reload and reinitialisation"); }
                    break;
                case "tour": tourMode = true; playing = op.value != "pause"; SetTourTime(op.weight >= 0 ? op.weight : 0f); res.notes.Add("tour " + (playing ? "playing" : "paused") + " at t=" + tourT.ToString("0.0")); break;
                case "inject":
                    if (op.value == "cam-index") { camIndex = op.left != -99 ? op.left : 999; res.notes.Add("camIndex set to " + camIndex + " (next frame's NormalizeSelections must repair it)"); }
                    else if (op.value == "snapshot-camera-invalid") { injectCamName = "NoSuchCamera"; injectCamIndex = 999; res.notes.Add("the NEXT snapshot will claim camera 'NoSuchCamera' index 999"); }
                    else if (op.value == "sdk-repair-off" || op.value == "sdk-repair-on")
                    {
#if UNITY_EDITOR
                        SessionState.SetBool("AFReview.sdkRepairOff", op.value == "sdk-repair-off");
#endif
                        res.notes.Add("TEST HOOK: SDK dynamics repair " + (op.value == "sdk-repair-off" ? "OFF (the next reload leaves PhysBoneManager.Inst stale)" : "ON (default)"));
                    }
                    else if (op.value == "unload") { SetExcluded(op.name, true); var n = Find(op.name); if (n != null) { res.notes.Add("candidate " + op.name + " excluded; it is dropped at the next reinitialisation"); } }
                    else if (op.value == "load") { SetExcluded(op.name, false); res.notes.Add("candidate " + op.name + " re-included"); }
                    else throw new Exception("unknown inject " + op.value);
                    break;
                case "physbones":
                {
                    // VRChat SDK dynamics state, read by reflection (no compile-time SDK dependency): the PhysBoneManager singleton, the grab helper, PhysBone counts
                    Func<string, Type> T = nm => AppDomain.CurrentDomain.GetAssemblies().SelectMany(asm => { try { return asm.GetTypes(); } catch (System.Reflection.ReflectionTypeLoadException ex) { Debug.LogWarning("[AFReview] physbones: " + asm.GetName().Name + ": " + ex.Message); return new Type[0]; } }).FirstOrDefault(t => t.Name == nm);
                    var mgrT = T("PhysBoneManager"); var helperT = T("PhysBoneGrabHelper"); var pbT = T("VRCPhysBoneBase"); var colT = T("VRCPhysBoneColliderBase");
                    res.notes.Add("left clicks delivered to the Game view so far: " + gameViewLeftClicks);
                    res.notes.Add("types: manager=" + (mgrT != null ? mgrT.FullName : "MISSING") + " grabHelper=" + (helperT != null ? helperT.FullName : "MISSING") + " physBone=" + (pbT != null ? pbT.FullName : "MISSING"));
                    if (mgrT != null)
                    {
                        var instP = mgrT.GetProperty("Inst", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic);
                        var instF = mgrT.GetField("Inst", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic);
                        object inst = instP != null ? instP.GetValue(null, null) : (instF != null ? instF.GetValue(null) : null);
                        var objs = FindObjectsOfType(mgrT);
                        res.notes.Add("PhysBoneManager.Inst " + (inst == null || (inst is UnityEngine.Object && (UnityEngine.Object)inst == null) ? "== NULL" : "set") + " | manager components in scene: " + objs.Length + (objs.Length > 0 ? " (on '" + ((Component)objs[0]).gameObject.name + "', enabled=" + ((Behaviour)objs[0]).enabled + ")" : ""));
                    }
                    if (op.value == "singletons")
                    {
                        // every SDK manager-like type with a static field of its own type: is that static set, and how many components of it exist?
                        foreach (var asm in AppDomain.CurrentDomain.GetAssemblies().Where(x => x.GetName().Name.StartsWith("VRC")))
                        {
                            Type[] ts; try { ts = asm.GetTypes(); } catch (System.Reflection.ReflectionTypeLoadException ex) { Debug.LogWarning("[AFReview] " + asm.GetName().Name + ": " + ex.Message); continue; }
                            foreach (var t in ts.Where(x => typeof(MonoBehaviour).IsAssignableFrom(x) && !x.IsAbstract && (x.Name.EndsWith("Manager") || x.Name.EndsWith("Scheduler") || x.Name.Contains("GrabHelper"))))
                            {
                                var f = t.GetFields(System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic).FirstOrDefault(x => x.FieldType == t);
                                object v = f == null ? null : f.GetValue(null);
                                res.notes.Add("  " + t.FullName + ": components " + FindObjectsOfType(t).Length + (f == null ? ", no static self field" : ", static " + f.Name + (v == null || (v is UnityEngine.Object && (UnityEngine.Object)v == null) ? " == NULL" : " set")));
                            }
                        }
                    }
                    if (op.value == "init")
                    {
                        // the SDK's own entry points that build its dynamics singleton at load (they do NOT re-run after a script reload)
                        foreach (var asm in AppDomain.CurrentDomain.GetAssemblies().Where(x => x.GetName().Name.StartsWith("VRC")))
                        {
                            Type[] ts; try { ts = asm.GetTypes(); } catch (System.Reflection.ReflectionTypeLoadException ex) { Debug.LogWarning("[AFReview] " + asm.GetName().Name + ": " + ex.Message); continue; }
                            foreach (var t in ts)
                                foreach (var m in t.GetMethods(System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly))
                                {
                                    var ra = m.GetCustomAttributes(typeof(RuntimeInitializeOnLoadMethodAttribute), false);
                                    if (ra.Length > 0 && (t.FullName.Contains("Dynamics") || t.FullName.Contains("PhysBone") || m.Name.Contains("Dynamic") || m.Name.Contains("PhysBone")))
                                        res.notes.Add("  RuntimeInit " + t.FullName + "." + m.Name + " [" + ((RuntimeInitializeOnLoadMethodAttribute)ra[0]).loadType + "] in " + asm.GetName().Name);
                                }
                        }
                        var created = mgrT == null ? null : mgrT.GetMethods(System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly).Where(m => m.ReturnType == mgrT || m.Name.Contains("Create") || m.Name.Contains("Init")).Select(m => m.Name).ToArray();
                        res.notes.Add("manager static creators/initialisers: " + (created == null ? "n/a" : string.Join(",", created)));
                    }
                    if (mgrT != null && op.value == "members")
                    {
                        // which method of PhysBoneManager STORES the static Inst field? (IL scan for stsfld <Inst token>; run-time, read-only)
                        var bf = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly;
                        var backing = mgrT.GetFields(bf).Where(f => f.IsStatic && (f.Name == "Inst" || f.Name.Contains("<Inst>") || f.FieldType == mgrT)).ToArray();
                        res.notes.Add("static fields of manager type: " + string.Join(", ", backing.Select(f => f.Name + ":" + f.FieldType.Name).ToArray()));
                        foreach (var f in mgrT.GetFields(bf).Where(f => f.IsStatic)) res.notes.Add("  static field " + f.Name + " : " + f.FieldType.Name + (f.GetCustomAttributes(typeof(SerializeField), false).Length > 0 ? " [SerializeField]" : ""));
                        foreach (var m in mgrT.GetMethods(bf).Cast<System.Reflection.MethodBase>().Concat(mgrT.GetConstructors(bf)))
                        {
                            var body = m.GetMethodBody(); if (body == null) continue; var il = body.GetILAsByteArray(); bool stores = false;
                            foreach (var bk in backing) { var tok = BitConverter.GetBytes(bk.MetadataToken); for (int i = 0; i + 4 < il.Length; i++) if (il[i] == 0x80 && il[i + 1] == tok[0] && il[i + 2] == tok[1] && il[i + 3] == tok[2] && il[i + 4] == tok[3]) stores = true; }
                            var attrs = string.Join(",", m.GetCustomAttributes(false).Select(x => x.GetType().Name).ToArray());
                            if (stores || m.Name == "Awake" || m.Name == "OnEnable" || m.Name == "OnDisable" || m.Name == "OnDestroy" || m.Name == "Start" || attrs.Contains("RuntimeInitialize"))
                                res.notes.Add("  method " + (m.IsStatic ? "static " : "") + m.Name + (stores ? "  <-- STORES Inst" : "") + (attrs.Length > 0 ? " [" + attrs + "]" : ""));
                        }
                    }
                    if (helperT != null) { var hs = FindObjectsOfType(helperT); res.notes.Add("PhysBoneGrabHelper components: " + hs.Length + (hs.Length > 0 ? " enabled=" + ((Behaviour)hs[0]).enabled : "")); }
                    if (pbT != null)
                    {
                        var all = FindObjectsOfType(pbT, true).Cast<Behaviour>().ToArray();
                        res.notes.Add("PhysBone components (incl. inactive): " + all.Length + ", enabled " + all.Count(b => b.enabled) + ", active in hierarchy " + all.Count(b => b.isActiveAndEnabled));
                        foreach (var n in insts) res.notes.Add("  candidate " + n.id + ": physbones " + n.go.GetComponentsInChildren(pbT, true).Length + (n.go.activeSelf ? "" : " (candidate hidden/inactive)"));
                    }
                    if (colT != null) res.notes.Add("PhysBone colliders (incl. inactive): " + FindObjectsOfType(colT, true).Length);
                    break;
                }
                case "fixnormals":
                {
#if UNITY_EDITOR
                    var dt = Type.GetType("AFReview.Diagnostic, Assembly-CSharp-Editor");
                    if (dt == null) throw new Exception("AFReview.Diagnostic (editor assembly) not found");
                    res.notes.Add("normal-map correction re-applied: " + dt.GetMethod("FixNormalMapsAll").Invoke(null, null));
#endif
                    break;
                }
                case "scan": res.notes.Add("scan: " + ScanVariants()); break;
                case "wait": for (int i = 0; i < Mathf.Max(1, op.frames); i++) yield return null; break;
                case "ui": if (op.value == "hide") showUI = false; else if (op.value == "show") showUI = true; else if (op.value == "panel-off") panelOpen = false; else if (op.value == "panel-on") panelOpen = true; break;
                case "info":
                    foreach (var n in insts)
                        res.notes.Add(n.id + " | " + n.label + " | visible=" + n.visible + " | diagnostic=" + n.diagnostic + " | identity=" + (n.AllMatch ? "MATCH" : "MISMATCH")
                                      + " | rows=" + string.Join(";", n.rows.Select(r => r.label + "=" + AFIdentity.Short(r.live) + (r.Match ? ":MATCH" : ":NO")).ToArray()) + " | restDelta=" + n.restDelta.ToString("0.0000")
                                      + " | smrs=" + n.smrs.Length + " | layer=" + n.layer + " | mode=" + ModeNames[n.mode] + " | frame height " + n.avatarHeight.ToString("0.000") + " centre y " + n.frameY.ToString("0.00") + " hips " + n.animator.GetBoneTransform(HumanBodyBones.Hips).position.ToString("0.00") + " root " + n.go.transform.position.ToString("0.00") + " | drive=" + DriveText(n));
                    res.notes.Add("selection: selected=" + SelectedCount + " drawn=" + tiles.Count + " cap=" + MaxVisible + " loaded=" + insts.Count + " drawnIds=" + string.Join(",", tiles.Select(t => t.inst.id).ToArray()));
                    res.notes.Add("pose: " + curLabel + " | camera: " + cams[camIndex].name + " | gesture weight " + gestWeight.ToString("0.00") + " | camera clearance: " + (string.IsNullOrEmpty(camNote) ? "n/a (static bookmark)" : camNote));
                    break;
                case "inspect":
                {
                    // a controller-driven candidate must have SETTLED (no Animator transition running) before it is read: a fixed frame count does not guarantee that
                    int guard = 0, calm = 0; var swSettle = System.Diagnostics.Stopwatch.StartNew();
                    while (calm < 3 && guard++ < 300) { calm = insts.Any(x => InTransition(x)) ? 0 : calm + 1; yield return null; }
                    var settleMs = (float)swSettle.Elapsed.TotalMilliseconds; var swBuild = System.Diagnostics.Stopwatch.StartNew();
                    var f = BuildInspect(string.IsNullOrEmpty(op.inst) || op.inst == "all" ? null : op.inst);
                    f.msSettle = settleMs; f.msBuild = (float)swBuild.Elapsed.TotalMilliseconds;
                    var dir = Path.Combine(OutDir, "inspect"); Directory.CreateDirectory(dir);
                    var safe = new string((op.name ?? "inspect").Where(ch => char.IsLetterOrDigit(ch) || ch == '-' || ch == '_' || ch == '.').ToArray());
                    if (safe.Length == 0) throw new Exception("inspect needs a file-safe name");
                    var path = Path.Combine(dir, safe + ".json"); File.WriteAllText(path, JsonUtility.ToJson(f, true) + "\n", new UTF8Encoding(false));
                    res.files.Add(path);
                    res.notes.Add("inspect: " + f.insts.Count + " candidates, selected=" + f.selected + " drawn=" + f.drawn + " -> " + path);
                    break;
                }
                case "shot":
                {
                    foreach (var n in insts) n.camInit = false;
                    for (int i = 0; i < Mathf.Max(3, op.frames); i++) yield return null;
                    yield return new WaitForEndOfFrame();
                    var dir = Path.Combine(OutDir, "shots"); Directory.CreateDirectory(dir);
                    var path = Path.Combine(dir, (op.name ?? "shot") + ".png");
                    if (op.ui)
                    {
                        ScreenCapture.CaptureScreenshot(path);
                        for (int i = 0; i < 6; i++) yield return null;
                        yield return new WaitForSeconds(0.4f);
                    }
                    else
                    {
                        var list = tiles.Select(t => t.inst).ToList();
                        var atlas = RenderInsts(list, op.w, op.h);
                        File.WriteAllBytes(path, atlas.EncodeToPNG()); Destroy(atlas);
                        File.WriteAllText(Path.Combine(dir, (op.name ?? "shot") + ".json"), ShotInfo(list, op), new UTF8Encoding(false));
                    }
                    res.files.Add(path);
                    break;
                }
                default: throw new Exception("unknown op " + op.op);
            }
        }

        static readonly HumanBodyBones[] InspectBones = { HumanBodyBones.Hips, HumanBodyBones.Spine, HumanBodyBones.Chest, HumanBodyBones.UpperChest, HumanBodyBones.Neck, HumanBodyBones.Head,
            HumanBodyBones.LeftShoulder, HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand, HumanBodyBones.LeftIndexProximal, HumanBodyBones.LeftThumbProximal, HumanBodyBones.LeftLittleProximal,
            HumanBodyBones.RightShoulder, HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand, HumanBodyBones.RightIndexProximal, HumanBodyBones.RightThumbProximal, HumanBodyBones.RightLittleProximal,
            HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot, HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot };
        // stable unique path of a transform below the candidate root: name[siblingIndex]/name[siblingIndex]/...
        static string RelPath(Transform root, Transform t)
        {
            var parts = new List<string>();
            for (var x = t; x != null && x != root; x = x.parent) parts.Add(x.name + "[" + x.GetSiblingIndex() + "]");
            parts.Reverse(); return parts.Count == 0 ? t.name + "[root]" : string.Join("/", parts.ToArray());
        }
        static string AssetPathOf(UnityEngine.Object o)
        {
#if UNITY_EDITOR
            return o == null ? "" : (AssetDatabase.GetAssetPath(o) ?? "");
#else
            return "";
#endif
        }
        static float[] V3(Vector3 v) { return new[] { v.x, v.y, v.z }; }
        static float[] Q4(Quaternion q) { return new[] { q.x, q.y, q.z, q.w }; }

        // Structured numeric state of every candidate (or one), all ROOT-RELATIVE. Read-only: nothing is posed or changed here.
        // `muscles` / `bodyPos` / `bodyRot` are read back from the live humanoid (what is actually applied now); `restMuscles` is the stored neutral baseline the
        // instance was built with; `bind` describes the neutral surface every strain ratio is measured against, plus the CURRENT strain against it
        // (zero at neutral: a contaminated baseline shows here as non-zero strain and as a moved centroid).
        InspectFile BuildInspect(string only)
        {
            var f = new InspectFile { utc = DateTime.UtcNow.ToString("o"), pose = curLabel, camera = cams[camIndex].name, selected = SelectedCount, drawn = tiles.Count, cap = MaxVisible, generation = lc != null ? lc.Generation : -1, muscleCount = HumanTrait.MuscleCount };
            f.minTileContentPx = tiles.Count == 0 ? 0f : tiles.Min(t => Mathf.Min(t.pix.width, t.pix.height));
            string primarySha = insts.Count > 0 ? insts[0].fbxSha : null;
            var targets = only == null ? insts : insts.Where(i => i.id == only).ToList();
            if (targets.Count == 0) throw new Exception("inspect: no such instance: " + only);
            foreach (var n in targets)
            {
                var swInst = System.Diagnostics.Stopwatch.StartNew();
                var root = n.go.transform; var hp = new HumanPose(); n.handler.GetHumanPose(ref hp); WorldToRootRelative(n.animator, root, ref hp);
                var r = new InstInspect { id = n.id, fbxSha = n.fbxSha, visible = n.visible, active = n.go.activeInHierarchy, humanScale = n.animator.humanScale, roundTripDelta = n.roundTripDelta, restDeltaVsPrimary = n.restDelta,
                    rootPos = V3(root.position), rootRot = Q4(root.rotation), rootScale = V3(root.lossyScale), bodyPos = V3(hp.bodyPosition), bodyRot = Q4(hp.bodyRotation), muscles = (float[])hp.muscles.Clone(), restMuscles = (float[])n.restM.Clone(), restReadback = (float[])n.restReadback.Clone(), restSha = n.restSha, restImmutable = MusclesSha(n.restM) == n.restSha,
                    controllerAsset = AssetPathOf(n.controller), controllerSha = n.receipt != null && n.receipt.gesture_layer != null && n.receipt.gesture_layer.controller != null ? (n.receipt.gesture_layer.controller.sha256 ?? "") : "", avatarAsset = AssetPathOf(n.animator.avatar) };
                r.sameFbxAsPrimary = n != insts[0] && !string.IsNullOrEmpty(n.fbxSha) && !string.IsNullOrEmpty(primarySha) && string.Equals(n.fbxSha, primarySha, StringComparison.OrdinalIgnoreCase);
                r.humanSig = HumanSig(n); r.viaLayer = n.viaLayer && n.controller != null; r.driveKind = r.viaLayer ? "gesture-layer" : "muscle";
                r.animatorController = n.animator.runtimeAnimatorController != null ? n.animator.runtimeAnimatorController.name : ""; r.inTransition = InTransition(n); r.layerNote = n.layerNote ?? "";
                float mx = 0; for (int i = 0; i < r.muscles.Length && i < r.restMuscles.Length; i++) mx = Mathf.Max(mx, Mathf.Abs(r.muscles[i] - r.restMuscles[i])); r.musclesVsRestMax = mx;
                float mr = 0; for (int i = 0; i < r.muscles.Length && i < r.restReadback.Length; i++) mr = Mathf.Max(mr, Mathf.Abs(r.muscles[i] - r.restReadback[i])); r.musclesVsReadbackMax = mr;
                var inv = Quaternion.Inverse(root.rotation);
                var absent = new List<string>();
                foreach (var hb in InspectBones) { var t = n.animator.GetBoneTransform(hb); if (t == null) { absent.Add(hb.ToString()); continue; } r.bones.Add(new XfRec { bone = hb.ToString(), p = V3(root.InverseTransformPoint(t.position)), q = Q4(inv * t.rotation) }); }
                r.absentBones = absent.ToArray();
                foreach (var s in n.smrs)
                {
                    if (s == null || s.sharedMesh == null) continue;
                    r.smrTotal++; var spath = RelPath(root, s.transform);
                    var w = new float[s.sharedMesh.blendShapeCount]; for (int i = 0; i < w.Length; i++) w[i] = s.GetBlendShapeWeight(i);
                    float[] au; n.authoredBs.TryGetValue(s, out au);
                    r.blendshapes.Add(new BsRec { smr = spath, name = s.name, w = w, authored = au != null ? (float[])au.Clone() : new float[0] });
                    Vector3[] bv; if (!n.bind.TryGetValue(s, out bv)) continue;
                    var b = new BindRec { smr = spath, verts = bv.Length };
                    var bb = new Bounds(bv.Length > 0 ? bv[0] : Vector3.zero, Vector3.zero); var sum = Vector3.zero; foreach (var v in bv) { bb.Encapsulate(v); sum += v; }
                    b.centroid = V3(bv.Length > 0 ? sum / bv.Length : Vector3.zero); b.size = V3(bb.size);
                    var swB = System.Diagnostics.Stopwatch.StartNew();
                    if (!n.edgeA.ContainsKey(s)) BuildEdges(n, s);
                    b.msEdges = (float)swB.Elapsed.TotalMilliseconds;
                    var ea = n.edgeA[s]; var eb = n.edgeB[s]; var el = n.edgeLen[s]; b.edges = ea.Length; double esum = 0; foreach (var l in el) esum += l; b.edgeMean = ea.Length > 0 ? (float)(esum / ea.Length) : 0f;
                    if (!n.go.activeInHierarchy) b.skipped = "candidate hidden (inactive): current strain not baked";
                    else
                    {
                        swB.Restart(); var tmp = new Mesh(); s.BakeMesh(tmp); var cv = new List<Vector3>(); tmp.GetVertices(cv); DestroyNow(tmp); b.msBake = (float)swB.Elapsed.TotalMilliseconds; swB.Restart();
                        if (cv.Count != bv.Length) b.skipped = "baked vertex count " + cv.Count + " != bind " + bv.Length;
                        else
                        {
                            float dmax = 0; double dsum = 0;
                            for (int i = 0; i < ea.Length; i++) { float d = Mathf.Abs((cv[ea[i]] - cv[eb[i]]).magnitude / el[i] - 1f); dmax = Mathf.Max(dmax, d); dsum += d; }
                            b.strainMaxDev = dmax; b.strainMeanDev = ea.Length > 0 ? (float)(dsum / ea.Length) : 0f; b.msStrain = (float)swB.Elapsed.TotalMilliseconds;
                        }
                    }
                    r.bind.Add(b);
                }
                r.msTotal = (float)swInst.Elapsed.TotalMilliseconds;
                f.insts.Add(r);
            }
            return f;
        }

        string ShotInfo(List<Inst> list, CmdOp op)
        {
            var sb = new StringBuilder("{\"pose\":\"" + curLabel.Replace("\"", "'") + "\",\"camera\":\"" + cams[camIndex].name + "\",\"tiles_left_to_right\":[");
            for (int i = 0; i < list.Count; i++)
            {
                var n = list[i];
                sb.Append((i > 0 ? "," : "") + "{\"id\":\"" + n.id + "\",\"label\":\"" + n.label + "\",\"diagnostic\":" + (n.diagnostic ? "true" : "false") + ",\"mode\":\"" + ModeNames[n.mode] + "\",\"bump\":\"" + BumpNames[n.bump] + "\",\"tex_off\":" + (n.texOff ? "true" : "false")
                          + ",\"bs_off\":" + (n.bsOff ? "true" : "false") + ",\"wire\":" + (n.wire ? "true" : "false") + ",\"identity\":\"" + (n.AllMatch ? "MATCH" : "MISMATCH") + "\"}");
            }
            return sb.Append("],\"tile_px\":[" + op.w + "," + op.h + "]}\n").ToString();
        }

        // renders each instance with ITS view state at a matched camera into one horizontal atlas (no IMGUI)
        Texture2D RenderInsts(List<Inst> list, int w, int h)
        {
            UpdateClearance(true);
            var atlas = new Texture2D(w * list.Count, h, TextureFormat.RGB24, false);
            var rt = new RenderTexture(w, h, 24);
            for (int i = 0; i < list.Count; i++)
            {
                var n = list[i]; EnsureCam(n); ApplyViewState(n); PlaceCameraFor(n, true);
                var old = n.cam.targetTexture; var oldRect = n.cam.rect;
                n.cam.enabled = true; n.cam.targetTexture = rt; n.cam.rect = new Rect(0, 0, 1, 1); n.cam.Render();
                RenderTexture.active = rt; atlas.ReadPixels(new Rect(0, 0, w, h), i * w, 0); RenderTexture.active = null;
                n.cam.targetTexture = old; n.cam.rect = oldRect;
            }
            atlas.Apply(); Destroy(rt);
            return atlas;
        }

        // ------------------------------------------------------------ automated screenshots of the PRIMARY (verification only; needs a graphics editor)
        IEnumerator CaptureAll(string dir)
        {
            Directory.CreateDirectory(dir);
            yield return null; yield return null;
            foreach (var n in insts) n.visible = n == insts[0];
            var jobs = new List<KeyValuePair<string, Action>>();
            Action<string, PState, string> job = (name, st, camName) => jobs.Add(new KeyValuePair<string, Action>(name, () => { Hold(st, name, camName); }));
            job("neutral_front", MakeState("Neutral (bind)", "Both", -1, -1), "Front");
            job("neutral_hands", MakeState("Neutral (bind)", "Both", -1, -1), "Hands (both)");
            job("tpose_front", MakeState("T-pose (platform)", "Both", -1, -1), "Front");
            job("tpose_armpitL", MakeState("T-pose (platform)", "Both", -1, -1), "Armpit L");
            foreach (int d in new[] { 30, 60, 90, 120 }) { int dd = d; job("elbow" + dd + "_side", MakeState("Elbow " + dd, "Both", -1, -1), "Elbow L"); job("elbow" + dd + "_3q", MakeState("Elbow " + dd, "Both", -1, -1), "3/4"); job("elbow" + dd + "_front", MakeState("Elbow " + dd, "Both", -1, -1), "Front"); }
            foreach (var n in new[] { "Shoulder raise front", "Shoulder raise lateral", "Shoulder raise OVERHEAD", "Cross-body" })
            { job(n.Replace(' ', '_') + "_front", MakeState(n, "Both", -1, -1), "Front"); job(n.Replace(' ', '_') + "_armpit", MakeState(n, "Both", -1, -1), "Armpit L"); job(n.Replace(' ', '_') + "_3q", MakeState(n, "Both", -1, -1), "3/4"); }
            foreach (var p in poses.Where(p => p.group == "Wrist")) job(p.name.Replace(' ', '_').Replace("(", "").Replace(")", "").Replace("+", "p"), MakeState(p.name, "Both", -1, -1), "Hands (both)");
            for (int g = 0; g < 8; g++) { job("gesture" + g + "_hands", MakeState("Elbow 90", "Both", g, g), "Hands (both)"); job("gesture" + g + "_handL", MakeState("Elbow 90", "Both", g, g), "Hand L"); }
            foreach (var d in defects.defects) jobs.Add(new KeyValuePair<string, Action>("defect_" + d.id, () => HoldDefect(defects.defects.IndexOf(d))));
            foreach (var j in jobs)
            {
                j.Value(); insts[0].camInit = false;
                for (int f = 0; f < 4; f++) yield return null;
                yield return new WaitForEndOfFrame();
                var atlas = RenderInsts(new List<Inst> { insts[0] }, 1280, 960);
                File.WriteAllBytes(Path.Combine(dir, j.Key + ".png"), atlas.EncodeToPNG()); Destroy(atlas);
                if (j.Key == "elbow90_side" || j.Key == "gesture1_hands") { showUI = true; yield return null; yield return new WaitForEndOfFrame(); ScreenCapture.CaptureScreenshot(Path.Combine(dir, "overlay_" + j.Key + ".png")); yield return null; yield return null; }
            }
            File.WriteAllText(Path.Combine(dir, "capture_done.txt"), jobs.Count + " captures\n");
#if UNITY_EDITOR
            EditorApplication.Exit(0);
#else
            Application.Quit();
#endif
        }
    }
}
