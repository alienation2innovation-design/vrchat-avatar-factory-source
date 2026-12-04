// AF Review -- face controls: visemes, companion teeth/tongue, gaze and blink on the ORIGINAL renderers of the EXACT bound prefab.
//
//   {"op":"face","viseme":"aa","gaze":"left","amount":1,"blink":0,"inst":"current","name":"aa_left"}
//   {"op":"face","value":"reset"}      (also {"viseme":"reset","gaze":"reset"})
//
// WHAT IS REAL AND WHAT IS EMULATED (every record says which):
//   * COMPANIONS (lower teeth, tongue) -- REAL UNITY ANIMATOR EVALUATION. A PlayableGraph with an AnimatorControllerPlayable of the
//     descriptor's ENABLED, NON-DEFAULT FX controller is evaluated on this prefab instance's own Animator; the int parameter `Viseme`
//     is set, real frames are stepped (the cross-fade runs), and the resulting companion blend-shape weights are READ BACK from the
//     renderers and compared with the declared mapping (active slot 100, every other viseme shape 0). Nothing assigns a companion weight.
//     Transition conditions, layer weights/masks and the state graph are Unity's, not re-implemented here. This is Unity's Animator, not
//     VRChat: the client's delivery of Viseme, any smoothing, and sync with the native body drive are NOT exercised.
//   * BODY mouth -- MANUAL EMULATION of the native lip sync: the descriptor's viseme renderer/shape list are read (by reflection; this
//     assembly does not reference the SDK) and the slot's shape is set to 100. Native weight and smoothing are not known (Voice is
//     microphone amplitude; nothing establishes weight = 100*Voice), so no amplitude is applied. Eyes and lids are likewise manual: bones
//     rotated to the descriptor's authored gaze rotations, lid shapes set. Manual shape sliders prove nothing about any driver.
//
// GUARDS (a refused op marks the command `error` and changes NOTHING):
//   * the instance's SOURCE PREFAB path must equal the bound identity's prefab, and all identity hashes must MATCH: a green hash beside an
//     old scene instance fails; so does a candidate whose descriptor binds no viseme renderer ("cannot speak") or no Eye Look;
//   * the FX slot must be enabled and non-default and the candidate's Animator must carry no controller of its own (the graph never
//     replaces a controller: it is a separate graph, destroyed on reset);
//   * the whole request (viseme, gaze, amount, blink) is validated before any state is committed.
//
// RESTORE: reset, switching the target, script reload, lifecycle teardown and leaving Play destroy the graph and put the authored
// blend-shape weights and the captured neutral eye rotations back; the reset record proves it numerically (restoredOk) and that the
// Animator's controller/enabled state is exactly what it was.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace AFReview
{
    [Serializable] public class FaceWeight { public string mesh, shape; public float weight, authored, expected; public bool ok; }
    [Serializable] public class FaceEye { public string bone; public float[] localRotation, neutralRotation; public float angleFromNeutralDeg; }
    [Serializable] public class FaceReport
    {
        public string schema = "af-review-face/1", utc, inst, kind = "EDITOR EMULATION (body mouth, eyes, lids) + UNITY ANIMATOR evaluation of the FX controller (companions) - NOT the VRChat runtime";
        public string bodyDriver = "MANUAL emulation of the native driver (weight 100, amplitude unknown)", companionDriver = "Unity AnimatorControllerPlayable of the descriptor's FX controller, weights READ BACK";
        public string prefabAsset, provenanceMethod, prefabConnection, boundPrefab, request, lipSyncMode, visemeRenderer, fxController, eyelidMesh, note, fxClips;
        public bool lipSyncBound, eyeLookEnabled, eyeBonesBound, eyelidsBound, fxEnabledNonDefault, graphRan, inTransitionAfter, restoredOk, active, identityMatch, animatorUntouched = true;
        public int visemeIndex = -1, fxLayerIndex = -1, stepsEvaluated; public float amount, blink;
        public string[] visemeShapes, companionMeshes;
        public List<FaceWeight> weights = new List<FaceWeight>(); public List<FaceEye> eyes = new List<FaceEye>(); public List<string> problems = new List<string>();
    }

    class FaceBind
    {
        public string lipMode, fxController, note; public SkinnedMeshRenderer body; public string[] shapes; public int[] bodyIdx;
        public bool eyeEnabled, fxEnabled, fxDefault = true; public Transform leftEye, rightEye; public Quaternion[] straight, up, down, left, right;     // [0]=left eye, [1]=right eye
        public SkinnedMeshRenderer lids; public int[] lidIdx;
        public RuntimeAnimatorController fx;
        public bool LipBound { get { return body != null && shapes != null && shapes.Length == 15 && lipMode == "VisemeBlendShape" && bodyIdx != null && bodyIdx.All(i => i >= 0); } }
        public bool EyesBound { get { return eyeEnabled && leftEye != null && rightEye != null && leftEye != rightEye && straight != null; } }
        public bool LidsBound { get { return lids != null && lidIdx != null && lidIdx.Length == 3 && lidIdx.All(i => i >= 0) && lidIdx.Distinct().Count() == 3; } }
        public bool FxUsable { get { return fx != null && fxEnabled && !fxDefault; } }
    }

    // one validated request; committed only if the whole of it is valid
    class FaceRequest { public int viseme = -9; public string gaze; public float amount = -1f, blink = -1f; public bool reset; }

    public partial class AFReviewRig
    {
        static readonly string[] VisemeLabels = { "sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR", "aa", "E", "ih", "oh", "ou" };
        const string FaceLayerName = "LZ_FaceVisemes";
        string faceInstId, faceReq = ""; int faceViseme = -1; float faceAmount = 1f, faceBlink; string faceGaze = "center"; bool faceActive;
        FaceBind faceBind;
        PlayableGraph faceGraph; AnimatorControllerPlayable faceCtl; bool faceGraphOn; int faceLayer = -1;

        // ---- reflection: the SDK is not referenced by this assembly
        static object Mem(object o, string name)
        {
            if (o == null) return null; var t = o.GetType(); const BindingFlags f = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;
            var fi = t.GetField(name, f); if (fi != null) return fi.GetValue(o);
            var pi = t.GetProperty(name, f); return pi != null ? pi.GetValue(o, null) : null;
        }

        FaceBind ResolveFace(Inst n)
        {
            var b = new FaceBind(); Component d = null;
            foreach (var c in n.go.GetComponents<Component>()) if (c != null && c.GetType().Name == "VRCAvatarDescriptor") d = c;
            if (d == null) { b.note = "no VRCAvatarDescriptor on this candidate (a diagnostic variant carries none): nothing to review"; return b; }
            var lip = Mem(d, "lipSync"); b.lipMode = lip == null ? "" : lip.ToString();
            b.body = Mem(d, "VisemeSkinnedMesh") as SkinnedMeshRenderer; b.shapes = Mem(d, "VisemeBlendShapes") as string[];
            if (b.body != null && b.body.sharedMesh != null && b.shapes != null) b.bodyIdx = b.shapes.Select(s => b.body.sharedMesh.GetBlendShapeIndex(s)).ToArray();
            var layers = Mem(d, "baseAnimationLayers") as Array;
            if (layers != null) foreach (var l in layers)
                {
                    if (l == null || Mem(l, "type") == null || Mem(l, "type").ToString() != "FX") continue;
                    b.fx = Mem(l, "animatorController") as RuntimeAnimatorController; b.fxController = AssetPathOf(b.fx);
                    b.fxEnabled = Mem(l, "isEnabled") is bool && (bool)Mem(l, "isEnabled"); b.fxDefault = !(Mem(l, "isDefault") is bool) || (bool)Mem(l, "isDefault");
                }
            b.eyeEnabled = Mem(d, "enableEyeLook") is bool && (bool)Mem(d, "enableEyeLook");
            var s2 = Mem(d, "customEyeLookSettings");
            if (s2 != null)
            {
                b.leftEye = Mem(s2, "leftEye") as Transform; b.rightEye = Mem(s2, "rightEye") as Transform;
                Func<string, Quaternion[]> rot = nm => { var r = Mem(s2, nm); if (r == null) return null; var l = Mem(r, "left"); var rr = Mem(r, "right"); return l is Quaternion && rr is Quaternion ? new[] { (Quaternion)l, (Quaternion)rr } : null; };
                b.straight = rot("eyesLookingStraight"); b.up = rot("eyesLookingUp"); b.down = rot("eyesLookingDown"); b.left = rot("eyesLookingLeft"); b.right = rot("eyesLookingRight");
                b.lids = Mem(s2, "eyelidsSkinnedMesh") as SkinnedMeshRenderer; var li = Mem(s2, "eyelidsBlendshapes") as int[]; var ty = Mem(s2, "eyelidType");
                if (b.lids != null && b.lids.sharedMesh != null && li != null && ty != null && ty.ToString() == "Blendshapes" && li.All(i => i >= 0 && i < b.lids.sharedMesh.blendShapeCount)) b.lidIdx = li;
            }
            return b;
        }

        static int VisemeIndex(string v, string[] shapes)
        {
            if (string.IsNullOrEmpty(v)) return -2;
            if (v == "reset" || v == "none") return -1;
            int i; if (int.TryParse(v, out i)) return i >= 0 && i < 15 ? i : -3;
            for (int k = 0; k < 15; k++) if (string.Equals(VisemeLabels[k], v, StringComparison.OrdinalIgnoreCase) || (shapes != null && k < shapes.Length && shapes[k] == v)) return k;
            return -3;
        }

        static string NormAsset(string p) { return string.IsNullOrEmpty(p) ? "" : p.Replace('\\', '/').Trim(); }

        static string PrefabAssetOf(Inst n)
        {
#if UNITY_EDITOR
            var src = PrefabUtility.GetCorrespondingObjectFromSource(n.go);
            return src == null ? "(not a prefab instance)" : AssetDatabase.GetAssetPath(src);
#else
            return "(editor only)";
#endif
        }

        // identity hashes AND the instance's actual source prefab against the bound identity; nothing is mutated before this passes
        string FaceGuard(Inst n)
        {
            if (!n.AllMatch) return n.id + " identity MISMATCH against the bound blend/FBX/prefab hashes; a face review is only valid on the exact assembled candidate";
            // PrefabUtility's connection is NULL in Play Mode, so it cannot be the proof. Edit-mode provenance captured by the Builder + a live structural
            // comparison against the bound prefab asset (AFReviewProvenance.cs) is; a connection that still exists must also agree.
            var want = NormAsset(AFIdentity.Data == null ? null : AFIdentity.Data.prefab);
            var bytes = want.Length == 0 ? null : AFIdentity.Sha(Path.Combine(AFIdentity.ProjectRoot, want));
            var why = AFReviewProvenance.Check(n.go, want, bytes);
            return why == null ? null : n.id + ": " + why + " (an old scene instance beside a green hash is not the candidate)";
        }

        Inst FaceTarget(CmdOp op)
        {
            var id = string.IsNullOrEmpty(op.inst) || op.inst == "all" ? (faceInstId ?? (insts.Count > 0 ? insts[0].id : null)) : op.inst;
            var n = id == null ? null : Find(id); if (n == null) throw new Exception("face: no such instance: " + id); return n;
        }

        // ---- the real Animator evaluation of the descriptor's FX controller
        string FaceGraphStart(Inst n, FaceBind b)
        {
            FaceGraphStop();
            if (!b.FxUsable) return "the descriptor's FX layer is " + (b.fx == null ? "absent" : !b.fxEnabled ? "disabled" : "default") + ": the lower teeth and tongue will NOT follow the visemes (needs an enabled, non-default FX controller)";
            if (n.animator.runtimeAnimatorController != null) return "this candidate's Animator already carries a controller (" + n.animator.runtimeAnimatorController.name + "): a face review needs the plain candidate (turn the gesture layer off); the graph never replaces a controller";
            faceGraph = PlayableGraph.Create("AFReviewFaceFx"); faceGraph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
            var output = AnimationPlayableOutput.Create(faceGraph, "FaceFx", n.animator);
            faceCtl = AnimatorControllerPlayable.Create(faceGraph, b.fx); output.SetSourcePlayable(faceCtl); faceGraphOn = true;
            faceLayer = faceCtl.GetLayerIndex(FaceLayerName);
            if (faceLayer < 0) { FaceGraphStop(); return "the FX controller " + b.fxController + " has no " + FaceLayerName + " layer: not the generated face layer"; }
            return null;
        }

        void FaceGraphStop() { if (faceGraphOn && faceGraph.IsValid()) faceGraph.Destroy(); faceGraphOn = false; faceLayer = -1; }

        // set Viseme, step real frames until the cross-fade has finished (bounded), return frames stepped
        int FaceGraphDrive(int viseme, FaceReport rep)
        {
            faceCtl.SetInteger("Viseme", viseme); int steps = 0;
            while (steps < 60) { faceGraph.Evaluate(1f / 60f); steps++; if (steps >= 3 && !faceCtl.IsInTransition(faceLayer)) break; }
            rep.graphRan = true; rep.stepsEvaluated = steps; rep.fxLayerIndex = faceLayer; rep.inTransitionAfter = faceCtl.IsInTransition(faceLayer);
            var clips = faceCtl.GetCurrentAnimatorClipInfo(faceLayer); rep.fxClips = string.Join(",", clips.Select(c => c.clip == null ? "?" : c.clip.name + "@" + c.weight.ToString("0.00")).ToArray());
            return steps;
        }

        // renderers other than the viseme renderer that carry any of the declared viseme shapes
        List<SkinnedMeshRenderer> Companions(Inst n, FaceBind b)
        {
            var res = new List<SkinnedMeshRenderer>();
            foreach (var s in n.smrs) { if (s == null || s == b.body || s.sharedMesh == null) continue; if (b.shapes.Any(sh => s.sharedMesh.GetBlendShapeIndex(sh) >= 0)) res.Add(s); }
            return res;
        }

        // READ the weights Unity produced and compare with the declared mapping; slots absent on a companion are skipped (sil/PP)
        void ReadBackCompanions(Inst n, FaceBind b, int viseme, FaceReport rep)
        {
            var comp = Companions(n, b); rep.companionMeshes = comp.Select(s => s.name).ToArray();
            if (comp.Count == 0) { rep.problems.Add("no renderer other than the viseme renderer carries the viseme shapes: nothing for the FX layer to drive"); return; }
            foreach (var s in comp)
            {
                float[] au; n.authoredBs.TryGetValue(s, out au);
                for (int k = 0; k < 15; k++)
                {
                    int idx = s.sharedMesh.GetBlendShapeIndex(b.shapes[k]); if (idx < 0) continue;
                    float w = s.GetBlendShapeWeight(idx), ex = k == viseme ? 100f : 0f; bool ok = Mathf.Abs(w - ex) < 0.5f;
                    rep.weights.Add(new FaceWeight { mesh = s.name, shape = b.shapes[k], weight = w, authored = au != null && idx < au.Length ? au[idx] : 0f, expected = ex, ok = ok });
                    if (!ok) rep.problems.Add("FX output on " + s.name + "/" + b.shapes[k] + " is " + w.ToString("0.0") + ", expected " + ex.ToString("0") + " for Viseme " + viseme);
                }
            }
        }

        // body + eyes + lids: MANUAL emulation, re-applied every LateUpdate; companions are NOT touched here
        void ApplyManual(Inst n, FaceBind b, FaceReport rep)
        {
            if (faceActive && b.LipBound)
            {
                for (int k = 0; k < 15; k++) b.body.SetBlendShapeWeight(b.bodyIdx[k], 0f);
                if (faceViseme >= 0) b.body.SetBlendShapeWeight(b.bodyIdx[faceViseme], 100f);    // native drive EMULATED at a fixed weight: the real weight/smoothing is unknown
                if (rep != null) for (int k = 0; k < 15; k++) rep.weights.Add(new FaceWeight { mesh = b.body.name, shape = b.shapes[k], weight = b.body.GetBlendShapeWeight(b.bodyIdx[k]), expected = k == faceViseme ? 100f : 0f, ok = true });
            }
            if (faceActive && b.LidsBound)
            {
                b.lids.SetBlendShapeWeight(b.lidIdx[0], 100f * Mathf.Clamp01(faceBlink));
                b.lids.SetBlendShapeWeight(b.lidIdx[1], faceGaze == "up" ? 100f * faceAmount : 0f);       // VRChat drives these from the gaze; emulated, not measured
                b.lids.SetBlendShapeWeight(b.lidIdx[2], faceGaze == "down" ? 100f * faceAmount : 0f);
            }
            if (faceActive && b.EyesBound)
            {
                Quaternion[] pick = faceGaze == "left" ? b.left : faceGaze == "right" ? b.right : faceGaze == "up" ? b.up : faceGaze == "down" ? b.down : b.straight; if (pick == null) pick = b.straight;
                for (int e = 0; e < 2; e++)
                {
                    var tr = e == 0 ? b.leftEye : b.rightEye; tr.localRotation = Quaternion.Slerp(b.straight[e], pick[e], Mathf.Clamp01(faceAmount));
                    if (rep != null) rep.eyes.Add(new FaceEye { bone = tr.name, localRotation = new[] { tr.localRotation.x, tr.localRotation.y, tr.localRotation.z, tr.localRotation.w }, neutralRotation = new[] { b.straight[e].x, b.straight[e].y, b.straight[e].z, b.straight[e].w }, angleFromNeutralDeg = Quaternion.Angle(tr.localRotation, b.straight[e]) });
                }
            }
        }

        FaceReport NewReport(Inst n, FaceBind b)
        {
            var rep = new FaceReport { utc = DateTime.UtcNow.ToString("o"), inst = n.id, request = faceReq, amount = faceAmount, blink = faceBlink, active = faceActive, visemeIndex = faceViseme };
            // the source path is reported ONLY after the provenance proof succeeds; the actual connection (null in Play Mode) is kept as its own fact
            var bound = NormAsset(AFIdentity.Data == null ? null : AFIdentity.Data.prefab);
            var proof = AFReviewProvenance.Check(n.go, bound, bound.Length == 0 ? null : AFIdentity.Sha(Path.Combine(AFIdentity.ProjectRoot, bound)));
            rep.prefabAsset = proof == null ? bound : "(UNPROVEN: " + proof + ")";
            rep.provenanceMethod = proof == null ? "edit-mode capture (path + prefab file hash + fingerprint) AND live structural comparison against the bound prefab asset" : "none: proof failed";
            rep.prefabConnection = AFReviewProvenance.ConnectionFact(n.go);
            rep.boundPrefab = bound; rep.identityMatch = n.AllMatch;
            if (b == null) return rep;
            rep.lipSyncMode = b.lipMode; rep.lipSyncBound = b.LipBound; rep.visemeRenderer = b.body == null ? "" : b.body.name; rep.visemeShapes = b.shapes; rep.fxController = b.fxController; rep.note = b.note;
            rep.fxEnabledNonDefault = b.FxUsable; rep.eyeLookEnabled = b.eyeEnabled; rep.eyeBonesBound = b.EyesBound; rep.eyelidsBound = b.LidsBound; rep.eyelidMesh = b.lids == null ? "" : b.lids.name;
            return rep;
        }

        // before the pose drive in LateUpdate: keep the real FX controller running so its output persists
        void FaceEvaluate() { if (faceGraphOn && faceGraph.IsValid()) faceGraph.Evaluate(Time.unscaledDeltaTime); }

        void FaceLateUpdate()
        {
            if (!faceActive) return;
            var n = faceInstId == null ? null : Find(faceInstId);
            if (n == null || faceBind == null || n.go == null) { FaceDrop(); return; }
            ApplyManual(n, faceBind, null);
        }

        // forget the request and the graph WITHOUT touching the scene (the instance is gone or being torn down)
        void FaceDrop() { FaceGraphStop(); faceActive = false; faceBind = null; faceInstId = null; faceViseme = -1; faceBlink = 0f; faceGaze = "center"; }
        internal void FaceLifecycleClear() { FaceDrop(); }

        // restore the authored weights and the neutral eye rotations, destroy the graph, and PROVE it
        FaceReport FaceReset(Inst n, FaceBind b)
        {
            var animBefore = n.animator.runtimeAnimatorController; bool enBefore = n.animator.enabled;
            FaceGraphStop(); faceActive = false; faceViseme = -1; faceGaze = "center"; faceBlink = 0f; faceReq = "reset";
            ResetBlendshapes(n);
            if (n.nTr != null && b != null)
                for (int i = 0; i < n.nTr.Length; i++) { var t = n.nTr[i]; if (t != null && (t == b.leftEye || t == b.rightEye)) t.localRotation = n.nRot[i]; }
            var rep = NewReport(n, b); rep.request = "reset"; rep.active = false; rep.restoredOk = true;
            rep.animatorUntouched = animBefore == n.animator.runtimeAnimatorController && enBefore == n.animator.enabled;
            if (!rep.animatorUntouched) { rep.restoredOk = false; rep.problems.Add("the Animator's controller/enabled state changed during reset"); }
            foreach (var s in n.smrs)
            {
                float[] au; if (s == null || s.sharedMesh == null || !n.authoredBs.TryGetValue(s, out au)) continue;
                for (int i = 0; i < Mathf.Min(au.Length, s.sharedMesh.blendShapeCount); i++)
                    if (Mathf.Abs(s.GetBlendShapeWeight(i) - au[i]) > 1e-3f) { rep.restoredOk = false; rep.weights.Add(new FaceWeight { mesh = s.name, shape = s.sharedMesh.GetBlendShapeName(i), weight = s.GetBlendShapeWeight(i), authored = au[i], ok = false }); }
            }
            if (n.nTr != null && b != null)
                for (int i = 0; i < n.nTr.Length; i++) { var t = n.nTr[i]; if (t != null && (t == b.leftEye || t == b.rightEye) && Quaternion.Angle(t.localRotation, n.nRot[i]) > 0.01f) rep.restoredOk = false; }
            if (!rep.restoredOk) rep.problems.Add("some managed weights/bones did not return to authored/neutral values (listed in weights)");
            return rep;
        }

        // the ACTIVE target (if any) is reset FIRST so nothing it posed can stay latched, whichever instance the next op names
        void FaceResetActive(CmdResult res)
        {
            if (faceInstId == null) return;
            var old = Find(faceInstId);
            if (old != null && faceBind != null) { var r = FaceReset(old, faceBind); if (!r.restoredOk) throw new Exception("face: could not restore the previously posed target " + old.id + ": " + string.Join("; ", r.problems.ToArray())); res.notes.Add("restored previously posed target " + old.id); }
            FaceDrop();
        }

        void FaceOp(CmdOp op, CmdResult res)
        {
            var n = FaceTarget(op);
            var why = FaceGuard(n); if (why != null) throw new Exception("face refused: " + why);       // nothing mutated yet

            // ---- parse + validate the WHOLE request into a temporary; commit only afterwards
            var rq = new FaceRequest();
            if (op.value != null && op.value != "reset") throw new Exception("face: 'value' only accepts 'reset'");
            rq.reset = op.value == "reset" || (op.viseme == "reset" && op.gaze == "reset");
            if (!rq.reset)
            {
                if (!string.IsNullOrEmpty(op.gaze)) { var g = op.gaze.ToLowerInvariant(); if (g != "center" && g != "left" && g != "right" && g != "up" && g != "down" && g != "reset") throw new Exception("face: unknown gaze '" + op.gaze + "' (center left right up down reset)"); rq.gaze = g == "reset" ? "center" : g; }
                if (op.amount >= 0f) rq.amount = Mathf.Clamp01(op.amount);
                if (op.blink >= 0f) rq.blink = Mathf.Clamp01(op.blink);
                if (string.IsNullOrEmpty(op.viseme) && rq.gaze == null && rq.amount < 0f && rq.blink < 0f) throw new Exception("face: nothing requested (viseme, gaze, amount, blink, or value:reset)");
            }
            if (rq.reset)
            {
                var b0 = (faceInstId == n.id && faceBind != null) ? faceBind : ResolveFace(n);
                FaceResetActive(res);                       // another target's latched pose first
                var rr = FaceReset(n, b0); WriteFace(op, rr, res);
                if (!rr.restoredOk) throw new Exception("face reset: " + string.Join("; ", rr.problems.ToArray()));
                res.notes.Add("face reset on " + n.id + ": authored weights and neutral eye rotations restored, graph destroyed, Animator untouched (verified)"); return;
            }
            var nb = (faceInstId == n.id && faceBind != null) ? faceBind : ResolveFace(n);
            if (!string.IsNullOrEmpty(op.viseme))
            {
                int vi = VisemeIndex(op.viseme, nb.shapes);
                if (vi == -3 || vi == -2) throw new Exception("face: unknown viseme '" + op.viseme + "' (slot 0-14, sil PP FF TH DD kk CH SS nn RR aa E ih oh ou, a shape name from the descriptor, or reset)");
                if (!nb.LipBound) throw new Exception("face refused: " + n.id + " cannot speak - " + (nb.note ?? "descriptor lip sync is '" + nb.lipMode + "' with " + (nb.shapes == null ? 0 : nb.shapes.Length) + " viseme shapes, renderer " + (nb.body == null ? "none" : nb.body.name) + " (needs VisemeBlendShape and 15 shapes valid on the mesh)"));
                if (!nb.FxUsable) throw new Exception("face refused: " + n.id + " FX layer is " + (nb.fx == null ? "absent" : !nb.fxEnabled ? "disabled" : "default") + " (the lower teeth and tongue would not follow)");
                if (n.animator.runtimeAnimatorController != null && !(faceInstId == n.id && faceGraphOn)) throw new Exception("face refused: this candidate's Animator already carries a controller (" + n.animator.runtimeAnimatorController.name + "); use the plain candidate");
                rq.viseme = vi;
            }
            if (rq.gaze != null && !nb.EyesBound) throw new Exception("face refused: " + n.id + " has no usable automatic Eye Look - enableEyeLook=" + nb.eyeEnabled + ", eye bones " + (nb.leftEye == null || nb.rightEye == null ? "UNBOUND" : nb.leftEye == nb.rightEye ? "the SAME transform" : "bound"));
            if (rq.blink >= 0f && !nb.LidsBound) throw new Exception("face refused: " + n.id + " has no valid eyelid blend shapes bound by the descriptor (blink cannot be emulated)");

            // ---- commit (atomic: nothing above has changed any state)
            if (faceInstId != null && faceInstId != n.id) FaceResetActive(res);
            if (faceInstId != n.id) { faceBind = nb; faceInstId = n.id; }
            var req = new List<string>();
            if (rq.viseme != -9)
            {
                if (!faceGraphOn) { var gerr = FaceGraphStart(n, faceBind); if (gerr != null) { FaceReset(n, faceBind); throw new Exception("face refused: " + gerr); } }
                faceViseme = rq.viseme; req.Add("viseme=" + (rq.viseme < 0 ? "none" : VisemeLabels[rq.viseme])); faceActive = true;
            }
            if (rq.gaze != null) { faceGaze = rq.gaze; req.Add("gaze=" + faceGaze); faceActive = true; }
            if (rq.amount >= 0f) { faceAmount = rq.amount; req.Add("amount=" + faceAmount.ToString("0.00")); }
            if (rq.blink >= 0f) { faceBlink = rq.blink; req.Add("blink=" + faceBlink.ToString("0.00")); faceActive = true; }
            faceReq = string.Join(" ", req.ToArray());
            if (!string.IsNullOrEmpty(op.camera)) SetCam(CamIndex(op.camera));

            var rep = NewReport(n, faceBind);
            if (faceGraphOn) { int vv = faceViseme < 0 ? 0 : faceViseme; FaceGraphDrive(vv, rep); ReadBackCompanions(n, faceBind, vv, rep); }
            ApplyManual(n, faceBind, rep);
            if (rep.problems.Count > 0)
            {
                // the FAILURE record is kept (request, weights read back, problems); then the graph is stopped and authored state restored so a
                // failed request never stays posed. The command still errors: the reset is cleanup, never a pass.
                var failed = string.Join("; ", rep.problems.ToArray()); rep.note = "REQUEST FAILED - state was reset afterwards; this record is the failure, not a pass: " + failed;
                WriteFace(op, rep, res);
                var cleanup = FaceReset(n, faceBind); cleanup.note = "cleanup after a FAILED request (" + faceReq + "); not a requested reset";
                WriteFace(new CmdOp { name = (op.name ?? "face") + "-reset-after-failure" }, cleanup, res); FaceDrop();
                throw new Exception("face: REQUEST FAILED (state reset" + (cleanup.restoredOk ? "" : "; RESTORE ALSO FAILED: " + string.Join("; ", cleanup.problems.ToArray())) + "): " + failed);
            }
            WriteFace(op, rep, res);
            res.notes.Add("face " + faceReq + " on " + n.id + " [companions: Unity Animator evaluation of the FX controller, " + rep.stepsEvaluated + " steps, weights read back; body/eyes/lids: manual emulation; NOT VRChat] companions=" + (rep.companionMeshes == null ? "n/a" : string.Join(",", rep.companionMeshes)));
        }

        void WriteFace(CmdOp op, FaceReport rep, CmdResult res)
        {
            var dir = Path.Combine(OutDir, "face"); Directory.CreateDirectory(dir);
            var safe = new string((op.name ?? "face").Where(ch => char.IsLetterOrDigit(ch) || ch == '-' || ch == '_' || ch == '.').ToArray()); if (safe.Length == 0) safe = "face";
            var path = Path.Combine(dir, safe + ".json"); File.WriteAllText(path, JsonUtility.ToJson(rep, true) + "\n", new UTF8Encoding(false)); res.files.Add(path);
        }

        // face bookmarks are DYNAMIC: framed from THIS candidate's own eye bones (interocular distance as the scale), never a guessed offset
        bool FaceFrame(Inst n, string kind, out Vector3 target, out Vector3 dir, out float dist)
        {
            target = Vector3.zero; dir = Vector3.forward; dist = 0.4f;
            var an = n.animator; var l = an.GetBoneTransform(HumanBodyBones.LeftEye); var r = an.GetBoneTransform(HumanBodyBones.RightEye);
            if (l == null || r == null) return false;
            var eyeMid = 0.5f * (l.position + r.position); float io = Mathf.Max(0.02f, Vector3.Distance(l.position, r.position));
            var head = an.GetBoneTransform(HumanBodyBones.Head); var up = head != null ? head.up : n.go.transform.up; var fwd = n.go.transform.forward;
            switch (kind)
            {
                case "eyes": target = eyeMid; dist = io * 3.6f; break;
                case "mouth": target = eyeMid - up * io * 1.15f + fwd * io * 0.1f; dist = io * 3.2f; break;
                default: target = eyeMid - up * io * 0.55f; dist = io * 6.5f; break;
            }
            dir = (fwd * 1f + up * 0.05f).normalized; return true;
        }
    }
}
