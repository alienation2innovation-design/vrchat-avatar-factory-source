// AF Review -- LIFECYCLE. One object (AFReviewLifecycle) owns Initialize / Teardown / validity for ALL dependent runtime state.
//
// WHY. A script reload (domain reload) re-creates the MonoBehaviour and restores only its SERIALIZED fields (bools, ints, floats, strings,
// UnityEngine.Object references). Everything the rig built at runtime lives in non-serializable classes (List<Inst>, List<CamDef>, the pose /
// tour tables, HumanPoseHandlers, the command poller's folder, per-candidate rigs, MaterialPropertyBlocks' managed side, runtime-created
// cameras) and is LOST, while a stored `public bool ready = true` and `camIndex` survived. `ready` therefore stayed true over empty tables and
// `cams[camIndex]` threw ArgumentOutOfRange every frame. Now:
//   * `ready` is DERIVED: lifecycle.IsValid = state == Valid && rig.ValidateState() == null (every dependent non-null, counts consistent);
//   * OnEnable (which Unity calls after every reload) creates a fresh lifecycle and calls Initialize(), which rebuilds everything from the
//     scene and the candidate receipts, re-registers the command poller and restores the saved snapshot (pose, camera, views, focus);
//   * AssemblyReloadEvents.beforeAssemblyReload saves the snapshot (SessionState) and runs Teardown(): stop coroutines, unregister the poller,
//     restore renderer state (no runtime-only view mode stays applied), release runtime textures/cameras/handlers, destroy runtime instances;
//   * every selection (camera, side, focus, candidate) is validated in ONE place, NormalizeSelections(), with a visible warning and a log line;
//   * commands in flight at a reload are answered with an explicit INTERRUPTED error, never lost silently;
//   * nothing here swallows exceptions: Initialize logs the exception and leaves the state Failed, which the panel shows.
using System;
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
    public enum LcState { Uninitialized, Initializing, Valid, Failed }

    [Serializable] public class SnapMV { public int i; public float v; }
    [Serializable] public class SnapInst { public string id; public bool visible, texOff, bsOff, wire, viaLayer; public int mode; public string weightBone; }
    [Serializable] public class Snap
    {
        public string utc, camName, curLabel, focusId; public int camIndex, gl, gr; public float yaw, pitch, zoom, tourT, speed, gw;
        public bool tourMode, playing, viewAll, showUI, panelOpen; public List<SnapMV> body = new List<SnapMV>(); public List<SnapInst> insts = new List<SnapInst>();
    }

    public class AFReviewLifecycle
    {
        public const string SnapKey = "AFReview.snapshot", ExcludedKey = "AFReview.excluded";
        readonly AFReviewRig rig;
        public LcState State = LcState.Uninitialized; public string Reason = "not initialised"; public int Generation, Attempts;
        public readonly List<string> Warnings = new List<string>(); readonly HashSet<string> warned = new HashSet<string>();
        public readonly List<string> Interrupted = new List<string>(); public string SdkNote = ""; float lastAttempt = -100f; bool registered;

        public AFReviewLifecycle(AFReviewRig r) { rig = r; }

        // ready, DERIVED every time it is asked: never a stored flag that can outlive the state it describes
        public bool IsValid
        {
            get
            {
                if (State != LcState.Valid) return false;
                var why = rig.ValidateState();
                if (why != null) { State = LcState.Failed; Reason = "state invalid: " + why; Debug.LogWarning("[AFReview] " + Reason); return false; }
                return true;
            }
        }

        public void Warn(string m)
        {
            if (!warned.Add(m)) return;
            Warnings.Add(m); if (Warnings.Count > 12) Warnings.RemoveAt(0);
            Debug.LogWarning("[AFReview] " + m);
        }

        public void Register()
        {
#if UNITY_EDITOR
            if (registered) return;
            AssemblyReloadEvents.beforeAssemblyReload += OnBeforeReload; AssemblyReloadEvents.afterAssemblyReload += OnAfterReload; registered = true;
#endif
        }
        void Unregister()
        {
#if UNITY_EDITOR
            if (!registered) return;
            AssemblyReloadEvents.beforeAssemblyReload -= OnBeforeReload; AssemblyReloadEvents.afterAssemblyReload -= OnAfterReload; registered = false;
#endif
        }

        void OnBeforeReload()
        {
            if (State == LcState.Valid && Application.isPlaying) rig.SaveSnapshot();
            Teardown("before assembly reload");
        }
        void OnAfterReload() { EnsureValid(); }     // safety net; OnEnable normally has re-initialised already

        public void Initialize()
        {
            State = LcState.Initializing; Reason = "initialising"; Attempts++; lastAttempt = Time.unscaledTime;
            try
            {
                rig.LifecycleReset();
                rig.Init();
                SdkNote = rig.RepairSdkDynamics();      // keep the VRChat SDK's manager singletons alive across a script reload (AFReviewSdkDynamics.cs)
                rig.StartCommandChannel();
                Interrupted.Clear(); Interrupted.AddRange(rig.RecoverInterruptedCommands());
                rig.RestoreSnapshot(this);
                rig.NormalizeSelections();
                var why = rig.ValidateState();
                if (why != null) throw new Exception("state did not validate after Initialize: " + why);
                State = LcState.Valid; Reason = "valid"; Generation++;
                Debug.Log("[AFReview] lifecycle: initialised (generation " + Generation + "), " + rig.insts.Count + " candidates, " + rig.cams.Count + " cameras" + (Interrupted.Count > 0 ? ", interrupted commands answered: " + string.Join(",", Interrupted.ToArray()) : ""));
            }
            catch (Exception e)
            {
                State = LcState.Failed; Reason = e.ToString();
                Debug.LogError("[AFReview] lifecycle: Initialize FAILED, state left invalid: " + e);
            }
        }

        // called every frame while not valid: retry, but never in a tight loop and not forever
        public bool EnsureValid()
        {
            if (State == LcState.Initializing) return false;
            if (IsValid) return true;
            if (Attempts < 6 && Time.unscaledTime - lastAttempt > 1f) { Teardown("re-initialising an invalid state"); Register(); Initialize(); return IsValid; }
            return false;
        }

        public void Teardown(string why)
        {
            Unregister();
            if (State == LcState.Uninitialized && rig.insts.Count == 0) return;
            rig.LifecycleTeardown();
            State = LcState.Uninitialized; Reason = "torn down: " + why;
        }
    }

    public partial class AFReviewRig
    {
        public string ExcludedCsv
        {
            get
            {
#if UNITY_EDITOR
                return SessionState.GetString(AFReviewLifecycle.ExcludedKey, "");
#else
                return "";
#endif
            }
            set
            {
#if UNITY_EDITOR
                SessionState.SetString(AFReviewLifecycle.ExcludedKey, value);
#endif
            }
        }
        public bool IsExcluded(string id) { return ExcludedCsv.Split(',').Contains(id); }
        public void SetExcluded(string id, bool on)
        {
            var l = ExcludedCsv.Split(',').Where(x => x.Length > 0 && x != id).ToList(); if (on) l.Add(id); ExcludedCsv = string.Join(",", l.ToArray());
        }

        public void Warn(string m) { if (lc != null) lc.Warn(m); else Debug.LogWarning("[AFReview] " + m); }

        // ------------------------------------------------------------ validity: every dependent, in one place
        public string ValidateState()
        {
            if (avatar == null) return "avatar reference missing";
            if (cam == null) return "camera reference missing";
            if (gest == null) return "gesture table not loaded";
            if (mIdx.Count == 0) return "muscle index not built";
            if (insts.Count == 0) return "candidate list empty";
            if (insts[0].go != avatar) return "candidate 0 is not the assembled avatar";
            foreach (var n in insts)
            {
                if (n == null || n.go == null) return "a candidate lost its scene object";
                if (n.animator == null || n.handler == null) return "candidate " + n.id + " lost its animator / pose handler";
                if (n.smrs == null || n.restM == null) return "candidate " + n.id + " lost its renderers / rest pose";
            }
            if (animator == null || handler == null) return "primary animator / pose handler missing";
            if (cams.Count == 0) return "camera table not built";
            if (poses.Count == 0) return "pose table not built";
            if (tour.Count == 0) return "tour not built";
            if (curM == null || restM == null || curM.Length != restM.Length) return "muscle arrays inconsistent";
            return null;
        }

        // ------------------------------------------------------------ selections: validated HERE and nowhere else
        public void NormalizeSelections()
        {
            if (cams.Count > 0 && (camIndex < 0 || camIndex >= cams.Count))
            {
                int f = CamIndex("Front"); Warn("camera selection " + camIndex + " is out of range (" + cams.Count + " bookmarks): falling back to '" + cams[f].name + "'");
                camIndex = f; yaw = pitch = 0f; zoom = 1f;
            }
            if (sideSel < 0 || sideSel > 2) { Warn("side selection " + sideSel + " invalid: using Both"); sideSel = 2; }
            if (gestSideSel < 0 || gestSideSel > 2) { Warn("gesture side selection " + gestSideSel + " invalid: using Both"); gestSideSel = 2; }
            if (insts.Count > 0 && (focusIdx < 0 || focusIdx >= insts.Count)) { Warn("focus candidate " + focusIdx + " is no longer loaded: focusing '" + insts[0].label + "'"); focusIdx = 0; }
            if (selDefect >= defects.defects.Count) selDefect = -1;
            if (selRepro >= repros.repros.Count) selRepro = -1;
            if (selCompare >= compares.compare.Count) selCompare = -1;
            if (tourTotal > 0 && (tourT < 0f || tourT > tourTotal)) tourT = Mathf.Clamp(tourT, 0f, tourTotal);
            if (zoom < 0.2f || zoom > 4f || float.IsNaN(zoom)) { Warn("zoom " + zoom + " invalid: reset to 1"); zoom = 1f; }
            if (insts.Count > 0) EnforceSelectionCap();
            if (insts.Count > 0 && !insts.Any(i => i.visible)) { Warn("no candidate visible: showing '" + insts[0].label + "'"); insts[0].visible = true; }
        }

        // ------------------------------------------------------------ reset / teardown of ALL dependent runtime state
        internal void LifecycleReset()
        {
            LifecycleTeardown();
#if UNITY_EDITOR
            foreach (var t in FindObjectsOfType<AFReviewTag>()) if (t.gameObject != avatar) DestroyImmediate(t.gameObject);     // stale runtime instances / cameras from before a reload
#endif
            if (avatar != null) foreach (var s in avatar.GetComponentsInChildren<SkinnedMeshRenderer>(true)) { s.SetPropertyBlock(null); }
            if (cam != null) { cam.ResetReplacementShader(); cam.targetTexture = null; }
            insts.Clear(); poses.Clear(); cams.Clear(); tour.Clear(); mIdx.Clear(); log.Clear(); correctiveCandidates.Clear(); tiles.Clear(); occ.Clear();
            defects = new DefectTable(); repros = new ReproTable(); compares = new CompareTable(); pendings = new PendingTable(); gest = null; cur = new PState();
            curM = restM = null; handler = null; animator = null; smrs = null; authoredBs = new Dictionary<SkinnedMeshRenderer, float[]>(); fingerIdx = null;
            palmSign = new float[] { 1f, 1f }; swingYaw = swingPitch = 0f; swingMul = 1f; camBlocked = false; camNote = ""; nextClear = 0f; nextScan = 0f; tourTotal = 0f; atStop = -1; viewShader = null;
            cmdBusy = false; cmdDir = null; nextCmdPoll = 0f; bsOpen.Clear(); FaceLifecycleClear();
        }

        internal void LifecycleTeardown()
        {
            FaceLifecycleClear();                      // the face request is dropped; RestoreNeutral below puts authored weights and neutral eye bones back
            StopAllCoroutines();                       // in-flight command coroutines die here; RecoverInterruptedCommands answers them after the next Initialize
            cmdDir = null; cmdBusy = false;
            foreach (var n in insts)
            {
                if (n == null) continue;
                if (n.smrs != null) foreach (var s in n.smrs) if (s != null) { s.SetPropertyBlock(null); bool o; if (n.origOffscreen.TryGetValue(s, out o)) s.updateWhenOffscreen = o; }
                foreach (var t in n.vtex.Values) if (t != null) DestroyNow(t);
                n.vtex.Clear();
                if (n.go != null && n.go == avatar) RestoreNeutral(n);      // BEFORE the handler goes: the surviving scene avatar must not carry a pose into the next Initialize
                if (n.handler != null) { n.handler.Dispose(); n.handler = null; }
                if (n.animator != null) n.animator.runtimeAnimatorController = null;
                if (n.go != null && n.go != avatar && n.go.gameObject != null) DestroyNow(n.go);
                else if (n.go != null) n.go.SetActive(true);
                if (n.cam != null && n.cam != cam) DestroyNow(n.cam.gameObject);
            }
            if (cam != null) { cam.ResetReplacementShader(); cam.targetTexture = null; cam.enabled = true; }
            if (neutralMG != null) { DestroyNow(neutralMG); neutralMG = null; }
            if (flatN != null) { DestroyNow(flatN); flatN = null; }
            if (bakeTmp != null) { DestroyNow(bakeTmp); bakeTmp = null; }
            insts.Clear();
        }
        // Put the SCENE avatar back exactly as it was before AF Review first touched it: the captured neutral local transforms (drift-free, unlike another humanoid
        // round trip) and the authored blendshape weights. A reload recaptures whatever the bones are at Init, so a held pose left here would become "neutral".
        // Only scene instance transforms are written; no prefab, FBX, material or other asset is touched.
        void RestoreNeutral(Inst n)
        {
            if (n.nTr != null)
                for (int i = 0; i < n.nTr.Length; i++)
                {
                    var t = n.nTr[i]; if (t == null) continue;
                    t.localPosition = n.nPos[i]; t.localRotation = n.nRot[i]; t.localScale = n.nScl[i];
                }
            ResetBlendshapes(n);
        }

        static void DestroyNow(UnityEngine.Object o)
        {
#if UNITY_EDITOR
            if (o != null) DestroyImmediate(o);
#else
            if (o != null) Destroy(o);
#endif
        }

        // ------------------------------------------------------------ snapshot (SessionState survives a domain reload)
        [NonSerialized] public string injectCamName; [NonSerialized] public int injectCamIndex = int.MinValue;      // test hooks: what the NEXT snapshot claims about the camera

        internal void SaveSnapshot()
        {
#if UNITY_EDITOR
            var s = new Snap { utc = DateTime.UtcNow.ToString("o"), camName = !string.IsNullOrEmpty(injectCamName) ? injectCamName : (camIndex >= 0 && camIndex < cams.Count ? cams[camIndex].name : ""), camIndex = injectCamIndex != int.MinValue ? injectCamIndex : camIndex,
                               yaw = yaw, pitch = pitch, zoom = zoom, tourT = tourT, speed = speed, tourMode = tourMode, playing = playing, curLabel = curLabel, gl = cur.gl, gr = cur.gr, gw = cur.gw,
                               viewAll = viewAll, showUI = showUI, panelOpen = panelOpen, focusId = insts.Count > 0 && focusIdx >= 0 && focusIdx < insts.Count ? insts[focusIdx].id : "" };
            foreach (var kv in cur.body) s.body.Add(new SnapMV { i = kv.Key, v = kv.Value });
            foreach (var n in insts) s.insts.Add(new SnapInst { id = n.id, visible = n.visible, mode = n.mode, texOff = n.texOff, bsOff = n.bsOff, wire = n.wire, weightBone = n.weightBone, viaLayer = n.viaLayer });
            SessionState.SetString(AFReviewLifecycle.SnapKey, JsonUtility.ToJson(s));
            injectCamName = null; injectCamIndex = int.MinValue;
            Debug.Log("[AFReview] lifecycle: snapshot saved (" + s.insts.Count + " candidates, camera '" + s.camName + "', " + (s.tourMode ? "tour t=" + s.tourT.ToString("0.0") : "held pose") + ")");
#endif
        }

        internal void RestoreSnapshot(AFReviewLifecycle life)
        {
#if UNITY_EDITOR
            var json = SessionState.GetString(AFReviewLifecycle.SnapKey, "");
            if (string.IsNullOrEmpty(json)) return;
            SessionState.EraseString(AFReviewLifecycle.SnapKey);        // consumed: a later Play session must not inherit it
            var s = JsonUtility.FromJson<Snap>(json);
            DateTime t; if (s == null || !DateTime.TryParse(s.utc, null, System.Globalization.DateTimeStyles.RoundtripKind, out t) || (DateTime.UtcNow - t).TotalMinutes > 10) return;
            int ci = -1; for (int i = 0; i < cams.Count; i++) if (cams[i].name == s.camName) { ci = i; break; }
            if (ci < 0) { life.Warn("saved camera '" + s.camName + "' (index " + s.camIndex + ") no longer exists: falling back to 'Front'"); ci = CamIndex("Front"); }
            camIndex = ci; yaw = s.yaw; pitch = s.pitch; zoom = s.zoom; speed = s.speed; viewAll = s.viewAll; showUI = s.showUI; panelOpen = s.panelOpen;
            foreach (var si in s.insts)
            {
                var n = Find(si.id);
                if (n == null) { life.Warn("candidate '" + si.id + "' in the saved state is no longer loaded"); continue; }
                n.visible = si.visible; n.mode = Mathf.Clamp(si.mode, 0, ModeNames.Length - 1); n.texOff = si.texOff; n.bsOff = si.bsOff; n.wire = si.wire; n.weightBone = si.weightBone ?? n.weightBone;
                if (n.controller != null) n.viaLayer = si.viaLayer;
            }
            int fi = insts.FindIndex(n => n.id == s.focusId); if (fi >= 0) focusIdx = fi; else if (!string.IsNullOrEmpty(s.focusId)) life.Warn("focus candidate '" + s.focusId + "' is no longer loaded: focusing '" + insts[0].label + "'");
            if (s.tourMode) { tourMode = true; SetTourTime(Mathf.Clamp(s.tourT, 0f, tourTotal)); playing = s.playing; }
            else
            {
                cur = new PState { gl = s.gl, gr = s.gr, gw = s.gw }; foreach (var mv in s.body) cur.body[mv.i] = mv.v;
                gestWeight = s.gw; tourMode = false; playing = false; curM = Resolve(cur); curLabel = s.curLabel;
            }
            statusMsg = "AF Review re-initialised after a script reload; state restored.";
            Debug.Log("[AFReview] lifecycle: snapshot restored (camera '" + cams[camIndex].name + "', " + (s.tourMode ? "tour" : "held pose") + ")");
#endif
        }
    }
}
