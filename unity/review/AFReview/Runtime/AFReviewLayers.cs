// AF Review -- (a) PLAY VIA GESTURE LAYER for a variant that carries a Gesture-layer controller, (b) the matched COMPARE bookmark set,
// (c) the PENDING list, (d) the one-command RECORD capture (labelled per candidate / pose / side / view rows).
//
// PLAY VIA GESTURE LAYER. The variant's Animator gets the variant's real controller (a copy of the SDK hands layer whose Fist state
// points at the lane's clip). Each frame the review feeds the layer's own parameters (GestureLeft/Right, GestureLeft/RightWeight) from
// the held state, lets the Animator evaluate, and reads the FINGER muscles the layer produced; the body muscles come from the review pose.
// So the fist a variant shows is the one the actual Animator/controller/clip produces, not a muscle value typed in by the review.
// Every other candidate keeps muscle-pose driving (the SDK clip values from Data/gestures.json). Both are labelled in the banner.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using UnityEngine;

namespace AFReview
{
    [Serializable] public class CompareDef { public string id, title, group, pose, side, camera; public string[] show; public int gl = -1, gr = -1; public float gw = 1f; }
    [Serializable] public class CompareTable { public List<CompareDef> compare = new List<CompareDef>(); }
    [Serializable] public class PendingDef { public string id, label, lane, status, reason, expected; }
    [Serializable] public class PendingTable { public string updated_utc; public List<PendingDef> pending = new List<PendingDef>(); }
    [Serializable] public class RecordRow
    {
        public string candidate, label, identity, pose, side, camera, camera_clearance, view, drive, gesture, file, utc; public bool diagnostic;
    }
    [Serializable] public class RecordDoc { public string run, utc, pose_driving_note; public int expected_rows; public List<string> roster = new List<string>(); public List<RecordRow> rows = new List<RecordRow>(); }
    class ViewSnap { public int mode; public bool texOff, wire, bsOff, visible; }

    public partial class AFReviewRig
    {
        public CompareTable compares = new CompareTable(); public PendingTable pendings = new PendingTable(); public int selCompare = -1;
        List<int> fingerIdx;

        void LoadDataFiles()
        {
            try { var p = Path.Combine(Application.dataPath, "AFReview/Data/compare.json"); if (File.Exists(p)) compares = JsonUtility.FromJson<CompareTable>(File.ReadAllText(p)); } catch (Exception e) { Debug.LogWarning("[AFReview] compare.json: " + e.Message); }
            try { var p = Path.Combine(Application.dataPath, "AFReview/Data/pending.json"); if (File.Exists(p)) pendings = JsonUtility.FromJson<PendingTable>(File.ReadAllText(p)); } catch (Exception e) { Debug.LogWarning("[AFReview] pending.json: " + e.Message); }
        }

        // ------------------------------------------------------------ gesture layer
        void CurGesture(out int gl, out int gr, out float gw)
        {
            PState st = tourMode && tour.Count > 0 ? tour[StepAt(tourT)].st : cur;
            gl = st.gl; gr = st.gr; gw = st.gw;
        }

        void EnsureLayerDrive(Inst n)
        {
            if (n.animator.runtimeAnimatorController != n.controller)
            {
                n.animator.runtimeAnimatorController = n.controller; n.animator.applyRootMotion = false; n.animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;
                for (int i = 0; i < n.animator.layerCount; i++) n.animator.SetLayerWeight(i, 1f);
                n.paramNames = new HashSet<string>(n.animator.parameters.Select(p => p.name));
            }
        }

        static readonly Regex FingerRx = new Regex("^(Left|Right) (Thumb|Index|Middle|Ring|Little) ");

        // the muscle array one instance is driven with this frame (finger muscles from its Gesture layer when 'via layer' is on)
        float[] DriveFor(Inst n, float[] m, int gl, int gr, float gw)
        {
            if (!(n.viaLayer && n.controller != null))
            {
                if (n.animator.runtimeAnimatorController != null) n.animator.runtimeAnimatorController = null;
                n.layerNote = ""; return m;
            }
            EnsureLayerDrive(n);
            var an = n.animator;
            if (n.paramNames.Contains("GestureLeft")) an.SetInteger("GestureLeft", Mathf.Max(0, gl));
            if (n.paramNames.Contains("GestureRight")) an.SetInteger("GestureRight", Mathf.Max(0, gr));
            if (n.paramNames.Contains("GestureLeftWeight")) an.SetFloat("GestureLeftWeight", gw);
            if (n.paramNames.Contains("GestureRightWeight")) an.SetFloat("GestureRightWeight", gw);
            if (fingerIdx == null) fingerIdx = mIdx.Where(kv => FingerRx.IsMatch(kv.Key)).Select(kv => kv.Value).ToList();
            HumanPose ap = default(HumanPose); n.handler.GetHumanPose(ref ap);       // transforms as the Animator just left them
            var mm = (float[])m.Clone(); foreach (var i in fingerIdx) mm[i] = ap.muscles[i];
            var sb = new StringBuilder();
            for (int i = 0; i < an.layerCount; i++)
            {
                var ln = an.GetLayerName(i); if (!ln.Contains("Hand")) continue;
                var ci = an.GetCurrentAnimatorClipInfo(i); var si = an.GetCurrentAnimatorStateInfo(i); string sn = "?";
                foreach (var g in gest.gestures) if (si.IsName(g.state)) { sn = g.state; break; }
                sb.Append(ln.Replace(" Hand", "").Substring(0, 1) + ":state " + sn + " clip " + (ci.Length > 0 ? ci[0].clip.name : "-") + "  ");
            }
            n.layerNote = sb.ToString().Trim();
            return mm;
        }

        public string DriveText(Inst n)
        {
            if (n.controller != null && n.viaLayer) return "PLAY VIA GESTURE LAYER (Animator + " + n.controller.name + "): finger muscles come from the layer [" + n.layerNote + "], body from the review pose" + (n.receipt != null && n.receipt.gesture_layer != null && !string.IsNullOrEmpty(n.receipt.gesture_layer.note) ? " | " + n.receipt.gesture_layer.note : "");
            if (n.controller != null) return "muscle-pose driving (this variant's Gesture controller is present but the layer is OFF)";
            return "muscle-pose driving (SDK gesture clip values)";
        }

        // ------------------------------------------------------------ compare
        // the FULL intended target list of a compare entry (every loaded candidate when it has no show list), independent of how many tiles the screen can draw
        public List<Inst> CompareTargets(CompareDef c)
        {
            return (c.show == null || c.show.Length == 0) ? insts.ToList() : insts.Where(n => c.show.Contains(n.id)).ToList();
        }

        // interactive display: the pose + camera on the first MaxVisible targets. The record op never relies on this selection (see DoRecord).
        public void HoldCompare(int i)
        {
            selCompare = i; var c = compares.compare[i]; gestWeight = c.gw;
            var st = MakeState(c.pose, c.side ?? "Both", c.gl, c.gr); st.gw = c.gw;
            Hold(st, "COMPARE " + c.title, c.camera ?? "Front", "same pose + camera on every loaded candidate");
            var targets = CompareTargets(c); if (targets.Count == 0) targets.Add(insts[0]);
            var shown = targets.Take(MaxVisible).ToList();
            foreach (var n in insts) { n.visible = shown.Contains(n); n.camInit = false; }
            if (targets.Count > shown.Count) statusMsg = "COMPARE shows " + shown.Count + " of " + targets.Count + " candidates (at most " + MaxVisible + " tiles); the record op captures all " + targets.Count + ".";
        }

        // true while any Animator layer of a controller-driven candidate is mid-transition (its finger pose is still moving)
        public bool InTransition(Inst n)
        {
            var an = n.animator; if (an == null || an.runtimeAnimatorController == null) return false;
            for (int i = 0; i < an.layerCount; i++) if (an.IsInTransition(i)) return true;
            return false;
        }

        void DrawComparePanel()
        {
            GUILayout.Label("COMPARE - one pose + camera on EVERY loaded candidate (matched views)", sHead);
            foreach (var g in compares.compare.Select(c => c.group).Distinct())
            {
                GUILayout.Label(g, sSmall);
                var idx = Enumerable.Range(0, compares.compare.Count).Where(i => compares.compare[i].group == g).ToList();
                int k = 0; GUILayout.BeginHorizontal();
                foreach (var i in idx) { if (k > 0 && k % 3 == 0) { GUILayout.EndHorizontal(); GUILayout.BeginHorizontal(); } if (GUILayout.Button(compares.compare[i].title, sBtn)) HoldCompare(i); k++; }
                GUILayout.EndHorizontal();
            }
            if (pendings.pending.Count > 0)
            {
                GUILayout.Label("PENDING repair candidates (NOT loaded: their lane has not delivered verified inputs)", sHead);
                foreach (var p in pendings.pending) GUILayout.Label("<b>" + p.label + "</b> [" + p.status + "] lane " + p.lane + " - " + p.reason, sSmall);
            }
        }

        // ------------------------------------------------------------ record
        // The record target list is bound HERE, from the loaded roster and each compare entry's own show list, and never read back from interactive
        // visibility (capped at MaxVisible tiles). Every target is recorded ALONE (or with the entry's first target as the shared camera-clearance anchor):
        // it is made visible/active, the pose and any real Animator controller are allowed to SETTLE, then it is rendered. The caller's selection, view
        // state and held pose are restored in `finally`. The op fails rather than report fewer rows than requested candidate x entry x view.
        IEnumerator DoRecord(CmdOp op, CmdResult res)
        {
            var run = "rec" + DateTime.UtcNow.ToString("yyyyMMddTHHmmss");
            var dir = Path.Combine(OutDir, "record", run); Directory.CreateDirectory(dir);
            var set = string.IsNullOrEmpty(op.name) ? "all" : op.name;
            var views = (op.ids != null && op.ids.Length > 0) ? op.ids : new[] { "lit", "flat" };
            var entries = compares.compare.Where(c => set == "all" || c.group == set || c.id == set).ToList();
            var doc = new RecordDoc { run = run, utc = DateTime.UtcNow.ToString("o"), pose_driving_note = "muscle-pose driving unless the row's drive column says PLAY VIA GESTURE LAYER" };
            var roster = insts.ToList(); doc.roster = roster.Select(x => x.id).ToList();
            int expected = 0; foreach (var c in entries) expected += CompareTargets(c).Count * views.Length; doc.expected_rows = expected;
            var saved = roster.ToDictionary(x => x, x => new ViewSnap { mode = x.mode, texOff = x.texOff, wire = x.wire, bsOff = x.bsOff, visible = x.visible });
            var sCur = cur.Clone(); bool sTourMode = tourMode, sPlaying = playing; float sTourT = tourT, sYaw = yaw, sPitch = pitch, sZoom = zoom, sGw = gestWeight; int sCam = camIndex, sSel = selCompare, sFocus = focusIdx;
            var sLabel = curLabel; var sStatus = statusMsg;
            try
            {
                foreach (var c in entries)
                {
                    HoldCompare(compares.compare.IndexOf(c));
                    if (c.show != null) foreach (var id in c.show) if (Find(id) == null) res.notes.Add("compare entry " + c.id + " names candidate '" + id + "' which is not loaded: NOT recorded");
                    var targets = CompareTargets(c);
                    if (targets.Count == 0) { res.notes.Add("compare entry " + c.id + ": no loaded candidate to record"); continue; }
                    var anchor = targets[0];
                    foreach (var n in targets)
                    {
                        var batch = n == anchor ? new List<Inst> { anchor } : new List<Inst> { anchor, n };
                        foreach (var x in insts) { x.visible = batch.Contains(x); x.mode = 0; x.texOff = false; x.wire = false; x.bsOff = false; x.camInit = false; }
                        for (int i = 0; i < Mathf.Max(6, op.frames); i++) yield return null;      // layout activates the candidate; pose and camera apply
                        int guard = 0, calm = 0;                                                     // a real controller must finish its transition: a frame count does not guarantee that
                        while (n.viaLayer && n.controller != null && calm < 3 && guard++ < 240) { calm = InTransition(n) ? 0 : calm + 1; yield return null; }
                        bool settled = !(n.viaLayer && n.controller != null) || calm >= 3;
                        foreach (var v in views)
                        {
                            n.mode = ModeIndex(v);
                            for (int i = 0; i < 4; i++) yield return null;
                            yield return new WaitForEndOfFrame();
                            if (!n.go.activeInHierarchy || !tiles.Any(t => t.inst == n)) throw new Exception("record: candidate '" + n.id + "' was not drawn for entry " + c.id + "; refusing to report a capture that did not happen");
                            var atlas = RenderInsts(new List<Inst> { n }, op.w, op.h);
                            var file = Path.Combine(dir, n.id + "__" + c.id + "__" + v + ".png");
                            File.WriteAllBytes(file, atlas.EncodeToPNG()); Destroy(atlas);
                            doc.rows.Add(new RecordRow { candidate = n.id, label = n.label, diagnostic = n.diagnostic, identity = n.AllMatch ? "MATCH" : "MISMATCH", pose = c.pose, side = c.side ?? "Both", camera = c.camera,
                                                         camera_clearance = string.IsNullOrEmpty(camNote) ? "static bookmark" : camNote, view = ModeNames[ModeIndex(v)], drive = DriveText(n) + (settled ? "" : "  [DRIVE NOT SETTLED after 240 frames]"),
                                                         gesture = "L" + c.gl + " R" + c.gr + " w" + c.gw.ToString("0.00"), file = file, utc = DateTime.UtcNow.ToString("o") });
                        }
                    }
                }
            }
            finally
            {
                foreach (var kv in saved) { if (kv.Key == null) continue; kv.Key.visible = kv.Value.visible; kv.Key.mode = kv.Value.mode; kv.Key.texOff = kv.Value.texOff; kv.Key.wire = kv.Value.wire; kv.Key.bsOff = kv.Value.bsOff; kv.Key.camInit = false; }
                if (sTourMode) { tourMode = true; SetTourTime(sTourT); playing = sPlaying; }
                else { tourMode = false; playing = false; cur = sCur; curM = Resolve(cur); curLabel = sLabel; }
                camIndex = sCam; yaw = sYaw; pitch = sPitch; zoom = sZoom; gestWeight = sGw; selCompare = sSel; focusIdx = sFocus; statusMsg = sStatus;
            }
            File.WriteAllText(Path.Combine(dir, "record.json"), JsonUtility.ToJson(doc, true) + "\n", new UTF8Encoding(false));
            res.files.Add(Path.Combine(dir, "record.json"));
            res.notes.Add("record " + run + ": " + doc.rows.Count + " captures (expected " + expected + ") over " + entries.Count + " compare entries, " + roster.Count + " loaded candidates, views " + string.Join(",", views));
            if (doc.rows.Count != expected) throw new Exception("record produced " + doc.rows.Count + " rows but " + expected + " were requested (entries that name unloaded candidates are listed in the notes)");
        }
    }
}
