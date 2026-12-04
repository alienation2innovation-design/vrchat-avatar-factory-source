// AF Review -- candidate instances (switcher), matched viewports, and the VIEW MODES that separate shading/material
// artefacts from geometry. Nothing here changes a mesh, prefab or material on disk: modes are per-camera REPLACEMENT
// shaders + per-renderer MaterialPropertyBlocks (runtime only); the SkinnedMeshRenderers are the originals.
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
    public class Tile { public Inst inst; public Rect gui; public Rect pix; public float bannerH; }

    public partial class AFReviewRig
    {
        public List<Inst> insts = new List<Inst>();
        public int focusIdx; public bool viewAll = true; public List<Tile> tiles = new List<Tile>();
        public static readonly string[] ModeNames = { "Lit (as is)", "Albedo (unlit texture)", "Flat clay (per-face normals)", "Smooth clay", "World normals",
                                                       "UV checker", "Backface", "Weight heat (bone)", "Strain heat (edge stretch)" };
        static readonly string[] ModeKeys = { "lit", "albedo", "flat", "smooth", "normal", "uv", "back", "weight", "strain" };
        static readonly string[] WeightBones = { "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand", "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
                                                  "Chest", "UpperChest", "LeftIndexProximal", "LeftThumbProximal", "LeftLittleProximal", "RightIndexProximal" };
        Shader viewShader; Texture2D neutralMG, flatN; float nextScan; string weightFilter = "";
        // SELECTION: at most MaxVisible candidates are selected AND drawn (2x2 tiles stay readable). Every candidate stays discoverable and focusable.
        public const int MaxVisible = 4;
        public static readonly string[] BaselineSet = { "current", "baseline-nm", "gesture", "canda" };    // the explicit starting comparison (current + its plain same-rig baseline + the controller-driven and canda variants); no other variant is ever shown automatically
        public int SelectedCount { get { return insts.Count(i => i.visible); } }
        // atomic: either the whole requested set is applied or nothing changes. Returns null on success, else why it was refused.
        public string SetVisible(string[] ids)
        {
            var want = ids.Distinct().ToList();
            var unknown = want.Where(id => Find(id) == null).ToList();
            if (unknown.Count > 0) return "unknown candidate(s): " + string.Join(",", unknown.ToArray()) + " (loaded: " + string.Join(",", insts.Select(i => i.id).ToArray()) + "); nothing changed";
            if (want.Count > MaxVisible) return "requested " + want.Count + " candidates but at most " + MaxVisible + " can be shown at once; nothing changed. Show a subset or use 'focus' to bring one candidate in";
            foreach (var n in insts) n.visible = want.Contains(n.id);
            return null;
        }
        // focus any candidate (including the last of many) AND draw it; if the selection is full, the last selected candidate other than the primary / target is hidden (reported, not silent)
        public string FocusCandidate(string id)
        {
            int i = insts.FindIndex(n => n.id == id); if (i < 0) return "no such candidate: " + id;
            focusIdx = i; var t = insts[i]; string note = "focus=" + id;
            if (!t.visible)
            {
                if (SelectedCount >= MaxVisible)
                {
                    var ev = insts.LastOrDefault(n => n.visible && n != t && n != insts[0]);
                    if (ev == null) return "cannot bring " + id + " into a full selection";
                    ev.visible = false; note += "; selection full (" + MaxVisible + "): hid " + ev.id;
                }
                t.visible = true;
            }
            return note;
        }
        // panel checkbox: refuse (visibly) rather than silently exceed the cap or hide the only tile
        void TryToggleVisible(Inst n, bool want)
        {
            if (want == n.visible) return;
            if (!want && SelectedCount <= 1) return;
            if (want && SelectedCount >= MaxVisible) { statusMsg = "Cannot show '" + n.label + "': " + MaxVisible + " candidates are already shown. Hide one first, or press 'focus' on this candidate to swap it in."; return; }
            n.visible = want;
        }
        // safety net for any path that sets `visible` directly (compare entries, snapshot restore): never draw fewer than are selected without saying so
        void EnforceSelectionCap()
        {
            var vis = insts.Where(i => i.visible).ToList(); if (vis.Count <= MaxVisible) return;
            var hid = vis.Skip(MaxVisible).ToList();
            foreach (var h in hid) h.visible = false;
            Warn(vis.Count + " candidates were selected but at most " + MaxVisible + " can be shown: hid " + string.Join(",", hid.Select(h => h.id).ToArray()));
        }
        public Inst Focus { get { return insts.Count == 0 ? null : insts[Mathf.Clamp(focusIdx, 0, insts.Count - 1)]; } }
        public Inst Find(string id) { return insts.FirstOrDefault(i => i.id == id); }
        public static int ModeIndex(string name)
        {
            if (string.IsNullOrEmpty(name)) return 0; var l = name.ToLowerInvariant();
            for (int i = 0; i < ModeKeys.Length; i++) if (l.Contains(ModeKeys[i])) return i;
            return 0;
        }

        static void SetLayer(GameObject go, int layer) { foreach (var t in go.GetComponentsInChildren<Transform>(true)) t.gameObject.layer = layer; }

        // ------------------------------------------------------------ instances
        Inst MakeInst(string id, string label, GameObject go, string statement, bool diagnostic, VariantReceipt rec, ImportResult imp)
        {
            var n = new Inst { id = id, label = label, go = go, statement = statement, diagnostic = diagnostic, receipt = rec, import = imp };
            n.animator = go.GetComponent<Animator>();
            if (n.animator == null || n.animator.avatar == null || !n.animator.avatar.isHuman) throw new Exception(id + ": no Humanoid Animator");
            var root = go.transform; var sc = root.lossyScale;
            if (Mathf.Max(sc.x, Mathf.Max(sc.y, sc.z)) - Mathf.Min(sc.x, Mathf.Min(sc.y, sc.z)) > 1e-3f) throw new Exception(id + ": non-uniform root scale " + sc.ToString("0.0000") + " is not supported by the pose round trip");
            if (Mathf.Abs(sc.x - 1f) > 1e-3f) Warn(id + ": root scale " + sc.x.ToString("0.0000") + " is not 1; the pose round trip is checked below, not assumed");
            // authored NEUTRAL, captured before the round trip below touches anything; LifecycleTeardown restores it (never a re-read of a posed body)
            var trs = go.GetComponentsInChildren<Transform>(true).Where(t => t != root).ToArray();
            n.nTr = trs; n.nPos = trs.Select(t => t.localPosition).ToArray(); n.nRot = trs.Select(t => t.localRotation).ToArray(); n.nScl = trs.Select(t => t.localScale).ToArray();
            n.handler = new HumanPoseHandler(n.animator.avatar, root);
            n.handler.GetHumanPose(ref n.restPose);
            WorldToRootRelative(n.animator, root, ref n.restPose);       // Get is WORLD-normalised, Set is ROOT-RELATIVE: convert once, here, before the pose is stored or used
            n.restM = (float[])n.restPose.muscles.Clone();
            n.restPose.muscles = (float[])n.restM.Clone();
            var hips = n.animator.GetBoneTransform(HumanBodyBones.Hips);
            var p0 = root.InverseTransformPoint(hips.position); var q0 = Quaternion.Inverse(root.rotation) * hips.rotation;
            n.handler.SetHumanPose(ref n.restPose);
            n.roundTripDelta = Vector3.Distance(p0, root.InverseTransformPoint(hips.position));
            float rtAng = Quaternion.Angle(q0, Quaternion.Inverse(root.rotation) * hips.rotation);
            var hp2 = new HumanPose(); n.handler.GetHumanPose(ref hp2); WorldToRootRelative(n.animator, root, ref hp2);        // solved readback of the freshly SET neutral command
            n.restReadback = (float[])hp2.muscles.Clone(); n.restSha = MusclesSha(n.restM);
            if (n.roundTripDelta > 0.01f || rtAng > 1f) throw new Exception(id + ": Get/SetHumanPose round trip moved the hips by " + n.roundTripDelta.ToString("0.0000") + " m / " + rtAng.ToString("0.00") + " deg at root " + root.position.ToString("0.00") + ": pose normalisation is wrong for this root transform");
            n.smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
            // runtime flag on the SCENE instance only (never the prefab asset): recompute bounds every frame so a variant is not frustum-culled by its
            // imported (stale) skinned bounds when the camera is far, as the whole-body Front bookmark is
            foreach (var sm in n.smrs) { n.origOffscreen[sm] = sm.updateWhenOffscreen; sm.updateWhenOffscreen = true; }
            foreach (var s in n.smrs)
            {
                var w = new float[s.sharedMesh != null ? s.sharedMesh.blendShapeCount : 0];
                for (int i = 0; i < w.Length; i++) w[i] = s.GetBlendShapeWeight(i);
                n.authoredBs[s] = w;
            }
            var lu = go.transform.InverseTransformPoint(n.animator.GetBoneTransform(HumanBodyBones.LeftUpperArm).position);
            var ru = go.transform.InverseTransformPoint(n.animator.GetBoneTransform(HumanBodyBones.RightUpperArm).position);
            n.outLocal = new Vector3(lu.x - ru.x, 0, lu.z - ru.z).normalized; n.leftSign = Mathf.Sign(lu.x - ru.x);
            var bb = new Bounds(go.transform.position + Vector3.up, Vector3.zero); bool first = true;
            foreach (var s2 in n.smrs) { if (s2.sharedMesh == null) continue; if (first) { bb = s2.bounds; first = false; } else bb.Encapsulate(s2.bounds); }
            n.avatarHeight = Mathf.Max(1f, bb.size.y); n.avatarCenter = go.transform.InverseTransformPoint(bb.center);
            n.layer = 20 + Mathf.Min(insts.Count, 11); SetLayer(go, n.layer);   // real layers are assigned per VISIBLE tile in LayoutAndCameras (Unity has only 32 layers)
            n.hashedUtc = DateTime.UtcNow.ToString("HH:mm:ss") + "Z";
            return n;
        }

        public static string MusclesSha(float[] m)
        {
            var bytes = new byte[m.Length * 4]; Buffer.BlockCopy(m, 0, bytes, 0, bytes.Length);
            using (var h = System.Security.Cryptography.SHA256.Create()) return BitConverter.ToString(h.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant().Substring(0, 16);
        }

        // GetHumanPose returns the body position/rotation in WORLD space (position normalised by humanScale); SetHumanPose expects them RELATIVE TO THE ROOT
        // (Unity 2022.3 HumanPoseHandler docs). Uniform scale only (MakeInst refuses anything else); the round trip is verified there, not assumed.
        public static void WorldToRootRelative(Animator an, Transform root, ref HumanPose p)
        {
            var inv = Quaternion.Inverse(root.rotation);
            p.bodyPosition = inv * (p.bodyPosition - root.position / an.humanScale);
            p.bodyRotation = inv * p.bodyRotation;
        }

        // the neutral surface every strain ratio is measured against (baked with the instance at rest, before any pose)
        void CaptureBindPose(Inst n)
        {
            foreach (var s in n.smrs)
            {
                if (s.sharedMesh == null) continue;
                var tmp = new Mesh(); s.BakeMesh(tmp); n.bind[s] = tmp.vertices; Destroy(tmp);
            }
            FrameFromBones(n);
        }

        // Whole-body framing from the instance's OWN skeleton at rest: head-to-feet extent (padded for ears / soles), centred on the character root's
        // x/z, so every candidate gets the same relative Front view wherever it stands. (Renderer bounds of imported SkinnedMeshRenderers proved unreliable
        // for freshly instantiated variants; bone positions are what the elbow/hand cameras already trust.)
        void FrameFromBones(Inst n)
        {
            var an = n.animator; var head = an.GetBoneTransform(HumanBodyBones.Head); var lf = an.GetBoneTransform(HumanBodyBones.LeftFoot); var rf = an.GetBoneTransform(HumanBodyBones.RightFoot);
            if (head == null || lf == null || rf == null) return;
            float feet = Mathf.Min(lf.position.y, rf.position.y), ext = head.position.y - feet;
            if (ext < 0.3f) return;
            float bottom = feet - 0.06f * ext, top = head.position.y + 0.25f * ext; var p = n.go.transform.position;
            n.avatarHeight = top - bottom; n.frameY = 0.5f * (bottom + top); n.avatarCenter = n.go.transform.InverseTransformPoint(new Vector3(p.x, 0.5f * (bottom + top), p.z));
        }

        // ------------------------------------------------------------ variants (diagnostic viewer prefabs)
        static string VariantsDir { get { return Path.Combine(Application.dataPath, "AFReview/Variants"); } }
        void PollVariants() { if (Time.unscaledTime < nextScan) return; nextScan = Time.unscaledTime + 2f; ScanVariants(); }

        public string ScanVariants(bool applyDefaults = false)
        {
#if UNITY_EDITOR
            var sb = new StringBuilder();
            if (!Directory.Exists(VariantsDir)) return "no variants folder";
            foreach (var dir in Directory.GetDirectories(VariantsDir).OrderBy(d => d))
            {
                var name = Path.GetFileName(dir);
                if (insts.Any(i => i.id == name) || IsExcluded(name)) continue;
                var rp = Path.Combine(dir, "receipt.json"); var ip = Path.Combine(dir, "import-result.json");
                if (!File.Exists(rp) || !File.Exists(ip)) continue;
                try
                {
                    var rec = JsonUtility.FromJson<VariantReceipt>(File.ReadAllText(rp)); var imp = JsonUtility.FromJson<ImportResult>(File.ReadAllText(ip));
                    if (rec == null || !rec.diagnostic_only) { sb.Append(name + ": receipt is not diagnostic_only, REFUSED; "); continue; }
                    if (imp == null || !imp.ok) { sb.Append(name + ": import failed (" + (imp != null ? imp.error : "no result") + "); "); continue; }
                    var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(imp.prefab);
                    if (prefab == null) { sb.Append(name + ": prefab missing " + imp.prefab + "; "); continue; }
                    var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab); go.AddComponent<AFReviewTag>().kind = "instance";
                    go.transform.position = new Vector3(2.0f * insts.Count, 0, 0); go.transform.rotation = Quaternion.identity;
                    var label = string.IsNullOrEmpty(rec.label) ? rec.name : rec.label;
                    var n = MakeInst(name, label, go, rec.banner, true, rec, imp);
                    if (rec.gesture_layer != null && !string.IsNullOrEmpty(rec.gesture_layer.controller_asset))
                    {
                        n.controller = AssetDatabase.LoadAssetAtPath<RuntimeAnimatorController>(rec.gesture_layer.controller_asset); n.viaLayer = n.controller != null;
                        n.rows.Add(AFIdentity.MakeRow("Gesture controller (lane source)", rec.gesture_layer.controller != null ? rec.gesture_layer.controller.path : null, rec.gesture_layer.controller != null ? rec.gesture_layer.controller.sha256 : null));
                        n.rows.Add(AFIdentity.MakeRow("Gesture controller (imported copy)", Path.Combine(AFIdentity.ProjectRoot, rec.gesture_layer.controller_asset), rec.gesture_layer.controller != null ? rec.gesture_layer.controller.sha256 : null));
                    }
                    n.fbxSha = rec.fbx != null && !string.IsNullOrEmpty(rec.fbx.sha256) ? rec.fbx.sha256 : imp.fbx_sha256;
                    n.rows.Add(AFIdentity.MakeRow("blend (diagnostic source)", rec.blend != null ? rec.blend.path : null, rec.blend != null ? rec.blend.sha256 : null));
                    if (rec.prepared_blend != null && !string.IsNullOrEmpty(rec.prepared_blend.path))
                        n.rows.Add(AFIdentity.MakeRow("blend (prepared derivative)", rec.prepared_blend.path, rec.prepared_blend.sha256));
                    n.rows.Add(AFIdentity.MakeRow("FBX (diagnostic export)", rec.fbx != null ? rec.fbx.path : null, rec.fbx != null ? rec.fbx.sha256 : null));
                    n.rows.Add(AFIdentity.MakeRow("FBX (imported, review project)", Path.Combine(AFIdentity.ProjectRoot, imp.fbx_asset), rec.fbx != null ? rec.fbx.sha256 : null));
                    n.rows.Add(AFIdentity.MakeRow("prefab (viewer-only)", Path.Combine(AFIdentity.ProjectRoot, imp.prefab), imp.prefab_sha256));
                    float d = 0; for (int i = 0; i < n.restM.Length && i < restM.Length; i++) d = Mathf.Max(d, Mathf.Abs(n.restM[i] - restM[i])); n.restDelta = d;
                    CaptureBindPose(n);
                    if (applyDefaults && BaselineSet.Contains(name) && SelectedCount < MaxVisible) n.visible = true;
                    insts.Add(n);
                    sb.Append(name + ": loaded; ");
                    statusMsg = "Loaded diagnostic candidate '" + label + "' (UNAPPROVED, viewer-only).";
                }
                catch (Exception e) { sb.Append(name + ": " + e.Message + "; "); Debug.LogError("[AFReview] variant " + name + ": " + e); }
            }
            return sb.ToString();
#else
            return "variants need the Unity Editor";
#endif
        }

        // ------------------------------------------------------------ text for banners
        public string InstText(Inst n)
        {
            var sb = new StringBuilder("  <b>" + n.label + "</b>   ");
            sb.Append(n.diagnostic ? "<color=#FF9A9A><b>" + n.statement + "</b></color>" + (n.receipt != null && !string.IsNullOrEmpty(n.receipt.note) ? "  <color=#FFD84D>" + n.receipt.note + "</color>" : "") : "<color=#FFD84D>" + n.statement + "</color>");
            sb.Append("\n  ");
            foreach (var row in n.rows)
                sb.Append(row.label).Append(' ').Append(AFIdentity.Short(row.live)).Append("... ").Append(row.Match ? "<color=#5CFF7A>MATCH</color>" : (row.exists ? "<color=#FF5050>MISMATCH</color>" : "<color=#FF5050>MISSING</color>")).Append("   ");
            sb.Append("\n  <color=#FFB84D>drive: " + DriveText(n) + "</color>");
            if (!string.IsNullOrEmpty(camNote) && n.visible) sb.Append("\n  camera: " + cams[camIndex].name + " - " + camNote);
            sb.Append("\n  frame: height " + n.avatarHeight.ToString("0.00") + " m, centre y " + n.frameY.ToString("0.00") + ", hips x " + n.animator.GetBoneTransform(HumanBodyBones.Hips).position.x.ToString("0.00") + " (root x " + n.go.transform.position.x.ToString("0.0") + ")");
            sb.Append("\n  view: " + ModeNames[n.mode] + (n.texOff ? " | texture OFF" : "") + (n.bump != 0 ? " | " + BumpNames[n.bump] : "") + (n.bsOff ? " | blendshapes OFF" : "") + (n.wire ? " | wireframe" : "")
                      + (n.mode == 7 ? " | bone " + n.weightBone : "") + (n.diagnostic ? "   | rest-muscle delta vs current " + n.restDelta.ToString("0.0000") : "") + "   | " + n.smrs.Length + " original SkinnedMeshRenderers");
            return sb.ToString();
        }

        // ------------------------------------------------------------ layout, cameras, view state
        void ComputeTiles()
        {
            tiles.Clear();
            EnforceSelectionCap();
            var vis = insts.Where(i => i.visible).ToList(); if (vis.Count == 0) { insts[0].visible = true; vis.Add(insts[0]); }
            float sc = PanelScale; float availW = Screen.width - (showUI && panelOpen ? 392 * sc : 0); float top = showUI ? 26 * sc : 0; float bottom = showUI ? 92 * sc : 0;
            int n = vis.Count; int cols = n <= 3 ? n : 2; int rows = (n + cols - 1) / cols;
            float areaH = Screen.height - top - bottom; float tw = availW / cols, th = areaH / rows; float bh = showUI ? 58 * sc : 0;
            for (int k = 0; k < n; k++)
            {
                int col = k % cols, row = k / cols; float x = col * tw, yTop = top + row * th;
                tiles.Add(new Tile { inst = vis[k], bannerH = bh / sc, gui = new Rect(x / sc, yTop / sc, tw / sc, th / sc),
                                     pix = new Rect(x, Screen.height - (yTop + th), tw, th - bh) });
            }
        }

        void EnsureCam(Inst n)
        {
            if (n.cam == null)
            {
                var g = new GameObject("AFViewCam_" + n.id); g.AddComponent<AFReviewTag>().kind = "camera"; var c = g.AddComponent<Camera>(); c.CopyFrom(cam); c.tag = "Untagged"; n.cam = c;
            }
            n.cam.cullingMask = 1 | (1 << n.layer); n.cam.nearClipPlane = 0.01f; n.cam.clearFlags = CameraClearFlags.SolidColor; n.cam.backgroundColor = cam.backgroundColor;
        }
        void LayoutAndCameras()
        {
            if (viewShader == null) viewShader = Shader.Find("AFReview/Views");
            ComputeTiles();
            foreach (var n in insts)
            {
                bool vis = tiles.Any(t => t.inst == n);
                if (n.go.activeSelf != vis) n.go.SetActive(vis);
                if (n.cam != null) n.cam.enabled = vis;
            }
            UpdateClearance(false);
            for (int k = 0; k < tiles.Count; k++) { var tn = tiles[k].inst; if (tn.layer != 20 + k) { tn.layer = 20 + k; SetLayer(tn.go, tn.layer); } }   // unique culling layer per drawn candidate: nobody else's body leaks into a view
            foreach (var t in tiles)
            {
                var n = t.inst; EnsureCam(n); n.cam.enabled = true; n.cam.pixelRect = t.pix;
                ApplyViewState(n);
                PlaceCameraFor(n, false);
            }
        }

        void ApplyToggles()
        {
            foreach (var n in insts)
            {
                if (!n.go.activeSelf) continue;
                if (n.bsOff) { foreach (var s in n.smrs) { int c = s.sharedMesh != null ? s.sharedMesh.blendShapeCount : 0; for (int i = 0; i < c; i++) s.SetBlendShapeWeight(i, 0f); } n.status = "bs-off"; }
                else if (n.status == "bs-off") { ResetBlendshapes(n); n.status = ""; }
            }
        }

        // the per-instance view state: replacement shader on its camera + a MaterialPropertyBlock per renderer
        void ApplyViewState(Inst n)
        {
            var color = (n.mode == 4 || n.mode == 7 || n.mode == 8) ? new Color(1, 1, 1, 1) : new Color(0, 0, 0, 1);
            bool changed = n.appliedMode != n.mode || n.appliedTexOff != n.texOff || n.appliedWire != n.wire || n.appliedBump != n.bump;
            if (!changed) return;
            n.appliedMode = n.mode; n.appliedTexOff = n.texOff; n.appliedWire = n.wire; n.appliedBump = n.bump;
            if ((n.mode == 0 && !n.wire) || viewShader == null) n.cam.ResetReplacementShader(); else n.cam.SetReplacementShader(viewShader, "");
            if (n.mode == 7) { n.weightBoneLoaded = null; }
            if (neutralMG == null) { neutralMG = new Texture2D(1, 1, TextureFormat.RGBA32, false, true); neutralMG.SetPixel(0, 0, new Color(0, 0, 0, 0.35f)); neutralMG.Apply(); }
            if (flatN == null) { flatN = new Texture2D(1, 1, TextureFormat.RGBA32, false, true); flatN.SetPixel(0, 0, new Color(0.5f, 0.5f, 1f, 1f)); flatN.Apply(); }   // alpha MUST be 1: Unity's UnpackNormal (DXT5nm path) multiplies x by alpha; the earlier 0.5 tilted every texture-OFF normal
            foreach (var s in n.smrs)
            {
                // A property block set for ONE material slot (ApplyBump: bump OFF / decoded / tint) overrides the renderer-wide block, so it must be cleared
                // on EVERY transition: otherwise Flat/Smooth/other modes keep the previous slot's overrides and still look textured while the mode says Flat.
                // Only the runtime property blocks are touched; materials, textures and assets are never written.
                ClearSlotBlocks(s);
                if (n.mode == 0 && !n.texOff && !n.wire) { s.SetPropertyBlock(null); ApplyBump(n, s); continue; }
                var mpb = new MaterialPropertyBlock();
                mpb.SetColor("_AFWireColor", color); mpb.SetFloat("_AFWire", n.wire ? 1f : 0f);
                mpb.SetFloat("_AFMode", n.mode > 0 ? n.mode - 1 : 8);   // Lit + wireframe = albedo x shading (the Standard shader cannot draw edges)
                if (n.mode == 0 && n.texOff)
                {
                    mpb.SetTexture("_MainTex", Texture2D.whiteTexture); mpb.SetTexture("_MetallicGlossMap", neutralMG);
                    mpb.SetTexture("_BumpMap", flatN); mpb.SetTexture("_OcclusionMap", Texture2D.whiteTexture);
                }
                if (n.mode > 0)
                {
                    if (n.mode >= 7)
                    {
                        var tx = VTex(n, s); if (tx != null) { mpb.SetTexture("_AFV", tx); mpb.SetFloat("_AFVW", tx.width); }
                        mpb.SetVector("_AFVRange", new Vector4(0, 1, 0, 0));
                    }
                }
                s.SetPropertyBlock(mpb);
            }
        }

        // clear the per-material-slot property blocks of a renderer (the renderer-wide block is separate)
        static void ClearSlotBlocks(SkinnedMeshRenderer s)
        {
            int slots = s.sharedMaterials.Length;
            for (int i = 0; i < slots; i++) s.SetPropertyBlock(null, i);
        }

        // ------------------------------------------------------------ BUMP (_BumpMap) view modes: runtime only, per material slot
        // 0 = as imported (whatever the importer made of the file: the shipped state), 1 = bump OFF (flat normal (0.5,0.5,1), alpha 1),
        // 2 = PROPER normal-map decode: a runtime copy of the source PNG read from disk into a LINEAR RGBA32 texture (no sRGB decode; raw
        //     r,g,b = tangent-space x,y,z * 0.5 + 0.5), which is what TextureImporterType.NormalMap does on import (sRGB off) apart from
        //     compression; the Standard shader then unpacks xy = rg*2-1 (alpha = 1) and rebuilds z = sqrt(1 - |xy|^2),
        // 3 = as 2 with the GREEN channel inverted (255 - g): the DirectX (Y-) reading of the same file, a DIAGNOSTIC for the Y convention.
        // Nothing is written to disk: textures are created in memory, materials/importers/meta are never touched.
        public static readonly string[] BumpNames = { "bump as imported", "bump OFF (flat)", "bump decoded as normal map (linear, Y+)", "bump decoded, Y flipped (diagnostic)", "material slots tinted (diagnostic: slot0 red, slot1 green, slot2 blue)", "decoded slot 0 only, other slots flat (diagnostic)" };
        public static int BumpIndex(string name)
        {
            if (string.IsNullOrEmpty(name)) return 0; var l = name.ToLowerInvariant();
            if (l.Contains("tint") || l == "4") return 4; if (l.Contains("slot0") || l == "5") return 5; if (l.Contains("flip") || l == "3") return 3; if (l.Contains("proper") || l.Contains("decod") || l == "2") return 2;
            if (l.Contains("off") || l == "1") return 1; return 0;
        }
        readonly Dictionary<string, Texture2D> bumpCache = new Dictionary<string, Texture2D>();
        Texture2D BumpCopy(Texture src, int kind)
        {
#if UNITY_EDITOR
            var path = AssetDatabase.GetAssetPath(src); if (string.IsNullOrEmpty(path)) return null;
            var key = path + "#" + kind; Texture2D t; if (bumpCache.TryGetValue(key, out t)) return t;
            var full = Path.Combine(AFIdentity.ProjectRoot, path);
            t = new Texture2D(2, 2, TextureFormat.RGBA32, true, true); t.name = "AFReview_bump_" + kind + "_" + Path.GetFileName(path);
            t.LoadImage(File.ReadAllBytes(full), false);
            if (kind == 3) { var px = t.GetPixels32(); for (int i = 0; i < px.Length; i++) px[i].g = (byte)(255 - px[i].g); t.SetPixels32(px); t.Apply(true, false); }
            t.wrapMode = src.wrapMode; t.filterMode = FilterMode.Trilinear; t.anisoLevel = Mathf.Max(4, src.anisoLevel);
            bumpCache[key] = t; return t;
#else
            return null;
#endif
        }
        void ApplyBump(Inst n, SkinnedMeshRenderer s)
        {
            var mats = s.sharedMaterials;
            for (int i = 0; i < mats.Length; i++)
            {
                s.SetPropertyBlock(null, i);
                var m = mats[i]; if (n.bump == 0 || m == null) continue;
                if (n.bump == 4)
                {
                    var tb = new MaterialPropertyBlock(); s.GetPropertyBlock(tb, i);
                    tb.SetColor("_Color", i % 3 == 0 ? new Color(1f, 0.15f, 0.15f) : i % 3 == 1 ? new Color(0.15f, 1f, 0.15f) : new Color(0.2f, 0.3f, 1f)); s.SetPropertyBlock(tb, i); continue;
                }
                if (!m.HasProperty("_BumpMap")) continue;
                var src = m.GetTexture("_BumpMap"); if (src == null) continue;
                Texture tex = (n.bump == 1 || (n.bump == 5 && i != 0)) ? (Texture)flatN : BumpCopy(src, n.bump == 5 ? 2 : n.bump); if (tex == null) continue;
                var b = new MaterialPropertyBlock(); s.GetPropertyBlock(b, i); b.SetTexture("_BumpMap", tex); s.SetPropertyBlock(b, i);
            }
        }

        public string BumpReport(Inst n)
        {
            var sb = new StringBuilder();
            sb.Append("colorSpace=" + QualitySettings.activeColorSpace + " ");
            foreach (var s in n.smrs)
            {
                var mats = s.sharedMaterials;
                for (int i = 0; i < mats.Length; i++)
                {
                    var m = mats[i]; if (m == null) continue;
                    sb.Append("[" + s.name + "#" + i + " " + m.name + " shader=" + (m.shader != null ? m.shader.name : "null") + " bumpProp=" + m.HasProperty("_BumpMap"));
                    var t = m.HasProperty("_BumpMap") ? m.GetTexture("_BumpMap") : null;
                    if (t != null)
                    {
                        sb.Append(" tex=" + t.name + " scale=" + (m.HasProperty("_BumpScale") ? m.GetFloat("_BumpScale").ToString("0.###") : "n/a") + " _NORMALMAP=" + m.IsKeywordEnabled("_NORMALMAP") + " fmt=" + t.graphicsFormat);
#if UNITY_EDITOR
                        var p = AssetDatabase.GetAssetPath(t); var imp = AssetImporter.GetAtPath(p) as TextureImporter;
                        if (imp != null) sb.Append(" asset=" + p + " importer.textureType=" + imp.textureType + " sRGB=" + imp.sRGBTexture + " isReadable=" + imp.isReadable + " compression=" + imp.textureCompression);
#endif
                    }
                    sb.Append("] ");
                }
            }
            return sb.ToString();
        }

        // ------------------------------------------------------------ per-vertex data for weight/strain heat
        Texture2D VTex(Inst n, SkinnedMeshRenderer s)
        {
            if (s.sharedMesh == null) return null;
            Texture2D t; if (n.vtex.TryGetValue(s, out t)) return t;
            int nv = s.sharedMesh.vertexCount; int w = Mathf.CeilToInt(Mathf.Sqrt(nv));
            t = new Texture2D(w, w, TextureFormat.RFloat, false, true) { filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
            n.vtex[s] = t; n.vbuf[s] = new float[w * w];
            return t;
        }
        void Upload(Inst n, SkinnedMeshRenderer s) { var t = VTex(n, s); t.SetPixelData(n.vbuf[s], 0); t.Apply(false); }

        Transform FindBone(Inst n, string name)
        {
            HumanBodyBones hb; if (Enum.TryParse(name, out hb) && hb != HumanBodyBones.LastBone) { var t = n.animator.GetBoneTransform(hb); if (t != null) return t; }
            return n.go.GetComponentsInChildren<Transform>(true).FirstOrDefault(x => x.name == name);
        }

        void ComputeWeights(Inst n)
        {
            var bone = FindBone(n, n.weightBone); n.weightBoneLoaded = n.weightBone;
            foreach (var s in n.smrs)
            {
                if (s.sharedMesh == null) continue;
                VTex(n, s); var buf = n.vbuf[s]; Array.Clear(buf, 0, buf.Length);
                var bones = s.bones; var set = new HashSet<int>(); for (int i = 0; i < bones.Length; i++) if (bone != null && bones[i] == bone) set.Add(i);
                var bw = s.sharedMesh.boneWeights;
                if (set.Count > 0 && bw.Length == s.sharedMesh.vertexCount)
                    for (int v = 0; v < bw.Length; v++)
                    {
                        float sum = 0; var b = bw[v];
                        if (set.Contains(b.boneIndex0)) sum += b.weight0; if (set.Contains(b.boneIndex1)) sum += b.weight1;
                        if (set.Contains(b.boneIndex2)) sum += b.weight2; if (set.Contains(b.boneIndex3)) sum += b.weight3;
                        buf[v] = sum;
                    }
                Upload(n, s);
            }
        }

        // The default long hash is (int)k ^ (int)(k >> 32) = lo ^ hi: for the small, adjacent vertex indices of a mesh that folds hundreds of thousands of distinct
        // edges onto a few thousand hash codes (near-quadratic chains). This is a 64-bit finaliser (murmur3 fmix64); equality is unchanged, so the edge SET and its
        // first-seen ORDER are identical. Mirrored bit-for-bit by tests/unit/limbs/test_review_integrity.py (constants asserted against this source).
        sealed class EdgeKeyComparer : IEqualityComparer<long>
        {
            public static readonly EdgeKeyComparer Instance = new EdgeKeyComparer();
            public bool Equals(long x, long y) { return x == y; }
            public int GetHashCode(long k)
            {
                ulong x = (ulong)k; x ^= x >> 33; x *= 0xff51afd7ed558ccdUL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53UL; x ^= x >> 33; return (int)x;
            }
        }

        void BuildEdges(Inst n, SkinnedMeshRenderer s)
        {
            var tris = s.sharedMesh.triangles; var seen = new HashSet<long>(EdgeKeyComparer.Instance); var a = new List<int>(tris.Length / 2); var b = new List<int>(tris.Length / 2);
            for (int i = 0; i < tris.Length; i += 3)
                for (int k = 0; k < 3; k++)
                {
                    int p = tris[i + k], q = tris[i + (k + 1) % 3]; int lo = Mathf.Min(p, q), hi = Mathf.Max(p, q); long key = ((long)lo << 32) | (uint)hi;
                    if (seen.Add(key)) { a.Add(lo); b.Add(hi); }
                }
            var bv = n.bind[s]; var len = new float[a.Count];
            for (int i = 0; i < a.Count; i++) len[i] = Mathf.Max(1e-7f, (bv[a[i]] - bv[b[i]]).magnitude);
            n.edgeA[s] = a.ToArray(); n.edgeB[s] = b.ToArray(); n.edgeLen[s] = len;
        }

        Mesh bakeTmp; List<Vector3> bakeVerts = new List<Vector3>();
        float[] strainSum = new float[0]; int[] strainCnt = new int[0];
        void ComputeStrain(Inst n)
        {
            if (bakeTmp == null) bakeTmp = new Mesh();
            foreach (var s in n.smrs)
            {
                if (s.sharedMesh == null || !n.bind.ContainsKey(s)) continue;
                if (!n.edgeA.ContainsKey(s)) BuildEdges(n, s);
                s.BakeMesh(bakeTmp); bakeTmp.GetVertices(bakeVerts);
                int nv = bakeVerts.Count; if (strainSum.Length < nv) { strainSum = new float[nv]; strainCnt = new int[nv]; }
                Array.Clear(strainSum, 0, nv); Array.Clear(strainCnt, 0, nv);
                var ea = n.edgeA[s]; var eb = n.edgeB[s]; var el = n.edgeLen[s];
                for (int i = 0; i < ea.Length; i++)
                {
                    float r = (bakeVerts[ea[i]] - bakeVerts[eb[i]]).magnitude / el[i];
                    strainSum[ea[i]] += r; strainSum[eb[i]] += r; strainCnt[ea[i]]++; strainCnt[eb[i]]++;
                }
                VTex(n, s); var buf = n.vbuf[s];
                for (int v = 0; v < nv; v++) { float avg = strainCnt[v] > 0 ? strainSum[v] / strainCnt[v] : 1f; buf[v] = Mathf.Clamp(Mathf.Log(Mathf.Max(avg, 1e-4f), 2f) / 0.585f, -1f, 1f); }
                Upload(n, s);
            }
        }

        void UpdateViewData()
        {
            foreach (var n in insts)
            {
                if (!n.go.activeSelf) continue;
                if (n.mode == 7 && n.weightBoneLoaded != n.weightBone) ComputeWeights(n);
                if (n.mode == 8) ComputeStrain(n);
            }
        }

        // re-hash every identity file from disk NOW (button / `rehash` op); rows are also hashed when an instance loads
        public void RehashAll() { foreach (var n in insts) n.Rehash(); }

        // a signature of the Humanoid description an instance was built with (bone mapping, every limit, twist, stretch):
        // equal signatures = same skeleton mapping and muscle ranges. Editor only (Avatar.humanDescription).
        public string HumanSig(Inst n)
        {
#if UNITY_EDITOR
            var hd = n.animator.avatar.humanDescription; var sb = new StringBuilder();
            foreach (var b in hd.human.OrderBy(x => x.humanName)) sb.Append(b.humanName + "|" + b.boneName + "|" + b.limit.useDefaultValues + "|" + b.limit.min.ToString("R") + "|" + b.limit.max.ToString("R") + "|" + b.limit.center.ToString("R") + "|" + b.limit.axisLength.ToString("R") + ";");
            sb.Append("tw " + hd.upperArmTwist.ToString("R") + " " + hd.lowerArmTwist.ToString("R") + " " + hd.upperLegTwist.ToString("R") + " " + hd.lowerLegTwist.ToString("R") + " st " + hd.armStretch.ToString("R") + " " + hd.legStretch.ToString("R") + " fs " + hd.feetSpacing.ToString("R"));
            using (var h = System.Security.Cryptography.SHA256.Create())
                return hd.human.Length + " bones, " + hd.skeleton.Length + " skeleton, sig " + BitConverter.ToString(h.ComputeHash(Encoding.UTF8.GetBytes(sb.ToString()))).Replace("-", "").ToLowerInvariant().Substring(0, 12);
#else
            return "editor only";
#endif
        }

        // ------------------------------------------------------------ setters (panel + commands)
        public void SetModeAll(int m) { foreach (var n in insts) n.mode = m; }
        IEnumerable<Inst> ViewTargets() { if (viewAll) return insts; return new[] { Focus }; }

        // ------------------------------------------------------------ IMGUI: banners per viewport, candidates + view panel
        void DrawTileBanners()
        {
            Styles();
            foreach (var t in tiles)
            {
                var n = t.inst; var r = new Rect(t.gui.x, t.gui.y, t.gui.width, t.bannerH);
                Fill(r, n.diagnostic ? new Color(0.32f, 0.05f, 0.05f, 0.95f) : new Color(0.07f, 0.07f, 0.11f, 0.95f));
                GUI.Label(r, InstText(n), sSmall);
                Fill(new Rect(t.gui.x, t.gui.yMax - 2, t.gui.width, 2), n.diagnostic ? new Color(0.9f, 0.2f, 0.2f) : new Color(0.9f, 0.8f, 0.3f));
            }
        }

        void DrawCandidatesPanel()
        {
            GUILayout.Label("CANDIDATES - side by side, same muscle drive, original SkinnedMeshRenderers  (shown " + SelectedCount + " of max " + MaxVisible + "; " + insts.Count + " loaded)", sHead);
            for (int i = 0; i < insts.Count; i++)
            {
                var n = insts[i];
                GUILayout.BeginHorizontal();
                var v = GUILayout.Toggle(n.visible, (n.diagnostic ? "[DIAGNOSTIC] " : "") + n.label, sBtn);
                if (v != n.visible) TryToggleVisible(n, v);
                if (GUILayout.Toggle(focusIdx == i, "focus", sBtn, GUILayout.Width(56)) && focusIdx != i) statusMsg = FocusCandidate(n.id);
                GUILayout.EndHorizontal();
                GUILayout.Label((n.AllMatch ? "<color=#5CFF7A>identity MATCH</color>" : "<color=#FF5050>identity MISMATCH</color>") + (n.diagnostic ? "  <color=#FF9A9A>UNAPPROVED DIAGNOSTIC - not buildable / not testable / not publishable</color>" : "  <color=#FFD84D>" + n.statement + "</color>"), sSmall);
            }
            foreach (var n in insts.Where(x => x.controller != null))
            {
                bool vl = GUILayout.Toggle(n.viaLayer, n.label + ": play FIST via the Gesture LAYER (Animator + " + n.controller.name + ") instead of muscle values", sBtn);
                if (vl != n.viaLayer) n.viaLayer = vl;
            }
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("rescan variants", sBtn)) statusMsg = ScanVariants();
            if (GUILayout.Button("re-hash identity now", sBtn)) { RehashAll(); statusMsg = "identity re-hashed from disk"; }
            GUILayout.Label(insts.Count(x => x.diagnostic) == 0 ? "no diagnostic variants yet: python builds/_work/arm-v4-lanes/unity-review/add_variant.py --name X --blend B --fbx F" : "", sSmall);
            GUILayout.EndHorizontal();
            GUILayout.Space(3);
            GUILayout.Label("VIEW MODE (per candidate; shading vs geometry) - changes nothing on disk", sHead);
            viewAll = GUILayout.Toggle(viewAll, "apply to ALL visible candidates (off = focus only: " + Focus.label + ")", sBtn);
            int cur0 = Focus.mode;
            for (int i = 0; i < ModeNames.Length; i += 3)
            {
                GUILayout.BeginHorizontal();
                for (int k = i; k < Mathf.Min(i + 3, ModeNames.Length); k++)
                {
                    var old = GUI.backgroundColor; if (k == cur0) GUI.backgroundColor = new Color(0.5f, 0.9f, 0.5f);
                    if (GUILayout.Button(ModeNames[k], sBtn)) foreach (var n in ViewTargets()) n.mode = k;
                    GUI.backgroundColor = old;
                }
                GUILayout.EndHorizontal();
            }
            GUILayout.Label("BUMP (_BumpMap) under Lit - runtime copies only: imported / off / decoded as normal map / decoded Y-flipped (diagnostic)", sSmall);
            GUILayout.BeginHorizontal();
            for (int k = 0; k < BumpNames.Length; k++)
            {
                var old = GUI.backgroundColor; if (k == Focus.bump) GUI.backgroundColor = new Color(0.5f, 0.9f, 0.5f);
                if (GUILayout.Button(BumpNames[k], sBtn)) foreach (var n in ViewTargets()) n.bump = k;
                GUI.backgroundColor = old;
            }
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            var f = Focus;
            bool to = GUILayout.Toggle(f.texOff, "texture OFF (lit)", sBtn); if (to != f.texOff) foreach (var n in ViewTargets()) n.texOff = to;
            bool bo = GUILayout.Toggle(f.bsOff, "blendshapes OFF", sBtn); if (bo != f.bsOff) foreach (var n in ViewTargets()) n.bsOff = bo;
            bool wf = GUILayout.Toggle(f.wire, "wireframe overlay", sBtn); if (wf != f.wire) foreach (var n in ViewTargets()) n.wire = wf;
            GUILayout.EndHorizontal();
            if (f.mode == 7)
            {
                GUILayout.Label("weight heat bone (from the mesh's own bone weights): <b>" + f.weightBone + "</b>", sSmall);
                Grid(WeightBones, b => { foreach (var n in ViewTargets()) n.weightBone = b; }, 4);
                GUILayout.BeginHorizontal(); GUILayout.Label("bone name", sSmall, GUILayout.Width(64)); weightFilter = GUILayout.TextField(weightFilter); GUILayout.EndHorizontal();
                if (weightFilter.Length > 1)
                {
                    var hits = f.go.GetComponentsInChildren<Transform>(true).Select(t => t.name).Distinct().Where(nm => nm.IndexOf(weightFilter, StringComparison.OrdinalIgnoreCase) >= 0).Take(12);
                    Grid(hits, b => { foreach (var n in ViewTargets()) n.weightBone = b; }, 3);
                }
            }
            if (f.mode == 8) GUILayout.Label("strain: mean ratio of posed to neutral edge length at each vertex; blue = compressed, grey = unchanged, red = stretched (full colour at 1.5x / 0.67x).", sSmall);
            if (f.mode == 5) GUILayout.Label("UV checker: 16x16 squares across UV 0-1, orange = tile borders. Flat/Smooth clay ignore textures and materials.", sSmall);
            GUILayout.Label("Wireframe is drawn on top of the current mode by the view shader (geometry-shader barycentrics; under Lit it switches to albedo x shading, because the Standard shader cannot draw edges). Modes use replacement shaders + MaterialPropertyBlocks at runtime; meshes, prefabs and materials on disk are untouched.", sSmall);
        }
    }
}
