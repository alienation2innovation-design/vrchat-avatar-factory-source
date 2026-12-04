// AF Review -- interactive inspection of ASSEMBLED and DIAGNOSTIC avatar prefabs (the original SkinnedMeshRenderers, no re-bake).
// EDITOR POSE PLAYBACK: Humanoid muscle poses applied with HumanPoseHandler in Play Mode. NOT VRChat IK, NOT the VRChat client.
//
// Several candidates can be shown at once: Inst 0 is the assembled current candidate; further instances are DIAGNOSTIC
// viewer prefabs (Assets/AFReview/Variants/<name>/, see AFReviewDiagnostic.cs) -- UNAPPROVED, never buildable/testable/publishable.
// All instances get the SAME muscle array every frame. Files: AFReviewRig.cs (this), AFReviewViews.cs (instances, view
// modes, layout), AFReviewCommands.cs (command channel + capture).
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace AFReview
{
    [Serializable] public class MV { public string muscle; public float value; }
    [Serializable] public class GestureEntry { public int id; public string name; public string side; public string state; public List<MV> muscles = new List<MV>(); }
    [Serializable] public class GestureTable
    {
        public string source; public string controller; public string controller_sha256;
        public List<GestureEntry> gestures = new List<GestureEntry>();
        public List<MV> tpose = new List<MV>();
        public string tpose_clip; public string tpose_sha256;
    }
    [Serializable] public class IdentityData
    {
        public string lineage, statement, blend_path, blend_sha256, fbx_export_path, imported_fbx, fbx_sha256, prefab, prefab_sha256, baseline, expected_source;
    }
    [Serializable] public class DefectDef
    {
        public string id, title, status, description, evidence, pose, side, camera; public int gl = -1, gr = -1;
    }
    [Serializable] public class DefectTable { public List<DefectDef> defects = new List<DefectDef>(); }
    [Serializable] public class ReproDef
    {
        public string id, title, description, pose, side, camera, view, evidence; public int gl = -1, gr = -1; public float gw = 1f;
    }
    [Serializable] public class ReproTable { public List<ReproDef> repros = new List<ReproDef>(); }
    [Serializable] public class HashRef { public string path, sha256; }
    [Serializable] public class GestureLayerRef { public string controller_asset, note; public HashRef controller; }
    // Assets/AFReview/Variants/<name>/receipt.json  (written by factory.limbs.armdiagnostic; diagnostic_only is always true)
    [Serializable] public class VariantReceipt
    {
        public string schema, name, label, banner, purpose, created_utc, imported_fbx, variant_root, grants; public bool diagnostic_only;
        public HashRef blend, fbx; public HashRef prepared_blend; public GestureLayerRef gesture_layer; public string note; public string[] normal_map_textures; public string normal_map_policy, normal_map_reason;
    }
    // Assets/AFReview/Variants/<name>/import-result.json  (written by AFReviewDiagnostic.cs)
    [Serializable] public class ImportResult
    {
        public string schema, name, error, prefab, prefab_sha256, fbx_asset, fbx_sha256, avatar_asset, finished_utc, humanoid_reference_mode, normal_map_policy; public bool ok; public int mapped_bones;
        public string[] normal_map_textures, normal_map_skipped;   // what the importer corrected (every texture bound as _BumpMap inside the variant folder) / left alone, and why
    }

    // ------------------------------------------------------------------ identity (re-hashed live, never typed)
    public static class AFIdentity
    {
        public class Row { public string label, path, expected, live; public bool exists; public bool Match { get { return exists && live == expected; } } }
        public static List<Row> Rows = new List<Row>();
        public static IdentityData Data;
        public static bool AllMatch { get { return Rows.Count > 0 && Rows.All(r => r.Match); } }
        public static string RepoRoot { get { return Path.GetFullPath(Path.Combine(Application.dataPath, "../../../..")); } }
        public static string ProjectRoot { get { return Path.GetFullPath(Path.Combine(Application.dataPath, "..")); } }

        public static string Sha(string full)
        {
            try
            {
                if (!File.Exists(full)) return null;
                using (var s = File.OpenRead(full)) using (var h = SHA256.Create())
                    return BitConverter.ToString(h.ComputeHash(s)).Replace("-", "").ToLowerInvariant();
            }
            catch (Exception e) { Debug.LogWarning("[AFReview] could not hash " + full + ": " + e.Message); return null; }
        }

        public static void Compute(TextAsset identityJson)
        {
            Data = identityJson != null ? JsonUtility.FromJson<IdentityData>(identityJson.text) : new IdentityData();
            Rows.Clear();
            Rows.Add(MakeRow("blend (candidate)", Path.Combine(RepoRoot, Data.blend_path), Data.blend_sha256));
            Rows.Add(MakeRow("FBX (factory export)", Path.Combine(RepoRoot, Data.fbx_export_path), Data.fbx_sha256));
            Rows.Add(MakeRow("FBX (imported in this project)", Path.Combine(ProjectRoot, Data.imported_fbx), Data.fbx_sha256));
            Rows.Add(MakeRow("prefab (assembled)", Path.Combine(ProjectRoot, Data.prefab), Data.prefab_sha256));
        }
        public static Row MakeRow(string label, string path, string expected)
        {
            var r = new Row { label = label, path = path, expected = expected, exists = !string.IsNullOrEmpty(path) && File.Exists(path) };
            r.live = r.exists ? Sha(path) : null;
            return r;
        }
        public static string Short(string s) { return string.IsNullOrEmpty(s) ? "n/a" : s.Substring(0, Math.Min(12, s.Length)); }
        public static string OneLine()
        {
            if (Data == null) return "identity not computed";
            var sb = new StringBuilder();
            sb.Append(Data.lineage).Append("  |  ");
            foreach (var r in Rows)
                sb.Append(r.label).Append(' ').Append(Short(r.live)).Append("... ").Append(r.Match ? "MATCH" : (r.exists ? "MISMATCH" : "MISSING")).Append("  |  ");
            sb.Append(Data.statement);
            return sb.ToString();
        }
    }

    // ------------------------------------------------------------------ one displayed candidate
    public class Inst
    {
        public string id, label, statement; public bool diagnostic; public VariantReceipt receipt; public ImportResult import;
        public GameObject go; public Animator animator; public HumanPoseHandler handler; public HumanPose restPose; public float[] restM;
        public SkinnedMeshRenderer[] smrs; public Dictionary<SkinnedMeshRenderer, float[]> authoredBs = new Dictionary<SkinnedMeshRenderer, float[]>();
        public List<AFIdentity.Row> rows = new List<AFIdentity.Row>();
        public int layer; public Camera cam; public bool visible;      // hidden until selected: only an explicit selection (<= AFReviewRig.MaxVisible) is ever drawn
        // the authored NEUTRAL local transforms of every descendant, captured BEFORE any pose is applied and restored at teardown, so a reload can never re-capture a held pose as neutral
        public Transform[] nTr; public Vector3[] nPos, nScl; public Quaternion[] nRot; public float roundTripDelta; public string fbxSha;
        // restM = the DESIRED authored neutral command (read once from the authored neutral transforms, never rewritten; restSha proves it). restReadback = what the
        // Humanoid solver reads back right after that command is freshly SET (a solved value, not equal to the command: limits/twist). Neutral health compares
        // readback to readback; the desired command is compared across reloads separately, so a recaptured held pose shows up in BOTH.
        public float[] restReadback; public string restSha;
        public int mode, bump, appliedBump; public bool texOff, bsOff, wire; public string weightBone = "LeftLowerArm";
        public Vector3 avatarCenter = Vector3.up, outLocal = Vector3.right; public float avatarHeight = 2f, leftSign = 1f, restDelta, frameY = 1f;
        public Vector3 camPos, camLook; public bool camInit;
        public bool AllMatch { get { return rows.Count > 0 && rows.All(r => r.Match); } }
        public void Rehash() { foreach (var r in rows) { r.exists = !string.IsNullOrEmpty(r.path) && System.IO.File.Exists(r.path); r.live = r.exists ? AFIdentity.Sha(r.path) : null; } hashedUtc = DateTime.UtcNow.ToString("HH:mm:ss") + "Z"; }
        // view-mode data
        public Dictionary<SkinnedMeshRenderer, Texture2D> vtex = new Dictionary<SkinnedMeshRenderer, Texture2D>();
        public Dictionary<SkinnedMeshRenderer, float[]> vbuf = new Dictionary<SkinnedMeshRenderer, float[]>();
        public Dictionary<SkinnedMeshRenderer, Vector3[]> bind = new Dictionary<SkinnedMeshRenderer, Vector3[]>();
        public Dictionary<SkinnedMeshRenderer, int[]> edgeA = new Dictionary<SkinnedMeshRenderer, int[]>(), edgeB = new Dictionary<SkinnedMeshRenderer, int[]>();
        public Dictionary<SkinnedMeshRenderer, float[]> edgeLen = new Dictionary<SkinnedMeshRenderer, float[]>();
        public RuntimeAnimatorController controller; public bool viaLayer; public string layerNote = ""; public HashSet<string> paramNames = new HashSet<string>();
        public Dictionary<SkinnedMeshRenderer, bool> origOffscreen = new Dictionary<SkinnedMeshRenderer, bool>();
        public string hashedUtc = ""; public string weightBoneLoaded; public int appliedMode = -99; public bool appliedTexOff, appliedWire; public string status = "";
    }

    // runtime-created scene objects (variant instances, view cameras) carry this so a reload can sweep stale ones
    public class AFReviewTag : MonoBehaviour { public string kind, id; }

    // ------------------------------------------------------------------ the rig
    public partial class AFReviewRig : MonoBehaviour
    {
        public GameObject avatar; public Camera cam;
        public TextAsset gestureJson, identityJson, defectJson, reproJson;

        public class BodyPose { public string name, group, note; public Dictionary<int, float> L = new Dictionary<int, float>(), R = new Dictionary<int, float>(); public string achL = "", achR = ""; }
        public class PState { public Dictionary<int, float> body = new Dictionary<int, float>(); public int gl = -1, gr = -1; public float gw = 1f; public PState Clone() { return new PState { body = new Dictionary<int, float>(body), gl = gl, gr = gr, gw = gw }; } }
        public class Step { public string label, cam, note; public PState st; public bool stop; public float[] m; public float t0, t1, tStop; public string stopText; }
        public class CamDef { public string name; public string dyn; public HumanBodyBones bone = HumanBodyBones.Hips; public HumanBodyBones bone2 = HumanBodyBones.LastBone; public Vector3 offset; public Vector3 dir; public float dist; public string side; }

        // state (the fields below describe the PRIMARY instance = the assembled current candidate; solved poses are muscle arrays)
        Animator animator; HumanPoseHandler handler; HumanPose restPose; float[] restM, curM;
        Dictionary<string, int> mIdx = new Dictionary<string, int>();
        public List<BodyPose> poses = new List<BodyPose>();
        public GestureTable gest; public DefectTable defects = new DefectTable(); public ReproTable repros = new ReproTable();
        public List<CamDef> cams = new List<CamDef>();
        public List<Step> tour = new List<Step>();
        public PState cur = new PState();
        public string curLabel = "Neutral (bind)"; public string statusMsg = "";
        public bool playing, tourMode = true; public float tourT, speed = 1f, tourTotal;
        public int camIndex; public float yaw, pitch, zoom = 1f;
        Vector3 avatarCenter = Vector3.up; float leftSign = 1f; Vector3 outLocal = Vector3.right; float avatarHeight = 2f;
        public string[] sideNames = { "Left", "Right", "Both" }; public int sideSel = 2, gestSideSel = 2;
        public int selDefect = -1, selRepro = -1; public float gestWeight = 1f;
        public List<string> log = new List<string>();
        public string blendshapeVerdict = "not measured";
        public List<string> correctiveCandidates = new List<string>();
        public string smrSummary = "";
        public SkinnedMeshRenderer[] smrs; Dictionary<SkinnedMeshRenderer, float[]> authoredBs = new Dictionary<SkinnedMeshRenderer, float[]>();
        // `ready` is DERIVED from the lifecycle's validity check (AFReviewLifecycle.cs); it is never a stored flag
        [NonSerialized] AFReviewLifecycle lc;
        public bool ready { get { return lc != null && lc.IsValid; } }
        public string fatal { get { return lc == null ? "lifecycle not created" : lc.Reason; } }
        public AFReviewLifecycle Lifecycle { get { return lc; } }
        public bool showUI = true, panelOpen = true; Vector2 panelScroll, bsScroll; string bsFilter = ""; HashSet<string> bsOpen = new HashSet<string>();
        public string meshSourceLine = ""; [NonSerialized] public int gameViewLeftClicks;      // left clicks the Game view delivered to Input (diagnostic for click tests)

        public string Status() { return lc == null ? "lifecycle not created yet" : (lc.State + ": " + (lc.Reason.Length > 400 ? lc.Reason.Substring(0, 400) + "..." : lc.Reason) + " (attempt " + lc.Attempts + ")"); }

        public static string Arg(string name) { var a = Environment.GetCommandLineArgs(); for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1]; return null; }
        public static bool HasArg(string name) { return Environment.GetCommandLineArgs().Contains(name); }

        int MI(string n) { int i; if (!mIdx.TryGetValue(n, out i)) throw new Exception("no muscle " + n); return i; }
        Transform Bone(HumanBodyBones b) { return animator.GetBoneTransform(b); }
        Transform Bone(string side, string slot) { return animator.GetBoneTransform((HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), side + slot)); }
        // solving/initialisation applies to the PRIMARY only; ApplyAll (every LateUpdate) drives every instance
        void Apply(float[] m) { var p = restPose; p.muscles = m; handler.SetHumanPose(ref p); }
        Vector3 L(Vector3 world) { return avatar.transform.InverseTransformDirection(world); }

        // ------------------------------------------------------------ start
        // Unity calls OnEnable after EVERY script reload as well as at first load: the lifecycle rebuilds everything there
        void OnEnable() { lc = new AFReviewLifecycle(this); lc.Register(); if (Application.isPlaying) lc.Initialize(); }
        void OnDisable() { if (lc != null) lc.Teardown("OnDisable"); }
        void OnDestroy() { if (lc != null) lc.Teardown("OnDestroy"); }
        void Start() { if (ready && Arg("-afReviewCapture") != null) StartCoroutine(CaptureAll(Arg("-afReviewCapture"))); }

        internal void Init()
        {
            AFIdentity.Compute(identityJson);
            if (avatar == null) throw new Exception("avatar reference missing");
            animator = avatar.GetComponent<Animator>();
            if (animator == null || animator.avatar == null || !animator.avatar.isHuman) throw new Exception("avatar has no Humanoid Animator");
            for (int i = 0; i < HumanTrait.MuscleCount; i++) mIdx[HumanTrait.MuscleName[i]] = i;
            gest = JsonUtility.FromJson<GestureTable>(gestureJson.text);
            if (defectJson != null) defects = JsonUtility.FromJson<DefectTable>(defectJson.text);
            if (reproJson != null) repros = JsonUtility.FromJson<ReproTable>(reproJson.text);
            LoadDataFiles();
            var prim = MakeInst("current", (AFIdentity.Data != null && AFIdentity.Data.lineage != "lord-z-arm-v4" ? "current (assembled candidate " + AFIdentity.Data.lineage + ")" : "current (assembled, AS IMPORTED: historical reference)"), avatar, AFIdentity.Data != null ? AFIdentity.Data.statement : "", false, null, null);
            prim.rows = AFIdentity.Rows;
            prim.cam = cam; prim.visible = true; prim.fbxSha = AFIdentity.Data != null ? AFIdentity.Data.fbx_sha256 : null;
            handler = prim.handler; restPose = prim.restPose; restPose.muscles = (float[])prim.restM.Clone(); restM = (float[])prim.restM.Clone(); curM = (float[])restM.Clone();   // three distinct arrays: nothing aliases the instance's own rest muscles
            smrs = prim.smrs; authoredBs = prim.authoredBs;
            leftSign = prim.leftSign; outLocal = prim.outLocal; avatarHeight = prim.avatarHeight; avatarCenter = prim.avatarCenter;
            insts.Add(prim);
            BuildPoses(); BuildCams(); BuildTour();
            MeasureBlendshapes();
            Apply(restM);
            CaptureBindPose(prim); CalibratePalm();
            SetTourTime(0f);
            playing = Arg("-afReviewCapture") == null && !HasArg("-afReviewNoAutoplay");
            statusMsg = "Ready. Space = play/pause, Left/Right = step frame, Up/Down = previous/next pose, right-drag = orbit, wheel = zoom.";
            ScanVariants(true);      // only this first scan applies the explicit baseline selection; later arrivals stay hidden
        }

        // ------------------------------------------------------------ pose solving
        float Bend(string side)
        {
            var u = Bone(side, "UpperArm").position; var l = Bone(side, "LowerArm").position; var h = Bone(side, "Hand").position;
            return Vector3.Angle(l - u, h - l);
        }
        // Forearm Stretch value giving the bend angle closest to target (angle between upper-arm->elbow and elbow->hand segments)
        float SolveElbow(string side, float target, float[] baseM, out float achieved)
        {
            int fs = MI(side + " Forearm Stretch"); float best = 1e9f, bv = baseM[fs]; achieved = 0;
            for (int k = -100; k <= 100; k++)
            {
                var m = (float[])baseM.Clone(); m[fs] = k * 0.01f; Apply(m);
                float a = Bend(side), d = Mathf.Abs(a - target);
                if (d < best) { best = d; bv = m[fs]; achieved = a; }
            }
            return bv;
        }
        float ArmDirAngle(string side, Vector3 targetLocal)
        {
            var d = L(Bone(side, "LowerArm").position - Bone(side, "UpperArm").position).normalized;
            return Vector3.Angle(d, targetLocal);
        }
        // Arm Down-Up / Front-Back (and optionally Shoulder Down-Up) giving the upper-arm direction closest to target (avatar-local)
        void SolveArmDir(string side, Vector3 targetLocal, float shoulderUp, Dictionary<int, float> outM, out float achievedErr)
        {
            int du = MI(side + " Arm Down-Up"), fb = MI(side + " Arm Front-Back"), sh = MI(side + " Shoulder Down-Up");
            var baseM = (float[])restM.Clone(); if (!float.IsNaN(shoulderUp)) baseM[sh] = shoulderUp;
            float bd = 0, bf = 0, best = 1e9f;
            for (float step = 0.1f, span = 1f, cd = 0, cf = 0; step >= 0.0099f; span = step * 1.5f, step *= 0.2f)
            {
                float lo1 = Mathf.Max(-1f, cd - span), hi1 = Mathf.Min(1f, cd + span), lo2 = Mathf.Max(-1f, cf - span), hi2 = Mathf.Min(1f, cf + span);
                for (float a = lo1; a <= hi1 + 1e-4f; a += step)
                    for (float b = lo2; b <= hi2 + 1e-4f; b += step)
                    {
                        var m = (float[])baseM.Clone(); m[du] = a; m[fb] = b; Apply(m);
                        float e = ArmDirAngle(side, targetLocal);
                        if (e < best) { best = e; bd = a; bf = b; }
                    }
                cd = bd; cf = bf;
            }
            outM[du] = bd; outM[fb] = bf; if (!float.IsNaN(shoulderUp)) outM[sh] = shoulderUp;
            achievedErr = best;
        }

        Vector3 Outward(string side) { return side == "Left" ? outLocal : -outLocal; }

        void AddPose(string name, string group, string note, Func<string, Dictionary<int, float>> perSide, Func<string, string> ach)
        {
            var p = new BodyPose { name = name, group = group, note = note };
            foreach (var side in new[] { "Left", "Right" })
            {
                Apply(restM);
                var d = perSide(side);
                if (side == "Left") { p.L = d; p.achL = ach != null ? ach(side) : ""; } else { p.R = d; p.achR = ach != null ? ach(side) : ""; }
            }
            poses.Add(p);
        }
        Dictionary<int, float> Diff(float[] m) { var d = new Dictionary<int, float>(); for (int i = 0; i < m.Length; i++) if (Mathf.Abs(m[i] - restM[i]) > 1e-6f) d[i] = m[i]; return d; }

        void BuildPoses()
        {
            poses.Clear();
            AddPose("Neutral (bind)", "Base", "imported bind pose, muscles as read from the prefab", s => new Dictionary<int, float>(), null);
            var tp = new BodyPose { name = "T-pose (platform)", group = "Base", note = "VRChat SDK proxy_tpose.anim muscle values (whole body)" };
            foreach (var mv in gest.tpose) { int i; if (mIdx.TryGetValue(mv.muscle, out i)) { if (mv.muscle.StartsWith("Left")) tp.L[i] = mv.value; else if (mv.muscle.StartsWith("Right")) tp.R[i] = mv.value; else { tp.L[i] = mv.value; tp.R[i] = mv.value; } } }
            poses.Add(tp);

            foreach (int deg in new[] { 30, 60, 90, 120 })
            {
                int dd = deg; float achL = 0, achR = 0;
                AddPose("Elbow " + deg, "Elbow", "Forearm Stretch solved so the elbow bend (angle between upper-arm and forearm segments) = " + deg + " deg", side =>
                {
                    float a; float v = SolveElbow(side, dd, restM, out a); if (side == "Left") achL = a; else achR = a;
                    var m = (float[])restM.Clone(); m[MI(side + " Forearm Stretch")] = v; return Diff(m);
                }, side => (side == "Left" ? achL : achR).ToString("0.0") + " deg");
            }

            Func<string, Vector3> fwd = s => Vector3.forward;
            Action<string, string, Func<string, Vector3>, float, float, Func<string, Vector3>> arm = (name, note, dirF, shoulder, bend, handF) =>
            {
                float errL = 0, errR = 0, bL = 0, bR = 0;
                AddPose(name, "Shoulder", note, side =>
                {
                    var d = new Dictionary<int, float>(); float e; SolveArmDir(side, dirF(side).normalized, shoulder, d, out e);
                    if (side == "Left") errL = e; else errR = e;
                    if (bend > 0)
                    {
                        var m = (float[])restM.Clone(); foreach (var kv in d) m[kv.Key] = kv.Value; float a; float v = SolveElbow(side, bend, m, out a);
                        d[MI(side + " Forearm Stretch")] = v; if (side == "Left") bL = a; else bR = a;
                        if (handF != null)
                        {
                            m[MI(side + " Forearm Stretch")] = v; int tw = MI(side + " Arm Twist In-Out"); float bt = 0, be = 1e9f;
                            for (int k = -50; k <= 50; k++) { m[tw] = k * 0.02f; Apply(m); float ee = Vector3.Angle(L(Bone(side, "Hand").position - Bone(side, "LowerArm").position), handF(side).normalized); if (ee < be) { be = ee; bt = m[tw]; } }
                            d[tw] = bt;
                        }
                    }
                    return d;
                }, side => "upper-arm direction error " + (side == "Left" ? errL : errR).ToString("0.0") + " deg" + (bend > 0 ? ", elbow " + (side == "Left" ? bL : bR).ToString("0") + " deg" : ""));
            };
            arm("Shoulder raise front", "upper arm pointing straight forward (horizontal)", side => new Vector3(0, 0, 1), float.NaN, 0, null);
            arm("Shoulder raise lateral", "upper arm pointing straight out sideways (horizontal)", side => Outward(side), float.NaN, 0, null);
            arm("Shoulder raise OVERHEAD", "upper arm pointing up (10 deg outward), Shoulder Down-Up +0.6", side => Outward(side) * 0.17f + new Vector3(0, 1, 0), 0.6f, 0, null);
            arm("Cross-body", "upper arm horizontal, 45 deg forward and across the chest; elbow bent 100", side => -Outward(side) * 0.7f + new Vector3(0, -0.1f, 0.7f), float.NaN, 100, side => -Outward(side) * 0.9f + new Vector3(0, 0, 0.3f));

            Func<string, float[]> elbow90 = side => { float a; var m = (float[])restM.Clone(); m[MI(side + " Forearm Stretch")] = SolveElbow(side, 90, restM, out a); return m; };
            Action<string, string, string, float> wrist = (name, note, muscle, val) =>
                AddPose(name, "Wrist", note + " (with elbow 90)", side => { var m = elbow90(side); m[MI(side + " " + muscle)] = val; return Diff(m); }, null);
            wrist("Wrist flex (Hand Down)", "Hand Down-Up = -0.85", "Hand Down-Up", -0.85f);
            wrist("Wrist extend (Hand Up)", "Hand Down-Up = +0.85", "Hand Down-Up", 0.85f);
            wrist("Wrist radial (In)", "Hand In-Out = -0.8", "Hand In-Out", -0.8f);
            wrist("Wrist ulnar (Out)", "Hand In-Out = +0.8", "Hand In-Out", 0.8f);
            wrist("Forearm pronate (twist -)", "Forearm Twist In-Out = -1", "Forearm Twist In-Out", -1f);
            wrist("Forearm supinate (twist +)", "Forearm Twist In-Out = +1", "Forearm Twist In-Out", 1f);
            Apply(restM);
        }

        public BodyPose Pose(string name) { return poses.FirstOrDefault(p => p.name == name); }

        public PState MakeState(string poseName, string side, int gl, int gr)
        {
            var st = new PState { gl = gl, gr = gr, gw = gestWeight };
            var p = Pose(poseName);
            if (p != null)
            {
                if (side == "Left" || side == "Both") foreach (var kv in p.L) st.body[kv.Key] = kv.Value;
                if (side == "Right" || side == "Both") foreach (var kv in p.R) st.body[kv.Key] = kv.Value;
            }
            return st;
        }

        // final muscle array for a state
        public float[] Resolve(PState st)
        {
            var m = (float[])restM.Clone();
            foreach (var kv in st.body) m[kv.Key] = kv.Value;
            ApplyGesture(m, "Left", st.gl, st.gw); ApplyGesture(m, "Right", st.gr, st.gw);
            return m;
        }
        void ApplyGesture(float[] m, string side, int g, float w)
        {
            if (g < 0) return;
            var ge = gest.gestures.FirstOrDefault(x => x.side == side && x.id == g);
            var neu = gest.gestures.FirstOrDefault(x => x.side == side && x.id == 0);
            if (ge == null) return;
            foreach (var mv in ge.muscles)
            {
                int i; if (!mIdx.TryGetValue(mv.muscle, out i)) continue;
                float n = mv.value; if (neu != null) { var nm = neu.muscles.FirstOrDefault(q => q.muscle == mv.muscle); if (nm != null) n = nm.value; }
                m[i] = (g == 0 || Mathf.Approximately(w, 1f)) ? mv.value : Mathf.Lerp(n, mv.value, w);
            }
        }

        // ------------------------------------------------------------ cameras
        void BuildCams()
        {
            cams.Clear();
            float H = avatarHeight;
            Func<string, string, HumanBodyBones, Vector3, Vector3, float, CamDef> mk = (name, side, bone, off, dir, dist) => new CamDef { name = name, side = side, bone = bone, offset = off, dir = dir, dist = dist };
            // dir: (lateral-outward, up, forward) in avatar-local terms; lateral is outward for the named side, world +X-left-sign otherwise
            cams.Add(mk("Front", null, HumanBodyBones.Hips, avatarCenter, new Vector3(0, 0.05f, 1), H * 2.25f));
            cams.Add(mk("Side", null, HumanBodyBones.Hips, avatarCenter, new Vector3(1, 0.05f, 0), H * 2.25f));
            cams.Add(mk("3/4", null, HumanBodyBones.Hips, avatarCenter, new Vector3(0.6f, 0.12f, 0.8f), H * 2.25f));
            // elbow bookmarks are DYNAMIC (AFReviewCameras.cs): hinge axis / fold bisector from the posed bones, line of sight checked
            foreach (var sd in new[] { "Left", "Right" })
            {
                var sf = sd == "Left" ? "L" : "R"; var bone = sd == "Left" ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm;
                cams.Add(new CamDef { name = "Elbow " + sf, side = sd, bone = bone, dyn = "hinge", dist = 0.85f });
                cams.Add(new CamDef { name = "Elbow crease " + sf, side = sd, bone = bone, dyn = "crease", dist = 0.65f });
                cams.Add(new CamDef { name = "Elbow hinge " + sf, side = sd, bone = bone, dyn = "hinge", dist = 0.55f });
                cams.Add(new CamDef { name = "Elbow outer " + sf, side = sd, bone = bone, dyn = "outer", dist = 0.6f });
            }
            // hand bookmarks are DYNAMIC too (AFReviewCameras.cs HandDyn): framed from the hand's own bone extents, line of sight checked
            foreach (var sd in new[] { "Left", "Right" })
            {
                var sf = sd == "Left" ? "L" : "R"; var hb = sd == "Left" ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand;
                foreach (var kind in new[] { "palm", "dorsal", "ulnar", "knuckle" }) cams.Add(new CamDef { name = "Hand " + kind + " " + sf, side = sd, bone = hb, dyn = "hand-" + kind, dist = 1f });
            }
            cams.Add(mk("Hand L", "Left", HumanBodyBones.LeftHand, Vector3.zero, new Vector3(0.35f, 0.5f, 0.8f), 0.55f));
            cams.Add(mk("Hand R", "Right", HumanBodyBones.RightHand, Vector3.zero, new Vector3(0.35f, 0.5f, 0.8f), 0.55f));
            var hands = mk("Hands (both)", null, HumanBodyBones.LeftHand, Vector3.zero, new Vector3(0, 0.2f, 1), 1.7f); hands.bone2 = HumanBodyBones.RightHand; cams.Add(hands);
            cams.Add(mk("Armpit L", "Left", HumanBodyBones.LeftUpperArm, new Vector3(0, -0.04f, 0), new Vector3(0.55f, -0.1f, 0.85f), 0.95f));
            cams.Add(mk("Armpit R", "Right", HumanBodyBones.RightUpperArm, new Vector3(0, -0.04f, 0), new Vector3(0.55f, -0.1f, 0.85f), 0.95f));
            // face bookmarks are DYNAMIC too (AFReviewFace.cs FaceFrame): framed from this candidate's own eye bones
            foreach (var fk in new[] { "face", "eyes", "mouth" }) cams.Add(new CamDef { name = (fk == "face" ? "Face close" : fk == "eyes" ? "Eyes close" : "Mouth close"), bone = HumanBodyBones.Head, dyn = "face-" + fk, dist = 0.4f });
            cams.Add(mk("Shoulder L (from above)", "Left", HumanBodyBones.LeftUpperArm, Vector3.zero, new Vector3(0.5f, 0.8f, 0.35f), 0.95f));
        }
        public int CamIndex(string name) { for (int i = 0; i < cams.Count; i++) if (cams[i].name == name) return i; return 0; }
        public void SetCam(int i) { camIndex = Mathf.Clamp(i, 0, cams.Count - 1); yaw = 0; pitch = 0; zoom = 1f; }

        // one instance's camera, framed on ITS OWN bones with the shared bookmark/orbit state (matched views)
        void PlaceCameraFor(Inst n, bool snap)
        {
            var camera = n.cam; if (camera == null || cams.Count == 0) return;
            var c = cams[camIndex];
            if (c.dyn != null) { PlaceDynCamera(n, c, snap); return; } var av = n.go.transform; var an = n.animator;
            Vector3 target;
            if (c.bone2 != HumanBodyBones.LastBone) target = 0.5f * (an.GetBoneTransform(c.bone).position + an.GetBoneTransform(c.bone2).position);
            else if (c.bone == HumanBodyBones.Hips) { var hp = an.GetBoneTransform(HumanBodyBones.Hips).position; target = new Vector3(hp.x, n.frameY, hp.z); }   // whole-body bookmarks: centred on THIS instance's own hips x/z (the pose handler can move the body away from the root), head-to-feet mid height
            else target = an.GetBoneTransform(c.bone).position + av.TransformVector(c.offset);
            Vector3 dl = c.dir;
            var dir = new Vector3(0, dl.y, dl.z);
            dir += (c.side == null ? new Vector3(n.leftSign * dl.x, 0, 0) : (c.side == "Left" ? n.outLocal * dl.x : -n.outLocal * dl.x));
            var world = av.TransformDirection(dir.normalized);
            world = Quaternion.AngleAxis(yaw, Vector3.up) * world;
            var right = Vector3.Cross(Vector3.up, world).normalized; world = Quaternion.AngleAxis(pitch, right) * world;
            float dist = c.bone == HumanBodyBones.Hips ? n.avatarHeight * 2.25f : c.dist;
            var pos = target + world * dist * zoom;
            if (snap || !n.camInit) { n.camPos = pos; n.camLook = target; n.camInit = true; }
            else { float k = 1f - Mathf.Exp(-9f * Time.unscaledDeltaTime); n.camPos = Vector3.Lerp(n.camPos, pos, k); n.camLook = Vector3.Lerp(n.camLook, target, k); }
            camera.transform.position = n.camPos; camera.transform.LookAt(n.camLook);
            camera.fieldOfView = dist > 2f ? 28f : 32f;
        }

        // ------------------------------------------------------------ tour
        const float Trans = 1.1f, HoldT = 1.9f, StopHold = 0.6f;
        void AddStep(string label, PState st, string cam, string note = null, bool stop = false, string stopText = null)
        {
            var s = new Step { label = label, st = st, cam = cam, note = note, stop = stop, stopText = stopText };
            s.m = Resolve(st); tour.Add(s);
        }
        void BuildTour()
        {
            tour.Clear();
            PState B(string pose, string side = "Both", int gl = -1, int gr = -1) { return MakeState(pose, side, gl, gr); }
            AddStep("Neutral (bind)", B("Neutral (bind)"), "Front");
            AddStep("Platform T-pose", B("T-pose (platform)"), "Front");
            foreach (int d in new[] { 30, 60, 90, 120 }) AddStep("Elbow " + d + " (both)", B("Elbow " + d), d >= 90 ? "Elbow L" : "3/4");
            AddStep("Elbow 90 (Left only)", B("Elbow 90", "Left"), "Elbow L");
            AddStep("Elbow 90 (Right only)", B("Elbow 90", "Right"), "Elbow R");
            AddStep("Shoulder raise front", B("Shoulder raise front"), "3/4");
            AddStep("Shoulder raise lateral", B("Shoulder raise lateral"), "Front");
            AddStep("Shoulder raise OVERHEAD", B("Shoulder raise OVERHEAD"), "Front");
            AddStep("Overhead, armpit close-up", B("Shoulder raise OVERHEAD"), "Armpit L");
            AddStep("Cross-body", B("Cross-body"), "Front");
            foreach (var p in poses.Where(p => p.group == "Wrist")) AddStep(p.name, B(p.name), "Hands (both)");
            string[] gn = { "Neutral (VRChat idle hands)", "Fist", "HandOpen", "FingerPoint", "Victory", "RockNRoll", "HandGun", "ThumbsUp" };
            for (int g = 0; g < 8; g++) AddStep("Native gesture: " + gn[g], B("Elbow 90", "Both", g, g), "Hands (both)");
            foreach (var d in defects.defects.Where(x => x.status == "OBSERVED"))
                AddStep("OBSERVED (not yet reviewed by Gary): " + d.title, MakeState(d.pose, d.side ?? "Both", d.gl, d.gr), d.camera ?? "Front", d.description, true, d.title);
            foreach (var r in repros.repros)   // the tour PAUSES at every REPRO entry
            {
                var st = MakeState(r.pose, r.side ?? "Both", r.gl, r.gr); st.gw = r.gw;
                AddStep("REPRO (observed, not yet reviewed by Gary): " + r.title, st, r.camera ?? "Front", r.description, true, r.title);
            }
            AddStep("Neutral (bind) - end", B("Neutral (bind)"), "Front");
            float t = 0;
            foreach (var s in tour) { s.t0 = t; s.t1 = t + Trans + HoldT + (s.stop ? StopHold : 0); s.tStop = t + Trans + StopHold; t = s.t1; }
            tourTotal = t;
        }

        public int StepAt(float t) { for (int i = tour.Count - 1; i >= 0; i--) if (t >= tour[i].t0) return i; return 0; }

        public void SetTourTime(float t)
        {
            tourT = Mathf.Clamp(t, 0, tourTotal);
            int i = StepAt(tourT); var s = tour[i]; var prev = i > 0 ? tour[i - 1].m : restM;
            float k = Mathf.Clamp01((tourT - s.t0) / Trans); k = k * k * (3 - 2 * k);
            for (int j = 0; j < curM.Length; j++) curM[j] = Mathf.Lerp(prev[j], s.m[j], k);
            camIndex = CamIndex(s.cam);
            curLabel = "Step " + (i + 1) + "/" + tour.Count + ": " + s.label + (tourT - s.t0 < Trans ? "  (moving)" : "  (holding)");
        }
        public void PlayPause()
        {
            if (!tourMode) { tourMode = true; }
            if (!playing && atStop >= 0 && Mathf.Abs(tourT - tour[atStop].tStop) < 1e-3f) tourT += 0.02f;   // resume past a defect stop
            playing = !playing; atStop = -1; if (playing) statusMsg = "";
        }
        int atStop = -1;
        public void StepFrame(int dir) { playing = false; tourMode = true; SetTourTime(tourT + dir / 30f); }
        public void StepPose(int dir)
        {
            playing = false; tourMode = true; int i = StepAt(tourT); var s = tour[i];
            int j = Mathf.Clamp(i + dir, 0, tour.Count - 1); if (dir < 0 && tourT - s.t0 > Trans + 0.2f) j = i;
            SetTourTime(tour[j].t0 + Trans + 0.05f); statusMsg = tour[j].stop ? "OBSERVED/REPRO: " + tour[j].note : "";
        }

        // jump to a named state and HOLD it (leaves the tour)
        public void Hold(PState st, string label, string cam = null, string note = null)
        {
            playing = false; tourMode = false; cur = st; curM = Resolve(st); curLabel = label + "  (HELD)"; if (cam != null) SetCam(CamIndex(cam)); statusMsg = note ?? "";
        }
        public void HoldPose(string pose, string label = null)
        {
            var side = sideNames[sideSel]; var st = MakeState(pose, side, cur.gl, cur.gr);
            if (pose == "Neutral (bind)") { st.gl = -1; st.gr = -1; }
            Hold(st, (label ?? pose) + " [" + side + "]", null);
        }
        public void HoldGesture(int g)
        {
            var side = sideNames[gestSideSel];
            var st = cur.Clone(); st.gw = gestWeight; if (side != "Right") st.gl = g; if (side != "Left") st.gr = g;
            if (tourMode) { st = MakeState("Elbow 90", "Both", st.gl, st.gr); st.gw = gestWeight; }
            var name = gest.gestures.FirstOrDefault(x => x.id == g); Hold(st, "Native gesture " + (name == null ? g.ToString() : name.name) + " [" + side + "]", "Hands (both)");
        }
        public void HoldDefect(int i)
        {
            selDefect = i; var d = defects.defects[i];
            Hold(MakeState(d.pose, d.side ?? "Both", d.gl, d.gr), (d.status == "OBSERVED" ? "OBSERVED (Codex / inspection capture), not yet reviewed by Gary" : d.status) + ": " + d.title, d.camera ?? "Front", d.description);
        }
        // a REPRO entry: jump to the exact pose/gesture-weight/camera and hold (the tour pauses at the same entry)
        public void HoldRepro(int i)
        {
            selRepro = i; var r = repros.repros[i]; gestWeight = r.gw;
            var st = MakeState(r.pose, r.side ?? "Both", r.gl, r.gr); st.gw = r.gw;
            Hold(st, "REPRO: " + r.title, r.camera ?? "Front", r.description);
            if (!string.IsNullOrEmpty(r.view)) SetModeAll(ModeIndex(r.view));
        }

        // ------------------------------------------------------------ blendshapes
        void MeasureBlendshapes()
        {
            correctiveCandidates.Clear();
            var rx = new System.Text.RegularExpressions.Regex("elbow|knee|shoulder|wrist|corrective|twist|bend|forearm|arm|finger|joint|fix", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
            int total = 0; foreach (var s in smrs) if (s.sharedMesh != null) for (int i = 0; i < s.sharedMesh.blendShapeCount; i++) { total++; var n = s.sharedMesh.GetBlendShapeName(i); if (rx.IsMatch(n)) correctiveCandidates.Add(s.name + "/" + n); }
            float maxDev = 0; int n2 = 0;
            foreach (var st in tour) { Apply(st.m); n2++; foreach (var s in smrs) { var a = authoredBs[s]; for (int i = 0; i < a.Length; i++) maxDev = Mathf.Max(maxDev, Mathf.Abs(s.GetBlendShapeWeight(i) - a[i])); } }
            Apply(restM);
            blendshapeVerdict = "Measured: " + n2 + " tour poses applied, " + total + " blendshapes across " + smrs.Count(s => s.sharedMesh != null && s.sharedMesh.blendShapeCount > 0) + " renderers, max weight deviation from authored = " + maxDev.ToString("0.000") +
                (maxDev < 1e-4f ? " -> NOTHING drives blendshapes from bone angle in this preview; there are NO automatic pose-driven correctives (the prefab Animator has no controller; assemble-report: correctives.declared=false)." : " -> SOMETHING moved blendshapes; investigate.");
            var sb = new StringBuilder(); sb.Append(smrs.Length + " SkinnedMeshRenderers: ");
            foreach (var s in smrs) sb.Append(s.name + "(" + (s.sharedMesh != null ? s.sharedMesh.vertexCount + "v," + s.sharedMesh.blendShapeCount + "bs" : "no mesh") + ") ");
            smrSummary = sb.ToString();
#if UNITY_EDITOR
            var src = smrs.Select(s => s.sharedMesh == null ? "none" : AssetDatabase.GetAssetPath(s.sharedMesh)).Distinct().ToArray();
            var po = PrefabUtility.GetCorrespondingObjectFromSource(avatar);
            meshSourceLine = "meshes come from: " + string.Join(", ", src) + " | instance of prefab: " + (po == null ? "NOT a prefab instance" : AssetDatabase.GetAssetPath(po)) + " | no baked/copied mesh";
#endif
        }

        // ------------------------------------------------------------ update
        void Update()
        {
            if (!ready) { if (lc != null) lc.EnsureValid(); return; }
            try
            {
                if (Input.GetMouseButtonDown(0)) gameViewLeftClicks++;
                if (Input.GetKeyDown(KeyCode.Space)) PlayPause();
                if (Input.GetKeyDown(KeyCode.RightArrow)) StepFrame(1);
                if (Input.GetKeyDown(KeyCode.LeftArrow)) StepFrame(-1);
                if (Input.GetKeyDown(KeyCode.UpArrow)) StepPose(1);
                if (Input.GetKeyDown(KeyCode.DownArrow)) StepPose(-1);
                if (Input.GetKeyDown(KeyCode.Tab)) panelOpen = !panelOpen;
                if (Input.GetKeyDown(KeyCode.H)) showUI = !showUI;
                if (Input.GetMouseButton(1)) { yaw += Input.GetAxis("Mouse X") * 3f; pitch = Mathf.Clamp(pitch - Input.GetAxis("Mouse Y") * 3f, -80, 80); }
                float sw = Input.mouseScrollDelta.y;
                if (Mathf.Abs(sw) > 0.01f && Input.mousePosition.x < Screen.width - 400 * PanelScale) zoom = Mathf.Clamp(zoom * Mathf.Pow(0.9f, sw), 0.2f, 4f);
            }
            catch (InvalidOperationException) { }
            if (tourMode && playing)
            {
                float nt = tourT + Time.unscaledDeltaTime * speed;
                for (int i = 0; i < tour.Count; i++)
                    if (tour[i].stop && tourT < tour[i].tStop - 1e-4f && nt >= tour[i].tStop) { nt = tour[i].tStop; playing = false; atStop = i; statusMsg = "PAUSED AT OBSERVED SYMPTOM/REPRO - " + tour[i].note + "   (Space / Play to continue)"; break; }
                if (nt >= tourTotal) { nt = tourTotal; playing = false; statusMsg = "End of tour."; }
                SetTourTime(nt);
            }
            else if (tourMode) SetTourTime(tourT);
            PollCommands();
        }
        float PanelScale { get { return Mathf.Clamp(Screen.height / 900f, 0.9f, 1.6f); } }

        void LateUpdate()
        {
            if (!ready) { if (lc != null) lc.EnsureValid(); return; }
            NormalizeSelections();
            FaceEvaluate();          // the real FX controller graph (if a face review is running) before the pose drive, which overwrites any bone it touched
            ApplyAll(curM);          // after any Animator write, before skinning; every instance gets the SAME muscles
            ApplyToggles();
            FaceLateUpdate();        // after the muscle drive (which owns the eye bones) and the toggles: the face request wins this frame
            PollVariants();
            LayoutAndCameras();
            UpdateViewData();
        }
        void ApplyAll(float[] m)
        {
            int gl, gr; float gw; CurGesture(out gl, out gr, out gw);
            foreach (var n in insts) { var p = n.restPose; p.muscles = DriveFor(n, m, gl, gr, gw); n.handler.SetHumanPose(ref p); }
        }

        // ------------------------------------------------------------ IMGUI (game view overlay and the editor window share these)
        GUIStyle sLabel, sSmall, sBanner, sBtn, sHead; bool stylesOk;
        void Styles()
        {
            if (stylesOk) return; stylesOk = true;
            sLabel = new GUIStyle(GUI.skin.label) { fontSize = 12, wordWrap = true, richText = true };
            sSmall = new GUIStyle(GUI.skin.label) { fontSize = 11, wordWrap = true, richText = true };
            sBanner = new GUIStyle(GUI.skin.label) { fontSize = 14, fontStyle = FontStyle.Bold, wordWrap = true, richText = true, normal = { textColor = Color.white } };
            sBtn = new GUIStyle(GUI.skin.button) { fontSize = 12, wordWrap = true };
            sHead = new GUIStyle(GUI.skin.label) { fontSize = 13, fontStyle = FontStyle.Bold, richText = true };
        }
        static void Fill(Rect r, Color c) { var o = GUI.color; GUI.color = c; GUI.DrawTexture(r, Texture2D.whiteTexture); GUI.color = o; }

        // the editor window's banner: the warning row + every instance's identity lines
        public void DrawBanner(float width)
        {
            Styles();
            var r = GUILayoutUtility.GetRect(width, 24); Fill(r, new Color(0.65f, 0.05f, 0.05f, 0.92f));
            GUI.Label(r, "  EDITOR POSE PLAYBACK - NOT VRChat IK   (Unity Editor preview; VRChat IK is runtime-only, not shown)", sBanner);
            foreach (var n in insts)
            {
                var rr = GUILayoutUtility.GetRect(width, 42); Fill(rr, n.diagnostic ? new Color(0.30f, 0.05f, 0.05f, 0.9f) : new Color(0.08f, 0.08f, 0.12f, 0.88f));
                GUI.Label(rr, InstText(n), sSmall);
            }
        }

        public void DrawPlaybar(float width)
        {
            Styles();
            GUILayout.BeginVertical(GUI.skin.box);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("|< pose", sBtn, GUILayout.Width(64))) StepPose(-1);
            if (GUILayout.Button("< frame", sBtn, GUILayout.Width(64))) StepFrame(-1);
            if (GUILayout.Button(tourMode && playing ? "PAUSE" : "PLAY", sBtn, GUILayout.Width(70))) PlayPause();
            if (GUILayout.Button("frame >", sBtn, GUILayout.Width(64))) StepFrame(1);
            if (GUILayout.Button("pose >|", sBtn, GUILayout.Width(64))) StepPose(1);
            if (GUILayout.Button("Restart tour", sBtn, GUILayout.Width(90))) { tourMode = true; playing = true; SetTourTime(0); statusMsg = ""; }
            GUILayout.Label("speed " + speed.ToString("0.00") + "x", sLabel, GUILayout.Width(80));
            speed = GUILayout.HorizontalSlider(speed, 0.1f, 3f, GUILayout.Width(110));
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            GUILayout.Label("t " + tourT.ToString("0.00") + "/" + tourTotal.ToString("0.0") + "s", sLabel, GUILayout.Width(110));
            var nt = GUILayout.HorizontalSlider(tourT, 0, tourTotal);
            if (Mathf.Abs(nt - tourT) > 1e-4f) { tourMode = true; playing = false; SetTourTime(nt); }
            GUILayout.EndHorizontal();
            GUILayout.Label("<b>" + curLabel + "</b>" + (string.IsNullOrEmpty(statusMsg) ? "" : "   -   " + statusMsg), sLabel);
            GUILayout.EndVertical();
        }

        void Grid(IEnumerable<string> names, Action<string> click, int perRow = 3)
        {
            int i = 0; GUILayout.BeginHorizontal();
            foreach (var n in names) { if (i > 0 && i % perRow == 0) { GUILayout.EndHorizontal(); GUILayout.BeginHorizontal(); } if (GUILayout.Button(n, sBtn)) click(n); i++; }
            GUILayout.EndHorizontal();
        }

        public void DrawPanel()
        {
            Styles();
            if (!ready) { GUILayout.Label("<b>AF Review is reinitialising</b> - " + Status(), sLabel); return; }
            foreach (var w in lc.Warnings) GUILayout.Label("<color=#FFB84D>warning: " + w + "</color>", sSmall);
            if (lc.Interrupted.Count > 0) GUILayout.Label("<color=#FFB84D>commands interrupted by the last reload and answered with an error: " + string.Join(", ", lc.Interrupted.ToArray()) + "</color>", sSmall);
            DrawCandidatesPanel();
            GUILayout.Space(4);
            DrawComparePanel();
            GUILayout.Space(4);
            GUILayout.Label("Body pose applies to:", sHead);
            sideSel = GUILayout.Toolbar(sideSel, sideNames, sBtn);
            foreach (var grp in new[] { "Base", "Elbow", "Shoulder", "Wrist" })
            {
                GUILayout.Label(grp == "Base" ? "Base" : grp == "Elbow" ? "Elbow bends (solved to measured bend angle)" : grp == "Shoulder" ? "Shoulder / arm reach" : "Wrist and forearm", sHead);
                var list = poses.Where(p => p.group == grp).ToList();
                Grid(list.Select(p => p.name), n => HoldPose(n));
            }
            GUILayout.Label("<b>Achieved</b> (measured on the live skeleton of the CURRENT candidate): " + AchievedText(), sSmall);
            GUILayout.Space(4);
            GUILayout.Label("Native VRChat hand gestures (SDK clips)", sHead);
            gestSideSel = GUILayout.Toolbar(gestSideSel, sideNames, sBtn);
            Grid(gest.gestures.Where(g => g.side == "Left").OrderBy(g => g.id).Select(g => g.name), n => { var g = gest.gestures.First(x => x.name == n); HoldGesture(g.id); });
            GUILayout.BeginHorizontal(); GUILayout.Label("weight " + gestWeight.ToString("0.00"), sSmall, GUILayout.Width(80)); var gw = GUILayout.HorizontalSlider(gestWeight, 0, 1);
            if (Mathf.Abs(gw - gestWeight) > 1e-4f) { gestWeight = gw; cur.gw = gw; if (!tourMode) { curM = Resolve(cur); } } GUILayout.EndHorizontal();
            GUILayout.Label("1.00 = the SDK clip exactly. Below 1 is an author-style linear blend from Neutral (VRChat's stock hands layer does not read the analog weight).", sSmall);
            GUILayout.Space(4);
            GUILayout.Label("Camera bookmarks", sHead);
            Grid(cams.Select(c => c.name), n => SetCam(CamIndex(n)), 4);
            GUILayout.BeginHorizontal(); GUILayout.Label("yaw", sSmall, GUILayout.Width(30)); yaw = GUILayout.HorizontalSlider(yaw, -180, 180); GUILayout.Label("pitch", sSmall, GUILayout.Width(36)); pitch = GUILayout.HorizontalSlider(pitch, -80, 80); GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal(); GUILayout.Label("zoom", sSmall, GUILayout.Width(36)); zoom = GUILayout.HorizontalSlider(zoom, 0.2f, 4f); if (GUILayout.Button("reset view", sBtn, GUILayout.Width(80))) { yaw = pitch = 0; zoom = 1; } GUILayout.EndHorizontal();
            GUILayout.Label("Camera: " + cams[camIndex].name + "   (right-drag orbit, wheel zoom in Game view; every visible candidate uses the SAME bookmark on its own bones)", sSmall);
            GUILayout.Space(4);
            GUILayout.Label("REPRO - observed symptoms, not yet reviewed by Gary (jump to the exact pose + gesture weight + camera and HOLD; the tour pauses at each)", sHead);
            for (int i = 0; i < repros.repros.Count; i++)
            {
                var d = repros.repros[i];
                var old = GUI.backgroundColor; GUI.backgroundColor = new Color(1f, 0.75f, 0.35f);
                if (GUILayout.Button("REPRO - " + d.title, sBtn)) HoldRepro(i);
                GUI.backgroundColor = old;
                if (selRepro == i) GUILayout.Label(d.description + (string.IsNullOrEmpty(d.evidence) ? "" : "\nevidence: " + d.evidence), sSmall);
            }
            GUILayout.Space(4);
            GUILayout.Label("Observed defects (Codex / inspection capture; NOT reviewed by Gary) - each jumps to and HOLDS the pose", sHead);
            for (int i = 0; i < defects.defects.Count; i++)
            {
                var d = defects.defects[i]; bool v = d.status == "OBSERVED";
                var old = GUI.backgroundColor; GUI.backgroundColor = v ? new Color(1f, 0.55f, 0.45f) : new Color(0.75f, 0.75f, 0.75f);
                if (GUILayout.Button((v ? "OBSERVED (not yet reviewed by Gary) - " : d.status + " - ") + d.title, sBtn)) HoldDefect(i);
                GUI.backgroundColor = old;
                if (selDefect == i) GUILayout.Label(d.description + (string.IsNullOrEmpty(d.evidence) ? "" : "\nevidence: " + d.evidence), sSmall);
            }
            GUILayout.Space(4);
            GUILayout.Label("Correctives: AUTOMATIC vs MANUAL", sHead);
            GUILayout.Label("<b>AUTOMATIC pose-driven correctives (current candidate):</b> " + blendshapeVerdict, sSmall);
            GUILayout.Label("Shape names that look like joint correctives (elbow/knee/shoulder/wrist/twist/bend/fix): " + (correctiveCandidates.Count == 0 ? "none" : string.Join(", ", correctiveCandidates)), sSmall);
            GUILayout.Label(smrSummary, sSmall); GUILayout.Label(meshSourceLine, sSmall);
            GUILayout.Space(2);
            var F = Focus;
            GUILayout.Label("MANUAL blendshape sliders (focus: " + F.label + ") - not driven by pose", sHead);
            GUILayout.BeginHorizontal(); GUILayout.Label("filter", sSmall, GUILayout.Width(36)); bsFilter = GUILayout.TextField(bsFilter);
            if (GUILayout.Button("reset to authored", sBtn, GUILayout.Width(120))) ResetBlendshapes(F); GUILayout.EndHorizontal();
            foreach (var s in F.smrs)
            {
                if (s.sharedMesh == null || s.sharedMesh.blendShapeCount == 0) continue;
                bool open = bsOpen.Contains(s.name); bool o2 = GUILayout.Toggle(open, s.name + "  (" + s.sharedMesh.blendShapeCount + " shapes, all default 0 unless shown)", sBtn);
                if (o2 != open) { if (o2) bsOpen.Add(s.name); else bsOpen.Remove(s.name); }
                if (!o2) continue;
                for (int i = 0; i < s.sharedMesh.blendShapeCount; i++)
                {
                    var n = s.sharedMesh.GetBlendShapeName(i); if (bsFilter.Length > 0 && n.IndexOf(bsFilter, StringComparison.OrdinalIgnoreCase) < 0) continue;
                    GUILayout.BeginHorizontal(); GUILayout.Label(n + (Mathf.Abs(s.GetBlendShapeWeight(i) - F.authoredBs[s][i]) > 1e-3f ? " *" : ""), sSmall, GUILayout.Width(150));
                    var w = GUILayout.HorizontalSlider(s.GetBlendShapeWeight(i), 0, 100); s.SetBlendShapeWeight(i, w); GUILayout.Label(w.ToString("0"), sSmall, GUILayout.Width(28)); GUILayout.EndHorizontal();
                }
            }
        }

        string AchievedText()
        {
            var sb = new StringBuilder();
            if (animator != null && handler != null)
                foreach (var side in new[] { "Left", "Right" }) sb.Append(side + ": elbow bend " + Bend(side).ToString("0.0") + " deg (live), ");
            return sb.ToString().TrimEnd(' ', ',') + "   [poses list per-pose targets: " + string.Join("; ", poses.Where(p => p.achL != "").Select(p => p.name + " L " + p.achL + " / R " + p.achR)) + "]";
        }

        public void ResetBlendshapes(Inst n)
        {
            foreach (var s in n.smrs)
            {
                float[] a; if (s == null || !n.authoredBs.TryGetValue(s, out a)) continue;
                int c = s.sharedMesh != null ? Mathf.Min(a.Length, s.sharedMesh.blendShapeCount) : 0;
                for (int i = 0; i < c; i++) s.SetBlendShapeWeight(i, a[i]);
            }
        }

        void OnGUI()
        {
            if (!ready)
            {
                Styles(); GUI.Label(new Rect(10, 10, Screen.width - 20, 260), "<b>AF Review is reinitialising</b> - " + Status(), sLabel);
                return;
            }
            if (!showUI) return;
            Styles();
            float sc = PanelScale; float W = Screen.width / sc, H = Screen.height / sc;
            GUI.matrix = Matrix4x4.Scale(new Vector3(sc, sc, 1));
            var wr = new Rect(0, 0, W - (panelOpen ? 392 : 0), 26); Fill(wr, new Color(0.65f, 0.05f, 0.05f, 0.94f));
            GUI.Label(wr, "  EDITOR POSE PLAYBACK - NOT VRChat IK   (Unity Editor preview; VRChat IK is runtime-only, not shown)", sBanner);
            DrawTileBanners();
            GUILayout.BeginArea(new Rect(0, H - 92, W - (panelOpen ? 392 : 0), 92)); DrawPlaybar(W); GUILayout.EndArea();
            if (panelOpen)
            {
                var pr = new Rect(W - 390, 0, 390, H - 0); Fill(pr, new Color(0.06f, 0.06f, 0.09f, 0.94f));
                GUILayout.BeginArea(new Rect(pr.x + 4, pr.y + 4, pr.width - 8, pr.height - 8));
                if (GUILayout.Button("hide panel [Tab]", sBtn)) panelOpen = false;
                panelScroll = GUILayout.BeginScrollView(panelScroll); DrawPanel(); GUILayout.EndScrollView();
                GUILayout.EndArea();
            }
            else if (GUI.Button(new Rect(W - 110, 4, 106, 24), "panel [Tab]")) panelOpen = true;
        }
    }
}
