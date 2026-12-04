// Play-Mode controller simulation: the exact FX controller on the exact prefab, run by the real Animator the way the client runs it (every frame), driven through parameter and toggle sequences, every shape weight
// read back after each step.  Edit-mode Animator.Update does not write a value back to its resting value (measured: it left Toggle_trousers_off at 100 with the layer back in `On`), so a return-to-rest claim
// needs Play Mode.
//
//   Unity.exe -projectPath P -executeMethod AFSimPlay.Start -afController Assets/...controller -afPrefab Assets/...prefab -afCaptureOut DIR      (a window is needed: not -batchmode)
// Output DIR/playsim.json and DIR/DONE.json; the Editor closes when the run ends (the job ending on purpose).
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using VRC.SDK3.Dynamics.Contact.Components;

[InitializeOnLoad]
public static class AFSimPlay
{
    const string Flag = "afsim_pending";
    static AnimatorController ctrl; static Animator anim; static SkinnedMeshRenderer[] smrs; static GameObject go;
    static Queue<(string label, Action act, double secs)> plan = new Queue<(string, Action, double)>();
    static List<object> rows = new List<object>(); static (string label, Action act, double secs) cur; static double until; static int untilFrame, startFrame; static bool started, finished;
    const int MinFrames = 45;       // a step is read only after the Animator has really run this many frames: a background Editor window does not tick at the rate the clock suggests
    static Dictionary<string, float> restProx;

    static AFSimPlay()
    {
        if (SessionState.GetBool(Flag, false)) EditorApplication.playModeStateChanged += OnState;
    }

    public static void Start()
    {
        SessionState.SetBool(Flag, true);
        EditorApplication.playModeStateChanged += OnState;
        EditorApplication.isPlaying = true;
    }

    static void OnState(PlayModeStateChange c)
    {
        if (c == PlayModeStateChange.EnteredPlayMode && !started) { started = true; Application.runInBackground = true; Setup(); EditorApplication.update += Tick; }
        if (c == PlayModeStateChange.EnteredEditMode && SessionState.GetBool("afsim_done", false)) { SessionState.SetBool("afsim_done", false); SessionState.SetBool(Flag, false); EditorApplication.Exit(0); }
    }

    static Dictionary<string, float> Read()
    {
        var d = new Dictionary<string, float>();
        foreach (var smr in smrs) for (int i = 0; i < smr.sharedMesh.blendShapeCount; i++) { var n = smr.sharedMesh.GetBlendShapeName(i); if (n.StartsWith("Corr") || n.StartsWith("Toggle_") || n == "Blink") d[n] = smr.GetBlendShapeWeight(i); }
        return d;
    }

    static void Poke(string shape, float v)
    {
        foreach (var smr in smrs) { int i = smr.sharedMesh.GetBlendShapeIndex(shape); if (i >= 0) smr.SetBlendShapeWeight(i, v); }
    }

    static float Max(Dictionary<string, float> w, string pre) { var l = w.Where(kv => kv.Key.StartsWith(pre)).Select(kv => kv.Value).ToList(); return l.Count == 0 ? 0f : l.Max(); }

    static string Where()
    {
        var parts = new List<string>();
        for (int li = 0; li < ctrl.layers.Length; li++)
        {
            var ln = ctrl.layers[li].name;
            if (!(ln.StartsWith("Toggle_trousers") || ln.StartsWith("Toggle_banner") || ln.StartsWith("AF_CorrGate"))) continue;
            var curS = anim.GetCurrentAnimatorStateInfo(li); string sn = "?";
            foreach (var cs in ctrl.layers[li].stateMachine.states) if (curS.IsName(cs.state.name) || curS.IsName(ln + "." + cs.state.name)) sn = cs.state.name;
            parts.Add(ln + "=" + sn + (anim.IsInTransition(li) ? "(transition)" : "") + " w=" + anim.GetLayerWeight(li));
        }
        parts.Add("params trousers=" + anim.GetBool("Toggle_trousers") + " banner=" + anim.GetBool("Toggle_banner") + " AFC_Hip_L=" + anim.GetFloat("AFC_Hip_L").ToString("0.00"));
        return string.Join("; ", parts);
    }

    static void Snap(string label)
    {
        var w = Read();
        var off = w.Where(kv => kv.Key.StartsWith("Toggle_")).ToDictionary(kv => kv.Key, kv => kv.Value);
        rows.Add(new Dictionary<string, object> { { "step", label }, { "CorrB_values", string.Join(", ", w.Where(kv => kv.Key.StartsWith("CorrB_") && kv.Value > 0.5f).Select(kv => kv.Key + "=" + kv.Value.ToString("0"))) }, { "Corr_max", Max(w, "Corr_") }, { "CorrB_max", Max(w, "CorrB_") }, { "Toggle_trousers_off", w.ContainsKey("Toggle_trousers_off") ? w["Toggle_trousers_off"] : -1f },
            { "Toggle_banner_off", w.ContainsKey("Toggle_banner_off") ? w["Toggle_banner_off"] : -1f }, { "Toggles_off_max", off.Count == 0 ? 0f : off.Values.Max() }, { "Toggles_off_nonzero", string.Join(",", off.Where(kv => kv.Value > 0.5f).Select(kv => kv.Key)) }, { "Blink", w.ContainsKey("Blink") ? w["Blink"] : -1f }, { "layer_states", Where() }, { "Toggle_trousers_off_value", w.ContainsKey("Toggle_trousers_off") ? w["Toggle_trousers_off"] : -1f }, { "Corr_Hip90_L", w.ContainsKey("Corr_Hip90_L") ? w["Corr_Hip90_L"] : -1f }, { "CorrB_Hip90_L", w.ContainsKey("CorrB_Hip90_L") ? w["CorrB_Hip90_L"] : -1f } });
    }

    static void Setup()
    {
        ctrl = AssetDatabase.LoadAssetAtPath<AnimatorController>(AFCapture.Arg("-afController", ""));
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", ""));
        go = (GameObject)UnityEngine.Object.Instantiate(prefab);
        go.name = "AF_CONTROLLER_ONLY_SIMULATION_CLONE__NOT_THE_AVATAR";       // a diagnostic clone with no Humanoid avatar (anim.avatar = null): it exists only during this Play Mode run, is never saved, and is destroyed on exit
        go.hideFlags = HideFlags.HideAndDontSave;
        // CONTROLLER-ONLY: the SDK's contact components would overwrite the AFC_* parameters every frame (the real client does this; here the parameters are driven by hand to test the CONTROLLER).  Removed from the clone only.
        foreach (var c in go.GetComponentsInChildren<VRCContactReceiver>(true)) UnityEngine.Object.Destroy(c);
        foreach (var c in go.GetComponentsInChildren<VRCContactSender>(true)) UnityEngine.Object.Destroy(c);
        anim = go.GetComponent<Animator>(); anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; anim.avatar = null; anim.runtimeAnimatorController = ctrl; anim.Rebind();
        smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        restProx = ctrl.parameters.Where(p => p.name.StartsWith("AFC_")).ToDictionary(p => p.name, p => p.defaultFloat);
        Action<float> prox = v => { foreach (var k in restProx.Keys) anim.SetFloat(k, v); };
        Action rest = () => { foreach (var kv in restProx) anim.SetFloat(kv.Key, kv.Value); };
        Action<string, bool> tog = (n, v) => anim.SetBool(n, v);
        Action<string, Action, double> add = (l, a, s) => plan.Enqueue((l, a, s));
        add("1 rest", rest, 0.8);
        add("2 drive high (both hips and knees)", () => prox(0.65f), 0.6);
        add("3 trousers OFF while driven", () => tog("Toggle_trousers", false), 0.6);
        add("4 trousers ON again, still driven", () => tog("Toggle_trousers", true), 0.6);
        add("5 banner OFF while driven", () => tog("Toggle_banner", false), 0.6);
        add("6 banner ON again, still driven", () => tog("Toggle_banner", true), 0.6);
        add("7 both OFF while driven", () => { tog("Toggle_trousers", false); tog("Toggle_banner", false); }, 0.6);
        add("8 both OFF, drive back to rest", rest, 0.6);
        add("9 both ON at rest (must be exactly rest)", () => { tog("Toggle_trousers", true); tog("Toggle_banner", true); }, 0.6);
        add("10 driven, both OFF then ON as the drive returns", () => { prox(0.65f); tog("Toggle_trousers", false); tog("Toggle_banner", false); }, 0.4);
        add("10b ... both ON and the drive returns together", () => { tog("Toggle_trousers", true); tog("Toggle_banner", true); rest(); }, 0.8);
        // ASYMMETRIC MOVEMENT (the pair layer: banner keys depend on BOTH hips): one hip driven to its 90 degree proximity while the other rests, toggles off and on in that state, then the other hip, then back to rest
        Action<float, float> hips = (l, r) => { rest(); anim.SetFloat("AFC_Hip_L", l); anim.SetFloat("AFC_Hip_R", r); };
        float hRest = restProx.ContainsKey("AFC_Hip_L") ? restProx["AFC_Hip_L"] : 0.24f, h90 = 0.468f, h109 = 0.569f;
        add("A1 left hip at 90 only, knee straight (expect CorrB_LRaise: the straight-leg target)", () => hips(h90, hRest), 0.7);
        add("A1k left hip at 90 with the left knee bent (expect CorrB_LSit: the seated target)", () => { hips(h90, hRest); anim.SetFloat("AFC_Knee_L", 0.65f); }, 0.7);
        add("A1r back to the left hip only, knee straight (CorrB_LRaise again)", () => hips(h90, hRest), 0.7);
        add("A2 banner OFF while the left hip is high (every CorrB must read 0)", () => tog("Toggle_banner", false), 0.6);
        add("A3 banner ON again, left hip still high (CorrB_LRaise back)", () => tog("Toggle_banner", true), 0.7);
        add("A4 trousers OFF then ON while the left hip is high", () => tog("Toggle_trousers", false), 0.5);
        add("A4b ... trousers ON", () => tog("Toggle_trousers", true), 0.7);
        add("A5 right hip at 109 only (expect CorrB_RCrouch)", () => hips(hRest, h109), 0.7);
        add("A6 both hips at 90 (expect CorrB_Sit)", () => hips(h90, h90), 0.7);
        add("A7 banner OFF in the middle of the move from the left hip to the right hip", () => { hips(h90, hRest); tog("Toggle_banner", false); }, 0.4);
        add("A7b ... the right hip takes over while OFF (every CorrB must read 0)", () => hips(hRest, h90), 0.5);
        add("A7c ... banner ON with the right hip high, knee straight (CorrB_RRaise)", () => tog("Toggle_banner", true), 0.7);
        add("A7k ... the right knee bent as well (expect CorrB_RSit)", () => anim.SetFloat("AFC_Knee_R", 0.65f), 0.7);
        add("A8 back to rest, everything ON (must be exactly rest)", () => rest(), 0.8);
        foreach (var p in ctrl.parameters.Where(q => q.name.StartsWith("Toggle_") && q.type == AnimatorControllerParameterType.Bool).ToList())
        {
            var n = p.name;
            add("11 " + n + " OFF", () => tog(n, false), 0.4);
            add("11 " + n + " ON (every other toggle untouched, at rest)", () => tog(n, true), 0.4);
        }
        add("12 all toggles ON at rest (must be exactly rest)", () => { }, 0.5);
        // POISON PROBE: with the controller at rest, set stale values by hand and see whether the running Animator drives them back
        add("P1 poison: Toggle_trousers_off=55, Corr_Hip90_L=70, CorrB_Hip90_L=70 set by hand at rest", () => { Poke("Toggle_trousers_off", 55f); Poke("Corr_Hip90_L", 70f); Poke("CorrB_Hip90_L", 70f); }, 0.3);
        add("P2 ... after the Animator has run", () => { }, 0.6);
        // ISOLATION: the same trousers OFF -> ON cycle with groups of layers switched off, to find what keeps the weight at 100
        Action<string[], float> setLayers = (prefixes, w) => { for (int li = 0; li < ctrl.layers.Length; li++) if (prefixes.Any(pr => ctrl.layers[li].name.StartsWith(pr))) anim.SetLayerWeight(li, w); };
        add("I0 baseline cycle: trousers OFF", () => tog("Toggle_trousers", false), 0.4);
        add("I0 baseline cycle: trousers ON", () => tog("Toggle_trousers", true), 0.6);
        add("I1 gate layers weight 0, trousers OFF", () => { setLayers(new[] { "AF_CorrGate" }, 0f); tog("Toggle_trousers", false); }, 0.4);
        add("I1 gate layers weight 0, trousers ON", () => tog("Toggle_trousers", true), 0.6);
        add("I2 gate + AFC layers weight 0, trousers OFF", () => { setLayers(new[] { "AFC_" }, 0f); tog("Toggle_trousers", false); }, 0.4);
        add("I2 gate + AFC layers weight 0, trousers ON", () => tog("Toggle_trousers", true), 0.6);
        add("I3 gate + AFC + blink layers weight 0, trousers OFF", () => { setLayers(new[] { "AF_Blink" }, 0f); tog("Toggle_trousers", false); }, 0.4);
        add("I3 ... trousers ON", () => tog("Toggle_trousers", true), 0.6);
        add("I4 every layer but Toggle_trousers weight 0, trousers OFF", () => { for (int li = 0; li < ctrl.layers.Length; li++) anim.SetLayerWeight(li, ctrl.layers[li].name == "Toggle_trousers" ? 1f : 0f); tog("Toggle_trousers", false); }, 0.4);
        add("I4 ... trousers ON", () => tog("Toggle_trousers", true), 0.6);
    }

    static void Tick()
    {
        if (finished) return;
        double now = EditorApplication.timeSinceStartup;
        if (cur.act == null && plan.Count > 0 && until == 0) { cur = plan.Dequeue(); cur.act(); until = now + cur.secs; startFrame = Time.frameCount; return; }
        if (until != 0 && now >= until && Time.frameCount - startFrame >= MinFrames)
        {
            Snap(cur.label + "  [" + (Time.frameCount - startFrame) + " frames]"); until = 0; cur = default;
            if (plan.Count > 0) { cur = plan.Dequeue(); cur.act(); until = EditorApplication.timeSinceStartup + cur.secs; startFrame = Time.frameCount; return; }
            Finish();
        }
    }

    static void Finish()
    {
        finished = true; EditorApplication.update -= Tick;
        // blink over twelve seconds is checked by the edit-mode audit's state data; here the toggles and drivers are what matter
        var outDir = AFCapture.Arg("-afCaptureOut", "afsim"); Directory.CreateDirectory(outDir);
        File.WriteAllText(Path.Combine(outDir, "playsim.json"), AFCapture.MiniJson(new Dictionary<string, object> { { "controller", AFCapture.Arg("-afController", "") }, { "prefab", AFCapture.Arg("-afPrefab", "") }, { "play_mode", true }, { "controller_only_simulation", true }, { "note", "controller-only: the clone has no Humanoid avatar (anim.avatar = null); it says nothing about VRChat contacts or Humanoid motion" }, { "steps", rows } }));
        AFCapture.WriteDone(outDir, 0, "CONTROLLER_ONLY_SIMULATION");
        SessionState.SetBool("afsim_done", true);
        EditorApplication.isPlaying = false;
    }
}
