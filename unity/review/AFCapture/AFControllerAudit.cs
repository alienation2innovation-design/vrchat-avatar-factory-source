// Avatar-agnostic animator-controller audit: for every layer, every state, its Write Defaults flag, its motion (missing / empty / clip with N curves / blend tree with N children), the properties it animates, and the
// transitions between states with their conditions.  It reads only; it changes no asset.  Then, per animated property, WHICH layers write it and with what Write Defaults, so a value that nothing ever writes back to rest
// can be found from the data and not guessed.
//
//   Unity.exe -projectPath P -executeMethod AFControllerAudit.Run -afController Assets/...controller -afCaptureOut DIR
// Output DIR/controller-audit.json and DIR/DONE.json (the Editor closes: that is the job ending on purpose).
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

public static class AFControllerAudit
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "afaudit");
        Directory.CreateDirectory(outDir);
        int code = 0; var log = new Dictionary<string, object>();
        try { Inner(log); if (AFCapture.Arg("-afSimulate", "0") == "1") Simulate(log); if (AFCapture.Arg("-afSweep", "0") == "1") Sweep(log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "controller-audit.json"), AFCapture.MiniJson(log));
        AFCapture.WriteDone(outDir, code, AFCapture.Arg("-afSimulate", "0") == "1" ? "CONTROLLER_ONLY_SIMULATION" : "CONTROLLER_AUDIT_STATIC");
        EditorApplication.Exit(code);
    }

    static List<AnimationClip> Clips(Motion m, List<string> note)
    {
        var l = new List<AnimationClip>();
        if (m is AnimationClip c) l.Add(c);
        else if (m is BlendTree bt) foreach (var ch in bt.children) l.AddRange(Clips(ch.motion, note));
        return l;
    }

    static string Describe(Motion m)
    {
        if (m == null) return "NONE";
        if (m is AnimationClip c) { int n = AnimationUtility.GetCurveBindings(c).Length + AnimationUtility.GetObjectReferenceCurveBindings(c).Length; return n == 0 ? "EMPTY_CLIP:" + c.name : "clip:" + c.name + ":" + n + "_curves"; }
        if (m is BlendTree bt) return "blendtree:" + bt.name + ":" + bt.children.Length + "_children";
        return m.GetType().Name;
    }

    // -afSweep 1 -afSweepParams "LZ_ElbowFlex_Left,LZ_ElbowFlex_Right" -afSweepValues "0.154,0.3,0.4675,0.55,0.635,0.4675,0.154" -afShapePrefix "LZ_Corrective"
    // A generic drive sweep (2026-11-03, for the arm corrective driver whose parameters are not AFC_* and whose keys are not Corr*): the controller as the client runs it, every listed
    // parameter stepped through the listed values in order, and every blend shape whose name starts with the prefix read back after each step. Activation, blending between keys and
    // return to rest are all visible in the one table; the contact receiver that would write the parameter at runtime is NOT exercised here (that is runtime, not an Editor check).
    static void Sweep(Dictionary<string, object> log)
    {
        var ctrl = AssetDatabase.LoadAssetAtPath<AnimatorController>(AFCapture.Arg("-afController", ""));
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", ""));
        if (ctrl == null || prefab == null) throw new Exception("sweep needs -afController and -afPrefab");
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        var anim = go.GetComponent<Animator>();
        anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; anim.avatar = null; anim.runtimeAnimatorController = ctrl; anim.Rebind();
        var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        var prefix = AFCapture.Arg("-afShapePrefix", "LZ_Corrective");
        var names = AFCapture.Arg("-afSweepParams", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        var values = AFCapture.Arg("-afSweepValues", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries).Select(s => float.Parse(s, System.Globalization.CultureInfo.InvariantCulture)).ToList();
        var known = new HashSet<string>(ctrl.parameters.Select(p => p.name));
        log["sweep_params_missing"] = names.Where(n => !known.Contains(n)).ToList();
        var rows = new List<object>();
        foreach (var v in values)
        {
            foreach (var n in names) if (known.Contains(n)) anim.SetFloat(n, v);
            for (float t = 0; t < 0.3f; t += 0.05f) anim.Update(0.05f);
            var w = new Dictionary<string, object>();
            foreach (var smr in smrs) for (int i = 0; i < smr.sharedMesh.blendShapeCount; i++) { var sn = smr.sharedMesh.GetBlendShapeName(i); if (sn.StartsWith(prefix)) w[smr.name + ":" + sn] = smr.GetBlendShapeWeight(i); }
            rows.Add(new Dictionary<string, object> { { "value", v }, { "weights", w } });
        }
        log["sweep"] = rows;
        UnityEngine.Object.DestroyImmediate(go);
    }

    // Run the controller as the client would (no Humanoid avatar, the controller's own parameters) through drive and toggle sequences and read every shape weight back after each step.
    static void Simulate(Dictionary<string, object> log)
    {
        var ctrl = AssetDatabase.LoadAssetAtPath<AnimatorController>(AFCapture.Arg("-afController", ""));
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", ""));
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        var anim = go.GetComponent<Animator>();
        anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; anim.avatar = null; anim.runtimeAnimatorController = ctrl; anim.Rebind();
        var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        Func<Dictionary<string, float>> read = () =>
        {
            var d = new Dictionary<string, float>();
            foreach (var smr in smrs) for (int i = 0; i < smr.sharedMesh.blendShapeCount; i++) { var n = smr.sharedMesh.GetBlendShapeName(i); if (n.StartsWith("Corr") || n.StartsWith("Toggle_") || n == "Blink") d[n] = smr.GetBlendShapeWeight(i); }
            return d;
        };
        Action<float> step = secs => { for (float t = 0; t < secs; t += 0.05f) anim.Update(0.05f); };
        var P = ctrl.parameters; var restProx = P.Where(p => p.name.StartsWith("AFC_")).ToDictionary(p => p.name, p => p.defaultFloat);
        Action<float> prox = v => { foreach (var k in restProx.Keys) anim.SetFloat(k, v); };
        Action restProxNow = () => { foreach (var kv in restProx) anim.SetFloat(kv.Key, kv.Value); };
        var rows = new List<object>();
        Func<string> where = () =>
        {
            var parts = new List<string>();
            for (int li = 0; li < ctrl.layers.Length; li++)
            {
                var ln = ctrl.layers[li].name;
                if (!(ln.StartsWith("Toggle_trousers") || ln.StartsWith("Toggle_banner") || ln.StartsWith("AF_CorrGate"))) continue;
                var cur = anim.GetCurrentAnimatorStateInfo(li); string sn = "?";
                foreach (var cs in ctrl.layers[li].stateMachine.states) if (cur.IsName(ln + "." + cs.state.name) || cur.IsName(cs.state.name)) sn = cs.state.name;
                parts.Add(ln + "=" + sn + (anim.IsInTransition(li) ? "(in transition)" : ""));
            }
            parts.Add("params: trousers=" + anim.GetBool("Toggle_trousers") + " banner=" + anim.GetBool("Toggle_banner"));
            return string.Join("; ", parts);
        };
        Action<string> snap = name =>
        {
            var w = read();
            Func<string, float> mx = pre => { var l = w.Where(kv => kv.Key.StartsWith(pre)).Select(kv => kv.Value).ToList(); return l.Count == 0 ? 0 : l.Max(); };
            rows.Add(new Dictionary<string, object> { { "step", name }, { "Corr_max", mx("Corr_") }, { "CorrB_max", mx("CorrB_") }, { "Toggle_trousers_off", w.ContainsKey("Toggle_trousers_off") ? w["Toggle_trousers_off"] : -1f },
                                                      { "Toggle_banner_off", w.ContainsKey("Toggle_banner_off") ? w["Toggle_banner_off"] : -1f }, { "Toggle_sash_off", w.ContainsKey("Toggle_sash_off") ? w["Toggle_sash_off"] : -1f },
                                                      { "Toggles_off_max", w.Where(kv => kv.Key.StartsWith("Toggle_")).Select(kv => kv.Value).DefaultIfEmpty(0).Max() }, { "Blink", w.ContainsKey("Blink") ? w["Blink"] : -1f }, { "layer_states", where() } });
        };
        restProxNow(); step(0.3f); snap("1 rest");
        prox(0.65f); step(0.3f); snap("2 drive high (both hips and knees)");
        anim.SetBool("Toggle_trousers", false); step(0.3f); snap("3 trousers OFF while driven");
        anim.SetBool("Toggle_trousers", true); step(0.3f); snap("4 trousers ON again, still driven");
        anim.SetBool("Toggle_banner", false); step(0.3f); snap("5 banner OFF while driven");
        anim.SetBool("Toggle_banner", true); step(0.3f); snap("6 banner ON again, still driven");
        anim.SetBool("Toggle_trousers", false); anim.SetBool("Toggle_banner", false); step(0.3f); snap("7 both OFF while driven");
        restProxNow(); step(0.3f); snap("8 both OFF, drive back to rest");
        anim.SetBool("Toggle_trousers", true); anim.SetBool("Toggle_banner", true); step(0.3f); snap("9 both ON at rest (must be exactly rest)");
        prox(0.65f); anim.SetBool("Toggle_trousers", false); anim.SetBool("Toggle_banner", false); step(0.2f); anim.SetBool("Toggle_trousers", true); anim.SetBool("Toggle_banner", true); restProxNow(); step(0.3f); snap("10 both OFF then ON in the same moment as the drive returns");
        // TRACE: weights read after EACH update following a toggle: the lag (if any) is in the read, or in the controller
        {
            prox(0.65f); anim.SetBool("Toggle_trousers", false); step(0.3f);
            anim.SetBool("Toggle_trousers", true);
            var tr = new List<object>();
            for (int i = 0; i < 24; i++) { anim.Update(0.05f); var w = read(); tr.Add("u" + (i + 1) + ": T_off=" + (w.ContainsKey("Toggle_trousers_off") ? w["Toggle_trousers_off"] : -1) + " Corr_Hip90_L=" + (w.ContainsKey("Corr_Hip90_L") ? w["Corr_Hip90_L"] : -1)); }
            log["trace_after_trousers_on"] = tr; restProxNow(); step(0.3f);
        }
        // every toggle once: off then on, at rest and driven
        foreach (var p in P.Where(q => q.name.StartsWith("Toggle_") && q.type == AnimatorControllerParameterType.Bool))
        {
            anim.SetBool(p.name, false); step(0.2f); anim.SetBool(p.name, true); step(0.2f);
        }
        snap("11 every toggle off and on once at rest");
        // blink: sample eight seconds
        float bmax = 0, blast = 0; int blinks = 0; bool inb = false;
        for (float t = 0; t < 12f; t += 0.05f) { anim.Update(0.05f); var w = read(); blast = w.ContainsKey("Blink") ? w["Blink"] : 0; bmax = Mathf.Max(bmax, blast); if (blast > 50f && !inb) { blinks++; inb = true; } if (blast < 5f) inb = false; }
        rows.Add(new Dictionary<string, object> { { "step", "12 blink over 12 s" }, { "Blink_max", bmax }, { "Blink_final", blast }, { "blinks", blinks } });
        log["simulation"] = rows;
        UnityEngine.Object.DestroyImmediate(go);
    }

    static void Inner(Dictionary<string, object> log)
    {
        var ctrl = AssetDatabase.LoadAssetAtPath<AnimatorController>(AFCapture.Arg("-afController", ""));
        if (ctrl == null) throw new Exception("controller not found: " + AFCapture.Arg("-afController", ""));
        log["controller"] = AssetDatabase.GetAssetPath(ctrl);
        var layers = new List<object>(); var writers = new Dictionary<string, List<string>>();
        int wdOn = 0, wdOff = 0, offMissing = 0;
        var offStatesNoClip = new List<string>();
        foreach (var layer in ctrl.layers)
        {
            var lrow = new Dictionary<string, object> { { "layer", layer.name }, { "default_weight", layer.defaultWeight }, { "blending", layer.blendingMode.ToString() } };
            var states = new List<object>();
            foreach (var cs in layer.stateMachine.states)
            {
                var st = cs.state;
                var srow = new Dictionary<string, object> { { "state", st.name }, { "write_defaults", st.writeDefaultValues }, { "motion", Describe(st.motion) }, { "is_default", layer.stateMachine.defaultState == st } };
                if (st.writeDefaultValues) wdOn++; else wdOff++;
                var props = new HashSet<string>();
                foreach (var c in Clips(st.motion, null))
                    foreach (var b in AnimationUtility.GetCurveBindings(c)) props.Add(b.path + "|" + b.propertyName);
                srow["animates"] = props.Count;
                if (!st.writeDefaultValues && (st.motion == null || Describe(st.motion).StartsWith("EMPTY_CLIP") || props.Count == 0)) { offMissing++; offStatesNoClip.Add(layer.name + "/" + st.name); srow["wd_off_without_clip"] = true; }
                foreach (var p in props) { if (!writers.TryGetValue(p, out var w)) writers[p] = w = new List<string>(); w.Add(layer.name + "/" + st.name + (st.writeDefaultValues ? "[WD on]" : "[WD off]")); }
                var tr = new List<object>();
                foreach (var t in st.transitions) tr.Add((t.destinationState != null ? t.destinationState.name : "(exit)") + " when " + string.Join(" & ", t.conditions.Select(cn => cn.parameter + " " + cn.mode + " " + cn.threshold)) + (t.hasExitTime ? " exit " + t.exitTime : ""));
                srow["transitions"] = tr;
                states.Add(srow);
            }
            foreach (var cs in layer.stateMachine.anyStateTransitions) { }
            lrow["states"] = states; layers.Add(lrow);
        }
        log["layers"] = layers;
        log["write_defaults_on_states"] = wdOn; log["write_defaults_off_states"] = wdOff; log["mixed_write_defaults"] = wdOn > 0 && wdOff > 0;
        log["wd_off_states_without_a_clip"] = offStatesNoClip;
        // for every property written by a WD-off state: who else writes it, and does a WD-on writer or default exist to bring it back to rest
        var risk = new List<object>();
        foreach (var kv in writers)
        {
            var offW = kv.Value.Where(x => x.EndsWith("[WD off]")).ToList(); var onW = kv.Value.Where(x => x.EndsWith("[WD on]")).ToList();
            if (offW.Count > 0) risk.Add(new Dictionary<string, object> { { "property", kv.Key }, { "wd_off_writers", offW }, { "wd_on_writers", onW }, { "has_wd_on_writer", onW.Count > 0 } });
        }
        log["properties_written_by_wd_off_states"] = risk;
        // EVERY writer of every property, with the value each clip gives it (first key), so "who else writes this" is answered from the data
        var all = new Dictionary<string, object>();
        foreach (var layer in ctrl.layers)
            foreach (var cs in layer.stateMachine.states)
                foreach (var c in Clips(cs.state.motion, null))
                    foreach (var b in AnimationUtility.GetCurveBindings(c))
                    {
                        var key = b.propertyName + " @ " + b.path;
                        if (!all.TryGetValue(key, out var lst)) all[key] = lst = new List<object>();
                        ((List<object>)lst).Add(layer.name + "/" + cs.state.name + " clip " + c.name + " = " + AnimationUtility.GetEditorCurve(c, b).Evaluate(0f).ToString("0.##") + (cs.state.writeDefaultValues ? " [WD on]" : " [WD off]"));
                    }
        log["all_writers"] = all;
        log["parameters"] = ctrl.parameters.Select(p => p.name + ":" + p.type + ":" + (p.type == AnimatorControllerParameterType.Bool ? p.defaultBool.ToString() : p.defaultFloat.ToString())).ToList();
    }
}
