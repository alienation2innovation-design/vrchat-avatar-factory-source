// AF Review -- keeps the VRChat SDK's dynamics singletons alive across a SCRIPT RELOAD during Play Mode.
//
// ROOT CAUSE (SDK source: Packages/com.vrchat.avatars/.../PhysBoneGrabHelper.cs, plus a reflection/IL scan of VRC.Dynamics.dll):
//   * PhysBoneGrabHelper.Update() calls SetMouseDown(Input.GetMouseButton(0)); on a click it runs
//       grab = PhysBoneManager.Inst.AttemptGrab(...)            (PhysBoneGrabHelper.cs:70)
//   * PhysBoneManager.Inst (and ContactManager.Inst) are plain STATIC fields assigned only in the component's Awake().
//   * The manager GameObject and the grab helper are created once, at scene load, by the SDK's RuntimeInitializeOnLoadMethod entry points
//     (DynamicsSetup.RuntimeInit, AvatarDynamicsSetup.RuntimeInitInitializeEvents / RuntimeInitPhysBoneGrabHelper).
//   * A script reload in Play Mode keeps those scene objects (serialized) but RESETS every static and does not re-run Awake or the
//     RuntimeInitializeOnLoad methods. Result: the manager component exists, Inst == null, the helper still runs Update(), and the first
//     left click throws NullReferenceException. (The review avatars carry no PhysBones at all, so nothing else notices.)
//
// FIX (at the cause): after AF Review re-initialises following a reload, if a manager component exists while its static Inst is null:
// re-deliver Unity's Awake to it (the only place the SDK assigns Inst and builds its containers; needed because the SDK's OnDestroy is not
// reload-safe), destroy the orphaned manager / grab-helper objects, and re-run the SDK's own runtime-init entry points in Unity's order
// (DynamicsSetup.RuntimeInit, AvatarDynamicsSetup.RuntimeInitInitializeEvents, then RuntimeInitPhysBoneGrabHelper). Nothing is disabled, no
// exception is swallowed, no catch-all: a failure throws into the lifecycle (state Failed, shown in the panel). It never runs when the
// singleton is healthy (first Play).
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace AFReview
{
    public partial class AFReviewRig
    {
        const BindingFlags AllStatic = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

        static Type SdkType(string name)
        {
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                if (!asm.GetName().Name.StartsWith("VRC")) continue;
                Type[] ts;
                try { ts = asm.GetTypes(); }
                catch (ReflectionTypeLoadException ex) { Debug.LogWarning("[AFReview] SDK assembly " + asm.GetName().Name + " partially loadable: " + ex.Message); ts = ex.Types.Where(t => t != null).ToArray(); }
                var hit = ts.FirstOrDefault(t => t.Name == name); if (hit != null) return hit;
            }
            return null;
        }

        static bool SelfStaticIsNull(Type t)
        {
            var f = t.GetFields(BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic).FirstOrDefault(x => x.FieldType == t);
            if (f == null) return false;
            var v = f.GetValue(null);
            return v == null || (v is UnityEngine.Object && (UnityEngine.Object)v == null);
        }

        // The postcondition of the repair. A repair that leaves a singleton null is a FAILURE: it throws into Initialize (state Failed, shown in the panel),
        // never a log line followed by a lifecycle that reports itself valid while the first left click throws in PhysBoneGrabHelper.
        internal static void RequireSingletonsRestored(bool restored, string description)
        {
            if (!restored) throw new InvalidOperationException("SDK dynamics repair did not restore the manager singletons: " + description);
        }

        // Returns a one-line description of what it did (also logged when it acted).
        internal string RepairSdkDynamics()
        {
#if UNITY_EDITOR
            if (!Application.isPlaying) return "not playing";
            var mgr = SdkType("PhysBoneManager"); var contact = SdkType("ContactManager"); var helper = SdkType("PhysBoneGrabHelper");
            if (mgr == null) return "VRChat dynamics not present in this project";
            if (SessionState.GetBool("AFReview.sdkRepairOff", false)) return "SDK dynamics repair DISABLED by the test hook (inject sdk-repair-off): reproducing the unrepaired behaviour";
            bool stale = false;
            foreach (var t in new[] { mgr, contact })
                if (t != null && FindObjectsOfType(t).Length > 0 && SelfStaticIsNull(t)) stale = true;
            if (!stale) return "SDK dynamics singletons healthy";

            // 1. A manager orphaned by the reload cannot be destroyed as-is: the SDK's OnDestroy is not reload-safe (NullReferenceException in
            //    ContactManager.OnDestroy on a stale instance), and merely re-running Awake leaves it half-initialised (the scheduler then throws every
            //    frame). So: re-deliver Awake (the ONLY place the SDK assigns Inst and builds the manager's containers) so OnDestroy has what it
            //    expects, destroy the orphans cleanly, and rebuild through the SDK's own entry points.
            var awoken = new List<string>(); int destroyed = 0;
            foreach (var t in new[] { mgr, contact })
            {
                if (t == null) continue;
                var awake = t.GetMethod("Awake", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly);
                if (awake == null) throw new InvalidOperationException("SDK " + t.Name + " has no Awake to re-deliver: the SDK changed, update AFReviewSdkDynamics.cs");
                foreach (var o in FindObjectsOfType(t)) { if (SelfStaticIsNull(t)) { awake.Invoke(o, null); awoken.Add(t.Name); } }
            }
            foreach (var t in new[] { helper, mgr, contact })
                if (t != null) foreach (var o in FindObjectsOfType(t)) { var go = ((Component)o).gameObject; if (go != null) { DestroyImmediate(go); destroyed++; } }
            // 2. the SDK's own entry points, in Unity's order: every BeforeSceneLoad method, then every AfterSceneLoad method
            var entries = new List<KeyValuePair<RuntimeInitializeLoadType, MethodInfo>>();
            foreach (var pair in new[] { new[] { "DynamicsSetup", "RuntimeInit" }, new[] { "AvatarDynamicsSetup", "RuntimeInitInitializeEvents" }, new[] { "AvatarDynamicsSetup", "RuntimeInitPhysBoneGrabHelper" } })
            {
                var t = SdkType(pair[0]); if (t == null) continue;
                var m = t.GetMethods(AllStatic).FirstOrDefault(x => x.Name == pair[1]);
                var attr = m == null ? null : (RuntimeInitializeOnLoadMethodAttribute)m.GetCustomAttributes(typeof(RuntimeInitializeOnLoadMethodAttribute), false).FirstOrDefault();
                if (m != null && attr != null) entries.Add(new KeyValuePair<RuntimeInitializeLoadType, MethodInfo>(attr.loadType, m));
            }
            var ran = new List<string>();
            foreach (var e in entries.Where(x => x.Key == RuntimeInitializeLoadType.BeforeSceneLoad).Concat(entries.Where(x => x.Key == RuntimeInitializeLoadType.AfterSceneLoad)))
            { e.Value.Invoke(null, null); ran.Add(e.Value.DeclaringType.Name + "." + e.Value.Name); }
            var ok = !SelfStaticIsNull(mgr) && (contact == null || !SelfStaticIsNull(contact));
            var msg = "SDK dynamics singletons were STALE after a script reload (Inst == null while the manager objects persisted): re-delivered Awake to " + string.Join(", ", awoken.ToArray()) + ", destroyed " + destroyed + " orphaned objects, re-ran the SDK's own init " + string.Join(", ", ran.ToArray()) + " -> " + (ok ? "PhysBoneManager.Inst set" : "STILL NULL");
            RequireSingletonsRestored(ok, msg);
            Debug.Log("[AFReview] lifecycle: " + msg);
            return msg;
#else
            return "editor only";
#endif
        }
    }
}
