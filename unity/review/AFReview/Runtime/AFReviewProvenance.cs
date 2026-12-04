// AF Review -- instance provenance that SURVIVES Play Mode and script reloads.
//
// PrefabUtility.GetCorrespondingObjectFromSource returns null for an instance in Play Mode (the prefab connection is dropped), so it cannot
// be the proof. The proof here is two independent parts, both fail-closed:
//   1. EDIT-MODE CAPTURE. The scene Builder instantiates the bound prefab and records, on the instance (serialized in the scene), the prefab path
//      it was built from, that prefab FILE's sha256 and a structural FINGERPRINT of the prefab asset.
//   2. LIVE COMPARISON. When a face op runs, the fingerprint is recomputed from the LIVE instance AND from the bound prefab ASSET (loaded fresh from
//      the identity's path) and the three must be equal. A serialized path/hash assertion alone is never accepted: an old scene instance of another
//      prefab, or an instance whose bindings drifted, differs structurally even if someone typed the right path.
// The fingerprint is structural only (no pose): hierarchy relative paths; each SkinnedMeshRenderer's relative path, mesh asset + counts, materials
// and bone count; the Animator's avatar asset; and the VRCAvatarDescriptor's lip sync mode, viseme renderer + 15 names, eye bones, eyelid renderer +
// indices and the FX layer (enabled/default/controller asset), all as RELATIVE hierarchy paths (read by reflection: no SDK reference).
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace AFReview
{
    public class AFReviewProvenance : MonoBehaviour
    {
        public string sourcePrefab, prefabSha256, fingerprintSha256, lineage;

        static string RelPath(Transform root, Transform t)
        {
            if (t == null) return "(null)"; if (t == root) return "."; var parts = new List<string>(); var c = t;
            for (; c != null && c != root; c = c.parent) parts.Add(c.name);
            if (c == null) throw new InvalidOperationException("reference to '" + t.name + "' lies outside the candidate root '" + root.name + "' (a foreign hierarchy; refused, not given a plausible path)");
            parts.Reverse(); return string.Join("/", parts.ToArray());
        }
        static object Mem(object o, string name)
        {
            if (o == null) return null; var t = o.GetType(); const BindingFlags f = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;
            var fi = t.GetField(name, f); if (fi != null) return fi.GetValue(o);
            var pi = t.GetProperty(name, f); return pi != null ? pi.GetValue(o, null) : null;
        }
        static string Q(Quaternion q) { return q.x.ToString("0.#####") + "," + q.y.ToString("0.#####") + "," + q.z.ToString("0.#####") + "," + q.w.ToString("0.#####"); }
        static string F(object o) { return o is float ? ((float)o).ToString("0.#####") : o == null ? "(none)" : o.ToString(); }
        static string Asset(UnityEngine.Object o)
        {
#if UNITY_EDITOR
            return o == null ? "(null)" : AssetDatabase.GetAssetPath(o) + "::" + o.name;
#else
            return o == null ? "(null)" : o.name;
#endif
        }

        /// <summary>Structural description of `root` (live instance or prefab asset): the same function for both, so equal text = same structure.</summary>
        public static string Describe(GameObject rootGo)
        {
            var root = rootGo.transform; var sb = new StringBuilder();
            foreach (var t in rootGo.GetComponentsInChildren<Transform>(true).Select(x => RelPath(root, x)).OrderBy(x => x, StringComparer.Ordinal)) sb.Append("T ").Append(t).Append('\n');
            foreach (var s in rootGo.GetComponentsInChildren<SkinnedMeshRenderer>(true).OrderBy(x => RelPath(root, x.transform), StringComparer.Ordinal))
            {
                var m = s.sharedMesh;
                sb.Append("S ").Append(RelPath(root, s.transform)).Append(" mesh=").Append(Asset(m)).Append(" v=").Append(m == null ? -1 : m.vertexCount).Append(" bs=").Append(m == null ? -1 : m.blendShapeCount)
                  .Append(" rootBone=").Append(RelPath(root, s.rootBone)).Append(" bones=").Append(s.bones == null ? "(null)" : string.Join(",", s.bones.Select(b => RelPath(root, b)).ToArray())).Append(" mats=").Append(string.Join("|", s.sharedMaterials.Select(Asset).ToArray())).Append('\n');
            }
            var an = rootGo.GetComponent<Animator>();
            sb.Append("A avatar=").Append(an == null ? "(none)" : Asset(an.avatar)).Append(" human=").Append(an != null && an.avatar != null && an.avatar.isHuman).Append('\n');
            Component d = null; foreach (var c in rootGo.GetComponents<Component>()) if (c != null && c.GetType().Name == "VRCAvatarDescriptor") d = c;
            if (d == null) { sb.Append("D none\n"); return sb.ToString(); }
            Func<object, string> rp = o => { var tr = o as Transform; if (tr == null) { var cm = o as Component; if (cm != null) tr = cm.transform; } return o == null ? "(null)" : RelPath(root, tr); };
            sb.Append("D lip=").Append(Mem(d, "lipSync")).Append(" visemeMesh=").Append(rp(Mem(d, "VisemeSkinnedMesh"))).Append(" names=").Append(string.Join(",", ((Mem(d, "VisemeBlendShapes") as string[]) ?? new string[0]))).Append('\n');
            var es = Mem(d, "customEyeLookSettings");
            sb.Append("E on=").Append(Mem(d, "enableEyeLook")).Append(" L=").Append(rp(Mem(es, "leftEye"))).Append(" R=").Append(rp(Mem(es, "rightEye")))
              .Append(" lids=").Append(rp(Mem(es, "eyelidsSkinnedMesh"))).Append(" type=").Append(Mem(es, "eyelidType")).Append(" idx=").Append(string.Join(",", ((Mem(es, "eyelidsBlendshapes") as int[]) ?? new int[0]).Select(i => i.ToString()).ToArray())).Append('\n');
            // authored gaze (feature bindings, not pose): the five eye rotation sets, rounded, and the eyeMovement parameters
            foreach (var set in new[] { "eyesLookingStraight", "eyesLookingUp", "eyesLookingDown", "eyesLookingLeft", "eyesLookingRight" })
            {
                var r = Mem(es, set); sb.Append("G ").Append(set);
                foreach (var side in new[] { "left", "right" }) { var q = Mem(r, side); sb.Append(' ').Append(side).Append('=').Append(q is Quaternion ? Q((Quaternion)q) : "(none)"); }
                sb.Append('\n');
            }
            var mv = Mem(es, "eyeMovement"); sb.Append("M confidence=").Append(mv == null ? "(none)" : F(Mem(mv, "confidence"))).Append(" excitement=").Append(mv == null ? "(none)" : F(Mem(mv, "excitement"))).Append('\n');
            var layers = Mem(d, "baseAnimationLayers") as Array;
            if (layers != null) foreach (var l in layers) sb.Append("F ").Append(Mem(l, "type")).Append(" en=").Append(Mem(l, "isEnabled")).Append(" def=").Append(Mem(l, "isDefault")).Append(" ctl=").Append(Asset(Mem(l, "animatorController") as UnityEngine.Object)).Append('\n');
            return sb.ToString();
        }

        public static string Hash(string text) { using (var h = SHA256.Create()) return BitConverter.ToString(h.ComputeHash(Encoding.UTF8.GetBytes(text))).Replace("-", "").ToLowerInvariant(); }

        static string Norm(string p) { return string.IsNullOrEmpty(p) ? "" : p.Replace('\\', '/').Trim(); }

        /// <summary>Called by the scene Builder (edit mode) right after instantiating the prefab: records the source and the prefab asset's own fingerprint.</summary>
        public static void Capture(GameObject instance, string prefabPath, string prefabFileSha256, string lineage)
        {
            var p = instance.GetComponent<AFReviewProvenance>() ?? instance.AddComponent<AFReviewProvenance>();
            p.sourcePrefab = Norm(prefabPath); p.prefabSha256 = prefabFileSha256; p.lineage = lineage;
#if UNITY_EDITOR
            var asset = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
            if (asset == null) throw new Exception("provenance: bound prefab missing: " + prefabPath);
            if (string.IsNullOrEmpty(prefabFileSha256)) throw new Exception("provenance: the bound prefab file hash is unavailable; refusing to capture");
            p.fingerprintSha256 = Hash(Describe(asset));
            var live = Hash(Describe(instance));
            if (live != p.fingerprintSha256) throw new Exception("provenance: the fresh instance does not match its own prefab asset structurally (" + live.Substring(0, 12) + " vs " + p.fingerprintSha256.Substring(0, 12) + ")");
#endif
        }

        /// <summary>The prefab connection as it is RIGHT NOW (a fact, never a substitute for the proof): "missing (...)" or the connected asset path.</summary>
        public static string ConnectionFact(GameObject instance)
        {
#if UNITY_EDITOR
            var conn = PrefabUtility.GetCorrespondingObjectFromSource(instance);
            return conn == null ? "missing (Unity drops the prefab connection in Play Mode)" : AssetDatabase.GetAssetPath(conn);
#else
            return "editor only";
#endif
        }

        /// <summary>
        /// null = the live instance IS the bound prefab (Play Mode safe); otherwise the reason it is refused. Fail closed: a missing record,
        /// a different recorded path, a different prefab file, a prefab connection (if one still exists) naming another prefab, or any structural difference refuses.
        /// </summary>
        public static string Check(GameObject instance, string boundPrefab, string boundPrefabFileSha256)
        {
            var want = Norm(boundPrefab);
            if (want.Length == 0) return "the bound identity names no prefab";
            var p = instance.GetComponent<AFReviewProvenance>();
            if (p == null) return "no edit-mode provenance record on this instance: the scene was not built by the Builder from the bound identity (an old scene?); rebuild it";
            if (Norm(p.sourcePrefab) != want) return "the instance was built from '" + p.sourcePrefab + "' but the bound identity names '" + want + "'";
            if (string.IsNullOrEmpty(boundPrefabFileSha256) || string.IsNullOrEmpty(p.prefabSha256)) return "the bound prefab file hash is unavailable (bound " + (string.IsNullOrEmpty(boundPrefabFileSha256) ? "missing" : "present") + ", recorded " + (string.IsNullOrEmpty(p.prefabSha256) ? "missing" : "present") + "): the comparison cannot be skipped";
            if (p.prefabSha256 != boundPrefabFileSha256) return "the instance was built from prefab bytes " + AFIdentity.Short(p.prefabSha256) + " but the bound prefab file is now " + AFIdentity.Short(boundPrefabFileSha256);
#if UNITY_EDITOR
            var conn = PrefabUtility.GetCorrespondingObjectFromSource(instance);
            if (conn != null && Norm(AssetDatabase.GetAssetPath(conn)) != want) return "the instance's live prefab connection is '" + AssetDatabase.GetAssetPath(conn) + "', not the bound '" + want + "'";
            var asset = AssetDatabase.LoadAssetAtPath<GameObject>(want);
            if (asset == null) return "the bound prefab asset cannot be loaded: " + want;
            string live, bound;
            try { live = Describe(instance); bound = Describe(asset); }
            catch (InvalidOperationException e) { return "structure cannot be described: " + e.Message; }
            if (live != bound)
            {
                var a = live.Split('\n'); var b = bound.Split('\n'); var diff = a.Except(b).Concat(b.Except(a)).Take(4).ToArray();
                return "the live instance differs structurally from the bound prefab asset (renderers/meshes/materials/Animator avatar/descriptor/FX/eye/lid bindings), e.g. " + string.Join(" || ", diff);
            }
            if (Hash(live) != p.fingerprintSha256) return "the live structure no longer matches the fingerprint captured in edit mode";
            return null;
#else
            return "provenance can only be proven in the Unity Editor";
#endif
        }
    }
}
