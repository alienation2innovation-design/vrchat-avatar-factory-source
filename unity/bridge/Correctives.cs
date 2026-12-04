// Corrective blend shapes driven by a VRChat runtime mechanism, and the
// probe that shows the assembled avatar actually drives them.
//
// The Blender corrective stage (lord_z_arm_correctives.py) authors two
// shape keys per side -- the elbow at 90 and at 120 degrees -- and two
// marker bones per side whose distance is a function of the elbow angle
// alone. Blender drives the keys from that distance through a driver.
// Drivers do not travel through an FBX, and VRChat has no elbow-angle
// parameter, so on this side the SAME mechanism is built from the parts
// the VRChat SDK ships and runs:
//
//   * a VRCContactSender on the forearm marker and a VRCContactReceiver
//     (Proximity, local only, self only) on the upper-arm marker, so the
//     receiver writes  p = 1 - d / R  into an animator parameter every
//     frame the avatar is worn, IK or animation alike;
//   * an FX-layer 1D blend tree on that parameter whose thresholds are
//     the proximities the Blender stage measured at 45, 90 and 120
//     degrees, with a clip per threshold setting the corrective weights
//     (zero, the 90 shape, the 120 shape) on every renderer that carries
//     the keys -- Unity interpolates linearly between neighbours and
//     clamps at the ends, exactly the expression the Blender driver
//     evaluates.
//
// DECLARED, NOT DISCOVERED: `manifests/<avatar>.json` names the driver
// document the Blender stage wrote (bones, radius, thresholds, keys,
// renderers) under `rig.correctives`, and this file builds what it says.
//
// THE PROBE. After assembly the LowerArm is rotated in place about the
// flexion axis derived from THIS rig's bone positions (the deformation
// board's own derivation), the support bone is turned by its declared
// share, the marker distance is read off the posed transforms and turned
// into the parameter, the FX controller is evaluated by the Animator,
// the blend-shape weights are read back, and every renderer is baked.
// The baked vertices are written out for `factory.qa.armcorrectives`
// to compare with the corrected frame Blender solved. What this proves:
// the FBX carries the shapes, the controller turns the parameter into
// the right weights, and the assembled avatar's skin at 90 / 120 degrees
// is the corrected skin. What it does not prove, and says so: that
// VRChat's contact system writes the parameter -- that is the runtime's
// claim, and the human test is where it is checked.
//
// Read-only outside its own assets: the probe restores every transform,
// weight and parameter it touched.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using VRC.Dynamics;
using VRC.SDK3.Avatars.Components;
using VRC.SDK3.Dynamics.Contact.Components;

namespace AvatarFactory
{
    [Serializable]
    public class CThreshold
    {
        public string pose;
        public float threshold;
        public string key;
    }

    [Serializable]
    public class CSide
    {
        public string side;
        public string parameter;
        public string receiver_bone;
        public string sender_bone;
        public string tag;
        public CThreshold[] thresholds;
    }

    [Serializable]
    public class CProximity
    {
        public float receiver_radius_mm;
        public float sender_radius_mm;
        public string formula;
    }

    [Serializable]
    public class CPose
    {
        public string pose;
        public float flexion_deg;
    }

    [Serializable]
    public class CDriver
    {
        public string schema;
        public CProximity proximity;
        public CSide[] sides;
        public string[] keys;
        public string[] renderers;
        public CPose[] poses;
        public float support_influence;
    }

    public static partial class Bridge
    {
        private static string MatrixRow(Matrix4x4 m)
        {
            var parts = new List<string>();
            for (var r = 0; r < 4; r++)
                for (var c = 0; c < 4; c++)
                    parts.Add(m[r, c].ToString("R", CultureInfo.InvariantCulture));
            return string.Join(",", parts);
        }

        private static string RepoRootFromManifest(string manifestPath)
        {
            var dir = Path.GetDirectoryName(Path.GetFullPath(manifestPath));
            return Path.GetDirectoryName(dir);
        }

        private static CDriver LoadDriver(Manifest manifest, string manifestPath)
        {
            if (manifest.rig == null || manifest.rig.correctives == null
                || string.IsNullOrEmpty(manifest.rig.correctives.driver))
            {
                return null;
            }
            var path = Path.Combine(RepoRootFromManifest(manifestPath),
                                    manifest.rig.correctives.driver);
            if (!File.Exists(path))
            {
                Errors.Add("rig.correctives.driver is not on disk: " + path);
                return null;
            }
            var driver = JsonUtility.FromJson<CDriver>(File.ReadAllText(path));
            if (driver == null || driver.sides == null || driver.sides.Length == 0)
            {
                Errors.Add("rig.correctives.driver carries no sides: " + path);
                return null;
            }
            return driver;
        }

        private static float Proximity(CDriver driver, float distanceM)
        {
            var d = distanceM * 1000f;
            var r = driver.proximity.receiver_radius_mm;
            var rs = driver.proximity.sender_radius_mm;
            return Mathf.Max(0f, 1f - Mathf.Max(0f, d - rs) / r);
        }

        /// <summary>
        /// The 1D blend tree's own arithmetic: piecewise-linear between
        /// neighbouring thresholds, clamped at the ends. Recorded so the
        /// Animator's answer can be checked against the expression.
        /// </summary>
        private static Dictionary<string, float> TreeWeights(CSide side, float p)
        {
            var rows = side.thresholds.OrderBy(t => t.threshold).ToArray();
            var weights = new Dictionary<string, float>();
            for (var k = 0; k < rows.Length; k++)
            {
                if (string.IsNullOrEmpty(rows[k].key)) continue;
                float w;
                if (p <= rows[0].threshold) w = k == 0 ? 1f : 0f;
                else if (p >= rows[rows.Length - 1].threshold) w = k == rows.Length - 1 ? 1f : 0f;
                else
                {
                    w = 0f;
                    if (k > 0 && p >= rows[k - 1].threshold && p <= rows[k].threshold)
                        w = (p - rows[k - 1].threshold) / Mathf.Max(rows[k].threshold - rows[k - 1].threshold, 1e-9f);
                    if (k < rows.Length - 1 && p >= rows[k].threshold && p <= rows[k + 1].threshold)
                        w = (rows[k + 1].threshold - p) / Mathf.Max(rows[k + 1].threshold - rows[k].threshold, 1e-9f);
                }
                weights[rows[k].key] = w;
            }
            return weights;
        }

        private static JsonObj BuildCorrectives(GameObject root, Manifest manifest,
                                                string manifestPath,
                                                VRCAvatarDescriptor descriptor)
        {
            var facts = new JsonObj();
            var driver = LoadDriver(manifest, manifestPath);
            if (driver == null)
            {
                return facts.Set("declared", false);
            }
            facts.Set("declared", true).Set("driver", manifest.rig.correctives.driver)
                 .Set("schema", driver.schema ?? "");
            var all = root.GetComponentsInChildren<Transform>(true);
            var renderers = root.GetComponentsInChildren<SkinnedMeshRenderer>(true)
                .Where(r => driver.renderers.Contains(r.name)).ToList();
            if (renderers.Count != driver.renderers.Length)
            {
                Errors.Add("rig.correctives: renderers missing: expected "
                           + string.Join(",", driver.renderers) + " found "
                           + string.Join(",", renderers.Select(r => r.name)));
                return facts;
            }
            // every key on every renderer, or nothing
            var keyRows = new List<JsonObj>();
            foreach (var r in renderers)
            {
                foreach (var key in driver.keys)
                {
                    var index = r.sharedMesh.GetBlendShapeIndex(key);
                    keyRows.Add(new JsonObj().Set("renderer", r.name).Set("key", key).Set("index", index));
                    if (index < 0)
                    {
                        Errors.Add("rig.correctives: renderer " + r.name + " has no blend shape " + key);
                    }
                }
            }
            facts.SetObjects("keys", keyRows);
            if (Errors.Count > 0) return facts;

            // --- the contacts ---------------------------------------------
            var contactRows = new List<JsonObj>();
            foreach (var side in driver.sides)
            {
                var receiverT = all.FirstOrDefault(t => t.name == side.receiver_bone);
                var senderT = all.FirstOrDefault(t => t.name == side.sender_bone);
                if (receiverT == null || senderT == null)
                {
                    Errors.Add("rig.correctives: marker bone missing for " + side.side
                               + ": " + side.receiver_bone + " / " + side.sender_bone);
                    continue;
                }
                var sender = senderT.GetComponent<VRCContactSender>()
                             ?? senderT.gameObject.AddComponent<VRCContactSender>();
                sender.shapeType = ContactBase.ShapeType.Sphere;
                sender.radius = driver.proximity.sender_radius_mm / 1000f;
                sender.position = Vector3.zero;
                sender.collisionTags = new List<string> { side.tag };
                var receiver = receiverT.GetComponent<VRCContactReceiver>()
                               ?? receiverT.gameObject.AddComponent<VRCContactReceiver>();
                receiver.shapeType = ContactBase.ShapeType.Sphere;
                receiver.radius = driver.proximity.receiver_radius_mm / 1000f;
                receiver.position = Vector3.zero;
                receiver.collisionTags = new List<string> { side.tag };
                receiver.receiverType = ContactReceiver.ReceiverType.Proximity;
                receiver.parameter = side.parameter;
                receiver.allowSelf = true;
                receiver.allowOthers = false;
                receiver.localOnly = true;
                var d = Vector3.Distance(receiverT.position, senderT.position);
                contactRows.Add(new JsonObj()
                    .Set("side", side.side).Set("parameter", side.parameter)
                    .Set("receiver_path", TransformPath(root.transform, receiverT))
                    .Set("sender_path", TransformPath(root.transform, senderT))
                    .Set("receiver_radius_m", receiver.radius).Set("sender_radius_m", sender.radius)
                    .Set("tag", side.tag).Set("receiver_type", receiver.receiverType.ToString())
                    .Set("local_only", receiver.localOnly).Set("allow_self", receiver.allowSelf)
                    .Set("allow_others", receiver.allowOthers)
                    .Set("rest_distance_mm", RoundF(d * 1000f, 3))
                    .Set("rest_proximity", RoundF(Proximity(driver, d), 5)));
            }
            facts.SetObjects("contacts", contactRows);
            if (Errors.Count > 0) return facts;

            // --- the FX controller: one layer per side, a 1D tree each ----
            var controllerPath = manifest.rig.correctives.controller;
            if (string.IsNullOrEmpty(controllerPath))
            {
                Errors.Add("rig.correctives.controller (an asset path) is required");
                return facts;
            }
            EnsureFolder(Path.GetDirectoryName(controllerPath));
            if (AssetDatabase.LoadAssetAtPath<AnimatorController>(controllerPath) != null)
            {
                AssetDatabase.DeleteAsset(controllerPath);
            }
            var clipFolder = Path.GetDirectoryName(controllerPath).Replace('\\', '/');
            var controller = AnimatorController.CreateAnimatorControllerAtPath(controllerPath);
            var treeRows = new List<JsonObj>();
            foreach (var side in driver.sides)
            {
                controller.AddParameter(side.parameter, AnimatorControllerParameterType.Float);
                controller.AddLayer("LZ_Correctives_" + side.side);
                var layers = controller.layers;
                var layerIndex = layers.Length - 1;
                layers[layerIndex].defaultWeight = 1f;
                controller.layers = layers;
                var sm = controller.layers[layerIndex].stateMachine;
                var tree = new BlendTree();
                tree.name = "LZ_Elbow_" + side.side;
                tree.blendType = BlendTreeType.Simple1D;
                tree.blendParameter = side.parameter;
                tree.useAutomaticThresholds = false;
                tree.hideFlags = HideFlags.HideInHierarchy;
                AssetDatabase.AddObjectToAsset(tree, controller);
                var childRows = new List<JsonObj>();
                foreach (var row in side.thresholds.OrderBy(t => t.threshold))
                {
                    // the clip: every corrective key of this side on every renderer,
                    // 100 for the row's own key, 0 for the others
                    var clip = new AnimationClip();
                    clip.name = "LZ_" + side.side + "_" + row.pose;
                    foreach (var r in renderers)
                    {
                        var path = TransformPath(root.transform, r.transform);
                        foreach (var key in driver.keys)
                        {
                            if (!key.Contains("_" + side.side + "_")) continue;
                            var value = key == row.key ? 100f : 0f;
                            clip.SetCurve(path, typeof(SkinnedMeshRenderer), "blendShape." + key,
                                          AnimationCurve.Constant(0f, 1f / 60f, value));
                        }
                    }
                    var clipPath = clipFolder + "/" + clip.name + ".anim";
                    AssetDatabase.CreateAsset(clip, clipPath);
                    tree.AddChild(clip, row.threshold);
                    childRows.Add(new JsonObj().Set("pose", row.pose).Set("threshold", row.threshold)
                                               .Set("key", row.key ?? "").Set("clip", clipPath));
                }
                var state = sm.AddState("LZ_Elbow_" + side.side);
                state.motion = tree;
                state.writeDefaultValues = true;
                sm.defaultState = state;
                treeRows.Add(new JsonObj().Set("side", side.side).Set("layer", "LZ_Correctives_" + side.side)
                                          .Set("parameter", side.parameter).Set("blend_type", "Simple1D")
                                          .SetObjects("children", childRows));
            }
            EditorUtility.SetDirty(controller);
            AssetDatabase.SaveAssets();
            facts.Set("controller", controllerPath).SetObjects("trees", treeRows);

            // --- the descriptor's FX layer -------------------------------------
            descriptor.customizeAnimationLayers = true;
            // A descriptor added by code has NO layer arrays: the SDK's inspector
            // creates them on first draw, and nothing draws in batch mode. They
            // are created here the way the inspector does -- five base layers,
            // three special, every one default and enabled -- before the FX
            // slot is pointed at the controller.
            if (descriptor.baseAnimationLayers == null || descriptor.baseAnimationLayers.Length == 0)
            {
                descriptor.baseAnimationLayers = new[]
                {
                    VRCAvatarDescriptor.AnimLayerType.Base, VRCAvatarDescriptor.AnimLayerType.Additive,
                    VRCAvatarDescriptor.AnimLayerType.Gesture, VRCAvatarDescriptor.AnimLayerType.Action,
                    VRCAvatarDescriptor.AnimLayerType.FX,
                }.Select(t => new VRCAvatarDescriptor.CustomAnimLayer
                {
                    type = t, isDefault = true, isEnabled = true, animatorController = null, mask = null,
                }).ToArray();
            }
            if (descriptor.specialAnimationLayers == null || descriptor.specialAnimationLayers.Length == 0)
            {
                descriptor.specialAnimationLayers = new[]
                {
                    VRCAvatarDescriptor.AnimLayerType.Sitting, VRCAvatarDescriptor.AnimLayerType.TPose,
                    VRCAvatarDescriptor.AnimLayerType.IKPose,
                }.Select(t => new VRCAvatarDescriptor.CustomAnimLayer
                {
                    type = t, isDefault = true, isEnabled = true, animatorController = null, mask = null,
                }).ToArray();
            }
            var baseLayers = descriptor.baseAnimationLayers;
            var fxSet = false;
            for (var i = 0; i < baseLayers.Length; i++)
            {
                if (baseLayers[i].type != VRCAvatarDescriptor.AnimLayerType.FX) continue;
                baseLayers[i].animatorController = controller;
                baseLayers[i].isDefault = false;
                baseLayers[i].isEnabled = true;
                fxSet = true;
            }
            descriptor.baseAnimationLayers = baseLayers;
            if (!fxSet)
            {
                Errors.Add("the descriptor has no FX base animation layer to carry the correctives");
            }
            facts.Set("fx_layer_set", fxSet)
                 .Set("mechanism", "VRCContactReceiver(Proximity, localOnly, allowSelf) -> animator float -> "
                                   + "FX 1D BlendTree -> blendShape curves; VRC SDK 3.7+ runtime");
            return facts;
        }

        /// <summary>
        /// Pose, drive, evaluate, bake. Writes what the assembled avatar's skin
        /// does at each declared flexion with the FX controller running.
        /// </summary>
        private static JsonObj CorrectiveProbe(GameObject root, Manifest manifest, string manifestPath)
        {
            var facts = new JsonObj();
            var driver = LoadDriver(manifest, manifestPath);
            if (driver == null) return facts.Set("declared", false);
            var controllerPath = manifest.rig.correctives.controller;
            var controller = AssetDatabase.LoadAssetAtPath<AnimatorController>(controllerPath);
            if (controller == null)
            {
                Errors.Add("corrective probe: no controller at " + controllerPath);
                return facts;
            }
            var animator = root.GetComponent<Animator>();
            if (animator == null)
            {
                Errors.Add("corrective probe: the root has no Animator");
                return facts;
            }
            var all = root.GetComponentsInChildren<Transform>(true);
            var renderers = root.GetComponentsInChildren<SkinnedMeshRenderer>(true)
                .Where(r => driver.renderers.Contains(r.name)).ToList();

            // everything this probe touches, remembered
            var saved = all.Select(t => (t, t.localPosition, t.localRotation, t.localScale)).ToList();
            var savedWeights = renderers.ToDictionary(r => r,
                r => Enumerable.Range(0, r.sharedMesh.blendShapeCount).Select(r.GetBlendShapeWeight).ToArray());
            var savedController = animator.runtimeAnimatorController;
            var savedAvatar = animator.avatar;
            var sideRows = new List<JsonObj>();
            try
            {
                // WITHOUT THE HUMANOID AVATAR. A humanoid Animator writes the whole
                // skeleton from muscle space on every Update -- the first probe came
                // back with the hips a metre away and the arm in Unity's neutral --
                // and the FX tree here animates blend shapes only. Evaluated as a
                // generic Animator, the controller touches the weights and nothing else.
                animator.avatar = null;
                animator.runtimeAnimatorController = controller;
                animator.Rebind();
                foreach (var side in driver.sides)
                {
                    var upper = all.FirstOrDefault(t => t.name == side.side + "UpperArm");
                    var lower = all.FirstOrDefault(t => t.name == side.side + "LowerArm");
                    var hand = all.FirstOrDefault(t => t.name == side.side + "Hand");
                    var support = all.FirstOrDefault(t => t.name == side.side + "ElbowSupport");
                    var receiverT = all.FirstOrDefault(t => t.name == side.receiver_bone);
                    var senderT = all.FirstOrDefault(t => t.name == side.sender_bone);
                    if (upper == null || lower == null || hand == null || receiverT == null || senderT == null)
                    {
                        Errors.Add("corrective probe: arm bones missing on " + side.side);
                        continue;
                    }
                    // the flexion axis, from this rig's own rest bones; positive closes the elbow
                    var uDir = (lower.position - upper.position).normalized;
                    var lDir = (hand.position - lower.position).normalized;
                    var axis = Vector3.Cross(uDir, lDir).normalized;
                    var probe = Quaternion.AngleAxis(10f, axis) * (hand.position - lower.position) + lower.position;
                    if (Vector3.Distance(probe, upper.position) > Vector3.Distance(hand.position, upper.position))
                        axis = -axis;
                    var restLower = lower.rotation;
                    var restSupport = support != null ? support.rotation : Quaternion.identity;
                    var poseRows = new List<JsonObj>();
                    // THE REST BAKE FIRST: the same renderers, no pose, no weight. It is
                    // what tells the comparison which frame BakeMesh writes in -- measured
                    // against Blender's rest coordinates, not assumed.
                    var restRows = new List<JsonObj>();
                    foreach (var r in renderers)
                    {
                        var mesh = new Mesh();
                        r.BakeMesh(mesh, true);
                        var toRoot = root.transform.worldToLocalMatrix * r.transform.localToWorldMatrix;
                        var verts = mesh.vertices;
                        var sb = new System.Text.StringBuilder();
                        sb.Append('[');
                        for (var i = 0; i < verts.Length; i++)
                        {
                            var v = toRoot.MultiplyPoint3x4(verts[i]);
                            if (i > 0) sb.Append(',');
                            sb.Append(v.x.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                              .Append(v.y.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                              .Append(v.z.ToString("R", CultureInfo.InvariantCulture));
                        }
                        sb.Append(']');
                        restRows.Add(new JsonObj().Set("renderer", r.name).Set("vertices", verts.Length)
                            .Set("renderer_local_to_root", MatrixRow(toRoot))
                            .SetRaw("positions_m_flat", sb.ToString()));
                        UnityEngine.Object.DestroyImmediate(mesh);
                    }
                    foreach (var pose in driver.poses)
                    {
                        // 1. pose the bones as the board does
                        lower.rotation = Quaternion.AngleAxis(pose.flexion_deg, axis) * restLower;
                        if (support != null)
                            support.rotation = Quaternion.AngleAxis(pose.flexion_deg * driver.support_influence, axis) * restSupport;
                        var d = Vector3.Distance(receiverT.position, senderT.position);
                        var p = Proximity(driver, d);
                        // 2. drive the parameter and let the Animator evaluate the tree
                        animator.SetFloat(side.parameter, p);
                        foreach (var other in driver.sides)
                            if (other.side != side.side) animator.SetFloat(other.parameter, 0f);
                        animator.Update(0f);
                        // the Animator (humanoid) may have written the bones: pose again
                        lower.rotation = Quaternion.AngleAxis(pose.flexion_deg, axis) * restLower;
                        if (support != null)
                            support.rotation = Quaternion.AngleAxis(pose.flexion_deg * driver.support_influence, axis) * restSupport;
                        var expected = TreeWeights(side, p);
                        var weightRows = new List<JsonObj>();
                        var maxMismatch = 0f;
                        foreach (var r in renderers)
                        {
                            foreach (var key in driver.keys)
                            {
                                var idx = r.sharedMesh.GetBlendShapeIndex(key);
                                if (idx < 0) continue;
                                var w = r.GetBlendShapeWeight(idx) / 100f;
                                var e = expected.ContainsKey(key) ? expected[key] : 0f;
                                maxMismatch = Mathf.Max(maxMismatch, Mathf.Abs(w - e));
                                weightRows.Add(new JsonObj().Set("renderer", r.name).Set("key", key)
                                    .Set("animator", RoundF(w, 5)).Set("expression", RoundF(e, 5)));
                            }
                        }
                        // 3. bake every renderer with the driven weights and the posed bones
                        var bakedRows = new List<JsonObj>();
                        foreach (var r in renderers)
                        {
                            var mesh = new Mesh();
                            r.BakeMesh(mesh, true);
                            var toRoot = root.transform.worldToLocalMatrix * r.transform.localToWorldMatrix;
                            var verts = mesh.vertices;
                            var sb = new System.Text.StringBuilder();
                            sb.Append('[');
                            for (var i = 0; i < verts.Length; i++)
                            {
                                var v = toRoot.MultiplyPoint3x4(verts[i]);
                                if (i > 0) sb.Append(',');
                                sb.Append(v.x.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                                  .Append(v.y.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                                  .Append(v.z.ToString("R", CultureInfo.InvariantCulture));
                            }
                            sb.Append(']');
                            bakedRows.Add(new JsonObj().Set("renderer", r.name).Set("vertices", verts.Length)
                                                       .SetRaw("positions_m_flat", sb.ToString()));
                            UnityEngine.Object.DestroyImmediate(mesh);
                        }
                        poseRows.Add(new JsonObj().Set("pose", pose.pose).Set("flexion_deg", pose.flexion_deg)
                            .Set("contact_distance_mm", RoundF(d * 1000f, 3)).Set("proximity", RoundF(p, 5))
                            .Set("animator_vs_expression_max", RoundF(maxMismatch, 5))
                            .SetObjects("weights", weightRows).SetObjects("baked", bakedRows));
                        // back to rest before the next pose
                        animator.SetFloat(side.parameter, 0f);
                        animator.Update(0f);
                        foreach (var s in saved) { s.Item1.localPosition = s.Item2; s.Item1.localRotation = s.Item3; s.Item1.localScale = s.Item4; }
                    }
                    sideRows.Add(new JsonObj().Set("side", side.side)
                        .Set("flex_axis_root", new JsonObj().Set("x", RoundF(axis.x, 6)).Set("y", RoundF(axis.y, 6)).Set("z", RoundF(axis.z, 6)))
                        .Set("lower_arm_head_root", new JsonObj().Set("x", RoundF(root.transform.InverseTransformPoint(lower.position).x, 6))
                                                                  .Set("y", RoundF(root.transform.InverseTransformPoint(lower.position).y, 6))
                                                                  .Set("z", RoundF(root.transform.InverseTransformPoint(lower.position).z, 6)))
                        .SetObjects("rest_baked", restRows)
                        .SetObjects("poses", poseRows));
                }
            }
            finally
            {
                animator.runtimeAnimatorController = savedController;
                animator.avatar = savedAvatar;
                foreach (var s in saved) { s.Item1.localPosition = s.Item2; s.Item1.localRotation = s.Item3; s.Item1.localScale = s.Item4; }
                foreach (var kv in savedWeights)
                    for (var i = 0; i < kv.Value.Length; i++) kv.Key.SetBlendShapeWeight(i, kv.Value[i]);
            }
            facts.Set("declared", true).Set("frame", "root local, metres, Unity axes")
                 .Set("what_this_proves", "the FBX carries the keys; the FX tree turns the contact-derived parameter "
                                         + "into the declared weights; the baked skin at each flexion is what "
                                         + "factory.qa.armcorrectives compares with the Blender-solved frame")
                 .Set("what_it_does_not", "that VRChat's contact system writes the parameter at runtime; "
                                         + "that is the SDK's documented behaviour and the human test's to see")
                 .SetObjects("sides", sideRows);
            return facts;
        }
    }
}
