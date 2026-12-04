// Lip-sync companions: the lower teeth and the tongue follow the SDK's own viseme parameters.
//
// THE PROBLEM. `VRCAvatarDescriptor.lipSync = VisemeBlendShape` binds ONE renderer (`VisemeSkinnedMesh`) and fifteen
// shape names on it. The lower teeth and the tongue are separate objects (docs/LB-FACE1-PC-FACE.md): a shape on the body
// cannot move them, so with the descriptor alone the jaw opens and the teeth stay behind. LB-FACE1 therefore authored an
// IDENTICALLY NAMED companion shape on each of them, "so one FX layer parameter drives all three meshes together".
// Nothing ever built that FX layer; this does.
//
// THE RUNTIME PARAMETER (measured from the installed SDK 3.10.4, Samples/AV3 Demo Assets/.../vrc_AvatarV3FaceLayer.controller):
//   Viseme  int  0..14 in the SDK order sil, PP, FF, TH, DD, kk, CH, SS, nn, RR, aa, E, ih, oh, ou; the SDK's own face layer
//                reads it with `Equals` conditions. The built-in lip sync stays ACTIVE (no tracking-control behaviour is added: a
//                VRCAnimatorTrackingControl that sets Mouth/Jaw to Animation would switch native visemes AND Viseme updates off).
// This builds one controller with one layer: an Any State transition per viseme (Viseme == i, short cross-fade) into a state
// whose motion is ONE clip. No amplitude is invented: `Voice` is microphone loudness, no official source says the native body
// weight is 100*Voice, so nothing here scales by it and nothing claims the companions match the body's weight.
//
// COMPANIONS HAVE 13 ACTIVE VISEMES. Slots 0 (sil) and 1 (PP) may legitimately be absent from a companion mesh (the authored
// anatomy has no sil/PP companion shape). Those two states are explicit zero resets of every viseme shape the companion has, so
// the previous mouth shape cannot stay latched; slots 2..14 are required on every companion or assembly is refused.
// The shape NAMES are whatever the manifest maps to the slots: the SDK's slot order is the contract, not a naming convention.
//
// WHAT THIS DOES NOT CLAIM
//   * The descriptor drives the body from VRChat's continuous viseme weights; an Animator only ever sees the DISCRETE
//     strongest viseme. The companions follow at Viseme resolution with a short cross-fade and may lead or lag the body, and
//     their weight (100) is not measured against the body's. How VRChat smooths the built-in body drive is not reproduced.
//   * Nothing here runs in VRChat. The review can resolve this controller's transitions (AF Review labels that clearly); that the
//     client feeds Viseme into it is the runtime's claim, and the human test is where it is checked.
//
// DECLARED, NOT DISCOVERED: `descriptor.lip_sync.companion_meshes` + `companion_controller`. Absent = nothing built, and the
// report says `declared: false`. Anything declared that cannot be built is an ERROR, never a quiet omission.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using VRC.SDK3.Avatars.Components;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private const string FaceVisemeParameter = "Viseme";
        private const string FaceLayerName = "LZ_FaceVisemes";
        private const float FaceVisemeCrossFade = 0.05f;
        private static readonly string[] FaceVisemeLabels =
        {
            "sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR",
            "aa", "E", "ih", "oh", "ou",
        };

        private static JsonObj BuildFaceFx(
            GameObject root, Manifest manifest,
            VRCAvatarDescriptor descriptor)
        {
            var facts = new JsonObj();
            var lip = manifest.descriptor == null
                ? null : manifest.descriptor.lip_sync;
            if (lip == null || lip.companion_meshes == null
                || lip.companion_meshes.Length == 0)
            {
                return facts.Set("declared", false);
            }
            facts.Set("declared", true);

            if (lip.mode != "VisemeBlendShape"
                || lip.viseme_blend_shapes == null
                || lip.viseme_blend_shapes.Length != 15)
            {
                Errors.Add("descriptor.lip_sync.companion_meshes needs mode "
                           + "VisemeBlendShape and exactly 15 "
                           + "viseme_blend_shapes");
                return facts;
            }
            if (string.IsNullOrEmpty(lip.companion_controller))
            {
                Errors.Add("descriptor.lip_sync.companion_controller (an "
                           + "asset path) is required with companion_meshes");
                return facts;
            }
            if (manifest.rig != null && manifest.rig.correctives != null
                && !string.IsNullOrEmpty(manifest.rig.correctives.driver))
            {
                // One FX slot, one controller. Merging two generated
                // controllers silently is how a layer gets lost.
                Errors.Add("descriptor.lip_sync.companion_meshes and "
                           + "rig.correctives both need the FX layer; "
                           + "merging them is not implemented");
                return facts;
            }
            var fxSlot = FaceFxSlot(descriptor);
            if (fxSlot >= 0
                && descriptor.baseAnimationLayers[fxSlot].animatorController
                   != null)
            {
                Errors.Add("the descriptor's FX layer already carries a "
                           + "controller; the face layer will not replace it");
                return facts;
            }

            var companions = new List<SkinnedMeshRenderer>();
            var present = new List<bool[]>();      // per companion: which of the 15 slots exist on its mesh
            var rows = new List<JsonObj>();
            foreach (var name in lip.companion_meshes)
            {
                var renderer = FindSkinnedMesh(root, name);
                if (renderer == null)
                {
                    Errors.Add("lip sync companion mesh not found: " + name);
                    continue;
                }
                var mapped = new List<JsonObj>();
                var have = new bool[15];
                var neutral = new List<string>();
                for (var i = 0; i < 15; i++)
                {
                    var shape = lip.viseme_blend_shapes[i];
                    var index = renderer.sharedMesh.GetBlendShapeIndex(shape);
                    have[i] = index >= 0;
                    if (index < 0 && i >= 2)
                    {
                        Errors.Add("lip sync companion " + name
                                   + " has no blend shape " + shape
                                   + " (viseme slot " + i + "; only slots "
                                   + "0 and 1 may be absent)");
                    }
                    if (index < 0) neutral.Add(FaceVisemeLabels[i]);
                    mapped.Add(new JsonObj().Set("viseme", shape)
                                            .Set("blend_shape_index", index));
                }
                rows.Add(new JsonObj().Set("mesh", name)
                    .Set("blend_shape_count",
                         renderer.sharedMesh.blendShapeCount)
                    .Set("active_visemes", have.Count(h => h))
                    .SetStrings("neutral_slots", neutral)
                    .SetObjects("visemes", mapped));
                companions.Add(renderer);
                present.Add(have);
            }
            facts.SetObjects("companions", rows);
            if (Errors.Count > 0) return facts;

            var controllerPath = lip.companion_controller;
            EnsureFolder(System.IO.Path.GetDirectoryName(controllerPath));
            if (AssetDatabase.LoadAssetAtPath<AnimatorController>(
                    controllerPath) != null)
            {
                AssetDatabase.DeleteAsset(controllerPath);
            }
            var clipFolder = System.IO.Path.GetDirectoryName(controllerPath)
                .Replace('\\', '/');
            var controller = AnimatorController
                .CreateAnimatorControllerAtPath(controllerPath);
            controller.AddParameter(FaceVisemeParameter,
                AnimatorControllerParameterType.Int);
            controller.AddLayer(FaceLayerName);
            var layers = controller.layers;
            var layerIndex = layers.Length - 1;
            layers[layerIndex].defaultWeight = 1f;
            controller.layers = layers;
            var sm = controller.layers[layerIndex].stateMachine;

            var stateRows = new List<JsonObj>();
            AnimatorState first = null;
            for (var i = 0; i < 15; i++)
            {
                var label = FaceVisemeLabels[i];
                var clip = FaceClip("LZ_Face_Viseme_" + label, root,
                    companions, present, lip.viseme_blend_shapes, i);
                var clipPath = clipFolder + "/" + clip.name + ".anim";
                AssetDatabase.CreateAsset(clip, clipPath);

                var state = sm.AddState("V" + i.ToString("00") + "_" + label);
                state.motion = clip;
                state.writeDefaultValues = true;
                if (first == null) first = state;

                var transition = sm.AddAnyStateTransition(state);
                transition.hasExitTime = false;
                transition.hasFixedDuration = true;
                transition.duration = FaceVisemeCrossFade;
                transition.canTransitionToSelf = false;
                transition.AddCondition(AnimatorConditionMode.Equals, i,
                    FaceVisemeParameter);

                stateRows.Add(new JsonObj().Set("viseme_value", i)
                    .Set("label", label)
                    .Set("shape", lip.viseme_blend_shapes[i])
                    .Set("state", state.name).Set("clip", clipPath));
            }
            sm.defaultState = first;
            EditorUtility.SetDirty(controller);
            AssetDatabase.SaveAssets();

            facts.Set("controller", controllerPath)
                 .Set("layer", FaceLayerName)
                 .Set("viseme_parameter", FaceVisemeParameter)
                 .Set("cross_fade_seconds", FaceVisemeCrossFade)
                 .SetObjects("states", stateRows);

            var set = SetFxController(descriptor, controller);
            facts.Set("fx_layer_set", set);
            if (!set)
            {
                Errors.Add("the descriptor has no FX base animation layer "
                           + "to carry the face layer");
            }
            facts.Set("mechanism",
                "Any State -> Viseme == i -> one clip -> blendShape curves "
                + "on the companion meshes; SDK Viseme (int 0-14); "
                + "native lip sync left active")
                 .Set("limitation",
                "discrete Viseme only: the body is driven by the SDK's "
                + "continuous viseme weights, the companions follow at "
                + "Viseme resolution with a short cross-fade at an "
                + "unmeasured weight; slots 0/1 are zero resets; not "
                + "executed here, runtime behaviour is unverified");
            return facts;
        }

        /// <summary>
        /// One clip: on every companion, every viseme shape the mesh HAS
        /// at 0, except slot `active` at 100 when that slot exists there.
        /// Only existing shapes get curves (a curve for a missing shape is
        /// an error in the animator, not a no-op).
        /// </summary>
        private static AnimationClip FaceClip(
            string name, GameObject root,
            List<SkinnedMeshRenderer> companions, List<bool[]> present,
            string[] shapes, int active)
        {
            var clip = new AnimationClip();
            clip.name = name;
            for (var c = 0; c < companions.Count; c++)
            {
                var path = TransformPath(root.transform,
                                         companions[c].transform);
                for (var i = 0; i < shapes.Length; i++)
                {
                    if (!present[c][i]) continue;
                    clip.SetCurve(path, typeof(SkinnedMeshRenderer),
                        "blendShape." + shapes[i],
                        AnimationCurve.Constant(0f, 1f / 60f,
                            i == active ? 100f : 0f));
                }
            }
            return clip;
        }

        /// <summary>
        /// What the ASSEMBLED prefab's descriptor actually carries, read from
        /// the live component and the assets it points at -- never from the
        /// manifest. Consumed by factory/avatar/facial.built_evidence_problems.
        /// A fact that is absent here is absent from the test report, and the
        /// host treats an absent fact as a refusal.
        /// </summary>
        private static void FaceReadback(
            VRCAvatarDescriptor descriptor, JsonObj facts)
        {
            var body = descriptor.VisemeSkinnedMesh;
            facts.Set("viseme_renderer", body == null ? "" : body.name);
            var names = descriptor.VisemeBlendShapes ?? new string[0];
            facts.SetStrings("viseme_names", names);
            var indices = names.Select(n =>
                body == null || body.sharedMesh == null
                    ? -1 : body.sharedMesh.GetBlendShapeIndex(n)).ToArray();
            facts.SetRaw("viseme_indices",
                "[" + string.Join(",", indices.Select(
                    i => i.ToString()).ToArray()) + "]");

            var eyes = descriptor.customEyeLookSettings;
            facts.Set("eye_left", eyes.leftEye == null ? "" : eyes.leftEye.name);
            facts.Set("eye_right",
                eyes.rightEye == null ? "" : eyes.rightEye.name);
            facts.Set("eye_bones_distinct", eyes.leftEye != null
                && eyes.rightEye != null && eyes.leftEye != eyes.rightEye);
            facts.Set("eye_bones_bound", descriptor.enableEyeLook
                && eyes.leftEye != null && eyes.rightEye != null);
            var lidMesh = eyes.eyelidsSkinnedMesh;
            var lids = eyes.eyelidsBlendshapes ?? new int[0];
            var lidCount = lidMesh == null || lidMesh.sharedMesh == null
                ? 0 : lidMesh.sharedMesh.blendShapeCount;
            var lidsValid = lids.Length == 3
                && lids.All(i => i >= 0 && i < lidCount)
                && lids.Distinct().Count() == 3;
            facts.Set("eyelid_type", eyes.eyelidType.ToString());
            facts.Set("eyelid_renderer", lidMesh == null ? "" : lidMesh.name);
            facts.SetRaw("eyelid_indices",
                "[" + string.Join(",", lids.Select(
                    i => i.ToString()).ToArray()) + "]");
            facts.Set("eyelid_indices_valid", lidsValid);
            facts.Set("eyelids_bound", descriptor.enableEyeLook
                && eyes.eyelidType
                   == VRCAvatarDescriptor.EyelidType.Blendshapes
                && lidMesh != null && lidsValid);

            // the FX slot as the SDK will read it
            var fxEnabled = false;
            var fxDefault = true;
            RuntimeAnimatorController fx = null;
            var layers = descriptor.baseAnimationLayers;
            if (layers != null)
            {
                for (var i = 0; i < layers.Length; i++)
                {
                    if (layers[i].type
                        != VRCAvatarDescriptor.AnimLayerType.FX) continue;
                    fxEnabled = layers[i].isEnabled;
                    fxDefault = layers[i].isDefault;
                    fx = layers[i].animatorController;
                }
            }
            facts.Set("fx_layer_enabled", fxEnabled);
            facts.Set("fx_layer_default", fxDefault);
            facts.Set("fx_controller",
                fx == null ? "" : AssetDatabase.GetAssetPath(fx));
            var ac = fx as AnimatorController;
            var hasParam = ac != null && ac.parameters.Any(
                p => p.name == FaceVisemeParameter
                     && p.type == AnimatorControllerParameterType.Int);
            facts.Set("fx_viseme_parameter", hasParam);
            var faceLayer = false;
            var companions = new SortedSet<string>();
            if (ac != null)
            {
                foreach (var layer in ac.layers)
                {
                    if (layer.name != FaceLayerName) continue;
                    var values = new List<int>();
                    foreach (var t in layer.stateMachine.anyStateTransitions)
                    {
                        foreach (var c in t.conditions)
                        {
                            if (c.parameter == FaceVisemeParameter
                                && c.mode == AnimatorConditionMode.Equals)
                                values.Add((int)c.threshold);
                        }
                    }
                    faceLayer = values.OrderBy(v => v)
                        .SequenceEqual(Enumerable.Range(0, 15));
                }
                foreach (var clip in ac.animationClips)
                {
                    foreach (var binding
                             in AnimationUtility.GetCurveBindings(clip))
                    {
                        if (binding.type != typeof(SkinnedMeshRenderer)
                            || !binding.propertyName.StartsWith("blendShape."))
                            continue;
                        var slash = binding.path.LastIndexOf('/');
                        companions.Add(slash < 0 ? binding.path
                            : binding.path.Substring(slash + 1));
                    }
                }
            }
            facts.Set("fx_face_layer", faceLayer);
            facts.SetStrings("fx_companion_meshes", companions);
        }

        private static int FaceFxSlot(VRCAvatarDescriptor descriptor)
        {
            var layers = descriptor.baseAnimationLayers;
            if (layers == null) return -1;
            for (var i = 0; i < layers.Length; i++)
            {
                if (layers[i].type == VRCAvatarDescriptor.AnimLayerType.FX)
                    return i;
            }
            return -1;
        }

        /// <summary>
        /// Point the descriptor's FX slot at `controller`, creating the
        /// layer arrays the way the SDK inspector does when nothing has
        /// drawn them (the same bootstrap as Correctives.cs).
        /// </summary>
        private static bool SetFxController(
            VRCAvatarDescriptor descriptor, AnimatorController controller)
        {
            descriptor.customizeAnimationLayers = true;
            if (descriptor.baseAnimationLayers == null
                || descriptor.baseAnimationLayers.Length == 0)
            {
                descriptor.baseAnimationLayers = new[]
                {
                    VRCAvatarDescriptor.AnimLayerType.Base,
                    VRCAvatarDescriptor.AnimLayerType.Additive,
                    VRCAvatarDescriptor.AnimLayerType.Gesture,
                    VRCAvatarDescriptor.AnimLayerType.Action,
                    VRCAvatarDescriptor.AnimLayerType.FX,
                }.Select(t => new VRCAvatarDescriptor.CustomAnimLayer
                {
                    type = t, isDefault = true, isEnabled = true,
                    animatorController = null, mask = null,
                }).ToArray();
            }
            if (descriptor.specialAnimationLayers == null
                || descriptor.specialAnimationLayers.Length == 0)
            {
                descriptor.specialAnimationLayers = new[]
                {
                    VRCAvatarDescriptor.AnimLayerType.Sitting,
                    VRCAvatarDescriptor.AnimLayerType.TPose,
                    VRCAvatarDescriptor.AnimLayerType.IKPose,
                }.Select(t => new VRCAvatarDescriptor.CustomAnimLayer
                {
                    type = t, isDefault = true, isEnabled = true,
                    animatorController = null, mask = null,
                }).ToArray();
            }
            var layers = descriptor.baseAnimationLayers;
            var set = false;
            for (var i = 0; i < layers.Length; i++)
            {
                if (layers[i].type != VRCAvatarDescriptor.AnimLayerType.FX)
                    continue;
                layers[i].animatorController = controller;
                layers[i].isDefault = false;
                layers[i].isEnabled = true;
                set = true;
            }
            descriptor.baseAnimationLayers = layers;
            return set;
        }
    }
}
