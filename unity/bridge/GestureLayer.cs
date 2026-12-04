// A custom Gesture playable layer, declared in the manifest and built here.
//
// WHY: the SDK's default Gesture layer (vrc_AvatarV3HandsLayer) plays
// proxy_hands_fist for the Fist gesture. That clip is a PARTIAL curl on any
// Humanoid (the stock robot included) because its muscle values were authored
// against Unity's default muscle ranges. The alternative to widening the
// avatar's Humanoid finger limits (which changes EVERY consumer of those
// muscles: finger tracking, Idle, Rock ...) is an avatar-level Gesture layer
// whose Fist clip carries this model's own muscle values against the DEFAULT
// limits. Every other gesture keeps the SDK's clips.
//
// WHAT IT DOES (rig.gesture_layer):
//   1. COPIES the declared SDK controller into output_folder;
//   2. for every override, finds the states named `state` (any layer, any
//      nesting) and replaces the clip they play with a COPY of that clip whose
//      named finger-muscle curves are rewritten -- only curves the SDK clip
//      already has, only Humanoid hand-finger muscles, nothing else;
//   3. declares the copy on the descriptor: customizeAnimationLayers = true,
//      the Gesture base layer isDefault = false with the copy as controller.
// It never touches the FX layer (Correctives.cs owns that) or any other slot.
// Not declared -> nothing happens and the descriptor is left as it was.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using VRC.SDK3.Avatars.Components;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static readonly Regex GestureStretch = new Regex(
            @"^(Left|Right) (Thumb|Index|Middle|Ring|Little) ([123]) Stretched$");
        private static readonly Regex GestureSpread = new Regex(
            @"^(Left|Right) (Thumb|Index|Middle|Ring|Little) Spread$");

        /// <summary>"Left Index 1 Stretched" -> "LeftHand.Index.1 Stretched"; null when
        /// the name is not a Humanoid hand-finger muscle.</summary>
        internal static string GestureCurveName(string muscle)
        {
            if (muscle == null) return null;
            var m = GestureStretch.Match(muscle);
            if (m.Success)
                return m.Groups[1].Value + "Hand." + m.Groups[2].Value + "."
                       + m.Groups[3].Value + " Stretched";
            m = GestureSpread.Match(muscle);
            if (m.Success)
                return m.Groups[1].Value + "Hand." + m.Groups[2].Value + ".Spread";
            return null;
        }

        private static JsonObj BuildGestureLayer(GameObject root,
            Manifest manifest, VRCAvatarDescriptor descriptor)
        {
            var facts = new JsonObj();
            var spec = manifest.rig == null ? null : manifest.rig.gesture_layer;
            if (spec == null) return facts.Set("declared", false);
            // JsonUtility never leaves a nested [Serializable] null: a
            // manifest with no rig.gesture_layer arrives as an all-empty
            // object. All-empty IS "not declared"; a partly filled one
            // still falls through to the errors below.
            if (string.IsNullOrWhiteSpace(spec.base_controller)
                && string.IsNullOrWhiteSpace(spec.output_folder)
                && (spec.overrides == null || spec.overrides.Length == 0))
            {
                return facts.Set("declared", false);
            }
            facts.Set("declared", true);

            if (string.IsNullOrWhiteSpace(spec.base_controller)
                || string.IsNullOrWhiteSpace(spec.output_folder)
                || !spec.output_folder.StartsWith("Assets/")
                || spec.overrides == null || spec.overrides.Length == 0)
            {
                Errors.Add("rig.gesture_layer needs base_controller, an "
                           + "output_folder under Assets/ and at least one "
                           + "override");
                return facts;
            }
            var baseController = AssetDatabase
                .LoadAssetAtPath<AnimatorController>(spec.base_controller);
            if (baseController == null)
            {
                Errors.Add("rig.gesture_layer.base_controller is not an "
                           + "AnimatorController: " + spec.base_controller);
                return facts;
            }
            foreach (var ov in spec.overrides)
            {
                if (ov == null || string.IsNullOrWhiteSpace(ov.state)
                    || string.IsNullOrWhiteSpace(ov.clip_name)
                    || ov.muscles == null || ov.muscles.Length == 0)
                {
                    Errors.Add("rig.gesture_layer.overrides[] needs state, "
                               + "clip_name and muscles");
                    return facts;
                }
                if (ov.clip_name.StartsWith("proxy_", StringComparison.OrdinalIgnoreCase))
                {
                    // VRChat treats the SDK's proxy_* clips as placeholders it
                    // may recognise by name; an authored clip never borrows one
                    Errors.Add("rig.gesture_layer clip_name '" + ov.clip_name
                               + "' must not start with proxy_");
                    return facts;
                }
                var seen = new HashSet<string>();
                foreach (var mu in ov.muscles)
                {
                    if (mu == null || GestureCurveName(mu.name) == null)
                    {
                        Errors.Add("rig.gesture_layer override '" + ov.state
                                   + "' names '" + (mu == null ? "null" : mu.name)
                                   + "', which is not a Humanoid hand-finger muscle");
                        return facts;
                    }
                    if (!seen.Add(mu.name))
                    {
                        Errors.Add("rig.gesture_layer override '" + ov.state
                                   + "' names '" + mu.name + "' twice");
                        return facts;
                    }
                    if (float.IsNaN(mu.value) || float.IsInfinity(mu.value))
                    {
                        Errors.Add("rig.gesture_layer '" + mu.name
                                   + "' is not a finite number");
                        return facts;
                    }
                }
            }

            EnsureAssetFolder(spec.output_folder);
            var controllerPath = spec.output_folder + "/"
                                 + manifest.avatar.id + "_Gesture.controller";
            AssetDatabase.DeleteAsset(controllerPath);
            if (!AssetDatabase.CopyAsset(spec.base_controller, controllerPath))
            {
                Errors.Add("could not copy " + spec.base_controller + " to "
                           + controllerPath);
                return facts;
            }
            var controller = AssetDatabase
                .LoadAssetAtPath<AnimatorController>(controllerPath);
            if (controller == null)
            {
                Errors.Add("the copied gesture controller could not be loaded");
                return facts;
            }

            var overrideRows = new List<JsonObj>();
            foreach (var ov in spec.overrides)
            {
                var states = new List<AnimatorState>();
                foreach (var layer in controller.layers)
                    CollectGestureStates(layer.stateMachine, ov.state, states);
                if (states.Count == 0)
                {
                    Errors.Add("rig.gesture_layer: no state named '" + ov.state
                               + "' in " + spec.base_controller);
                    return facts;
                }
                // one authored copy per DISTINCT source clip, reused by every
                // state that played it
                var made = new Dictionary<AnimationClip, AnimationClip>();
                var stateRows = new List<JsonObj>();
                foreach (var st in states)
                {
                    var replaced = ReplaceGestureMotion(st.motion, ov, made,
                        spec.output_folder);
                    if (Errors.Count > 0) return facts;
                    st.motion = replaced;
                    stateRows.Add(new JsonObj().Set("state", st.name)
                        .Set("motion", replaced == null ? null : replaced.name));
                }
                foreach (var kv in made)
                {
                    overrideRows.Add(new JsonObj().Set("state", ov.state)
                        .Set("source_clip", AssetDatabase.GetAssetPath(kv.Key))
                        .Set("clip", AssetDatabase.GetAssetPath(kv.Value))
                        .Set("muscles", ov.muscles.Length)
                        .SetObjects("states", stateRows));
                }
            }
            EditorUtility.SetDirty(controller);
            AssetDatabase.SaveAssets();

            // --- the descriptor's Gesture slot -----------------------------
            descriptor.customizeAnimationLayers = true;
            EnsureDescriptorLayerArrays(descriptor);
            var baseLayers = descriptor.baseAnimationLayers;
            var set = false;
            for (var i = 0; i < baseLayers.Length; i++)
            {
                if (baseLayers[i].type != VRCAvatarDescriptor.AnimLayerType.Gesture)
                    continue;
                baseLayers[i].animatorController = controller;
                baseLayers[i].isDefault = false;
                baseLayers[i].isEnabled = true;
                set = true;
            }
            descriptor.baseAnimationLayers = baseLayers;
            if (!set)
            {
                Errors.Add("the descriptor has no Gesture base animation layer");
                return facts;
            }

            var files = new List<JsonObj>
            {
                new JsonObj().Set("asset", controllerPath)
                    .Set("sha256", Sha256OfAsset(controllerPath)),
            };
            foreach (var path in Directory.GetFiles(spec.output_folder, "*.anim")
                         .Select(f => f.Replace('\\', '/')).OrderBy(f => f))
            {
                files.Add(new JsonObj().Set("asset", path)
                    .Set("sha256", Sha256OfAsset(path)));
            }
            facts.Set("base_controller", spec.base_controller)
                 .Set("controller", controllerPath)
                 .Set("gesture_layer_set", true)
                 .Set("customize_animation_layers", true)
                 .SetObjects("overrides", overrideRows)
                 .SetObjects("files", files)
                 .Set("note", "the Gesture slot points at a COPY of the SDK "
                              + "controller; only the named states' clips differ; "
                              + "whether VRChat plays it is the runtime's claim");
            return facts;
        }

        private static void CollectGestureStates(AnimatorStateMachine sm,
            string name, List<AnimatorState> into)
        {
            foreach (var cs in sm.states)
                if (cs.state != null && cs.state.name == name) into.Add(cs.state);
            foreach (var sub in sm.stateMachines)
                CollectGestureStates(sub.stateMachine, name, into);
        }

        private static Motion ReplaceGestureMotion(Motion motion,
            MGestureOverride ov, Dictionary<AnimationClip, AnimationClip> made,
            string folder)
        {
            var clip = motion as AnimationClip;
            if (clip != null)
            {
                AnimationClip copy;
                if (!made.TryGetValue(clip, out copy))
                {
                    copy = MakeGestureClip(clip, ov,
                        made.Count == 0 ? ov.clip_name
                                        : ov.clip_name + "_" + (made.Count + 1),
                        folder);
                    if (copy == null) return motion;
                    made[clip] = copy;
                }
                return copy;
            }
            var tree = motion as BlendTree;
            if (tree != null)
            {
                var children = tree.children;
                for (var i = 0; i < children.Length; i++)
                    children[i].motion = ReplaceGestureMotion(children[i].motion,
                        ov, made, folder);
                tree.children = children;
                return tree;
            }
            Errors.Add("rig.gesture_layer: state '" + ov.state
                       + "' plays no clip or blend tree");
            return motion;
        }

        private static AnimationClip MakeGestureClip(AnimationClip source,
            MGestureOverride ov, string name, string folder)
        {
            var copy = UnityEngine.Object.Instantiate(source);
            copy.name = name;
            var byCurve = AnimationUtility.GetCurveBindings(copy)
                .Where(b => b.type == typeof(Animator))
                .ToDictionary(b => b.propertyName);
            foreach (var mu in ov.muscles)
            {
                var prop = GestureCurveName(mu.name);
                EditorCurveBinding binding;
                if (!byCurve.TryGetValue(prop, out binding))
                {
                    Errors.Add("rig.gesture_layer: the SDK clip "
                               + AssetDatabase.GetAssetPath(source)
                               + " has no curve '" + prop + "' to override "
                               + "(only existing curves are rewritten)");
                    UnityEngine.Object.DestroyImmediate(copy);
                    return null;
                }
                var curve = AnimationUtility.GetEditorCurve(copy, binding);
                var keys = curve.keys;
                if (keys.Length != 1)
                {
                    Errors.Add("rig.gesture_layer: '" + prop + "' in "
                               + AssetDatabase.GetAssetPath(source) + " has "
                               + keys.Length + " keys; only a constant "
                               + "(one-key) curve can be rewritten");
                    UnityEngine.Object.DestroyImmediate(copy);
                    return null;
                }
                var flat = new AnimationCurve(new Keyframe(keys[0].time, mu.value, 0f, 0f))
                {
                    preWrapMode = curve.preWrapMode,
                    postWrapMode = curve.postWrapMode,
                };
                AnimationUtility.SetEditorCurve(copy, binding, flat);
            }
            var path = folder + "/" + name + ".anim";
            AssetDatabase.DeleteAsset(path);
            AssetDatabase.CreateAsset(copy, path);
            return copy;
        }

        private static void EnsureAssetFolder(string assetFolder)
        {
            var parts = assetFolder.Split('/');
            var cur = parts[0];
            for (var i = 1; i < parts.Length; i++)
            {
                var next = cur + "/" + parts[i];
                if (!AssetDatabase.IsValidFolder(next))
                    AssetDatabase.CreateFolder(cur, parts[i]);
                cur = next;
            }
        }

        /// <summary>A descriptor added by code has no layer arrays (the SDK inspector
        /// creates them on first draw). Same construction as Correctives.cs: five base
        /// layers, three special, every one default and enabled.</summary>
        private static void EnsureDescriptorLayerArrays(VRCAvatarDescriptor descriptor)
        {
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
        }
    }
}
