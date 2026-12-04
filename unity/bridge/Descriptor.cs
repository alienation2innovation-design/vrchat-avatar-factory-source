// The VRC Avatar Descriptor, configured from the manifest.
//
// THE ROTATION TRAP, AND HOW THIS AVOIDS IT
//
// `customEyeLookSettings.eyesLookingUp` and friends store the eye
// bones' LOCAL rotations. The SDK's own inspector produces them by
// rotating the bone in the scene and recording `localRotation`
// (`RecordEyeRotations` in VRCAvatarDescriptorEditor3EyeLook.cs), so
// that is what this does too.
//
// It does NOT decide the sign of the rotation from first principles. A
// rotation is a pseudo-vector and the eye bones' local axes depend on
// how the rig was authored; a sign chosen by reasoning is a sign that
// is wrong half the time, and the failure -- one eye looking up while
// the other looks down -- is invisible in a JSON report full of
// plausible quaternions. Instead both signs are tried, the resulting
// GAZE DIRECTION is measured, and the one that actually moves the eye
// the intended way wins. If neither does, the run fails closed.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEngine;
using VRC.SDK3.Avatars.Components;
using VRC.SDKBase;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static JsonObj ConfigureDescriptor(
            VRCAvatarDescriptor descriptor, GameObject root,
            Manifest manifest)
        {
            var facts = new JsonObj().Set("present", true);
            var spec = manifest.descriptor;
            if (spec == null)
            {
                Errors.Add("the manifest declares no descriptor");
                return facts;
            }

            facts.Set("view_position",
                ConfigureViewPosition(descriptor, spec));
            facts.Set("lip_sync",
                ConfigureLipSync(descriptor, root, spec));
            facts.Set("eye_look",
                ConfigureEyeLook(descriptor, root, spec));
            return facts;
        }

        // -------------------------------------------------------------
        // viewpoint
        // -------------------------------------------------------------

        private static JsonObj ConfigureViewPosition(
            VRCAvatarDescriptor descriptor, MDescriptor spec)
        {
            var facts = new JsonObj();
            if (spec.view_position == null
                || spec.view_position.Length != 3)
            {
                Errors.Add("descriptor.view_position must be three "
                           + "numbers");
                return facts.Set("configured", false);
            }
            var space = string.IsNullOrWhiteSpace(
                spec.view_position_space)
                ? "unity"
                : spec.view_position_space.Trim().ToLowerInvariant();
            var raw = new Vector3(spec.view_position[0],
                spec.view_position[1], spec.view_position[2]);

            Vector3 view;
            if (space == "unity")
            {
                view = raw;
            }
            else if (space == "blender")
            {
                // Blender is Z-up, -Y forward. Unity is Y-up, +Z
                // forward. unity(x, y, z) = blender(x, z, -y).
                view = new Vector3(raw.x, raw.z, -raw.y);
            }
            else
            {
                Errors.Add("descriptor.view_position_space must be "
                           + "'unity' or 'blender', not '" + space
                           + "'");
                return facts.Set("configured", false);
            }

            facts.Set("declared_space", space)
                 .Set("raw_x", raw.x).Set("raw_y", raw.y)
                 .Set("raw_z", raw.z);

            // A VIEWPOINT THAT CANNOT BE. The eye of a standing
            // humanoid is above its root and below the top of its
            // head. The value that put this avatar under the floor
            // declared an eye 10.6 cm BELOW the root, and nothing
            // checked. Bounds are deliberately wide: this refuses the
            // impossible, not the unusual.
            if (view.y < 0.2f || view.y > 3.0f)
            {
                Errors.Add(
                    "REFUSED: descriptor viewpoint y=" + view.y
                    + "m is not a possible eye height for a standing "
                    + "humanoid (expected 0.2m..3.0m above the avatar "
                    + "root). Declared space was '" + space
                    + "'; a Blender triple read as Unity puts the eye "
                    + "below the floor.");
                return facts.Set("configured", false)
                            .Set("x", view.x).Set("y", view.y)
                            .Set("z", view.z);
            }

            descriptor.ViewPosition = view;
            return facts
                .Set("configured", true)
                .Set("x", descriptor.ViewPosition.x)
                .Set("y", descriptor.ViewPosition.y)
                .Set("z", descriptor.ViewPosition.z);
        }

        // -------------------------------------------------------------
        // lip sync
        // -------------------------------------------------------------

        private static JsonObj ConfigureLipSync(
            VRCAvatarDescriptor descriptor, GameObject root,
            MDescriptor spec)
        {
            var facts = new JsonObj();
            var lip = spec.lip_sync;
            if (lip == null || string.IsNullOrEmpty(lip.mode))
            {
                Warnings.Add("no lip sync declared");
                return facts.Set("configured", false);
            }

            VRC_AvatarDescriptor.LipSyncStyle style;
            try
            {
                style = (VRC_AvatarDescriptor.LipSyncStyle)Enum.Parse(
                    typeof(VRC_AvatarDescriptor.LipSyncStyle),
                    lip.mode, false);
            }
            catch (Exception)
            {
                Errors.Add("not a LipSyncStyle: " + lip.mode);
                return facts.Set("configured", false);
            }
            descriptor.lipSync = style;
            facts.Set("mode", style.ToString());

            // `configured` has always meant "the enum was applied". It is
            // NOT "speech works": Default binds no viseme renderer and no
            // shape list, so `functional_binding` stays false for every
            // mode but a complete VisemeBlendShape, and `verified` is false
            // until a live inspection of the original renderers says so.
            facts.Set("functional_binding", false).Set("verified", false);
            if (style != VRC_AvatarDescriptor.LipSyncStyle
                    .VisemeBlendShape)
            {
                return facts.Set("configured", true)
                    .Set("note", "mode " + style + " binds no viseme "
                         + "renderer or shapes; not a functional "
                         + "VisemeBlendShape lip sync");
            }

            var renderer = FindSkinnedMesh(root, lip.mesh);
            if (renderer == null)
            {
                Errors.Add("lip sync mesh not found: " + lip.mesh);
                return facts.Set("configured", false);
            }
            descriptor.VisemeSkinnedMesh = renderer;
            facts.Set("mesh", lip.mesh);

            if (lip.viseme_blend_shapes == null
                || lip.viseme_blend_shapes.Length != 15)
            {
                Errors.Add("VisemeBlendShape needs exactly 15 visemes; "
                           + "the manifest declares "
                           + (lip.viseme_blend_shapes == null
                               ? 0 : lip.viseme_blend_shapes.Length));
                return facts.Set("configured", false);
            }

            var mesh = renderer.sharedMesh;
            var mapped = new List<JsonObj>();
            foreach (var shape in lip.viseme_blend_shapes)
            {
                var index = mesh.GetBlendShapeIndex(shape);
                if (index < 0)
                {
                    Errors.Add("viseme blendshape missing from "
                               + lip.mesh + ": " + shape);
                }
                mapped.Add(new JsonObj()
                    .Set("viseme", shape)
                    .Set("blend_shape_index", index));
            }
            if (Errors.Count > 0)
            {
                return facts.SetObjects("visemes", mapped)
                    .Set("configured", false);
            }

            descriptor.VisemeBlendShapes =
                (string[])lip.viseme_blend_shapes.Clone();
            return facts
                .SetObjects("visemes", mapped)
                .Set("viseme_count", mapped.Count)
                .Set("functional_binding", true)
                .Set("configured", true);
        }

        // -------------------------------------------------------------
        // eye look and blinking
        // -------------------------------------------------------------

        private static JsonObj ConfigureEyeLook(
            VRCAvatarDescriptor descriptor, GameObject root,
            MDescriptor spec)
        {
            var facts = new JsonObj();
            var eye = spec.eye_look;
            if (eye == null || !eye.enabled)
            {
                descriptor.enableEyeLook = false;
                return facts.Set("enabled", false)
                    .Set("configured", false).Set("verified", false)
                    .Set("note", "automatic Eye Look is disabled by "
                         + "the manifest; the eyes will not track");
            }

            var left = FindChild(root, eye.left_eye_bone);
            var right = FindChild(root, eye.right_eye_bone);
            if (left == null || right == null)
            {
                Errors.Add("eye bone not found: "
                           + (left == null ? eye.left_eye_bone
                               : eye.right_eye_bone));
                return facts.Set("enabled", false);
            }

            descriptor.enableEyeLook = true;
            var settings = descriptor.customEyeLookSettings;
            settings.leftEye = left;
            settings.rightEye = right;

            if (eye.limits == null)
            {
                Errors.Add("descriptor.eye_look.limits is required "
                           + "when eye look is enabled");
                return facts.Set("enabled", false);
            }

            // The head is the frame the eyes move in: pitching about
            // the head's right axis and yawing about its up axis is
            // what "up" and "left" mean on a tilted rig.
            var head = left.parent ?? root.transform;
            var rotations = new JsonObj();

            settings.eyesLookingUp = LookRotations(
                left, right, head, head.right, eye.limits.up,
                eye.limits.up, GazeCheck.Up, rotations, "up");
            settings.eyesLookingDown = LookRotations(
                left, right, head, head.right, eye.limits.down,
                eye.limits.down, GazeCheck.Down, rotations, "down");
            // Looking to the avatar's LEFT: the left eye travels
            // OUTER (temporal), the right eye INNER (nasal).
            settings.eyesLookingLeft = LookRotations(
                left, right, head, head.up, eye.limits.outer,
                eye.limits.inner, GazeCheck.Left, rotations, "left");
            settings.eyesLookingRight = LookRotations(
                left, right, head, head.up, eye.limits.inner,
                eye.limits.outer, GazeCheck.Right, rotations, "right");

            var straight = new VRCAvatarDescriptor
                .CustomEyeLookSettings.EyeRotations
            {
                left = left.localRotation,
                right = right.localRotation,
            };
            settings.eyesLookingStraight = straight;

            facts.Set("enabled", true)
                .Set("left_eye_bone", eye.left_eye_bone)
                .Set("right_eye_bone", eye.right_eye_bone)
                .Set("limits", new JsonObj()
                    .Set("up", eye.limits.up)
                    .Set("down", eye.limits.down)
                    .Set("inner", eye.limits.inner)
                    .Set("outer", eye.limits.outer))
                .Set("rotations", rotations);

            facts.Set("eyelids",
                ConfigureEyelids(ref settings, root, eye));
            descriptor.customEyeLookSettings = settings;
            return facts.Set("configured", Errors.Count == 0)
                        .Set("verified", false);
        }

        private enum GazeCheck { Up, Down, Left, Right }

        /// <summary>
        /// Pose each eye, measure, and keep the sign that worked.
        /// </summary>
        private static VRCAvatarDescriptor.CustomEyeLookSettings
            .EyeRotations LookRotations(
                Transform left, Transform right, Transform head,
                Vector3 axis, float leftDegrees, float rightDegrees,
                GazeCheck check, JsonObj log, string label)
        {
            var result = new VRCAvatarDescriptor.CustomEyeLookSettings
                .EyeRotations();
            var entry = new JsonObj();
            result.left = PoseAndRecord(left, head, axis, leftDegrees,
                check, entry, "left");
            result.right = PoseAndRecord(right, head, axis, rightDegrees,
                check, entry, "right");
            log.Set(label, entry);
            return result;
        }

        private static Quaternion PoseAndRecord(
            Transform eye, Transform head, Vector3 axis, float degrees,
            GazeCheck check, JsonObj log, string which)
        {
            var restLocal = eye.localRotation;
            var restWorld = eye.rotation;

            Quaternion chosen = restLocal;
            float chosenSign = 0f;
            float bestScore = float.NegativeInfinity;

            foreach (var sign in new[] {1f, -1f})
            {
                var delta = Quaternion.AngleAxis(sign * degrees, axis);
                eye.rotation = delta * restWorld;

                // SCORED ON THE ROTATION, NOT ON THE BONE'S OWN +Z.
                // Which way an eye bone's local axes point is a rigging
                // choice; on this rig the bone's forward sits close to
                // the head's UP axis, so scoring `eye.forward` against
                // "up" left almost no margin between the two signs.
                // Applying the same delta to the HEAD's forward asks
                // the question that actually matters -- which way does
                // this rotation carry the gaze -- and is independent of
                // how the eye was authored.
                var moved = delta * head.forward - head.forward;
                var score = GazeScore(check, head, moved);
                if (score > bestScore)
                {
                    bestScore = score;
                    chosenSign = sign;
                    chosen = eye.localRotation;
                }
                eye.localRotation = restLocal;
            }

            // Measured, not assumed: if neither sign moved the gaze the
            // intended way, the rig is not what the manifest thinks and
            // guessing would produce an avatar whose eyes are wrong in a
            // way no report would show.
            if (bestScore <= 0f)
            {
                Errors.Add("could not rotate " + eye.name + " "
                           + check.ToString().ToLowerInvariant()
                           + " by " + degrees
                           + " degrees: neither direction moved the "
                           + "gaze that way");
            }

            log.Set(which + "_degrees", degrees);
            log.Set(which + "_sign", chosenSign);
            log.Set(which + "_gaze_delta", bestScore);
            log.Set(which + "_scored_on",
                "head.forward carried by the rotation");
            return chosen;
        }

        /// <summary>How far the gaze moved the intended way, as a
        /// unit-forward displacement. Positive means correct.</summary>
        private static float GazeScore(GazeCheck check, Transform head,
                                       Vector3 delta)
        {
            switch (check)
            {
                case GazeCheck.Up:
                    return Vector3.Dot(delta, head.up);
                case GazeCheck.Down:
                    return -Vector3.Dot(delta, head.up);
                case GazeCheck.Left:
                    return -Vector3.Dot(delta, head.right);
                default:
                    return Vector3.Dot(delta, head.right);
            }
        }

        private static JsonObj ConfigureEyelids(
            ref VRCAvatarDescriptor.CustomEyeLookSettings settings,
            GameObject root, MEyeLook eye)
        {
            var facts = new JsonObj();
            var type = eye.eyelid_type ?? "None";
            facts.Set("type", type);

            if (type != "Blendshapes")
            {
                settings.eyelidType = type == "Bones"
                    ? VRCAvatarDescriptor.EyelidType.Bones
                    : VRCAvatarDescriptor.EyelidType.None;
                if (type == "Bones")
                {
                    Warnings.Add("eyelid bones are not configured by "
                                 + "this slice");
                }
                return facts.Set("configured", false);
            }

            var renderer = FindSkinnedMesh(root, eye.eyelids_mesh);
            if (renderer == null)
            {
                Errors.Add("eyelid mesh not found: " + eye.eyelids_mesh);
                return facts.Set("configured", false);
            }

            // MEASURED FROM THE SDK'S OWN INSPECTOR: the array is
            // exactly three entries, in this order.
            //   [0] Blink   [1] Looking Up   [2] Looking Down
            var wanted = new[]
            {
                eye.blink_blend_shape,
                eye.looking_up_blend_shape,
                eye.looking_down_blend_shape,
            };
            var labels = new[] {"blink", "looking_up", "looking_down"};
            var indices = new int[3];
            var mapped = new List<JsonObj>();
            for (var i = 0; i < 3; i++)
            {
                var name = wanted[i];
                if (string.IsNullOrEmpty(name))
                {
                    Errors.Add("eyelid blendshape not declared: "
                               + labels[i]);
                    indices[i] = -1;
                    continue;
                }
                var index = renderer.sharedMesh.GetBlendShapeIndex(name);
                if (index < 0)
                {
                    Errors.Add("eyelid blendshape missing from "
                               + eye.eyelids_mesh + ": " + name);
                }
                indices[i] = index;
                mapped.Add(new JsonObj()
                    .Set("slot", labels[i])
                    .Set("blend_shape", name)
                    .Set("index", index));
            }
            settings.eyelidType =
                VRCAvatarDescriptor.EyelidType.Blendshapes;
            settings.eyelidsSkinnedMesh = renderer;
            settings.eyelidsBlendshapes = indices;

            return facts
                .Set("mesh", eye.eyelids_mesh)
                .SetObjects("blend_shapes", mapped)
                .Set("configured", Errors.Count == 0);
        }

        // -------------------------------------------------------------
        // finding things by the names the manifest uses
        // -------------------------------------------------------------

        private static Transform FindChild(GameObject root, string name)
        {
            if (string.IsNullOrEmpty(name)) return null;
            return root.GetComponentsInChildren<Transform>(true)
                .FirstOrDefault(t => t.name == name);
        }

        private static SkinnedMeshRenderer FindSkinnedMesh(
            GameObject root, string name)
        {
            if (string.IsNullOrEmpty(name)) return null;
            var found = root
                .GetComponentsInChildren<SkinnedMeshRenderer>(true)
                .Where(r => r.name == name)
                .ToList();
            if (found.Count > 1)
            {
                // Ambiguity is a failure, not a coin toss.
                Errors.Add("more than one SkinnedMeshRenderer named "
                           + name);
                return null;
            }
            var renderer = found.FirstOrDefault();
            if (renderer != null && renderer.sharedMesh == null)
            {
                Errors.Add("the renderer " + name + " has no mesh");
                return null;
            }
            return renderer;
        }
    }
}
