// Can this avatar stand on the floor?
//
// Lord Zyvrax passed every check the factory had -- 59/59 bone parity,
// clean FBX round trip, Quest `Good`, no SDK alerts -- and rendered
// BELOW the floor on a standalone Quest. Every one of those checks
// compared names, counts or budgets. None asked where the avatar was.
//
// The cause was a viewpoint measured in Blender (Z up) and read as
// Unity (Y up), declaring an eye 10.6 cm BELOW the avatar root. That is
// impossible for a standing humanoid, and nothing noticed because
// nothing looked.
//
// So this asks the questions a person would ask of a rendered body:
// are the feet near the ground, is the mesh above it, are the hips
// above the feet, is the head above the hips, and is the eye somewhere
// between the hips and the top of the head.
//
// EVERY THRESHOLD IS A RATIO OF THE AVATAR'S OWN HEIGHT. A factory
// that hard-codes 1.9 metres works for exactly one avatar, and the
// next one it passes will be the next one below the floor.
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using VRC.SDK3.Avatars.Components;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        //: How far the lowest FOOT BONE may sit from the root, as a
        //: fraction of height.
        //:
        //: DO NOT TIGHTEN THIS WITHOUT READING THE NEXT PARAGRAPH. It
        //: was tightened to 0.005f on the theory that a 0.12 tolerance
        //: (0.2499m at this avatar's height) was absurdly loose and had
        //: let a floor defect through. Measuring the Blender master
        //: settled it the other way:
        //:
        //:     LeftFoot  head_z = 120.550mm   <- the ANKLE joint
        //:     LeftToes  tail_z =  18.000mm
        //:     mesh min_z =  0.0mm            <- the sole, on the floor
        //:
        //: `BoneY(animator, HumanBodyBones.LeftFoot)` reads the ANKLE,
        //: and an ankle belongs roughly a tenth of the body's height off
        //: the ground. This avatar is placed correctly -- its sole is at
        //: exactly zero. A 0.005f tolerance would refuse every correctly
        //: built humanoid, this one included.
        //:
        //: The real weakness here is the CHOICE OF BONE, not the number:
        //: asking "is this avatar standing on the floor" by measuring
        //: the ankle cannot distinguish a tall ankle from a floating
        //: body. The honest fix is to measure the lowest foot-chain
        //: bone (toes) or the mesh sole, and that is a change to what is
        //: measured rather than to how much slack it gets.
        private const float FootToleranceOfHeight = 0.12f;

        //: How far the renderer's AABB may hang below the root. WIDE,
        //: on purpose. A SkinnedMeshRenderer's bounds are a
        //: conservative culling volume, not a silhouette: this avatar
        //: measures 1.9003m in Blender and 2.0828m as a renderer AABB,
        //: with 13.7cm of padding below the root. Judging placement in
        //: centimetres from a padded box produces false accusations,
        //: so this only catches an avatar in the wrong place entirely.
        private const float MeshToleranceOfHeight = 0.25f;

        //: The eye must be in the upper part of the body, but avatars
        //: are not all humans -- wide enough to admit a long muzzle or
        //: a tall crown, narrow enough to catch a viewpoint at the
        //: ankles.
        private const float EyeMinOfHeight = 0.40f;
        private const float EyeMaxOfHeight = 1.15f;

        // The opt-in wrapper also gets a final readback after Humanoid and
        // descriptor construction. Legacy manifests retain their old checks.
        private static JsonObj SourcePlacementFinalFacts(GameObject root, MSourcePlacement placement)
        {
            if (placement == null) return new JsonObj().Set("declared",false);
            try
            {
                var y=SoleMin(SolePoints(root));
                SoleNeed(root.transform.position.Equals(Vector3.zero)
                    && root.transform.rotation.Equals(Quaternion.identity)
                    && root.transform.lossyScale.Equals(Vector3.one)
                    && Mathf.Abs(y)<=SourceSoleEpsilon,"assembled source sole is not on the floor root");
                return new JsonObj().Set("declared",true).Set("readback_passed",true)
                    .Set("actual_min_y",y).Set("method","EVALUATED_NEUTRAL_MESH_VERTICES");
            }
            catch (System.Exception ex)
            {
                Errors.Add("PLACEMENT: " + ex.Message);
                return new JsonObj().Set("declared",true).Set("readback_passed",false).Set("error",ex.Message);
            }
        }

        /// <summary>
        /// Where the avatar actually is, and whether that is possible.
        /// </summary>
        private static JsonObj PlacementFacts(GameObject root)
        {
            var facts = new JsonObj();
            var animator = root.GetComponent<Animator>();
            if (animator == null || !animator.isHuman)
            {
                return facts.Set("checked", false)
                    .Set("why", "not a humanoid, so there is no "
                                + "expected relationship to a floor");
            }

            var rootY = root.transform.position.y;
            var bounds = RenderedBounds(root);
            if (bounds == null)
            {
                return facts.Set("checked", false)
                    .Set("why", "no rendered geometry to place");
            }
            var box = bounds.Value;

            var hips = BoneY(animator, HumanBodyBones.Hips);
            var head = BoneY(animator, HumanBodyBones.Head);
            var leftFoot = BoneY(animator, HumanBodyBones.LeftFoot);
            var rightFoot = BoneY(animator, HumanBodyBones.RightFoot);
            var feet = new[] { leftFoot, rightFoot }
                .Where(v => v.HasValue).Select(v => v.Value).ToList();

            var height = box.max.y - box.min.y;
            facts.Set("root_y", rootY)
                 .Set("height", height)
                 .Set("mesh_min_y", box.min.y)
                 .Set("mesh_max_y", box.max.y)
                 .Set("hips_y", hips ?? -999f)
                 .Set("head_y", head ?? -999f)
                 .Set("lowest_foot_y",
                     feet.Count > 0 ? feet.Min() : -999f);

            if (height <= 0.01f)
            {
                Errors.Add("REFUSED: the avatar has no measurable "
                           + "height (" + height + "m)");
                return facts.Set("checked", true).Set("standing", false);
            }

            var problems = new List<string>();

            // 1. THE FEET DECIDE. The skeleton is exact; the renderer
            // AABB is padded. A standing humanoid's lowest foot bone
            // sits just above its root -- ankle height, not metres.
            if (feet.Count > 0)
            {
                var footSlack = height * FootToleranceOfHeight;
                var lowestFoot = feet.Min();
                facts.Set("foot_above_root", lowestFoot - rootY);
                if (lowestFoot < rootY - footSlack)
                {
                    problems.Add(
                        "the lowest foot bone is "
                        + (rootY - lowestFoot) + "m BELOW the avatar "
                        + "root; the body hangs under its own origin "
                        + "and appears under the floor in VRChat");
                }
                if (lowestFoot > rootY + footSlack)
                {
                    problems.Add(
                        "the lowest foot bone is "
                        + (lowestFoot - rootY) + "m above the avatar "
                        + "root, so the avatar floats");
                }
            }

            // 2. A WIDE sanity bound on the rendered volume. See
            // MeshToleranceOfHeight: this is a padded culling box, so
            // it may only catch gross misplacement.
            if (box.min.y < rootY - height * MeshToleranceOfHeight)
            {
                problems.Add(
                    "the rendered bounds reach "
                    + (rootY - box.min.y) + "m below the avatar root, "
                    + "far past what renderer bounds padding explains");
            }
            // 3. Ordinary anatomy, in the order a body has.
            if (hips.HasValue && feet.Count > 0
                && hips.Value <= feet.Min())
            {
                problems.Add("the hips are not above the feet");
            }
            if (head.HasValue && hips.HasValue
                && head.Value <= hips.Value)
            {
                problems.Add("the head is not above the hips");
            }

            // 4. THE ONE THAT WOULD HAVE CAUGHT THIS. The viewpoint
            // is where VRChat puts the player's eye; if it is not in
            // the upper body, the avatar is placed around a point
            // that is not a head.
            var descriptor = root.GetComponent<VRCAvatarDescriptor>();
            if (descriptor != null)
            {
                var eyeY = rootY + descriptor.ViewPosition.y;
                var fraction = (eyeY - rootY) / height;
                facts.Set("viewpoint_y", descriptor.ViewPosition.y)
                     .Set("viewpoint_fraction_of_height", fraction);
                if (fraction < EyeMinOfHeight
                    || fraction > EyeMaxOfHeight)
                {
                    problems.Add(
                        "the viewpoint sits at " + fraction
                        + " of the avatar's height (expected "
                        + EyeMinOfHeight + ".." + EyeMaxOfHeight
                        + "); VRChat aligns the player's eye to this "
                        + "point, so a viewpoint outside the body "
                        + "places the whole avatar wrongly");
                }
                if (eyeY < box.min.y || eyeY > box.max.y)
                {
                    problems.Add(
                        "the viewpoint is outside the rendered mesh "
                        + "bounds entirely");
                }
            }

            facts.Set("checked", true)
                 .Set("standing", problems.Count == 0)
                 .SetStrings("problems", problems);
            foreach (var problem in problems)
            {
                Errors.Add("PLACEMENT: " + problem);
            }
            return facts;
        }

        private static float? BoneY(Animator animator,
                                    HumanBodyBones bone)
        {
            var transform = animator.GetBoneTransform(bone);
            return transform == null
                ? (float?)null : transform.position.y;
        }

        /// <summary>World-space bounds of everything rendered.</summary>
        private static Bounds? RenderedBounds(GameObject root)
        {
            Bounds? total = null;
            foreach (var renderer in root
                         .GetComponentsInChildren<Renderer>(true))
            {
                // MEASURED, not baked. The first version used
                // SkinnedMeshRenderer.BakeMesh and transformed only
                // the bounds CENTRE, leaving the extents in another
                // space -- it reported this 1.9m avatar as 7mm tall
                // while its bones were exactly right. Renderer.bounds
                // is already the world-space AABB and needs no
                // reinterpretation.
                var box = renderer.bounds;
                if (total == null) total = box;
                else
                {
                    var grown = total.Value;
                    grown.Encapsulate(box);
                    total = grown;
                }
            }
            return total;
        }
    }
}
