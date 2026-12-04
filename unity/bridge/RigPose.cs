// What pose Unity thinks this humanoid's NEUTRAL is.
//
// Lord Zyvrax's arms do not track on a standalone Quest. `q10` measured
// the Blender rig and found an A-pose: UpperArm -23.084 degrees from
// horizontal, LowerArm -48.788, elbow bend 26.657, identical on both
// sides and in every build. `g1_armature.json` says so in words too --
// "the modelled A-pose; the mesh was not moved".
//
// That is a fact about BLENDER. On its own it proves nothing about
// Unity, because Unity's humanoid system is allowed to derive its own
// T-pose reference from an arbitrary rest pose -- the FBX importer has
// an Enforce T-Pose step that does exactly that. But this factory does
// not use the importer's humanoid path: `Assemble.BuildHumanoid` calls
// `AvatarBuilder.BuildHumanAvatar` with a `HumanDescription.skeleton`
// captured straight from the imported local transforms, and that call
// runs no alignment step of its own.
//
// A PREMISE I GOT WRONG, AND THE MEASUREMENT THAT CORRECTED IT. The
// first version of this probe zeroed every muscle and asserted the arms
// should come out horizontal. They do not, and they should not: Unity's
// all-zero muscle pose is a RELAXED pose, not a T-pose. Measured across
// the two rest poses this rig has actually had:
//
//     rest -23.084 deg  ->  neutral -57.194   (offset 34.11)
//     rest   0.000 deg  ->  neutral -37.192   (offset 37.19)
//
// The neutral tracks the rest pose at a roughly fixed ~35 degree offset.
// So "neutral is horizontal" was never the right question, and a gate
// built on it would fail every correctly-configured avatar.
//
// What those two rows DO establish is the thing that matters: Unity
// takes the supplied rest pose AS the T-pose reference. Whatever the
// rig rests in, Unity believes is a T-pose. So an A-posed rig tells
// Unity that a 23-degree droop IS the reference, and every retargeted
// animation and IK solve is offset by that angle.
//
// The gates are therefore on the REST pose, which is the input Unity
// trusts:
//
//   rest arms near horizontal  ->  the reference is a real T-pose
//   rest twist near zero       ->  no twist range is spent before any
//                                  animation plays; -0.5268 of it was
//
// The neutral is still recorded, as an observation rather than a
// verdict, because it is what exposed the offset in the first place.
//
// The scene is restored exactly afterwards. A forensic probe that
// leaves the avatar posed would be a probe that ships its own
// measurement into the build.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        //: An arm this far from horizontal in the REST pose is not a
        //: T-pose, and Unity will take it as the reference anyway.
        //: Deliberately loose: the question is "T-pose or the modelled
        //: A-pose", and those are 23 degrees apart, not 2.
        private const float RestArmToleranceDeg = 5.0f;

        //: How much of the twist range a resting arm may have spent
        //: before any animation plays. The published build had spent
        //: 0.5268 of it; a T-posed arm measures 0.0000.
        private const float RestTwistTolerance = 0.1f;

        /// <summary>
        /// JsonObj carries a float overload, not a double one, and
        /// Math.Round(float, int) returns a double. Rounding through
        /// here keeps every recorded angle the same type it was
        /// measured in.
        /// </summary>
        private static float RoundF(float value, int places)
        {
            return (float)Math.Round(value, places);
        }

        private static readonly HumanBodyBones[] ArmBones =
        {
            HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm,
            HumanBodyBones.LeftLowerArm, HumanBodyBones.RightLowerArm,
        };

        //: The bones whose imported rest positions are recorded, for
        //: the Blender-vs-Unity comparison. The whole arm chain,
        //: shoulder to hand, on both sides.
        private static readonly HumanBodyBones[] ArmChainBones =
        {
            HumanBodyBones.LeftShoulder, HumanBodyBones.RightShoulder,
            HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm,
            HumanBodyBones.LeftLowerArm, HumanBodyBones.RightLowerArm,
            HumanBodyBones.LeftHand, HumanBodyBones.RightHand,
        };

        /// <summary>
        /// Each mapped bone's position relative to the avatar root,
        /// in metres, as it stands at the moment of the call.
        /// </summary>
        private static JsonObj BonePositions(GameObject root,
                                             Animator animator,
                                             HumanBodyBones[] bones)
        {
            var rows = new JsonObj();
            foreach (var bone in bones)
            {
                var t = animator.GetBoneTransform(bone);
                if (t == null) continue;
                var local = root.transform.InverseTransformPoint(
                    t.position);
                rows.Set(bone.ToString(), new JsonObj()
                    .Set("x", RoundF(local.x, 6))
                    .Set("y", RoundF(local.y, 6))
                    .Set("z", RoundF(local.z, 6))
                    .Set("path", TransformPath(root.transform, t)));
            }
            // THE HELPER BONES TOO. They are not humanoid slots, so the
            // Animator cannot name them; they are found by the names the
            // Blender stage gave them, and only when present, so a rig
            // without helpers records exactly what it did before.
            foreach (var name in new[] {
                         "LeftElbowSupport", "RightElbowSupport",
                         "LeftLowerArmTwist", "RightLowerArmTwist",
                         // the aim twist helpers and their up objects
                         // (HelperConstraints.cs, kind "aim")
                         "ZLeftLowerArmTwist", "ZRightLowerArmTwist",
                         "ZLeftLowerArmTwistUp", "ZRightLowerArmTwistUp",
                         "ZLeftUpperArmTwist", "ZRightUpperArmTwist",
                         "ZLeftUpperArmTwistUp", "ZRightUpperArmTwistUp" })
            {
                var t = root.GetComponentsInChildren<Transform>(true)
                    .FirstOrDefault(x => x.name == name);
                if (t == null) continue;
                var local = root.transform.InverseTransformPoint(
                    t.position);
                rows.Set(name, new JsonObj()
                    .Set("x", RoundF(local.x, 6))
                    .Set("y", RoundF(local.y, 6))
                    .Set("z", RoundF(local.z, 6))
                    .Set("path", TransformPath(root.transform, t)));
            }
            return rows.Set("frame",
                "avatar root local, metres, Unity axes (Y up, "
                + "Z forward, left-handed)");
        }

        private static string TransformPath(Transform root, Transform t)
        {
            var parts = new List<string>();
            while (t != null && t != root)
            {
                parts.Insert(0, t.name);
                t = t.parent;
            }
            return string.Join("/", parts.ToArray());
        }

        //: The bones the RANGE SWEEP drives and reads. The hands are
        //: here and not in `ArmBones` on purpose: `ArmBones` is what
        //: the REST gates judge, and those gates are about the T-pose
        //: reference Unity adopts, which is an upper/lower arm
        //: question. The sweep asks a different question -- how far
        //: does each joint actually travel -- and the wrist is one of
        //: the joints it was silently failing to measure.
        private static readonly HumanBodyBones[] SweepBones =
        {
            HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm,
            HumanBodyBones.LeftLowerArm, HumanBodyBones.RightLowerArm,
            HumanBodyBones.LeftHand, HumanBodyBones.RightHand,
        };

        /// <summary>
        /// Measure Unity's neutral pose, then put the scene back.
        /// </summary>
        private static JsonObj RigPoseFacts(GameObject root,
                                            Animator animator)
        {
            var facts = new JsonObj().Set("checked", false)
                .Set("measured_on",
                    "live scene transforms as imported (the modelled bind). "
                    + "The HumanDescription.skeleton reference Unity was given "
                    + "is reported under humanoid_reference and, in "
                    + "computed_tpose mode, is a different pose from this one.");
            if (root == null || animator == null || animator.avatar == null
                || !animator.avatar.isHuman)
            {
                return facts.Set("reason",
                    "no valid humanoid Avatar to measure");
            }

            var all = root.GetComponentsInChildren<Transform>(true);
            var savedPos = new List<Vector3>();
            var savedRot = new List<Quaternion>();
            foreach (var t in all)
            {
                savedPos.Add(t.localPosition);
                savedRot.Add(t.localRotation);
            }

            HumanPoseHandler handler = null;
            try
            {
                // AS IMPORTED: the angles the rig actually ships with.
                // This is the pose Unity adopts as its T-pose
                // reference, so it is what the gates below judge.
                var rest = new JsonObj();
                var restAngles =
                    new Dictionary<HumanBodyBones, float>();
                foreach (var bone in ArmBones)
                {
                    var angle = BoneFromHorizontal(animator, bone);
                    if (angle.HasValue)
                    {
                        rest.Set(bone.ToString(),
                            RoundF(angle.Value, 3));
                        restAngles[bone] = angle.Value;
                    }
                }
                facts.Set("rest_arm_from_horizontal_deg", rest);

                // WHERE THE IMPORTED BONES ACTUALLY ARE, in metres,
                // relative to the avatar root, in Unity's own frame,
                // as imported and before anything here is driven.
                // `factory.qa.armgates` compares these against the
                // Blender rest heads of the same bones: the arm
                // correction moved two elbow joints, and a Unity
                // import that silently kept the old bind would pass
                // every rest-angle gate above while wearing the wrong
                // skeleton. The shipped report recorded NO bone
                // positions at all, which is why that gate read
                // UNMEASURED.
                facts.Set("bone_positions_m",
                    BonePositions(root, animator, ArmChainBones));

                handler = new HumanPoseHandler(animator.avatar,
                    root.transform);
                var pose = new HumanPose();
                handler.GetHumanPose(ref pose);

                // CAPTURED BEFORE ANYTHING IS DRIVEN. The neutral
                // measurement below zeroes every muscle in place, so
                // by the time the sweep runs `pose.muscles` no longer
                // holds the rest values. Every comparison in this
                // file is relative to these.
                var restMuscleValues = (float[])pose.muscles.Clone();

                // AND THE BODY ROTATION WITH THEM. The neutral
                // measurement below sets `bodyRotation` to identity on
                // purpose -- it is asking Unity for its own neutral --
                // and the sweep then reused that same `pose` struct.
                // Restoring the muscles without restoring this put
                // every swept pose ~35 degrees away from rest, and
                // that constant WAS the number five of the seven
                // groups reported as their range.
                var restBodyRotation = pose.bodyRotation;

                // The rest pose expressed in MUSCLES. The TWIST is the
                // one to read: a T-posed arm has spent none of its
                // twist range, so it measures 0. The published build
                // measured -0.5268 -- over half of it gone before any
                // animation played, which is how the wrist arrived
                // rotated. Down-Up and Front-Back are NOT expected to
                // be zero: Unity's muscle origin is its relaxed pose,
                // and a T-pose sits ~0.4/0.3 away from it by design.
                var restMuscles = new JsonObj();
                var worstMuscle = 0.0f;
                var worstTwist = 0.0f;
                for (var i = 0; i < pose.muscles.Length; i++)
                {
                    var name = HumanTrait.MuscleName[i];
                    if (name.IndexOf("Arm", StringComparison.Ordinal) < 0)
                    {
                        continue;
                    }
                    restMuscles.Set(name, RoundF(pose.muscles[i], 4));
                    worstMuscle = Mathf.Max(worstMuscle,
                        Mathf.Abs(pose.muscles[i]));
                    if (name.IndexOf("Twist",
                            StringComparison.Ordinal) >= 0)
                    {
                        worstTwist = Mathf.Max(worstTwist,
                            Mathf.Abs(pose.muscles[i]));
                    }
                }
                facts.Set("rest_arm_muscles", restMuscles)
                    .Set("rest_arm_muscle_worst",
                        RoundF(worstMuscle, 4));

                // THE MEASUREMENT. Zero muscles == ask Unity for its
                // own neutral pose for this Avatar.
                for (var i = 0; i < pose.muscles.Length; i++)
                {
                    pose.muscles[i] = 0f;
                }
                pose.bodyRotation = Quaternion.identity;
                handler.SetHumanPose(ref pose);

                var neutral = new JsonObj();
                var worstArm = 0.0f;
                foreach (var bone in ArmBones)
                {
                    var angle = BoneFromHorizontal(animator, bone);
                    if (!angle.HasValue) continue;
                    neutral.Set(bone.ToString(), RoundF(angle.Value, 3));
                    if (bone == HumanBodyBones.LeftUpperArm
                        || bone == HumanBodyBones.RightUpperArm)
                    {
                        worstArm = Mathf.Max(worstArm,
                            Mathf.Abs(angle.Value));
                    }
                }
                facts.Set("neutral_arm_from_horizontal_deg", neutral)
                    .Set("neutral_upper_arm_worst_deg",
                        RoundF(worstArm, 3));

                // THE GATES, both on the rest pose -- the input Unity
                // trusts as its T-pose reference. See the header for
                // why the neutral is recorded but not judged.
                var worstRest = 0.0f;
                foreach (var bone in ArmBones)
                {
                    var angle = restAngles.ContainsKey(bone)
                        ? restAngles[bone] : 0f;
                    worstRest = Mathf.Max(worstRest, Mathf.Abs(angle));
                }
                var restIsTPose = worstRest <= RestArmToleranceDeg;
                var twistCentred = worstTwist <= RestTwistTolerance;

                facts.Set("checked", true)
                    .Set("rest_upper_arm_worst_deg", RoundF(worstRest, 3))
                    .Set("rest_is_t_pose", restIsTPose)
                    .Set("rest_twist_worst", RoundF(worstTwist, 4))
                    .Set("rest_twist_centred", twistCentred)
                    .Set("rest_arm_tolerance_deg", RestArmToleranceDeg)
                    .Set("rest_twist_tolerance", RestTwistTolerance)
                    .Set("neutral_offset_from_rest_deg",
                        RoundF(worstArm - worstRest, 3))
                    .Set("neutral_note",
                        "Unity's all-zero muscle pose is a RELAXED "
                        + "pose, not a T-pose: measured, it tracks the "
                        + "rest pose at a roughly fixed ~35 degree "
                        + "offset. Recorded as an observation, never "
                        + "as a verdict.");

                if (!restIsTPose)
                {
                    facts.Set("finding",
                        "the rig RESTS with the upper arm "
                        + RoundF(worstRest, 3) + " degrees from "
                        + "horizontal, and Unity takes the supplied "
                        + "rest pose as its T-pose muscle reference, "
                        + "so retargeted animation and IK are offset "
                        + "by that angle");
                }
                else if (!twistCentred)
                {
                    facts.Set("finding",
                        "the rig rests with " + RoundF(worstTwist, 4)
                        + " of the arm twist range already spent, so "
                        + "the wrist arrives rotated");
                }

                // FROM REST-ONLY TO A SWEEP.
                //
                // Everything above is measured in ONE pose, and it is
                // the pose the rig was modelled in. That is exactly
                // the blind spot the source side had: the two
                // vertices that flew 183.5mm and 163.4mm were
                // perfectly still at rest, and only moved when the
                // rest pose itself changed. A rest-only Unity probe
                // has the same blind spot for the same reason.
                //
                // So the arms are driven THROUGH their muscle range
                // and measured at each step. Deliberately compact:
                // the full sweep, the finger behaviour and the
                // source/Unity comparison live in `MotionProbe.cs`.
                // What is added here is the minimum that makes this
                // probe's own verdict about the arms honest.
                facts.Set("arm_range_sweep",
                    ArmRangeSweep(animator, handler, pose,
                                  restMuscleValues,
                                  restBodyRotation));
            }
            catch (Exception exc)
            {
                facts.Set("checked", false)
                    .Set("reason", exc.ToString());
            }
            finally
            {
                if (handler != null) handler.Dispose();
                // Put the avatar back EXACTLY as it was found.
                for (var i = 0; i < all.Length; i++)
                {
                    all[i].localPosition = savedPos[i];
                    all[i].localRotation = savedRot[i];
                }
            }
            return facts;
        }

        /// <summary>
        /// Drive each arm muscle group to both ends of its range and
        /// record what the arm actually did.
        ///
        /// THREE THINGS THIS SEES THAT A REST MEASUREMENT CANNOT.
        ///
        ///   * WHETHER THE RANGE IS THERE AT ALL. A muscle driven to
        ///     +1 and -1 that moves the bone by the same tiny amount
        ///     either way is a muscle the retargeter cannot use, and
        ///     at rest it looks perfect.
        ///   * WHETHER THE TWO ARMS STILL AGREE UNDER LOAD. The
        ///     rest-pose mirror check has always passed at 0.00000 on
        ///     this rig -- which is what proved the asymmetric spike
        ///     could not be the skeleton -- and says nothing about a
        ///     posed arm.
        ///   * WHETHER THE SWING IS CENTRED. An arm whose two extremes
        ///     are 80 degrees apart in one direction and 20 in the
        ///     other has a usable range on paper and half a range in
        ///     practice.
        ///
        /// MEASURED AS DISPLACEMENT FROM REST, never against an
        /// assumed absolute: Unity's all-zero muscle pose is a relaxed
        /// pose, not a T-pose, and the first version of this probe got
        /// that wrong. See the header.
        /// </summary>
        private static JsonObj ArmRangeSweep(
            Animator animator, HumanPoseHandler handler,
            HumanPose pose, float[] restMuscles,
            Quaternion restBodyRotation)
        {
            var facts = new JsonObj();
            var groups = new[]
            {
                "Arm Down-Up", "Arm Front-Back", "Arm Twist In-Out",
                "Forearm Stretch", "Forearm Twist In-Out",
                "Hand Down-Up", "Hand In-Out",
            };
            var rows = new List<JsonObj>();
            var worstAsymmetry = 0.0f;

            // PUT THE RIG BACK IN ITS REST POSE BEFORE MEASURING THE
            // BASELINE. The neutral measurement immediately above this
            // call zeroes every muscle and leaves the transforms in
            // Unity's relaxed pose, and nothing restored them -- so
            // the "rest" angles this sweep compared everything against
            // were the NEUTRAL angles. Every travel figure was
            // therefore measured from the wrong zero, which is the
            // other half of why five groups reported one constant.
            for (var i = 0; i < pose.muscles.Length; i++)
            {
                pose.muscles[i] = restMuscles[i];
            }
            pose.bodyRotation = restBodyRotation;
            handler.SetHumanPose(ref pose);

            var restAngles = ArmAngles(animator);
            var restFlexion = JointFlexions(animator);
            var restFrames = JointFrames(animator);

            foreach (var group in groups)
            {
                var indices = new List<int>();
                for (var i = 0; i < HumanTrait.MuscleName.Length; i++)
                {
                    if (HumanTrait.MuscleName[i].IndexOf(
                            group, StringComparison.Ordinal) >= 0)
                    {
                        indices.Add(i);
                    }
                }
                if (indices.Count == 0)
                {
                    // SAID, not skipped. A muscle group this Unity
                    // does not name is a group this probe never
                    // measured, and silence would read as a pass.
                    rows.Add(new JsonObj()
                        .Set("group", group)
                        .Set("measured", false)
                        .Set("why", "no muscle of this name exists in "
                                    + "this Unity's HumanTrait"));
                    continue;
                }

                var row = new JsonObj().Set("group", group)
                                       .Set("measured", true);
                foreach (var value in new[] { 1f, -1f })
                {
                    for (var i = 0; i < pose.muscles.Length; i++)
                    {
                        pose.muscles[i] = restMuscles[i];
                    }
                    foreach (var index in indices)
                    {
                        pose.muscles[index] = value;
                    }
                    // THE REST BODY ROTATION, not identity. See where
                    // it is captured: identity here was worth a
                    // constant ~35 degrees in every reading.
                    pose.bodyRotation = restBodyRotation;
                    handler.SetHumanPose(ref pose);

                    var angles = ArmAngles(animator);
                    var flexion = JointFlexions(animator);
                    var label = value > 0 ? "positive" : "negative";

                    // PER BONE, NEVER `Max` ACROSS THE ARM. The old
                    // version took the largest displacement over all
                    // four arm bones, so a forearm-only group reported
                    // whatever the upper arm happened to be doing --
                    // which is how "Forearm Stretch", the ELBOW, came
                    // to report the same number as "Hand In-Out".
                    //
                    // AND FLEXION, NOT ANGLE-FROM-HORIZONTAL. A scalar
                    // height above the horizontal plane is nearly
                    // blind to twist, and to elbow bend in a T-pose --
                    // that motion happens IN the horizontal plane. The
                    // joint angle against the bone's own parent is
                    // what a range of motion actually is.
                    var perBone = new JsonObj();
                    var worstFlexion = 0.0f;
                    foreach (var bone in SweepBones)
                    {
                        var cell = new JsonObj();
                        if (angles.ContainsKey(bone)
                            && restAngles.ContainsKey(bone))
                        {
                            cell.Set("from_horizontal_deg", RoundF(
                                angles[bone] - restAngles[bone], 3));
                        }
                        if (flexion.ContainsKey(bone)
                            && restFlexion.ContainsKey(bone))
                        {
                            var delta = flexion[bone]
                                        - restFlexion[bone];
                            cell.Set("flexion_deg", RoundF(delta, 3));
                            worstFlexion = Mathf.Max(worstFlexion,
                                Mathf.Abs(delta));
                        }
                        if (restFrames.ContainsKey(bone))
                        {
                            string rollWhy;
                            var roll = AxialRollDeg(animator, bone,
                                restFrames[bone], out rollWhy);
                            if (roll.HasValue)
                            {
                                cell.Set("axial_roll_deg",
                                    RoundF(roll.Value, 3));
                            }
                            else
                            {
                                cell.Set("axial_roll_status", "UNDEFINED")
                                    .Set("axial_roll_why", rollWhy);
                            }
                        }
                        perBone.Set(bone.ToString(), cell);
                    }

                    var asymmetry = MirrorGap(angles);
                    worstAsymmetry = Mathf.Max(worstAsymmetry,
                        asymmetry);
                    row.Set(label + "_bones", perBone)
                       .Set(label + "_worst_flexion_deg",
                            RoundF(worstFlexion, 3))
                       .Set(label + "_mirror_gap_deg",
                            RoundF(asymmetry, 3));
                }
                rows.Add(row);
            }

            // Restore the rest pose before handing back: the caller's
            // `finally` restores transforms anyway, but leaving the
            // handler holding a driven pose would make any later
            // measurement in this method read the sweep's last step.
            for (var i = 0; i < pose.muscles.Length; i++)
            {
                pose.muscles[i] = restMuscles[i];
            }
            handler.SetHumanPose(ref pose);

            return facts.SetObjects("groups", rows)
                .Set("worst_mirror_gap_deg", RoundF(worstAsymmetry, 3))
                .Set("note",
                    "displacement FROM REST, at both ends of each "
                    + "muscle's range. The rest-pose mirror check has "
                    + "always passed at 0.00000 on this rig and says "
                    + "nothing about a posed arm.");
        }

        private static Dictionary<HumanBodyBones, float> ArmAngles(
            Animator animator)
        {
            var found = new Dictionary<HumanBodyBones, float>();
            foreach (var bone in SweepBones)
            {
                var angle = BoneFromHorizontal(animator, bone);
                if (angle.HasValue) found[bone] = angle.Value;
            }
            return found;
        }

        /// <summary>
        /// Every joint's own bend angle: the angle between the bone's
        /// incoming segment (parent to bone) and its outgoing one
        /// (bone to first child). 0 is a straight joint.
        ///
        /// WHY THIS AND NOT ANGLE-FROM-HORIZONTAL. The height of a
        /// bone above the horizontal plane is a world-space scalar. It
        /// is nearly blind to twist, and to elbow flexion in a T-pose,
        /// because that motion happens IN the horizontal plane -- so
        /// the elbow's range of motion measured 35.538 degrees, the
        /// same as the wrist's, because neither number was the joint.
        /// A joint angle is frame-independent and is what a range of
        /// motion actually means.
        /// </summary>
        private static Dictionary<HumanBodyBones, float> JointFlexions(
            Animator animator)
        {
            var found = new Dictionary<HumanBodyBones, float>();
            foreach (var bone in SweepBones)
            {
                var angle = JointFlexionDeg(animator, bone);
                if (angle.HasValue) found[bone] = angle.Value;
            }
            return found;
        }

        private static float? JointFlexionDeg(Animator animator,
                                              HumanBodyBones bone)
        {
            var t = animator.GetBoneTransform(bone);
            if (t == null || t.parent == null || t.childCount == 0)
            {
                return null;
            }
            var incoming = t.position - t.parent.position;
            var outgoing = t.GetChild(0).position - t.position;
            if (incoming.sqrMagnitude <= 0f
                || outgoing.sqrMagnitude <= 0f)
            {
                return null;
            }
            return Vector3.Angle(incoming, outgoing);
        }

        /// <summary>
        /// The rest orientation and long axis of every swept bone, so
        /// axial roll can be measured against where the bone actually
        /// started rather than against a world axis.
        /// </summary>
        private static Dictionary<HumanBodyBones, BoneFrame>
            JointFrames(Animator animator)
        {
            var found = new Dictionary<HumanBodyBones, BoneFrame>();
            foreach (var bone in SweepBones)
            {
                var t = animator.GetBoneTransform(bone);
                if (t == null || t.childCount == 0) continue;
                var axis = t.GetChild(0).position - t.position;
                if (axis.sqrMagnitude <= 0f) continue;
                found[bone] = new BoneFrame
                {
                    rotation = t.rotation,
                    axis = axis.normalized,
                };
            }
            return found;
        }

        private struct BoneFrame
        {
            public Quaternion rotation;
            public Vector3 axis;
        }

        /// <summary>
        /// Signed degrees of roll about the bone's OWN long axis,
        /// relative to its rest orientation. Swing-twist
        /// decomposition: the twist component of the relative
        /// rotation, projected onto the rest axis.
        ///
        /// Twist is the motion angle-from-horizontal cannot see at
        /// all -- a forearm rotating about its own length does not
        /// change height -- so pronation and supination were
        /// previously unmeasured while reporting a number.
        /// </summary>
        private static float? AxialRollDeg(Animator animator,
                                           HumanBodyBones bone,
                                           BoneFrame rest,
                                           out string undefinedWhy)
        {
            undefinedWhy = null;
            var t = animator.GetBoneTransform(bone);
            if (t == null) { undefinedWhy = "no transform for the bone"; return null; }
            var relative = t.rotation
                           * Quaternion.Inverse(rest.rotation);
            var vector = new Vector3(relative.x, relative.y,
                                     relative.z);
            var projected = Vector3.Project(vector, rest.axis);
            var twist = new Quaternion(projected.x, projected.y,
                                       projected.z, relative.w);
            var norm = twist.x * twist.x + twist.y * twist.y
                       + twist.z * twist.z + twist.w * twist.w;
            // UNDEFINED, never 0 (Codex B6 review; lane D1 note 11): a
            // singular decomposition, or a swing past 170 deg (twist
            // projection norm below cos 85 deg), has no meaningful twist.
            // NOTE: this is the WORLD-frame delta against the rest axis,
            // not a parent-relative joint twist.
            if (norm < 0.00759612f)   // cos(85 deg)^2
            {
                undefinedWhy = "swing past 170 deg or singular decomposition (twist projection norm "
                               + Mathf.Sqrt(norm).ToString("R", System.Globalization.CultureInfo.InvariantCulture)
                               + "): twist undefined";
                return null;
            }
            twist = Quaternion.Normalize(twist);
            var angle = 2f * Mathf.Acos(
                Mathf.Clamp(twist.w, -1f, 1f)) * Mathf.Rad2Deg;
            if (angle > 180f) angle -= 360f;
            if (Vector3.Dot(projected, rest.axis) < 0f) angle = -angle;
            return angle;
        }

        /// <summary>
        /// How far the two arms are from being each other's mirror, in
        /// degrees from horizontal. Both arms driven by the same
        /// muscle value should reach the same angle; a gap is
        /// asymmetry the rest pose cannot show.
        /// </summary>
        private static float MirrorGap(
            Dictionary<HumanBodyBones, float> angles)
        {
            var worst = 0.0f;
            var pairs = new[]
            {
                new[] { HumanBodyBones.LeftUpperArm,
                        HumanBodyBones.RightUpperArm },
                new[] { HumanBodyBones.LeftLowerArm,
                        HumanBodyBones.RightLowerArm },
            };
            foreach (var pair in pairs)
            {
                if (!angles.ContainsKey(pair[0])
                    || !angles.ContainsKey(pair[1]))
                {
                    continue;
                }
                worst = Mathf.Max(worst,
                    Mathf.Abs(angles[pair[0]] - angles[pair[1]]));
            }
            return worst;
        }

        /// <summary>
        /// Signed degrees between a bone's own direction and the
        /// horizontal plane. 0 is a T-pose arm; negative points down.
        /// The direction is taken to the bone's FIRST CHILD rather than
        /// from its local axes, because a bone's axis convention varies
        /// with how it was authored while the vector to the next joint
        /// does not.
        /// </summary>
        private static float? BoneFromHorizontal(Animator animator,
                                                 HumanBodyBones bone)
        {
            var t = animator.GetBoneTransform(bone);
            if (t == null || t.childCount == 0) return null;
            var direction = t.GetChild(0).position - t.position;
            if (direction.sqrMagnitude <= 0f) return null;
            direction.Normalize();
            return Mathf.Rad2Deg * Mathf.Asin(
                Mathf.Clamp(direction.y, -1f, 1f));
        }
    }
}
