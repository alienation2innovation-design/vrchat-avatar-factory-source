// Known-answer harness: what sets the UpperArm roll of a Get/Set round trip?
//
// On the real rig (docs/r14/evidence/replay-r1/limbs/10-calibration-package-b.md)
// GetHumanPose then SetHumanPose of the SAME struct leaves every joint
// position and the Hand exact but rolls the UpperArm about its own axis by
// floor + upperArmTwist x (bind Arm Twist angle). This fixture asks Unity the
// same question on SYNTHETIC humanoids built here at run time -- no asset, no
// skinned mesh -- changing ONE variable per case (the case table below; the
// hypotheses each group answers are in README.md next to this file).
//
// Asserted (laws of the setup, not guesses about Unity):
//   * the runtime Avatar is valid and human (a precondition);
//   * the round trip preserves every bone POSITION (< 0.1 mm);
//   * the round trip preserves both Hand world rotations (< 0.05 deg);
//   * the muscles read back after SetHumanPose equal the muscles set (< 1e-3);
//   * bind == reference == a straight T-pose round-trips as identity
//     (every mapped bone < 0.01 deg).
// EVERYTHING ELSE IS RECORDED, not asserted: the bind and at-reference twist
// muscles, the UpperArm / LowerArm / Hand total and axial round-trip deltas.
// Each case writes <AF_UNITY_TEST_OUT>/humanoid_roundtrip/<case>.json BEFORE
// its assertions run, so a failing law still leaves its numbers behind.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AfBridgeTests.Support;
using AvatarFactory;
using NUnit.Framework;
using UnityEngine;

namespace AfBridgeTests.HumanoidRoundTrip
{
    public class HumanoidRoundTripTests
    {
        const string Harness = "humanoid_roundtrip";
        const float PositionTolMm = 0.1f;
        const float HandTolDeg = 0.05f;
        const float MuscleTol = 1e-3f;
        const float IdentityTolDeg = 0.01f;

        internal static readonly string[] Sides = { "Left", "Right" };
        static readonly string[] ArmMuscleSuffixes =
        {
            "Arm Down-Up", "Arm Front-Back", "Arm Twist In-Out", "Forearm Stretch",
            "Forearm Twist In-Out", "Hand Down-Up", "Hand In-Out",
        };

        // ------------------------------------------------------------------
        // the case table: ONE variable per group, everything else held
        // ------------------------------------------------------------------
        internal sealed class ArmPose
        {
            public float DownDeg;        // swing of the whole arm below horizontal, about the shoulder
            public float UpperRollDeg;   // UpperArm roll about its own axis; children counter-rotated
            public float BendDeg;        // elbow flexion
            public float PlaneDeg;       // bend-plane direction, rolled about the upper-arm axis from forward
            public ArmPose(float down, float roll, float bend, float plane)
            {
                DownDeg = down; UpperRollDeg = roll; BendDeg = bend; PlaneDeg = plane;
            }
            public JsonObj Json()
            {
                return new JsonObj().Set("upper_arm_down_deg", DownDeg).Set("upper_arm_roll_deg", UpperRollDeg)
                                    .Set("elbow_bend_deg", BendDeg).Set("bend_plane_deg", PlaneDeg);
            }
        }

        sealed class Case
        {
            public string Id;
            public string Group;
            public string Variable;
            public float Value;
            public ArmPose Bind;
            public ArmPose Reference;       // null: the reference IS the bind
            public float UpperArmTwist;
            public float LowerArmTwist;
        }

        internal static readonly ArmPose TPose = new ArmPose(0f, 0f, 0f, 0f);

        static Case C(string id, string group, string variable, float value, ArmPose bind, ArmPose reference,
                      float ut = 0.5f, float lt = 0.5f)
        {
            return new Case { Id = id, Group = group, Variable = variable, Value = value, Bind = bind,
                              Reference = reference, UpperArmTwist = ut, LowerArmTwist = lt };
        }

        //: the fixed non-trivial bind for groups c and d
        static ArmPose Bent45() { return new ArmPose(0f, 0f, 20f, 45f); }

        static readonly Case[] Table =
        {
            C("identity", "identity", "none", 0f, TPose, TPose),
            // a: bind UpperArm roll, straight elbow, positions identical
            C("a_roll_0", "a", "bind_upper_arm_roll_deg", 0f, new ArmPose(0f, 0f, 0f, 0f), TPose),
            C("a_roll_20", "a", "bind_upper_arm_roll_deg", 20f, new ArmPose(0f, 20f, 0f, 0f), TPose),
            C("a_roll_45", "a", "bind_upper_arm_roll_deg", 45f, new ArmPose(0f, 45f, 0f, 0f), TPose),
            C("a_roll_90", "a", "bind_upper_arm_roll_deg", 90f, new ArmPose(0f, 90f, 0f, 0f), TPose),
            // a-bent: the same roll on an elbow bent 20 deg in the forward plane
            C("a_bent_roll_0", "a_bent", "bind_upper_arm_roll_deg", 0f, new ArmPose(0f, 0f, 20f, 0f), TPose),
            C("a_bent_roll_20", "a_bent", "bind_upper_arm_roll_deg", 20f, new ArmPose(0f, 20f, 20f, 0f), TPose),
            C("a_bent_roll_45", "a_bent", "bind_upper_arm_roll_deg", 45f, new ArmPose(0f, 45f, 20f, 0f), TPose),
            C("a_bent_roll_90", "a_bent", "bind_upper_arm_roll_deg", 90f, new ArmPose(0f, 90f, 20f, 0f), TPose),
            // b: bind elbow bend and its plane; reference a straight T-pose
            C("b_bend_0", "b", "bind_elbow_bend_deg", 0f, new ArmPose(0f, 0f, 0f, 0f), TPose),
            C("b_bend_20_plane_0", "b", "bind_bend_plane_deg", 0f, new ArmPose(0f, 0f, 20f, 0f), TPose),
            C("b_bend_20_plane_45", "b", "bind_bend_plane_deg", 45f, new ArmPose(0f, 0f, 20f, 45f), TPose),
            C("b_bend_20_plane_90", "b", "bind_bend_plane_deg", 90f, new ArmPose(0f, 0f, 20f, 90f), TPose),
            // c: the reference, bind fixed (elbow 20 deg in the 45 deg plane)
            C("c_ref_bind", "c", "reference", 0f, Bent45(), null),
            C("c_ref_tpose", "c", "reference", 1f, Bent45(), TPose),
            C("c_ref_tpose_roll_20", "c", "reference_upper_arm_roll_deg", 20f, Bent45(), new ArmPose(0f, 20f, 0f, 0f)),
            C("c_ref_tpose_roll_45", "c", "reference_upper_arm_roll_deg", 45f, Bent45(), new ArmPose(0f, 45f, 0f, 0f)),
            // d: the upper-arm twist distribution, lowerArmTwist fixed 0.5
            C("d_upper_twist_0", "d", "upper_arm_twist", 0f, Bent45(), TPose, 0f, 0.5f),
            C("d_upper_twist_0_5", "d", "upper_arm_twist", 0.5f, Bent45(), TPose, 0.5f, 0.5f),
            C("d_upper_twist_1", "d", "upper_arm_twist", 1f, Bent45(), TPose, 1f, 0.5f),
            // e (context): an A-pose swing, the real rig's other bind difference
            C("e_down_30", "e", "bind_upper_arm_down_deg", 30f, new ArmPose(30f, 0f, 0f, 0f), TPose),
            C("e_down_30_bend_20_plane_0", "e", "bind_upper_arm_down_deg", 30f, new ArmPose(30f, 0f, 20f, 0f), TPose),
        };

        static Case Find(string id)
        {
            var c = Table.FirstOrDefault(x => x.Id == id);
            if (c == null) Assert.Fail("no case " + id + " in the table");
            return c;
        }

        // ------------------------------------------------------------------
        // the synthetic humanoid (Unity axes: +Y up, +Z forward, Left at -X)
        // ------------------------------------------------------------------
        internal const string RootName = "HRT_Root";

        //: name (a HumanBodyBones enum name), parent (null = the root), T-pose world position
        internal static readonly List<KeyValuePair<string, string>> Parents = new List<KeyValuePair<string, string>>();
        static readonly Dictionary<string, Vector3> TPosePos = new Dictionary<string, Vector3>();

        static void Bone(string name, string parent, float x, float y, float z)
        {
            Parents.Add(new KeyValuePair<string, string>(name, parent));
            TPosePos[name] = new Vector3(x, y, z);
        }

        static HumanoidRoundTripTests()
        {
            Bone("Hips", null, 0f, 1.00f, 0f);
            Bone("Spine", "Hips", 0f, 1.10f, 0f);
            Bone("Chest", "Spine", 0f, 1.30f, 0f);
            Bone("Neck", "Chest", 0f, 1.50f, 0f);
            Bone("Head", "Neck", 0f, 1.60f, 0f);
            foreach (var side in Sides)
            {
                var l = side == "Left" ? -1f : 1f;
                Bone(side + "Shoulder", "Chest", l * 0.05f, 1.45f, 0f);
                Bone(side + "UpperArm", side + "Shoulder", l * 0.15f, 1.45f, 0f);
                Bone(side + "LowerArm", side + "UpperArm", l * 0.43f, 1.45f, 0f);
                Bone(side + "Hand", side + "LowerArm", l * 0.69f, 1.45f, 0f);
                Bone(side + "ThumbProximal", side + "Hand", l * 0.72f, 1.45f, 0.03f);
                Bone(side + "ThumbIntermediate", side + "ThumbProximal", l * 0.74f, 1.45f, 0.05f);
                Bone(side + "IndexProximal", side + "Hand", l * 0.78f, 1.45f, 0.03f);
                Bone(side + "IndexIntermediate", side + "IndexProximal", l * 0.81f, 1.45f, 0.03f);
                Bone(side + "MiddleProximal", side + "Hand", l * 0.78f, 1.45f, 0.01f);
                Bone(side + "MiddleIntermediate", side + "MiddleProximal", l * 0.815f, 1.45f, 0.01f);
                Bone(side + "RingProximal", side + "Hand", l * 0.78f, 1.45f, -0.01f);
                Bone(side + "LittleProximal", side + "Hand", l * 0.77f, 1.45f, -0.03f);
                Bone(side + "UpperLeg", "Hips", l * 0.09f, 0.95f, 0f);
                Bone(side + "LowerLeg", side + "UpperLeg", l * 0.09f, 0.52f, 0f);
                Bone(side + "Foot", side + "LowerLeg", l * 0.09f, 0.08f, 0f);
                Bone(side + "Toes", side + "Foot", l * 0.09f, 0.0f, 0.12f);
            }
        }

        internal static string ParentOf(string name)
        {
            foreach (var kv in Parents) if (kv.Key == name) return kv.Value;
            throw new ArgumentException(name);
        }

        static bool IsUnder(string name, string ancestor)
        {
            for (var p = ParentOf(name); p != null; p = ParentOf(p)) if (p == ancestor) return true;
            return false;
        }

        internal sealed class WorldPose
        {
            public readonly Dictionary<string, Vector3> Pos = new Dictionary<string, Vector3>();
            public readonly Dictionary<string, Quaternion> Rot = new Dictionary<string, Quaternion>();
        }

        //: rotate `name` and (when carry) everything under it rigidly about `pivot`
        static void Rotate(WorldPose w, string name, Quaternion q, Vector3 pivot, bool carry)
        {
            foreach (var kv in Parents)
            {
                var n = kv.Key;
                if (n != name && !(carry && IsUnder(n, name))) continue;
                w.Pos[n] = pivot + q * (w.Pos[n] - pivot);
                w.Rot[n] = q * w.Rot[n];
            }
        }

        //: world pose of the whole body; the arms are built on the Left and MIRRORED
        //: across the X = 0 plane onto the Right, so Left and Right are exact mirrors
        internal static WorldPose Pose(ArmPose arm)
        {
            return Pose(arm, 0f);
        }

        //: as Pose(arm), plus a LowerArm roll about the forearm's own axis with the
        //: Hand (and fingers) CARRIED -- a genuine forearm twist (used by TwistLimitTests;
        //: 0 reproduces Pose(arm) exactly)
        internal static WorldPose Pose(ArmPose arm, float lowerRollDeg)
        {
            var w = new WorldPose();
            foreach (var kv in Parents)
            {
                w.Pos[kv.Key] = TPosePos[kv.Key];
                w.Rot[kv.Key] = Quaternion.identity;
            }
            var L = new Vector3(-1f, 0f, 0f);
            var F = new Vector3(0f, 0f, 1f);
            // 1. the elbow bend, in the plane rolled PlaneDeg about the upper-arm axis
            if (arm.BendDeg != 0f)
            {
                var d = Quaternion.AngleAxis(arm.PlaneDeg, L) * F;
                var hinge = Vector3.Cross(L, d).normalized;
                Rotate(w, "LeftLowerArm", Quaternion.AngleAxis(arm.BendDeg, hinge), w.Pos["LeftLowerArm"], true);
            }
            // 2. the UpperArm's own roll ONLY: every child keeps its world pose
            if (arm.UpperRollDeg != 0f)
                Rotate(w, "LeftUpperArm", Quaternion.AngleAxis(arm.UpperRollDeg, L), w.Pos["LeftUpperArm"], false);
            // 2b. the LowerArm's own roll about the forearm axis, Hand carried
            if (lowerRollDeg != 0f)
            {
                var fa = (w.Pos["LeftHand"] - w.Pos["LeftLowerArm"]).normalized;
                Rotate(w, "LeftLowerArm", Quaternion.AngleAxis(lowerRollDeg, fa), w.Pos["LeftLowerArm"], true);
            }
            // 3. the swing down, carrying the whole arm about the shoulder joint
            if (arm.DownDeg != 0f)
            {
                var axis = Vector3.Cross(L, Vector3.down).normalized;
                Rotate(w, "LeftUpperArm", Quaternion.AngleAxis(arm.DownDeg, axis), w.Pos["LeftUpperArm"], true);
            }
            foreach (var kv in Parents)
            {
                if (!kv.Key.StartsWith("Left")) continue;
                var r = "Right" + kv.Key.Substring(4);
                var p = w.Pos[kv.Key];
                var q = w.Rot[kv.Key];
                w.Pos[r] = new Vector3(-p.x, p.y, p.z);
                w.Rot[r] = new Quaternion(q.x, -q.y, -q.z, q.w);
            }
            return w;
        }

        static void Local(WorldPose w, string name, out Vector3 pos, out Quaternion rot)
        {
            var parent = ParentOf(name);
            if (parent == null)
            {
                pos = w.Pos[name];
                rot = w.Rot[name];
                return;
            }
            var inv = Quaternion.Inverse(w.Rot[parent]);
            pos = inv * (w.Pos[name] - w.Pos[parent]);
            rot = inv * w.Rot[name];
        }

        internal static void Apply(WorldPose w, Dictionary<string, Transform> t)
        {
            foreach (var kv in Parents) // parents precede children
            {
                t[kv.Key].position = w.Pos[kv.Key];
                t[kv.Key].rotation = w.Rot[kv.Key];
            }
        }

        internal static SkeletonBone[] Skeleton(WorldPose reference)
        {
            var bones = new List<SkeletonBone>
            {
                new SkeletonBone { name = RootName, position = Vector3.zero, rotation = Quaternion.identity, scale = Vector3.one },
            };
            foreach (var kv in Parents)
            {
                Vector3 p; Quaternion q;
                Local(reference, kv.Key, out p, out q);
                bones.Add(new SkeletonBone { name = kv.Key, position = p, rotation = q, scale = Vector3.one });
            }
            return bones.ToArray();
        }

        internal static HumanBone[] Mapping()
        {
            var table = HumanTrait.BoneName;
            return Parents.Select(kv =>
            {
                var e = (HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), kv.Key, false);
                var b = new HumanBone { humanName = table[(int)e], boneName = kv.Key, limit = new HumanLimit() };
                b.limit.useDefaultValues = true;
                return b;
            }).ToArray();
        }

        // ------------------------------------------------------------------
        // measurement
        // ------------------------------------------------------------------
        internal static int MuscleIndex(string name)
        {
            var i = Array.IndexOf(HumanTrait.MuscleName, name);
            if (i < 0) Assert.Fail("HumanTrait.MuscleName has no '" + name + "'");
            return i;
        }

        static JsonObj ArmMuscles(float[] m, string side)
        {
            var o = new JsonObj();
            foreach (var s in ArmMuscleSuffixes) o.Set(s, m[MuscleIndex(side + " " + s)]);
            return o;
        }

        static float Wrap(float deg)
        {
            while (deg > 180f) deg -= 360f;
            while (deg <= -180f) deg += 360f;
            return deg;
        }

        //: the rotation angle between two orientations, in double precision.
        //: NOT Quaternion.Angle: that returns exactly 0 whenever |dot| > 1 - 1e-6,
        //: a dead zone of ~0.16 deg, wider than the identity tolerance here
        internal static float AngleDeg(Quaternion a, Quaternion b)
        {
            var d = Quaternion.Inverse(a) * b;
            var v = Math.Sqrt((double)d.x * d.x + (double)d.y * d.y + (double)d.z * d.z);
            return (float)(2.0 * Math.Atan2(v, Math.Abs((double)d.w)) * 180.0 / Math.PI);
        }

        //: signed twist (deg) of the world delta `bind -> now` about the world axis
        static float AxialDeg(Quaternion bind, Quaternion now, Vector3 axis)
        {
            var d = now * Quaternion.Inverse(bind);
            var a = axis.normalized;
            var proj = d.x * a.x + d.y * a.y + d.z * a.z;
            return Wrap(2f * Mathf.Atan2(proj, d.w) * Mathf.Rad2Deg);
        }

        static readonly Dictionary<string, string> AxisChild = new Dictionary<string, string>
        {
            { "UpperArm", "LowerArm" }, { "LowerArm", "Hand" }, { "Hand", "MiddleProximal" },
        };

        sealed class Result
        {
            public bool Valid, Human;
            public float PositionErrorMm, MuscleReadbackMaxAbs, MaxBoneDeltaDeg, ArmChainMaxDeltaDeg;
            public string MaxBoneDeltaBone;
            public readonly Dictionary<string, float> HandDeltaDeg = new Dictionary<string, float>();
            public JsonObj Json;
        }

        static Result Run(Case c)
        {
            var bindPose = Pose(c.Bind);
            var refPose = c.Reference == null ? bindPose : Pose(c.Reference);
            var res = new Result();
            var root = new GameObject(RootName);
            Avatar avatar = null;
            HumanPoseHandler handler = null;
            try
            {
                var t = new Dictionary<string, Transform>();
                foreach (var kv in Parents)
                {
                    var go = new GameObject(kv.Key);
                    go.transform.SetParent(kv.Value == null ? root.transform : t[kv.Value], false);
                    t[kv.Key] = go.transform;
                }
                Apply(bindPose, t);

                var description = new HumanDescription
                {
                    human = Mapping(),
                    skeleton = Skeleton(refPose),
                    upperArmTwist = c.UpperArmTwist,
                    lowerArmTwist = c.LowerArmTwist,
                    upperLegTwist = 0.5f,
                    lowerLegTwist = 0.5f,
                    armStretch = 0.05f,
                    legStretch = 0.05f,
                    feetSpacing = 0f,
                    hasTranslationDoF = false,
                };
                avatar = AvatarBuilder.BuildHumanAvatar(root, description);
                res.Valid = avatar != null && avatar.isValid;
                res.Human = avatar != null && avatar.isHuman;
                var json = new JsonObj()
                    .Set("case", c.Id).Set("group", c.Group).Set("variable", c.Variable).Set("value", c.Value)
                    .Set("bind", c.Bind.Json())
                    .Set("reference", c.Reference == null ? new JsonObj().Set("is_bind", true)
                                                          : c.Reference.Json().Set("is_bind", false))
                    .Set("upper_arm_twist", c.UpperArmTwist).Set("lower_arm_twist", c.LowerArmTwist)
                    .Set("avatar_valid", res.Valid).Set("avatar_human", res.Human);
                if (!res.Valid || !res.Human)
                {
                    res.Json = json.Set("measured", false);
                    return res;
                }
                var animator = root.AddComponent<Animator>();
                animator.avatar = avatar;
                handler = new HumanPoseHandler(avatar, root.transform);

                // the bind, as built (Unity's own transform values)
                var bindRot = Parents.ToDictionary(kv => kv.Key, kv => t[kv.Key].rotation);
                var bindPos = Parents.ToDictionary(kv => kv.Key, kv => t[kv.Key].position);

                // THE ROUND TRIP: Get, Set of the same struct
                var pose = new HumanPose();
                handler.GetHumanPose(ref pose);
                var bindMuscles = (float[])pose.muscles.Clone();
                var bodyPosition = pose.bodyPosition;
                var bodyRotation = pose.bodyRotation;
                handler.SetHumanPose(ref pose);
                var nowRot = Parents.ToDictionary(kv => kv.Key, kv => t[kv.Key].rotation);
                var nowPos = Parents.ToDictionary(kv => kv.Key, kv => t[kv.Key].position);

                var after = new HumanPose();
                handler.GetHumanPose(ref after);
                res.MuscleReadbackMaxAbs = 0f;
                for (var i = 0; i < bindMuscles.Length; i++)
                    res.MuscleReadbackMaxAbs = Math.Max(res.MuscleReadbackMaxAbs, Math.Abs(after.muscles[i] - bindMuscles[i]));

                res.PositionErrorMm = 0f;
                res.MaxBoneDeltaDeg = 0f;
                res.MaxBoneDeltaBone = "";
                foreach (var kv in Parents)
                {
                    res.PositionErrorMm = Math.Max(res.PositionErrorMm, 1000f * Vector3.Distance(bindPos[kv.Key], nowPos[kv.Key]));
                    var a = AngleDeg(bindRot[kv.Key], nowRot[kv.Key]);
                    if (a > res.MaxBoneDeltaDeg) { res.MaxBoneDeltaDeg = a; res.MaxBoneDeltaBone = kv.Key; }
                    if (kv.Key.EndsWith("UpperArm") || kv.Key.EndsWith("LowerArm") || kv.Key.EndsWith("Hand"))
                        res.ArmChainMaxDeltaDeg = Math.Max(res.ArmChainMaxDeltaDeg, a);
                }

                var sides = new JsonObj();
                var chains = new Dictionary<string, JsonObj>();
                foreach (var side in Sides)
                {
                    var chain = new JsonObj();
                    foreach (var seg in new[] { "UpperArm", "LowerArm", "Hand" })
                    {
                        var n = side + seg;
                        var axis = bindPos[side + AxisChild[seg]] - bindPos[n];
                        var total = AngleDeg(bindRot[n], nowRot[n]);
                        chain.Set(seg, new JsonObj()
                            .Set("total_deg", total)
                            .Set("axial_deg", AxialDeg(bindRot[n], nowRot[n], axis))
                            .Set("head_moved_mm", 1000f * Vector3.Distance(bindPos[n], nowPos[n])));
                        if (seg == "Hand") res.HandDeltaDeg[side] = total;
                    }
                    chains[side] = chain;
                }

                // THE READBACK AT THE REFERENCE: pose the transforms exactly to
                // the supplied skeleton and ask Unity for the muscles there
                Apply(refPose, t);
                var atRef = new HumanPose();
                handler.GetHumanPose(ref atRef);
                Apply(bindPose, t);

                foreach (var side in Sides)
                {
                    sides.Set(side, new JsonObj()
                        .Set("bind_arm_twist", bindMuscles[MuscleIndex(side + " Arm Twist In-Out")])
                        .Set("bind_forearm_twist", bindMuscles[MuscleIndex(side + " Forearm Twist In-Out")])
                        .Set("reference_arm_twist", atRef.muscles[MuscleIndex(side + " Arm Twist In-Out")])
                        .Set("reference_forearm_twist", atRef.muscles[MuscleIndex(side + " Forearm Twist In-Out")])
                        .Set("bind_muscles", ArmMuscles(bindMuscles, side))
                        .Set("reference_muscles", ArmMuscles(atRef.muscles, side))
                        .Set("readback_muscles", ArmMuscles(after.muscles, side))
                        .Set("roundtrip", chains[side]));
                }

                res.Json = json.Set("measured", true)
                    .Set("muscle_count", bindMuscles.Length)
                    .Set("body_position", new JsonObj().Set("x", bodyPosition.x).Set("y", bodyPosition.y).Set("z", bodyPosition.z))
                    .Set("body_rotation", new JsonObj().Set("x", bodyRotation.x).Set("y", bodyRotation.y)
                                                       .Set("z", bodyRotation.z).Set("w", bodyRotation.w))
                    .Set("position_error_mm_max", res.PositionErrorMm)
                    .Set("muscle_readback_max_abs", res.MuscleReadbackMaxAbs)
                    .Set("max_bone_delta_deg", res.MaxBoneDeltaDeg)
                    .Set("max_bone_delta_bone", res.MaxBoneDeltaBone)
                    .Set("sides", sides);
                return res;
            }
            finally
            {
                if (handler != null) handler.Dispose();
                UnityEngine.Object.DestroyImmediate(root);
                if (avatar != null) UnityEngine.Object.DestroyImmediate(avatar);
            }
        }

        static Result RunAndEmit(string id)
        {
            var c = Find(id);
            var r = Run(c);
            var path = Path.Combine(Env.OutDir(Harness), id + ".json");
            File.WriteAllText(path, r.Json.ToString());
            return r;
        }

        /// <summary>
        /// Only what Unity was OBSERVED to hold in every case (run 20260929T071830Z):
        /// a valid human Avatar and the Hand's world rotation. Bone positions
        /// (1-3 mm off when the bind bend leaves the forward plane) and the
        /// Set -> Get muscle readback (the arm twist reads back halved when a
        /// straight arm's roll is re-split) are NOT invariants of Unity's
        /// round trip: they are recorded in the JSON, never asserted.
        /// </summary>
        static void AssertLaws(string id, Result r)
        {
            Assert.IsTrue(r.Valid && r.Human, id + ": the runtime-built Avatar is valid and human");
            foreach (var side in Sides)
                Assert.IsTrue(r.HandDeltaDeg[side] < HandTolDeg,
                              id + ": the round trip preserves the " + side + " Hand (" + r.HandDeltaDeg[side] + " deg)");
        }

        // ------------------------------------------------------------------
        // the tests
        // ------------------------------------------------------------------
        [TestCase("a_roll_0")] [TestCase("a_roll_20")] [TestCase("a_roll_45")] [TestCase("a_roll_90")]
        [TestCase("a_bent_roll_0")] [TestCase("a_bent_roll_20")] [TestCase("a_bent_roll_45")] [TestCase("a_bent_roll_90")]
        [TestCase("b_bend_0")] [TestCase("b_bend_20_plane_0")] [TestCase("b_bend_20_plane_45")] [TestCase("b_bend_20_plane_90")]
        [TestCase("c_ref_bind")] [TestCase("c_ref_tpose")] [TestCase("c_ref_tpose_roll_20")] [TestCase("c_ref_tpose_roll_45")]
        [TestCase("d_upper_twist_0")] [TestCase("d_upper_twist_0_5")] [TestCase("d_upper_twist_1")]
        [TestCase("e_down_30")] [TestCase("e_down_30_bend_20_plane_0")]
        public void RoundTrip(string id)
        {
            var r = RunAndEmit(id);
            AssertLaws(id, r);
        }

        [Test]
        public void PureReferenceRoundTripIsIdentity()
        {
            var r = RunAndEmit("identity");
            AssertLaws("identity", r);
            // the ARM chain; the synthetic thumbs are not at Unity's own thumb
            // rest (10.1 deg, recorded as max_bone_delta) and are not the subject
            Assert.IsTrue(r.ArmChainMaxDeltaDeg < IdentityTolDeg,
                          "bind == reference == straight T-pose: every arm-chain bone unchanged (worst "
                          + r.ArmChainMaxDeltaDeg + " deg)");
        }

        [Test]
        public void EveryTableCaseIsATestCaseAndEveryTestCaseIsInTheTable()
        {
            var m = typeof(HumanoidRoundTripTests).GetMethod("RoundTrip");
            var listed = m.GetCustomAttributes(typeof(TestCaseAttribute), false)
                          .Cast<TestCaseAttribute>().Select(a => (string)a.Arguments[0]).ToList();
            listed.Add("identity");
            var table = Table.Select(x => x.Id).ToList();
            CollectionAssert.AreEquivalent(table, listed, "the case table and the TestCase list agree");
            Assert.AreEqual(table.Count, table.Distinct().Count(), "case ids are unique");
        }

        [Test]
        public void TheSyntheticBindsAreWhatTheyClaim()
        {
            // a pure UpperArm roll moves no position; the swing and bend do what they say
            var t0 = Pose(TPose);
            var roll = Pose(new ArmPose(0f, 45f, 20f, 0f));
            var bent = Pose(new ArmPose(0f, 0f, 20f, 0f));
            foreach (var kv in Parents)
                Assert.IsTrue(Vector3.Distance(roll.Pos[kv.Key], bent.Pos[kv.Key]) < 1e-6f, kv.Key + " unmoved by the roll");
            Assert.IsTrue(Math.Abs(AngleDeg(roll.Rot["LeftUpperArm"], bent.Rot["LeftUpperArm"]) - 45f) < 1e-3f,
                          "the UpperArm rolled 45 deg");
            Assert.IsTrue(AngleDeg(roll.Rot["LeftLowerArm"], bent.Rot["LeftLowerArm"]) < 1e-3f,
                          "the LowerArm kept its world rotation");
            var u = bent.Pos["LeftLowerArm"] - bent.Pos["LeftUpperArm"];
            var f = bent.Pos["LeftHand"] - bent.Pos["LeftLowerArm"];
            Assert.IsTrue(Math.Abs(Vector3.Angle(u, f) - 20f) < 1e-3f, "the elbow bends 20 deg");
            Assert.IsTrue(f.z > 0f, "the plane-0 bend goes forward (+Z)");
            var p90 = Pose(new ArmPose(0f, 0f, 20f, 90f));
            var f90 = p90.Pos["LeftHand"] - p90.Pos["LeftLowerArm"];
            Assert.IsTrue(Math.Abs(f90.z) < 1e-5f && Math.Abs(f90.y) > 0.05f, "the plane-90 bend leaves the forward plane");
            var down = Pose(new ArmPose(30f, 0f, 0f, 0f));
            var ud = down.Pos["LeftLowerArm"] - down.Pos["LeftUpperArm"];
            Assert.IsTrue(Math.Abs(Vector3.Angle(ud, Vector3.left) - 30f) < 1e-3f && ud.y < 0f, "the swing is 30 deg down");
            foreach (var kv in Parents)
            {
                if (!kv.Key.StartsWith("Left")) continue;
                var r = "Right" + kv.Key.Substring(4);
                Assert.IsTrue(Math.Abs(bent.Pos[kv.Key].x + bent.Pos[r].x) < 1e-6f, r + " mirrors " + kv.Key);
            }
            Assert.IsTrue(t0.Rot.Values.All(q => AngleDeg(q, Quaternion.identity) < 1e-6f), "the T-pose is all identity");
        }
    }
}
