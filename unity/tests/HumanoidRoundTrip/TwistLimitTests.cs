// B7 synthetic experiment: can a HumanLimit centre each twist window on the bind?
//
// docs/r14/evidence/replay-r1/limbs/10-calibration-package-b.md (B6 result, B7):
// calibrating the reference roll removed the static humerus roll but pushed
// the bind ~54 deg (Arm Twist) / ~75 deg (Forearm Twist) off-centre in Unity's
// 180-deg twist windows. B7 asks whether Unity's per-bone HumanLimit
// (useDefaultValues / min / max / center) can centre each window on the bind
// while keeping the evaluated neutral. This fixture answers it on the SAME
// runtime-built synthetic humanoid as HumanoidRoundTripTests (its rig builder
// is reused, not copied), per side, for six limit configurations:
//
//   default            useDefaultValues = true (Unity's own ranges)
//   explicit_default   useDefaultValues = false, min/max = HumanTrait defaults,
//                      centre zero                       -- CONTROL: == default
//   ignored_centre     the derived centre, useDefaultValues = true
//                                                        -- CONTROL: == default
//   centre_only        the derived centre, default min/max
//   range_only         min/max shifted by the bind offset, centre zero
//   centre_range       the derived centre, min/max widened by |offset|
//
// on two binds (bend20_plane45 = B5's bend-plane case; straight_roll45_forearm60
// = a straight arm with an UpperArm roll and a carried forearm roll) and two
// references (tpose; tpose_b6roll = a B6-style UpperArm-only reference roll,
// CALIBRATED here by B6's own two-point method). upperArmTwist = lowerArmTwist
// = 1, the real rig's distribution (d5f8fe43, twist 1/1), so each twist bone
// carries its whole muscle.
//
// EVERY derived value (the centre, the range shift and its sign, the B6 roll)
// is measured at run time from the rig itself and written with its derivation.
//
// ASSERTED (laws, not the hypothesis): a valid human Avatar; both Hands
// preserved by the Get/Set round trip (< 0.05 deg, as B5 observed); the two
// CONTROLS equal default within 0.01 deg on every recorded angle.
// EVALUATED, never asserted here: B7's criteria 1-5 -- in Python
// (factory/limbs/twistlimits.py, tests/unit/motion/test_humanoid_twist_limits_harness.py).
// Each case writes <AF_UNITY_TEST_OUT>/humanoid_twist_limits/<bind>__<reference>__<config>.json
// BEFORE its assertions run.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using AfBridgeTests.Support;
using AvatarFactory;
using NUnit.Framework;
using UnityEngine;
using H = AfBridgeTests.HumanoidRoundTrip.HumanoidRoundTripTests;

namespace AfBridgeTests.HumanoidTwistLimits
{
    public class TwistLimitTests
    {
        const string Harness = "humanoid_twist_limits";
        const float HandTolDeg = 0.05f;
        const double ControlTolDeg = 0.01;
        const float UpperArmTwistFraction = 1f;
        const float LowerArmTwistFraction = 1f;
        const int SweepSteps = 41;
        const float CalibrationRollDeg = 30f;
        const double CombinedElbowDeg = 90.0;
        const float CombinedForearmTwist = 0.5f;
        //: a twist projection norm below cos(85 deg) (swing > 170 deg) is UNDEFINED,
        //: exactly factory.limbs.mechoracle.decompose(q, axis, max_valid_swing_deg=170)
        const double UndefinedSwingHalfDeg = 85.0;
        static readonly double UndefinedNorm = Math.Cos(UndefinedSwingHalfDeg * Math.PI / 180.0);

        static readonly string[] Binds = { "bend20_plane45", "straight_roll45_forearm60" };
        static readonly string[] References = { "tpose", "tpose_b6roll" };
        static readonly string[] Configs =
        {
            "default", "explicit_default", "ignored_centre", "centre_only", "range_only", "centre_range",
        };
        static readonly string[] ArmSegs = { "UpperArm", "LowerArm", "Hand" };

        // ------------------------------------------------------------------
        // the twist dofs under test
        // ------------------------------------------------------------------
        sealed class TwistDof
        {
            public string Bone, Muscle, Parent, AxisChild, ChainParent, ChainDistal;
        }

        //: bone measure = the bone relative to its PARENT about its own axis;
        //: chain measure = the next segment relative to the bone's parent, same axis
        static readonly TwistDof[] Dofs =
        {
            new TwistDof { Bone = "UpperArm", Muscle = "Arm Twist In-Out", Parent = "Shoulder", AxisChild = "LowerArm",
                           ChainParent = "Shoulder", ChainDistal = "LowerArm" },
            new TwistDof { Bone = "LowerArm", Muscle = "Forearm Twist In-Out", Parent = "UpperArm", AxisChild = "Hand",
                           ChainParent = "UpperArm", ChainDistal = "Hand" },
        };

        static H.WorldPose BindPose(string id)
        {
            switch (id)
            {
                case "bend20_plane45": return H.Pose(new H.ArmPose(0f, 0f, 20f, 45f), 0f);
                case "straight_roll45_forearm60": return H.Pose(new H.ArmPose(0f, 45f, 0f, 0f), 60f);
            }
            Assert.Fail("no bind " + id);
            return null;
        }

        static JsonObj BindJson(string id)
        {
            switch (id)
            {
                case "bend20_plane45":
                    return new H.ArmPose(0f, 0f, 20f, 45f).Json().Set("lower_arm_roll_deg", 0f).Set("id", id);
                case "straight_roll45_forearm60":
                    return new H.ArmPose(0f, 45f, 0f, 0f).Json().Set("lower_arm_roll_deg", 60f).Set("id", id);
            }
            return null;
        }

        // ------------------------------------------------------------------
        // double-precision quaternion math, written here (independent of
        // Unity's float Quaternion operators)
        // ------------------------------------------------------------------
        struct DQ
        {
            public double W, X, Y, Z;
            public DQ(double w, double x, double y, double z) { W = w; X = x; Y = y; Z = z; }
            public static DQ Of(Quaternion q) { return new DQ(q.w, q.x, q.y, q.z).Unit(); }
            public DQ Conj() { return new DQ(W, -X, -Y, -Z); }
            public DQ Unit()
            {
                var n = Math.Sqrt(W * W + X * X + Y * Y + Z * Z);
                return new DQ(W / n, X / n, Y / n, Z / n);
            }
            public static DQ operator *(DQ a, DQ b)
            {
                return new DQ(a.W * b.W - a.X * b.X - a.Y * b.Y - a.Z * b.Z,
                              a.W * b.X + a.X * b.W + a.Y * b.Z - a.Z * b.Y,
                              a.W * b.Y - a.X * b.Z + a.Y * b.W + a.Z * b.X,
                              a.W * b.Z + a.X * b.Y - a.Y * b.X + a.Z * b.W);
            }
            public double[] Rotate(double[] v)
            {
                var r = this * new DQ(0.0, v[0], v[1], v[2]) * Conj();
                return new[] { r.X, r.Y, r.Z };
            }
            public static DQ AxisAngle(double[] axis, double deg)
            {
                var n = Math.Sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
                var h = deg * Math.PI / 360.0;
                var s = Math.Sin(h) / n;
                return new DQ(Math.Cos(h), axis[0] * s, axis[1] * s, axis[2] * s);
            }
        }

        static double[] V(Vector3 v) { return new[] { (double)v.x, (double)v.y, (double)v.z }; }

        static double WrapD(double deg)
        {
            var r = (deg + 180.0) % 360.0;
            if (r <= 0.0) r += 360.0;
            return r - 180.0;
        }

        //: whole rotation angle between two orientations, double precision
        static double AngleD(Quaternion a, Quaternion b)
        {
            var d = DQ.Of(a).Conj() * DQ.Of(b);
            var v = Math.Sqrt(d.X * d.X + d.Y * d.Y + d.Z * d.Z);
            return 2.0 * Math.Atan2(v, Math.Abs(d.W)) * 180.0 / Math.PI;
        }

        sealed class Decomp
        {
            public bool Defined;
            public double Twist = double.NaN, Swing = double.NaN, Norm = double.NaN;
            public string Reason;
            public DQ Q;
            public double[] Axis;
        }

        //: swing-twist of q about `axis` (both in the same frame). Hemisphere w >= 0.
        //: UNDEFINED -- never 0 -- for a zero axis or a projection norm below cos(85 deg).
        static Decomp Decompose(DQ q, double[] axis)
        {
            var r = new Decomp { Q = q, Axis = axis };
            var na = Math.Sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            if (!(na > 1e-9)) { r.Reason = "UNDEFINED: zero-length twist axis"; return r; }
            var c = q.Unit();
            if (c.W < 0.0) c = new DQ(-c.W, -c.X, -c.Y, -c.Z);
            var p = (c.X * axis[0] + c.Y * axis[1] + c.Z * axis[2]) / na;
            var n = Math.Sqrt(c.W * c.W + p * p);
            r.Norm = n;
            r.Swing = 2.0 * Math.Acos(Math.Min(1.0, n)) * 180.0 / Math.PI;
            if (n < UndefinedNorm)
            {
                r.Reason = "UNDEFINED: twist projection norm " + n.ToString("R", CultureInfo.InvariantCulture)
                           + " < cos(85 deg) (swing > 170 deg)";
                return r;
            }
            r.Defined = true;
            r.Twist = WrapD(2.0 * Math.Atan2(p, c.W) * 180.0 / Math.PI);
            return r;
        }

        //: the rotation of `distal` relative to `parent`, relative to the same
        //: relation at the bind, in the distal's bind-local frame; the axis is the
        //: world bone axis (bone -> axisChild at the bind) in that frame
        static Decomp Relative(Quaternion parentBind, Quaternion distalBind, Quaternion parentNow, Quaternion distalNow,
                               Vector3 worldAxisAtBind)
        {
            var relBind = DQ.Of(parentBind).Conj() * DQ.Of(distalBind);
            var relNow = DQ.Of(parentNow).Conj() * DQ.Of(distalNow);
            var q = relBind.Conj() * relNow;
            var axis = DQ.Of(distalBind).Conj().Rotate(V(worldAxisAtBind));
            return Decompose(q, axis);
        }

        static string Num(double d)
        {
            return double.IsNaN(d) || double.IsInfinity(d) ? "null" : d.ToString("R", CultureInfo.InvariantCulture);
        }

        static string Arr(params double[] v) { return "[" + string.Join(",", v.Select(Num).ToArray()) + "]"; }

        static JsonObj DecompJson(Decomp d)
        {
            return new JsonObj()
                .Set("status", d.Defined ? "DEFINED" : "UNDEFINED")
                .SetRaw("twist_deg", Num(d.Twist))
                .SetRaw("swing_deg", Num(d.Swing))
                .SetRaw("projection_norm", Num(d.Norm))
                .SetRaw("q_wxyz", Arr(d.Q.W, d.Q.X, d.Q.Y, d.Q.Z))
                .SetRaw("axis", Arr(d.Axis))
                .Set("reason", d.Reason);
        }

        // ------------------------------------------------------------------
        // the rig: the SAME synthetic humanoid as HumanoidRoundTripTests
        // ------------------------------------------------------------------
        sealed class Rig : IDisposable
        {
            public GameObject Root;
            public Avatar Avatar;
            public HumanPoseHandler Handler;
            public readonly Dictionary<string, Transform> T = new Dictionary<string, Transform>();
            public bool Valid, Human;

            public void Dispose()
            {
                if (Handler != null) Handler.Dispose();
                if (Root != null) UnityEngine.Object.DestroyImmediate(Root);
                if (Avatar != null) UnityEngine.Object.DestroyImmediate(Avatar);
            }

            public Dictionary<string, Quaternion> Rot()
            {
                return H.Parents.ToDictionary(kv => kv.Key, kv => T[kv.Key].rotation);
            }

            public Dictionary<string, Vector3> Pos()
            {
                return H.Parents.ToDictionary(kv => kv.Key, kv => T[kv.Key].position);
            }
        }

        static Rig Build(H.WorldPose bind, H.WorldPose reference, Dictionary<string, HumanLimit> limits)
        {
            var rig = new Rig();
            try
            {
                rig.Root = new GameObject(H.RootName);
                foreach (var kv in H.Parents)
                {
                    var go = new GameObject(kv.Key);
                    go.transform.SetParent(kv.Value == null ? rig.Root.transform : rig.T[kv.Value], false);
                    rig.T[kv.Key] = go.transform;
                }
                H.Apply(bind, rig.T);
                var human = H.Mapping();
                for (var i = 0; i < human.Length; i++)
                {
                    HumanLimit l;
                    if (limits != null && limits.TryGetValue(human[i].boneName, out l))
                    {
                        var hb = human[i];
                        hb.limit = l;
                        human[i] = hb;
                    }
                }
                var description = new HumanDescription
                {
                    human = human,
                    skeleton = H.Skeleton(reference),
                    upperArmTwist = UpperArmTwistFraction,
                    lowerArmTwist = LowerArmTwistFraction,
                    upperLegTwist = 0.5f,
                    lowerLegTwist = 0.5f,
                    armStretch = 0.05f,
                    legStretch = 0.05f,
                    feetSpacing = 0f,
                    hasTranslationDoF = false,
                };
                rig.Avatar = AvatarBuilder.BuildHumanAvatar(rig.Root, description);
                rig.Valid = rig.Avatar != null && rig.Avatar.isValid;
                rig.Human = rig.Avatar != null && rig.Avatar.isHuman;
                if (rig.Valid && rig.Human)
                {
                    var animator = rig.Root.AddComponent<Animator>();
                    animator.avatar = rig.Avatar;
                    rig.Handler = new HumanPoseHandler(rig.Avatar, rig.Root.transform);
                }
                return rig;
            }
            catch
            {
                rig.Dispose();
                throw;
            }
        }

        // ------------------------------------------------------------------
        // limits
        // ------------------------------------------------------------------
        static HumanBodyBones Hbb(string name)
        {
            return (HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), name, false);
        }

        //: the dof index of the bone's twist muscle, found by name (never assumed)
        static int TwistDofIndex(string boneName)
        {
            var hb = (int)Hbb(boneName);
            for (var d = 0; d < 3; d++)
            {
                var m = HumanTrait.MuscleFromBone(hb, d);
                if (m >= 0 && HumanTrait.MuscleName[m].Contains("Twist")) return d;
            }
            Assert.Fail(boneName + " has no twist muscle");
            return -1;
        }

        static float TwistDefault(string boneName, bool max)
        {
            var m = HumanTrait.MuscleFromBone((int)Hbb(boneName), TwistDofIndex(boneName));
            return max ? HumanTrait.GetMuscleDefaultMax(m) : HumanTrait.GetMuscleDefaultMin(m);
        }

        static float AxisLength(H.WorldPose reference, string bone, string axisChild)
        {
            return Vector3.Distance(reference.Pos[bone], reference.Pos[axisChild]);
        }

        //: one bone's HumanLimit: Unity's default min/max on EVERY dof carrying a
        //: muscle, then the twist dof's centre and min/max shifts applied
        static HumanLimit MakeLimit(string boneName, bool useDefault, float centreTwist, float minShift, float maxShift,
                                    float axisLength)
        {
            var hb = (int)Hbb(boneName);
            var min = Vector3.zero;
            var max = Vector3.zero;
            for (var d = 0; d < 3; d++)
            {
                var m = HumanTrait.MuscleFromBone(hb, d);
                if (m < 0) continue;
                min[d] = HumanTrait.GetMuscleDefaultMin(m);
                max[d] = HumanTrait.GetMuscleDefaultMax(m);
            }
            var td = TwistDofIndex(boneName);
            min[td] += minShift;
            max[td] += maxShift;
            var centre = Vector3.zero;
            centre[td] = centreTwist;
            return new HumanLimit
            {
                useDefaultValues = useDefault,
                min = min,
                max = max,
                center = centre,
                axisLength = axisLength,
            };
        }

        static JsonObj LimitJson(string boneName, HumanLimit l)
        {
            return new JsonObj()
                .Set("twist_dof", TwistDofIndex(boneName))
                .Set("twist_muscle", HumanTrait.MuscleName[HumanTrait.MuscleFromBone((int)Hbb(boneName), TwistDofIndex(boneName))])
                .Set("use_default_values", l.useDefaultValues)
                .SetRaw("min", Arr(l.min.x, l.min.y, l.min.z))
                .SetRaw("max", Arr(l.max.x, l.max.y, l.max.z))
                .SetRaw("center", Arr(l.center.x, l.center.y, l.center.z))
                .Set("axis_length", l.axisLength);
        }

        //: key side+bone -> (centre, minShift, maxShift, useDefault) as the config says
        static Dictionary<string, HumanLimit> Limits(string config, H.WorldPose reference, Derivation dv)
        {
            var o = new Dictionary<string, HumanLimit>();
            foreach (var side in H.Sides)
                foreach (var dof in Dofs)
                {
                    var name = side + dof.Bone;
                    var len = AxisLength(reference, name, side + dof.AxisChild);
                    float c = 0f, lo = 0f, hi = 0f;
                    var useDefault = false;
                    var off = dv == null ? 0f : dv.OffsetDeg[name];
                    switch (config)
                    {
                        case "default": useDefault = true; break;
                        case "explicit_default": break;
                        case "ignored_centre": useDefault = true; c = dv.CentreSign[name] * off; break;
                        case "centre_only": c = dv.CentreSign[name] * off; break;
                        case "range_only": lo = hi = dv.RangeSign[name] * off; break;
                        case "centre_range":
                            c = dv.CentreSign[name] * off;
                            lo = -Math.Abs(off);
                            hi = Math.Abs(off);
                            break;
                        // derivation probes
                        case "probe_centre_plus": c = off; break;
                        case "probe_centre_minus": c = -off; break;
                        case "probe_range_plus": lo = hi = off; break;
                        case "probe_range_minus": lo = hi = -off; break;
                        default: Assert.Fail("no config " + config); break;
                    }
                    o[name] = MakeLimit(name, useDefault, c, lo, hi, len);
                }
            return o;
        }

        // ------------------------------------------------------------------
        // derivation (per bind x reference, measured on the rig, cached)
        // ------------------------------------------------------------------
        sealed class Derivation
        {
            public H.WorldPose Reference;
            public JsonObj ReferenceJson;
            public readonly Dictionary<string, float> OffsetDeg = new Dictionary<string, float>();
            public readonly Dictionary<string, float> CentreSign = new Dictionary<string, float>();
            public readonly Dictionary<string, float> RangeSign = new Dictionary<string, float>();
            public JsonObj Json;
        }

        static readonly Dictionary<string, Derivation> Cache = new Dictionary<string, Derivation>();

        static float[] BindMuscles(Rig rig)
        {
            var p = new HumanPose();
            rig.Handler.GetHumanPose(ref p);
            return (float[])p.muscles.Clone();
        }

        static float[] ProbeMuscles(H.WorldPose bind, H.WorldPose reference, Dictionary<string, HumanLimit> limits,
                                    string what)
        {
            using (var rig = Build(bind, reference, limits))
            {
                if (!rig.Valid || !rig.Human) Assert.Fail(what + ": the probe Avatar is not a valid human");
                return BindMuscles(rig);
            }
        }

        //: signed roll (deg) of the round-trip world delta about the bind UpperArm axis
        //: (B5/B6's measure), per side
        static Dictionary<string, double> RoundTripUpperArmAxial(H.WorldPose bind, H.WorldPose reference)
        {
            return RoundTripAxial(bind, reference, "UpperArm", "LowerArm");
        }

        //: the round-trip axial rotation of one segment about its own bind axis (seg -> child)
        static Dictionary<string, double> RoundTripAxial(H.WorldPose bind, H.WorldPose reference,
                                                         string seg, string child)
        {
            using (var rig = Build(bind, reference, Limits("default", reference, null)))
            {
                if (!rig.Valid || !rig.Human) Assert.Fail("B6 calibration: the Avatar is not a valid human");
                var r0 = rig.Rot();
                var p0 = rig.Pos();
                var pose = new HumanPose();
                rig.Handler.GetHumanPose(ref pose);
                rig.Handler.SetHumanPose(ref pose);
                var r1 = rig.Rot();
                var o = new Dictionary<string, double>();
                foreach (var side in H.Sides)
                {
                    var d = DQ.Of(r1[side + seg]) * DQ.Of(r0[side + seg]).Conj();
                    var axis = V(p0[side + child] - p0[side + seg]);
                    var dec = Decompose(d, axis);
                    o[side] = dec.Defined ? dec.Twist : double.NaN;
                }
                return o;
            }
        }

        static Derivation Derive(string bindId, string refId)
        {
            var key = bindId + "__" + refId;
            Derivation dv;
            if (Cache.TryGetValue(key, out dv)) return dv;
            dv = new Derivation();
            var bind = BindPose(bindId);
            var json = new JsonObj();

            // 1. the reference
            if (refId == "tpose")
            {
                dv.Reference = H.Pose(H.TPose, 0f);
                dv.ReferenceJson = H.TPose.Json().Set("id", refId).Set("reference_roll_deg", 0f)
                                    .Set("reference_roll", "none");
            }
            else if (refId == "tpose_b6roll")
            {
                // B6's two-point calibration: round-trip UpperArm axial at roll 0 and
                // at roll 30 (UpperArm only, children counter-rotated; Right mirrored),
                // solved linearly (signed) per side for the roll that zeroes it
                var a0 = RoundTripUpperArmAxial(bind, H.Pose(H.TPose, 0f));
                var a1 = RoundTripUpperArmAxial(bind, H.Pose(new H.ArmPose(0f, CalibrationRollDeg, 0f, 0f), 0f));
                var solved = new Dictionary<string, double>();
                var cal = new JsonObj().Set("method", "B6 two-point signed linear fit; roll on the UpperArm reference only")
                                       .Set("calibration_roll_deg", CalibrationRollDeg);
                foreach (var side in H.Sides)
                {
                    var slope = (a1[side] - a0[side]) / CalibrationRollDeg;
                    solved[side] = Math.Abs(slope) > 1e-6 ? -a0[side] / slope : double.NaN;
                    cal.Set(side, new JsonObj().SetRaw("axial_at_roll_0_deg", Num(a0[side]))
                                               .SetRaw("axial_at_calibration_roll_deg", Num(a1[side]))
                                               .SetRaw("slope_per_deg", Num(slope))
                                               .SetRaw("solved_roll_deg", Num(solved[side])));
                }
                // the reference is built Left-side and mirrored, so the Left solution is used
                var roll = double.IsNaN(solved["Left"]) ? 0f : (float)solved["Left"];
                // SECANT REFINEMENT (run 20260929T083241Z: the two-point fit left 0.406 deg on
                // the bent bind -- the relation is not exactly linear). Iterate from the
                // two-point solution until |round-trip axial| < 0.001 deg, at most 8 steps;
                // every iterate is recorded. The pass criteria are unchanged.
                if (!double.IsNaN(solved["Left"]))
                {
                    double rPrev = CalibrationRollDeg, aPrev = a1["Left"];
                    double rCur = roll, aCur = RoundTripUpperArmAxial(bind, H.Pose(new H.ArmPose(0f, (float)rCur, 0f, 0f), 0f))["Left"];
                    var iters = new List<string>();
                    iters.Add(rCur.ToString("R", CultureInfo.InvariantCulture) + ":" + aCur.ToString("R", CultureInfo.InvariantCulture));
                    for (var k = 0; k < 12 && Math.Abs(aCur) >= 1e-5; k++)
                    {
                        var den = aCur - aPrev;
                        if (Math.Abs(den) < 1e-12) break;
                        var rNext = rCur - aCur * (rCur - rPrev) / den;
                        rPrev = rCur; aPrev = aCur; rCur = rNext;
                        aCur = RoundTripUpperArmAxial(bind, H.Pose(new H.ArmPose(0f, (float)rCur, 0f, 0f), 0f))["Left"];
                        iters.Add(rCur.ToString("R", CultureInfo.InvariantCulture) + ":" + aCur.ToString("R", CultureInfo.InvariantCulture));
                    }
                    cal.SetStrings("secant_roll_deg_colon_axial_deg", iters)
                       .SetRaw("secant_tolerance_deg", Num(1e-5))
                       .Set("secant_converged", Math.Abs(aCur) < 1e-5);
                    roll = (float)rCur;
                }
                // FOREARM: the same calibration for a LowerArm(+hand) reference roll, after the
                // upper arm converged (run 20260929T083354Z left 0.0123 deg of LowerArm twist)
                float lowerRoll = 0f;
                {
                    var upperArm = new H.ArmPose(0f, roll, 0f, 0f);
                    Func<double, double> f = lr => RoundTripAxial(bind, H.Pose(upperArm, (float)lr), "LowerArm", "Hand")["Left"];
                    double rPrev = 0.0, aPrev = f(0.0), rCur = CalibrationRollDeg, aCur = f(rCur);
                    var fit = new List<string>();
                    fit.Add(rPrev.ToString("R", CultureInfo.InvariantCulture) + ":" + aPrev.ToString("R", CultureInfo.InvariantCulture));
                    fit.Add(rCur.ToString("R", CultureInfo.InvariantCulture) + ":" + aCur.ToString("R", CultureInfo.InvariantCulture));
                    if (Math.Abs(aPrev) < 1e-3)
                    {
                        // already within tolerance with NO forearm roll: never adopt the probe value
                        rCur = 0.0; aCur = aPrev;
                    }
                    for (var k = 0; k < 10 && Math.Abs(aCur) >= 1e-3; k++)
                    {
                        var den = aCur - aPrev;
                        if (Math.Abs(den) < 1e-12) break;
                        var rNext = rCur - aCur * (rCur - rPrev) / den;
                        if (Math.Abs(rNext) > 180.0)
                        {
                            // no usable slope: the forearm reference roll does not move the residual
                            fit.Add("diverged:" + rNext.ToString("R", CultureInfo.InvariantCulture));
                            break;
                        }
                        rPrev = rCur; aPrev = aCur; rCur = rNext; aCur = f(rCur);
                        fit.Add(rCur.ToString("R", CultureInfo.InvariantCulture) + ":" + aCur.ToString("R", CultureInfo.InvariantCulture));
                    }
                    var ok = Math.Abs(aCur) < 1e-3;
                    lowerRoll = ok ? (float)rCur : 0f;
                    cal.SetStrings("forearm_secant_roll_deg_colon_axial_deg", fit)
                       .Set("forearm_converged", ok)
                       .SetRaw("forearm_reference_roll_deg", Num(lowerRoll));
                }
                cal.Set("used", "Left solution, mirrored onto the Right (the synthetic rig is an exact mirror)")
                   .SetRaw("right_minus_left_deg", Num(solved["Right"] - solved["Left"]))
                   .Set("status", double.IsNaN(solved["Left"]) ? "UNSOLVED (zero slope): roll 0 used" : "SOLVED");
                var refArm = new H.ArmPose(0f, roll, 0f, 0f);
                dv.Reference = H.Pose(refArm, lowerRoll);
                var after = RoundTripUpperArmAxial(bind, dv.Reference);
                var afterF = RoundTripAxial(bind, dv.Reference, "LowerArm", "Hand");
                cal.Set("verify", new JsonObj().SetRaw("Left_axial_deg", Num(after["Left"]))
                                               .SetRaw("Right_axial_deg", Num(after["Right"]))
                                               .SetRaw("Left_forearm_axial_deg", Num(afterF["Left"]))
                                               .SetRaw("Right_forearm_axial_deg", Num(afterF["Right"])));
                dv.ReferenceJson = refArm.Json().Set("id", refId).Set("reference_roll_deg", roll)
                                         .Set("reference_roll", cal);
            }
            else Assert.Fail("no reference " + refId);

            // 2. the bind's twist offset, read by Unity in the DEFAULT configuration
            var mb = ProbeMuscles(bind, dv.Reference, Limits("default", dv.Reference, null), "default");
            var offsets = new JsonObj();
            foreach (var side in H.Sides)
                foreach (var dof in Dofs)
                {
                    var name = side + dof.Bone;
                    var m = mb[H.MuscleIndex(side + " " + dof.Muscle)];
                    var lo = TwistDefault(name, false);
                    var hi = TwistDefault(name, true);
                    var off = m >= 0f ? m * hi : -m * lo;
                    dv.OffsetDeg[name] = off;
                    offsets.Set(name, new JsonObj().Set("muscle", side + " " + dof.Muscle).Set("default_bind_muscle", m)
                                                   .Set("default_min_deg", lo).Set("default_max_deg", hi)
                                                   .Set("offset_deg", off)
                                                   .Set("rule", "offset = m * max (m >= 0) or -m * min (m < 0)"));
                }
            json.Set("offset", offsets);

            // 3. the SIGN of the centre and of the range shift: probe both, keep the
            //    one that brings the bind's own twist muscle closer to 0
            var probes = new JsonObj();
            foreach (var pair in new[] { new[] { "centre", "probe_centre_plus", "probe_centre_minus" },
                                         new[] { "range", "probe_range_plus", "probe_range_minus" } })
            {
                var mp = ProbeMuscles(bind, dv.Reference, Limits(pair[1], dv.Reference, dv), pair[1]);
                var mm = ProbeMuscles(bind, dv.Reference, Limits(pair[2], dv.Reference, dv), pair[2]);
                var block = new JsonObj();
                foreach (var side in H.Sides)
                    foreach (var dof in Dofs)
                    {
                        var name = side + dof.Bone;
                        var i = H.MuscleIndex(side + " " + dof.Muscle);
                        var sign = Math.Abs(mp[i]) <= Math.Abs(mm[i]) ? 1f : -1f;
                        var moved = Math.Max(Math.Abs(mp[i] - mb[i]), Math.Abs(mm[i] - mb[i]));
                        (pair[0] == "centre" ? dv.CentreSign : dv.RangeSign)[name] = sign;
                        block.Set(name, new JsonObj().Set("bind_muscle_default", mb[i])
                                                     .Set("bind_muscle_plus", mp[i]).Set("bind_muscle_minus", mm[i])
                                                     .Set("sign", sign)
                                                     .Set("max_change_of_bind_muscle", moved)
                                                     .Set("moves_bind_muscle", moved > 1e-4f));
                    }
                probes.Set(pair[0], block);
            }
            json.Set("sign_probes", probes)
                .Set("rule", "centre = sign_centre * offset on the twist dof; range_only shifts min and max by "
                             + "sign_range * offset; centre_range widens min/max by |offset| with the centre; each "
                             + "sign is the probe (+offset vs -offset, useDefaultValues false) whose bind twist "
                             + "muscle is closer to 0; ties keep +");

            // 4. an independent reading of the bind's twist against the reference
            var indep = new JsonObj();
            foreach (var side in H.Sides)
                foreach (var dof in Dofs)
                {
                    var b = side + dof.Bone;
                    var p = side + dof.Parent;
                    var c = side + dof.AxisChild;
                    var d = Relative(dv.Reference.Rot[p], dv.Reference.Rot[b], bind.Rot[p], bind.Rot[b],
                                     dv.Reference.Pos[c] - dv.Reference.Pos[b]);
                    indep.Set(b, DecompJson(d));
                }
            json.Set("bind_twist_vs_reference_independent", indep);
            dv.Json = json;
            Cache[key] = dv;
            return dv;
        }

        // ------------------------------------------------------------------
        // measurement of one configuration
        // ------------------------------------------------------------------
        sealed class Result
        {
            public bool Valid, Human;
            public readonly Dictionary<string, double> HandDeltaDeg = new Dictionary<string, double>();
            public readonly SortedDictionary<string, double> Angles = new SortedDictionary<string, double>(StringComparer.Ordinal);
            public JsonObj Json;
        }

        static void Record(Result r, string path, Decomp d)
        {
            r.Angles[path] = d.Defined ? d.Twist : double.NaN;
        }

        static double ChainMax(Dictionary<string, Quaternion> a, Dictionary<string, Quaternion> b)
        {
            return H.Sides.Max(side => ChainMaxSide(a, b, side));
        }

        //: the worst whole-rotation change of UpperArm / LowerArm / Hand on ONE side
        static double ChainMaxSide(Dictionary<string, Quaternion> a, Dictionary<string, Quaternion> b, string side)
        {
            var worst = 0.0;
            foreach (var seg in ArmSegs) worst = Math.Max(worst, AngleD(a[side + seg], b[side + seg]));
            return worst;
        }

        static double ElbowDeg(Dictionary<string, Vector3> p, string side)
        {
            var u = V(p[side + "LowerArm"] - p[side + "UpperArm"]);
            var f = V(p[side + "Hand"] - p[side + "LowerArm"]);
            var dot = u[0] * f[0] + u[1] * f[1] + u[2] * f[2];
            var cx = u[1] * f[2] - u[2] * f[1];
            var cy = u[2] * f[0] - u[0] * f[2];
            var cz = u[0] * f[1] - u[1] * f[0];
            return Math.Atan2(Math.Sqrt(cx * cx + cy * cy + cz * cz), dot) * 180.0 / Math.PI;
        }

        static void SetMuscles(Rig rig, float[] muscles, Vector3 bodyPos, Quaternion bodyRot)
        {
            var pose = new HumanPose { bodyPosition = bodyPos, bodyRotation = bodyRot, muscles = (float[])muscles.Clone() };
            rig.Handler.SetHumanPose(ref pose);
        }

        static Result Run(string bindId, string refId, string config)
        {
            var dv = Derive(bindId, refId);
            var bind = BindPose(bindId);
            var reference = dv.Reference;
            var limits = Limits(config, reference, dv);
            var res = new Result();
            var limitsJson = new JsonObj();
            foreach (var kv in limits.OrderBy(k => k.Key, StringComparer.Ordinal))
                limitsJson.Set(kv.Key, LimitJson(kv.Key, kv.Value));
            var json = new JsonObj()
                .Set("case", bindId + "__" + refId + "__" + config)
                .Set("bind", BindJson(bindId))
                .Set("reference", dv.ReferenceJson)
                .Set("config", config)
                .Set("upper_arm_twist", UpperArmTwistFraction).Set("lower_arm_twist", LowerArmTwistFraction)
                .Set("limits", limitsJson)
                .Set("derivation", dv.Json)
                .Set("undefined_rule", "twist projection norm < cos(85 deg), i.e. mechoracle.decompose(max_valid_swing_deg=170)")
                .Set("sweep_steps", SweepSteps);
            using (var rig = Build(bind, reference, limits))
            {
                res.Valid = rig.Valid;
                res.Human = rig.Human;
                json.Set("avatar_valid", res.Valid).Set("avatar_human", res.Human);
                if (!res.Valid || !res.Human)
                {
                    res.Json = json.Set("measured", false);
                    return res;
                }
                var bindRot = rig.Rot();
                var bindPos = rig.Pos();

                // (1) evaluated neutral: the preserved Get/Set round trip
                var pose = new HumanPose();
                rig.Handler.GetHumanPose(ref pose);
                var bindMuscles = (float[])pose.muscles.Clone();
                var bodyPos = pose.bodyPosition;
                var bodyRot = pose.bodyRotation;
                rig.Handler.SetHumanPose(ref pose);
                var neutralRot = rig.Rot();
                var roundtripMax = ChainMax(bindRot, neutralRot);
                res.Angles["roundtrip/arm_chain_max_delta_deg"] = roundtripMax;

                // zero-muscle pose (body from the bind)
                SetMuscles(rig, new float[bindMuscles.Length], bodyPos, bodyRot);
                var zeroRot = rig.Rot();

                var sideObj = new Dictionary<string, JsonObj>();
                foreach (var side in H.Sides)
                {
                    var sj = new JsonObj();
                    var bm = new JsonObj();
                    foreach (var dof in Dofs) bm.Set(dof.Muscle, bindMuscles[H.MuscleIndex(side + " " + dof.Muscle)]);
                    bm.Set("Forearm Stretch", bindMuscles[H.MuscleIndex(side + " Forearm Stretch")]);
                    sj.Set("bind_muscles", bm);

                    var rt = new JsonObj();
                    var zm = new JsonObj();
                    foreach (var seg in ArmSegs)
                    {
                        var n = side + seg;
                        var tot = AngleD(bindRot[n], neutralRot[n]);
                        res.Angles["roundtrip/" + n + "/total_deg"] = tot;
                        if (seg == "Hand") res.HandDeltaDeg[side] = tot;
                        rt.SetRaw(seg + "_total_deg", Num(tot));
                        var zb = AngleD(bindRot[n], zeroRot[n]);
                        var zr = AngleD(reference.Rot[n], zeroRot[n]);
                        res.Angles["zero_muscle/" + n + "/vs_bind_deg"] = zb;
                        res.Angles["zero_muscle/" + n + "/vs_reference_deg"] = zr;
                        zm.Set(seg, new JsonObj().SetRaw("vs_bind_deg", Num(zb)).SetRaw("vs_reference_deg", Num(zr)));
                    }
                    foreach (var dof in Dofs)
                    {
                        var b = side + dof.Bone;
                        var axis = bindPos[side + dof.AxisChild] - bindPos[b];
                        var p = side + dof.Parent;
                        var dn = Relative(bindRot[p], bindRot[b], neutralRot[p], neutralRot[b], axis);
                        var dz = Relative(bindRot[p], bindRot[b], zeroRot[p], zeroRot[b], axis);
                        Record(res, "roundtrip/" + b + "/bone_twist_deg", dn);
                        Record(res, "zero_muscle/" + b + "/bone_twist_deg", dz);
                        rt.Set(dof.Bone + "_bone_twist", DecompJson(dn));
                        zm.Set(dof.Bone + "_bone_twist", DecompJson(dz));
                    }
                    var sideMax = ChainMaxSide(bindRot, neutralRot, side);
                    res.Angles["roundtrip/" + side + "/arm_chain_max_delta_deg"] = sideMax;
                    rt.SetRaw("arm_chain_max_delta_deg", Num(sideMax));
                    rt.SetRaw("both_sides_arm_chain_max_delta_deg", Num(roundtripMax));
                    sj.Set("roundtrip", rt).Set("zero_muscle", zm);
                    sideObj[side] = sj;
                }

                // (2)-(4) sweeps and return to rest, per side, per twist muscle
                foreach (var side in H.Sides)
                {
                    var sweeps = new JsonObj();
                    foreach (var dof in Dofs)
                    {
                        var idx = H.MuscleIndex(side + " " + dof.Muscle);
                        var b = side + dof.Bone;
                        var p = side + dof.Parent;
                        var axis = bindPos[side + dof.AxisChild] - bindPos[b];
                        var samples = new List<JsonObj>();
                        for (var k = 0; k < SweepSteps; k++)
                        {
                            var m = -1f + 2f * k / (SweepSteps - 1);
                            var ms = (float[])bindMuscles.Clone();
                            ms[idx] = m;
                            SetMuscles(rig, ms, bodyPos, bodyRot);
                            var now = rig.Rot();
                            var back = new HumanPose();
                            rig.Handler.GetHumanPose(ref back);
                            var bone = Relative(bindRot[p], bindRot[b], now[p], now[b], axis);
                            var chain = Relative(bindRot[side + dof.ChainParent], bindRot[side + dof.ChainDistal],
                                                 now[side + dof.ChainParent], now[side + dof.ChainDistal], axis);
                            Record(res, "sweep/" + b + "/" + k.ToString("00") + "/bone", bone);
                            Record(res, "sweep/" + b + "/" + k.ToString("00") + "/chain", chain);
                            samples.Add(new JsonObj().Set("step", k).Set("muscle", m).Set("readback_muscle", back.muscles[idx])
                                                     .Set("bone", DecompJson(bone)).Set("chain", DecompJson(chain)));
                        }
                        SetMuscles(rig, bindMuscles, bodyPos, bodyRot);
                        var rest = rig.Rot();
                        var vsBind = ChainMaxSide(bindRot, rest, side);
                        var vsNeutral = ChainMaxSide(neutralRot, rest, side);
                        var vsBindBoth = ChainMax(bindRot, rest);
                        res.Angles["return/" + b + "/vs_bind_deg"] = vsBind;
                        res.Angles["return/" + b + "/vs_neutral_deg"] = vsNeutral;
                        sweeps.Set(dof.Muscle, new JsonObj()
                            .Set("muscle", side + " " + dof.Muscle)
                            .Set("bone", b).Set("parent", p)
                            .Set("chain_parent", side + dof.ChainParent).Set("chain_distal", side + dof.ChainDistal)
                            .Set("bind_muscle", bindMuscles[idx])
                            .SetObjects("samples", samples)
                            .Set("return_to_rest", new JsonObj().SetRaw("arm_chain_max_vs_bind_deg", Num(vsBind))
                                                                .SetRaw("arm_chain_max_vs_neutral_deg", Num(vsNeutral))
                                                                .SetRaw("both_sides_arm_chain_max_vs_bind_deg", Num(vsBindBoth))));
                    }
                    sideObj[side].Set("sweeps", sweeps);
                }

                // (5) combined pose: elbow flexed to 90 (geometric, 0 = straight), forearm twist 0.5
                foreach (var side in H.Sides)
                {
                    var iStretch = H.MuscleIndex(side + " Forearm Stretch");
                    var iTwist = H.MuscleIndex(side + " Forearm Twist In-Out");
                    Func<float, double> elbowAt = s =>
                    {
                        var ms = (float[])bindMuscles.Clone();
                        ms[iStretch] = s;
                        ms[iTwist] = CombinedForearmTwist;
                        SetMuscles(rig, ms, bodyPos, bodyRot);
                        return ElbowDeg(rig.Pos(), side) - CombinedElbowDeg;
                    };
                    float lo = float.NaN, hi = float.NaN;
                    var prev = elbowAt(-1f);
                    for (var k = 1; k < SweepSteps && float.IsNaN(lo); k++)
                    {
                        var s = -1f + 2f * k / (SweepSteps - 1);
                        var cur = elbowAt(s);
                        if (Math.Sign(cur) != Math.Sign(prev) || cur == 0.0) { lo = s - 2f / (SweepSteps - 1); hi = s; }
                        prev = cur;
                    }
                    var cj = new JsonObj().SetRaw("target_elbow_flexion_deg", Num(CombinedElbowDeg))
                                          .Set("forearm_twist_muscle", CombinedForearmTwist)
                                          .Set("bind_forearm_twist_muscle", bindMuscles[iTwist])
                                          .Set("elbow_definition", "angle between UpperArm->LowerArm and LowerArm->Hand, 0 = straight");
                    if (float.IsNaN(lo))
                    {
                        cj.Set("status", "UNREACHED: no Forearm Stretch value in [-1, 1] gives the target flexion");
                        res.Angles["combined/" + side + "/bone"] = double.NaN;
                        res.Angles["combined/" + side + "/chain"] = double.NaN;
                    }
                    else
                    {
                        var flo = elbowAt(lo);
                        for (var it = 0; it < 40; it++)
                        {
                            var mid = 0.5f * (lo + hi);
                            var fm = elbowAt(mid);
                            if (Math.Sign(fm) == Math.Sign(flo)) { lo = mid; flo = fm; } else hi = mid;
                        }
                        var s = 0.5f * (lo + hi);
                        var err = elbowAt(s);
                        var now = rig.Rot();
                        var b = side + "LowerArm";
                        var axis = bindPos[side + "Hand"] - bindPos[b];
                        var bone = Relative(bindRot[side + "UpperArm"], bindRot[b], now[side + "UpperArm"], now[b], axis);
                        var chain = Relative(bindRot[side + "UpperArm"], bindRot[side + "Hand"],
                                             now[side + "UpperArm"], now[side + "Hand"], axis);
                        Record(res, "combined/" + side + "/bone", bone);
                        Record(res, "combined/" + side + "/chain", chain);
                        cj.Set("status", "POSED").Set("forearm_stretch_muscle", s)
                          .SetRaw("elbow_flexion_deg", Num(err + CombinedElbowDeg))
                          .Set("bone", DecompJson(bone)).Set("chain", DecompJson(chain))
                          .Set("bone_measure", b + " relative to " + side + "UpperArm, about the forearm axis, vs bind")
                          .Set("chain_measure", side + "Hand relative to " + side + "UpperArm, about the forearm axis, vs bind");
                    }
                    SetMuscles(rig, bindMuscles, bodyPos, bodyRot);
                    sideObj[side].Set("combined", cj);
                }

                var sidesOut = new JsonObj();
                foreach (var side in H.Sides) sidesOut.Set(side, sideObj[side]);
                res.Json = json.Set("measured", true)
                    .SetRaw("roundtrip_arm_chain_max_delta_deg", Num(roundtripMax))
                    .Set("sides", sidesOut);
                return res;
            }
        }

        // ------------------------------------------------------------------
        // controls
        // ------------------------------------------------------------------
        //: max |a - b| over every recorded angle; a status mismatch (one
        //: UNDEFINED) or a missing key is +infinity
        static double MaxDiff(Result a, Result b, out string worstKey, out int compared)
        {
            var worst = 0.0;
            worstKey = "";
            compared = 0;
            foreach (var k in a.Angles.Keys.Union(b.Angles.Keys))
            {
                double x, y;
                var d = !a.Angles.TryGetValue(k, out x) || !b.Angles.TryGetValue(k, out y)
                    ? double.PositiveInfinity
                    : double.IsNaN(x) && double.IsNaN(y) ? 0.0
                    : double.IsNaN(x) || double.IsNaN(y) ? double.PositiveInfinity
                    : Math.Abs(WrapD(x - y));
                compared++;
                if (d > worst) { worst = d; worstKey = k; }
            }
            return worst;
        }

        static bool IsControl(string config) { return config == "explicit_default" || config == "ignored_centre"; }

        static Result RunAndEmit(string bindId, string refId, string config, out double controlDiff)
        {
            controlDiff = double.NaN;
            var r = Run(bindId, refId, config);
            if (IsControl(config) && r.Valid && r.Human)
            {
                var d = Run(bindId, refId, "default");
                string worstKey;
                int compared;
                controlDiff = MaxDiff(d, r, out worstKey, out compared);
                r.Json.Set("control", new JsonObj().Set("compared_to", "default")
                                                   .SetRaw("max_abs_diff_deg", Num(controlDiff))
                                                   .Set("max_abs_diff_is_infinite", double.IsInfinity(controlDiff))
                                                   .Set("worst_key", worstKey).Set("angles_compared", compared)
                                                   .SetRaw("tolerance_deg", Num(ControlTolDeg)));
            }
            var path = Path.Combine(Env.OutDir(Harness), bindId + "__" + refId + "__" + config + ".json");
            File.WriteAllText(path, r.Json.ToString());
            return r;
        }

        // ------------------------------------------------------------------
        // the tests
        // ------------------------------------------------------------------
        [TestCase("bend20_plane45", "tpose", "default")]
        [TestCase("bend20_plane45", "tpose", "explicit_default")]
        [TestCase("bend20_plane45", "tpose", "ignored_centre")]
        [TestCase("bend20_plane45", "tpose", "centre_only")]
        [TestCase("bend20_plane45", "tpose", "range_only")]
        [TestCase("bend20_plane45", "tpose", "centre_range")]
        [TestCase("bend20_plane45", "tpose_b6roll", "default")]
        [TestCase("bend20_plane45", "tpose_b6roll", "explicit_default")]
        [TestCase("bend20_plane45", "tpose_b6roll", "ignored_centre")]
        [TestCase("bend20_plane45", "tpose_b6roll", "centre_only")]
        [TestCase("bend20_plane45", "tpose_b6roll", "range_only")]
        [TestCase("bend20_plane45", "tpose_b6roll", "centre_range")]
        [TestCase("straight_roll45_forearm60", "tpose", "default")]
        [TestCase("straight_roll45_forearm60", "tpose", "explicit_default")]
        [TestCase("straight_roll45_forearm60", "tpose", "ignored_centre")]
        [TestCase("straight_roll45_forearm60", "tpose", "centre_only")]
        [TestCase("straight_roll45_forearm60", "tpose", "range_only")]
        [TestCase("straight_roll45_forearm60", "tpose", "centre_range")]
        [TestCase("straight_roll45_forearm60", "tpose_b6roll", "default")]
        [TestCase("straight_roll45_forearm60", "tpose_b6roll", "explicit_default")]
        [TestCase("straight_roll45_forearm60", "tpose_b6roll", "ignored_centre")]
        [TestCase("straight_roll45_forearm60", "tpose_b6roll", "centre_only")]
        [TestCase("straight_roll45_forearm60", "tpose_b6roll", "range_only")]
        [TestCase("straight_roll45_forearm60", "tpose_b6roll", "centre_range")]
        public void TwistLimit(string bind, string reference, string config)
        {
            double controlDiff;
            var r = RunAndEmit(bind, reference, config, out controlDiff);
            var id = bind + "__" + reference + "__" + config;
            Assert.IsTrue(r.Valid && r.Human, id + ": the runtime-built Avatar is valid and human");
            foreach (var side in H.Sides)
                Assert.IsTrue(r.HandDeltaDeg[side] < HandTolDeg,
                              id + ": the round trip preserves the " + side + " Hand (" + r.HandDeltaDeg[side] + " deg)");
            if (IsControl(config))
                Assert.IsTrue(controlDiff <= ControlTolDeg,
                              id + ": the control equals default within " + ControlTolDeg + " deg (worst " + controlDiff + ")");
        }

        [Test]
        public void EveryConfigurationIsATestCase()
        {
            var m = typeof(TwistLimitTests).GetMethod("TwistLimit");
            var listed = m.GetCustomAttributes(typeof(TestCaseAttribute), false).Cast<TestCaseAttribute>()
                          .Select(a => string.Join("__", a.Arguments.Select(x => (string)x).ToArray())).ToList();
            var product = (from b in Binds from r in References from c in Configs select b + "__" + r + "__" + c).ToList();
            CollectionAssert.AreEquivalent(product, listed, "binds x references x configs == the TestCase list");
            Assert.AreEqual(listed.Count, listed.Distinct().Count(), "case ids are unique");
        }

        [Test]
        public void TheIndependentDecompositionKnowsItsAnswers()
        {
            var x = new[] { 1.0, 0.0, 0.0 };
            var y = new[] { 0.0, 1.0, 0.0 };
            var twist30 = DQ.AxisAngle(x, 30.0);
            var d = Decompose(twist30, x);
            Assert.IsTrue(d.Defined && Math.Abs(d.Twist - 30.0) < 1e-9, "a pure 30 deg twist reads 30");
            var dn = Decompose(DQ.AxisAngle(x, -130.0), x);
            Assert.IsTrue(dn.Defined && Math.Abs(dn.Twist + 130.0) < 1e-9, "signed: -130 reads -130");
            var swing60 = DQ.AxisAngle(y, 60.0);
            var s = Decompose(swing60, x);
            Assert.IsTrue(s.Defined && Math.Abs(s.Twist) < 1e-9 && Math.Abs(s.Swing - 60.0) < 1e-9, "a pure swing has no twist");
            var both = Decompose(swing60 * twist30, x);
            Assert.IsTrue(both.Defined && Math.Abs(both.Twist - 30.0) < 1e-9, "swing * twist reads the twist");
            var diag = Decompose(DQ.AxisAngle(new[] { 0.0, 1.0, 1.0 }, 60.0), x);
            Assert.IsTrue(diag.Defined && Math.Abs(diag.Twist) < 1e-9, "a diagonal swing reads no false roll");
            var flip = Decompose(DQ.AxisAngle(y, 175.0), x);
            Assert.IsFalse(flip.Defined, "a 175 deg swing is UNDEFINED, never 0");
            Assert.IsTrue(double.IsNaN(flip.Twist), "an UNDEFINED twist carries no number");
            Assert.IsFalse(Decompose(twist30, new[] { 0.0, 0.0, 0.0 }).Defined, "a zero axis is UNDEFINED");
            var neg = Decompose(new DQ(-twist30.W, -twist30.X, -twist30.Y, -twist30.Z), x);
            Assert.IsTrue(Math.Abs(neg.Twist - 30.0) < 1e-9, "q and -q read the same twist");
        }
    }
}
