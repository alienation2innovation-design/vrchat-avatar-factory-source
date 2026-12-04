// Port of tests/csharp/runtime_surface/Program.cs (limb-runtime-1) into Unity
// EditMode: the runtime-surface dump's PURE members of the LIVE MotionProbe.cs,
// called through reflection on AvatarFactory.Bridge on Unity's own Vector3,
// Quaternion, Matrix4x4 and BoneWeight:
//
//   * LimbSlotNames: the plan's own slots, or UpperArm/LowerArm/Hand + digits
//   * DominantVertexSet: boneIndex0 in the limb set, weight0 > 0, stride
//   * LinearBlend: a two-bone fixture with the analytic LBS answer
//   * PositionsJson / Q: 1e-6 quantisation, invariant text
//   * HelperRow: delta, source delta and their ratio; UNMEASURED when the
//     source did not move
//   * LimbSweepSteps: every planned muscle becomes an Extra drive
//   * RestCaseRow (limb-runtime-2)
//
// Still NOT harnessed here, as before: SkinnedMeshRenderer.BakeMesh on the
// avatar, HumanPoseHandler and the VRC constraint reflection -- proved by the
// dump's own controls when the probe runs (factory.motion.runtimemesh).
using System;
using System.Collections.Generic;
using System.Linq;
using AfBridgeTests.Support;
using AvatarFactory;
using NUnit.Framework;
using UnityEngine;

namespace AfBridgeTests.RuntimeSurface
{
    public class RuntimeSurfaceTests
    {
        // ---------- the live members, as the harness's Live wrappers named them ----------
        static List<string> Slots(Bridge.HandPlan p) { return LiveBridge.Fn<Func<Bridge.HandPlan, List<string>>>("LimbSlotNames")(p); }
        static List<int> Dominant(BoneWeight[] w, HashSet<int> limb, int stride)
        { return LiveBridge.Fn<Func<BoneWeight[], HashSet<int>, int, List<int>>>("DominantVertexSet")(w, limb, stride); }
        static Vector3[] Blend(Vector3[] s, BoneWeight[] w, Matrix4x4[] k, IList<int> ids)
        { return LiveBridge.Fn<Func<Vector3[], BoneWeight[], Matrix4x4[], IList<int>, Vector3[]>>("LinearBlend")(s, w, k, ids); }
        static string Positions(Vector3[] p, IList<int> ids) { return LiveBridge.Fn<Func<Vector3[], IList<int>, string>>("PositionsJson")(p, ids); }
        static string Quant(float f) { return LiveBridge.Fn<Func<float, string>>("Q")(f); }
        static JsonView Helper(string n, Quaternion r, Quaternion now, string src, Quaternion sr, Quaternion sn, float w)
        {
            return new JsonView(LiveBridge.Fn<Func<string, Quaternion, Quaternion, string, Quaternion, Quaternion, float, JsonObj>>("HelperRow")(n, r, now, src, sr, sn, w));
        }
        static JsonView RestCase(string slot, string bone, Quaternion br, Vector3 bp, Quaternion nr, Vector3 np)
        {
            return new JsonView(LiveBridge.Fn<Func<string, string, Quaternion, Vector3, Quaternion, Vector3, JsonObj>>("RestCaseRow")(slot, bone, br, bp, nr, np));
        }

        // SweepStep / MuscleDrive are private to the probe: read out as plain data
        sealed class StepView
        {
            public string Sweep;
            public string MuscleContains;
            public KeyValuePair<string, float>[] Drives;
        }

        static StepView[] Steps(Bridge.HandPlanLimbStep[] s)
        {
            var m = LiveBridge.Method("LimbSweepSteps", typeof(Bridge.HandPlanLimbStep[]));
            var steps = (Array)m.Invoke(null, new object[] { s });
            var views = new StepView[steps.Length];
            for (var i = 0; i < steps.Length; i++)
            {
                var step = steps.GetValue(i);
                var drives = new List<KeyValuePair<string, float>>();
                var extra = (Array)LiveBridge.Get(step, "Extra");
                if (extra != null)
                    foreach (var d in extra)
                        drives.Add(new KeyValuePair<string, float>((string)LiveBridge.Get(d, "Contains"), (float)LiveBridge.Get(d, "Value")));
                views[i] = new StepView { Sweep = (string)LiveBridge.Get(step, "Sweep"), MuscleContains = (string)LiveBridge.Get(step, "MuscleContains"),
                                          Drives = drives.ToArray() };
            }
            return views;
        }

        static bool Near(Vector3 a, Vector3 b, float tol) { return Vector3.Distance(a, b) <= tol; }

        static Bridge.HandPlan Plan(string[] explicitSlots)
        {
            return new Bridge.HandPlan
            {
                hands = new[]
                {
                    new Bridge.HandPlanSide { side = "Left", digits = new[]
                    {
                        new Bridge.HandPlanDigit { name = "Thumb", slots = new[] { "LeftThumbProximal", "LeftThumbIntermediate", "LeftThumbDistal" } },
                        new Bridge.HandPlanDigit { name = "Index", slots = new[] { "LeftIndexProximal", "LeftIndexIntermediate", "LeftIndexDistal" } },
                    } },
                    new Bridge.HandPlanSide { side = "Right", digits = new[]
                    {
                        new Bridge.HandPlanDigit { name = "Thumb", slots = new[] { "RightThumbProximal", "RightThumbIntermediate", "RightThumbDistal" } },
                    } },
                },
                limb = explicitSlots == null ? null : new Bridge.HandPlanLimb { humanoid_slots = explicitSlots },
            };
        }

        static BoneWeight W(int b0, float w0, int b1 = 0, float w1 = 0f, int b2 = 0, float w2 = 0f, int b3 = 0, float w3 = 0f)
        {
            return new BoneWeight { boneIndex0 = b0, weight0 = w0, boneIndex1 = b1, weight1 = w1,
                                    boneIndex2 = b2, weight2 = w2, boneIndex3 = b3, weight3 = w3 };
        }

        static string J(IEnumerable<string> s) { return string.Join(",", s.ToArray()); }
        static string J(IEnumerable<int> s) { return string.Join(",", s.Select(x => x.ToString()).ToArray()); }

        // ================== LimbSlotNames ==================
        [Test]
        public void LeftArmSegmentsFirst()
        {
            var derived = Slots(Plan(null));
            Assert.IsTrue(derived.Take(3).SequenceEqual(new[] { "LeftUpperArm", "LeftLowerArm", "LeftHand" }), "Left arm segments first: " + J(derived.Take(3)));
        }

        [Test]
        public void EveryPlannedDigitSlotIsALimbSlot()
        {
            var derived = Slots(Plan(null));
            Assert.IsTrue(derived.Contains("LeftIndexDistal") && derived.Contains("RightThumbProximal"), "every planned digit slot is a limb slot");
        }

        [Test]
        public void NoRightIndexSlotIsInvented()
        {
            var derived = Slots(Plan(null));
            Assert.IsTrue(derived.Contains("RightUpperArm") && !derived.Contains("RightIndexDistal"), "the Right hand has no Index, so no Right Index slot is invented");
        }

        [Test]
        public void DerivedSlotsHaveNoDuplicates()
        {
            var derived = Slots(Plan(null));
            Assert.IsTrue(derived.Count == derived.Distinct().Count(), "no duplicates (" + derived.Count + ")");
        }

        [Test]
        public void AnExplicitPlanListWinsDeduplicatedEmptiesDropped()
        {
            var explicitS = Slots(Plan(new[] { "LeftHand", "LeftHand", "" }));
            Assert.IsTrue(explicitS.SequenceEqual(new[] { "LeftHand" }), "an explicit plan list wins, de-duplicated, empties dropped: " + J(explicitS));
        }

        [Test]
        public void NoHandsNoSlots()
        {
            Assert.IsTrue(Slots(new Bridge.HandPlan { hands = null }).Count == 0, "no hands, no slots: nothing is assumed");
        }

        // ================== DominantVertexSet ==================
        static BoneWeight[] Weights()
        {
            return new[]
            {
                W(0, 1f),                      // 0: non-limb
                W(1, 0.6f, 0, 0.4f),           // 1: limb-dominated
                W(0, 0.6f, 1, 0.4f),           // 2: limb is the SECOND influence: not dominant
                W(1, 0.5f, 2, 0.5f),           // 3: tie, Unity keeps index0 first: limb
                W(2, 1f),                      // 4: limb (bone 2)
                W(1, 0f),                      // 5: zero weight0: no dominant bone
                W(2, 0.9f, 1, 0.1f),           // 6: limb
            };
        }

        static readonly HashSet<int> LimbSet = new HashSet<int> { 1, 2 };

        [Test]
        public void DominantIsBoneIndex0InTheSetWithWeight0AboveZero()
        {
            var ids = Dominant(Weights(), LimbSet, 1);
            Assert.IsTrue(ids.SequenceEqual(new[] { 1, 3, 4, 6 }), "dominant = boneIndex0 in the set with weight0 > 0: " + J(ids));
        }

        [Test]
        public void Stride2KeepsEveryOtherMember()
        {
            var strided = Dominant(Weights(), LimbSet, 2);
            Assert.IsTrue(strided.SequenceEqual(new[] { 1, 4 }), "stride 2 keeps every other MEMBER, counted over members not vertices: " + J(strided));
        }

        [Test]
        public void Stride0ReadsAs1()
        {
            Assert.IsTrue(Dominant(Weights(), LimbSet, 0).SequenceEqual(Dominant(Weights(), LimbSet, 1)), "stride 0 reads as 1");
        }

        [Test]
        public void AnEmptyLimbSetSelectsNothing()
        {
            Assert.IsTrue(Dominant(Weights(), new HashSet<int>(), 1).Count == 0, "an empty limb set selects nothing");
        }

        [Test]
        public void NullWeightsSelectNothing()
        {
            Assert.IsTrue(Dominant(null, LimbSet, 1).Count == 0, "null weights select nothing rather than throwing");
        }

        // ================== LinearBlend: two-bone fixture, analytic answer ==================
        // bone 0 at the origin, bone 1 at (0.3, 0, 0), both identity at rest;
        // bindposes are the inverses of the rest world matrices; POSE: bone 1
        // turns 90 degrees about +z at its own head
        static readonly Vector3 P1 = new Vector3(0.3f, 0f, 0f);
        static Matrix4x4[] Bind() { return new[] { Matrix4x4.identity, Matrix4x4.Translate(-P1) }; }
        static Matrix4x4[] Skin()
        {
            var bind = Bind();
            var q = Quaternion.AngleAxis(90f, new Vector3(0f, 0f, 1f));
            var l2w = new[] { Matrix4x4.identity, Matrix4x4.TRS(P1, q, Vector3.one) };
            return new[] { l2w[0] * bind[0], l2w[1] * bind[1] };
        }
        static Vector3[] Src()
        {
            return new[]
            {
                new Vector3(0.4f, 0f, 0f),     // 0: half/half -> mean of (0.4,0,0) and (0.3,0.1,0)
                new Vector3(0.4f, 0f, 0f),     // 1: all bone 1 -> (0.3, 0.1, 0)
                new Vector3(0.1f, 0.05f, 0f),  // 2: all bone 0 -> unchanged
                new Vector3(0.5f, 0f, 0f),     // 3: 0.25 / 0.75 -> 0.25*(0.5,0,0) + 0.75*(0.3,0.2,0)
            };
        }
        static BoneWeight[] Bw() { return new[] { W(0, 0.5f, 1, 0.5f), W(1, 1f), W(0, 1f), W(1, 0.75f, 0, 0.25f) }; }
        static Vector3[] Got() { return Blend(Src(), Bw(), Skin(), null); }

        [Test]
        public void BlendReturnsAllVerticesWhenIdsIsNull() { Assert.IsTrue(Got().Length == 4, "all vertices when ids is null"); }

        [Test]
        public void BlendHalfHalfVertex() { var g = Got(); Assert.IsTrue(Near(g[0], new Vector3(0.35f, 0.05f, 0f), 1e-6f), "half/half vertex: " + g[0].ToString("F7")); }

        [Test]
        public void BlendBone1VertexSwings() { var g = Got(); Assert.IsTrue(Near(g[1], new Vector3(0.3f, 0.1f, 0f), 1e-6f), "bone-1 vertex swings to (0.3, 0.1, 0): " + g[1].ToString("F7")); }

        [Test]
        public void BlendBone0VertexIsUnmoved() { var g = Got(); Assert.IsTrue(Near(g[2], Src()[2], 1e-7f), "bone-0 vertex is unmoved: " + g[2].ToString("F7")); }

        [Test]
        public void BlendQuarterThreeQuarterVertex() { var g = Got(); Assert.IsTrue(Near(g[3], new Vector3(0.35f, 0.15f, 0f), 1e-6f), "0.25/0.75 vertex: " + g[3].ToString("F7")); }

        [Test]
        public void BlendIdsSelectAndOrderTheOutput()
        {
            var got = Got();
            var sub = Blend(Src(), Bw(), Skin(), new List<int> { 3, 1 });
            Assert.IsTrue(sub.Length == 2 && Near(sub[0], got[3], 0f) && Near(sub[1], got[1], 0f), "ids select and ORDER the output");
        }

        [Test]
        public void AtRestTheBlendIsTheMesh()
        {
            var src = Src();
            var rest = Blend(src, Bw(), new[] { Matrix4x4.identity, Matrix4x4.Translate(P1) * Bind()[1] }, null);
            Assert.IsTrue(Enumerable.Range(0, 4).All(i => Near(rest[i], src[i], 1e-7f)), "at rest the blend is the mesh");
        }

        [Test]
        public void AZeroWeightNeverDereferencesItsBoneIndex()
        {
            var src = Src();
            var junk = Blend(new[] { src[2] }, new[] { W(0, 1f, 99, 0f) }, Skin(), null);
            Assert.IsTrue(Near(junk[0], src[2], 0f), "a zero weight never dereferences its bone index");
        }

        // ================== PositionsJson / Q ==================
        [Test]
        public void PositionsJsonQuantisesTo1e6()
        {
            var text = Positions(new[] { new Vector3(0.1234567f, -2f, 1e-7f), new Vector3(1f, 2f, 3f) }, null);
            Assert.IsTrue(text == "[0.123457,-2,0,1,2,3]", "1e-6 quantisation, no trailing noise: " + text);
        }

        [Test]
        public void PositionsJsonIdsSelect()
        {
            var picked = Positions(new[] { new Vector3(1f, 2f, 3f), new Vector3(4f, 5f, 6f) }, new List<int> { 1 });
            Assert.IsTrue(picked == "[4,5,6]", "ids select: " + picked);
        }

        [Test]
        public void PositionsJsonEmptyIsEmptyArray() { Assert.IsTrue(Positions(new Vector3[0], null) == "[]", "empty is []"); }

        [Test]
        public void QRoundsAtTheHalfMicron()
        {
            Assert.IsTrue(Quant(0.0000004f) == "0" && Quant(0.0000006f) == "1E-06", "Q rounds at the half-micron: " + Quant(0.0000006f));
        }

        // ================== HelperRow ==================
        static readonly Vector3 Z = new Vector3(0f, 0f, 1f);
        static JsonView Row()
        {
            return Helper("LeftElbowSupport", Quaternion.identity, Quaternion.AngleAxis(30f, Z),
                          "LeftLowerArm", Quaternion.identity, Quaternion.AngleAxis(60f, Z), 0.6f);
        }

        [Test]
        public void HelperDelta30Deg() { var row = Row(); Assert.IsTrue(Math.Abs(row.F("delta_deg") - 30f) < 1e-3f, "helper delta 30 deg: " + row.F("delta_deg")); }

        [Test]
        public void HelperSourceDelta60Deg() { var row = Row(); Assert.IsTrue(Math.Abs(row.F("source_delta_deg") - 60f) < 1e-3f, "source delta 60 deg: " + row.F("source_delta_deg")); }

        [Test]
        public void HelperRatioReportedNotJudged()
        {
            var row = Row();
            Assert.IsTrue(Math.Abs(row.F("delta_over_source") - 0.5f) < 1e-3f, "ratio 0.5 (against a declared 0.6, reported not judged): " + row.F("delta_over_source"));
        }

        [Test]
        public void HelperNamesCarried()
        {
            var row = Row();
            Assert.IsTrue(row.S("source_bone") == "LeftLowerArm" && row.S("name") == "LeftElbowSupport", "names carried");
        }

        [Test]
        public void ASourceThatDidNotMoveLeavesTheRatioUnmeasured()
        {
            var still = Helper("LeftLowerArmTwist", Quaternion.identity, Quaternion.identity,
                               "LeftHand", Quaternion.identity, Quaternion.identity, 1f);
            Assert.IsTrue(still.F("delta_deg") == 0f && (still.S("delta_over_source") ?? "").StartsWith("UNMEASURED"),
                          "a source that did not move leaves the ratio UNMEASURED, not 0 or NaN");
        }

        [Test]
        public void AHelperThatDidNotFollowItsSourceReadsRatio0()
        {
            var undriven = Helper("LeftLowerArmTwist", Quaternion.identity, Quaternion.identity,
                                  "LeftHand", Quaternion.identity, Quaternion.AngleAxis(75f, Z), 1f);
            Assert.IsTrue(undriven.F("delta_deg") == 0f && Math.Abs(undriven.F("delta_over_source")) < 1e-6f, "a helper that did not follow its source reads ratio 0, visibly");
        }

        // ================== LimbSweepSteps ==================
        static StepView[] PlannedSteps()
        {
            return Steps(new[]
            {
                new Bridge.HandPlanLimbStep { sweep = "elbow_30+twist_-1", muscles = new[]
                {
                    new Bridge.HandPlanMuscle { name = "Left Forearm Stretch", value = -0.375f },
                    new Bridge.HandPlanMuscle { name = "Left Forearm Twist In-Out", value = -1f },
                    null,
                    new Bridge.HandPlanMuscle { name = "", value = 1f },
                } },
                new Bridge.HandPlanLimbStep { sweep = "", muscles = null },
                null,
                new Bridge.HandPlanLimbStep { sweep = "empty", muscles = null },
            });
        }

        [Test]
        public void NamelessAndNullStepsDroppedAnEmptyMuscleStepKept()
        {
            var steps = PlannedSteps();
            Assert.IsTrue(steps.Length == 2, "nameless and null steps dropped, an empty-muscle step kept: " + steps.Length);
        }

        [Test]
        public void TheStepNameIsThePlansWithNoMuscleContains()
        {
            var steps = PlannedSteps();
            Assert.IsTrue(steps[0].Sweep == "elbow_30+twist_-1" && steps[0].MuscleContains == null, "the step name is the plan's; no MuscleContains of its own");
        }

        [Test]
        public void EachNamedMuscleIsAnExtraDriveWithItsValue()
        {
            var steps = PlannedSteps();
            Assert.IsTrue(steps[0].Drives.Length == 2 && steps[0].Drives[0].Key == "Left Forearm Stretch" && steps[0].Drives[0].Value == -0.375f
                          && steps[0].Drives[1].Value == -1f, "each named muscle is an Extra drive with its value; null and empty names dropped");
        }

        [Test]
        public void AnEmptyStepDrivesNothing()
        {
            var steps = PlannedSteps();
            Assert.IsTrue(steps[1].Sweep == "empty" && steps[1].Drives.Length == 0, "an empty step drives nothing and says so (muscles_driven will be 0)");
        }

        [Test]
        public void AnOlderPlanWithoutLimbStepsAddsNoStep() { Assert.IsTrue(Steps(null).Length == 0, "an older plan without limb_steps adds no step"); }

        // ================== RestCaseRow (limb-runtime-2) ==================
        static readonly Vector3 XAxis = new Vector3(1f, 0f, 0f);
        static JsonView Rc()
        {
            return RestCase("LeftLowerArm", "LowerArm.L", Quaternion.identity, new Vector3(0.45f, 1.4f, 0f),
                            Quaternion.AngleAxis(61.3f, XAxis), new Vector3(0.45f, 1.409f, 0f));
        }

        [Test]
        public void RestCase61_3DegFromTheBind() { var rc = Rc(); Assert.IsTrue(Math.Abs(rc.F("delta_from_bind_deg") - 61.3f) < 1e-3f, "61.3 deg from the bind: " + rc.F("delta_from_bind_deg")); }

        [Test]
        public void RestCaseHeadMoved9mm() { var rc = Rc(); Assert.IsTrue(Math.Abs(rc.F("head_moved_mm") - 9f) < 1e-3f, "head moved 9 mm: " + rc.F("head_moved_mm")); }

        [Test]
        public void RestCaseSlotAndBoneCarried() { var rc = Rc(); Assert.IsTrue(rc.S("slot") == "LeftLowerArm" && rc.S("bone") == "LowerArm.L", "slot and bone carried"); }

        [Test]
        public void RestCaseBindRotationAsQuatText() { var rc = Rc(); Assert.IsTrue(rc.S("bind_rotation") == "0,0,0,1", "bind rotation as QuatText: " + rc.S("bind_rotation")); }

        [Test]
        public void AnUnchangedBoneReads0And0()
        {
            var same = RestCase("LeftHand", "Hand.L", Quaternion.AngleAxis(20f, XAxis), new Vector3(0.7f, 1.4f, 0f),
                                Quaternion.AngleAxis(20f, XAxis), new Vector3(0.7f, 1.4f, 0f));
            Assert.IsTrue(same.F("delta_from_bind_deg") == 0f && same.F("head_moved_mm") == 0f, "an unchanged bone reads 0 and 0, not NaN");
        }
    }
}
