// Known-answer regression for the runtime-surface dump's PURE members
// (unity/bridge/MotionProbe.cs, limb-runtime-1), compiled VERBATIM against
// the Unity shim:
//
//   * LimbSlotNames: the plan's own slots, or UpperArm/LowerArm/Hand + digits
//   * DominantVertexSet: boneIndex0 in the limb set, weight0 > 0, stride
//   * LinearBlend: a two-bone fixture with the analytic LBS answer
//   * PositionsJson / Q: 1e-6 quantisation, invariant text
//   * HelperRow: delta, source delta and their ratio; UNMEASURED when the
//     source did not move
//   * LimbSweepSteps: every planned muscle becomes an Extra drive
//
// What CANNOT be harnessed offline and is not pretended to be:
// SkinnedMeshRenderer.BakeMesh (the thing the dump exists to record),
// HumanPoseHandler, and the VRC constraint reflection. Those are proved by
// the dump's own controls when the probe runs (factory.motion.runtimemesh).
//
// Exit 0 only if every expectation holds; 1 otherwise.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

static class Program
{
    static int failures;

    static void Expect(bool ok, string what)
    {
        Console.WriteLine((ok ? "  ok    " : "  FAIL  ") + what);
        if (!ok) failures++;
    }

    static bool Near(Vector3 a, Vector3 b, float tol) { return Vector3.Distance(a, b) <= tol; }

    static Live.HandPlan Plan(string[] explicitSlots)
    {
        return new Live.HandPlan
        {
            hands = new[]
            {
                new Live.HandPlanSide { side = "Left", digits = new[]
                {
                    new Live.HandPlanDigit { name = "Thumb", slots = new[] { "LeftThumbProximal", "LeftThumbIntermediate", "LeftThumbDistal" } },
                    new Live.HandPlanDigit { name = "Index", slots = new[] { "LeftIndexProximal", "LeftIndexIntermediate", "LeftIndexDistal" } },
                } },
                new Live.HandPlanSide { side = "Right", digits = new[]
                {
                    new Live.HandPlanDigit { name = "Thumb", slots = new[] { "RightThumbProximal", "RightThumbIntermediate", "RightThumbDistal" } },
                } },
            },
            limb = explicitSlots == null ? null : new Live.HandPlanLimb { humanoid_slots = explicitSlots },
        };
    }

    static BoneWeight W(int b0, float w0, int b1 = 0, float w1 = 0f, int b2 = 0, float w2 = 0f, int b3 = 0, float w3 = 0f)
    {
        return new BoneWeight { boneIndex0 = b0, weight0 = w0, boneIndex1 = b1, weight1 = w1,
                                boneIndex2 = b2, weight2 = w2, boneIndex3 = b3, weight3 = w3 };
    }

    static int Main(string[] args)
    {
        Console.WriteLine("== LimbSlotNames ==");
        var derived = Live.Slots(Plan(null));
        Expect(derived.Take(3).SequenceEqual(new[] { "LeftUpperArm", "LeftLowerArm", "LeftHand" }), "Left arm segments first: " + string.Join(",", derived.Take(3)));
        Expect(derived.Contains("LeftIndexDistal") && derived.Contains("RightThumbProximal"), "every planned digit slot is a limb slot");
        Expect(derived.Contains("RightUpperArm") && !derived.Contains("RightIndexDistal"), "the Right hand has no Index, so no Right Index slot is invented");
        Expect(derived.Count == derived.Distinct().Count(), "no duplicates (" + derived.Count + ")");
        var explicitS = Live.Slots(Plan(new[] { "LeftHand", "LeftHand", "" }));
        Expect(explicitS.SequenceEqual(new[] { "LeftHand" }), "an explicit plan list wins, de-duplicated, empties dropped: " + string.Join(",", explicitS));
        var noHands = Live.Slots(new Live.HandPlan { hands = null });
        Expect(noHands.Count == 0, "no hands, no slots: nothing is assumed");

        Console.WriteLine("== DominantVertexSet ==");
        var weights = new[]
        {
            W(0, 1f),                      // 0: non-limb
            W(1, 0.6f, 0, 0.4f),           // 1: limb-dominated
            W(0, 0.6f, 1, 0.4f),           // 2: limb is the SECOND influence: not dominant
            W(1, 0.5f, 2, 0.5f),           // 3: tie, Unity keeps index0 first: limb
            W(2, 1f),                      // 4: limb (bone 2)
            W(1, 0f),                      // 5: zero weight0: no dominant bone
            W(2, 0.9f, 1, 0.1f),           // 6: limb
        };
        var limb = new HashSet<int> { 1, 2 };
        var ids = Live.Dominant(weights, limb, 1);
        Expect(ids.SequenceEqual(new[] { 1, 3, 4, 6 }), "dominant = boneIndex0 in the set with weight0 > 0: " + string.Join(",", ids));
        var strided = Live.Dominant(weights, limb, 2);
        Expect(strided.SequenceEqual(new[] { 1, 4 }), "stride 2 keeps every other MEMBER, counted over members not vertices: " + string.Join(",", strided));
        Expect(Live.Dominant(weights, limb, 0).SequenceEqual(ids), "stride 0 reads as 1");
        Expect(Live.Dominant(weights, new HashSet<int>(), 1).Count == 0, "an empty limb set selects nothing");
        Expect(Live.Dominant(null, limb, 1).Count == 0, "null weights select nothing rather than throwing");

        Console.WriteLine("== LinearBlend: two-bone fixture, analytic answer ==");
        // bone 0 at the origin, bone 1 at (0.3, 0, 0), both identity at rest;
        // bindposes are the inverses of the rest world matrices
        var p1 = new Vector3(0.3f, 0f, 0f);
        var bind = new[] { Matrix4x4.identity, Matrix4x4.Translate(-p1) };
        // POSE: bone 1 turns 90 degrees about +z at its own head
        var q = Quaternion.AngleAxis(90f, new Vector3(0f, 0f, 1f));
        var l2w = new[] { Matrix4x4.identity, Matrix4x4.TRS(p1, q, Vector3.one) };
        var skin = new[] { l2w[0] * bind[0], l2w[1] * bind[1] };
        var src = new[]
        {
            new Vector3(0.4f, 0f, 0f),     // 0: half/half -> mean of (0.4,0,0) and (0.3,0.1,0)
            new Vector3(0.4f, 0f, 0f),     // 1: all bone 1 -> (0.3, 0.1, 0)
            new Vector3(0.1f, 0.05f, 0f),  // 2: all bone 0 -> unchanged
            new Vector3(0.5f, 0f, 0f),     // 3: 0.25 / 0.75 -> 0.25*(0.5,0,0) + 0.75*(0.3,0.2,0)
        };
        var bw = new[] { W(0, 0.5f, 1, 0.5f), W(1, 1f), W(0, 1f), W(1, 0.75f, 0, 0.25f) };
        var got = Live.Blend(src, bw, skin, null);
        Expect(got.Length == 4, "all vertices when ids is null");
        Expect(Near(got[0], new Vector3(0.35f, 0.05f, 0f), 1e-6f), "half/half vertex: " + got[0]);
        Expect(Near(got[1], new Vector3(0.3f, 0.1f, 0f), 1e-6f), "bone-1 vertex swings to (0.3, 0.1, 0): " + got[1]);
        Expect(Near(got[2], src[2], 1e-7f), "bone-0 vertex is unmoved: " + got[2]);
        Expect(Near(got[3], new Vector3(0.35f, 0.15f, 0f), 1e-6f), "0.25/0.75 vertex: " + got[3]);
        var sub = Live.Blend(src, bw, skin, new List<int> { 3, 1 });
        Expect(sub.Length == 2 && Near(sub[0], got[3], 0f) && Near(sub[1], got[1], 0f), "ids select and ORDER the output");
        // rest: skin = identity for both bones, every vertex where the mesh put it
        var rest = Live.Blend(src, bw, new[] { Matrix4x4.identity, Matrix4x4.Translate(p1) * bind[1] }, null);
        Expect(Enumerable.Range(0, 4).All(i => Near(rest[i], src[i], 1e-7f)), "at rest the blend is the mesh");
        // zero-weight influence contributes nothing even if its index is garbage
        var junk = Live.Blend(new[] { src[2] }, new[] { W(0, 1f, 99, 0f) }, skin, null);
        Expect(Near(junk[0], src[2], 0f), "a zero weight never dereferences its bone index");

        Console.WriteLine("== PositionsJson / Q ==");
        var text = Live.Positions(new[] { new Vector3(0.1234567f, -2f, 1e-7f), new Vector3(1f, 2f, 3f) }, null);
        Expect(text == "[0.123457,-2,0,1,2,3]", "1e-6 quantisation, no trailing noise: " + text);
        var picked = Live.Positions(new[] { new Vector3(1f, 2f, 3f), new Vector3(4f, 5f, 6f) }, new List<int> { 1 });
        Expect(picked == "[4,5,6]", "ids select: " + picked);
        Expect(Live.Positions(new Vector3[0], null) == "[]", "empty is []");
        Expect(Live.Quant(0.0000004f) == "0" && Live.Quant(0.0000006f) == "1E-06", "Q rounds at the half-micron: " + Live.Quant(0.0000006f));

        Console.WriteLine("== HelperRow ==");
        var z = new Vector3(0f, 0f, 1f);
        var row = Live.Helper("LeftElbowSupport", Quaternion.identity, Quaternion.AngleAxis(30f, z),
                              "LeftLowerArm", Quaternion.identity, Quaternion.AngleAxis(60f, z), 0.6f);
        Expect(Math.Abs(row.F("delta_deg") - 30f) < 1e-3f, "helper delta 30 deg: " + row.F("delta_deg"));
        Expect(Math.Abs(row.F("source_delta_deg") - 60f) < 1e-3f, "source delta 60 deg: " + row.F("source_delta_deg"));
        Expect(Math.Abs(row.F("delta_over_source") - 0.5f) < 1e-3f, "ratio 0.5 (against a declared 0.6, reported not judged): " + row.F("delta_over_source"));
        Expect(row.S("source_bone") == "LeftLowerArm" && row.S("name") == "LeftElbowSupport", "names carried");
        var still = Live.Helper("LeftLowerArmTwist", Quaternion.identity, Quaternion.identity,
                                "LeftHand", Quaternion.identity, Quaternion.identity, 1f);
        Expect(still.F("delta_deg") == 0f && (still.S("delta_over_source") ?? "").StartsWith("UNMEASURED"), "a source that did not move leaves the ratio UNMEASURED, not 0 or NaN");
        var undriven = Live.Helper("LeftLowerArmTwist", Quaternion.identity, Quaternion.identity,
                                   "LeftHand", Quaternion.identity, Quaternion.AngleAxis(75f, z), 1f);
        Expect(undriven.F("delta_deg") == 0f && Math.Abs(undriven.F("delta_over_source")) < 1e-6f, "a helper that did not follow its source reads ratio 0, visibly");

        Console.WriteLine("== LimbSweepSteps ==");
        var steps = Live.Steps(new[]
        {
            new Live.HandPlanLimbStep { sweep = "elbow_30+twist_-1", muscles = new[]
            {
                new Live.HandPlanMuscle { name = "Left Forearm Stretch", value = -0.375f },
                new Live.HandPlanMuscle { name = "Left Forearm Twist In-Out", value = -1f },
                null,
                new Live.HandPlanMuscle { name = "", value = 1f },
            } },
            new Live.HandPlanLimbStep { sweep = "", muscles = null },
            null,
            new Live.HandPlanLimbStep { sweep = "empty", muscles = null },
        });
        Expect(steps.Length == 2, "nameless and null steps dropped, an empty-muscle step kept: " + steps.Length);
        Expect(steps[0].Sweep == "elbow_30+twist_-1" && steps[0].MuscleContains == null, "the step name is the plan's; no MuscleContains of its own");
        Expect(steps[0].Drives.Length == 2 && steps[0].Drives[0].Key == "Left Forearm Stretch" && steps[0].Drives[0].Value == -0.375f
               && steps[0].Drives[1].Value == -1f, "each named muscle is an Extra drive with its value; null and empty names dropped");
        Expect(steps[1].Sweep == "empty" && steps[1].Drives.Length == 0, "an empty step drives nothing and says so (muscles_driven will be 0)");
        Expect(Live.Steps(null).Length == 0, "an older plan without limb_steps adds no step");

        Console.WriteLine("== RestCaseRow (limb-runtime-2) ==");
        var xAxis = new Vector3(1f, 0f, 0f);
        var rc = Live.RestCase("LeftLowerArm", "LowerArm.L", Quaternion.identity, new Vector3(0.45f, 1.4f, 0f),
                               Quaternion.AngleAxis(61.3f, xAxis), new Vector3(0.45f, 1.409f, 0f));
        Expect(Math.Abs(rc.F("delta_from_bind_deg") - 61.3f) < 1e-3f, "61.3 deg from the bind: " + rc.F("delta_from_bind_deg"));
        Expect(Math.Abs(rc.F("head_moved_mm") - 9f) < 1e-3f, "head moved 9 mm: " + rc.F("head_moved_mm"));
        Expect(rc.S("slot") == "LeftLowerArm" && rc.S("bone") == "LowerArm.L", "slot and bone carried");
        Expect(rc.S("bind_rotation") == "0,0,0,1", "bind rotation as QuatText: " + rc.S("bind_rotation"));
        var same = Live.RestCase("LeftHand", "Hand.L", Quaternion.AngleAxis(20f, xAxis), new Vector3(0.7f, 1.4f, 0f),
                                 Quaternion.AngleAxis(20f, xAxis), new Vector3(0.7f, 1.4f, 0f));
        Expect(same.F("delta_from_bind_deg") == 0f && same.F("head_moved_mm") == 0f, "an unchanged bone reads 0 and 0, not NaN");

        Console.WriteLine(failures == 0 ? "ALL EXPECTATIONS HOLD" : failures + " EXPECTATION(S) FAILED");
        Console.WriteLine("NOT HARNESSED (needs Unity): SkinnedMeshRenderer.BakeMesh, HumanPoseHandler, "
                          + "VRC constraint reflection -- proved by the dump's own controls at run time");
        return failures == 0 ? 0 : 1;
    }
}
