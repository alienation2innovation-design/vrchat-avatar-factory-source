// Known-answer regression for unity/bridge/TPoseSolver.cs.
//
// A synthetic humanoid rests in the A-pose e98e90a6 measured (UpperArm
// -30.6 deg, LowerArm -46.7 deg from horizontal), its palms 20 deg off
// palm-down and its knees 3 deg bent. The solver must hand back a skeleton
// whose arm chain lies on the lateral axis with straight elbows and palms
// down, carry the modelled elbow hinge to ONE target hinge for all three
// arm bones, leave every other bone's local rotation and every local
// position untouched, mirror Left and Right, be idempotent on a chain
// already in T-pose, refuse when it cannot decide, and write the same JSON
// twice. Exit 0 only if every expectation holds; 1 otherwise.
//
// WHICH WAY IS LEFT (reference-2, 2026-09-29). The same A-pose is also
// built MIRRORED (the avatar's left at -X, Unity's ordinary facing, which
// is how Lord Z imports), and the real 365a8304 modelled positions are
// solved from argv[1]/lord-z-365a8304-modelled.txt. The frozen reference-1
// solver (fixture/TPoseSolver.before-lateral.cs, namespace
// AvatarFactoryBefore) must FOLD that rig's arms across the chest -- the
// defect the first Unity run showed -- and the live solver must not.
//
// The facts JSON of each case is written to argv[0] so the Python reader
// (factory/avatar/humanoid_reference.py) is tested against what this C#
// actually emitted rather than a hand-written imitation of it.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using AvatarFactory;
using UnityEngine;

static class Program
{
    static int failures;

    static void Expect(bool ok, string what)
    {
        Console.WriteLine((ok ? "  ok    " : "  FAIL  ") + what);
        if (!ok) failures++;
    }

    static float Deg(double d) { return (float)d; }
    static Vector3 V(double x, double y, double z) { return new Vector3((float)x, (float)y, (float)z); }

    sealed class Bone
    {
        public string Name;
        public string Slot;
        public int Parent;
        public Vector3 WorldPos;
        public Quaternion WorldRot;
    }

    /// world rotation with local +Y along `dir`, rolled `rollDeg` about it
    static Quaternion Frame(Vector3 dir, float rollDeg)
    {
        var q = TPoseSolver.ShortestArc(new Vector3(0f, 1f, 0f), TPoseSolver.Unit(dir));
        return TPoseSolver.Normalized(TPoseSolver.Mul(
            TPoseSolver.AxisAngle(TPoseSolver.Unit(dir), rollDeg), q));
    }

    static Vector3 Dir(float fromHorizontalDeg, float lateralSign)
    {
        var r = fromHorizontalDeg * Math.PI / 180.0;
        return V(lateralSign * Math.Cos(r), Math.Sin(r), 0.0);
    }

    /// Rotate `v` about `axis` by degrees (pure helper for building inputs).
    static Vector3 Rot(Vector3 v, Vector3 axis, float deg)
    {
        return TPoseSolver.Rotate(TPoseSolver.AxisAngle(axis, deg), v);
    }

    sealed class Rig
    {
        public List<Bone> Bones = new List<Bone>();
        public int Add(string name, string slot, int parent, Vector3 pos, Quaternion rot)
        {
            Bones.Add(new Bone { Name = name, Slot = slot, Parent = parent, WorldPos = pos, WorldRot = rot });
            return Bones.Count - 1;
        }
        public int Index(string slot) { return Bones.FindIndex(b => b.Slot == slot); }

        public TPoseSolver.Input ToInput()
        {
            var input = new TPoseSolver.Input
            {
                Names = Bones.Select(b => b.Name).ToArray(),
                Parent = Bones.Select(b => b.Parent).ToArray(),
                LocalPosition = new Vector3[Bones.Count],
                LocalRotation = new Quaternion[Bones.Count],
            };
            for (var i = 0; i < Bones.Count; i++)
            {
                var b = Bones[i];
                if (b.Parent < 0)
                {
                    input.LocalPosition[i] = b.WorldPos;
                    input.LocalRotation[i] = b.WorldRot;
                }
                else
                {
                    var p = Bones[b.Parent];
                    var inv = TPoseSolver.Inv(p.WorldRot);
                    input.LocalPosition[i] = TPoseSolver.Rotate(inv, b.WorldPos - p.WorldPos);
                    input.LocalRotation[i] = TPoseSolver.Normalized(TPoseSolver.Mul(inv, b.WorldRot));
                }
                if (b.Slot != null) input.Slots[b.Slot] = i;
            }
            return input;
        }
    }

    /// The synthetic humanoid. `upperDeg`/`lowerDeg` are degrees from
    /// horizontal (negative = down), `palmOffDeg` tilts the modelled palm
    /// normal away from straight down about the hand axis, `digits` is how
    /// many non-thumb digits each hand carries (Index first).
    static Rig Build(float upperDeg, float lowerDeg, float palmOffDeg, int digits, float kneeDeg,
                     bool wristBend = true, float leftSign = 1f)
    {
        var rig = new Rig();
        var root = rig.Add("root", null, -1, V(0, 0, 0), Quaternion.identity);
        var hips = rig.Add("Hips", "Hips", root, V(0, 0.95, 0), Frame(V(0, 1, 0), 0f));
        var spine = rig.Add("Spine", "Spine", hips, V(0, 1.05, 0), Frame(V(0, 1, 0), 3f));
        var chest = rig.Add("Chest", "Chest", spine, V(0, 1.25, 0), Frame(V(0, 1, 0), -2f));
        var neck = rig.Add("Neck", "Neck", chest, V(0, 1.45, 0), Frame(V(0, 1, 0), 0f));
        rig.Add("Head", "Head", neck, V(0, 1.55, 0), Frame(V(0, 1, 0), 0f));
        foreach (var side in TPoseSolver.Sides)
        {
            var s = (side == "Left" ? 1f : -1f) * leftSign;
            var shoulder = rig.Add(side + "Shoulder", side + "Shoulder", chest,
                                   V(s * 0.06, 1.42, 0), Frame(V(s, 0, 0), 10f));
            var pU = V(s * 0.17, 1.42, 0);
            var u = Dir(upperDeg, s);
            var upper = rig.Add(side + "UpperArm", side + "UpperArm", shoulder, pU, Frame(u, 15f));
            var pF = pU + u * 0.28f;
            var f = Dir(lowerDeg, s);
            var lower = rig.Add(side + "LowerArm", side + "LowerArm", upper, pF, Frame(f, -25f));
            var pH = pF + f * 0.26f;
            var hand = rig.Add(side + "Hand", side + "Hand", lower, pH, Frame(f, 40f));
            // hand axis: the forearm direction bent 6 deg about the elbow hinge
            var hinge = TPoseSolver.Unit(Vector3.Cross(u, f));
            var a = wristBend ? Rot(f, hinge, 6f) : f;
            // modelled palm normal: "down-ish" made perpendicular to a, then
            // tilted palmOffDeg about a
            var down = V(0, -1, 0);
            var nBase = TPoseSolver.Unit(TPoseSolver.Perp(down, a));
            var n = Rot(nBase, a, palmOffDeg);
            // row so that chirality * cross(a, row) == n
            var row = Vector3.Cross(n, a) * TPoseSolver.Chirality(side, leftSign);
            var centroid = pH + a * 0.085f;
            var offsets = new[] { -0.03f, -0.01f, 0.01f, 0.03f };
            for (var d = 0; d < digits && d < TPoseSolver.RowDigits.Length; d++)
            {
                var digit = TPoseSolver.RowDigits[d];
                // off-line jitter whose moment against the row is zero
                // (+,-,-,+), so the PCA row stays exactly `row`
                var jitter = n * ((d == 0 || d == 3) ? 0.0008f : -0.0008f);
                var mcp = centroid + row * offsets[d] + jitter;
                var prox = rig.Add(side + digit + "Proximal", side + digit + "Proximal", hand, mcp, Frame(a, 5f * d));
                rig.Add(side + digit + "Intermediate", side + digit + "Intermediate", prox,
                        mcp + a * 0.03f, Frame(a, 0f));
            }
            // thumb, off the row on the palm side: excluded from the row but present
            var thumb = rig.Add(side + "ThumbProximal", side + "ThumbProximal", hand,
                                pH + a * 0.03f + n * 0.02f - row * 0.02f, Frame(a, 0f));
            rig.Add(side + "ThumbIntermediate", side + "ThumbIntermediate", thumb,
                    pH + a * 0.06f + n * 0.03f - row * 0.03f, Frame(a, 0f));
            // a helper under the forearm, like LeftLowerArmTwist
            rig.Add(side + "LowerArmTwist", null, lower, pF + f * 0.13f, Frame(f, 0f));

            // legs: thigh straight down, shin bent kneeDeg forward (+Z)
            var pT = V(s * 0.1, 0.95, 0);
            var t = V(0, -1, 0);
            var upperLeg = rig.Add(side + "UpperLeg", side + "UpperLeg", hips, pT, Frame(t, 0f));
            var pK = pT + t * 0.45f;
            var sh = Rot(t, V(s, 0, 0), -s * kneeDeg);
            var lowerLeg = rig.Add(side + "LowerLeg", side + "LowerLeg", upperLeg, pK, Frame(sh, 0f));
            var pA = pK + sh * 0.45f;
            var foot = rig.Add(side + "Foot", side + "Foot", lowerLeg, pA, Frame(V(0, 0, 1), 0f));
            rig.Add(side + "Toes", side + "Toes", foot, pA + V(0, -0.05, 0.15), Frame(V(0, 0, 1), 0f));
        }
        return rig;
    }

    static float AngleDeg(Vector3 a, Vector3 b) { return TPoseSolver.AngleBetweenDeg(a, b); }
    /// bitwise-equal quaternions: "untouched" means the same four floats, not "within float noise"
    static bool SameQ(Quaternion a, Quaternion b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }
    static float QDeg(Quaternion a, Quaternion b)
    {
        return TPoseSolver.AngleDeg(TPoseSolver.Mul(TPoseSolver.Inv(a), b));
    }

    /// A rig from `slot x y z` lines: identity rotations, each slot parented
    /// to its humanoid parent (the solver reads positions; rotations only
    /// carry the deltas).
    static Rig RealRig(string path)
    {
        if (!File.Exists(path)) return null;
        var pos = new Dictionary<string, Vector3>();
        foreach (var line in File.ReadAllLines(path))
        {
            var t = line.Split(' ');
            if (t.Length != 4) continue;
            pos[t[0]] = new Vector3(float.Parse(t[1], CultureInfo.InvariantCulture),
                                    float.Parse(t[2], CultureInfo.InvariantCulture),
                                    float.Parse(t[3], CultureInfo.InvariantCulture));
        }
        var parentOf = new Func<string, string[]>(slot =>
        {
            foreach (var side in TPoseSolver.Sides)
            {
                if (!slot.StartsWith(side)) continue;
                var rest = slot.Substring(side.Length);
                switch (rest)
                {
                    case "Shoulder": return new[] { "UpperChest", "Chest" };
                    case "UpperArm": return new[] { side + "Shoulder" };
                    case "LowerArm": return new[] { side + "UpperArm" };
                    case "Hand": return new[] { side + "LowerArm" };
                    case "UpperLeg": return new[] { "Hips" };
                    case "LowerLeg": return new[] { side + "UpperLeg" };
                    case "Foot": return new[] { side + "LowerLeg" };
                    case "Toes": return new[] { side + "Foot" };
                    case "Eye": return new[] { "Head" };
                }
                if (rest.EndsWith("Proximal")) return new[] { side + "Hand" };
                if (rest.EndsWith("Intermediate")) return new[] { slot.Replace("Intermediate", "Proximal") };
                if (rest.EndsWith("Distal")) return new[] { slot.Replace("Distal", "Intermediate") };
            }
            switch (slot)
            {
                case "Spine": return new[] { "Hips" };
                case "Chest": return new[] { "Spine" };
                case "UpperChest": return new[] { "Chest" };
                case "Neck": return new[] { "UpperChest", "Chest" };
                case "Head": return new[] { "Neck" };
                case "Jaw": return new[] { "Head" };
            }
            return new string[0];
        });
        var rig = new Rig();
        var root = rig.Add("root", null, -1, V(0, 0, 0), Quaternion.identity);
        var added = new Dictionary<string, int>();
        var pending = new List<string>(pos.Keys);
        pending.Sort(StringComparer.Ordinal);
        while (pending.Count > 0)
        {
            var progressed = false;
            foreach (var slot in pending.ToArray())
            {
                var parents = parentOf(slot);
                var parent = parents.FirstOrDefault(pos.ContainsKey);
                if (slot != "Hips" && parent == null) return null;
                if (parent != null && !added.ContainsKey(parent)) continue;
                added[slot] = rig.Add(slot, slot, parent == null ? root : added[parent], pos[slot], Quaternion.identity);
                pending.Remove(slot);
                progressed = true;
            }
            if (!progressed) return null;
        }
        return rig;
    }

    static AvatarFactoryBefore.TPoseSolver.Input ToBefore(TPoseSolver.Input i)
    {
        var o = new AvatarFactoryBefore.TPoseSolver.Input
        {
            Names = i.Names, Parent = i.Parent, LocalPosition = i.LocalPosition, LocalRotation = i.LocalRotation,
        };
        foreach (var kv in i.Slots) o.Slots[kv.Key] = kv.Value;
        return o;
    }

    static void Dump(string dir, string name, TPoseSolver.Result r)
    {
        if (string.IsNullOrEmpty(dir)) return;
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, name + ".solver.json"), r.Facts.ToString());
    }

    static int Main(string[] args)
    {
        var outDir = args.Length > 0 ? args[0] : null;
        CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;

        Console.WriteLine("== the e98e90a6 A-pose: -30.6 / -46.7, palms 20 deg off, 3 deg knees ==");
        var rig = Build(-30.6f, -46.7f, 20f, 4, 3f);
        var input = rig.ToInput();
        var r = TPoseSolver.Solve(input);
        Dump(outDir, "a-pose", r);
        Expect(r.Ok, "solves (" + string.Join(" | ", r.Refusals.ToArray()) + ")");

        foreach (var side in TPoseSolver.Sides)
        {
            var s = side == "Left" ? 1f : -1f;
            var L = V(s, 0, 0);
            var down = V(0, -1, 0);
            int iU = rig.Index(side + "UpperArm"), iF = rig.Index(side + "LowerArm"), iH = rig.Index(side + "Hand");
            // modelled figures read back
            var mu = TPoseSolver.Unit(r.ModelledWorldPosition[iF] - r.ModelledWorldPosition[iU]);
            var mf = TPoseSolver.Unit(r.ModelledWorldPosition[iH] - r.ModelledWorldPosition[iF]);
            Expect(Math.Abs(TPoseSolver.FromHorizontalDeg(mu) + 30.6f) < 0.01f, side + " modelled UpperArm reads -30.6 from horizontal (" + TPoseSolver.FromHorizontalDeg(mu) + ")");
            Expect(Math.Abs(TPoseSolver.FromHorizontalDeg(mf) + 46.7f) < 0.01f, side + " modelled LowerArm reads -46.7 from horizontal (" + TPoseSolver.FromHorizontalDeg(mf) + ")");

            // the T-pose skeleton: straight arm on the lateral axis
            var u = r.WorldPosition[iF] - r.WorldPosition[iU];
            var f = r.WorldPosition[iH] - r.WorldPosition[iF];
            Expect(AngleDeg(u, L) < 1e-3f, side + " T-pose UpperArm on the lateral axis (" + AngleDeg(u, L) + " deg off)");
            Expect(AngleDeg(f, L) < 1e-3f, side + " T-pose LowerArm on the lateral axis (" + AngleDeg(f, L) + " deg off)");
            Expect(AngleDeg(u, f) < 1e-3f, side + " T-pose elbow straight (" + AngleDeg(u, f) + " deg)");
            Expect(Math.Abs(TPoseSolver.Len(u) - 0.28f) < 1e-5f && Math.Abs(TPoseSolver.Len(f) - 0.26f) < 1e-5f,
                   side + " bone lengths preserved (" + TPoseSolver.Len(u) + ", " + TPoseSolver.Len(f) + ")");

            // palm from the T-pose positions themselves
            var mcp = new List<Vector3>();
            var digits = new List<string>();
            foreach (var d in TPoseSolver.RowDigits)
            {
                var idx = rig.Index(side + d + "Proximal");
                if (idx >= 0) { mcp.Add(r.WorldPosition[idx]); digits.Add(d); }
            }
            TPoseSolver.PalmFrame palm; string why;
            Expect(TPoseSolver.Palm(side, 1f, r.WorldPosition[iH], mcp, digits, out palm, out why), side + " T-pose palm frame measurable");
            if (palm != null)
            {
                Expect(AngleDeg(palm.Axis, L) < 1e-3f, side + " T-pose hand axis on the lateral axis (" + AngleDeg(palm.Axis, L) + " deg off)");
                Expect(AngleDeg(palm.Normal, down) < 1e-3f, side + " T-pose palm normal straight down (" + AngleDeg(palm.Normal, down) + " deg off)");
            }
            // and the modelled palm was 20 deg off down, as built
            TPoseSolver.PalmFrame mpalm;
            var mmcp = new List<Vector3>();
            foreach (var d in TPoseSolver.RowDigits) mmcp.Add(r.ModelledWorldPosition[rig.Index(side + d + "Proximal")]);
            TPoseSolver.Palm(side, 1f, r.ModelledWorldPosition[iH], mmcp, digits, out mpalm, out why);
            // the palm normal is perpendicular to a hand axis pointing 53 deg
            // below horizontal, so it can never be closer than ~53 deg to
            // straight down; what the fixture set is a 20 deg ROLL about the
            // hand axis away from the down-most normal
            var downMost = TPoseSolver.Unit(TPoseSolver.Perp(down, mpalm.Axis));
            Expect(Math.Abs(AngleDeg(mpalm.Normal, downMost) - 20f) < 0.01f, side + " modelled palm rolled 20 deg from the down-most normal (" + AngleDeg(mpalm.Normal, downMost) + ")");
            Expect(AngleDeg(mpalm.Normal, down) > 50f, side + " modelled palm normal far from down (" + AngleDeg(mpalm.Normal, down) + " deg), as an A-pose hand is");

            // hinge consistency: all three deltas carry the modelled hinge to one axis
            var hinge = TPoseSolver.Unit(Vector3.Cross(mu, mf));
            var hU = TPoseSolver.Rotate(r.Delta[iU], hinge);
            var hF = TPoseSolver.Rotate(r.Delta[iF], hinge);
            var hH = TPoseSolver.Perp(TPoseSolver.Rotate(r.Delta[iH], hinge), L);
            Expect(AngleDeg(hU, hF) < 1e-3f && AngleDeg(hF, hH) < 1e-3f,
                   side + " hinge carried consistently (U-F " + AngleDeg(hU, hF) + ", F-H " + AngleDeg(hF, hH) + " deg)");
            Expect(r.Kind[iU] == "world_delta" && r.Kind[iF] == "world_delta" && r.Kind[iH] == "world_delta", side + " arm chain kinds are world_delta");

            // digits and the helper ride rigidly with their parent
            var idxIndex = rig.Index(side + "IndexProximal");
            var expected = TPoseSolver.Mul(r.Delta[iH], r.ModelledWorldRotation[idxIndex]);
            Expect(QDeg(expected, r.WorldRotation[idxIndex]) < 1e-3f, side + " IndexProximal rides rigidly with the hand");
            Expect(r.Kind[idxIndex] == "local_preserved" && SameQ(input.LocalRotation[idxIndex], r.LocalRotation[idxIndex]),
                   side + " IndexProximal local rotation untouched");
            var twist = rig.Bones.FindIndex(b => b.Name == side + "LowerArmTwist");
            Expect(QDeg(TPoseSolver.Mul(r.Delta[iF], r.ModelledWorldRotation[twist]), r.WorldRotation[twist]) < 1e-3f,
                   side + " LowerArmTwist helper rides with the forearm");

            // legs straight down, knee straight, foot world rotation preserved
            int iT = rig.Index(side + "UpperLeg"), iK = rig.Index(side + "LowerLeg"), iA = rig.Index(side + "Foot");
            var thigh = r.WorldPosition[iK] - r.WorldPosition[iT];
            var shin = r.WorldPosition[iA] - r.WorldPosition[iK];
            Expect(AngleDeg(thigh, down) < 1e-3f && AngleDeg(shin, down) < 1e-3f,
                   side + " leg straight down (" + AngleDeg(thigh, down) + ", " + AngleDeg(shin, down) + " deg)");
            Expect(r.Kind[iA] == "world_preserved" && QDeg(r.WorldRotation[iA], r.ModelledWorldRotation[iA]) < 1e-3f,
                   side + " Foot world rotation preserved");
        }

        // untouched bones
        foreach (var name in new[] { "root", "Hips", "Spine", "Chest", "Neck", "Head", "LeftShoulder", "RightShoulder" })
        {
            var i = rig.Bones.FindIndex(b => b.Name == name);
            Expect(r.Kind[i] == "local_preserved" && SameQ(input.LocalRotation[i], r.LocalRotation[i])
                   && (r.WorldPosition[i] - r.ModelledWorldPosition[i]).sqrMagnitude == 0f,
                   name + " untouched");
        }
        // local positions are the input's by construction; the world positions
        // of every child sit at parent + parentRot * localPos
        var worstFk = 0f;
        for (var i = 0; i < input.Names.Length; i++)
        {
            var p = input.Parent[i];
            if (p < 0) continue;
            var expect = r.WorldPosition[p] + TPoseSolver.Rotate(r.WorldRotation[p], input.LocalPosition[i]);
            worstFk = Math.Max(worstFk, (expect - r.WorldPosition[i]).magnitude);
            var len0 = (r.ModelledWorldPosition[i] - r.ModelledWorldPosition[p]).magnitude;
            var len1 = (r.WorldPosition[i] - r.WorldPosition[p]).magnitude;
            worstFk = Math.Max(worstFk, Math.Abs(len0 - len1));
        }
        Expect(worstFk < 1e-5f, "forward kinematics consistent and every segment length preserved (worst " + worstFk + " m)");

        // mirror
        var worstMirror = 0f;
        foreach (var slot in new[] { "UpperArm", "LowerArm", "Hand", "IndexProximal", "LittleProximal", "UpperLeg", "LowerLeg", "Foot" })
        {
            var l = r.WorldPosition[rig.Index("Left" + slot)];
            var rr = r.WorldPosition[rig.Index("Right" + slot)];
            worstMirror = Math.Max(worstMirror, Math.Max(Math.Abs(l.x + rr.x), Math.Max(Math.Abs(l.y - rr.y), Math.Abs(l.z - rr.z))));
        }
        Expect(worstMirror < 1e-5f, "Right mirrors Left in the T-pose skeleton (worst " + worstMirror + " m)");

        // the facts JSON
        var json = r.Facts.ToString();
        Expect(json.StartsWith("{") && json.Contains("\"tpose_world_positions_m\"") && json.Contains("\"refusals\":[]"),
               "facts JSON carries the T-pose positions and an empty refusal list");
        Expect(TPoseSolver.Solve(rig.ToInput()).Facts.ToString() == json, "solving twice writes byte-identical facts");

        Console.WriteLine("== already in T-pose: every delta is identity ==");
        var tposed = Build(0f, 0f, 0f, 4, 0f, wristBend: false);
        var rt = TPoseSolver.Solve(tposed.ToInput());
        Dump(outDir, "t-pose", rt);
        Expect(rt.Ok, "solves (" + string.Join(" | ", rt.Refusals.ToArray()) + ")");
        var worstDelta = 0f;
        for (var i = 0; i < rt.Delta.Length; i++) worstDelta = Math.Max(worstDelta, TPoseSolver.AngleDeg(rt.Delta[i]));
        Expect(worstDelta < 1e-3f, "worst delta " + worstDelta + " deg");
        Expect(json.Contains("\"hinge_source\":\"elbow_bend\"") && rt.Facts.ToString().Contains("palm_normal_fallback"),
               "A-pose hinge from the elbow bend; straight elbow falls back to the palm normal and says so");

        Console.WriteLine("== mirrored facing: the avatar's left at -X (how Lord Z imports) ==");
        var mir = Build(-30.6f, -46.7f, 20f, 4, 3f, leftSign: -1f);
        var rm = TPoseSolver.Solve(mir.ToInput());
        Dump(outDir, "a-pose-mirrored", rm);
        Expect(rm.Ok, "solves (" + string.Join(" | ", rm.Refusals.ToArray()) + ")");
        Expect(rm.Facts.ToString().Contains("\"left_sign\":-1"), "left_sign measured as -1");
        foreach (var side in TPoseSolver.Sides)
        {
            var L = TPoseSolver.Lateral(side, -1f);
            int iU = mir.Index(side + "UpperArm"), iF = mir.Index(side + "LowerArm"), iH = mir.Index(side + "Hand");
            var u = rm.WorldPosition[iF] - rm.WorldPosition[iU];
            var f = rm.WorldPosition[iH] - rm.WorldPosition[iF];
            Expect(AngleDeg(u, L) < 1e-3f && AngleDeg(f, L) < 1e-3f,
                   side + " T-pose arm on ITS OWN side's lateral axis (" + AngleDeg(u, L) + ", " + AngleDeg(f, L) + " deg off)");
            Expect(Math.Sign(rm.WorldPosition[iH].x) == Math.Sign(rm.ModelledWorldPosition[iU].x),
                   side + " T-pose hand stays on the arm's side of the midline (x " + rm.WorldPosition[iH].x + ")");
            var mcp = new List<Vector3>();
            var digits = new List<string>();
            foreach (var d in TPoseSolver.RowDigits) { mcp.Add(rm.WorldPosition[mir.Index(side + d + "Proximal")]); digits.Add(d); }
            TPoseSolver.PalmFrame palm; string why;
            TPoseSolver.Palm(side, -1f, rm.WorldPosition[iH], mcp, digits, out palm, out why);
            Expect(palm != null && AngleDeg(palm.Normal, V(0, -1, 0)) < 1e-3f,
                   side + " T-pose palm normal straight down (" + (palm == null ? why : AngleDeg(palm.Normal, V(0, -1, 0)).ToString()) + ")");
        }
        var worstMir = 0f;
        foreach (var slot in new[] { "UpperArm", "LowerArm", "Hand", "IndexProximal", "LittleProximal" })
        {
            var a0 = r.WorldPosition[rig.Index("Left" + slot)];
            var b0 = rm.WorldPosition[mir.Index("Left" + slot)];
            worstMir = Math.Max(worstMir, Math.Max(Math.Abs(a0.x + b0.x), Math.Max(Math.Abs(a0.y - b0.y), Math.Abs(a0.z - b0.z))));
        }
        Expect(worstMir < 1e-5f, "the mirrored rig's T-pose is the mirror of the original's (worst " + worstMir + ")");

        Console.WriteLine("== the real rig: 365a8304's modelled positions, as Unity imported them ==");
        var fixtureDir = args.Length > 1 ? args[1] : null;
        var real = fixtureDir == null ? null : RealRig(Path.Combine(fixtureDir, "lord-z-365a8304-modelled.txt"));
        Expect(real != null, "the real-rig fixture was read");
        if (real != null)
        {
            var rr = TPoseSolver.Solve(real.ToInput());
            Dump(outDir, "lord-z-365a8304", rr);
            Expect(rr.Ok, "solves (" + string.Join(" | ", rr.Refusals.ToArray()) + ")");
            var facts = rr.Facts.ToString();
            Expect(facts.Contains("\"left_sign\":-1"), "left_sign measured as -1 (LeftUpperArm at -X)");
            foreach (var side in TPoseSolver.Sides)
            {
                int iU = real.Index(side + "UpperArm"), iH = real.Index(side + "Hand");
                Expect(Math.Sign(rr.WorldPosition[iH].x) == Math.Sign(rr.ModelledWorldPosition[iU].x),
                       side + " T-pose hand on its own side (x " + rr.WorldPosition[iH].x + ")");
            }
            Expect(facts.Contains("\"thumb_on_palm_side\":") && !facts.Contains("BACK of the hand"),
                   "both thumbs on the palm side of the solved palm normal");

            var before = AvatarFactoryBefore.TPoseSolver.Solve(ToBefore(real.ToInput()));
            var foldedL = Math.Sign(before.WorldPosition[real.Index("LeftHand")].x) != Math.Sign(before.ModelledWorldPosition[real.Index("LeftUpperArm")].x);
            var foldedR = Math.Sign(before.WorldPosition[real.Index("RightHand")].x) != Math.Sign(before.ModelledWorldPosition[real.Index("RightUpperArm")].x);
            Expect(before.Ok && foldedL && foldedR,
                   "NEGATIVE: the frozen reference-1 solver called it Ok and folded BOTH arms across the chest (" + foldedL + ", " + foldedR + ")");
        }

        Console.WriteLine("== refusals: report, never apply ==");
        var thumbBack = Build(-30.6f, -46.7f, 20f, 4, 3f);
        {
            var iH = thumbBack.Index("LeftHand");
            var mcp = new List<Vector3>();
            var digits = new List<string>();
            foreach (var d in TPoseSolver.RowDigits) { mcp.Add(thumbBack.Bones[thumbBack.Index("Left" + d + "Proximal")].WorldPos); digits.Add(d); }
            TPoseSolver.PalmFrame palm; string why;
            TPoseSolver.Palm("Left", 1f, thumbBack.Bones[iH].WorldPos, mcp, digits, out palm, out why);
            foreach (var part in new[] { "Proximal", "Intermediate" })
            {
                var b = thumbBack.Bones[thumbBack.Index("LeftThumb" + part)];
                b.WorldPos = b.WorldPos - palm.Normal * (2f * Vector3.Dot(b.WorldPos - palm.Centroid, palm.Normal));
            }
        }
        var rtb = TPoseSolver.Solve(thumbBack.ToInput());
        Expect(!rtb.Ok && rtb.Refusals.Any(x => x.StartsWith("Left hand") && x.Contains("BACK of the hand")),
               "a thumb on the back of the hand contradicts the palm side and is refused: " + string.Join(" | ", rtb.Refusals.ToArray()));
        var sameX = Build(-30.6f, -46.7f, 20f, 4, 3f);
        sameX.Bones[sameX.Index("RightUpperArm")].WorldPos = sameX.Bones[sameX.Index("LeftUpperArm")].WorldPos;
        var rsx = TPoseSolver.Solve(sameX.ToInput());
        Expect(!rsx.Ok && rsx.Refusals.Any(x => x.Contains("same x")), "two UpperArms at one x: which way is left is refused, not assumed");

        var two = Build(-30.6f, -46.7f, 20f, 2, 3f);
        Expect(TPoseSolver.Solve(two.ToInput()).Ok, "two non-thumb digits are enough for a palm frame");
        var one = Build(-30.6f, -46.7f, 20f, 1, 3f);
        var ro = TPoseSolver.Solve(one.ToInput());
        Dump(outDir, "refused-one-digit", ro);
        Expect(!ro.Ok && ro.Refusals.Any(x => x.Contains("at least two non-thumb")), "one digit per hand is refused: " + string.Join(" | ", ro.Refusals.ToArray()));
        var iLU = one.Index("LeftUpperArm");
        Expect(ro.Kind[iLU] == "local_preserved" && TPoseSolver.AngleDeg(ro.Delta[iLU]) == 0f, "a refused arm keeps identity deltas (nothing half-applied)");
        Expect(ro.Facts.ToString().Contains("\"ok\":false"), "refused facts say ok:false");

        var noHand = Build(-30.6f, -46.7f, 20f, 4, 3f);
        noHand.Bones[noHand.Index("RightHand")].Slot = null;
        var rn = TPoseSolver.Solve(noHand.ToInput());
        Expect(!rn.Ok && rn.Refusals.Any(x => x.Contains("RightHand is not mapped")), "an unmapped RightHand is refused by name");
        Expect(rn.Kind[noHand.Index("LeftHand")] == "world_delta", "the other arm still solved and is reported");

        var noLeg = Build(-30.6f, -46.7f, 20f, 4, 3f);
        noLeg.Bones[noLeg.Index("LeftLowerLeg")].Slot = null;
        Expect(!TPoseSolver.Solve(noLeg.ToInput()).Ok, "a leg without LowerLeg is refused");

        Console.WriteLine(failures == 0 ? "ALL EXPECTATIONS HOLD" : failures + " EXPECTATION(S) FAILED");
        return failures == 0 ? 0 : 1;
    }
}
