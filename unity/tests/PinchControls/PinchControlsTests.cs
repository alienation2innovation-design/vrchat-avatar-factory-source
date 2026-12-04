// Port of tests/csharp/pinch_controls/Program.cs into Unity EditMode.
//
// The pinch probe's known-answer contact controls (MotionProbe.cs
// ContactControls and the NearestOnTris reader it validates) run as the LIVE
// bridge code on Unity's OWN Vector3 -- the thing the harness's shim only
// imitated (normalized is ZERO at magnitude <= 1e-5, which is why this
// regression exists). The live path must pass on the real Left/Right partner
// pads and on mm-scale spheres; the frozen pre-fix reader must FAIL the pads'
// inside controls; the frozen pre-fold-fix code must fail exactly the one
// Right control Unity failed on 365a8304; every adversarial reader injected
// into the live ContactControls (through the verified mirror) must be caught.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using AfBridgeTests.Mirror;
using AfBridgeTests.Support;
using AvatarFactory;
using AvatarFactoryBefore.Pinch;
using NUnit.Framework;
using UnityEngine;

namespace AfBridgeTests.PinchControls
{
    public sealed class PinchMesh
    {
        public Vector3[] P;
        public int[] Tris;
        public List<int> Partner;
        public Func<int, Vector3> W { get { var p = P; return i => p[i]; } }
    }

    public static class PinchMeshes
    {
        public const string FixtureDir = "tests/csharp/pinch_controls/fixture/";
        public static readonly Vector3 World = new Vector3(0.55f, 1.05f, -0.10f);

        // welded icosphere built in double, stored in float at a world offset (the hand sits ~1 m out)
        public static PinchMesh Icosphere(double r, int level, Vector3 c, double sx = 1, double sy = 1, double sz = 1, bool insideOut = false)
        {
            var t = (1.0 + Math.Sqrt(5.0)) / 2.0;
            var v = new List<double[]>
            {
                new[] {-1, t, 0.0}, new[] {1, t, 0.0}, new[] {-1, -t, 0.0}, new[] {1, -t, 0.0},
                new[] {0.0, -1, t}, new[] {0.0, 1, t}, new[] {0.0, -1, -t}, new[] {0.0, 1, -t},
                new[] {t, 0.0, -1}, new[] {t, 0.0, 1}, new[] {-t, 0.0, -1}, new[] {-t, 0.0, 1},
            };
            var f = new List<int[]>
            {
                new[] {0,11,5}, new[] {0,5,1}, new[] {0,1,7}, new[] {0,7,10}, new[] {0,10,11},
                new[] {1,5,9}, new[] {5,11,4}, new[] {11,10,2}, new[] {10,7,6}, new[] {7,1,8},
                new[] {3,9,4}, new[] {3,4,2}, new[] {3,2,6}, new[] {3,6,8}, new[] {3,8,9},
                new[] {4,9,5}, new[] {2,4,11}, new[] {6,2,10}, new[] {8,6,7}, new[] {9,8,1},
            };
            Func<double[], double[]> unit = a => { var m = Math.Sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); return new[] { a[0] / m, a[1] / m, a[2] / m }; };
            for (var i = 0; i < v.Count; i++) v[i] = unit(v[i]);
            for (var l = 0; l < level; l++)
            {
                var mid = new Dictionary<long, int>();
                Func<int, int, int> M = (a, b) =>
                {
                    var key = ((long)Math.Min(a, b) << 32) | (uint)Math.Max(a, b);
                    int res;
                    if (mid.TryGetValue(key, out res)) return res;
                    v.Add(unit(new[] { v[a][0] + v[b][0], v[a][1] + v[b][1], v[a][2] + v[b][2] }));
                    return mid[key] = v.Count - 1;
                };
                var nf = new List<int[]>();
                foreach (var tr in f)
                {
                    int a = M(tr[0], tr[1]), b = M(tr[1], tr[2]), cc = M(tr[2], tr[0]);
                    nf.Add(new[] { tr[0], a, cc }); nf.Add(new[] { tr[1], b, a });
                    nf.Add(new[] { tr[2], cc, b }); nf.Add(new[] { a, b, cc });
                }
                f = nf;
            }
            return new PinchMesh
            {
                P = v.Select(a => new Vector3((float)(c.x + sx * r * a[0]), (float)(c.y + sy * r * a[1]), (float)(c.z + sz * r * a[2]))).ToArray(),
                Tris = f.SelectMany(x => insideOut ? new[] { x[0], x[2], x[1] } : x).ToArray(),
                Partner = Enumerable.Range(0, f.Count).Select(i => 3 * i).ToList(),
            };
        }

        public static PinchMesh Join(PinchMesh a, PinchMesh b)
        {
            var off = a.P.Length;
            return new PinchMesh
            {
                P = a.P.Concat(b.P).ToArray(),
                Tris = a.Tris.Concat(b.Tris.Select(i => i + off)).ToArray(),
                Partner = a.Partner.Concat(b.Partner.Select(k => k + a.Tris.Length)).ToList(),
            };
        }

        public static PinchMesh LoadPad(string relative)
        {
            var lines = File.ReadAllLines(Env.Fixture(relative));
            var head = lines[0].Split(' ');
            int nv = int.Parse(head[0]), nt = int.Parse(head[1]);
            var P = new Vector3[nv];
            var region = new int[nv];
            Func<string, float> F = s => float.Parse(s, CultureInfo.InvariantCulture);
            for (var i = 0; i < nv; i++)
            {
                var s = lines[1 + i].Split(' ');
                P[i] = new Vector3(F(s[0]), F(s[1]), F(s[2]));
                region[i] = int.Parse(s[3]);
            }
            var tris = new int[3 * nt];
            for (var i = 0; i < nt; i++)
            {
                var s = lines[1 + nv + i].Split(' ');
                for (var e = 0; e < 3; e++) tris[3 * i + e] = int.Parse(s[e]);
            }
            // the probe's trisOf(dominated(pBone)), in mesh order: region 3 is the partner pad
            var partner = Enumerable.Range(0, nt).Where(i => region[tris[3 * i]] == 3 && region[tris[3 * i + 1]] == 3
                                                             && region[tris[3 * i + 2]] == 3).Select(i => 3 * i).ToList();
            return new PinchMesh { P = P, Tris = tris, Partner = partner };
        }

        /// the harness's six named meshes: the real pads, then the spheres
        public static PinchMesh Named(string id)
        {
            switch (id)
            {
                case "left_pad": return LoadPad(FixtureDir + "Left.txt");
                case "right_pad": return LoadPad(FixtureDir + "Right.txt");
                case "sphere_r6mm": return Icosphere(0.006, 2, World);
                case "sphere_r6mm_fine": return Icosphere(0.006, 3, World);
                case "ellipsoid_8x12x20mm": return Icosphere(0.008, 2, World, 1.0, 1.5, 2.5);
                case "sphere_r60mm": return Icosphere(0.060, 2, World);
            }
            throw new ArgumentException(id);
        }

        /// tested, inside_ok, passed -- what the harness's Report returned
        public static int[] Report(string who, string label, KeyValuePair<JsonObj, bool> r)
        {
            var j = new JsonView(r.Key);
            TestContext.WriteLine("  {0,-26} {1,-30} tris={2} unknown={3} known={4} outside_ok={5} inside_ok={6} passed={7}",
                                  who, label, j.Int("triangles_tested"), j.Int("outside_controls_answer_unknown_fold"),
                                  j.Int("outside_controls_known"), j.Int("outside_controls_read_as_separation"),
                                  j.Int("inside_controls_read_as_penetration"), r.Value);
            return new[] { j.Int("triangles_tested"), j.Int("inside_controls_read_as_penetration"), r.Value ? 1 : 0 };
        }
    }

    public class PinchControlsTests
    {
        delegate void Twist(Vector3 p, ref float d, ref float s, ref Vector3 q);

        static ReaderFn Tw(Func<Vector3, bool> hit, Twist twist)
        {
            return (Vector3 p, Func<int, Vector3> W, int[] tr, List<int> l, out float d, out float s, out Vector3 q) =>
            {
                Live.Read(p, W, tr, l, out d, out s, out q);
                if (hit(p)) twist(p, ref d, ref s, ref q);
            };
        }

        // the control point ContactControls builds for triangle k, to within float noise
        static Vector3 Ctl(PinchMesh m, int k, float off)
        {
            var a = m.P[m.Tris[k]]; var b = m.P[m.Tris[k + 1]]; var c = m.P[m.Tris[k + 2]];
            var n = Vector3.Cross(b - a, c - a);
            double x = n.x, y = n.y, z = n.z, l = Math.Sqrt(x * x + y * y + z * z);
            return (a + b + c) / 3f + new Vector3((float)(x / l), (float)(y / l), (float)(z / l)) * off;
        }

        static bool Near(Vector3 u, Vector3 v) { return (u - v).sqrMagnitude < 1e-14f; }

        static int[] Inj(string who, string label, PinchMesh m, ReaderFn reader)
        {
            LiveInj.Reader = reader;
            try { return PinchMeshes.Report(who, label, LiveInj.Controls(m.W, m.Tris, m.Partner)); }
            finally { LiveInj.Reader = null; }
        }

        [TearDown]
        public void ResetReader() { LiveInj.Reader = null; }

        // ---------- the mirror the injection seam needs is the live code ----------
        [Test]
        public void LiveInjMirrorsTheLiveMotionProbe()
        {
            var live = File.ReadAllText(Env.Fixture("unity/bridge/MotionProbe.cs")).Replace("\r\n", "\n");
            var mirror = File.ReadAllText(Env.Fixture("unity/tests/Mirror/PinchLiveInj.g.cs")).Replace("\r\n", "\n");
            var blocks = Regex.Matches(mirror, @"// ---- mirror:(\w+):begin ----\n(.*?)// ---- mirror:\1:end ----\n", RegexOptions.Singleline);
            var names = blocks.Cast<Match>().Select(m => m.Groups[1].Value).ToList();
            CollectionAssert.AreEquivalent(new[] { "PadGap", "Unit", "FaceNormal", "PseudoNormal", "Fans", "FanPool",
                                                   "ContactControls", "ChainCheck", "RankPinchStarts", "ReaderConsistent",
                                                   "SegmentHitsTriangle", "ClosestOnTriangle" }, names,
                                           "the mirror carries every pinch member extract.py cut, minus NearestOnTris");
            var stale = blocks.Cast<Match>().Where(m => !live.Contains(m.Groups[2].Value)).Select(m => m.Groups[1].Value).ToList();
            Assert.IsEmpty(stale, "mirror members no longer byte-identical to unity/bridge/MotionProbe.cs "
                                  + "(regenerate: python -m tools.af.unity_frozen_sources): " + string.Join(", ", stale.ToArray()));
        }

        // ---------- live ContactControls: real pads and spheres must pass ----------
        [TestCase("left_pad")] [TestCase("right_pad")] [TestCase("sphere_r6mm")] [TestCase("sphere_r6mm_fine")]
        [TestCase("ellipsoid_8x12x20mm")] [TestCase("sphere_r60mm")]
        public void LivePassesOn(string mesh)
        {
            var m = PinchMeshes.Named(mesh);
            var r = PinchMeshes.Report("live", mesh, Live.Controls(m.W, m.Tris, m.Partner));
            Assert.IsTrue(r[2] == 1, "live passes on " + mesh);
        }

        [TestCase("left_pad")] [TestCase("right_pad")] [TestCase("sphere_r6mm")] [TestCase("sphere_r6mm_fine")]
        [TestCase("ellipsoid_8x12x20mm")] [TestCase("sphere_r60mm")]
        public void InjectionSeamIsFaithfulOn(string mesh)
        {
            var m = PinchMeshes.Named(mesh);
            var r = PinchMeshes.Report("live", mesh, Live.Controls(m.W, m.Tris, m.Partner));
            var ri = Inj("live, injected true reader", mesh, m, Live.Read);
            Assert.IsTrue(r.SequenceEqual(ri), "injection seam is faithful on " + mesh + " ([" + string.Join(",", r.Select(x => x.ToString()).ToArray())
                                               + "] vs [" + string.Join(",", ri.Select(x => x.ToString()).ToArray()) + "])");
        }

        // ---------- the CONTROL pose of 365a8304: the fold test ----------
        static PinchMesh ControlPose(string side) { return PinchMeshes.LoadPad(PinchMeshes.FixtureDir + "control-pose-365a8304/" + side + ".txt"); }

        [TestCase("Left")] [TestCase("Right")]
        public void LivePassesOnTheControlPose(string side)
        {
            var m = ControlPose(side);
            var live = PinchMeshes.Report("live", side + " control pose", Live.Controls(m.W, m.Tris, m.Partner));
            Assert.IsTrue(live[2] == 1, "live passes on the " + side + " control pose");
        }

        [Test]
        public void NegativeThePreFixFoldTestFailsExactlyOneRightControl()
        {
            // Unity read 133/134 on the Right: pad triangle 1144's 2.0 mm control
            // lies 0.29 mm behind the pad, because its segment leaves through a
            // NON-pad triangle of the same finger (1145, pad boundary)
            var m = ControlPose("Right");
            var old = BeforeFold.Controls(m.W, m.Tris, m.Partner);
            PinchMeshes.Report("before fold fix", "Right control pose", old);
            var j = new JsonView(old.Key);
            Assert.IsTrue(!old.Value && j.Int("outside_controls_known") - j.Int("outside_controls_read_as_separation") == 1,
                          "the pre-fix fold test fails exactly one Right control (the one Unity failed)");
        }

        // ---------- frozen pre-fix reader: must FAIL the pads' inside controls ----------
        [TestCase("left_pad")] [TestCase("right_pad")]
        public void NegativeBeforeFailsInsideControlsOn(string pad)
        {
            var m = PinchMeshes.Named(pad);
            var r = PinchMeshes.Report("before", pad, Before.Controls(m.W, m.Tris, m.Partner));
            Assert.IsTrue(r[2] == 0 && r[1] < r[0], "before fails inside controls on " + pad + " (" + r[1] + "/" + r[0] + ")");
        }

        [Test]
        public void NegativeBeforeReadsNoInsideControlOn1_6mmTriangles()
        {
            var m = PinchMeshes.Named("sphere_r6mm");
            var b6 = PinchMeshes.Report("before", "sphere r=6 mm", Before.Controls(m.W, m.Tris, m.Partner));
            Assert.IsTrue(b6[2] == 0 && b6[1] == 0, "before reads NO inside control on 1.6 mm triangles");
        }

        [Test]
        public void BeforePassesAt10xScale()
        {
            var m = PinchMeshes.Named("sphere_r60mm");
            var b60 = PinchMeshes.Report("before", "sphere r=60 mm", Before.Controls(m.W, m.Tris, m.Partner));
            Assert.IsTrue(b60[2] == 1, "before passes at 10x scale: the defect is the 1e-5 threshold, not the geometry");
        }

        // ---------- adversarial readers through the live ContactControls ----------
        [TestCase("sphere_r6mm")] [TestCase("left_pad")]
        public void AdversarialSidePlus1ReaderFails(string mesh)
        {
            var m = PinchMeshes.Named(mesh);
            Assert.IsTrue(Inj("side=+1 always", mesh, m, Tw(p => true, (Vector3 p, ref float d, ref float sd, ref Vector3 q) => { sd = 1f; }))[2] == 0,
                          "side=+1 reader fails on " + mesh);
        }

        [TestCase("sphere_r6mm")] [TestCase("left_pad")]
        public void AdversarialD0ReaderFails(string mesh)
        {
            var m = PinchMeshes.Named(mesh);
            Assert.IsTrue(Inj("d=0 always", mesh, m, Tw(p => true, (Vector3 p, ref float d, ref float sd, ref Vector3 q) => { d = 0f; }))[2] == 0,
                          "d=0 reader fails on " + mesh);
        }

        [TestCase("sphere_r6mm")] [TestCase("left_pad")]
        public void AdversarialD0QAtTheControlReaderFails(string mesh)
        {
            var m = PinchMeshes.Named(mesh);
            Assert.IsTrue(Inj("d=0, q=ctl always", mesh, m, Tw(p => true, (Vector3 p, ref float d, ref float sd, ref Vector3 q) => { d = 0f; q = p; }))[2] == 0,
                          "d=0 with q = the control point fails on " + mesh);
        }

        [Test]
        public void MoreThan10PercentFoldControlsFails()
        {
            // an inside-out r=0.8 mm sphere: every 2 mm control's segment crosses its far wall (a fold)
            var w = PinchMeshes.World;
            var many = PinchMeshes.Join(PinchMeshes.Icosphere(0.006, 1, w), PinchMeshes.Icosphere(0.0008, 1, w + new Vector3(0.03f, 0f, 0f), insideOut: true));
            Assert.IsTrue(PinchMeshes.Report("live", "~25% fold controls", Live.Controls(many.W, many.Tris, many.Partner))[2] == 0,
                          "more than 10% fold controls fails");
        }

        static PinchMesh BaseM()
        {
            var w = PinchMeshes.World;
            return PinchMeshes.Join(PinchMeshes.Icosphere(0.006, 2, w), PinchMeshes.Icosphere(0.0008, 0, w + new Vector3(0.03f, 0f, 0f), insideOut: true));
        }

        [Test]
        public void BaselineWithAFewFoldControlsPasses()
        {
            var baseM = BaseM();
            Assert.IsTrue(PinchMeshes.Report("live", "baseline, ~3% folds", Live.Controls(baseM.W, baseM.Tris, baseM.Partner))[2] == 1,
                          "baseline with a few fold controls passes (so each failure below is the corruption's)");
        }

        [TestCase("wrong_sign", "2mm")] [TestCase("over_read_x1_5", "2mm")]
        [TestCase("under_read_x0_5_q_on_pad", "2mm")] [TestCase("q_off_pad_d_consistent", "2mm")]
        [TestCase("wrong_sign", "0_5mm")] [TestCase("over_read_x1_5", "0_5mm")]
        [TestCase("under_read_x0_5_q_on_pad", "0_5mm")] [TestCase("q_off_pad_d_consistent", "0_5mm")]
        public void CorruptingOneKnownControlFails(string corruption, string offset)
        {
            var off = offset == "2mm" ? 0.002f : offset == "0_5mm" ? 0.0005f : float.NaN;
            var baseM = BaseM();
            var k0 = baseM.Partner[0];                     // a sphere triangle: both outside controls known
            var target = Ctl(baseM, k0, off);
            Func<Vector3, bool> hit = p => Near(p, target);
            var o = off;
            Twist twist;
            switch (corruption)
            {
                case "wrong_sign": twist = (Vector3 p, ref float d, ref float s, ref Vector3 q) => { s = -1e-4f; }; break;
                case "over_read_x1_5": twist = (Vector3 p, ref float d, ref float s, ref Vector3 q) => { d = o * 1.5f; }; break;
                case "under_read_x0_5_q_on_pad": twist = (Vector3 p, ref float d, ref float s, ref Vector3 q) => { d *= 0.5f; }; break;
                case "q_off_pad_d_consistent": twist = (Vector3 p, ref float d, ref float s, ref Vector3 q) => { q = p + (q - p) * 0.5f; d = Vector3.Distance(p, q); }; break;
                default: throw new ArgumentException(corruption);
            }
            var r = Inj(corruption, "one known " + off * 1000f + " mm control", baseM, Tw(hit, twist));
            Assert.IsTrue(r[2] == 0, corruption + " on ONE known " + off * 1000f + " mm control fails");
        }
    }
}
