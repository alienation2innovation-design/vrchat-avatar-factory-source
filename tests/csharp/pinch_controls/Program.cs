// Known-answer regression for the pinch probe's contact controls
// (unity/bridge/MotionProbe.cs ContactControls and the reader it validates).
//
// The live pinch path is compiled VERBATIM against Unity's Vector3 semantics
// and must pass on the real Left/Right partner pads and on mm-scale spheres,
// while the frozen pre-fix reader must FAIL the pads' inside controls (the
// 41/77 and 43/67 Unity reported), and every adversarial reader injected into
// the live ContactControls must be caught. Exit 0 only if every expectation
// holds; 1 otherwise.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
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

    sealed class Mesh
    {
        public Vector3[] P;
        public int[] Tris;
        public List<int> Partner;
        public Func<int, Vector3> W { get { var p = P; return i => p[i]; } }
    }

    // welded icosphere built in double, stored in float at a world offset (the hand sits ~1 m out)
    static Mesh Icosphere(double r, int level, Vector3 c, double sx = 1, double sy = 1, double sz = 1, bool inside_out = false)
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
        return new Mesh
        {
            P = v.Select(a => new Vector3((float)(c.x + sx * r * a[0]), (float)(c.y + sy * r * a[1]), (float)(c.z + sz * r * a[2]))).ToArray(),
            Tris = f.SelectMany(x => inside_out ? new[] { x[0], x[2], x[1] } : x).ToArray(),
            Partner = Enumerable.Range(0, f.Count).Select(i => 3 * i).ToList(),
        };
    }

    static Mesh Join(Mesh a, Mesh b)
    {
        var off = a.P.Length;
        return new Mesh
        {
            P = a.P.Concat(b.P).ToArray(),
            Tris = a.Tris.Concat(b.Tris.Select(i => i + off)).ToArray(),
            Partner = a.Partner.Concat(b.Partner.Select(k => k + a.Tris.Length)).ToList(),
        };
    }

    static Mesh LoadPad(string path)
    {
        var lines = File.ReadAllLines(path);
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
        return new Mesh { P = P, Tris = tris, Partner = partner };
    }

    // tested, inside_ok, passed (and the rest printed)
    static int[] Report(string who, string label, KeyValuePair<JsonObj, bool> r)
    {
        var j = r.Key;
        Console.WriteLine("  {0,-26} {1,-30} tris={2} unknown={3} known={4} outside_ok={5} inside_ok={6} passed={7}",
                          who, label, j.Int("triangles_tested"), j.Int("outside_controls_answer_unknown_fold"),
                          j.Int("outside_controls_known"), j.Int("outside_controls_read_as_separation"),
                          j.Int("inside_controls_read_as_penetration"), r.Value);
        return new[] { j.Int("triangles_tested"), j.Int("inside_controls_read_as_penetration"), r.Value ? 1 : 0 };
    }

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
    static Vector3 Ctl(Mesh m, int k, float off)
    {
        var a = m.P[m.Tris[k]]; var b = m.P[m.Tris[k + 1]]; var c = m.P[m.Tris[k + 2]];
        var n = Vector3.Cross(b - a, c - a);
        double x = n.x, y = n.y, z = n.z, l = Math.Sqrt(x * x + y * y + z * z);
        return (a + b + c) / 3f + new Vector3((float)(x / l), (float)(y / l), (float)(z / l)) * off;
    }

    static bool Near(Vector3 u, Vector3 v) { return (u - v).sqrMagnitude < 1e-14f; }

    static int Main(string[] args)
    {
        var fixtureDir = args.Length > 0 ? args[0] : "fixture";
        var world = new Vector3(0.55f, 1.05f, -0.10f);
        var pads = new[] { "Left", "Right" }.Select(s => new KeyValuePair<string, Mesh>(s + " pad", LoadPad(Path.Combine(fixtureDir, s + ".txt")))).ToList();
        var sph = Icosphere(0.006, 2, world);
        var spheres = new List<KeyValuePair<string, Mesh>>
        {
            new KeyValuePair<string, Mesh>("sphere r=6 mm", sph),
            new KeyValuePair<string, Mesh>("sphere r=6 mm fine", Icosphere(0.006, 3, world)),
            new KeyValuePair<string, Mesh>("ellipsoid 8x12x20 mm", Icosphere(0.008, 2, world, 1.0, 1.5, 2.5)),
            new KeyValuePair<string, Mesh>("sphere r=60 mm", Icosphere(0.060, 2, world)),
        };

        Console.WriteLine("== live ContactControls: real pads and spheres must pass ==");
        LiveInj.Reader = Live.Read;
        foreach (var s in pads.Concat(spheres))
        {
            var r = Report("live", s.Key, Live.Controls(s.Value.W, s.Value.Tris, s.Value.Partner));
            var ri = Report("live, injected true reader", s.Key, LiveInj.Controls(s.Value.W, s.Value.Tris, s.Value.Partner));
            Expect(r[2] == 1, "live passes on " + s.Key);
            Expect(r.SequenceEqual(ri), "injection seam is faithful on " + s.Key);
        }

        Console.WriteLine("== the CONTROL pose of 365a8304 (rest muscles, Unity 2026-09-29): the fold test ==");
        // Unity read 133/134 on the Right: pad triangle 1144's 2.0 mm control
        // lies 0.29 mm behind the pad, because its segment leaves through a
        // NON-pad triangle of the same finger (1145, pad boundary). A fold
        // test over pad faces only called that answer "known" and failed it.
        var cdir = Path.Combine(fixtureDir, "control-pose-365a8304");
        foreach (var sd in new[] { "Left", "Right" })
        {
            var m = LoadPad(Path.Combine(cdir, sd + ".txt"));
            var live = Report("live", sd + " control pose", Live.Controls(m.W, m.Tris, m.Partner));
            Expect(live[2] == 1, "live passes on the " + sd + " control pose");
            var old = BeforeFold.Controls(m.W, m.Tris, m.Partner);
            Report("before fold fix", sd + " control pose", old);
            if (sd == "Right")
                Expect(!old.Value && old.Key.Int("outside_controls_known") - old.Key.Int("outside_controls_read_as_separation") == 1,
                       "the pre-fix fold test fails exactly one Right control (the one Unity failed)");
        }

        Console.WriteLine("== frozen pre-fix reader: must FAIL the pads' inside controls ==");
        foreach (var s in pads)
        {
            var r = Report("before", s.Key, Before.Controls(s.Value.W, s.Value.Tris, s.Value.Partner));
            Expect(r[2] == 0 && r[1] < r[0], "before fails inside controls on " + s.Key + " (" + r[1] + "/" + r[0] + ")");
        }
        var b6 = Report("before", "sphere r=6 mm", Before.Controls(sph.W, sph.Tris, sph.Partner));
        Expect(b6[2] == 0 && b6[1] == 0, "before reads NO inside control on 1.6 mm triangles");
        var b60 = Report("before", "sphere r=60 mm", Before.Controls(spheres[3].Value.W, spheres[3].Value.Tris, spheres[3].Value.Partner));
        Expect(b60[2] == 1, "before passes at 10x scale: the defect is the 1e-5 threshold, not the geometry");

        Console.WriteLine("== adversarial readers through the live ContactControls: each must FAIL ==");
        Func<Vector3, bool> all = p => true;
        foreach (var s in new[] { spheres[0], pads[0] })
        {
            LiveInj.Reader = Tw(all, (Vector3 p, ref float d, ref float sd, ref Vector3 q) => { sd = 1f; });
            Expect(Report("side=+1 always", s.Key, LiveInj.Controls(s.Value.W, s.Value.Tris, s.Value.Partner))[2] == 0, "side=+1 reader fails on " + s.Key);
            LiveInj.Reader = Tw(all, (Vector3 p, ref float d, ref float sd, ref Vector3 q) => { d = 0f; });
            Expect(Report("d=0 always", s.Key, LiveInj.Controls(s.Value.W, s.Value.Tris, s.Value.Partner))[2] == 0, "d=0 reader fails on " + s.Key);
            LiveInj.Reader = Tw(all, (Vector3 p, ref float d, ref float sd, ref Vector3 q) => { d = 0f; q = p; });
            Expect(Report("d=0, q=ctl always", s.Key, LiveInj.Controls(s.Value.W, s.Value.Tris, s.Value.Partner))[2] == 0, "d=0 with q = the control point fails on " + s.Key);
        }
        LiveInj.Reader = Live.Read;
        // an inside-out r=0.8 mm sphere: every 2 mm control's segment crosses its far wall (a fold)
        var many = Join(Icosphere(0.006, 1, world), Icosphere(0.0008, 1, world + new Vector3(0.03f, 0f, 0f), inside_out: true));
        Expect(Report("live", "~25% fold controls", Live.Controls(many.W, many.Tris, many.Partner))[2] == 0, "more than 10% fold controls fails");
        var baseM = Join(sph, Icosphere(0.0008, 0, world + new Vector3(0.03f, 0f, 0f), inside_out: true));
        var baseR = Report("live", "baseline, ~3% folds", Live.Controls(baseM.W, baseM.Tris, baseM.Partner));
        Expect(baseR[2] == 1, "baseline with a few fold controls passes (so each failure below is the corruption's)");

        var k0 = baseM.Partner[0];                     // a sphere triangle: both outside controls known
        foreach (var off in new[] { 0.002f, 0.0005f })
        {
            var target = Ctl(baseM, k0, off);
            Func<Vector3, bool> hit = p => Near(p, target);
            var o = off;
            var cases = new List<KeyValuePair<string, Twist>>
            {
                new KeyValuePair<string, Twist>("wrong sign", (Vector3 p, ref float d, ref float s, ref Vector3 q) => { s = -1e-4f; }),
                new KeyValuePair<string, Twist>("over-read x1.5", (Vector3 p, ref float d, ref float s, ref Vector3 q) => { d = o * 1.5f; }),
                new KeyValuePair<string, Twist>("under-read x0.5, q on pad", (Vector3 p, ref float d, ref float s, ref Vector3 q) => { d *= 0.5f; }),
                new KeyValuePair<string, Twist>("q off pad, d consistent", (Vector3 p, ref float d, ref float s, ref Vector3 q) => { q = p + (q - p) * 0.5f; d = Vector3.Distance(p, q); }),
            };
            foreach (var c in cases)
            {
                LiveInj.Reader = Tw(hit, c.Value);
                var r = Report(c.Key, "one known " + off * 1000f + " mm control", LiveInj.Controls(baseM.W, baseM.Tris, baseM.Partner));
                Expect(r[2] == 0, c.Key + " on ONE known " + off * 1000f + " mm control fails");
            }
        }
        LiveInj.Reader = Live.Read;

        failures += Selection.Run(fixtureDir, pads.Select(p => p.Value.P).ToList(), pads.Select(p => p.Value.Tris).ToList(),
                                  pads.Select(p => p.Value.Partner).ToList());

        Console.WriteLine(failures == 0 ? "ALL EXPECTATIONS HOLD" : failures + " EXPECTATION(S) FAILED");
        return failures == 0 ? 0 : 1;
    }
}
