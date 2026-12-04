// hand-plan-4 PINCH SELECTION, compiled from the live MotionProbe.cs.
//
// Codex/Gary 2026-09-27: the pinch winner was the smallest gap and the
// whole-chain cross-check ran on it alone. On e98e90a6 the Left winner (gap 0,
// penetration 0.224 mm) crossed 23 edges while another start touched at
// 0.003 mm with no penetration. RankPinchStarts and ChainCheck(out crossings)
// are extracted VERBATIM; this drives them on the real Left/Right partner pads
// with a thumb sphere placed touching, penetrating and far, and on synthetic
// figures including the e98e90a6 shape.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

static partial class Live
{
    public static List<int> Rank(IList<float[]> g, IList<int> c, float contact, float frame)
    { return RankPinchStarts(g, c, contact, frame, 2.0f); }

    public static JsonObj Chain(Func<int, Vector3> W, List<int> tv, int[] tris, List<int> pt, List<int> tt,
                                HashSet<int> pv, out int n)
    { return ChainCheck(W, tv, tris, pt, tt, pv, out n); }

    public static float[] Gap(Func<int, Vector3> W, List<int> tv, int[] tris, List<int> pt, Transform t, Transform p)
    { return PadGap(W, tv, tris, pt, t, p); }
}

static class Selection
{
    const float Contact = 3.0f, Frame = 40.0f, MaxPen = 2.0f;
    static int failures;

    static void Expect(bool ok, string what)
    {
        Console.WriteLine((ok ? "  ok    " : "  FAIL  ") + what);
        if (!ok) failures++;
    }

    static string L(List<int> r) { return r == null ? "null (no RankPinchStarts)" : "[" + string.Join(",", r) + "]"; }

    // the pre-hand-plan-4 winner: smallest gap among starts within max penetration
    static int OldRule(IList<float[]> g)
    {
        Func<float[], float[], bool> better = (a, h) =>
        {
            var ok = a[1] <= MaxPen; var hok = h[1] <= MaxPen;
            if (ok != hok) return ok;
            return ok ? a[0] < h[0] - 1e-4f : a[1] < h[1] - 1e-4f;
        };
        var b = 0;
        for (var i = 1; i < g.Count; i++) if (better(g[i], g[b])) b = i;
        return b;
    }

    // lat-long sphere, outward winding, world-placed
    static void Sphere(Vector3 c, double r, int lat, int lon, List<Vector3> P, List<int> T, out List<int> verts, out List<int> tris)
    {
        var off = P.Count;
        verts = new List<int>();
        tris = new List<int>();
        for (var i = 0; i <= lat; i++)
        {
            var th = Math.PI * i / lat;
            for (var j = 0; j < lon; j++)
            {
                var ph = 2 * Math.PI * j / lon;
                if ((i == 0 || i == lat) && j > 0) continue;
                P.Add(new Vector3((float)(c.x + r * Math.Sin(th) * Math.Cos(ph)), (float)(c.y + r * Math.Sin(th) * Math.Sin(ph)),
                                  (float)(c.z + r * Math.Cos(th))));
                verts.Add(P.Count - 1);
            }
        }
        Func<int, int, int> V = (i, j) => i == 0 ? off : i == lat ? off + 1 + (lat - 1) * lon : off + 1 + (i - 1) * lon + (j % lon);
        for (var i = 0; i < lat; i++)
            for (var j = 0; j < lon; j++)
            {
                int a = V(i, j), b = V(i + 1, j), cc = V(i + 1, j + 1), d = V(i, j + 1);
                if (i != 0) { tris.Add(T.Count); T.AddRange(new[] { a, b, d }); }
                if (i != lat - 1) { tris.Add(T.Count); T.AddRange(new[] { d, b, cc }); }
            }
    }

    public static int Run(string fixtureDir, List<Vector3[]> pads, List<int[]> padTris, List<List<int>> partners)
    {
        failures = 0;
        Console.WriteLine("== hand-plan-4 selection: real pads, thumb sphere touching / penetrating / far ==");
        var names = new[] { "Left pad", "Right pad" };
        for (var s = 0; s < pads.Count; s++)
        {
            var P0 = pads[s];
            var T0 = padTris[s];
            var partner = partners[s];
            // a LOCALLY CONVEX contact site, chosen by geometry alone: the partner triangle
            // nearest the pad centroid whose plane has every partner vertex within 3 mm of
            // it on or below it (10 um slack). A sphere tangent there from outside cannot
            // meet the pad; one pushed 0.3 mm through must.
            var pc = Vector3.zero;
            foreach (var k in partner) pc += (P0[T0[k]] + P0[T0[k + 1]] + P0[T0[k + 2]]) / 3f;
            pc /= partner.Count;
            var pv = partner.SelectMany(k => new[] { T0[k], T0[k + 1], T0[k + 2] }).Distinct().ToList();
            Vector3 n = Vector3.zero, tc = Vector3.zero;
            var found = false;
            foreach (var k in partner.OrderBy(k => Vector3.Distance((P0[T0[k]] + P0[T0[k + 1]] + P0[T0[k + 2]]) / 3f, pc)))
            {
                Vector3 a = P0[T0[k]], b = P0[T0[k + 1]], c = P0[T0[k + 2]];
                var cr = Vector3.Cross(b - a, c - a);
                double l = Math.Sqrt((double)cr.x * cr.x + (double)cr.y * cr.y + (double)cr.z * cr.z);
                n = new Vector3((float)(cr.x / l), (float)(cr.y / l), (float)(cr.z / l));
                tc = (a + b + c) / 3f;
                var t = tc; var nn = n;
                if (pv.All(v => Vector3.Distance(P0[v], t) > 0.003f || Vector3.Dot(P0[v] - t, nn) <= 1e-5f)) { found = true; break; }
            }
            Expect(found, names[s] + ": a locally convex contact site exists on the real pad");
            var partnerVerts = new HashSet<int>(partner.SelectMany(k => new[] { T0[k], T0[k + 1], T0[k + 2] }));
            var pBone = new Transform { position = pc };

            const double R = 0.0015;   // a small tip: a 6 mm sphere meets the curved Left pad beyond its tangent triangle
            var labels = new[] { "penetrating 0.3 mm", "touching +0.01 mm", "far +5 mm", "touching, frame broken" };
            var offsets = new[] { -0.0003, 0.00001, 0.005, 0.00001 };
            var gaps = new List<float[]>();
            var crossings = new List<int>();
            for (var i = 0; i < offsets.Length; i++)
            {
                var P = P0.ToList();
                var T = T0.ToList();
                var centre = tc + n * (float)(R + offsets[i]);
                List<int> tv, tt;
                Sphere(centre, R, 12, 18, P, T, out tv, out tt);
                var arr = P.ToArray();
                var tris = T.ToArray();
                Func<int, Vector3> W = v => arr[v];
                var tBone = new Transform { position = i == 3 ? centre + n * 0.05f : centre };
                var g = Live.Gap(W, tv, tris, partner, tBone, pBone);
                int cnt;
                var cc = Live.Chain(W, tv, tris, partner, tt, partnerVerts, out cnt);
                gaps.Add(g);
                crossings.Add(cnt);
                Console.WriteLine("  {0,-9} {1,-24} gap={2:0.000} pen={3:0.000} frame={4:0.0}/{5:0.0} crossings={6}",
                                  names[s], labels[i], g[0], g[1], g[2], g[3], cnt);
            }
            Expect(crossings[0] > 0, names[s] + ": a thumb pushed 0.3 mm through the pad is counted as crossing it");
            Expect(crossings[1] == 0 && gaps[1][1] == 0f && gaps[1][0] <= Contact, names[s] + ": a touching thumb has contact, no penetration and no crossing");
            Expect(gaps[2][0] > Contact, names[s] + ": a thumb 5 mm off does not achieve contact");
            Expect(gaps[3][2] > Frame, names[s] + ": the broken-frame start fails the frame check");
            var ranked = Live.Rank(gaps, crossings, Contact, Frame);
            Console.WriteLine("  {0,-9} ranked {1}; the old rule picks start {2}", names[s], L(ranked), OldRule(gaps));
            Expect(ranked != null && ranked.Count == 2 && ranked[0] == 1 && ranked[1] == 0,
                   names[s] + ": touching ranks first, penetrating second, far and broken-frame are ineligible");
        }

        Console.WriteLine("== hand-plan-4 selection: synthetic figures ==");
        Func<float, float, float[]> G = (gap, pen) => new[] { gap, pen, 17.8f, 13.5f };
        // e98e90a6 Left, refined_starts in report order; the winner (start 5) crossed 23 edges.
        // Only the winner's crossings were measured; the others are set to show the rule.
        var e98 = new List<float[]> { G(0.003f, 0f), G(0.001f, 0.325f), G(0.01f, 0.01f), G(0.009f, 0.523f),
                                      G(0.002f, 1.668f), G(0f, 0.224f) };
        Expect(OldRule(e98) == 5, "the old rule picks the e98e90a6 winner (start 5, gap 0, 0.224 mm penetration)");
        var r = Live.Rank(e98, new List<int> { 0, 4, 3, 6, 9, 23 }, Contact, Frame);
        Console.WriteLine("  e98e90a6-shaped ranked " + L(r));
        Expect(r != null && r[0] == 0 && r.Last() == 5, "the new rule picks the zero-crossing start 0 and ranks the 23-crossing winner last");
        r = Live.Rank(e98, new List<int> { 2, 2, 2, 2, 2, 2 }, Contact, Frame);
        Expect(r != null && r.SequenceEqual(new[] { 0, 2, 5, 1, 3, 4 }), "equal crossings: least penetration, then least gap " + L(r));
        r = Live.Rank(new List<float[]> { G(0.5f, 0.2244f), G(0.4f, 0.2241f) }, new List<int> { 1, 1 }, Contact, Frame);
        Expect(r != null && r[0] == 1, "penetration equal at the reported 1 um decides on gap " + L(r));
        r = Live.Rank(new List<float[]> { G(1f, 0f), G(1f, 0f) }, new List<int> { 0, 0 }, Contact, Frame);
        Expect(r != null && r.SequenceEqual(new[] { 0, 1 }), "a full tie keeps search order " + L(r));
        r = Live.Rank(new List<float[]> { G(3.0f, 0f), G(3.0004f, 0f), G(3.01f, 0f) }, new List<int> { 0, 0, 0 }, Contact, Frame);
        Expect(r != null && r.SequenceEqual(new[] { 0, 1 }), "contact is judged on the reported figure (3.0004 reports 3.0) " + L(r));
        r = Live.Rank(new List<float[]> { G(0.5f, 2.3f), G(1.0f, 0.4f) }, new List<int> { 0, 6 }, Contact, Frame);
        Expect(r != null && r.SequenceEqual(new[] { 1 }), "a start past the 2.0 mm penetration limit is never eligible, even with fewer crossings " + L(r));
        r = Live.Rank(new List<float[]> { G(9f, 0f), G(12f, 0f) }, new List<int> { 0, 0 }, Contact, Frame);
        Expect(r != null && r.Count == 0, "no start in contact: nothing is eligible " + L(r));
        r = Live.Rank(new List<float[]> { G(0f, 0f), G(1f, 0f) }, new List<int> { -1, 5 }, Contact, Frame);
        Expect(r != null && r.SequenceEqual(new[] { 1 }), "an unchecked start (crossings -1) is never eligible " + L(r));
        r = Live.Rank(new List<float[]> { new[] { 0f, 0f, 41f, 10f }, new[] { 0f, 0f, 10f, 40.5f }, G(2f, 0f) },
                      new List<int> { 0, 0, 7 }, Contact, Frame);
        Expect(r != null && r.SequenceEqual(new[] { 2 }), "a start outside the frame is never eligible " + L(r));
        r = Live.Rank(new List<float[]> { new[] { float.NaN, 0f, 1f, 1f }, G(1f, 0f) }, new List<int> { 0, 3 }, Contact, Frame);
        Expect(r != null && r.SequenceEqual(new[] { 1 }), "a NaN gap is never eligible " + L(r));
        return failures;
    }
}
