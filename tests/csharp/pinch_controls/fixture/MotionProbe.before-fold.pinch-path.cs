// FROZEN pinch-path members of MotionProbe.cs BEFORE the fold-test fix (a control's known answer was tested against pad faces only),
// source sha256=b1e4a69c3225bb6093b02a8a6f166f5626ee7177c4660b4664e1523d1e7087ee. Kept to prove the old reader fails.
        //: {gap_mm, penetration_mm, thumb pad centroid -> its Distal head mm,
        //: partner pad centroid -> its Distal head mm, closest thumb point
        //: xyz, closest partner point xyz}. The two head distances are the
        //: FRAME CHECK acceptance reads.
        private static float[] PadGap(Func<int, Vector3> W, List<int> thumbVerts,
                                      int[] tris, List<int> partnerTris,
                                      Transform tBone, Transform pBone)
        {
            var gap = float.MaxValue;
            var pen = 0f;
            var bestP = Vector3.zero;
            var bestQ = Vector3.zero;
            var tc = Vector3.zero;
            foreach (var v in thumbVerts)
            {
                var p = W(v);
                tc += p;
                float d, s;
                Vector3 q;
                NearestOnTris(p, W, tris, partnerTris, out d, out s, out q);
                if (d < gap) { gap = d; bestP = p; bestQ = q; }
                if (d < 0.010f && s < 0f && d > pen) pen = d;
            }
            tc /= thumbVerts.Count;
            var pc = Vector3.zero;
            foreach (var k in partnerTris) pc += W(tris[k]);
            pc /= partnerTris.Count;
            return new[]
            {
                gap * 1000f, pen * 1000f,
                Vector3.Distance(tc, tBone.position) * 1000f,
                Vector3.Distance(pc, pBone.position) * 1000f,
                bestP.x, bestP.y, bestP.z, bestQ.x, bestQ.y, bestQ.z,
            };
        }

        //: nearest point on the listed triangles; `side` < 0 when p lies
        //: behind that triangle's outward face
        private static void NearestOnTris(Vector3 p, Func<int, Vector3> W, int[] tris,
                                          List<int> list, out float dist, out float side,
                                          out Vector3 nearest)
        {
            dist = float.MaxValue;
            side = 1f;
            nearest = p;
            var bestK = -1;
            foreach (var k in list)
            {
                var a = W(tris[k]);
                var b = W(tris[k + 1]);
                var c = W(tris[k + 2]);
                var q = ClosestOnTriangle(p, a, b, c);
                var d = Vector3.Distance(p, q);
                if (d < dist)
                {
                    dist = d;
                    nearest = q;
                    bestK = k;
                }
            }
            if (bestK < 0) return;
            // INSIDE OR OUTSIDE by the ANGLE-WEIGHTED PSEUDO-NORMAL of the
            // feature the nearest point lies on (Baerentzen & Aanaes): the
            // face normal when it is inside a face, the sum of the two face
            // normals on an edge, the angle-weighted sum at a vertex. The
            // plain face normal of whichever triangle came first gave the
            // wrong side at edges and vertices of a curved pad -- the known
            // contact controls caught it (62/77 and 56/77 read correctly).
            side = Vector3.Dot(p - nearest, PseudoNormal(nearest, bestK, W, tris, list));
        }

        //: unit vector at ANY scale. Unity's .normalized and Normalize()
        //: return ZERO below a magnitude of 1e-5 (Vector3.kEpsilon), and the
        //: cross product of two 2 mm edges in metres is ~4e-6: every small
        //: pad triangle had no normal, its side read 0 and its inside
        //: control sat on the centroid. Divide by the largest component
        //: first so the magnitude is never below 1; zero only for zero.
        private static Vector3 Unit(Vector3 v)
        {
            var m = Mathf.Max(Mathf.Abs(v.x), Mathf.Max(Mathf.Abs(v.y), Mathf.Abs(v.z)));
            if (m <= 0f) return Vector3.zero;
            v /= m;
            return v / v.magnitude;
        }

        private static Vector3 FaceNormal(int k, Func<int, Vector3> W, int[] tris)
        {
            var a = W(tris[k]);
            return Unit(Vector3.Cross(W(tris[k + 1]) - a, W(tris[k + 2]) - a));
        }

        private static Vector3 PseudoNormal(Vector3 q, int k, Func<int, Vector3> W,
                                            int[] tris, List<int> list)
        {
            var ids = new[] { tris[k], tris[k + 1], tris[k + 2] };
            var a = W(ids[0]);
            var b = W(ids[1]);
            var c = W(ids[2]);
            var v0 = b - a;
            var v1 = c - a;
            var v2 = q - a;
            var d00 = Vector3.Dot(v0, v0);
            var d01 = Vector3.Dot(v0, v1);
            var d11 = Vector3.Dot(v1, v1);
            var d20 = Vector3.Dot(v2, v0);
            var d21 = Vector3.Dot(v2, v1);
            var den = d00 * d11 - d01 * d01;
            if (Mathf.Abs(den) < 1e-20f) return FaceNormal(k, W, tris);
            var bv = (d11 * d20 - d01 * d21) / den;
            var bw = (d00 * d21 - d01 * d20) / den;
            var bary = new[] { 1f - bv - bw, bv, bw };
            const float eps = 1e-3f;
            var zero = bary.Count(x => x < eps);
            if (zero == 0) return FaceNormal(k, W, tris);
            var n = Vector3.zero;
            // THE FAN IS THE MESH'S, matched BY POSITION. Over `list` alone a
            // pad-boundary edge has one face and its pseudo-normal is that
            // face's normal, and by index a UV seam splits every fan: the
            // Right pad's 2.0 mm control on its boundary read -0.020 mm
            // (inside) from one face and +0.035 mm with the full fan.
            var fan = FanPool(W, tris, list);
            Func<int, Vector3, bool> at0 = (v, p) => (W(v) - p).sqrMagnitude < 1e-12f;
            if (zero == 1)
            {
                var e = Enumerable.Range(0, 3).Where(i => bary[i] >= eps).Select(i => W(ids[i])).ToArray();
                foreach (var t in fan)
                {
                    var tv = new[] { tris[t], tris[t + 1], tris[t + 2] };
                    if (tv.Any(v => at0(v, e[0])) && tv.Any(v => at0(v, e[1]))) n += FaceNormal(t, W, tris);
                }
            }
            else
            {
                var vtx = ids[Array.IndexOf(bary, bary.Max())];
                var pv = W(vtx);
                foreach (var t in fan)
                {
                    var tv = new[] { tris[t], tris[t + 1], tris[t + 2] };
                    var at = Array.FindIndex(tv, v => at0(v, pv));
                    if (at < 0) continue;
                    var e1 = W(tv[(at + 1) % 3]) - pv;
                    var e2 = W(tv[(at + 2) % 3]) - pv;
                    n += Vector3.Angle(e1, e2) * FaceNormal(t, W, tris);
                }
            }
            return n.sqrMagnitude > 1e-24f ? Unit(n) : FaceNormal(k, W, tris);
        }

        //: every mesh triangle with a vertex within 1 um of a vertex of
        //: `list` -- the candidates for a listed feature's fan. Topology
        //: does not change with the pose, so it is built once per list.
        private static readonly Dictionary<List<int>, List<int>> Fans = new Dictionary<List<int>, List<int>>();

        private static List<int> FanPool(Func<int, Vector3> W, int[] tris, List<int> list)
        {
            List<int> pool;
            if (Fans.TryGetValue(list, out pool)) return pool;
            if (Fans.Count > 16) Fans.Clear();
            var mine = new HashSet<int>();
            foreach (var k in list)
                for (var e = 0; e < 3; e++) mine.Add(tris[k + e]);
            var pts = mine.Select(W).ToArray();
            var near = new Dictionary<int, bool>();
            Func<int, bool> isNear = v =>
            {
                bool r;
                if (near.TryGetValue(v, out r)) return r;
                var p = W(v);
                r = mine.Contains(v) || pts.Any(x => (x - p).sqrMagnitude < 1e-12f);
                near[v] = r;
                return r;
            };
            pool = new List<int>();
            for (var k = 0; k + 2 < tris.Length; k += 3)
                if (isNear(tris[k]) || isNear(tris[k + 1]) || isNear(tris[k + 2])) pool.Add(k);
            Fans[list] = pool;
            return pool;
        }

        /// <summary>
        /// KNOWN CONTACT AND SEPARATION on the real partner triangles. For up
        /// to 40 sampled triangles, a point 2.0 mm and 0.5 mm OUTSIDE (along
        /// the outward face normal) and 0.5 mm INSIDE the centroid must read
        /// back through the same nearest-triangle routine the gap uses: the
        /// outside points as no penetration and a gap of at most their offset,
        /// the inside point as penetration. Value = every control agreed.
        /// </summary>
        private static KeyValuePair<JsonObj, bool> ContactControls(
            Func<int, Vector3> W, int[] tris, List<int> partner)
        {
            var step = Math.Max(1, partner.Count / 40);
            int n = 0, outOk = 0, inOk = 0, unknown = 0, known = 0;
            var worstOut = 0f;
            // EVERY failing control is named (2026-09-28: one of 134 failed on
            // the Right with nothing recorded to say which check it failed)
            var fails = new List<JsonObj>();
            for (var t = 0; t < partner.Count; t += step)
            {
                var k = partner[t];
                var a = W(tris[k]);
                var b = W(tris[k + 1]);
                var c = W(tris[k + 2]);
                var nrm = Vector3.Cross(b - a, c - a);
                if (nrm.sqrMagnitude < 1e-18f) continue;
                nrm = Unit(nrm);
                var cen = (a + b + c) / 3f;
                n++;
                foreach (var off in new[] { 0.002f, 0.0005f })
                {
                    var ctl = cen + nrm * off;
                    // ANSWER NOT KNOWN, decided INDEPENDENTLY of the reader and
                    // per offset: the segment from this face out to its control
                    // point passes through another pad face, so the pad folds
                    // back over it and "outside" is not true of that point.
                    // Counted apart and capped below, never read as a pass.
                    var folded = false;
                    foreach (var t2 in partner)
                    {
                        if (t2 == k) continue;
                        if (SegmentHitsTriangle(cen, ctl, W(tris[t2]), W(tris[t2 + 1]), W(tris[t2 + 2])))
                        {
                            folded = true;
                            break;
                        }
                    }
                    if (folded)
                    {
                        unknown++;
                        continue;
                    }
                    float d, s;
                    Vector3 q;
                    NearestOnTris(ctl, W, tris, partner, out d, out s, out q);
                    known++;
                    worstOut = Math.Max(worstOut, (d - off) * 1000f);
                    var consistent = ReaderConsistent(ctl, d, q, W, tris, partner);
                    if (d <= off + 1e-5f && s >= 0f && consistent) outOk++;
                    else if (fails.Count < 20)
                        fails.Add(new JsonObj()
                            .Set("kind", "outside")
                            .Set("triangle", k / 3)
                            .Set("offset_mm", RoundF(off * 1000f, 3))
                            .Set("read_distance_mm", RoundF(d * 1000f, 5))
                            .Set("read_side", RoundF(s * 1000f, 6))
                            .Set("reader_consistent", consistent)
                            .Set("why", d > off + 1e-5f ? "gap over offset"
                                        : s < 0f ? "read as INSIDE" : "reader inconsistent"));
                }
                {
                    float d, s;
                    Vector3 q;
                    NearestOnTris(cen - nrm * 0.0005f, W, tris, partner, out d, out s, out q);
                    if (s < 0f && d <= 0.0005f + 1e-5f) inOk++;
                    else if (fails.Count < 20)
                        fails.Add(new JsonObj()
                            .Set("kind", "inside")
                            .Set("triangle", k / 3)
                            .Set("read_distance_mm", RoundF(d * 1000f, 5))
                            .Set("read_side", RoundF(s * 1000f, 6)));
                }
            }
            var ok = n > 0 && unknown <= (2 * n) / 10 && outOk == known
                     && inOk >= (int)Math.Ceiling(0.9 * n);
            return new KeyValuePair<JsonObj, bool>(new JsonObj()
                .Set("triangles_tested", n)
                .Set("outside_controls", 2 * n)
                .Set("outside_controls_answer_unknown_fold", unknown)
                .Set("outside_controls_known", known)
                .Set("outside_controls_read_as_separation", outOk)
                .Set("inside_controls_read_as_penetration", inOk)
                .Set("worst_outside_overread_mm", RoundF(worstOut, 5))
                .SetObjects("failed_controls", fails)
                .Set("rule", "outside points (2.0 and 0.5 mm) must read no penetration and a gap no larger than "
                     + "their offset wherever the answer is known, the reader's nearest point lying ON a pad "
                     + "triangle at the distance it reports; a control whose segment from its face passes "
                     + "through another pad face (a fold, tested independently of the reader, per offset) has no "
                     + "known answer, is counted apart and may be at most 10% of the outside controls; the 0.5 mm "
                     + "inside point must read as penetration on >= 90% of the triangles")
                .Set("passed", ok), ok);
        }

        /// <summary>
        /// The winning pose on the WHOLE chains: nearest distance from every
        /// thumb-chain vertex to every partner-chain triangle, and the number
        /// of edges of either chain that pass through a triangle of the other
        /// (Moller-Trumbore on the segment) -- a true intersection count, not
        /// a vertex sign.
        /// </summary>
        private static JsonObj ChainCheck(Func<int, Vector3> W, List<int> thumbVerts,
                                          int[] tris, List<int> partnerTris,
                                          List<int> thumbTris, HashSet<int> partnerVerts,
                                          out int crossingCount)
        {
            var gap = float.MaxValue;
            foreach (var v in thumbVerts)
            {
                float d, s;
                Vector3 q;
                NearestOnTris(W(v), W, tris, partnerTris, out d, out s, out q);
                if (d < gap) gap = d;
            }
            Func<List<int>, List<KeyValuePair<int, int>>> edgesOf = list =>
            {
                var set = new HashSet<long>();
                var outE = new List<KeyValuePair<int, int>>();
                foreach (var k in list)
                    for (var e = 0; e < 3; e++)
                    {
                        var u = tris[k + e];
                        var w = tris[k + (e + 1) % 3];
                        var key = ((long)Math.Min(u, w) << 32) | (uint)Math.Max(u, w);
                        if (set.Add(key)) outE.Add(new KeyValuePair<int, int>(u, w));
                    }
                return outE;
            };
            var crossings = 0;
            foreach (var pair in new[]
            {
                new KeyValuePair<List<int>, List<int>>(thumbTris, partnerTris),
                new KeyValuePair<List<int>, List<int>>(partnerTris, thumbTris),
            })
            {
                foreach (var e in edgesOf(pair.Key))
                {
                    var p0 = W(e.Key);
                    var p1 = W(e.Value);
                    foreach (var k in pair.Value)
                    {
                        if (tris[k] == e.Key || tris[k] == e.Value || tris[k + 1] == e.Key
                            || tris[k + 1] == e.Value || tris[k + 2] == e.Key || tris[k + 2] == e.Value)
                            continue;
                        if (SegmentHitsTriangle(p0, p1, W(tris[k]), W(tris[k + 1]), W(tris[k + 2])))
                            crossings++;
                    }
                }
            }
            crossingCount = crossings;
            return new JsonObj()
                .Set("thumb_chain_to_partner_chain_mm", RoundF(gap * 1000f, 3))
                .Set("edge_triangle_crossings", crossings)
                .Set("thumb_chain_triangles", thumbTris.Count)
                .Set("partner_chain_triangles", partnerTris.Count);
        }

        //: THE PINCH SELECTION RULE (hand-plan-4). A refined start is ELIGIBLE
        //: when it ACHIEVES CONTACT (gap_mm <= contactMm) and passes the
        //: FRAME CHECK (both pad centroids <= frameMaxMm from their Distal
        //: heads). Eligible starts are ranked by (edge_triangle_crossings,
        //: penetration_mm, gap_mm), lexicographically, on the figures AS
        //: REPORTED (rounded to 1 um) so `factory.motion.handprobe.evaluate`
        //: re-derives the same order from the report; ties keep search
        //: order. A start with a negative crossing count was not checked and
        //: is never eligible. Empty: no start achieved contact in frame.
        //: `gaps[i]` is PadGap's array: [0] gap, [1] penetration, [2]/[3]
        //: the two pad-to-Distal-head distances, all mm.
        private static List<int> RankPinchStarts(IList<float[]> gaps, IList<int> crossings,
                                                 float contactMm, float frameMaxMm, float maxPenMm)
        {
            // a start past the penetration limit is not a pinch acceptance
            // could pass, so it is never ELIGIBLE: selecting it would reject
            // the hand while a passing alternative existed
            var eligible = new List<int>();
            for (var i = 0; i < gaps.Count && i < crossings.Count; i++)
            {
                var g = gaps[i];
                if (g == null || g.Length < 4 || crossings[i] < 0) continue;
                if (RoundF(g[0], 3) <= contactMm && RoundF(g[1], 3) <= maxPenMm
                    && RoundF(g[2], 3) <= frameMaxMm && RoundF(g[3], 3) <= frameMaxMm)
                    eligible.Add(i);
            }
            return eligible.OrderBy(i => crossings[i])
                           .ThenBy(i => RoundF(gaps[i][1], 3))
                           .ThenBy(i => RoundF(gaps[i][0], 3))
                           .ThenBy(i => i)
                           .ToList();
        }

        //: THE READER'S ANSWER MUST BE A POINT OF THE PAD at the distance it
        //: reports: `q` within 1 um of some pad triangle, and |ctl - q| = d.
        //: Without it a reader answering d = 0 passed every outside control
        //: (offline harness, 2026-09-27): nothing bounded d from below.
        private static bool ReaderConsistent(Vector3 ctl, float d, Vector3 q, Func<int, Vector3> W,
                                             int[] tris, List<int> list)
        {
            if (Mathf.Abs(Vector3.Distance(ctl, q) - d) > 1e-6f) return false;
            foreach (var k in list)
            {
                var c = ClosestOnTriangle(q, W(tris[k]), W(tris[k + 1]), W(tris[k + 2]));
                if ((c - q).sqrMagnitude < 1e-12f) return true;
            }
            return false;
        }

        private static bool SegmentHitsTriangle(Vector3 p0, Vector3 p1, Vector3 a,
                                                Vector3 b, Vector3 c)
        {
            var dir = p1 - p0;
            var e1 = b - a;
            var e2 = c - a;
            var h = Vector3.Cross(dir, e2);
            var det = Vector3.Dot(e1, h);
            if (Mathf.Abs(det) < 1e-14f) return false;
            var f = 1f / det;
            var s = p0 - a;
            var u = f * Vector3.Dot(s, h);
            if (u < 0f || u > 1f) return false;
            var q = Vector3.Cross(s, e1);
            var v = f * Vector3.Dot(dir, q);
            if (v < 0f || u + v > 1f) return false;
            var t = f * Vector3.Dot(e2, q);
            return t > 0f && t < 1f;
        }

        //: Ericson, Real-Time Collision Detection, 5.1.5.
        private static Vector3 ClosestOnTriangle(Vector3 p, Vector3 a,
                                                 Vector3 b, Vector3 c)
        {
            var ab = b - a;
            var ac = c - a;
            var ap = p - a;
            var d1 = Vector3.Dot(ab, ap);
            var d2 = Vector3.Dot(ac, ap);
            if (d1 <= 0f && d2 <= 0f) return a;
            var bp = p - b;
            var d3 = Vector3.Dot(ab, bp);
            var d4 = Vector3.Dot(ac, bp);
            if (d3 >= 0f && d4 <= d3) return b;
            var vc = d1 * d4 - d3 * d2;
            if (vc <= 0f && d1 >= 0f && d3 <= 0f)
                return a + ab * (d1 / (d1 - d3));
            var cp = p - c;
            var d5 = Vector3.Dot(ab, cp);
            var d6 = Vector3.Dot(ac, cp);
            if (d6 >= 0f && d5 <= d6) return c;
            var vb = d5 * d2 - d1 * d6;
            if (vb <= 0f && d2 >= 0f && d6 <= 0f)
                return a + ac * (d2 / (d2 - d6));
            var va = d3 * d6 - d5 * d4;
            if (va <= 0f && (d4 - d3) >= 0f && (d5 - d6) >= 0f)
                return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
            var denom = 1f / (va + vb + vc);
            return a + ab * (vb * denom) + ac * (vc * denom);
        }
