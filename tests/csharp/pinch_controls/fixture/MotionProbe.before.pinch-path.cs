// FROZEN pinch-path members of MotionProbe.cs BEFORE the scale-safe Unit fix,
// source sha256=8bbedd62b57e2921abb5feaa7f07d56c5202fabee5f0634191bb97882edac215. Kept to prove the old reader fails.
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

        private static Vector3 FaceNormal(int k, Func<int, Vector3> W, int[] tris)
        {
            var a = W(tris[k]);
            return Vector3.Cross(W(tris[k + 1]) - a, W(tris[k + 2]) - a).normalized;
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
            if (zero == 1)
            {
                var e = Enumerable.Range(0, 3).Where(i => bary[i] >= eps).Select(i => ids[i]).ToArray();
                foreach (var t in list)
                {
                    var tv = new[] { tris[t], tris[t + 1], tris[t + 2] };
                    if (tv.Contains(e[0]) && tv.Contains(e[1])) n += FaceNormal(t, W, tris);
                }
            }
            else
            {
                var vtx = ids[Array.IndexOf(bary, bary.Max())];
                var pv = W(vtx);
                foreach (var t in list)
                {
                    var tv = new[] { tris[t], tris[t + 1], tris[t + 2] };
                    var at = Array.IndexOf(tv, vtx);
                    if (at < 0) continue;
                    var e1 = W(tv[(at + 1) % 3]) - pv;
                    var e2 = W(tv[(at + 2) % 3]) - pv;
                    n += Vector3.Angle(e1, e2) * FaceNormal(t, W, tris);
                }
            }
            return n.sqrMagnitude > 1e-24f ? n.normalized : FaceNormal(k, W, tris);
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
            int n = 0, outOk = 0, inOk = 0;
            var worstOut = 0f;
            for (var t = 0; t < partner.Count; t += step)
            {
                var k = partner[t];
                var a = W(tris[k]);
                var b = W(tris[k + 1]);
                var c = W(tris[k + 2]);
                var nrm = Vector3.Cross(b - a, c - a);
                if (nrm.sqrMagnitude < 1e-18f) continue;
                nrm.Normalize();
                var cen = (a + b + c) / 3f;
                n++;
                var good = true;
                foreach (var off in new[] { 0.002f, 0.0005f })
                {
                    float d, s;
                    Vector3 q;
                    NearestOnTris(cen + nrm * off, W, tris, partner, out d, out s, out q);
                    worstOut = Math.Max(worstOut, (d - off) * 1000f);
                    if (!(d <= off + 1e-5f && s >= 0f)) good = false;
                }
                if (good) outOk++;
                {
                    float d, s;
                    Vector3 q;
                    NearestOnTris(cen - nrm * 0.0005f, W, tris, partner, out d, out s, out q);
                    if (s < 0f && d <= 0.0005f + 1e-5f) inOk++;
                }
            }
            var ok = n > 0 && outOk == n && inOk >= (int)Math.Ceiling(0.9 * n);
            return new KeyValuePair<JsonObj, bool>(new JsonObj()
                .Set("triangles_tested", n)
                .Set("outside_controls_read_as_separation", outOk)
                .Set("inside_controls_read_as_penetration", inOk)
                .Set("worst_outside_overread_mm", RoundF(worstOut, 5))
                .Set("rule", "outside points (2.0 and 0.5 mm) must read no penetration and a gap no larger than "
                     + "their offset on every triangle; the 0.5 mm inside point must read as penetration on "
                     + ">= 90% (a thin pad can put another face nearer)")
                .Set("passed", ok), ok);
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
