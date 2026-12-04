// AF Review -- elbow cameras derived from the POSED bones, with a line-of-sight check against the avatar's own surface.
// Bookmarks Elbow / Elbow crease / Elbow hinge / Elbow outer (L and R) are dynamic: each frame the hinge axis and the fold bisector
// come from the live UpperArm/LowerArm/Hand positions; the camera aims at the elbow joint. If the avatar's own surface (baked
// SkinnedMeshRenderer triangles: hand, torso, the other arm, ...) lies between the camera and the joint, the camera is backed out and swung
// until the line is clear. The SAME relative swing/back-out is applied to every candidate instance so views stay matched.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace AFReview
{
    public partial class AFReviewRig
    {
        class Occ { public Vector3[] v; public int[] t; public Bounds b; }
        readonly List<Occ> occ = new List<Occ>();
        float nextClear; public float swingYaw, swingPitch, swingMul = 1f; public bool camBlocked; public string camNote = "";
        const float OwnSurfaceR = 0.085f;    // hits this close to the elbow joint are its own limb, not an obstruction

        struct ElbowFrame { public Vector3 E, h, b, outward; public float bend; }

        ElbowFrame Frame(Inst n, string side)
        {
            var an = n.animator; bool left = side == "Left";
            var E = an.GetBoneTransform(left ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm).position;
            var S = an.GetBoneTransform(left ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm).position;
            var W = an.GetBoneTransform(left ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand).position;
            var u1 = (S - E).normalized; var u2 = (W - E).normalized;
            var f = new ElbowFrame { E = E, bend = 180f - Vector3.Angle(u1, u2) };
            f.outward = n.go.transform.TransformDirection(left ? n.outLocal : -n.outLocal);
            var h = Vector3.Cross(u1, u2); f.h = h.magnitude < 0.2f ? f.outward : h.normalized;         // straight arm: the lateral axis
            var away = E - an.GetBoneTransform(HumanBodyBones.Hips).position; away.y = 0f;
            if (Vector3.Dot(f.h, away) < 0f) f.h = -f.h;                                                // the camera side of the hinge is the one away from the body
            var b = u1 + u2; f.b = b.magnitude < 0.2f ? n.go.transform.forward : b.normalized;         // the open side of the fold (crease side)
            return f;
        }

        static Vector3 DynBase(ElbowFrame f, string kind)
        {
            switch (kind)
            {
                case "crease": return (f.b * 0.9f + f.h * 0.35f).normalized;      // down into the fold, a little from the outside
                case "outer": return (-f.b * 0.8f + f.h * 0.5f).normalized;       // at the point of the elbow
                default: return f.h;                                              // "hinge": along the flexion axis, looking at the bend in profile
            }
        }

        Vector3 Orbit(Vector3 d, float yawDeg, float pitchDeg)
        {
            d = Quaternion.AngleAxis(yawDeg, Vector3.up) * d;
            var right = Vector3.Cross(Vector3.up, d); if (right.sqrMagnitude < 1e-6f) right = Vector3.right; right.Normalize();
            return Quaternion.AngleAxis(pitchDeg, right) * d;
        }

        // ---- the avatar's own surface, baked at the current pose
        void BakeOcc(Inst n)
        {
            occ.Clear();
            foreach (var s in n.smrs)
            {
                if (s.sharedMesh == null || !s.gameObject.activeInHierarchy || s.sharedMesh.vertexCount < 500) continue;
                var m = new Mesh(); s.BakeMesh(m, true);
                var lv = m.vertices; var lw = s.transform.localToWorldMatrix; var wv = new Vector3[lv.Length];
                var bb = new Bounds();
                for (int i = 0; i < lv.Length; i++) { wv[i] = lw.MultiplyPoint3x4(lv[i]); if (i == 0) bb = new Bounds(wv[0], Vector3.zero); else bb.Encapsulate(wv[i]); }
                occ.Add(new Occ { v = wv, t = m.triangles, b = bb }); Destroy(m);
            }
        }

        bool Blocked(Vector3 from, Vector3 to, float own = OwnSurfaceR)
        {
            var d = to - from; float len = d.magnitude; d /= len; var ray = new Ray(from, d);
            foreach (var o in occ)
            {
                float bd; if (!o.b.IntersectRay(ray, out bd) && !o.b.Contains(from)) continue;
                var v = o.v; var t = o.t;
                for (int i = 0; i < t.Length; i += 3)
                {
                    Vector3 a = v[t[i]], e1 = v[t[i + 1]] - a, e2 = v[t[i + 2]] - a;
                    var p = Vector3.Cross(d, e2); float det = Vector3.Dot(e1, p); if (det > -1e-9f && det < 1e-9f) continue;
                    float inv = 1f / det; var tv = from - a; float u = Vector3.Dot(tv, p) * inv; if (u < 0f || u > 1f) continue;
                    var q = Vector3.Cross(tv, e1); float w = Vector3.Dot(d, q) * inv; if (w < 0f || u + w > 1f) continue;
                    float th = Vector3.Dot(e2, q) * inv;
                    if (th > 0.004f && th < len - own) return true;
                }
            }
            return false;
        }

        static readonly float[] Muls = { 1f, 1.35f, 1.8f };
        static readonly float[] Pitches = { 0f, 30f, -30f, 60f, -60f };

        // ---- a dynamic bookmark resolved for ONE candidate from its own posed bones: where to look, from which direction, how far
        struct DynFrame { public Vector3 target, dir; public float dist, own; }
        [NonSerialized] float[] palmSign = { 1f, 1f };

        static Transform HandBone(Inst n, string side, string slot) { return n.animator.GetBoneTransform((HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), side + slot)); }

        // palm geometry from the hand's own bones: knuckle row, palm axis, extent to the fingertips
        void HandGeom(Inst n, string side, out Vector3 C, out Vector3 raw, out Vector3 u, out Vector3 mcp, out float ext, out Vector3 distalMean, out Vector3 little)
        {
            Vector3 H = HandBone(n, side, "Hand").position, ip = HandBone(n, side, "IndexProximal").position, mp = HandBone(n, side, "MiddleProximal").position,
                    rp = HandBone(n, side, "RingProximal").position, lp = HandBone(n, side, "LittleProximal").position;
            C = 0.5f * (H + 0.25f * (ip + mp + rp + lp)); mcp = mp; little = lp;
            raw = Vector3.Cross(ip - lp, mp - H).normalized; u = (lp - ip).normalized;
            distalMean = Vector3.zero;
            foreach (var slot in new[] { "IndexDistal", "MiddleDistal", "RingDistal", "LittleDistal" }) distalMean += 0.25f * HandBone(n, side, slot).position;
            // extent = the Middle finger's chain LENGTH (constant in every pose: bones are rigid), so a closed fist and an open hand are framed alike
            ext = (mp - H).magnitude + (HandBone(n, side, "MiddleIntermediate").position - mp).magnitude + (HandBone(n, side, "MiddleDistal").position - HandBone(n, side, "MiddleIntermediate").position).magnitude + 0.03f;
        }

        // the palm side is whichever way the fingertips curl in a FIST: calibrated once on the primary (same skeleton for every candidate)
        void CalibratePalm()
        {
            var m = (float[])restM.Clone(); ApplyGesture(m, "Left", 1, 1f); ApplyGesture(m, "Right", 1, 1f); Apply(m);
            for (int i = 0; i < 2; i++)
            {
                Vector3 C, raw, u, mcp, dm, lit; float ext; HandGeom(insts[0], i == 0 ? "Left" : "Right", out C, out raw, out u, out mcp, out ext, out dm, out lit);
                palmSign[i] = Vector3.Dot(raw, dm - C) >= 0f ? 1f : -1f;
            }
            Apply(restM);
        }

        DynFrame DynGet(Inst n, CamDef c)
        {
            if (c.dyn.StartsWith("hand-"))
            {
                Vector3 C, raw, u, mcp, dm, lit; float ext; HandGeom(n, c.side, out C, out raw, out u, out mcp, out ext, out dm, out lit);
                raw *= palmSign[c.side == "Left" ? 0 : 1];
                switch (c.dyn)
                {
                    case "hand-palm": return new DynFrame { target = C, dir = raw, dist = ext * 2.3f, own = 0.05f };
                    case "hand-dorsal": return new DynFrame { target = C, dir = -raw, dist = ext * 2.3f, own = 0.05f };
                    case "hand-ulnar": return new DynFrame { target = Vector3.Lerp(C, lit, 0.6f), dir = (u * 0.9f + raw * 0.35f).normalized, dist = ext * 2.1f, own = 0.05f };       // across the palm edge at the Little pad / hypothenar
                    default: return new DynFrame { target = mcp, dir = (-u * 0.9f - raw * 0.2f).normalized, dist = ext * 2.0f, own = 0.05f };                                         // hand-knuckle: profile of the Middle knuckle
                }
            }
            if (c.dyn.StartsWith("face-"))
            {
                Vector3 ft, fd; float fdist; if (!FaceFrame(n, c.dyn.Substring(5), out ft, out fd, out fdist)) { ft = n.animator.GetBoneTransform(HumanBodyBones.Head).position; fd = n.go.transform.forward; fdist = 0.5f; }
                return new DynFrame { target = ft, dir = fd, dist = fdist, own = 0.06f };
            }
            var f = Frame(n, c.side);
            return new DynFrame { target = f.E, dir = DynBase(f, c.dyn), dist = c.dist, own = OwnSurfaceR };
        }

        // shared clearance for the current bookmark, solved on the first visible instance, applied to all
        void UpdateClearance(bool force)
        {
            if (cams.Count == 0 || insts.Count == 0 || camIndex < 0 || camIndex >= cams.Count) return;      // state not valid yet: refuse to index (NormalizeSelections / the lifecycle repair it)
            var c = cams[camIndex];
            if (c.dyn == null) { swingYaw = swingPitch = 0f; swingMul = 1f; camBlocked = false; camNote = ""; return; }
            if (!force && Time.unscaledTime < nextClear) return;
            nextClear = Time.unscaledTime + 0.15f;
            var F = insts.FirstOrDefault(i => i.visible) ?? insts[0];
            var f = DynGet(F, c); var d0 = Orbit(f.dir, yaw, pitch); float dist = f.dist * zoom; string what = c.dyn.StartsWith("hand-") ? "the hand" : c.dyn.StartsWith("face-") ? "the face" : "the elbow";
            BakeOcc(F);
            Func<float, float, float, bool> clear = (sy, sp, mul) => !Blocked(f.target + Orbit(d0, sy, sp) * dist * mul, f.target, f.own);
            if (clear(0, 0, 1f)) { swingYaw = swingPitch = 0f; swingMul = 1f; camBlocked = false; camNote = "line of sight to " + what + " clear at the bookmark direction"; return; }
            if ((swingYaw != 0f || swingPitch != 0f || swingMul != 1f) && clear(swingYaw, swingPitch, swingMul)) { camBlocked = false; return; }
            foreach (var mul in Muls)
                foreach (var sp in Pitches)
                    for (int k = 0; k <= 18; k++)
                        foreach (var sgn in k == 0 ? new[] { 1f } : new[] { 1f, -1f })
                        {
                            float sy = k * 10f * sgn;
                            if (clear(sy, sp, mul))
                            {
                                swingYaw = sy; swingPitch = sp; swingMul = mul; camBlocked = false;
                                camNote = "bookmark direction was BLOCKED by the avatar's own surface; swung " + sy.ToString("0") + " deg yaw, " + sp.ToString("0") + " deg pitch, backed out x" + mul.ToString("0.00") + " (same relative camera on every candidate)";
                                return;
                            }
                        }
            swingYaw = swingPitch = 0f; swingMul = 1f; camBlocked = true; camNote = "NO clear direction found within +-180 yaw / +-60 pitch / x1.8: " + what + " is enclosed at this pose";
        }

        void PlaceDynCamera(Inst n, CamDef c, bool snap)
        {
            var f = DynGet(n, c);
            var d = Orbit(Orbit(f.dir, yaw, pitch), swingYaw, swingPitch);
            var pos = f.target + d * f.dist * zoom * swingMul;
            if (snap || !n.camInit) { n.camPos = pos; n.camLook = f.target; n.camInit = true; }
            else { float k = 1f - Mathf.Exp(-9f * Time.unscaledDeltaTime); n.camPos = Vector3.Lerp(n.camPos, pos, k); n.camLook = Vector3.Lerp(n.camLook, f.target, k); }
            n.cam.transform.position = n.camPos; n.cam.transform.LookAt(n.camLook); n.cam.fieldOfView = 32f;
        }
    }
}
