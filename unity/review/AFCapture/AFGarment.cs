// Avatar-agnostic garment-in-motion capture: the exact prefab through standing / crouching / sitting / back to standing, the real FX correctives driven as the avatar would run them, and per-piece
// measurements of what each pose does to a garment piece (edge stretch, width, flipped faces, how much of it sits inside another piece).
//
//   Unity.exe -projectPath P -executeMethod AFGarment.Run -afCaptureOut DIR -afPrefab Assets/...prefab [-afFxController Assets/...controller] [-afToggleOff Toggle_x_off,...] [-afPoses rest,zero,crouch,sit]
//             [-afPieceToggle Toggle_banner_off] [-afHostToggle Toggle_trousers_off] [-afPieceMaterial panel] [-afFrames 12] [-afNoImages 1]
//             [-afCorrMode driven|none|host_only|banner_only] [-afDump DIR] [-afBoneDump FILE.json] [-afFocus TransformName[,TransformName]] [-afFocusHalf 0.28]
// -afCorrMode separates WHAT PRODUCES a deformation: `none` = the posed surface by skinning alone (every Corr* shape at 0); `driven` = the real FX controller's output at the pose's measured contact proximity (the
// default); `host_only` = only the host's correctives (Corr_*, not CorrB_*); `banner_only` = only CorrB_*.  The controller's weights are never hand-set: a weight that reads 100 is what the controller returns for that
// pose's contact proximity, and the row records the proximity it came from.  -afDump writes the world-space vertices of the garment mesh per pose and mode (+ triangles, masks, the body) for offline analysis.
// -afFocus renders, for every pose, extra close views (front, back, side, half-width 0.28 m) centred on each named transform (e.g. Tail1: where the tail leaves the trousers, Hips, LeftUpperLeg).
// -afBoneDump writes, per pose, the world matrix of every bone of the garment renderer (names + 16 floats each, Unity world, column-major as Matrix4x4 prints) as the Unity pose solver left it: the poses a host-side
// construction (banner keys, correctives) must be built against are the poses the avatar is evaluated in, not an offline approximation of them.
//
// PIECE OWNERSHIP is read from the mesh, never from vertex numbers: a piece is the set of vertices its own Toggle_<name>_off blend shape moves.  -afPieceToggle names the piece under test, -afHostToggle the
// piece it hangs on; -afPieceMaterial restricts the piece to the vertices of the submesh whose material name contains that text (the cloth part of a cloth-plus-ornament piece).
// Poses: rest = the prefab's own bind pose; zero = leg and spine muscles at the humanoid zero with arms as in rest (how a played idle clip reads, an approximation of the client's standing pose);
// crouch / sit / deep_crouch = measured hip and knee angles solved through AFLegs.SolveMuscle.  Output: DIR/<pose>_{front,side,back,threeq,close_front,close_side}.png, DIR/garment.json, DIR/seq/NNN.png (the transition).
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using VRC.SDK3.Dynamics.Contact.Components;

public static class AFGarment
{
    public static void Run()
    {
        var outDir = AFCapture.Arg("-afCaptureOut", "afgarment");
        Directory.CreateDirectory(outDir);
        var log = new Dictionary<string, object>();
        log["capture_tools_loaded"] = AFCapture.ToolIdentity();                                  // the installed bytes this job started with (tool binding, 2026-11-07)
        log["compiled_tools"] = AFCapture.CompiledTools();                                         // and the code that runs was compiled from them (2026-11-08)
        int code = 0;
        rolled = null;
        try { AFCapture.RequireCompiled(); Inner(outDir, log); }
        catch (Exception e) { File.WriteAllText(Path.Combine(outDir, "ERROR.txt"), e.ToString()); code = 1; }
        File.WriteAllText(Path.Combine(outDir, "garment.json"), AFCapture.MiniJson(log));
        // the Editor closing after this is the job ENDING on purpose.  DONE.json says whether it finished or failed; an ABSENT DONE.json means completion is UNCONFIRMED (not that it crashed): tools/runtime_probe/unity_job.py reads the exit status and the log to say why
        AFCapture.WriteDone(outDir, code);
        EditorApplication.Exit(code);
    }

    class Piece { public string name; public bool[] mask; public List<(int, int)> edges; public List<int[]> tris; public List<(int, int)> pairs; }

    static bool[] ToggleMask(Mesh mesh, string shape)
    {
        int bi = mesh.GetBlendShapeIndex(shape);
        if (bi < 0) throw new Exception("no blend shape " + shape);
        int n = mesh.vertexCount, f = mesh.GetBlendShapeFrameCount(bi) - 1;
        var dv = new Vector3[n]; var dn = new Vector3[n]; var dt = new Vector3[n];
        mesh.GetBlendShapeFrameVertices(bi, f, dv, dn, dt);
        var m = new bool[n];
        for (int i = 0; i < n; i++) m[i] = dv[i].sqrMagnitude > 1e-12f;
        return m;
    }

    static Piece MakePiece(string name, bool[] mask, Mesh mesh)
    {
        var p = new Piece { name = name, mask = mask, edges = new List<(int, int)>(), tris = new List<int[]>(), pairs = new List<(int, int)>() };
        var seen = new HashSet<long>(); var owner = new Dictionary<long, int>();
        for (int s = 0; s < mesh.subMeshCount; s++)
        {
            var t = mesh.GetTriangles(s);
            for (int i = 0; i < t.Length; i += 3)
            {
                int a = t[i], b = t[i + 1], c = t[i + 2];
                if (!(mask[a] && mask[b] && mask[c])) continue;
                int ti = p.tris.Count; p.tris.Add(new[] { a, b, c });
                foreach (var e in new[] { (a, b), (b, c), (c, a) })
                {
                    long key = e.Item1 < e.Item2 ? ((long)e.Item1 << 32) | (uint)e.Item2 : ((long)e.Item2 << 32) | (uint)e.Item1;
                    if (seen.Add(key)) p.edges.Add(e);
                    if (owner.TryGetValue(key, out int other)) p.pairs.Add((other, ti)); else owner[key] = ti;
                }
            }
        }
        return p;
    }

    // DIAGNOSTIC, in memory only (the scene is never saved, no asset is written): roll each thigh about its own axis (hip -> knee) by deg, positive outward on both sides, then rebuild the Humanoid Avatar.
    //   rig_and_bind  the thigh BONE is rolled in the scene with its children held where they are and the skin bind poses recomputed, so the mesh does not move; the Avatar's reference skeleton then follows the
    //                 rolled bones, as it equals the bind on this import (AFLegTrace: 0 degrees on every leg bone).  This is what a bone roll in Blender, re-exported and re-imported, would give.
    //   reference     only the Avatar's reference thigh is rolled (AFLegTrace's thigh_roll); the scene and the skin are untouched, so the reference no longer equals the bind.
    // Logs the rest leg muscles before and after, and the largest movement of any skinned vertex at bind (must be ~0: appearance preserved).
    // the rolled local transforms of a rig_and_bind run (thighs and their non-Humanoid children, e.g. the corrective contact helpers).  Animator.Rebind() restores the Animator's cached un-rolled locals (measured
    // 2026-11-07), so every Rebind in this tool is followed by ReapplyRolled(); the Humanoid bones are re-posed by SetHumanPose anyway, the helpers are not.
    static Dictionary<Transform, (Vector3, Quaternion)> rolled;
    static void ReapplyRolled() { if (rolled == null) return; foreach (var kv in rolled) { kv.Key.localPosition = kv.Value.Item1; kv.Key.localRotation = kv.Value.Item2; } }

    static void ThighRoll(GameObject go, Animator anim, float deg, string mode, Dictionary<string, object> log)
    {
        if (mode != "rig_and_bind" && mode != "reference") throw new Exception("-afRollMode must be rig_and_bind or reference");
        PrefabUtility.UnpackPrefabInstance(go, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);
        var smrs = go.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        Func<List<Vector3[]>> bake = () => smrs.Select(s => { Vector3[] n; return World(s, out n); }).ToList();
        var before = bake();
        var origMesh = smrs.Select(s => s.sharedMesh).ToArray(); var origWorld = smrs.Select(s => s.bones.Select(b => b.localToWorldMatrix).ToArray()).ToArray();
        {   // control: the same rest round trip (read the pose, write it back) through the ORIGINAL imported Avatar, which every baseline capture uses; the scene is restored afterwards and checked
            var allT = go.GetComponentsInChildren<Transform>(true); var keep = allT.ToDictionary(x => x, x => (x.localPosition, x.localRotation, x.localScale));
            var h0 = new HumanPoseHandler(anim.avatar, go.transform); var hp0 = new HumanPose(); h0.GetHumanPose(ref hp0); h0.SetHumanPose(ref hp0);
            var rtBones = new Dictionary<string, object>();
            foreach (var kv in keep) { var x = kv.Key; float dd = Quaternion.Angle(x.localRotation, kv.Value.Item2), dm = (x.localPosition - kv.Value.Item1).magnitude * 1000f; if (dd > 0.05f || dm > 0.05f) rtBones[x.name] = new Dictionary<string, object> { { "local_deg", dd }, { "local_mm", dm } }; }
            log["rest_round_trip_original_avatar_bones"] = rtBones;
            var rt = bake(); float w0 = 0f; for (int s = 0; s < before.Count; s++) for (int i = 0; i < before[s].Length; i++) w0 = Mathf.Max(w0, (before[s][i] - rt[s][i]).magnitude);
            foreach (var kv in keep) { kv.Key.localPosition = kv.Value.Item1; kv.Key.localRotation = kv.Value.Item2; kv.Key.localScale = kv.Value.Item3; }
            var back = bake(); float wb = 0f; for (int s = 0; s < before.Count; s++) for (int i = 0; i < before[s].Length; i++) wb = Mathf.Max(wb, (before[s][i] - back[s][i]).magnitude);
            log["rest_round_trip_original_avatar_mm"] = new Dictionary<string, object> { { "moved", w0 * 1000f }, { "after_restore", wb * 1000f } };
            if (wb > 0.0005f) throw new Exception("the original-Avatar control could not restore the scene (" + (wb * 1000f).ToString("0.000") + " mm)");
        }
        var hd = anim.avatar.humanDescription;
        var names = HumanTrait.MuscleName;
        Func<Avatar, Dictionary<string, object>> legRest = av => { var h = new HumanPoseHandler(av, go.transform); var r = new HumanPose(); h.GetHumanPose(ref r); var o = new Dictionary<string, object>(); for (int k = 0; k < names.Length; k++) if (names[k].Contains("Leg") || names[k].Contains("Foot")) o[names[k]] = r.muscles[k]; return o; };
        var restBefore = legRest(anim.avatar);
        var all = go.GetComponentsInChildren<Transform>(true);
        Func<string, Transform> T = n => all.First(x => x.name == n);
        var boneOf = hd.human.ToDictionary(b => b.humanName, b => b.boneName);
        var sk = hd.skeleton.ToList();
        var changed = new HashSet<string>();
        // diagnostics (2026-11-07): is each leg bone AT its bind pose now (bone.localToWorld * bindpose == renderer.localToWorld)?  A bone away from bind makes a recomputed bindpose move the skin.
        var bindGap = new Dictionary<string, object>();
        foreach (var s in smrs) { var bp0 = s.sharedMesh.bindposes; for (int b = 0; b < s.bones.Length; b++) { var bn = s.bones[b]; if (bn == null || !(bn.name.Contains("Leg") || bn.name.Contains("leg") || bn.name.Contains("Thigh") || bn.name.Contains("thigh") || bn.name.Contains("Knee") || bn.name.Contains("Shin") || bn.name.Contains("Calf"))) continue;
            var d = bn.localToWorldMatrix * bp0[b] * s.transform.worldToLocalMatrix; float g = 0f; foreach (var p in new[] { Vector3.zero, Vector3.up, Vector3.right, Vector3.forward }) g = Mathf.Max(g, (d.MultiplyPoint3x4(bn.position + p * 0.3f) - (bn.position + p * 0.3f)).magnitude);
            bindGap[s.name + "/" + bn.name] = g * 1000f; } }
        log["thigh_roll_bind_gap_mm"] = bindGap;
        foreach (var side in new[] { "Left", "Right" })
        {
            var up = T(boneOf[side + "UpperLeg"]); var lo = T(boneOf[side + "LowerLeg"]);
            var world = Quaternion.AngleAxis(side == "Left" ? deg : -deg, (lo.position - up.position).normalized);
            if (mode == "reference")
            {
                int iu = sk.FindIndex(s => s.name == up.name); var e = sk[iu];
                e.rotation = Quaternion.Inverse(up.parent.rotation) * world * up.rotation; sk[iu] = e; changed.Add(up.name);
                continue;
            }
            var kids = Enumerable.Range(0, up.childCount).Select(i => up.GetChild(i)).Select(c => (c, c.position, c.rotation)).ToList();
            up.rotation = world * up.rotation;
            foreach (var k in kids) { k.c.position = k.position; k.c.rotation = k.rotation; changed.Add(k.c.name); }
            changed.Add(up.name);
        }
        if (mode == "rig_and_bind")
        {
            foreach (var s in smrs)
            {
                var bp = s.sharedMesh.bindposes; bool any = false;
                for (int b = 0; b < s.bones.Length; b++) if (s.bones[b] != null && changed.Contains(s.bones[b].name)) { bp[b] = s.bones[b].worldToLocalMatrix * s.transform.localToWorldMatrix; any = true; }
                if (any) { var m = UnityEngine.Object.Instantiate(s.sharedMesh); m.bindposes = bp; s.sharedMesh = m; }   // an in-memory mesh copy: the imported asset is not touched
            }
            for (int i = 0; i < sk.Count; i++) if (changed.Contains(sk[i].name)) { var e = sk[i]; var tr = T(e.name); e.position = tr.localPosition; e.rotation = tr.localRotation; sk[i] = e; }
        }
        hd.skeleton = sk.ToArray();
        var mid = bake(); var perSmr = new Dictionary<string, object>();
        for (int s = 0; s < before.Count; s++) { float w = 0f; int wi = -1; for (int i = 0; i < before[s].Length; i++) { float m = (before[s][i] - mid[s][i]).magnitude; if (m > w) { w = m; wi = i; } } perSmr[smrs[s].name] = new Dictionary<string, object> { { "max_mm", w * 1000f }, { "vertex", wi } }; }
        log["thigh_roll_move_before_avatar_rebuild"] = perSmr;
        var trBefore = all.ToDictionary(x => x, x => (x.position, x.rotation));
        var av = AvatarBuilder.BuildHumanAvatar(go, hd);
        Func<string, Dictionary<string, object>> moved = stage => { var o = new Dictionary<string, object>(); foreach (var x in all) { var p = trBefore[x]; float dm = (x.position - p.Item1).magnitude * 1000f, da = Quaternion.Angle(x.rotation, p.Item2); if (dm > 0.01f || da > 0.01f) o[x.name + "#" + x.GetInstanceID()] = new Dictionary<string, object> { { "mm", dm }, { "deg", da } }; } return o; };
        log["thigh_roll_transforms_moved_by_build"] = moved("build");
        var rolledLocal = changed.Select(n => T(n)).ToDictionary(x => x, x => (x.localPosition, x.localRotation));
        anim.avatar = av; anim.Rebind();
        log["thigh_roll_transforms_moved_by_build_and_rebind"] = moved("rebind");
        // 2026-11-07, measured: Rebind() restores the Animator's cached default locals for the thighs and their helper children, undoing the roll while the recomputed bindposes expect it (17.5 mm at 7 degrees).
        // The rolled locals recorded above are put back; the bind-mesh guard below still decides whether appearance is preserved.
        if (mode == "rig_and_bind") { rolled = rolledLocal; ReapplyRolled(); }
        log["thigh_roll_transforms_moved_after_reapply"] = moved("reapply");
        // an independent reading of the skin: linear blend skinning computed here from the renderer's own bones, bindposes and weights (blend shapes excluded), against the same computation on the original asset before the roll
        Func<SkinnedMeshRenderer, Mesh, Matrix4x4[], Vector3[]> lbs = (s, mesh, bones) => { var v = mesh.vertices; var bw = mesh.boneWeights; var bp = mesh.bindposes; var o = new Vector3[v.Length];
            var M = new Matrix4x4[bp.Length]; for (int b = 0; b < bp.Length; b++) M[b] = bones[b] * bp[b];
            for (int i = 0; i < v.Length; i++) { var w = bw[i]; o[i] = M[w.boneIndex0].MultiplyPoint3x4(v[i]) * w.weight0 + M[w.boneIndex1].MultiplyPoint3x4(v[i]) * w.weight1 + M[w.boneIndex2].MultiplyPoint3x4(v[i]) * w.weight2 + M[w.boneIndex3].MultiplyPoint3x4(v[i]) * w.weight3; } return o; };
        Func<float> lbsNow = () => { float w = 0f; for (int s = 0; s < smrs.Length; s++) { var r = smrs[s]; var a1 = lbs(r, origMesh[s], origWorld[s]); var a2 = lbs(r, r.sharedMesh, r.bones.Select(x => x.localToWorldMatrix).ToArray());
            for (int i = 0; i < a1.Length; i++) w = Mathf.Max(w, (a1[i] - a2[i]).magnitude); } return w; };
        Func<float> bakeWorst = () => { var a = bake(); float w = 0f; for (int s = 0; s < before.Count; s++) for (int i = 0; i < before[s].Length; i++) w = Mathf.Max(w, (before[s][i] - a[s][i]).magnitude); return w; };
        if (av == null || !av.isValid || !av.isHuman) throw new Exception("the rolled Avatar is not a valid Humanoid");
        // APPEARANCE AT BIND, the guard: the rolled skeleton with its recomputed bindposes, skinned independently, against the original asset before the roll.  Unity's BakeMesh is recorded beside it: after Rebind it was
        // measured to return stale skinning in this batch Editor (17.5 mm where the independent reading and the pre-rebuild bake read 0.0004 mm), so it is data here, not the guard.
        float lbsBind = lbsNow(), bakeBind = bakeWorst();
        var restAfter = legRest(av);                                                                                                       // read from the rolled scene, before anything re-poses it
        // the Humanoid rest round trip (read the pose, write it back), the path every capture takes; compare with the original-Avatar control above.  The scene is restored afterwards and re-checked.
        var keep2 = all.ToDictionary(x => x, x => (x.localPosition, x.localRotation, x.localScale));
        { var h2 = new HumanPoseHandler(av, go.transform); var hp = new HumanPose(); h2.GetHumanPose(ref hp); h2.SetHumanPose(ref hp); }
        float rtLbs = lbsNow(), rtBake = bakeWorst();
        foreach (var kv in keep2) { kv.Key.localPosition = kv.Value.Item1; kv.Key.localRotation = kv.Value.Item2; kv.Key.localScale = kv.Value.Item3; }
        float lbsRestored = lbsNow();
        float worst = Mathf.Max(lbsBind, lbsRestored);
        log["thigh_roll"] = new Dictionary<string, object> { { "degrees_outward", deg }, { "mode", mode }, { "in_memory_only", true }, { "bind_max_vertex_move_mm", worst * 1000f },
            { "bind_move_unity_bakemesh_mm", bakeBind * 1000f }, { "rest_round_trip_rolled_avatar_mm", new Dictionary<string, object> { { "independent", rtLbs * 1000f }, { "bake", rtBake * 1000f } } },
            { "rest_leg_muscles_before", restBefore }, { "rest_leg_muscles_after", restAfter },
            { "scope", "DIAGNOSTIC: an in-memory Avatar and skin, nothing saved; the Blender export and the Unity import of such a rig are not exercised" } };
        if (worst > 0.0005f) throw new Exception("the roll moved the bind mesh by " + (worst * 1000f).ToString("0.000") + " mm: appearance is not preserved");
    }

    static Vector3[] World(SkinnedMeshRenderer smr, out Vector3[] normals)
    {
        var m = new Mesh(); smr.BakeMesh(m);
        var v = m.vertices; var n = m.normals;
        for (int i = 0; i < v.Length; i++) { v[i] = smr.transform.TransformPoint(v[i]); n[i] = smr.transform.TransformDirection(n[i]); }
        UnityEngine.Object.DestroyImmediate(m);
        normals = n;
        return v;
    }

    static double Pct(List<float> s, double q) { if (s.Count == 0) return 0; s.Sort(); return s[Math.Min(s.Count - 1, (int)(q * (s.Count - 1)))]; }

    static Vector3[] BodyV, BodyN;

    static Dictionary<string, object> Measure(Piece piece, Piece host, Vector3[] V, Vector3[] N, Vector3[] R, Vector3[] RN, Vector3 axis)
    {
        var d = new Dictionary<string, object>();
        var ratios = new List<float>();
        foreach (var e in piece.edges)
        {
            float l0 = Vector3.Distance(R[e.Item1], R[e.Item2]); if (l0 < 1e-6f) continue;
            ratios.Add(Vector3.Distance(V[e.Item1], V[e.Item2]) / l0);
        }
        d["edge_stretch_p50"] = Pct(ratios, 0.5); d["edge_stretch_p99"] = Pct(ratios, 0.99); d["edge_stretch_max"] = ratios.Count > 0 ? ratios.Max() : 0;
        d["edges_over_1_5x"] = ratios.Count(r => r > 1.5f); d["edges_over_2x"] = ratios.Count(r => r > 2f); d["edges_total"] = ratios.Count;
        // FOLD-OVER: two adjacent triangles whose normals agreed at rest and now oppose each other.  (Comparing a triangle's normal with its own rest normal in world space is wrong: any rigid rotation past 90 degrees reads as flipped.)
        Func<Vector3[], int, Vector3> nrm = (A, t) => Vector3.Cross(A[piece.tris[t][1]] - A[piece.tris[t][0]], A[piece.tris[t][2]] - A[piece.tris[t][0]]);
        int flipped = 0;
        foreach (var pr in piece.pairs)
            if (Vector3.Dot(nrm(R, pr.Item1), nrm(R, pr.Item2)) > 0 && Vector3.Dot(nrm(V, pr.Item1), nrm(V, pr.Item2)) < 0) flipped++;
        d["fold_overs"] = flipped; d["adjacent_pairs"] = piece.pairs.Count; d["triangles_total"] = piece.tris.Count;
        var idx = Enumerable.Range(0, V.Length).Where(i => piece.mask[i]).ToList();
        if (idx.Count > 0)
        {
            var byY = idx.OrderBy(i => R[i].y).ToList(); int dec = Math.Max(1, idx.Count / 10);
            Func<IEnumerable<int>, Vector3[], float> width = (s, A) => { var l = s.Select(i => Vector3.Dot(A[i], axis)).ToList(); return l.Max() - l.Min(); };
            d["width_bottom_decile_m"] = width(byY.Take(dec), V); d["width_bottom_decile_rest_m"] = width(byY.Take(dec), R);
            d["width_top_decile_m"] = width(byY.Skip(idx.Count - dec), V); d["width_top_decile_rest_m"] = width(byY.Skip(idx.Count - dec), R);
            var bmin = new Vector3(float.MaxValue, float.MaxValue, float.MaxValue); var bmax = -bmin;
            foreach (var i in idx) { bmin = Vector3.Min(bmin, V[i]); bmax = Vector3.Max(bmax, V[i]); }
            d["bbox_diag_m"] = (bmax - bmin).magnitude;
            if (BodyV != null)                                           // INSIDE THE BODY: a hidden piece must be where the body mesh hides it (behind the nearest body surface point's normal)
            {
                int ins = 0;
                foreach (var i in idx) { float bd = float.MaxValue; int bj = 0; for (int j = 0; j < BodyV.Length; j++) { float q = (V[i] - BodyV[j]).sqrMagnitude; if (q < bd) { bd = q; bj = j; } } if (Vector3.Dot(V[i] - BodyV[bj], BodyN[bj]) < 0) ins++; }
                d["inside_body_fraction"] = (double)ins / idx.Count;
            }                    // a HIDDEN piece is collapsed to a point: its size is ~0 in every pose
            float cy = 0; foreach (var i in idx) cy += V[i].y; d["centroid_y_m"] = cy / idx.Count;
            float cr = 0; foreach (var i in idx) cr += R[i].y; d["centroid_y_rest_m"] = cr / idx.Count;
            // how much of the piece sits INSIDE the host: signed distance of each piece vertex to the nearest host vertex along that host vertex's normal (negative = behind the host surface)
            var hi = Enumerable.Range(0, V.Length).Where(i => host.mask[i]).ToArray();
            Func<Vector3[], Vector3[], double[]> buried = (A, AN) =>
            {
                int inside = 0; var sd = new List<float>();
                foreach (var i in idx)
                {
                    float best = float.MaxValue; int bj = -1;
                    foreach (var j in hi) { float q = (A[i] - A[j]).sqrMagnitude; if (q < best) { best = q; bj = j; } }
                    float s = Vector3.Dot(A[i] - A[bj], AN[bj]); sd.Add(s); if (s < 0) inside++;
                }
                return new[] { (double)inside / idx.Count, Pct(sd, 0.5), Pct(sd, 0.05) };
            };
            var bp = buried(V, N); var br = buried(R, RN);
            d["behind_host_fraction"] = bp[0]; d["behind_host_median_signed_m"] = bp[1]; d["behind_host_p05_signed_m"] = bp[2];
            d["behind_host_fraction_rest"] = br[0]; d["behind_host_median_signed_rest_m"] = br[1];
        }
        return d;
    }

    // -afCorrScale Corr_Hip=1.5,Corr_Knee=1.0: a HYPOTHESIS TEST (what would a stronger or weaker corrective do?) on the driven weights; the recorded driven weights are the controller's, unscaled
    static float CorrScale(string key)
    {
        foreach (var part in AFCapture.Arg("-afCorrScale", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries))
        { var kv = part.Split('='); if (kv.Length == 2 && key.Contains("/" + kv[0])) return float.Parse(kv[1], System.Globalization.CultureInfo.InvariantCulture); }
        return 1f;
    }

    // world-space vertices of the garment mesh for one pose, little-endian float32 x,y,z; geometry.json (once) names the triangles, the piece/host masks and the rest vertices
    static void DumpPose(string dir, string tag, Vector3[] V, Vector3[] R, Mesh mesh, bool[] pieceMask, bool[] hostMask, Vector3[] body, Mesh bodyMesh = null, Vector3[] bodyN = null, SkinnedMeshRenderer gsmr = null, SkinnedMeshRenderer bsmr = null)
    {
        Directory.CreateDirectory(dir);
        Action<string, Vector3[]> put = (file, A) =>
        {
            var b = new byte[A.Length * 12];
            for (int i = 0; i < A.Length; i++) { Buffer.BlockCopy(BitConverter.GetBytes(A[i].x), 0, b, i * 12, 4); Buffer.BlockCopy(BitConverter.GetBytes(A[i].y), 0, b, i * 12 + 4, 4); Buffer.BlockCopy(BitConverter.GetBytes(A[i].z), 0, b, i * 12 + 8, 4); }
            File.WriteAllBytes(Path.Combine(dir, file), b);
        };
        put(tag + "_V.f32", V);
        if (body != null) put(tag + "_body.f32", body);
        // 2026-11-06: what an offline predictor needs to be EXACT: the body's baked normals (the inside test uses them) and, per renderer, the skinning matrix of every
        // bone in this pose (bone.localToWorldMatrix * bindpose, row-major float32 4x4 per bone, bone names once beside them)
        if (bodyN != null) put(tag + "_body_N.f32", bodyN);
        Action<string, SkinnedMeshRenderer> skin = (label, s) =>
        {
            if (s == null || s.sharedMesh == null) return;
            var bp = s.sharedMesh.bindposes; var bones = s.bones; int nb = Math.Min(bp.Length, bones.Length);
            var b = new byte[nb * 64];
            for (int i = 0; i < nb; i++)
            {
                var M = (bones[i] != null ? bones[i].localToWorldMatrix : Matrix4x4.identity) * bp[i];
                for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) Buffer.BlockCopy(BitConverter.GetBytes(M[r, c]), 0, b, i * 64 + (r * 4 + c) * 4, 4);
            }
            File.WriteAllBytes(Path.Combine(dir, tag + "_skin_" + label + ".f32"), b);
            var namesFile = Path.Combine(dir, "skin_bones_" + label + ".json");
            if (!File.Exists(namesFile)) File.WriteAllText(namesFile, "[" + string.Join(",", Enumerable.Range(0, nb).Select(i => "\"" + (bones[i] != null ? bones[i].name : "null") + "\"")) + "]");
        };
        skin("garment", gsmr); skin("body", bsmr);
        var geo = Path.Combine(dir, "geometry.json");
        if (!File.Exists(geo))
        {
            put("rest_V.f32", R);
            put("bind_V.f32", mesh.vertices);        // the mesh's own (unskinned) vertices: they equal the authoring blend's Basis, so a dump vertex can be matched to its blend vertex even when the posed rest differs
            var tris = new List<int>(); for (int sm = 0; sm < mesh.subMeshCount; sm++) tris.AddRange(mesh.GetTriangles(sm));
            File.WriteAllText(geo, "{\"vertices\":" + V.Length + ",\"triangles\":[" + string.Join(",", tris) + "],\"piece\":[" + string.Join(",", Enumerable.Range(0, pieceMask.Length).Where(i => pieceMask[i])) + "],\"host\":[" + string.Join(",", Enumerable.Range(0, hostMask.Length).Where(i => hostMask[i])) + "]" + (bodyMesh != null ? ",\"body_triangles\":[" + string.Join(",", bodyMesh.triangles) + "]" : "") + "}");
        }
    }

    static readonly Dictionary<string, float> UnderDriven = new Dictionary<string, float>();
    // 2026-11-26: material slots the controller set in this pose (a toggle whose Off clip swaps its piece's slot to a material that draws nothing).  Read back after the
    // controller ran, like the concealed-skin key, and applied for the pictures; never guessed from the toggle's name.
    static readonly Dictionary<SkinnedMeshRenderer, Material[]> MatDriven = new Dictionary<SkinnedMeshRenderer, Material[]>();
    static Dictionary<string, float> DriveCorrectives(GameObject go, Animator anim, AnimatorController ctrl, string[] toggleOff, out string proxText, out Dictionary<string, float> prox)
    {
        var weights = new Dictionary<string, float>();
        UnderDriven.Clear();                                                                                                              // read back for THIS pose only: nothing carries over from an earlier measurement
        prox = new Dictionary<string, float>();
        var all = go.GetComponentsInChildren<Transform>(true);
        foreach (var sT in all.Where(t => t.name.StartsWith("AFC_") && t.name.EndsWith("_S")))
        {
            string par = sT.name.Substring(4, sT.name.Length - 6);
            var rT = all.First(t => t.name == "AFC_" + par + "_R");
            var cs = sT.GetComponent<VRCContactSender>(); var cr = rT.GetComponent<VRCContactReceiver>();
            prox[par] = AFFx.SphereProximity(cs, cr);
        }
        var keptCtrl = anim.runtimeAnimatorController; var keptAv = anim.avatar;
        anim.cullingMode = AnimatorCullingMode.AlwaysAnimate; anim.avatar = null; anim.runtimeAnimatorController = ctrl; anim.Rebind();
        foreach (var kv in prox) anim.SetFloat(kv.Key, kv.Value);
        foreach (var tn in toggleOff) if (tn.StartsWith("Toggle_") && tn.EndsWith("_off")) anim.SetBool(tn.Substring(0, tn.Length - 4), false);
        anim.Update(0.05f); anim.Update(0.05f);
        MatDriven.Clear();
        foreach (var smr in go.GetComponentsInChildren<SkinnedMeshRenderer>(true)) MatDriven[smr] = smr.sharedMaterials;
        foreach (var smr in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            for (int bi = 0; bi < smr.sharedMesh.blendShapeCount; bi++) { var bn = smr.sharedMesh.GetBlendShapeName(bi); if (bn.StartsWith("Corr")) weights[smr.name + "/" + bn] = smr.GetBlendShapeWeight(bi);
                // 2026-11-23: the concealed-skin key (Under_<toggle>_on) is driven by the same controller: 100 while the piece is worn, 0 when it is off.  It was not read
                // back here, so a picture with a piece toggled off showed the pulled-in skin the client would not show (trousers off: thin, jagged legs).
                if (bn.StartsWith("Under_")) UnderDriven[smr.name + "/" + bn] = smr.GetBlendShapeWeight(bi); }
        anim.runtimeAnimatorController = keptCtrl; anim.avatar = keptAv; anim.Rebind();
        ReapplyRolled();                                                                                                                  // a thigh roll run: Rebind() restored the un-rolled helper locals
        proxText = string.Join(", ", prox.Select(kv => kv.Key + "=" + kv.Value.ToString("0.000")));
        return weights;
    }

    static void Inner(string outDir, Dictionary<string, object> log)
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(AFCapture.Arg("-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship.prefab"));
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        AFCapture.subject = go;
        var anim = go.GetComponent<Animator>();
        float thighRoll = float.Parse(AFCapture.Arg("-afThighRoll", "0"), System.Globalization.CultureInfo.InvariantCulture);
        if (thighRoll != 0f) ThighRoll(go, anim, thighRoll, AFCapture.Arg("-afRollMode", "rig_and_bind"), log);
        else log["thigh_roll"] = "none: the Avatar as imported";
        // DIAGNOSTIC, in memory (2026-11-08): -afLegTwistDist "u,l" rebuilds the Humanoid Avatar with only upperLegTwist / lowerLegTwist changed (AFRestTrip measured the rest round trip at 31.3 mm with the
        // imported 0.5/0.5 and 17.6 mm with 0/1).  Nothing is saved; the imported Avatar and every asset stay as they are.  This tests how the setting changes the poses, not a repair.
        var twd = AFCapture.Arg("-afLegTwistDist", "");
        if (twd != "")
        {
            var ul = twd.Split(','); var inv = System.Globalization.CultureInfo.InvariantCulture;
            var hdT = anim.avatar.humanDescription; float u0 = hdT.upperLegTwist, l0 = hdT.lowerLegTwist;
            hdT.upperLegTwist = float.Parse(ul[0], inv); hdT.lowerLegTwist = float.Parse(ul[1], inv);
            var avT = AvatarBuilder.BuildHumanAvatar(go, hdT);
            if (avT == null || !avT.isValid || !avT.isHuman) throw new Exception("the twist-distribution Avatar is not a valid Humanoid");
            anim.avatar = avT; anim.Rebind();
            log["leg_twist_distribution"] = new Dictionary<string, object> { { "upperLegTwist", hdT.upperLegTwist }, { "lowerLegTwist", hdT.lowerLegTwist }, { "imported", new List<object> { u0, l0 } }, { "in_memory_only", true },
                { "scope", "DIAGNOSTIC: an in-memory Avatar with only the leg twist distribution changed; no import setting or asset was changed" } };
        }
        // -afLighting key (2026-11-26): ONE directional light and almost no ambient, as a lit world does it.  The default (three lights, flat ambient 0.55) lights a
        // surface from every side, so a back face drawn with its front normal looked like skin in every capture while the client showed it black (palm splits on z5c).
        //   world = one directional light that CASTS SHADOWS plus ambient 0.35: front faces in the open are lit, the inside of a fold is in the hand's own shadow.
        string lighting = AFCapture.Arg("-afLighting", "studio"); bool keyLight = lighting == "key", world = lighting == "world";
        log["lighting"] = keyLight ? "key: one directional light, ambient 0.06" : world ? "world: one shadow-casting directional light, ambient 0.35" : "studio: three directional lights, flat ambient 0.55";
        foreach (var l in keyLight || world ? new[] { (new Vector3(35, -35, 0), 1.1f) } : new[] { (new Vector3(35, -35, 0), 1.0f), (new Vector3(25, 150, 0), 0.5f), (new Vector3(-40, 90, 0), 0.35f) })
        { var lg = new GameObject("L"); var lc = lg.AddComponent<Light>(); lc.type = LightType.Directional; lc.intensity = l.Item2; lg.transform.rotation = Quaternion.Euler(l.Item1);
          if (world) { lc.shadows = LightShadows.Soft; lc.shadowStrength = 1f; lc.shadowBias = 0.01f; lc.shadowNormalBias = 0.1f; QualitySettings.shadows = ShadowQuality.All; QualitySettings.shadowDistance = 12f; QualitySettings.shadowResolution = ShadowResolution.VeryHigh; QualitySettings.shadowCascades = 1; } }
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = keyLight ? new Color(0.06f, 0.06f, 0.065f) : world ? new Color(0.35f, 0.35f, 0.37f) : new Color(0.55f, 0.55f, 0.58f);
        // -afBodyShader <name> (DIAGNOSTIC, in memory, nothing saved): the body renderer's materials are COPIED and the copies use the named shader for this run's
        // pictures only (e.g. "Standard" = back faces culled), to see what a shader choice would show before any candidate is built.  Recorded in the report.
        string bodyShaderName = AFCapture.Arg("-afBodyShader", "");
        if (bodyShaderName != "")
        {
            var bsh = Shader.Find(bodyShaderName); if (bsh == null) throw new Exception("-afBodyShader: no shader named " + bodyShaderName);
            var br = go.GetComponentsInChildren<SkinnedMeshRenderer>(true).FirstOrDefault(x => x.name == AFCapture.Arg("-afBodyMesh", "Lord_Z_Base_Body")); if (br == null) throw new Exception("-afBodyShader: no body renderer");
            br.sharedMaterials = br.sharedMaterials.Select(m0 => { var c0 = new Material(m0); c0.shader = bsh; return c0; }).ToArray();
            log["body_shader_override_in_memory"] = bodyShaderName;
        }
        var cam = new GameObject("Cam").AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = new Color(0.80f, 0.80f, 0.82f); cam.fieldOfView = 22; cam.nearClipPlane = 0.05f; cam.farClipPlane = 50;
        var lul = anim.GetBoneTransform(HumanBodyBones.LeftUpperLeg).position; var rul = anim.GetBoneTransform(HumanBodyBones.RightUpperLeg).position;
        Vector3 front = lul.x < rul.x ? Vector3.forward : Vector3.back;
        Vector3 axis = Vector3.Cross(Vector3.up, front).normalized;
        var handler = new HumanPoseHandler(anim.avatar, go.transform);
        var rest = new HumanPose(); handler.GetHumanPose(ref rest);
        log["leg_twist_reference"] = AFLegs.TwistReference(anim, handler, rest);                   // zero-twist scope of the leg check (2026-11-08); every transform restored exactly
        var names = HumanTrait.MuscleName;
        Func<string, int> mi = n => Array.IndexOf(names, n);
        Func<HumanBodyBones, Vector3> P = b => anim.GetBoneTransform(b).position;
        Func<bool, float> hip = L => { var h = P(L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg); var k = P(L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg); var v = k - h; return Mathf.Atan2(Vector3.Dot(v, front), -Vector3.Dot(v, Vector3.up)) * Mathf.Rad2Deg; };
        Func<bool, float> knee = L => { var h = P(L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg); var k = P(L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg); var a = P(L ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot); return 180f - Vector3.Angle(h - k, a - k); };

        var ctrlPath = AFCapture.Arg("-afFxController", "");
        AnimatorController ctrl = ctrlPath == "" ? null : AssetDatabase.LoadAssetAtPath<AnimatorController>(ctrlPath);
        var toggleOff = AFCapture.Arg("-afToggleOff", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        bool images = AFCapture.Arg("-afNoImages", "0") != "1";
        var garment = go.GetComponentsInChildren<SkinnedMeshRenderer>(true).First(s => Enumerable.Range(0, s.sharedMesh.blendShapeCount).Any(i => s.sharedMesh.GetBlendShapeName(i).StartsWith("Toggle_")));
        var mesh = garment.sharedMesh;
        string pieceToggle = AFCapture.Arg("-afPieceToggle", "Toggle_banner_off"), hostToggle = AFCapture.Arg("-afHostToggle", "Toggle_trousers_off"), pieceMat = AFCapture.Arg("-afPieceMaterial", "");
        var pieceMask = ToggleMask(mesh, pieceToggle);
        if (pieceMat != "")
        {
            var inSub = new bool[mesh.vertexCount];
            for (int s = 0; s < mesh.subMeshCount && s < garment.sharedMaterials.Length; s++)
                if (garment.sharedMaterials[s] != null && garment.sharedMaterials[s].name.ToLowerInvariant().Contains(pieceMat.ToLowerInvariant())) foreach (var i in mesh.GetTriangles(s)) inSub[i] = true;
            for (int i = 0; i < pieceMask.Length; i++) pieceMask[i] &= inSub[i];
        }
        var piece = MakePiece(pieceToggle, pieceMask, mesh); var host = MakePiece(hostToggle, ToggleMask(mesh, hostToggle), mesh);
        log["garment_renderer"] = garment.name; log["piece"] = new Dictionary<string, object> { { "toggle", pieceToggle }, { "material_filter", pieceMat }, { "vertices", pieceMask.Count(b => b) }, { "triangles", piece.tris.Count } };
        log["host"] = new Dictionary<string, object> { { "toggle", hostToggle }, { "vertices", host.mask.Count(b => b) } };
        // pieces hidden by -afToggleOff are rendered hidden, as in the client
        foreach (var tn in toggleOff) { int bi = mesh.GetBlendShapeIndex(tn); if (bi >= 0) garment.SetBlendShapeWeight(bi, 100f); }

        handler.SetHumanPose(ref rest);
        foreach (var s in go.GetComponentsInChildren<SkinnedMeshRenderer>(true)) for (int b = 0; b < s.sharedMesh.blendShapeCount; b++) if (s.sharedMesh.GetBlendShapeName(b).StartsWith("Corr")) s.SetBlendShapeWeight(b, 0);
        var bodySmr = go.GetComponentsInChildren<SkinnedMeshRenderer>(true).FirstOrDefault(x => x.name == AFCapture.Arg("-afBodyMesh", "Lord_Z_Base_Body"));
        Action refreshBody = () => { if (bodySmr != null) { Vector3[] bn; BodyV = World(bodySmr, out bn); BodyN = bn; } };
        Vector3[] RN; var R = World(garment, out RN);       // the rest-pose reference every pose is compared with (correctives at zero)

        float[] ZeroLegs(float[] src)
        {
            var m = (float[])src.Clone();
            for (int k = 0; k < names.Length; k++) if (names[k].Contains("Leg") || names[k].Contains("Spine") || names[k].Contains("Chest")) m[k] = 0f;
            return m;
        }
        // -afSolveBase <clip>: the leg muscles the poses start from, taken from a humanoid clip instead of the avatar's rest (rest can hold large twist muscles an animation never commands).  -afProxyDir <folder> adds a pose proxy_<name> per clip in -afProxyClips.
        Func<string, float, float[]> clipMuscles = (clipPath, t) =>
        {
            var c = AssetDatabase.LoadAssetAtPath<AnimationClip>(clipPath);
            if (c == null) throw new Exception("no clip at " + clipPath);
            var m = (float[])rest.muscles.Clone();
            foreach (var b in AnimationUtility.GetCurveBindings(c))
            {
                int k = Array.IndexOf(names, b.propertyName);
                if (k >= 0 && (names[k].Contains("Leg") || names[k].Contains("Foot") || names[k].Contains("Toes"))) m[k] = AnimationUtility.GetEditorCurve(c, b).Evaluate(t);
            }
            return m;
        };
        var solveBasePath = AFCapture.Arg("-afSolveBase", "");
        var solveBase = solveBasePath == "" ? rest.muscles : clipMuscles(solveBasePath, 0f);
        if (AFCapture.Arg("-afZeroLegTwist", "0") == "1")                                                       // the same poses with the leg twist muscles at zero on both sides: rest holds twist no animation commands
        {
            solveBase = (float[])solveBase.Clone();
            for (int k = 0; k < names.Length; k++) if (names[k].Contains("Leg Twist")) solveBase[k] = 0f;
        }
        log["solve_base"] = (solveBasePath == "" ? "the avatar's rest muscles" : solveBasePath) + (AFCapture.Arg("-afZeroLegTwist", "0") == "1" ? ", leg twist muscles zero" : "");
        // -afSignedKnee 1: knee targets are SIGNED (a bend with the shin swinging backward), and every knee is at least -afKneeFloor, so a pose named 'straight' is not left reversed by the rig's own bind.
        // -afKneeMeasure unsigned_three_point: the knee is solved on the plain angle between thigh and shin, which is NOT the validator's signed reading, so a reversed or sideways knee is left for the check to find.
        bool signedKnee = AFCapture.Arg("-afSignedKnee", "0") == "1"; float kneeFloor = float.Parse(AFCapture.Arg("-afKneeFloor", "0"), System.Globalization.CultureInfo.InvariantCulture);
        string kneeMeasure = AFCapture.Arg("-afKneeMeasure", signedKnee ? "signed_hinge" : "unsigned_three_point");
        if (kneeMeasure != "signed_hinge" && kneeMeasure != "unsigned_three_point") throw new Exception("-afKneeMeasure must be signed_hinge or unsigned_three_point");
        log["knee_targets"] = (kneeMeasure == "signed_hinge" ? "signed hinge" : "unsigned three-point angle") + ", floor " + kneeFloor.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture) + " degrees";
        log["knee_measure"] = kneeMeasure;
        // every pose keeps what was requested of the solver and what it achieved (AFAngleSolver: status, achieved, residual), per joint: a named pose that was not reached is recorded as such, never relabelled
        var solveLog = new Dictionary<string, List<object>>();
        Func<string, string, string, float, AFAngleSolver.Result, Dictionary<string, object>> rec = (side, joint, measure, target, r) => new Dictionary<string, object> {
            { "chain", side }, { "joint", joint }, { "measure", measure }, { "requested_deg", target }, { "achieved_deg", r.achieved }, { "residual_deg", r.residual }, { "status", r.status }, { "muscle", r.muscle }, { "monotonic", r.monotonic } };
        // targets per side: (left hip, left knee, right hip, right knee) in measured degrees; a hip of 0 leaves that joint at its base, and so does a knee of 0 when there is no floor
        Func<string, float, float, float, float, float[]> S = (pname, hdL, kdL, hdR, kdR) =>
        {
            var m = (float[])solveBase.Clone(); var log2 = new List<object>();
            foreach (bool L in new[] { true, false })
            {
                string side = L ? "Left" : "Right"; float hd = L ? hdL : hdR, kd = L ? kdL : kdR;
                var baseP = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])m.Clone() }; handler.SetHumanPose(ref baseP);
                if (hd != 0) { var r = AFLegs.SolveMuscle(handler, rest, m, mi(side + " Upper Leg Front-Back"), hd, () => hip(L)); m[mi(side + " Upper Leg Front-Back")] = r.muscle; log2.Add(rec(side, "hip", "sagittal_thigh_angle", hd, r)); }
                else log2.Add(new Dictionary<string, object> { { "chain", side }, { "joint", "hip" }, { "status", "NOT_SOLVED_LEFT_AT_BASE" } });
                baseP = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = (float[])m.Clone() }; handler.SetHumanPose(ref baseP);
                float kt = Mathf.Max(kd, kneeFloor);
                if (kt > 0)
                {
                    var r = kneeMeasure == "signed_hinge" ? AFLegs.SolveMuscle(handler, rest, m, mi(side + " Lower Leg Stretch"), kt, () => AFLegs.SignedKnee(anim, L))
                                                         : AFLegs.SolveMuscle(handler, rest, m, mi(side + " Lower Leg Stretch"), kt, () => knee(L));
                    m[mi(side + " Lower Leg Stretch")] = r.muscle; log2.Add(rec(side, "knee", kneeMeasure, kt, r));
                }
                else log2.Add(new Dictionary<string, object> { { "chain", side }, { "joint", "knee" }, { "status", "NOT_SOLVED_LEFT_AT_BASE" } });
            }
            solveLog[pname] = log2;
            return m;
        };
        // controls for qualifying a leg-direction check: muscles set directly, so the check meets a sideways, a hyper-extended and a fully folded left knee that no angle target produced
        Func<string, float[], Dictionary<string, float>, float[]> control = (pname, src, set) =>
        {
            var m = (float[])src.Clone(); foreach (var kv in set) m[mi(kv.Key)] = kv.Value;
            solveLog[pname] = set.Select(kv => (object)new Dictionary<string, object> { { "chain", kv.Key.StartsWith("Right") ? "Right" : "Left" }, { "joint", kv.Key }, { "status", "MUSCLE_SET" }, { "muscle", kv.Value } }).ToList();
            return m;
        };
        var table = new Dictionary<string, float[]> { { "rest", rest.muscles }, { "stand", S("stand", 0, 0, 0, 0) }, { "zero", ZeroLegs(rest.muscles) }, { "crouch", S("crouch", 105, 135, 105, 135) }, { "sit", S("sit", 90, 90, 90, 90) }, { "deep_crouch", S("deep_crouch", 105, 145, 105, 145) }, { "hip90", S("hip90", 90, 0, 90, 0) },
                                                  { "lhip90", S("lhip90", 90, 0, 0, 0) }, { "rhip90", S("rhip90", 0, 0, 90, 0) }, { "lsit", S("lsit", 90, 90, 0, 0) }, { "lknee90", S("lknee90", 0, 90, 0, 0) }, { "lknee135", S("lknee135", 0, 135, 0, 0) }, { "rknee90", S("rknee90", 0, 0, 0, 90) }, { "rknee135", S("rknee135", 0, 0, 0, 135) }, { "lhip110", S("lhip110", 110, 0, 0, 0) }, { "rhip110", S("rhip110", 0, 0, 110, 0) }, { "rsit", S("rsit", 0, 0, 90, 90) }, { "lcrouch", S("lcrouch", 105, 135, 0, 0) }, { "rcrouch", S("rcrouch", 0, 0, 105, 135) },
                                                  // a walk cycle in measured hip / knee flexion (negative hip = the leg swung BEHIND the body): left heel strike, loading, mid stance/passing, right heel strike, loading, passing
                                                  // mid-raise stations (2026-11-06): the recorded data had nothing between rest and a 90 degree raise; the banner's drivers are judged here
                                                  { "lhip20", S("lhip20", 20, 0, 0, 0) }, { "lhip30", S("lhip30", 30, 0, 0, 0) }, { "lhip45", S("lhip45", 45, 0, 0, 0) }, { "lhip60", S("lhip60", 60, 0, 0, 0) },
                                                  { "rhip30", S("rhip30", 0, 0, 30, 0) }, { "rhip45", S("rhip45", 0, 0, 45, 0) }, { "rhip60", S("rhip60", 0, 0, 60, 0) }, { "lhip45k90", S("lhip45k90", 45, 90, 0, 0) }, { "rhip45k90", S("rhip45k90", 0, 0, 45, 90) },
                                                  { "w0", S("w0", 25, 8, -15, 12) }, { "w1", S("w1", 10, 25, -5, 10) }, { "w2", S("w2", -2, 15, 10, 45) }, { "w3", S("w3", -15, 12, 25, 8) }, { "w4", S("w4", -5, 10, 10, 25) }, { "w5", S("w5", 10, 45, -2, 15) } };
        table["ctl_lsideways"] = control("ctl_lsideways", table["lknee90"], new Dictionary<string, float> { { "Left Upper Leg Twist In-Out", 1f } });
        table["ctl_lreversed"] = control("ctl_lreversed", solveBase, new Dictionary<string, float> { { "Left Lower Leg Stretch", 1f } });
        table["ctl_lfold"] = control("ctl_lfold", solveBase, new Dictionary<string, float> { { "Left Lower Leg Stretch", -1f }, { "Left Upper Leg Front-Back", 1f } });
        // 2026-11-07: Humanoid muscle -1 stops this knee at ~150 degrees, so ctl_lfold never leaves the declared range.  ctl_lfold_bone starts from lknee135 and turns the lower-leg BONE further in the knee's own
        // bend plane (thigh x shin, from the bones; not the profile's hinge axis or the signed formula) until the unsigned three-point angle reads the target.  A diagnostic control pose, never an avatar pose.
        float foldDeg = float.Parse(AFCapture.Arg("-afFoldControlDeg", "175"), System.Globalization.CultureInfo.InvariantCulture);
        var boneFold = new Dictionary<string, float> { { "ctl_lfold_bone", foldDeg }, { "ctl_rfold_bone", foldDeg } };
        table["ctl_lfold_bone"] = (float[])table["lknee135"].Clone();
        // v4 (2026-11-07, independent review of profile v3): the same controls on the RIGHT leg, and a clean-bend control on each side that is NOT one of the profile's judged samples (a 60 degree knee solved
        // by the unsigned three-point angle from standing, so the PASS control is not also a sample under test)
        table["ctl_rsideways"] = control("ctl_rsideways", table["rknee90"], new Dictionary<string, float> { { "Right Upper Leg Twist In-Out", 1f } });
        table["ctl_rreversed"] = control("ctl_rreversed", solveBase, new Dictionary<string, float> { { "Right Lower Leg Stretch", 1f } });
        table["ctl_rfold"] = control("ctl_rfold", solveBase, new Dictionary<string, float> { { "Right Lower Leg Stretch", -1f }, { "Right Upper Leg Front-Back", 1f } });
        table["ctl_rfold_bone"] = (float[])table["rknee135"].Clone();
        table["ctl_lclean"] = S("ctl_lclean", 0, 60, 0, 0); table["ctl_rclean"] = S("ctl_rclean", 0, 0, 0, 60);
        // 2026-11-21 (worn z4s: skin through the trousers in a knees-out crouch the sagittal poses above never visit).  The same solved hip / knee flexion with the thighs
        // ABDUCTED and turned out by set muscles: the squat a tracked wearer makes, approximated.  Muscle values, not measured angles: the achieved bone angles are in the
        // pose's leg_motion like every other pose.  Not VRChat IK.
        Func<string, float, float, float, float, float, float, float[]> outPose = (pname, hdL, kdL, hdR, kdR, spread, turn) =>
        {
            var set = new Dictionary<string, float>();
            if (hdL != 0 || kdL != 0) { set["Left Upper Leg In-Out"] = spread; set["Left Upper Leg Twist In-Out"] = turn; }
            if (hdR != 0 || kdR != 0) { set["Right Upper Leg In-Out"] = spread; set["Right Upper Leg Twist In-Out"] = turn; }
            return control(pname, S(pname + "_base", hdL, kdL, hdR, kdR), set);
        };
        table["crouch_out"] = outPose("crouch_out", 90, 120, 90, 120, 0.6f, 0.35f); table["half_crouch_out"] = outPose("half_crouch_out", 55, 75, 55, 75, 0.5f, 0.3f);
        table["deep_crouch_out"] = outPose("deep_crouch_out", 105, 140, 105, 140, 0.8f, 0.5f);
        table["lcrouch_out"] = outPose("lcrouch_out", 90, 120, 0, 0, 0.6f, 0.35f); table["rcrouch_out"] = outPose("rcrouch_out", 0, 0, 90, 120, 0.6f, 0.35f);
        table["crouch_in"] = outPose("crouch_in", 90, 120, 90, 120, -0.2f, -0.2f);
        // the worn screenshots (2026-11-21) show a knee folded up beside the belt with the foot under the body: full abduction and turn-out on a deep fold
        table["frog_squat"] = outPose("frog_squat", 110, 145, 110, 145, 1f, 0.8f); table["lfrog_squat"] = outPose("lfrog_squat", 110, 145, 0, 0, 1f, 0.8f); table["rfrog_squat"] = outPose("rfrog_squat", 0, 0, 110, 145, 1f, 0.8f);
        table["lfrog_half"] = outPose("lfrog_half", 80, 110, 0, 0, 1f, 1f); table["rfrog_half"] = outPose("rfrog_half", 0, 0, 80, 110, 1f, 1f);
        // 2026-11-22 (the hip driver reads one distance, so it cannot tell a forward raise from a sideways or backward one): extra DIAGNOSTIC poses with named muscles
        // set directly on the standing pose, "-afExtraPoses name:Muscle Name=0.5,Other Muscle=-1;name2:...".  Muscle values, not angles: what was achieved is in the
        // pose's leg_motion and driven_proximity like every other pose.  Not VRChat IK.
        foreach (var xp in AFCapture.Arg("-afExtraPoses", "").Split(new[] { ';' }, StringSplitOptions.RemoveEmptyEntries))
        {
            var kv = xp.Split(':'); var set = new Dictionary<string, float>();
            foreach (var mv in kv[1].Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries)) { var q = mv.Split('='); set[q[0].Trim()] = float.Parse(q[1], System.Globalization.CultureInfo.InvariantCulture); }
            table[kv[0].Trim()] = control(kv[0].Trim(), table["stand"], set);
        }
        var proxyDir = AFCapture.Arg("-afProxyDir", "");
        foreach (var pc in AFCapture.Arg("-afProxyClips", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries))
            table["proxy_" + pc] = clipMuscles(proxyDir + "/proxy_" + pc + ".anim", 0f);
        var want = AFCapture.Arg("-afPoses", "rest,zero,crouch,sit").Split(',');
        var rows = new List<object>();
        string corrMode = AFCapture.Arg("-afCorrMode", "driven");
        string dumpDir = AFCapture.Arg("-afDump", "");
        string boneDump = AFCapture.Arg("-afBoneDump", "");
        var boneRows = new List<string>();
        float fhalf = float.Parse(AFCapture.Arg("-afFocusHalf", "0.28"), System.Globalization.CultureInfo.InvariantCulture);
        var focus = AFCapture.Arg("-afFocus", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        log["corrective_mode"] = corrMode;

        Action<float[], Dictionary<string, object>> apply = (m, row) =>
        {
            var fin = new HumanPose { bodyPosition = rest.bodyPosition, bodyRotation = rest.bodyRotation, muscles = m };
            handler.SetHumanPose(ref fin);
            foreach (var s in go.GetComponentsInChildren<SkinnedMeshRenderer>(true)) for (int b = 0; b < s.sharedMesh.blendShapeCount; b++) if (s.sharedMesh.GetBlendShapeName(b).StartsWith("Corr")) s.SetBlendShapeWeight(b, 0);
            if (ctrl != null)
            {
                string pt; Dictionary<string, float> prox;
                var w = DriveCorrectives(go, anim, ctrl, toggleOff, out pt, out prox);
                handler.SetHumanPose(ref fin);
                foreach (var s in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
                    foreach (var kv in w) if (kv.Key.StartsWith(s.name + "/") && (corrMode == "driven" || (corrMode == "host_only" && !kv.Key.Contains("/CorrB")) || (corrMode == "banner_only" && kv.Key.Contains("/CorrB")))) { int bi = s.sharedMesh.GetBlendShapeIndex(kv.Key.Substring(s.name.Length + 1)); if (bi >= 0) s.SetBlendShapeWeight(bi, kv.Value * CorrScale(kv.Key)); }
                foreach (var s in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
                    foreach (var kv in UnderDriven) if (kv.Key.StartsWith(s.name + "/")) { int bi = s.sharedMesh.GetBlendShapeIndex(kv.Key.Substring(s.name.Length + 1)); if (bi >= 0) s.SetBlendShapeWeight(bi, kv.Value); }
                foreach (var kv in MatDriven) if (kv.Key != null) kv.Key.sharedMaterials = kv.Value;                                          // in memory: the scene is never saved
                if (row != null) row["materials_driven"] = string.Join("; ", MatDriven.Where(kv => kv.Key != null).Select(kv => kv.Key.name + ": " + string.Join(", ", kv.Value.Select(m => m != null ? m.name : "null"))));
                if (row != null) row["concealed_skin_keys"] = string.Join(", ", UnderDriven.Select(kv => kv.Key.Substring(kv.Key.IndexOf('/') + 1) + "=" + kv.Value.ToString("0")));
                if (row != null) { row["driven_proximity"] = pt; row["driven_weights_over_0_5"] = string.Join(", ", w.Where(kv => kv.Value > 0.5f).Select(kv => kv.Key.Substring(kv.Key.IndexOf('/') + 1) + "=" + kv.Value.ToString("0"))); row["max_corr_weight"] = w.Count > 0 ? w.Values.Max() : 0f; }
            }
        };
        Action<string, string, Vector3, float, Vector3> render = (path, tag, center, half, dir) =>
        {
            float dist = half / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
            cam.transform.position = center + dir.normalized * dist; cam.transform.LookAt(center);
            AFCapture.Save(cam, path, 520, 620);
        };
        Func<Vector3> bannerCenter = () => { Vector3[] ob; var v = World(garment, out ob); Vector3 c = Vector3.zero; int n = 0; for (int i = 0; i < v.Length; i++) if (piece.mask[i]) { c += v[i]; n++; } return n > 0 ? c / n : Vector3.zero; };
        Action<string, bool> capture = (tag, whole) =>
        {
            var b = AFCapture.Bnds(go);
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            float wholeHalf = float.Parse(AFCapture.Arg("-afWholeHalf", "0.80"), inv), wholeY = float.Parse(AFCapture.Arg("-afWholeY", "0.80"), inv);       // a tall avatar needs a taller frame (head in view): both default to the old framing
            var c = new Vector3(b.center.x, wholeY, b.center.z); var bc = bannerCenter();
            var sideDir = Quaternion.LookRotation(front, Vector3.up) * new Vector3(-1, 0.05f, 0);
            var backDir = Quaternion.LookRotation(front, Vector3.up) * new Vector3(0f, 0.05f, -1f); var q3Dir = Quaternion.LookRotation(front, Vector3.up) * new Vector3(-0.7f, 0.12f, 0.7f);
            if (whole) { render(Path.Combine(outDir, tag + "_front.png"), tag, c, wholeHalf, front); render(Path.Combine(outDir, tag + "_side.png"), tag, c, wholeHalf, sideDir);
                render(Path.Combine(outDir, tag + "_back.png"), tag, c, wholeHalf, backDir); render(Path.Combine(outDir, tag + "_threeq.png"), tag, c, wholeHalf, q3Dir); }
            if (AFCapture.Arg("-afCollar", "0") == "1")                                                 // collar close-ups: the neck/shoulder band at a scale where rims, gems and seams resolve
            {
                var nk = anim.GetBoneTransform(HumanBodyBones.Neck).position + new Vector3(0, -0.05f, 0); float ch = float.Parse(AFCapture.Arg("-afCollarHalf", "0.20"), inv);
                // 2026-11-05: the neck BONE sits at the base of the neck, so 'bone - 5 cm' is the upper chest and the close-ups framed the pectorals with the collar at the top edge.  When the collar's own toggle shape is named
                // (-afCollarToggle), the frame is centred on the collar's own vertices (the ones that shape moves): the whole ring for the wide views, its front half for the close-ups.  Without the argument the old centre is kept.
                var nkClose = nk; string collarCentre = "neck_bone_minus_50mm";
                string ctog = AFCapture.Arg("-afCollarToggle", "");
                int cbi = ctog.Length > 0 ? garment.sharedMesh.GetBlendShapeIndex(ctog) : -1;
                if (cbi >= 0)
                {
                    var dv = new Vector3[garment.sharedMesh.vertexCount]; garment.sharedMesh.GetBlendShapeFrameVertices(cbi, garment.sharedMesh.GetBlendShapeFrameCount(cbi) - 1, dv, null, null);
                    Vector3[] cob; var cw = World(garment, out cob);
                    var all = new List<Vector3>(); for (int i = 0; i < dv.Length && i < cw.Length; i++) if (dv[i].sqrMagnitude > 1e-8f) all.Add(cw[i]);
                    if (all.Count > 0)
                    {
                        var bb = new Bounds(all[0], Vector3.zero); foreach (var q in all) bb.Encapsulate(q);
                        nk = bb.center;
                        var fh = all.Where(q => Vector3.Dot(q - bb.center, front.normalized) > 0f).ToList();
                        if (fh.Count > 0) { var fb = new Bounds(fh[0], Vector3.zero); foreach (var q in fh) fb.Encapsulate(q); nkClose = new Vector3(bb.center.x, fb.center.y, bb.center.z) + Vector3.Project(fb.center - bb.center, front.normalized); } else nkClose = nk;
                        collarCentre = "collar_vertices:" + ctog + ":" + all.Count;
                    }
                }
                File.WriteAllText(Path.Combine(outDir, tag + "_collar_frame.json"), "{\"centre\": \"" + collarCentre + "\", \"wide\": [" + nk.x.ToString("0.####", inv) + ", " + nk.y.ToString("0.####", inv) + ", " + nk.z.ToString("0.####", inv) + "], \"close\": [" + nkClose.x.ToString("0.####", inv) + ", " + nkClose.y.ToString("0.####", inv) + ", " + nkClose.z.ToString("0.####", inv) + "]}");
                render(Path.Combine(outDir, tag + "_collar_front.png"), tag, nk, ch, front); render(Path.Combine(outDir, tag + "_collar_threeq.png"), tag, nk, ch, q3Dir); render(Path.Combine(outDir, tag + "_collar_back.png"), tag, nk, ch, backDir);
                float cc = float.Parse(AFCapture.Arg("-afCollarClose", "0"), inv);                         // a tighter frame on the gem row and rim (sockets, seams, specks resolve)
                if (cc > 0) { render(Path.Combine(outDir, tag + "_collar_close_front.png"), tag, nkClose, cc, front); render(Path.Combine(outDir, tag + "_collar_close_threeq.png"), tag, nkClose, cc, q3Dir); }
            }
            if (AFCapture.Arg("-afNoClose", "0") != "1")
            {
                render(Path.Combine(outDir, tag + "_close_front.png"), tag, bc, 0.30f, front);
                render(Path.Combine(outDir, tag + "_close_side.png"), tag, bc, 0.30f, sideDir);
            }
        };

        foreach (var name in want)
        {
            if (!table.ContainsKey(name)) continue;
            var row = new Dictionary<string, object> { { "pose", name } };
            apply(table[name], row);
            if (boneFold.ContainsKey(name))
            {
                bool L = name.StartsWith("ctl_l");
                var th = anim.GetBoneTransform(L ? HumanBodyBones.LeftUpperLeg : HumanBodyBones.RightUpperLeg); var sh = anim.GetBoneTransform(L ? HumanBodyBones.LeftLowerLeg : HumanBodyBones.RightLowerLeg); var ft = anim.GetBoneTransform(L ? HumanBodyBones.LeftFoot : HumanBodyBones.RightFoot);
                float before = knee(L), target = boneFold[name];
                var ax = Vector3.Cross(sh.position - th.position, ft.position - sh.position).normalized;      // bending further in the plane the knee already bends in
                sh.RotateAround(sh.position, ax, target - before);
                if (Mathf.Abs(knee(L) - target) > 0.5f) sh.RotateAround(sh.position, ax, -2f * (target - before));   // wrong turn sense on this rig: undo and turn the other way
                solveLog[name] = new List<object> { new Dictionary<string, object> { { "chain", L ? "Left" : "Right" }, { "joint", "knee" }, { "status", "BONE_SET" }, { "measure", "unsigned_three_point" }, { "from_pose", L ? "lknee135" : "rknee135" },
                                                                                      { "requested_deg", target }, { "achieved_deg", knee(L) }, { "residual_deg", Mathf.Abs(knee(L) - target) } } };
            }
            row["hip_flexion_deg_left"] = hip(true); row["hip_flexion_deg_right"] = hip(false); row["knee_flexion_deg_left"] = knee(true); row["knee_flexion_deg_right"] = knee(false);
            row["leg_motion"] = AFLegs.CaptureLegMotion(anim, handler);
            row["solve"] = solveLog.ContainsKey(name) ? solveLog[name] : new List<object> { new Dictionary<string, object> { { "status", "NOT_SOLVED_REST_OR_TABLE_POSE" } } };
            Vector3[] N; var V = World(garment, out N); refreshBody();
            row["piece"] = Measure(piece, host, V, N, R, RN, axis);
            row["host"] = Measure(host, host, V, N, R, RN, axis);
            row["corrective_mode"] = corrMode;
            if (boneDump != "")
            {
                var sb = new System.Text.StringBuilder();
                sb.Append("\"" + name + "\":[");
                for (int bi = 0; bi < garment.bones.Length; bi++)
                {
                    var mx = garment.bones[bi].localToWorldMatrix;
                    if (bi > 0) sb.Append(",");
                    sb.Append("[" + string.Join(",", Enumerable.Range(0, 16).Select(k => mx[k].ToString("R", System.Globalization.CultureInfo.InvariantCulture))) + "]");
                }
                sb.Append("]");
                boneRows.Add(sb.ToString());
            }
            if (dumpDir != "") DumpPose(dumpDir, name + "_" + corrMode, V, R, mesh, piece.mask, host.mask, BodyV, bodySmr != null ? bodySmr.sharedMesh : null, BodyN, garment, bodySmr);
            if (images) capture(name, true);
            if (images && focus.Length > 0)
                foreach (var fn in focus)
                {
                    var ft = go.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name == fn);
                    if (ft == null) { row["focus_missing_" + fn] = true; continue; }
                    var fc = ft.position;
                    var back = Quaternion.LookRotation(front, Vector3.up) * new Vector3(0, 0.05f, -1f);
                    var sideD = Quaternion.LookRotation(front, Vector3.up) * new Vector3(-1, 0.05f, 0);
                    render(Path.Combine(outDir, name + "_focus_" + fn + "_back.png"), "f", fc, fhalf, back);
                    render(Path.Combine(outDir, name + "_focus_" + fn + "_side.png"), "f", fc, fhalf, sideD);
                    render(Path.Combine(outDir, name + "_focus_" + fn + "_front.png"), "f", fc, fhalf, front);
                }
            // 2026-11-22: a picture of one measured place from one measured direction.  -afPoseShots "pose|az|el|x|y|z|half;..." : for that pose, a view of the world
            // point (x, y, z) from the skin-show-through measurement's own direction az / el (degrees; the camera sits along (sin az cos el, sin el, cos az cos el)
            // from the point), `half` metres half-height.  The whole-figure and banner close-ups cannot show a few triangles on a shin.
            if (images)
                foreach (var ps in AFCapture.Arg("-afPoseShots", "").Split(new[] { ';' }, StringSplitOptions.RemoveEmptyEntries))
                {
                    var q = ps.Split('|'); if (q.Length != 7 || q[0] != name) continue;
                    var ic = System.Globalization.CultureInfo.InvariantCulture;
                    float az = float.Parse(q[1], ic) * Mathf.Deg2Rad, el = float.Parse(q[2], ic) * Mathf.Deg2Rad;
                    var target = new Vector3(float.Parse(q[3], ic), float.Parse(q[4], ic), float.Parse(q[5], ic));
                    var dirS = new Vector3(Mathf.Sin(az) * Mathf.Cos(el), Mathf.Sin(el), Mathf.Cos(az) * Mathf.Cos(el));
                    render(Path.Combine(outDir, name + "_shot_az" + q[1] + "_el" + q[2] + "_h" + q[6] + ".png"), "s", target, float.Parse(q[6], ic), dirS);
                }
            rows.Add(row);
        }
        log["poses"] = rows;
        if (boneDump != "")
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(boneDump)));
            File.WriteAllText(boneDump, "{\"bone_names\":[" + string.Join(",", garment.bones.Select(b => "\"" + b.name + "\"")) + "],\"root\":\"" + go.name + "\",\"poses\":{" + string.Join(",", boneRows) + "}}");
        }
        log["muscle_rest_legs"] = string.Join(", ", names.Select((n, i) => new { n, i }).Where(x => x.n.Contains("Upper Leg") || x.n.Contains("Lower Leg")).Select(x => x.n + "=" + rest.muscles[x.i].ToString("0.000")));

        // transition: stand(zero) -> crouch -> stand -> sit -> stand, the correctives re-driven every frame
        log["motion_source"] = "synthetic HumanPose targets with optional eased transitions; not a VRChat locomotion animation or runtime IK";
        log["leg_direction_status"] = "UNVERIFIED: garment measurements do not verify knee direction";
        int frames = int.Parse(AFCapture.Arg("-afFrames", "0"));
        if (frames > 0)
        {
            var keys = AFCapture.Arg("-afSeqKeys", "zero,crouch,zero,sit,zero").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            var seq = new List<object>(); int fi = 0;
            for (int k = 0; k + 1 < keys.Length; k++)
                for (int s = 0; s < frames; s++)
                {
                    float t = (float)s / frames; t = t * t * (3 - 2 * t);
                    var a = table[keys[k]]; var b2 = table[keys[k + 1]]; var m = new float[a.Length];
                    for (int i = 0; i < m.Length; i++) m[i] = Mathf.Lerp(a[i], b2[i], t);
                    var row = new Dictionary<string, object> { { "frame", fi }, { "from", keys[k] }, { "to", keys[k + 1] }, { "t", t } };
                    apply(m, row);
                    row["leg_motion"] = AFLegs.CaptureLegMotion(anim, handler);
                    Vector3[] N; var V = World(garment, out N);
                    var pm = Measure(piece, host, V, N, R, RN, axis);
                    row["piece_edge_stretch_max"] = pm["edge_stretch_max"]; row["piece_behind_host_fraction"] = pm["behind_host_fraction"]; row["piece_fold_overs"] = pm["fold_overs"];
                    if (images)
                    {
                        var bb = AFCapture.Bnds(go); var c = new Vector3(bb.center.x, 0.80f, bb.center.z);
                        var sv = AFCapture.Arg("-afSeqView", "threeq"); var dir = Quaternion.LookRotation(front, Vector3.up) * (sv == "side" ? new Vector3(-1f, 0.05f, 0f) : sv == "side_right" ? new Vector3(1f, 0.05f, 0f) : sv == "threeq_right" ? new Vector3(0.55f, 0.1f, 0.83f) : sv == "back" ? new Vector3(0f, 0.05f, -1f) : sv == "front" ? new Vector3(0f, 0.05f, 1f) : new Vector3(-0.55f, 0.1f, 0.83f));
                        render(Path.Combine(outDir, "seq", fi.ToString("000") + ".png"), "seq", c, 0.80f, dir);
                    }
                    seq.Add(row); fi++;
                }
            log["transition"] = seq;
            // the end of the transition is a standing pose again: correctives must be back at zero
        }
        // every toggle, one at a time: the hidden piece must be INSIDE the body in every pose and no other piece may move
        if (AFCapture.Arg("-afAllToggles", "0") == "1")
        {
            var togNames = Enumerable.Range(0, mesh.blendShapeCount).Select(i => mesh.GetBlendShapeName(i)).Where(n => n.StartsWith("Toggle_") && n.EndsWith("_off")).ToList();
            foreach (var t in togNames) garment.SetBlendShapeWeight(mesh.GetBlendShapeIndex(t), 0);
            toggleOff = new string[0];
            var refs = new Dictionary<string, Vector3[]>();
            foreach (var name in want) { if (!table.ContainsKey(name)) continue; apply(table[name], null); Vector3[] nn; refs[name] = World(garment, out nn); }
            var trows = new List<object>();
            foreach (var t in togNames)
            {
                var mask = ToggleMask(mesh, t); int ti = mesh.GetBlendShapeIndex(t);
                garment.SetBlendShapeWeight(ti, 100); toggleOff = new[] { t };
                foreach (var name in want)
                {
                    if (!table.ContainsKey(name)) continue;
                    apply(table[name], null); refreshBody();
                    Vector3[] nn; var V = World(garment, out nn);
                    int cnt = 0, ins = 0; var lo = new Vector3(float.MaxValue, float.MaxValue, float.MaxValue); var hi = -lo; float other = 0;
                    for (int i = 0; i < V.Length; i++)
                    {
                        if (!mask[i]) { other = Mathf.Max(other, (V[i] - refs[name][i]).magnitude); continue; }
                        cnt++; lo = Vector3.Min(lo, V[i]); hi = Vector3.Max(hi, V[i]);
                        float bd = float.MaxValue; int bj = 0; for (int j = 0; j < BodyV.Length; j++) { float q = (V[i] - BodyV[j]).sqrMagnitude; if (q < bd) { bd = q; bj = j; } }
                        if (Vector3.Dot(V[i] - BodyV[bj], BodyN[bj]) < 0) ins++;
                    }
                    trows.Add(new Dictionary<string, object> { { "toggle", t }, { "pose", name }, { "hidden_vertices", cnt }, { "inside_body_fraction", cnt > 0 ? (double)ins / cnt : 0.0 }, { "bbox_diag_m", cnt > 0 ? (hi - lo).magnitude : 0f }, { "other_pieces_max_move_mm", other * 1000f } });
                }
                garment.SetBlendShapeWeight(ti, 0);
            }
            log["toggles"] = trows;
        }
        log["convention"] = "hip_flexion = angle of thigh (hip->knee) from straight down, + toward the front; knee_flexion = 180 - angle(hip-knee, ankle-knee); edge_stretch = pose edge length / rest edge length of the SAME edge; behind_host = piece vertices behind the nearest host vertex along its normal";
        log["fx_controller"] = ctrlPath; log["toggles_off"] = toggleOff.ToList();
        handler.SetHumanPose(ref rest);
    }
}
