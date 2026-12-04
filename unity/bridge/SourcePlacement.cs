// Opt-in floor-root placement. The source rig and every renderer stay together;
// no vertex, bind pose, shape, bone transform or imported mesh asset is rewritten.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private const float SourceSoleEpsilon = 0.00001f;
        private static void SoleNeed(bool condition, string why)
        {
            if (!condition) throw new InvalidOperationException("source placement: " + why);
        }
        private static bool SoleFinite(float x) => !float.IsNaN(x) && !float.IsInfinity(x);
        private static Vector3 SoleVector(float[] p)
        {
            SoleNeed(p != null && p.Length == 3 && p.All(SoleFinite), "finite vector3 required");
            return new Vector3(p[0],p[1],p[2]);
        }
        private static string SoleRecordPath(string manifestPath, string path)
        {
            SoleNeed(!string.IsNullOrWhiteSpace(path), "measurement path required");
            if (Path.IsPathRooted(path)) return Path.GetFullPath(path);
            var d = new DirectoryInfo(Path.GetDirectoryName(Path.GetFullPath(manifestPath)));
            while (d != null)
            {
                if (File.Exists(Path.Combine(d.FullName,"schema/avatar-build-manifest-0.1.0.schema.json")))
                    return Path.GetFullPath(Path.Combine(d.FullName,path));
                d = d.Parent;
            }
            throw new InvalidOperationException("source placement: cannot resolve repository-relative measurement");
        }
        private static JsonObj ApplySourcePlacement(ref GameObject root, Manifest manifest,
                                                    string manifestPath, string fbxAsset)
        {
            var p = manifest.unity.source_placement;
            if (p == null) return new JsonObj().Set("declared",false);
            try
            {
                SoleNeed(p.measurement != null, "measurement pin required");
                var path = SoleRecordPath(manifestPath,p.measurement.path);
                SoleNeed(Sha256OfAsset(path) == p.measurement.sha256, "measurement hash mismatch");
                var r = JsonUtility.FromJson<MSourceSole>(File.ReadAllText(path,System.Text.Encoding.UTF8));
                SoleNeed(r != null && r.schema == "af-source-sole-plane/1"
                    && r.avatar_id == manifest.avatar.id
                    && r.coordinate_frame == "UNITY_IMPORTED_MODEL_LOCAL_METERS"
                    && r.method == "NEUTRAL_MESH_SOLE_VERTICES", "foreign/unsupported measurement");
                SoleNeed(r.source_fbx_sha256 == Sha256OfAsset(fbxAsset), "imported FBX hash mismatch");
                JsonObj facts;
                root = WrapSourcePlacement(root,r,SoleVector(p.translation),out facts);
                return facts.Set("measurement_path",path).Set("measurement_sha256",p.measurement.sha256)
                    .Set("source_fbx_sha256",r.source_fbx_sha256)
                    .Set("viewpoint_frame","FLOOR_ROOT_LOCAL; descriptor values are not automatically shifted");
            }
            catch (Exception ex)
            {
                Errors.Add("PLACEMENT: " + ex.Message);
                return new JsonObj().Set("declared",true).Set("readback_passed",false).Set("error",ex.Message);
            }
        }

        // Evaluated rest geometry, not conservative Renderer.bounds. BakeMesh
        // applies the existing bind/skin state with all shape weights at zero;
        // useScale=false leaves the Transform conversion to TransformPoint.
        private static Dictionary<Renderer,Vector3[]> SolePoints(GameObject root)
        {
            var all = new Dictionary<Renderer,Vector3[]>();
            foreach (var r in root.GetComponentsInChildren<Renderer>(true))
            {
                Mesh m; Vector3[] v;
                var sk = r as SkinnedMeshRenderer;
                if (sk != null)
                {
                    m = sk.sharedMesh;
                    SoleNeed(m != null && m.isReadable, "readable skinned mesh required: " + r.name);
                    for (var i=0;i<m.blendShapeCount;i++)
                        SoleNeed(sk.GetBlendShapeWeight(i) == 0, "neutral shape weights required: " + r.name);
                    var baked = new Mesh();
                    try { sk.BakeMesh(baked,false); v=baked.vertices; }
                    finally { UnityEngine.Object.DestroyImmediate(baked); }
                }
                else
                {
                    var filter = r.GetComponent<MeshFilter>();
                    SoleNeed(r is MeshRenderer && filter != null && filter.sharedMesh != null
                        && filter.sharedMesh.isReadable,"unsupported/unreadable renderer: " + r.name);
                    m=filter.sharedMesh; v=m.vertices;
                }
                SoleNeed(v.Length>0,"empty mesh: " + r.name);
                for (int i=0;i<v.Length;i++)
                {
                    v[i]=r.transform.TransformPoint(v[i]);
                    SoleNeed(SoleFinite(v[i].x)&&SoleFinite(v[i].y)&&SoleFinite(v[i].z),"nonfinite evaluated geometry");
                }
                all.Add(r,v);
            }
            SoleNeed(all.Count>0,"no mesh geometry");
            return all;
        }
        private static Mesh SoleMesh(Renderer r)
        {
            var sk=r as SkinnedMeshRenderer;
            return sk != null ? sk.sharedMesh : r.GetComponent<MeshFilter>().sharedMesh;
        }
        private static float SoleMin(Dictionary<Renderer,Vector3[]> points) => points.Values.Min(v=>v.Min(p=>p.y));

        private static GameObject WrapSourcePlacement(GameObject source, MSourceSole r,
                                                       Vector3 delta, out JsonObj facts)
        {
            facts=null;
            SoleNeed(source != null && r != null && SoleFinite(r.sole_y),"source and finite sole required");
            SoleNeed(SoleFinite(delta.x)&&SoleFinite(delta.y)&&SoleFinite(delta.z)
                && delta.x==0 && delta.z==0 && Math.Abs((double)delta.y+r.sole_y)<=1e-7,
                "translation contradicts source plane");
            var t=source.transform;
            SoleNeed(t.parent==null && t.localPosition.Equals(Vector3.zero)
                && t.localRotation.Equals(Quaternion.identity) && t.localScale.Equals(Vector3.one),
                "source frame must be neutral, unit scale, parentless");
            var animators=source.GetComponentsInChildren<Animator>(true);
            SoleNeed(animators.Length<=1 && (animators.Length==0 ||
                (animators[0].gameObject==source && animators[0].runtimeAnimatorController==null)),
                "nested/driven Animator not supported");
            SoleNeed(source.GetComponentsInChildren<Animation>(true).Length==0,"legacy animation not supported");
            var before=SolePoints(source); var min=SoleMin(before);
            SoleNeed(Mathf.Abs(min-r.sole_y)<=SourceSoleEpsilon,"actual mesh minimum differs from measured sole");
            SoleNeed(r.supports != null && r.supports.Length==2,"bilateral supports required");
            var sides=new HashSet<string>(); var supportPoints=new List<Vector3>();
            var supportFacts=new List<JsonObj>();
            foreach (var s in r.supports)
            {
                SoleNeed(s!=null && (s.side=="Left"||s.side=="Right") && sides.Add(s.side)
                    && !string.IsNullOrEmpty(s.renderer) && !s.renderer.Contains("\\")
                    && s.renderer.Split('/').All(x=>x!=""&&x!="."&&x!=".."),"invalid bilateral support");
                var point=SoleVector(s.position); supportPoints.Add(point);
                var matches=before.Keys.Where(x=>AnimationUtility.CalculateTransformPath(x.transform,t)==s.renderer).ToArray();
                SoleNeed(matches.Length==1,"support renderer missing/ambiguous: " + s.renderer);
                var distance=before[matches[0]].Min(v=>Vector3.Distance(v,point));
                SoleNeed(distance<=SourceSoleEpsilon,"support is not an actual source vertex: " + s.side);
                supportFacts.Add(new JsonObj().Set("side",s.side).Set("renderer",s.renderer)
                    .Set("vertex_distance_m",distance));
            }
            SoleNeed(supportPoints[0]!=supportPoints[1]
                && Mathf.Abs(supportPoints.Min(p=>p.y)-r.sole_y)<=SourceSoleEpsilon,
                "support plane/side points contradictory");
            var transforms=source.GetComponentsInChildren<Transform>(true);
            var positions=transforms.Select(x=>x.position).ToArray();
            var locals=transforms.Select(x=>x.localPosition).ToArray();
            var rotations=transforms.Select(x=>x.localRotation).ToArray();
            var scales=transforms.Select(x=>x.localScale).ToArray();
            var meshes=before.Keys.ToDictionary(x=>x,SoleMesh);
            var skinned=before.Keys.OfType<SkinnedMeshRenderer>().ToArray();
            var bones=skinned.Select(x=>x.bones).ToArray();
            var roots=skinned.Select(x=>x.rootBone).ToArray();
            // Remove only the undriven importer Animator: BuildHumanoid creates
            // the single runtime Animator on the new avatar root immediately.
            bool importerAnimatorRemoved=animators.Length==1;
            if (importerAnimatorRemoved) UnityEngine.Object.DestroyImmediate(animators[0]);
            var wrapper=new GameObject("AF_SourceFloorRoot");
            try
            {
                t.SetParent(wrapper.transform,false); t.localPosition=delta;
                var after=SolePoints(wrapper);
                SoleNeed(after.Count==before.Count && Mathf.Abs(SoleMin(after))<=SourceSoleEpsilon,
                    "floor readback failed");
                foreach (var pair in before)
                {
                    SoleNeed(after.ContainsKey(pair.Key) && SoleMesh(pair.Key)==meshes[pair.Key]
                        && after[pair.Key].Length==pair.Value.Length,"renderer/mesh identity changed");
                    for(int i=0;i<pair.Value.Length;i++)
                        SoleNeed(Vector3.Distance(pair.Value[i]+delta,after[pair.Key][i])<=SourceSoleEpsilon,
                            "evaluated geometry did not translate rigidly");
                }
                for(int i=0;i<transforms.Length;i++)
                    SoleNeed(Vector3.Distance(transforms[i].position,positions[i]+delta)<=SourceSoleEpsilon
                        && (transforms[i]==t || transforms[i].localPosition.Equals(locals[i]))
                        && transforms[i].localRotation==rotations[i] && transforms[i].localScale==scales[i],
                        "rig transform readback failed");
                for(int i=0;i<skinned.Length;i++)
                    SoleNeed(skinned[i].bones.SequenceEqual(bones[i]) && skinned[i].rootBone==roots[i],"skin bone references changed");
                facts=new JsonObj().Set("declared",true).Set("readback_passed",true)
                    .Set("method","MEASURED_SOURCE_SOLE_FLOOR_ROOT")
                    .Set("source_frame_name",source.name).Set("source_sole_y",r.sole_y)
                    .Set("translation_x",delta.x).Set("translation_y",delta.y).Set("translation_z",delta.z)
                    .Set("actual_min_y_before",min).Set("actual_min_y_after",SoleMin(after))
                    .Set("renderer_count",before.Count).Set("transform_count",transforms.Length)
                    .Set("same_mesh_assets",true).Set("same_skin_bone_references",true)
                    .Set("local_descendant_transforms_preserved",true).Set("shape_defaults_zero",true)
                    .Set("importer_animator_removed",importerAnimatorRemoved).SetObjects("supports",supportFacts);
                return wrapper;
            }
            catch
            {
                t.SetParent(null,false); t.localPosition=Vector3.zero;
                UnityEngine.Object.DestroyImmediate(wrapper);
                throw;
            }
        }
    }
}
