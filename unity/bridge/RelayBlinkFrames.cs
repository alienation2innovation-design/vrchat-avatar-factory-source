// Explicit Relay four-pose Blink conversion. This pure mesh operation never
// edits its input or a renderer. Assembly must opt in and bind the exact source.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;
using VRC.SDK3.Avatars.Components;

namespace AvatarFactory
{
    [Serializable] public class MRelayBlinkDeclaration
    {
        public MSourcePlacementPin export_receipt;
        public string renderer, output_mesh_asset;
    }
    [Serializable] public class MRelayBlinkFile { public string role, path, sha256; }
    [Serializable] public class MRelayBlinkPose { public int weight; public string source_shape, coordinate_sha256; }
    [Serializable] public class MRelayBlinkContract
    {
        public string schema, mesh, final_shape, coordinate_encoding, runtime_binding;
        public bool acceptance_gate;
        public MRelayBlinkPose[] frames;
    }
    [Serializable] public class MRelayBlinkBinding
    {
        public string schema, product, lineage_id, renderer, output_mesh_asset, digest;
        public MRelayBlinkContract source_contract;
        public MRelayBlinkFile[] files;
    }
    public static partial class Bridge
    {
        private static MRelayBlinkBinding VerifyRelayBlinkBinding(Manifest manifest, string fbxAsset)
        {
            var declaration=manifest.unity.relay_blink_frames;
            var b=manifest.relay_blink_binding;
            if(declaration==null)
            {
                BlinkFrameNeed(b==null,"binding without declaration"); return null;
            }
            BlinkFrameNeed(b!=null && manifest.avatar.id=="relay" && b.schema=="af-relay-blink-binding/1"
                && b.product=="relay" && b.lineage_id=="relay-v1" && b.renderer=="Relay_Body"
                && declaration.renderer==b.renderer && declaration.output_mesh_asset==b.output_mesh_asset,
                "missing/foreign host binding");
            BlinkFrameNeed(b.output_mesh_asset!=null && Regex.IsMatch(b.output_mesh_asset,
                @"\AAssets/AvatarFactory/Derived/RelayBlink/relay/[A-Za-z0-9_-]+\.asset\z"),"unsupported derived path");
            var eye=manifest.descriptor==null?null:manifest.descriptor.eye_look;
            BlinkFrameNeed(eye!=null && eye.enabled && eye.eyelid_type=="Blendshapes"
                && eye.eyelids_mesh==b.renderer && eye.blink_blend_shape=="Blink","descriptor does not bind Blink");
            var c=b.source_contract;
            BlinkFrameNeed(c!=null && c.schema=="af-relay-blink-frames/1" && c.mesh==b.renderer
                && c.final_shape=="Blink" && c.coordinate_encoding=="BLENDER_LOCAL_FLOAT32_POSITIONS"
                && c.runtime_binding=="NOT_BOUND" && !c.acceptance_gate && c.frames!=null && c.frames.Length==4,
                "unsupported coordinate contract");
            var names=new[]{"AF_Blink_025","AF_Blink_050","AF_Blink_075","Blink"};
            var lines=new List<string>{b.schema,b.product,b.lineage_id,b.renderer,b.output_mesh_asset};
            for(int i=0;i<4;i++)
            {
                var pose=c.frames[i];
                BlinkFrameNeed(pose!=null && pose.weight==25*(i+1) && pose.source_shape==names[i]
                    && BlinkDigestValid(pose.coordinate_sha256),"invalid ordered source frame");
                lines.Add(pose.weight.ToString(System.Globalization.CultureInfo.InvariantCulture)+"|"+pose.source_shape+"|"+pose.coordinate_sha256);
            }
            var roles=new[]{"export_profile","export_proof","export_receipt","export_report","rig_profile","rig_proof","rig_receipt","rig_report","source_blend","source_fbx"};
            BlinkFrameNeed(b.files!=null && b.files.Length==roles.Length,"exact file inventory required");
            for(int i=0;i<roles.Length;i++)
            {
                var file=b.files[i];
                BlinkFrameNeed(file!=null && file.role==roles[i] && !string.IsNullOrEmpty(file.path)
                    && Path.IsPathRooted(file.path) && BlinkDigestValid(file.sha256)
                    && File.Exists(file.path) && Sha256OfAsset(file.path)==file.sha256,
                    "missing/changed bound file: "+roles[i]);
                lines.Add(file.role+"|"+file.path+"|"+file.sha256);
            }
            string digest;
            using(var h=SHA256.Create()) digest=BitConverter.ToString(h.ComputeHash(
                Encoding.UTF8.GetBytes(string.Join("\n",lines)))).Replace("-","").ToLowerInvariant();
            BlinkFrameNeed(digest==b.digest,"binding digest mismatch");
            BlinkFrameNeed(declaration.export_receipt!=null && declaration.export_receipt.sha256==b.files[2].sha256,
                "declaration receipt mismatch");
            if(fbxAsset!=null)
                BlinkFrameNeed(Sha256OfAsset(fbxAsset)==b.files[9].sha256,"staged FBX differs from verified export");
            return b;
        }
        private static bool BlinkDigestValid(string value) => value!=null && Regex.IsMatch(value,@"\A[0-9a-f]{64}\z");

        private static JsonObj ApplyRelayBlinkFrames(GameObject root, Manifest manifest, string fbxAsset)
        {
            var b=VerifyRelayBlinkBinding(manifest,fbxAsset);
            if(b==null) return new JsonObj().Set("declared",false);
            var renderer=FindSkinnedMesh(root,b.renderer);
            BlinkFrameNeed(renderer!=null && renderer.sharedMesh!=null,"original renderer missing or ambiguous");
            var source=renderer.sharedMesh;
            BlinkFrameNeed(AssetDatabase.GetAssetPath(source)==fbxAsset,"renderer is not the staged source mesh");
            var weights=new Dictionary<string,float>();
            for(int i=0;i<source.blendShapeCount;i++)
            {
                var name=source.GetBlendShapeName(i); float weight=renderer.GetBlendShapeWeight(i);
                BlinkFrameNeed(BlinkFrameFinite(weight) && (!name.StartsWith("AF_Blink",StringComparison.Ordinal)||weight==0),
                    "nonfinite weight or active helper pose");
                weights.Add(name,weight);
            }
            Mesh merged=null;
            bool persisted=false;
            try
            {
                var saved=AssetDatabase.LoadAssetAtPath<Mesh>(b.output_mesh_asset);
                bool reused=saved!=null;
                if(reused)
                {
                    // Repeat assembly is allowed only when the existing asset
                    // exactly equals this source's expected four-frame result.
                    // Validate source inventory before checking the saved mesh.
                    merged=MergeRelayBlinkFrames(source);
                    VerifyRelayBlinkMesh(source,saved);
                }
                else
                {
                    BlinkFrameNeed(!File.Exists(b.output_mesh_asset) && !File.Exists(b.output_mesh_asset+".meta")
                        && AssetDatabase.LoadMainAssetAtPath(b.output_mesh_asset)==null,"existing derived asset is not a mesh");
                    merged=MergeRelayBlinkFrames(source);
                }
                // Rehash after mesh preparation, immediately before the first write.
                VerifyRelayBlinkBinding(manifest,fbxAsset);
                if(!reused)
                {
                    EnsureFolder(Path.GetDirectoryName(b.output_mesh_asset));
                    AssetDatabase.CreateAsset(merged,b.output_mesh_asset);persisted=true;
                    AssetDatabase.SaveAssets();
                    AssetDatabase.ImportAsset(b.output_mesh_asset,ImportAssetOptions.ForceUpdate);
                    saved=AssetDatabase.LoadAssetAtPath<Mesh>(b.output_mesh_asset);
                }
                BlinkFrameNeed(saved!=null,"derived mesh failed to reload");
                VerifyRelayBlinkMesh(source,saved);
                renderer.sharedMesh=saved;
                for(int i=0;i<saved.blendShapeCount;i++) renderer.SetBlendShapeWeight(i,weights[saved.GetBlendShapeName(i)]);
                EditorUtility.SetDirty(renderer);
                return new JsonObj().Set("declared",true).Set("binding_digest",b.digest)
                    .Set("source_fbx_sha256",b.files[9].sha256).Set("mesh_asset",b.output_mesh_asset)
                    .Set("mesh_sha256",Sha256OfAsset(b.output_mesh_asset)).Set("saved_mesh_verified",true)
                    .Set("existing_asset_reused",reused)
                    .Set("runtime_verified",false).Set("acceptance_gate",false);
            }
            finally { if(!persisted && merged!=null) UnityEngine.Object.DestroyImmediate(merged); }
        }

        private static void BlinkSame<T>(IEnumerable<T> a, IEnumerable<T> b, string stream)
        { BlinkFrameNeed(a.SequenceEqual(b),"saved mesh changed "+stream); }

        private static void VerifyRelayBlinkMesh(Mesh source, Mesh saved)
        {
            BlinkSame(source.vertices,saved.vertices,"positions");
            BlinkSame(source.normals,saved.normals,"normals");
            BlinkSame(source.tangents,saved.tangents,"tangents");
            BlinkSame(source.colors,saved.colors,"colors");
            BlinkSame(source.bindposes,saved.bindposes,"bindposes");
            BlinkFrameNeed(source.bounds==saved.bounds && source.indexFormat==saved.indexFormat
                && source.subMeshCount==saved.subMeshCount,"saved base mesh metadata changed");
            BlinkSame(source.GetVertexAttributes(),saved.GetVertexAttributes(),"vertex attribute layout");
            for(int i=0;i<source.subMeshCount;i++)
            {
                BlinkFrameNeed(source.GetTopology(i)==saved.GetTopology(i)
                    && source.GetBaseVertex(i)==saved.GetBaseVertex(i),"saved submesh metadata changed");
                BlinkSame(source.GetIndices(i,false),saved.GetIndices(i,false),"submesh indices");
            }
            var left=new List<Vector4>();var right=new List<Vector4>();
            for(int i=0;i<8;i++)
            {
                source.GetUVs(i,left);saved.GetUVs(i,right);BlinkSame(left,right,"UV"+i);
                left.Clear();right.Clear();
            }
            // Borrowed mesh-owned native views; do not dispose them.
            BlinkSame(source.GetBonesPerVertex(),saved.GetBonesPerVertex(),"bones per vertex");
            BlinkSame(source.GetAllBoneWeights(),saved.GetAllBoneWeights(),"all bone weights");
            var names=new[]{"AF_Blink_025","AF_Blink_050","AF_Blink_075","Blink"};
            var wanted=Enumerable.Range(0,source.blendShapeCount).Select(source.GetBlendShapeName)
                .Where(n=>!n.StartsWith("AF_Blink",StringComparison.Ordinal)).ToArray();
            BlinkSame(wanted,Enumerable.Range(0,saved.blendShapeCount).Select(saved.GetBlendShapeName),"shape inventory");
            foreach(var name in wanted)
            {
                int target=saved.GetBlendShapeIndex(name), count=name=="Blink"?4:source.GetBlendShapeFrameCount(source.GetBlendShapeIndex(name));
                BlinkFrameNeed(saved.GetBlendShapeFrameCount(target)==count,"saved frame count differs");
                for(int f=0;f<count;f++)
                {
                    int origin=source.GetBlendShapeIndex(name=="Blink"?names[f]:name), originFrame=name=="Blink"?0:f;
                    float weight=name=="Blink"?25*(f+1):source.GetBlendShapeFrameWeight(origin,originFrame);
                    BlinkFrameNeed(saved.GetBlendShapeFrameWeight(target,f)==weight,"saved frame weight differs");
                    var a=new Vector3[source.vertexCount];var n=new Vector3[a.Length];var t=new Vector3[a.Length];
                    var b=new Vector3[a.Length];var bn=new Vector3[a.Length];var bt=new Vector3[a.Length];
                    source.GetBlendShapeFrameVertices(origin,originFrame,a,n,t);saved.GetBlendShapeFrameVertices(target,f,b,bn,bt);
                    BlinkSame(a,b,"shape positions");BlinkSame(n,bn,"shape normals");BlinkSame(t,bt,"shape tangents");
                }
            }
        }

        private static JsonObj VerifySavedRelayBlink(Manifest manifest)
        {
            if(manifest.unity.relay_blink_frames==null) return new JsonObj().Set("declared",false);
            var b=VerifyRelayBlinkBinding(manifest,null);
            var root=PrefabUtility.LoadPrefabContents(manifest.unity.prefab);
            try
            {
                var renderer=FindSkinnedMesh(root,b.renderer);
                BlinkFrameNeed(renderer!=null && renderer.sharedMesh!=null
                    && AssetDatabase.GetAssetPath(renderer.sharedMesh)==b.output_mesh_asset,"saved prefab mesh binding differs");
                var mesh=renderer.sharedMesh;int blink=mesh.GetBlendShapeIndex("Blink");
                BlinkFrameNeed(blink>=0 && mesh.GetBlendShapeFrameCount(blink)==4,"saved Blink frames missing");
                for(int i=0;i<4;i++) BlinkFrameNeed(mesh.GetBlendShapeFrameWeight(blink,i)==25*(i+1),"saved Blink weights differ");
                BlinkFrameNeed(Enumerable.Range(0,mesh.blendShapeCount).All(i=>!mesh.GetBlendShapeName(i).StartsWith("AF_Blink",StringComparison.Ordinal)),"saved helper survived");
                var descriptor=root.GetComponent<VRCAvatarDescriptor>();
                BlinkFrameNeed(descriptor!=null && descriptor.enableEyeLook,"saved eye look disabled");
                var eye=descriptor.customEyeLookSettings;
                BlinkFrameNeed(eye.eyelidType==VRCAvatarDescriptor.EyelidType.Blendshapes
                    && eye.eyelidsSkinnedMesh==renderer && eye.eyelidsBlendshapes!=null
                    && eye.eyelidsBlendshapes.Length==3 && eye.eyelidsBlendshapes[0]==blink,"saved descriptor Blink binding differs");
                return new JsonObj().Set("declared",true).Set("saved_prefab_verified",true)
                    .Set("mesh_asset",b.output_mesh_asset).Set("mesh_sha256",Sha256OfAsset(b.output_mesh_asset))
                    .Set("blink_index",blink).Set("descriptor_bound",true).Set("runtime_verified",false).Set("acceptance_gate",false);
            }
            finally { PrefabUtility.UnloadPrefabContents(root); }
        }
        private sealed class RelayBlinkFrame
        {
            public float Weight;
            public Vector3[] Positions, Normals, Tangents;
        }
        private sealed class RelayBlinkShape
        {
            public string Name;
            public readonly List<RelayBlinkFrame> Frames = new List<RelayBlinkFrame>();
        }
        private static void BlinkFrameNeed(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException("Relay Blink frames: " + message);
        }
        private static bool BlinkFrameFinite(float x) => !float.IsNaN(x) && !float.IsInfinity(x);
        private static void BlinkFrameFinite3(Vector3[] values, string stream)
        {
            foreach(var v in values)
                BlinkFrameNeed(BlinkFrameFinite(v.x) && BlinkFrameFinite(v.y) && BlinkFrameFinite(v.z),
                    "nonfinite " + stream);
        }
        private static void BlinkFrameFiniteBase(Mesh mesh)
        {
            BlinkFrameFinite3(mesh.vertices,"base positions");
            BlinkFrameFinite3(mesh.normals,"base normals");
            foreach(var v in mesh.tangents)
                BlinkFrameNeed(BlinkFrameFinite(v.x)&&BlinkFrameFinite(v.y)&&BlinkFrameFinite(v.z)&&BlinkFrameFinite(v.w),
                    "nonfinite base tangents");
            var uv=new List<Vector4>();
            for(int channel=0;channel<8;channel++)
            {
                mesh.GetUVs(channel,uv);
                foreach(var v in uv)
                    BlinkFrameNeed(BlinkFrameFinite(v.x)&&BlinkFrameFinite(v.y)&&BlinkFrameFinite(v.z)&&BlinkFrameFinite(v.w),
                        "nonfinite UV channel " + channel);
                uv.Clear();
            }
            foreach(var c in mesh.colors)
                BlinkFrameNeed(BlinkFrameFinite(c.r)&&BlinkFrameFinite(c.g)&&BlinkFrameFinite(c.b)&&BlinkFrameFinite(c.a),
                    "nonfinite vertex color");
            foreach(var bind in mesh.bindposes)
                for(int i=0;i<16;i++) BlinkFrameNeed(BlinkFrameFinite(bind[i]),"nonfinite bind pose");
            // Unity 2022.3 returns an Allocator.None read-only view owned by
            // the mesh. Never Dispose that borrowed native memory.
            var weights=mesh.GetAllBoneWeights();
            for(int i=0;i<weights.Length;i++) BlinkFrameNeed(BlinkFrameFinite(weights[i].weight),"nonfinite bone weight");
            BlinkFrameFinite3(new[]{mesh.bounds.center,mesh.bounds.extents},"mesh bounds");
        }

        private static Mesh MergeRelayBlinkFrames(Mesh source)
        {
            BlinkFrameNeed(source!=null && source.isReadable && source.vertexCount>0,
                "readable nonempty source mesh required");
            var names=new[]{"AF_Blink_025","AF_Blink_050","AF_Blink_075","Blink"};
            var expected=new HashSet<string>(names,StringComparer.Ordinal);
            var byName=new Dictionary<string,RelayBlinkShape>(StringComparer.Ordinal);
            var ordered=new List<RelayBlinkShape>();
            BlinkFrameFiniteBase(source);
            // Read and validate every frame before allocating a derived mesh.
            // Unrelated multi-frame visemes/emotions are not flattened.
            for(int s=0;s<source.blendShapeCount;s++)
            {
                var name=source.GetBlendShapeName(s);
                BlinkFrameNeed(!string.IsNullOrEmpty(name)&&!byName.ContainsKey(name),"empty/duplicate shape name");
                BlinkFrameNeed(!name.StartsWith("AF_Blink",StringComparison.Ordinal)||expected.Contains(name),
                    "unknown helper " + name);
                var shape=new RelayBlinkShape {Name=name};
                int count=source.GetBlendShapeFrameCount(s);
                BlinkFrameNeed(count>0,"shape without frames: " + name);
                float previous=float.NegativeInfinity;
                for(int f=0;f<count;f++)
                {
                    float weight=source.GetBlendShapeFrameWeight(s,f);
                    BlinkFrameNeed(BlinkFrameFinite(weight)&&weight>previous,"invalid frame weights: " + name);
                    previous=weight;
                    var frame=new RelayBlinkFrame {Weight=weight,Positions=new Vector3[source.vertexCount],
                        Normals=new Vector3[source.vertexCount],Tangents=new Vector3[source.vertexCount]};
                    source.GetBlendShapeFrameVertices(s,f,frame.Positions,frame.Normals,frame.Tangents);
                    BlinkFrameFinite3(frame.Positions,name + " position deltas");
                    BlinkFrameFinite3(frame.Normals,name + " normal deltas");
                    BlinkFrameFinite3(frame.Tangents,name + " tangent deltas");
                    shape.Frames.Add(frame);
                }
                byName.Add(name,shape); ordered.Add(shape);
            }
            foreach(var name in names)
                BlinkFrameNeed(byName.ContainsKey(name) && byName[name].Frames.Count==1
                    && byName[name].Frames[0].Weight==100f,
                    "exact single 100-weight source pose required: " + name);

            // Instantiate preserves all base vertex streams, all UV channels,
            // index/submesh data, skin weights, bind poses and bounds. Only the
            // clone's shape table is rebuilt; no normals or tangents recomputed.
            Mesh result=UnityEngine.Object.Instantiate(source);
            try
            {
                result.name=source.name + "-af-blink-frames";
                result.ClearBlendShapes();
                foreach(var shape in ordered)
                {
                    if(shape.Name.StartsWith("AF_Blink",StringComparison.Ordinal)) continue;
                    if(shape.Name=="Blink")
                    {
                        for(int i=0;i<names.Length;i++)
                        {
                            var frame=byName[names[i]].Frames[0];
                            // These are complete authored poses, not fractions
                            // of Blink100. Add unchanged deltas at their weights.
                            result.AddBlendShapeFrame("Blink",25f*(i+1),frame.Positions,frame.Normals,frame.Tangents);
                        }
                    }
                    else foreach(var frame in shape.Frames)
                        result.AddBlendShapeFrame(shape.Name,frame.Weight,frame.Positions,frame.Normals,frame.Tangents);
                }
                result.bounds=source.bounds;
                return result;
            }
            catch
            {
                UnityEngine.Object.DestroyImmediate(result);
                throw;
            }
        }
    }
}
