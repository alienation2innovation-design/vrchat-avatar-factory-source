using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using AfBridgeTests.Support;
using AvatarFactory;
using NUnit.Framework;
using UnityEditor;
using UnityEngine;

namespace AfBridgeTests.Facial
{
    // Native Unity mesh behavior, including interpolation between authored poses.
    public class BlinkFramesTests
    {
        readonly List<UnityEngine.Object> owned = new List<UnityEngine.Object>();
        readonly List<string> assets = new List<string>();
        string temp;

        Mesh Source(bool omitHalf = false, bool extraHelper = false, bool wrongHalfWeight = false,
                    bool nonfiniteNormal = false)
        {
            var m = new Mesh { name = "BlinkSource" };
            owned.Add(m);
            m.vertices = new[] { Vector3.zero, Vector3.right, Vector3.up };
            m.normals = new[] { Vector3.forward, Vector3.forward, Vector3.forward };
            m.tangents = new[] { new Vector4(1,0,0,1), new Vector4(1,0,0,1), new Vector4(1,0,0,1) };
            m.uv = new[] { Vector2.zero, Vector2.right, Vector2.up };
            m.colors = new[] { Color.red, Color.green, Color.blue };
            m.triangles = new[] { 0,1,2 };
            m.bindposes = new[] { Matrix4x4.identity };
            m.boneWeights = new[] { Weight(), Weight(), Weight() };
            Frame(m,"vrc.v_aa",40, new Vector3(0,.04f,0));
            Frame(m,"vrc.v_aa",100,new Vector3(0,.09f,0));
            Frame(m,"AF_Blink_025",100,new Vector3(.1f,.02f,0));
            if(!omitHalf) Frame(m,"AF_Blink_050",wrongHalfWeight?50:100,new Vector3(.5f,.03f,0));
            Frame(m,"Blink",100,new Vector3(1,.05f,0));
            Frame(m,"exp_happy",100,new Vector3(0,.01f,0));
            Frame(m,"AF_Blink_075",100,new Vector3(.8f,.04f,0),nonfiniteNormal);
            if(extraHelper) Frame(m,"AF_Blink_037",100,Vector3.zero);
            return m;
        }

        static BoneWeight Weight() { return new BoneWeight { boneIndex0=0,weight0=1 }; }
        static void Frame(Mesh m,string name,float weight,Vector3 value,bool nonfiniteNormal=false)
        {
            m.AddBlendShapeFrame(name,weight,new[]{value,Vector3.zero,Vector3.zero},
                new[]{nonfiniteNormal?new Vector3(float.NaN,0,0):value*.01f,Vector3.zero,Vector3.zero},
                new[]{value*.02f,Vector3.zero,Vector3.zero});
        }
        Mesh Merge(Mesh m)
        {
            var result=LiveBridge.Fn<Func<Mesh,Mesh>>("MergeRelayBlinkFrames")(m);
            owned.Add(result); return result;
        }
        static Vector3[] Read(Mesh m,string key,int frame,int stream=0)
        {
            var v=new Vector3[m.vertexCount]; var n=new Vector3[m.vertexCount]; var t=new Vector3[m.vertexCount];
            m.GetBlendShapeFrameVertices(m.GetBlendShapeIndex(key),frame,v,n,t);
            return stream==0?v:stream==1?n:t;
        }
        [TearDown] public void Clean()
        {
            foreach(var o in owned) if(o!=null) UnityEngine.Object.DestroyImmediate(o);
            owned.Clear();
            foreach(var path in assets) AssetDatabase.DeleteAsset(path);
            assets.Clear();
            if(temp!=null && Directory.Exists(temp)) Directory.Delete(temp,true);
            temp=null;
        }

        [Test]
        public void MergesAuthoredPosesWithoutScalingTheirDeltas()
        {
            var source=Source(); var merged=Merge(source);
            Assert.AreNotSame(source,merged);
            Assert.AreEqual(6,source.blendShapeCount);
            Assert.AreEqual(3,merged.blendShapeCount);
            var index=merged.GetBlendShapeIndex("Blink");
            Assert.AreEqual(4,merged.GetBlendShapeFrameCount(index));
            var names=new[]{"AF_Blink_025","AF_Blink_050","AF_Blink_075","Blink"};
            for(int f=0;f<4;f++)
            {
                Assert.AreEqual((f+1)*25,merged.GetBlendShapeFrameWeight(index,f));
                for(int stream=0;stream<3;stream++)
                    CollectionAssert.AreEqual(Read(source,names[f],0,stream),Read(merged,"Blink",f,stream));
            }
            Assert.AreEqual(-1,merged.GetBlendShapeIndex("AF_Blink_025"));
        }

        [Test]
        public void KeepsBaseMeshSkinningAndUnrelatedMultiFrameShapes()
        {
            var source=Source(); var merged=Merge(source);
            CollectionAssert.AreEqual(source.vertices,merged.vertices);
            CollectionAssert.AreEqual(source.normals,merged.normals);
            CollectionAssert.AreEqual(source.tangents,merged.tangents);
            CollectionAssert.AreEqual(source.uv,merged.uv);
            CollectionAssert.AreEqual(source.colors,merged.colors);
            CollectionAssert.AreEqual(source.triangles,merged.triangles);
            CollectionAssert.AreEqual(source.boneWeights,merged.boneWeights);
            CollectionAssert.AreEqual(source.bindposes,merged.bindposes);
            Assert.AreEqual(source.bounds,merged.bounds);
            foreach(var key in new[]{"vrc.v_aa","exp_happy"})
            {
                int si=source.GetBlendShapeIndex(key),di=merged.GetBlendShapeIndex(key);
                Assert.AreEqual(source.GetBlendShapeFrameCount(si),merged.GetBlendShapeFrameCount(di));
                for(int f=0;f<source.GetBlendShapeFrameCount(si);f++)
                {
                    Assert.AreEqual(source.GetBlendShapeFrameWeight(si,f),merged.GetBlendShapeFrameWeight(di,f));
                    for(int stream=0;stream<3;stream++) CollectionAssert.AreEqual(Read(source,key,f,stream),Read(merged,key,f,stream));
                }
            }
        }

        [Test]
        public void NativeSkinnerUsesIntermediateTrajectoryAndResets()
        {
            var merged=Merge(Source()); var go=new GameObject("BlinkBake"); owned.Add(go);
            var renderer=go.AddComponent<SkinnedMeshRenderer>(); renderer.sharedMesh=merged;
            renderer.bones=new[]{go.transform}; renderer.rootBone=go.transform;
            var baked=new Mesh(); owned.Add(baked); int blink=merged.GetBlendShapeIndex("Blink");
            var weights=new[]{12.5f,25f,37.5f,50f,62.5f,75f,87.5f,100f,0f};
            var expected=new[]{.05f,.1f,.3f,.5f,.65f,.8f,.9f,1f,0f};
            for(int i=0;i<weights.Length;i++)
            {
                renderer.SetBlendShapeWeight(blink,weights[i]); renderer.BakeMesh(baked);
                Assert.That(baked.vertices[0].x,Is.EqualTo(expected[i]).Within(1e-6),"weight "+weights[i]);
            }
        }

        [Test]
        public void MissingIntermediateIsRefusedWithoutChangingSource()
        {
            var source=Source(omitHalf:true); var before=source.vertices;
            Assert.Throws<InvalidOperationException>(()=>Merge(source));
            Assert.AreEqual(5,source.blendShapeCount); CollectionAssert.AreEqual(before,source.vertices);
        }
        [Test]
        public void UnrecognizedHelperCannotSilentlySurviveAsRuntimeShape()
        { Assert.Throws<InvalidOperationException>(()=>Merge(Source(extraHelper:true))); }
        [Test]
        public void AlreadyMergedInputIsRefused()
        { var merged=Merge(Source()); Assert.Throws<InvalidOperationException>(()=>Merge(merged)); }

        [Test]
        public void RefusesWrongHelperWeightAndNonfiniteDeltaNormals()
        {
            Assert.Throws<InvalidOperationException>(()=>Merge(Source(wrongHalfWeight:true)));
            // Pinned Unity drops/sanitizes NaN normal deltas at AddBlendShapeFrame;
            // that API cannot construct a reliable malformed native-mesh fixture.
            // Exercise the actual merger's stream validator directly instead.
            var validate=LiveBridge.Fn<Action<Vector3[],string>>("BlinkFrameFinite3");
            Assert.Throws<InvalidOperationException>(()=>validate(new[]{new Vector3(float.NaN,0,0)},"normal deltas"));
            Assert.Throws<InvalidOperationException>(()=>validate(new[]{new Vector3(0,float.PositiveInfinity,0)},"tangent deltas"));
        }

        [Test]
        public void RefusesNullAndUnreadableMeshes()
        {
            Assert.Throws<InvalidOperationException>(()=>Merge(null));
            var source=Source();source.UploadMeshData(true);
            Assert.IsFalse(source.isReadable);
            Assert.Throws<InvalidOperationException>(()=>Merge(source));
        }

        [Test]
        public void KeepsAdditionalUVChannelsAndSubmeshTopology()
        {
            var source=Source();var uv=new List<Vector4>{new Vector4(1,2,3,4),new Vector4(5,6,7,8),new Vector4(9,10,11,12)};
            source.SetUVs(7,uv);source.subMeshCount=2;
            source.SetIndices(new[]{0,1,2},MeshTopology.Triangles,0,false);
            source.SetIndices(new[]{2,1},MeshTopology.Lines,1,false);
            var merged=Merge(source);var result=new List<Vector4>();merged.GetUVs(7,result);
            CollectionAssert.AreEqual(uv,result);
            Assert.AreEqual(source.subMeshCount,merged.subMeshCount);
            for(int i=0;i<source.subMeshCount;i++)
            {
                Assert.AreEqual(source.GetTopology(i),merged.GetTopology(i));
                CollectionAssert.AreEqual(source.GetIndices(i),merged.GetIndices(i));
            }
        }

        static string Hash(string path)
        {
            using(var sha=SHA256.Create()) using(var f=File.OpenRead(path))
                return BitConverter.ToString(sha.ComputeHash(f)).Replace("-","").ToLowerInvariant();
        }
        Manifest Binding(string sourceAsset)
        {
            temp=Path.Combine(Path.GetTempPath(),"af-blink-test-"+Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(temp);
            var roles=new[]{"export_profile","export_proof","export_receipt","export_report","rig_profile","rig_proof","rig_receipt","rig_report","source_blend","source_fbx"};
            var files=roles.Select(role=> {
                string path=role=="source_fbx"?Path.GetFullPath(sourceAsset):Path.Combine(temp,role+".json");
                if(role!="source_fbx") File.WriteAllText(path,"synthetic binding test; no source acceptance");
                return new MRelayBlinkFile {role=role,path=path.Replace('\\','/'),sha256=Hash(path)};
            }).ToArray();
            var output="Assets/AvatarFactory/Derived/RelayBlink/relay/test-"+Guid.NewGuid().ToString("N")+".asset";
            assets.Add(output);
            var b=new MRelayBlinkBinding {schema="af-relay-blink-binding/1",product="relay",lineage_id="relay-v1",renderer="Relay_Body",output_mesh_asset=output,files=files,
                source_contract=new MRelayBlinkContract {schema="af-relay-blink-frames/1",mesh="Relay_Body",final_shape="Blink",coordinate_encoding="BLENDER_LOCAL_FLOAT32_POSITIONS",runtime_binding="NOT_BOUND",acceptance_gate=false,
                    frames=new[]{"AF_Blink_025","AF_Blink_050","AF_Blink_075","Blink"}.Select((n,i)=>new MRelayBlinkPose {weight=(i+1)*25,source_shape=n,coordinate_sha256=new string((char)('a'+i),64)}).ToArray()}};
            var lines=new List<string>{b.schema,b.product,b.lineage_id,b.renderer,b.output_mesh_asset};
            lines.AddRange(b.source_contract.frames.Select(x=>x.weight+"|"+x.source_shape+"|"+x.coordinate_sha256));
            lines.AddRange(files.Select(x=>x.role+"|"+x.path+"|"+x.sha256));
            using(var h=SHA256.Create()) b.digest=BitConverter.ToString(h.ComputeHash(Encoding.UTF8.GetBytes(string.Join("\n",lines)))).Replace("-","").ToLowerInvariant();
            return new Manifest {avatar=new MAvatar {id="relay"},relay_blink_binding=b,
                unity=new MUnity {relay_blink_frames=new MRelayBlinkDeclaration {renderer="Relay_Body",output_mesh_asset=output,export_receipt=new MSourcePlacementPin {path=files[2].path,sha256=files[2].sha256}}},
                descriptor=new MDescriptor {eye_look=new MEyeLook {enabled=true,eyelid_type="Blendshapes",eyelids_mesh="Relay_Body",blink_blend_shape="Blink"}}};
        }
        string PersistSource(Mesh mesh)
        {
            string path="Assets/blink-source-test-"+Guid.NewGuid().ToString("N")+".asset";
            owned.Remove(mesh); assets.Add(path); AssetDatabase.CreateAsset(mesh,path); AssetDatabase.SaveAssets(); return path;
        }
        GameObject Body(Mesh source)
        {
            var root=new GameObject("RelayTest");owned.Add(root);
            var body=new GameObject("Relay_Body");body.transform.SetParent(root.transform,false);
            var skin=body.AddComponent<SkinnedMeshRenderer>();skin.sharedMesh=source;
            skin.bones=new[]{root.transform};skin.rootBone=root.transform;
            return root;
        }
        [Test]
        public void AssemblyPersistsDerivedMeshOnOriginalRendererAndReloadsFrames()
        {
            var source=Source();string input=PersistSource(source);var manifest=Binding(input);var root=Body(source);
            var skin=root.GetComponentInChildren<SkinnedMeshRenderer>();skin.SetBlendShapeWeight(source.GetBlendShapeIndex("exp_happy"),31);
            var material=new Material(Shader.Find("Standard"));owned.Add(material);skin.sharedMaterials=new[]{material};
            var bone=skin.rootBone;var materials=skin.sharedMaterials;
            LiveBridge.Fn<Func<GameObject,Manifest,string,JsonObj>>("ApplyRelayBlinkFrames")(root,manifest,input);
            Assert.AreSame(skin,root.GetComponentInChildren<SkinnedMeshRenderer>());
            Assert.AreSame(bone,skin.rootBone);CollectionAssert.AreEqual(materials,skin.sharedMaterials);
            Assert.AreEqual(31,skin.GetBlendShapeWeight(skin.sharedMesh.GetBlendShapeIndex("exp_happy")));
            Assert.AreEqual(manifest.unity.relay_blink_frames.output_mesh_asset,AssetDatabase.GetAssetPath(skin.sharedMesh));
            var saved=AssetDatabase.LoadAssetAtPath<Mesh>(manifest.unity.relay_blink_frames.output_mesh_asset);
            int blink=saved.GetBlendShapeIndex("Blink");Assert.AreEqual(4,saved.GetBlendShapeFrameCount(blink));
            for(int i=0;i<4;i++) Assert.AreEqual(25*(i+1),saved.GetBlendShapeFrameWeight(blink,i));
            Assert.AreEqual(6,source.blendShapeCount);CollectionAssert.AreEqual(source.vertices,saved.vertices);
            string originalHash=Hash(manifest.unity.relay_blink_frames.output_mesh_asset);
            var repeat=Body(source);
            var repeated=LiveBridge.Fn<Func<GameObject,Manifest,string,JsonObj>>("ApplyRelayBlinkFrames")(repeat,manifest,input);
            Assert.IsTrue(repeated.Got("existing_asset_reused"));
            Assert.AreEqual(originalHash,Hash(manifest.unity.relay_blink_frames.output_mesh_asset));
            var damaged=saved.vertices;damaged[0].x+=1;saved.vertices=damaged;
            EditorUtility.SetDirty(saved);AssetDatabase.SaveAssets();
            string damagedHash=Hash(manifest.unity.relay_blink_frames.output_mesh_asset);
            var retry=Body(source);
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Func<GameObject,Manifest,string,JsonObj>>("ApplyRelayBlinkFrames")(retry,manifest,input));
            Assert.AreSame(source,retry.GetComponentInChildren<SkinnedMeshRenderer>().sharedMesh);
            Assert.AreEqual(damagedHash,Hash(manifest.unity.relay_blink_frames.output_mesh_asset));
        }
        [Test]
        public void AssemblyRehashesEveryInputBeforeChangingRenderer()
        {
            var source=Source();string input=PersistSource(source);var manifest=Binding(input);var root=Body(source);
            foreach(var f in manifest.relay_blink_binding.files)
            {
                byte[] original=File.ReadAllBytes(f.path);File.AppendAllText(f.path,"stale");
                Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Func<GameObject,Manifest,string,JsonObj>>("ApplyRelayBlinkFrames")(root,manifest,input));
                File.WriteAllBytes(f.path,original);
                Assert.AreSame(source,root.GetComponentInChildren<SkinnedMeshRenderer>().sharedMesh);
                Assert.IsFalse(File.Exists(manifest.unity.relay_blink_frames.output_mesh_asset));
            }
        }
        [Test]
        public void AssemblyRefusesUndeclaredBindingAndUnboundOptIn()
        {
            var source=Source();string input=PersistSource(source);var m=Binding(input);var root=Body(source);
            var binding=m.relay_blink_binding;m.relay_blink_binding=null;
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Func<GameObject,Manifest,string,JsonObj>>("ApplyRelayBlinkFrames")(root,m,input));
            m.unity.relay_blink_frames=null;m.relay_blink_binding=binding;
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Func<GameObject,Manifest,string,JsonObj>>("ApplyRelayBlinkFrames")(root,m,input));
            m.relay_blink_binding=null;
            LiveBridge.Fn<Func<GameObject,Manifest,string,JsonObj>>("ApplyRelayBlinkFrames")(root,m,input);
            Assert.AreSame(source,root.GetComponentInChildren<SkinnedMeshRenderer>().sharedMesh);
        }
        [Test]
        public void SavedPrefabBindsDescriptorToMergedBlinkAndRefusesWrongIndex()
        {
            var source=Source();string input=PersistSource(source);var m=Binding(input);var root=Body(source);
            LiveBridge.Fn<Func<GameObject,Manifest,string,JsonObj>>("ApplyRelayBlinkFrames")(root,m,input);
            var eye=m.descriptor.eye_look;
            eye.left_eye_bone="LeftEye";eye.right_eye_bone="RightEye";
            eye.limits=new MEyeLimits {up=10,down=10,inner=10,outer=10};
            eye.looking_up_blend_shape="exp_happy";eye.looking_down_blend_shape="vrc.v_aa";
            foreach(var name in new[]{eye.left_eye_bone,eye.right_eye_bone})
                new GameObject(name).transform.SetParent(root.transform,false);
            var method=LiveBridge.Type.GetMethod("ConfigureEyeLook",System.Reflection.BindingFlags.Static|System.Reflection.BindingFlags.NonPublic);
            var descriptorType=method.GetParameters()[0].ParameterType;
            var descriptor=root.AddComponent(descriptorType);
            method.Invoke(null,new object[]{descriptor,root,m.descriptor});
            m.unity.prefab="Assets/blink-prefab-test-"+Guid.NewGuid().ToString("N")+".prefab";assets.Add(m.unity.prefab);
            Assert.IsNotNull(PrefabUtility.SaveAsPrefabAsset(root,m.unity.prefab));AssetDatabase.SaveAssets();
            var facts=LiveBridge.Fn<Func<Manifest,JsonObj>>("VerifySavedRelayBlink")(m);
            Assert.IsTrue(facts.Got("saved_prefab_verified"));Assert.IsTrue(facts.Got("descriptor_bound"));
            var field=descriptorType.GetField("customEyeLookSettings");var settings=field.GetValue(descriptor);
            settings.GetType().GetField("eyelidsBlendshapes").SetValue(settings,new[]{0,0,0});field.SetValue(descriptor,settings);
            PrefabUtility.SaveAsPrefabAsset(root,m.unity.prefab);AssetDatabase.SaveAssets();
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Func<Manifest,JsonObj>>("VerifySavedRelayBlink")(m));
        }
    }
}
