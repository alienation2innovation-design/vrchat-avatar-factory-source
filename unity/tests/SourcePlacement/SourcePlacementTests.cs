using System;
using AfBridgeTests.Support;
using AvatarFactory;
using NUnit.Framework;
using UnityEngine;

namespace AfBridgeTests.SourcePlacement
{
    public class SourcePlacementTests
    {
        delegate GameObject Apply(GameObject source, MSourceSole record, Vector3 delta, out JsonObj facts);
        GameObject source, placed;
        Mesh mesh;
        MSourceSole Record() => new MSourceSole {
            sole_y=-1, supports=new[] {
                new MSourceSoleSupport {side="Left",renderer="Body",position=new[]{-.1f,-1f,0f}},
                new MSourceSoleSupport {side="Right",renderer="Body",position=new[]{.1f,-1f,0f}}
            }
        };
        [SetUp] public void SetUp()
        {
            source=new GameObject("ImportedRig");
            var child=new GameObject("Body"); child.transform.SetParent(source.transform,false);
            mesh=new Mesh {name="unchanged"};
            mesh.vertices=new[]{new Vector3(-.1f,-1,0),new Vector3(.1f,-1,0),new Vector3(0,1,0)};
            mesh.triangles=new[]{0,1,2};
            mesh.AddBlendShapeFrame("Blink",100,new Vector3[3],new Vector3[3],new Vector3[3]);
            child.AddComponent<MeshFilter>().sharedMesh=mesh;
            child.AddComponent<MeshRenderer>();
            var bone=new GameObject("Hips"); bone.transform.SetParent(source.transform,false);
            bone.transform.localPosition=new Vector3(0,.1f,0);
        }
        [TearDown] public void TearDown()
        {
            if (placed) UnityEngine.Object.DestroyImmediate(placed);
            if (source) UnityEngine.Object.DestroyImmediate(source);
            if (mesh) UnityEngine.Object.DestroyImmediate(mesh);
        }
        [Test]
        public void TranslatesWholeSourceAndPreservesMeshAndLocalBones()
        {
            var p=source.transform.Find("Hips").position;
            JsonObj facts;
            placed=LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,Record(),Vector3.up,out facts);
            Assert.AreSame(mesh,placed.GetComponentInChildren<MeshFilter>().sharedMesh);
            Assert.AreEqual(1,mesh.blendShapeCount);
            Assert.AreEqual(p+Vector3.up,source.transform.Find("Hips").position);
            Assert.AreEqual(p,source.transform.Find("Hips").localPosition);
            Assert.AreEqual(Vector3.zero,placed.transform.position);
            Assert.IsTrue(facts.Got("readback_passed"));
        }
        [Test]
        public void RefusesSecondOffsetAndLeavesSourceUnchanged()
        {
            JsonObj facts;
            placed=LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,Record(),Vector3.up,out facts);
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Apply>("WrapSourcePlacement")(placed,Record(),Vector3.up,out facts));
            Assert.AreEqual(Vector3.up,source.transform.localPosition);
        }
        [Test]
        public void RefusesWrongSupportAndNonneutralTransform()
        {
            JsonObj facts; var r=Record(); r.supports[0].position[0]=10;
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,r,Vector3.up,out facts));
            Assert.IsNull(source.transform.parent);
            source.transform.localScale=Vector3.one*2;
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,Record(),Vector3.up,out facts));
        }
        [Test]
        public void RefusesGeometryBelowDeclaredSoleInsteadOfUsingBounds()
        {
            mesh.vertices=new[]{new Vector3(-.1f,-1,0),new Vector3(.1f,-1,0),new Vector3(0,-2,0)};
            JsonObj facts;
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,Record(),Vector3.up,out facts));
            Assert.IsNull(source.transform.parent);
        }
        [Test]
        public void PreservesSkinnedBindPosesAndNeutralShapes()
        {
            var body=source.transform.Find("Body").gameObject;
            UnityEngine.Object.DestroyImmediate(body.GetComponent<MeshRenderer>());
            UnityEngine.Object.DestroyImmediate(body.GetComponent<MeshFilter>());
            var bone=source.transform.Find("Hips");
            var skin=body.AddComponent<SkinnedMeshRenderer>();
            mesh.bindposes=new[]{bone.worldToLocalMatrix*body.transform.localToWorldMatrix};
            mesh.boneWeights=new[]{new BoneWeight{boneIndex0=0,weight0=1},
                new BoneWeight{boneIndex0=0,weight0=1},new BoneWeight{boneIndex0=0,weight0=1}};
            skin.sharedMesh=mesh;skin.bones=new[]{bone};skin.rootBone=bone;
            var bind=mesh.bindposes[0]; JsonObj facts;
            placed=LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,Record(),Vector3.up,out facts);
            Assert.AreSame(mesh,skin.sharedMesh); Assert.AreSame(bone,skin.rootBone);
            Assert.AreEqual(bind,mesh.bindposes[0]); Assert.AreEqual(0,skin.GetBlendShapeWeight(0));
            Assert.IsTrue(facts.Got("readback_passed"));
        }
        [Test]
        public void RefusesNonfiniteAndContradictoryOffsets()
        {
            JsonObj facts;
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,Record(),new Vector3(0,float.NaN,0),out facts));
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,Record(),Vector3.down,out facts));
            Assert.IsNull(source.transform.parent);
        }
        [Test]
        public void ZeroOffsetCannotAddASecondWrapper()
        {
            var vertices=mesh.vertices; for(int i=0;i<vertices.Length;i++) vertices[i]+=Vector3.up;
            mesh.vertices=vertices;var r=Record();r.sole_y=0;
            foreach(var support in r.supports)support.position[1]=0;
            JsonObj facts;
            placed=LiveBridge.Fn<Apply>("WrapSourcePlacement")(source,r,Vector3.zero,out facts);
            Assert.Throws<InvalidOperationException>(()=>LiveBridge.Fn<Apply>("WrapSourcePlacement")(placed,r,Vector3.zero,out facts));
        }
    }
}
