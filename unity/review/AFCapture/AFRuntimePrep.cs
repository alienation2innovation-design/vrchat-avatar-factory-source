// Prepare a prefab COPY for a real VRChat client test (Build & Test): the SDK refuses to build without a PipelineManager, and the runtime values the test must observe
// (the contact-driven corrective parameters) are only reported over the client's OSC output if they are declared in the avatar's Expression Parameters.  Both are
// added to a COPY (the source prefab and its FBX identity are untouched); the declared extra parameters are local-only (not synced, not saved).
//
//   Unity.exe -projectPath P -batchmode -nographics -executeMethod AFRuntimePrep.Run -afPrefab Assets/...prefab -afOutPrefab Assets/..._rt.prefab -afOscParams AFC_Knee_L,AFC_Knee_R,...
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using VRC.Core;
using VRC.SDK3.Avatars.Components;
using VRC.SDK3.Avatars.ScriptableObjects;

public static class AFRuntimePrep
{
    public static void Run()
    {
        int code = 1; var rep = new List<string>();
        try
        {
            var src = AFCapture.Arg("-afPrefab", ""); var dst = AFCapture.Arg("-afOutPrefab", "");
            var extra = AFCapture.Arg("-afOscParams", "").Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            if (src == "" || dst == "") throw new Exception("-afPrefab and -afOutPrefab are required");
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(src);
            var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            var desc = go.GetComponent<VRCAvatarDescriptor>();
            var pm = go.GetComponent<PipelineManager>() ?? go.AddComponent<PipelineManager>();
            rep.Add("PipelineManager present, blueprintId '" + pm.blueprintId + "' (empty: the SDK assigns a test id)");
            var oldP = desc.expressionParameters;
            var list = new List<VRCExpressionParameters.Parameter>(oldP != null ? oldP.parameters : new VRCExpressionParameters.Parameter[0]);
            foreach (var n in extra)
                if (!list.Any(p => p.name == n)) list.Add(new VRCExpressionParameters.Parameter { name = n, valueType = VRCExpressionParameters.ValueType.Float, defaultValue = 0f, saved = false, networkSynced = false });
            var np = ScriptableObject.CreateInstance<VRCExpressionParameters>(); np.parameters = list.ToArray();
            var ppath = Path.ChangeExtension(dst, null) + "_Parameters.asset";
            AssetDatabase.DeleteAsset(ppath); AssetDatabase.CreateAsset(np, ppath);
            desc.customExpressions = true; desc.expressionParameters = np;
            rep.Add("expression parameters: " + list.Count + " (" + string.Join(", ", list.Select(p => p.name + (p.networkSynced ? "" : "[local]"))) + ")");
            PrefabUtility.SaveAsPrefabAsset(go, dst);
            UnityEngine.Object.DestroyImmediate(go);
            AssetDatabase.SaveAssets();
            rep.Add("saved " + dst);
            code = 0;
        }
        catch (Exception e) { rep.Add("ERROR " + e); }
        File.WriteAllText(AFCapture.Arg("-afReport", "afruntimeprep.txt"), string.Join("\n", rep));
        EditorApplication.Exit(code);
    }
}
