// Diagnostic material-shader swap (editor batch method; exits when done).  Swaps ONE named material's shader and saves —
// used by the double-sided mouth-material TEST (swap to AF/StandardDoubleSided, capture, swap back to Standard).
//   Unity.exe -projectPath P -executeMethod AFShaderSwap.Run -afMaterialPath Assets/...mat -afShaderName "AF/StandardDoubleSided" -afReport out.json
// Property names are shared with Standard, so texture/value bindings survive both directions.  This is a diagnostic
// instrument: production shader choices go through the chain's material pipeline and parity checks, never through this.
using System.IO;
using UnityEditor;
using UnityEngine;

public static class AFShaderSwap
{
    public static void Run()
    {
        var matPath = AFCapture.Arg("-afMaterialPath", "");
        var shaderName = AFCapture.Arg("-afShaderName", "");
        var report = AFCapture.Arg("-afReport", "");
        var mat = AssetDatabase.LoadAssetAtPath<Material>(matPath);
        var sh = Shader.Find(shaderName);
        string error = null;
        string before = null;
        if (mat == null) error = "material not found: " + matPath;
        else if (sh == null) error = "shader not found: " + shaderName;
        else
        {
            before = mat.shader != null ? mat.shader.name : "<none>";
            mat.shader = sh;
            EditorUtility.SetDirty(mat);
            AssetDatabase.SaveAssets();
        }
        if (report != "")
            File.WriteAllText(report, JsonUtility.ToJson(new Result { material = matPath, shader_before = before, shader_after = sh != null ? sh.name : null, error = error }, true));
        if (error != null) { Debug.LogError("AFShaderSwap: " + error); EditorApplication.Exit(1); }
        EditorApplication.Exit(0);
    }

    [System.Serializable]
    class Result { public string material; public string shader_before; public string shader_after; public string error; }
}
