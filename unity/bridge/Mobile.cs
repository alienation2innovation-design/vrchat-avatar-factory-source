// Put the avatar's materials onto a VRChat mobile shader.
//
// WHY THIS IS NOT OPTIONAL ON ANDROID
//
// VRChat enforces a shader whitelist for Android and iOS, and it
// contains only `VRChat/Mobile/*`. A material still on `Standard` does
// not degrade gracefully on Quest -- the SDK refuses the build. The PC
// build is unaffected: the whitelist is not applied there, and
// `Save.cs` already measures exactly that distinction.
//
// The shader is named by the manifest rather than chosen here, because
// which shader best carries a given character is an authoring decision
// and this file is not the place it should be made.
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        /// <summary>
        /// Rebuild every material on `root` against the manifest's
        /// mobile shader, carrying across the maps the shader can use.
        /// </summary>
        private static JsonObj ApplyMobileMaterials(GameObject root,
                                                    Manifest manifest)
        {
            var facts = new JsonObj();
            var wanted = manifest.mobile == null
                ? null : manifest.mobile.shader;
            if (string.IsNullOrWhiteSpace(wanted))
            {
                return facts
                    .Set("applied", false)
                    .Set("why",
                        "the manifest declares no mobile shader, so "
                        + "this is a desktop build and the materials "
                        + "are left exactly as authored");
            }

            var shader = Shader.Find(wanted);
            if (shader == null)
            {
                // FAIL CLOSED. Carrying on would leave `Standard` in
                // place, and the SDK would refuse the Android build
                // later with a message about a shader nobody chose.
                Errors.Add("the mobile shader '" + wanted
                           + "' is not present in this project, so the "
                           + "materials cannot be converted");
                return facts.Set("applied", false)
                            .Set("shader_found", false)
                            .Set("shader", wanted);
            }

            var folder = MaterialFolder(manifest);
            var rewritten = new List<JsonObj>();
            var renderers = root.GetComponentsInChildren<Renderer>(true);
            foreach (var renderer in renderers)
            {
                var slots = renderer.sharedMaterials;
                for (var i = 0; i < slots.Length; i++)
                {
                    var source = slots[i];
                    if (source == null) continue;
                    var made = MobileMaterial(source, shader, folder,
                        out var carried);
                    slots[i] = made;
                    rewritten.Add(new JsonObj()
                        .Set("renderer", renderer.name)
                        .Set("slot", i)
                        .Set("from", source.name)
                        .Set("from_shader", source.shader == null
                            ? null : source.shader.name)
                        .Set("to", made.name)
                        .SetStrings("carried", carried));
                }
                renderer.sharedMaterials = slots;
            }

            AssetDatabase.SaveAssets();
            return facts
                .Set("applied", true)
                .Set("shader", wanted)
                .Set("shader_found", true)
                .Set("folder", folder)
                .Set("material_count", rewritten.Count)
                .SetObjects("materials", rewritten);
        }

        /// <summary>Beside the prefab: these belong to this build.</summary>
        private static string MaterialFolder(Manifest manifest)
        {
            var prefab = manifest.unity.prefab;
            var parent = Path.GetDirectoryName(prefab)
                .Replace("\\", "/");
            var folder = parent + "/MobileMaterials";
            if (!AssetDatabase.IsValidFolder(folder))
            {
                AssetDatabase.CreateFolder(parent, "MobileMaterials");
            }
            return folder;
        }

        /// <summary>
        /// One mobile material, carrying across only what the target
        /// shader actually has an input for.
        ///
        /// The metallic and gloss maps are deliberately NOT carried:
        /// the Quest texture set drops them, so pointing the shader at
        /// them would re-import textures the build spent its budget
        /// getting rid of.
        /// </summary>
        private static Material MobileMaterial(Material source,
                                               Shader shader,
                                               string folder,
                                               out List<string> carried)
        {
            carried = new List<string>();
            var path = folder + "/" + source.name + "_Mobile.mat";

            var material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                material = new Material(shader);
                AssetDatabase.CreateAsset(material, path);
            }
            // Re-runs must converge on the same result rather than
            // layering on whatever a previous run left behind.
            material.shader = shader;

            if (source.HasProperty("_Color")
                && material.HasProperty("_Color"))
            {
                material.SetColor("_Color", source.GetColor("_Color"));
                carried.Add("_Color");
            }

            var main = MainTextureOf(source);
            if (main != null && material.HasProperty("_MainTex"))
            {
                material.SetTexture("_MainTex", main);
                carried.Add("_MainTex");
            }

            if (source.HasProperty("_BumpMap")
                && material.HasProperty("_BumpMap"))
            {
                var bump = source.GetTexture("_BumpMap");
                if (bump != null)
                {
                    material.SetTexture("_BumpMap", bump);
                    carried.Add("_BumpMap");
                }
            }

            EditorUtility.SetDirty(material);
            return material;
        }

        /// <summary>
        /// The base colour map, whatever the source shader calls it.
        /// `mainTexture` follows the shader's own main-texture tag, so
        /// it survives a source material that never had `_MainTex`.
        /// </summary>
        private static Texture MainTextureOf(Material source)
        {
            if (source.HasProperty("_MainTex"))
            {
                var found = source.GetTexture("_MainTex");
                if (found != null) return found;
            }
            if (source.HasProperty("_BaseMap"))
            {
                var found = source.GetTexture("_BaseMap");
                if (found != null) return found;
            }
            return source.mainTexture;
        }
    }
}
