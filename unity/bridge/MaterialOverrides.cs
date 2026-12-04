// Declared per-material texture assignment, and nothing else.
//
// WHY THIS EXISTS
//
// The FBX importer builds each material from the texture NAMES the FBX
// carries, and only for the slots the FBX knows about (base colour and
// normal). A baked skin albedo or a packed metallic/smoothness map cannot
// be expressed there, and editing an FBX sub-asset material does not
// persist. The manifest therefore declares a new material, cloned from a
// named FBX material, with named textures from `source_assets.textures`,
// and says which renderers it applies to.
//
// Opt-in: with no `unity.material_overrides` the materials are left exactly
// as the importer made them. Every change is reported with the sha256 of
// the texture it bound. Nothing here touches a mesh, a bone or a blendshape.
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static JsonObj ApplyMaterialOverrides(GameObject root,
                                                      Manifest manifest)
        {
            var facts = new JsonObj();
            var wanted = manifest.unity == null
                ? null : manifest.unity.material_overrides;
            if (wanted == null || wanted.Length == 0)
            {
                return facts.Set("declared", false);
            }

            var parent = Path.GetDirectoryName(manifest.unity.prefab)
                .Replace("\\", "/");
            var folder = parent + "/Materials";
            if (!AssetDatabase.IsValidFolder(folder))
            {
                AssetDatabase.CreateFolder(parent, "Materials");
            }

            var renderers = root.GetComponentsInChildren<Renderer>(true);
            var made = new List<JsonObj>();
            var seen = new HashSet<string>();
            foreach (var spec in wanted)
            {
                if (spec == null || string.IsNullOrWhiteSpace(spec.name)
                    || string.IsNullOrWhiteSpace(spec.source_material))
                {
                    Errors.Add("material_overrides: every entry needs "
                               + "`name` and `source_material`");
                    continue;
                }
                if (!seen.Add(spec.name))
                {
                    Errors.Add("material_overrides: duplicate name '"
                               + spec.name + "'");
                    continue;
                }
                var main = LoadOverrideTexture(manifest,
                    spec.main_texture, "main_texture", spec.name);
                var packed = LoadOverrideTexture(manifest,
                    spec.metallic_smoothness_map,
                    "metallic_smoothness_map", spec.name);
                if (Errors.Count > 0) continue;
                if (main == null && packed == null)
                {
                    Errors.Add("material_overrides '" + spec.name
                               + "' assigns no texture");
                    continue;
                }

                var excluded = new HashSet<string>(
                    spec.exclude_renderers ?? new string[0]);
                Material source = null;
                foreach (var renderer in renderers)
                {
                    foreach (var m in renderer.sharedMaterials)
                    {
                        if (m != null && m.name == spec.source_material)
                        {
                            source = m;
                            break;
                        }
                    }
                    if (source != null) break;
                }
                if (source == null)
                {
                    Errors.Add("material_overrides '" + spec.name
                               + "': no material named '"
                               + spec.source_material + "' on the avatar");
                    continue;
                }

                // A metallic/smoothness map is DATA: sRGB decoding would
                // bend both channels. Set before the material binds it.
                if (packed != null) MarkAsDataMap(packed);

                var path = folder + "/" + spec.name + ".mat";
                var material = AssetDatabase.LoadAssetAtPath<Material>(path);
                if (material == null)
                {
                    material = new Material(source);
                    AssetDatabase.CreateAsset(material, path);
                }
                else
                {
                    material.CopyPropertiesFromMaterial(source);
                }
                // Same shader, colour, normal map and keywords as the
                // FBX material; only what is declared differs.
                if (main != null) material.SetTexture("_MainTex", main);
                if (packed != null)
                {
                    material.SetTexture("_MetallicGlossMap", packed);
                    material.EnableKeyword("_METALLICGLOSSMAP");
                    material.SetFloat("_GlossMapScale", 1f);
                    material.SetFloat("_Metallic", 0f);
                }
                EditorUtility.SetDirty(material);

                var applied = new List<string>();
                var kept = new List<string>();
                foreach (var renderer in renderers)
                {
                    var slots = renderer.sharedMaterials;
                    var changed = false;
                    for (var i = 0; i < slots.Length; i++)
                    {
                        if (slots[i] == null
                            || slots[i].name != spec.source_material)
                        {
                            continue;
                        }
                        if (excluded.Contains(renderer.name))
                        {
                            kept.Add(renderer.name + "[" + i + "]");
                            continue;
                        }
                        slots[i] = material;
                        applied.Add(renderer.name + "[" + i + "]");
                        changed = true;
                    }
                    if (changed) renderer.sharedMaterials = slots;
                }
                if (applied.Count == 0)
                {
                    Errors.Add("material_overrides '" + spec.name
                               + "' matched no renderer slot");
                }
                var bump = material.HasProperty("_BumpMap")
                    ? material.GetTexture("_BumpMap") : null;
                made.Add(new JsonObj()
                    .Set("name", spec.name)
                    .Set("asset", path)
                    .Set("source_material", spec.source_material)
                    .Set("shader", material.shader == null
                        ? null : material.shader.name)
                    .Set("main_texture", main == null ? null
                        : AssetDatabase.GetAssetPath(main))
                    .Set("main_texture_sha256", main == null ? null
                        : Sha256OfAsset(AssetDatabase.GetAssetPath(main)))
                    .Set("metallic_smoothness_map", packed == null ? null
                        : AssetDatabase.GetAssetPath(packed))
                    .Set("metallic_smoothness_sha256", packed == null ? null
                        : Sha256OfAsset(AssetDatabase.GetAssetPath(packed)))
                    .Set("normal_map", bump == null ? null
                        : AssetDatabase.GetAssetPath(bump))
                    .Set("normal_keyword",
                        material.IsKeywordEnabled("_NORMALMAP"))
                    .SetStrings("applied_to", applied)
                    .SetStrings("kept_original", kept));
            }
            AssetDatabase.SaveAssets();
            return facts.Set("declared", true)
                .Set("folder", folder)
                .SetObjects("materials", made);
        }

        private static Texture2D LoadOverrideTexture(Manifest manifest,
            string file, string field, string owner)
        {
            if (string.IsNullOrWhiteSpace(file)) return null;
            var asset = manifest.unity.import_root + "/"
                        + Path.GetFileName(file);
            var texture = AssetDatabase.LoadAssetAtPath<Texture2D>(asset);
            if (texture == null)
            {
                Errors.Add("material_overrides '" + owner + "' " + field
                           + ": '" + asset + "' was not imported (list "
                           + "it in source_assets.textures)");
            }
            return texture;
        }

        private static void MarkAsDataMap(Texture2D texture)
        {
            var path = AssetDatabase.GetAssetPath(texture);
            var importer = AssetImporter.GetAtPath(path) as TextureImporter;
            if (importer == null || !importer.sRGBTexture) return;
            importer.sRGBTexture = false;
            importer.SaveAndReimport();
        }

        /// <summary>
        /// `unity.texture_import.max_texture_size`: the importer's own cap
        /// for every texture a material binds. 0 = leave alone. A cap
        /// never up-scales; a 2048 map stays 2048 under a 4096 cap.
        /// </summary>
        private static List<JsonObj> ConfigureMaxTextureSize(
            MTextureImport wanted, HashSet<Texture> textures)
        {
            var changes = new List<JsonObj>();
            if (wanted.max_texture_size <= 0) return changes;
            foreach (var texture in textures)
            {
                var path = AssetDatabase.GetAssetPath(texture);
                if (string.IsNullOrEmpty(path)) continue;
                var importer = AssetImporter.GetAtPath(path)
                    as TextureImporter;
                if (importer == null) continue;
                if (importer.maxTextureSize == wanted.max_texture_size)
                {
                    continue;
                }
                var was = importer.maxTextureSize;
                importer.maxTextureSize = wanted.max_texture_size;
                importer.SaveAndReimport();
                changes.Add(new JsonObj().Set("asset", path)
                    .Set("max_size_was", was)
                    .Set("max_size", importer.maxTextureSize));
            }
            return changes;
        }
    }
}
