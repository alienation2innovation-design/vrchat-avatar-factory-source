// AF Review -- the DIAGNOSTIC-REVIEW import (viewer-only).
//
// WHAT IT DOES. Turns an FBX that a repair lane copied into  Assets/AFReview/Variants/<name>/  into a Humanoid VIEWER
// prefab, using the assembly's OWN humanoid builder (AvatarFactory.Bridge.BuildHumanoid, reached by reflection), driven
// by a copy of the current candidate's manifest (same rig.human_bones, humanoid_reference, twist and human_limits unless
// the variant overrides human_limits). So the review shows the same skeleton mapping and muscles as the real assembly.
//
// WHAT IT NEVER DOES. It does not call Assemble/Build/Test/Publish, does not write a descriptor, a scene under
// Assets/AvatarFactory, a bridge report or anything outside Assets/AFReview/Variants/<name>/, and it REFUSES a manifest
// copy whose import_root is not exactly that folder (so the real avatar asset can never be overwritten). Its output is
// recorded by a receipt (factory.limbs.armdiagnostic, diagnostic_only=true) that every delivery gate refuses; tests in
// tests/unit/limbs/test_armdiagnostic.py fail if any of that stops being true.
//
// TRIGGER. Python (`add_variant.py`) writes request.json last. In an open editor this class polls for it; headless:
//   Unity.exe -projectPath <project> -batchmode -nographics -executeMethod AFReview.Diagnostic.ImportPending
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;

namespace AFReview
{
    public static class Diagnostic
    {
        public const string VariantsRoot = "Assets/AFReview/Variants";
        const string ReceiptSchema = "af-diagnostic-review-receipt/1";
        const string ResultSchema = "af-diagnostic-review-import/1";
        const BindingFlags Any = BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance;
        static readonly Regex NameRx = new Regex("^[a-z0-9][a-z0-9-]{1,40}$");
        static bool busy; static double nextPoll;

        static string VariantRoot(string name) { return VariantsRoot + "/" + name; }
        static string Full(string assetPath) { return Path.GetFullPath(assetPath); }

        [InitializeOnLoadMethod]
        static void Hook() { EditorApplication.update += Tick; }

        static void Tick()
        {
            if (busy || EditorApplication.timeSinceStartup < nextPoll) return;
            nextPoll = EditorApplication.timeSinceStartup + 1.0;
            var pending = Pending(); if (pending.Count == 0) return;
            busy = true;
            try { foreach (var name in pending) ImportOne(name); }
            finally { busy = false; }
        }

        public static List<string> Pending()
        {
            var list = new List<string>();
            var dirPath = Full(VariantsRoot); if (!Directory.Exists(dirPath)) return list;
            foreach (var d in Directory.GetDirectories(dirPath).OrderBy(x => x))
            {
                var name = Path.GetFileName(d);
                if (NameRx.IsMatch(name) && File.Exists(Path.Combine(d, "request.json")) && !File.Exists(Path.Combine(d, "import-result.json"))) list.Add(name);
            }
            return list;
        }

        // headless entry
        public static void ImportPending()
        {
            int code = 0;
            try
            {
                foreach (var name in Pending()) { var r = ImportOne(name); if (!r.ok) code = 3; }
            }
            catch (Exception e) { Debug.LogError("[AFReview.Diagnostic] " + e); code = 3; }
            EditorApplication.Exit(code);
        }

        static Type FindType(string full)
        {
            foreach (var a in AppDomain.CurrentDomain.GetAssemblies()) { var t = a.GetType(full, false); if (t != null) return t; }
            return null;
        }
        static object Field(object o, string name) { var f = o.GetType().GetField(name, Any); if (f == null) throw new Exception("manifest has no field " + name); return f.GetValue(o); }
        static void SetField(object o, string name, object v) { o.GetType().GetField(name, Any).SetValue(o, v); }

        static ImportResult Write(string name, ImportResult r)
        {
            var dirPath = Full(VariantRoot(name));
            var resultPath = Path.Combine(dirPath, "import-result.json");
            r.schema = ResultSchema; r.name = name; r.finished_utc = DateTime.UtcNow.ToString("o");
            File.WriteAllText(resultPath, JsonUtility.ToJson(r, true).Replace("\r\n", "\n") + "\n", new UTF8Encoding(false));
            return r;
        }

        // ---- declared unity.material_overrides, applied to THIS variant's viewer prefab (same semantics as
        // AvatarFactory.Bridge.ApplyMaterialOverrides in unity/bridge/MaterialOverrides.cs; a viewer-only copy so the
        // review project's bridge sources need not change). Writes only under Variants/<name>/Materials and a result file.
        [Serializable] class MoSpec { public string name, source_material, main_texture, metallic_smoothness_map; public string[] exclude_renderers; }
        [Serializable] class MoTex { public int max_texture_size; }
        [Serializable] class MoUnity { public MoSpec[] material_overrides; public MoTex texture_import; }
        [Serializable] class MoManifest { public MoUnity unity; }

        static Texture2D MoLoad(string vroot, string file, int cap, bool data)
        {
            if (string.IsNullOrEmpty(file)) return null;
            var path = vroot + "/" + Path.GetFileName(file);
            var t = AssetDatabase.LoadAssetAtPath<Texture2D>(path);
            if (t == null) throw new Exception("material override texture not in the variant folder: " + path);
            MoImporter(t, cap, data);
            return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        }
        static void MoImporter(Texture t, int cap, bool data)
        {
            var apath = AssetDatabase.GetAssetPath(t);
            // CONFINEMENT: an importer is changed only for a texture inside a variant folder; a texture that belongs to the
            // review project's own assembled candidate (or anything else) is never touched
            if (!apath.StartsWith(VariantsRoot + "/", StringComparison.Ordinal)) return;
            var ti = AssetImporter.GetAtPath(apath) as TextureImporter; if (ti == null) return;
            bool dirty = false;
            if (cap > 0 && ti.maxTextureSize != cap) { ti.maxTextureSize = cap; dirty = true; }
            if (data && ti.sRGBTexture) { ti.sRGBTexture = false; dirty = true; }
            if (dirty) ti.SaveAndReimport();
        }

        static void ApplyMaterialOverrides(string name, GameObject root, string manifestText)
        {
            var mm = JsonUtility.FromJson<MoManifest>(manifestText);
            if (mm == null || mm.unity == null || mm.unity.material_overrides == null || mm.unity.material_overrides.Length == 0) return;
            var vroot = VariantRoot(name); var folder = vroot + "/Materials";
            foreach (var chk in mm.unity.material_overrides)
                if (string.IsNullOrEmpty(chk.name) || !System.Text.RegularExpressions.Regex.IsMatch(chk.name, "^[A-Za-z0-9_-]+$"))
                    throw new Exception("material override name is not a plain file stem: " + chk.name);
            if (!AssetDatabase.IsValidFolder(folder)) AssetDatabase.CreateFolder(vroot, "Materials");
            int cap = mm.unity.texture_import != null ? mm.unity.texture_import.max_texture_size : 0;
            var renderers = root.GetComponentsInChildren<Renderer>(true);
            var sb = new StringBuilder("{\n \"schema\": \"af-review-variant-material-overrides/1\",\n \"variant\": \"" + name + "\",\n \"materials\": [\n");
            bool first = true;
            foreach (var spec in mm.unity.material_overrides)
            {
                Material source = null;
                foreach (var r in renderers) { foreach (var m in r.sharedMaterials) if (m != null && m.name == spec.source_material) { source = m; break; } if (source != null) break; }
                if (source == null) throw new Exception("material override '" + spec.name + "': no material named " + spec.source_material);
                var main = MoLoad(vroot, spec.main_texture, cap, false);
                var packed = MoLoad(vroot, spec.metallic_smoothness_map, cap, true);
                if (main == null && packed == null) throw new Exception("material override '" + spec.name + "' assigns no texture");
                var path = folder + "/" + spec.name + ".mat";
                var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
                if (mat == null) { mat = new Material(source); AssetDatabase.CreateAsset(mat, path); } else mat.CopyPropertiesFromMaterial(source);
                if (main != null) mat.SetTexture("_MainTex", main);
                if (packed != null) { mat.SetTexture("_MetallicGlossMap", packed); mat.EnableKeyword("_METALLICGLOSSMAP"); mat.SetFloat("_GlossMapScale", 1f); mat.SetFloat("_Metallic", 0f); }
                var bump = mat.HasProperty("_BumpMap") ? mat.GetTexture("_BumpMap") : null;
                if (bump != null) MoImporter(bump, cap, false);
                EditorUtility.SetDirty(mat);
                var excluded = new HashSet<string>(spec.exclude_renderers ?? new string[0]);
                var applied = new List<string>(); var kept = new List<string>();
                foreach (var r in renderers)
                {
                    var slots = r.sharedMaterials; bool changed = false;
                    for (int i = 0; i < slots.Length; i++)
                    {
                        if (slots[i] == null || slots[i].name != spec.source_material) continue;
                        if (excluded.Contains(r.name)) { kept.Add(r.name + "[" + i + "]"); continue; }
                        slots[i] = mat; applied.Add(r.name + "[" + i + "]"); changed = true;
                    }
                    if (changed) r.sharedMaterials = slots;
                }
                if (applied.Count == 0) throw new Exception("material override '" + spec.name + "' matched no renderer slot");
                AssetDatabase.SaveAssets();
                if (!first) sb.Append(",\n"); first = false;
                sb.Append("  {\"name\": \"" + spec.name + "\", \"asset\": \"" + path + "\", \"source_material\": \"" + spec.source_material + "\", \"shader\": \"" + mat.shader.name + "\""
                    + ", \"main_texture\": \"" + (main == null ? "" : AssetDatabase.GetAssetPath(main)) + "\", \"main_texture_sha256\": \"" + (main == null ? "" : AFIdentity.Sha(Full(AssetDatabase.GetAssetPath(main)))) + "\""
                    + ", \"metallic_smoothness_map\": \"" + (packed == null ? "" : AssetDatabase.GetAssetPath(packed)) + "\", \"metallic_smoothness_sha256\": \"" + (packed == null ? "" : AFIdentity.Sha(Full(AssetDatabase.GetAssetPath(packed)))) + "\""
                    + ", \"normal_map\": \"" + (bump == null ? "" : AssetDatabase.GetAssetPath(bump)) + "\", \"normal_keyword\": " + (mat.IsKeywordEnabled("_NORMALMAP") ? "true" : "false")
                    + ", \"applied_to\": [" + string.Join(", ", applied.Select(x => "\"" + x + "\"").ToArray()) + "], \"kept_original\": [" + string.Join(", ", kept.Select(x => "\"" + x + "\"").ToArray()) + "]}");
            }
            sb.Append("\n ]\n}\n");
            File.WriteAllText(Path.Combine(Full(vroot), "material-overrides-result.json"), sb.ToString(), new UTF8Encoding(false));
        }

        // ---- NORMAL-MAP CORRECTION, applied to EVERY variant by default.
        // A bump texture imported as Default/sRGB shatters the lit surface (commit b0867b0b). For each texture a variant's materials bind as
        // _BumpMap: set textureType NormalMap and sRGB off. CONFINEMENT: only textures inside THIS variant's folder are touched (never the review
        // project's assembled candidate); a texture also bound to a non-normal slot is skipped with a warning. The only way out is an explicit
        // receipt.normal_map_policy == "as-imported" (a deliberate as-imported reference), which is recorded in import-result.json.
        static bool SetNormal(string texPath)
        {
            var ti = AssetImporter.GetAtPath(texPath) as TextureImporter;
            if (ti == null) throw new Exception("normal-map texture has no TextureImporter: " + texPath);
            if (ti.textureType == TextureImporterType.NormalMap && !ti.sRGBTexture) return false;
            ti.textureType = TextureImporterType.NormalMap; ti.sRGBTexture = false; ti.SaveAndReimport();
            return true;
        }

        static void CorrectNormalMaps(string name, string fbxAsset, VariantReceipt receipt, ImportResult res)
        {
            var policy = string.IsNullOrEmpty(receipt.normal_map_policy) ? "default" : receipt.normal_map_policy;
            res.normal_map_policy = policy;
            if (policy == "as-imported") { res.normal_map_textures = new string[0]; res.normal_map_skipped = new string[0]; return; }
            if (policy != "default") throw new Exception("unknown normal_map_policy '" + policy + "'");
            var vroot = VariantRoot(name) + "/";
            var bump = new List<string>(); var other = new HashSet<string>(); var skipped = new List<string>(); var done = new List<string>();
            foreach (var m in AssetDatabase.LoadAllAssetsAtPath(fbxAsset).OfType<Material>())
            {
                if (m == null || m.shader == null) continue;
                int count = ShaderUtil.GetPropertyCount(m.shader);
                for (int i = 0; i < count; i++)
                {
                    if (ShaderUtil.GetPropertyType(m.shader, i) != ShaderUtil.ShaderPropertyType.TexEnv) continue;
                    var pn = ShaderUtil.GetPropertyName(m.shader, i); var t = m.GetTexture(pn); if (t == null) continue;
                    var p = AssetDatabase.GetAssetPath(t);
                    if (pn == "_BumpMap") { if (!bump.Contains(p)) bump.Add(p); } else other.Add(p);
                }
            }
            foreach (var tn in receipt.normal_map_textures ?? new string[0])          // explicitly listed textures (older receipts) are honoured too
            {
                var texPath = VariantRoot(name) + "/" + Path.GetFileName(tn);
                if (!bump.Contains(texPath)) bump.Add(texPath);
            }
            foreach (var p in bump)
            {
                if (!p.StartsWith(vroot, StringComparison.Ordinal)) { skipped.Add(p + " (not in this variant's folder: left untouched)"); continue; }
                if (other.Contains(p)) { var w = name + ": " + p + " is also bound to a non-normal slot: normal-map correction SKIPPED"; Debug.LogWarning("[AFReview.Diagnostic] " + w); skipped.Add(w); continue; }
                SetNormal(p); done.Add(p);
            }
            res.normal_map_textures = done.ToArray(); res.normal_map_skipped = skipped.ToArray();
        }

        // Re-applies the correction to every EXISTING variant (idempotent) and updates its import-result.json. Returns a one-line summary.
        public static string FixNormalMapsAll()
        {
            var sb = new StringBuilder(); var dirPath = Full(VariantsRoot); if (!Directory.Exists(dirPath)) return "no variants";
            foreach (var d in Directory.GetDirectories(dirPath).OrderBy(x => x))
            {
                var name = Path.GetFileName(d); var ip = Path.Combine(d, "import-result.json"); var rp = Path.Combine(d, "receipt.json");
                if (!NameRx.IsMatch(name) || !File.Exists(ip) || !File.Exists(rp)) continue;
                var res = JsonUtility.FromJson<ImportResult>(File.ReadAllText(ip)); var receipt = JsonUtility.FromJson<VariantReceipt>(File.ReadAllText(rp));
                if (res == null || !res.ok || receipt == null || !receipt.diagnostic_only) continue;
                CorrectNormalMaps(name, res.fbx_asset, receipt, res);
                Write(name, res);
                sb.Append(name + ": " + res.normal_map_policy + " " + (res.normal_map_textures == null ? 0 : res.normal_map_textures.Length) + " bump; ");
            }
            return sb.ToString();
        }

        public static ImportResult ImportOne(string name)
        {
            var res = new ImportResult();
            GameObject root = null;
            try
            {
                if (!NameRx.IsMatch(name)) throw new Exception("bad variant name");
                var dirPath = Full(VariantRoot(name));
                var receipt = JsonUtility.FromJson<VariantReceipt>(File.ReadAllText(Path.Combine(dirPath, "receipt.json")));
                if (receipt == null || receipt.schema != ReceiptSchema || !receipt.diagnostic_only) throw new Exception("receipt is not a diagnostic_only diagnostic-review receipt: REFUSED");
                var manifestText = File.ReadAllText(Path.Combine(dirPath, "diagnostic-manifest.json"));
                if (!Regex.IsMatch(manifestText, "\"diagnostic_only\"\\s*:\\s*true")) throw new Exception("the manifest copy is not marked diagnostic_only: REFUSED");

                AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
                var fbxAsset = VariantRoot(name) + "/" + name + ".fbx";
                if (!File.Exists(Full(fbxAsset))) throw new Exception("FBX missing: " + fbxAsset);
                AssetDatabase.ImportAsset(fbxAsset, ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate);

                var bridge = FindType("AvatarFactory.Bridge"); var manT = FindType("AvatarFactory.Manifest");
                if (bridge == null || manT == null) throw new Exception("AvatarFactory.Bridge not compiled in this project");
                var manifest = JsonUtility.FromJson(manifestText, manT);
                var avatarBlock = Field(manifest, "avatar"); var unityBlock = Field(manifest, "unity");
                // THE WALL: the copy must aim every write at this variant's own folder
                if ((string)Field(unityBlock, "import_root") != VariantRoot(name)) throw new Exception("manifest copy import_root is not " + VariantRoot(name) + ": REFUSED");
                if ((string)Field(avatarBlock, "id") != name) throw new Exception("manifest copy avatar.id is not " + name + ": REFUSED");

                var errors = (List<string>)bridge.GetField("Errors", Any).GetValue(null); var warnings = (List<string>)bridge.GetField("Warnings", Any).GetValue(null);
                errors.Clear(); warnings.Clear();
                var importer = AssetImporter.GetAtPath(fbxAsset) as ModelImporter; if (importer == null) throw new Exception("no ModelImporter for " + fbxAsset);
                bridge.GetMethod("PrepareImport", Any).Invoke(null, new object[] { importer, Field(unityBlock, "model_import") });
                var model = AssetDatabase.LoadAssetAtPath<GameObject>(fbxAsset); if (model == null) throw new Exception("model did not load");
                CorrectNormalMaps(name, fbxAsset, receipt, res);   // DEFAULT for every variant; explicit recorded opt-out only

                root = (GameObject)PrefabUtility.InstantiatePrefab(model);
                PrefabUtility.UnpackPrefabInstance(root, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);
                root.name = name; root.transform.position = Vector3.zero; root.transform.rotation = Quaternion.identity;   // exactly as Assemble.cs places it
                bridge.GetMethod("ApplyRenames", Any).Invoke(null, new object[] { root, manifest });
                if (errors.Count == 0)
                {
                    var facts = bridge.GetMethod("BuildHumanoid", Any).Invoke(null, new object[] { root, manifest, fbxAsset });
                    if (facts != null) res.humanoid_reference_mode = Regex.Match(facts.ToString(), "\"humanoid_reference_mode\"\\s*:\\s*\"([^\"]*)\"").Groups[1].Value;
                }
                if (errors.Count > 0) throw new Exception("humanoid build refused: " + string.Join(" | ", errors.ToArray()));
                ApplyMaterialOverrides(name, root, manifestText);   // declared unity.material_overrides only; the variant's own folder only

                var prefabPath = VariantRoot(name) + "/" + name + ".prefab";
                PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
                UnityEngine.Object.DestroyImmediate(root); root = null;
                AssetDatabase.SaveAssets();
                res.ok = true; res.prefab = prefabPath; res.prefab_sha256 = AFIdentity.Sha(Full(prefabPath));
                res.fbx_asset = fbxAsset; res.fbx_sha256 = AFIdentity.Sha(Full(fbxAsset)); res.avatar_asset = VariantRoot(name) + "/" + name + "-avatar.asset";
                var an = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath).GetComponent<Animator>();
                res.mapped_bones = an != null && an.avatar != null && an.avatar.isHuman ? an.avatar.humanDescription.human.Length : 0;
                if (res.mapped_bones == 0) { res.ok = false; res.error = "the saved prefab has no valid Humanoid Avatar"; }
            }
            catch (Exception e)
            {
                res.ok = false; res.error = (e is TargetInvocationException && e.InnerException != null ? e.InnerException : e).Message;
                Debug.LogError("[AFReview.Diagnostic] " + name + ": " + e);
                if (root != null) UnityEngine.Object.DestroyImmediate(root);
            }
            try { Write(name, res); } catch (Exception e) { Debug.LogError("[AFReview.Diagnostic] result write failed: " + e.Message); }
            Debug.Log("[AFReview.Diagnostic] " + name + " -> " + (res.ok ? "ok" : "FAILED: " + res.error));
            return res;
        }
    }
}
