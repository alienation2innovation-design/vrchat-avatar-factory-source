// Dump the SDK's real type surface, so the factory codes against what
// is installed rather than against a memory of the documentation.
//
// The runtime `VRCAvatarDescriptor` lives in VRCSDK3A.dll, so its field
// names cannot be read from the package source. Its Editor scripts use
// SerializedProperty paths, which are close but not identical to the
// fields. Reflection is the only honest answer, and this is the one
// place reflection is right: not to DRIVE the SDK -- the Public SDK API
// does that -- but to LEARN it, once, and write the result down.
//
// `-executeMethod AvatarFactory.Bridge.Describe -afOut <path>`
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using UnityEditor;

namespace AvatarFactory
{
    public static partial class Bridge
    {
        private static readonly string[] DescribeTypes =
        {
            "VRC.SDK3.Avatars.Components.VRCAvatarDescriptor",
            "VRC.SDKBase.VRC_AvatarDescriptor",
            "VRC.Core.PipelineManager",
            "VRC.SDKBase.Validation.Performance.Stats.AvatarPerformanceStats",
            "VRC.SDKBase.Validation.Performance.AvatarPerformance",
            "VRC.SDKBase.Validation.Performance.Stats.AvatarPerformanceStatsLevelSet",
        };

        public static void Describe()
        {
            var code = 1;
            string outPath = null;
            try
            {
                outPath = Arg("-afOut");
                var report = new JsonObj()
                    .Set("schema", "af-unity-sdk-surface/1");

                var types = new List<JsonObj>();
                foreach (var name in DescribeTypes)
                {
                    types.Add(DescribeType(FindType(name), name));
                }

                // The nested settings struct is where viewpoint, eye
                // look and blink data actually live.
                var descriptor = FindType(
                    "VRC.SDK3.Avatars.Components.VRCAvatarDescriptor");
                if (descriptor != null)
                {
                    foreach (var nested in descriptor.GetNestedTypes(
                                 BindingFlags.Public))
                    {
                        types.Add(DescribeType(nested,
                            nested.FullName));
                    }
                }
                report.SetObjects("types", types);
                Write(outPath, report.ToString());
                code = 0;
            }
            catch (Exception exc)
            {
                Write(outPath, new JsonObj()
                    .Set("schema", "af-unity-sdk-surface/1")
                    .Set("result", "ERROR")
                    .Set("message", exc.ToString())
                    .ToString());
                code = 2;
            }
            finally
            {
                if (InBatchMode()) EditorApplication.Exit(code);
            }
        }

        private static JsonObj DescribeType(Type type, string asked)
        {
            var described = new JsonObj().Set("asked", asked);
            if (type == null)
            {
                return described.Set("found", false);
            }
            described.Set("found", true)
                .Set("full_name", type.FullName)
                .Set("assembly", type.Assembly.GetName().Name)
                .Set("is_enum", type.IsEnum);

            if (type.IsEnum)
            {
                var values = Enum.GetNames(type)
                    .OrderBy(n => n, StringComparer.Ordinal);
                return described.SetStrings("values", values);
            }

            var statics = type
                .GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => !m.IsSpecialName)
                .OrderBy(m => m.Name, StringComparer.Ordinal)
                .Select(m => new JsonObj()
                    .Set("name", m.Name)
                    .Set("returns", TypeName(m.ReturnType))
                    .Set("parameters", string.Join(", ",
                        m.GetParameters().Select(
                            pa => TypeName(pa.ParameterType)
                                  + " " + pa.Name))));
            described.SetObjects("public_statics", statics);

            var props = type
                .GetProperties(BindingFlags.Public | BindingFlags.Static)
                .OrderBy(pr => pr.Name, StringComparer.Ordinal)
                .Select(pr => new JsonObj()
                    .Set("name", pr.Name)
                    .Set("type", TypeName(pr.PropertyType)));
            described.SetObjects("public_static_properties", props);

            var fields = type
                .GetFields(BindingFlags.Public | BindingFlags.Instance)
                .OrderBy(f => f.Name, StringComparer.Ordinal)
                .Select(f => new JsonObj()
                    .Set("name", f.Name)
                    .Set("type", TypeName(f.FieldType))
                    .Set("enum_values", EnumValues(f.FieldType)));
            described.SetObjects("fields", fields);

            var enums = type
                .GetFields(BindingFlags.Public | BindingFlags.Instance)
                .Select(f => f.FieldType)
                .Where(t => t.IsEnum)
                .Distinct()
                .Select(t => DescribeType(t, t.FullName));
            described.SetObjects("field_enums", enums);
            return described;
        }

        private static string TypeName(Type type)
        {
            if (!type.IsGenericType) return type.FullName;
            var args = string.Join(",", type.GetGenericArguments()
                .Select(a => a.FullName ?? a.Name));
            return type.GetGenericTypeDefinition().FullName
                   + "<" + args + ">";
        }

        private static string EnumValues(Type type)
        {
            var element = type.IsArray ? type.GetElementType() : type;
            if (element == null || !element.IsEnum) return null;
            return string.Join(", ", Enum.GetNames(element));
        }
    }
}
