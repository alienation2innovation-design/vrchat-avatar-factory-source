// Shared plumbing for the ported harness tests (see unity/tests/README.md).
//
//   Env          the repo root (AF_REPO_ROOT) and the output dir
//                (AF_UNITY_TEST_OUT), both set by tools.af.unity_tests; a
//                missing variable or fixture FAILS the test, never skips it.
//   LiveBridge   the LIVE AvatarFactory.Bridge private/internal statics, by
//                reflection -- never a copy of their code.
//   JsonView     reads back what the LIVE JsonObj wrote (it only serialises).
//   JsonClose    the pytest wrapper's `_close`: same keys, numbers within a
//                tolerance, everything else equal.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using NUnit.Framework;

namespace AfBridgeTests.Support
{
    public static class Env
    {
        public static string RepoRoot
        {
            get
            {
                var root = Environment.GetEnvironmentVariable("AF_REPO_ROOT");
                if (string.IsNullOrEmpty(root))
                    Assert.Fail("AF_REPO_ROOT is unset: run these tests through "
                                + "`python -m tools.af.unity_tests <lineage>`, which sets it");
                if (!Directory.Exists(root))
                    Assert.Fail("AF_REPO_ROOT does not exist: " + root);
                return root;
            }
        }

        public static string Fixture(string relative)
        {
            var path = Path.Combine(RepoRoot, relative.Replace('/', Path.DirectorySeparatorChar));
            if (!File.Exists(path)) Assert.Fail("fixture missing: " + path);
            return path;
        }

        /// <summary>A directory the Python side reads the emitted output from.</summary>
        public static string OutDir(string harness)
        {
            var root = Environment.GetEnvironmentVariable("AF_UNITY_TEST_OUT");
            if (string.IsNullOrEmpty(root))
                Assert.Fail("AF_UNITY_TEST_OUT is unset: run these tests through "
                            + "`python -m tools.af.unity_tests <lineage>`, which sets it");
            var dir = Path.Combine(root, harness);
            Directory.CreateDirectory(dir);
            return dir;
        }
    }

    /// <summary>The live bridge's non-public statics, reached by reflection.</summary>
    public static class LiveBridge
    {
        public static readonly Type Type = typeof(AvatarFactory.Bridge);
        private const BindingFlags Any = BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public;

        public static MethodInfo Method(string name, params Type[] args)
        {
            var m = Type.GetMethod(name, Any, null, args, null);
            if (m == null)
                Assert.Fail("AvatarFactory.Bridge." + name + "(" + string.Join(", ", args.Select(a => a.Name).ToArray())
                            + ") not found in the live bridge");
            return m;
        }

        /// <summary>A typed delegate onto the live static method whose signature is D's.</summary>
        public static D Fn<D>(string name) where D : class
        {
            var invoke = typeof(D).GetMethod("Invoke");
            var m = Method(name, invoke.GetParameters().Select(p => p.ParameterType).ToArray());
            return (D)(object)Delegate.CreateDelegate(typeof(D), m);
        }

        public static object Static(string name)
        {
            var f = Type.GetField(name, Any);
            if (f == null) Assert.Fail("AvatarFactory.Bridge." + name + " not found in the live bridge");
            return f.GetValue(null);
        }

        public static object Get(object instance, string field)
        {
            var f = instance.GetType().GetField(field, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (f == null) Assert.Fail(instance.GetType().Name + "." + field + " not found");
            return f.GetValue(instance);
        }
    }

    public sealed class JNum
    {
        public string Raw;
        public double Value;
        public override string ToString() { return Raw; }
    }

    /// <summary>A small strict JSON reader: objects (last key wins, as the
    /// harness shim's dictionary did), arrays, strings, numbers (raw text
    /// kept so a float reads back exactly), true/false/null.</summary>
    public static class MiniJson
    {
        public static object Parse(string text)
        {
            var i = 0;
            var v = Value(text, ref i);
            Ws(text, ref i);
            if (i != text.Length) throw new FormatException("trailing text at " + i);
            return v;
        }

        private static bool At(string s, int i, string word) { return string.CompareOrdinal(s, i, word, 0, word.Length) == 0; }

        private static void Ws(string s, ref int i) { while (i < s.Length && char.IsWhiteSpace(s[i])) i++; }

        private static object Value(string s, ref int i)
        {
            Ws(s, ref i);
            if (i >= s.Length) throw new FormatException("unexpected end");
            var c = s[i];
            if (c == '{')
            {
                var o = new Dictionary<string, object>();
                var order = new List<string>();
                i++;
                Ws(s, ref i);
                if (s[i] == '}') { i++; return o; }
                while (true)
                {
                    Ws(s, ref i);
                    var k = Str(s, ref i);
                    Ws(s, ref i);
                    if (s[i] != ':') throw new FormatException("expected : at " + i);
                    i++;
                    o[k] = Value(s, ref i);
                    Ws(s, ref i);
                    if (s[i] == ',') { i++; continue; }
                    if (s[i] == '}') { i++; return o; }
                    throw new FormatException("expected , or } at " + i);
                }
            }
            if (c == '[')
            {
                var a = new List<object>();
                i++;
                Ws(s, ref i);
                if (s[i] == ']') { i++; return a; }
                while (true)
                {
                    a.Add(Value(s, ref i));
                    Ws(s, ref i);
                    if (s[i] == ',') { i++; continue; }
                    if (s[i] == ']') { i++; return a; }
                    throw new FormatException("expected , or ] at " + i);
                }
            }
            if (c == '"') return Str(s, ref i);
            if (At(s, i, "true")) { i += 4; return true; }
            if (At(s, i, "false")) { i += 5; return false; }
            if (At(s, i, "null")) { i += 4; return null; }
            var start = i;
            while (i < s.Length && "+-0123456789.eE".IndexOf(s[i]) >= 0) i++;
            var raw = s.Substring(start, i - start);
            if (raw.Length == 0)
            {
                // NaN / Infinity as float.ToString("R") writes them (not JSON, but the bridge may)
                foreach (var word in new[] { "NaN", "-Infinity", "Infinity" })
                    if (At(s, start, word)) { i = start + word.Length; return new JNum { Raw = word, Value = double.Parse(word, CultureInfo.InvariantCulture) }; }
                throw new FormatException("unexpected '" + c + "' at " + i);
            }
            return new JNum { Raw = raw, Value = double.Parse(raw, NumberStyles.Float, CultureInfo.InvariantCulture) };
        }

        private static string Str(string s, ref int i)
        {
            if (s[i] != '"') throw new FormatException("expected string at " + i);
            i++;
            var sb = new StringBuilder();
            while (s[i] != '"')
            {
                if (s[i] == '\\')
                {
                    i++;
                    switch (s[i])
                    {
                        case 'n': sb.Append('\n'); break;
                        case 'r': sb.Append('\r'); break;
                        case 't': sb.Append('\t'); break;
                        case 'b': sb.Append('\b'); break;
                        case 'f': sb.Append('\f'); break;
                        case 'u': sb.Append((char)int.Parse(s.Substring(i + 1, 4), NumberStyles.HexNumber)); i += 4; break;
                        default: sb.Append(s[i]); break;
                    }
                    i++;
                }
                else sb.Append(s[i++]);
            }
            i++;
            return sb.ToString();
        }
    }

    /// <summary>Read-back of one live JsonObj, with the harness shims' accessors.</summary>
    public sealed class JsonView
    {
        public readonly Dictionary<string, object> Values;

        public JsonView(AvatarFactory.JsonObj obj) : this(obj.ToString()) { }

        public JsonView(string json)
        {
            Values = MiniJson.Parse(json) as Dictionary<string, object>;
            if (Values == null) throw new FormatException("not a JSON object: " + json);
        }

        public object Get(string key) { object v; return Values.TryGetValue(key, out v) ? v : null; }

        /// <summary>the pinch shim: the int, or -1 when absent</summary>
        public int Int(string key)
        {
            var n = Get(key) as JNum;
            return n == null ? -1 : (int)n.Value;
        }

        /// <summary>the runtime-surface shim: the float, or NaN when absent or not a number</summary>
        public float F(string key)
        {
            var n = Get(key) as JNum;
            return n == null ? float.NaN : float.Parse(n.Raw, NumberStyles.Float, CultureInfo.InvariantCulture);
        }

        /// <summary>the string, or null when absent or not a string</summary>
        public string S(string key) { return Get(key) as string; }
    }

    public static class JsonClose
    {
        /// <summary>tests/unit/motion/test_tpose_reference_harness.py `_close`:
        /// the first difference, or null when a and b agree.</summary>
        public static string Diff(object a, object b, double tol, string path = "")
        {
            var da = a as Dictionary<string, object>;
            var db = b as Dictionary<string, object>;
            if (da != null && db != null)
            {
                var ka = new HashSet<string>(da.Keys);
                if (!ka.SetEquals(db.Keys))
                    return path + ": keys " + string.Join(",", ka.Except(db.Keys).Concat(db.Keys.Except(ka)).OrderBy(k => k, StringComparer.Ordinal).ToArray());
                foreach (var k in da.Keys)
                {
                    var d = Diff(da[k], db[k], tol, path + "/" + k);
                    if (d != null) return d;
                }
                return null;
            }
            var la = a as List<object>;
            var lb = b as List<object>;
            if (la != null && lb != null)
            {
                if (la.Count != lb.Count) return path + ": length " + la.Count + " vs " + lb.Count;
                for (var i = 0; i < la.Count; i++)
                {
                    var d = Diff(la[i], lb[i], tol, path + "[" + i + "]");
                    if (d != null) return d;
                }
                return null;
            }
            var na = a as JNum;
            var nb = b as JNum;
            if (na != null)
            {
                if (nb == null) return path + ": " + na + " vs " + Show(b);
                return Math.Abs(na.Value - nb.Value) <= tol ? null : path + ": " + na + " vs " + nb;
            }
            if (a == null) return b == null ? null : path + ": null vs " + Show(b);
            return a.Equals(b) ? null : path + ": " + Show(a) + " vs " + Show(b);
        }

        private static string Show(object o) { return o == null ? "null" : o is string ? "'" + o + "'" : o.ToString(); }
    }
}
