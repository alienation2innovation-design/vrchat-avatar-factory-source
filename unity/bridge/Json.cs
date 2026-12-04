// A tiny, deterministic JSON writer.
//
// WHY NOT JsonUtility: it cannot serialise a dictionary, it cannot
// serialise a nested list of mixed shapes, and it silently emits `{}`
// for anything it does not understand. A report that quietly loses a
// field is worse than no report, because the factory would read the
// gap as "nothing to say".
//
// Keys are written in INSERTION ORDER, so two runs of the same code
// produce byte-identical reports. That is what lets the factory diff
// one run against another.
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace AvatarFactory
{
    public sealed class JsonObj
    {
        private readonly List<KeyValuePair<string, string>> _fields =
            new List<KeyValuePair<string, string>>();

        public JsonObj Set(string key, string value)
        {
            _fields.Add(new KeyValuePair<string, string>(
                key, value == null ? "null" : Json.Str(value)));
            return this;
        }

        public JsonObj Set(string key, bool value)
        {
            _fields.Add(new KeyValuePair<string, string>(
                key, value ? "true" : "false"));
            return this;
        }

        public JsonObj Set(string key, int value)
        {
            _fields.Add(new KeyValuePair<string, string>(
                key, value.ToString(CultureInfo.InvariantCulture)));
            return this;
        }

        public JsonObj Set(string key, float value)
        {
            _fields.Add(new KeyValuePair<string, string>(
                key, value.ToString("R", CultureInfo.InvariantCulture)));
            return this;
        }

        public JsonObj Set(string key, JsonObj value)
        {
            _fields.Add(new KeyValuePair<string, string>(
                key, value == null ? "null" : value.ToString()));
            return this;
        }

        public JsonObj SetRaw(string key, string rawJson)
        {
            _fields.Add(new KeyValuePair<string, string>(
                key, string.IsNullOrEmpty(rawJson) ? "null" : rawJson));
            return this;
        }

        public JsonObj SetStrings(string key, IEnumerable<string> items)
        {
            var sb = new StringBuilder("[");
            var first = true;
            foreach (var item in items)
            {
                if (!first) sb.Append(",");
                sb.Append(Json.Str(item));
                first = false;
            }
            sb.Append("]");
            return SetRaw(key, sb.ToString());
        }

        public JsonObj SetObjects(string key, IEnumerable<JsonObj> items)
        {
            var sb = new StringBuilder("[");
            var first = true;
            foreach (var item in items)
            {
                if (!first) sb.Append(",");
                sb.Append(item == null ? "null" : item.ToString());
                first = false;
            }
            sb.Append("]");
            return SetRaw(key, sb.ToString());
        }

        /// <summary>Was this key recorded as literal `true`?</summary>
        public bool Got(string key)
        {
            foreach (var field in _fields)
            {
                if (field.Key == key) return field.Value == "true";
            }
            return false;
        }

        public override string ToString()
        {
            var sb = new StringBuilder("{");
            for (var i = 0; i < _fields.Count; i++)
            {
                if (i > 0) sb.Append(",");
                sb.Append(Json.Str(_fields[i].Key));
                sb.Append(":");
                sb.Append(_fields[i].Value);
            }
            sb.Append("}");
            return sb.ToString();
        }
    }

    public static class Json
    {
        public static string Str(string value)
        {
            if (value == null) return "null";
            var sb = new StringBuilder("\"");
            foreach (var c in value)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 0x20 || c == 0x7f)
                        {
                            sb.Append("\\u");
                            sb.Append(((int)c).ToString(
                                "x4", CultureInfo.InvariantCulture));
                        }
                        else
                        {
                            sb.Append(c);
                        }
                        break;
                }
            }
            sb.Append("\"");
            return sb.ToString();
        }
    }
}
