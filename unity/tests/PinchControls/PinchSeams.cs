// The seams tests/csharp/pinch_controls/UnityShim.cs + Selection.cs gave the
// harness, rebuilt for Unity:
//
//   Live        the LIVE AvatarFactory.Bridge pinch statics, by reflection
//               (typed delegates onto the private methods; no copied code).
//   LiveInj     the generated mirror (Mirror/PinchLiveInj.g.cs) plus the
//               injectable reader, exactly the harness's LiveInj.
//   Before,     the frozen pre-fix copies (Frozen/PinchBefore*.g.cs) plus the
//   BeforeFold  RoundF the harness shim supplied (RigPose.cs's, verbatim).
using System;
using System.Collections.Generic;
using AfBridgeTests.Support;
using AvatarFactory;
using UnityEngine;

namespace AfBridgeTests.PinchControls
{
    public delegate void ReaderFn(Vector3 p, Func<int, Vector3> W, int[] tris, List<int> list,
                                  out float dist, out float side, out Vector3 nearest);

    public delegate JsonObj ChainFn(Func<int, Vector3> W, List<int> thumbVerts, int[] tris,
                                    List<int> partnerTris, List<int> thumbTris,
                                    HashSet<int> partnerVerts, out int crossingCount);

    public static class Live
    {
        static Func<Func<int, Vector3>, int[], List<int>, KeyValuePair<JsonObj, bool>> contact;
        static ReaderFn read;
        static Func<IList<float[]>, IList<int>, float, float, float, List<int>> rank;
        static ChainFn chain;
        static Func<Func<int, Vector3>, List<int>, int[], List<int>, Transform, Transform, float[]> gap;

        public static KeyValuePair<JsonObj, bool> Controls(Func<int, Vector3> W, int[] t, List<int> p)
        {
            if (contact == null)
                contact = LiveBridge.Fn<Func<Func<int, Vector3>, int[], List<int>, KeyValuePair<JsonObj, bool>>>("ContactControls");
            return contact(W, t, p);
        }

        public static void Read(Vector3 q, Func<int, Vector3> W, int[] t, List<int> p, out float d, out float s, out Vector3 n)
        {
            if (read == null) read = LiveBridge.Fn<ReaderFn>("NearestOnTris");
            read(q, W, t, p, out d, out s, out n);
        }

        // Selection.cs: RankPinchStarts(g, c, contact, frame, 2.0f)
        public static List<int> Rank(IList<float[]> g, IList<int> c, float contactMm, float frame)
        {
            if (rank == null) rank = LiveBridge.Fn<Func<IList<float[]>, IList<int>, float, float, float, List<int>>>("RankPinchStarts");
            return rank(g, c, contactMm, frame, 2.0f);
        }

        public static JsonObj Chain(Func<int, Vector3> W, List<int> tv, int[] tris, List<int> pt, List<int> tt,
                                    HashSet<int> pv, out int n)
        {
            if (chain == null) chain = LiveBridge.Fn<ChainFn>("ChainCheck");
            return chain(W, tv, tris, pt, tt, pv, out n);
        }

        public static float[] Gap(Func<int, Vector3> W, List<int> tv, int[] tris, List<int> pt, Transform t, Transform p)
        {
            if (gap == null) gap = LiveBridge.Fn<Func<Func<int, Vector3>, List<int>, int[], List<int>, Transform, Transform, float[]>>("PadGap");
            return gap(W, tv, tris, pt, t, p);
        }
    }
}

namespace AfBridgeTests.Mirror
{
    // the live members minus NearestOnTris: every read goes through Reader
    static partial class LiveInj
    {
        public static AfBridgeTests.PinchControls.ReaderFn Reader;
        private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
        private static void NearestOnTris(Vector3 p, Func<int, Vector3> W, int[] tris, List<int> list,
                                          out float dist, out float side, out Vector3 nearest)
        { Reader(p, W, tris, list, out dist, out side, out nearest); }
        public static KeyValuePair<JsonObj, bool> Controls(Func<int, Vector3> W, int[] t, List<int> p) { return ContactControls(W, t, p); }
    }
}

namespace AvatarFactoryBefore.Pinch
{
    static partial class Before
    {
        private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
        public static KeyValuePair<JsonObj, bool> Controls(Func<int, Vector3> W, int[] t, List<int> p) { return ContactControls(W, t, p); }
    }

    // the pinch path as it stood before the fold-test fix (2026-09-28)
    static partial class BeforeFold
    {
        private static float RoundF(float value, int places) { return (float)Math.Round(value, places); }
        public static KeyValuePair<JsonObj, bool> Controls(Func<int, Vector3> W, int[] t, List<int> p) { return ContactControls(W, t, p); }
    }
}
