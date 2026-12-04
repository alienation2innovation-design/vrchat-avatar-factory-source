// AF Review view modes. Used ONLY as a per-camera REPLACEMENT shader (Camera.SetReplacementShader): the original
// SkinnedMeshRenderers, meshes, prefabs and materials are never changed; per-instance parameters come from
// MaterialPropertyBlocks (runtime only). Mode is _AFMode:
//   0 albedo (unlit texture)  1 flat-shaded clay (per-face normals)  2 smooth-normals clay  3 world-space normals
//   4 UV checker on clay      5 backface (back faces red)             6 vertex-weight heat (_AFV per vertex id)
//   7 strain heat (_AFV = posed/bind mean edge length ratio, blue compressed .. red stretched)
//   8 'lit approximation' = albedo x clay shading (used only under a wireframe overlay of the Lit view)
// _AFWire > 0.5 draws the triangle edges (geometry-shader barycentrics) in _AFWireColor on top of ANY mode.
Shader "AFReview/Views"
{
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Cull Off
        ZWrite On
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma geometry geom
            #pragma fragment frag
            #pragma target 4.0
            #include "UnityCG.cginc"

            sampler2D _MainTex; float4 _MainTex_ST; fixed4 _Color;
            float _AFMode, _AFWire; float4 _AFWireColor;
            sampler2D _AFV; float _AFVW;        // per-vertex scalar, packed row-major in a square RFloat texture
            float4 _AFVRange;                   // x = value at t=0, y = value at t=1 (weights: 0..1)

            struct appdata { float4 vertex : POSITION; float3 normal : NORMAL; float2 uv : TEXCOORD0; uint vid : SV_VertexID; };
            struct v2f { float4 pos : SV_POSITION; float3 wpos : TEXCOORD0; float3 wn : TEXCOORD1; float2 uv : TEXCOORD2; float v : TEXCOORD3; };
            struct g2f { v2f d; float3 bary : TEXCOORD4; };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.wpos = mul(unity_ObjectToWorld, v.vertex).xyz;
                o.wn = UnityObjectToWorldNormal(v.normal);
                o.uv = v.uv;
                float2 uv = float2(fmod((float)v.vid, _AFVW) + 0.5, floor((float)v.vid / _AFVW) + 0.5) / _AFVW;
                o.v = (_AFMode > 5.5 && _AFMode < 7.5) ? tex2Dlod(_AFV, float4(uv, 0, 0)).r : 0;
                return o;
            }

            [maxvertexcount(3)]
            void geom(triangle v2f i[3], inout TriangleStream<g2f> stream)
            {
                g2f o;
                o.d = i[0]; o.bary = float3(1, 0, 0); stream.Append(o);
                o.d = i[1]; o.bary = float3(0, 1, 0); stream.Append(o);
                o.d = i[2]; o.bary = float3(0, 0, 1); stream.Append(o);
            }

            float3 Ramp(float t)   // dark = 0, then blue - cyan - green - yellow - red
            {
                t = saturate(t);
                float3 c = float3(saturate(1.5 - abs(4 * t - 3)), saturate(1.5 - abs(4 * t - 2)), saturate(1.5 - abs(4 * t - 1)));
                return lerp(float3(0.10, 0.10, 0.12), c, saturate(t * 20));
            }
            float3 Clay(float3 n)
            {
                float3 nv = mul((float3x3)UNITY_MATRIX_V, n);
                float l = 0.30 + 0.55 * saturate(dot(nv, normalize(float3(-0.35, 0.55, 0.75)))) + 0.25 * saturate(dot(nv, normalize(float3(0.6, -0.2, 0.6))));
                return float3(0.74, 0.72, 0.68) * l;
            }

            fixed4 frag(g2f g, fixed facing : VFACE) : SV_Target
            {
                v2f i = g.d;
                bool front = facing > 0;
                int m = (int)(_AFMode + 0.5);
                if (m != 5 && !front) discard;               // every mode but 'backface' culls back faces
                float3 vdir = normalize(_WorldSpaceCameraPos - i.wpos);
                float3 nf = normalize(cross(ddy(i.wpos), ddx(i.wpos)));
                if (dot(nf, vdir) < 0) nf = -nf;             // face normal, oriented to the viewer
                float3 ns = normalize(i.wn);
                if (!front) ns = -ns;
                float3 col;
                if (m == 0) col = tex2D(_MainTex, TRANSFORM_TEX(i.uv, _MainTex)).rgb * _Color.rgb;
                else if (m == 1) col = Clay(nf);
                else if (m == 2) col = Clay(ns);
                else if (m == 3) col = ns * 0.5 + 0.5;
                else if (m == 4)
                {
                    float2 g = floor(i.uv * 16.0);
                    float c = fmod(g.x + g.y, 2.0);
                    col = lerp(float3(0.85, 0.85, 0.85), float3(0.15, 0.15, 0.18), c) * (0.55 + 0.45 * Clay(ns).x);
                    float2 f = frac(i.uv * 16.0); if (min(min(f.x, f.y), min(1 - f.x, 1 - f.y)) < 0.02) col = float3(0.9, 0.3, 0.1);
                }
                else if (m == 5) col = front ? Clay(ns) : float3(0.95, 0.10, 0.10);
                else if (m == 8) col = tex2D(_MainTex, TRANSFORM_TEX(i.uv, _MainTex)).rgb * _Color.rgb * (Clay(ns) / float3(0.74, 0.72, 0.68));
                else if (m == 6) col = Ramp((i.v - _AFVRange.x) / max(1e-6, _AFVRange.y - _AFVRange.x));
                else
                {
                    float t = clamp(i.v, -1, 1);           // signed log-ratio, already scaled to +-1
                    col = t < 0 ? lerp(float3(0.82, 0.82, 0.82), float3(0.1, 0.25, 0.95), -t) : lerp(float3(0.82, 0.82, 0.82), float3(0.95, 0.12, 0.08), t);
                }
                if (_AFWire > 0.5)
                {
                    float3 d = fwidth(g.bary);
                    float3 a = smoothstep(float3(0, 0, 0), d * 1.6, g.bary);
                    col = lerp(_AFWireColor.rgb, col, min(min(a.x, a.y), a.z));
                }
                return fixed4(col, 1);
            }
            ENDCG
        }
    }
}
