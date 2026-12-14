#ifdef MODEL51
struct Params
{
    float4 tint;
};

ConstantBuffer<Params> param[3] : register(b2, space1);
Texture2D tex[8] : register(t5, space2);
SamplerState samp : register(s2, space3);

float4 table(float2 uv : TEXCOORD0) : SV_Target
{
    return param[1].tint * tex[NonUniformResourceIndex((uint)uv.x)].Sample(samp, uv);
}

RWBuffer<float2> magnitudes : register(u0);
cbuffer MagnitudeInputs : register(b0)
{
    float4 values;
};

[numthreads(1, 1, 1)]
void minPrecisionAbs()
{
    min16float4 v = (min16float4)values + 1;
    magnitudes[0] = max(abs(v.zw), abs(v.xy));
}
#else
cbuffer Camera : register(b2)
{
    float fovy : packoffset(c12.w);
};

cbuffer GFD_VSCONST_TOON_OUTLINE : register(b7)
{
    float outlineThickness;
    float outlineThinMax;
    float2 outlineThinFade;
};

float2 outline(float4 v : TEXCOORD0) : SV_Target
{
    return mad(v.ww, fovy, -float2(outlineThinFade.x, outlineThinMax));
}

float2 mask(float4 v : TEXCOORD0) : SV_Target
{
    return v.x > v.y ? float2(0.5, 0.25) : 0;
}

float4 packed(float4 position : POSITION, out float fog : TEXCOORD1, out centroid float3 rgb : COLOR0,
              out float2 uv : TEXCOORD2, out float2 uv2 : TEXCOORD3) : SV_Position
{
    fog = position.w;
    rgb = position.xyz;
    uv = position.xy;
    uv2 = position.zw;
    return position;
}

float4 split(float4 position : POSITION, out float3 uv : TEXCOORD0, out nointerpolation float a : TEXCOORD1,
             out nointerpolation uint b : TEXCOORD2, out float4 color : COLOR0) : SV_Position
{
    uv = position.xyz;
    a = position.w;
    b = asuint(position.x);
    color = position.wxyz;
    return position;
}

cbuffer View : register(b0)
{
    float4x4 ScreenToWorldMatrix : packoffset(c0);
    bool bDecompressSceneColor : packoffset(c4);
    float3 ColorScale : packoffset(c4.y);
    float4 OverlayColor : packoffset(c5);
    float InverseGamma : packoffset(c6);
};

float4 colorScalePS(float4 pos : TEXCOORD0) : SV_Target
{
    float4 color = mul(ScreenToWorldMatrix, pos) * OverlayColor;
    if (bDecompressSceneColor)
        color.rgb = pow(abs(color.rgb), InverseGamma);
    return float4(color.rgb * ColorScale, color.a);
}

float4 packedPS(float2 a : TEXCOORD0, float2 b : TEXCOORD1, float scale : TEXCOORD2, float3 rgb : TEXCOORD3) : SV_Target
{
    return float4(a.yx, b.xy) * float4(rgb, scale);
}

#ifdef LEGACY_SAMPLER
sampler2D legacy : register(s1);
Texture2D shadowMap : register(t2);
SamplerComparisonState legacy_s : register(s3);

float4 combinedSampler(float2 uv : TEXCOORD0) : SV_Target
{
    return tex2D(legacy, uv) + shadowMap.SampleCmpLevelZero(legacy_s, uv, 0.3);
}
#endif

float indexedMin(float4 value : TEXCOORD0) : SV_Target
{
    float distances[4];
    [loop] for (int i = 0; i < 4; ++i)
        distances[i] = abs(value[i] - value.w);
    return min(min(distances[0], distances[1]), min(distances[2], distances[3]));
}

uint4 bits(nointerpolation int4 v : TEXCOORD0, float2 uv : TEXCOORD1) : SV_Target
{
    int4 high = v >> 3;
    uint4 low = (asuint(v) & 31u) | (asuint(v.wzyx) << 5);
    return uv.x < uv.y ? 0u : low ^ asuint(high);
}

RWByteAddressBuffer flags : register(u0);
cbuffer Counts : register(b1)
{
    uint count;
};
groupshared uint words[64];

[numthreads(64, 1, 1)]
void wordcopy(uint index : SV_GroupIndex)
{
    uint word = 0;
    [branch] if (index < count)
        word = flags.Load(index * 4) ^ 3;
    words[index] = word;
    GroupMemoryBarrierWithGroupSync();
    uint sum = (words[0] & 4) ? 1 : 0;
    [loop] for (uint i = 1; i < count; ++i)
        sum += countbits(words[i]);
    flags.Store(256 + index * 4, sum);
}
#endif
