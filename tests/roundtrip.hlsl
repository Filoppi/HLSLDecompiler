cbuffer Params : register(b2)
{
    float2 scale;
    float exposure;
    uint index;
    row_major float3x4 transforms[3];
    column_major float4x3 projection;
};

float4 vs(float4 position : POSITION, float2 uv : TEXCOORD0, out float2 coord : TEXCOORD0, out float fog : TEXCOORD1) : SV_Position
{
    coord = uv * scale;
    fog = exposure;
    return mul(projection, mul(transforms[index % 3], position));
}

Texture2D<float4> source : register(t2);
SamplerState linearSampler : register(s1);

float4 ps(float2 coord : TEXCOORD0, float fog : TEXCOORD1) : SV_Target
{
    float4 sum = 0;
    [loop] for (int i = 1; i < 15; ++i)
        sum += source.Sample(linearSampler, coord + i * scale, int2(-1, 2));
    return sum * fog;
}

#ifdef COMPUTE
struct Pair
{
    uint a;
    uint b;
};

RWStructuredBuffer<Pair> result : register(u0);
groupshared uint values[64];

[numthreads(64, 1, 1)]
void cs(uint lane : SV_GroupIndex)
{
    values[lane] = lane * 17;
    [loop] for (uint step = 1; step < 64; step <<= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane % (2 * step) == 0)
            values[lane] += values[lane + step];
    }
    if (lane == 0)
        InterlockedAdd(result[0].b, values[0]);
}
#endif
