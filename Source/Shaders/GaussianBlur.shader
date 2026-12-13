#include "./Flax/Common.hlsl"


// Constant buffers data passed from CPU to GPU
META_CB_BEGIN(0, CBData)
float Sigma;//In this, Sigma
float Radius;//In this, radius
float SeaLevel;
int MapWidth;
int MaximumSteps;
int BufferA, BufferB, BufferC;
META_CB_END




StructuredBuffer<float> Input : register(t0);//heightmap
RWStructuredBuffer<float> Output : register(u0);//heightmap

META_CS(true, FEATURE_LEVEL_SM5)
[numthreads(32, 32, 1)]
void Blur(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    float totalWeight = 0.0;
    float Average = 0.0;

    float2 Point = dispatchThreadID.xy;
    float2 GaussianPoints = float2(0,0);



    for (int dx = -Radius; dx <= Radius; dx++)
    {
        for (int dy = -Radius; dy <= Radius; dy++)
        {
            GaussianPoints.x = clamp(Point.x + dx, 0, MapWidth - 1);
            GaussianPoints.y = clamp(Point.y + dy, 0, MapWidth - 1);

            float w = exp(-((float)dx * dx + (float)dy * dy) / Sigma);
            Average += w * Input[(int)((GaussianPoints.y * MapWidth) + GaussianPoints.x)];
            totalWeight += w;
        }
    }

    Output[(int)(Point.x + (Point.y * MapWidth))] = Average / totalWeight;
}
