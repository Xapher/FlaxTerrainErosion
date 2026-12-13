#include "./Flax/Common.hlsl"
META_CB_BEGIN(0, CBData)
   float MinStrength;
   float MaxStrength;
   float SeaLevel;
   int MapWidth;
   int MaximumSteps;
   int PointCount, BufferB, BufferC;
META_CB_END


StructuredBuffer<float2> ErosionPoints: register(t0);//ErosionPoints
RWStructuredBuffer<float> Output : register(u0);//Eroded Heightmap
 

int MaxSteps = 128;
static const float MinSlope = 0.005, DepositSpeed = 0.3, EvaporateSpeed = 0.01;

static const float InitialWater = 1.0, InitialSpeed = 1.0, Inertia = 0.05, Gravity = 4.0, SedimentCapacity = 8000.0;



static const float DepositWeights[3][3]  = {
	{0.0864080615, 0.1635919575, 0.0864080615},
	{0.1635919575, 0, 0.1635919575},
	{0.0864080615, 0.1635919575, 0.0864080615}
};





int IndexOf(int2 CellPos) {
	return CellPos.x + (CellPos.y * MapWidth);
}


float SampleIndexHeight(int Pos) {
	return Output[Pos];
}



float SampleHeight(float2 Point){

	int2 TempCell = float2(floor(Point.x), floor(Point.y));
	int TempIndex = TempCell.x + (TempCell.y * MapWidth);
	float2 TempWeights = float2(Point - TempCell);

	return lerp(lerp(SampleIndexHeight(TempIndex), SampleIndexHeight(TempIndex + 1), TempWeights.x), lerp(SampleIndexHeight(TempIndex + MapWidth), SampleIndexHeight(TempIndex + MapWidth + 1), TempWeights.x), TempWeights.y);
}


float SampleCellHeight(int2 Point){
	return Output[Point.x + (Point.y * MapWidth)];
}

float InverseLerp(float A, float B, float T) {
	//T - A / B - A?
	return (T - A) / (B - A);
}

float ClampedInverseLerp(float A, float B, float T) {
	//T - A / B - A?
	return saturate((T - A) / (B - A));
}






void Erode(float2 p, float2 Weights, float amount)
{
    int i = IndexOf(p);
    Output[i]             -= amount * (1 - Weights.x) * (1 - Weights.y);
    Output[i + 1]         -= amount * Weights.x       * (1 - Weights.y);
    Output[i + MapWidth]     -= amount * (1 - Weights.x) * Weights.y;
    Output[i + (MapWidth + 1)] -= amount * Weights.x       * Weights.y;
}

META_CS(true, FEATURE_LEVEL_SM5)
[numthreads(1024, 1, 1)]
void ErodeLogic(uint3 id : SV_DispatchThreadID)
{
	float2 DropletPosition = ErosionPoints[id.x];

	if(SampleHeight(DropletPosition) < SeaLevel){
		return;
	}
	

	
	float WaterLevel = InitialWater;
	float Sediment = 0.0;

	int CurrentPosition;
	int2 HeightPoint;
	float2 Weights;



	//PerStep Variables
	float Left, Right, Up, Down, Magnitude, HeightDelta, SlopeIntensity, Strength, WaterDelta, TotalSedimentTaken, SedimentKept;

	float2 Grad, Direction;


	for(int i = 0; i < MaximumSteps; i++){
		HeightPoint = int2(floor(DropletPosition.x), floor(DropletPosition.y));//Cell
		CurrentPosition = IndexOf(HeightPoint);
		Weights = float2(DropletPosition.x - HeightPoint.x, DropletPosition.y - HeightPoint.y);
		
		//get the four heights
		//get the height between (Where the point actually is)
		//get the difference between lowest point
		//modify all four heights based off of weights
		Left = SampleIndexHeight(CurrentPosition);
		Right = SampleIndexHeight(CurrentPosition + 1);
		Up = SampleIndexHeight(CurrentPosition + MapWidth);
		Down = SampleIndexHeight(CurrentPosition + (MapWidth + 1));

		Grad = float2(lerp(Right - Left, Down - Up, Weights.y), lerp(Up - Left, Down - Right, Weights.x));
		Magnitude = length(Grad);
		if(Magnitude < MinSlope)
		{
			break;
		}

		Direction = -Grad / Magnitude;


		HeightDelta = (SampleHeight(DropletPosition) - SampleHeight(DropletPosition + Direction));

		if(HeightDelta <= 0){
			//Uphill, I'm not sure what to put here
		}

		SlopeIntensity = ClampedInverseLerp(260, 8000, HeightDelta);
		Strength = clamp(lerp(MinStrength, MaxStrength, SlopeIntensity), MinStrength, MaxStrength);
		//float Strength = .01;
		WaterDelta = lerp(0.001, 0.01, SlopeIntensity);
		
		
		WaterLevel -= WaterDelta;
	


		TotalSedimentTaken = HeightDelta * Strength;//Negative
		SedimentKept = TotalSedimentTaken * Strength;

		Erode(DropletPosition, Weights, (TotalSedimentTaken));
		
		DropletPosition += Direction;
	}
}