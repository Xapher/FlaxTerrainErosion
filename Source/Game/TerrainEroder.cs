using FlaxEditor;
using FlaxEditor.Modules;
using FlaxEngine;
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace TerrainErosion;

/// <summary>
/// TerrainEroder Script.
/// </summary>
public class TerrainEroder : Script
{





    [Header("Erosion Settings"), Serialize, ShowInEditor]
    int ErosionPoints = 50000;
    [Serialize, ShowInEditor]
    int ErosionSteps = 50, MaxDropletSteps = 128;
    [Serialize, ShowInEditor]
    float SeaLevel = 0f;
    
    [Header("Strength Based On Slope"), Serialize, ShowInEditor]
    Float2 ErosionStrengthMinMax = new Float2(0.1f, 0.4f);

   

    [Header("During Step Blur Settings"), Serialize, ShowInEditor]
    float SmallSigma = 2;
    [Serialize, ShowInEditor]
    float SmallRadius = 1;


    [Header("Per Step Settings"), Serialize, ShowInEditor]
    bool BlurBetweenSteps = true;
    [Serialize, ShowInEditor]
    int BlurEveryXSteps = 5;






    [Header("Smoothing Settings"), Serialize, ShowInEditor]
    float BlurSigma = 25;
    [Serialize, ShowInEditor]
    float BlurRadius = 10;







    Float2[] DropletPositions;
    bool Ready = false;



    [StructLayout(LayoutKind.Sequential)]
    private struct CBData
    {
        public float FloatA;
        public float FloatB;
        public float FloatC;
        public int MapWidth;
        public int MaximumSteps;
        public int BufferA, BufferB, BufferC;
    }













    int FloatStride = sizeof(float), DoubleStride = sizeof(double);
    nint ShaderConstantBuffer = 0;





    
    int HeightMapWidth, HeightMapHeight;











    Shader ErosionShader, GaussianShader;
    bool IsComputeSupported;

    void CompleteSetup() {
        SetupTerrain();
        ErosionShader = Content.Load<Shader>("Content\\Shaders\\ErosionStep.flax");
        GaussianShader = Content.Load<Shader>("Content\\Shaders\\GaussianBlur.flax");
        ValidateCompute();
        if (IsComputeSupported) {
            SetupComputeAndBuffers();
        }
    }

    void ValidateCompute()
    {
        IsComputeSupported = GPUDevice.Instance.Limits.HasCompute;
    }



    GPUContext context;

    GPUBuffer HeightMapBuffer, DropletsBuffer, OutputStaging;
    GPUBuffer HeightMapBufferInputOnly;
    GCHandle HeightmapPointer, DropletPointer;
    GPUBufferDescription DropletsDesc, HeightMapDescUA, HeightMapStagingDesc, HeightMapInputOnlyDesc;

    void SetupComputeAndBuffers()
    {
        context = GPUDevice.Instance.MainContext;
        HeightMapBufferInputOnly = new GPUBuffer();
        HeightMapBuffer = new GPUBuffer();
        OutputStaging = new GPUBuffer();
        DropletsBuffer = new GPUBuffer();
        HeightmapPointer = GCHandle.Alloc(HeightMap, GCHandleType.Pinned);
        DropletsDesc = GPUBufferDescription.Structured(ErosionPoints, DoubleStride);//Setup For Old Compute Shader Layout
        HeightMapDescUA = GPUBufferDescription.Structured((int)HeightMap.Length, FloatStride, true);
        HeightMapInputOnlyDesc = GPUBufferDescription.Structured((int)HeightMap.Length, FloatStride);



        HeightMapStagingDesc = GPUBufferDescription.Structured((int)HeightMap.Length, FloatStride, true);
        HeightMapStagingDesc.Usage = GPUResourceUsage.StagingReadback;
        HeightMapStagingDesc.Flags = GPUBufferFlags.None; // staging buffers can't be bound as SRV/UAV
        ShaderConstantBuffer = ErosionShader.GPU.GetCB(0);


        DropletPositions = new Float2[ErosionPoints];
        DropletPointer = GCHandle.Alloc(DropletPositions, GCHandleType.Pinned);
    }





    Terrain Self;

    int ChunkStride = 0;
    Int2 PatchCoord;
    float[] HeightMap, OriginalHeightMap;
    bool SinglePatch = false;

    void SetupTerrain()
    {
        Self = Actor as Terrain;
        HeightMapWidth = Self.HeightmapSize;
        HeightMapHeight = Self.HeightmapSize;
        ChunkStride = Self.HeightmapSize / Self.ChunkSize;
        ConvertToHeightMap();
    }




    Dictionary<Int2, float[]> PatchHeightmaps = new Dictionary<Int2, float[]>();
    Int2 PatchesSize = new Int2();
    float[] SinglePatchHM;
    Float3[] CollisionGeom;
    int[] IndexBuffer;
    int CurrentIndex = 0;

    void ConvertToHeightMap()
    {
        if(Self.PatchesCount == 1) {
            HeightMap = new float[Self.HeightmapSize * Self.HeightmapSize];
            OriginalHeightMap = new float[Self.HeightmapSize * Self.HeightmapSize];
            Self.GetPatchCoord(0, out PatchCoord);
            Self.GetPatch(0).ExtractCollisionGeometry(out CollisionGeom, out IndexBuffer);
            for (int i = 0; i < CollisionGeom.Length; i++)
            {
                HeightMap[i] = CollisionGeom[i].Y - (float)Self.Position.Y;
                OriginalHeightMap[i] = HeightMap[i];
            }
            SinglePatch = true;
            Ready = true;
        }
        else
        {
            PatchesSize = Int2.Zero;
            for (int i = 0; i < Self.PatchesCount; i++)
            {
                Self.GetPatchCoord(i, out PatchCoord);
                PatchesSize.X = Mathf.Max(PatchesSize.X, PatchCoord.X);
                PatchesSize.Y = Mathf.Max(PatchesSize.Y, PatchCoord.Y);
            }
            PatchesSize.X += 1;
            PatchesSize.Y += 1;

            int size = Self.HeightmapSize;
            int stride = size - 1;                         // patches overlap by one vertex
            HeightMapWidth = stride * PatchesSize.X + 1;
            HeightMapHeight = stride * PatchesSize.Y + 1;
            HeightMap = new float[HeightMapWidth * HeightMapHeight];
            OriginalHeightMap = new float[HeightMapWidth * HeightMapHeight];
            PatchHeightmaps.Clear();

            for (int gx = 0; gx < PatchesSize.X; gx++)
            {
                for (int gy = 0; gy < PatchesSize.Y; gy++)
                {
                    PatchCoord.X = gx;
                    PatchCoord.Y = gy;

                    Self.GetPatch(ref PatchCoord).ExtractCollisionGeometry(out CollisionGeom, out IndexBuffer);

                    var singlePatchHM = new float[size * size];
                    for (int i = 0; i < CollisionGeom.Length; i++)
                        singlePatchHM[i] = CollisionGeom[i].Y - (float)Self.Position.Y;

                    int startX = gx * stride;
                    int startY = gy * stride;
                    for (int row = 0; row < size; row++)
                    {
                        Array.Copy(singlePatchHM, row * size, HeightMap, (startY + row) * HeightMapWidth + startX, size);
                        Array.Copy(singlePatchHM, row * size, OriginalHeightMap, (startY + row) * HeightMapWidth + startX, size);
                    }

                    PatchHeightmaps[PatchCoord] = singlePatchHM;
                }
            }
            Ready = true;
        }
    }



    int StartX = 0, EndX = 0;
    int StartY = 0, EndY = 0;

    [Button]
    unsafe void ErodeTerrain()
    {
        if (!Self)
        {
            CompleteSetup();
        }

        if (!IsComputeSupported)
        {
            Debug.LogError("Compute Not Supported.");
            return;
        }

        if (!Ready)
        {
            return;
        }

        //run erosion
        NewRandom();
        
        for (int i = 0; i < ErosionSteps; i++)
        {
            GenerateErosionPoints();
            RunErosionStep();
            if (ErosionSteps % BlurEveryXSteps == 0 && BlurBetweenSteps) {
                //Run Small Gaussian
                GaussianBlending(SmallSigma, SmallRadius);
            }
        }


        if (SinglePatch)
        {
            Self.SetupPatchHeightMap(ref PatchCoord, HeightMap, null, false);
        }
        else
        {
            int size = Self.HeightmapSize;
            int stride = size - 1;

            for (int gx = 0; gx < PatchesSize.X; gx++)
            {
                int startX = gx * stride;

                for (int gy = 0; gy < PatchesSize.Y; gy++)
                {
                    int startY = gy * stride;
                    PatchCoord.X = gx;
                    PatchCoord.Y = gy;

                    if (!PatchHeightmaps.TryGetValue(PatchCoord, out float[] patchHeights) || patchHeights.Length != size * size)
                    {
                        patchHeights = new float[size * size];
                    }

                    for (int row = 0; row < size; row++)
                    {
                        Array.Copy(
                            HeightMap, (startY + row) * HeightMapWidth + startX,
                            patchHeights, row * size,
                            size);
                    }

                    Self.SetupPatchHeightMap(ref PatchCoord, patchHeights, null, false);
                    PatchHeightmaps[PatchCoord] = patchHeights;
                }
            }
        }
        Editor.Instance.Scene.MarkSceneEdited(Level.GetScene(0));
    }







    [Button]
    unsafe void SmoothTerrain()
    {
        if (!Self)
        {
            CompleteSetup();
        }

        if (!IsComputeSupported)
        {
            Debug.LogError("Compute Not Supported.");
            return;
        }

        if (!Ready)
        {
            return;
        }

        GaussianBlending(BlurSigma, BlurRadius);


        if (SinglePatch)
        {
            Self.SetupPatchHeightMap(ref PatchCoord, HeightMap, null, false);
        }
        else
        {
            int size = Self.HeightmapSize;
            int stride = size - 1;

            for (int gx = 0; gx < PatchesSize.X; gx++)
            {
                int startX = gx * stride;

                for (int gy = 0; gy < PatchesSize.Y; gy++)
                {
                    int startY = gy * stride;
                    PatchCoord.X = gx;
                    PatchCoord.Y = gy;

                    if (!PatchHeightmaps.TryGetValue(PatchCoord, out float[] patchHeights) || patchHeights.Length != size * size)
                    {
                        patchHeights = new float[size * size];
                    }

                    for (int row = 0; row < size; row++)
                    {
                        Array.Copy(
                            HeightMap, (startY + row) * HeightMapWidth + startX,
                            patchHeights, row * size,
                            size);
                    }

                    Self.SetupPatchHeightMap(ref PatchCoord, patchHeights, null, false);
                    PatchHeightmaps[PatchCoord] = patchHeights;
                }
            }
        }
        Editor.Instance.Scene.MarkSceneEdited(Level.GetScene(0));
    }




    [Button]
    void RestoreOriginalTerrain()
    {
        if (OriginalHeightMap is not null) {
            if (SinglePatch)
            {
                Self.SetupPatchHeightMap(ref PatchCoord, OriginalHeightMap, null, false);
            }
            else
            {
                int size = Self.HeightmapSize;
                int stride = size - 1;

                for (int gx = 0; gx < PatchesSize.X; gx++)
                {
                    int startX = gx * stride;

                    for (int gy = 0; gy < PatchesSize.Y; gy++)
                    {
                        int startY = gy * stride;
                        PatchCoord.X = gx;
                        PatchCoord.Y = gy;

                        if (!PatchHeightmaps.TryGetValue(PatchCoord, out float[] patchHeights) || patchHeights.Length != size * size)
                        {
                            patchHeights = new float[size * size];
                        }

                        for (int row = 0; row < size; row++)
                        {
                            Array.Copy(
                                OriginalHeightMap, (startY + row) * HeightMapWidth + startX,
                                patchHeights, row * size,
                                size);
                        }

                        Self.SetupPatchHeightMap(ref PatchCoord, patchHeights, null, false);
                        PatchHeightmaps[PatchCoord] = patchHeights;
                    }
                }
            }
            Editor.Instance.Scene.MarkSceneEdited(Level.GetScene(0));
        }
    }














    #region Compute Stuff

    byte[] GPUData;
    unsafe void RunErosionStep()
    {
        ShaderConstantBuffer = ErosionShader.GPU.GetCB(0);
        if (ShaderConstantBuffer != IntPtr.Zero)
        {
            Debug.Log(ErosionPoints);
            var data = new CBData {FloatA = ErosionStrengthMinMax.X, FloatB = ErosionStrengthMinMax.Y,  MapWidth = HeightMapWidth, MaximumSteps = MaxDropletSteps, FloatC = SeaLevel, BufferA = ErosionSteps };
            context.UpdateCB(ShaderConstantBuffer, new IntPtr(&data));
            context.BindCB(0, ShaderConstantBuffer);
        }

        HeightMapBuffer.Init(ref HeightMapDescUA);
        context.UpdateBuffer(HeightMapBuffer, HeightmapPointer.AddrOfPinnedObject(), (uint)(HeightMap.Length * FloatStride));

        DropletsBuffer.Init(ref DropletsDesc);
        context.UpdateBuffer(DropletsBuffer, DropletPointer.AddrOfPinnedObject(), (uint)(ErosionPoints * DoubleStride));
        
        OutputStaging.Init(ref HeightMapStagingDesc);


        //Bind HeightMapBuffer to GPU
        context.BindSR(0, DropletsBuffer.View());
        context.BindUA(0, HeightMapBuffer.View());


        var cs = ErosionShader.GPU.GetCS("ErodeLogic");

        context.Dispatch(cs, GetGroupSize(DropletPositions.Length, 1024), 1, 1);

        context.Flush(); // Actually submits commands to the GPU

        context.CopyBuffer(OutputStaging, HeightMapBuffer, (uint)(HeightMap.Length * FloatStride));
        OutputStaging.GetData(out GPUData);
        MemoryMarshal.Cast<byte, float>(GPUData).CopyTo(HeightMap);
    }


    unsafe void GaussianBlending(float Sigma, float BlurRadius)
    {
        //float sigma = 450;
        //sigma = (2.0 * sigma * sigma);
        //int BlurRadius = 60;



        ShaderConstantBuffer = GaussianShader.GPU.GetCB(0);

        if (ShaderConstantBuffer != IntPtr.Zero)
        {
            var data = new CBData { FloatA = Mathf.Pow(Sigma, 2) * 2f, FloatB = BlurRadius, MapWidth = HeightMapWidth };
            context.UpdateCB(ShaderConstantBuffer, new IntPtr(&data));
            context.BindCB(0, ShaderConstantBuffer);
        }


        HeightMapBufferInputOnly.Init(ref HeightMapInputOnlyDesc);
        context.UpdateBuffer(HeightMapBufferInputOnly, HeightmapPointer.AddrOfPinnedObject(), (uint)(HeightMap.Length * FloatStride));


        HeightMapBuffer.Init(ref HeightMapDescUA);
        context.UpdateBuffer(HeightMapBuffer, HeightmapPointer.AddrOfPinnedObject(), (uint)(HeightMap.Length * FloatStride));
        



        OutputStaging.Init(ref HeightMapStagingDesc);
        context.BindSR(0, HeightMapBufferInputOnly.View());
        context.BindUA(0, HeightMapBuffer.View());
        var cs = GaussianShader.GPU.GetCS("Blur");
        context.Dispatch(cs, GetGroupSize(HeightMapWidth, 32), GetGroupSize(HeightMapWidth, 32), 1);

        context.Flush(); // Actually submits commands to the GPU
        context.CopyBuffer(OutputStaging, HeightMapBuffer, (uint)(HeightMap.Length * FloatStride));
        OutputStaging.GetData(out GPUData);
        MemoryMarshal.Cast<byte, float>(GPUData).CopyTo(HeightMap);
    }
    #endregion


    uint GetGroupSize(int x, int ThreadSize)
    {
        return (uint)(Mathf.Max((x + (ThreadSize - 1)) / ThreadSize, 1));
    }





    //Random Setup
    RandomStream FlaxRandom = new RandomStream();

    void NewRandom() {
        FlaxRandom.GenerateNewSeed();
    }

    void GenerateErosionPoints() {
        for (int i = 0; i < ErosionPoints; i++)
        {
            DropletPositions[i].X = FlaxRandom.GetFraction() * HeightMapWidth;
            DropletPositions[i].Y = FlaxRandom.GetFraction() * HeightMapHeight;
        }
    }
}
