/*
* Copyright (c) 2014-2021, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#pragma pack_matrix(row_major)

#include <donut/shaders/gbuffer.hlsli>
#include <donut/shaders/lighting.hlsli>
#include <donut/shaders/shadows.hlsli>
#include <donut/shaders/deferred_lighting_cb.h>
#include <donut/shaders/binding_helpers.hlsli>

cbuffer c_Deferred : register(b0)
{
    DeferredLightingConstants g_Deferred;
};

Texture2DArray t_ShadowMapArray : register(t0);
TextureCubeArray t_DiffuseLightProbe : register(t1);
TextureCubeArray t_SpecularLightProbe : register(t2);
Texture2D t_EnvironmentBrdf : register(t3);

SamplerState s_ShadowSampler : register(s0);
SamplerComparisonState s_ShadowSamplerComparison : register(s1);
SamplerState s_LightProbeSampler : register(s2);
SamplerState s_BrdfSampler : register(s3);

Texture2D t_GBufferDepth : register(t8);
Texture2D t_GBuffer0 : register(t9);
Texture2D t_GBuffer1 : register(t10);
Texture2D t_GBuffer2 : register(t11);
Texture2D t_GBuffer3 : register(t12);

Texture2D t_IndirectDiffuse : register(t14);
Texture2D t_IndirectSpecular : register(t15);
#if defined(FLORA_SCREEN_SPACE_SHADOW_ARRAY)
Texture2DArray t_ShadowBuffer : register(t16);
#else
Texture2D t_ShadowBuffer : register(t16);
#endif
Texture2D t_AmbientOcclusion : register(t17);
Texture2D t_AreaDiffuse : register(t18);
Texture2D t_AreaSpecular : register(t19);

VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_Output : register(u0);

float GetRandom(float2 pos)
{
    int x = int(pos.x) & 3;
    int y = int(pos.y) & 3;
    return g_Deferred.noisePattern[y][x];
}

[numthreads(16, 16, 1)]
void main(int2 i_globalIdx : SV_DispatchThreadID)
{
    if (any(i_globalIdx.xy >= int2(g_Deferred.view.viewportSize)))
        return;

    int2 pixelPosition = i_globalIdx.xy + int2(g_Deferred.view.viewportOrigin);

    float4 gbufferChannels[4];
    gbufferChannels[0] = t_GBuffer0[pixelPosition];
    gbufferChannels[1] = t_GBuffer1[pixelPosition];
    gbufferChannels[2] = t_GBuffer2[pixelPosition];
    gbufferChannels[3] = t_GBuffer3[pixelPosition];
    MaterialSample surfaceMaterial = DecodeGBuffer(gbufferChannels);

    float3 surfaceViewPos = ReconstructViewPosition(g_Deferred.view, float2(pixelPosition) + 0.5, t_GBufferDepth[pixelPosition].x);
    float3 surfaceWorldPos = mul(float4(surfaceViewPos, 1.f), g_Deferred.view.matViewToWorld).xyz;
        
    float3 viewIncident = GetIncidentVector(g_Deferred.view.cameraDirectionOrPosition, surfaceWorldPos);

    float coatWeight = GetClearcoatWeight(surfaceMaterial, viewIncident);
    float3 coatTerm = 0;
    float3 diffuseTerm = t_AreaDiffuse.Load(int3(pixelPosition, 0)).rgb;
    float3 areaSpecular = t_AreaSpecular.Load(int3(pixelPosition, 0)).rgb;
    bool layeredArea = coatWeight > 0 && g_Deferred.areaSpecularIncludesClearcoat != 0;
    float3 specularTerm = layeredArea ? 0 : areaSpecular;
    float angle = GetRandom(i_globalIdx.xy + g_Deferred.randomOffset);
    float2 sincos = float2(sin(angle), cos(angle));

    [loop]
    for (uint nLight = 0; nLight < g_Deferred.numLights; nLight++)
    {
        LightConstants light = g_Deferred.lights[nLight];

        float shadow = 1;

#if defined(FLORA_SCREEN_SPACE_SHADOW_ARRAY)
        if (light.shadowChannel.x >= 0 && light.shadowChannel.x < DEFERRED_MAX_LIGHTS)
        {
            int encodedChannel = light.shadowChannel.x;
            float4 channels = t_ShadowBuffer[
                int3(pixelPosition, encodedChannel >> 2)];
            shadow = channels[encodedChannel & 3];
        }
#else
        if ((light.shadowChannel.x & 0xfffffffc) == 0) // check that the channel is between 0 and 3
        {
            float4 channels = t_ShadowBuffer[pixelPosition];
            shadow = channels[light.shadowChannel.x];
        }
#endif

        float2 combinedCascadeShadow = 0;

        [loop]
        for (int cascade = 0; cascade < 4; cascade++)
        {
            if (light.shadowCascades[cascade] >= 0)
            {
                float2 cascadeShadow = EvaluateShadowPoisson(t_ShadowMapArray, s_ShadowSamplerComparison, g_Deferred.shadows[light.shadowCascades[cascade]], surfaceWorldPos, sincos, 3.0);

                combinedCascadeShadow = saturate(combinedCascadeShadow + cascadeShadow * (1.0001 - combinedCascadeShadow.y));

                if (combinedCascadeShadow.y == 1)
                    break;
            }
            else
                break;
        }

        combinedCascadeShadow.x += (1 - combinedCascadeShadow.y) * light.outOfBoundsShadow;

        shadow *= combinedCascadeShadow.x;
        
        float objectShadow = 1;

        [loop]
        for (int object = 0; object < 4; object++)
        {
            if (light.perObjectShadows[object] >= 0)
            {
                float2 thisObjectShadow = EvaluateShadowPoisson(t_ShadowMapArray, s_ShadowSamplerComparison, g_Deferred.shadows[light.perObjectShadows[object]], surfaceWorldPos, sincos, 3.0);

                objectShadow *= saturate(thisObjectShadow.x + (1 - thisObjectShadow.y));
            }
        }

        shadow *= objectShadow;

        float3 diffuseRadiance, specularRadiance, coatRadiance;
        ShadeSurface(light, surfaceMaterial, surfaceWorldPos, viewIncident, diffuseRadiance, specularRadiance, coatRadiance);

        coatTerm += (shadow.x * coatRadiance) * light.color;
        diffuseTerm += (shadow.x * diffuseRadiance) * light.color;
        specularTerm += (shadow.x * specularRadiance) * light.color;
    }

    float ambientOcclusion = 1;
    if (g_Deferred.enableAmbientOcclusion != 0)
    {
#if defined(FLORA_AMBIENT_OCCLUSION_ALPHA)
        // Flora's ray-query AO stores a bent-normal vector scaled by
        // visibility in RGB for Hybrid VLM. Alpha is the scalar visibility
        // consumed by conventional deferred environment lighting.
        ambientOcclusion = t_AmbientOcclusion[pixelPosition].a;
#else
        ambientOcclusion = t_AmbientOcclusion[pixelPosition].x;
#endif
    }

    if (g_Deferred.numLightProbes > 0)
    {
        float3 N = surfaceMaterial.shadingNormal;
        float3 R = reflect(viewIncident, N);
        float NdotV = saturate(-dot(N, viewIncident));
        float2 environmentBrdf = t_EnvironmentBrdf.SampleLevel(s_BrdfSampler, float2(NdotV, surfaceMaterial.roughness), 0).xy;

        float lightProbeWeight = 0;
        float3 lightProbeDiffuse = 0;
        float3 lightProbeSpecular = 0;
        float localProbeWeight = 0;
        float3 localProbeSpecular = 0;
        float3 globalCoatProbe = 0;
        float3 localCoatProbe = 0;

        [loop]
        for (uint nProbe = 0; nProbe < g_Deferred.numLightProbes; nProbe++)
        {
            LightProbeConstants lightProbe = g_Deferred.lightProbes[nProbe];
            if (lightProbe.capturePosition.w >= 0.5)
            {
                float localWeight = GetLocalReflectionProbeWeight(lightProbe, surfaceWorldPos);
                if (localWeight > 0)
                {
                    float mip = sqrt(saturate(surfaceMaterial.roughness)) * (lightProbe.mipLevels - 1);
                    float3 direction = GetLightProbeSpecularDirection(lightProbe, surfaceWorldPos, R);
                    localProbeSpecular += localWeight * lightProbe.specularScale * t_SpecularLightProbe.SampleLevel(
                        s_LightProbeSampler, float4(direction, lightProbe.specularArrayIndex), mip).rgb;
                    if (coatWeight > 0)
                    {
                        float coatMip = sqrt(surfaceMaterial.clearcoatRoughness) * (lightProbe.mipLevels - 1);
                        localCoatProbe += localWeight * lightProbe.specularScale * t_SpecularLightProbe.SampleLevel(
                            s_LightProbeSampler, float4(direction, lightProbe.specularArrayIndex), coatMip).rgb;
                    }
                    localProbeWeight += localWeight;
                }
                continue;
            }

            float weight = GetLightProbeWeight(lightProbe, surfaceWorldPos);

            if (weight == 0)
                continue;

            float specularMipLevel = sqrt(saturate(surfaceMaterial.roughness)) * (lightProbe.mipLevels - 1);
            float3 diffuseProbe = t_DiffuseLightProbe.SampleLevel(s_LightProbeSampler, float4(N.xyz, lightProbe.diffuseArrayIndex), 0).rgb;
            float3 specularProbe = t_SpecularLightProbe.SampleLevel(s_LightProbeSampler, float4(R, lightProbe.specularArrayIndex), specularMipLevel).rgb;
            lightProbeSpecular += (weight * lightProbe.specularScale) * specularProbe;

            if (coatWeight > 0)
            {
                float coatMip = sqrt(surfaceMaterial.clearcoatRoughness) * (lightProbe.mipLevels - 1);
                globalCoatProbe += weight * lightProbe.specularScale * t_SpecularLightProbe.SampleLevel(
                    s_LightProbeSampler, float4(R, lightProbe.specularArrayIndex), coatMip).rgb;
            }
            lightProbeDiffuse += (weight * lightProbe.diffuseScale) * diffuseProbe;
            lightProbeWeight += weight;
        }

        if (lightProbeWeight > 1)
        {
            float invWeight = rcp(lightProbeWeight);
            lightProbeDiffuse *= invWeight;
            lightProbeSpecular *= invWeight;
        }
        lightProbeSpecular = (1.0 - saturate(localProbeWeight)) * lightProbeSpecular
            + localProbeSpecular / max(1.0, localProbeWeight);

#if defined(FLORA_VLM_ENVIRONMENT_COVERAGE)
        // A fixed full-environment VLM replaces diffuse IBL only where its
        // sampler found valid data. Outside its volume, keep normal IBL.
        if (g_Deferred.indirectDiffuseScale > 0)
            lightProbeDiffuse *= 1.0 - saturate(t_IndirectDiffuse[pixelPosition].a);
#endif
        diffuseTerm += lightProbeDiffuse * surfaceMaterial.diffuseAlbedo * ambientOcclusion * surfaceMaterial.occlusion;
        specularTerm += lightProbeSpecular * (surfaceMaterial.specularF0 * environmentBrdf.x + environmentBrdf.y) * ambientOcclusion * surfaceMaterial.occlusion;
        if (coatWeight > 0)
        {
            float3 probe = (1.0 - saturate(localProbeWeight)) * globalCoatProbe / max(1.0, lightProbeWeight)
                + localCoatProbe / max(1.0, localProbeWeight);
            float2 brdf = t_EnvironmentBrdf.SampleLevel(s_BrdfSampler, float2(NdotV, surfaceMaterial.clearcoatRoughness), 0).xy;
            coatTerm += probe * (brdf.x + brdf.y) * ambientOcclusion * surfaceMaterial.occlusion;
        }
    }

    {
        float3 ambientColor = lerp(g_Deferred.ambientColorBottom.rgb, g_Deferred.ambientColorTop.rgb, surfaceMaterial.shadingNormal.y * 0.5 + 0.5);

        coatTerm += ambientColor * ambientOcclusion * surfaceMaterial.occlusion;
        diffuseTerm += ambientColor * surfaceMaterial.diffuseAlbedo * ambientOcclusion * surfaceMaterial.occlusion;
        specularTerm += ambientColor * surfaceMaterial.specularF0 * ambientOcclusion * surfaceMaterial.occlusion;
    }

    if (g_Deferred.indirectDiffuseScale > 0)
    {
        float4 indirectDiffuse = t_IndirectDiffuse[pixelPosition];
        diffuseTerm += indirectDiffuse.rgb * g_Deferred.indirectDiffuseScale * ambientOcclusion;
    }

    if (g_Deferred.indirectSpecularScale > 0)
    {
        float4 indirectSpecular = t_IndirectSpecular[pixelPosition];
        specularTerm += indirectSpecular.rgb * g_Deferred.indirectSpecularScale;
    }

    float3 outputColor = diffuseTerm
        + specularTerm
        + surfaceMaterial.emissiveColor;
    
    if (coatWeight > 0)
        outputColor = lerp(outputColor, coatTerm, coatWeight);
    if (layeredArea)
        outputColor += areaSpecular;

    u_Output[pixelPosition] = float4(outputColor, 0);
}
