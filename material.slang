import slangpy;

// Maps unconstrained floats to [0,1] so optimizer params can range freely.
[Differentiable]
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }

// Standard Blinn-Phong BRDF: diffuse + specular.
[Differentiable]
float3 evalBRDF(float3 N, float3 L, float3 V,
                float3 albedo, float roughness, float specIntensity)
{
    float NdotL = max(dot(N, L), 0.0);
    float3 diffuse = albedo * NdotL;

    float3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float shininess = 2.0 / max(roughness * roughness, 0.001) - 2.0;
    float3 specular = specIntensity * pow(NdotH, max(shininess, 0.0));

    return diffuse + specular;
}

// Renders a single pixel of a sphere lit by a directional light.
// Material params are 5 unconstrained floats: [albedo.r, .g, .b, roughness, specular].
[Differentiable]
float3 shadePixel(uint2 pixelCoord, int2 imageSize, GradInOutTensor<float, 1> params)
{
    float2 uv = (float2(pixelCoord) + 0.5) / float2(imageSize) * 2.0 - 1.0;

    if (dot(uv, uv) >= 1.0)
        return float3(0.3);

    float3 N = normalize(float3(uv.x, -uv.y, sqrt(1.0 - dot(uv, uv))));
    float3 L = normalize(float3(1.0, 1.0, 1.0));
    float3 V = float3(0.0, 0.0, 1.0);

    float3 albedo = float3(sigmoid(params[0]), sigmoid(params[1]), sigmoid(params[2]));
    float roughness = sigmoid(params[3]);
    float specIntensity = sigmoid(params[4]);

    return evalBRDF(N, L, V, albedo, roughness, specIntensity);
}

// Per-pixel L2 loss between rendered sphere and target image.
[Differentiable]
float loss(uint2 pixelCoord, int2 imageSize,
           GradInOutTensor<float, 1> params,
           RWNDBuffer<float3, 2> target)
{
    float3 diff = shadePixel(pixelCoord, imageSize, params) - target[pixelCoord];
    return dot(diff, diff);
}
