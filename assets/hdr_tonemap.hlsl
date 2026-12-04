Texture2D<float4> hdrFrame : register(t0);
RWTexture2D<unorm float4> sdrFrame : register(u0);
cbuffer Parameters : register(b0) {
    float exposureScale;
    uint imageWidth;
    uint imageHeight;
    float padding;
};

float encodeSrgb(float value) {
    return value <= 0.0031308 ? 12.92 * value : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

[numthreads(16, 16, 1)]
void main(uint3 pixel : SV_DispatchThreadID) {
    if (pixel.x >= imageWidth || pixel.y >= imageHeight) return;
    float3 rgb = hdrFrame.Load(int3(pixel.xy, 0)).rgb;
    rgb = float3(isnan(rgb.x) ? 0 : rgb.x, isnan(rgb.y) ? 0 : rgb.y, isnan(rgb.z) ? 0 : rgb.z);
    rgb = clamp(rgb, 0.0, 65504.0) * exposureScale;
    float peak = max(rgb.r, max(rgb.g, rgb.b));
    float mapped = peak <= 0.6 ? peak : 0.6 + 0.4 * (1.0 - exp(-(peak - 0.6) / 0.4));
    rgb *= peak > 0 ? mapped / peak : 0;
    sdrFrame[pixel.xy] = float4(encodeSrgb(rgb.r), encodeSrgb(rgb.g), encodeSrgb(rgb.b), 1);
}
