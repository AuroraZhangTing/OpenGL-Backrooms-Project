#version 330 core

in vec2 vUV;

out vec4 FragColor;

uniform sampler2D uScene;
uniform vec2      uResolution;
uniform float     uTime;

float hash21(vec2 p)
{
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

void main()
{
    float t  = uTime;
    vec2  uv = vUV;

    // 1. slight per-scanline jitter plus a slow horizontal warp
    float line   = floor(uv.y * uResolution.y);
    float jitter = (hash21(vec2(line, floor(t * 15.0))) - 0.5) * 0.0009;
    float warp   = sin(uv.y * 60.0 + t * 3.0) * 0.00035;
    uv.x += jitter + warp;

    // 2. radial chromatic aberration (colour fringing)
    vec2 dir = vUV - 0.5;
    float ca = 0.0022;
    vec3 col;
    col.r = texture(uScene, uv + dir * ca).r;
    col.g = texture(uScene, uv).g;
    col.b = texture(uScene, uv - dir * ca).b;

    // 3. scanlines
    float scan = 0.95 + 0.05 * sin(uv.y * uResolution.y * 3.14159265);
    col *= scan;

    // 4. analogue film grain
    float grain = hash21(uv * uResolution + vec2(t * 71.0, t * 43.0));
    col += (grain - 0.5) * 0.042;

    // 5. a soft tracking band drifting slowly downwards
    float bandPos = fract(t * 0.035);
    float band    = exp(-pow((uv.y - bandPos) * 26.0, 2.0));
    col *= 1.0 - band * 0.10;

    // 6. rare, thin tape dropout (never a full screen flash)
    float drop = hash21(vec2(floor(uv.y * uResolution.y * 0.5), floor(t * 2.5)));
    if (drop > 0.9992)
        col += vec3(0.14, 0.13, 0.11) * (0.30 + 0.70 * hash21(vec2(uv.x * 40.0, t)));

    // 7. vignette
    float vig = 1.0 - dot(dir, dir) * 0.75;
    col *= vig;

    // 8. washed out colour grade: desaturated, lifted blacks, slightly warm
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(lum), col, 0.82);
    col = col * 1.03 + vec3(0.015, 0.012, 0.008);
    col *= vec3(1.03, 1.00, 0.95);

    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}