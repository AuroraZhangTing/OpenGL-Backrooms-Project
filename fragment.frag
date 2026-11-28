#version 330 core
#define MAX_LIGHTS 24

in vec3  vWorldPos;
in vec3  vNormal;
in vec2  vTexCoord;
in vec3  vColor;
in float vMaterial;

out vec4 FragColor;

uniform vec3  uViewPos;
uniform vec3  uFogColor;
uniform float uFogDensity;
uniform vec3  uAmbient;
uniform vec2  uResolution;
uniform vec3  uFloorPhase;
uniform float uCeilY;

uniform int  uLightCount;
uniform vec3 uLightPos[MAX_LIGHTS];
uniform vec3 uLightColor[MAX_LIGHTS];

// ============================================================
//  Noise helpers
// ============================================================
float hash21(vec2 p)
{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(vec2 p)
{
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));

    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p)
{
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i)
    {
        v += a * vnoise(p);
        p = p * 2.03 + vec2(11.7, 5.3);
        a *= 0.5;
    }
    return v;
}

// Must match FloorHeight() on the CPU exactly. Used so that the wallpaper
// patterns (skirting board etc.) follow the curved floor.
float floorHeight(vec2 p)
{
    return 0.42 * sin(p.x * 0.20 + uFloorPhase.x) * cos(p.y * 0.17 + uFloorPhase.y)
         + 0.26 * sin((p.x + p.y) * 0.12 + uFloorPhase.z)
         + 0.16 * cos(p.x * 0.33 - p.y * 0.29 + uFloorPhase.x);
}

// ============================================================
//  Procedural materials
// ============================================================
vec3 wallAlbedo(vec3 p, vec3 n, float fy)
{
    // Pick the wall plane coordinates from the dominant normal axis.
    vec2 uv = (abs(n.x) > abs(n.z)) ? vec2(p.z, p.y) : vec2(p.x, p.y);
    float hy = uv.y - fy;                       // height above local floor

    vec3 col = vec3(0.62, 0.53, 0.26);          // sickly yellow wallpaper

    // alternating wallpaper panels, 0.78 m wide
    float panel = step(0.5, fract(uv.x / 0.78));
    col *= mix(vec3(1.0), vec3(1.14, 1.04, 0.86), panel);

    // vertical pinstripes
    float stripe = 0.5 + 0.5 * sin(uv.x * 11.0);
    col *= 0.82 + 0.26 * stripe;

    // wallpaper panel seams, every 1.1 m
    float seam = 1.0 - smoothstep(0.0, 0.015, abs(fract(uv.x / 1.1 + 0.5) - 0.5) * 1.1);
    col *= 1.0 - 0.35 * seam;

    // large stains and water marks
    float stain = smoothstep(0.48, 0.86, fbm(vec2(uv.x * 1.3, uv.y * 0.55) + 5.3));
    col = mix(col, vec3(0.21, 0.15, 0.07), stain * 0.75);

    // mould running down the wall (squeezed in x, stretched in y)
    float mold = smoothstep(0.55, 0.90, fbm(vec2(uv.x * 3.0, uv.y * 0.25) + 17.0));
    col = mix(col, vec3(0.10, 0.11, 0.06), mold * 0.50);

    // thin vertical drip streaks
    float drip = smoothstep(0.52, 0.95, fbm(vec2(uv.x * 14.0, uv.y * 0.35) + 41.0));
    col = mix(col, col * vec3(0.52, 0.48, 0.38), drip * 0.55);

    // dark skirting board 0.9 m above the local floor
    float skirt = 1.0 - smoothstep(0.0, 0.05, abs(hy - 0.90));
    col = mix(col, vec3(0.19, 0.13, 0.06), skirt * 0.85);

    // cornice near the ceiling
    float crown = 1.0 - smoothstep(0.0, 0.05, abs(uv.y - (uCeilY - 0.10)));
    col = mix(col, vec3(0.22, 0.17, 0.09), crown * 0.80);

    // grime: stronger near the floor and the ceiling
    float dirt = (1.0 - smoothstep(0.0, 0.9, hy)) * 0.45
               + smoothstep(uCeilY - 1.2, uCeilY, uv.y) * 0.30;
    col *= 1.0 - dirt;

    // paper grain
    col *= 0.94 + 0.12 * vnoise(uv * 46.0);

    return max(col, vec3(0.0));
}

vec3 floorAlbedo(vec3 p)
{
    vec2 uv = p.xz;

    vec3 col = vec3(0.34, 0.28, 0.15);          // damp carpet

    float n1 = fbm(uv * 1.3);
    col *= 0.62 + 0.74 * n1;

    // carpet fibres
    col *= 0.90 + 0.20 * vnoise(uv * 34.0);

    // carpet tile seams every 3.6 m
    vec2 g = abs(fract(uv / 3.6 + 0.5) - 0.5) * 3.6;
    float seam = 1.0 - smoothstep(0.0, 0.030, min(g.x, g.y));
    col *= 1.0 - 0.45 * seam;

    // dark wet patches
    float wet = smoothstep(0.55, 0.85, fbm(uv * 0.5 + 9.0));
    col = mix(col, vec3(0.065, 0.058, 0.032), wet * 0.75);

    // old dirt
    float stain = smoothstep(0.62, 0.90, fbm(uv * 1.7 + 31.0));
    col = mix(col, vec3(0.20, 0.13, 0.06), stain * 0.50);

    // slightly darker in the dips of the height field
    float fy = floorHeight(uv);
    col *= mix(0.80, 1.0, smoothstep(-0.8, 0.3, fy));

    return max(col, vec3(0.0));
}

vec3 ceilingAlbedo(vec3 p)
{
    vec2 uv = p.xz;

    vec3 col = vec3(0.46, 0.45, 0.36);          // yellowed acoustic tile

    // 600 mm tile grid
    vec2 tile = uv / 0.6;
    vec2 f = abs(fract(tile + 0.5) - 0.5);
    float groove = 1.0 - smoothstep(0.0, 0.035, min(f.x, f.y));
    col *= 1.0 - 0.50 * groove;

    // tile grain
    col *= 0.88 + 0.24 * vnoise(uv * 55.0);

    // water stains and mould
    float stain = smoothstep(0.44, 0.90, fbm(uv * 0.8 + 4.0));
    col = mix(col, vec3(0.28, 0.21, 0.11), stain * 0.70);

    // dark patches around old leaks
    float leak = smoothstep(0.60, 0.92, fbm(uv * 0.35 + 55.0));
    col = mix(col, vec3(0.14, 0.11, 0.06), leak * 0.55);

    return max(col, vec3(0.0));
}

vec3 surfaceAlbedo(vec3 p, vec3 n)
{
    float fy = floorHeight(p.xz);
    vec3 col;

    if (n.y > 0.55)       col = floorAlbedo(p);
    else if (n.y < -0.55) col = ceilingAlbedo(p);
    else                  col = wallAlbedo(p, n, fy);

    // large scale zone tint: some areas look greener/damp, some warmer
    float zone = fbm(p.xz * 0.045 + 21.0);
    vec3 tint = mix(vec3(0.86, 0.95, 0.90), vec3(1.08, 1.00, 0.88), zone);
    return col * tint;
}

// ============================================================
//  Point light shading with distance attenuation
// ============================================================
vec3 shade(vec3 p, vec3 n, vec3 albedo)
{
    vec3 result = uAmbient * albedo;

    for (int i = 0; i < uLightCount; ++i)
    {
        vec3  toLight = uLightPos[i] - p;
        float dist    = length(toLight);
        vec3  L       = toLight / max(dist, 0.001);

        // Half-Lambert wrap keeps walls from going black just because the
        // tube sits above them, but the light still has a limited reach so
        // corridors get real pools of light and stretches of darkness.
        float wrap  = 0.5 + 0.5 * dot(n, L);
        float diff  = 0.10 + 0.90 * wrap * wrap;

        const float range = 9.5;
        float win = clamp(1.0 - (dist * dist) / (range * range), 0.0, 1.0);
        float att = (win * win) / (1.0 + 0.06 * dist);

        result += albedo * uLightColor[i] * (diff * att);
    }

    return result;
}

// ============================================================
//  Entry point
// ============================================================
void main()
{
    vec3 N = normalize(vNormal);

    vec3 color;

    if (vMaterial > 1.5)
    {
        // plain lit object: light fixture housing, the distant figure
        color = shade(vWorldPos, N, vColor);
    }
    else if (vMaterial > 0.5)
    {
        // emissive light tube
        color = vColor * 2.2;
    }
    else
    {
        // procedural wallpaper / carpet / ceiling
        color = shade(vWorldPos, N, surfaceAlbedo(vWorldPos, N));
    }

    // exponential squared fog
    float d   = length(vWorldPos - uViewPos);
    float fog = 1.0 - exp(-uFogDensity * uFogDensity * d * d);
    fog = clamp(fog, 0.0, 1.0);
    color = mix(color, uFogColor, fog);

    // mild vignette
    vec2 q = gl_FragCoord.xy / uResolution;
    float vig = 1.0 - smoothstep(0.32, 0.95, length(q - vec2(0.5)));
    color *= mix(0.70, 1.0, vig);

    // tone mapping + gamma
    color = color / (color + vec3(1.0));
    color = pow(color, vec3(1.0 / 2.2));

    FragColor = vec4(color, 1.0);
}