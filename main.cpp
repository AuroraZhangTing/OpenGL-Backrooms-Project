// ============================================================================
//  First-person "Backrooms" low-horror scene
//  OpenGL 3.3 Core / GLFW / GLAD / GLM
//
//  Requirements covered:
//    * A new random layout on every launch (randomized DFS maze + extra
//      openings + a few open rooms). Fully connected, many corridors,
//      many turns, and at least one dead end / branch.
//    * Analytic floor height field: guaranteed slopes up, slopes down and
//      almost flat areas.
//    * Every piece of geometry is generated in code. No external model,
//      image, texture or audio file is used.
//    * Vertex / fragment shaders are independent .vert / .frag files that
//      are read from disk and compiled at run time (no inline GLSL strings).
//    * Wallpaper, carpet, ceiling tiles and light panels are generated
//      procedurally in the fragment shader (stripes, hash noise, value
//      noise, fbm, grids).
//    * First-person camera, WASD movement, mouse look, planar collision
//      response so walls and props cannot be walked through.
//    * Exponential squared distance fog.
//    * Point lights with distance attenuation, placed at the fluorescent
//      fixtures (always at least two of them are working).
//    * Window title shows FPS and camera position, refreshed periodically.
//    * Top-right corner shows an orthographic mini-map (drawn after the
//      VHS pass so it stays crisp).
//    * Low-horror mood: sickly yellow palette, damp stains, subtly
//      flickering (never strobing) tubes, a rounded yellow creature
//      standing in front of the spawn, and a VHS tape post-process.
//
//  Works with the unmodified Camera.h / Shader.h from the course project.
//
//  Controls: WASD move, Shift run, mouse look, wheel zoom,
//            F12 save screenshot, Esc quit.
// ============================================================================

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "Shader.h"
#include "Camera.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

// ============================================================
//  Scene constants
// ============================================================
const int   MAZE_W = 17;            // maze width  (cells)
const int   MAZE_H = 17;            // maze height (cells)
const float CELL = 3.6f;          // cell size in meters
const float WALL_T = 0.18f;         // wall thickness
const float CEIL_Y = 3.60f;         // ceiling height
const float EYE_H = 1.62f;         // eye height
const float PLAYER_R = 0.30f;       // player collision radius
const float WORLD_W = MAZE_W * CELL;
const float WORLD_H = MAZE_H * CELL;
const int   MAX_LIGHTS = 24;
const float FLOOR_STEP = 1.0f;      // floor mesh resolution
const float FOG_DENSITY = 0.055f;

const unsigned int SCR_WIDTH = 1000;
const unsigned int SCR_HEIGHT = 800;

// Fog colour in linear space (after tone mapping + gamma it looks like a
// very dark brown on screen).
const glm::vec3 FOG_COLOR_LINEAR(0.010f, 0.009f, 0.006f);
// Clear colour, written directly to the framebuffer, matched to the fog.
const glm::vec3 CLEAR_COLOR(0.086f, 0.080f, 0.058f);
// Very weak ambient term so unlit faces are not pure black.
const glm::vec3 AMBIENT_COLOR(0.075f, 0.076f, 0.056f);

// Per-vertex material tags
const float MAT_AUTO = 0.0f;    // procedural floor / ceiling / wall
const float MAT_EMISSIVE = 1.0f;    // light tube, glowing iris
const float MAT_PLAIN = 2.0f;    // plain lit colour (fixture, creature)

// ============================================================
//  Global state
// ============================================================
std::mt19937 gRng;

float gPhaseA = 0.0f;               // random phases of the floor field
float gPhaseB = 0.0f;
float gPhaseC = 0.0f;

Camera camera(glm::vec3(CELL * 1.5f, 0.0f, CELL * 1.5f),
    glm::vec3(0.0f, 1.0f, 0.0f), 0.0f, 0.0f);

float gDeltaTime = 0.0f;
float gLastFrame = 0.0f;
float gLastX = SCR_WIDTH * 0.5f;
float gLastY = SCR_HEIGHT * 0.5f;
bool  gFirstMouse = true;
bool  gWantShot = false;
int   gShotIndex = 0;
float gBobPhase = 0.0f;
float gMouseIgnore = 0.35f;   // swallow the cursor-warp jump right after capture

// off-screen render target used by the VHS post-process
unsigned int gSceneFBO = 0;
unsigned int gSceneColor = 0;
unsigned int gSceneDepth = 0;
int          gSceneW = 0;
int          gSceneH = 0;
unsigned int gQuadVAO = 0;
unsigned int gQuadVBO = 0;

// ============================================================
//  Floor height field (analytic, identical on CPU and GPU)
// ============================================================
float FloorHeight(float x, float z)
{
    return 0.42f * std::sin(x * 0.20f + gPhaseA) * std::cos(z * 0.17f + gPhaseB)
        + 0.26f * std::sin((x + z) * 0.12f + gPhaseC)
        + 0.16f * std::cos(x * 0.33f - z * 0.29f + gPhaseA);
}

glm::vec3 FloorNormal(float x, float z)
{
    const float e = 0.05f;
    float dx = (FloorHeight(x + e, z) - FloorHeight(x - e, z)) / (2.0f * e);
    float dz = (FloorHeight(x, z + e) - FloorHeight(x, z - e)) / (2.0f * e);
    return glm::normalize(glm::vec3(-dx, 1.0f, -dz));
}

// ============================================================
//  Mesh building
// ============================================================
struct Vertex
{
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
    glm::vec3 color;
    float     material;
};

class MeshBuilder
{
public:
    std::vector<Vertex> vertices;

    void AddVertex(const glm::vec3& p, const glm::vec3& n,
        const glm::vec3& c, float m)
    {
        Vertex v;
        v.pos = p;
        v.normal = n;
        v.uv = glm::vec2(p.x, p.z);
        v.color = c;
        v.material = m;
        vertices.push_back(v);
    }

    void AddTriangle(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c,
        const glm::vec3& n, const glm::vec3& col, float mat)
    {
        AddVertex(a, n, col, mat);
        AddVertex(b, n, col, mat);
        AddVertex(c, n, col, mat);
    }

    void AddQuad(const glm::vec3& a, const glm::vec3& b,
        const glm::vec3& c, const glm::vec3& d,
        const glm::vec3& n, const glm::vec3& col, float mat)
    {
        AddTriangle(a, b, c, n, col, mat);
        AddTriangle(a, c, d, n, col, mat);
    }

    // One normal per vertex, used for the curved floor.
    void AddQuadV(const glm::vec3& a, const glm::vec3& b,
        const glm::vec3& c, const glm::vec3& d,
        const glm::vec3& na, const glm::vec3& nb,
        const glm::vec3& nc, const glm::vec3& nd,
        const glm::vec3& col, float mat)
    {
        AddVertex(a, na, col, mat);
        AddVertex(b, nb, col, mat);
        AddVertex(c, nc, col, mat);
        AddVertex(a, na, col, mat);
        AddVertex(c, nc, col, mat);
        AddVertex(d, nd, col, mat);
    }

    void AddBox(const glm::vec3& mn, const glm::vec3& mx,
        const glm::vec3& col, float mat)
    {
        glm::vec3 p000(mn.x, mn.y, mn.z), p100(mx.x, mn.y, mn.z);
        glm::vec3 p110(mx.x, mx.y, mn.z), p010(mn.x, mx.y, mn.z);
        glm::vec3 p001(mn.x, mn.y, mx.z), p101(mx.x, mn.y, mx.z);
        glm::vec3 p111(mx.x, mx.y, mx.z), p011(mn.x, mx.y, mx.z);

        AddQuad(p000, p100, p110, p010, glm::vec3(0, 0, -1), col, mat); // -Z
        AddQuad(p001, p101, p111, p011, glm::vec3(0, 0, 1), col, mat); // +Z
        AddQuad(p000, p001, p011, p010, glm::vec3(-1, 0, 0), col, mat); // -X
        AddQuad(p101, p100, p110, p111, glm::vec3(1, 0, 0), col, mat); // +X
        AddQuad(p010, p011, p111, p110, glm::vec3(0, 1, 0), col, mat); // +Y
        AddQuad(p000, p100, p101, p001, glm::vec3(0, -1, 0), col, mat); // -Y
    }
};

// ============================================================
//  Maze data
// ============================================================
bool gVWall[MAZE_W + 1][MAZE_H];    // vertical wall: x = i*CELL, z in [j*CELL, (j+1)*CELL]
bool gHWall[MAZE_W][MAZE_H + 1];    // horizontal wall: z = j*CELL, x in [i*CELL, (i+1)*CELL]

struct WallBox { float x0, x1, z0, z1; };
std::vector<WallBox> gWalls;        // maze walls (collision + mini-map)
std::vector<WallBox> gProps;        // extra colliders (the creature)

struct Lamp
{
    glm::vec3 pos;        // point light position
    glm::vec3 lightColor; // colour already multiplied by intensity
    glm::vec3 tubeColor;  // emissive tube colour
    float phase;
    float speed;
    bool  alive;
};
std::vector<Lamp> gLamps;

std::vector<glm::vec3> gLightPos;
std::vector<glm::vec3> gLightColor;

glm::vec3 gEntityPos(0.0f);
glm::vec3 gEntityForward(0.0f, 0.0f, 1.0f);
bool      gEntityPlaced = false;
int       gEntityWalkDist = 0;   // walking distance from spawn, in cells

const float kPi = 3.14159265f;

float SmoothStep(float a, float b, float x)
{
    float t = (x - a) / (b - a);
    t = std::max(0.0f, std::min(1.0f, t));
    return t * t * (3.0f - 2.0f * t);
}

int OpenNeighborCount(int cx, int cz)
{
    int n = 0;
    if (cx + 1 < MAZE_W && !gVWall[cx + 1][cz]) ++n;
    if (cx - 1 >= 0 && !gVWall[cx][cz])     ++n;
    if (cz + 1 < MAZE_H && !gHWall[cx][cz + 1]) ++n;
    if (cz - 1 >= 0 && !gHWall[cx][cz])     ++n;
    return n;
}

// ============================================================
//  Layout generation
// ============================================================
void AddLamp(int cx, int cz)
{
    Lamp L;
    float jx = ((float)(gRng() % 100) - 50.0f) * 0.002f;
    float jz = ((float)(gRng() % 100) - 50.0f) * 0.002f;

    L.pos = glm::vec3((cx + 0.5f) * CELL + jx, CEIL_Y - 0.40f, (cz + 0.5f) * CELL + jz);
    L.alive = true;
    L.phase = (float)(gRng() % 1000) * 0.006283f;
    L.speed = 0.7f + (float)(gRng() % 100) * 0.010f;

    float tint = 0.88f + (float)(gRng() % 100) * 0.0024f;
    L.lightColor = glm::vec3(1.0f, 0.90f, 0.66f) * (1.55f * tint);
    L.tubeColor = glm::vec3(1.0f, 0.94f, 0.78f);

    gLamps.push_back(L);
}

void GenerateLayout()
{
    // ---- close every wall first ----
    for (int i = 0; i <= MAZE_W; ++i)
        for (int j = 0; j < MAZE_H; ++j)
            gVWall[i][j] = true;
    for (int i = 0; i < MAZE_W; ++i)
        for (int j = 0; j <= MAZE_H; ++j)
            gHWall[i][j] = true;

    // ---- randomized DFS: a perfect maze, therefore fully connected ----
    std::vector<char> visited(MAZE_W * MAZE_H, 0);
    std::vector<int> stack;

    int sx = (int)(gRng() % MAZE_W);
    int sz = (int)(gRng() % MAZE_H);
    visited[sz * MAZE_W + sx] = 1;
    stack.push_back(sz * MAZE_W + sx);

    while (!stack.empty())
    {
        int cur = stack.back();
        int cx = cur % MAZE_W;
        int cz = cur / MAZE_W;

        int cand[4][2];
        int n = 0;
        if (cx + 1 < MAZE_W && !visited[cz * MAZE_W + cx + 1]) { cand[n][0] = 1; cand[n][1] = 0; ++n; }
        if (cx - 1 >= 0 && !visited[cz * MAZE_W + cx - 1]) { cand[n][0] = -1; cand[n][1] = 0; ++n; }
        if (cz + 1 < MAZE_H && !visited[(cz + 1) * MAZE_W + cx]) { cand[n][0] = 0; cand[n][1] = 1; ++n; }
        if (cz - 1 >= 0 && !visited[(cz - 1) * MAZE_W + cx]) { cand[n][0] = 0; cand[n][1] = -1; ++n; }

        if (n == 0)
        {
            stack.pop_back();
            continue;
        }

        int pick = (int)(gRng() % n);
        int nx = cx + cand[pick][0];
        int nz = cz + cand[pick][1];

        if (nx > cx)      gVWall[cx + 1][cz] = false;
        else if (nx < cx) gVWall[cx][cz] = false;
        else if (nz > cz) gHWall[cx][cz + 1] = false;
        else              gHWall[cx][cz] = false;

        visited[nz * MAZE_W + nx] = 1;
        stack.push_back(nz * MAZE_W + nx);
    }

    // ---- knock out a few more walls to create loops and branches ----
    for (int i = 1; i < MAZE_W; ++i)
        for (int j = 0; j < MAZE_H; ++j)
            if (gVWall[i][j] && (gRng() % 100) < 9)
                gVWall[i][j] = false;

    for (int i = 0; i < MAZE_W; ++i)
        for (int j = 1; j < MAZE_H; ++j)
            if (gHWall[i][j] && (gRng() % 100) < 9)
                gHWall[i][j] = false;

    // ---- carve three 2x2 open rooms so the rhythm varies ----
    for (int r = 0; r < 3; ++r)
    {
        int rx = 1 + (int)(gRng() % (MAZE_W - 3));
        int rz = 1 + (int)(gRng() % (MAZE_H - 3));
        gVWall[rx + 1][rz] = false;
        gVWall[rx + 1][rz + 1] = false;
        gHWall[rx][rz + 1] = false;
        gHWall[rx + 1][rz + 1] = false;
    }

    // ---- open the spawn cell to the east so the first view is not a wall ----
    gVWall[2][1] = false;
    gHWall[1][2] = false;

    // ---- lights: one above the spawn, then spread over the map ----
    gLamps.clear();
    AddLamp(1, 1);

    std::vector<int> order(MAZE_W * MAZE_H);
    for (int i = 0; i < (int)order.size(); ++i)
        order[i] = i;
    std::shuffle(order.begin(), order.end(), gRng);

    for (int idx : order)
    {
        if ((int)gLamps.size() >= 18) break;
        int cx = idx % MAZE_W;
        int cz = idx / MAZE_W;

        bool ok = true;
        for (const Lamp& L : gLamps)
        {
            float dx = (cx + 0.5f) * CELL - L.pos.x;
            float dz = (cz + 0.5f) * CELL - L.pos.z;
            if (dx * dx + dz * dz < 7.0f * 7.0f) { ok = false; break; }
        }
        if (ok) AddLamp(cx, cz);
    }

    // ---- about 16% of the tubes are dead, but the first three always work ----
    for (size_t i = 3; i < gLamps.size(); ++i)
    {
        if ((gRng() % 100) < 16)
        {
            gLamps[i].alive = false;
            gLamps[i].lightColor = glm::vec3(0.0f);
            gLamps[i].tubeColor = glm::vec3(0.014f, 0.013f, 0.011f);
        }
    }

    // ---- the yellow entity stands in the cell right in front of the spawn,
    //      at its far end and facing the player, so it is impossible to miss ----
    {
        int cx = 2;                                 // the cell east of the spawn (always open)
        int cz = 1;

        gEntityPos = glm::vec3((cx + 0.75f) * CELL, 0.0f, (cz + 0.5f) * CELL);
        gEntityForward = glm::vec3(-1.0f, 0.0f, 0.0f);
        gEntityPlaced = true;
        gEntityWalkDist = 2;

        // always give it its own light, otherwise it stands in the dark
        AddLamp(cx, cz);
    }
}

// ============================================================
//  Scene geometry
// ============================================================
// ---------------------------------------------------------------------------
//  Procedural "yellow entity" (built from ellipsoids and capsules, no assets)
// ---------------------------------------------------------------------------
glm::vec3 EllipsoidPoint(const glm::vec3& c, const glm::vec3& r, float theta, float phi)
{
    return glm::vec3(c.x + r.x * std::sin(theta) * std::cos(phi),
        c.y + r.y * std::cos(theta),
        c.z + r.z * std::sin(theta) * std::sin(phi));
}

void AddEllipsoid(MeshBuilder& mb, const glm::vec3& c, const glm::vec3& r,
    const glm::vec3& col, float mat, int seg = 20, int ring = 12)
{
    for (int i = 0; i < ring; ++i)
    {
        float t0 = kPi * (float)i / (float)ring;
        float t1 = kPi * (float)(i + 1) / (float)ring;

        for (int j = 0; j < seg; ++j)
        {
            float p0 = 2.0f * kPi * (float)j / (float)seg;
            float p1 = 2.0f * kPi * (float)(j + 1) / (float)seg;

            glm::vec3 v00 = EllipsoidPoint(c, r, t0, p0);
            glm::vec3 v01 = EllipsoidPoint(c, r, t0, p1);
            glm::vec3 v10 = EllipsoidPoint(c, r, t1, p0);
            glm::vec3 v11 = EllipsoidPoint(c, r, t1, p1);

            glm::vec3 n00 = glm::normalize(glm::vec3((v00.x - c.x) / (r.x * r.x),
                (v00.y - c.y) / (r.y * r.y),
                (v00.z - c.z) / (r.z * r.z)));
            glm::vec3 n01 = glm::normalize(glm::vec3((v01.x - c.x) / (r.x * r.x),
                (v01.y - c.y) / (r.y * r.y),
                (v01.z - c.z) / (r.z * r.z)));
            glm::vec3 n10 = glm::normalize(glm::vec3((v10.x - c.x) / (r.x * r.x),
                (v10.y - c.y) / (r.y * r.y),
                (v10.z - c.z) / (r.z * r.z)));
            glm::vec3 n11 = glm::normalize(glm::vec3((v11.x - c.x) / (r.x * r.x),
                (v11.y - c.y) / (r.y * r.y),
                (v11.z - c.z) / (r.z * r.z)));

            mb.AddVertex(v00, n00, col, mat);
            mb.AddVertex(v10, n10, col, mat);
            mb.AddVertex(v11, n11, col, mat);
            mb.AddVertex(v00, n00, col, mat);
            mb.AddVertex(v11, n11, col, mat);
            mb.AddVertex(v01, n01, col, mat);
        }
    }
}

void AddCapsule(MeshBuilder& mb, const glm::vec3& a, const glm::vec3& b, float radius,
    const glm::vec3& col, float mat, int seg = 14)
{
    glm::vec3 axis = b - a;
    float len = glm::length(axis);

    if (len < 1e-5f)
    {
        AddEllipsoid(mb, a, glm::vec3(radius), col, mat, seg, seg / 2);
        return;
    }

    glm::vec3 dir = axis / len;
    glm::vec3 up = (std::fabs(dir.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f)
        : glm::vec3(1.0f, 0.0f, 0.0f);
    glm::vec3 u = glm::normalize(glm::cross(up, dir));
    glm::vec3 v = glm::cross(dir, u);

    for (int j = 0; j < seg; ++j)
    {
        float a0 = 2.0f * kPi * (float)j / (float)seg;
        float a1 = 2.0f * kPi * (float)(j + 1) / (float)seg;

        glm::vec3 n0 = u * std::cos(a0) + v * std::sin(a0);
        glm::vec3 n1 = u * std::cos(a1) + v * std::sin(a1);

        glm::vec3 p0 = a + n0 * radius, p1 = a + n1 * radius;
        glm::vec3 q0 = b + n0 * radius, q1 = b + n1 * radius;

        mb.AddVertex(p0, n0, col, mat);
        mb.AddVertex(q0, n0, col, mat);
        mb.AddVertex(q1, n1, col, mat);
        mb.AddVertex(p0, n0, col, mat);
        mb.AddVertex(q1, n1, col, mat);
        mb.AddVertex(p1, n1, col, mat);
    }

    AddEllipsoid(mb, a, glm::vec3(radius), col, mat, seg, seg / 2);
    AddEllipsoid(mb, b, glm::vec3(radius), col, mat, seg, seg / 2);
}

// A rounded yellow creature standing in a dead end. Everything here is
// generated from spheres / ellipsoids / capsules, no image or model file.
void AddYellowEntity(MeshBuilder& mb, const glm::vec3& base, const glm::vec3& facing)
{
    const glm::vec3 yellow(0.86f, 0.68f, 0.11f);
    const glm::vec3 belly(0.88f, 0.79f, 0.55f);
    const glm::vec3 olive(0.36f, 0.31f, 0.13f);
    const glm::vec3 white(0.92f, 0.93f, 0.88f);
    const glm::vec3 green(0.12f, 0.40f, 0.18f);   // emissive iris
    const glm::vec3 black(0.02f, 0.02f, 0.02f);
    const glm::vec3 mouth(0.12f, 0.09f, 0.05f);

    glm::vec3 f = glm::normalize(glm::vec3(facing.x, 0.0f, facing.z));
    glm::vec3 r(f.z, 0.0f, -f.x);                  // the creature's right side

    float fy = FloorHeight(base.x, base.z);
    glm::vec3 b(base.x, fy, base.z);

    // local (right, up, forward) -> world
    auto P = [&](float x, float y, float z)
        {
            return b + r * x + glm::vec3(0.0f, y, 0.0f) + f * z;
        };

    // legs and feet
    AddEllipsoid(mb, P(-0.19f, 0.30f, 0.0f), glm::vec3(0.16f, 0.34f, 0.17f), yellow, MAT_PLAIN, 16, 10);
    AddEllipsoid(mb, P(0.19f, 0.30f, 0.0f), glm::vec3(0.16f, 0.34f, 0.17f), yellow, MAT_PLAIN, 16, 10);
    AddEllipsoid(mb, P(-0.20f, 0.06f, 0.10f), glm::vec3(0.17f, 0.09f, 0.25f), olive, MAT_PLAIN, 16, 8);
    AddEllipsoid(mb, P(0.20f, 0.06f, 0.10f), glm::vec3(0.17f, 0.09f, 0.25f), olive, MAT_PLAIN, 16, 8);

    // pear shaped body and lighter belly
    AddEllipsoid(mb, P(0.0f, 0.97f, 0.0f), glm::vec3(0.43f, 0.52f, 0.39f), yellow, MAT_PLAIN, 24, 16);
    AddEllipsoid(mb, P(0.0f, 0.95f, 0.20f), glm::vec3(0.30f, 0.36f, 0.26f), belly, MAT_PLAIN, 20, 12);

    // head merged into the body
    AddEllipsoid(mb, P(0.0f, 1.57f, 0.02f), glm::vec3(0.26f, 0.28f, 0.25f), yellow, MAT_PLAIN, 20, 14);

    // eyes: pale sclera, softly glowing green iris, black pupil
    for (int s = -1; s <= 1; s += 2)
    {
        AddEllipsoid(mb, P(0.115f * (float)s, 1.61f, 0.190f), glm::vec3(0.085f, 0.085f, 0.065f), white, MAT_PLAIN, 14, 8);
        AddEllipsoid(mb, P(0.115f * (float)s, 1.61f, 0.245f), glm::vec3(0.050f, 0.050f, 0.032f), green, MAT_EMISSIVE, 12, 8);
        AddEllipsoid(mb, P(0.115f * (float)s, 1.61f, 0.272f), glm::vec3(0.024f, 0.024f, 0.016f), black, MAT_PLAIN, 10, 6);
    }

    // thin mouth line
    AddEllipsoid(mb, P(0.0f, 1.44f, 0.215f), glm::vec3(0.075f, 0.009f, 0.020f), mouth, MAT_PLAIN, 14, 6);

    // arms hugging the belly, olive hands
    AddCapsule(mb, P(-0.38f, 1.12f, 0.02f), P(-0.27f, 0.92f, 0.32f), 0.085f, yellow, MAT_PLAIN);
    AddCapsule(mb, P(0.38f, 1.12f, 0.02f), P(0.27f, 0.92f, 0.32f), 0.085f, yellow, MAT_PLAIN);
    AddEllipsoid(mb, P(-0.23f, 0.88f, 0.34f), glm::vec3(0.10f, 0.09f, 0.06f), olive, MAT_PLAIN, 14, 8);
    AddEllipsoid(mb, P(0.23f, 0.88f, 0.34f), glm::vec3(0.10f, 0.09f, 0.06f), olive, MAT_PLAIN, 14, 8);
}

void BuildScene(MeshBuilder& mb)
{
    // ---------------- walls ----------------
    for (int i = 0; i <= MAZE_W; ++i)
    {
        for (int j = 0; j < MAZE_H; ++j)
        {
            if (!gVWall[i][j]) continue;

            float x = i * CELL;
            float z0 = j * CELL - WALL_T * 0.5f;
            float z1 = (j + 1) * CELL + WALL_T * 0.5f;
            float base = std::min(std::min(FloorHeight(x, z0), FloorHeight(x, z1)),
                FloorHeight(x, (z0 + z1) * 0.5f)) - 0.6f;

            mb.AddBox(glm::vec3(x - WALL_T * 0.5f, base, z0),
                glm::vec3(x + WALL_T * 0.5f, CEIL_Y, z1),
                glm::vec3(0.0f), MAT_AUTO);

            gWalls.push_back(WallBox{ x - WALL_T * 0.5f, x + WALL_T * 0.5f, z0, z1 });
        }
    }

    for (int i = 0; i < MAZE_W; ++i)
    {
        for (int j = 0; j <= MAZE_H; ++j)
        {
            if (!gHWall[i][j]) continue;

            float z = j * CELL;
            float x0 = i * CELL - WALL_T * 0.5f;
            float x1 = (i + 1) * CELL + WALL_T * 0.5f;
            float base = std::min(std::min(FloorHeight(x0, z), FloorHeight(x1, z)),
                FloorHeight((x0 + x1) * 0.5f, z)) - 0.6f;

            mb.AddBox(glm::vec3(x0, base, z - WALL_T * 0.5f),
                glm::vec3(x1, CEIL_Y, z + WALL_T * 0.5f),
                glm::vec3(0.0f), MAT_AUTO);

            gWalls.push_back(WallBox{ x0, x1, z - WALL_T * 0.5f, z + WALL_T * 0.5f });
        }
    }

    // ---------------- floor (subdivided, follows the height field) ----------------
    int nx = (int)std::ceil(WORLD_W / FLOOR_STEP);
    int nz = (int)std::ceil(WORLD_H / FLOOR_STEP);

    std::vector<glm::vec3> pos((size_t)(nx + 1) * (nz + 1));
    std::vector<glm::vec3> nrm((size_t)(nx + 1) * (nz + 1));

    for (int i = 0; i <= nx; ++i)
    {
        for (int j = 0; j <= nz; ++j)
        {
            float x = std::min(i * FLOOR_STEP, WORLD_W);
            float z = std::min(j * FLOOR_STEP, WORLD_H);
            size_t k = (size_t)j * (nx + 1) + i;
            pos[k] = glm::vec3(x, FloorHeight(x, z), z);
            nrm[k] = FloorNormal(x, z);
        }
    }

    for (int i = 0; i < nx; ++i)
    {
        for (int j = 0; j < nz; ++j)
        {
            size_t i0 = (size_t)j * (nx + 1) + i;
            size_t i1 = i0 + 1;
            size_t i2 = i0 + (nx + 1) + 1;
            size_t i3 = i0 + (nx + 1);
            mb.AddQuadV(pos[i0], pos[i1], pos[i2], pos[i3],
                nrm[i0], nrm[i1], nrm[i2], nrm[i3],
                glm::vec3(0.0f), MAT_AUTO);
        }
    }

    // ---------------- ceiling ----------------
    mb.AddQuad(glm::vec3(0.0f, CEIL_Y + 0.02f, 0.0f),
        glm::vec3(WORLD_W, CEIL_Y + 0.02f, 0.0f),
        glm::vec3(WORLD_W, CEIL_Y + 0.02f, WORLD_H),
        glm::vec3(0.0f, CEIL_Y + 0.02f, WORLD_H),
        glm::vec3(0.0f, -1.0f, 0.0f), glm::vec3(0.0f), MAT_AUTO);

    // ---------------- fluorescent fixtures ----------------
    for (const Lamp& L : gLamps)
    {
        float x = L.pos.x;
        float z = L.pos.z;

        // metal housing
        mb.AddBox(glm::vec3(x - 0.70f, CEIL_Y - 0.05f, z - 0.18f),
            glm::vec3(x + 0.70f, CEIL_Y + 0.02f, z + 0.18f),
            glm::vec3(0.055f, 0.055f, 0.050f), MAT_PLAIN);

        // emissive tube
        mb.AddBox(glm::vec3(x - 0.62f, CEIL_Y - 0.16f, z - 0.10f),
            glm::vec3(x + 0.62f, CEIL_Y - 0.05f, z + 0.10f),
            L.tubeColor, MAT_EMISSIVE);
    }

    // ---------------- the yellow entity (low-horror detail) ----------------
    if (gEntityPlaced)
    {
        AddYellowEntity(mb, gEntityPos, gEntityForward);

        float cx = gEntityPos.x;
        float cz = gEntityPos.z;
        gProps.push_back(WallBox{ cx - 0.38f, cx + 0.38f, cz - 0.38f, cz + 0.38f });
    }
}

// ============================================================
//  Light flicker
// ============================================================
void UpdateLampLighting(float t)
{
    gLightPos.clear();
    gLightColor.clear();

    for (const Lamp& L : gLamps)
    {
        if (!L.alive) continue;

        float flicker = 0.90f + 0.10f * std::sin(t * L.speed + L.phase);

        // Occasional "bad contact": smoothly dims and recovers.
        // Deliberately slow and never a hard on/off strobe.
        float dip = std::sin(t * 0.37f + L.phase * 2.1f);
        flicker *= 1.0f - 0.45f * SmoothStep(0.96f, 1.0f, dip);

        gLightPos.push_back(L.pos);
        gLightColor.push_back(L.lightColor * flicker);
    }
}

// ============================================================
//  Collision: push the player circle out of axis aligned boxes
// ============================================================
void PushOutOfWall(glm::vec3& p, const WallBox& w, float radius)
{
    float cx = std::max(w.x0, std::min(p.x, w.x1));
    float cz = std::max(w.z0, std::min(p.z, w.z1));

    float dx = p.x - cx;
    float dz = p.z - cz;
    float d2 = dx * dx + dz * dz;

    if (d2 >= radius * radius) return;

    if (d2 > 1e-8f)
    {
        float d = std::sqrt(d2);
        float push = radius - d;
        p.x += dx / d * push;
        p.z += dz / d * push;
    }
    else
    {
        // centre exactly inside the box: leave through the nearest face
        float dl = p.x - w.x0;
        float dr = w.x1 - p.x;
        float db = p.z - w.z0;
        float dt = w.z1 - p.z;
        float m = std::min(std::min(dl, dr), std::min(db, dt));

        if (m == dl)      p.x = w.x0 - radius;
        else if (m == dr) p.x = w.x1 + radius;
        else if (m == db) p.z = w.z0 - radius;
        else              p.z = w.z1 + radius;
    }
}

void UpdateCamera(float dt, const glm::vec3& posBeforeMove)
{
    glm::vec3 p = camera.Position;

    for (int iter = 0; iter < 3; ++iter)
    {
        for (const WallBox& w : gWalls) PushOutOfWall(p, w, PLAYER_R);
        for (const WallBox& w : gProps) PushOutOfWall(p, w, PLAYER_R);
    }

    // hard clamp so the player can never leave the world
    p.x = std::max(PLAYER_R, std::min(p.x, WORLD_W - PLAYER_R));
    p.z = std::max(PLAYER_R, std::min(p.z, WORLD_H - PLAYER_R));

    // subtle head bob while walking
    glm::vec2 d(p.x - posBeforeMove.x, p.z - posBeforeMove.z);
    float speed = (dt > 1e-5f) ? glm::length(d) / dt : 0.0f;
    float bobAmt = std::min(speed / 2.4f, 1.5f);
    gBobPhase += dt * (5.5f + speed * 1.2f);
    float bob = std::sin(gBobPhase) * 0.026f * bobAmt;

    // the eye always stays above the (curved) floor: never fall through
    // the floor and never poke through the ceiling.
    // This also cancels the vertical part of Camera::ProcessKeyboard(), so
    // the unmodified Camera.h works fine.
    p.y = FloorHeight(p.x, p.z) + EYE_H + bob;
    camera.Position = p;
}

// ============================================================
//  Input
// ============================================================
void ProcessInput(GLFWwindow* window)
{
    bool sprint = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
        glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    camera.MovementSpeed = sprint ? 4.6f : 2.4f;

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) camera.ProcessKeyboard(FORWARD, gDeltaTime);
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) camera.ProcessKeyboard(BACKWARD, gDeltaTime);
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) camera.ProcessKeyboard(LEFT, gDeltaTime);
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) camera.ProcessKeyboard(RIGHT, gDeltaTime);
}

void KeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods)
{
    (void)scancode; (void)mods;
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);
    if (key == GLFW_KEY_F12 && action == GLFW_PRESS)
        gWantShot = true;
}

void MouseCallback(GLFWwindow* window, double xposIn, double yposIn)
{
    (void)window;
    float xpos = (float)xposIn;
    float ypos = (float)yposIn;

    if (gFirstMouse)
    {
        gLastX = xpos;
        gLastY = ypos;
        gFirstMouse = false;
    }

    if (gMouseIgnore > 0.0f)
    {
        gLastX = xpos;
        gLastY = ypos;
        return;
    }

    float xoffset = xpos - gLastX;
    float yoffset = gLastY - ypos;

    gLastX = xpos;
    gLastY = ypos;

    // Drop absurd single-frame jumps. Cursor capture, alt-tab and window
    // warping all produce one huge delta that would snap the view around.
    if (std::fabs(xoffset) > 200.0f || std::fabs(yoffset) > 200.0f)
        return;

    camera.ProcessMouseMovement(xoffset, yoffset);
}

void ScrollCallback(GLFWwindow* window, double xoffset, double yoffset)
{
    (void)window; (void)xoffset;
    camera.ProcessMouseScroll((float)yoffset);
}

void FocusCallback(GLFWwindow* window, int focused)
{
    (void)window;
    if (focused)
    {
        gFirstMouse = true;
        gMouseIgnore = 0.2f;
    }
}

void FramebufferSizeCallback(GLFWwindow* window, int width, int height)
{
    (void)window;
    glViewport(0, 0, width, height);
}

// ============================================================
//  Off-screen target + full screen quad (for the VHS pass)
// ============================================================
void CreateSceneTarget(int w, int h)
{
    if (w == gSceneW && h == gSceneH) return;
    gSceneW = w;
    gSceneH = h;

    if (gSceneFBO == 0)   glGenFramebuffers(1, &gSceneFBO);
    if (gSceneColor == 0) glGenTextures(1, &gSceneColor);
    if (gSceneDepth == 0) glGenRenderbuffers(1, &gSceneDepth);

    glBindTexture(GL_TEXTURE_2D, gSceneColor);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glBindRenderbuffer(GL_RENDERBUFFER, gSceneDepth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);

    glBindFramebuffer(GL_FRAMEBUFFER, gSceneFBO);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, gSceneColor, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, gSceneDepth);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        std::cout << "ERROR::FRAMEBUFFER::NOT_COMPLETE" << std::endl;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void SetupFullscreenQuad()
{
    float verts[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f
    };

    glGenVertexArrays(1, &gQuadVAO);
    glGenBuffers(1, &gQuadVBO);
    glBindVertexArray(gQuadVAO);
    glBindBuffer(GL_ARRAY_BUFFER, gQuadVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
    glBindVertexArray(0);
}

// ============================================================
//  Mini-map resources
// ============================================================
struct UIResources
{
    unsigned int quadVAO = 0, quadVBO = 0;
    unsigned int wallVAO = 0, wallVBO = 0;
    int wallVertexCount = 0;
    unsigned int lightVAO = 0, lightVBO = 0;
    int lightVertexCount = 0;
    unsigned int playerVAO = 0, playerVBO = 0;
};

void CreateVAO2D(unsigned int& vao, unsigned int& vbo, const void* data, size_t bytes)
{
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)bytes, data, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
    glBindVertexArray(0);
}

void SetupUI(UIResources& ui)
{
    // unit quad (two triangles)
    float quad[] = {
        0.0f, 0.0f,  1.0f, 0.0f,  1.0f, 1.0f,
        0.0f, 0.0f,  1.0f, 1.0f,  0.0f, 1.0f
    };
    CreateVAO2D(ui.quadVAO, ui.quadVBO, quad, sizeof(quad));

    // wall centre lines for the map
    std::vector<glm::vec2> lines;
    lines.reserve(gWalls.size() * 2);
    for (const WallBox& w : gWalls)
    {
        float dx = w.x1 - w.x0;
        float dz = w.z1 - w.z0;
        if (dx >= dz)
        {
            float zc = 0.5f * (w.z0 + w.z1);
            lines.push_back(glm::vec2(w.x0, zc));
            lines.push_back(glm::vec2(w.x1, zc));
        }
        else
        {
            float xc = 0.5f * (w.x0 + w.x1);
            lines.push_back(glm::vec2(xc, w.z0));
            lines.push_back(glm::vec2(xc, w.z1));
        }
    }
    ui.wallVertexCount = (int)lines.size();
    CreateVAO2D(ui.wallVAO, ui.wallVBO, lines.data(), lines.size() * sizeof(glm::vec2));

    // working lamps as dots
    std::vector<glm::vec2> dots;
    for (const Lamp& L : gLamps)
    {
        if (L.alive) dots.push_back(glm::vec2(L.pos.x, L.pos.z));
    }
    ui.lightVertexCount = (int)dots.size();
    CreateVAO2D(ui.lightVAO, ui.lightVBO, dots.data(), dots.size() * sizeof(glm::vec2));

    // player arrow (dynamic)
    glGenVertexArrays(1, &ui.playerVAO);
    glGenBuffers(1, &ui.playerVBO);
    glBindVertexArray(ui.playerVAO);
    glBindBuffer(GL_ARRAY_BUFFER, ui.playerVBO);
    glBufferData(GL_ARRAY_BUFFER, 3 * sizeof(glm::vec2), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
    glBindVertexArray(0);
}

void DrawMinimap(Shader& sh, UIResources& ui, int fbw, int fbh)
{
    int size = (int)(0.26f * (float)std::min(fbw, fbh));
    size = std::max(150, std::min(size, 320));
    const int margin = 16;

    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glViewport(fbw - size - margin, fbh - size - margin, size, size);

    sh.use();
    sh.setMat4("uModel", glm::mat4(1.0f));

    // translucent background
    glBindVertexArray(ui.quadVAO);
    sh.setMat4("uProjection", glm::ortho(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f));
    sh.setVec4("uColor", 0.02f, 0.02f, 0.015f, 0.62f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // wall lines
    sh.setMat4("uProjection", glm::ortho(-2.0f, WORLD_W + 2.0f, -2.0f, WORLD_H + 2.0f, -1.0f, 1.0f));
    glLineWidth(1.6f);
    sh.setVec4("uColor", 0.95f, 0.88f, 0.55f, 0.85f);
    glBindVertexArray(ui.wallVAO);
    glDrawArrays(GL_LINES, 0, ui.wallVertexCount);

    // working lamps
    glPointSize(4.5f);
    sh.setVec4("uColor", 1.0f, 0.95f, 0.65f, 0.95f);
    glBindVertexArray(ui.lightVAO);
    glDrawArrays(GL_POINTS, 0, ui.lightVertexCount);

    // player arrow
    float fx = camera.Front.x;
    float fz = camera.Front.z;
    float len = std::sqrt(fx * fx + fz * fz);
    if (len > 1e-5f) { fx /= len; fz /= len; }
    else { fx = 0.0f; fz = -1.0f; }

    glm::vec2 p(camera.Position.x, camera.Position.z);
    glm::vec2 fwd(fx, fz);
    glm::vec2 right(-fz, fx);

    glm::vec2 tri[3];
    tri[0] = p + fwd * 2.0f;
    tri[1] = p - fwd * 1.2f + right * 1.0f;
    tri[2] = p - fwd * 1.2f - right * 1.0f;

    glBindBuffer(GL_ARRAY_BUFFER, ui.playerVBO);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(tri), tri);
    glBindVertexArray(ui.playerVAO);
    sh.setVec4("uColor", 0.95f, 0.35f, 0.20f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    // border
    sh.setMat4("uProjection", glm::ortho(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f));
    sh.setVec4("uColor", 0.72f, 0.67f, 0.42f, 0.85f);
    glBindVertexArray(ui.quadVAO);
    glDrawArrays(GL_LINE_LOOP, 0, 4);

    glBindVertexArray(0);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glViewport(0, 0, fbw, fbh);
}

// ============================================================
//  Screenshot (BMP, handy for the written report)
// ============================================================
void SaveScreenshotBMP(int fbw, int fbh)
{
    std::vector<unsigned char> pixels((size_t)fbw * fbh * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, fbw, fbh, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());

    int rowSize = (fbw * 3 + 3) & ~3;
    int dataSize = rowSize * fbh;
    int fileSize = 54 + dataSize;

    unsigned char header[54] = { 0 };
    header[0] = 'B';
    header[1] = 'M';
    std::memcpy(&header[2], &fileSize, 4);
    int offset = 54;
    std::memcpy(&header[10], &offset, 4);
    int hdrSize = 40;
    std::memcpy(&header[14], &hdrSize, 4);
    std::memcpy(&header[18], &fbw, 4);
    std::memcpy(&header[22], &fbh, 4);
    short planes = 1;
    std::memcpy(&header[26], &planes, 2);
    short bpp = 24;
    std::memcpy(&header[28], &bpp, 2);
    std::memcpy(&header[34], &dataSize, 4);

    char name[64];
    std::snprintf(name, sizeof(name), "backrooms_%02d.bmp", ++gShotIndex);

#ifdef _MSC_VER
    FILE* fp = nullptr;
    fopen_s(&fp, name, "wb");
#else
    FILE* fp = std::fopen(name, "wb");
#endif
    if (!fp) return;

    std::fwrite(header, 1, 54, fp);
    std::vector<unsigned char> row((size_t)rowSize, 0);
    for (int y = 0; y < fbh; ++y)
    {
        const unsigned char* src = &pixels[(size_t)y * fbw * 3];
        for (int x = 0; x < fbw; ++x)
        {
            row[(size_t)x * 3 + 0] = src[(size_t)x * 3 + 2];
            row[(size_t)x * 3 + 1] = src[(size_t)x * 3 + 1];
            row[(size_t)x * 3 + 2] = src[(size_t)x * 3 + 0];
        }
        std::fwrite(row.data(), 1, rowSize, fp);
    }
    std::fclose(fp);

    std::cout << "screenshot saved: " << name << std::endl;
}

// ============================================================
//  main
// ============================================================
int main()
{
    // ---------- random seed: a different layout on every launch ----------
    std::random_device rd;
    unsigned int seed = rd();
    gRng.seed(seed);

    std::uniform_real_distribution<float> phaseDist(0.0f, 6.2831853f);
    gPhaseA = phaseDist(gRng);
    gPhaseB = phaseDist(gRng);
    gPhaseC = phaseDist(gRng);

    // ---------- GLFW ----------
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    GLFWwindow* window = glfwCreateWindow((int)SCR_WIDTH, (int)SCR_HEIGHT,
        "Backrooms", nullptr, nullptr);
    if (window == nullptr)
    {
        std::cout << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, FramebufferSizeCallback);
    glfwSetKeyCallback(window, KeyCallback);
    glfwSetCursorPosCallback(window, MouseCallback);
    glfwSetScrollCallback(window, ScrollCallback);
    glfwSetWindowFocusCallback(window, FocusCallback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        std::cout << "Failed to initialize GLAD" << std::endl;
        glfwTerminate();
        return -1;
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);

    // ---------- shaders: must be read from disk, never inline strings ----------
    Shader sceneShader("vertex.vert", "fragment.frag");
    Shader mapShader("minimap.vert", "minimap.frag");
    Shader vhsShader("vhs.vert", "vhs.frag");

    // ---------- generate layout and geometry ----------
    GenerateLayout();

    MeshBuilder mb;
    BuildScene(mb);

    unsigned int sceneVAO = 0, sceneVBO = 0;
    glGenVertexArrays(1, &sceneVAO);
    glGenBuffers(1, &sceneVBO);
    glBindVertexArray(sceneVAO);
    glBindBuffer(GL_ARRAY_BUFFER, sceneVBO);
    glBufferData(GL_ARRAY_BUFFER,
        (GLsizeiptr)(mb.vertices.size() * sizeof(Vertex)),
        mb.vertices.data(), GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        (void*)offsetof(Vertex, pos));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        (void*)offsetof(Vertex, normal));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        (void*)offsetof(Vertex, uv));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        (void*)offsetof(Vertex, color));
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        (void*)offsetof(Vertex, material));
    glBindVertexArray(0);

    UIResources ui;
    SetupUI(ui);
    SetupFullscreenQuad();

    camera.Position.y = FloorHeight(camera.Position.x, camera.Position.z) + EYE_H;

    // stats, handy for the written report
    int openPassages = 0;
    for (int i = 1; i < MAZE_W; ++i)
        for (int j = 0; j < MAZE_H; ++j)
            if (!gVWall[i][j]) ++openPassages;
    for (int i = 0; i < MAZE_W; ++i)
        for (int j = 1; j < MAZE_H; ++j)
            if (!gHWall[i][j]) ++openPassages;

    int aliveLamps = 0;
    for (const Lamp& L : gLamps) if (L.alive) ++aliveLamps;

    std::cout << "==================== Backrooms ====================" << std::endl;
    std::cout << "seed          : " << seed << std::endl;
    std::cout << "maze cells    : " << MAZE_W << " x " << MAZE_H << std::endl;
    std::cout << "open passages : " << openPassages << std::endl;
    std::cout << "lamps         : " << gLamps.size()
        << " (" << aliveLamps << " alive, some broken)" << std::endl;
    std::cout << "triangles     : " << mb.vertices.size() / 3 << std::endl;
    std::cout << "entity        : placed=" << gEntityPlaced << " at (" << gEntityPos.x << ", " << gEntityPos.z << ")"
        << " walkDist=" << gEntityWalkDist << " cells" << std::endl;
    std::cout << "WASD move | Shift run | Mouse look | F12 screenshot | Esc quit" << std::endl;
    std::cout << "===================================================" << std::endl;

    // ---------- main loop ----------
    float fpsAccum = 0.0f;
    int   fpsFrames = 0;
    float titleTimer = 0.0f;

    while (!glfwWindowShouldClose(window))
    {
        float now = (float)glfwGetTime();
        gDeltaTime = now - gLastFrame;
        gLastFrame = now;
        if (gDeltaTime > 0.1f) gDeltaTime = 0.1f;
        if (gMouseIgnore > 0.0f) gMouseIgnore -= gDeltaTime;

        glm::vec3 posBeforeMove = camera.Position;

        ProcessInput(window);
        UpdateCamera(gDeltaTime, posBeforeMove);
        UpdateLampLighting(now);

        int fbw = 0, fbh = 0;
        glfwGetFramebufferSize(window, &fbw, &fbh);
        if (fbw <= 0 || fbh <= 0)
        {
            glfwPollEvents();
            continue;
        }

        // ---- render the scene into the off-screen target ----
        CreateSceneTarget(fbw, fbh);
        glBindFramebuffer(GL_FRAMEBUFFER, gSceneFBO);
        glViewport(0, 0, fbw, fbh);
        glClearColor(CLEAR_COLOR.r, CLEAR_COLOR.g, CLEAR_COLOR.b, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glm::mat4 projection = glm::perspective(glm::radians(camera.Zoom),
            (float)fbw / (float)fbh,
            0.08f, 200.0f);
        glm::mat4 view = camera.GetViewMatrix();

        sceneShader.use();
        sceneShader.setMat4("uProjection", projection);
        sceneShader.setMat4("uView", view);
        sceneShader.setVec3("uViewPos", camera.Position);
        sceneShader.setVec3("uFogColor", FOG_COLOR_LINEAR);
        sceneShader.setFloat("uFogDensity", FOG_DENSITY);
        sceneShader.setVec3("uAmbient", AMBIENT_COLOR);
        sceneShader.setVec2("uResolution", (float)fbw, (float)fbh);
        sceneShader.setVec3("uFloorPhase", gPhaseA, gPhaseB, gPhaseC);
        sceneShader.setFloat("uCeilY", CEIL_Y);

        int lightCount = (int)gLightPos.size();
        if (lightCount > MAX_LIGHTS) lightCount = MAX_LIGHTS;
        sceneShader.setInt("uLightCount", lightCount);
        if (lightCount > 0)
        {
            // Shader::ID is public, so the untouched Shader.h works here.
            glUniform3fv(glGetUniformLocation(sceneShader.ID, "uLightPos[0]"), lightCount, &gLightPos[0][0]);
            glUniform3fv(glGetUniformLocation(sceneShader.ID, "uLightColor[0]"), lightCount, &gLightColor[0][0]);
        }

        glBindVertexArray(sceneVAO);
        glDrawArrays(GL_TRIANGLES, 0, (GLsizei)mb.vertices.size());
        glBindVertexArray(0);

        // ---- VHS post-process onto the default framebuffer ----
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, fbw, fbh);
        glDisable(GL_DEPTH_TEST);

        vhsShader.use();
        vhsShader.setInt("uScene", 0);
        vhsShader.setVec2("uResolution", (float)fbw, (float)fbh);
        vhsShader.setFloat("uTime", now);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, gSceneColor);
        glBindVertexArray(gQuadVAO);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glBindVertexArray(0);
        glEnable(GL_DEPTH_TEST);

        // HUD is drawn after the filter so it stays readable
        DrawMinimap(mapShader, ui, fbw, fbh);

        if (gWantShot)
        {
            gWantShot = false;
            SaveScreenshotBMP(fbw, fbh);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();

        // window title: FPS + camera position, refreshed every 0.25 s
        fpsAccum += gDeltaTime;
        ++fpsFrames;
        titleTimer += gDeltaTime;
        if (titleTimer >= 0.25f && fpsAccum > 1e-4f)
        {
            float fps = (float)fpsFrames / fpsAccum;
            char title[256];
            std::snprintf(title, sizeof(title),
                "Backrooms | FPS %.0f | Pos (%.2f, %.2f, %.2f) | WASD move, Shift run, Esc quit",
                fps, camera.Position.x, camera.Position.y, camera.Position.z);
            glfwSetWindowTitle(window, title);

            fpsAccum = 0.0f;
            fpsFrames = 0;
            titleTimer = 0.0f;
        }
    }

    // ---------- cleanup ----------
    glDeleteVertexArrays(1, &sceneVAO);
    glDeleteBuffers(1, &sceneVBO);
    glDeleteVertexArrays(1, &ui.quadVAO);
    glDeleteBuffers(1, &ui.quadVBO);
    glDeleteVertexArrays(1, &ui.wallVAO);
    glDeleteBuffers(1, &ui.wallVBO);
    glDeleteVertexArrays(1, &ui.lightVAO);
    glDeleteBuffers(1, &ui.lightVBO);
    glDeleteVertexArrays(1, &ui.playerVAO);
    glDeleteBuffers(1, &ui.playerVBO);
    glDeleteFramebuffers(1, &gSceneFBO);
    glDeleteTextures(1, &gSceneColor);
    glDeleteRenderbuffers(1, &gSceneDepth);
    glDeleteVertexArrays(1, &gQuadVAO);
    glDeleteBuffers(1, &gQuadVBO);

    glfwTerminate();
    return 0;
}