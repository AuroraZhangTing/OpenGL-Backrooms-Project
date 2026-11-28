#version 330 core

layout (location = 0) in vec3  aPos;
layout (location = 1) in vec3  aNormal;
layout (location = 2) in vec2  aTexCoord;
layout (location = 3) in vec3  aColor;
layout (location = 4) in float aMaterial;

out vec3  vWorldPos;
out vec3  vNormal;
out vec2  vTexCoord;
out vec3  vColor;
out float vMaterial;

uniform mat4 uView;
uniform mat4 uProjection;

void main()
{
    vWorldPos  = aPos;
    vNormal    = aNormal;
    vTexCoord  = aTexCoord;
    vColor     = aColor;
    vMaterial  = aMaterial;

    gl_Position = uProjection * uView * vec4(aPos, 1.0);
}