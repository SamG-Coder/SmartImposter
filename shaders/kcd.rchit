#version 460
#extension GL_GOOGLE_include_directive : require
#include "rt.glsl"

// Closest hit for KCD1 static geometry: buildings, castles, walls, props, roads, and water volumes.
layout(location = 0) rayPayloadInEXT HitPayload pl;
hitAttributeEXT vec2 bary;

layout(set = 0, binding = 3) uniform GlobalsUBO { Globals g; };
layout(set = 0, binding = 42, scalar) readonly buffer KcdMats { KcdMat kcdMats[]; };
layout(set = 0, binding = 43) uniform sampler2D kcdTex[MAX_KCD_TEX];
layout(set = 0, binding = 45, scalar) readonly buffer KcdMeshes { KcdMeshInfo kcdMeshes[]; };

void main() {
    KcdMeshInfo m = kcdMeshes[gl_InstanceCustomIndexEXT];
    KcdMat mt = kcdMats[m.matId];

    uvec3 tri = UVec3Ref(m.idx).v[gl_PrimitiveID];
    Vec3Ref P = Vec3Ref(m.pos);
    Vec3Ref N = Vec3Ref(m.nrm);
    Vec2Ref UV = Vec2Ref(m.uv);
    vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
    vec3 p0 = P.v[tri.x], p1 = P.v[tri.y], p2 = P.v[tri.z];
    vec3 n = N.v[tri.x] * b.x + N.v[tri.y] * b.y + N.v[tri.z] * b.z;
    vec2 t0 = UV.v[tri.x], t1 = UV.v[tri.y], t2 = UV.v[tri.z];
    vec2 uv = (t0 * b.x + t1 * b.y + t2 * b.z) * mt.tile.xy;
    if ((mt.flags & 256u) != 0u) {
        // Flowing waterfall / weir rapids: scroll V with time
        uv.y -= g.extra.w * 0.45;
    }

    mat3 o2w = mat3(gl_ObjectToWorldEXT);
    vec3 e1 = o2w * (p1 - p0), e2 = o2w * (p2 - p0);
    vec3 ng = normalize(cross(e1, e2));
    n = normalize(o2w * n);

    if ((mt.flags & 4u) != 0u) {
        // KCD1 water volume (Sasau river, streams, ponds): wdepth <= 0 activates main.rgen's reflective water
        pl.albedo = mt.tint.rgb;
        pl.t = gl_HitTEXT;
        pl.n = vec3(0.0, 1.0, 0.0);
        pl.ng = vec3(0.0, 1.0, 0.0);
        pl.flags = MAT_TERRAIN | FLAG_WATER;
        pl.ao = 1.0;
        pl.sunVis = 1.0;
        pl.shadowMask = 0xFFu;
        pl.trans = vec3(0.0);
        pl.wdepth = 0.0;
        pl.motion = vec3(0.0);
        return;
    }

    vec2 d1 = (t1 - t0) * mt.tile.xy, d2 = (t2 - t0) * mt.tile.xy;
    float uvArea = abs(d1.x * d2.y - d1.y * d2.x);
    float worldArea = length(cross(e1, e2));
    float spread = g.camFwd.w;
    float footprint = spread > 0.0 ? gl_HitTEXT * spread : -spread;
    float texRes = float(textureSize(kcdTex[nonuniformEXT(mt.diffTex)], 0).x);
    float lod = log2(max(footprint, 1e-6)) + 0.5 * log2(max(uvArea, 1e-14) / max(worldArea, 1e-14)) + log2(texRes);
    lod = clamp(lod, 0.0, 10.0);

    vec3 albedo = textureLod(kcdTex[nonuniformEXT(mt.diffTex)], uv, lod).rgb * mt.tint.rgb;
    if ((mt.flags & 32u) != 0u && mt.alphaTex > 0u) {
        vec2 dUv = uv * mt.tile.zw;
        float dLod = clamp(lod + log2(max(mt.tile.z, 1.0)), 0.0, 9.0);
        float dt = textureLod(kcdTex[nonuniformEXT(mt.alphaTex)], dUv, dLod).r;
        albedo *= clamp(0.65 + 0.7 * dt, 0.55, 1.45);
    }

    // Normal mapping from CryEngine _ddna (BC5 RG normal)
    if (mt.normTex > 1u) {
        float det = d1.x * d2.y - d1.y * d2.x;
        if (abs(det) > 1e-12) {
            float r = 1.0 / det;
            vec3 T = (e1 * d2.y - e2 * d1.y) * r;
            vec3 B = (e2 * d1.x - e1 * d2.x) * r;
            T = normalize(T - n * dot(n, T) + 1e-9);
            B = normalize(B - n * dot(n, B) + 1e-9);
            vec2 rawN = textureLod(kcdTex[nonuniformEXT(mt.normTex)], uv, lod).rg;
            vec2 xy = (mt.flags & 16u) != 0u ? rawN : rawN * 2.0 - 1.0;
            float z = sqrt(max(1.0 - dot(xy, xy), 0.0));
            n = normalize(T * xy.x + B * xy.y + n * z);
        }
    }

    if (dot(ng, gl_WorldRayDirectionEXT) > 0.0) {
        ng = -ng;
    }
    if (dot(n, ng) < 0.0) {
        n = -n;
    }
    pl.albedo = albedo;
    pl.t = gl_HitTEXT;
    pl.n = n;
    pl.ng = ng;
    pl.flags = MAT_BARK;
    pl.ao = 1.0;
    pl.sunVis = 1.0;
    pl.shadowMask = 0xFFu;
    pl.trans = vec3(0.0);
    pl.wdepth = 0.0;
    pl.motion = vec3(0.0);
}
