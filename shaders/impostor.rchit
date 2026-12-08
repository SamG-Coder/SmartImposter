#version 460
#extension GL_GOOGLE_include_directive : require
#include "rt.glsl"

layout(location = 0) rayPayloadInEXT HitPayload pl;
hitAttributeEXT ImpHit hit;
#ifdef PROF
#include "prof.glsl"
#endif

layout(set = 0, binding = 3) uniform GlobalsUBO { Globals g; };
layout(set = 0, binding = 5, scalar) readonly buffer Imps { ImpostorInfo imps[]; };
layout(set = 0, binding = 23, scalar) readonly buffer Plants { PlantRec plants[]; };
#include "wind.glsl"

void main() {
    uint baseIdx = (floatBitsToUint(g.lodParams.w) & 0x80000000u) != 0u ? (gl_InstanceCustomIndexEXT << 2) : gl_InstanceCustomIndexEXT;
    PlantRec pr = plants[baseIdx + gl_PrimitiveID];
    uint vid = plantVariant(pr);
    vec4 a = unpackUnorm4x8(hit.albedoAo);
    vec3 alb = a.rgb * a.rgb; // atlas stores sqrt(albedo) for precision
    // plant -> instance space -> world (globe tiles rotate into the camera frame; identity in the forest scene)
    vec3 nP = octDecode(unpackSnorm2x16(hit.normal));
    if (windOn() && imps[vid].bmin.w < 1.5) {
        // (the plant leans in the wind, impostor.rint: its surfaces turn with it, and so does the
        // light on them)
        mat3 Mw = plantMatrix(pr);
        float wsc = length(Mw[0]);
        uint tree = baseIdx + gl_PrimitiveID;
        vec3 po = plantOrigin(pr);
        float wU = windSpeed(groundQ(gl_ObjectToWorldEXT * vec4(po, 1.0)));
        vec3 lean = (transpose(Mw) / wsc) * (mat3(gl_WorldToObjectEXT) * fromGround(windLean(wU, plantSeed(pr) ^ (tree * 2654435761u), imps[plantVariant(pr)].bmax.y * wsc)));
        nP.y -= dot(lean.xz, nP.xz);
        // (and where this point of it was a frame ago: its lean then, its bough's place then;
        // the ray in the plant's space at rest, as impostor.rint has it)
        mat3 Mi = transpose(Mw) / (wsc * wsc);
        vec3 oP = Mi * (gl_ObjectRayOriginEXT - po), dP = Mi * gl_ObjectRayDirectionEXT;
        oP -= lean * oP.y;
        dP -= lean * dP.y;
        vec3 xA = windAim(oP, dP, imps[plantVariant(pr)].centerRadius.xyz) * wsc;
        float yHit = (oP.y + dP.y * gl_HitTEXT) * wsc; // the hit's height over the plant's foot, m
        uint wseed = plantSeed(pr) ^ (tree * 2654435761u);
        float hgtW = imps[plantVariant(pr)].bmax.y * wsc;
        vec2 q0 = groundQ(gl_ObjectToWorldEXT * vec4(po, 1.0));
        float wU0 = windSpeedAt(q0, windRunPrev());
        vec2 dl = windLean(wU, wseed, hgtW) - windLeanAt(wU0, wseed, hgtW, windClockPrev());
        vec3 dw = windWarp(xA, wU, wseed, hgtW) - windWarpAt(xA, wU0, wseed, hgtW, windClockPrev());
        if ((windDbg() & 4u) == 0u) pl.motion = fromGround(dl) * yHit + mat3(gl_ObjectToWorldEXT) * ((Mw / wsc) * dw);
    }
    // (by the inverse transpose: a plant may be drawn up or squat, forest.rs SUBS)
    mat3 Mn = plantMatrix(pr);
    vec3 n = normalize(mat3(gl_ObjectToWorldEXT) * (Mn[0] * (nP.x / dot(Mn[0], Mn[0])) + Mn[1] * (nP.y / dot(Mn[1], Mn[1])) + Mn[2] * (nP.z / dot(Mn[2], Mn[2]))));
    // Grass and ferns have no bark (bmin.w = 1): pale / dry blades must not be classified as bark.
    // Otherwise: bark is grey-brown (g/r ~ 0.78); every leaf variant has g/r > 1.
    // Rocks, logs and cacti (bmin.w = 2) are solid: never foliage, however green.
    bool solid = imps[vid].bmin.w > 1.5;
    bool foliageOnly = imps[vid].bmin.w > 0.5 && !solid;
    // (that was a guess, and olive needles, a spruce's at g/r 0.85-0.95, fell under it: 77% of a
    // spruce stand's texels at Yosemite took none of the look. The bake knows which rays met a
    // leaf: the visibility atlas's fourth channel, bake.rgen. Alone it tints too little: a
    // needle cluster's texels are half twig and its edges blend with the empty texels round it.
    // The more of the two came closest to the same trees drawn as meshes, near by, in the
    // Cascades: far against near r/g + b/g gap 0.040, the guess 0.150, the baked share 0.184.)
    float guess = smoothstep(0.85, 1.0, alb.g / max(alb.r, 1e-4)), share = unpackUnorm4x8(hit.vis).w;
    // (colour=32: the guess alone; 64: the baked share alone; to compare)
    float leafiness = solid ? 0.0 : foliageOnly ? 1.0 : (colourDbg() & 32u) != 0u ? guess : (colourDbg() & 64u) != 0u ? share : max(guess, share);
    // Winter (the snow scene; on the globe the plants of snowed-in land, forest.rs look()):
    // 7 = an evergreen in the cold (and rocks and logs: snow lies on them), 8 = a broadleaf that
    // has dropped its leaves (impostor.rint lets most of its crown through: what is left of it
    // are its twigs).
    uint look = plantLook(pr);
    bool winter = g.snow.x > 0.5 || look == 7u;
    bool bare = look == 8u && !solid && !foliageOnly;
    vec3 wp = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    vec3 upW = g.planet.w > 0.5 ? normalize(wp - g.planet.xyz) : vec3(0.0, 1.0, 0.0);

    // Baked visibility: x = a, y = length of the averaged normal, z = b.y (see bake.rgen).
    vec4 v = unpackUnorm4x8(hit.vis);

    pl.albedo = alb * tintOn(treeTint(plantSeed(pr), leafiness));
    pl.albedo = mix(pl.albedo, foliageLook(dryTint(pl.albedo, dryOn(plantDry(pr))), lookOn(plantLook(pr)), plantSeed(pr)), leafiness);
    // (bark: a beech's is a mid grey, not the scan's sunlit white; a rainforest's trunks are
    // dark and mossy)
    if (lookOn(plantLook(pr)) == 11u) pl.albedo *= mix(vec3(0.36, 0.36, 0.38), vec3(1.0), leafiness);
    if (lookOn(plantLook(pr)) == 1u) pl.albedo *= mix(vec3(0.55, 0.62, 0.50), vec3(1.0), leafiness);
    // Snow on the plant (tools/snow_trees.py: the snow-laden fork of a species, bmax.w = 1; the
    // snow is baked into the atlas with the rest): texels that are near white. They keep their
    // colour (no leaf tint, no transmission) and get the snow's light. From far away a texel is
    // a bough's needles and its snow together: by how pale it is, that share of it is snow (dark
    // needles and bark have hardly any blue or red; the ramp starts above them), so that a
    // snowed-in forest stays white-crowned at any distance and is not tinted as foliage.
    float snowLoad = imps[vid].bmax.w > 0.5 ? smoothstep(0.14, 0.6, min(alb.r, min(alb.g, alb.b))) : 0.0;
    if (winter) pl.albedo = mix(pl.albedo, winterNeedles(pl.albedo, dot(n, upW), wp, 0.5), leafiness);
    if (bare) {
        // twigs: grey-brown, each texel its own shade, a little rime on what faces the sky
        float tw = dot(alb, vec3(0.30, 0.59, 0.11));
        vec3 twig = vec3(0.150, 0.118, 0.095) * clamp(0.55 + 4.0 * tw, 0.6, 1.5);
        twig = mix(twig, vec3(0.72, 0.75, 0.79), 0.25 * smoothstep(0.2, 0.9, dot(n, upW)));
        pl.albedo = mix(pl.albedo, twig, leafiness);
        leafiness = 0.0;
    }
    if (solid && look == 7u) {
        // rocks and logs: snow lies on what faces up, to a ragged edge
        float cap = smoothstep(0.45, 0.7, dot(n, upW) + (vnoise(wp.xz * 5.0 + wp.y * 3.0) - 0.5) * 0.3);
        alb = mix(alb, vec3(0.90, 0.905, 0.915), cap);
        snowLoad = cap;
    }
    pl.albedo = mix(pl.albedo, alb, snowLoad);
    pl.t = gl_HitTEXT;
    // Normal spread (length of the averaged baked normal, bake.rgen). Trees: the normal is
    // shortened to it, so main.rgen's Lambert term gives the mean diffuse over the leaves while
    // transmission keeps its full strength (leaves face every way: back-lit ones always exist).
    // Grass / ferns: blade normals lean up (tools/grass_to_mtree.py), so seen from above hardly any
    // blade is back-lit either: the spread scales all sunlight (pl.sunVis below).
    float spread = clamp(v.y, 0.2, 1.0);
    pl.n = foliageOnly ? n : n * spread;
    pl.ng = n;
    pl.flags = FLAG_IMPOSTOR | (snowLoad > 0.5 ? (MAT_BARK | FLAG_SNOW) : leafiness > 0.5 ? (MAT_LEAF | FLAG_GLOSSY) : MAT_BARK);
    // Large-scale sky occlusion from the baked visibility, cosine-weighted around up (plants only
    // rotate about Y, or tilt slightly with the slope): interior leaves see little sky.
    float skyVis = clamp(v.x + (2.0 / 3.0) * (v.z - 0.5) * 3.0, 0.0, 1.0); // a + 2/3 b.y
    pl.ao = a.a * mix(0.7, 1.0, skyVis);
    // Self-shadowing is traced (shadow rays march this plant's own impostor layer by layer).
    pl.sunVis = foliageOnly ? spread : 1.0;
    pl.trans = pl.albedo * imps[vid].trans.rgb * leafiness * (1.0 - snowLoad); // albedo x species mean transmission
    // (winter needles are thick and dark: against the light a crown is a silhouette, not a green glow)
    if (winter) pl.trans = dot(pl.trans, vec3(0.30, 0.59, 0.11)) * vec3(0.5, 0.82, 0.66) * 0.2;
    pl.shadowMask = 0xFFu;
}

#ifdef PROF
// (build.rs compiles this variant with -Dmain=userMain)
#undef main
void main() {
    uint64_t t0 = profNow();
    userMain();
    profAdd(P_IMPCH_T, profNow() - t0);
    profAdd(P_IMPCH_N, 1ul);
}
#endif
