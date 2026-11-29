#version 460
#extension GL_GOOGLE_include_directive : require
#include "rt.glsl"

layout(location = 0) rayPayloadInEXT HitPayload pl;
hitAttributeEXT ImpHit hit;

layout(set = 0, binding = 3) uniform GlobalsUBO { Globals g; };
layout(set = 0, binding = 5, scalar) readonly buffer Imps { ImpostorInfo imps[]; };
layout(set = 0, binding = 23, scalar) readonly buffer Plants { PlantRec plants[]; };
#include "nukeblast.glsl"

void main() {
    PlantRec pr = plants[gl_InstanceCustomIndexEXT + gl_PrimitiveID];
    uint vid = plantVariant(pr);
    vec4 a = unpackUnorm4x8(hit.albedoAo);
    vec3 alb = a.rgb * a.rgb; // atlas stores sqrt(albedo) for precision
    // plant -> instance space -> world (globe tiles rotate into the camera frame; identity in the forest scene)
    vec3 nP = plantMatrix(pr) * octDecode(unpackSnorm2x16(hit.normal));
    // (a nuclear burst, nukeblast.glsl: the plant as impostor.rint has turned it)
    NukeTree nt = NukeTree(0.0, vec3(1.0, 0.0, 0.0), 0.0, 0.0, 0.0);
    vec3 footW = gl_ObjectToWorldEXT * vec4(plantOrigin(pr), 1.0);
    if (nukeArmed() && g.planet.w > 0.5 && g.nuke0.w > 0.0 && imps[vid].bmin.w < 0.5 && imps[vid].bmax.y - imps[vid].bmin.y > 2.5 && distance(footW, g.nuke0.xyz) < 2600.0 * g.nuke3.y) {
        nt = nukeTree(footW, float(pcg(pr.data ^ (floatBitsToUint(pr.r0.w) * 2654435761u))) * (1.0 / 4294967296.0));
        if (distance(footW, g.nuke0.xyz) > 1400.0 * g.nuke3.y) { nt.fall = 0.0; nt.sway = 0.0; }
        float ang = nt.fall * 1.5 + nt.sway;
        if (ang > 1e-4) nP = nukeTurn(normalize(plantMatrix(pr)[1]), normalize(mat3(gl_WorldToObjectEXT) * nt.away), ang) * nP;
    }
    vec3 n = normalize(mat3(gl_ObjectToWorldEXT) * nP);
    // Grass and ferns have no bark (bmin.w = 1): pale / dry blades must not be classified as bark.
    // Otherwise: bark is grey-brown (g/r ~ 0.78); every leaf variant has g/r > 1.
    // Rocks, logs and cacti (bmin.w = 2) are solid: never foliage, however green.
    bool solid = imps[vid].bmin.w > 1.5;
    bool foliageOnly = imps[vid].bmin.w > 0.5 && !solid;
    float leafiness = solid ? 0.0 : foliageOnly ? 1.0 : smoothstep(0.85, 1.0, alb.g / max(alb.r, 1e-4));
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

    pl.albedo = alb * treeTint(plantSeed(pr), leafiness);
    pl.albedo = mix(pl.albedo, foliageLook(dryTint(pl.albedo, plantDry(pr)), plantLook(pr), plantSeed(pr)), leafiness);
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
    if (nt.scorch > 0.0) {
        // The flash scorches what faces it: leaves brown, then everything black (char); what
        // faces away is shielded and only singed.
        float ch = nt.scorch * mix(0.3, 1.0, smoothstep(-0.2, 0.6, dot(n, -nt.away)));
        vec3 burnt = mix(vec3(0.075, 0.046, 0.022), vec3(0.014, 0.013, 0.012), smoothstep(0.35, 0.95, ch));
        pl.albedo = mix(pl.albedo, burnt, min(ch * 1.3, 1.0));
        leafiness *= 1.0 - min(ch * 1.3, 1.0);
    }
    if (nt.strip > 0.0) {
        // what the wind has left of a crown is wood: twigs and torn branches
        pl.albedo = mix(pl.albedo, vec3(0.13, 0.10, 0.075) * (0.6 + 2.5 * dot(alb, vec3(0.33))), leafiness * nt.strip);
        leafiness *= 1.0 - nt.strip;
    }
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
