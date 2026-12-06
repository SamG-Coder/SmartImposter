// Profiling counters (SI_PROF_CLOCK=1): the PROF variants of the ray tracing shaders (build.rs
// *_prof.spv) add up the SM clock spent in each part of the frame and how often each hit shader
// runs. Off by default: the shaders the renderer normally loads are compiled without PROF and
// are byte for byte what they were (the impostor bake key reads them).
#ifndef PROF_GLSL
#define PROF_GLSL
#ifdef PROF
#extension GL_EXT_shader_realtime_clock : require
#extension GL_EXT_shader_atomic_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_subgroup_extended_types_int64 : require

layout(set = 0, binding = 40, std430) buffer ProfBuf { uint64_t profC[]; };
// renderer.rs PROF_SLOTS / PROF_COPIES: the counters, each spread over copies (fewer atomics on
// one address)
const uint PROF_SLOTS = 48u;
const uint PROF_COPIES = 64u;

// raygen sections (clock cycles summed over threads)
const uint P_RGEN = 0u, P_PRIMARY = 1u, P_REORDER = 2u, P_EXEC = 3u, P_SUNSH = 4u, P_AO = 5u, P_OTHERSH = 6u,
           P_REFL = 7u, P_CLOUDVIEW = 8u, P_SKYLIGHT = 9u, P_CLOUDSH = 10u, P_CLOUDREFL = 11u, P_RAIN = 12u,
           P_PIXELS = 13u, P_SKYPIX = 14u, P_SECONDARY = 15u;
// hit shaders: time, invocations (and, for the intersection and any-hit, on shadow-type rays)
const uint P_RINT_T = 16u, P_RINT_N = 17u, P_RINTS_T = 18u, P_RINTS_N = 19u, P_RINT_HIT = 20u,
           P_AHIT_T = 21u, P_AHIT_N = 22u, P_AHITS_T = 23u, P_AHITS_N = 24u, P_AHIT_IGN = 25u,
           P_TRICH_T = 26u, P_TRICH_N = 27u, P_GLOBECH_T = 28u, P_GLOBECH_N = 29u, P_IMPCH_T = 30u, P_IMPCH_N = 31u,
           P_MISS_N = 32u, P_RINT_EARLY = 33u, P_RINTS_HIT = 34u, P_AHIT_GRASS = 35u, P_AHIT_ALPHA = 36u, P_AHIT_BAND = 37u;
// where impostor.rint leaves early: the mesh draws the plant, a road, the mesh wins the dissolve,
// the draw distance, the distance thinning, the ray misses the plant's own box
const uint P_RE_MESH = 38u, P_RE_ROAD = 39u, P_RE_FADE = 40u, P_RE_CULL = 41u, P_RE_THIN = 42u, P_RE_BOX = 43u;

void profAdd(uint slot, uint64_t v) {
    uint64_t s = subgroupAdd(v);
    if (subgroupElect()) {
        uint copy = (gl_LaunchIDEXT.x / 16u + (gl_LaunchIDEXT.y / 4u) * 7u) % PROF_COPIES;
        atomicAdd(profC[copy * PROF_SLOTS + slot], s);
    }
}
// (the device's clock, ns: Shader Execution Reordering moves a thread to another SM, whose own
// clock reads differently)
uint64_t profNow() { return clockRealtimeEXT(); }
// (no subgroup operation: in the any-hit shader one lost the device)
void profAddDirect(uint slot, uint64_t v) {
    uint copy = (gl_LaunchIDEXT.x * 7u + gl_LaunchIDEXT.y * 13u) % PROF_COPIES;
    atomicAdd(profC[copy * PROF_SLOTS + slot], v);
}
#define PROF_BEGIN(name) uint64_t name = profNow();
#define PROF_END(slot, name) profAdd(slot, profNow() - name);
#else
#define PROF_BEGIN(name)
#define PROF_END(slot, name)
#endif
#endif
