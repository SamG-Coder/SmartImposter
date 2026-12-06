// The wind on what grows: how hard it blows at a place, how a plant leans and sways in it, how its
// boughs move. Everything here is a function of place and time alone (nothing is kept from frame
// to frame), and the same in every shader and in wind.comp, which moves the mesh parts of the
// near trees: a plant's impostor and its mesh lean alike, and its shadow goes with it.
//
// - The mean wind (g.wind: main.rs, from the climate of the place and the weather) blows in
//   gusts: patches some 60 m and 16 m across where it is half or twice as strong, travelling
//   downwind at the wind's own speed (g.windB.xy: how far they have come). They are what one sees
//   run over a field of grass or through a forest's crowns.
// - A plant leans downwind by the drag on it, which goes with the square of the wind: a tall
//   tree a fraction of a degree in a fresh breeze and little over one in a gale, a sapling
//   more, grass most (some 5 degrees in a breeze, 9 at most). And it swings a little about that
//   lean at its own pace, a 25 m tree once in three or four seconds, grass and shrubs about once
//   a second, each plant out of step with its neighbours. (It was twice this, and grass shook
//   three times a second at its full lean in an ordinary breeze: far more than plants move.)
// - A tree's boughs move on their own besides (windWarp): a hand's breadth in a breeze, a
//   forearm's length in a gale, more the higher and the further from the trunk, in waves a few
//   metres long that pass through the crown.
// Needs the Globals `g` and shared.glsl.
#ifndef WIND_GLSL
#define WIND_GLSL

// Value noise that repeats every `per` cells (a power of two): the ground's coordinates wrap
// every 1024 m (g.weatherB), and what is drawn with them must not jump there.
float wnoise(vec2 x, int per) {
    ivec2 i = ivec2(floor(x));
    vec2 f = x - vec2(i);
    vec2 u = f * f * (3.0 - 2.0 * f);
    #define WV(O) (float(hash2(uvec2((i + O) & (per - 1))) & 0xFFFFu) / 65535.0)
    float a = WV(ivec2(0, 0)), b = WV(ivec2(1, 0)), c = WV(ivec2(0, 1)), d = WV(ivec2(1, 1));
    #undef WV
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
// A point of the camera frame on the ground: metres east and north, fixed to the ground.
vec2 groundQ(vec3 p) { return g.planet.w > 0.5 ? g.weatherB.xy + vec2(p.x, -p.z) : p.xz; }
// A level direction of the camera frame as (east, north), and back.
vec2 toGround(vec3 v) { return g.planet.w > 0.5 ? vec2(v.x, -v.z) : v.xz; }
vec3 fromGround(vec2 v) { return g.planet.w > 0.5 ? vec3(v.x, 0.0, -v.y) : vec3(v.x, 0.0, v.y); }

bool windOn() { return g.wind.w * g.weather.w > 0.05; }
// (SI_WIND_DBG, for measuring: 1 no boughs' own motion, 2 no lean, 4 no motion told to the denoiser)
uint windDbg() { return uint(g.windB.w); }
// The foliage colour switches of a view (--view-opts colour=N, main.rs; the debug word's bits
// from 8 up): 1 the greens' hue pull (looks 1, 2, 3, 11, and their bark) off, 2 every look off,
// 4 the dryness tint off, 8 the tree-to-tree tint off, 16 globe.rchit's far crown tints off,
// 32 impostor leaves by the colour guess alone, 64 by the baked leaf share alone (impostor.rchit).
uint colourDbg() { return uint(g.windB.w) >> 8u; }
// (a look as the switches leave it: 0 where it is switched off)
uint lookOn(uint look) { uint c = colourDbg(); return ((c & 2u) != 0u || ((c & 1u) != 0u && (look == 1u || look == 2u || look == 3u || look == 11u))) ? 0u : look; }
float dryOn(float dry) { return (colourDbg() & 4u) != 0u ? 0.0 : dry; }
vec3 tintOn(vec3 t) { return (colourDbg() & 8u) != 0u ? vec3(1.0) : t; }

// Where a tree's boughs are asked how far they have moved: where the ray o + d t (the plant's
// space) passes nearest the plant's upright axis through c. The same for the ray that finds the
// crown (impostor.rint) and for the hit that tells the denoiser how it has moved
// (impostor.rchit): a point both know before anything is marched.
vec3 windAim(vec3 o, vec3 d, vec3 c) {
    float dd = dot(d.xz, d.xz);
    float t = dd > 1e-8 ? -dot(o.xz - c.xz, d.xz) / dd : (c.y - o.y) / d.y;
    return o + d * t;
}

// The wind's speed at q (m east, north), m/s: the mean and its gusts. `run`: how far the gusts
// have travelled (g.windB.xy now).
float windSpeedAt(vec2 q, vec2 run) {
    vec2 a = q - run;
    float n = 0.6 * wnoise(a / 64.0, 16) + 0.4 * wnoise(a / 16.0 + 5.5, 64);
    return g.wind.w * g.weather.w * max(1.0 + g.weather.y * 2.4 * (n - 0.5), 0.1);
}
float windSpeed(vec2 q) { return windSpeedAt(q, g.windB.xy); }
// The frame before (g.weatherB.z: its length): where the gusts were and what the sway's clock
// showed. What moves in the wind tells the denoiser where it was (the hit shaders' pl.motion).
vec2 windRunPrev() { return g.windB.xy - toGround(g.wind.xyz) * (g.wind.w * g.weatherB.z); }
float windClockPrev() { return g.windB.z - g.weatherB.z; }

// The most a plant of height `hgt` (m) leans (its bounding box is padded by this: renderer.rs
// wind_pad).
float windLeanMax(float hgt) { return max(0.05, min(0.35, 0.22 / hgt)); }

// The lean of a plant of height `hgt` (m) in wind U (m/s): the level shift per metre of height,
// as (east, north). `seed`: the plant's own.
vec2 windLeanAt(float U, uint seed, float hgt, float t) {
    uint h = pcg(seed);
    float r0 = float(h & 255u) / 255.0, r1 = float((h >> 8) & 255u) / 255.0, r2 = float((h >> 16) & 255u) / 255.0;
    // (drag against stiffness: a trunk's goes with the cube of its thickness)
    float stiff = clamp(36.0 / (hgt * hgt), 1.0, 16.0);
    float th = min(0.00016 * stiff * U * U, 0.45 * windLeanMax(hgt));
    if ((windDbg() & 2u) != 0u) th = 0.0;
    // (its own pace, in whole turns of the 1024 s the sway's clock wraps at)
    float f = clamp(1.4 * inversesqrt(max(hgt, 0.3)), 0.2, 1.4) * (0.85 + 0.3 * r0);
    f = floor(f * 1024.0 + 0.5) / 1024.0;
    float f2 = floor(f * 0.77 * 1024.0 + 0.5) / 1024.0;
    vec2 dir = toGround(g.wind.xyz);
    return dir * (th * (1.0 + 0.25 * sin(6.2831853 * (f * t + r1)))) + vec2(-dir.y, dir.x) * (th * 0.15 * sin(6.2831853 * (f2 * t + r2)));
}

vec2 windLean(float U, uint seed, float hgt) { return windLeanAt(U, seed, hgt, g.windB.z); }

// A sward: the lawn's blades, a square of them an instance (renderer.rs place_grass). No plant
// of its own pace: the blades lie over with the gusts that pass and shiver as they do, the
// shiver running on from square to square.
vec2 windLeanSward(vec2 q, float U) {
    float th = min(0.0035 * U * U, 0.2);
    const float F = 1126.0 / 1024.0; // 1.1 Hz, whole turns in 1024 s
    return toGround(g.wind.xyz) * (th * (1.0 + 0.2 * sin(6.2831853 * (F * g.windB.z + 3.0 * wnoise(q / 4.0, 256)))));
}

// How far the bough at x (the plant's own space, m, its foot at the origin) is from its place of
// rest (m, the plant's axes). Nothing for what is lower than a tree, nor for the trunk.
vec3 windWarpAt(vec3 x, float U, uint seed, float hgt, float t) {
    if (hgt < 3.0 || (windDbg() & 1u) != 0u) return vec3(0.0);
    float A = min(0.008 * U, 0.2) * clamp(x.y / hgt, 0.0, 1.0) * smoothstep(0.3, 1.5, length(x.xz));
    if (A <= 0.0) return vec3(0.0);
    float s = float(seed & 1023u);
    // (0.70, 0.89 and 0.54 Hz: whole turns in 1024 s)
    const vec3 W = 6.2831853 * vec3(717.0, 911.0, 553.0) / 1024.0;
    vec3 ph = vec3(dot(x, vec3(1.7, 1.1, -1.3)) + s, dot(x, vec3(-1.2, 1.9, 1.5)) + 1.7 * s, dot(x, vec3(1.4, -0.8, 1.9)) + 0.3 * s);
    vec3 w = sin(W * t + ph);
    return A * vec3(w.x, 0.5 * w.z, w.y);
}
vec3 windWarp(vec3 x, float U, uint seed, float hgt) { return windWarpAt(x, U, seed, hgt, g.windB.z); }

#endif
