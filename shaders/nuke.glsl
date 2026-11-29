// A nuclear burst on the globe (`--nuke`, src/globe/nuke.rs): its cloud as a lit volume. The
// cloud's air is simulated on the GPU with CUDA (src/globe/nuke_sim.rs: a three-dimensional
// large-eddy simulation on a box over ground zero); its state is the volume read here, 8 bits
// each, square-root coded: r the fireball's residue (0..1), g dust (0..8 g/m^3), b cloud water
// (0..4 g/m^3), a temperature (250..4250 K). Needs atmosphere.glsl, clouds.glsl and the Globals.
//
// The solver resolves the cloud's shape and its large eddies; what is smaller than its cells
// (tens of metres to ~100 m) is put back here as billows of the engine's own cloud noise, cut
// into the solver's surfaces: a turbulent cloud is lumps on lumps down to metres.
#ifndef NUKE_GLSL
#define NUKE_GLSL

layout(set = 0, binding = 40) uniform sampler3D nukeTex;
layout(set = 0, binding = 41) uniform sampler3D nukeLight; // exp(-tau / 4): towards the sun, above, below

bool nukeOn() { return g.nuke1.w > 0.5; }

// The solver's axes in the camera's frame: east, north, up at ground zero.
mat3 nukeAxes() {
    vec3 up = normalize(g.nuke0.xyz - g.planet.xyz);
    vec3 east = normalize(cross(g.earthZ.xyz, up));
    return mat3(east, cross(up, east), up);
}

// A cell of the solver's grid (m).
float nukeCell() { return 2.0 * g.nuke1.x / float(textureSize(nukeTex, 0).x); }

// The solver's state at a point of its box (metres east, north, up from ground zero): residue,
// dust (kg/m^3), cloud water (kg/m^3), temperature (K).
vec4 nukeState(vec3 q) {
    vec3 uvw = vec3(q.xy / (2.0 * g.nuke1.x) + 0.5, q.z / g.nuke1.y);
    if (any(lessThanEqual(uvw, vec3(0.0))) || any(greaterThanEqual(uvw, vec3(1.0)))) return vec4(0.0, 0.0, 0.0, 288.0);
    vec3 n = vec3(textureSize(nukeTex, 0));
    vec4 s = textureLod(nukeTex, clamp(uvw, 0.5 / n, 1.0 - 0.5 / n), 0.0);
    s *= s;
    return vec4(s.r, s.g * 8e-3, s.b * 4e-3, 250.0 + s.a * 4000.0);
}

// Extinction (1/m): cloud water as a cloud's droplets (0.15 per g/m^3), dust as 20 micron
// grains (0.03 per g/m^3), the fireball's residue (the vaporised matter condensed to smoke).
const float NUKE_KS = 0.25, NUKE_KD = 30.0, NUKE_KW = 150.0;
// (the residue is smoke only once the gas has cooled enough for its vapours to condense, below
// ~2000 K: hotter, the fireball is clear glowing gas, and its glow is seen, not a skin of smoke)
float nukeExt(vec4 s) { return NUKE_KS * s.x * (1.0 - smoothstep(1500.0, 2400.0, s.a)) + NUKE_KD * s.y + NUKE_KW * s.z; }

// What is in the air at q, and its extinction (`ext`). `fine`: with the billows below the
// solver's cells (the view; the light's path does without them).
vec4 nukeAt(vec3 q, float h, bool fine, out float ext) {
    vec3 qs = q;
    if (fine) {
        // (the surfaces the solver leaves are as smooth as its cells are large: bent by lumps
        // of three to four cells)
        vec3 wv = textureLod(cloudShape, q / (h * 34.0) + 0.37, 0.0).gba - 0.5;
        qs += wv * h * 3.0;
    }
    // The fireball itself, through its luminous seconds (nuke.rs Model::fireball: its radius and
    // the temperature it shows): glowing gas, mottled, not a smooth ball.
    if (g.nuke2.z > 0.0) {
        float d = length(qs - vec3(0.0, 0.0, g.nuke1.z)) / g.nuke2.z;
        if (d < 1.0) {
            ext = 0.05;
            float mott = fine ? textureLod(cloudDetail, q / (g.nuke2.z * 0.9) + 0.13, 0.0).r : 0.5;
            return vec4(1.0, 0.0, 0.0, g.nuke2.w * (0.86 + 0.28 * mott) * (1.0 - 0.25 * smoothstep(0.7, 1.0, d)));
        }
    }
    vec4 s = nukeState(qs);
    ext = nukeExt(s);
    if (!fine || ext <= 0.0) return s;
    // billows: Worley noise at ~3 cells, ~1 cell and a third of a cell, cut out of the cloud
    // where it is thin (its edges), not out of its core
    float lod = max(log2(cFoot / (h * 0.25)), 0.0);
    vec3 d1 = textureLod(cloudDetail, q / (h * 13.0), lod - 2.0).rgb;
    vec3 d2 = textureLod(cloudDetail, q / (h * 4.1) + 0.21, lod).rgb;
    float bil = 1.0 - (0.5 * (d1.r * 0.625 + d1.g * 0.25 + d1.b * 0.125) + 0.5 * (d2.r * 0.625 + d2.g * 0.25 + d2.b * 0.125));
    float x = 1.0 - exp(-ext * h * 1.2);
    float cut = bil * 0.72;
    float xe = clamp((x - cut) / (1.0 - cut), 0.0, 1.0);
    float k = xe / max(x, 1e-4);
    ext *= k;
    return vec4(s.xyz * k, s.a);
}

// The glow of gas at T kelvin: a black body's, as radiance in the renderer's units (the sun's
// disc, 5800 K, is 9200), red at 1000 K, orange at 2000, yellow-white from 3500.
// What the eye sees of it falls far faster with temperature than its heat does (Wien's law, per
// colour: red 0.61, green 0.55, blue 0.46 microns): white-hot at 6000 K, yellow at 3500,
// orange at 2500, and by 1700 K a dull red no brighter than a sunlit cloud; below that the
// cloud is seen by the sun's light, not its own.
vec3 nukeGlow(float T) {
    if (T < 1000.0) return vec3(0.0);
    float k = 1.0 / T - 1.0 / 5800.0;
    return 9200.0 * exp(-vec3(23590.0, 26160.0, 31280.0) * k);
}

// The stretch of ro + rd t (the solver's axes) inside the box that holds the cloud (nuke2.xy:
// its top and its reach from the axis, m).
bool nukeSpan(vec3 ro, vec3 rd, float tmax, float h, out float t0, out float t1) {
    float R = min(g.nuke2.y + 6.0 * h, g.nuke1.x), H = min(g.nuke2.x + 6.0 * h, g.nuke1.y);
    vec3 lo = vec3(-R, -R, 0.0), hi = vec3(R, R, H);
    vec3 inv = 1.0 / (rd + vec3(equal(rd, vec3(0.0))) * 1e-9);
    vec3 a = (lo - ro) * inv, b = (hi - ro) * inv;
    vec3 mn = min(a, b), mx = max(a, b);
    t0 = max(max(mn.x, mn.y), max(mn.z, 0.0));
    t1 = min(min(mx.x, mx.y), min(mx.z, tmax));
    return t1 > t0;
}

// The depth of cloud between a point of the box and the sun (x), straight above it (y) and
// below it (z): worked out by the solver for every cell (nuke_sim.rs `light`: a sweep through
// the grid on CUDA), read here with one fetch instead of a march per sample.
vec3 nukeDepths(vec3 q) {
    vec3 uvw = vec3(q.xy / (2.0 * g.nuke1.x) + 0.5, q.z / g.nuke1.y);
    vec3 n = vec3(textureSize(nukeLight, 0));
    vec3 v = textureLod(nukeLight, clamp(uvw, 0.5 / n, 1.0 - 0.5 / n), 0.0).rgb;
    return -4.0 * log(max(v, vec3(1.0 / 255.0)));
}

// The cloud's shadow on a point of the land (the sun's light that passes it): the depth of
// cloud from where the point's ray to the sun enters the box.
float nukeShadow(vec3 p, vec3 Lw) {
    if (!nukeOn()) return 1.0;
    mat3 A = nukeAxes();
    vec3 q = (p - g.nuke0.xyz) * A, L = Lw * A;
    float t0, t1, h = nukeCell();
    if (!nukeSpan(q, L, 1e9, h, t0, t1)) return 1.0;
    return exp(-nukeDepths(q + L * (t0 + 0.5 * h)).x);
}

// The cloud along org + dir * [0, tmax]: the light it sends (rgb) and how much of what is
// behind it still shows (a). `jitter` in [0, 1) per pixel and frame.
vec4 nukeMarch(vec3 org, vec3 dir, float tmax, float jitter) {
    mat3 A = nukeAxes();
    vec3 ro = (org - g.nuke0.xyz) * A, rd = dir * A, L = g.sunDir.xyz * A;
    float h = nukeCell(), t0, t1;
    if (!nukeSpan(ro, rd, tmax, h, t0, t1)) return vec4(0.0, 0.0, 0.0, 1.0);
    // the light on the cloud: the sun through the air above it, the sky's dome, and the sunlit
    // land below (albedo ~0.15)
    vec3 xc = g.nuke0.xyz - g.planet.xyz;
    vec3 upc = normalize(xc), xm = xc + upc * (0.5 * g.nuke2.x);
    vec3 sun = vec3(g.sunDir.w) * extinction(lightDepth(xm, g.sunDir.xyz));
    vec3 sky = (0.75 * skyLite(xm, upc, g.sunDir.xyz, g.sunDir.w) + 0.33 * skyLite(xm, normalize(g.sunDir.xyz + upc), g.sunDir.xyz, g.sunDir.w)) * PI;
    vec3 bounce = sun * max(L.z, 0.0) * 0.15;
    // (as the weather's clouds are lit, clouds.glsl: forward-peaked droplets, and the light
    // scattered again and again, each time less directed and less dimmed)
    float mu = dot(rd, L);
    float ph[4] = float[4](mix(hgPhase(mu, 0.8), hgPhase(mu, -0.3), 0.3), mix(hgPhase(mu, 0.5), hgPhase(mu, -0.2), 0.4), mix(hgPhase(mu, 0.25), hgPhase(mu, -0.1), 0.5), 1.0 / (4.0 * PI));
    // steps of about a cell (never fewer than the pixel needs, never more than the frame can pay)
    int N = clamp(int((t1 - t0) / (0.7 * h)), 24, 220);
    float ds = (t1 - t0) / float(N);
    vec3 add = vec3(0.0);
    float T = 1.0;
    for (int i = 0; i < N && T > 0.004; ++i) {
        float t = t0 + (float(i) + jitter) * ds;
        vec3 q = ro + rd * t;
        cFoot = t * cloudPixAngle();
        float ext;
        vec4 s = nukeAt(q, h, true, ext);
        float hot = smoothstep(1300.0, 2600.0, s.a);
        // (glowing gas is seen even where it carries nothing: it is its own light)
        float extE = ext + 0.05 * hot * s.x;
        if (extE < 1e-6) continue;
        float a = 1.0 - exp(-extE * ds);
        vec3 lit = vec3(0.0);
        if (ext > 1e-6) {
            // what scatters there: white water, brown dust, the red-brown of the fireball's
            // residue (nitrogen oxides and metal-oxide smoke)
            float ws = NUKE_KS * s.x * (1.0 - smoothstep(1500.0, 2400.0, s.a));
            vec3 alb = (vec3(0.55, 0.33, 0.2) * ws + vec3(0.46, 0.36, 0.26) * NUKE_KD * s.y + vec3(0.98) * NUKE_KW * s.z) / max(nukeExt(s), 1e-9);
            vec3 depths = nukeDepths(q);
            float tau = depths.x;
            float sunS = 0.0, ka = 1.0, kb = 1.0;
            for (int o = 0; o < 4; ++o) {
                sunS += kb * ph[o] * exp(-ka * tau);
                ka *= 0.3;
                kb *= 0.5;
            }
            // the sky from above and the land from below, each through the cloud between
            float up = depths.y, down = depths.z;
            vec3 amb = sky * (0.25 / PI) * (0.6 * exp(-0.5 * up) + 0.4 * exp(-0.07 * up)) + bounce * (0.25 / PI) * (0.6 * exp(-0.5 * down) + 0.4 * exp(-0.07 * down));
            lit = alb * (sun * sunS * 2.4 + amb * 2.2) * (ext / extE);
        }
        add += T * a * (lit + nukeGlow(s.a) * mix(0.04, 1.0, hot));
        T *= 1.0 - a;
    }
    return vec4(add, T);
}

#endif
