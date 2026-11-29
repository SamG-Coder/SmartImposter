// The blast and the flash of a nuclear burst (`--nuke`, src/globe/nuke.rs Model: the same
// numbers), as the plants meet them. Needs the Globals `g` and shared.glsl.
//
// The blast is a front that leaves the burst faster than sound and slows to it; behind it the
// air blows outwards for a second or two (500 mph where the front is 20 psi over the air's
// pressure, 160 mph at 5 psi, 70 mph at 2 psi), then back, more gently and for longer. Trees
// answer to that wind and how long it lasts (Glasstone & Dolan 5.149): at a wind of 130-140 mph
// up to 90% of them are blown down and the rest stripped of branches and leaves, at 90-100 mph
// about 30% are down, at 60-80 mph leaves and branches are torn off. They fall away from the
// burst. The flash comes first: what faces it is scorched and chars (dry leaves from 4-6
// cal/cm^2, bark and wood at 10-15), so the forest smokes before the blast reaches it.
#ifndef NUKEBLAST_GLSL
#define NUKEBLAST_GLSL

bool nukeArmed() { return g.nuke1.w > 0.5; }

// Peak overpressure (psi) at a distance (m) from the burst (nuke.rs Model::overpressure).
float nukePsi(float dist) {
    float x = max(dist / 1000.0 / g.nuke3.y, 1e-3);
    return min(3.0 * pow(x, -1.47) * (1.0 + 0.0144 / (x * x)), 3.0e4);
}

// The wind right behind the front (m/s) where its overpressure is `psi`.
float nukeWind(float psi) {
    float x = psi / 14.7;
    return 5.0 * x / 7.0 * 340.0 / sqrt(1.0 + 6.0 * x / 7.0);
}

// When the front reaches a distance from the burst (s after it): nuke.rs Model::arrival, 32
// samples at distances that grow as the square (nukeArr; nuke3.z the last one's, m).
float nukeArrival(float dist) {
    float x = sqrt(clamp(dist / g.nuke3.z, 0.0, 1.0)) * 31.0;
    int i = min(int(x), 30);
    float a = g.nukeArr[i >> 2][i & 3], b = g.nukeArr[(i + 1) >> 2][(i + 1) & 3];
    float t = mix(a, b, x - float(i));
    return dist > g.nuke3.z ? t + (dist - g.nuke3.z) / 340.0 : t;
}

// How long the wind blows outwards there (s): 0.45 W^(1/3) sqrt(scaled km).
float nukeGust(float dist) { return 0.45 * g.nuke3.y * sqrt(max(dist / 1000.0 / g.nuke3.y, 0.02)); }

// The flash's heat on a surface that faces the burst at a distance (cal/cm^2, the whole pulse):
// a third of the yield, spread over the sphere, through air that passes ~75% of it per 10 km.
float nukeHeat(float dist) {
    float joules = 0.35 * g.nuke3.w * 4.184e12 * exp(-dist / 35000.0) / (12.566 * dist * dist);
    return joules / 41840.0;
}

// What the burst has done to a plant by now. `base`: where it stands (the camera's frame),
// `r`: a random number of the plant in [0, 1).
//   fall: 0 standing .. 1 down (it turns about its foot by fall * 86 degrees, away from the burst)
//   away: the direction it falls in (unit, horizontal)
//   strip: 0..1 of its leaves torn off
//   scorch: 0..1 of what faces the burst charred
struct NukeTree { float fall; vec3 away; float strip; float scorch; float sway; };
NukeTree nukeTree(vec3 base, float r) {
    NukeTree o = NukeTree(0.0, vec3(1.0, 0.0, 0.0), 0.0, 0.0, 0.0);
    if (!nukeArmed() || g.nuke0.w <= 0.0) return o;
    vec3 up = normalize(g.nuke0.xyz - g.planet.xyz);
    vec3 rel = base - g.nuke0.xyz;
    vec3 flat_ = rel - up * dot(rel, up);
    float ground = length(flat_);
    float dist = length(vec2(ground, g.nuke1.z));
    o.away = ground > 1.0 ? flat_ / ground : vec3(1.0, 0.0, 0.0);
    float t = g.nuke0.w;
    // the flash: all of it is out by ten times the second peak (nuke3.x); 80% by then
    float heat = nukeHeat(dist) * smoothstep(0.0, 10.0 * g.nuke3.x, t);
    o.scorch = smoothstep(3.0, 14.0, heat);
    float since = t - nukeArrival(dist);
    if (since <= 0.0) return o;
    float wind = nukeWind(nukePsi(dist));
    float gust = nukeGust(dist);
    // (which trees go: each has its own strength; under the burst the blast comes from above
    // and drives the trees into the ground instead of pushing them over: they stand, stripped)
    float strength = 33.0 + 30.0 * r;
    float side = smoothstep(0.25, 1.1, ground / max(g.nuke1.z, 1.0));
    float goes = step(strength, wind * mix(0.55, 1.0, side));
    // (it goes over while the gust lasts, quickly where the wind is far beyond its strength)
    float rate = clamp((wind - strength) / 25.0, 0.25, 3.0);
    o.fall = goes * smoothstep(0.0, 1.0, since * rate / max(gust, 0.3));
    o.strip = smoothstep(22.0, 62.0, wind) * smoothstep(0.0, 0.6 * gust, since);
    // (what stands whips in the gust and the back-draught after it)
    float x = since / gust;
    o.sway = (1.0 - goes) * clamp(wind / 60.0, 0.0, 1.0) * (1.0 - x) * exp(-x) * 0.35;
    return o;
}

// The turn of a plant about its foot for nukeTree's `fall` and `sway` (object space: `upO` its
// up, `awayO` the direction away from the burst): v' = R v.
mat3 nukeTurn(vec3 upO, vec3 awayO, float angle) {
    vec3 a = normalize(cross(upO, awayO) + vec3(1e-6, 0.0, 0.0));
    float c = cos(angle), s = sin(angle), ic = 1.0 - c;
    return mat3(c + a.x * a.x * ic, a.y * a.x * ic + a.z * s, a.z * a.x * ic - a.y * s,
                a.x * a.y * ic - a.z * s, c + a.y * a.y * ic, a.z * a.y * ic + a.x * s,
                a.x * a.z * ic + a.y * s, a.y * a.z * ic - a.x * s, c + a.z * a.z * ic);
}

// ---- the flash as a light (nuke.rs Model::power, peak_watts)
// Its power now as a share of the second peak's: the first pulse (the glowing shock front, a
// few milliseconds), the minimum, the second pulse (99% of the light).
float nukePower(float t) {
    if (t <= 0.0) return 0.0;
    float x = t / g.nuke3.x;
    float second = 2.0 * x * x / (1.0 + x * x * x * x);
    float t1 = 0.1 * 0.0025 * sqrt(g.nuke3.w);
    float first = 0.8 * (t / t1) * exp(1.0 - t / t1);
    // (the fireball stops being a light once it has cooled out of the visible, ~ten peaks on)
    return max(first, second) * (1.0 - smoothstep(8.0, 14.0, x));
}

// The fireball's light on a point at a distance (m), as the sun's is 4.6: its radiant power
// (3.18 W^0.56 kt/s at the peak) over the sphere, against the sun's 1361 W/m^2; its colour that
// of the temperature it shows (white-hot at the peak, yellow, then orange as it fades).
vec3 nukeLightAt(float dist) {
    float p = nukePower(g.nuke0.w);
    if (p < 2e-4) return vec3(0.0);
    float watts = 3.18 * pow(g.nuke3.w, 0.56) * 4.184e12 * p;
    float irr = watts * exp(-dist / 35000.0) / (12.566 * dist * dist);
    float T = max(g.nuke2.w, 2500.0);
    vec3 c = exp(-vec3(23590.0, 26160.0, 31280.0) * (1.0 / T - 1.0 / 5800.0));
    return 4.6 * irr / 1361.0 * c / max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
}

// Where the fireball is (the camera's frame).
vec3 nukeBurst() { return g.nuke0.xyz + normalize(g.nuke0.xyz - g.planet.xyz) * g.nuke1.z; }

// The air lit by the fireball along org + dir * [0, tmax]: the glare round it. Each stretch of
// air scatters a share (`beta` per metre) of the light that reaches it, which falls as the
// square of its distance from the fireball: along a straight ray that sums to (angle the
// fireball sees the ray's stretch under) / (how far the ray passes from it).
vec3 nukeGlare(vec3 org, vec3 dir, float tmax) {
    if (!nukeArmed()) return vec3(0.0);
    vec3 unit = nukeLightAt(1.0); // (at one metre, no air between: per distance squared below)
    if (unit == vec3(0.0)) return vec3(0.0);
    vec3 w = nukeBurst() - org;
    float along = dot(w, dir);
    float h = max(sqrt(max(dot(w, w) - along * along, 0.0)), g.nuke2.z + 20.0);
    float ang = atan((min(tmax, 6.0e4) - along) / h) + atan(along / h);
    const float beta = 2.2e-5;
    return unit * exp(-length(w) / 35000.0) * beta * ang / h * (1.0 / 12.566);
}

#endif
