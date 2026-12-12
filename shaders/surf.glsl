// The camera survey represents a local reef or sheltered bay. Applying
// it to a whole hemisphere turns every shelf into the same shallow lagoon.
float localWater(float t) { return 1.0 - smoothstep(850.0, 4500.0, t); }
float localReef(float t) { return g.micro.w * localWater(t); }

float surfEnergy(float t) {
    if (g.ocean1.w < 0.5) return 0.0;
    float swell = smoothstep(0.10, 1.35, g.ocean0.z);
    float wind = smoothstep(0.7, 12.0, g.ocean0.x);
    return (0.36 * swell + 0.64 * wind) * (1.0 - 0.8 * localReef(t));
}

// The upper 12 bits of a sea hit encode an angle, reserving zero for
// open water. Avoid expanding the ray payload for every other surface.
uint packShore(vec2 n) {
    float a = atan(n.y, n.x) / (2.0 * PI) + 0.5;
    return (1u + uint(round(a * 4094.0))) << 20u;
}

vec2 shoreNormal(uint flags) {
    uint code = flags >> 20u;
    if (code == 0u) return vec2(0.0);
    float a = (float(code - 1u) / 4094.0 - 0.5) * (2.0 * PI);
    return vec2(cos(a), sin(a));
}

// Signed shore distance increases towards land. Wave fronts slow down
// and bunch up in the shallows, with unequal sets rolling in obliquely.
float surfPhase(vec2 q, float sd, float energy, float time) {
    float bend = (vnoise(q * 0.038) - 0.5) * 2.1 + (vnoise(q * 0.13) - 0.5) * 0.55;
    float travel = sd * (0.55 + 0.22 * exp(-abs(sd) * 0.19)) / (0.68 + 0.66 * energy);
    return travel - time * 1.24 + bend + 0.53 * sin(time * 0.43 + dot(q, vec2(0.067, -0.021)));
}

float surfRunup(vec2 q, float energy, float time) {
    float p = surfPhase(q, 0.0, energy, time);
    float tongues = 0.8 + 0.4 * vnoise(q * 0.54 + time * 0.11);
    return (0.13 + 1.42 * energy) * (0.5 + 0.5 * cos(p)) * tongues * (0.80 + 0.20 * cos(p * 0.43));
}

// Breaker phase gradient, phase at the bed and amplitude. The ray
// marcher and the surface normal use the same steep-fronted profile.
vec4 shoreWave(vec2 q, vec2 land, float sd, float depth, float energy, float time) {
    if (sd < -34.0 || depth >= 5.0 || dot(land, land) < 0.5) return vec4(0.0);
    float group = 0.71 + 0.29 * sin(dot(q, vec2(0.13, 0.18)) - time * 0.54);
    float amp = min(depth * 0.35, 0.052 + 0.52 * energy) * group;
    amp *= (1.0 - smoothstep(1.7, 5.0, depth)) * (1.0 - smoothstep(18.0, 34.0, -sd));
    float k = (0.55 + 0.22 * exp(sd * 0.19) * (1.0 + sd * 0.19)) / (0.68 + 0.66 * energy);
    return vec4(land * k, surfPhase(q, sd, energy, time), amp);
}

float breakerHeight(float phase) {
    float c = cos(phase);
    return c * (0.85 + 0.32 * c) - 0.16 - 0.15 * sin(phase) * (1.0 - c);
}

float breakerSlope(float phase) {
    float c = cos(phase), s = sin(phase);
    return -s * (0.85 + 0.64 * c) - 0.15 * (c * (1.0 - c) + s * s);
}

float surfFoam(vec2 q, vec2 land, float sd, float depth, float footprint, float time, float energy, float phase) {
    if (sd < -32.0 || footprint >= 1.6) return 0.0;
    float height = 0.16 + 1.45 * energy;
    float shoal = smoothstep(0.05, 0.42, depth) * (1.0 - smoothstep(height, 2.5 * height, depth));
    float crest = smoothstep(0.63, 0.98, cos(phase - 0.22));
    float trail = smoothstep(-0.6, 0.99, cos(phase + 1.14));
    float breaker = shoal * energy * (0.83 * crest + 0.26 * trail);
    float lip = 1.0 - smoothstep(0.02, 0.32 + 1.65 * energy, -sd);
    float wash = lip * (0.12 + 0.61 * energy) * (0.53 + 0.47 * cos(phase));
    // Advection follows the local beach slope. Fine holes survive near
    // the eye, then merge to their mean instead of sparkling offshore.
    vec2 flow = q - land * (0.48 * time + 0.28 * sin(phase));
    float lace = vnoise(flow * 1.5) * 0.6 + vnoise(flow * 3.7 + 0.16 * time) * 0.4;
    if (footprint < 0.18) {
        float fine = vnoise(flow * 12.0 - 0.32 * time);
        lace += (fine - 0.5) * 0.65 * (1.0 - smoothstep(0.018, 0.18, footprint));
    }
    float patches = smoothstep(0.36, 0.67, lace);
    patches = mix(patches, 0.46, smoothstep(0.15, 0.8, footprint));
    return (wash + breaker) * patches * (1.0 - smoothstep(0.52, 1.6, footprint));
}
