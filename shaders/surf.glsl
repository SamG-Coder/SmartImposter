// Distances in the coastal field are negative offshore. Use the same
// travelling phase for foam offshore and for run-up over exposed sand.
float surfEnergy() {
    float waves = g.ocean1.w > 0.5 ? smoothstep(0.10, 1.35, g.ocean0.z) : 0.0;
    return waves * (1.0 - 0.8 * g.micro.w);
}

float surfPhase(vec2 q, float sd, float energy, float time) {
    // Two oblique, unequal sets. The spacing decreases into the shallows.
    float bend = (vnoise(q * 0.038) - 0.5) * 2.1 + (vnoise(q * 0.13) - 0.5) * 0.55;
    float travel = sd * (0.55 + 0.22 * exp(-abs(sd) * 0.19)) / (0.68 + 0.66 * energy);
    return travel - time * 1.24 + bend + 0.53 * sin(time * 0.43 + dot(q, vec2(0.067, -0.021)));
}

float surfRunup(vec2 q, float energy, float time) {
    float p = surfPhase(q, 0.0, energy, time);
    return (0.18 + 1.22 * energy) * (0.5 + 0.5 * cos(p)) * (0.80 + 0.20 * cos(p * 0.43));
}

float surfFoam(vec2 q, float sd, float depth, float footprint, float time, bool sea) {
    if (sd < -30.0 || footprint >= 1.6) return 0.0;
    float energy = sea ? surfEnergy() : 0.0;
    float phase = surfPhase(q, sd, energy, time);
    float height = 0.16 + 1.45 * energy;
    float shoal = smoothstep(0.0, 0.3, depth) * (1.0 - smoothstep(height, 2.9 * height, depth));
    // A short bright crest and the aerated water left behind it.
    float crest = smoothstep(0.48, 0.99, cos(phase));
    float trail = smoothstep(-0.65, 0.96, cos(phase + 0.98));
    float breaker = shoal * energy * (0.66 * crest + 0.34 * trail);
    float lip = 1.0 - smoothstep(0.03, 0.35 + 1.35 * energy, -sd);
    float wash = lip * (sea ? 0.18 + 0.65 * energy : 0.12) * (0.55 + 0.45 * cos(phase));
    float lace = vnoise(q * 1.2 + vec2(0.21, -0.12) * time);
    if (footprint < 0.2) {
        float fine = vnoise(q * 7.6 + vec2(-0.38, 0.53) * time);
        lace += (fine - 0.5) * 0.58 * (1.0 - smoothstep(0.025, 0.20, footprint));
    }
    float patches = smoothstep(0.23, 0.71, lace);
    patches = mix(patches, 0.53, smoothstep(0.16, 0.87, footprint));
    return clamp((wash + breaker) * patches, 0.0, 1.0) * (1.0 - smoothstep(0.52, 1.6, footprint));
}
