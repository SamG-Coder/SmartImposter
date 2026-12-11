// Hex-tile stochastic texturing (Mikkelsen 2022, "Practical Real-Time Hex-Tiling"): the plane is
// split into hexagons; each texture lookup blends 3 samples, one per surrounding hex vertex, each
// with its own random rotation and offset. Removes visible repetition without a second texture.
struct HexTile {
    vec2 uv[3];
    mat2 rot[3]; // texture-space -> world-tangent rotation for normal maps (transpose of the uv rotation)
    vec3 w;      // barycentric weights within the hex triangle
};

HexTile hexTile(vec2 uv) {
    HexTile h;
    vec2 st = uv * 1.6; // hex cells a bit smaller than one texture repeat
    vec2 sk = vec2(st.x, -0.57735027 * st.x + 1.15470054 * st.y);
    vec2 base = floor(sk);
    vec3 t = vec3(fract(sk), 0.0);
    t.z = 1.0 - t.x - t.y;
    float s = step(0.0, -t.z), s2 = 2.0 * s - 1.0;
    h.w = vec3(-t.z * s2, s - t.y * s2, s - t.x * s2);
    vec2 v[3] = vec2[3](base + vec2(s, s), base + vec2(s, 1.0 - s), base + vec2(1.0 - s, s));
    for (int i = 0; i < 3; ++i) {
        uint r = hash2(uvec2(ivec2(v[i]) + 32768));
        float ang = float(r & 0xFFFFu) * (6.2831853 / 65536.0);
        vec2 off = vec2(float((r >> 16) & 0xFFu), float(r >> 24)) / 256.0;
        float c = cos(ang), sn = sin(ang);
        mat2 R = mat2(c, sn, -sn, c);
        h.uv[i] = R * uv + off * 7.0;
        h.rot[i] = transpose(R);
    }
    return h;
}

// Use the same local frame and the same weights for colour, normal and AO.
// At grazing angles the larger footprint naturally washes out the sharp blend.
vec3 sampleGroundScan(int layer, HexTile hx, float lod, float footprint, out vec2 nxy, out float occ) {
    int tex = 3 * layer;
    vec3 albedo[3];
    vec3 lum;
    for (int i = 0; i < 3; ++i) {
        albedo[i] = textureLod(groundTex[tex], hx.uv[i], lod).rgb;
        lum[i] = dot(albedo[i], vec3(0.3, 0.5, 0.2));
    }
    vec3 sharp = hx.w * hx.w * hx.w * (0.35 + lum);
    sharp *= sharp;
    vec3 weights = mix(sharp / max(dot(sharp, vec3(1.0)), 1e-6), hx.w, smoothstep(0.04, 0.65, footprint));
    // Skip negligible lobes without dimming the normal or leaving AO seams.
    weights *= step(vec3(0.01), weights);
    weights /= dot(weights, vec3(1.0));
    occ = 0.0;
    nxy = vec2(0.0);
    for (int i = 0; i < 3; ++i) {
        if (weights[i] == 0.0) continue;
        vec2 nt = textureLod(groundTex[tex + 1], hx.uv[i], lod).rg * 2.0 - 1.0;
        nxy += (hx.rot[i] * nt) * weights[i];
        occ += textureLod(groundTex[tex + 2], hx.uv[i], lod).r * weights[i];
    }
    return albedo[0] * weights.x + albedo[1] * weights.y + albedo[2] * weights.z;
}

// Filter each octave once its features become smaller than a pixel. Preserve
// the average when discarding a band so distant land does not change tone.
float terrainNoise(vec2 p, int octaves, float span) {
    if (span >= 1.0) return 0.5;
    float sum = 0.0, amp = 0.5;
    for (int i = 0; i < octaves && span < 1.0; ++i) {
        sum += amp * (vnoise(p) - 0.5) * (1.0 - smoothstep(0.32, 1.0, span));
        p = mat2(0.8, 0.6, -0.6, 0.8) * p * 2.03 + vec2(7.3, 1.9);
        span *= 2.03;
        amp *= 0.5;
    }
    return 0.5 + sum / (1.0 - exp2(-float(octaves)));
}
