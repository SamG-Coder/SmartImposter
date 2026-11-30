// The ground at an ant's scale (src/globe/micro.rs): what its geometry is made of. A hit's
// colour comes from what it is (the material byte: the engine's material in the low two bits,
// what it is in the next three, a shade above), where on it the hit lies (uv: x across it, y
// along it; a random number of the thing itself is 2 x that number added to uv.x) and where in
// its square (`po`, metres). Needs shared.glsl.
#ifndef MICRO_GLSL
#define MICRO_GLSL

float mhash(vec3 c) {
    ivec3 i = ivec3(floor(c));
    return float(pcg(uint(i.x) * 73856093u ^ pcg(uint(i.y) * 19349663u ^ pcg(uint(i.z) * 83492791u))) & 0xFFFFu) / 65535.0;
}

float mnoise(vec3 p) {
    vec3 i = floor(p), f = p - i;
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(mhash(i), mhash(i + vec3(1, 0, 0)), f.x), mix(mhash(i + vec3(0, 1, 0)), mhash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(mhash(i + vec3(0, 0, 1)), mhash(i + vec3(1, 0, 1)), f.x), mix(mhash(i + vec3(0, 1, 1)), mhash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

// Which way the noise rises at p (per cell of it): added to a normal, it roughens the surface.
vec3 mgrad(vec3 p, float f) {
    float c = mnoise(p * f);
    vec3 e = vec3(0.35 / f, 0.0, 0.0);
    return vec3(mnoise((p + e.xyy) * f) - c, mnoise((p + e.yxy) * f) - c, mnoise((p + e.yyx) * f) - c) / 0.35;
}

// A dead leaf's veins at uv (x across it, y along it): the midrib, the side veins running out
// from it towards the tip, and the net between them. 0..1.
float leafVeins(vec2 uv, float r1) {
    float d = abs(uv.x - 0.5) * 2.0;
    float sv = abs(fract(uv.y * 8.0 - d * 1.4 + r1) - 0.5) * 2.0;
    float mid = 1.0 - smoothstep(0.0, 0.07, d);
    float side = (1.0 - smoothstep(0.0, 0.13, sv)) * (1.0 - 0.6 * d);
    float net = 1.0 - smoothstep(0.0, 0.2, abs(mnoise(vec3(uv.x * 26.0, uv.y * 44.0, r1 * 64.0)) - 0.5) * 2.0);
    return max(mid, max(side * 0.7, net * 0.3));
}

// kind: the square's ground (0 forest floor, 1 grassland, 2 bare). soil: the soil's own surface
// (a grid mesh). Out: the colour; what passes through it (thin things); the engine's material;
// payload flags; and for soil (FLAG_MICRO) `k`, what main.rgen multiplies the colour of the
// globe's ground under it by (the albedo is then only what is shown where that is not looked up).
// `fp`: how wide a pixel is there (m). `dpdu`, `dpdv`: how the hit's place changes with its uv
// (the square's frame). `bump`: what to take from the normal (the square's frame).
void microShade(uint kind, bool soil, vec3 po, vec2 uv, vec3 dpdu, vec3 dpdv, uint mbyte, uint seed, float fp, out vec3 albedo, out vec3 trans, out uint mat, out uint flags, out vec3 k, out vec3 bump) {
    bump = vec3(0.0);
    float rough = 0.0, rf = 3000.0;
    uint what = soil ? 0u : (mbyte >> 2) & 7u;
    float shade = float(mbyte >> 5) / 7.0;
    float rid = floor(uv.x * 0.5);
    uv.x -= 2.0 * rid;
    uint oh = pcg(uint(rid) * 2654435761u + seed * 40503u + what * 977u);
    float r1 = float(oh & 0xFFFFu) / 65535.0, r2 = float(oh >> 16) / 65535.0;
    mat = mbyte & 3u;
    flags = 0u;
    trans = vec3(0.0);
    k = vec3(1.0);
    if (what == 0u) {
        // Soil, and the loose crumbs of it: every crumb a little lighter or darker, redder or
        // greyer than the next. Sand: grain by grain, a dark one and a clear one among them.
        float fine = mnoise(po * 2600.0), mid = mnoise(po * 700.0 + 13.0);
        k = vec3(mix(0.72, 1.22, fine) * mix(0.8, 1.15, mid)) * mix(vec3(1.10, 1.0, 0.86), vec3(0.93, 1.0, 1.08), mnoise(po * 310.0 + 41.0));
        if (kind == 2u) {
            float gr = mhash(po / 0.00085 + 7.0);
            k *= gr < 0.07 ? vec3(0.3) : gr > 0.9 ? vec3(1.35, 1.3, 1.25) : vec3(mix(0.85, 1.12, gr));
        }
        // (a dune's sand: sorted by the wind to grains of one kind and one colour, a dark heavy
        // one and a clear one among them here and there)
        if (kind == 3u) {
            float gr = mhash(po / 0.0008 + 7.0);
            k = vec3(mix(0.93, 1.06, fine)) * (gr < 0.03 ? vec3(0.32) : gr > 0.94 ? vec3(1.22, 1.2, 1.16) : vec3(mix(0.93, 1.06, gr)));
        }
        // (under grass the land's colour is the grass's: the soil itself is browner than that)
        if (kind == 1u) k *= vec3(1.1, 0.84, 0.58);
        if (!soil) k *= mix(0.6, 1.15, r1);
        albedo = (kind == 0u ? vec3(0.045, 0.032, 0.022) : kind == 1u ? vec3(0.07, 0.052, 0.034) : kind == 3u ? vec3(0.5, 0.2, 0.07) : vec3(0.36, 0.29, 0.20)) * k;
        flags = FLAG_MICRO;
        mat = MAT_TERRAIN;
        rough = kind >= 2u ? 0.9 : 0.55;
        rf = kind >= 2u ? 2400.0 : 3500.0;
    } else if (what == 1u) {
        // A grain or a pebble: quartz, feldspar, grey and dark rock, a tan one.
        // (on bare ground they are the sand's own rock: tan, red-brown, cream, a dark one)
        vec3 c = kind >= 2u ? (r1 < 0.35 ? vec3(0.46, 0.36, 0.24) : r1 < 0.55 ? vec3(0.36, 0.22, 0.14) : r1 < 0.75 ? vec3(0.56, 0.48, 0.36) : r1 < 0.87 ? vec3(0.12, 0.10, 0.09) : vec3(0.34, 0.31, 0.27))
                           : (r1 < 0.3 ? vec3(0.50, 0.47, 0.41) : r1 < 0.5 ? vec3(0.44, 0.33, 0.26) : r1 < 0.75 ? vec3(0.31, 0.29, 0.26) : r1 < 0.88 ? vec3(0.10, 0.09, 0.09) : vec3(0.40, 0.32, 0.22));
        float speck = mnoise(po * 1500.0 + r2 * 50.0), band = mnoise(vec3(po.y * 900.0, r2 * 30.0, 0.0) + po * 200.0);
        albedo = c * mix(0.7, 1.2, speck) * mix(0.82, 1.1, band) * mix(0.8, 1.1, shade) * (kind >= 2u ? 1.0 : 0.6);
        mat = MAT_TERRAIN;
        rough = 0.25;
        rf = 2500.0;
    } else if (what == 2u) {
        // A twig: bark in ridges along it, lichen on some.
        vec3 bark = vec3(0.115, 0.082, 0.055) * mix(0.55, 1.3, shade);
        albedo = bark * mix(0.65, 1.2, mnoise(vec3(uv.x * 14.0, uv.y * 60.0, r1 * 40.0)));
        float lichen = smoothstep(0.62, 0.75, mnoise(po * 420.0 + r2 * 90.0)) * step(0.5, r2);
        albedo = mix(albedo, vec3(0.20, 0.22, 0.15), lichen * 0.7);
        mat = MAT_BARK;
        rough = 0.5;
        rf = 2200.0;
    } else if (what == 3u) {
        // A dead leaf: from this autumn's tan and rust to the dark of one half rotted, its
        // veins paler than the blade, blotched where it has begun to go.
        float d = abs(uv.x - 0.5) * 2.0;
        vec3 fresh = mix(vec3(0.30, 0.19, 0.09), r1 < 0.5 ? vec3(0.33, 0.15, 0.05) : vec3(0.40, 0.31, 0.18), r2 * 0.7);
        // (most of a forest floor's leaves are last year's and older: dull grey-brown; the
        // bright tan of a fresh one is the exception)
        vec3 c = mix(vec3(0.07, 0.052, 0.038), fresh * 0.8, smoothstep(0.35, 1.0, shade) * (0.55 + 0.45 * r2));
        // (and no two alike: bleached pale, sodden dark, a red one, a grey one)
        c *= mix(0.6, 1.2, r1) * (r2 < 0.08 ? vec3(1.12, 0.9, 0.78) : r2 > 0.92 ? vec3(0.9, 0.93, 0.95) : vec3(1.0));
        float vein = leafVeins(uv, r1);
        // (the veins stand out of the blade: a fifth of a millimetre)
        float nearby = 1.0 - smoothstep(0.0002, 0.0008, fp);
        if (nearby > 0.01) {
            const float e = 0.004;
            vec2 rise = vec2(leafVeins(uv + vec2(e, 0.0), r1), leafVeins(uv + vec2(0.0, e), r1)) - vein;
            bump += (dpdu * (rise.x / (dot(dpdu, dpdu) * e)) + dpdv * (rise.y / (dot(dpdv, dpdv) * e))) * (0.0002 * nearby);
        }
        float blot = mnoise(vec3(uv.x * 5.0, uv.y * 11.0, r1 * 64.0));
        c *= mix(0.55, 1.15, smoothstep(0.25, 0.7, blot)) * mix(0.85, 1.1, mnoise(vec3(uv.x * 40.0, uv.y * 90.0, r2 * 64.0)));
        albedo = mix(c, c * 1.5 + 0.012, vein * 0.6);
        trans = albedo * 0.45;
        mat = MAT_LEAF;
        rough = 0.2;
        rf = 4200.0;
    } else if (what == 4u) {
        // A blade of grass: darker at the foot, its veins running its length, a dry tip on some.
        vec3 green = mix(vec3(0.026, 0.050, 0.012), vec3(0.070, 0.118, 0.028), smoothstep(0.0, 0.85, uv.y));
        green *= mix(vec3(1.10, 1.0, 0.72), vec3(0.90, 1.0, 1.10), shade) * mix(0.78, 1.2, r1);
        albedo = mix(green, vec3(0.16, 0.13, 0.06), smoothstep(0.86, 1.0, uv.y) * step(0.5, r2));
        float rib = abs(fract(uv.x * 7.0) - 0.5) * 2.0;
        albedo *= mix(0.86, 1.04, smoothstep(0.1, 0.5, rib)) * mix(0.9, 1.0, abs(uv.x * 2.0 - 1.0));
        trans = albedo * 2.0;
        flags = FLAG_GLOSSY;
        mat = MAT_LEAF;
    } else if (what == 5u) {
        // Moss: dark in the cushion, yellow-green at the shoots' tips.
        albedo = mix(vec3(0.018, 0.040, 0.008), vec3(0.10, 0.17, 0.028), smoothstep(0.1, 1.0, uv.y)) * mix(0.75, 1.25, shade);
        trans = albedo * 1.6;
        mat = MAT_LEAF;
    } else if (what == 6u) {
        // Straw: a dry blade or stalk.
        albedo = vec3(0.30, 0.235, 0.115) * mix(0.55, 1.15, shade) * mix(0.85, 1.08, abs(fract(uv.x * 5.0) - 0.5) * 2.0);
        albedo *= mix(0.7, 1.1, smoothstep(0.3, 0.6, mnoise(vec3(uv.x * 3.0, uv.y * 25.0, r1 * 64.0))));
        trans = albedo * 0.5;
        mat = MAT_LEAF;
    } else {
        // A seed: brown and smooth.
        albedo = vec3(0.15, 0.085, 0.04) * mix(0.6, 1.4, shade) * mix(0.85, 1.1, abs(fract(uv.x * 9.0) - 0.5) * 2.0);
        flags = FLAG_GLOSSY;
        mat = MAT_BARK;
    }
    // (roughness smaller than the triangles, while a pixel is smaller than it)
    float seen = 1.0 - smoothstep(0.3 / rf, 1.2 / rf, fp);
    if (rough * seen > 0.01) bump += mgrad(po + r1 * 0.37, rf) * (rough * seen);
    flags |= FLAG_LITTER;
}

#endif
