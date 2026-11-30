// The animals of a cinematic (src/animals.rs): what their geometry is made of. A hit's colour
// comes from whose it is (`kind`: 0 the bush fly, 1 the welcome swallow, 2 the Australian
// hobby), what surface it is on (the material byte's upper six bits, animals.rs) and where on
// it (uv). Needs shared.glsl and micro.glsl (its noise).
//
// A body's uv: x from the middle of the back (0) round to the middle of the belly (1), y from
// front (0) to back (1). A feather's: x across it (0 the leading edge, the shaft at 0.36,
// 1 the trailing edge) + 2 x the feather's number, y from root to tip.
#ifndef ANIMALS_GLSL
#define ANIMALS_GLSL

// A feather's vane: barbs running out from the shaft towards the tip, the shaft itself.
// Returns how much lighter or darker the vane is there (about 1).
float featherVane(vec2 uv, float fp, float len) {
    float d = uv.x - 0.36;
    float barbs = 0.5 + 0.5 * sin((uv.y * 140.0 - abs(d) * 90.0) * 6.2832 * len / 0.08);
    float seen = 1.0 - smoothstep(0.00008, 0.0006, fp);
    float shaft = 1.0 - smoothstep(0.0, 0.035, abs(d));
    return mix(1.0, mix(0.86, 1.1, barbs), seen) * mix(1.0, 1.5, shaft * 0.6);
}

// Plumage on a body: overlapping feather tips in rows.
float featherScales(vec2 uv, float rows, float fp) {
    vec2 c = vec2(uv.x * rows * 0.7, uv.y * rows);
    c.x += 0.5 * floor(c.y);
    vec2 f = fract(c);
    float tip = smoothstep(0.55, 1.0, f.y + 0.35 * abs(f.x - 0.5) * 2.0);
    return mix(1.0, mix(1.04, 0.9, tip), 1.0 - smoothstep(0.0003, 0.002, fp));
}

// `under`: the hit is on the side away from the stored normal (a feather's or a wing's
// underside). `ndv`: the cosine between the surface and the view. `fp`: a pixel's width
// there (m). Out as microShade's.
void animalShade(uint kind, uint surface, vec2 uv, vec3 po, bool under, float ndv, float fp, out vec3 albedo, out vec3 trans, out uint mat, out uint flags, out vec3 bump) {
    float rid = floor(uv.x * 0.5);
    vec2 fuv = vec2(uv.x - 2.0 * rid, uv.y);
    uint oh = pcg(uint(rid) * 2654435761u + kind * 977u);
    float r1 = float(oh & 0xFFFFu) / 65535.0;
    trans = vec3(0.0);
    bump = vec3(0.0);
    flags = 0u;
    mat = MAT_BARK;
    albedo = vec3(0.03);
    bool swallow = kind == 1u;
    if (surface == 0u) {
        // A fly's thorax and head: grey, dusted, with four dark stripes down the back.
        float s = min(abs(uv.x - 0.07), abs(uv.x - 0.2));
        float stripe = (1.0 - smoothstep(0.02, 0.045, s)) * step(uv.x, 0.3);
        albedo = mix(vec3(0.20, 0.19, 0.17), vec3(0.025), stripe) * mix(0.8, 1.1, mnoise(po * 9000.0));
        flags = FLAG_GLOSSY;
    } else if (surface == 1u) {
        // Its eye: red-brown, a few thousand facets a fortieth of a millimetre across.
        albedo = vec3(0.17, 0.03, 0.018);
        float facets = mnoise(po / 0.000025);
        albedo *= mix(1.0, mix(0.7, 1.2, facets), 1.0 - smoothstep(0.000008, 0.00004, fp));
        flags = FLAG_GLOSSY;
    } else if (surface == 2u) {
        // A wing: a clear membrane on dark veins (tri.rahit lets the light through between
        // them), with the colours of a thin film where it catches the light.
        albedo = vec3(0.10, 0.09, 0.07) + 0.12 * (0.5 + 0.5 * cos(6.2832 * (vec3(0.0, 0.33, 0.67) + ndv * 1.7 + uv.y)));
        trans = vec3(0.5);
        flags = FLAG_GLOSSY;
        mat = MAT_LEAF;
    } else if (surface == 3u) {
        // Legs and bristles: black.
        albedo = vec3(0.02, 0.018, 0.016);
        flags = FLAG_GLOSSY;
    } else if (surface == 4u) {
        // The abdomen: grey chequered with black, a dark line down the middle of the back.
        float cheq = mnoise(vec3(uv.x * 9.0, uv.y * 7.0, 3.0));
        albedo = mix(vec3(0.16, 0.14, 0.10), vec3(0.03), smoothstep(0.4, 0.6, cheq));
        albedo = mix(albedo, vec3(0.02), 1.0 - smoothstep(0.0, 0.05, uv.x));
        flags = FLAG_GLOSSY;
    } else if (surface == 5u) {
        albedo = vec3(0.11, 0.065, 0.03);
    } else if (surface == 8u || surface == 9u || surface == 11u) {
        // Plumage: the body's, the head's, the wing's small feathers.
        bool head = surface == 9u, covert = surface == 11u;
        // (a covert lies on the wing: its upper side is the back's colour, its under side the
        // belly's; `side`: 0 the back .. 1 the belly)
        float side = covert ? (under ? 1.0 : 0.0) : fuv.x;
        float along = covert ? 0.5 : fuv.y;
        float tex = covert ? featherVane(fuv, fp, 0.03) : featherScales(uv, head ? 26.0 : 34.0, fp);
        if (swallow) {
            // Welcome swallow: glossy blue-black above; forehead, throat and upper breast
            // rufous; the rest of the underside pale grey-buff.
            vec3 upper = vec3(0.007, 0.010, 0.020), rufous = vec3(0.40, 0.16, 0.06), pale = vec3(0.46, 0.43, 0.38);
            float belly = smoothstep(0.42, 0.56, side);
            vec3 below = mix(rufous, pale, smoothstep(0.16, 0.3, along));
            if (head) below = rufous;
            albedo = mix(upper, below, belly);
            // (the forehead, above the bill)
            if (head) albedo = mix(albedo, rufous, (1.0 - smoothstep(0.1, 0.2, along)) * (1.0 - smoothstep(0.3, 0.45, side)));
            if (belly < 0.5) {
                // the gloss of the back: blue where it turns to the light
                albedo += vec3(0.0, 0.006, 0.022) * pow(1.0 - abs(ndv), 2.0);
                flags = FLAG_GLOSSY;
            }
        } else {
            // Australian hobby: slate-grey above with a black hood, a cream throat and half
            // collar, rufous below with dark streaks.
            vec3 upper = vec3(0.085, 0.095, 0.115), rufous = vec3(0.34, 0.185, 0.095), cream = vec3(0.55, 0.50, 0.40), hood = vec3(0.022, 0.022, 0.026);
            float belly = smoothstep(0.4, 0.55, side);
            float streak = smoothstep(0.55, 0.75, mnoise(vec3(uv.x * 46.0, uv.y * 7.0, 1.0)));
            vec3 below = mix(rufous, vec3(0.07, 0.05, 0.04), streak * 0.8);
            albedo = mix(upper, below, belly);
            if (head) {
                // the hood down to below the eye, a moustache; cream cheek, throat and forehead
                float cap = 1.0 - smoothstep(0.5, 0.62, side - 0.12 * smoothstep(0.25, 0.45, along) * (1.0 - smoothstep(0.45, 0.62, along)));
                albedo = mix(cream, hood, cap);
                albedo = mix(albedo, cream, (1.0 - smoothstep(0.06, 0.13, along)) * 0.8);
            } else if (!covert) {
                albedo = mix(albedo, cream, belly * (1.0 - smoothstep(0.02, 0.12, along)));
            }
        }
        albedo *= tex * mix(0.92, 1.08, mnoise(po * 700.0));
        if (covert) {
            trans = albedo * 0.15;
            mat = MAT_LEAF;
        }
    } else if (surface == 10u || surface == 12u) {
        // Flight feathers: the wing's and the tail's.
        bool tail = surface == 12u;
        float vane = featherVane(fuv, fp, tail ? 0.06 : 0.07);
        if (swallow) {
            albedo = under ? vec3(0.085, 0.085, 0.095) : vec3(0.010, 0.012, 0.020);
            // a row of white spots across the tail, on the inner vanes
            if (tail) albedo = mix(albedo, vec3(0.6), smoothstep(0.5, 0.56, fuv.y) * (1.0 - smoothstep(0.66, 0.72, fuv.y)) * step(0.45, fuv.x) * step(rid, 94.5));
        } else {
            // slate above; below barred rufous and dark; the tail barred, its tip pale
            float bars = smoothstep(0.35, 0.65, fract(fuv.y * (tail ? 9.0 : 11.0) + r1 * 0.2));
            vec3 over = mix(vec3(0.07, 0.078, 0.092), vec3(0.035, 0.037, 0.042), tail ? bars * 0.6 : smoothstep(0.5, 1.0, fuv.y));
            vec3 below = mix(vec3(0.33, 0.21, 0.13), vec3(0.075, 0.065, 0.06), bars);
            albedo = under ? below : over;
            if (tail) albedo = mix(albedo, vec3(0.42, 0.36, 0.28), smoothstep(0.95, 0.99, fuv.y));
        }
        albedo *= vane;
        trans = albedo * 0.22;
        mat = MAT_LEAF;
        if (!under) flags = FLAG_GLOSSY;
    } else if (surface == 13u) {
        // The bill: black; a falcon's blue-grey at its base.
        albedo = swallow ? vec3(0.018) : mix(vec3(0.16, 0.19, 0.22), vec3(0.02), smoothstep(0.25, 0.7, uv.y));
        flags = FLAG_GLOSSY;
    } else if (surface == 14u) {
        albedo = vec3(0.008, 0.006, 0.005);
        flags = FLAG_GLOSSY;
    } else if (surface == 15u) {
        albedo = swallow ? vec3(0.03, 0.025, 0.022) : vec3(0.52, 0.40, 0.05) * mix(0.8, 1.05, mnoise(po * 900.0));
    } else if (surface == 16u) {
        albedo = vec3(0.012);
        flags = FLAG_GLOSSY;
    } else if (surface == 17u) {
        albedo = vec3(0.50, 0.44, 0.10);
    } else if (surface == 18u) {
        // The inside of the mouth: yellow at the gape, dark down the throat.
        albedo = mix(vec3(0.5, 0.36, 0.10), vec3(0.10, 0.02, 0.015), smoothstep(0.0, 0.5, uv.y));
    }
}

// What a wing's membrane or a moving part lets through (tri.rahit): 0 nothing .. 1 all.
float animalClear(uint surface, vec2 uv) {
    if (surface != 2u) return 0.0;
    // the veins: along the wing, converging on its hinge, and two cross veins
    float c = uv.x, t = uv.y;
    float v = min(min(abs(c - 0.03), abs(c - mix(0.2, 0.16, t))), min(abs(c - mix(0.4, 0.36, t)), min(abs(c - mix(0.56, 0.62, t)), abs(c - mix(0.7, 0.86, t)))));
    v = min(v, min(abs(t - 0.52) + step(c, 0.36) + step(0.62, c), abs(t - 0.74) + step(c, 0.56)));
    return mix(0.25, 0.86, smoothstep(0.012, 0.022, v));
}

#endif
