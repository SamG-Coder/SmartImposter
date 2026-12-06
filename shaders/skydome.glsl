// The sky dome (skydome.comp, main.rgen): the sky through the clouds as the ground near the
// camera sees it, worked out once per frame for a hemisphere of directions and looked up by the
// pixels' sky light, which marched the cloud layers once per pixel before. The dome is seen from
// the ground under the camera; a pixel some way off looks its direction up where that direction
// meets the clouds' level (dometParallax), so the cloud over it is the one it finds.
#ifndef SKYDOME_GLSL
#define SKYDOME_GLSL
// (the hemisphere's disc within the texture: the sampler repeats, a margin keeps the far side out)
const float DOME_FILL = 0.92;
// (the lowest direction the dome holds: ~3 degrees over the horizon)
const float DOME_EDGE = 0.9987;

// The ground under the camera, planet-centred, in the camera's frame (g.weatherD.z: its height
// over the sea, m).
vec3 domeOrigin() { return normalize(-g.planet.xyz) * (R_GROUND + g.weatherD.z + 2.0); }

void domeFrame(out vec3 up, out vec3 t1, out vec3 t2) {
    up = normalize(-g.planet.xyz);
    t1 = normalize(cross(up, abs(up.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    t2 = cross(up, t1);
}

// The direction a place of the dome's texture stands for (uv in 0..1).
vec3 domeDir(vec2 uv, vec3 up, vec3 t1, vec3 t2) {
    vec2 q = (uv * 2.0 - 1.0) / DOME_FILL;
    float l = length(q);
    if (l > DOME_EDGE) q *= DOME_EDGE / l;
    return t1 * q.x + t2 * q.y + up * sqrt(max(1.0 - dot(q, q), 0.0));
}

// Where a direction is in the dome's texture.
vec2 domeUV(vec3 d, vec3 up, vec3 t1, vec3 t2) {
    vec2 q = vec2(dot(d, t1), dot(d, t2));
    float l = length(q);
    if (l > DOME_EDGE) q *= DOME_EDGE / l;
    return q * (0.5 * DOME_FILL) + 0.5;
}

// The level the clouds are taken to lie at, for the parallax (radius, m): the middle of a
// fair day's cumulus, or as far over the ground where the land is high.
float domeLevel() { return R_GROUND + max(LOW_BASE + 900.0, g.weatherD.z + 1200.0); }
#endif
