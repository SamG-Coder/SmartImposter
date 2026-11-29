// Whose eye the picture is seen through (cine.rs Optic; main.rgen makes its rays with these,
// facet.comp draws a compound eye's picture from them). Directions are in the eye's own frame:
// x right, y up, z ahead. A picture's place `s` is x in [-aspect, aspect], y in [-1, 1], up.
#ifndef OPTICS_GLSL
#define OPTICS_GLSL

// ---------------------------------------------------------------- a bird's eye
// The picture is a map of the retina, not a flat projection: a bird's retina samples the
// gaze far more finely than the side of its field (ganglion cell density falls several-fold
// from the fovea outwards), and so does the picture. At an angle e from the gaze a degree
// takes M(e) = A / (1 + e / e2)^2 of the picture; `ratio` = M(0) / M(field) is how much finer
// the gaze is than the picture's side edge, which looks `field` radians away from it.
// (r(e) = A e / (1 + e / e2), the integral of M.)
float birdE2(float field, float ratio) { return field / (sqrt(ratio) - 1.0 + 1e-4); }

vec3 birdDir(vec2 s, float aspect, float field, float ratio) {
    float e2 = birdE2(field, ratio);
    float A = aspect * sqrt(ratio) / field;
    float r = length(s);
    float e = r / max(A - r / e2, 1e-4);
    vec2 a = r > 1e-6 ? s / r : vec2(1.0, 0.0);
    return vec3(sin(e) * a, cos(e));
}

vec2 birdPlace(vec3 d, float aspect, float field, float ratio) {
    float e2 = birdE2(field, ratio);
    float A = aspect * sqrt(ratio) / field;
    float e = acos(clamp(d.z, -1.0, 1.0));
    float r = A * e / (1.0 + e / e2);
    float l = length(d.xy);
    return l > 1e-6 ? d.xy / l * r : vec2(0.0);
}

// ---------------------------------------------------------------- a fly's eyes
// Two compound eyes of a few thousand ommatidia each. An ommatidium is one sample of the
// world: a lens 25 um across over a light guide, looking along its own axis, taking in light
// from a cone a couple of degrees wide. There is no picture inside it. What is drawn is the
// mosaic: every ommatidium one cell, in the colour of the light it takes in.
//
// The axes (Land 1997; Musca: 2-4 degrees between neighbours, finest ahead): a hexagonal
// lattice on each eye's own chart, centred on the eye's acute zone (FLY_ZONE to the side of
// straight ahead), in which the angle between neighbours grows with the angle psi from the
// zone: dphi(psi) = FLY_DPHI (1 + psi / FLY_GROW). An eye sees out to FLY_REACH from its
// zone: behind the head neither does.
//
// The cone (Snyder 1979; Stavenga 2003): the lens's diffraction blur (wavelength / lens
// diameter: 0.5 um / 25 um = 1.15 degrees) convolved with the light guide's own acceptance
// (its width at the lens's focus, ~1.25 degrees with the pupil closed in daylight): a
// Gaussian of half-width FLY_RHO = 1.7 degrees. Where the lattice is coarser than that would
// sample cleanly (the eye's sides) the cone is as wide as the eye there needs (0.62 dphi).
const float FLY_ZONE = 0.436;   // 25 degrees
const float FLY_DPHI = 0.0436;  // 2.5 degrees
const float FLY_GROW = 2.094;   // 120 degrees
const float FLY_REACH = 1.955;  // 112 degrees
const float FLY_RHO = 0.0297;   // 1.7 degrees
const float FLY_EDGE = 2.443;   // the picture's side edge looks 140 degrees from straight ahead
const vec3 FLY_EYE = vec3(0.00062, 0.0, 0.0); // an eye's centre from the head's (m), its radius the x

// The picture shows the whole field as an even fan about straight ahead (the angle from
// ahead in proportion to the distance from the picture's middle).
vec3 flyDir(vec2 s, float aspect) {
    float r = length(s);
    float th = r * FLY_EDGE / aspect;
    vec2 a = r > 1e-6 ? s / r : vec2(1.0, 0.0);
    return vec3(sin(th) * a, cos(th));
}

vec2 flyPlace(vec3 d, float aspect) {
    float th = acos(clamp(d.z, -1.0, 1.0));
    float l = length(d.xy);
    return l > 1e-6 ? d.xy / l * (th * aspect / FLY_EDGE) : vec2(0.0);
}

// A direction on the right eye's chart (lattice units: 1 = the distance between neighbours).
vec2 flyChart(vec3 d) {
    vec3 zone = vec3(sin(FLY_ZONE), 0.0, cos(FLY_ZONE)), t1 = vec3(cos(FLY_ZONE), 0.0, -sin(FLY_ZONE));
    float psi = acos(clamp(dot(d, zone), -1.0, 1.0));
    float chi = atan(d.y, dot(d, t1));
    return FLY_GROW / FLY_DPHI * log(1.0 + psi / FLY_GROW) * vec2(cos(chi), sin(chi));
}

// The direction of a place on the right eye's chart, and the angle between neighbours there.
vec3 flyAxis(vec2 p, out float dphi) {
    vec3 zone = vec3(sin(FLY_ZONE), 0.0, cos(FLY_ZONE)), t1 = vec3(cos(FLY_ZONE), 0.0, -sin(FLY_ZONE));
    float rho = length(p);
    float psi = FLY_GROW * (exp(rho * FLY_DPHI / FLY_GROW) - 1.0);
    dphi = FLY_DPHI * (1.0 + psi / FLY_GROW);
    vec2 a = rho > 1e-6 ? p / rho : vec2(1.0, 0.0);
    return cos(psi) * zone + sin(psi) * (a.x * t1 + a.y * vec3(0.0, 1.0, 0.0));
}

// The middle of the lattice's hexagon that a chart place is in.
vec2 hexRound(vec2 p) {
    float v = p.y / 0.8660254, u = p.x - 0.5 * v;
    vec3 c = vec3(u, -u - v, v), r = floor(c + 0.5), d = abs(r - c);
    if (d.x > d.y && d.x > d.z) r.x = -r.y - r.z;
    else if (d.y > d.z) r.y = -r.x - r.z;
    else r.z = -r.x - r.y;
    return vec2(r.x + 0.5 * r.z, 0.8660254 * r.z);
}

// The ommatidium that looks towards `d`: its axis, the middle of its cell on the chart
// (`cell`), where on the chart d itself is (`at`), which eye (`side`: 1 right, -1 left) and
// the angle between neighbours there. False: neither eye looks that way.
bool flyFacet(vec3 d, out vec3 axis, out vec2 cell, out vec2 at, out float side, out float dphi) {
    side = d.x < 0.0 ? -1.0 : 1.0;
    d.x = abs(d.x);
    at = flyChart(d);
    cell = hexRound(at);
    axis = flyAxis(cell, dphi);
    bool seen = acos(clamp(dot(axis, vec3(sin(FLY_ZONE), 0.0, cos(FLY_ZONE))), -1.0, 1.0)) < FLY_REACH;
    axis.x *= side;
    return seen;
}

// How wide the cone of an ommatidium is (the half-width of its Gaussian, rad).
float flyCone(float dphi) { return max(FLY_RHO, 0.62 * dphi); }

#endif
