// Snow: where it lies on the Earth (a climate from latitude, longitude, altitude and the time of
// year: src/globe/snow.rs has the same numbers for the trees), and its surface (the snow scene's
// and the globe's ground). Needs fbmN(vec2, int) declared before it.
#ifndef SNOW_GLSL
#define SNOW_GLSL

// exp(-r^2) round (clat, clon) with radii (rlat, rlon), degrees
float snowBlob(float lat, float lon, float clat, float clon, float rlat, float rlon) {
    float dl = lon - clon;
    dl -= 360.0 * floor(dl / 360.0 + 0.5);
    vec2 d = vec2((lat - clat) / rlat, dl / rlon);
    return exp(-dot(d, d));
}

// The mean air temperature (C) at a place: x now, y in its warmest month. `winterN`: the time of
// year (1 the middle of the northern winter, -1 of its summer; Globals.snow.z).
// The zonal mean (27 C on the equator, falling to the poles as sin^2.2 of the latitude), a
// season that deepens with latitude (and is half as deep in the south, which is ocean), 5.6 K
// colder per kilometre up in the tropics and 6.5 K outside them; and the few places that are far
// from their latitude's mean: Europe in the Gulf Stream's warmth, the mild Pacific coast of North
// America, the cold winters inside North America and Siberia, and the high plateaus (Tibet, the
// Altiplano, the Rockies' basins), whose air is warmer than free air at their height. The
// zonal mean is the ocean's as much as the land's: the lands that ring the Arctic (Alaska,
// Canada, Scandinavia, Siberia) warm under the long days of their summer to some 7 K above it
// (Fairbanks, Yakutsk and Inuvik have Julys of 14-20 C, not 8-10), less where the sea's air
// keeps their summers cool (Europe, the Pacific coast), and none past the Arctic Ocean's
// shores, where the ice keeps the summer near freezing.
vec2 climateTemp(float lat, float lon, float elev, float winterN) {
    float sl = abs(sin(radians(lat)));
    float hemi = clamp(lat / 8.0, -1.0, 1.0);
    float winter = winterN * hemi;
    float depth = (2.0 + 14.0 * pow(sl, 1.2)) * mix(0.55, 1.0, hemi * 0.5 + 0.5);
    float europe = snowBlob(lat, lon, 55.0, 5.0, 16.0, 35.0);
    float pacific = snowBlob(lat, lon, 50.0, -127.0, 12.0, 8.0);
    float ann = 27.0 - 40.0 * pow(sl, 2.2)
              + 7.0 * europe
              + 12.0 * snowBlob(lat, lon, 33.0, 88.0, 7.0, 16.0)
              + 8.0 * snowBlob(lat, lon, 40.0, -110.0, 9.0, 9.0)
              + 9.0 * snowBlob(lat, lon, -19.0, -67.5, 8.0, 5.0);
    float dev = 9.0 * snowBlob(lat, lon, 54.0, -2.0, 12.0, 16.0)
              + 16.0 * pacific
              - 8.0 * snowBlob(lat, lon, 50.0, -98.0, 14.0, 26.0)
              - 10.0 * snowBlob(lat, lon, 62.0, 110.0, 14.0, 40.0);
    float land = 7.0 * smoothstep(48.0, 58.0, lat) * (1.0 - smoothstep(66.0, 74.0, lat)) * max(1.0 - europe - pacific, 0.0);
    float lapse = mix(0.0056, 0.0065, smoothstep(0.2, 0.6, sl)) * max(elev, 0.0);
    return vec2(ann - depth * winter + dev * max(winter, 0.0) + land * max(-winter, 0.0), ann + depth + land) - lapse;
}

// How much of the ground lies under snow (0..1) at those temperatures: where it is freezing now
// (the season's snow), and where even the warmest month is too cold to melt the winter's (the
// snow that stays: the high mountains in summer, the ice caps).
float snowCover(vec2 T) {
    return max(smoothstep(1.5, -2.5, T.x), smoothstep(5.5, 2.0, T.y));
}

#ifndef SNOW_CLIMATE_ONLY
// Deep snow's surface: soft pillows and hollows of 5-15 m, wind ripples (sastrugi) a metre or two
// long and drawn out along the wind, and the grain of settled powder up close: heights in metres,
// their gradient the normal; each fades where a pixel is wider than it. `q`: metres on the ground,
// along `Tq` and `Bq` (world directions, unit); `nBase`: the ground's own smooth normal.
// Returns the albedo: fresh snow reflects ~90% of the light, evenly over the colours (its blue
// shadows are the sky's light, its warm faces the sun's: not its own colour); wind-packed and
// older patches a little greyer, hollows a little brighter where powder has gathered.
vec3 snowSurface(vec2 q, float footprint, vec3 nBase, vec3 Tq, vec3 Bq, out vec3 nS) {
    const vec2 WIND = vec2(0.8, 0.6);
    vec2 qw = vec2(dot(q, WIND), dot(q, vec2(-WIND.y, WIND.x))); // along and across the wind
    float fPil = 1.0 - smoothstep(4.0, 14.0, footprint), fRip = 1.0 - smoothstep(0.3, 1.2, footprint), fGrain = 1.0 - smoothstep(0.02, 0.08, footprint);
    nS = nBase;
    if (fPil > 0.0) {
        float e = 0.25;
        #define SNOW_H(Q, QW) (1.1 * fbmN((Q) * 0.085 + 31.0, 3) * fPil + (fRip > 0.0 ? 0.16 * fbmN((QW) * vec2(0.45, 1.7) + 7.0, 2) * fRip : 0.0) + (fGrain > 0.0 ? 0.02 * fbmN((Q) * 9.0, 2) * fGrain : 0.0))
        vec2 dqx = vec2(e, 0.0), dqz = vec2(0.0, e);
        float hx = SNOW_H(q + dqx, qw + vec2(WIND.x, -WIND.y) * e) - SNOW_H(q - dqx, qw - vec2(WIND.x, -WIND.y) * e);
        float hz = SNOW_H(q + dqz, qw + vec2(WIND.y, WIND.x) * e) - SNOW_H(q - dqz, qw - vec2(WIND.y, WIND.x) * e);
        #undef SNOW_H
        nS = normalize(nBase - (Tq * hx + Bq * hz) / (2.0 * e));
    }
    float fPack = 1.0 - smoothstep(6.0, 20.0, footprint);
    float pack = mix(0.5, fbmN(qw * vec2(0.03, 0.09) + 3.0, 3), fPack);
    float grain = fGrain > 0.0 ? fbmN(q * 14.0, 2) * fGrain + (1.0 - fGrain) : 1.0;
    return vec3(0.90, 0.905, 0.915) * mix(0.94, 1.0, pack) * mix(0.985, 1.0, grain);
}
#endif

#endif
