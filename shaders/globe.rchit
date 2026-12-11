#version 460
#extension GL_GOOGLE_include_directive : require
#include "globe.glsl"

// Terrain tiles: geometry, land cover and the ground material (tiles.rs vertex: position (3),
// normal (3), elevation, land cover (3 x unorm4x8), texture coordinates in metres (2)).
layout(set = 0, binding = 30) uniform GG { GlobeGlobals gg; };
layout(set = 0, binding = 3) uniform GlobalsUBO { Globals g; };
#include "roads.glsl"
#include "surf.glsl"
layout(set = 0, binding = 31, scalar) readonly buffer TileTable { uint64_t vtx[]; } table;
layout(buffer_reference, scalar) readonly buffer Verts { float v[]; };
layout(buffer_reference, scalar) readonly buffer Indices { uint i[]; };
layout(set = 0, binding = 32) uniform sampler2D elevTex; // ETOPO 2022 60", R16_SNORM metres / 32767

layout(location = 0) rayPayloadInEXT HitPayload pl;
hitAttributeEXT vec2 bary;
#ifdef PROF
#include "prof.glsl"
#endif

// Elevation (m) at a direction from the planet centre, at a mip for the pixel footprint (m).
const float TEXEL_M = 1853.0; // one arc-minute on the equator
vec2 elevUV(vec3 up) {
    float lat = asin(clamp(up.z, -1.0, 1.0));
    float lon = atan(up.y, up.x);
    return vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);
}
float elevAt(vec2 uv, float lod) { return textureLod(elevTex, uv, lod).r * 32767.0; }
// The elevation grid between its cells' middles, smoothly (its cells are 1.8 km: whatever is
// worked out from a single cell's value ends along the cells' edges in straight lines).
float elevSmooth(vec2 uv) {
    vec2 sz = vec2(textureSize(elevTex, 0));
    vec2 f = uv * sz - 0.5, i = floor(f), t = f - i;
    t = t * t * (3.0 - 2.0 * t);
    float a = textureLod(elevTex, (i + vec2(0.5, 0.5)) / sz, 0.0).r, b = textureLod(elevTex, (i + vec2(1.5, 0.5)) / sz, 0.0).r;
    float c = textureLod(elevTex, (i + vec2(0.5, 1.5)) / sz, 0.0).r, d = textureLod(elevTex, (i + vec2(1.5, 1.5)) / sz, 0.0).r;
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y) * 32767.0;
}

// ---- ground: Quixel scans (catalog.rs GROUND_LAYERS) blended by land cover, hex-tiled
layout(set = 0, binding = 16) uniform sampler2D groundTex[MAX_GROUND_TEX]; // the renderer's ground scans (3 per layer)
const float GT = 2.048; // metres per texture repeat (divides tiles.rs TEX_PERIOD)
// The scans' mean albedos differ ~10x: bring them to plausible ground albedos (as tri.rchit).
// (layers 12-25: measured mean linear albedo -> beach sand 0.36, sand 0.34, arid soil 0.24, red
// clay 0.2, tundra 0.1, lichen 0.12, boreal floor 0.1, glacier 0.55, mud 0.11, salt 0.45,
// ploughed 0.15, lava sand 0.07, steppe soil 0.17, dry grass 0.24; very dark scans capped)
const int LAYERS = 26;
const int ASPHALT = 26; // (the roads' scan: a layer of its own, not blended by land cover)
const float GAIN[LAYERS] = float[LAYERS](0.7, 2.4, 0.68, 0.5, 1.0, 1.0, 0.75, 1.0, 1.0, 1.0, 0.8, 1.0,
                                         1.02, 1.99, 4.0, 2.27, 3.3, 0.85, 0.58, 4.09, 3.69, 2.65, 2.62, 3.97, 3.44, 4.02);

#include "ground.glsl"

float fbmN(vec2 p, int octaves) { return terrainNoise(p, octaves, 0.0); }

// UVs are metres. Set at the start of each hit before any terrain bands.
float groundSpan = 0.0;
float groundBand(vec2 p, float frequency, float offset, int octaves) {
    return terrainNoise(p * frequency + offset, octaves, groundSpan * frequency);
}
#include "snow.glsl"

// ---- shoreline field (tiles.rs water_field) and water level grid (water_levels), stored after
// each tile's vertices: cell size, LG x LG levels, FIELD x FIELD bytes
const uint GRID = 33u;                          // tiles.rs GRID
const uint NVERT = GRID * GRID + 4u * GRID;     // surface grid + skirts
const uint FIELD = 64u;                         // tiles.rs FIELD
const uint LG = 9u;                             // tiles.rs LEVEL_GRID
const uint LEVELS_AT = NVERT * 12u + 1u;
const uint FIELD_AT = LEVELS_AT + LG * LG;

// Tile coordinates (0..1) of vertex v: the surface grid, or for a skirt vertex its edge vertex
// (tiles.rs index_buffer / build_tile order).
vec2 vertUV(uint v) {
    uint i, j;
    if (v < GRID * GRID) {
        i = v % GRID;
        j = v / GRID;
    } else {
        uint s = v - GRID * GRID, side = s / GRID, k = s % GRID;
        if (side == 0u) { i = k; j = 0u; }
        else if (side == 1u) { i = GRID - 1u; j = k; }
        else if (side == 2u) { i = GRID - 1u - k; j = GRID - 1u; }
        else { i = 0u; j = GRID - 1u - k; }
    }
    return vec2(i, j) / float(GRID - 1u);
}

float fieldAt(Verts V, ivec2 c) {
    c = clamp(c, ivec2(0), ivec2(int(FIELD) - 1));
    uint idx = uint(c.y) * FIELD + uint(c.x);
    uint word = floatBitsToUint(V.v[FIELD_AT + idx / 4u]);
    return float((word >> (8u * (idx % 4u))) & 255u);
}

// Signed distance to the shore (m; positive on land, negative in water), bilinear between the
// field's cells so the shoreline is a smooth curve at any distance.
float shoreDist(Verts V, vec2 uv) {
    float cellM = V.v[NVERT * 12u];
    vec2 f = uv * float(FIELD) - 0.5;
    // (in the half cell along a tile's edge the field runs on as it does between its last two
    // cells. Held at the last cell's value there, it met the next tile's a cell's slope apart:
    // a shore's wet band and shallows stepped along the tiles' edge.)
    ivec2 c0 = clamp(ivec2(floor(f)), ivec2(0), ivec2(int(FIELD) - 2));
    vec2 t = f - vec2(c0);
    float a = mix(fieldAt(V, c0), fieldAt(V, c0 + ivec2(1, 0)), t.x);
    float b = mix(fieldAt(V, c0 + ivec2(0, 1)), fieldAt(V, c0 + ivec2(1, 1)), t.x);
    return (mix(a, b, t.y) - 128.0) / 8.0 * cellM;
}

// The water surface height (m) at tile coordinates uv: bilinear between the level grid nodes.
// < -1e6: no water near; > 1e6: unknown (ETOPO heights), the field alone decides.
float waterLevel(Verts V, vec2 uv) {
    vec2 f = clamp(uv, 0.0, 1.0) * float(LG - 1u);
    ivec2 c0 = min(ivec2(floor(f)), ivec2(int(LG) - 2));
    vec2 t = f - vec2(c0);
    uint i = uint(c0.y) * LG + uint(c0.x);
    float a = V.v[LEVELS_AT + i], b = V.v[LEVELS_AT + i + 1u];
    float c = V.v[LEVELS_AT + i + LG], d = V.v[LEVELS_AT + i + LG + 1u];
    float lo = min(min(a, b), min(c, d)), hi = max(max(a, b), max(c, d));
    if (hi > 1e6) return 2e7;
    if (lo < -1e6) return hi < -1e6 ? -2e7 : hi; // at the edge of the water: the known level
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// A smooth step whose edge is broken by Earth-fixed noise: land cover boundaries become organic
// lines (field and forest edges, clumps) instead of the vertex grid's diamonds.
float organic(float a, float n, float sharp, float near) {
    // (from far half way: fully sharpened, where two covers meet in equal parts the land was a
    // hide of hard-edged blobs of the one in the other. From near, where the fractions change
    // over a few tens of metres (tiles.rs), the noise makes the edge: tongues and islands of the
    // one cover in the other, not a band where the two scans fade through each other)
    // (the noise keeps close to its middle: to carry an edge some metres either way across
    // a change of a few tens of metres it has to count for more than it measures. Only where
    // there is a change: nothing is invented in ground that is all one cover or has none of it.)
    float e = a + (n - 0.5) * mix(0.5, 2.2 * clamp(min(a, 1.0 - a) * 6.0, 0.0, 1.0), near);
    return mix(a, smoothstep(0.5 - sharp, 0.5 + sharp, e), mix(0.45, 0.8, near));
}

// The texture coordinates are metres along the cube face less a multiple of 131 km that is the
// tile's own (tiles.rs TEX_PERIOD: the scans' repeats divide it, so they join across it). Noise
// does not repeat: the slow fields (features of 10 m and more) take the whole coordinate, this
// added, or every 131 km all of them jumped along a straight line through land and water.
vec2 gBase = vec2(0.0);
// Cube face coordinates of a direction (Earth axes), as tiles.rs face_dir has them (m of arc).
vec2 faceArc(vec3 d) {
    vec3 a = abs(d);
    vec2 pq;
    if (a.x >= a.y && a.x >= a.z) pq = d.x > 0.0 ? vec2(d.y, d.z) / d.x : vec2(d.y / d.x, -d.z / d.x);
    else if (a.y >= a.z) pq = d.y > 0.0 ? vec2(-d.x, d.z) / d.y : vec2(-d.x / d.y, -d.z / d.y);
    else pq = d.z > 0.0 ? vec2(d.y, -d.x) / d.z : vec2(-d.y, -d.x) / d.z;
    return atan(pq) * 6371000.0;
}

// The sea round the camera is a tropical island's clear water, 0..1 (dem.rs clear_sea).
float clearSea() { return g.micro.w; }
// The sand sea the camera is in (dem.rs sand_sea): its sand's colour, and how far in (0..1).
vec4 sandSea() { return g.sand; }
// Where the camera is within a square of the micro ground (m east, m north: micro.rs in_square).
vec2 sandSquare() { return g.sandB.xy; }
// How much of the ground just worked out is a sand sea's dune sand (main.rgen's sand light).
float gSand = 0.0;

// Ground albedo, ambient occlusion and normal from the land cover fractions.
// `bed` (0..1): the bottom of a lake, river or the sea; `shore`: the strip of land at the water.
// `biome`: RESOLVE biome number (biomes.rs); `sea`: the water at the shore / over the bed is sea.
// `coast` (0..1): within a beach's width of the water (only there is bare ground a beach).
// `floorM`: the sea floor's depth there (m, ETOPO): the bed of a pond or a sheltered bay is mud.
// The place's sub-biome (forest.rs SUBS; 0: the biome's own), set in main() before the ground
// is asked for: 1 wet tropical forest, 2 tropical dry thicket, 3 pine and oak of a dry
// mountain, 4 European beech forest, 5 dark spire forest of the Pacific mountains, 6 pine and
// spruce taiga, 7 African bushveld, 8 tallgrass prairie, 9 subtropical marsh, 10 dry puna,
// 11 tussock tundra, 12 Mediterranean scrub and pine, 13 Sonoran upland, 14 mangrove thicket.
int gSub = 0;

vec3 groundMaterial(vec4 A, vec4 B, vec2 C, vec2 uvm, float elev, vec3 up, inout vec3 n, float footprint, float bed, float shore, float coast, float floorM, int biome, bool sea, out float ao) {
    float slope = 1.0 - max(dot(n, up), 0.0);
    vec2 q = uvm;
    float desert = biome == 13 ? 1.0 : 0.0;
    // A sand sea: its bare ground is dune sand, all of it, clean and of one colour. Not the
    // gravel, scree, rock and soil that bare desert is elsewhere (a slip face at 33 degrees is
    // steep enough for the scree rule), and not the map's specks of other cover.
    float erg = desert * sandSea().w;
    // Everywhere else a desert is stony (reg, hamada, the bajadas of the Sonoran and the Mojave,
    // the Atacama's plains): gravel and bare soil with stones, rock on the hills; sand only in
    // patches where the wind has dropped it. Most of the world's desert is this, not dunes.
    float stony = desert * (1.0 - erg);
    float hot = (biome == 1 || biome == 2 || biome == 7) ? 1.0 : 0.0;
    float med = biome == 12 ? 1.0 : 0.0;
    float arctic = biome == 11 ? 1.0 : 0.0;
    float dryLand = max(max(desert, med), biome == 7 || biome == 8 ? 0.7 : 0.0);
    float nA = groundBand(q + gBase, 0.05, 0.0, 3), nB = groundBand(q + gBase, 0.008, 11.0, 3);
    // organic class edges: each class's fraction gets its own Earth-fixed noise (clumps of ~20 m
    // on outlines of ~150 m), sharpened, then renormalised
    float sharp = clamp(footprint * 0.02, 0.28, 0.5);
    float tree = A.x, shrub = A.y, grass = A.z, crop = A.w, built = B.x, bare = B.y, snow = B.z, wet = C.x, moss = C.y;
    {
        // every class (built and crop too): a class left out keeps its smooth ramp while the others
        // sharpen, and shows as a thin band of its own along every edge
        float total = tree + shrub + grass + crop + built + bare + wet + moss;
        float nT = groundBand(q + gBase, 0.0065, 3.1, 3) * 0.6 + groundBand(q + gBase, 0.045, 8.3, 2) * 0.4;
        float nS = groundBand(q + gBase, 0.008, 17.0, 3) * 0.6 + groundBand(q + gBase, 0.06, 2.0, 2) * 0.4;
        float nG = groundBand(q + gBase, 0.007, 23.0, 3) * 0.6 + groundBand(q + gBase, 0.05, 6.0, 2) * 0.4;
        float nW = groundBand(q + gBase, 0.01, 31.0, 3) * 0.6 + groundBand(q + gBase, 0.08, 4.0, 2) * 0.4;
        float nU = groundBand(q + gBase, 0.009, 43.0, 3) * 0.6 + groundBand(q + gBase, 0.07, 1.0, 2) * 0.4;
        // (and ragged at a step's length too, where that can be seen: no edge is a clean line)
        float nearE = 1.0 - smoothstep(0.4, 3.0, footprint);
        // (and a narrow one: a few metres of give and take, not a band a dozen metres wide in
        // which one ground fades through the other)
        sharp = mix(sharp, 0.13, nearE);
        // (tongues and islands 5-10 m across, and a fringe of a metre or two)
        // (worked out only where two covers meet: most ground is all one)
        float most = max(max(max(tree, shrub), max(grass, crop)), max(max(built, bare), max(max(wet, moss), snow)));
        float fine = nearE > 0.0 && most < 0.97 * max(total, snow) ? ((groundBand(q, 0.12, 9.0, 3) - 0.5) * 0.7 + (groundBand(q, 0.4, 4.0, 2) - 0.5) * 0.14) * nearE : 0.0;
        tree = organic(tree, nT + fine, sharp, nearE);
        shrub = organic(shrub, nS - fine, sharp, nearE);
        grass = organic(grass, nG + fine, sharp, nearE);
        crop = organic(crop, 1.0 - nT - fine, sharp, nearE);
        built = organic(built, nU + fine, sharp, nearE);
        bare = organic(bare, 1.0 - nG - fine, sharp, nearE);
        wet = organic(wet, nW - fine, sharp, nearE);
        moss = organic(moss, 1.0 - nW + fine, sharp, nearE);
        // (a snow patch has an edge: it lies or it does not)
        snow = organic(snow, nU - fine, sharp, nearE);
        float sum = tree + shrub + grass + crop + built + bare + wet + moss;
        if (sum < 0.05) {
            // every class sharpened away here: keep the smooth fractions
            tree = A.x; shrub = A.y; grass = A.z; crop = A.w; built = B.x; bare = B.y; wet = C.x; moss = C.y;
            sum = total;
        }
        float k = total / max(sum, 1e-3);
        tree *= k; shrub *= k; grass *= k; crop *= k; built *= k; bare *= k; wet *= k; moss *= k;
        // (a desert's "grassland" and "shrubland" are sand with a tuft every few metres: the
        // plants that stand on it show it; painted as a sward it was olive stains on the sand)
        // (and its "cropland", away from a river, is the map's mistake for dark sand)
        // (and a desert town, until it has its buildings, is the desert's own ground: drawn
        // as worn grass and garden soil it was yellow blots on the sand)
        if (biome == 13) {
            bare += 0.7 * (grass + shrub) + 0.65 * crop + 0.8 * built;
            grass *= 0.3; shrub *= 0.3; crop *= 0.35; built *= 0.2;
        }
        if (erg > 0.0) {
            // (but not an oasis: where plants cover half the ground and more, or it is wet, they
            // are there, round a lake or over a spring)
            // (its edge ragged by the noise that rags every edge: a straight threshold on the
            // cover, which changes evenly across a triangle, cut it out in polygons)
            float e2 = erg * (1.0 - smoothstep(0.2, 0.75, tree + shrub + grass + crop + moss + 2.0 * wet + (nT - 0.5) * 0.7 + fine));
            bare += e2 * (grass + shrub + crop + wet + moss);
            grass *= 1.0 - e2; shrub *= 1.0 - e2; crop *= 1.0 - e2; wet *= 1.0 - e2; moss *= 1.0 - e2;
        }
    }
    // cliffs: rock wherever it is too steep for soil, whatever the land cover says
    // (in the wet tropics forest clings to slopes that are bare rock anywhere else)
    float jungle = biome == 1 ? 0.2 : 0.0;
    // (and no rock in a sand sea: a crest's edge is steep for a few metres, and is sand)
    float cliff = smoothstep(0.38 + jungle, 0.55 + jungle, slope + (nA - 0.5) * 0.15) * (1.0 - erg);
    // (a stony desert's hills are rock from a gentler slope: no soil holds on them, and the
    // rocks stand out of their own debris)
    float rockBare = bare * smoothstep(mix(0.1, 0.025, stony), mix(0.3, 0.12, stony), slope + (nA - 0.5) * 0.2) * (1.0 - erg);
    float high = smoothstep(1900.0, 2600.0, elev);
    float w[LAYERS];
    for (int l = 12; l < LAYERS; ++l) w[l] = 0.0;
    w[0] = tree * 0.75 + shrub * 0.3;                                             // forest floor
    w[1] = tree * 0.25 + grass * (0.35 - 0.2 * high) + shrub * 0.3 + wet * 0.2;   // mossy grass
    w[2] = grass * (0.65 - 0.3 * high) + crop * 0.45;                             // grass
    w[3] = crop * 0.55 + shrub * 0.4 + grass * 0.5 * high;                        // dried grass
    w[4] = (rockBare + cliff) * nB;                                               // rock (light)
    w[5] = (rockBare + cliff) * (1.0 - nB);                                       // rock (dark)
    w[6] = snow;                                                                  // snow / ice
    // flat bare ground in the mountains is scree: rock debris and grey gravel
    // (only up in the mountains: lowland bare ground is the biome's soil, sand or gravel below)
    float scree = 0.5 * max(smoothstep(1400.0, 2400.0, elev), smoothstep(0.08, 0.2, slope)) * (1.0 - erg);
    w[4] += (bare - rockBare) * scree * nB;
    w[5] += (bare - rockBare) * scree * (1.0 - nB);
    // built-up land (no buildings yet): the local soil with gravel, and gardens where it is not dry
    // land, in low contrast; never dark blotches
    float nb = groundBand(q + gBase, 0.035, 61.0, 3);
    w[7] = (bare - rockBare) * (1.0 - scree);                                     // gravel
    // (as the grassland beside it, a little drier and more worn: without its buildings a town
    // must not stand out of the land as blotches of another colour)
    w[2] += built * 0.55 * (1.0 - dryLand);
    w[1] += built * 0.15 * (1.0 - dryLand);
    w[3] += built * 0.22;
    w[8] = moss * 0.25;                                                           // lichen rock
    w[9] = 0.0;
    w[10] = 0.0;
    w[11] = wet * 0.8;                                                            // wet grass
    // meadows are not one grass: patches of mossy, green and dry grass on their own noise fields
    {
        float m1 = groundBand(q + gBase, 0.03, 41.0, 3), m2 = groundBand(q + gBase, 0.012, 47.0, 3), m3 = groundBand(q + gBase, 0.022, 53.0, 3);
        w[1] *= 0.35 + 1.3 * smoothstep(0.3, 0.7, m1);
        w[2] *= 0.45 + 1.1 * smoothstep(0.25, 0.75, m2);
        w[3] *= 0.25 + 1.5 * smoothstep(0.4, 0.75, m3) * (1.0 - wet);
    }
    for (int l = 0; l < 12; ++l) if (l != 4 && l != 5 && l != 6) w[l] *= 1.0 - cliff;
    // ---- the biome's own surfaces (biomes.rs numbers; layers 12-25, catalog.rs GROUND_LAYERS)
    float soil = 1.0 - cliff;
    // cropland: no invented field layout (it never matches the real fields): the crop fraction
    // from the land cover data as a soft mix of ploughed soil, green and ripening crop
    if (crop > 0.01) {
        float cw = crop * soil;
        float c1 = groundBand(q + gBase, 0.004, 71.0, 3), c2 = groundBand(q + gBase, 0.0025, 77.0, 3);
        int ripe = biome == 8 || biome == 13 ? 25 : 3;
        w[2] = max(w[2] - crop * 0.45, 0.0);
        w[3] = max(w[3] - crop * 0.55, 0.0);
        w[22] += cw * (0.25 + 0.3 * smoothstep(0.45, 0.7, c1));
        w[2] += cw * (0.3 + 0.3 * smoothstep(0.55, 0.3, c2));
        w[ripe] += cw * (0.2 + 0.3 * smoothstep(0.45, 0.7, c2));
    }
    // forest floor: moss under boreal and mountain conifers, red soil in the tropics
    float conifer = biome == 6 ? 0.7 : biome == 5 ? 0.4 : 0.0;
    w[18] = w[0] * conifer;
    // (a share of red earth under tropical trees; the rest stays the dark litter it is)
    float tropic = (biome == 1 || biome == 2 || biome == 3 || biome == 14) ? 0.18 : 0.0;
    w[15] = w[0] * tropic;
    w[0] *= 1.0 - conifer - tropic;
    // grass: dry savanna grass and red soil, steppe soil, dry Mediterranean and desert grass
    float savanna = biome == 7 ? 0.7 : biome == 12 ? 0.5 : biome == 13 ? 0.6 : 0.0;
    float steppe = biome == 8 ? 0.45 : biome == 13 ? 0.3 : 0.0;
    float g = w[1] + w[2] + w[3];
    w[25] += g * savanna;
    w[24] += g * steppe;
    w[15] += biome == 7 ? g * 0.15 : 0.0;
    float keep = max(1.0 - savanna - steppe - (biome == 7 ? 0.15 : 0.0), 0.0);
    w[1] *= keep; w[2] *= keep; w[3] *= keep;
    // flat bare ground: sand and arid soil in deserts, red soil in the tropics, arid soil in
    // Mediterranean scrub, tundra stones and lichen in the Arctic (the mountains keep their scree)
    float bareFlat = w[7];
    // bare ground along the sea is a beach: sand, whatever the biome. Only by the water: low land
    // inland (all of south Florida is under 4 m) is not a beach, and sand there made white blots.
    if (sea && bed == 0.0) {
        float bch = bareFlat * coast;
        w[12] += bch * 0.85;
        w[7] -= bch * 0.85;
        bareFlat -= bch;
    }
    // A low island in a clear tropical sea (g.micro.w: an atoll's motu, a high island's shore
    // flat) is built of coral sand: its bare ground is that sand, white, and so is half of what
    // shows between its plants; not the red earth or the gravel of a continent.
    {
        float coral = clearSea() * (1.0 - smoothstep(4.0, 10.0, elev)) * (1.0 - bed);
        float moved = (w[7] + w[14] + w[15]) * coral + (w[0] + w[3]) * 0.15 * coral;
        w[7] *= 1.0 - coral; w[14] *= 1.0 - coral; w[15] *= 1.0 - coral;
        w[0] *= 1.0 - 0.15 * coral; w[3] *= 1.0 - 0.15 * coral;
        w[12] += moved;
        bareFlat *= 1.0 - coral;
    }
    // wet lowlands of the tropics and subtropics (the Everglades, mangrove swamps): bare ground is
    // grey marl and mud, not gravel
    float wetTrop = (biome == 9 && abs(degrees(asin(clamp(normalize(mat3(gl_WorldToObjectEXT) * up).z, -1.0, 1.0)))) < 31.0) || biome == 14 ? 1.0 : 0.0;
    w[20] += bareFlat * wetTrop * 0.65;
    // (a sand sea: dune sand; a stony desert: gravel (w[7], below) and bare tan soil, no sand:
    // the pale sand scan in drifts read from the air as blotches on it)
    w[13] = bareFlat * erg * (0.55 + 0.3 * nB);
    w[14] = bareFlat * (erg * (0.45 - 0.3 * nB) + stony * (0.42 + 0.3 * (nB - 0.5)) + hot * 0.4 + med * 0.8);
    w[15] += bareFlat * hot * 0.5;
    if (erg > 0.0) { w[13] += w[14] * erg; w[14] *= 1.0 - erg; }
    // (under a desert's trees the ground is still sand, with a little litter: not a forest's
    // dark floor)
    // (a stony desert's: its bare soil)
    if (desert > 0.5) { w[13] += 0.75 * w[0] * erg; w[14] += 0.75 * w[0] * stony; w[0] *= 0.25; }
    // (tundra: sedge, moss and dwarf shrubs over most of the ground, lichen and stones in patches)
    w[16] = bareFlat * arctic * 0.55 + moss * 0.08;
    w[17] = bareFlat * arctic * 0.35 + moss * 0.18;                               // lichen
    // (the "mossy forest floor" scan is grey-brown needles: the moss and sedge are the olive
    // mossy and uncut grass scans)
    w[1] += moss * 0.5;                                                           // moss, sedge
    w[2] += moss * 0.25;                                                          // sedge
    w[3] += moss * 0.1;
    w[7] *= max(1.0 - erg - stony * (0.58 - 0.3 * (nB - 0.5)) - hot * 0.9 - med * 0.8 - arctic * 0.9 - wetTrop * 0.65, 0.0);
    w[8] *= 1.0 - 0.6 * arctic;
    // towns: grey gravel (never the biome's red earth or sand), on dry land half the local soil
    // (towns without their buildings yet: yards of worn earth and grass; a little gravel)
    w[7] += built * 0.03 * (1.0 - 0.5 * dryLand) * soil;
    w[22] += built * 0.07 * soil;
    // wetlands and mangroves: mud
    float marsh = (biome == 9 || biome == 14) ? 0.6 : 0.25;
    w[20] = w[11] * marsh;
    w[11] *= 1.0 - marsh;
    // ice sheets and glaciers on gentle slopes; snow on steep ones
    float sheet = snow * smoothstep(0.25, 0.1, slope);
    w[19] = sheet * 0.8;
    w[6] -= sheet * 0.8;
    // Open ground is not one sward: stretches where the grass has dried, in soft drifts of
    // 60-200 m (no invented bare patches: bare ground is where the land cover data has it).
    {
        float dryP = smoothstep(0.35, 0.85, groundBand(q + gBase, 0.011, 59.0, 4)) * 0.3;
        float moved = (w[1] + w[2]) * dryP;
        w[1] *= 1.0 - dryP; w[2] *= 1.0 - dryP;
        w[3] += moved;
    }
    // Under water: silt and moss on lake and river beds; under the sea sand, but dark mud and
    // seagrass in ponds and sheltered shallows. Along the shore: sand (sea) or pebbles (lakes)
    // only where the land cover has bare ground at the water, a real beach; a shore of grass,
    // marsh or mangrove runs into the water as wet ground and mud, with no white rim.
    // (a coral island's shore is sand whatever the land cover has at the water)
    // (and a desert lake's: sand to the water, whatever grows by it)
    float sandy = max(max(smoothstep(0.06, 0.3, B.y), sea ? clearSea() : 0.0), desert);
    float beach = shore * sandy, muddy = shore * (1.0 - sandy);
    for (int l = 0; l < LAYERS; ++l) w[l] *= (1.0 - bed) * (1.0 - beach) * (1.0 - 0.55 * muddy);
    w[20] += 0.55 * muddy;
    if (sea) {
        float mudBed = 1.0 - smoothstep(1.0, 6.0, floorM);
        w[12] += beach + bed * (1.0 - 0.8 * mudBed);                              // sand
        w[20] += bed * 0.8 * mudBed;                                              // mud
    } else {
        w[9] += bed * (0.45 + 0.4 * nA) * (1.0 - desert);                         // riverbed
        // (a desert lake's shore is the desert's sand, not a pebble beach: a dark rim round
        // the water in pale dunes)
        // (and its bed is the same sand going on under the water: silt, moss and pale stones
        // began at a line where the sand stopped)
        w[10] += (bed * (0.55 - 0.4 * nA) + beach) * (1.0 - desert);              // pebbles
        w[13] += (bed + beach) * desert;
    }
    // A coral island's beach: clean sand from the water up to where the plants begin, 10-25 m
    // of it, whatever the 10 m land cover makes of so narrow a strip.
    if (sea && bed == 0.0) {
        // (it gives way to the plants by degrees: tongues and islands of sand in the first
        // grass, tufts out on the sand, over some metres)
        float edge = coast + (groundBand(q + gBase, 0.11, 13.0, 3) - 0.5) * 0.7 + (groundBand(q, 0.9, 5.0, 2) - 0.5) * 0.3;
        float strand = clearSea() * smoothstep(0.15, 0.95, edge);
        for (int l = 0; l < LAYERS; ++l) w[l] *= 1.0 - strand;
        w[12] += strand;
    }
    // the three strongest layers
    int L[3] = int[3](0, 0, 0);
    float W[3] = float[3](-1.0, -1.0, -1.0);
    for (int l = 0; l < LAYERS; ++l) {
        float v = w[l];
        if (v > W[0]) { W[2] = W[1]; L[2] = L[1]; W[1] = W[0]; L[1] = L[0]; W[0] = v; L[0] = l; }
        else if (v > W[1]) { W[2] = W[1]; L[2] = L[1]; W[1] = v; L[1] = l; }
        else if (v > W[2]) { W[2] = v; L[2] = l; }
    }
    // nothing left: grass, never black (in a desert sand: what the map has as water and is
    // not, tiles.rs water_field, was green squares in the dunes)
    if (W[0] <= 0.0) { W[0] = 1.0; L[0] = desert > 0.5 ? 13 : 2; }
    float sum = max(W[0], 0.0) + max(W[1], 0.0) + max(W[2], 0.0);
    vec3 alb = vec3(0.0);
    vec2 nxy = vec2(0.0);
    ao = 0.0;
    uint mask = floatBitsToUint(gg.params.w); // a bit mask stored as float bits (26 layers)
    // Use the geometric mean of the two projected axes at grazing angles.
    float sampleWidth = groundSpan;
    bool near = sampleWidth < GT;
    HexTile hx;
    if (near) hx = hexTile(q / GT);
    // A scan is 2 m of ground: seen from more than a few metres up its detail is smaller than a
    // pixel and the land was a flat tint. So each scan is laid a second time, 5.3 times larger
    // (11 m, turned, and bent by noise so that its repeat never lines up): its light and dark,
    // its stones and tufts, read as clumps and patches of 1-5 m from the air, and it modulates the
    // fine laying (colour over the scan's own mean). The two together hold from the ground to a
    // few hundred metres; beyond, the noise fields below.
    const float MACRO = 5.3;
    vec2 qm = mat2(0.8, 0.6, -0.6, 0.8) * (q + (vec2(groundBand(q + gBase, 0.06, 5.0, 2), groundBand(q + gBase, 0.06, 31.0, 2)) - 0.5) * 9.0) / (GT * MACRO);
    // (laid as the fine one is, in hexagons each turned its own way: laid plain, its repeat
    // every 11 m was a quilt of the same bumps over a rock face or a snowfield)
    // (only for the scans it is used with, below: not the blade scans)
    bool hard = false;
    for (int k = 0; k < 3; ++k) {
        int l = L[k];
        if (W[k] > 0.0 && !(l == 1 || l == 2 || l == 3 || l == 11 || l == 25)) hard = true;
    }
    HexTile hm;
    if (hard) hm = hexTile(qm + 37.0);
    // And a third time, 31 times larger (63 m, turned the other way, bent over a longer reach):
    // its light and dark alone, as the drifts of 5-30 m that the land shows from a hill or the
    // air, where the second laying has shrunk under a pixel in its turn.
    const float MACRO2 = 31.0;
    vec2 qm2 = mat2(0.6, -0.8, 0.8, 0.6) * (q + (vec2(groundBand(q + gBase, 0.011, 15.0, 2), groundBand(q + gBase, 0.011, 51.0, 2)) - 0.5) * 60.0) / (GT * MACRO2);
    // Where two materials meet, the higher (brighter, less occluded) parts of each stand through
    // the other: grass tufts over soil, stones through sand; not a cross-fade (near only: from far
    // a pixel holds both).
    float sharpP = mix(4.0, 1.0, smoothstep(0.15, 2.5, footprint));
    vec3 cols[3];
    vec2 nrms[3];
    float aos[3], wts[3];
    float wsum = 0.0;
    for (int k = 0; k < 3; ++k) {
        cols[k] = vec3(0.0); nrms[k] = vec2(0.0); aos[k] = 1.0; wts[k] = 0.0;
        if (W[k] <= 0.0) continue;
        float wk = W[k] / max(sum, 1e-4);
        int l = L[k];
        vec3 c;
        vec2 nn = vec2(0.0);
        float o = 1.0, rel = 1.0;
        if ((mask & (1u << uint(l))) == 0u) {
            c = l == 6 ? vec3(0.8) : (l == 4 || l == 5) ? vec3(0.15, 0.14, 0.12) : vec3(0.08, 0.09, 0.05);
        } else {
            float texel = GT / float(textureSize(groundTex[l * 3], 0).x);
            float lod = max(log2(max(sampleWidth, 1e-6) / texel), 0.0);
            if (near) {
                c = sampleGroundScan(l, hx, lod, sampleWidth, nn, o);
                nn *= 1.0 - smoothstep(0.4, GT, sampleWidth);
                o = mix(o, 1.0, smoothstep(0.4, GT, sampleWidth));
            } else {
                c = textureLod(groundTex[l * 3], q / GT, lod).rgb;
            }
            vec3 mean = max(textureLod(groundTex[l * 3], vec2(0.5), 20.0).rgb, vec3(0.004));
            bool blades = l == 1 || l == 2 || l == 3 || l == 11 || l == 25;
            // (blade scans a level and a half blurred: a grass blade five times its size is straw
            // laid with a brush; blurred, the same picture is the sward's clumps and thin places)
            float lodM = max(log2(sampleWidth / (texel * MACRO)), 0.0) + (blades ? 1.5 : 0.0);
            // (the blade scans, blurred and faint, show no repeat: one sample of theirs)
            vec3 macro = blades ? textureLod(groundTex[l * 3], qm, lodM).rgb / mean
                : (textureLod(groundTex[l * 3], hm.uv[0], lodM).rgb * hm.w[0] + textureLod(groundTex[l * 3], hm.uv[1], lodM).rgb * hm.w[1]
                   + textureLod(groundTex[l * 3], hm.uv[2], lodM).rgb * hm.w[2]) / mean;
            // (its light and dark, its colour shifts at half)
            float ml = dot(macro, vec3(0.3, 0.59, 0.11));
            // (contrast put back that the blur took: a blurred scan is nearly its mean)
            if (blades) { ml = 1.0 + (ml - 1.0) * 2.2; macro = vec3(1.0) + (macro - 1.0) * 2.2; }
            // (from near, a blade five times its size is still a brush stroke: the laying comes
            // in as the ground recedes)
            c *= clamp(mix(vec3(1.0), mix(vec3(ml), macro, 0.5), blades ? mix(0.15, 0.45, smoothstep(0.012, 0.07, footprint)) : 1.2), 0.5, 1.8);
            // (well blurred and faint: a scan's stones blown up 31 times, sharp, are a cow's hide)
            float ml2 = dot(textureLod(groundTex[l * 3], qm2, max(log2(sampleWidth / (texel * MACRO2)), 0.0) + 4.0).rgb / mean, vec3(0.3, 0.59, 0.11));
            c *= clamp(1.0 + (ml2 - 1.0) * 0.6, 0.85, 1.18);
            // (the grass scans are a lawn's green; open country's sward is duller and more olive)
            if (blades) c = mix(vec3(dot(c, vec3(0.3, 0.59, 0.11))), c, 0.8) * vec3(0.95, 0.98, 0.9);
            rel = dot(c, vec3(0.3, 0.59, 0.11)) / dot(mean, vec3(0.3, 0.59, 0.11));
            c *= GAIN[l];
            if (l == 7) c = mix(c, vec3(dot(c, vec3(0.33))), 0.7) * mix(1.1, 0.62, built); // grey the reddish gravel scan (towns: worn, darker)
            // (a stony desert's gravel: tan-brown stones on tan soil, not the grey of a river's)
            if (l == 7 && stony > 0.0) c = mix(c, vec3(dot(c, vec3(0.3, 0.59, 0.11))) * vec3(1.32, 0.98, 0.7) * 0.82, stony);
            // (and its rock: dark red-brown, the desert varnish on its hills)
            if ((l == 4 || l == 5) && stony > 0.0) c = mix(c, vec3(dot(c, vec3(0.3, 0.59, 0.11))) * vec3(1.3, 0.9, 0.7) * 0.72, 0.8 * stony);
            // the arid soil scan is a saturated brick red: dusty red-brown earth instead
            if (l == 14) c = mix(c, vec3(dot(c, vec3(0.3, 0.59, 0.11))) * vec3(1.25, 0.95, 0.7), 0.55) * 0.85;
            // (a stony desert's soil: tan-brown, salmon at most; the brick red is a savanna's)
            if (l == 14 && stony > 0.0) c = mix(c, vec3(dot(c, vec3(0.3, 0.59, 0.11))) * vec3(1.34, 0.96, 0.7) * 0.86, 0.8 * stony);
            // (mud: a warm grey-brown, not slate)
            if (l == 20) c = mix(c, vec3(dot(c, vec3(0.3, 0.59, 0.11))) * vec3(1.14, 0.98, 0.8), 0.6) * 0.62;
            // the ploughed-soil scan as plain bare earth: grey-brown
            if (l == 22) c = mix(c, vec3(dot(c, vec3(0.3, 0.59, 0.11))) * vec3(1.12, 0.98, 0.82), 0.4) * 0.5;
            // living ground is never one green: yellower and drier, bluer and lusher, in drifts
            // of ~15 m and ~120 m (grasses, moss, marsh, the forest floor's herbs)
            if (l <= 3 || l == 11 || l == 18 || l == 24 || l == 25) {
                float hv = groundBand(q + gBase, 0.07, float(l) * 3.1, 3) * 0.55 + groundBand(q + gBase, 0.0085, float(l) * 7.7, 3) * 0.45;
                c *= mix(vec3(1.08, 1.02, 0.86), vec3(0.93, 0.99, 1.02), smoothstep(0.2, 0.8, hv));
            }
            // Dune sand: grains of one size, sorted by the wind, of one colour. The scan's
            // pebbles, clods and stains are not in it; only its grain, from very near.
            if (l == 13 && erg > 0.0) {
                float grain = clamp(rel, 0.8, 1.2);
                c = mix(c, sandSea().xyz * mix(1.0, grain, 0.35 * (1.0 - smoothstep(0.003, 0.02, footprint))), erg);
                nn *= 1.0 - erg; o = mix(o, 1.0, erg); rel = mix(rel, 1.0, erg);
            }
        }
        cols[k] = c; nrms[k] = nn; aos[k] = o;
        wts[k] = pow(wk * (0.35 + 0.65 * clamp(rel * (0.6 + 0.4 * o), 0.0, 2.0)), sharpP);
        wsum += wts[k];
    }
    for (int k = 0; k < 3; ++k) {
        float wk = wts[k] / max(wsum, 1e-9);
        alb += cols[k] * wk;
        nxy += nrms[k] * wk;
        ao += aos[k] * wk;
    }
    // What the three layers are: sward (grass and herbs) or sand.
    float sward = 0.0, sandW = 0.0, dune = 0.0;
    for (int k = 0; k < 3; ++k) {
        float wk = wts[k] / max(wsum, 1e-9);
        int l = L[k];
        if (l == 1 || l == 2 || l == 3 || l == 11 || l == 24 || l == 25) sward += wk;
        if (l == 12 || l == 13) sandW += wk;
        if (l == 13) dune += wk * erg;
    }
    sandW *= 1.0 - dune; // (a dune's sand has its own ripples, below)
    if (sward > 0.02 && bed == 0.0) {
        // Grass beyond its blades. Past ~100 m the scans' blades are smaller than a pixel and
        // the plants that stand on the ground near the camera are no longer drawn: what open
        // grassland shows from there is its tussocks (taller, darker, each with the shade in
        // it) in a shorter, paler, drier sward, and patches of the one and the other 3-10 m
        // across. Each comes in as what is finer goes under a pixel, and goes in its turn.
        float in1 = smoothstep(0.03, 0.11, footprint) * (1.0 - smoothstep(0.5, 1.6, footprint));
        float in2 = smoothstep(0.1, 0.45, footprint) * (1.0 - smoothstep(3.0, 9.0, footprint));
        // (and from kilometres off: stretches of 30-100 m, grazed short and pale or grown rank
        // and dark, soft-edged, of no one size)
        float in3 = smoothstep(0.8, 3.0, footprint) * (1.0 - smoothstep(30.0, 90.0, footprint));
        if (in3 > 0.01) {
            // (a smooth rise and fall of tone over many sizes: nothing with an edge, which reads
            // as blotches on a hide)
            float far = groundBand(q + gBase, 0.021, 61.0, 4) * 0.6 + groundBand(q + gBase, 0.0075, 23.0, 3) * 0.4;
            alb *= 1.0 + (0.5 - far) * 0.5 * in3 * sward;

        }
        if (in1 + in2 > 0.01) {
            vec3 a1 = vnoiseD(q * 0.95 + 13.0), a2 = vnoiseD(q * 2.3 + 5.0);
            float tuft = smoothstep(0.47, 0.66, a1.x * 0.6 + a2.x * 0.4);
            float patches = groundBand(q, 0.2, 41.0, 4);
            float k1 = in1 * sward, k2 = in2 * sward;
            alb *= mix(1.0, mix(1.17, 0.6, tuft), k1) * (1.0 + (0.5 - patches) * 0.45 * k2);
            alb = mix(alb, alb * vec3(1.12, 1.02, 0.8), 0.3 * k1 * (1.0 - tuft));
            // (a tussock stands a hand or two over the sward: the light catches its side)
            nxy -= (a1.yz * 0.57 + a2.yz * 0.92) * 0.2 * k1 * tuft * (1.0 - tuft) * 4.0;
        }
    }
    if (sandW > 0.02) {
        // Sand is not a sheet of one white: wind ripples a hand apart (seen from near), damp
        // and dry in patches of a few metres, a scatter of shell and weed.
        float close = 1.0 - smoothstep(0.012, 0.04, footprint);
        // (rippled only in fields a few metres across, where the wind has had the sand to
        // itself; their run turns from field to field; trodden and smooth between)
        // (one of two set runs: a run that turns from spot to spot breaks the ripples up, as
        // in the dunes below)
        vec2 run = groundBand(q + gBase, 0.02, 17.0, 2) > 0.5 ? vec2(0.83, 0.56) : vec2(-0.37, 0.93);
        float fieldR = smoothstep(0.4, 0.58, groundBand(q, 0.21, 71.0, 3));
        float ph = dot(q, run) * 46.0 + groundBand(q, 1.3, 3.0, 2) * 14.0;
        alb *= 1.0 + 0.045 * sin(ph) * close * sandW * fieldR;
        nxy += run * (0.14 * cos(ph) * close * sandW * fieldR);
        // (and never one white: the grain's own speckle, coral rubble and husk in a scatter)
        alb *= 1.0 + (groundBand(q, 9.0, 5.0, 2) - 0.5) * 0.16 * close * sandW;
        alb *= mix(1.0, mix(0.8, 1.06, smoothstep(0.3, 0.7, groundBand(q, 0.33, 9.0, 3))), 0.8 * sandW);

    }
    // Large-scale variation, so the land is not one flat colour from high up either: lighter and
    // darker over ~20 m and ~125 m (growth, moisture), and broad drifts of ~700 m. Gently: strong
    // brightness noise reads as stains.
    if (dune > 0.02 && bed == 0.0) {
        // A dune's surface. The wind lays it in ripples a hand apart, their crests across the
        // wind, forking and joining; over them, low sand waves a few paces apart. The lee face,
        // where the sand slides at its angle of rest, is smooth. The wind's quarter turns only
        // over kilometres.
        // The ripples are the micro ground's own (globe/micro.rs relief, kind 3: real relief
        // out to some metres from the camera): one to its 16 cm square along the diagonal,
        // counted from the camera's place within a square, so that here, beyond the squares,
        // they run on in step with them. One run everywhere: a run that turned from spot to
        // spot threw the count out and broke the ripples into squares.
        float lee = 1.0 - smoothstep(0.105, 0.15, slope);
        // (they go before a pixel holds a third of one: seen along the ground a pixel
        // holds far more of it than across, and ripples a pixel wide are rings and moire)
        float fpR = footprint / max(dot(n, -gl_WorldRayDirectionEXT), 0.12);
        // (to two pixels a ripple: nearer than that they were gone a few steps from the
        // camera, and the sand beyond was a bare sheet)
        // (and by degrees, over a long way: the same ripples growing fainter, never a line
        // where they stop or where another pattern takes over)
        float r1 = 1.0 - smoothstep(0.016, 0.075, fpR);
        vec3 pc = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT; // (east, up, south of the camera)
        const vec2 RUN = vec2(0.70710678, 0.70710678);
        if (r1 > 0.0) {
            float e = sandSquare().x + pc.x, nn = sandSquare().y - pc.z;
            float cyc = fract((e + nn + 0.0056 * sin(39.27 * (e - nn))) / 0.16);
            // (the long windward side and the short, steep lee: micro.rs RIPPLE, RIPPLE_STOSS)
            const float S = 0.72;
            float rise = cyc < S ? 0.5 * 3.14159265 / S * sin(3.14159265 * cyc / S) : -0.5 * 3.14159265 / (1.0 - S) * sin(3.14159265 * (cyc - S) / (1.0 - S));
            float prof = cyc < S ? 0.5 - 0.5 * cos(3.14159265 * cyc / S) : 0.5 + 0.5 * cos(3.14159265 * (cyc - S) / (1.0 - S));
            // (none on the wet sand at a lake's edge: it is smooth)
            float amp = r1 * lee * dune * (1.0 - shore);
            nxy -= RUN * (0.006 / 0.11314 * rise * amp);
            // (their troughs and lee sides darker, as the real relief near the camera has them
            // by its own shade)
            alb *= 1.0 + 0.2 * (prof - 0.62) * amp;
        }
        float r2 = smoothstep(0.08, 0.2, fpR) * (1.0 - smoothstep(0.6, 1.3, fpR));
        if (r2 > 0.0) nxy += RUN * (0.04 * cos(dot(q, RUN) * 2.7 + groundBand(q, 0.05, 11.0, 3) * 16.0) * r2 * lee * dune * (0.5 + groundBand(q, 0.03, 5.0, 2)));
    }
    gSand = bed == 0.0 ? dune : 0.0;
    float nC = groundBand(q + gBase, 0.0014, 29.0, 3);
    // (a dune's sand is of one tone: only a breath of the broadest drift)
    alb *= mix(mix(0.87, 1.12, nB) * mix(0.93, 1.07, nA) * mix(0.94, 1.06, nC), mix(0.97, 1.03, nC), dune);
    ao = mix(1.0, ao, 0.8);
    // east in Earth axes, into the camera frame the instance is placed in
    vec3 upE = normalize(mat3(gl_WorldToObjectEXT) * up);
    vec3 T = normalize(mat3(gl_ObjectToWorldEXT) * normalize(cross(vec3(0.0, 0.0, 1.0), upE) + vec3(1e-4, 0.0, 0.0)));
    vec3 Bt = cross(n, T);
    T = cross(Bt, n);
    n = normalize(T * nxy.x + Bt * nxy.y + n * sqrt(max(1.0 - dot(nxy, nxy), 0.05)));
    return alb;
}


// One ground scan's colour at uvm (metres), as groundMaterial reads it (hex-tiled near, plain far).
vec3 scanColor(int l, vec2 uvm, float footprint, vec3 fallback) {
    if ((floatBitsToUint(gg.params.w) & (1u << uint(l))) == 0u) return fallback;
    float texel = GT / float(textureSize(groundTex[l * 3], 0).x);
    float lod = max(log2(footprint / texel), 0.0);
    vec3 c;
    if (footprint < 4.0) {
        HexTile hx = hexTile(uvm / GT);
        c = vec3(0.0);
        for (int i = 0; i < 3; ++i) c += textureLod(groundTex[l * 3], hx.uv[i], lod).rgb * hx.w[i];
    } else {
        c = textureLod(groundTex[l * 3], uvm / GT, lod).rgb;
    }
    return c * GAIN[l];
}

// Land colour until the land-cover data arrives (milestone 3: ESA WorldCover + RESOLVE biomes):
// a neutral stand-in from latitude and elevation only, so the relief can be judged.
vec3 landAlbedo(float lat, float elev, float slope) {
    float a = abs(lat);
    vec3 c = vec3(0.06, 0.08, 0.045);
    c = mix(c, vec3(0.24, 0.20, 0.14), smoothstep(14.0, 22.0, a) * (1.0 - smoothstep(32.0, 40.0, a)));
    c = mix(c, vec3(0.05, 0.065, 0.04), smoothstep(52.0, 58.0, a));
    c = mix(c, vec3(0.12, 0.11, 0.09), smoothstep(64.0, 70.0, a));
    c = mix(c, vec3(0.14, 0.13, 0.12), smoothstep(0.2, 0.45, slope));
    // ice sheets (Antarctica, Greenland) and snow on the high mountains
    float snowline = mix(5800.0, 600.0, smoothstep(30.0, 70.0, a));
    float ice = max(smoothstep(snowline, snowline + 500.0, elev) * (1.0 - smoothstep(0.35, 0.6, slope)),
                    smoothstep(62.0, 70.0, a) * smoothstep(800.0, 1500.0, elev));
    ice = max(ice, smoothstep(-64.0, -66.0, lat) * step(1.0, elev));
    return mix(c, vec3(0.78, 0.8, 0.84), ice);
}

// Linear-light crown colour after the last explicit trees thin out.
// Apply the fallback to all ecoregions, including those without a regional mix.
vec3 canopyAlbedo(int biome, int sub) {
    if (sub == 1) return vec3(0.024, 0.047, 0.019);
    if (sub == 2) return vec3(0.034, 0.050, 0.020);
    if (sub == 4) return vec3(0.026, 0.046, 0.019);
    if (sub == 5) return vec3(0.018, 0.036, 0.024);
    if (sub == 6) return vec3(0.022, 0.040, 0.024);
    if (sub == 9) return vec3(0.026, 0.040, 0.018);
    if (sub == 12) return vec3(0.030, 0.045, 0.022);
    if (sub == 14) return vec3(0.020, 0.040, 0.018);
    if (biome == 1 || biome == 14) return vec3(0.024, 0.049, 0.021);
    if (biome == 3 || biome == 5 || biome == 6) return vec3(0.024, 0.043, 0.029);
    if (biome == 2 || biome == 7 || biome == 12 || biome == 13) return vec3(0.048, 0.059, 0.027);
    return vec3(0.040, 0.062, 0.024);
}

// Small plants fade by camera distance (impostor.rint and catalog.rs).
// Carry their average shade and hue into the ground across the same range.
vec3 openVegetation(vec3 soil, vec4 A, vec2 C, int biome, int sub, float t, float snow, vec2 q) {
    if (t <= 220.0 || sub >= 15 || biome == 9 || biome == 13 || biome == 14) return soil;
    float open = clamp(A.z + 0.7 * A.y + C.y, 0.0, 1.0);
    if (open <= 0.01) return soil;
    float grass = smoothstep(220.0, 385.0, t);
    float shrub = smoothstep(330.0, 650.0, t);
    float faded = mix(grass, shrub, clamp(A.y / open, 0.0, 1.0));
    float field = groundBand(q, 0.011, 21.0, 3);
    float clumps = groundBand(q, 0.29, 37.0, 2);
    vec3 response = vec3(0.81, 0.88, 0.76);
    if (biome == 11) response = vec3(0.57, 0.69, 0.49);
    if (biome == 8) response = vec3(0.73, 0.82, 0.67);
    if (biome == 7 || biome == 10 || biome == 12) response = vec3(0.91, 0.93, 0.84);
    float weight = open * faded * (1.0 - snow);
    vec3 unresolved = response * (1.0 + 0.34 * (field - 0.5) + 0.38 * (clumps - 0.5));
    return soil * mix(vec3(1.0), unresolved, weight);
}

void main() {
    Verts V = Verts(table.vtx[gl_InstanceCustomIndexEXT]);
    Indices I = Indices(packUint2x32(gg.addr.xy));
    uint k = gl_PrimitiveID * 3u;
    uvec3 tri = uvec3(I.i[k], I.i[k + 1u], I.i[k + 2u]);
    vec3 w = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
    vec3 n = vec3(0.0);
    float elev = 0.0;
    vec4 A = vec4(0.0), B = vec4(0.0), C = vec4(0.0);
    vec2 uvm = vec2(0.0);
    int biome = 0;
    ivec3 vertexSub;
    vec3 crownSum = vec3(0.0);
    float bw = -1.0, covW = 0.0;
    for (int c = 0; c < 3; ++c) {
        uint b = tri[c] * 12u;
        vec4 c9 = unpackUnorm4x8(floatBitsToUint(V.v[b + 9u]));
        // Categorical IDs must never be interpolated. Average their actual
        // crown colours, weighted by the wooded area of each vertex.
        int cat = int(c9.w * 255.0 + 0.5);
        int sub = (cat >> 4) | ((int(c9.z * 255.0 + 0.5) & 127) << 4);
        vertexSub[c] = sub;
        if (w[c] > bw) {
            bw = w[c];
            biome = cat & 15;
            gSub = sub;
        }
        vec4 a = unpackUnorm4x8(floatBitsToUint(V.v[b + 7u]));
        if (gl_HitTEXT > 0.5 * THIN_NEAR)
            crownSum += canopyAlbedo(cat & 15, sub) * (w[c] * a.x);
        // (the land cover flag: the byte's top bit, weighed as the whole byte was)
        covW += (c9.z > 0.5 ? 1.0 : 0.0) * w[c];
        n += vec3(V.v[b + 3u], V.v[b + 4u], V.v[b + 5u]) * w[c];
        elev += V.v[b + 6u] * w[c];
        A += a * w[c];
        B += unpackUnorm4x8(floatBitsToUint(V.v[b + 8u])) * w[c];
        C += c9 * w[c];
        uvm += vec2(V.v[b + 10u], V.v[b + 11u]) * w[c];
    }
    vec2 tuv = vertUV(tri.x) * w.x + vertUV(tri.y) * w.y + vertUV(tri.z) * w.z;
    float cellM = V.v[NVERT * 12u];
    float sd = shoreDist(V, tuv);
    float level = waterLevel(V, tuv);
    bool hasLevel = abs(level) < 1e6;
    // tile-local (Earth axes) -> world (the camera frame: the instance rotates)
    n = normalize(mat3(gl_ObjectToWorldEXT) * n);
    float t = gl_HitTEXT;
    vec3 p = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * t;
    vec3 up = normalize(p - gg.planet.xyz);
    if (dot(n, up) < 0.0) n = -n;
    vec3 ng = n;
    // `up` is in the camera frame (east / up / south at the camera); latitude, the elevation grid
    // and east / north need Earth axes: the instance's inverse rotation takes it there.
    vec3 upE = normalize(mat3(gl_WorldToObjectEXT) * up);
    float lat = degrees(asin(clamp(upE.z, -1.0, 1.0)));
    gBase = round((faceArc(upE) - uvm) / 131072.0) * 131072.0;
    float footprint = t * gg.misc.x;
    groundSpan = footprint * inversesqrt(max(abs(dot(n, gl_WorldRayDirectionEXT)), 0.05));
    // the mapped shoreline is 10 m pixels made smooth: break it with Earth-fixed noise
    // (less of it round a desert lake: a still pool in sand has an even shore, and what broke
    // up a rocky lakeside cut this one into teeth)
    sd += ((groundBand(uvm + gBase, 0.07, 0.0, 3) - 0.5) * 4.0 + (groundBand(uvm, 0.4, 5.0, 2) - 0.5) * 1.2) * min(1.0, 8.0 / max(cellM, 1.0)) * (biome == 13 ? 0.3 : 1.0);
    bool cover = covW > 0.5;
    // Water: the field is the distance to the drawn water (tiles.rs water_field: mapped water
    // whose ground lies below the level), so it decides alone; the surface is flat at the level.
    float above = hasLevel ? elev - level : 0.0; // height of the ground over the water level
    // The 10 m land map often classifies exposed beach as open water. Carry
    // adjoining bare sand to the waterline, excluding rocky and vegetated shores.
    bool seaSide = elev < 4.0 && elevAt(elevUV(upE), 3.0) < 0.5;
    float openBeach = 0.0;
    if (seaSide && abs(sd) < 38.0 && footprint < 32.0) {
        float plants = dot(A, vec4(1.0, 0.7, 0.65, 1.0)) + C.x + B.x;
        float openBank = (1.0 - smoothstep(0.16, 0.56, plants)) * smoothstep(0.83, 0.97, dot(n, up));
        openBeach = openBank * smoothstep(0.04, 0.40, B.y + B.w) * (1.0 - smoothstep(12.0, 32.0, footprint));
        if (abs(sd) < 3.0 && openBeach > 0.0) {
            sd -= openBeach * surfRunup(uvm, surfEnergy(), g.extra.w) * (1.0 - smoothstep(1.6, 3.0, abs(sd)));
        }
    }
    bool water = sd < 0.0;
    bool lake = water && (hasLevel ? level > 0.5 : elev > 0.5); // a water surface above sea level
    // (not the sea itself where the heights have it a metre or two up: a reef flat, a lagoon,
    // a tide. One tile's level said lake and the next one's sea, and the two waters met along
    // the tiles' edges in a line.)
    // (round a tropical ocean island any water within 3 m of sea level is the lagoon: the
    // blurred relief there is the island's own mountain, not the sea's)
    if (lake && (hasLevel ? level : elev) < 3.0 && (elevAt(elevUV(upE), 3.0) < 0.5 || clearSea() > 0.3 || elevSmooth(elevUV(upE)) < 1.0)) lake = false;
    // Where the tile mesh is coarser than the data (far away), coastline and relief come from the
    // elevation grid per pixel instead (geometry cells ~ t / 160 m, see tiles.rs SPLIT_K).
    float cell = t / 160.0;
    float wTex = smoothstep(0.7, 2.0, cell / TEXEL_M);
    if (wTex > 0.0) {
        float coslat = max(sqrt(1.0 - upE.z * upE.z), 0.02);
        float lod = max(log2(footprint / (TEXEL_M * coslat)), 0.0);
        vec2 uv = elevUV(upE);
        vec2 texel = vec2(1.0 / 21600.0, 1.0 / 10800.0) * exp2(lod);
        float h0 = elevAt(uv, lod);
        float hE = elevAt(uv + vec2(texel.x, 0.0), lod), hW = elevAt(uv - vec2(texel.x, 0.0), lod);
        float hN = elevAt(uv - vec2(0.0, texel.y), lod), hS = elevAt(uv + vec2(0.0, texel.y), lod);
        vec3 east = normalize(mat3(gl_ObjectToWorldEXT) * cross(vec3(0.0, 0.0, 1.0), upE));
        vec3 north = cross(up, east);
        float dx = 2.0 * texel.x * 2.0 * PI * R_GROUND * coslat;
        float dy = 2.0 * texel.y * PI * R_GROUND;
        vec3 nt = normalize(up - east * max(hE, 0.0) / dx + east * max(hW, 0.0) / dx - north * max(hN, 0.0) / dy + north * max(hS, 0.0) / dy);
        n = normalize(mix(n, nt, wTex));
        if (wTex > 0.5 && !cover) water = h0 < 0.0;
        elev = mix(elev, h0, wTex);
    }
    float ao = 1.0;
    vec3 alb;
    // Water depth: the bed shelves off the shore, then (sea) the sea floor from ETOPO. The field
    // only reaches +-16 cells (38 m on the finest tiles), so the shelf reaches full visual depth
    // within that: tiles of every size agree, no seams. main.rgen shades the water over this bed.
    float depth = 0.0, lagoonK = 0.0, floorW = 0.0;
    if (water) {
        float d = -sd;
        float floorE = max(-elevSmooth(elevUV(upE)), 0.0);
        // A tropical island's lagoon (g.micro.w: clear ocean water round the camera, and the sea
        // floor not far down): the 1.8 km depth soundings know nothing of it. Sand flats a
        // metre or two under the surface, with pools and channels of 10-25 m between them, in
        // patches of a few hundred metres.
        if (!lake && g.micro.w > 0.0) {
            // (the soundings are 1.8 km apart: between a motu and its island they blend the
            // lagoon with the ocean outside the reef, and read a few hundred metres)
            lagoonK = g.micro.w * (1.0 - smoothstep(150.0, 600.0, floorE));
            float pat = groundBand(uvm + gBase, 0.0016, 5.0, 3) * 0.55 + groundBand(uvm + gBase, 0.0075, 19.0, 3) * 0.3 + groundBand(uvm + gBase, 0.04, 3.0, 2) * 0.15;
            // (flats of 1-3 m over most of it, shelving by degrees into pools of up to 16 m)
            float deepK = smoothstep(0.46, 0.8, pat);
            // (as the satellite has this lagoon: pale sand flats under a metre of water over
            // much of it, turquoise where it is a few metres, blue in the pools)
            floorE = mix(floorE, 0.6 + 1.6 * smoothstep(0.15, 0.45, pat) + 4.5 * smoothstep(0.42, 0.64, pat) + 13.0 * deepK * deepK, lagoonK);
        }
        floorW = floorE;
        float lagoonFloor = floorE;
        // (both reach full depth within 30 m: the finest tiles' field reaches 37 m, so tiles of
        // every size agree, no seams)
        depth = lake ? min(max(d, 0.0) * 0.6, 18.0) : max(min(max(d, 0.0) * 0.4, 12.0), floorE * smoothstep(15.0, 30.0, d));
        // (an oasis's lake in the dunes is a few metres of water in a hollow of sand)
        if (lake && biome == 13) depth = mix(depth, min(max(d, 0.0) * 0.16, 3.5), sandSea().w);
        // (a lagoon shelves gently to its own floor: not the open coast's 12 m in 30 m, which
        // left a strip of turquoise along the beach and deep blue beyond it)
        depth = max(max(depth, -above), 0.02); // (the shallows fade to the shore that is seen)
        // A lagoon shelves gently from nothing at the sand to its own floor: not the open
        // coast's 12 m in 30 m, and not the ocean floor that the terrain's mesh has under it
        // (which some tiles know the depth of and others do not: taken after it, the lagoon
        // ended along the tiles' edges in steps).
        // (to its floor within 30 m of the shore, as far as every tile's shore distance reaches:
        // further, a coarser tile knew a greater distance than a finer one and the pools were
        // deeper in it, a seam along the tiles' edge)
        // (40 m at most from outside it: one tile has the ocean floor's hundreds of metres
        // there and its neighbour the shelf's twelve, and part-way into the lagoon the two
        // showed as a seam)
        if (lagoonK > 0.0) {
            // (what it is mixed with outside the lagoon is the same whichever tile draws it:
            // the soundings' depth, 12 to 40 m; a tile's own figure only where the lagoon ends)
            float lag = max(0.03 + (lagoonFloor - 0.03) * pow(smoothstep(0.0, 30.0, d), 1.4), 0.02);
            float outer = clamp(max(-elevSmooth(elevUV(upE)), 0.0), 12.0, 40.0);
            depth = mix(depth, mix(outer, lag, lagoonK), smoothstep(0.0, 0.2, lagoonK));
            // (the bed lies its depth under the surface: with the surface on the mesh itself
            // the waves' troughs fall behind the mesh, only their crests are found, and the
            // water shows them as pale wavy bands)
            // (exactly: where the coarse soundings are below the sea a vertex has their depth, and
            // where they are not, none: the surface stood 2 m over the mesh on one side of a
            // sounding's cell and 15 m on the other, a straight seam in the water)
            above = mix(above, -depth, smoothstep(0.0, 0.2, lagoonK));
        }
    }
    float nW0 = groundBand(uvm, 0.3, 71.0, 2); // breaks up the wet strip
    // the strip along the water: pebbles, and wet (darker) right at the waterline
    float band = max(2.5 * (0.4 + 1.2 * nW0), footprint * 1.5);
    // (inside the mapped water but above the level: by the height over the water)
    float shore = water ? 0.0 : 1.0 - smoothstep(band * 0.25, band, sd);
    // Snow, where the climate has it lying (snow.glsl: the place's temperature from its latitude,
    // longitude and height and the time of year). The snowline is not a contour: slopes that face
    // the pole keep their snow longer and lower than those that face the sun, and it ends in
    // patches and tongues (hollows and drifts hold it, knolls lose it first). Cliffs shed it, the
    // waterline is wet and bare, and a cold desert gets too little for more than a dusting.
    // (Worked out before the ground itself: what lies wholly under snow needs none of its scans.)
    float snowS = 0.0, snowClim = 0.0;
    bool ice = false;
    vec3 east = vec3(1.0, 0.0, 0.0), north = vec3(0.0, 0.0, -1.0);
    if (g.snow.w > 0.5 && (!water || lake)) {
        vec2 Tc = climateTemp(lat, degrees(atan(upE.y, upE.x)), elev, g.snow.z);
        if (snowCover(Tc - 6.0) > 0.0) {
            float fBig = 1.0 - smoothstep(60.0, 250.0, footprint), fFine = 1.0 - smoothstep(4.0, 16.0, footprint);
            float nBig = mix(0.5, groundBand(uvm + gBase, 0.0037, 91.0, 3), fBig), nFine = mix(0.5, groundBand(uvm + gBase, 0.055, 67.0, 3), fFine);
            // Lakes freeze over where it is well below freezing (the large lakes of milder land
            // stay open), and the snow lies on the ice, blown off it in places.
            if (water && Tc.x + (nBig - 0.5) * 3.0 < -4.0) {
                water = false;
                lake = false;
                ice = true;
                depth = 0.0;
                n = up;
                ng = up;
            }
            if (!water) {
                snowClim = snowCover(Tc);
                east = normalize(mat3(gl_ObjectToWorldEXT) * cross(vec3(0.0, 0.0, 1.0), upE) + vec3(1e-5, 0.0, 0.0));
                north = cross(up, east);
                float slope = 1.0 - max(dot(ng, up), 0.0);
                float facing = clamp(dot(ng, north) * sign(lat) * 2.5, -1.0, 1.0); // 1: faces the pole
                float dT = -2.2 * facing + (nBig - 0.5) * 5.0 + (nFine - 0.5) * 2.2;
                float s = snowCover(Tc + dT);
                // (thin snow lies in patches, not as a grey film: sharpened up close)
                s = mix(s, smoothstep(0.3, 0.7, s + (nFine - 0.5) * 0.5), fFine);
                s *= 1.0 - smoothstep(0.34, 0.5, slope + (nBig - 0.5) * 0.1 + (nFine - 0.5) * 0.08);
                // (the wet strip at open water is bare, seen from near; not along a frozen lake)
                if (cover && !ice) s *= 1.0 - shore * (1.0 - smoothstep(3.0, 12.0, footprint)) * (seaSide ? 1.0 : smoothstep(-5.0, -3.0, Tc.x));
                if (biome == 13) s *= smoothstep(0.42, 0.7, nBig * 0.7 + nFine * 0.3);
                if (ice) s = min(s + 0.5, 1.0) * mix(0.35, 1.0, smoothstep(0.3, 0.5, groundBand(uvm + gBase, 0.012, 23.0, 3) * 0.7 + nFine * 0.3));
                snowS = s;
            }
        }
    }
    if (water) {
        n = up;
        // (a lagoon's floor is coral sand, not a sheltered bay's mud)
        alb = groundMaterial(A, B, C.xy, uvm, elev, up, n, footprint, 1.0, 0.0, 1.0, max(max(-elevAt(elevUV(upE), 0.0), 0.0), 8.0 * lagoonK), biome, !lake, ao);
        // Sand under the first of the water is wet sand, as dark as the strip the last wave
        // left on the beach beside it: the beach runs into the water with no line, and what
        // shows the water there is its shine and the ripples on it.
        if (!lake) alb *= mix(vec3(1.0), mix(vec3(0.55), vec3(0.66, 0.63, 0.58), clearSea()), 0.9 * (1.0 - smoothstep(0.03, 0.9, depth)));
        // (and a desert lake's the same: its wet sand runs on under the water)
        // (and from knee deep its bed is dark: silt and algae lie on the sand of a still,
        // warm pool, and pale sand under green water was a bright emerald bath)
        else if (biome == 13) alb = mix(alb * mix(vec3(1.0), vec3(0.6, 0.55, 0.48), 0.9), vec3(0.035, 0.045, 0.022), smoothstep(0.12, 0.9, depth));
        if (lagoonK > 0.0) {
            // white coral sand, and the dark heads and patches of reef that stand on it
            // (the pale coral sand of the flats, from knee deep: at the water's edge the bed is
            // the beach's own sand)
            alb = mix(alb, vec3(0.60, 0.57, 0.48), 0.65 * lagoonK * smoothstep(0.2, 1.5, depth));
            // (the sand under clear shallow water: rippled, and netted with the light the waves
            // focus on it, from near)
            float seen = (1.0 - smoothstep(0.012, 0.05, footprint)) * (1.0 - smoothstep(1.0, 3.5, depth)) * lagoonK;
            if (seen > 0.01) {
                float tm = g.extra.w;
                // (a soft dapple that drifts, not a net of bright lines)
                float c1 = 1.0 - abs(2.0 * fbmN(uvm * 1.1 + vec2(0.31, 0.17) * tm, 2) - 1.0);
                float c2 = 1.0 - abs(2.0 * fbmN(uvm * 1.6 + 9.0 - vec2(0.13, 0.27) * tm, 2) - 1.0);
                alb *= 1.0 + seen * (0.35 * c1 * c1 * c2 - 0.06);
                alb *= 1.0 + seen * 0.05 * sin(dot(uvm, vec2(0.6, 0.8)) * 28.0 + groundBand(uvm, 0.9, 0.0, 2) * 9.0);
            }
            // (heads a few metres across, in fields of them, thinning out at their edges)
            float field = smoothstep(0.56, 0.8, groundBand(uvm + gBase, 0.006, 7.0, 3));
            float heads = smoothstep(0.56, 0.7, groundBand(uvm + gBase, 0.11, 31.0, 3) * 0.7 + field * 0.3);
            float reef = heads * field * smoothstep(0.8, 2.5, depth) * (1.0 - smoothstep(3.0, 30.0, footprint) * 0.5);
            alb = mix(alb, vec3(0.06, 0.075, 0.045), 0.75 * reef * lagoonK);
        }
    } else if (ice) {
        alb = vec3(0.24, 0.30, 0.34);
    } else if (snowS > 0.995) {
        alb = vec3(0.5); // (buried)
    } else if (cover) {
        float coast = 1.0 - smoothstep(8.0, 26.0 + 10.0 * nW0, sd);
        float strand = coast * openBeach;
        // Preserve the dominant exposed material when the map assigns all
        // the weight to water. A grass fallback drew angular green wedges.
        B.y += B.w * strand;
        shore = max(shore, strand);
        float slope0 = 1.0 - max(dot(n, up), 0.0); // (before groundMaterial bends n)
        alb = groundMaterial(A, B, C.xy, uvm, elev, up, n, footprint, 0.0, shore, coast, 0.0, biome, seaSide, ao);
        vec3 baseSoil = alb;
        // No stretch of land is one colour. Over tens to hundreds of metres the ground is a
        // shade lighter or darker, greener in the hollows' drifts and yellower on the dry ones:
        // from far off, where the scans' own detail has shrunk under a pixel, this is all the
        // variety the open ground has.
        {
            float m1 = groundBand(uvm + gBase, 0.021, 3.0, 3), m2 = groundBand(uvm + gBase, 0.0034, 7.0, 3), m3 = groundBand(uvm + gBase, 0.0009, 13.0, 2);
            float shade = 0.34 * (m1 - 0.5) + 0.36 * (m2 - 0.5) + 0.3 * (m3 - 0.5);
            float dryer = groundBand(uvm + gBase, 0.0052, 29.0, 4) * 0.6 + m1 * 0.4;
            float green = max(A.z + A.w + A.y * 0.6, 0.0) * (1.0 - snowS);
            alb *= 1.0 + shade * 0.6 * (1.0 - 0.6 * snowS);
            // (drier and yellower, or lusher and darker, by degrees)
            alb *= mix(vec3(1.0), mix(vec3(0.9, 0.99, 0.86), vec3(1.1, 1.02, 0.86), dryer), 0.7 * green);
        }
        // (under tropical trees no ground shows: ferns, seedlings and vines cover it, dark green)
        if (biome == 1 || biome == 14) alb = mix(alb, vec3(0.028, 0.046, 0.018) * (0.7 + 0.6 * groundBand(uvm, 0.4, 3.0, 2)), 0.75 * smoothstep(0.25, 0.7, A.x) * (1.0 - snowS));
        // The sub-biomes' floors (forest.rs SUBS), as the real places have them:
        // (a dry forest's thicket closes over grey-brown litter: no sand, no bare tan soil)
        // (a rainforest's floor: dark litter, seedlings and fern, no lawn showing anywhere under it)
        if (gSub == 1) alb = mix(alb, vec3(0.028, 0.034, 0.017) * (0.7 + 0.6 * groundBand(uvm, 0.5, 1.0, 2)), 0.85 * (1.0 - snowS));
        if (gSub == 2) alb = mix(alb, vec3(0.040, 0.042, 0.024) * (0.7 + 0.6 * groundBand(uvm, 0.5, 9.0, 2)), 0.85 * smoothstep(0.1, 0.45, A.x) * (1.0 - snowS));
        // (a dry mountain's pines: its meadows are tan by June, and under the pines bare
        // gravel and needles, no green)
        // (the second review: the floor read as tan sand; it is pinkish-grey gravel with dry tan grass)
        if (gSub == 3) alb = mix(alb, mix(vec3(0.105, 0.088, 0.078), vec3(0.120, 0.095, 0.060), smoothstep(0.4, 0.7, groundBand(uvm, 0.08, 3.0, 2))) * (0.75 + 0.5 * groundBand(uvm, 1.3, 2.0, 3)), 0.9 * (1.0 - snowS));
        // (beech: last year's leaves, copper brown, and next to nothing growing through them)
        if (gSub == 4) alb = mix(alb, vec3(0.072, 0.040, 0.021) * (0.65 + 0.7 * groundBand(uvm, 0.9, 4.0, 3)), 0.88 * smoothstep(0.2, 0.6, A.x) * (1.0 - snowS));
        // (taiga: green to the ground, moss and bilberry; no sand shows between its trees)
        if (gSub == 6) alb = mix(alb, vec3(0.030, 0.044, 0.020) * (0.7 + 0.6 * groundBand(uvm, 0.5, 2.0, 2)), 0.88 * smoothstep(0.1, 0.4, A.x) * (1.0 - snowS));
        // (bushveld: red earth between the tufts)
        // (the second review: pale yellow-tan; the soil is orange-red, rust from the air)
        if (gSub == 7) alb = mix(alb, vec3(0.150, 0.066, 0.034) * (0.75 + 0.5 * groundBand(uvm, 0.7, 7.0, 3)), 0.9 * (1.0 - snowS));
        // (tallgrass prairie in June: green, with last year's tan through it)
        // (from the air the prairie was still yellow: the sward's green holds all over it)
        if (gSub == 8) alb = mix(alb, mix(vec3(0.056, 0.078, 0.030), vec3(0.085, 0.078, 0.044), 0.3 * groundBand(uvm, 0.05, 2.0, 2)) * (0.8 + 0.4 * groundBand(uvm, 0.3, 6.0, 2)), 0.88 * (1.0 - smoothstep(0.3, 0.7, A.x)) * (1.0 - snowS));
        // (the Cascades' openings: a shrub layer to the waist, dark green-brown, not lawn)
        if (gSub == 5) alb = mix(alb, mix(vec3(0.036, 0.046, 0.024), vec3(0.090, 0.088, 0.082), smoothstep(0.62, 0.8, groundBand(uvm, 0.15, 1.5, 3))) * (0.7 + 0.6 * groundBand(uvm, 0.4, 1.5, 2)), 0.85 * (1.0 - snowS));
        // (a marsh: dark wet peat under the sawgrass, never sand)
        // (sawgrass from above: an olive sheet with rusty heads, the wet sloughs dark through it)
        if (gSub == 9) alb = mix(alb, mix(vec3(0.046, 0.050, 0.026), vec3(0.024, 0.028, 0.017), smoothstep(0.55, 0.75, groundBand(uvm, 0.012, 8.0, 3))) * (0.8 + 0.4 * groundBand(uvm, 0.5, 8.0, 2)), 0.8 * (1.0 - snowS));
        // (the puna's dry season: straw and tan, nothing green)
        if (gSub == 10) alb = mix(alb, dot(alb, vec3(0.3, 0.5, 0.2)) * vec3(1.32, 1.08, 0.66), 0.92 * (1.0 - snowS));
        // (tundra: olive and brown, a mat of sedge and dwarf shrub, never a lawn)
        if (gSub == 11) alb = mix(alb, mix(vec3(0.060, 0.062, 0.030), vec3(0.075, 0.058, 0.034), smoothstep(0.45, 0.7, groundBand(uvm, 0.2, 4.0, 3))) * (0.7 + 0.6 * groundBand(uvm, 0.8, 1.0, 3)), 0.8 * (1.0 - snowS));
        // (Mediterranean hills: grey-brown stony ground, no yellow sward, no pink)
        // (the second review: cream-white like chalk; the ground is grey-brown and rocky)
        if (gSub == 12) alb = mix(alb, vec3(0.105, 0.092, 0.074) * (0.7 + 0.6 * groundBand(uvm, 1.1, 12.0, 3)), 0.8 * (1.0 - snowS));
        // (the Sonoran uplands: tan-brown gravel and stones, salmon from the air; no sand sheet)
        // (stepped back and toward red-brown: the desert ground itself is another branch's, globe.rchit's stony desert)
        if (gSub == 13) alb = mix(alb, vec3(0.130, 0.078, 0.052) * (0.8 + 0.4 * groundBand(uvm, 1.5, 5.0, 3)), 0.45 * (1.0 - snowS));
        // (mangroves stand in mud)
        // (Card Sound from the air: tan to olive-brown flats between the mangrove clumps, mud at the water)
        // (the second survey's places, gSub 15-23: their grounds as the reviewers saw them; the
        // deserts' own stony ground is groundMaterial's, these lean it toward each place's colour)
        // (15 the stony Sahara: orange-tan gravel; 16 Wadi Rum: red sand; 17 the Atacama: pinkish
        // beige; 18 the Gobi: grey-olive grit; 19 Ladakh: pale buff scree; 20 the Great Basin:
        // light grey-brown; 21 the Mojave: tan; 22 the Red Centre: orange-red sand; 23 the High
        // Arctic: dark grey-brown scree)
        if (gSub >= 15 && gSub <= 23) {
            vec4 gc = gSub == 15 ? vec4(0.170, 0.115, 0.068, 0.35) : gSub == 16 ? vec4(0.210, 0.090, 0.048, 0.65)
                    : gSub == 17 ? vec4(0.200, 0.165, 0.140, 0.55) : gSub == 18 ? vec4(0.110, 0.100, 0.075, 0.6)
                    : gSub == 19 ? vec4(0.175, 0.155, 0.125, 0.75) : gSub == 20 ? vec4(0.130, 0.115, 0.092, 0.5)
                    : gSub == 21 ? vec4(0.165, 0.130, 0.090, 0.4) : gSub == 22 ? vec4(0.200, 0.082, 0.040, 0.7)
                    : vec4(0.070, 0.064, 0.058, 0.7);
            alb = mix(alb, gc.rgb * (0.75 + 0.5 * groundBand(uvm, 0.9, float(gSub), 3)), gc.a * (1.0 - snowS));
        }
        // Beyond their draw distance (catalog.rs lod_for: a 0.85 m tuft to 330 m, a desert shrub
        // to ~400 m, each thinning out over the last fifth, impostor.rint) the small plants are
        // gone, and the ground beyond was bare: a ring of plants round the camera on a plain
        // without them. Out there the ground has the colour the plants near by average to:
        // their colour seen from above (forest.rs SUBS: the scan's leaf albedo, normalised as
        // textures.rs does, with the tree tint, dryness and look, and 0.8 for the shade within a
        // tuft) over the share of the ground they cover, faded in as they thin out. None on the
        // rock where they do not grow (forest.rs desert_rock).
        // (15 grey dwarf shrubs 6%; 16 a shrub 1%; 17 none; 18 dry tufts 25%; 19 tiny tufts 5%;
        // 20 sagebrush 30%; 21 creosote 12%; 22 spinifex 30% of the ground under its blades;
        // 23 cotton grass 10%)
        if (gSub >= 15 && gSub <= 23) {
            vec4 pc = gSub == 15 ? vec4(0.041, 0.045, 0.023, 0.06) : gSub == 16 ? vec4(0.041, 0.045, 0.023, 0.01)
                    : gSub == 17 ? vec4(0.0) : gSub == 18 ? vec4(0.080, 0.073, 0.053, 0.25)
                    : gSub == 19 ? vec4(0.080, 0.073, 0.053, 0.05) : gSub == 20 ? vec4(0.041, 0.045, 0.023, 0.30)
                    : gSub == 21 ? vec4(0.041, 0.045, 0.023, 0.12) : gSub == 22 ? vec4(0.080, 0.073, 0.053, 0.30)
                    : vec4(0.052, 0.052, 0.025, 0.10);
            // (the tufts' fade: 264-330 m; the shrubs': 290-445 m over their scans' heights)
            bool shrubby = gSub == 15 || gSub == 16 || gSub == 20 || gSub == 21;
            float gone = shrubby ? smoothstep(290.0, 445.0, t) : smoothstep(264.0, 330.0, t);
            float rockG = biome == 13 ? max(smoothstep(0.025, 0.12, slope0), smoothstep(0.38, 0.55, slope0)) * (1.0 - sandSea().w) : smoothstep(0.38, 0.55, slope0);
            float kf = gone * (1.0 - rockG) * (1.0 - snowS);
            // (22, measured: the lit ground from 100 m straight down with its tufts at grass 5 was
            // (0.870, 0.885, 0.868) of the same ground without them, 6 Dec; at grass 0.5, a tenth
            // of the tufts, a tenth of that darkening. A computed colour and cover turned it grey.)
            if (gSub == 22) alb *= mix(vec3(1.0), vec3(0.987, 0.989, 0.987), kf);
            else alb = mix(alb, pc.rgb, pc.a * kf);
        }
        if (gSub == 14) alb = mix(alb, mix(vec3(0.080, 0.070, 0.042), vec3(0.050, 0.048, 0.032), smoothstep(0.4, 0.7, groundBand(uvm, 0.03, 7.0, 3))) * (0.75 + 0.5 * groundBand(uvm, 0.5, 7.0, 2)), 0.8 * (1.0 - snowS));
        // Fade the regional floor treatment at a category boundary. A
        // triangle split 50/50 should show its underlying cover on the seam.
        float support = dot(w, vec3(equal(vertexSub, ivec3(gSub))));
        alb = mix(baseSoil, alb, smoothstep(0.5, 0.95, support) * (1.0 - strand));
        alb = openVegetation(alb, A, C.xy, biome, gSub, t, max(strand, snowS), uvm + gBase);
        float damp = 1.0 - smoothstep(0.0, 1.2 + 0.6 * nW0, sd);
        if (seaSide) {
            float wetReach = 2.1 + 2.8 * nW0 + 1.4 * surfEnergy();
            damp = max(damp, 0.78 * (1.0 - smoothstep(0.4, wetReach, sd)));
        }
        // (wet coral sand is a shade darker, not brown)
        // (wet coral sand: darker and warmer by a third where the last wave ran up, drying
        // off up the beach)
        float wetS = seaSide ? clearSea() : 0.0;
        if (wetS > 0.0) damp = max(damp, 0.9 * (1.0 - smoothstep(0.2, 3.2 + 2.5 * nW0, sd)));
        // (a desert lake's shore: a band of wet sand a few paces wide, as dark as a beach's,
        // drying off away from the water)
        bool oasisShore = biome == 13 && !seaSide;
        if (oasisShore) damp = max(damp, 0.9 * (1.0 - smoothstep(0.2, 3.0 + 2.4 * nW0, sd)));
        alb *= mix(vec3(1.0), oasisShore ? vec3(0.6, 0.55, 0.48) : mix(vec3(0.55), vec3(0.66, 0.63, 0.58), wetS), damp);
        if (strand > 0.0) {
            // Vary grain colour across the strand. Saturated sand reflects
            // less diffuse light under the moving film of water.
            float sorting = groundBand(uvm, 0.55, 61.0, 3);
            vec3 tone = mix(vec3(0.64, 0.60, 0.54), vec3(0.83, 0.80, 0.74), clearSea());
            alb *= mix(vec3(1.0), tone * (0.86 + 0.27 * sorting) * (1.0 - 0.35 * damp), strand);
        }
        if (seaSide) {
            // the wrack line: seaweed and driftwood left at the last high tide, a broken dark band
            // a few metres up the beach (not where the trees stand)
            float at = 7.5 + 4.0 * (groundBand(uvm + gBase, 0.05, 9.0, 2) - 0.5);
            float wr = (1.0 - smoothstep(0.2, 1.4, abs(sd - at))) * smoothstep(0.45, 0.7, groundBand(uvm, 0.7, 3.0, 2)) * (1.0 - A.x);
            // (seen from near it is pieces a hand to an arm long, with sand between them)
            wr *= mix(smoothstep(0.52, 0.6, fbmN(uvm * vec2(5.0, 9.0) + 1.0, 3)) * 1.6, 0.5, smoothstep(0.02, 0.12, footprint));
            // (a lagoon beach is clean: little weed comes ashore inside the reef)
            wr *= 1.0 - 0.9 * clearSea();
            alb = mix(alb, alb * vec3(0.42, 0.38, 0.30), wr * 0.85);
        }
    } else {
        alb = landAlbedo(lat, elev, 1.0 - max(dot(n, up), 0.0));
    }
    if (snowS > 0.0) {
        // (the directions on the ground the texture coordinates run along: the snow's relief is a
        // height field in them)
        vec3 Tq = east, Bq = -north;
        if (footprint < 14.0) {
            uint b0 = tri.x * 12u, b1 = tri.y * 12u, b2 = tri.z * 12u;
            vec3 e1 = vec3(V.v[b1], V.v[b1 + 1u], V.v[b1 + 2u]) - vec3(V.v[b0], V.v[b0 + 1u], V.v[b0 + 2u]);
            vec3 e2 = vec3(V.v[b2], V.v[b2 + 1u], V.v[b2 + 2u]) - vec3(V.v[b0], V.v[b0 + 1u], V.v[b0 + 2u]);
            vec2 d1 = vec2(V.v[b1 + 10u], V.v[b1 + 11u]) - vec2(V.v[b0 + 10u], V.v[b0 + 11u]);
            vec2 d2 = vec2(V.v[b2 + 10u], V.v[b2 + 11u]) - vec2(V.v[b0 + 10u], V.v[b0 + 11u]);
            float det = d1.x * d2.y - d2.x * d1.y;
            if (abs(det) > 1e-9) {
                vec3 tu = mat3(gl_ObjectToWorldEXT) * ((e1 * d2.y - e2 * d1.y) / det);
                vec3 tv = mat3(gl_ObjectToWorldEXT) * ((e2 * d1.x - e1 * d2.x) / det);
                if (dot(tu, tu) > 1e-6 && dot(tv, tv) > 1e-6) { Tq = normalize(tu); Bq = normalize(tv); }
            }
        }
        vec3 nS;
        vec3 snowAlb = snowSurface(uvm, footprint, ng, Tq, Bq, nS);
        // (far away the relief comes from the elevation grid: the snow keeps that normal)
        n = normalize(mix(n, mix(nS, n, wTex), snowS));
        alb = mix(alb, snowAlb, snowS);
        ao = mix(ao, 1.0, snowS);
    }
    // Trees thin out with distance (forest.rs: beyond NEAR a tile k levels coarser keeps 1 / 4^k of
    // them, beyond the horizon range none). Their crowns are then a pixel or less: the pixel shows
    // the average of the trees that were dropped, the canopy colour by the tree cover fraction
    // (closed stands cover ~85% of the ground), darker for the shade between the crowns.
    if (!water && cover) {
        float kept = 1.0;
        if (gg.addr.z != 0u) {
            kept = exp2(-2.0 * thinLevels(t)); // as impostor.rint thins the trees
        } else if (t > gg.misc.y) {
            // stepped: each tree tile keeps 1 / 4^k of its trees (levels coarser than the finest)
            float k = max(floor(log2(t / gg.misc.z)), 1.0);
            kept = exp2(-2.0 * k);
        }
        if (t > gg.misc.w) kept = 0.0;
        float canopy = A.x * 0.85 * (1.0 - kept);
        // Break up the interlocking crowns while individual clumps are
        // still resolvable. Both bands converge to their mean from orbit.
        vec3 crown = crownSum / max(A.x, 1e-5);
        if (((uint(g.windB.w) >> 8u) & 16u) != 0u) crown = vec3(0.040, 0.062, 0.024);
        if (canopy > 0.001) {
            float stand = groundBand(uvm + gBase, 0.011, 57.0, 3) - 0.5;
            float grove = groundBand(uvm + gBase, 0.0018, 19.0, 3) - 0.5;
            crown *= 1.0 + 0.39 * stand + 0.21 * grove;
        }
        alb = mix(alb, mix(crown, vec3(0.25, 0.27, 0.29), snowClim), canopy);
        ao = mix(ao, 0.55, canopy);
        snowS *= 1.0 - canopy;
    }
    // A marsh's reeds and sedges thin out with distance as the trees do (forest.rs: all of them
    // to UNDER_RADIUS, 700 m, a quarter to UNDER_FAR, 1500 m, none beyond), and what they stand
    // in is mud: where they stopped a wetland was brown bare ground, and the green ended at a
    // line across the land. The ground has the colour of those left out, as a far forest has
    // its crowns'.
    if (!water && cover && C.x > 0.02) {
        // The cull in impostor.rint uses slant distance, including altitude.
        float far = smoothstep(330.0, 620.0, t);
        if (far > 0.0) {
            // (dark: a stand of reeds seen from above is its own shade as much as its leaves.
            // And in stands with the mud showing between them, as the plants near by grow: one
            // even green was a lawn laid over the marsh.)
            float tone = groundBand(uvm + gBase, 0.012, 47.0, 3);
            // (stands of the size the plants near by make: clumps of some metres with gaps)
            float stand = smoothstep(0.36, 0.56, groundBand(uvm + gBase, 0.16, 13.0, 3) * 0.6 + groundBand(uvm + gBase, 0.55, 5.0, 2) * 0.4);
            stand = mix(stand, 0.72, smoothstep(1.5, 9.0, footprint)); // (their mean, from where they are under a pixel)
            vec3 reeds = mix(vec3(0.016, 0.024, 0.007), vec3(0.011, 0.020, 0.006), tone);
            float k = 0.95 * C.x * far * stand * (1.0 - snowS);
            alb = mix(alb, reeds, k);
            ao = mix(ao, 0.6, k);
        }
    }
    // Roads (roads.glsl): painted on the ground where OpenStreetMap has one. A road wins over
    // mapped water (causeways, and bridges as far as the ground reaches): the 10 m land cover
    // often has water where a narrow fill carries a road.
    if (roadsOn() && footprint < 60.0) {
        RoadHit rh;
        vec2 rq = roadXY(p);
        if (roadAt(rq, 3.5, rh)) {
            vec3 asphalt = vec3(0.06);
            if ((floatBitsToUint(gg.params.w) & (1u << uint(ASPHALT))) != 0u) {
                float texel = GT / float(textureSize(groundTex[ASPHALT * 3], 0).x);
                float lod = max(log2(footprint / texel), 0.0);
                if (footprint < 4.0) {
                    HexTile hx = hexTile(uvm / GT);
                    asphalt = vec3(0.0);
                    for (int i = 0; i < 3; ++i) asphalt += textureLod(groundTex[ASPHALT * 3], hx.uv[i], lod).rgb * hx.w[i];
                } else {
                    asphalt = textureLod(groundTex[ASPHALT * 3], uvm / GT, lod).rgb;
                }
                // (the scan's texture at a worn asphalt's reflectance, ~6%: its own mean, the coarsest
                // mip, taken out)
                vec3 mean = textureLod(groundTex[ASPHALT * 3], vec2(0.5), 20.0).rgb;
                asphalt *= 0.06 / max(dot(mean, vec3(0.2126, 0.7152, 0.0722)), 0.02);
            }
            float rcov, rpaint;
            // (the centre line is yellow in the Americas, white elsewhere)
            float lonE = degrees(atan(upE.y, upE.x));
            vec3 rc = roadSurface(rh, rq, alb, asphalt, footprint, lonE > -170.0 && lonE < -30.0, rcov, rpaint);
            if (water && rcov > 0.5) {
                water = false;
                lake = false;
                depth = 0.0;
                rcov = 1.0;
            }
            if (!water) {
                // the verge: a strip of worn, packed ground along the seal (1-2 m), so a road has
                // an edge against whatever it crosses
                // The roadside, from the ground scans: a shoulder of crushed gravel against the
                // seal, then packed dirt worn bare by tyres and mowing, of the place's own soil
                // (sand on a coast, red clay in the tropics, pale arid soil where it is dry, dark
                // mud where it is wet), in stretches of one or the other; grass creeps back in from
                // outside in tongues, and the width changes along the road.
                float out_ = -rh.edge; // metres outside the seal
                // (under snow the verge is the plough's bank, not worn ground)
                if (out_ > 0.0 && footprint < 8.0 && snowS < 0.5) {
                    float wob = fbmN(rq * 0.11 + 3.0, 2);
                    float shoulderW = 0.5 + 0.9 * wob, dirtW = shoulderW + 0.5 + 1.6 * fbmN(rq * 0.07 + 9.0, 2);
                    vec3 gravel = scanColor(7, uvm, footprint, vec3(0.16));
                    gravel = mix(gravel, vec3(dot(gravel, vec3(0.33))), 0.6) * 0.8;
                    int soilA = biome == 13 || biome == 12 ? 14 : (biome == 1 || biome == 2 || biome == 7) ? 15 : (biome == 9 || biome == 14) ? 20 : 14;
                    int soilB = seaSide ? 12 : (biome == 13 ? 13 : 20);
                    vec3 dirtA = scanColor(soilA, uvm, footprint, vec3(0.13, 0.10, 0.07));
                    if (soilA == 14) dirtA = mix(dirtA, vec3(dot(dirtA, vec3(0.3, 0.59, 0.11))) * vec3(1.2, 0.97, 0.75), 0.55) * 0.8;
                    vec3 dirtB = scanColor(soilB, uvm, footprint, vec3(0.20, 0.17, 0.12));
                    // (a roadside's sand is trodden and dirty, not a beach's; its soil greyer than a field's)
                    if (soilB == 12 || soilB == 13) dirtB = mix(dirtB, vec3(dot(dirtB, vec3(0.33))) * vec3(1.04, 1.0, 0.92), 0.4) * 0.5;
                    dirtA = mix(dirtA, vec3(dot(dirtA, vec3(0.3, 0.59, 0.11))), 0.35) * 0.85;
                    vec3 dirt = mix(dirtA, dirtB, smoothstep(0.4, 0.6, fbmN(rq * 0.025 + 31.0, 3)));
                    dirt *= mix(0.75, 1.1, fbmN(rq * 0.9, 2));
                    // (tyre marks pulled off the edge, darker and damp in places)
                    dirt *= 1.0 - 0.3 * smoothstep(0.55, 0.8, fbmN(vec2(rh.along * 0.15, out_ * 1.5) + 5.0, 2));
                    float ragged = (fbmN(rq * 0.6 + 2.0, 2) - 0.5) * 0.9;
                    float inShoulder = 1.0 - smoothstep(shoulderW - 0.25, shoulderW + 0.15, out_ + ragged * 0.4);
                    float inDirt = 1.0 - smoothstep(dirtW - 0.6, dirtW + 0.3, out_ + ragged);
                    vec3 side = mix(dirt, gravel, inShoulder);
                    alb = mix(alb, side, max(inDirt, inShoulder) * (1.0 - rcov) * smoothstep(8.0, 3.0, footprint));
                }
                // (a ploughed road in the snow: dark and wet, grey slush left in drifts along it)
                if (snowS > 0.0) rc = mix(rc * 0.8, vec3(0.5, 0.51, 0.53), snowS * 0.45 * smoothstep(0.35, 0.75, fbmN(rq * vec2(0.5, 0.5) + 13.0, 2)));
                alb = mix(alb, rc, rcov);
                n = normalize(mix(n, up, 0.85 * rcov));
                ao = mix(ao, 1.0, rcov);
                snowS *= 1.0 - rcov;
            }
        }
    }
    uint dbg = uint(gg.params.z);
    if (dbg == 2u) alb = vec3(fract(elev / 500.0), clamp(elev / 5000.0, 0.0, 1.0), float(water));
    if (dbg == 3u) alb = A.x * vec3(0.0, 0.4, 0.0) + A.z * vec3(0.5, 1.0, 0.2) + A.w * vec3(1.0, 0.9, 0.3) + B.x * vec3(1.0, 0.0, 0.0)
                         + B.y * vec3(0.6) + B.z * vec3(1.0) + B.w * vec3(0.0, 0.3, 1.0) + A.y * vec3(0.6, 0.5, 0.0) + C.x * vec3(0.0, 0.8, 0.8);
    if (dbg == 3u && water) alb = sd < 0.0 ? (hasLevel ? vec3(1.0, 0.0, 1.0) : vec3(0.5, 0.0, 1.0)) : vec3(0.0, 0.0, 0.0);
    pl.albedo = alb;
    pl.t = t;
    pl.n = n;
    pl.ng = ng;
    if (water) snowS = 0.0;
    // (snow: how much of the ground in trans.x, main.rgen's snow light)
    pl.flags = MAT_TERRAIN | (water ? FLAG_WATER : 0u) | (water && !lake ? FLAG_SEA : 0u) | (snowS > 0.0 ? FLAG_SNOW : 0u) | (gSand > 0.0 && !water ? FLAG_SAND : 0u);
    pl.ao = ao;
    pl.sunVis = 1.0;
    pl.shadowMask = 0xFFu;
    pl.trans = vec3(snowS, water ? 0.0 : gSand * (1.0 - snowS), 0.0);
    pl.wdepth = depth;
    if (water) {
        // Earth-fixed water coordinates for main.rgen's ripples and foam: the texture coordinates
        // (m), the shore distance, the direction of the first coordinate, the surface height
        vec3 P[3];
        vec2 U[3];
        for (int c = 0; c < 3; ++c) {
            uint b = tri[c] * 12u;
            P[c] = vec3(V.v[b], V.v[b + 1u], V.v[b + 2u]);
            U[c] = vec2(V.v[b + 10u], V.v[b + 11u]);
        }
        vec3 e1 = P[1] - P[0], e2 = P[2] - P[0];
        vec2 d1 = U[1] - U[0], d2 = U[2] - U[0];
        vec3 Tu = mat3(gl_ObjectToWorldEXT) * (e1 * d2.y - e2 * d1.y);
        Tu -= up * dot(Tu, up);
        float tl = length(Tu);
        pl.wtan = tl > 1e-12 ? Tu / tl : normalize(cross(up, vec3(0.0, 0.0, 1.0)) + vec3(1e-4, 0.0, 0.0));
        float det = d1.x * d2.y - d2.x * d1.y;
        if (det < 0.0) pl.wtan = -pl.wtan;
        // the second coordinate runs along +-cross(up, wtan): length 2 marks the minus
        vec3 Tv = mat3(gl_ObjectToWorldEXT) * (e2 * d1.x - e1 * d2.x) * sign(det);
        if (dot(cross(up, pl.wtan), Tv) < 0.0) pl.wtan *= 2.0;
        pl.trans = vec3(uvm, sd);
        pl.wlevel = max(-above, 0.0);
        pl.wfloor = floorW;
    }
}

#ifdef PROF
// (build.rs compiles this variant with -Dmain=userMain)
#undef main
void main() {
    uint64_t t0 = profNow();
    userMain();
    profAdd(P_GLOBECH_T, profNow() - t0);
    profAdd(P_GLOBECH_N, 1ul);
}
#endif
