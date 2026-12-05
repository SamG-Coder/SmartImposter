// Per-frame constants (uniform buffer), shared by the ray tracing stages and the TAA pass.
#ifndef GLOBALS_GLSL
#define GLOBALS_GLSL

struct Globals {
    vec4 camPos;    // xyz, w = lod distance
    vec4 camRight;  // xyz, w = tan(fov/2) * aspect
    vec4 camUp;     // xyz, w = tan(fov/2)
    vec4 camFwd;    // xyz, w = pixel spread angle (rad)
    vec4 sunDir;    // xyz, w = sun intensity
    vec4 params;    // x profiling switch (SI_PROF_SKIP), y material textures loaded (renderer), z exposure, w ao ray range
    uvec4 iparams;  // x frames the camera has been still, y debug mode, z frame counter, w ao rays
    vec4 lodParams; // x mesh<->impostor band width, y hi->lo impostor distance, z its band width, w ground layers loaded (bit mask)
    vec4 prevPos;   // previous frame camera (TAA reprojection), same layout as camPos..camFwd
    vec4 prevRight;
    vec4 prevUp;
    vec4 prevFwd;
    vec4 extra;     // x aerial perspective strength (1 = clear day, 0 = off), y grown forest radius (m)
    vec4 planet;    // globe mode: xyz planet centre relative to the camera (camera frame), w = 1; else 0
    vec4 moon;      // globe mode: xyz direction to the moon (camera frame), w = angular radius (rad)
    vec4 sunTrue;   // globe mode: xyz direction to the sun; w = pre-exposure (eye adaptation, 1 by day; 1 outside globe mode)
    vec4 earthX;    // globe mode: rows of the camera frame -> Earth axes (ECEF) rotation (clouds.glsl)
    vec4 earthY;
    vec4 earthZ;
    vec4 cloud;     // x cloud cover (0..1), y volumetric clouds on (1) / off (0), z globe: smooth tree thinning (1) / stepped (0), w seconds of animation
    vec4 ocean0;    // globe sea (ocean.rs): x wind m/s, y residual slope variance, z largest wave height m, w chop
    vec4 ocean1;    //   xy wind direction (patch coordinates), z whitecap coverage, w 1 once a frame is in + enclosure 0..1
    vec4 ocean2;    //   slope variance of each cascade
    uvec4 biome;    // forest scene: ground slot -> scanned surface, one byte per slot (biome.rs)
    vec4 lawn;      // forest scene lawn (lawn.rs): x blade height m (0 = no lawn), y tile m, zw views (azimuths, slopes)
    vec4 lawn2;     //   x texels per view, y gutter texels, z atlas levels, w atlas slot
    vec4 lawn3;     //   xy slope (cot elevation) of the steepest and flattest views, z 1 = the park (--park: watered, no dried grass), w real blades around the camera to this distance (m)
    vec4 lawn4;     //   x segments of a blade, y auto mode: the short grass as a part of the baked height (0 = not auto), z the low end of the height patches, w the distance (m) by which the layer has faded into the ground texture
    vec4 road0;     // globe roads (roads.glsl): a point of the camera frame -> metres east of the roads' anchor (xyz . p + w)
    vec4 road1;     //   and north
    vec4 road2;     //   x which half of the road buffer is current, y 1 once roads are loaded, zw the grids' cell sizes
    vec4 snow;      // x 1 = the snow scene (--biome snow): all the land lies under snow, y the trees' load 0..1; the globe: z the time of year (1 midwinter in the north, -1 its midsummer), w 1 = snow lies where the climate has it (snow.glsl)
    vec4 acInv0;    // --test-flight, the aircraft: the renderer's frame -> its model frame (rows, w the translation)
    vec4 acInv1;
    vec4 acInv2;
    vec4 acPrev0;   //   a point on the aircraft this frame -> where it was last frame (rows): motion vectors
    vec4 acPrev1;
    vec4 acPrev2;
    vec4 acState;   //   x 1 = an aircraft is flying, y afterburner 0..1, z Mach number, w vapour cone 0..1
    vec4 acState2;  //   x vapour over the wings 0..1, y points in the wake, z air density / sea level's, w seconds flown
    vec4 acVel;     //   xyz which way the air goes past the aircraft (model frame, unit), w engine power 0..1
    vec4 wake[32];  //   where the aircraft has been, newest first (the renderer's frame); w age (s)
    vec4 wakeB[32]; //   x condensation trail left there 0..1, y how much the air was stirred there 0..1
    vec4 micro;     // the lens (--lens): x its radius (m; 0 = a pinhole), y the distance in focus (m); z how far the micro ground is laid from the camera (m); w the sea round the camera is a tropical island's clear water 0..1 (dem.rs clear_sea)
    vec4 optic;     // whose eye (optics.glsl): x 1 = a compound eye, y 0 a camera .. 1 a bird's retina, z a bird's: how far from the gaze the side edge looks (rad), w how much finer the retina is at the gaze
    vec4 optic2;
    vec4 sand;      // the sand sea the camera is in (globe/dem.rs sand_sea): xyz its sand's colour (linear albedo), w 0..1 how far in
    vec4 sandB;     //   xy where the camera is within a square of the micro ground (m east, m north: globe/micro.rs in_square)
    vec4 plume[32];  // sand blown off the dunes' crests (globe/sand.rs): xyz where a plume leaves the crest (camera frame), w its strength 0..1 (0: no more)
    vec4 plumeB[32]; //   xyz the way it blows (unit, level), w its length (m)
    vec4 wind;      // the wind near the ground where the camera is (weather.rs): xyz the way it blows (camera frame, unit, level), w its speed 10 m up (m/s)
    vec4 weather;   // x the weather asked for round the camera, 0 fair .. 1 a storm (--weather, key Y: the clouds build, and the rain is theirs; weatherC.x: how much of it holds), y gustiness 0..1, z 1 = rain is drawn close up, w how hard the plants are blown 0..1 (--wind-sway)
    vec4 windB;     //   xy how far the gusts have travelled (m east, m north, modulo 1024), z the sway's clock (s, wraps at 1024), w SI_WIND_DBG (wind.glsl windDbg)
    vec4 weatherC;  //   the globe, key Y: its weather map is read this far off (rad): xy east and north as it stood, zw as it is coming to stand (weatherD.x)
    vec4 weatherB;  // xy where the camera is on the ground (m east, m north, each modulo 1024: puddles and ripples are fixed to the ground), z frame time (s), w the camera's height (m over the sea; the scene's y outside the globe)
    vec4 weatherD;  //   x how far the globe's weather has come from weatherC.xy to .zw (0..1); y the forest scenes: how much of the weather asked for holds (0..1)
};

// Sub-pixel jitter for TAA / DLSS: Halton(2,3), 32-frame cycle, in [0,1)^2 (mirrored in dlss.rs).
float halton(uint i, uint b) {
    float f = 1.0, r = 0.0;
    while (i > 0u) {
        f /= float(b);
        r += f * float(i % b);
        i /= b;
    }
    return r;
}
vec2 taaJitter(uint frame) { uint i = (frame % 32u) + 1u; return vec2(halton(i, 2u), halton(i, 3u)); }

#endif
