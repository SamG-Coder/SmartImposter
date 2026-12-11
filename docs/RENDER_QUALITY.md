# SmartImposter rendering audit

## What changed

- A centred crop keeps the original bake ray positions, texel pitch, 12 × 12 view grid and mip count. Two neighbouring views may share a BC block at the coarsest level on even grids. Each has separate texels, so they can share compression endpoints but their mip filters stay separate. UV bounds account for the filter footprint.
- BC3 now returns the sky mean, normal spread, vertical moment and leaf fraction in the channels the shader reads. The encoder extends edge attributes by one texel while preserving empty coverage. Albedo mips average in linear light.
- Primary rays sample depth at the finer of the two colour levels. A quarter of one 8-bit depth interval towards the eye corrects a small measured bias. Shadow depth is unchanged. The march reuses the coverage sample, and only the closest hit fetches the full material.
- Geometric leaf textures stop at a 32 texel mip to avoid picking up unrelated parts of the sheet. This affects meshes and the bake. Alpha-tested cards retain their alpha mips. Forced distant plant meshes retain AO to 600 m so the comparison no longer changes lighting at 150 m.
- A warm cache skips creation of the bake ray tracing pipeline. The second, non-SER render pipeline is prebuilt only for the globe. Windows batch runs stay hidden. Interactive runs show the window once initialisation finishes. Pipeline preparation remains synchronous and the console reports its duration.

## Mesh agreement

Windows, NVIDIA GeForce RTX 5080. Baseline `e6a6e9a` plus a diagnostic depth output and hidden batch capture. Horizontal offsets are relative to the gallery origin. For each distance the three (yaw, pitch) pairs were (0°, 0°), (27°, −18°) and (180°, 0°). Trees have different positions within each row. The near rear view of the combined gallery is particularly close to the last row.

| Offset | Mean RGB gap, previous → updated | Pixel MAE, previous → updated | Depth MAE, previous → updated | New depth bias |
|---|---:|---:|---:|---:|
| 40 m | 8.54 → 5.30 | 37.27 → 38.44 | 60.5 → 59.3 cm | −0.85 cm |
| 65 m | 11.45 → 3.98 | 32.48 → 31.55 | 58.3 → 57.2 cm | −0.12 cm |
| 120 m | 14.73 → 6.88 | 31.39 → 28.14 | 63.4 → 54.1 cm | −0.13 cm |
| 240 m | 19.12 → 9.50 | 31.24 → 27.19 | 73.9 → 62.1 cm | −0.60 cm |
| Equal weight per view | **13.46 → 6.42** | **33.10 → 31.33** | **64.0 → 58.2 cm** | **−0.42 cm** |

Both impostor versions use **the same updated mesh** as the colour reference above. This isolates the impostor change. Comparing each version with its own mesh instead gives a mean RGB gap of 38.06 → 6.42. The initial mesh's distant leaves were unusually bright.

**Colour.** 12 combined views of four variants each of Black Poplar, European Beech and Norway Spruce at 1280 × 720. Each capture resets history and runs 16 frames of native TAA, with fixed sun and no wind, volumetric clouds, haze, DLSS or sharpening. The mean RGB gap averages the absolute differences of the three mean display channel values in pixels with ≥90% coverage in both images. Pixel MAE averages the absolute channel errors over the union of the footprints. Both use a 0–255 scale. Coverage overlap (sum of minima divided by sum of maxima) improved from 87.35% to 88.25%.

**Depth and albedo.** 36 views with the species captured separately, without TAA. Debug 13 packs the ray distance in centimetres in RG, high byte first, up to 655.35 m. Blue is 128 for a mesh, 255 for an impostor and zero for background. Only rays hitting both representations count towards depth or albedo. The mean signed bias went from +2.94 cm to −0.42 cm. The average per-view 95th percentile absolute error was 2.27 → 2.21 m. Binary silhouette intersection over union rose from 64.99% to 67.80%. Debug 3 albedo is decoded by squaring the displayed value divided by 357, subject to display clipping.

| Species | Depth MAE (m) | Original pair albedo MAE | Previous impostor vs fixed mesh | Updated impostor vs fixed mesh |
|---|---:|---:|---:|---:|
| Black Poplar | 0.458 → 0.430 | 0.0736 | 0.0424 | 0.0355 |
| European Beech | 0.923 → 0.833 | 0.0153 | 0.0186 | 0.0180 |
| Norway Spruce | 0.539 → 0.481 | 0.0087 | 0.0252 | 0.0194 |

**Separate species under lighting.** An additional 16-frame pass measured the updated mean RGB gap for each species on its own. It was 9.42 for Black Poplar, 12.37 for European Beech and 7.58 for Norway Spruce. The mixed gallery hides some of this variation. The backlit 240 m beech case still has a 29.7 channel gap.

**Limits.** Individual branches still switch surfaces between views. Front and back leaves several metres apart can project into the same pixel. The 40 m footprint error increased against the fixed mesh. Backlit foliage still shows visible differences at 240 m. Single-frame lighting is noisy. A better mean colour does not guarantee better individual pixels. These tests cover three species at fixed lighting and static camera positions.

## Performance

The controlled comparison used the original placement and palette for both builds. Both drew 148,177 trees plus 365,190 smaller instances and props inside a 1.2 km radius. The near tree counts and top-level acceleration structure instance counts matched in all four cameras. Each pass ran 360 frames per view at 1920 × 1080, DLSS Ray Reconstruction Quality, wind and clouds off. Run order was updated, original, original, updated. Values are equal-weight averages of the two runs and four views. They exclude startup. Timing varies with the system load.

| Metric | Previous | Updated |
|---|---:|---:|
| Mean of per-view median frame times | 6.00 ms | 5.36 ms |
| Mean of per-view p95 frame times | 6.60 ms | 5.90 ms |
| Mean GPU time | 5.36 ms | 4.77 ms |
| Mean ray tracing time | 3.74 ms | 3.24 ms |
| GPU memory allocated | 3.72 GB | 3.26 GB |
| 62 scene atlas files | 1,753,152,696 bytes | 1,381,353,912 bytes |

The full 207-variant forest catalogue estimate fell from 5.51 GB to about 4.17 GB with the same estimator. Exact mip accounting in the updated build gives 4.16 GB. On the globe the catalogue also contains snow and palm variants. The 221 files measured 4,769,363,988 bytes, with 0.29 GB of base atlases resident on the GPU. Across three widely separated globe cameras the stream discarded one completed tile outside the current retention set. The timing comparison above only uses the fixed forest.

The updated biome changes the scene, so its results are separate. The 8 km temperate run placed 5,832,442 trees and 363,736 other instances. At 1080p DLSS Quality with the default weather and wind settings, the three cameras at 1.7, 120 and 900 m above ground had median times of 9.00, 10.27 and 11.11 ms over 100 frames each. The first view excludes five warm-up frames. Peak reported allocation was 3.67 GB. This is a local measurement, with no claim about other GPUs.

## Biomes

The growth simulation now checks the actual position of every accepted tree against water, gravel bars, the start clearing and the generated terrain's treeline. The crowding grid covers the largest species spacing even in savanna. Desert founders sample the narrow fertile bank directly. Shrub, fern and grass scatter reuse species lists and avoid redundant density work. Temperate, rainforest, boreal and alpine presets now use the corresponding globe foliage palettes. `--foliage natural` selects the unmodified palette.

A site uses the closest available preset for its centre's ecoregion, with an explicit `--biome` taking precedence. The globe takes the local vegetation mix from the same winning biome when filling a missing coast cell. Scatter and tree cover share a land cover sample and the lake exclusion applies to both. Three globe captures and a Mediterranean site exercised these paths. Every generated preset passed a 1.2 km canopy check for spacing, habitat and nonempty growth.

## Local lighting and river follow-up

The earlier tables isolate the atlas and material changes. The updated local daylight uses the first ambient occlusion ray to gather a shaded diffuse bounce once per pixel per eight frames. The gather fades between 15 and 40 m. An estimate of transmitted canopy light and ground reflection fills in between samples, on foliage and at distance. The display curve also lifts deep shade. The globe retains its own lighting.

### Matched lighting captures

RTX 5080, 1600 × 900, DLSS Quality, temperate, 8 km radius, wind off, 96 frames per view. Each camera ran in the order previous, updated, updated, previous with history reset between runs. All four renders used the same regenerated geometry. The previous setting disables both the new indirect light and the tone curve change. The GPU timing for each setting is the mean of two runs. The difference includes the lighting and tone curve changes on the same scene. The luma column uses the median of the bottom 35% of the first capture per setting, with display RGB weighted by (0.2126, 0.7152, 0.0722) on a 0 to 255 scale.

| Camera | Luma before | Luma after | GPU before | GPU after |
|---|---:|---:|---:|---:|
| Under canopy | 6.14 | 40.70 | 3.75 ms | 4.35 ms |
| Facing the forest floor | 6.21 | 41.98 | 3.70 ms | 4.53 ms |
| River clearing | 55.52 | 81.79 | 5.98 ms | 6.17 ms |

The previous and updated lighting both left 0.12% of the clearing frame at luma 250 or higher. Repeating the 12-view accumulated gallery comparison with the new light gave mean RGB gaps of 4.75, 3.33, 5.74 and 7.43 at 40, 65, 120 and 240 m respectively. The mean was 5.31 and the per-pixel MAE was 27.07. The geometry and packed depth output are unchanged from the atlas audit.

### Terrain and river checks

The procedural start moved within the basin when the network was regenerated. Old absolute cameras can sit above or below the ground. Use `--views` for surface-relative heights. The drainage audit on the 144 km terrain found 969 reaches with 924 internal joins. Every reach had non-increasing levels and every internal endpoint had a downstream start at the same coordinates and elevation. The test covers the drainage polylines. Fine channels can still be lost on the coarse terrain mesh at long distance. Flow speed is derived from grade and bed profile. The simulation does not model transient floods.

Use these commands for the first matched camera, a river-level view, and the drainage check.

```powershell
target/release/smart_imposter.exe --size 1600x900 --radius 8000 --wind 0 --dlss quality --frames 96 --views "-1450.74,1.7,-272.66,397.3,1.6;-1450.74,1.7,-272.66,397.3,1.6;18.30,3.1,-9.38,127,-8" --view-opts "reset=1,skip=16384;reset=1;reset=1" --shot shots/lighting.png
cargo test --release --locked growth_tests::audit_drainage -- --ignored --nocapture
```

## Reproduce

Run from the repository root with the usual assets and environment. Python needs NumPy and Pillow. The two gallery audits use separate output directories. To compare older impostors to a fixed mesh, pass `--analyse-only --mesh-reference <updated-folder>` on the older capture directory, with the same species list, cameras and mode. This writes `fixed-mesh.csv` alongside `metrics.csv`. Older builds need the same debug 13 instrumentation for comparable masks.

```powershell
cargo build --release --locked
cargo test --release --locked
python tools/impostor_audit.py shots/depth
python tools/impostor_audit.py shots/lit --accumulated --species Black_Poplar,European_Beech,Norway_Spruce
target/release/smart_imposter.exe --size 1920x1080 --radius 1200 --wind 0 --clouds off --dlss quality --frames 360 --views "0,1.7,0,0,2;-150,1.7,-150,40,4;0,45,0,30,-10;0,180,0,40,-25" --view-opts "reset=1;reset=1;reset=1;reset=1" --shot shots/forest.png

foreach ($preset in "temperate","boreal","rainforest","savanna","desert","tundra","mediterranean","alpine","snow") {
    $env:SI_TEST_BIOME = $preset
    cargo test --release --locked growth_tests::audit_canopy -- --ignored --nocapture
    if ($LASTEXITCODE) { throw "Failed canopy test for $preset" }
}
Remove-Item Env:SI_TEST_BIOME
```

## Globe, ground, weather and surf

The local and globe shaders now share the hexagonal sampling code in `shaders/ground.glsl`. Texture colour, normal and ambient occlusion use the same weights. The ground shader drops subpixel noise bands while retaining their mean. The local and globe grass fades carry colour and shade into the ground. The globe also weights distant crown colours by wooded area at each vertex. Reeds now fade by distance along the viewing ray, including altitude.

The cloud march filters middle and high clouds by projected size. Cirrus uses Earth-fixed coordinates because projecting a radius onto its own tangent plane removed horizontal variation. A descending sightline from inside a cloud layer can cross the limb and enter a higher layer. The local cloud now obscures the higher one. Rain uses the camera height in both worlds. Through the cloud base, the same rain optical depth is divided smoothly in front of and behind the cloud. Liquid surfaces use the current rain rate directly. Wettable surfaces retain a history of the passing rain.

A low, gently sloping, sparsely vegetated shore can show sand even where a coarse map cell reports water. The wet band extends above the active wash. `shaders/surf.glsl` uses a shared travelling phase for sand run-up and foam, with depth, shelter and wave energy controlling the breakers. The existing ocean simulation still drives offshore waves. Run-up is a visual model over the mapped shoreline. It cannot predict tides, erosion or flooding.

### Reproduce the survey

Build each version separately and keep a copy of the baseline executable. Run the audit from the repository root with the Earth data, scanned materials, Pillow and NumPy available. The example uses a baseline copy at `shots/earth-review/before.exe`. The baseline and updated build must have the same ground assets and survey cameras.

```powershell
python tools/globe_audit.py shots/earth-review --tag old --exe shots/earth-review/before.exe
python tools/globe_audit.py shots/earth-review --compare old
python tools/globe_audit.py shots/earth-review --compare old --analyse-only
```

Open `index.html` in the output directory to compare renders. The CSV reports display luma and mean absolute RGB change on a 0–255 scale. Changes measure image differences only. The audit also checks the sampled ecoregion codes, output dimensions, frame counts, weather selection and whether the renderer reached its streaming limit. The first two commands render the scenes. The third only rebuilds the report from completed captures and their logs.

| Set | Cameras | Settings |
|---|---:|---|
| Biome survey | 84 | First site for each of 14 biomes at 2.5 m, 250 m, 3.5 km, 35 km, 350 km and 8,500 km. 960 × 540, wind and clouds off, 48 frames per view plus streaming. |
| Weather and water | 13 | Sand, shore, open water, cloud layers, rain and storm search. 1280 × 720, clouds on, 72 frames per view plus streaming. |

Both sets use DLSS Ray Reconstruction Quality with a history reset per view. Roads are off to isolate terrain and vegetation. A biome label describes the starting coordinate. Higher cameras naturally include other biomes. The weather selection is a map search. In this run the German site had no nearby storm, so the storm search frame records that outcome. A separate 8 km local scene tests the same river camera in fair weather, rain and storm conditions. The globe comparisons use matching cameras, but wave and weather phases can differ as assets stream.

### Reproduce the motion check

Capture 144 frames at 30 fps from the renderer's fixed 60 Hz sequence clock. The earlier frames give the coastline time to load. Check the log for the saved sequence before playing it.

```powershell
$env:SI_SEQ = "144,2"
$env:SI_ROADS = "off"
target/release/smart_imposter.exe --globe --size 1280x720 --dlss quality --at "25.7901,-80.1278,5,43,-16" --wind 7 --weather fair --clouds on --frames 990 --shot shots/earth-review/surf.png
Remove-Item Env:SI_SEQ, Env:SI_ROADS
ffmpeg -framerate 30 -i shots/earth-review/surf_seq%02d.png -frames:v 144 -c:v libx264 -pix_fmt yuv420p -crf 16 shots/earth-review/shoreline.mp4
```

### What to look for at each scale

The survey uses the 14 sites in `tools/stage/places.py`. The 2.5 m views show individual plants and the scanned materials. At 250 m, low vegetation begins to give way to terrain shading. At 3.5 km, the crowns give way to canopy coverage. The 35 km and 350 km views test regional colour, coastlines and relief. The 8,500 km views check the planet silhouette and atmospheric rim. The two most distant views include large areas outside the selected habitat.

| Biome | Observations in this survey |
|---|---|
| Tropical moist | Deep shade at the base of the trees changes to a bright, nearly continuous canopy. The valley cutting across it is visible at 3.5 km. |
| Tropical dry | Shorter, patchier crowns reveal pale soil. Relief is low and the regional view has little contrast. |
| Tropical conifer | Exposed clearings break up the dark forest. The high views show stands following the ridges. |
| Temperate broadleaf | A shaded floor gives way to lighter crowns. Fields and woods remain distinct at 3.5 km. |
| Temperate conifer | Darker groves and green openings follow the slope. Snow remains visible on higher terrain. |
| Boreal | The forest and lake edges remain distinct from above. Small channels look angular at a distance. |
| Savanna | Scattered trees leave red earth visible between them. Open ground dominates the regional image. |
| Temperate grassland | Short grass previously ended in a strong arc at 250 m. Colour now continues into the more distant field. |
| Flooded grassland | Reed patches give way to wet ground and channels. Shading now accounts for camera height above the reeds. |
| Montane grassland | Close green tufts give way to a dry upland slope. Pale peaks become visible higher up. |
| Tundra | The colour change beyond the grass is softer. Lakes and open rolling ground remain distinct. |
| Mediterranean | Dark groves alternate with light exposed slopes. The regional view includes the coast. |
| Desert | Scattered shrubs thin out over pale soil. Low contrast in the hazy distance makes individual dry channels hard to see. |
| Mangroves | The camera starts in an opening. Small islands and tidal passages are clearer from 250 m and 3.5 km. |

For the 250 m shots, `strip_range` is the range of median display luma across eight 140 × 35 pixel strips, starting at x = 410 and y = 260 in the 960 × 540 frame. It measures the visible foreground band in the grassland and tundra fixtures. It is sensitive to genuine landscape variation elsewhere.

The baseline `37e6e76` and updated survey gave these results. The updated numbers are from the second survey. Clouds were disabled in both biome sweeps.

| Location at 250 m | Baseline strip range | Updated strip range |
|---|---:|---:|
| Flint Hills, Kansas | 56.70 | 3.11 |
| Arctic foothills, Alaska | 32.98 | 11.27 |

Two updated renders of the 84 biome views differed by a mean absolute 1.41 display values per channel, with a maximum per-view mean of 7.10. Streaming duration, accumulated samples and the simulation clock can vary between runs. Small image differences need visual inspection. The motion check used the updated surf before the last rain and cloud optimisations.

### Weather and GPU checks

The local verification used an 8 km forest, native 1280 × 720, 64 frames per camera and Vulkan validation. The same 247 nearby plants and 233,666 top-level instances were present at the river under all three weather settings. In a separate climb, the original 1,600 m storm view showed an abrupt line through the cloud. Correcting the eye height removed it there. A pronounced boundary is still visible between the grey rain and the bright underside of the storm at 1,100 m and 1,300 m.

```powershell
target/release/smart_imposter.exe --size 1280x720 --dlss off --ss 1 --validation --frames 64 --wind 0 --radius 8000 --clouds on --views "18.3,3.1,-9.38,127,-8;18.3,3.1,-9.38,127,-8;18.3,3.1,-9.38,127,-8;0,1600,0,55,-12" --view-opts "reset=1,weather=fair,wind=5;reset=1,weather=rain,wind=5;reset=1,weather=storm,wind=11;reset=1,weather=storm" --shot shots/earth-review/river.png
```

GPU timing used the RTX 5080 at 1280 × 720 with DLSS Ray Reconstruction Quality and clouds on. Each build rendered each camera twice consecutively with a history reset, 56 frames before the capture and `SI_PROF_FRAMES=120` to restart timing after streaming. `SI_SEQ=0,1` set the fixed clock and `SI_ROADS=off` matched the survey. The table reports the mean of the two GPU profile times per location in milliseconds. The globe views used weather cameras 2, 4, 6 and 10 (zero-based), then the tundra at 250 m and the temperate broadleaf site at 3.5 km, both fair with 6 m/s wind.

| Camera | Baseline | Updated | Updated repeat |
|---|---:|---:|---:|
| Beach | 6.495 | 7.870 | 7.455 |
| Open ocean | 5.455 | 6.440 | 6.090 |
| Below clouds | 5.940 | 6.365 | 6.805 |
| Forest rain | 7.235 | 8.045 | 8.315 |
| Tundra | 6.530 | 6.600 | 6.800 |
| Forest at 3.5 km | 7.570 | 7.740 | 8.170 |
| Mean | 6.5375 | 7.1767 | 7.2725 |

Near-plant counts and the number of top-level instances matched in all three passes. Two samples of the first updated run had frame times over 30 ms, including higher DLSS times. Both runs are shown. The change in total time includes every GPU stage. The baseline is the renderer after the atlas, lighting and river work in PR #34.
