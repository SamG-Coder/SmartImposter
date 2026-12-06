# How SmartImposter works: storyboard

`docs/video/how_smartimposter_works.mp4` (rendered locally, not in git; posted at
https://x.com/SamGCoder/status/2129392169513615430): 1080 × 1080, 30 fps, no sound, 80.5 s,
fourteen slides.

The video follows the manner of the reference clip the owner supplied, but uses none of its
content. Each slide has a bold headline at the top left with its key words in yellow, and one
grey line under it that comes in a moment after the cut. Below them sits one diagram that builds
up and then holds. A number goes in a pill under the picture it comes from, and a small grey
footnote names where that number comes from. Slides change on hard cuts. The video ends on a
title card with credits.

Each slide is drawn by `tools/explainer_video.py` round pictures rendered by the engine. The
moving engine shots come from scripted camera paths (`--path`, `src/campath.rs`), saved frame by
frame at a fixed 1/60 s, with every second frame kept for 30 fps. The atlas pictures come from
`--dump-atlas`.

## Engine runs (from the private stage, `D:\SmartImposter-stage-explainer`, each through `engine_run.sh`)

| Run | Command | Clips |
|---|---|---|
| Tree | `smart_imposter --gallery --species Beech --path docs/video/tree.path --shot shots/vid/tree --size 936x1080 --wind 0 --path-warm 120` | `orbit_mesh`, `orbit_imp`, `shadow_mesh`, `shadow_imp` (the shadow clips re-rendered lit with `docs/video/shadow.path`) |
| Heavy tree | `SI_PARTS=1 smart_imposter --gallery --species Beech --path docs/video/heavy.path --shot shots/vid/tree --size 936x1080 --wind 0 --path-warm 120` | `heavy_lit`, `heavy_wire` (debug view 14): from the whole tree in to 2 m from a bough; `SI_PARTS` prints the parts' triangle counts |
| Box | `smart_imposter --gallery --species Beech --path docs/video/box.path --shot shots/vid/tree --size 1440x900 --wind 0 --path-warm 120` | `orbit_box` (debug view 13) |
| Band | `smart_imposter --gallery --species Beech --path docs/video/lod_sweep.path --shot shots/vid/tree --size 1440x900 --wind 0 --path-warm 120` | `lod_sweep` (debug view 1, mesh distance swept 4 → 60 m, from the row's west end) |
| Forest | `smart_imposter --path docs/video/forest.path --shot shots/vid/forest --size 936x1080 --wind 0 --path-warm 120` | `hook_lit`, `hook_lod` (22 m over the clearing) |
| Globe | `smart_imposter --globe --path docs/video/globe.path --shot shots/vid/globe --size 1440x960 --weather fair --wind 0 --path-warm 120` | `descent` (8,000 km, north up, to 300 m over Lake Como) |
| Atlas | `smart_imposter --gallery --species Beech --dump-atlas shots/atlas/beech ...` (a fresh cache) | `beech_albedo/depth/normal/sky.png` (Beech 01_A) |

(`tree_wide.path` holds the box and band clips together, as first rendered.)

The typeface is Segoe UI, the owner's choice. It is one setting: `EXPLAINER_TYPEFACE=segoe` (the default: Segoe UI Black, Bold, Semibold,
Regular) or `inter` (Inter ExtraBold, Bold, SemiBold, Regular, looked for in `EXPLAINER_FONT_DIR`).

Then: `python tools/explainer_video.py <stage>/shots/vid <frames>` and
`ffmpeg -framerate 30 -i <frames>/%05d.png -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart how_smartimposter_works.mp4`.

## Slides

Colour code throughout: green is the real model (mesh), yellow the stand-in (impostor), red only
"too heavy". The engine's LOD view (debug 1) draws meshes green and impostors red, and inside the
band, where each ray takes one or the other, the denoiser averages the two into a red-brown. The
compositor splits every plant pixel of that view into its share of the two (by its red : green
ratio) and draws it again in the palette, so mixed pixels show as green and yellow mixed.

| # | Seconds | Headline / grey line | Picture | Numbers on screen (source) |
|---|---|---|---|---|
| 1 | 0.0–5.5 | **Millions of trees, ray traced** (all white: yellow is kept for the stand-in) / near trees are the real model; far trees and low plants, a cheap stand-in | the forest from 22 m over the clearing: lit, and "what draws each pixel" (the LOD view, recoloured) | 5.87M trees (README: 5,872,027 canopy trees); about 10 ms a frame (README, Performance: 9.9–10.5 ms at eye level and in the forest, RTX 5080, 2560 × 1440) |
| 2 | 5.5–12.0 | **One real tree is too heavy** / a scanned European beech: every leaf is real geometry | the beech lit and with its triangle edges drawn (debug view 14), the camera closing from the whole tree to 2 m from a bough | 316 parts · 22.1M triangles, then one leafy bough 52,000–92,000 triangles; footnote: a trunk of 152,640 and 315 boughs (measured with `SI_PARTS`: boughs of 51,995 or 91,809, 22,144,839 in all) |
| 3 | 12.0–18.0 | **Far trees become stand-ins** / impostors: the tree photographed once from 144 directions | the mesh → its 12 × 12 atlas filling frame by frame, then the frame facing the camera boxed as the camera circles | 144 = 12 × 12 views (README §2); 320 × 448 px frames, 89 MB (bake line) |
| 4 | 18.0–23.0 | **Each frame keeps four layers** / per pixel, so the stand-in can be lit like the real tree | one side frame of the dumped atlas: colour, depth (blue far to warm near), normal, sky seen; all four up by 1.3 s | 3.25 bytes a pixel compressed (README §2) |
| 5 | 23.0–28.0 | **As a stand-in, a tree is one box** / the GPU's ray tracing hardware finds every ray that enters a box | the gallery row drawn as stand-ins with their boxes outlined in yellow (debug view 13) | real model 22.1M triangles; stand-in 1 box |
| 6 | 28.0–33.0 | **Inside the box: a small program** / on the GPU, for every ray that enters any tree's box | a box in perspective round one frame of the tree, a ray going in to a hit on a leaf (traced through the frame's real coverage); three steps: pick a frame (drawn: the three frames round a direction, the nearest boxed), march its depth, report the leaf | none |
| 7 | 33.0–40.0 | **Marching the baked depth** / step along the ray until it is behind a leaf: that leaf is the hit | the depth of one real frame and the row cut through it; the cut, across just the tree's width in that row (deeper into the tree downward) drawn as the leaves the frame saw and the thin shell behind them; a ray stepping in; the hit and its colour | up to 40 steps (`marchFrame`) |
| 8 | 40.0–45.0 | **The stand-in beside the real tree** / lit with its baked normal and sky, from any side | real model and stand-in side by side, the camera circling | 22.1M triangles against 1 box; footnote: the stand-in renders a little paler, its shadow darker |
| 9 | 45.0–50.0 | **Shadows: the march toward the sun** / from a point on the ground, march toward the sun through the frame | left: rays toward a sun 38° up through the side frame's real coverage, grey where a leaf blocks them, white where they reach the sun; right: the stand-in's shadow in the engine | sun 38° up (`--sun 35,38`, the default) |
| 10 | 50.0–58.0 | **Near the camera: the real model** / across a band each ray picks one or the other, so no tree pops | the gallery row from its west end in the LOD view (recoloured, cropped to the trees) while the switch is swept out, slowed while the near beech is in the band; a ×4 magnifier on its crown ("each pixel one or the other"), up from 1.6 to 6.8 s and fading over the picture; a distance bar in metres (model / band / stand-in for this beech) with the near beech marked "34 m away"; from the start of the card: "Demo: the switch sweeps out from the camera; normally this beech switches at 53–67 m"; legend: real model, both (the band), stand-in | band 53–67 m for this beech in normal use (README §6: 44–56 m × the LOD scale, height ÷ 16 at most 1.2); the bar: (mesh distance ∓ 6 m) × 1.2 from the path's lod keys; 34 m measured from the path's camera to the tree |
| 11 | 58.0–64.0 | **The whole forest: about 10 ms a frame** (no figure without stand-ins: each beech is 316 instances and the engine stops at 8M instances, README §6, so about 25,000 such trees) / 5.87M trees ray traced at 2560 × 1440, then cleaned up by an AI denoiser | bars for three views (neutral colour); a line at 16.7 ms = 60 frames a second | 9.9, 10.5, 8.6 ms, RTX 5080, DLSS Ray Reconstruction Quality (README) |
| 12 | 64.0–70.0 | **Side by side** / one beech, near and far | a two-column table, real model against stand-in | 22.1M triangles / 1 box; 316 parts / 1; nearer than 53 m / beyond 67 m; baked once: 89.3 MB atlas |
| 13 | 70.0–77.0 | **Then the whole Earth, full size** / the same stand-ins, streamed in from orbit down to the treetops | the globe from 8,000 km (north up) to Lake Como at 300 m | 15.7 ms a frame at Lake Como from 300 m, the last 3 s (README, globe table) |
| 14 | 77.0–80.5 | title card: **SmartImposter**, ray-marched stand-ins for millions of trees | the opening pictures, dimmed | credits |

The direction-map slide ("Which frames face the camera?") of earlier cuts is left out: it is not
one of the six points, and two reviewers found it jargon.

## Engine additions made for it

- `--path file --shot folder [--path-every 2] [--path-warm 90]` (`src/campath.rs`): scripted
  camera paths, several clips a file, recorded frame by frame in one run (forest scenes and the
  globe; the globe waits for each view to stream in before it saves a frame).
- Debug view 13: the lit picture with each impostor's box drawn as a wireframe
  (`shaders/impostor.rint`; `shaders/main.rgen` and `src/renderer.rs` treat it as the lit view).
- Debug view 14: the lit picture with the plants' triangle edges drawn (`shaders/tri.rchit`); where
  the triangles are smaller than a pixel the surface turns light.
- `SI_PARTS` also prints each variant's parts by size (largest, median, smallest triangle count).
- `--dump-atlas` writes all four layers of the first baked atlas (albedo, normal, depth, sky).

## Review (fresh reviewer, seventh pass, on the cut before the fixes below; told the typeface is settled)

Manner: "mostly yes": the format, title and grey line, labelled panels with a number under each and a
pill round the winning figure, step-by-step builds, the table, the end card, about 5 s a scene.
Departures: yellow used both for the stand-in and as a general highlight; dead areas on some
slides; legends past the panel edge; plain grey timing bars.

Teaching: the heavy tree "shown well"; the bake shown; the box overlay and the depth cut "the
strongest diagrams", but "pick a frame" is only listed; the shadow understandable; no pop "weak";
the forest timings clear, the Earth asserted.

Its defects, most serious first: the band's ×4 inset fades through black while its label stays
(about 54.5 s) and is on screen too briefly; the stand-in reads paler, its shadow darker, beside
"same tree, same sun, same camera"; yellow on figures that are not the stand-in ("about 10 ms",
"15.7 ms"); "pick a frame" never drawn; the march cut's leaves narrower than the line across the
frame; the closing band pill over the distance caption, and the demo band's end against 53–67 m;
"this beech, 34 m" (distance) beside "this 26 m beech" (height); the globe's blocky edges at
66–69 s and white patches on the lake at 70 s; "Mesh" against "real model"; dead space and a
legend past its panel; thin box outlines; dim footnotes.

Verdict: "I would not call it ready to show until defects 1–6 are fixed." The owner approved this
cut on 2026-12-06 ("Yeah thats good").

### Fixed after this review (on the PR)

1. The magnifier fades over the picture, not through black, stays up 1.6–6.8 s, its caption on a dark backing.
2. The comparison's footnote says what shows: "the stand-in renders a little paler, its shadow darker".
3. Yellow only for the stand-in: the opener's headline and its frame-time pill and the globe's 15.7 ms pill are white.
4. "Pick a frame" drawn: the three frames round a direction beside step 1, the nearest boxed.
5. The march cut spans the tree's width in its row; the leaves fill the cut.
6. The band: the bar's caption no longer under the pill; "the near beech, 34 m away" against "this 26 m tall beech"; the pill says the switch was moved out for the demo.
Also: "Mesh" is "Real model" on the bake slide.

### Eighth review (fresh, on the cut with the small fixes; told the typeface is settled)

Manner: matches in most of the format (title, coloured key phrase, grey line, footnote, pills
under their pictures, step-by-step builds, table, end card, 5–6 s a scene); wordier and busier
than the reference; neutral bars with no comparison.

Teaching: the bake "well shown"; the box and the march "the strongest part ... genuinely
understandable"; the shadow "shown and coherent"; the hand-over shown, "no pop" still asserted.

Its defects, most serious first: the band caveat said "moved out" while the bar showed the band
nearer than 53–67 m (reworded after the review: "Demo: the switch sweeps out from the camera;
normally this beech switches at 53–67 m"); the band's light green hard to tell from the model's
green, and the engine view's yellow dull; the box outlines hairline and pale olive; the Earth pill
about 2 s and the stand-ins not visible in the dive; "Its triangles" shows edges only close up;
four layers of text per scene, small text unreadable at phone width; the opener's legend past
the right margin; the cost bars with no comparison; the shadow diagram not visibly the march
picture; the Normal layer's pink against the red of "too heavy".

Verdict: "I would not call it ready to show until at least defects 1–4 are fixed and the
captions are thinned out."
