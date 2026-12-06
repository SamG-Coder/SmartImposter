# Biomes and sub-biomes against the real places

The globe's plants come from RESOLVE's ecoregions (`src/globe/biomes.rs`): each has one of 14
biomes and may belong to a sub-biome (`src/globe/forest.rs` `SUBS`, `sub_index`) that says which
of the plant library's trees lead, how many stand, how tall and wide they grow, their colour, the
floor plants and the ground's colour (`shaders/globe.rchit` `gSub`). Fourteen real places, one per
biome, on roads Street View covers, are the yardstick; what they look like is in
`D:\SmartImposter-weather-stage\survey\REAL_PLACES.md`.

Work goes in rounds: change what the reviewers say hurts most, capture all fourteen places in one
engine run (a street view from 2.5 m and an aerial from 250 m each, 21 June 10:30 local, fair
weather, no wind), and give the pictures to fresh reviewers who score each place 0-10 at street
level and from the air against Street View and satellite pictures. Scores and faults below are
the reviewers' words, not the author's.

Survey scores before any sub-biome (first review, street / air): Costa Rica 3/5, Yucatan 2/4,
Sierra Madre 6/7, Steigerwald 5/5, Cascades 5/6, Kainuu 6/6, Kruger 3/3, Flint Hills 3/4,
Everglades 6/5, Altiplano 4/4, Toolik 2/2, Ronda 4/4, Saguaro West 1/1, Card Sound 3/3.

## Round 1

"Before" is the 14 sub-biomes as committed in `b8ccfa9` (r0), "after" is this round (r1).

**What changed**
- The middle layer (`grow_understory` layer 5, `Sub::saplings`, `sapling_share`): young trees of
  the place's own kinds, 1 to 4.5 m tall, one candidate every 3 m under the wood and two and a
  half times as many along its edge, so a wood is closed at eye level and its edge is a wall. The
  main biomes have it too: sealed in the wet and dry tropics and mangroves, mostly along the edges
  in temperate and boreal woods, next to none in open country.
- Shrubs on open land (`Sub::open_shrubs`): the Cascades' openings, Ronda's slopes, the bushveld,
  the tundra, the Yucatan and Costa Rica edges, mangroves get a shrub cover where the land cover
  says grass.
- Tuft size (`Sub::grass_size`): prairie, sawgrass, puna and tundra tufts grow larger, so the
  sward closes without more plants.
- The main biomes' trees (`BIOME_TREES`): no coconut palm or bamboo leading an inland tropical
  forest (the shore's palms stay), no pine or palm in a dry tropical forest, no birch, palm or
  bamboo in savanna, no black poplar spires on grassland or flooded grassland (and the wet-ground
  poplar a third as common), desert trees small and shrubby (an oasis keeps its palms).
  Fan-palm seedlings grow only in the wet tropics, mangroves and subtropical marsh.
- Scattered trees over open land (`Sub::scatter`) hold to the horizon: coarser tiles read the
  open share at their own grain.
- Colour: a beech wood's own foliage look (`shared.glsl` look 11, deep mid-green) and grey bark;
  rainforest bark dark and mossy, its foliage a shade deeper; crowns wider in the rainforest
  (1.45) and the beech wood (1.3) so the canopy closes from the air. Ground: the prairie's green
  holds from the air, the Cascades' openings are a dark shrub layer, the Everglades' ground is
  olive sawgrass with dark sloughs instead of dark peat.
- From the second review (before / with sub-biomes, `survey\SECOND_REVIEW.md`):
  - Its two regressions. Sierra Madre: straight Scots pines the clear majority again (0.86;
    Aleppo pine 0.08, oak 0.06), cold dark green, the floor pinkish-grey gravel instead of tan
    sand. Everglades: the sheet of grass back, the reed scaled to sawgrass height (0.55) over
    every candidate, cotton grass and most ferns out; tree islands lower, wider and closed.
  - One lawn-green grass everywhere: `Sub::sward` gives each sub-biome its grass kind: dry grasses
    in the dry thicket, dry mountain, bushveld, puna, Mediterranean and Sonoran places; wet ones
    (sedge, reed) in the marsh, tundra and mangroves.
  - Lime foliage: the main temperate, montane, Mediterranean, savanna and dry tropical biomes take
    the deeper summer green (look 11); the taiga and spire-forest look is darker and bluer.
  - Kruger: trees one every ~20 m to the horizon (scatter 0.08), more shrubs on open land, no
    thinning of mapped woods (that left a forest-floor tint without trees: the hard dark patches
    the review saw from the air), orange-red soil. Ronda: no thinning either, grey-brown stony
    ground instead of chalk. Kainuu: slimmer stems, more birch. Cascades: no umbrella pines.
    Steigerwald: taller rather than wider (trunks were stout), copper litter over more of the
    floor. Prairie: denser sward, taller closed creek woods. Puna: denser tussocks. Yucatan: no
    white aspen trunk.

**Two sites moved onto their roads.** The survey's points lie 200 m to several km off the
mapped roads (OpenStreetMap, the engine's own cache). At Ronda and Card Sound the street camera
ended up inside a pine crown and a sapling, so those two now stand on the named road itself
(Ronda 36.64367, -5.08814 heading 159 on the A-397; Card Sound 25.30143, -80.38727 heading 150
on Card Sound Road), as Street View does; both sets of this round were captured there.

**Where a sixteenth sub-biome can travel.** The sub-biome rides in the upper four bits of the
ground vertex's biome byte (0..15, all used now). The byte before it in the same word
(`tiles.rs` build_tile, `cover[c][2]`, read as `C.z` in `globe.rchit`) is a flag that is always 1
and is only tested `> 0.5`: storing 128 + seven bits there keeps the flag and gives 2048
sub-biomes, read from the nearest vertex like the biome. It costs no memory and no bandwidth;
the plant side (`Terrain::sub_biome`) is a byte already.

**Scores** (three fresh reviewers, blind: each place's two sets labelled A and B at random,
`key_r1.json` in the stage; judged against `REAL_PLACES.md`; street / air out of 10)

| Place | r0 (b8ccfa9) | r1 | Closer |
|---|---|---|---|
| 01 Costa Rica | 3 / 5 | 5 / 5 | r1 |
| 02 Yucatan | 3 / 3 | 5 / 4 | r1 |
| 03 Sierra Madre | 3 / 4 | 5 / 4 | r1 |
| 04 Steigerwald | 5 / 4 | 6 / 5 | r1 |
| 05 Cascades | 4 / 4 | 5 / 5 | r1 |
| 06 Kainuu | 5 / 6 | 6 / 6 | r1, narrowly |
| 07 Kruger | 3 / 3 | 4 / 4 | r1 |
| 08 Flint Hills | 4 / 3 | 6 / 5 | r1 |
| 09 Everglades | 2 / 4 | 4 / 4 | r1 |
| 10 Altiplano | 3 / 5 | 5 / 6 | r1 |
| 11 Toolik | 2 / 2 | 3 / 2 | r1 (snow is another session's) |
| 12 Ronda | 3 / 3 | 5 / 3 | r1 |
| 13 Saguaro West | 4 / 2 | 4 / 2 | same |
| 14 Card Sound | 3 / 5 | 5 / 4 | r1 street, r0 air |
| **Mean** | **3.4 / 3.8** | **4.9 / 4.2** | |

Lowered: Card Sound from the air (5 to 4): with the sapling wall its canopy became "a uniform
bright carpet"; r0's darker clumps on olive flats were closer. To rework in round 2.

**What the reviewers still put first** (in r1)
- Foliage too yellow and light everywhere; the beech canopy from the air is still lime, the
  conifers olive-yellow, the mangroves lime.
- Chalk-white trunks remain in the beech wood; pale birch/aspen stems at 01 and 02.
- Open floors: lawn under the Costa Rica forest's right side, under the Sierra Madre pines, in
  the Cascades' runs; Kainuu's stems still 40-60 cm and red from the ground.
- Too little woody cover: Kruger's thorn scrub under 10%, Ronda's scrub far below 80-90%, the
  tundra's mat 30-40%; the Yucatan canopy 70-75% from the air with yellow meadow patches.
- Ground colours: Kruger still pale yellow-tan (the red did not carry), Ronda cream-yellow,
  the Sierra Madre meadows near-white, the Altiplano's upper slope lime turf.
- Everglades: the tree island is one big lime block; the open marsh from the air is tan with
  green dots, no sloughs.
- Not fixable with the library (reviewers' words): vines and epiphytes, a thorn bush, a shrub
  willow, holm oak, palo verde and mesquite, tall saguaros if the cactus scan cannot scale,
  mangrove prop roots; red cliffs (terrain); island layout at Card Sound (water data).

**Rendering faults seen this round** (not plant choices)
- At Ronda plants stand on the A-397's carriageway and show through the road surface, though
  impostor.rint and the near-mesh path both clear a road's width; not found yet.
- Clouds differ between two runs with the same `--weather fair` (05 and 13 aerials).

**Frame times** (GPU ms, `SI_PROF_FRAMES=120`, one engine run per set; single runs, so about
+-10% is noise: the tundra and desert aerials came out faster with no change there)

| Place | street r0 | street r1 | change | air r0 | air r1 | change |
|---|---|---|---|---|---|---|
| 01 Costa Rica | 16.0 | 15.8 | -1% | 18.2 | 17.7 | -3% |
| 02 Yucatan | 10.0 | 10.6 | +6% | 13.6 | 13.8 | +2% |
| 03 Sierra Madre | 11.5 | 11.7 | +2% | 11.4 | 12.1 | +6% |
| 04 Steigerwald | 18.4 | 18.5 | 0% | 21.6 | 21.9 | +1% |
| 05 Cascades | 19.2 | 24.3 | +26% | 34.9 | 35.3 | +1% |
| 06 Kainuu | 16.0 | 16.2 | +1% | 16.6 | 16.2 | -2% |
| 07 Kruger | 12.9 | 12.1 | -6% | 13.8 | 14.4 | +5% |
| 08 Flint Hills | 12.5 | 16.1 | +29% | 15.0 | 17.2 | +15% |
| 09 Everglades | 9.1 | 10.7 | +17% | 11.2 | 12.9 | +15% |
| 10 Altiplano | 7.0 | 9.9 | +41% | 6.4 | 7.0 | +9% |
| 11 Toolik | 9.0 | 9.4 | +4% | 12.5 | 10.3 | -17% |
| 12 Ronda | 14.9 | 12.9 | -13% | 18.3 | 17.3 | -5% |
| 13 Saguaro West | 14.4 | 13.9 | -3% | 18.0 | 13.9 | -23% |
| 14 Card Sound | 9.8 | 11.8 | +20% | 17.4 | 16.2 | -7% |

Where it is slower and why: the grasslands (Flint Hills, Altiplano, Everglades) carry three to
four times the grass candidates and larger tufts, a closed sward instead of tufts on bare
ground: +17 to +41% at street level, from 7-12 ms. The Cascades street view has shrubs over its
open runs and saplings along the stand edges (+26%). Card Sound's saplings make the thicket wall
(+20%). (Cascades from the air is 35 ms before and after; the spruce cost is another session's.)

## Round 2

"Before" is round 1 (r1), "after" is this round (r2); both captured in one engine run each
through `engine_run.sh`, with the Ronda and Card Sound points on their roads.

**What changed**
- Card Sound from the air (the one place round 1 made worse): `Sub::clumps`, woods in clumps
  and bands ~90 m across with open flats between, full along the water (wetness) so the shore
  keeps a dark fringe; the flats tan to olive-brown; the mangrove look darker and less yellow;
  fewer young trees (0.8). The Everglades' tree island is broken into domes the same way.
- Foliage hue, not only brightness: round 1's look 11 left the beech canopy's blue/green ratio
  where it was (0.36 in both pictures). Looks 1, 2, 3 and 11 now pull each leaf toward a
  bluer, darker green at its own brightness (`shared.glsl` foliageLook).
- Beech bark to a mid grey (0.36 of the scan; 0.62 still read chalk-white), in the impostors
  and the near meshes.
- Floors: the rainforest's ground dark litter and fern everywhere (it was lawn where tree cover
  thinned), more ferns and young trees; the Sierra Madre floor and meadows a darker
  pinkish-grey, fewer pines (0.8), dark shrubs instead of saplings under them; the Cascades
  runs a shrub cover on every candidate, mostly true shrubs, ground greener-grey with rubble.
- Woody cover: `Sub::open_saplings`, young trees on open land as well (Kruger's thorn-scrub
  stand-in 0.3, Ronda's evergreen-oak thickets 0.35, the Sonoran small trees 0.08, Yucatan's
  clearings 0.5); more shrubs on open land at Kruger and Ronda, less dry grass at Ronda.
- Kruger's soil a deeper orange-red over 90% of the ground. Kainuu's stems slimmer (0.5). The
  Altiplano's ground straw over 92%. The tundra's open ground heath (with the summer snow
  fixed on its own branch, the plants are what is left), its ground olive with russet.
- The Sonoran ground tint stepped back to 45% and toward red-brown, as the desert session
  asked, for when the branches meet.

**Ronda's plants on the road.** Not the plants: the street shot was saved right after a road
tile (10/85/238, which has no ways) arrived from the network after 35 s, so the road appeared
in the last frames and the temporal history still held the plants that had stood there. An
empty tile is now on disk too; in r2 the road loads from disk before the shot and the plants
are gone from the carriageway (sheet 3).

**Looking for waste in what round 1 added.**
- Young trees are tree scans grown to ~0.1-0.3 of their size, and they changed from impostor to
  mesh at a full-size tree's distance (the band scales with the scan, `lod_scale`, and only
  grew for plants grown over 1.8x). The band now also shrinks for a plant grown to under 0.6
  of its scan (`clamp(grown / 0.6, 0.3, 1)`), the same in `renderer.rs` near_trees,
  `impostor.rint` and `tri.rahit`, so a 2 m sapling changes over where a 2 m plant does. It
  recovered little: Card Sound street -9%, Altiplano -7%, Everglades -5%, Flint Hills and
  the Cascades +1% (noise).
- Grass tufts: their boxes are the transformed scan bounds (`grow_understory`), so a larger
  tuft has a box exactly its size; no waste there.
- The extra cost is the plants themselves: three to four times the grass candidates on the
  grasslands, a shrub on every candidate of the Cascades runs. Not thinned (that would be
  trading picture for speed).

**Scores** (three fresh reviewers, blind, r1 against r2; these reviewers scored r1 a little
lower than round 1's did, so compare within the round)

| Place | r1 | r2 | Closer |
|---|---|---|---|
| 01 Costa Rica | 6 / 6 | 5 / 7 | r2, narrowly (street down: darker, less fill seen) |
| 02 Yucatan | 6 / 4 | 6 / 5 | r2 |
| 03 Sierra Madre | 4 / 4 | 4 / 5 | r2 |
| 04 Steigerwald | 5 / 4 | 6 / 5 | r2 |
| 05 Cascades | 4 / 5 | 5 / 6 | r2 |
| 06 Kainuu | 6 / 6 | 7 / 7 | r2 |
| 07 Kruger | 4 / 3 | 5 / 5 | r2 |
| 08 Flint Hills | 6 / 5 | 6 / 5 | same (unchanged) |
| 09 Everglades | 4 / 4 | 5 / 4 | r2, slightly |
| 10 Altiplano | 4 / 4 | 4 / 5 | r2 |
| 11 Toolik | 3 / 3 | 3.5 / 3.5 | r2 (snow on this branch still) |
| 12 Ronda | 4.5 / 2 | 4 / 3.5 | r2 (street down: "an orchard of small trees") |
| 13 Saguaro West | 3.5 / 2 | 4 / 3 | r2 |
| 14 Card Sound | 4 / 4 | 5 / 5 | r2 |
| **Mean** | **4.6 / 4.0** | **5.0 / 5.3** | |

Lowered at street level: Costa Rica (6 to 5: r1 "better filled but too bright") and Ronda
(4.5 to 4: the open-land young trees stand like an orchard; r1's picture also had the road
artefact). To rework in round 3.

**What the reviewers still put first** (r2)
- Foliage still too light and lime from the air at 01, 02, 04, 05; Flint Hills' sward a
  yellow-lime sheet; Kruger's crowns lush green where June is leafless grey-brown.
- Open floors and lawn: the Costa Rica floor 15-25 m deep on the right, Kainuu a mown lawn,
  the Cascades runs still lawn from the air, the Sierra Madre floor half green with cream patches.
- Woody cover too thin at Kruger (10-15%) and Ronda (25-35%); Ronda's young trees too regular.
- Everglades: no sawgrass sheet, a tan lawn inside the tree area; a banana-like herb.
- The Altiplano's slope green beyond ~30 m (the ground past the plants); a ring where the low
  plants stop at Flint Hills.
- Creek trees at Flint Hills read as spires from the air.
- Not fixable with the library (reviewers): conifer blocks in a beech wood (patch placement),
  vines, big-leaf herbs and mossy trunks, dark-barked pines, a thorn bush, sedge tussocks, shrub
  willow, palo verde, tall saguaros, holm oak; cliffs (terrain); Card Sound's islands (water).

**Frame times** (GPU ms, r1 -> r2)

| Place | street r1 | street r2 | change | air r1 | air r2 | change |
|---|---|---|---|---|---|---|
| 01 Costa Rica | 15.8 | 15.9 | +1% | 17.7 | 17.8 | +1% |
| 02 Yucatan | 10.6 | 10.3 | -3% | 13.8 | 14.1 | +2% |
| 03 Sierra Madre | 11.7 | 12.4 | +6% | 12.1 | 11.4 | -5% |
| 04 Steigerwald | 18.5 | 18.8 | +1% | 21.9 | 22.3 | +2% |
| 05 Cascades | 24.3 | 24.4 | +1% | 35.3 | 36.2 | +3% |
| 06 Kainuu | 16.2 | 15.2 | -6% | 16.2 | 16.7 | +3% |
| 07 Kruger | 12.1 | 11.6 | -4% | 14.4 | 16.2 | +13% |
| 08 Flint Hills | 16.1 | 16.2 | +1% | 17.2 | 17.0 | -1% |
| 09 Everglades | 10.7 | 10.1 | -5% | 12.9 | 13.5 | +5% |
| 10 Altiplano | 9.9 | 9.2 | -7% | 7.0 | 7.1 | +2% |
| 11 Toolik | 9.4 | 10.2 | +9% | 10.3 | 12.9 | +25% |
| 12 Ronda | 12.9 | 17.4 | +34% | 17.3 | 20.7 | +19% |
| 13 Saguaro West | 13.9 | 14.0 | 0% | 13.9 | 15.6 | +12% |
| 14 Card Sound | 11.8 | 10.7 | -9% | 16.2 | 16.0 | -1% |

Slower: Ronda (+34% street, +19% air) from a shrub on every open candidate and young trees on
open land, the scrub cover the reviews asked for; Kruger from the air (+13%) and Saguaro (+12%)
from the young trees on open land; Toolik's aerial (+25%) from heath on every open candidate.

## Round 3

"Before" r2, "after" r3, one engine run each.

**What changed**
- Costa Rica's fill: the shrubs grow 1.4x and are 5x as common under the trees, ferns and herbs
  1.5x their scans' size (`Sub::grass_size` now sizes ferns too). Round 2's change to the
  mesh/impostor band of shrunken plants is undone: it saved little (-9% at best) and may have
  flattened the near young trees, which is what the reviewer missed at Costa Rica.
- Ronda: the shrubs are the cover, grown to twice their scans (`Sub::shrub_size`: a maquis to
  the waist); its young trees on open land stand in groves of uneven size with gaps
  (`Sub::groves`, a field over 6-55 m, a thicket where it is high, a few strays where it is low),
  not an even scatter. Kruger's shrubs 1.6x, the Cascades' 1.5x.
- A closed sward: where a sub-biome's grass is over 2, up to twice the grass candidates (the
  Everglades, the prairie, the puna, the tundra). The marsh's sedge runs on under and between its
  tree islands; under a dry wood the grass is dry (the Sierra Madre). The taiga's floor bilberry
  (ferns, bracken and anemone left out of it), 1.4x; its ground darker. The puna without its
  green wheat and marram grasses. The Everglades' ground a darker olive.
- Leaf hue, looks 1, 3, 11, after measuring where the lime comes from (below).

**Where the lime comes from, from the air.** One engine run of the four aerials (01, 02, 04,
05) in the engine's debug views (`--views ...,-1,<mode>`): 1 shows what each pixel hit, 3 the
albedo, 8 the leaf transmission alone. In all four, impostor crowns cover the frame out to
its top band: the far canopy tint of the terrain (globe.rchit, past NEAR = 6 km) is not in
these pictures at all. The lime is the leaf albedo itself: in the beech wood about (0.042,
0.074, 0.023) linear, blue/green 0.31, the same near and far. The transmission adds a yellow
with almost no blue, about a tenth of the far band's light and less nearer; it is computed
from the albedo after the look, so it follows the look. The far band is lighter (R 73 near,
128 far, against 73 and 86 in albedo) from the light and the haze, not the plants. So the
looks change the albedo's hue: each leaf is pulled 0.7-0.75 of the way toward a blue-green at
its own brightness.

For the grasslands' far ground: there is no far grass tint except over wetlands (the reeds
past 330-620 m, globe.rchit); past the plants the ground is the ground material with the
sub-biome's tint (the Altiplano's straw). The Altiplano's green upper slope at street level is
then the plants, not the ground: its dry-grass list held wheat and marram grass, green scans.

**Scores** (blind, r2 against r3)

| Place | r2 | r3 | Closer |
|---|---|---|---|
| 01 Costa Rica | 6 / 6 | 7 / 6 | r3 |
| 02 Yucatan | 6.5 / 4 | 6 / 4 | r2, slightly |
| 03 Sierra Madre | 5 / 6 | 5 / 6 | same |
| 04 Steigerwald | 7 / 6 | 7 / 6.5 | r3, marginally |
| 05 Cascades | 5 / 5 | 6.5 / 5 | r3 |
| 06 Kainuu | 5 / 5 | 5 / 6 | r3 (air) |
| 07 Kruger | 5 / 3 | 4 / 3 | r2 (r3's street a closed green thicket) |
| 08 Flint Hills | 6 / 6 | 7 / 6 | r3 |
| 09 Everglades | 3 / 3 | 5 / 5 | r3 |
| 10 Altiplano | 4 / 6 | 4 / 6 | same |
| 11 Toolik | 3 / 3 | 4 / 3 | r3 (snow on this branch until the merge) |
| 12 Ronda | 5 / 4 | 6 / 4 | r3 |
| 13 Saguaro West | 4 / 3 | 4 / 3 | same |
| 14 Card Sound | 4 / 3 | 4 / 3 | same |
| **Mean** | **4.9 / 4.5** | **5.3 / 5.1** | |

Lowered: Kruger at street level (5 to 4: the shrubs at 1.6x closed it into a green thicket,
where the bushveld is open with red soil between) and Yucatan slightly (6.5 to 6). To rework.

**Frame times** (GPU ms, r2 -> r3)

| Place | street r2 | street r3 | change | air r2 | air r3 | change |
|---|---|---|---|---|---|---|
| 01 Costa Rica | 15.9 | 16.5 | +4% | 17.8 | 18.0 | +1% |
| 02 Yucatan | 10.3 | 10.9 | +5% | 14.1 | 13.8 | -2% |
| 03 Sierra Madre | 12.4 | 10.0 | -19% | 11.4 | 11.3 | -1% |
| 04 Steigerwald | 18.8 | 18.4 | -2% | 22.3 | 22.2 | 0% |
| 05 Cascades | 24.4 | 24.2 | -1% | 36.2 | 35.6 | -2% |
| 06 Kainuu | 15.2 | 15.7 | +3% | 16.7 | 16.7 | 0% |
| 07 Kruger | 11.6 | 12.0 | +3% | 16.2 | 16.3 | 0% |
| 08 Flint Hills | 16.2 | 20.9 | +29% | 17.0 | 19.4 | +14% |
| 09 Everglades | 10.1 | 11.5 | +14% | 13.5 | 13.7 | +1% |
| 10 Altiplano | 9.2 | 11.8 | +29% | 7.1 | 7.9 | +12% |
| 11 Toolik | 10.2 | 10.3 | 0% | 12.9 | 12.9 | 0% |
| 12 Ronda | 17.4 | 16.9 | -3% | 20.7 | 20.4 | -1% |
| 13 Saguaro West | 14.0 | 13.9 | -1% | 15.6 | 16.6 | +6% |
| 14 Card Sound | 10.7 | 11.4 | +7% | 16.0 | 17.4 | +8% |

Slower: the closed swards, twice the grass candidates (Flint Hills and the Altiplano +29% at
street level, +12-14% from the air; the Everglades +14%). Ronda's groves and shrub cover cost
about the same as round 2's even scatter (-3%): round 2's +34% is where it stays.

**What the library cannot give, and what could stand in** (the reviewers' "needs a plant or a
system", rounds 1-3)

| Item | Places | Stand-in from the library | Or new |
|---|---|---|---|
| Dark conifer blocks in a broadleaf wood | 04 | Norway spruce exists; it needs stand-scale patches (a clumps-like field per species, as `Sub::clumps`) | a system, no model |
| Clear-cuts and a stand-age mosaic | 06 | the age field and `clumps` could cut holes and even-aged blocks | a system, no model |
| Vines, epiphytes, mossy trunks | 01, 02 | bark tint does the dark trunk (done); none for vines | new models |
| Big-leaf tropical herbs | 01 | Plant_Xanadu (philodendron) grown 2-3x; the palms' shrubs (Alexandra, Lady, Cat) as understory | stand-in |
| Broad mixed tropical crowns | 01, 02 | English oak and beech grown wide (done in part) | new for true form |
| Dark-barked Mexican pines | 03 | Baltic pine with a dark bark tint, as the beech's grey (look-driven bark) | stand-in |
| Thorn bush 1.5-3 m | 07 | young goat willow and hazel (done), Shrub_Dead_Shrubs A/B grown 2x | new for true form |
| Leafless dry-season bush | 07 | the winter bare look (LOOK_BARE, 8) on Kruger's broadleaves and shrubs; dead shrubs | stand-in |
| Sedge tussocks, ichu bunchgrass | 10, 11 | Tufted_Grass and Grass_Clumps grown and clumped | new for the mounded form |
| Dwarf / shrub willow | 11, 05 | goat willow at 0.06 (done), hazel and elder kept small | new for true form |
| Palo verde, mesquite | 13 | Aleppo pine or goat willow small, a yellow-green tint; bark green needs the bark tint | stand-in, poor |
| Tall saguaro 3-8 m | 13 | Prop_Cacti's columnar variant scaled 2-4x upright (non-uniform scale works since b8ccfa9) | stand-in |
| Holm / kermes oak | 12 | English oak tinted dark grey-green, low crown; Shrub_Huckleberry_Oak grown 3x | stand-in |
| Mangrove with prop roots | 14 | goat willow, alder, hazel, elder (done) | new |
| Fine sawgrass with rust heads | 09 | Giant_Reed scaled 0.55 (done) with a rust tint | stand-in |
| Red cliffs, rock ridges | 10, 13 | boulders only | terrain system |
| Card Sound's islands, the beach rims | 14 | none | water / terrain data |

**Every main biome: its sub-biomes now, and the five largest ecoregions on its own list**
(area from the ecoregion grid, cells weighed by latitude; where a biome shows none, one
sub-biome covers all of it, for instance the Costa Rica forest stands for the Amazon, the Congo
and Borneo, the Toolik tundra for Antarctica's coasts and Siberia)

| Biome | Sub-biomes now (area, 1000 km2) | Largest ecoregions on the biome's own list (realm, 1000 km2) |
|---|---|---|
| 1 tropical moist | 1 wet tropical forest (19920) | none |
| 2 tropical dry | 2 tropical dry thicket (3752) | Sonoran-Sinaloan subtropical dry forest (Nearctic, 54); Lesser Sundas deciduous forests (Australasia, 49); Timor and Wetar deciduous forests (Australasia, 38); Sumba deciduous forests (Australasia, 12); Fiji tropical dry forests (Oceania, 9); all on its own list: 177 |
| 3 tropical conifer | 3 pine and oak of a dry mountain (754) | none |
| 4 temperate broadleaf | 4 European beech forest (4602) | Manchurian mixed forests (Palearctic, 505); Changjiang Plain evergreen forests (Palearctic, 445); Huang He Plain mixed forests (Palearctic, 432); Zagros Mountains forest steppe (Palearctic, 397); Central China Loess Plateau mixed forests (Palearctic, 360); all on its own list: 8243 |
| 5 temperate conifer | 5 dark spire forest (2066) | Sayan montane conifer forests (Palearctic, 370); Da Hinggan-Dzhagdy Mountains conifer forests (Palearctic, 250); Alps conifer and mixed forests (Palearctic, 150); Altai montane forest and forest steppe (Palearctic, 143); Carpathian montane forests (Palearctic, 128); all on its own list: 1818 |
| 6 boreal | 6 pine and spruce taiga (10310) | Eastern Canadian Shield taiga (Nearctic, 756); Midwest Canadian Shield forests (Nearctic, 753); Northern Canadian Shield taiga (Nearctic, 630); Mid-Canada Boreal Plains forests (Nearctic, 559); Eastern Canadian forests (Nearctic, 481); all on its own list: 5395 |
| 7 savanna | 7 African bushveld (14958) | Cerrado (Neotropic, 1898); Dry Chaco (Neotropic, 777); Mitchell Grass Downs (Australasia, 466); Brigalow tropical savanna (Australasia, 398); Carpentaria tropical savanna (Australasia, 370); all on its own list: 6414 |
| 8 temperate grassland | 8 tallgrass prairie (3555) | Pontic steppe (Palearctic, 995); Mongolian-Manchurian grassland (Palearctic, 877); Kazakh steppe (Palearctic, 799); Patagonian steppe (Neotropic, 581); Kazakh forest steppe (Palearctic, 422); all on its own list: 7061 |
| 9 flooded grassland | 9 subtropical marsh (291) | Zambezian flooded grasslands (Afrotropic, 245); Sudd flooded grasslands (Afrotropic, 195); Amur meadow steppe (Palearctic, 126); Nile Delta flooded savanna (Palearctic, 56); Saharan halophytics (Palearctic, 52); all on its own list: 924 |
| 10 montane grassland | 10 dry puna (904) | Central Tibetan Plateau alpine steppe (Palearctic, 638); Southeast Tibet shrublands and meadows (Palearctic, 454); North Tibetan Plateau-Kunlun Mountains alpine desert (Palearctic, 389); Tian Shan montane steppe and meadows (Palearctic, 294); Tibetan Plateau alpine shrublands and meadows (Palearctic, 276); all on its own list: 4131 |
| 11 tundra | 11 tussock tundra (8750) | none |
| 12 Mediterranean | 12 Mediterranean scrub and pine (2158) | Southwest Australia savanna (Australasia, 178); Chilean Matorral (Neotropic, 152); Murray-Darling woodlands and mallee (Australasia, 140); Coolgardie woodlands (Australasia, 131); California interior chaparral and woodlands (Nearctic, 114); all on its own list: 1267 |
| 13 desert | 13 Sonoran upland (2146) | South Sahara desert (Palearctic, 2926); North Saharan Xeric Steppe and Woodland (Palearctic, 1590); East Sahara Desert (Palearctic, 1546); Arabian desert (Palearctic, 873); Great Sandy-Tanami desert (Australasia, 811); all on its own list: 24248 |
| 14 mangroves | 14 mangrove thicket (548) | none |

## The merge and the wider sub-biome field

**Merged** (the owner's word): `claude/tundra-summer-snow-79bd99` (c558c2e: snow.rs,
snow.glsl, the northern lands' summer warmth) and `claude/desert-not-sand-sea-092d28` (cc8b0e5,
7598a8c: stony desert ground outside the real sand seas, globe.rchit groundMaterial, micro.rs).
Both merged without a conflict: the sub-biome tints apply after `groundMaterial`, so sub-biome
13's (now 45% toward red-brown) lies on the desert branch's stony ground. Pictures:
`shots\biomes\sheet_merge.jpg` in the stage (Toolik and Saguaro West before and after the
merge, the Mojave at 35.1, -115.4 and Erg Chebbi at 31.15, -4.02 after it). There is no
pre-merge capture of Erg Chebbi from this branch.

**Room for 2048 sub-biomes** (`tiles.rs` build_tile, `globe.rchit` main). The ground vertex's
third land-cover word is (f8, f9, flag, biome). The biome byte keeps the biome in its lower four
bits and the sub-biome's lower four in its upper four. The flag byte said "land cover here" by
being 255; now its top bit says it and its lower seven bits carry the sub-biome's upper seven.
The shader reads the flag as each vertex's top bit weighed by the triangle's barycentric
weights, exactly as it read the whole byte (`cover = covW > 0.5`), and the sub-biome from the
nearest vertex like the biome. No memory, no bandwidth. `Terrain::sub_biome` and `sub_of` are
bytes: 255 sub-biomes on the plant side until they are widened too.

Same views before and after the widening, and the same build twice for the noise floor (mean
absolute difference per pixel, 0-255; the renderer varies from run to run in the clouds, the
sampling and the moment a plant fades in):
summed over the 32 views (14 places and the Mojave and Erg Chebbi, street and air), the same
build twice differs by 92.5 and the merged against the widened build by 103.0; per view the two
are of a size, but for the Cascades and Ronda street views (5.1 and 4.8 against 3.6 and 2.9). A
fresh reviewer given those two views from all three runs, unlabelled, found "same land" at both:
"no plant that is present in one capture and missing from another, no different species, and no
colour shift over any land area"; the widened capture stood apart only in its clouds.

## The Red Centre: tufts, rock and the far ground (after the owner's flight, 6 Dec)

The owner flew the merged build beside Uluru: "heaps of grass here and even on Uluru, the close
up does not match fartaway". Their screenshot showed three faults, fixed in this order.

**Sub-biome 22's grass was a lawn.** The understory's grass is drawn with the sward look (10)
unless a look is asked for, and that look keeps three quarters of the scan's green. The dry-grass
patch (2.9 m across, 0.85 m tall) was also grown at 1.3 its size, and the closed-sward `dense`
factor doubled its candidates: about 3.5 times the ground was under tuft outlines.

The fixes:
- A new Sub field, `grass_look`. Sub-biomes 15 to 22 set it to 6, the dusty sun-bleached look:
  straw to grey.
- Evenly spread desert tufts (Sub `even`) no longer get the `dense` doubling.
- Sub-biome 22 has grass 5.0 and grass_size 0.55. That makes tufts 0.15 to 0.65 m tall, 0.39 m
  on average. With the 0.12 × 1.6 arid weight, 0.96 of the 2.3 m candidates keep one, which is
  about 40% of the ground inside tuft outlines.
- The Gobi (18) loses the doubling too: about 46% inside outlines, down from 92%.

**Plants on bare rock.** A new `desert_rock` in forest.rs is the ground shader's rock rule on
the CPU side. In the desert biome it ramps from a slope (1 − cos) of 0.025 to 0.12, about 13° to
28°: groundMaterial's stony-desert rule, without its ragging noise. Elsewhere it uses the cliff
rule, 0.38 to 0.55 (about 52° to 63°). It is zero in a sand sea. The slope is the terrain's over
8 m. In sub-biomes 13 and 15 to 23, an understory plant (all but the rocks) or a tree is left
out with that probability.

**Near against far.** The small plants end at their own draw distance, not at the understory
rings. catalog.rs `lod_for` gives a 0.85 m tuft 330 m and a desert shrub about 400 m, thinning
over the last fifth (impostor.rint). Beyond that the ground was bare. globe.rchit now gives the
ground of sub-biomes 15 to 23 the colour the plants near by average to:
- the plant's colour seen from above, over the share of the ground it covers,
- faded in by the 3D distance exactly as the plants fade out,
- and none on the rock.

The colours are computed, not measured, because the owner's engine was running. Each starts
from the scan's alpha-weighted mean leaf albedo (linear). textures.rs normalises it to a
luminance of 0.085 for grass and 0.09 for foliage, then come the mean tree tint, the dryness
tint and the look, and 0.8 for the shade inside a tuft:
- dry grass in look 6 gives (0.080, 0.073, 0.053),
- greasewood gives (0.041, 0.045, 0.023),
- cotton grass in look 10 gives (0.052, 0.052, 0.025).

Cover under blades, by sub-biome: 15 6%, 16 1%, 17 none, 18 25%, 19 5%, 20 30%, 21 12%, 22 30%,
23 10%. These are estimates. The first 14 sub-biomes are unchanged.

The stage recipe and the capture scripts are now in the repository (`tools/stage/`), and the
place list is in `tools/stage/places.py`.
