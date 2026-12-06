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
