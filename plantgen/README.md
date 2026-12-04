# plantgen: one picture of a plant in, a SmartImposter species out

An offshoot of the engine: a picture (or a structure drawing, or a structure file) goes in, and a
species pack in the engine's own format comes out, which the engine loads beside its scanned
species and bakes to an impostor with its own baker.

```
tools/.venv/Scripts/python plantgen/plantgen.py picture.png --name Tree_Something --hints hints.json --install assets
smart_imposter --species Tree_Something            # a forest of it; the first load bakes the impostors
```

**State of it (4 December 2026): the pipeline runs end to end, and what it grows does not yet pass
an independent review beside the scanned species.** The verdicts are in [Results](#results);
[What is not right yet](#what-is-not-right-yet) lists why. Nothing below should be read as a claim
that the plants look right.

Needs the tools' Python environment (`numpy`, `pillow`) plus `scipy`.

## The stages

Each stage is a file of its own and leaves its result on disk, in `plantgen/plants/<name>/`.

| | stage | code | leaves |
|---|---|---|---|
| 1 | picture → structure | `picture.py` (photo or render), `drawing.py` (structure drawing), or a hand-written file | `structure.json`, `structure.png` (+ `_side`, `_top`), `classes.png` |
| 2 | structure → plant | `grow.py`, `leaves.py`, `bark.py` | `preview.png` |
| 3 | plant → species pack | `pack.py` | `pack/<name>.mtree`, `.json`, four textures, `.rig` |
| 3b | pack → impostor | the engine (`renderer.rs` `bake_impostors`), on first load | `assets/cache/impostors/*.bc` |
| 4 | in the engine | `show.py`, `engine.py` | the captures, `engine.json` |

### 1. Picture to structure

The structure file (`structure.py` has the whole schema) is plain JSON in metres: a skeleton of
nodes (position, radius, parent), crown clumps (centre, radii, density), bark and leaf colour,
leaf shape and size, and a few habit numbers. It is the one thing stage 2 reads, so this stage is
pluggable: anything that writes that file will do.

Three ways in, all through `plantgen.py`:

* **A picture** (`picture.py`). Measured from the picture with no model and no person:
  the plant against its background (alpha; a plain background; or sky above and ground below, with
  cloud streaks and the plant's shadow told apart); wood against leaf (bark is redder than leaf and
  sky and so than any mixture of the two); the trunk and visible boughs (the wood mask thinned to
  a skeleton, radius from its thickness); the crown as a grid of small clumps wherever the picture
  has leaves, each as dense as the leaves are there; leaf and bark hue; a rough leaf size from
  single specks of leaf where the resolution allows.
* **A structure drawing** (`drawing.py`), in the style of the post the idea came from: black wood
  as thick as it is, green outlines round the clumps, on white; optionally a second drawing from
  above (`--top`). The black is thinned to the skeleton, what the green encloses becomes the crown.
  `drawing.render` writes the same kind of drawing from any structure, which is how every structure
  made here is saved for looking at.
* **A structure file**, as it is.

What one picture cannot give, and where it comes from:

| | source |
|---|---|
| scale | `height` in the hints; else 12 m for a tree, 1.5 m for a shrub |
| depth | assumed: visible boughs are tilted out of the picture plane and, for drawings, set again a quarter turn round (`imageops.lift`, `revolve`); the crown's clumps are repeated round the trunk's axis as far out as they were seen (`imageops.rings`), and the middle of the crown is left bare |
| wood inside the crown | not seen; grown by stage 2 |
| leaf shape, bark kind | the hints |

**The hints are where a person or a model is in the loop.** For the three test plants below the
hints were written by Claude after looking at the picture; each hints file says so in its `by`
field. Everything else in stage 1 ran unattended. No outside service was called and no picture was
downloaded.

### 2. Structure to plant

`grow.py`, deterministic from a seed (`numpy` generator; same structure and seed, same plant):

1. *Variation*: turned, scaled to the variant's age (a young variant keeps only the trunk as a
   leader, with the crown brought down the stem and narrowed upward), the trunk bent, clumps moved
   and some left out; free clumps turned about the axis by a different angle at each height.
2. *Boughs* by space colonisation (Runions, Lane and Prusinkiewicz 2007) towards points scattered
   in the clumps: first one bough to the middle of each group of clumps, then the rest. Growth is
   done in a sheared space so that boughs leave the trunk at the habit's angle, climb, and arch out.
3. *Shape*: a random walk along each bough (gnarl), sag along its length, upturned ends.
4. *Thickness*: the pipe model (exponent 2.4); wood seen in the picture keeps the thickness seen.
5. *Wood mesh*: a tube per branch with collars at the joins and a flare at the foot.
6. *Leaves*: six spray meshes per species (a twig, two orders of side twigs, leaves cut to the
   leaf's outline, so nothing is alpha tested), instanced on the ends and outer lengths of the
   grown wood until the crown carries its leaf area.

Textures are made here (`leaves.py`, `bark.py`): no scan is read or copied. Four variants per
species by default, oldest first, as the catalog expects.

### 3. Plant to impostor

`pack.py` writes exactly what the scanned species have: `<name>.mtree` (the format of
`src/asset.rs`, through `tools/mtree_io.py`), `<name>.json` (`src/catalog.rs`), and the four
textures the shaders read (foliage colour + alpha, foliage normal + translucency, bark colour, bark
normal + occlusion). **No impostor format was invented and nothing here writes an atlas**: the
engine's existing baker bakes each variant the first time the pack is loaded and caches it like
any other species.

Generated packs live apart from the scans, in `assets/species_gen/`. The engine change for that is
small (`src/catalog.rs` `add_dir_only`, `has_packs`; `src/main.rs`): it loads that folder as well,
`--species` picks among its packs as it does among the scans, and a generated species asked for
alone is the whole catalog.

### 4. In the engine

`show.py` builds a private stage (`engine.py`: its own `assets/` with copies of the wanted scanned
packs, its own caches; the shared assets and their caches are never written), starts the engine
there, and takes: the plant close up from both sides, its variants, a detail, its impostor at
150 m and 500 m, a forest of it alone (eye level, the same with impostors forced from 3 m, 30 m
up, 200 m up), the same mixed with scanned species (`--mix`), and side-by-side pictures with a
scanned species at the same distances and sun (`--beside`). It waits for any other running
engine before starting its own.

### 5. Movement

**The engine has no wind for plants.** Nothing in `src/` or `shaders/` moves a tree, a mesh part or
an impostor; the README says so of the scans ("No wind: the Megaplant and Megascans wind data is
ignored"). So the generated plants stand still like every other species, and nothing was faked.

What the generator already provides: `pack/<name>.rig`, written for every variant: the skeleton
(position, parent, radius, branch order per node) and every spray's placement. A spray is its own
instance whose transform has its origin at the twig's foot, so it is already a pivot.

What wind would take in the engine (a proposal, not built):

1. *Near plants (meshes).* The parts of a plant are TLAS instances. Sway is a per-frame change to
   the instance transforms of the near plants: each spray turned a little about its foot (flutter),
   and each bough's sprays carried along by the bough's bend. The wood is one mesh per variant, so
   bending it means either splitting it into one rigid piece per bough (the rig has the hierarchy)
   or refitting its BLAS each frame; the first is cheaper. Cost: the instance list of the near
   plants rewritten every frame and a TLAS refit.
2. *Impostors.* `impostor.rint` marches a ray through the baked depth atlas in the plant's own
   space. A bend can be had by displacing each march sample by a wind offset that grows with height
   and distance from the trunk (and the plant's box padded by the largest offset); shadow rays go
   through the same shader, so the shadows would move with it. The offset has to be the same field
   the mesh parts use, per plant and per time, or a plant jumps where mesh and impostor cross-fade.
3. *The denoiser.* DLSS Ray Reconstruction needs motion vectors for the moving hits (the previous
   frame's offset at the same point), or moving foliage will ghost.
4. *The scans* could use the same path: their parts are instances too, though without a rig file
   the bough hierarchy would have to be derived from the assembly.

## Results

Three test plants. For each, `plantgen/plants/<name>/` holds the input, `classes.png` (picture
route), `structure.json` and `structure.png`, `preview.png`, the engine captures (`close_front`,
`close_back`, `variants`, `detail`, `impostor_150m`, `impostor_500m`, `forest_*`, `mixed_*`, and
for the round trip `beside_near`, `beside_mid`, `beside_far`), `timings.json`, `engine.json` and
the engine's logs. Two inputs are not in the repository because they are not ours to pass on (a
crop of the post's drawing, a crop of a Fab library thumbnail); their hints files are, and the
write-up says where they came from.

**Every verdict below is an independent reviewer's** (a fresh reviewer per round, given the
pictures and not the author's opinion), not the author's. Earlier rounds on a made-up test tree
and on two earlier versions of the round trip also failed; the generator was changed after each.

| | Tree_Gen_Beech (round trip) | Tree_Gen_Umbrella | Shrub_Gen_Boxwood |
|---|---|---|---|
| input | `inputs/beech_render.png`: the engine's own render of the scanned European beech, tallest variant, cropped | the structure drawing in the post's screenshot (side view only, 330 px wide) | a 264 x 432 px crop of the Fab library's Boxwood thumbnail |
| route | picture | structure drawing | picture |
| hints (by Claude) | kind, height 26.2 m, leaf ovate, bark smooth, flat sprays | acacia-like: height 9 m, pinnate leaf and its colour, bark colour and kind | height 1.7 m, leaf elliptic 2.8 cm, bark colour |
| stage 1, seconds | 2.1 | 2.5 | 0.4 |
| stage 2 (grow four variants), seconds | 2.7 | 3.7 | 1.7 |
| stage 3 (textures, pack), seconds | 2.4 | 1.9 | 1.1 |
| engine first load, seconds (of which the impostor bake) | 86 (2.5); 31 to 37 on earlier runs of the same plant | 32 (0.8) | 35 (0.2) |
| variants: height m / sprays / triangles | 26.2 / 1625 / 1.4 M down to 13.6 / 296 / 0.26 M | 10.2 / 1086 / 5.1 M down to 5.5 / 238 / 1.1 M | 2.1 / 1272 / 0.93 M down to 1.1 / 678 / 0.49 M |
| impostor frames | 320x448 px, 89 MB a variant | 320x448 px, 89 MB | 160x160 px, 16 MB |
| forest of it alone | 4.87 M trees; 4.7 / 4.3 / 4.9 / 5.9 ms a frame (eye level, the same with impostors, 30 m up, 200 m up) | 4.87 M trees; 3.7 / 3.8 / 4.9 / 5.1 ms | none: the forest scene places shrubs only at forest edges, so a shrub alone grows nothing |
| mixed with scans | 3.71 M trees with beech, oak, birch; 3.7 to 4.9 ms | 4.87 M trees with Aleppo pine, oak; 3.7 to 5.2 ms | 6.25 M trees and 54,320 shrubs with beech, hazel, heather; 3.3 to 4.0 ms |
| **review, close up** | **does not pass** as the same species; "passes at a glance" as a tree, "reads as a young birch or aspen" | **does not pass** as a tree or as an acacia | **does not pass** as a boxwood; "a generic thin young shrub" |
| **review, 150 m (impostor)** | **does not pass** as the same species; marginal as a tree | passes as "a thin generic tree"; not as an acacia | passes as "a small shrub"; not as a boxwood |
| **review, 500 m (impostor)** | **does not pass**: "a grey-blue ghost barely darker than the sky" | passes as "a smudge on a stick"; not as an acacia | "passes only by absence": two or three pixels |
| **review, forest / mixed** | far: passes as "generic broadleaf carpet"; near: "an even-aged pole plantation"; in the mixed pictures the reviewer could not reliably tell generated from scanned beech | far and mid: passes as open woodland; near: does not pass; beside the scanned pine "plainly the synthetic one" | the reviewer could not positively find it in the mixed pictures |

Frame times are from single runs on an RTX 5080 at 1600x1000 with DLSS Ray Reconstruction; other
sessions were using the same GPU, so they are indications, not a benchmark. The engine first
load is the whole start of the engine (terrain, textures, acceleration structures); only the
figure in brackets is the bake.

Checked and true: the same structure and seed write byte-identical packs (two runs compared by
hash); the shared assets and their caches were not written by any run here.

## What is not right yet

In the reviewers' order of damage, across the three plants:

1. **Foliage is an even, see-through haze.** The scanned beech carries its leaves in layered
   plates on boughs with sky between them and a dense top; the generated one sprinkles them through
   the crown. For plants that should be opaque (boxwood, an acacia's flat crown) there is a small
   fraction of the foliage needed.
2. **Branch orders are missing.** Wood goes from arm-thick boughs to hair-thin twigs. Twigs are
   straight polylines, as pale as the trunk, some bare; there are no collars worth the name; boughs
   end in stubs.
3. **Stage 1 reads too little.** Of a dozen boughs plainly visible in the beech picture about five
   are found, as kinked stubs; the trunk is lost at about 60% of the height and the assumed leader
   is set beside it, which grows two parallel stems. The crown becomes a grid of equal balls.
   Depth is invented (a symmetric ring), since one view cannot give it. A plant cut by the crop's
   edge keeps the cut as a flat flank; stray fragments become foliage.
4. **Impostors of the generated plants wash out with distance** (pale and blue at 150 m and
   500 m) while the scanned beech keeps its green: thin, evenly spread foliage loses cover and
   colour when baked and minified. The engine's baker is unchanged; the fault is in what it is
   given.
5. **Leaves.** Size measured from specks of leaf is unreliable (13 cm for the beech); the
   generated ones read as narrow and paired; near-black or lime with no middle tones; neon when
   back-lit; a few come out white.
6. **Trunk, foot and bark.** A plain tube with a cone for a foot; bark colour taken from a sunlit
   trunk comes out birch-white; no bark texture is visible at any distance.
7. **Variants** are scalings of one recipe; the small ones are not young plants.
8. **Captures.** `detail` is not close enough to judge a leaf; the forest views have no tree
   nearer than about 40 m, so they do not test the mesh-to-impostor change; the mixed pictures do
   not mark which trees are generated.

Not built or not tested:

* Wind (see above): the engine has none.
* Needle species: the code path exists (`leaves.needle_textures`, `brush`: alpha cards) and has
  never been run through the engine.
* The side-plus-top-view drawing route runs (tested once on a drawing rendered from a hand-written
  structure) but its depth matching is crude and no reviewer has seen its output.
* Palms, grasses, climbers, anything that is not a trunk with a crown.
* No biome grows a generated species on its own account: they grow when asked for with
  `--species`. A generated plant carries 300 to 1,600 instanced parts against the scans' 100 to
  400, which was not measured beyond the frame times above.

## Files

```
plantgen.py   the one command: picture | drawing | structure -> species pack
picture.py    stage 1: a picture -> structure
drawing.py    stage 1: a structure drawing <-> structure
imageops.py   thinning, skeletons, crown clumps, assumed depth
structure.py  the structure file
grow.py       stage 2: structure -> meshes (boughs, sprays)
leaves.py     leaf outlines, meshes and textures
bark.py       bark textures
pack.py       stage 3: the species pack
preview.py    a quick look without the engine
engine.py     a private stage for the engine; one engine at a time
show.py       stage 4: the captures
inputs/       test inputs and their hints
plants/       results per test plant
```
