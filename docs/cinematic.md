# From a Fly to a Planet

One continuous take inside the 1:1 Earth: it starts on a grain of soil in a paddock by Lake
Eildon, Victoria, seen through the compound eyes of a bush fly; the fly is taken by a welcome
swallow, the swallow by an Australian hobby; the camera leaves the hobby's eye and climbs until
the whole Earth is in the picture. Everything is drawn by the engine as it runs: the same
ray-traced world at every scale, no cuts, no loading, nothing pre-rendered.

| | |
|---|---|
| ![fly](images/cine/fly_rest.jpg) 0:01 through the fly's eyes, resting on the soil | ![fly](images/cine/fly_open.jpg) 0:23 over the grass: every cell one ommatidium |
| ![swallow](images/cine/swallow_water.jpg) 1:00 through the swallow's eye, over the lake | ![hobby](images/cine/hobby_climb.jpg) 1:36 through the hobby's eye, ringing up |
| ![free](images/cine/free_lake.jpg) 2:04 the camera on its own | ![earth](images/cine/earth.jpg) 2:54 16,000 km up |

## Running it

```
smart_imposter --cine cines/fly_to_planet.txt --fullscreen --size 2560x1440 --dlss performance
```

| Option | Meaning |
|---|---|
| `--cine file` | play a sequence (implies `--globe`); dark while its first frame streams in, then one take to its end |
| `--cine-stage name` | only that stage (`fly`, `swallow`, `hobby`, `space`): each starts from its own second, nothing carried over |
| `--cine-from name`, `--cine-at s` | from a stage, or a second, to the end |
| `--cine-pace ms` | shortest time a frame stays on screen (default 16.667: real time at 60 fps) |
| `--cine-hud` | debug overlay: stage, time, height over the ground, the picture's scale, the optics in use, whose eye, frame time and late frames, streaming, TLAS instances, near trees, micro squares, animal parts, LOD distance |
| `--cine-watch actor,m[,az,el]` | look at an actor from outside instead (development) |
| `--cine-stills "s;s;..." --shot prefix` | stills of those seconds (each waits for streaming), then exit |
| `--dew on\|off` | the micro ground's dew on any globe view |

Recording (OBS Studio, as `tools/record_tour.ps1` is set up: a profile and scene collection named
`SmartImposter Showcase`, 2560x1440 at 60 fps, a Game Capture of `smart_imposter.exe`, hotkeys
Ctrl+Alt+Shift+F11 / F12 to start and stop):

```
powershell -File tools/record_cine.ps1
python tools/cine_post.py "<the recording it prints>" captures/fly_to_planet.mp4 --seconds 174
```

`record_cine.ps1` starts OBS and the sequence, records, and prints the engine's own timings of the
take. `cine_post.py` cuts the take out of the recording (between the dark before and after it) and
encodes H.264 at 60 fps; nothing else is done to the picture. With `-Pace 33.4` the take runs at
half speed, every frame held for two of the recorder's, and `cine_post.py --paced` keeps each frame
once: a fixed-timestep capture, for a DLSS mode that does not hold 60 fps. That is then not a
real-time recording and must not be called one.

## The sequencer (`src/cine.rs`)

A sequence is a text script: a site on the Earth, a clock, stages, actors with timed keys
(seconds, metres east and north of the site, height over the ground), camera keys, and tracks for
gaze, exposure and lens. `Cine::at(t)` gives the frame for any second: where every actor is, how
it is posed, where the camera is and through what optics. It depends on `t` and the script alone
(and the terrain), so the paths, poses and cameras are the same every time, any stage starts on
its own, and it steps a fixed 1/60 s per frame. The clouds, the sea and anything else the engine
animates from its own running clock are not yet tied to the sequence's second: they differ from
run to run with how long the first frame took to stream in.

- **Paths** are cubic curves through the keys at their seconds, in the site's tangent frame,
  put on the ground along the line to the Earth's centre. Heights are over the globe's ground as
  it is drawn close up (the micro ground's plane), so a crumb does not jolt a flight path; a key
  can sit an animal on the ground itself.
- **A catch** (`catch fly 38`) brings the hunter's grip (bill tip or feet) onto its prey at that
  second by a correction eased in and out over 1.2 s; from then the prey's place is the grip's.
  A swallow's prey is swallowed (gone 0.35 s on), a hobby's is carried.
- **Cameras**: `eye <actor>` (the actor's eye and head, with a gaze track), `chase <actor>`,
  `free` (a smooth curve through a run of keys; heights in even steps of their logarithm, so one
  run goes from 200 m to 16,000 km). A change of camera blends place and orientation; optics
  blend where they can (camera and bird are both direction fields over the picture) and switch
  half way where they cannot (a compound eye), in a short dark (`dark=`).
- **Leaving an eye**, none of that animal is drawn for the camera until the camera is well away:
  the animals are built to be seen through each other's eyes, not as close-up models.
- Positions are f64 Earth-centred; the renderer's frame has the camera at its origin, so the
  same code carries a fly 2.5 mm over the soil and a camera 16,000 km up.

What is scripted and what is not: the paths and their timing are choreography. An animal's
heading, climb, bank (from the sideways part of its acceleration against gravity), wing beat,
tail, bill, feet and head are worked out from how its path moves (`src/animals.rs`).

## The optics (`shaders/optics.glsl`, `shaders/main.rgen`, `shaders/facet.comp`)

### The fly: two compound eyes

An ommatidium is one sample of the world: a lens some 25 um across over a light guide, looking
along its own axis, taking in a cone a couple of degrees wide. There is no picture inside it.
The engine traces exactly that:

- **Axes.** Each eye is a hexagonal lattice on its own chart, centred on an acute zone 25
  degrees to the side of straight ahead. The angle between neighbours is 2.5 degrees there and
  grows with the angle psi from the zone as 2.5 (1 + psi / 120) degrees, to 4.8 degrees at the
  eye's limit 112 degrees out: about 3,600 ommatidia an eye. Behind the head neither eye looks
  (black in the picture).
- **A ray per pixel, drawn from its ommatidium's cone.** For every pixel the ray generation
  finds the ommatidium that looks that way and draws one ray from a Gaussian about that
  ommatidium's axis, leaving from that ommatidium's place on the eye's surface (eyes 1.24 mm
  apart, 0.62 mm in radius: neighbouring ommatidia see a thing a centimetre away from different
  places, as they do).
- **The cone's width.** The lens's diffraction blur (wavelength / lens diameter: 0.5 um / 25 um
  = 1.15 degrees) convolved with the light guide's own acceptance (taken as 1.25 degrees, the
  pupil closed in daylight), as Gaussians: 1.7 degrees at half height (Snyder 1979's
  approximation). Where the lattice is coarser than that samples cleanly the cone is 0.62 of
  the angle between neighbours.
- **One value per ommatidium.** `facet.comp` replaces the denoiser while the camera is a fly's
  eye: every pixel of an ommatidium's cell shows the mean of that ommatidium's rays (40 taps
  from the middle 70% of the cell, where every pixel is its own), in linear light, then tone
  mapped. No history: a fly's photoreceptors answer within a frame.
- **The picture** is an even fan about straight ahead: the side edges look 140 degrees from it.

What the lattice really is: the 2.5 to 4.8 degrees holds between neighbours along the line out
from the zone. Round the zone the spacing shrinks instead (1.7 degrees at the eye's limit), so the
lattice is not "finest ahead" in both directions as a fly's is. The 1.7 degree cone applies only
within 12 degrees of the zone (about 70 ommatidia of 3,600); the rest use 0.62 of the outward
spacing, a chosen factor. Each eye's picture is cut where the two fields meet straight ahead:
ommatidia that look across that line are not drawn, and there is no binocular overlap.

What is measured and what is chosen: the facet size, the diffraction term and the form of the
acceptance function are from the literature below. The housefly's interommatidial angles are
reported as 2-4 degrees, finest ahead (Land 1997; 3.9 degrees horizontally and 2.4 vertically as
means in the 1966 measurements); the lattice's law (2.5 degrees growing linearly from one zone),
the zone's direction and the eye's reach are a model fitted to that range, not a measured map of
*Musca vetustissima*. The light guide's 1.25 degrees is a value within the reported range.

What it leaves out: a fly's photoreceptors see ultraviolet, blue and green, not red; the picture
keeps the engine's red, green and blue. Flies pool six receptors from six neighbouring
ommatidia onto one cartridge (neural superposition), which raises sensitivity, not acuity, and is
not modelled. The cone's width does not change with wavelength or light level. The cells'
darker rims are a way of drawing where one ommatidium ends: the fly sees no rims.

### The birds: the picture is the retina's map

A bird's retina samples the gaze far more finely than the side of its field. The picture does
the same: at an angle e from the gaze a degree takes `M(e) = A / (1 + e / e2)^2` of the picture,
so the gaze is magnified and the periphery compressed, continuously, with no edge to a "zoom".
Two numbers set it: how far from the gaze the picture's side edge looks, and how much finer the
gaze is than that edge.

| | side edge | gaze / edge | why |
|---|---|---|---|
| welcome swallow | 125 degrees | 2.5 | a wide field with a narrow blind sector behind: a hunter that is also prey (Tyrrell & Fernández-Juricic 2017, the tree swallow) |
| Australian hobby | 100 degrees | 4 | a raptor's narrower field and steeper retina |

Motion vectors for the denoiser use the same map (`birdPlace`) for the land. The rest of what
DLSS Ray Reconstruction is given does not: its depth is along the head's axis (zero or negative
past 90 degrees to the side) and its camera matrices are a 60 degree pinhole's, and the animals
themselves have no motion vectors of their own (a bird's own wings, the prey it chases). The
picture's side bands and the animals are where it will smear.

These are approximations, and the ratios are chosen, not measured: no ganglion cell map of
either species was found. The map is also finer at the gaze only along the line out from it:
round the gaze (tangentially) the hobby's edge is 1.13 times coarser and the swallow's edge is
finer than its gaze (0.59), and shapes at the side edge are squashed to about a quarter along
that line. With the side edge 125 degrees out, 110 degrees behind the swallow is not in the
picture: more than a real swallow's blind sector. A bird has two eyes, and a swallow or a falcon two foveae in each (one
looking sideways, one ahead; Tucker 2000 puts a falcon's deep fovea about 40 degrees off the
head's axis); the picture has one gaze, the head's. A falcon resolves two or more times what a
person does (Reymond 1985, 1987): a 1440p picture cannot show that, only where on the retina
the detail is. Birds also see ultraviolet. None of this is drawn.

### Water

Dew is geometry (`src/globe/micro.rs`): beads on the grass blades, the leaves and the pebbles,
drawn within 0.9 m of the camera. At a drop the ray generation takes Fresnel's share of rays
by reflection and the rest by refraction (n = 1.333), through the drop and out, up to eight
surfaces, and shades what the ray then meets: the world seen upside down in the bead, the sun's
glint on it. A drop casts no shadow and focuses no light on the leaf under it (no caustics).

## The animals (`src/animals.rs`, `shaders/animals.glsl`)

Built in code, at their own sizes, as parts that move against one another:

- **Bush fly** (*Musca vetustissima*; 6.5 mm): thorax, abdomen and halteres; a head with its two
  eyes, antennae and proboscis; six legs of two parts each (standing, folded in flight, the
  front pair rubbed together now and then while it sits); two wings. A 190 Hz beat is a blur at
  60 frames a second: seven copies of each wing across the stroke, each showing for its share.
  Flight is in straight stretches between saccades, ten a second, each turn over in 0.03 s with
  the body rolling into it and the head turning later and faster (Schilstra & van Hateren 1999,
  the blowfly).
- **Welcome swallow** (*Hirundo neoxena*; 15 cm, wingspan 29 cm) and **Australian hobby**
  (*Falco longipennis*; 32 cm, wingspan 80 cm; the species' published range is 30-32 cm and
  66-87 cm): body, head, lower bill, three sections of each wing with their flight feathers
  and coverts as separate feathers, two halves of the tail, legs with toes and claws. The wing
  folds at elbow and wrist; the beat is 8 Hz for the swallow, with the wing drawn in on the
  upstroke and pauses in the beat at cruising speed (Park, Rosén & Hedenström 2001, the barn
  swallow), and 5.5 Hz for the hobby with glides between; a fast descent draws the wings in.
  The head is held level against the body's bank and turns to what the animal is hunting.

The beat frequencies for the fly and the hobby, and the swallow's exact figure, are typical
values, not taken from a measurement of these species.

## Performance

RTX 5080, 2560x1440, the whole 174 s sequence played in real time (`--cine-pace 16.667`); frame
times are the engine's own (wall clock between frames; a frame is late if it took more than
18.7 ms).

| DLSS mode (render size) | fly | swallow | hobby | space | late frames |
|---|---|---|---|---|---|
| Performance (1280x720) | 16.67 ms | 16.67 ms | 16.67 ms | 16.79 ms (worst 20.8) | 82 of 10,440 (0.8%), all in the climb to orbit |
| Quality (1708x960) | 18.97 ms | 20.82 ms | 21.04 ms | 21.39 ms (worst 30.6) | 73% |

So in DLSS Performance (rays traced at 1280x720, shown at 1440p) the take holds 60 fps but for
0.8% of its frames (GPU: 10.6 ms a frame through the fly's eyes, 13.4 the swallow's, 13.9 the
hobby's, 11.8 in the climb), and it runs at 47-53 fps in Quality. A late frame stretches the
take, since the sequence steps a fixed 1/60 s a frame. While OBS records, the first three stages still hold 60 fps and the climb has more late
frames (199 of 3,719 in the recording run). The sequencer itself costs 0.07 ms a frame.

## Limitations

An independent review of this branch (a second agent, reading the code) found faults that are
not fixed yet. The ones that show in the picture: the resting fly drifts by up to 8 mm and sinks
towards the soil over its first nine seconds (the path's curve does not hold still between two
equal keys); a caught animal's pose snaps in the frames before the dark at each catch; a
hunter's head swings after a phantom of its prey just as its view fades in; the fly's blurred
wings show 1.6 times the light they should; normals on sloped micro squares are not transformed
correctly; the leaf litter is of European trees in autumn, in a Victorian spring.

- The paths are choreographed splines; nothing here is an animal deciding where to fly. The
  hobby climbs at 4.5 m/s, which is the best of a real one's ringing up, held for a minute.
- The animals are seen through each other's eyes and as shadows, not as close-up models: from
  outside and near they do not hold up, and the camera never looks at them that way.
- Victoria's trees are the engine's library (European and North American species chosen by
  biome): there are no eucalypts.
- The fly cannot see the swallow coming until it is about a metre off (a 15 cm bird is smaller
  than one ommatidium's 2.5 degrees beyond 3 m). That is the eye, not a fault of the take.
- The two changes of eye pass through a quarter of a second of dark.
- Beyond about 19,000 km the engine stops drawing the land, so the take ends 16,000 km up, not
  further.
- From 50 km to 500 km up the land cover's patches and the clouds are coarse.
- Among blades and litter a share (30%) of the sky's light that the nearest leaves hide is put
  back, standing in for the light leaves pass and scatter, which is not traced.

## References

- Land, M. F. (1997). Visual acuity in insects. *Annual Review of Entomology* 42, 147-177.
  (Interommatidial angles by species; acuity ~ 1 / (2 dphi).)
- The receptive fields of cells in the retina of the housefly (*Musca domestica*) (1966).
  *Proceedings of the Royal Society B*. (Mean angle between ommatidial axes 3.9 degrees horizontally,
  2.4 vertically.) https://scilit.com/publications/3f56a4e9c4cbfcf5d022a575919dc649
- Snyder, A. W. (1979). Physics of vision in compound eyes. In *Handbook of Sensory Physiology*
  VII/6A. (Acceptance angle as lens diffraction convolved with the rhabdom's acceptance.)
- Stavenga, D. G. (2003). Angular and spectral sensitivity of fly photoreceptors. I and II.
  *Journal of Comparative Physiology A* 189. https://link.springer.com/article/10.1007/s00359-002-0370-2
- Schilstra, C. & van Hateren, J. H. (1999). Blowfly flight and optic flow. I. Thorax kinematics
  and flight dynamics. *Journal of Experimental Biology* 202. van Hateren, J. H. &
  Schilstra, C. (1999). II. Head movements during flight. *JEB* 202. (Saccades about
  ten a second, up to 2000 degrees a second; the head turns later and faster, and is held
  against the thorax's roll.)
- Tyrrell, L. P. & Fernández-Juricic, E. (2017). The hawk-eyed songbird: retinal morphology,
  eye shape, and visual fields of an aerial insectivore. *The American Naturalist* 189, 709-717.
  https://doi.org/10.1086/691404
- Tucker, V. A. (2000). The deep fovea, sideways vision and spiral flight paths in raptors.
  *Journal of Experimental Biology* 203, 3745-3754.
- Reymond, L. (1985). Spatial visual acuity of the eagle *Aquila audax*. *Vision Research* 25,
  1477-1491. https://pubmed.ncbi.nlm.nih.gov/4090282/ Reymond, L. (1987). Spatial visual acuity
  of the falcon, *Falco berigora*. *Vision Research* 27.
- Potier, S. et al. (2016). Visual abilities in two raptors with different ecology. *Journal of
  Experimental Biology* 219, 2639.
- Park, K. J., Rosén, M. & Hedenström, A. (2001). Flight kinematics of the barn swallow
  (*Hirundo rustica*) over a wide range of speeds in a wind tunnel. *Journal of Experimental
  Biology* 204, 2741-2750.
- Czechura, G. V. & Debus, S. J. S. (1986). The Australian Hobby *Falco longipennis*: a review.
  *Australian Bird Watcher* 11(6). Sizes also from https://en.wikipedia.org/wiki/Australian_hobby

No external assets: the animals, the micro ground and the dew are generated by the code. OBS
Studio and ffmpeg are used to record and cut the video; neither touches the picture.
