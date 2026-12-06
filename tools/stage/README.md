# Staging folders for engine captures

The engine prunes and rewrites `assets\cache` while it runs, so captures never run on the
shared `D:\SmartImposter\assets`. Each capture job gets its own stage. Never reuse another
session's stage, and never touch the owner's (`D:\SmartImposter-stage-view`).

## Making a stage

```powershell
powershell -ExecutionPolicy Bypass -File tools\stage\make_stage.ps1 D:\SmartImposter-stage-<name>
```

A stage holds:
- `assets\cache` and `shots` of its own.
- Directory junctions from `assets\<name>` to the shared folders: aircraft, dlss, earth,
  grass, megaplants, procedural, props, rider, species, species_palm, species_snow, textures.
- Copies of `black_alder.mtree`, `cache\cloud_noise.bin`, `cache\erosion_v2_1024_72000.bin`,
  `cache\weather_map.bin`, and the `cache\forest` and `cache\tex` folders.

## Building

Build with DLSS, or the picture is not the owner's:

```powershell
$env:DLSS_SDK = "C:\Users\samue\Documents\Codex\2026-09-09\d-steamlibrary-steamapps-common-fallout-new\work\dlss5\ngx-sdk"
cargo build --release
```

The engine's start-up log must print `DLSS Ray Reconstruction: Quality`.

## Capturing

```powershell
python tools\stage\capture.py D:\SmartImposter-stage-<name> target\release\smart_imposter.exe <tag> 17n_red [--views street,air,high] [--debug N]
```

- **One engine process for all the views.** Never relaunch per picture.
- **Time of day.** The clock is 10:30 local solar time at the first view's longitude, so one
  region per run.
- **One engine at a time.** Every engine starts through the shared lock helper
  (`bash /d/SmartImposter/.claude/engine-lock/engine_run.sh <stage> <exe> <args>`, or
  `SI_ENGINE_RUN`). It waits its turn and while any other engine is up, the owner's window included.
  Never start an engine any other way.
- **Places.** `places.py` holds them: the first survey's 14, the Mojave and Erg Chebbi, and the
  second survey's 32.
- **Views.** `street` is 2.5 m. `air` is 250 m at −30°. `high` is 1500 m at −55°, looking down
  across the small plants' range edge.
- **Debug modes** (`--debug`): 1 is what each pixel hit, 3 the albedo, 8 the leaf transmission,
  10 the diffuse.
