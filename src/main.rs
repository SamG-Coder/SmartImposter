//! SmartImposter: a hardware ray traced forest renderer.
//!
//! Trees closer than the LOD distance are traced as real geometry (every twig instance of the
//! Megaplant in the TLAS). Trees beyond it are single AABBs whose intersection shader ray-marches
//! a baked parallax octahedral impostor.

mod accel;
mod aircraft;
mod atlas;
mod biome;
mod asset;
mod bc7;
mod catalog;
mod cloudnoise;
mod dlss;
mod erosion;
mod flight;
mod flypath;
mod globe;
mod lawn;
mod gamepad;
mod pilot;
mod textures;
mod tour;
mod animals;
mod cine;
mod walk;
mod gpu;
mod kcd;
mod skyrim;
mod mesh_mask;
mod renderer;
mod world;

use anyhow::{Context, Result};
use glam::{DMat3, DVec3, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use renderer::{Globals, ImpostorSettings, Renderer};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

struct Args {
    asset: String,
    width: u32,
    height: u32,
    shot: Option<String>,
    /// A real place (`--site lat,lon`): terrain, water and forest from the Earth data.
    site: Option<[f64; 2]>,
    /// The 1:1 globe (`--globe`): terrain and trees stream in from the Earth data around the camera.
    globe: bool,
    /// Globe start: lat, lon (deg), height above the ground (m), heading (deg from north), pitch (deg).
    at: [f64; 5],
    /// Globe clock: start time (UTC "YYYY-MM-DDTHH:MM"; default 10:30 local solar time on the June
    /// solstice at the start) and speed (simulated seconds per second; default real time, or
    /// stopped when capturing).
    time: Option<String>,
    time_rate: Option<f64>,
    /// Several cameras in one run (`--views`): x, height above ground, z, yaw, pitch.
    views: Vec<[f32; 7]>, // + optional mesh LOD distance and debug mode (-1 = unchanged)
    /// --view-opts "k=v,k=v;...": per view of --views, settings that otherwise hold for the whole
    /// run (weather, wind, move: the --bench-move walk, mask: SI_MESH_MASK, ser and march: the ray
    /// tracing pipeline, seq: frames saved, reset: the view as at a run's start), so that one engine
    /// run can show one view several ways
    view_opts: Vec<Vec<(String, String)>>,
    frames: u32,
    cam: Option<[f32; 5]>,
    lod: f32,
    debug: u32,
    ao_rays: u32,
    sun: [f32; 2],
    imp: ImpostorSettings,
    species: Option<String>,
    lod2: f32,
    lod_band: f32,
    lod2_band: f32,
    spacing: f32,
    radius: f32,
    /// Aerial perspective strength (1 = clear day, 0 = off).
    haze: f32,
    dump_atlas: Option<String>,
    validation: bool,
    vsync: bool,
    gallery: bool,
    /// `--park`: hills of lawn with groves and single trees (world.rs World::park), walked
    park: bool,
    /// `--walk on|off`: the first-person walking camera (walk.rs) instead of the fly camera
    /// (key V switches). Default: on in the park, off elsewhere.
    walk: Option<bool>,
    /// `--rider x,z,heading`: the snowboarder (assets/rider/snowboarder.acm, tools/humans) stands
    /// on the ground there, facing heading degrees (the forest scenes)
    rider: Option<[f32; 3]>,
    /// `--tour file`: a scripted globe camera tour for recording (tour.rs)
    tour: Option<String>,
    /// `--cine file`: a cinematic sequence (cine.rs). `--cine-stage name`: only that stage of
    /// it; `--cine-from name`: from that stage to the end; `--cine-at s`: from that second.
    /// `--cine-pace ms`: shortest time a frame stays on screen (a recorder's frame time).
    /// `--cine-watch actor,m`: the camera circles that actor instead (to look at it).
    /// `--cine-stills "s;s;..."` with `--shot prefix`: stills of those seconds, then exit.
    cine: Option<String>,
    cine_stage: Option<String>,
    cine_from: Option<String>,
    cine_at: Option<f64>,
    cine_pace: f64,
    cine_watch: Option<(String, f64, f64, f64)>,
    cine_stills: Vec<f64>,
    /// `--cine-hud`: the debug overlay (stage, height, optics, frame time, ray tracing and streaming counts)
    cine_hud: bool,
    /// `--biome name`: what grows on the generated terrain (biome.rs)
    biome: Option<String>,
    /// --sun / --haze given on the command line (else the biome's defaults)
    sun_given: bool,
    haze_given: bool,
    /// `--tour-pace ms`: shortest time each tour frame stays on screen. The tour advances a fixed
    /// 1/60 s per frame, so with a pace above 16.7 ms it plays slower than real time and every
    /// frame is captured by a 60 fps recorder at least once (tools/tour_post.py drops the repeats).
    tour_pace: f64,
    bench_move: f32,
    fly: bool,
    fly_speed: f32,
    fly_start: f32,
    ss: f32,
    fullscreen: bool,
    no_taa: bool,
    /// globe: volumetric clouds (`--clouds on|off`, key U) and their cover (`--cloud-cover 0..1`)
    clouds: bool,
    /// `--lens mm[,m]`: the lens's opening (its diameter, mm; 0 = a pinhole) and the distance in
    /// focus (m; none: the ground the camera looks at)
    lens: [f32; 2],
    /// `--ev stops`: the exposure, in stops over the scene's own
    ev: f32,
    /// `--cover-map lat,lon,span m[,cells]`: print the land cover round a place and exit
    cover_map: Option<Vec<f64>>,
    cloud_cover: f32,
    /// `--weather fair|cloudy|rain|showers|storm` or 0..1 (key Y): weather on top of what the
    /// place has. The clouds build; rain, wet ground and wind follow from them.
    weather: Option<f32>,
    /// `--wind m/s` (key I): the wind 10 m over the ground, in place of the weather's own
    wind: Option<f32>,
    /// `--rain off`: no rain drawn close up (the clouds, the veils and the wet ground stay)
    rain: bool,
    /// globe: thin distant trees smoothly with distance (no density step at tree tile edges,
    /// ~0.3-0.5 ms) instead of one density per tile (`--tree-thinning smooth|stepped`, key N)
    smooth_thin: bool,
    /// DLSS Ray Reconstruction mode (index into dlss::MODES), None = TAA + supersampling.
    dlss: Option<usize>,
    sharpen: f32,
    /// `--test-flight`: fly the F-16 (tools/make_f16.py) over the globe (flight.rs, pilot.rs),
    /// starting at `--at` (lat, lon, height above the ground, heading)
    test_flight: bool,
    /// `--kcd [path]`: import and render Kingdom Come: Deliverance (`rataje`) directly from a local
    /// retail installation's PAK archives (requires no pre-extraction).
    kcd: bool,
    kcd_dir: String,
    kcd_tex_max: u32,
    kcd_grass_stride: usize,
    kcd_grass_dist: f32,
    kcd_buildings: bool,
    kcd_landmark: String,
    /// `--skyrim [path]`: import and render Skyrim Special Edition (`Tamriel` + 5 walled cities)
    /// directly from a local retail installation's BSA/ESM archives.
    skyrim: bool,
    skyrim_dir: String,
}

fn parse_args() -> Args {
    let mut a = Args {
        asset: "assets/black_alder.mtree".into(),
        width: 1920,
        height: 1080,
        shot: None,
        views: Vec::new(),
        view_opts: Vec::new(),
        site: None,
        globe: false,
        at: [46.05, 9.25, 300.0, 200.0, -8.0],
        frames: 1,
        cam: None,
        lod: 50.0,
        debug: 0,
        ao_rays: 1,
        sun: [35.0, 38.0],
        time: None,
        time_rate: None,
        imp: ImpostorSettings { grid: 12, texel: 0.055, max_res: 448, ss: 3, ao_rays: 6, ao_range: 1.5, vis_rays: 12, lawn: false },
        species: None,
        lod2: 100.0,
        lod_band: 12.0,
        lod2_band: 24.0,
        spacing: 7.0,
        radius: 8000.0,
        haze: 1.0,
        dump_atlas: None,
        validation: std::env::var("SI_VALIDATION").is_ok(),
        vsync: false,
        gallery: false,
        park: false,
        walk: None,
        rider: None,
        tour: None,
        cine: None,
        cine_stage: None,
        cine_from: None,
        cine_at: None,
        cine_pace: 1000.0 / 60.0,
        cine_watch: None,
        cine_stills: Vec::new(),
        cine_hud: false,
        biome: None,
        sun_given: false,
        haze_given: false,
        tour_pace: 1000.0 / 60.0,
        bench_move: 0.0,
        fly: false,
        fly_speed: 13.0,
        fly_start: 0.0,
        ss: 1.5,
        fullscreen: false,
        no_taa: false,
        smooth_thin: true,
        clouds: true,
        lens: [0.0; 2],
        ev: 0.0,
        cover_map: None,
        cloud_cover: 0.45,
        weather: None,
        wind: None,
        rain: true,
        dlss: Some(1),
        sharpen: 0.5,
        test_flight: false,
        kcd: false,
        kcd_dir: kcd::default_kcd_dir(),
        kcd_tex_max: 2048,
        kcd_grass_stride: 1,
        kcd_grass_dist: 220.0,
        kcd_buildings: true,
        kcd_landmark: "rattay".into(),
        skyrim: false,
        skyrim_dir: skyrim::default_skyrim_dir(),
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let mut lawn_given = false;
    let mut at_given = false;
    let floats = |s: &str| -> Vec<f32> { s.split(',').filter_map(|v| v.trim().parse().ok()).collect() };
    while i < args.len() {
        let next = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--asset" => a.asset = next,
            "--size" => {
                let v: Vec<u32> = next.split('x').filter_map(|v| v.parse().ok()).collect();
                if v.len() == 2 {
                    a.width = v[0];
                    a.height = v[1];
                }
            }
            "--shot" => a.shot = Some(next),
            "--views" => {
                a.views = next
                    .split(';')
                    .map(floats)
                    .filter(|v| v.len() >= 5)
                    .map(|v| [v[0], v[1], v[2], v[3], v[4], *v.get(5).unwrap_or(&-1.0), *v.get(6).unwrap_or(&-1.0)])
                    .collect();
            }
            "--view-opts" => {
                a.view_opts = next
                    .split(';')
                    .map(|v| v.split(',').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.trim().to_string(), v.trim().to_string())).collect())
                    .collect();
            }
            "--frames" => a.frames = next.parse().unwrap_or(1),
            "--globe" => {
                a.globe = true;
                i -= 1; // no value
            }
            "--at" => {
                let v: Vec<f64> = next.split(',').filter_map(|v| v.trim().parse().ok()).collect();
                if v.len() == 5 {
                    a.at = [v[0], v[1], v[2], v[3], v[4]];
                    at_given = true;
                }
            }
            "--site" => {
                let v: Vec<f64> = next.split(',').filter_map(|v| v.trim().parse().ok()).collect();
                if v.len() == 2 {
                    a.site = Some([v[0], v[1]]);
                }
            }
            "--cam" => {
                let v = floats(&next);
                if v.len() == 5 {
                    a.cam = Some([v[0], v[1], v[2], v[3], v[4]]);
                }
            }
            "--lod" => a.lod = next.parse().unwrap_or(50.0),
            "--debug" => a.debug = next.parse().unwrap_or(0),
            "--ao" => a.ao_rays = next.parse().unwrap_or(1),
            "--time" => a.time = Some(next),
            "--time-rate" => a.time_rate = next.parse().ok(),
            "--sun" => {
                a.sun_given = true;
                let v = floats(&next);
                if v.len() == 2 {
                    a.sun = [v[0], v[1]];
                }
            }
            "--imp-res" => a.imp.max_res = next.parse().unwrap_or(448),
            "--imp-texel" => a.imp.texel = next.parse().unwrap_or(0.05),
            "--imp-grid" => a.imp.grid = next.parse().unwrap_or(12),
            // `--lawn on` (or `--lawn 0.3`: how much of the short card grass stays, default 0.2;
            // `--lawn meadow`, `--lawn tall`: the same layer as knee-high or tall grass)
            "--lawn" => {
                lawn_given = true;
                a.imp.lawn = next != "off";
                match next.as_str() {
                    "meadow" => lawn::set_height(lawn::MEADOW),
                    "tall" => lawn::set_height(lawn::TALL),
                    // long where grass is left to grow, short elsewhere (world.rs build_grass_map)
                    "auto" => lawn::set_auto(),
                    _ => {}
                }
                if a.imp.lawn {
                    lawn::set_short_grass(next.parse::<f32>().map_or(0.2, |k| k.clamp(0.0, 1.0)));
                }
            }
            // `--lawn-height 4.5`: the grass's height in cm (2 to 60; a mown lawn by default)
            "--lawn-height" => {
                if let Ok(cm) = next.parse::<f32>() {
                    lawn::set_height(cm / 100.0);
                }
            }
            // `--lawn-near 10`: real blades around the camera out to that many metres (0 = the
            // parallax layer only; default by the grass's height)
            "--lawn-near" => {
                if let Ok(m) = next.parse::<f32>() {
                    lawn::set_near(m.max(0.0));
                }
            }
            // `--grass low|medium|high|ultra`: how far the lawn is drawn (lawn.rs; key B)
            "--grass" => match lawn::QUALITIES.iter().position(|q| q.0 == next) {
                Some(q) => lawn::set_quality(q),
                None => eprintln!("unknown --grass {next} (low, medium, high or ultra)"),
            },
            "--species" => a.species = Some(next),
            "--lod2" => a.lod2 = next.parse().unwrap_or(100.0),
            "--lod-band" => a.lod_band = next.parse().unwrap_or(12.0),
            "--lod2-band" => a.lod2_band = next.parse().unwrap_or(24.0),
            "--spacing" => a.spacing = next.parse().unwrap_or(7.0),
            "--radius" => a.radius = next.parse().unwrap_or(8000.0),
            "--haze" => {
                a.haze = next.parse().unwrap_or(1.0);
                a.haze_given = true;
            }
            "--biome" => a.biome = Some(next),
            "--dump-atlas" => a.dump_atlas = Some(next),
            "--bench-move" => a.bench_move = next.parse().unwrap_or(0.3),
            "--fly-speed" => a.fly_speed = next.parse().unwrap_or(13.0),
            "--fly-start" => a.fly_start = next.parse().unwrap_or(0.0),
            "--ss" => a.ss = next.parse().unwrap_or(1.5),
            "--fly" => {
                a.fly = true;
                i -= 1;
            }
            "--sharpen" => a.sharpen = next.parse().unwrap_or(0.5),
            "--dlss" => {
                a.dlss = match next.to_ascii_lowercase().as_str() {
                    "off" | "none" | "0" => None,
                    "dlaa" => Some(0),
                    "balanced" => Some(2),
                    "performance" | "perf" => Some(3),
                    "ultra" | "ultra-performance" => Some(4),
                    _ => Some(1),
                };
            }
            "--no-taa" => {
                a.no_taa = true;
                i -= 1;
            }
            "--tree-thinning" => a.smooth_thin = next != "stepped",
            "--clouds" => a.clouds = next != "off",
            "--micro" => globe::micro::set_enabled(next != "off"),
            "--dew" => globe::micro::set_dew(next != "off"),
            "--ev" => a.ev = next.parse().unwrap_or(0.0),
            "--cover-map" => a.cover_map = Some(next.split(',').filter_map(|x| x.parse().ok()).collect()),
            "--lens" => {
                let v: Vec<f32> = next.split(',').filter_map(|x| x.parse().ok()).collect();
                a.lens = [v.first().copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(0.0)];
            }
            "--cloud-cover" => a.cloud_cover = next.parse().unwrap_or(0.45),
            "--weather" => {
                // (own: the globe's own weather where the camera is, the default)
                a.weather = match next.as_str() {
                    "own" => None,
                    "fair" => Some(0.0),
                    "cloudy" => Some(0.35),
                    "rain" => Some(0.6),
                    "showers" => Some(0.8),
                    "storm" => Some(1.0),
                    v => v.parse::<f32>().ok().map(|x| x.clamp(0.0, 1.0)),
                }
            }
            "--wind" => a.wind = next.parse().ok(),
            "--rain" => a.rain = next != "off",
            "--fullscreen" => {
                a.fullscreen = true;
                i -= 1;
            }
            "--validation" => {
                a.validation = true;
                i -= 1;
            }
            "--vsync" => {
                a.vsync = true;
                i -= 1;
            }
            "--tour" => a.tour = Some(next),
            "--cine" => {
                a.cine = Some(next);
                a.globe = true;
            }
            "--cine-hud" => {
                a.cine_hud = true;
                continue;
            }
            "--cine-stage" => a.cine_stage = Some(next),
            "--cine-from" => a.cine_from = Some(next),
            "--cine-at" => a.cine_at = next.parse().ok(),
            "--cine-pace" => a.cine_pace = next.parse().unwrap_or(1000.0 / 60.0),
            "--cine-watch" => {
                // actor,distance m[,azimuth,elevation degrees]
                let v: Vec<&str> = next.split(',').collect();
                let f = |k: usize, d: f64| v.get(k).and_then(|x| x.parse().ok()).unwrap_or(d);
                a.cine_watch = Some((v[0].to_string(), f(1, 1.0), f(2, 30.0), f(3, 15.0)));
            }
            "--cine-stills" => a.cine_stills = next.split(';').filter_map(|x| x.trim().parse().ok()).collect(),
            "--tour-pace" => a.tour_pace = next.parse().unwrap_or(1000.0 / 60.0),
            "--gallery" => {
                a.gallery = true;
                i -= 1;
            }
            "--park" => {
                a.park = true;
                i -= 1;
            }
            "--walk" => a.walk = Some(next != "off"),
            "--rider" => {
                let v = floats(&next);
                if v.len() == 3 {
                    a.rider = Some([v[0], v[1], v[2]]);
                }
            }
            "--foliage" => {
                if !world::set_foliage(&next) {
                    eprintln!("--foliage: one of {}", world::FOLIAGE_LOOKS.join(", "));
                }
            }
            "--test-flight" => {
                a.test_flight = true;
                a.globe = true;
                i -= 1;
            }
            "--kcd" => {
                a.kcd = true;
                if let Some(p) = args.get(i + 1) {
                    if !p.starts_with("--") {
                        a.kcd_dir = p.clone();
                    } else {
                        i -= 1;
                    }
                } else {
                    i -= 1;
                }
            }
            "--kcd-tex-max" => a.kcd_tex_max = next.parse().unwrap_or(2048),
            "--kcd-grass-stride" => a.kcd_grass_stride = next.parse::<usize>().unwrap_or(1).max(1),
            "--kcd-grass-dist" => a.kcd_grass_dist = next.parse::<f32>().unwrap_or(220.0).max(20.0),
            "--no-buildings" => {
                a.kcd_buildings = false;
                i -= 1;
            }
            "--landmark" => a.kcd_landmark = next,
            "--skyrim" => {
                a.skyrim = true;
                a.kcd = false;
                if let Some(p) = args.get(i + 1) {
                    if !p.starts_with("--") {
                        a.skyrim_dir = p.clone();
                    } else {
                        i -= 1;
                    }
                } else {
                    i -= 1;
                }
            }
            other => eprintln!("unknown argument {other}"),
        }
        i += 2;
    }
    // a test flight starts high over the lake, heading up it towards the Alps
    if a.test_flight && !at_given {
        a.at = [45.86, 9.27, 2600.0, 15.0, 0.0];
    }
    // the park is a lawn (unless `--lawn off` asks for the bare ground texture)
    if a.park && !lawn_given {
        a.imp.lawn = true;
    }
    // KCD1 loads ~508 plant variants + 2,898 DDS textures + 13k static BLASes: default to a compact
    // impostor atlas budget (10x10 grid, 160 px max frame) so the full map fits comfortably in 16 GB VRAM.
    if a.kcd || a.skyrim {
        if !args.iter().any(|s| s == "--imp-grid") {
            a.imp.grid = 10;
        }
        if !args.iter().any(|s| s == "--imp-max") {
            a.imp.max_res = 160;
        }
        if !args.iter().any(|s| s == "--imp-texel") {
            a.imp.texel = 0.10;
        }
    }
    a
}

struct Camera {
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    fov_y: f32,
}

impl Camera {
    fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let fwd = Vec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), -self.yaw.cos() * self.pitch.cos());
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd);
        (fwd, right, up)
    }
}

struct State {
    window: Arc<Window>,
    r: Renderer,
    cam: Camera,
    keys: HashSet<KeyCode>,
    looking: bool,
    last: Instant,
    frame: u32,
    accum: u32,
    fingerprint: Vec<u32>,
    lod: f32,
    lod2: f32,
    debug: u32,
    ao_rays: u32,
    sun_az: f32,
    sun_el: f32,
    exposure: f32,
    smooth_thin: bool,
    clouds: bool,
    /// the weather asked for (0..1) as it stands now, and what it is on its way to (key Y)
    weather: f32,
    weather_to: f32,
    /// whether a weather is asked for (key Y, --weather) or the globe's own holds, and how
    /// far that has come on (0 the globe's own .. 1)
    weather_set: bool,
    weather_mix: f32,
    /// the globe's weather map (weather.rs) and what it has where the camera is, as a weather
    /// of the same scale (0 fair .. 1 a storm)
    weather_map: Option<Vec<u8>>,
    weather_own: f32,
    /// the globe, key Y: the kind of weather brought over the camera (None: its own there), how
    /// far off the map is read for it (degrees east, north: as it stood, as it is coming to
    /// stand), how far that has come (0..1), and what the title says of it
    weather_want: Option<usize>,
    weather_off: [[f64; 2]; 2],
    weather_shift: f32,
    weather_note: String,
    /// how far the wind's gusts have travelled (m east, north; wind.glsl)
    gust_run: [f64; 2],
    /// the wind's mean speed where the camera is (m/s; the window's title)
    wind_now: f32,
    fps_time: Instant,
    fps_frames: u32,
    shot_counter: u32,
    capture_next: bool,
    rendered: u32,
    frame_times: Vec<f32>,
    prev_cam: Option<[[f32; 4]; 4]>, // last frame's cam_pos/right/up/fwd for TAA reprojection
    path: flypath::FlyPath,
    fly_on: bool,
    fly_dist: f32,
    // manual fly-cam
    captured: bool,
    yaw_target: f32,
    pitch_target: f32,
    vel: Vec3,
    base_speed: f32,
    cinematic: bool,
    /// the walking camera (walk.rs) and the trunks it cannot walk through (measured when
    /// walking first starts)
    walk: walk::Walk,
    trunks: Option<walk::Trunks>,
    /// Last DLSS mode, restored by L.
    dlss_last: usize,
    haze: f32,
    /// Globe mode: the camera on the Earth (the render frame is rebuilt around it every frame).
    geo: Option<Geo>,
    /// globe: frames a capture waited for streaming
    settle: u32,
    /// SI_PROF_FRAMES: frames a settled --shot view is held and timed before the capture
    prof_held: u32,
    /// --view-opts seq=N: every Nth frame of this view saved (<shot>_<view>_fNNN.png)
    seq_view: u32,
    /// the foliage colour switches of this view (--view-opts colour=N, SI_COLOUR; wind.glsl colourDbg)
    colour: u32,
    /// `--tour`: the scripted camera tour in progress
    tour: Option<TourRun>,
    /// `--cine`: the cinematic sequence in progress
    cine: Option<CineRun>,
    /// where the next captured frame goes (None: shots/shot_NNN.png)
    shot_name: Option<String>,
    /// seconds of animation since the start (cloud evolution and drift)
    clock: f64,
    /// `--test-flight`: the aircraft and who flies it
    pilot: Option<pilot::Pilot>,
    /// --test-flight: the game controllers
    pads: Option<gamepad::Pads>,
}

/// A `--cine` in progress (cine.rs).
struct CineRun {
    c: cine::Cine,
    /// the sequence's second now; it plays to `stop`
    t: f64,
    stop: f64,
    phase: CinePhase,
    frames: u64,
    late: u64,
    /// frame times while playing: the worst, and their sum (ms)
    worst: f32,
    sum: f64,
    stage: usize,
    /// this stage's frames while playing: how many, their times' sum and worst (ms), how many late
    st: [f64; 4],
    /// the debug overlay's lines for this frame (`--cine-hud`)
    hud: Vec<String>,
    /// last frame's near trees and TLAS instances
    rt: [usize; 2],
    /// time spent working the frames out of the sequence (ms, summed)
    cpu: f64,
}

fn view_is_compound(g: &Globals) -> bool {
    g.optic[0] > 0.5
}

#[derive(Clone, Copy)]
enum CinePhase {
    /// dark, at the first frame, while its world streams in
    Load { frames: u32, quiet: u32 },
    Play,
    /// `--cine-stills`: held at one of the seconds asked for until it has streamed in
    Stills { idx: usize, frames: u32, quiet: u32 },
    End { frames: u32 },
}

/// A `--tour` in progress: the shot being loaded (black, waiting for streaming) or played.
struct TourRun {
    shots: Vec<tour::Shot>,
    idx: usize,
    path: Option<tour::Path>,
    phase: TourPhase,
    /// this shot's frames, and those that missed the 60 fps deadline
    frames: u32,
    late: u32,
    /// SI_TOUR_STILLS: save stills at the start, middle and end of each shot (for checking framing)
    stills: bool,
}

#[derive(Clone, Copy)]
enum TourPhase {
    /// frames held at the shot's first key, and how many of them in a row had nothing streaming
    Load { frames: u32, quiet: u32 },
    Play { t: f64 },
    /// black after the last shot, then exit
    End { frames: u32 },
}

/// Globe camera: position in float64 Earth-centred coordinates; the renderer's world is the
/// east / up / south frame at the camera, origin at the camera (Camera.pos stays 0).
struct Geo {
    ecef: DVec3,
    /// simulated UTC time (seconds since 1970) and clock speed (simulated seconds per second)
    time: f64,
    rate: f64,
    /// eye adaptation: exposure factor (1 in daylight, up by ~10^4 under a full moon)
    adapt: f32,
    /// last frame's camera position and right / up / forward vectors, Earth-fixed (motion vectors)
    prev: Option<[DVec3; 4]>,
    /// the renderer's frame at the camera (rows east, up, south): set from north at a jump, then
    /// carried along with the camera (scene::transport), so flights over the poles stay straight
    frame: DMat3,
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn geo_place(terrain: &globe::dem::Terrain, lat: f64, lon: f64, height: f64) -> DVec3 {
    let d = globe::tiles::dir_from_lat_lon(lat, lon);
    // (down to an ant's eye, a few millimetres over the soil: globe/micro.rs)
    if height < globe::micro::CEILING {
        return d * (globe::micro::footing(terrain, d * globe::tiles::R_EARTH) + height.max(0.002));
    }
    d * (globe::tiles::ground_radius(terrain, d) + height)
}

struct App {
    args: Args,
    state: Option<State>,
}

pub fn save_png(path: &str, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    if let Some(dir) = std::path::Path::new(path).parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let f = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}

impl App {
    fn init(&mut self, el: &ActiveEventLoop) -> Result<()> {
        let a = &self.args;
        let window = Arc::new(
            el.create_window(
                Window::default_attributes()
                    .with_title("SmartImposter (loading...)")
                    .with_inner_size(winit::dpi::PhysicalSize::new(a.width, a.height)),
            )?,
        );
        if let Some(prefix) = &a.dump_atlas {
            std::env::set_var("SI_DUMP_ATLAS", prefix);
        }
        let t = Instant::now();
        let (pack, cat, world, kcd_scene) = if a.skyrim {
            let scene = skyrim::scene::load_skyrim_scene(
                std::path::Path::new(&a.skyrim_dir),
                a.kcd_buildings,
                a.kcd_tex_max,
            )?;
            let pack = asset::TreePack { meshes: scene.pack.meshes, trees: scene.pack.trees };
            let cat = scene.catalog;
            let world = scene.world;
            println!("World: {} trees, terrain {} tris ({:.2}s)", world.trees.len(), world.terrain.tri_count(), t.elapsed().as_secs_f32());
            let kcd_gpu_src = kcd::scene::KcdScene {
                pack: asset::TreePack { meshes: Vec::new(), trees: Vec::new() },
                catalog: catalog::Catalog { species: Vec::new(), variants: Vec::new(), mesh_species: Vec::new(), mesh_alpha: Vec::new(), ground: Vec::new() },
                world: world::World::empty(),
                mats: scene.mats,
                textures: scene.textures,
                surface_map: scene.surface_map,
                static_meshes: scene.static_meshes,
                static_mesh_infos: scene.static_mesh_infos,
                static_instances: scene.static_instances,
            };
            (pack, cat, world, Some(kcd_gpu_src))
        } else if a.kcd {
            let scene = kcd::scene::load_kcd_scene(
                std::path::Path::new(&a.kcd_dir),
                a.kcd_buildings,
                a.kcd_tex_max,
                a.kcd_grass_stride,
                a.kcd_grass_dist,
            )?;
            let pack = asset::TreePack { meshes: scene.pack.meshes, trees: scene.pack.trees };
            let cat = scene.catalog;
            let world = scene.world;
            println!("World: {} trees, terrain {} tris ({:.2}s)", world.trees.len(), world.terrain.tri_count(), t.elapsed().as_secs_f32());
            let kcd_gpu_src = kcd::scene::KcdScene {
                pack: asset::TreePack { meshes: Vec::new(), trees: Vec::new() },
                catalog: catalog::Catalog { species: Vec::new(), variants: Vec::new(), mesh_species: Vec::new(), mesh_alpha: Vec::new(), ground: Vec::new() },
                world: world::World::empty(),
                mats: scene.mats,
                textures: scene.textures,
                surface_map: scene.surface_map,
                static_meshes: scene.static_meshes,
                static_mesh_infos: scene.static_mesh_infos,
                static_instances: scene.static_instances,
            };
            (pack, cat, world, Some(kcd_gpu_src))
        } else {
            let (pack, cat) = catalog::load("assets/species", &a.asset, "assets/textures", a.species.as_deref())?;
            // (the snow scene, and the globe, where snow lies by the climate: the snow-laden forks of
            // the conifers as well, tools/snow_trees.py)
            let forks = if a.globe { globe::snow::enabled() } else { a.biome.as_deref() == Some("snow") };
            let (pack, cat) = if forks { catalog::add_dir(pack, cat, "assets/species_snow")? } else { (pack, cat) };
            // (the globe's coconut palms, grown from the scan of a young palm: tools/palm_trees.py)
            let (pack, cat) = if a.globe { catalog::add_dir(pack, cat, "assets/species_palm")? } else { (pack, cat) };
            let tris: usize = pack.meshes.iter().map(|m| m.tri_count() as usize).sum();
            println!(
                "Catalog: {} species, {} variants, {} unique meshes, {:.1}M unique triangles",
                cat.species.len(),
                pack.trees.len(),
                pack.meshes.len(),
                tris as f64 / 1e6
            );
            for sp in &cat.species {
                let hs: Vec<String> = sp.variants.clone().map(|v| format!("{:.1}", cat.variants[v].height)).collect();
                println!("  {:<24} {:?} heights [{}] m", sp.name, sp.kind, hs.join(", "));
                if std::env::var("SI_PARTS").is_ok() {
                    for v in sp.variants.clone() {
                        let t = &pack.trees[v];
                        let uniq: std::collections::HashSet<u32> = t.parts.iter().map(|p| p.mesh).collect();
                        let utris: u64 = uniq.iter().map(|m| pack.meshes[*m as usize].tri_count() as u64).sum();
                        println!("      {:<40} {:>5} parts, {:>3} meshes, {:>7} unique tris, {:>8} expanded", t.name, t.parts.len(), uniq.len(), utris, t.expanded_tris(&pack.meshes));
                    }
                }
            }
            if let Some(v) = &a.cover_map {
                // The land cover round a place, north up: T trees, s shrub, g grass, c crops, B built,
                // b bare, W water, w wetland, m moss; then the heights (m) of the same cells.
                let t = globe::dem::Terrain::load(std::path::Path::new("assets/earth"))?;
                let (lat, lon, span) = (v[0], v[1], v.get(2).copied().unwrap_or(1000.0));
                let n = v.get(3).copied().unwrap_or(40.0) as i32;
                let cell = span / n as f64;
                let (dlat, dlon) = (cell / 111_320.0, cell / (111_320.0 * lat.to_radians().cos()));
                let mut heights = String::new();
                for j in (-n / 2..n / 2).rev() {
                    let mut row = String::new();
                    for i in -n / 2..n / 2 {
                        let (la, lo) = (lat + (j as f64 + 0.5) * dlat, lon + (i as f64 + 0.5) * dlon);
                        let c = t.cover.fractions(la, lo, cell.max(10.0)).map(|f| {
                            let k = (0..f.len()).max_by(|a, b| f[*a].total_cmp(&f[*b])).unwrap();
                            // (F: land by its cover, but the flat of a water body in the heights)
                            if k != 7 && t.glo.flat(la, lo) { 'F' } else { ['T', 's', 'g', 'c', 'B', 'b', 'S', 'W', 'w', 'm'][k] }
                        });
                        row.push(c.unwrap_or('?'));
                        heights += &format!("{:4.0}", t.height(la, lo));
                    }
                    println!("{row}");
                    heights.push(10 as char);
                }
                println!("{heights}");
                println!("biome {} (biomes.rs), clear sea {:.2}, etopo {:.0} m", t.biome(lat, lon), t.clear_sea(lat, lon), t.etopo.height(lat, lon));
                std::process::exit(0);
            }
            if let Some([lat, lon]) = a.site {
                let terrain = std::sync::Arc::new(globe::dem::Terrain::load(std::path::Path::new("assets/earth"))?);
                world::set_site(terrain, lat, lon);
                println!("Site: {lat:.5}, {lon:.5}");
            }
            let park = a.park && !a.globe && !a.gallery && a.site.is_none();
            if park {
                world::set_park();
            }
            let world = if a.globe {
                world::World::empty()
            } else if a.gallery {
                world::World::gallery(&pack.trees, &cat)
            } else if park {
                world::World::park(&pack.trees, &cat)
            } else {
                world::World::generate(&pack.trees, &cat, a.radius)
            };
            println!("World: {} trees, terrain {} tris ({:.2}s)", world.trees.len(), world.terrain.tri_count(), t.elapsed().as_secs_f32());
            (pack, cat, world, None)
        };
        let globe_terrain = if a.globe && !a.kcd && !a.skyrim { Some(std::sync::Arc::new(globe::dem::Terrain::load(std::path::Path::new("assets/earth"))?)) } else { None };
        // the globe's clock: given, or 10:30 local solar time on the June solstice at the start
        // (the first of `--views` if there are any: a view on the other side of the world from
        // `--at` was shown at whatever hour that made it there, the middle of the night for some)
        let start_lon = a.views.first().map(|v| v[1] as f64).unwrap_or(a.at[1]);
        let globe_time = a.time.as_deref().and_then(globe::sky::parse_utc).unwrap_or_else(|| {
            globe::sky::parse_utc("2026-06-21").unwrap() + (10.5 - start_lon / 15.0).rem_euclid(24.0) * 3600.0
        });
        if a.globe && !a.kcd {
            // (the time of year the plants grow in: where snow lies now, snow.rs)
            globe::snow::set_season(globe_time);
        }
        // --biome: what grows on the generated terrain, its ground and light (biome.rs)
        if let Some(name) = &a.biome {
            match biome::find(name) {
                Some(p) => biome::set(p),
                None => anyhow::bail!("unknown --biome {name} (one of: {})", biome::names()),
            }
        }
        let bp = biome::current();
        let (sun0, haze0) = (if a.sun_given { a.sun } else { bp.sun }, if a.haze_given { a.haze } else { bp.haze });
        let park = a.park && !a.globe && !a.gallery && a.site.is_none() && !a.kcd;
        // Walking (not on the globe; a capture run keeps the camera it was given unless asked)
        let walk_on = a.walk.unwrap_or(park && a.shot.is_none() && a.bench_move == 0.0 && !a.fly);

        let aircraft = match (a.test_flight, a.rider.is_some() && !a.globe) {
            (true, _) => Some(aircraft::load(std::path::Path::new("assets/aircraft/f16c.acm"))?),
            (false, true) => Some(aircraft::load(std::path::Path::new("assets/rider/snowboarder.acm"))?),
            _ => None,
        };
        let size = window.inner_size();
        let r = Renderer::new(
            window.display_handle()?.as_raw(),
            window.window_handle()?.as_raw(),
            size.width,
            size.height,
            pack,
            cat,
            world,
            a.imp,
            a.vsync,
            a.validation,
            a.ss,
            a.dlss,
            globe_terrain.clone(),
            aircraft,
            kcd_scene,
        )?;
        let mut r = r;
        if let (Some([x, z, heading]), false) = (a.rider, a.globe) {
            // The rider on the slope: his board lies on the ground, so he stands along its normal
            // (from the heights 0.8 m either way), turned to his heading (degrees, as the
            // camera's: 0 looks down -z). The model: y up, facing -z, the board's base at y = 0.
            let h = |dx: f32, dz: f32| r.world.surface_at(x + dx, z + dz);
            let n = Vec3::new(h(-0.8, 0.0) - h(0.8, 0.0), 1.6, h(0.0, -0.8) - h(0.0, 0.8)).normalize();
            let yaw = glam::Quat::from_rotation_y(-heading.to_radians());
            let tilt = glam::Quat::from_rotation_arc(Vec3::Y, n);
            let y = h(0.0, 0.0);
            r.place_model(glam::Affine3A::from_rotation_translation(tilt * yaw, Vec3::new(x, y, z)));
            println!("Rider at {x:.1}, {y:.1}, {z:.1}");
        }
        let cam = match a.cam {
            Some(c) => Camera { pos: Vec3::new(c[0], c[1], c[2]), yaw: c[3].to_radians(), pitch: c[4].to_radians(), fov_y: 60f32.to_radians() },
            None if a.skyrim => {
                let (cx, cz, h_above, yaw, pitch) = skyrim::scene::landmark(&a.kcd_landmark);
                let y = r.world.surface_at(cx, cz) + h_above;
                println!("Skyrim landmark '{}': ({cx:.0}, {y:.1}, {cz:.0}) — press F1..F5 to teleport", a.kcd_landmark);
                Camera { pos: Vec3::new(cx, y, cz), yaw: yaw.to_radians(), pitch: pitch.to_radians(), fov_y: 60f32.to_radians() }
            }
            None if a.kcd => {
                let (cx, cz, h_above, yaw, pitch) = kcd::scene::landmark(&a.kcd_landmark);
                let y = r.world.surface_at(cx, cz) + h_above;
                println!("KCD1 landmark '{}': ({cx:.0}, {y:.1}, {cz:.0}) — press F1..F5 to teleport", a.kcd_landmark);
                Camera { pos: Vec3::new(cx, y, cz), yaw: yaw.to_radians(), pitch: pitch.to_radians(), fov_y: 60f32.to_radians() }
            }
            None => {
                let start_y = r.world.surface_at(0.0, 0.0) + 1.8;
                Camera { pos: Vec3::new(0.0, start_y, 0.0), yaw: 0.0, pitch: 0.05, fov_y: 60f32.to_radians() }
            }
        };
        if walk_on {
            println!("Walk: click to look, W A S D walk, Shift run, Ctrl crouch, Space jump, V fly");
        }
        let (cam, geo) = match &globe_terrain {
            Some(t) => {
                let ecef = geo_place(t, a.at[0], a.at[1], a.at[2]);
                let c = Camera { pos: Vec3::ZERO, yaw: a.at[3].to_radians() as f32, pitch: a.at[4].to_radians() as f32, fov_y: 60f32.to_radians() };
                let time = globe_time;
                let capture = a.shot.is_some() || a.bench_move != 0.0;
                let rate = a.time_rate.unwrap_or(if capture { 0.0 } else { 1.0 });
                (c, Some(Geo { ecef, time, rate, adapt: 0.0, prev: None, frame: globe::scene::frame_at(ecef) }))
            }
            None => (cam, None),
        };
        let (cam_yaw, cam_pitch) = (cam.yaw, cam.pitch);
        let mut state = State {
            window,
            r,
            cam,
            keys: HashSet::new(),
            looking: false,
            last: Instant::now(),
            frame: 0,
            accum: 0,
            fingerprint: vec![],
            lod: a.lod,
            lod2: a.lod2,
            debug: a.debug,
            ao_rays: a.ao_rays,
            sun_az: sun0[0],
            sun_el: sun0[1],
            exposure: 2.2 * bp.exposure * 2f32.powf(a.ev),
            smooth_thin: a.smooth_thin,
            clouds: a.clouds,
            weather: a.weather.unwrap_or(0.0),
            weather_to: a.weather.unwrap_or(0.0),
            // (the globe has its own weather: none is set over it)
            weather_set: a.weather.is_some() && !a.globe,
            weather_mix: (a.weather.is_some() && !a.globe) as u32 as f32,
            weather_map: if a.globe { std::fs::read("assets/cache/weather_map.bin").ok().filter(|b| b.len() == 8 + globe::weather::W * globe::weather::H * 4) } else { None },
            weather_own: 0.0,
            weather_want: None,
            weather_off: [[0.0; 2]; 2],
            weather_shift: 1.0,
            weather_note: String::new(),
            gust_run: [0.0; 2],
            wind_now: 0.0,
            fps_time: Instant::now(),
            fps_frames: 0,
            shot_counter: 0,
            capture_next: false,
            rendered: 0,
            frame_times: Vec::new(),
            prev_cam: None,
            path: flypath::FlyPath::showcase(),
            fly_on: a.fly,
            fly_dist: a.fly_start,
            captured: false,
            yaw_target: cam_yaw,
            pitch_target: cam_pitch,
            vel: Vec3::ZERO,
            base_speed: 10.0,
            cinematic: false,
            walk: walk::Walk::new(walk_on),
            trunks: None,
            dlss_last: a.dlss.unwrap_or(1),
            haze: haze0,
            geo,
            settle: 0,
            prof_held: 0,
            seq_view: 0,
            colour: std::env::var("SI_COLOUR").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            tour: None,
            cine: None,
            shot_name: None,
            clock: 0.0,
            pilot: None,
            pads: None,
        };
        if let (true, Some(geo)) = (a.test_flight, state.geo.as_ref()) {
            // 450 knots, level, on the heading given
            let speed = std::env::var("SI_FLIGHT_SPEED").ok().and_then(|v| v.parse().ok()).unwrap_or(231.5);
            state.pilot = Some(pilot::Pilot::new(geo.ecef, a.at[3], speed));
            state.pads = Some(gamepad::Pads::new());
            if a.shot.is_none() {
                // the cursor is the game's from the start (Esc gives it back, a click takes it again)
                state.captured = true;
                if state.window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                    let _ = state.window.set_cursor_grab(CursorGrabMode::Confined);
                }
                state.window.set_cursor_visible(false);
            }
            println!("Test flight (the keys of GTA V): W / S faster and slower (Shift / Ctrl too; past 100% the afterburner lights),");
            println!("             A / D turn left and right, numpad 8 / 5 or Up / Down nose down and up, numpad 4 / 6 or Left / Right roll,");
            println!("             the mouse looks round (Esc frees the cursor); hold its left button to fly with it; Space speed brakes,");
            println!("             C view (chase, cockpit, fly-by), wheel distance, R restart");
            println!("             Controller: right trigger faster, left slower; left stick nose and roll (forward: nose down); bumpers turn;");
            println!("             right stick look round; A / Cross speed brakes; View / Select or Y / Triangle view; D-pad distance; Menu / Start restart");
        }
        if let (Some(path), Some(terrain)) = (&a.cine, &globe_terrain) {
            let mut c = cine::Cine::load(path)?;
            if c.dew {
                globe::micro::set_dew(true);
            }
            let t0 = std::time::Instant::now();
            c.prepare(terrain);
            let pick = |name: &Option<String>| -> Result<Option<usize>> {
                match name {
                    Some(n) => Ok(Some(c.stages.iter().position(|s| &s.0 == n).with_context(|| format!("cine: no stage {n}"))?)),
                    None => Ok(None),
                }
            };
            let (only, from) = (pick(&a.cine_stage)?, pick(&a.cine_from)?);
            let start = a.cine_at.or(only.or(from).map(|k| c.stages[k].1)).unwrap_or(0.0);
            let stop = match only {
                Some(k) => c.stages.get(k + 1).map(|s| s.1).unwrap_or(c.end),
                None => c.end,
            };
            println!("cine: '{}' {:.0} s, {} actors, {} stages; playing {start:.1} .. {stop:.1} s (prepared in {:.2}s)", c.name, c.end, c.actors.len(), c.stages.len(), t0.elapsed().as_secs_f32());
            let phase = if a.cine_stills.is_empty() { CinePhase::Load { frames: 0, quiet: 0 } } else { CinePhase::Stills { idx: 0, frames: 0, quiet: 0 } };
            state.cine = Some(CineRun { c, t: start, stop, phase, frames: 0, late: 0, worst: 0.0, sum: 0.0, stage: usize::MAX, st: [0.0; 4], hud: Vec::new(), rt: [0; 2], cpu: 0.0 });
        }
        if let Some(path) = &a.tour {
            let shots = tour::load(path)?;
            let total: f64 = shots.iter().map(|s| s.secs).sum();
            println!("Tour: {} shots, {:.0} s of footage", shots.len(), total);
            state.tour = Some(TourRun { shots, idx: 0, path: None, phase: TourPhase::Load { frames: 0, quiet: 0 }, frames: 0, late: 0, stills: std::env::var("SI_TOUR_STILLS").is_ok() });
        }
        if std::env::var("SI_FOREST_MAP").is_ok() {
            // Coarse tree-count map, 50 m cells over [-700, 700]^2, north (-Z) at the top.
            let cell = 50.0;
            let n = 28;
            let mut counts = vec![0u32; n * n];
            for t in &state.r.world.trees {
                let p = t.xform.translation;
                let i = ((p.x + 700.0) / cell) as isize;
                let j = ((p.z + 700.0) / cell) as isize;
                if (0..n as isize).contains(&i) && (0..n as isize).contains(&j) {
                    counts[j as usize * n + i as usize] += 1;
                }
            }
            println!("forest map: x from -700 (left) to 700, z from -700 (top) to 700; '#' dense '+' medium '.' sparse");
            for j in 0..n {
                let row: String = (0..n)
                    .map(|i| match counts[j * n + i] { c if c > 35 => '#', c if c > 15 => '+', c if c > 0 => '.', _ => ' ' })
                    .collect();
                println!("{:5.0} |{}|", -700.0 + j as f32 * cell, row);
            }
        }
        if a.fly {
            let hits = state.path.check(&state.r.world);
            println!("Fly path: {:.0} m loop, {:.0} s at {} m/s", state.path.length, state.path.length / a.fly_speed, a.fly_speed);
            for (d, p) in hits.iter().take(20) {
                println!("  passes through a crown at {:.0} m along the path ({:.1}, {:.1}, {:.1})", d, p.x, p.y, p.z);
            }
            if hits.is_empty() {
                println!("  path is clear of tree crowns");
            }
        }
        state.r.taa_enabled = !a.no_taa;
        state.r.sharpness = a.sharpen;
        if a.fullscreen {
            state.window.set_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
        }
        state.window.set_title("SmartImposter");
        self.state = Some(state);
        Ok(())
    }

    fn frame(&mut self, el: &ActiveEventLoop) -> Result<()> {
        let shot = self.args.shot.clone();
        let shot_frames = self.args.frames.max(1);
        let views = self.args.views.clone();
        let Some(s) = self.state.as_mut() else { return Ok(()) };
        // Multi-view capture: `frames` frames per view, then jump to the next camera.
        let view = (s.rendered / shot_frames) as usize;
        if !views.is_empty() && s.rendered % shot_frames == 0 && view < views.len() {
            let v = views[view];
            match (s.geo.as_mut(), &s.r.globe) {
                // globe: lat, lon, height above the ground, heading, pitch
                (Some(geo), Some(scene)) => {
                    geo.ecef = geo_place(&scene.terrain, v[0] as f64, v[1] as f64, v[2] as f64);
                    geo.frame = globe::scene::frame_at(geo.ecef);
                    geo.prev = None;
                    s.cam.pos = Vec3::ZERO;
                    // (and the hour: 10:30 by the sun at each view's own place, unless a time is
                    // given. One clock for views round the world had Spain at dusk in a run
                    // that began in Alaska.)
                    if self.args.time.is_none() {
                        geo.time = globe::sky::parse_utc("2026-06-21").unwrap() + (10.5 - v[1] as f64 / 15.0).rem_euclid(24.0) * 3600.0;
                    }
                    // (--weather: that weather of the globe's own is looked for again from the
                    // new place, below)
                    s.weather_want = None;
                    s.weather_note.clear();
                    s.weather_off = [[0.0; 2]; 2];
                }
                _ => s.cam.pos = Vec3::new(v[0], s.r.world.surface_at(v[0], v[2]) + v[1], v[2]),
            }
            s.cam.yaw = v[3].to_radians();
            s.cam.pitch = v[4].to_radians();
            s.yaw_target = s.cam.yaw;
            s.pitch_target = s.cam.pitch;
            if v[5] >= 0.0 {
                s.lod = v[5];
            }
            if v[6] >= 0.0 {
                s.debug = v[6] as u32;
            }
            // (--view-opts: this view's own settings)
            let view_lon = v[1] as f64;
            s.seq_view = 0;
            s.r.prof_skip = None;
            s.colour = std::env::var("SI_COLOUR").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            for (k, v) in self.args.view_opts.get(view).cloned().unwrap_or_default() {
                match k.as_str() {
                    "weather" => {
                        let w = match v.as_str() {
                            "fair" => 0.0,
                            "cloudy" => 0.35,
                            "rain" => 0.6,
                            "showers" => 0.8,
                            "storm" => 1.0,
                            x => x.parse::<f32>().unwrap_or(0.0).clamp(0.0, 1.0),
                        };
                        self.args.weather = Some(w);
                        if s.geo.is_none() {
                            // (the forest scenes: at once, not over the clouds' build-up)
                            (s.weather, s.weather_to, s.weather_set, s.weather_mix) = (w, w, true, 1.0);
                        }
                    }
                    "wind" => self.args.wind = v.parse().ok(),
                    "move" => self.args.bench_move = v.parse().unwrap_or(0.0),
                    "mask" => s.r.set_mesh_mask(v != "0"),
                    "skip" => s.r.prof_skip = v.parse().ok(),
                    "ser" if v == "auto" => s.r.set_ser_auto(true),
                    "count" => s.r.set_counting(v != "0")?,
                    "ser" => {
                        s.r.set_ser_auto(false);
                        s.r.set_pipeline(match v.as_str() { "0" => 0, "hint" => 2, _ => 1 }, s.r.pipe_key().1)?
                    }
                    "march" => s.r.set_pipeline(s.r.pipe_key().0, match v.as_str() { "full" => 1, "ref8" => 2, "ref16" => 3, _ => 0 })?,
                    "seq" => s.seq_view = v.parse().unwrap_or(0),
                    "colour" => s.colour = v.parse().unwrap_or(0),
                    // (the globe's clock at this hour of local solar time at the view, on the June
                    // solstice: views round the world in one run, each in its own morning)
                    "solar" => {
                        if let (Some(geo), Ok(h)) = (s.geo.as_mut(), v.parse::<f64>()) {
                            geo.time = globe::sky::parse_utc("2026-06-21").unwrap() + (h - view_lon / 15.0).rem_euclid(24.0) * 3600.0;
                        }
                    }
                    // (the view as at the start of a run: the frame count the shaders' random
                    // numbers are drawn from, the animation's clock, the plants' mesh LOD)
                    "reset" if v != "0" => {
                        s.frame = 0;
                        s.clock = 0.0;
                        s.r.reset_lod();
                    }
                    _ => println!("--view-opts: no setting {k}"),
                }
            }
            s.prev_cam = None;
            s.r.reset_taa();
            s.frame_times.clear();
            s.r.profile = Default::default();
            // (SI_PROF_FRAMES: each view is held and timed on its own once it has settled; the
            // views after the first were timed over every frame since the jump, loading included)
            s.prof_held = 0;
        }
        if s.r.need_resize {
            let sz = s.window.inner_size();
            s.r.resize(sz.width, sz.height)?;
            if s.r.need_resize {
                // (no surface to draw to: a minimised window. Wait for one without spinning.)
                std::thread::sleep(std::time::Duration::from_millis(10));
                return Ok(());
            }
        }
        // tour playback: an even 60 fps for the recorder (the loading frames run flat out)
        let cine_playing = matches!(s.cine.as_ref().map(|c| c.phase), Some(CinePhase::Play));
        if matches!(s.tour.as_ref().map(|t| t.phase), Some(TourPhase::Play { .. })) || cine_playing {
            let due = s.last + std::time::Duration::from_secs_f64(if cine_playing { self.args.cine_pace } else { self.args.tour_pace } / 1000.0);
            loop {
                let left = due.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                if left > std::time::Duration::from_micros(1500) {
                    std::thread::sleep(left - std::time::Duration::from_micros(1000));
                } else {
                    std::hint::spin_loop();
                }
            }
        }
        let now = Instant::now();
        let raw_dt = (now - s.last).as_secs_f32();
        // a tour steps a fixed 1/60 s per frame (smooth motion in the recording however long a frame takes)
        // (SI_SEQ: a sequence of frames is being saved; a fixed sixtieth of a second each)
        let dt = if s.tour.is_some() || s.cine.is_some() || std::env::var("SI_SEQ").is_ok() { 1.0 / 60.0 } else { raw_dt.min(0.1) };
        s.last = now;
        if s.rendered >= 5 {
            s.frame_times.push(raw_dt * 1000.0);
        }
        if s.rendered == 5 && views.is_empty() {
            s.r.profile = Default::default(); // exclude warm-up frames
        }

        s.clock += dt as f64;
        // (weather that is asked for comes on over a minute or two, as the clouds build)
        // (it comes on over some twenty seconds, as the clouds build; from the globe's own
        // weather straight to the one asked for, not by way of the ones between)
        if s.weather_mix < 0.02 {
            s.weather = s.weather_to;
        }
        s.weather += (s.weather_to - s.weather) * (1.0 - (-dt / 6.0).exp());
        s.weather_mix += (s.weather_set as u32 as f32 - s.weather_mix) * (1.0 - (-dt / 6.0).exp());
        // (gone is gone: no trace of it left in the globe's own weather)
        if !s.weather_set && s.weather_mix < 0.01 {
            s.weather_mix = 0.0;
        }
        // The globe's own weather where the camera is (weather.rs: the map the clouds are drawn
        // from, drifting as clouds.glsl has it): what the window's title names, and the wind
        // that goes with it.
        // (the globe, --weather rain: that weather of the globe's own is over the camera from the start)
        if let (Some(v), Some(geo), Some(map), true) = (self.args.weather, s.geo.as_ref(), s.weather_map.as_ref(), s.weather_want.is_none() && s.weather_note.is_empty()) {
            const KINDS: [&str; 5] = ["fair", "cloudy", "rain", "showers", "storm"];
            let name = weather_name(v);
            let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
            match find_weather(map, lat, lon, s.clock, self.args.cloud_cover / 0.45, name) {
                Some((off, km)) => {
                    s.weather_off = [off, off];
                    s.weather_want = KINDS.iter().position(|n| *n == name);
                    s.weather_note = format!("{name} from {km:.0} km away");
                }
                None => s.weather_note = format!("no {name} anywhere near this latitude"),
            }
            println!("weather: {}", s.weather_note);
        }
        // (the globe: key Y's weather comes over the camera in some twenty seconds)
        if s.weather_shift < 1.0 {
            s.weather_shift = (s.weather_shift + dt / 20.0).min(1.0);
            if s.weather_shift >= 1.0 {
                s.weather_off[0] = s.weather_off[1];
            }
        }
        s.weather_own = match (s.weather_map.as_ref(), s.geo.as_ref()) {
            (Some(map), Some(geo)) => {
                let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
                let scale = self.args.cloud_cover / 0.45;
                let at = |off: [f64; 2]| {
                    let (c, k) = map_weather(map, lat + off[1], lon + off[0], s.clock, scale);
                    weather_value(c, k)
                };
                let t = s.weather_shift.min(1.0);
                at(s.weather_off[0]) * (1.0 - t) + at(s.weather_off[1]) * t
            }
            _ => 0.0,
        };

        // ---- scripted tour: the camera, the clock and the fade come from the shot list
        let mut tour_reset = false;
        if let (Some(tr), Some(geo), Some(scene)) = (s.tour.as_mut(), s.geo.as_mut(), &s.r.globe) {
            let mut fade = 0.0f32;
            let mut place = None;
            match tr.phase {
                TourPhase::Load { frames, quiet } => {
                    let shot = &tr.shots[tr.idx];
                    if frames == 0 {
                        tr.path = Some(tour::Path::new(shot, &scene.terrain));
                        geo.time = shot.utc();
                        geo.rate = 0.0;
                        if let Some(c) = shot.cover {
                            self.args.cloud_cover = c;
                        }
                        s.exposure = 2.2 * 2f32.powf(shot.ev);
                        tour_reset = true;
                        println!("tour: loading shot {} '{}' ({:.0} s)", tr.idx + 1, shot.title, s.clock);
                    }
                    place = Some(0.0);
                    let quiet = if scene.busy() || s.r.atlases_pending() { 0 } else { quiet + 1 };
                    let frames = frames + 1;
                    tr.phase = if (quiet >= 45 && frames >= 120) || frames >= 4000 {
                        if frames >= 4000 {
                            println!("tour: still streaming, starting anyway: {}", scene.busy_detail());
                        }
                        println!("tour: play shot {} '{}' | {} | {} ({:.0} s)", tr.idx + 1, shot.title, shot.caption, shot.secs, s.clock);
                        TourPhase::Play { t: 0.0 }
                    } else {
                        TourPhase::Load { frames, quiet }
                    };
                }
                TourPhase::Play { t } => {
                    let shot = &tr.shots[tr.idx];
                    let t = t + dt as f64;
                    tr.frames += 1;
                    if raw_dt as f64 > self.args.tour_pace / 1000.0 + 0.002 {
                        tr.late += 1;
                    }
                    if tr.stills && [0.85, shot.secs * 0.5, shot.secs - 0.85].iter().any(|&m| t >= m && t - (dt as f64) < m) {
                        s.capture_next = true;
                    }
                    fade = tour::fade(t, shot.secs, 0.8);
                    place = Some((t / shot.secs).min(1.0));
                    tr.phase = if t >= shot.secs {
                        println!("tour: shot {} done: {} frames, {} late ({:.1}%)", tr.idx + 1, tr.frames, tr.late, 100.0 * tr.late as f64 / tr.frames.max(1) as f64);
                        if std::env::var("SI_MEM").is_ok() {
                            let (base, full, n) = s.r.atlas_memory();
                            println!("impostor atlases: base {:.2} GB, full {:.2} GB ({n} variants)", base as f64 / 1e9, full as f64 / 1e9);
                            print!("{}", s.r.gpu.memory_report());
                            println!("{}", scene.stats_line());
                        }
                        tr.frames = 0;
                        tr.late = 0;
                        tr.idx += 1;
                        if tr.idx < tr.shots.len() {
                            TourPhase::Load { frames: 0, quiet: 0 }
                        } else {
                            println!("tour: done ({:.0} s)", s.clock);
                            TourPhase::End { frames: 0 }
                        }
                    } else {
                        TourPhase::Play { t }
                    };
                }
                TourPhase::End { frames } => {
                    if frames > 60 {
                        el.exit();
                    }
                    tr.phase = TourPhase::End { frames: frames + 1 };
                }
            }
            if let (Some(f), Some(path)) = (place, tr.path.as_ref()) {
                let (ecef, heading, pitch) = path.at(f, &scene.terrain);
                geo.ecef = ecef;
                geo.frame = globe::scene::frame_at(ecef);
                s.cam.pos = Vec3::ZERO;
                s.cam.yaw = heading.to_radians() as f32;
                s.cam.pitch = pitch.to_radians() as f32;
                s.yaw_target = s.cam.yaw;
                s.pitch_target = s.cam.pitch;
                s.vel = Vec3::ZERO;
            }
            if tour_reset {
                geo.prev = None;
            }
            s.r.fade = fade;
        }
        if tour_reset {
            s.prev_cam = None;
            s.r.reset_taa();
        }

        // ---- a cinematic sequence (cine.rs): the camera, its optics, the clock and the
        // animals all come from the sequence's second
        let mut cine_view: Option<cine::View> = None;
        if let (Some(cr), Some(geo), Some(scene)) = (s.cine.as_mut(), s.geo.as_mut(), &s.r.globe) {
            let terrain = scene.terrain.clone();
            let busy = scene.busy() || s.r.atlases_pending();
            let busy_with = if busy && self.args.cine_hud { scene.busy_detail() } else { String::new() };
            let mut cut = false;
            let mut light = 1.0f32;
            match cr.phase {
                CinePhase::Load { frames, quiet } => {
                    // (dark while the first frame's world streams in: a recording starts at the light)
                    light = 0.0;
                    cut = frames == 0;
                    let quiet = if busy { 0 } else { quiet + 1 };
                    cr.phase = if (quiet >= 45 && frames >= 150) || frames >= 4000 {
                        println!("cine: play from {:.1} s", cr.t);
                        CinePhase::Play
                    } else {
                        CinePhase::Load { frames: frames + 1, quiet }
                    };
                }
                CinePhase::Play => {
                    cr.t += 1.0 / 60.0;
                    cr.frames += 1;
                    let ms = raw_dt * 1000.0;
                    cr.sum += ms as f64;
                    cr.worst = cr.worst.max(ms);
                    if ms as f64 > self.args.cine_pace + 2.0 {
                        cr.late += 1;
                        cr.st[3] += 1.0;
                    }
                    cr.st = [cr.st[0] + 1.0, cr.st[1] + ms as f64, cr.st[2].max(ms as f64), cr.st[3]];
                    if cr.t >= cr.stop {
                        println!(
                            "cine: stage '{}': {:.0} frames, mean {:.2} ms, worst {:.1} ms, {:.0} late",
                            cr.c.stages.get(cr.stage).map(|s| s.0.as_str()).unwrap_or("?"),
                            cr.st[0],
                            cr.st[1] / cr.st[0].max(1.0),
                            cr.st[2],
                            cr.st[3]
                        );
                        println!("      {}", s.r.profile.line());
                        println!("      the sequence itself (paths, poses): {:.3} ms a frame", cr.cpu / cr.frames.max(1) as f64);
                        println!(
                            "cine: done at {:.1} s: {} frames, mean {:.2} ms, worst {:.1} ms, {} late ({:.1}%)",
                            cr.t,
                            cr.frames,
                            cr.sum / cr.frames.max(1) as f64,
                            cr.worst,
                            cr.late,
                            100.0 * cr.late as f64 / cr.frames.max(1) as f64
                        );
                        cr.phase = CinePhase::End { frames: 0 };
                    }
                }
                CinePhase::Stills { idx, frames, quiet } => {
                    cr.t = self.args.cine_stills[idx];
                    cut = frames == 0;
                    let quiet = if busy { 0 } else { quiet + 1 };
                    let due = (quiet >= 30 && frames >= self.args.frames.max(60)) || frames >= 4000;
                    if due && !s.capture_next {
                        s.capture_next = true;
                        s.shot_name = Some(format!("{}_{idx}.png", self.args.shot.clone().unwrap_or("shots/cine".into()).trim_end_matches(".png")));
                        cr.phase = if idx + 1 < self.args.cine_stills.len() { CinePhase::Stills { idx: idx + 1, frames: 0, quiet: 0 } } else { CinePhase::End { frames: 55 } };
                    } else {
                        cr.phase = CinePhase::Stills { idx, frames: frames + 1, quiet };
                    }
                }
                CinePhase::End { frames } => {
                    light = if self.args.cine_stills.is_empty() { 0.0 } else { 1.0 };
                    if frames > 60 {
                        el.exit();
                    }
                    cr.phase = CinePhase::End { frames: frames + 1 };
                }
            }
            let t = cr.t.min(cr.stop.max(cr.t));
            let t_at = Instant::now();
            let f = cr.c.at(&terrain, t);
            cr.cpu += t_at.elapsed().as_secs_f64() * 1000.0;
            if f.stage != cr.stage {
                if cr.st[0] > 0.0 {
                    println!(
                        "cine: stage '{}': {:.0} frames, mean {:.2} ms, worst {:.1} ms, {:.0} late",
                        cr.c.stages.get(cr.stage).map(|s| s.0.as_str()).unwrap_or("?"),
                        cr.st[0],
                        cr.st[1] / cr.st[0],
                        cr.st[2],
                        cr.st[3]
                    );
                }
                if cr.st[0] > 0.0 {
                    println!("      {}", s.r.profile.line());
                }
                s.r.profile = Default::default();
                cr.st = [0.0; 4];
                cr.stage = f.stage;
                if let Some(st) = cr.c.stages.get(f.stage) {
                    println!("cine: stage '{}' at {t:.1} s", st.0);
                }
            }
            let mut view = f.view;
            // `--cine-watch`: look at an actor from outside instead
            if let Some((name, dist, az, el_)) = &self.args.cine_watch {
                if let Some(c) = f.cast.iter().find(|c| &cr.c.actors[c.actor].name == name) {
                    let rot = glam::DMat3::from_quat(cine::attitude(c.pose.pos, *az + 180.0, -*el_, 0.0));
                    view.pos = c.pose.pos + rot.z_axis * *dist;
                    (view.right, view.up, view.fwd) = (rot.x_axis, rot.y_axis, -rot.z_axis);
                    view.optic = cine::Optic { fov: 40.0, ..cine::Optic::CAMERA };
                    view.eye_of = None;
                    view.light = 1.0;
                    view.lens = 0.0;
                }
            }
            geo.ecef = view.pos;
            geo.frame = globe::scene::frame_at(view.pos);
            geo.time = cr.c.utc(t);
            geo.rate = 0.0;
            if let Some(c) = cr.c.cover {
                self.args.cloud_cover = c;
            }
            s.cam.pos = Vec3::ZERO;
            s.vel = Vec3::ZERO;
            s.exposure = 2.2 * 2f32.powf(view.ev);
            s.r.fade = light * view.light;
            // the animals: every part's place in the camera's frame
            s.r.animal_draws.clear();
            for c in &f.cast {
                let body = geo.frame * glam::DMat3::from_quat(c.pose.body);
                let at = glam::Affine3A::from_mat3_translation(glam::Mat3::from_cols(body.x_axis.as_vec3(), body.y_axis.as_vec3(), body.z_axis.as_vec3()), (geo.frame * (c.pose.pos - view.pos)).as_vec3());
                for (part, local, flags, share) in &c.pose.parts {
                    s.r.animal_draws.push(renderer::AnimalDraw {
                        mesh: c.kind.first() + part,
                        xform: at * *local,
                        // (a fly's wing lets light through even when it is still)
                        alpha: if c.kind == animals::Kind::Fly && *part >= 14 { share.min(0.998) } else { *share },
                        // (its own head from inside it; all of it, and what it carries, while the
                        // camera is leaving its eye)
                        hidden: view.eye_of.is_some_and(|e| (e == c.actor && (view.leaving || flags & animals::PART_HEAD != 0)) || (view.leaving && cr.c.carried(c.actor, e, t))),
                    });
                }
            }
            if cut {
                geo.prev = None;
                s.prev_cam = None;
                s.r.reset_taa();
            }
            if self.args.cine_hud {
                let alt = view.pos.length() - globe::micro::footing(&terrain, view.pos);
                let height = if alt < 1.0 { format!("{:.1} MM", alt * 1000.0) } else if alt < 10_000.0 { format!("{alt:.1} M") } else { format!("{:.0} KM", alt / 1000.0) };
                let o = view.optic;
                let optic = if o.compound {
                    "COMPOUND EYE (2 X 3600 OMMATIDIA, 2.5-4.8 DEG APART, 1.7 DEG CONES)".to_string()
                } else if o.bird > 0.0 {
                    format!("BIRD RETINA {:.0}% (SIDE EDGE {:.0} DEG, GAZE {:.1}X FINER)", o.bird * 100.0, o.field, o.ratio)
                } else {
                    format!("CAMERA {:.0} DEG", o.fov)
                };
                cr.hud = vec![
                    format!("{}  STAGE {}: {}", cr.c.name, f.stage + 1, cr.c.stages.get(f.stage).map(|s| s.0.as_str()).unwrap_or("-")),
                    format!("TIME {t:.2} / {:.0} S   EXPOSURE {:+.1} EV", cr.c.end, view.ev),
                    format!("HEIGHT OVER THE GROUND {height}"),
                    // (how much ground the picture's height takes in, seen straight down from here)
                    format!("SCALE: PICTURE HEIGHT = {:.3} M OF GROUND", 2.0 * alt * (0.5 * o.fov.to_radians() as f64).tan()),
                    format!("OPTIC: {optic}"),
                    format!("EYE OF: {}", view.eye_of.map(|i| cr.c.actors[i].name.as_str()).unwrap_or("NONE (FREE CAMERA)")),
                    format!("FRAME {:.2} MS ({:.0} FPS)   LATE {}", raw_dt * 1000.0, 1.0 / raw_dt.max(1e-4), cr.late),
                    format!("STREAMING: {}", if busy { busy_with.as_str() } else { "QUIET" }),
                ];
            }
            cine_view = Some(view);
        }

        // ---- manual fly-cam input (any input takes over from the automatic path)
        let k = |c: KeyCode| s.keys.contains(&c);
        let mut input = Vec3::ZERO; // x right, y up, z forward
        if k(KeyCode::KeyW) { input.z += 1.0; }
        if k(KeyCode::KeyS) { input.z -= 1.0; }
        if k(KeyCode::KeyD) { input.x += 1.0; }
        if k(KeyCode::KeyA) { input.x -= 1.0; }
        if k(KeyCode::KeyE) || k(KeyCode::Space) { input.y += 1.0; }
        if k(KeyCode::KeyQ) { input.y -= 1.0; }
        let mut speed = s.base_speed;
        if let (Some(geo), Some(scene)) = (&s.geo, &s.r.globe) {
            // globe: fly speed follows the height above the ground
            let alt = geo.ecef.length() - globe::tiles::ground_radius(&scene.terrain, geo.ecef);
            speed *= (alt as f32 / 20.0).max(1.0);
            // (and near the ground it is an ant's pace: globe/micro.rs)
            if alt < 2.0 && globe::micro::enabled() {
                let low = geo.ecef.length() - globe::micro::footing(&scene.terrain, geo.ecef);
                speed *= (low as f32 / 1.7).clamp(0.004, 1.0);
            }
        }
        if k(KeyCode::ShiftLeft) { speed *= 4.0; }
        if k(KeyCode::ControlLeft) { speed *= 0.25; }
        if s.fly_on && input != Vec3::ZERO {
            s.fly_on = false;
            s.yaw_target = s.cam.yaw;
            s.pitch_target = s.cam.pitch;
            s.vel = Vec3::ZERO;
        }

        if s.pilot.is_some() {
            // (--test-flight: the camera follows the aircraft, below)
        } else if s.fly_on {
            s.fly_dist += self.args.fly_speed * dt;
            let (pos, yaw, pitch) = s.path.camera(&s.r.world, s.fly_dist);
            s.cam.pos = pos;
            s.cam.yaw = yaw;
            s.cam.pitch = pitch;
            s.yaw_target = yaw;
            s.pitch_target = pitch;
        } else {
            // Smoothed look and velocity: exponential approach to the targets. Cinematic mode
            // uses much slower response for recording.
            let (look_rate, accel) = if s.cinematic { (5.0, 1.8) } else { (30.0, 9.0) };
            let a = 1.0 - (-look_rate * dt).exp();
            s.cam.yaw += (s.yaw_target - s.cam.yaw) * a;
            s.cam.pitch += (s.pitch_target - s.cam.pitch) * a;
            // Snap when settled so the image can accumulate once the camera is at rest.
            if (s.yaw_target - s.cam.yaw).abs() < 1e-4 {
                s.cam.yaw = s.yaw_target;
            }
            if (s.pitch_target - s.cam.pitch).abs() < 1e-4 {
                s.cam.pitch = s.pitch_target;
            }
            let (fwd, right, _) = s.cam.basis();
            let walking = s.walk.on;
            if walking {
                // on foot (walk.rs): along the ground, with gravity
                let keys = walk::Input {
                    forward: input.z,
                    right: input.x,
                    jump: k(KeyCode::Space),
                    run: k(KeyCode::ShiftLeft),
                    crouch: k(KeyCode::ControlLeft),
                };
                if let (Some(geo), Some(scene)) = (&s.geo, &s.r.globe) {
                    // the globe: in the camera's frame on the Earth, the ground's height relative
                    // to where the camera is (the move then goes onto the Earth position, below)
                    let (ecef, to_earth, r0) = (geo.ecef, geo.frame.transpose(), geo.ecef.length());
                    let terrain = &scene.terrain;
                    let ground = |x: f32, z: f32| {
                        let h = (globe::tiles::ground_radius(terrain, ecef + to_earth * DVec3::new(x as f64, 0.0, z as f64)) - r0) as f32;
                        (h, h)
                    };
                    s.walk.step(ground, &walk::Trunks::none(), &mut s.cam.pos, &mut s.vel, s.cam.yaw, keys, dt);
                } else {
                    // (the forest scene, a site, the park, the gallery: trunks are solid)
                    let world = &s.r.world;
                    let trunks = s.trunks.get_or_insert_with(|| {
                        let t = Instant::now();
                        let trunks = walk::Trunks::build(world, &s.r.pack, &s.r.catalog);
                        println!("Walking: {} solid trunks ({:.2}s)", trunks.count, t.elapsed().as_secs_f32());
                        trunks
                    });
                    s.walk.step(|x, z| (world.height_at(x, z), world.surface_at(x, z)), trunks, &mut s.cam.pos, &mut s.vel, s.cam.yaw, keys, dt);
                }
            } else {
                let wish = if input != Vec3::ZERO {
                    (right * input.x + Vec3::Y * input.y + fwd * input.z).normalize() * speed
                } else {
                    Vec3::ZERO
                };
                s.vel += (wish - s.vel) * (1.0 - (-accel * dt).exp());
                if input == Vec3::ZERO && s.vel.length() < 0.02 {
                    s.vel = Vec3::ZERO;
                }
                s.cam.pos += s.vel * dt;
            }
            if walking && s.geo.is_none() {
                // (the walk keeps the eye over the ground itself)
            } else if cine_view.is_some() {
                // (a cinematic's camera is where its sequence puts it)
            } else if let (Some(geo), Some(scene)) = (s.geo.as_mut(), &s.r.globe) {
                // globe: the move goes onto the Earth position; the frame follows the camera
                geo.ecef += geo.frame.transpose() * s.cam.pos.as_dvec3();
                s.cam.pos = Vec3::ZERO;
                // (down to a few millimetres over the micro soil, where there is any: globe/micro.rs)
                let terrain = globe::tiles::ground_radius(&scene.terrain, geo.ecef);
                let near = geo.ecef.length() - terrain < globe::micro::CEILING;
                let ground = match near.then(|| globe::micro::with(|m| m.surface(&scene.terrain, geo.ecef))).flatten() {
                    Some(soil) => soil + 0.003,
                    None => terrain + 0.6,
                };
                if geo.ecef.length() < ground {
                    geo.ecef = geo.ecef.normalize() * ground;
                    s.vel.y = s.vel.y.max(0.0);
                }
                // the frame follows; the velocity is in the frame, so it carries over unchanged
                geo.frame = globe::scene::transport(geo.frame, geo.ecef);
            } else {
                let ground = s.r.world.surface_at(s.cam.pos.x, s.cam.pos.z) + 0.6;
                if s.cam.pos.y < ground {
                    s.cam.pos.y = ground;
                    s.vel.y = s.vel.y.max(0.0);
                }
            }
        }
        let (mut fwd, mut right, mut up) = s.cam.basis();
        if let (Some(v), Some(geo)) = (cine_view, s.geo.as_ref()) {
            (fwd, right, up) = ((geo.frame * v.fwd).as_vec3(), (geo.frame * v.right).as_vec3(), (geo.frame * v.up).as_vec3());
            s.cam.fov_y = v.optic.fov.to_radians();
        }
        if let (Some(p), Some(geo), Some(scene)) = (s.pilot.as_mut(), s.geo.as_mut(), &s.r.globe) {
            // --test-flight: fly the aircraft a step; the camera is where its view puts it
            let terrain = &scene.terrain;
            // (a capture run flies a fixed sixtieth of a second per frame: the same flight every time)
            let step = if self.args.shot.is_some() { 1.0 / 60.0 } else { dt as f64 };
            // (a controller flies it only while this is the window in front)
            let pad = s.pads.as_mut().map(|c| c.poll()).filter(|_| s.window.has_focus() || self.args.shot.is_some()).unwrap_or_default();
            let view = p.update(&s.keys, &pad, step, s.looking, |pos| globe::tiles::ground_radius(terrain, pos));
            geo.ecef = view.pos;
            geo.frame = globe::scene::transport(geo.frame, geo.ecef);
            (fwd, right, up) = ((geo.frame * view.fwd).as_vec3(), (geo.frame * view.right).as_vec3(), (geo.frame * view.up).as_vec3());
            s.cam.pos = Vec3::ZERO;
            s.cam.fov_y = view.fov_y;
        }
        if let (true, Some(geo), Some(scene)) = (self.args.bench_move != 0.0, s.geo.as_mut(), &s.r.globe) {
            // Globe fly-through benchmark: along the heading at a constant height above the ground.
            let ground = globe::tiles::ground_radius(&scene.terrain, geo.ecef);
            let above = geo.ecef.length() - ground;
            let dir = geo.frame.transpose() * Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero().as_dvec3();
            let p = geo.ecef + dir * self.args.bench_move as f64;
            geo.ecef = p.normalize() * (globe::tiles::ground_radius(&scene.terrain, p) + above);
            geo.frame = globe::scene::transport(geo.frame, geo.ecef);
        } else if self.args.bench_move != 0.0 {
            // Keep the initial height above the terrain while moving (walk / fly benchmarks).
            let above = s.cam.pos.y - s.r.world.surface_at(s.cam.pos.x, s.cam.pos.z);
            s.cam.pos += Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero() * self.args.bench_move;
            s.cam.pos.y = s.r.world.surface_at(s.cam.pos.x, s.cam.pos.z) + above;
        }

        let (w, h) = s.r.extent();
        let (rw, rh) = s.r.render_extent();
        let fp: Vec<u32> = [
            s.cam.pos.x, s.cam.pos.y, s.cam.pos.z, s.cam.yaw, s.cam.pitch, s.lod, s.lod2, s.sun_az, s.sun_el, s.exposure,
            s.debug as f32, s.ao_rays as f32, w as f32, h as f32, rw as f32, rh as f32,
        ]
        .iter()
        .map(|v| v.to_bits())
        .collect();
        if fp != s.fingerprint || s.pilot.is_some() {
            s.fingerprint = fp;
            s.accum = 0;
        } else {
            s.accum = (s.accum + 1).min(1 << 20);
        }

        let tan_half = (s.cam.fov_y * 0.5).tan();
        let aspect = w as f32 / h as f32;
        let (az, el_) = (s.sun_az.to_radians(), s.sun_el.to_radians());
        let sun = Vec3::new(el_.cos() * az.sin(), el_.sin(), -el_.cos() * az.cos()).normalize();
        let cam_now = [
            [s.cam.pos.x, s.cam.pos.y, s.cam.pos.z, s.lod],
            [right.x, right.y, right.z, tan_half * aspect],
            [up.x, up.y, up.z, tan_half],
            // Ray spread from the supersampled resolution: finer impostor mips when supersampling.
            // (a bird's retina: a pixel at the gaze is 1 / A of the picture's unit, optics.glsl;
            // a fly's eye: a pixel is a share of the 280 degrees across the picture)
            [fwd.x, fwd.y, fwd.z, match cine_view.map(|v| v.optic) {
                Some(o) if o.compound => 2.0 * 2.443 / (aspect * rh as f32),
                Some(o) if o.bird > 0.0 => 2.0 / rh as f32 * (tan_half + (o.field.to_radians() / (aspect * o.ratio.sqrt()) * 1.5 - tan_half) * o.bird),
                _ => 2.0 * tan_half / rh as f32,
            }],
        ];
        let mut prev = s.prev_cam.unwrap_or(cam_now);
        s.prev_cam = Some(cam_now);
        let mut sun = sun;
        let mut planet = [0.0f32; 4];
        let mut earth = [[0.0f32; 4]; 3];
        let (mut sun_w, mut moon, mut sun_true) = (4.6f32, [0.0f32; 4], [0.0f32, 0.0, 0.0, 1.0]);
        let mut plume = ([[0.0f32; 4]; globe::sand::PLUMES], [[0.0f32; 4]; globe::sand::PLUMES]);
        if let Some(geo) = s.geo.as_mut() {
            // globe: previous camera and the sun in this frame's coordinates, planet centre
            let rot = geo.frame;
            // sand blown off the dunes' crests (globe/sand.rs), in the camera's frame
            if let Some(scene) = s.r.globe.as_ref() {
                for (k, p) in globe::sand::plumes(&scene.terrain, geo.ecef, s.clock as f64).iter().enumerate() {
                    let (q, w) = ((rot * (p.p - geo.ecef)).as_vec3(), (rot * p.lee).as_vec3());
                    plume.0[k] = [q.x, q.y, q.z, p.strength];
                    plume.1[k] = [w.x, w.y, w.z, p.length];
                }
            }
            let rt = rot.transpose();
            for (k, row) in earth.iter_mut().enumerate() {
                let r = rt.row(k);
                *row = [r.x as f32, r.y as f32, r.z as f32, 0.0];
            }
            let now_e = [geo.ecef, rt * right.as_dvec3(), rt * up.as_dvec3(), rt * fwd.as_dvec3()];
            let p = geo.prev.unwrap_or(now_e);
            let v = |d: DVec3| (rot * d).as_vec3();
            let pp = v(p[0] - geo.ecef);
            let (pr, pu, pf) = (v(p[1]), v(p[2]), v(p[3]));
            prev = [[pp.x, pp.y, pp.z, s.lod], [pr.x, pr.y, pr.z, prev[1][3]], [pu.x, pu.y, pu.z, prev[2][3]], [pf.x, pf.y, pf.z, prev[3][3]]];
            geo.prev = Some(now_e);
            // the clock, the sun and the moon (Earth-fixed), the light: the sun by day, the moon
            // by night (once the sun is 8 degrees down and the sky has gone dark)
            geo.time += dt as f64 * geo.rate;
            let sun_e = globe::sky::sun(geo.time);
            let moon_v = globe::sky::moon(geo.time) - geo.ecef / 1000.0; // km, from the camera
            let (moon_e, moon_km) = (moon_v.normalize(), moon_v.length());
            let up_e = geo.ecef.normalize();
            let alpha = sun_e.dot(-moon_e).clamp(-1.0, 1.0).acos(); // phase angle (0 = full)
            let moon_i = 4.6 * globe::sky::moonlight(alpha, moon_km);
            let night = sun_e.dot(up_e) < (-8f64).to_radians().sin();
            let (light, light_i) = if night { (moon_e, moon_i) } else { (sun_e, 4.6) };
            sun = v(light).normalize();
            sun_w = light_i as f32;
            let ms = v(moon_e).normalize();
            moon = [ms.x, ms.y, ms.z, (globe::sky::MOON_RADIUS_KM / moon_km).atan() as f32];
            let ss = v(sun_e).normalize();
            // eye adaptation from the light on the ground (daylight fading through twilight)
            let day = 4.6 * smoothstep(-0.14, 0.2, sun_e.dot(up_e));
            let moon_up = moon_i * smoothstep(-0.05, 0.1, moon_e.dot(up_e));
            // (a half moon gives ~2.4e-6 of daylight; ^0.85 leaves a moonlit night ~3 stops darker
            // than day, as a dark-adapted eye sees it; airglow and starlight keep a floor)
            let target = ((4.6 / (day + moon_up + 2e-8)).powf(0.85)).clamp(1.0, 1e6) as f32;
            // high up the whole view is sunlit ground and cloud tops: expose down as a camera in
            // orbit does (about a stop and a half from ~200 km)
            let alt = geo.ecef.length() - globe::tiles::R_EARTH;
            let target = target * (1.0 - 0.62 * smoothstep(8_000.0, 200_000.0, alt)) as f32;
            // (and in a sand sea: sunlit sand is three times as bright as green land, and the
            // eye and the camera stop down for it, the more the higher the sun; exposed as for
            // a meadow the dunes were white at noon and their colour bleached at any hour)
            let sand = {
                let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
                globe::dem::sand_sea(lat, lon)[3]
            };
            let target = target * (1.0 - sand * (0.3 + 0.45 * smoothstep(0.1, 0.75, sun_e.dot(up_e)) as f32));
            geo.adapt = if geo.adapt == 0.0 || geo.rate == 0.0 { target } else { (geo.adapt.ln() + (target.ln() - geo.adapt.ln()) * (1.0 - (-3.0 * dt).exp())).exp() };
            // applied in main.rgen before the 16-bit targets (night radiance would flush to zero)
            sun_true = [ss.x, ss.y, ss.z, geo.adapt];
            let pc = v(-geo.ecef);
            planet = [pc.x, pc.y, pc.z, 1.0];
            let gg = globe::scene::GlobeGlobals { planet: [pc.x, pc.y, pc.z, globe::scene::RADIUS], ..Default::default() };
            s.r.set_globe_view(geo.ecef, rot, gg);
        }
        if s.geo.is_none() {
            // The forest scenes' clouds (clouds.glsl): a planet under the scene, CLOUD_LIFT below
            // its sea level, at 46 N on the prime meridian (x east, y up, z south), in the
            // scene's own coordinates (the camera is not at the origin as on the globe).
            // planet.w stays 0: only the clouds use it.
            const CLOUD_LIFT: f32 = 400.0;
            planet = [0.0, -(globe::tiles::R_EARTH as f32) + CLOUD_LIFT, 0.0, 0.0];
            let (sl, cl) = 46f32.to_radians().sin_cos();
            // rows: east, up, south -> Earth axes
            earth = [[0.0, cl, sl, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, sl, -cl, 0.0]];
        }
        let mut g = Globals {
            cam_pos: cam_now[0],
            cam_right: cam_now[1],
            cam_up: cam_now[2],
            cam_fwd: cam_now[3],
            sun_dir: [sun.x, sun.y, sun.z, sun_w],
            // (the forest scenes under weather that is asked for: the eye opens up to a sky of
            // cloud, as it does to an overcast day, a little over a stop)
            params: [
                0.0,
                0.0,
                s.exposure
                    * if s.geo.is_none() {
                        // (and further in a storm's gloom)
                        let w = s.weather * s.weather_mix;
                        let u = ((w - 0.7) / 0.3).clamp(0.0, 1.0);
                        1.0 + 0.5 * ((w - 0.15) / 0.45).clamp(0.0, 1.0) + 1.6 * u * u * (3.0 - 2.0 * u)
                    } else {
                        1.0
                    },
                4.0,
            ], // x and y are set by the renderer
            iparams: [s.accum, s.debug, s.frame, s.ao_rays],
            lod_params: [self.args.lod_band, s.lod2, self.args.lod2_band, 0.0],
            prev_pos: prev[0],
            prev_right: prev[1],
            prev_up: prev[2],
            prev_fwd: prev[3],
            extra: [s.haze, s.r.world.forest_radius, world::site().map(|s| s.alt_shift()).unwrap_or(biome::current().alt_shift), (s.clock % 3600.0) as f32],
            planet,
            moon,
            sun_true,
            earth,
            // z: globe tree thinning (1 smooth, 0 stepped; impostor.rint, globe.rchit)
            ocean: [[0.0; 4]; 3],
            cloud: [self.args.cloud_cover, if s.clouds { 1.0 } else { 0.0 }, if s.smooth_thin { 1.0 } else { 0.0 }, s.clock as f32],
            biome: biome::current().ground_packed(),
            lawn: [[0.0; 4]; 4], // (set by the renderer)
            road: [[0.0; 4]; 3], // (set by the renderer)
            micro: {
                // the lens: in focus is what was asked for, or the ground the camera looks at
                // (no further than a dozen eye heights: an ant looks at what is before it)
                let focus = match (self.args.lens[1] > 0.0, s.geo.as_ref(), s.r.globe.as_ref()) {
                    (true, ..) => self.args.lens[1],
                    (false, Some(geo), Some(scene)) => {
                        let h = (geo.ecef.length() - globe::micro::footing(&scene.terrain, geo.ecef)) as f32;
                        (h / (-cam_now[3][1]).max(1e-3)).min(12.0 * h + 0.02)
                    }
                    _ => 10.0,
                };
                // (w: the sea here is a tropical island's clear water, dem.rs clear_sea)
                let clear = match (s.geo.as_ref(), s.r.globe.as_ref()) {
                    (Some(geo), Some(scene)) => {
                        let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
                        scene.terrain.clear_sea(lat, lon)
                    }
                    _ => 0.0,
                };
                [0.0005 * cine_view.map(|v| v.lens).unwrap_or(self.args.lens[0]), focus, globe::micro::REACH, clear]
            },
            sand_b: match s.geo.as_ref() {
                Some(geo) => {
                    let q = globe::micro::in_square(geo.ecef);
                    [q[0], q[1], 0.0, 0.0]
                }
                None => [0.0; 4],
            },
            plume: plume.0,
            plume_b: plume.1,
            wind: {
                // The wind near the ground: on the globe the climate's for the place (ocean.rs
                // wind_at: trades, westerlies, weather systems), in the forest scenes a breeze
                // the way their clouds drift (east); and it freshens as weather builds.
                let (speed, dir) = match s.geo.as_ref() {
                    Some(geo) => {
                        let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
                        let (v, d) = globe::ocean::wind_at(lat, lon);
                        // (camera frame: east, up, south)
                        (0.7 * v, [d[0], 0.0, -d[1]])
                    }
                    None => (3.0, [0.966, 0.0, 0.259]),
                };
                // (the weather that holds: the globe's own there, or the one asked for)
                let now = s.weather_own + (s.weather - s.weather_own) * s.weather_mix;
                let speed = self.args.wind.unwrap_or(speed + 11.0 * now * now);
                // (the gusts run downwind at the wind's speed; ground axes: east, north)
                let north = if s.geo.is_some() { -dir[2] } else { dir[2] };
                s.wind_now = speed;
                s.gust_run = [(s.gust_run[0] + (dir[0] * speed * dt) as f64).rem_euclid(1024.0), (s.gust_run[1] + (north * speed * dt) as f64).rem_euclid(1024.0)];
                [dir[0], dir[1], dir[2], speed]
            },
            wind_b: [s.gust_run[0] as f32, s.gust_run[1] as f32, (s.clock % 1024.0) as f32, (std::env::var("SI_WIND_DBG").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0) | s.colour << 8) as f32],
            weather: [s.weather.max(0.02), 0.3 + 0.5 * (s.weather_own + (s.weather - s.weather_own) * s.weather_mix), self.args.rain as u32 as f32, 1.0],
            weather_c: [
                s.weather_off[0][0].to_radians() as f32,
                s.weather_off[0][1].to_radians() as f32,
                s.weather_off[1][0].to_radians() as f32,
                s.weather_off[1][1].to_radians() as f32,
            ],
            // (z: the ground under the camera, m over the sea; w: 1 on the globe, where the sky dome is made, skydome.glsl)
            weather_d: [
                if s.weather_shift < 1.0 { let t = s.weather_shift; t * t * (3.0 - 2.0 * t) } else { 0.0 },
                s.weather_mix,
                match (s.geo.as_ref(), s.r.globe.as_ref()) {
                    (Some(geo), Some(scene)) => (globe::tiles::ground_radius(&scene.terrain, geo.ecef) - globe::tiles::R_EARTH) as f32,
                    _ => 0.0,
                },
                s.geo.is_some() as u32 as f32,
            ],
            weather_b: {
                let q = match s.geo.as_ref() {
                    Some(geo) => globe::micro::on_ground(geo.ecef),
                    None => [0.0, 0.0],
                };
                // (w: the camera's height, the rain's third coordinate, resolve.comp)
                let h = match s.geo.as_ref() {
                    Some(geo) => (geo.ecef.length() - globe::tiles::R_EARTH) as f32,
                    None => cam_now[0][1],
                };
                [q[0], q[1], dt, h]
            },
            sand: match s.geo.as_ref() {
                Some(geo) => {
                    let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
                    globe::dem::sand_sea(lat, lon)
                }
                None => [0.0; 4],
            },
            optic: match cine_view {
                Some(v) => [v.optic.compound as u32 as f32, v.optic.bird, v.optic.field.to_radians(), v.optic.ratio],
                None => [0.0, 0.0, 1.7, 1.0],
            },
            snow: match s.geo.as_ref() {
                // (the globe: the time of year; snow lies where the climate has it, snow.glsl)
                Some(geo) if globe::snow::enabled() => [0.0, 0.85, globe::snow::winter_north(geo.time), 1.0],
                Some(_) => [0.0; 4],
                None if biome::snowy() => [1.0, 0.85, 0.0, 0.0],
                None => [0.0; 4],
            },
            ..Default::default()
        };
        if self.args.rider.is_some() && !self.args.globe {
            // (the rider stands still: a point on him was where it is)
            g.ac_prev = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        }
        if let (Some(p), Some(geo)) = (s.pilot.as_mut(), s.geo.as_ref()) {
            s.r.ac_pose = Some(p.fill(&mut g, geo.frame, geo.ecef));
        }
        let last_view = views.is_empty() || view + 1 >= views.len();
        let shot_due = shot.is_some() && s.cine.is_none() && if views.is_empty() { s.rendered + 1 >= shot_frames } else { (s.rendered + 1) % shot_frames == 0 };
        // SI_SEQ=n,every (with --shot): the n frames before the shot too, one in `every`, as
        // <shot>_seqK.png: what moves is seen in them (wind, rain), which no single frame shows.
        if let (Some(p), Ok(seq), true) = (shot.as_ref(), std::env::var("SI_SEQ"), views.is_empty() && !shot_due) {
            let v: Vec<u32> = seq.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            let (n, every) = (v.first().copied().unwrap_or(0), v.get(1).copied().unwrap_or(1).max(1));
            let left = shot_frames.saturating_sub(s.rendered + 1);
            if left % every == 0 && left / every <= n && left > 0 {
                s.capture_next = true;
                s.shot_name = Some(format!("{}_seq{:02}.png", p.trim_end_matches(".png"), n - left / every));
            }
        }
        if let (Some(p), true, false, false) = (shot.as_ref(), s.seq_view > 0 && (s.rendered % shot_frames) % s.seq_view.max(1) == 0, views.is_empty(), shot_due) {
            s.capture_next = true;
            s.shot_name = Some(format!("{}_{view}_f{:03}.png", p.trim_end_matches(".png"), s.rendered % shot_frames));
        }
        let capture = shot_due || s.capture_next;
        // globe: a view is only captured once its terrain and trees have streamed in
        let settling = self.args.bench_move == 0.0 && s.tour.is_none() && s.cine.is_none() && s.pilot.is_none() && s.r.globe.as_ref().map(|g| g.busy()).unwrap_or(false) && s.settle < 2000;
        // SI_PROF_FRAMES=n: once the view has settled, hold it n more frames and time those alone
        // (the profile otherwise averages every frame since the start, loading included)
        let prof_frames = std::env::var("SI_PROF_FRAMES").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        let mut settling = settling;
        if !settling && shot_due && s.prof_held < prof_frames && self.args.bench_move == 0.0 {
            if s.prof_held == 0 {
                s.r.profile = Default::default();
            }
            s.prof_held += 1;
            settling = true;
        }
        let capture = capture && !settling;
        if let Some(gs) = s.r.globe.as_mut() {
            gs.clock = s.clock;
        }
        if let Some(cr) = s.cine.as_mut().filter(|_| self.args.cine_hud) {
            let mut lines = std::mem::take(&mut cr.hud);
            lines.push(format!("RAY TRACING: {} INSTANCES, {} NEAR TREES, {} MICRO SQUARES, {} ANIMAL PARTS", cr.rt[1], cr.rt[0], s.r.micro_tiles, s.r.animal_draws.len()));
            lines.push(format!("LOD: MESHES TO {:.0} M, DLSS {}", s.lod, if view_is_compound(&g) { "OFF (FACET RESOLVE)" } else { "RAY RECONSTRUCTION" }));
            cr.hud = lines.clone();
            s.r.hud = Some(lines);
        }
        let (stats, mut img) = s.r.render(&g, s.cam.pos, s.lod, capture)?;
        // (a captured frame is the picture before the window's overlay: put the overlay on it too)
        if let (Some(px), Some(cr)) = (img.as_mut(), s.cine.as_ref().filter(|_| self.args.cine_hud)) {
            let (w, h) = s.r.extent();
            let (panel, pw, ph) = renderer::hud_panel(&cr.hud, false, w, h);
            for y in 0..ph {
                let (a, b) = ((((y + 16) * w + 16) * 4) as usize, (y * pw * 4) as usize);
                px[a..a + (pw * 4) as usize].copy_from_slice(&panel[b..b + (pw * 4) as usize]);
            }
        }
        if let Some(cr) = s.cine.as_mut() {
            cr.rt = [stats.near_trees, stats.instances];
        }
        s.frame = s.frame.wrapping_add(1);
        if settling && shot_due {
            s.settle += 1; // hold this view
            if s.settle == 400 {
                if let Some(gs) = s.r.globe.as_ref() {
                    println!("still streaming after 400 held frames: {}", gs.busy_detail());
                }
            }
            s.frame_times.clear();
        } else {
            s.settle = 0;
            s.rendered += 1;
        }
        if let Some(img) = img {
            let path = if shot_due && !views.is_empty() {
                let p = shot.clone().unwrap();
                format!("{}_{view}.png", p.trim_end_matches(".png"))
            } else if shot_due {
                shot.clone().unwrap()
            } else if let Some(name) = s.shot_name.take() {
                name
            } else {
                s.shot_counter += 1;
                format!("shots/shot_{:03}.png", s.shot_counter)
            };
            save_png(&path, w, h, &img)?;
            println!("Saved {path}");
            s.capture_next = false;
            if shot_due {
                if !s.frame_times.is_empty() {
                    let mut t = s.frame_times.clone();
                    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let avg = t.iter().sum::<f32>() / t.len() as f32;
                    println!(
                        "timing over {} frames: avg {:.2} ms ({:.0} fps), median {:.2} ms, p95 {:.2} ms, p99 {:.2} ms, max {:.2} ms, frames > 33 ms: {}",
                        t.len(),
                        avg,
                        1000.0 / avg,
                        t[t.len() / 2],
                        t[(t.len() * 95 / 100).min(t.len() - 1)],
                        t[(t.len() * 99 / 100).min(t.len() - 1)],
                        t[t.len() - 1],
                        t.iter().filter(|&&x| x > 33.3).count()
                    );
                }
                println!("{}", s.r.profile.line());
                if !s.r.census.is_empty() {
                    println!("{}", s.r.census);
                }
                if std::env::var("SI_MEM").is_ok() {
                    print!("{}", s.r.gpu.memory_report());
                }
                if let Some(scene) = &s.r.globe {
                    println!("{}", scene.stats_line());
                    if let Some(geo) = &s.geo {
                        let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
                        let h = geo.ecef.length() - globe::tiles::ground_radius(&scene.terrain, geo.ecef);
                        let hd = globe::scene::heading(geo.frame, s.cam.basis().0.as_dvec3());
                        println!("camera --at {lat:.5},{lon:.5},{h:.1},{hd:.1},{:.1}", s.cam.pitch.to_degrees());
                    }
                }
                println!(
                    "stats: near trees {}, TLAS instances {}, camera --cam {:.2},{:.2},{:.2},{:.1},{:.1}",
                    stats.near_trees,
                    stats.instances,
                    s.cam.pos.x,
                    s.cam.pos.y,
                    s.cam.pos.z,
                    s.cam.yaw.to_degrees(),
                    s.cam.pitch.to_degrees()
                );
                if last_view {
                    el.exit();
                }
            }
        }

        s.fps_frames += 1;
        let el_t = s.fps_time.elapsed().as_secs_f32();
        if let (Some(p), true) = (&s.pilot, el_t > 0.1) {
            // --test-flight: the instruments
            s.window.set_title(&format!("{} | {:.0} fps", p.hud(), s.fps_frames as f32 / el_t));
            s.fps_time = Instant::now();
            s.fps_frames = 0;
        } else if el_t > 0.5 {
            let fps = s.fps_frames as f32 / el_t;
            let mode = if s.debug == 12 { "wind view (6)" } else { ["lit", "LOD view", "normals", "albedo", "AO", "sun visibility"][s.debug.min(5) as usize] };
            let cam_mode = if let Some(geo) = &s.geo {
                let rate = match geo.rate {
                    0.0 => "stopped".to_string(),
                    1.0 => "real time".to_string(),
                    r if r < 3600.0 => format!("{:.0} min/s", r / 60.0),
                    r if r < 86_400.0 => format!("{:.0} h/s", r / 3600.0),
                    r => format!("{:.0} day/s", r / 86_400.0),
                };
                format!("{} ({rate}; , . time, / speed) | {:.0} m/s", globe::sky::format_utc(geo.time), s.base_speed)
            } else if s.fly_on {
                "AUTO fly (F to stop)".to_string()
            } else if s.walk.on && s.geo.is_none() {
                format!("walking (V to fly{})", if s.captured { "" } else { ", click to look" })
            } else {
                format!("manual {:.0} m/s{}{}", s.base_speed, if s.cinematic { ", cinematic" } else { "" }, if s.captured { "" } else { ", click to look" })
            };
            s.window.set_title(&format!(
                "SmartImposter | WEATHER: {} | wind {:.0} m/s (I changes it, 6 shows it) | {:.0} fps ({:.2} ms) | {} | sharpen {:.2} (H) | {} | {} near plants (mesh) / {} total | {} TLAS instances | mesh < {:.0} m ([ ]) | {}",
                match (s.weather_set, s.geo.is_some()) {
                    (true, _) => format!("{} (set with Y{}; Y again for the next)", weather_name(s.weather_to).to_uppercase(), if (s.weather_mix - 1.0).abs() > 0.05 || (s.weather - s.weather_to).abs() > 0.03 { ", coming on" } else { "" }),
                    (false, true) => format!(
                        "{} here ({}{}) | Y brings other weather of the globe's",
                        weather_name(s.weather_own).to_uppercase(),
                        if s.weather_note.is_empty() { "the globe's own weather here" } else { &s.weather_note },
                        if s.weather_shift < 1.0 { ", coming over" } else { "" }
                    ),
                    (false, false) => "FAIR (the scene's own; Y sets another)".to_string(),
                },
                s.wind_now,
                fps,
                1000.0 / fps,
                match s.r.dlss_mode() {
                    Some(m) => format!("DLSS-RR {} (L off, J mode)", dlss::MODES[m].0),
                    None => format!(
                        "SS {:.1}x (K) | TAA {} (T){}",
                        s.r.render_scale(),
                        if s.r.taa_enabled { "on" } else { "off" },
                        if s.r.dlss_available() { " | DLSS off (L)" } else { "" }
                    ),
                },
                s.r.sharpness,
                cam_mode,
                stats.near_trees,
                if s.geo.is_some() { s.r.globe_trees } else { s.r.world.trees.len() },
                stats.instances,
                s.lod,
                mode,
            ));
            s.fps_time = Instant::now();
            s.fps_frames = 0;
        }
        Ok(())
    }

    fn key(&mut self, code: KeyCode, pressed: bool, repeat: bool, el: &ActiveEventLoop) {
        let Some(s) = self.state.as_mut() else { return };
        if pressed {
            s.keys.insert(code);
        } else {
            s.keys.remove(&code);
        }
        if !pressed || repeat {
            return;
        }
        if let Some(p) = s.pilot.as_mut() {
            // --test-flight: the keys that fly are the pilot's
            match code {
                KeyCode::KeyC => return p.next_view(),
                KeyCode::KeyR => return p.reset(),
                KeyCode::KeyW | KeyCode::KeyA | KeyCode::KeyS | KeyCode::KeyD | KeyCode::KeyQ | KeyCode::KeyE | KeyCode::KeyV | KeyCode::KeyF | KeyCode::KeyB => return,
                KeyCode::ArrowLeft | KeyCode::ArrowRight | KeyCode::ArrowUp | KeyCode::ArrowDown | KeyCode::Space => return,
                KeyCode::Numpad4 | KeyCode::Numpad5 | KeyCode::Numpad6 | KeyCode::Numpad8 => return,
                _ => {}
            }
        }
        match code {
            KeyCode::Escape => {
                if s.captured {
                    s.captured = false;
                    let _ = s.window.set_cursor_grab(CursorGrabMode::None);
                    s.window.set_cursor_visible(true);
                } else {
                    el.exit();
                }
            }
            KeyCode::KeyC => s.cinematic = !s.cinematic,
            // grass quality: low, medium, high, ultra (how far the lawn is drawn)
            KeyCode::KeyB => {
                lawn::set_quality((lawn::quality() + 1) % lawn::QUALITIES.len());
                println!("Grass: {} (real blades to {:.0} m, the layer to {:.0} m)", lawn::QUALITIES[lawn::quality()].0, lawn::near_radius(), lawn::fade_distance());
                s.r.reset_taa();
            }
            // on foot / flying (any scene)
            KeyCode::KeyV => {
                s.walk.on = !s.walk.on;
                s.fly_on = false;
                s.yaw_target = s.cam.yaw;
                s.pitch_target = s.cam.pitch;
                println!("{}", if s.walk.on { "Walking: W A S D, Shift run, Ctrl crouch, Space jump (V to fly)" } else { "Flying (V to walk)" });
            }
            KeyCode::KeyT => s.r.taa_enabled = !s.r.taa_enabled,
            KeyCode::KeyU => {
                s.clouds = !s.clouds;
                println!("clouds: {}", if s.clouds { "on" } else { "off" });
            }
            KeyCode::KeyY => {
                // weather: fair, cloudy, rain, showers, storm
                // The forest scenes: their own fair day, then fair, cloudy, rain, showers, storm,
                // and round again. The globe's weather is its own (weather.rs): its clouds are
                // where they are, and it rains where they rain.
                if let (Some(geo), Some(map)) = (s.geo.as_ref(), s.weather_map.as_ref()) {
                    // The globe: the nearest weather of that kind its own map has is brought
                    // over the camera (the whole map is read that far off). Its own weather
                    // here, then fair, cloudy, rain, showers, storm, and round again.
                    const KINDS: [&str; 5] = ["fair", "cloudy", "rain", "showers", "storm"];
                    let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
                    let next = match s.weather_want {
                        None => Some(0),
                        Some(k) if k + 1 < KINDS.len() => Some(k + 1),
                        Some(_) => None,
                    };
                    let from = if s.weather_shift >= 0.5 { s.weather_off[1] } else { s.weather_off[0] };
                    let (to, note) = match next {
                        None => ([0.0, 0.0], "the globe's own weather here".to_string()),
                        Some(k) => match find_weather(map, lat, lon, s.clock, self.args.cloud_cover / 0.45, KINDS[k]) {
                            Some((off, km)) => (off, format!("{} from {km:.0} km away", KINDS[k])),
                            None => (from, format!("no {} anywhere near this latitude", KINDS[k])),
                        },
                    };
                    s.weather_want = next;
                    s.weather_note = note.clone();
                    s.weather_off = [from, to];
                    s.weather_shift = 0.0;
                    println!("weather: {note}");
                    return;
                }
                if s.geo.is_some() {
                    return;
                }
                const STEPS: [f32; 5] = [0.0, 0.35, 0.6, 0.8, 1.0];
                match (s.weather_set, STEPS.iter().position(|v| *v > s.weather_to + 0.01)) {
                    (false, _) => {
                        s.weather_set = true;
                        s.weather_to = STEPS[0];
                    }
                    (true, Some(k)) => s.weather_to = STEPS[k],
                    (true, None) => s.weather_set = false,
                }
                println!("weather: {}", if s.weather_set { weather_name(s.weather_to) } else { "the globe's own" });
            }
            KeyCode::KeyI => {
                // wind: the weather's own, or 0, 4, 8, 14, 22 m/s
                const STEPS: [f32; 5] = [0.0, 4.0, 8.0, 14.0, 22.0];
                self.args.wind = match self.args.wind {
                    None => Some(STEPS[0]),
                    Some(v) => STEPS.iter().copied().find(|x| *x > v + 0.01),
                };
                println!("wind: {}", self.args.wind.map(|v| format!("{v} m/s")).unwrap_or("the weather's own".into()));
            }
            KeyCode::KeyN => {
                s.smooth_thin = !s.smooth_thin;
                println!("tree thinning: {}", if s.smooth_thin { "smooth" } else { "stepped (per tile)" });
            }
            KeyCode::KeyH => s.r.sharpness = if s.r.sharpness >= 0.99 { 0.0 } else { (s.r.sharpness + 0.25).min(1.0) },
            KeyCode::KeyG => s.haze = if s.haze > 0.0 { 0.0 } else { 1.0 },
            KeyCode::KeyL => {
                let next = if s.r.dlss_mode().is_some() { None } else { Some(s.dlss_last) };
                if let Err(e) = s.r.set_dlss(next) {
                    eprintln!("DLSS switch failed: {e:?}");
                }
                s.prev_cam = None;
            }
            KeyCode::KeyJ => {
                if let Some(m) = s.r.dlss_mode() {
                    s.dlss_last = (m + 1) % dlss::MODES.len();
                    if let Err(e) = s.r.set_dlss(Some(s.dlss_last)) {
                        eprintln!("DLSS mode change failed: {e:?}");
                    }
                    s.prev_cam = None;
                }
            }
            KeyCode::KeyK => {
                let next = match s.r.render_scale() {
                    x if x < 1.25 => 1.5,
                    x if x < 1.75 => 2.0,
                    _ => 1.0,
                };
                if let Err(e) = s.r.set_render_scale(next) {
                    eprintln!("render scale change failed: {e:?}");
                }
            }
            KeyCode::Digit0 => s.debug = 0,
            KeyCode::Digit1 => s.debug = 1,
            KeyCode::Digit2 => s.debug = 2,
            KeyCode::Digit3 => s.debug = 3,
            KeyCode::Digit4 => s.debug = 4,
            KeyCode::Digit5 => s.debug = 5,
            // (the wind: its speed as colours, and how it flows)
            KeyCode::Digit6 => s.debug = if s.debug == 12 { 0 } else { 12 },
            KeyCode::BracketLeft => s.lod = (s.lod - 10.0).max(0.0),
            KeyCode::BracketRight => s.lod = (s.lod + 10.0).min(300.0),
            KeyCode::Semicolon => s.lod2 = (s.lod2 - 10.0).max(0.0),
            KeyCode::Quote => s.lod2 = (s.lod2 + 10.0).min(600.0),
            KeyCode::KeyO => s.ao_rays = (s.ao_rays + 1) % 3,
            // globe: the clock (, . or left / right: an hour, Shift: a day; up / down: a day; / its speed)
            KeyCode::Comma | KeyCode::Period | KeyCode::ArrowLeft | KeyCode::ArrowRight | KeyCode::ArrowUp | KeyCode::ArrowDown | KeyCode::Slash
                if s.geo.is_some() =>
            {
                let shift = s.keys.contains(&KeyCode::ShiftLeft) || s.keys.contains(&KeyCode::ShiftRight);
                let geo = s.geo.as_mut().unwrap();
                let step = if shift { 86_400.0 } else { 3600.0 };
                match code {
                    KeyCode::Comma | KeyCode::ArrowLeft => geo.time -= step,
                    KeyCode::Period | KeyCode::ArrowRight => geo.time += step,
                    KeyCode::ArrowUp => geo.time += 86_400.0,
                    KeyCode::ArrowDown => geo.time -= 86_400.0,
                    _ => {
                        const RATES: [f64; 5] = [1.0, 60.0, 3600.0, 86_400.0, 0.0];
                        let i = RATES.iter().position(|r| *r == geo.rate).map(|i| (i + 1) % RATES.len()).unwrap_or(0);
                        geo.rate = RATES[i];
                    }
                }
            }
            KeyCode::ArrowLeft => s.sun_az -= 10.0,
            KeyCode::ArrowRight => s.sun_az += 10.0,
            KeyCode::ArrowUp => s.sun_el = (s.sun_el + 5.0).min(89.0),
            KeyCode::ArrowDown => s.sun_el = (s.sun_el - 5.0).max(3.0),
            // the lens (--lens): Z closes it down, X opens it up (shallower focus); shut is a pinhole
            KeyCode::KeyZ => {
                self.args.lens[0] = if self.args.lens[0] < 0.15 { 0.0 } else { self.args.lens[0] / 1.3 };
                println!("lens: {:.2} mm", self.args.lens[0]);
            }
            KeyCode::KeyX => {
                self.args.lens[0] = (self.args.lens[0] * 1.3).clamp(0.15, 20.0);
                println!("lens: {:.2} mm", self.args.lens[0]);
            }
            KeyCode::Minus => s.exposure /= 1.15,
            KeyCode::Equal => s.exposure *= 1.15,
            KeyCode::F1 | KeyCode::F2 | KeyCode::F3 | KeyCode::F4 | KeyCode::F5 if self.args.skyrim => {
                let name = match code {
                    KeyCode::F1 => "whiterun",
                    KeyCode::F2 => "riverwood",
                    KeyCode::F3 => "solitude",
                    KeyCode::F4 => "hrothgar",
                    _ => "riften",
                };
                let (cx, cz, h_above, yaw, pitch) = skyrim::scene::landmark(name);
                let y = s.r.world.surface_at(cx, cz) + h_above;
                s.cam.pos = Vec3::new(cx, y, cz);
                s.cam.yaw = yaw.to_radians();
                s.cam.pitch = pitch.to_radians();
                s.yaw_target = s.cam.yaw;
                s.pitch_target = s.cam.pitch;
                s.vel = Vec3::ZERO;
                s.r.reset_taa();
                println!("Teleported to Skyrim landmark '{name}' ({cx:.0}, {y:.1}, {cz:.0})");
            }
            KeyCode::F1 | KeyCode::F2 | KeyCode::F3 | KeyCode::F4 | KeyCode::F5 if self.args.kcd => {
                let name = match code {
                    KeyCode::F1 => "rattay",
                    KeyCode::F2 => "skalitz",
                    KeyCode::F3 => "talmberg",
                    KeyCode::F4 => "sasau",
                    _ => "center",
                };
                let (cx, cz, h_above, yaw, pitch) = kcd::scene::landmark(name);
                let y = s.r.world.surface_at(cx, cz) + h_above;
                s.cam.pos = Vec3::new(cx, y, cz);
                s.cam.yaw = yaw.to_radians();
                s.cam.pitch = pitch.to_radians();
                s.yaw_target = s.cam.yaw;
                s.pitch_target = s.cam.pitch;
                s.vel = Vec3::ZERO;
                s.r.reset_taa();
                println!("Teleported to KCD1 landmark '{name}' ({cx:.0}, {y:.1}, {cz:.0})");
            }
            KeyCode::F12 => s.capture_next = true,
            KeyCode::KeyM => {
                // back to the globe, above this place
                if let (Some(site), Ok(exe)) = (world::site(), std::env::current_exe()) {
                    let (lat, lon) = site.lat_lon(s.cam.pos.x, s.cam.pos.z);
                    let alt = (s.cam.pos.y - s.r.world.surface_at(s.cam.pos.x, s.cam.pos.z)).max(2.0);
                    let size = s.window.inner_size();
                    let at = format!("{lat:.6},{lon:.6},{alt:.1},{:.1},{:.1}", s.cam.yaw.to_degrees(), s.cam.pitch.to_degrees());
                    let _ = std::process::Command::new(exe)
                        .args(["--globe", "--at", &at, "--size", &format!("{}x{}", size.width, size.height)])
                        .spawn();
                    el.exit();
                }
            }
            KeyCode::KeyF => {
                s.fly_on = !s.fly_on;
                s.vel = Vec3::ZERO;
                s.yaw_target = s.cam.yaw;
                s.pitch_target = s.cam.pitch;
            }
            KeyCode::F11 => {
                let fs = s.window.fullscreen().is_some();
                s.window.set_fullscreen(if fs { None } else { Some(winit::window::Fullscreen::Borderless(None)) });
            }
            KeyCode::KeyP => match (&s.geo, &s.r.globe) {
                (Some(geo), Some(scene)) => {
                    let (lat, lon) = globe::tiles::lat_lon(geo.ecef);
                    let h = geo.ecef.length() - globe::tiles::ground_radius(&scene.terrain, geo.ecef);
                    let (fwd, _, _) = s.cam.basis();
                    let hd = globe::scene::heading(geo.frame, fwd.as_dvec3());
                    println!("--at {lat:.5},{lon:.5},{h:.1},{hd:.1},{:.1}", s.cam.pitch.to_degrees());
                }
                _ => println!(
                    "--cam {:.2},{:.2},{:.2},{:.1},{:.1}",
                    s.cam.pos.x,
                    s.cam.pos.y,
                    s.cam.pos.z,
                    s.cam.yaw.to_degrees(),
                    s.cam.pitch.to_degrees()
                ),
            },
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.state.is_none() {
            if let Err(e) = self.init(el) {
                eprintln!("init failed: {e:?}");
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(_) => {
                if let Some(s) = self.state.as_mut() {
                    s.r.need_resize = true;
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.frame(el) {
                    eprintln!("frame failed: {e:?}");
                    el.exit();
                }
            }
            // (a capture run is scripted: stray keys and clicks must not change what it measures)
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if self.args.shot.is_none() || code == KeyCode::Escape {
                        self.key(code, event.state == ElementState::Pressed, event.repeat, el);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } if self.args.shot.is_none() => {
                if let Some(s) = self.state.as_mut() {
                    if let (Some(p), MouseButton::Left) = (s.pilot.as_mut(), button) {
                        // --test-flight: the cursor is locked to the window (a click takes it
                        // back after Esc); with the left button held the mouse is the stick
                        if state == ElementState::Pressed && !s.captured {
                            s.captured = true;
                            if s.window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                                let _ = s.window.set_cursor_grab(CursorGrabMode::Confined);
                            }
                            s.window.set_cursor_visible(false);
                        } else {
                            p.mouse_fly = state == ElementState::Pressed;
                        }
                    }
                    match button {
                        // Left click: capture the mouse for free look (Esc releases).
                        MouseButton::Left if state == ElementState::Pressed && !s.captured && s.pilot.is_none() => {
                            s.captured = true;
                            if s.window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                                let _ = s.window.set_cursor_grab(CursorGrabMode::Confined);
                            }
                            s.window.set_cursor_visible(false);
                        }
                        // Right button: hold to look without capturing.
                        MouseButton::Right if !s.captured => {
                            s.looking = state == ElementState::Pressed;
                            let _ = s
                                .window
                                .set_cursor_grab(if s.looking { CursorGrabMode::Confined } else { CursorGrabMode::None });
                            s.window.set_cursor_visible(!s.looking);
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if let Some(s) = self.state.as_mut() {
                    let steps = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                    };
                    s.base_speed = (s.base_speed * 1.2f32.powf(steps)).clamp(0.5, 300.0);
                    if let Some(p) = s.pilot.as_mut() {
                        p.zoom(steps as f64);
                    }
                }
            }
            WindowEvent::Focused(false) => {
                if let Some(s) = self.state.as_mut() {
                    s.keys.clear();
                    s.captured = false;
                    s.looking = false;
                    let _ = s.window.set_cursor_grab(CursorGrabMode::None);
                    s.window.set_cursor_visible(true);
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if let Some(s) = self.state.as_mut() {
                if let Some(p) = s.pilot.as_mut() {
                    // --test-flight: the mouse looks round the aircraft, as in GTA V (the view
                    // goes back behind it a moment after the mouse stops); with the left button
                    // held it is the stick
                    if s.captured || s.looking || p.mouse_fly {
                        p.mouse(delta.0, delta.1);
                    }
                } else if s.looking || s.captured {
                    if s.fly_on {
                        // Mouse look takes over from the automatic path.
                        s.fly_on = false;
                        s.vel = Vec3::ZERO;
                        s.yaw_target = s.cam.yaw;
                        s.pitch_target = s.cam.pitch;
                    }
                    s.yaw_target += delta.0 as f32 * 0.0022;
                    s.pitch_target = (s.pitch_target - delta.1 as f32 * 0.0022).clamp(-1.55, 1.55);
                }
            }
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(s) = self.state.as_ref() {
            s.window.request_redraw();
        }
    }
}

/// What the globe's weather map (weather.rs: RGBA, row 0 at 90 N, column 0 at 180 W) has at a
/// place at `clock` seconds, drifting as clouds.glsl weatherAtLod has it: (low cloud cover, its
/// kind: 0 a sheet .. 1 towers).
fn map_weather(map: &[u8], lat: f64, lon: f64, clock: f64, scale: f32) -> (f32, f32) {
    let (w, h) = (globe::weather::W, globe::weather::H);
    let lat = lat.clamp(-89.4, 89.4);
    let k = ((lat.abs().to_radians() - 0.35) / 0.35).clamp(0.0, 1.0);
    let wind = -5.0 + 15.0 * k * k * (3.0 - 2.0 * k);
    let lon = lon - (wind * clock / (6.371e6 * lat.to_radians().cos().max(0.05))).to_degrees();
    let x = ((lon + 180.0).rem_euclid(360.0) / 360.0 * w as f64) as usize % w;
    let y = (((90.0 - lat) / 180.0 * h as f64) as usize).min(h - 1);
    let px = &map[8 + (y * w + x) * 4..][..4];
    ((px[0] as f32 / 255.0 * scale).min(1.0), px[1] as f32 / 255.0)
}

/// A place's weather on the scale 0 fair .. 1 a storm, from its cloud cover and kind (clouds.glsl:
/// a third of the sky is cloud at a cover of 0.2, it is closed from 0.4, rain needs a deep closed
/// sheet, showers and storms towers).
fn weather_value(cover: f32, kind: f32) -> f32 {
    if cover < 0.2 {
        0.8 * cover
    } else if cover < 0.48 {
        0.2 + 0.26 * (cover - 0.2) / 0.28
    } else if kind < 0.6 {
        0.5 + 0.19 * ((cover - 0.48) / 0.2).min(1.0)
    } else {
        0.7 + 0.3 * ((kind - 0.6) / 0.35).min(1.0)
    }
}

/// The nearest place whose weather on the globe's own map is of the kind `want` (weather_name),
/// and so is the land for some 80 km round it: how far off the map has to be read to have it
/// over (lat, lon) (degrees east, north), and how far away it is (km). Places of the same
/// latitude first: a front brought from 15 degrees further north is not this climate's.
fn find_weather(map: &[u8], lat: f64, lon: f64, clock: f64, scale: f32, want: &str) -> Option<([f64; 2], f64)> {
    let step = 360.0 / globe::weather::W as f64 * 3.0;
    let is = |la: f64, lo: f64| {
        let (c, k) = map_weather(map, la, lo, clock, scale);
        // (rain that rains: the sheet well closed)
        weather_name(weather_value(c, k)) == want && (want != "rain" || c > 0.62) && (want != "fair" || c > 0.06)
    };
    let mut best: Option<([f64; 2], f64)> = None;
    let rows = (22.0 / step) as i32;
    let cols = (180.0 / step) as i32;
    for j in -rows..=rows {
        let la = lat + j as f64 * step;
        if la.abs() > 80.0 {
            continue;
        }
        for i in -cols..=cols {
            let lo = lon + i as f64 * step;
            let (dx, dy) = (i as f64 * step * la.to_radians().cos(), j as f64 * step);
            let cost = (dx * dx + 9.0 * dy * dy).sqrt();
            if best.as_ref().is_some_and(|b| cost >= b.1) || !is(la, lo) {
                continue;
            }
            let r = 0.7; // degrees: some 80 km
            if is(la + r, lo) && is(la - r, lo) && is(la, lo + r / la.to_radians().cos().max(0.2)) && is(la, lo - r / la.to_radians().cos().max(0.2)) {
                best = Some(([i as f64 * step, j as f64 * step], cost));
            }
        }
    }
    best.map(|(off, _)| {
        let (dx, dy) = (off[0] * (lat + off[1]).to_radians().cos(), off[1]);
        (off, (dx * dx + dy * dy).sqrt() * 111.2)
    })
}

/// The name of a weather on the scale 0 fair .. 1 a storm (--weather, key Y).
fn weather_name(v: f32) -> &'static str {
    match v {
        v if v < 0.17 => "fair",
        v if v < 0.47 => "cloudy",
        v if v < 0.7 => "rain",
        v if v < 0.9 => "showers",
        _ => "storm",
    }
}

fn main() -> Result<()> {
    // `--convert-dem a.tif ...`: GLO-30 GeoTIFFs -> compact .dem tiles (tools/fetch_earth.py)
    let raw: Vec<String> = std::env::args().collect();
    if raw.get(1).map(String::as_str) == Some("--convert-dem") {
        return globe::dem::convert_cli(&raw[2..]);
    }
    if raw.get(1).map(String::as_str) == Some("--kcd-inspect") {
        let dir = raw.get(2).cloned().unwrap_or_else(kcd::default_kcd_dir);
        return kcd::inspect(std::path::Path::new(&dir));
    }
    if raw.get(1).map(String::as_str) == Some("--skyrim-inspect") {
        let dir = raw.get(2).cloned().unwrap_or_else(skyrim::default_skyrim_dir);
        return skyrim::inspect(std::path::Path::new(&dir));
    }
    let args = parse_args();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App { args, state: None };
    event_loop.run_app(&mut app)?;
    if let Some(s) = app.state.as_ref() {
        unsafe {
            let _ = s.r.gpu.device.device_wait_idle();
        }
    }
    // GPU resources are reclaimed by the driver at process exit.
    std::process::exit(0);
}
