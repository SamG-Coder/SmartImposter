//! Sand blown off the dunes' crests.
//!
//! Above some 6 m/s the wind moves sand: grains hop along the windward slope within a metre or
//! so of the ground (saltation). At the crest the ground falls away at the slip face and the air
//! parts from it, so the hopping grains are thrown out over the lee side as a thin pale sheet
//! that falls back onto the upper slip face within some tens of metres: the dune "smokes". The
//! wind comes in gusts, so it does so here and there along a crest, each spot for some seconds.
//!
//! Where the crests are is found from the heights round the camera (dem.rs `crest_point`: the
//! crest's edge, and which side of it is the slip face, the lee), a few hundred places a frame
//! while the camera has moved. Which of them blow now is a field of gusts drifting over the
//! land. The strongest near the camera go to main.rgen (`sandPlumes`) as sheets of dust.

use super::dem::Terrain;
use super::micro::Rng;
use super::tiles::{self, R_EARTH};
use glam::DVec3;
use std::collections::HashMap;
use std::sync::Mutex;

/// Plumes sent to the shaders (globals.glsl `plume`).
pub const PLUMES: usize = 32;
/// Crests are looked for this far from the camera (m).
const REACH: f64 = 1200.0;

struct Crest {
    p: DVec3,
    lee: DVec3,
    lift: f32,
}

struct State {
    crests: HashMap<(i64, i64), Crest>,
    scanned: DVec3,
    left: u32,
    rng: Rng,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// A plume: where it leaves the crest (ECEF), the way it blows (unit, level), how strong it is
/// (0..1) and how long (m). Small: a wisp some 10 m long that one sees through, not a cloud.
pub struct Plume {
    pub p: DVec3,
    pub lee: DVec3,
    pub strength: f32,
    pub length: f32,
}

/// The plumes round the camera at `clock` seconds, strongest (and nearest) first.
pub fn plumes(terrain: &Terrain, cam: DVec3, clock: f64) -> Vec<Plume> {
    let (lat, lon) = tiles::lat_lon(cam);
    if super::dem::sand_sea(lat, lon)[3] <= 0.0 {
        return Vec::new();
    }
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(|| State { crests: HashMap::new(), scanned: DVec3::ZERO, left: 0, rng: Rng(0x5A9D_D0E5) });
    if (s.scanned - cam).length() > 150.0 {
        s.scanned = cam;
        s.left = 24_000;
        s.crests.retain(|_, c| (c.p - cam).length() < 1.3 * REACH);
    }
    let up = cam.normalize();
    let east = DVec3::Z.cross(up).normalize();
    let north = up.cross(east);
    let coslat = lat.to_radians().cos().max(0.05);
    for _ in 0..s.left.min(240) {
        s.left -= 1;
        // (denser near the camera)
        let (r, a) = (REACH * s.rng.f() as f64, std::f64::consts::TAU * s.rng.f() as f64);
        let (dn, de) = (r * a.cos(), r * a.sin());
        let (la, lo) = (lat + dn / 111_320.0, lon + de / (111_320.0 * coslat));
        let Some((lift, ln, le)) = terrain.crest_point(la, lo) else { continue };
        // (to the crest itself: the highest ground along the line across it)
        let (mut la, mut lo, mut top) = (la, lo, f32::MIN);
        let (la0, lo0) = (la, lo);
        for k in -7..=7 {
            let (a, b) = (la0 + k as f64 * 5.0 * ln / 111_320.0, lo0 + k as f64 * 5.0 * le / (111_320.0 * coslat));
            let h = terrain.height(a, b);
            if h > top {
                (la, lo, top) = (a, b, h);
            }
        }
        let key = ((la * 111_320.0 / 16.0).floor() as i64, (lo * 111_320.0 * coslat / 16.0).floor() as i64);
        if s.crests.get(&key).is_some_and(|c| c.lift >= lift) {
            continue;
        }
        let d = tiles::dir_from_lat_lon(la, lo);
        let p = d * (R_EARTH + top.max(0.0) as f64);
        s.crests.insert(key, Crest { p, lee: (north * ln + east * le).normalize(), lift });
    }
    // the wind of this latitude, as the clouds drift with it (clouds.glsl): more of it, more gusts
    let a = lat.to_radians().abs();
    let t = ((a - 0.35) / 0.35).clamp(0.0, 1.0);
    let wind = (-5.0 + 15.0 * t * t * (3.0 - 2.0 * t)).abs();
    let thr = 0.6 - 0.012 * wind;
    // (SI_PLUME_ALL: every crest blows, to look at them)
    let thr = if std::env::var("SI_PLUME_ALL").is_ok() { -1.0 } else { thr };
    let mut out: Vec<(f64, Plume)> = s
        .crests
        .values()
        .filter_map(|c| {
            // gusts: stretches of a few hundred metres that drift and come and go over some
            // tens of seconds, with flurries of a few seconds in them
            let q = c.p / 260.0 + c.lee * (-clock * 0.02) + DVec3::splat(clock * 0.013);
            let q2 = c.p / 60.0 + c.lee * (-clock * 0.09) + DVec3::splat(clock * 0.07);
            let n = super::dem::noise3(q) * 0.65 + super::dem::noise3(q2) * 0.35;
            let k = ((n as f64 - thr) / 0.1).clamp(0.0, 1.0);
            let strength = (k * k * (3.0 - 2.0 * k)) as f32 * (c.lift / 3.0).clamp(0.3, 1.0);
            if strength <= 0.01 {
                return None;
            }
            let d = (c.p - cam).length();
            Some((strength as f64 / (1.0 + d / 350.0), Plume { p: c.p, lee: c.lee, strength, length: 7.0 + 9.0 * strength }))
        })
        .collect();
    if std::env::var("SI_PLUME_LOG").is_ok() && s.left % 2400 == 0 {
        eprintln!("plumes: {} crests, {} blowing, scan left {}", s.crests.len(), out.len(), s.left);
    }
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out.truncate(PLUMES);
    if std::env::var("SI_PLUME_LOG").is_ok() {
        if let Some((_, p)) = out.first() {
            let (la, lo) = tiles::lat_lon(p.p);
            eprintln!("plume: {la:.6},{lo:.6} lee n {:.2} e {:.2} strength {:.2} at {clock:.2} s, {:.0} m off", p.lee.dot(north), p.lee.dot(east), p.strength, (p.p - cam).length());
        }
    }
    out.into_iter().map(|(_, p)| p).collect()
}
