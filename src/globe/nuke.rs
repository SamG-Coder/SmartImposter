//! A nuclear air burst on the globe (`--nuke`): what happens when, from the published effects
//! (Glasstone & Dolan, The Effects of Nuclear Weapons, 1977; the Nuclear Weapons FAQ, section 5).
//! Everything scales with the yield W (kilotons):
//!
//! - **The flash**: two pulses of light. The first is the shock front itself, glowing, for a few
//!   milliseconds, until it has cooled to ~3000 K and gone dark-transparent (the minimum, at
//!   0.0025 W^0.5 s: 10 ms for 20 kt); then the far hotter gas inside shows through it and the
//!   second pulse rises to its peak at 0.0417 W^0.44 s (0.15 s for 20 kt, 0.9 s for 1 Mt) and
//!   fades over ten times that. It carries 99% of the light, a third of the whole yield.
//! - **The fireball** grows to 55 W^0.4 m (350 m for 100 kt), ~8000 K at the second peak.
//! - **The blast**: peak overpressure over the ground falls as ~r^-1.5 (5 psi at 0.71 W^(1/3) km,
//!   1 psi at 2.2 W^(1/3) km); the front outruns sound while it is strong. Behind it the wind:
//!   260 km/h at 5 psi, 800 km/h at 20 psi.
//! - **The cloud**: the fireball's hot gas rises at up to 100 m/s and more, rolls into a ring,
//!   draws up the dust below it as a stem, and stops under or at the tropopause after about ten
//!   minutes (nuke_sim.rs: a fluid solver on the GPU, not a script).

use super::nuke_sim::Start;

pub const PSI: f32 = 6894.76;
const C0: f32 = 340.0;

#[derive(Clone, Debug)]
pub struct Model {
    /// yield (kt) and height of burst (m above the ground)
    pub kt: f32,
    pub hob: f32,
    /// the flash: its minimum and its second peak (s)
    pub t_min: f32,
    pub t_max: f32,
    /// the fireball at its largest (m)
    pub r_fire: f32,
    /// the blast front: when it reaches a distance from the burst (s), every `ARR_STEP` metres
    arrival: Vec<f32>,
    arr_step: f32,
}

impl Model {
    pub fn new(kt: f32, hob: f32) -> Self {
        let mut m = Model { kt, hob, t_min: 0.0025 * kt.sqrt(), t_max: 0.0417 * kt.powf(0.44), r_fire: 55.0 * kt.powf(0.4), arrival: Vec::new(), arr_step: 0.0 };
        // the front's travel: its speed from its strength (Rankine-Hugoniot), summed outwards
        let reach = 9000.0 * kt.cbrt();
        let n = 4096;
        m.arr_step = reach / n as f32;
        let mut t = 0.0;
        m.arrival.push(0.0);
        for k in 0..n {
            let s = (k as f32 + 0.5) * m.arr_step;
            t += m.arr_step / m.front_speed(m.overpressure(s));
            m.arrival.push(t);
        }
        m
    }

    /// Peak overpressure (psi) at a distance (m) from the burst.
    pub fn overpressure(&self, dist: f32) -> f32 {
        let x = (dist / 1000.0 / self.kt.cbrt()).max(1e-3);
        (3.0 * x.powf(-1.47) * (1.0 + (0.12 / x).powi(2))).min(3.0e4)
    }

    /// The front's speed (m/s) where its overpressure is `psi`.
    pub fn front_speed(&self, psi: f32) -> f32 {
        C0 * (1.0 + 6.0 * psi / (7.0 * 14.7)).sqrt()
    }

    /// The wind right behind the front (m/s).
    pub fn wind(&self, psi: f32) -> f32 {
        let x = psi / 14.7;
        5.0 * x / 7.0 * C0 / (1.0 + 6.0 * x / 7.0).sqrt()
    }

    /// When the front reaches a distance from the burst (s after it).
    pub fn arrival(&self, dist: f32) -> f32 {
        let x = dist / self.arr_step;
        let k = (x as usize).min(self.arrival.len() - 2);
        let f = x - k as f32;
        if x >= (self.arrival.len() - 1) as f32 {
            return *self.arrival.last().unwrap() + (dist - self.arr_step * (self.arrival.len() - 1) as f32) / C0;
        }
        self.arrival[k] * (1.0 - f) + self.arrival[k + 1] * f
    }

    /// How far from the burst the front is, t seconds after it (m).
    pub fn front(&self, t: f32) -> f32 {
        let (mut lo, mut hi) = (0.0f32, self.arr_step * (self.arrival.len() - 1) as f32 + C0 * t);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if self.arrival(mid) < t { lo = mid } else { hi = mid }
        }
        lo
    }

    /// The flash's power at t, as a share of the second peak's.
    pub fn power(&self, t: f32) -> f32 {
        if t <= 0.0 {
            return 0.0;
        }
        let x = t / self.t_max;
        let second = 2.0 * x * x / (1.0 + x.powi(4));
        let t1 = 0.1 * self.t_min;
        let first = 0.8 * (t / t1) * (1.0 - t / t1).exp();
        // (it stops being a light once it has cooled out of the visible, ~ten peaks on)
        let k = ((x - 8.0) / 6.0).clamp(0.0, 1.0);
        first.max(second) * (1.0 - k * k * (3.0 - 2.0 * k))
    }

    /// The second peak's power (W): 3.18 W^0.56 kilotons of TNT a second.
    pub fn peak_watts(&self) -> f32 {
        3.18 * self.kt.powf(0.56) * 4.184e12
    }

    /// The fireball's radius (m) and the temperature it shows (K).
    pub fn fireball(&self, t: f32) -> (f32, f32) {
        if t <= 0.0 {
            return (0.0, 0.0);
        }
        let r = self.r_fire * (1.0 - (-(t / (0.4 * self.t_max)).powf(0.4)).exp());
        let x = t / self.t_max;
        let temp = if t < self.t_min {
            30_000.0 * (3000.0f32 / 30_000.0).powf((t / self.t_min).sqrt())
        } else if x < 1.0 {
            let k = ((t / self.t_min).ln() / (self.t_max / self.t_min).ln()).clamp(0.0, 1.0);
            3000.0 * (7700.0f32 / 3000.0).powf(k)
        } else {
            7700.0 * x.powf(-0.38)
        };
        (r, temp)
    }

    /// How far from the burst its wind can throw trees down (m): to about 2 psi (nukeblast.glsl).
    pub fn fall_radius(&self) -> f32 {
        1400.0 * self.kt.cbrt()
    }

    /// How far out the arrival table goes (m): beyond 1/4 psi.
    pub fn reach(&self) -> f32 {
        9000.0 * self.kt.cbrt()
    }

    /// How long the wind blows outwards at a distance (s; nukeblast.glsl nukeGust).
    pub fn gust(&self, dist: f32) -> f32 {
        let c = self.kt.cbrt();
        0.45 * c * (dist / 1000.0 / c).max(0.02).sqrt()
    }

    /// How far from ground zero the blast has raised dust by t seconds after the burst (m).
    pub fn dust_reach(&self, t: f32) -> f32 {
        let f = self.front(t);
        (f * f - self.hob * self.hob).max(0.0).sqrt().min(1300.0 * self.kt.cbrt()) + 100.0
    }

    /// When the solver takes the fireball over (s after the burst): once most of the flash is out.
    pub fn handover(&self) -> f32 {
        3.0 * self.t_max
    }

    /// What the solver starts from: the fireball's gas and the air the shock has heated round it,
    /// and the dust the blast and the flash have raised under it.
    pub fn start(&self, ground: f32) -> Start {
        Start { kt: self.kt, hob: self.hob, ground, radius: self.r_fire, temp: 4000.0, dust_radius: 450.0 * self.kt.cbrt() }
    }


}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_numbers() {
        let a = Model::new(20.0, 500.0);
        assert!((a.t_min - 0.011).abs() < 0.002 && (a.t_max - 0.156).abs() < 0.01);
        let m = Model::new(1000.0, 2000.0);
        assert!((m.t_max - 0.87).abs() < 0.05);
        // 1 Mt: 5 psi at ~7.1 km, 1 psi at ~22 km, 20 psi at ~2.8 km
        assert!((m.overpressure(7100.0) - 5.0).abs() < 0.6, "{}", m.overpressure(7100.0));
        assert!((m.overpressure(22_000.0) - 1.0).abs() < 0.15);
        assert!((m.overpressure(2800.0) - 20.0).abs() < 5.0, "{}", m.overpressure(2800.0));
        // winds: ~260 km/h at 5 psi, ~800 km/h at 20 psi
        assert!((m.wind(5.0) * 3.6 - 260.0).abs() < 30.0, "{}", m.wind(5.0) * 3.6);
        assert!((m.wind(20.0) * 3.6 - 800.0).abs() < 80.0, "{}", m.wind(20.0) * 3.6);
        // the front is supersonic near, sonic far; arrival and front are each other's inverse
        assert!(m.arrival(16_000.0) > 35.0 && m.arrival(16_000.0) < 47.0, "{}", m.arrival(16_000.0));
        assert!((m.front(m.arrival(5000.0)) - 5000.0).abs() < 5.0);
        assert!((m.power(m.t_max) - 1.0).abs() < 1e-3 && m.power(m.t_min) < 0.05);
        assert!((m.fireball(10.0).0 - 870.0).abs() < 60.0);
    }
}

/// What the burst has done to a tree by now (nukeblast.glsl `nukeTree`, the same numbers: the
/// renderer turns the close trees' meshes as the shader turns their impostors).
pub struct TreeState {
    /// 0 standing .. 1 down, the direction it falls in, the share of its leaves torn off, and
    /// how far it is bent by the gust (radians)
    pub fall: f32,
    pub away: glam::Vec3,
    pub strip: f32,
    pub sway: f32,
}

/// shared.glsl `pcg`, as a number in [0, 1).
pub fn pcg01(v: u32) -> f32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    ((word >> 22) ^ word) as f32 * (1.0 / 4_294_967_296.0)
}

/// `gz`, `up`: ground zero and its vertical in the frame `base` (the tree's foot) is in; `r`: the
/// tree's random number; `t`: seconds since the burst.
pub fn tree_state(m: &Model, gz: glam::Vec3, up: glam::Vec3, base: glam::Vec3, r: f32, t: f32) -> TreeState {
    let rel = base - gz;
    let flat = rel - up * rel.dot(up);
    let ground = flat.length();
    let dist = (ground * ground + m.hob * m.hob).sqrt();
    let away = if ground > 1.0 { flat / ground } else { glam::Vec3::X };
    let none = TreeState { fall: 0.0, away, strip: 0.0, sway: 0.0 };
    let since = t - m.arrival(dist);
    if t <= 0.0 || since <= 0.0 {
        return none;
    }
    let ss = |a: f32, b: f32, x: f32| {
        let k = ((x - a) / (b - a)).clamp(0.0, 1.0);
        k * k * (3.0 - 2.0 * k)
    };
    let (wind, gust) = (m.wind(m.overpressure(dist)), m.gust(dist));
    let strength = 33.0 + 30.0 * r;
    let side = ss(0.25, 1.1, ground / m.hob.max(1.0));
    let goes = if wind * (0.55 + 0.45 * side) >= strength { 1.0 } else { 0.0 };
    let rate = ((wind - strength) / 25.0).clamp(0.25, 3.0);
    let x = since / gust;
    TreeState {
        fall: goes * ss(0.0, 1.0, since * rate / gust.max(0.3)),
        away,
        strip: ss(22.0, 62.0, wind) * ss(0.0, 0.6 * gust, since),
        sway: (1.0 - goes) * (wind / 60.0).clamp(0.0, 1.0) * (1.0 - x) * (-x).exp() * 0.35,
    }
}

/// The burst of this run (`--nuke lat,lon,hob,kt`): where it is, and the model of its effects.
pub struct Scenario {
    pub model: Model,
    /// ground zero (ECEF, m) and its altitude (m above sea level)
    pub ecef: glam::DVec3,
    pub ground: f32,
    /// the cloud solver's grid (cells)
    pub n: [usize; 3],
}

/// The cloud as the renderer has it now: its grid's cell (m), its top and its reach (m). The
/// renderer holds the solver's two newest frames and shows the cloud between them, by the
/// clock: `slot` the volume the newest is in (the other holds the one before), their times (s
/// after the burst), and whether the two are on the same grid (else the newest alone is shown).
#[derive(Clone, Copy)]
pub struct Meta {
    pub h: f32,
    pub top: f32,
    pub reach: f32,
    pub slot: u32,
    pub t_new: f32,
    pub t_old: f32,
    pub blend: bool,
}

static SCENARIO: std::sync::OnceLock<Scenario> = std::sync::OnceLock::new();
/// seconds since the burst (negative: it has not gone off yet), as f32 bits
static NOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0xC974_2400); // -1e6
/// the solver's newest frame, until the renderer takes it
static LATEST: std::sync::Mutex<Option<super::nuke_sim::Frame>> = std::sync::Mutex::new(None);
static META: std::sync::Mutex<Meta> = std::sync::Mutex::new(Meta { h: 1.0, top: 1.0, reach: 1.0, slot: 1, t_new: 0.0, t_old: 0.0, blend: false });

pub fn scenario() -> Option<&'static Scenario> {
    SCENARIO.get()
}

/// Seconds since the burst (the frame's clock: main.rs sets it).
pub fn now() -> f32 {
    f32::from_bits(NOW.load(std::sync::atomic::Ordering::Relaxed))
}

pub fn set_now(t: f32) {
    NOW.store(t.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// The solver's newest frame, once: the renderer copies it into its volumes (renderer.rs).
pub fn take_frame() -> Option<super::nuke_sim::Frame> {
    let f = LATEST.lock().unwrap().take();
    if let Some(f) = &f {
        let mut m = META.lock().unwrap();
        let first = m.h == 1.0 && m.top == 1.0;
        *m = Meta { h: f.h, top: f.top, reach: f.reach, slot: m.slot ^ 1, t_new: f.time, t_old: m.t_new, blend: !first && m.h == f.h };
    }
    f
}

pub fn meta() -> Meta {
    *META.lock().unwrap()
}

/// Set the run's burst up. The cloud's air is solved on CUDA by a thread of its own, which
/// keeps a little ahead of the clock (`now()`) and hands the renderer the cloud as it is then:
/// with `still` the clock stands that many seconds after the burst and the cloud is solved up
/// to it before the first frame; otherwise it plays.
pub fn arm(terrain: &super::dem::Terrain, lat: f64, lon: f64, hob: f32, kt: f32, still: Option<f32>, cells: usize, time: f64) -> anyhow::Result<()> {
    let d = super::tiles::dir_from_lat_lon(lat, lon);
    let r = super::tiles::ground_radius(terrain, d);
    let ground = (r - super::tiles::R_EARTH) as f32;
    let model = Model::new(kt, hob);
    let n = [cells, cells, cells];
    // the sun as the cloud sees it (east, north, up at ground zero), for its own shadow
    let east = glam::DVec3::Z.cross(d).normalize();
    let north = d.cross(east);
    let sv = super::sky::sun(time);
    let sun = glam::Vec3::new(sv.dot(east) as f32, sv.dot(north) as f32, (sv.dot(d) as f32).max(0.06)).normalize();
    let _ = SCENARIO.set(Scenario { model: model.clone(), ecef: d * r, ground, n });
    if let Some(t) = still {
        set_now(t);
    }
    println!("Nuke: {kt} kt, {hob} m over {lat:.4}, {lon:.4} (ground {ground:.0} m), cloud solver {cells}^3 cells on CUDA");
    let (tx, rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();
    std::thread::Builder::new().name("nuke solver".into()).spawn(move || {
        let run = || -> anyhow::Result<()> {
            let t0 = std::time::Instant::now();
            let mut sim = super::nuke_sim::Sim::new(model.start(ground), n)?;
            sim.sun = [sun.x, sun.y, sun.z];
            // the blast front over the ground, in the solver's time (it starts at the hand-over)
            let (m2, off) = (model.clone(), model.handover());
            sim.front = Some(Box::new(move |t: f32| {
                let f = m2.front(t + off);
                (f * f - m2.hob * m2.hob).max(0.0).sqrt()
            }));
            if let Some(t) = still {
                while (sim.time as f32) < t - off {
                    sim.step()?;
                }
                println!("Nuke: the cloud {t:.1} s after the burst: {} steps in {:.1}s, cells of {:.0} m, top {:.1} km", sim.steps, t0.elapsed().as_secs_f32(), sim.h, sim.top / 1e3);
            }
            *LATEST.lock().unwrap() = Some(sim.frame()?);
            let _ = tx.send(Ok(()));
            if still.is_some() {
                return Ok(());
            }
            // Play. The renderer shows the cloud between the solver's two newest frames, by the
            // clock: once the clock is past the newest, the next is due, a tenth of a second of
            // the cloud's time on (more as the cloud slows: half a second from the second minute).
            let mut newest = sim.time as f32;
            let (mut step_ms, mut frame_ms, mut steps, mut frames) = (0.0f64, 0.0f64, 0u32, 0u32);
            let mut told = std::time::Instant::now();
            let log = std::env::var("SI_NUKE_LOG").is_ok();
            loop {
                let clock = now() - off;
                if clock >= newest - 0.02 && LATEST.lock().unwrap().is_none() {
                    let target = newest.max(clock) + (0.1 + 0.004 * clock.max(0.0)).min(0.5);
                    let t1 = std::time::Instant::now();
                    while (sim.time as f32) < target - 1e-3 {
                        sim.dt_cap = target - sim.time as f32;
                        sim.step()?;
                        steps += 1;
                    }
                    step_ms += t1.elapsed().as_secs_f64() * 1e3;
                    let t2 = std::time::Instant::now();
                    let f = sim.frame()?;
                    frame_ms += t2.elapsed().as_secs_f64() * 1e3;
                    frames += 1;
                    newest = f.time;
                    *LATEST.lock().unwrap() = Some(f);
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                if log && told.elapsed().as_secs_f32() > 2.0 && frames > 0 {
                    println!("Nuke solver: clock {:.1} s, cloud at {:.1} s ({:+.2} s), {} steps at {:.1} ms, {} frames at {:.1} ms, cells {:.0} m", clock + off, newest + off, newest - clock, steps, step_ms / steps.max(1) as f64, frames, frame_ms / frames as f64, sim.h);
                    (step_ms, frame_ms, steps, frames) = (0.0, 0.0, 0, 0);
                    told = std::time::Instant::now();
                }
            }
        };
        if let Err(e) = run() {
            eprintln!("Nuke solver stopped: {e:#}");
            let _ = tx.send(Err(e));
        }
    })?;
    // (the first frame is there before the renderer starts)
    rx.recv().unwrap_or(Ok(()))
}

/// Whether the blast throws a tree down (nukeblast.glsl `nukeTree`: its wind against the tree's
/// own strength). `ground`: its distance from ground zero over the ground (m); `r`: its random
/// number.
pub fn will_fall(m: &Model, ground: f32, r: f32) -> bool {
    let dist = (ground * ground + m.hob * m.hob).sqrt();
    let k = ((ground / m.hob.max(1.0) - 0.25) / 0.85).clamp(0.0, 1.0);
    let side = k * k * (3.0 - 2.0 * k);
    m.wind(m.overpressure(dist)) * (0.55 + 0.45 * side) >= 33.0 + 30.0 * r
}

/// A plant's random number for the blast, from its record (rt.glsl PlantRec: its data word and
/// the bits of its place): the same where it is grown, drawn as a mesh and as an impostor.
pub fn plant_rand(data: u32, x_bits: u32) -> f32 {
    pcg01(data ^ x_bits.wrapping_mul(2_654_435_761))
}
