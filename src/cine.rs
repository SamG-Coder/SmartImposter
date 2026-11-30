//! Cinematic sequences on the globe (`--cine file`): one continuous, deterministic take.
//!
//! A sequence is a script (below) of actors (animals, `animals.rs`) flying timed paths about a
//! site on the Earth, and of a camera that rides in an actor's eye or flies free, with the
//! optics of whose eye it is. Everything is a pure function of the sequence's time: `Cine::at`
//! gives the frame for any second, so a sequence plays the same every time, can be started at
//! any of its stages (`--cine-stage name`), and steps a fixed 1/60 s per frame for a recorder.
//!
//! ```text
//! cine From a Fly to a Planet
//! site -37.02014 145.88319          # the origin: places are metres east and north of it
//! clock 2026-10-18 7.3 cover=0.3    # date, local solar hour, cloud cover
//! end 170                           # seconds
//! stage fly 0                       # named moments, in order (--cine-stage starts at one)
//! stage swallow 40
//!
//! actor fly fly                     # name, kind (fly | swallow | hobby)
//! key 0 0.00 0.00 ground yaw=40     # second, east, north, height over the ground | ground (sitting)
//! key 11 0.02 0.03 0.05
//! actor swallow swallow
//! key 30 -80 20 4
//! key 40 1.5 2.0 1.2
//! catch fly 40                      # at 40 s its bill is where the fly is; the fly rides in it from then
//! watch fly 36 40                   # its head turns to the fly over these seconds
//!
//! cam 0 eye fly optic=compound      # from this second: in that actor's eye, with these optics
//! cam 40 eye swallow optic=swallow blend=0.6 dark=0.2
//! cam 120 free 30 -40 400 heading=20 pitch=-15 fov=55 blend=6   # east north height
//! cam 170 free 0 0 3.5e7 heading=0 pitch=-90 fov=30
//! gaze 90 0 -20                     # in an eye: where it looks from straight ahead (yaw, pitch)
//! ev 0 0.5                          # exposure, stops over the scene's own (keys, eased between)
//! lens 0 0.4                        # a pinhole camera's opening (mm)
//! ```
//!
//! Paths are smooth curves through their keys (a cubic through each key at its second). An
//! actor's attitude, banking, wing beat and head are not scripted: `animals.rs` works them out
//! from how the path moves (speed, climb, turn), as the animal would have to fly it.

use anyhow::{bail, Context, Result};
use glam::{DMat3, DQuat, DVec3};

use crate::animals::{self, Kind};
use crate::globe;
use crate::globe::dem::Terrain;
use crate::globe::tiles::R_EARTH;

/// An eye's optics, as main.rgen draws them (optics.glsl).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Optic {
    /// the mosaic of a compound eye
    pub compound: bool,
    /// 0 a pinhole camera .. 1 a bird's eye (its retina's map)
    pub bird: f32,
    /// a bird's eye: how far from the gaze the picture's side edge looks (degrees)
    pub field: f32,
    /// a bird's eye: how many times finer the retina samples at the gaze than at that edge
    pub ratio: f32,
    /// a pinhole camera: vertical field of view (degrees)
    pub fov: f32,
}

impl Optic {
    pub const CAMERA: Optic = Optic { compound: false, bird: 0.0, field: 100.0, ratio: 3.0, fov: 60.0 };
    fn named(name: &str) -> Option<Optic> {
        Some(match name {
            "camera" => Optic::CAMERA,
            "compound" => Optic { compound: true, ..Optic::CAMERA },
            // (animals.rs: the swallow's wide field and two foveae, the hobby's narrower field
            // and steeper retina)
            "swallow" => Optic { bird: 1.0, field: animals::SWALLOW_FIELD, ratio: animals::SWALLOW_RATIO, ..Optic::CAMERA },
            "hobby" => Optic { bird: 1.0, field: animals::HOBBY_FIELD, ratio: animals::HOBBY_RATIO, ..Optic::CAMERA },
            _ => return None,
        })
    }
    fn mix(a: Optic, b: Optic, s: f32) -> Optic {
        let l = |x: f32, y: f32| x + (y - x) * s;
        // (a compound eye is not a picture that can be warped into another: it takes over
        // half way, in the dark of the change)
        Optic { compound: if s < 0.5 { a.compound } else { b.compound }, bird: l(a.bird, b.bird), field: l(a.field, b.field), ratio: l(a.ratio, b.ratio), fov: l(a.fov, b.fov) }
    }
}

#[derive(Clone, Copy, Debug)]
struct Key {
    t: f64,
    e: f64,
    n: f64,
    /// height over the ground (m); None: sitting on it
    h: Option<f64>,
    yaw: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Actor {
    pub name: String,
    pub kind: Kind,
    keys: Vec<Key>,
    /// (prey, second): from then the prey rides in this actor's grip
    catch: Option<(usize, f64)>,
    /// (target, from, to): the head turns to the target over these seconds
    watch: Vec<(usize, f64, f64)>,
    /// wing cycles flown by each 1/240 s of its path, and how hard it is flapping (0 gliding)
    beats: Vec<(f64, f32)>,
    /// its keys as the path's curves take them (`prepare`): seconds, east, north, heights (a
    /// sitting key's as the ground has it there)
    curve: [Vec<f64>; 4],
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Eye(usize),
    /// behind and above an actor, looking at it: (actor, metres back along its course, metres up)
    Chase(usize, [f64; 2]),
    /// east, north, height over the ground, heading, pitch (degrees)
    Free([f64; 5]),
}

#[derive(Clone, Copy, Debug)]
struct CamKey {
    t: f64,
    mode: Mode,
    optic: Optic,
    blend: f64,
    dark: f64,
}

/// A camera's place and axes (Earth axes), its optics and exposure.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub pos: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub fwd: DVec3,
    pub optic: Optic,
    pub ev: f32,
    /// a pinhole camera's opening (mm)
    pub lens: f32,
    /// 1 seeing .. 0 dark (the instant an eye is exchanged for another)
    pub light: f32,
    /// whose eye the camera is in (its head is not drawn for it)
    pub eye_of: Option<usize>,
    /// the camera is leaving that eye: none of the animal is drawn for it until it is well away
    pub leaving: bool,
}

/// An actor in a frame.
pub struct Cast {
    pub actor: usize,
    pub kind: Kind,
    pub pose: animals::Pose,
}

pub struct Frame {
    pub view: View,
    pub cast: Vec<Cast>,
    pub stage: usize,
}

pub struct Cine {
    pub name: String,
    pub site: (f64, f64),
    pub date: String,
    pub hour: f64,
    pub cover: Option<f32>,
    /// the morning's dew lies on the ground (globe/micro.rs)
    pub dew: bool,
    pub end: f64,
    pub stages: Vec<(String, f64)>,
    pub actors: Vec<Actor>,
    cams: Vec<CamKey>,
    gaze: Vec<(f64, [f64; 2])>,
    ev: Vec<(f64, f64)>,
    lens: Vec<(f64, f64)>,
    /// the site's tangent frame: its direction, east, north
    o: DVec3,
    e: DVec3,
    n: DVec3,
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// A keyed number at `t`: eased between its keys, held before the first and after the last.
fn track(keys: &[(f64, f64)], t: f64, default: f64) -> f64 {
    let Some(first) = keys.first() else { return default };
    if t <= first.0 {
        return first.1;
    }
    for w in keys.windows(2) {
        if t < w[1].0 {
            return w[0].1 + (w[1].1 - w[0].1) * smooth((t - w[0].0) / (w[1].0 - w[0].0));
        }
    }
    keys[keys.len() - 1].1
}

/// A cubic through keyed values at their seconds (tangents from the neighbours: Catmull-Rom
/// for uneven times), held outside them.
fn spline(ts: &[f64], vs: &[f64], t: f64) -> f64 {
    let n = ts.len();
    if n == 1 || t <= ts[0] {
        return vs[0];
    }
    if t >= ts[n - 1] {
        return vs[n - 1];
    }
    let i = ts.partition_point(|&x| x <= t) - 1;
    let tan = |k: usize| {
        if k == 0 {
            (vs[1] - vs[0]) / (ts[1] - ts[0])
        } else if k == n - 1 {
            (vs[n - 1] - vs[n - 2]) / (ts[n - 1] - ts[n - 2])
        } else {
            (vs[k + 1] - vs[k - 1]) / (ts[k + 1] - ts[k - 1])
        }
    };
    let d = ts[i + 1] - ts[i];
    let s = (t - ts[i]) / d;
    let (s2, s3) = (s * s, s * s * s);
    (2.0 * s3 - 3.0 * s2 + 1.0) * vs[i] + (s3 - 2.0 * s2 + s) * d * tan(i) + (-2.0 * s3 + 3.0 * s2) * vs[i + 1] + (s3 - s2) * d * tan(i + 1)
}

fn opts<'a>(words: &'a [&'a str]) -> impl Iterator<Item = (&'a str, &'a str)> {
    words.iter().filter_map(|w| w.split_once('='))
}

impl Cine {
    pub fn load(path: &str) -> Result<Cine> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading cine {path}"))?;
        let mut c = Cine {
            name: String::new(),
            site: (0.0, 0.0),
            date: "2026-06-21".into(),
            hour: 12.0,
            cover: None,
            dew: false,
            end: 0.0,
            stages: Vec::new(),
            actors: Vec::new(),
            cams: Vec::new(),
            gaze: Vec::new(),
            ev: Vec::new(),
            lens: Vec::new(),
            o: DVec3::X,
            e: DVec3::Y,
            n: DVec3::Z,
        };
        for (ln, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let err = || format!("{path}:{}: {raw}", ln + 1);
            let w: Vec<&str> = line.split_whitespace().collect();
            let num = |k: usize| -> Result<f64> { w.get(k).with_context(err)?.parse::<f64>().with_context(err) };
            let actor = |c: &Cine, name: &str| c.actors.iter().position(|a| a.name == name).with_context(|| format!("{}: no actor {name}", err()));
            match w[0] {
                "cine" => c.name = line[4..].trim().to_string(),
                "site" => c.site = (num(1)?, num(2)?),
                "clock" => {
                    c.date = w.get(1).with_context(err)?.to_string();
                    c.hour = num(2)?;
                    for (k, v) in opts(&w[3..]) {
                        match k {
                            "cover" => c.cover = Some(v.parse().with_context(err)?),
                            _ => bail!("{}: unknown option {k}", err()),
                        }
                    }
                }
                "end" => c.end = num(1)?,
                "dew" => c.dew = w.get(1) != Some(&"off"),
                "stage" => c.stages.push((w.get(1).with_context(err)?.to_string(), num(2)?)),
                "actor" => {
                    let kind = Kind::named(w.get(2).with_context(err)?).with_context(err)?;
                    c.actors.push(Actor { name: w.get(1).with_context(err)?.to_string(), kind, keys: Vec::new(), catch: None, watch: Vec::new(), beats: Vec::new(), curve: Default::default() });
                }
                "key" => {
                    let h = if w.get(4) == Some(&"ground") { None } else { Some(num(4)?) };
                    let mut key = Key { t: num(1)?, e: num(2)?, n: num(3)?, h, yaw: None };
                    for (k, v) in opts(&w[5..]) {
                        match k {
                            "yaw" => key.yaw = Some(v.parse().with_context(err)?),
                            _ => bail!("{}: unknown option {k}", err()),
                        }
                    }
                    let a = c.actors.last_mut().with_context(|| format!("{}: key before any actor", err()))?;
                    if a.keys.last().is_some_and(|l| l.t >= key.t) {
                        bail!("{}: keys must be in order of time", err());
                    }
                    a.keys.push(key);
                }
                "catch" => {
                    let prey = actor(&c, w.get(1).with_context(err)?)?;
                    let t = num(2)?;
                    c.actors.last_mut().with_context(err)?.catch = Some((prey, t));
                }
                "watch" => {
                    let target = actor(&c, w.get(1).with_context(err)?)?;
                    let span = (target, num(2)?, num(3)?);
                    c.actors.last_mut().with_context(err)?.watch.push(span);
                }
                "cam" => {
                    let t = num(1)?;
                    let (mode, rest) = match *w.get(2).with_context(err)? {
                        "eye" => (Mode::Eye(actor(&c, w.get(3).with_context(err)?)?), 4),
                        "free" => (Mode::Free([num(3)?, num(4)?, num(5)?, 0.0, 0.0]), 6),
                        "chase" => (Mode::Chase(actor(&c, w.get(3).with_context(err)?)?, [num(4)?, num(5)?]), 6),
                        _ => bail!("{}: cam <t> eye <actor> | chase <actor> <back> <up> | free <east> <north> <height>", err()),
                    };
                    let mut key = CamKey { t, mode, optic: Optic::CAMERA, blend: 0.0, dark: 0.0 };
                    for (k, v) in opts(&w[rest..]) {
                        let f = || v.parse::<f64>().with_context(err);
                        match (k, &mut key.mode) {
                            ("optic", _) => key.optic = Optic { fov: key.optic.fov, ..Optic::named(v).with_context(err)? },
                            ("blend", _) => key.blend = f()?,
                            ("dark", _) => key.dark = f()?,
                            ("fov", _) => key.optic.fov = f()? as f32,
                            ("heading", Mode::Free(p)) => p[3] = f()?,
                            ("pitch", Mode::Free(p)) => p[4] = f()?,
                            _ => bail!("{}: unknown option {k}", err()),
                        }
                    }
                    c.cams.push(key);
                }
                "gaze" => c.gaze.push((num(1)?, [num(2)?, num(3)?])),
                "ev" => c.ev.push((num(1)?, num(2)?)),
                "lens" => c.lens.push((num(1)?, num(2)?)),
                _ => bail!("{}: unknown line", err()),
            }
        }
        if c.cams.is_empty() || c.end <= 0.0 {
            bail!("cine {path}: needs an `end` and at least one `cam`");
        }
        if let Some(a) = c.actors.iter().find(|a| a.keys.is_empty()) {
            bail!("cine {path}: actor {} has no keys", a.name);
        }
        c.o = globe::tiles::dir_from_lat_lon(c.site.0, c.site.1);
        c.e = DVec3::Z.cross(c.o).normalize();
        c.n = c.o.cross(c.e);
        Ok(c)
    }

    /// The sequence's clock at its second `t` (UTC seconds).
    pub fn utc(&self, t: f64) -> f64 {
        globe::sky::parse_utc(&self.date).unwrap_or(0.0) + (self.hour - self.site.1 / 15.0).rem_euclid(24.0) * 3600.0 + t
    }

    /// Is `actor` carried by `by` at second `t`?
    pub fn carried(&self, actor: usize, by: usize, t: f64) -> bool {
        self.actors[by].catch.is_some_and(|(prey, tc)| prey == actor && t >= tc)
    }

    /// Which stage second `t` is in.
    pub fn stage_at(&self, t: f64) -> usize {
        self.stages.iter().rposition(|s| s.1 <= t).unwrap_or(0)
    }

    /// The direction (from the Earth's centre) of a place east and north of the site (m).
    fn dir(&self, e: f64, n: f64) -> DVec3 {
        (self.o + self.e * (e / R_EARTH) + self.n * (n / R_EARTH)).normalize()
    }

    /// A place east and north of the site, `h` over the ground (None: on it, as the camera
    /// stands: the micro soil or the litter on it).
    fn place(&self, terrain: &Terrain, e: f64, n: f64, h: Option<f64>) -> DVec3 {
        let d = self.dir(e, n);
        match h {
            None => d * globe::micro::footing(terrain, d * R_EARTH),
            Some(h) => d * (base(terrain, d) + h),
        }
    }

    /// Wing beats and the like need the paths: call once the terrain is there.
    pub fn prepare(&mut self, terrain: &Terrain) {
        for i in 0..self.actors.len() {
            let a = &self.actors[i];
            let hs = a.keys.iter().map(|k| k.h.unwrap_or_else(|| self.place(terrain, k.e, k.n, None).length() - base(terrain, self.dir(k.e, k.n)) + animals::stance(a.kind))).collect();
            self.actors[i].curve = [a.keys.iter().map(|k| k.t).collect(), a.keys.iter().map(|k| k.e).collect(), a.keys.iter().map(|k| k.n).collect(), hs];
        }
        for i in 0..self.actors.len() {
            let (t0, t1) = (self.actors[i].keys[0].t, self.end);
            let mut beats = Vec::with_capacity(((t1 - t0) * 240.0) as usize + 2);
            let (mut cycles, mut state) = (0.0f64, animals::Flap::default());
            let mut t = t0;
            while t <= t1 + 1.0 / 240.0 {
                let m = self.motion(terrain, i, t, 0.0, 0.0);
                let hz = animals::flap(self.actors[i].kind, &m, &mut state, 1.0 / 240.0);
                cycles += hz as f64 / 240.0;
                beats.push((cycles, state.power));
                t += 1.0 / 240.0;
            }
            self.actors[i].beats = beats;
        }
    }

    /// Where an actor's path has it at `t` (on its own: not what catches or carries it).
    fn on_path(&self, terrain: &Terrain, i: usize, t: f64) -> (DVec3, f64) {
        let a = &self.actors[i];
        let ts = &a.curve[0];
        let (e, n) = (spline(ts, &a.curve[1], t), spline(ts, &a.curve[2], t));
        // (how much of it is sitting: 1 between two sitting keys, easing off towards a flying one)
        let k = ts.partition_point(|&x| x <= t).clamp(1, ts.len().max(2) - 1) - 1;
        let (k0, k1) = (a.keys[k], a.keys[(k + 1).min(a.keys.len() - 1)]);
        let s = if k1.t > k0.t { ((t - k0.t) / (k1.t - k0.t)).clamp(0.0, 1.0) } else { 0.0 };
        let sit = match (k0.h, k1.h) {
            (None, None) => 1.0,
            (None, Some(_)) => 1.0 - smooth(s * 4.0),
            (Some(_), None) => smooth(s * 4.0 - 3.0),
            _ => 0.0,
        };
        let d = self.dir(e, n);
        let ground = globe::micro::footing(terrain, d * R_EARTH);
        let b = base(terrain, d);
        let h = spline(ts, &a.curve[3], t).max(ground - b + animals::stance(a.kind) * 0.6);
        (d * (b + h), sit)
    }

    fn pos(&self, terrain: &Terrain, i: usize, t: f64) -> DVec3 {
        let (mut p, _) = self.on_path(terrain, i, t);
        // a hunter is brought onto its prey for the catch
        if let Some((prey, tc)) = self.actors[i].catch {
            let w = smooth(1.0 - (t - tc).abs() / 1.2);
            if w > 0.0 {
                let gap = self.on_path(terrain, prey, tc).0 - self.grip_on_path(terrain, i, tc);
                p += gap * w;
            }
        }
        // prey rides in the grip of what caught it
        for (j, a) in self.actors.iter().enumerate() {
            if let Some((prey, tc)) = a.catch {
                if prey == i && t >= tc {
                    p = self.pose(terrain, j, t).grip;
                }
            }
        }
        p
    }

    /// Where an actor's grip (bill, feet) would be at `t` on its path alone.
    fn grip_on_path(&self, terrain: &Terrain, i: usize, t: f64) -> DVec3 {
        let h = 1.0 / 120.0;
        let p = |t: f64| self.on_path(terrain, i, t).0;
        let (p0, p1, p2) = (p(t - h), p(t), p(t + h));
        let m = animals::Motion { kind: self.actors[i].kind, t, pos: p1, vel: (p2 - p0) / (2.0 * h), acc: (p2 - 2.0 * p1 + p0) / (h * h), sit: 0.0, yaw: 0.0, cycles: 0.0, power: 0.0, strike: 1.0, held: 0.0, look: None, turn: None };
        animals::pose(&m).grip
    }

    /// How an actor moves at `t`: what its pose is worked out from.
    fn motion(&self, terrain: &Terrain, i: usize, t: f64, cycles: f64, power: f32) -> animals::Motion {
        let a = &self.actors[i];
        let h = 1.0 / 120.0;
        let (p0, p1, p2) = (self.pos(terrain, i, t - h), self.pos(terrain, i, t), self.pos(terrain, i, t + h));
        let (_, sit) = self.on_path(terrain, i, t);
        let k = a.curve[0].partition_point(|&x| x <= t).max(1) - 1;
        let yaw = a.keys[..=k].iter().rev().find_map(|k| k.yaw).unwrap_or(0.0);
        // (how near the strike: a bill opens, feet come forward, over the last half second)
        // (a falcon keeps its feet under it afterwards: it carries what it caught in them)
        let after = if a.kind == Kind::Hobby { 0.75 } else { 0.0 };
        let strike = a.catch.map(|(_, tc)| if t < tc { smooth(1.0 - (tc - t) / 0.5) } else { after + (1.0 - after) * smooth(1.0 - (t - tc) / 0.4) }).unwrap_or(0.0);
        let held = self.actors.iter().any(|b| b.catch.is_some_and(|(prey, tc)| prey == i && t >= tc)) as u32 as f64;
        let look = a.watch.iter().find(|w| t >= w.1 - 0.4 && t <= w.2 + 0.4).map(|w| (self.on_path(terrain, w.0, t).0, smooth((t - w.1 + 0.4) / 0.4) * smooth((w.2 + 0.4 - t) / 0.4)));
        // a fly turns in saccades: the headings its course has at the turn's start and end
        let turn = (a.kind == Kind::Fly && sit < 0.5 && held < 0.5).then(|| {
            let (ta, tb, s) = animals::saccade(t);
            let head = |t: f64| {
                let p = self.pos(terrain, i, t);
                animals::course(p, self.pos(terrain, i, t + h) - self.pos(terrain, i, t - h)).0
            };
            (head(ta), head(tb), s)
        });
        animals::Motion { kind: a.kind, t, pos: p1, vel: (p2 - p0) / (2.0 * h), acc: (p2 - 2.0 * p1 + p0) / (h * h), sit, yaw, cycles, power, strike, held, look, turn }
    }

    pub fn pose(&self, terrain: &Terrain, i: usize, t: f64) -> animals::Pose {
        let a = &self.actors[i];
        let k = ((t - a.keys[0].t) * 240.0).max(0.0);
        let (cycles, power) = match a.beats.len() {
            0 => (0.0, 0.0),
            n => {
                let (j, f) = ((k as usize).min(n - 1), k.fract());
                let (c0, c1) = (a.beats[j], a.beats[(j + 1).min(n - 1)]);
                (c0.0 + (c1.0 - c0.0) * f, c0.1 + (c1.1 - c0.1) * f as f32)
            }
        };
        animals::pose(&self.motion(terrain, i, t, cycles, power))
    }

    /// A camera key's own view at `t`.
    fn mode_view(&self, terrain: &Terrain, k: usize, t: f64) -> (DVec3, DQuat, Option<usize>) {
        match self.cams[k].mode {
            Mode::Eye(i) => {
                let p = self.pose(terrain, i, t);
                let g = [track(&self.gaze.iter().map(|g| (g.0, g.1[0])).collect::<Vec<_>>(), t, 0.0), track(&self.gaze.iter().map(|g| (g.0, g.1[1])).collect::<Vec<_>>(), t, 0.0)];
                let turn = DQuat::from_rotation_y(-g[0].to_radians()) * DQuat::from_rotation_x(g[1].to_radians());
                (p.eye, p.head * turn, Some(i))
            }
            Mode::Chase(i, here) => {
                // behind an actor on its course and above it, looking at it; the distances
                // eased along a run of such keys
                let next = match self.cams.get(k + 1).map(|c| (c.t, c.mode)) {
                    Some((tb, Mode::Chase(j, there))) if j == i => Some((tb, there)),
                    _ => None,
                };
                let d = match next {
                    Some((tb, there)) => {
                        let s = smooth((t - self.cams[k].t) / (tb - self.cams[k].t));
                        [here[0] + (there[0] - here[0]) * s, here[1] + (there[1] - here[1]) * s]
                    }
                    None => here,
                };
                let p = self.pos(terrain, i, t);
                let h = 0.25;
                let (heading, _) = animals::course(p, self.pos(terrain, i, t + h) - self.pos(terrain, i, t - h));
                let rot = DMat3::from_quat(attitude(p, heading, 0.0, 0.0));
                let pos = p + rot.z_axis * d[0] + rot.y_axis * d[1];
                let (hd, pt) = animals::course(pos, p - pos);
                (pos, attitude(pos, hd, pt.clamp(-89.0, 89.0), 0.0), None)
            }
            Mode::Free(_) => {
                // a smooth curve through the run of free keys it is part of
                let free = |j: usize| matches!(self.cams.get(j).map(|c| c.mode), Some(Mode::Free(_)));
                let (mut a, mut b) = (k, k);
                while a > 0 && free(a - 1) {
                    a -= 1;
                }
                while free(b + 1) {
                    b += 1;
                }
                let run: Vec<(f64, [f64; 5])> = self.cams[a..=b].iter().map(|c| (c.t, if let Mode::Free(p) = c.mode { p } else { [0.0; 5] })).collect();
                let ts: Vec<f64> = run.iter().map(|r| r.0).collect();
                let l = |j: usize| spline(&ts, &run.iter().map(|r| r.1[j]).collect::<Vec<_>>(), t);
                // (heights from the ground to orbit: even steps of their logarithm)
                let h = spline(&ts, &run.iter().map(|r| (r.1[2] + 30.0).ln()).collect::<Vec<_>>(), t).exp() - 30.0;
                let pos = self.place(terrain, l(0), l(1), Some(h));
                (pos, attitude(pos, l(3), l(4).clamp(-89.95, 89.95), 0.0), None)
            }
        }
    }

    /// The frame at second `t` of the sequence.
    pub fn at(&self, terrain: &Terrain, t: f64) -> Frame {
        let k = self.cams.iter().rposition(|c| c.t <= t).unwrap_or(0);
        let key = self.cams[k];
        let (mut pos, mut rot, mut eye_of) = self.mode_view(terrain, k, t);
        let (mut optic, mut light) = (key.optic, 1.0f32);
        let mut leaving = false;
        // (a free key's optics change along its run as its place does)
        if let (Mode::Free(_), Some(next)) = (key.mode, self.cams.get(k + 1)) {
            if matches!(next.mode, Mode::Free(_)) {
                optic = Optic::mix(key.optic, next.optic, ((t - key.t) / (next.t - key.t)).clamp(0.0, 1.0) as f32);
            }
        }
        if k > 0 && key.blend > 0.0 && t < key.t + key.blend {
            let s = smooth((t - key.t) / key.blend);
            let (p0, r0, e0) = self.mode_view(terrain, k - 1, t);
            pos = p0.lerp(pos, s);
            rot = r0.slerp(rot, s);
            optic = Optic::mix(self.cams[k - 1].optic, optic, s as f32);
            if eye_of.is_none() {
                // (out of an eye into a camera of its own: the animal is not shown from outside)
                eye_of = e0;
                leaving = true;
            } else if s < 0.5 {
                eye_of = e0;
            }
            if key.dark > 0.0 {
                let mid = key.t + 0.5 * key.blend;
                light = smooth((t - mid).abs() / (0.5 * key.dark)) as f32;
            }
        }
        let m = DMat3::from_quat(rot);
        let view = View {
            pos,
            right: m.x_axis,
            up: m.y_axis,
            fwd: -m.z_axis,
            optic,
            ev: track(&self.ev, t, 0.0) as f32,
            lens: track(&self.lens, t, 0.0) as f32,
            light,
            eye_of,
            leaving,
        };
        let cast = (0..self.actors.len())
            .filter(|&i| t >= self.actors[i].keys[0].t - 1e-9)
            // (what a swallow catches it swallows: gone a third of a second on)
            .filter(|&i| !self.actors.iter().any(|a| a.kind == Kind::Swallow && a.catch.is_some_and(|(prey, tc)| prey == i && t > tc + 0.35)))
            .map(|i| Cast { actor: i, kind: self.actors[i].kind, pose: self.pose(terrain, i, t) })
            .collect();
        Frame { view, cast, stage: self.stage_at(t) }
    }
}

/// The ground an actor's heights are over: the globe's ground as it is drawn close up (a
/// plane under every few metres: no crumb or leaf moves a flight path).
pub fn base(terrain: &Terrain, d: DVec3) -> f64 {
    if globe::micro::enabled() {
        globe::micro::with(|m| m.plane(terrain, d).0.length()) + globe::micro::LIFT as f64
    } else {
        globe::tiles::ground_radius(terrain, d)
    }
}

/// An orientation (its axes x right, y up, z back, in Earth axes) at `pos` from a heading
/// (degrees east of north), a pitch up and a roll to the right.
pub fn attitude(pos: DVec3, heading: f64, pitch: f64, roll: f64) -> DQuat {
    let up = pos.normalize();
    let east = DVec3::Z.cross(up).normalize_or(DVec3::X);
    let north = up.cross(east);
    let (h, p) = (heading.to_radians(), pitch.to_radians());
    let fwd = (north * h.cos() + east * h.sin()) * p.cos() + up * p.sin();
    let right = fwd.cross(up).normalize_or(east);
    let u = right.cross(fwd);
    DQuat::from_mat3(&DMat3::from_cols(right, u, -fwd)) * DQuat::from_rotation_z(-roll.to_radians())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splines_pass_through_their_keys() {
        let (ts, vs) = ([0.0, 1.0, 4.0, 5.0], [2.0, 3.0, -1.0, 0.5]);
        for (t, v) in ts.iter().zip(&vs) {
            assert!((spline(&ts, &vs, *t) - v).abs() < 1e-12);
        }
        assert_eq!(spline(&ts, &vs, -3.0), 2.0);
        assert_eq!(spline(&ts, &vs, 9.0), 0.5);
        // smooth: no jump of value across a key
        assert!((spline(&ts, &vs, 1.0 - 1e-9) - spline(&ts, &vs, 1.0 + 1e-9)).abs() < 1e-6);
    }

    #[test]
    fn the_sequence_reads_and_hangs_together() {
        let c = Cine::load("cines/fly_to_planet.txt").unwrap();
        assert_eq!(c.stages.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(), ["fly", "swallow", "hobby", "space"]);
        assert!(c.stages.windows(2).all(|w| w[0].1 < w[1].1) && c.stages[3].1 < c.end);
        assert_eq!(c.actors.len(), 3);
        // every catch is of an actor that exists, at a second both hunter and prey have keys round
        for a in &c.actors {
            if let Some((prey, t)) = a.catch {
                assert!(prey < c.actors.len());
                assert!(a.keys[0].t < t && t < a.keys[a.keys.len() - 1].t, "{}", a.name);
                assert!(c.actors[prey].keys[0].t < t, "{}", a.name);
            }
        }
        // the camera's keys are in order and start at the start
        assert!(c.cams[0].t == 0.0 && c.cams.windows(2).all(|w| w[0].t < w[1].t));
        assert!(c.stage_at(0.0) == 0 && c.stage_at(100.0) == 2 && c.stage_at(173.0) == 3);
    }

    #[test]
    fn attitudes_face_where_asked() {
        let pos = globe::tiles::dir_from_lat_lon(-37.0, 145.9) * R_EARTH;
        let up = pos.normalize();
        let east = DVec3::Z.cross(up).normalize();
        let m = DMat3::from_quat(attitude(pos, 90.0, 0.0, 0.0));
        assert!((-m.z_axis - east).length() < 1e-9, "heading 90 looks east");
        assert!((m.y_axis - up).length() < 1e-9);
        let m = DMat3::from_quat(attitude(pos, 0.0, -90.0, 0.0));
        assert!((-m.z_axis + up).length() < 1e-9, "pitch -90 looks down");
    }
}
