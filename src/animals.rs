//! The animals of a cinematic (cine.rs): an Australian bush fly (Musca vetustissima), a welcome
//! swallow (Hirundo neoxena) and an Australian hobby (Falco longipennis), at their own sizes.
//!
//! Each is real geometry in the ray-traced world, built here in parts that move against one
//! another (`meshes`): a fly's head, six jointed legs and two wings; a bird's head, lower bill,
//! three sections of each wing with their feathers (arm, forearm, hand), two halves of its tail
//! and its legs. `pose` places the parts for how the animal is moving (`Motion`, from its path):
//! heading and climb from its velocity, bank from how hard it turns, wing beat from the work
//! the path asks of it (`flap`), tail spread, bill and feet from what it is doing. Colours and
//! feather structure are drawn in shaders/animals.glsl from each triangle's surface and uv.
//!
//! Sizes and kinematics, and where they are from (docs/cinematic.md has the references):
//! - bush fly: body 6.5 mm, wing 5.5 mm; wing beat ~190 Hz (drawn as the blur it is at 60
//!   frames a second); flight in straight stretches between saccades, turns of tens of degrees
//!   in a few hundredths of a second, about ten a second, the head turning later and faster
//!   than the body and held level against its roll (Schilstra & van Hateren 1999).
//! - welcome swallow: 15 cm, wingspan 29 cm, forked tail; wing beat 7-9 Hz with the wing
//!   drawn in on the upstroke and pauses in the beat (flap-gliding) at cruising speed (Park,
//!   Rosén & Hedenström 2001, the barn swallow).
//! - Australian hobby: 32 cm, wingspan 80 cm, long pointed wings; flapping ~5.5 Hz, glides and
//!   soars between, stoops with the wings drawn in, takes birds in the air with its feet.

use crate::asset::MeshData;
use crate::globe::micro::{sphere, tube, Build, Rng};
use glam::{Affine3A, DMat3, DQuat, DVec3, Mat3, Vec3};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Fly,
    Swallow,
    Hobby,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Fly, Kind::Swallow, Kind::Hobby];
    pub fn named(s: &str) -> Option<Kind> {
        Some(match s {
            "fly" => Kind::Fly,
            "swallow" => Kind::Swallow,
            "hobby" => Kind::Hobby,
            _ => return None,
        })
    }
    pub fn index(self) -> usize {
        self as usize
    }
    /// Meshes of this kind (parts), and where they start among all animal meshes.
    pub fn parts(self) -> usize {
        if self == Kind::Fly { FLY_PARTS } else { BIRD_PARTS }
    }
    pub fn first(self) -> usize {
        Kind::ALL[..self.index()].iter().map(|k| k.parts()).sum()
    }
}

const FLY_PARTS: usize = 16;
const BIRD_PARTS: usize = 13;

/// A bird's eye as the picture has it (cine.rs Optic, optics.glsl): how far from the gaze the
/// picture's side edge looks (degrees), and how much finer the retina samples at the gaze than
/// there. The swallow: a wide field with a narrow blind sector behind (prey as well as hunter);
/// the hobby: a narrower field and a steeper retina (docs/cinematic.md).
pub const SWALLOW_FIELD: f32 = 125.0;
pub const SWALLOW_RATIO: f32 = 2.5;
pub const HOBBY_FIELD: f32 = 100.0;
pub const HOBBY_RATIO: f32 = 4.0;

/// Surfaces (the material byte's upper six bits; shaders/animals.glsl).
pub const CHITIN: u8 = 0;
pub const FLY_EYE: u8 = 1;
pub const MEMBRANE: u8 = 2;
pub const BRISTLE: u8 = 3;
pub const ABDOMEN: u8 = 4;
pub const MOUTHPART: u8 = 5;
pub const PLUMAGE: u8 = 8;
pub const HEAD_PLUMAGE: u8 = 9;
pub const REMEX: u8 = 10;
pub const COVERT: u8 = 11;
pub const RECTRIX: u8 = 12;
pub const BILL: u8 = 13;
pub const EYE: u8 = 14;
pub const LEG: u8 = 15;
pub const CLAW: u8 = 16;
pub const CERE: u8 = 17;
pub const GAPE: u8 = 18;
fn mat(thin: bool, surface: u8) -> u8 {
    thin as u8 | surface << 2
}

/// Part flags (Pose::parts).
pub const PART_HEAD: u32 = 1;

/// How an actor is moving at an instant (cine.rs works it out from its path).
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub kind: Kind,
    pub t: f64,
    /// Earth axes (m, m/s, m/s^2)
    pub pos: DVec3,
    pub vel: DVec3,
    pub acc: DVec3,
    /// 1 sitting on the ground .. 0 flying
    pub sit: f64,
    /// sitting: which way it faces (degrees east of north)
    pub yaw: f64,
    /// wing beats flown so far, and how hard it is beating now (0 gliding .. 1)
    pub cycles: f64,
    pub power: f32,
    /// 0..1 striking: bill open, feet forward
    pub strike: f64,
    /// 1: it has been caught and is carried
    pub held: f64,
    /// what its head turns to, and how far (0..1)
    pub look: Option<(DVec3, f64)>,
    /// a fly's saccade in progress (`saccade`): the heading it turns from, the one it turns
    /// to, and how far through the turn it is (0..1)
    pub turn: Option<(f64, f64, f64)>,
}

/// An actor placed: its body and head (axes x right, y up, z back, in Earth axes), its eye and
/// its grip (bill tip or feet), and each part's place in the body's frame.
pub struct Pose {
    pub pos: DVec3,
    pub body: DQuat,
    pub head: DQuat,
    pub eye: DVec3,
    pub grip: DVec3,
    /// (part, its place in the body's frame, flags, how much of it shows 0..1)
    pub parts: Vec<(usize, Affine3A, u32, f32)>,
}

/// How far an animal's centre stands over the ground when it sits (m).
pub fn stance(kind: Kind) -> f64 {
    match kind {
        Kind::Fly => 0.0025,
        Kind::Swallow => 0.03,
        Kind::Hobby => 0.09,
    }
}

/// The wing beat's state between steps of `flap`.
#[derive(Clone, Copy, Default)]
pub struct Flap {
    pub power: f32,
    /// seconds left of this bout of beating (> 0) or of this pause (< 0)
    bout: f32,
    n: u32,
}

fn hash01(n: u32) -> f32 {
    let mut x = n.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    (x >> 8) as f32 / (1u32 << 24) as f32
}

/// One step of an animal's wing beat for how it is moving: the beat's frequency now (Hz; 0 in
/// a glide). `state.power` follows what the flight asks: climbing and speeding up are beaten
/// for; level flight at speed is beaten in bouts with pauses; a descent is glided.
pub fn flap(kind: Kind, m: &Motion, state: &mut Flap, dt: f32) -> f32 {
    let up = m.pos.normalize();
    let speed = m.vel.length() as f32;
    let climb = m.vel.dot(up) as f32;
    let push = if speed > 0.1 { (m.acc.dot(m.vel) / m.vel.length()) as f32 } else { 0.0 };
    let (hz, want) = match kind {
        Kind::Fly => (190.0, if m.sit > 0.5 || m.held > 0.5 { 0.0 } else { 1.0 }),
        Kind::Swallow | Kind::Hobby => {
            let (hz, cruise, bout, pause) = if kind == Kind::Swallow { (8.0, 9.0, 0.55, 0.3) } else { (5.5, 12.0, 0.9, 0.9) };
            // the work asked: holding height at less than cruising speed, climbing, speeding up
            let need = 0.45 + 0.5 * (1.0 - speed / cruise).clamp(-1.0, 1.0) + climb / 3.0 + push / 6.0;
            // (a bout of beating counts down to nothing, a pause up to it; one follows the other)
            if state.bout.abs() <= dt {
                state.n += 1;
                let r = hash01(state.n * 2 + kind as u32);
                state.bout = if state.n % 2 == 0 { bout * (0.6 + 0.9 * r) } else { -pause * (0.5 + r) };
            } else {
                state.bout -= dt * state.bout.signum();
            }
            let beating = need > 0.95 || (need > 0.25 && state.bout > 0.0);
            (hz * (0.85 + 0.2 * need.clamp(0.0, 1.5)), if m.sit > 0.5 || m.held > 0.5 || !beating { 0.0 } else { need.clamp(0.55, 1.0) })
        }
    };
    let rate = if kind == Kind::Fly { 60.0 } else { 14.0 };
    state.power += (want - state.power) * (1.0 - (-rate * dt).exp());
    if state.power > 0.04 { hz } else { 0.0 }
}

/// A fly's saccades: the turn in progress at `t` is from the heading it had at the first
/// second returned to the one it has at the second, and is this far through (0..1). About ten
/// a second, each over in three hundredths.
pub fn saccade(t: f64) -> (f64, f64, f64) {
    let slot = 0.105;
    let k = (t / slot).floor();
    let start = |k: f64| k * slot + 0.03 * hash01(k as i64 as u32 ^ 0x51) as f64;
    let (k0, k1) = if t >= start(k) { (k - 1.0, k) } else { (k - 2.0, k - 1.0) };
    (start(k0), start(k1), ((t - start(k1)) / 0.03).clamp(0.0, 1.0))
}

// ---------------------------------------------------------------- building

fn frame(x: Vec3, up: Vec3) -> Mat3 {
    let x = x.normalize();
    let y = (up - x * up.dot(x)).normalize_or(Vec3::Y);
    Mat3::from_cols(x, y, x.cross(y))
}

/// An ellipsoid. uv: x how far round from its back (0) to its belly (1), y along it front to back.
fn ball(b: &mut Build, s: &(Vec<Vec3>, Vec<[u32; 3]>), centre: Vec3, radii: Vec3, m: u8) {
    let first = (b.m.positions.len() / 3) as u32;
    for v in &s.0 {
        b.vert(centre + *v * radii, [v.x.atan2(v.y).abs() / PI, 0.5 + 0.5 * v.z]);
    }
    for t in &s.1 {
        b.tri(first + t[0], first + t[1], first + t[2], m);
    }
}

/// A body lofted through sections (z, half width, half height, centre's y), closed at its ends.
fn loft(b: &mut Build, sections: &[[f32; 4]], m: u8) {
    const N: usize = 20;
    let first = (b.m.positions.len() / 3) as u32;
    let (z0, z1) = (sections[0][0], sections[sections.len() - 1][0]);
    for s in sections {
        for k in 0..N {
            let a = k as f32 / N as f32 * TAU;
            b.vert(Vec3::new(s[1] * a.sin(), s[3] + s[2] * a.cos(), s[0]), [a.min(TAU - a) / PI, (s[0] - z0) / (z1 - z0)]);
        }
    }
    let n = N as u32;
    for j in 0..sections.len() as u32 - 1 {
        for k in 0..n {
            let (a, c) = (first + j * n + k, first + j * n + (k + 1) % n);
            b.tri(a, a + n, c, m);
            b.tri(c, a + n, c + n, m);
        }
    }
    for (j, s) in [(0u32, sections[0]), (sections.len() as u32 - 1, sections[sections.len() - 1])] {
        let c = b.vert(Vec3::new(0.0, s[3], s[0]), [0.5, if j == 0 { 0.0 } else { 1.0 }]);
        for k in 0..n {
            b.tri(c, first + j * n + k, first + j * n + (k + 1) % n, m);
        }
    }
}

/// A feather lying in the plane of x and z: from `root` along `dir`, its narrow vane to the
/// side `lead` (-1 or 1 of dir x up). uv: x across (0 the leading edge, 0.5 the shaft, 1 the
/// trailing edge) + 2 x its number, y along it.
#[allow(clippy::too_many_arguments)]
fn feather(b: &mut Build, root: Vec3, dir: Vec3, len: f32, width: f32, lead: f32, droop: f32, m: u8, rid: u32) {
    const SEG: usize = 7;
    let side = dir.cross(Vec3::Y).normalize() * lead;
    let first = (b.m.positions.len() / 3) as u32;
    for s in 0..=SEG {
        let t = s as f32 / SEG as f32;
        // (the calamus is bare, the vane fullest two thirds out, the tip rounded)
        let w = width * ((t * 5.0).min(1.0) * (1.0 - t.powf(3.5))).max(0.0).sqrt() * (0.75 + 0.25 * (PI * t).sin());
        let c = root + dir * (len * t) - Vec3::Y * (droop * len * t * t);
        b.vert(c + side * (0.36 * w) - Vec3::Y * (0.05 * w), [2.0 * rid as f32, t]);
        b.vert(c + Vec3::Y * (0.03 * w), [0.5 + 2.0 * rid as f32, t]);
        b.vert(c - side * (0.64 * w) - Vec3::Y * (0.08 * w), [1.0 + 2.0 * rid as f32, t]);
    }
    for s in 0..SEG as u32 {
        let k = first + 3 * s;
        for e in 0..2 {
            // (wound so that its stored normal is its upper side whichever way its vanes lie)
            if lead > 0.0 {
                b.tri(k + e, k + e + 3, k + e + 1, m);
                b.tri(k + e + 1, k + e + 3, k + e + 4, m);
            } else {
                b.tri(k + e, k + e + 1, k + e + 3, m);
                b.tri(k + e + 1, k + e + 4, k + e + 3, m);
            }
        }
    }
}

struct Bird {
    kind: Kind,
    /// bill base to tail base (m)
    len: f32,
    head: f32,
    hum: f32,
    fore: f32,
    hand: f32,
    /// primaries, innermost first; secondaries; tertials (lengths, m)
    prim: &'static [f32],
    sec: (usize, f32),
    tert: f32,
    /// a half tail's feathers, innermost first
    tail: &'static [f32],
    bill: Vec3,
    hooked: bool,
    tarsus: f32,
    toe: f32,
}

const SWALLOW: Bird = Bird {
    kind: Kind::Swallow,
    len: 0.085,
    head: 0.0105,
    hum: 0.020,
    fore: 0.026,
    hand: 0.017,
    prim: &[0.040, 0.044, 0.049, 0.055, 0.061, 0.068, 0.074, 0.080, 0.083],
    sec: (6, 0.038),
    tert: 0.032,
    tail: &[0.043, 0.044, 0.046, 0.049, 0.055, 0.077],
    bill: Vec3::new(0.0105, 0.0038, 0.0085),
    hooked: false,
    tarsus: 0.011,
    toe: 0.009,
};

const HOBBY: Bird = Bird {
    kind: Kind::Hobby,
    len: 0.19,
    head: 0.026,
    hum: 0.062,
    fore: 0.082,
    hand: 0.048,
    prim: &[0.100, 0.108, 0.120, 0.134, 0.148, 0.162, 0.176, 0.189, 0.194, 0.182],
    sec: (10, 0.098),
    tert: 0.088,
    tail: &[0.142, 0.142, 0.141, 0.140, 0.138, 0.134],
    bill: Vec3::new(0.013, 0.015, 0.021),
    hooked: true,
    tarsus: 0.036,
    toe: 0.028,
};

impl Bird {
    fn of(kind: Kind) -> &'static Bird {
        if kind == Kind::Swallow { &SWALLOW } else { &HOBBY }
    }
    // joints, in the body's frame
    fn shoulder(&self) -> Vec3 {
        Vec3::new(0.15, 0.07, -0.16) * self.len
    }
    fn neck(&self) -> Vec3 {
        Vec3::new(0.0, 0.05, -0.33) * self.len
    }
    fn tail_base(&self) -> Vec3 {
        Vec3::new(0.0, 0.0, 0.5) * self.len
    }
    fn hip(&self) -> Vec3 {
        Vec3::new(0.07, -0.11, 0.2) * self.len
    }
    // in the head's frame (its origin the neck)
    fn skull(&self) -> Vec3 {
        Vec3::new(0.0, 0.03 * self.len, -0.1 * self.len)
    }
    fn gape(&self) -> Vec3 {
        self.skull() + Vec3::new(0.0, -0.25 * self.head, -0.72 * self.head)
    }
    fn eye(&self) -> Vec3 {
        self.skull() + Vec3::new(0.0, 0.25 * self.head, -0.78 * self.head)
    }
    fn bill_tip(&self) -> Vec3 {
        self.gape() + Vec3::new(0.0, 0.0, -self.bill.z)
    }

    fn body(&self) -> MeshData {
        let mut b = Build::new(&format!("{:?} body", self.kind));
        let l = self.len;
        let s: Vec<[f32; 4]> = [[-0.36, 0.085, 0.085, 0.05], [-0.28, 0.125, 0.125, 0.035], [-0.15, 0.17, 0.165, 0.0], [0.05, 0.18, 0.17, -0.012], [0.25, 0.14, 0.13, -0.01], [0.42, 0.085, 0.07, 0.0], [0.53, 0.05, 0.028, 0.004]]
            .iter()
            .map(|v| [v[0] * l, v[1] * l, v[2] * l, v[3] * l])
            .collect();
        loft(&mut b, &s, mat(false, PLUMAGE));
        // the tail's coverts: short feathers over and under the tail's base
        for k in 0..7 {
            let a = (k as f32 - 3.0) * 0.16;
            let dir = Vec3::new(a.sin(), 0.0, a.cos());
            for (y, under) in [(0.02, 0u32), (-0.02, 1)] {
                feather(&mut b, Vec3::new(a.sin() * 0.03, y, 0.43) * l, dir, 0.2 * l, 0.07 * l, if k % 2 == 0 { 1.0 } else { -1.0 }, 0.1, mat(true, COVERT), 60 + k + 8 * under);
            }
        }
        b.finish()
    }

    fn head_mesh(&self) -> MeshData {
        let mut b = Build::new(&format!("{:?} head", self.kind));
        let (s2, s1) = (sphere(2), sphere(1));
        let r = self.head;
        let c = self.skull();
        ball(&mut b, &s2, c, Vec3::new(r, 0.95 * r, 1.12 * r), mat(false, HEAD_PLUMAGE));
        // the neck, into the body
        ball(&mut b, &s1, c * 0.45, Vec3::new(0.95 * r, 0.9 * r, 1.3 * r), mat(false, HEAD_PLUMAGE));
        // eyes: dark, on the sides and a little forward; a falcon's in a ring of bare skin
        for side in [-1.0f32, 1.0] {
            let e = c + Vec3::new(side * 0.74 * r, 0.14 * r, -0.42 * r);
            if self.hooked {
                ball(&mut b, &s1, e - Vec3::new(side * 0.07 * r, 0.0, 0.0), Vec3::splat(0.285 * r), mat(false, CERE));
            }
            ball(&mut b, &s2, e, Vec3::splat(0.26 * r), mat(false, EYE));
        }
        // the upper bill: a swallow's short, flat and wide at the gape; a falcon's deep and hooked
        let g = self.gape();
        let (bw, bh, bl) = (self.bill.x, self.bill.y, self.bill.z);
        let first = (b.m.positions.len() / 3) as u32;
        const N: usize = 8;
        const R: usize = 6;
        for j in 0..=N {
            let t = j as f32 / N as f32;
            let w = 0.5 * bw * (1.0 - t).powf(if self.hooked { 0.7 } else { 1.1 });
            let hgt = bh * (1.0 - t).powf(0.6) * if self.hooked { 0.62 } else { 0.55 };
            // (the hook: the culmen curves down past the tip of the lower bill)
            let drop = if self.hooked { bh * 0.75 * t.powi(3) } else { bh * 0.12 * t * t };
            for k in 0..=R {
                let a = k as f32 / R as f32 * PI - PI / 2.0;
                b.vert(g + Vec3::new(w * a.sin(), hgt * a.cos() - drop, -bl * t), [k as f32 / R as f32, t]);
            }
        }
        let row = R as u32 + 1;
        for j in 0..N as u32 {
            for k in 0..R as u32 {
                let a = first + j * row + k;
                // (a falcon's cere: the bare yellow skin at the bill's base)
                let m = if self.hooked && j < 2 { mat(false, CERE) } else { mat(false, BILL) };
                b.tri(a, a + 1, a + row, m);
                b.tri(a + 1, a + row + 1, a + row, m);
            }
        }
        // the roof of the mouth, seen when the bill opens
        let c0 = b.vert(g, [0.5, 0.0]);
        for j in 0..N as u32 {
            b.tri(c0, first + j * row, first + (j + 1) * row, mat(false, GAPE));
            b.tri(c0, first + (j + 1) * row + R as u32, first + j * row + R as u32, mat(false, GAPE));
        }
        b.finish()
    }

    /// The lower bill, in its own frame: its hinge at the origin, pointing -z.
    fn lower_bill(&self) -> MeshData {
        let mut b = Build::new(&format!("{:?} lower bill", self.kind));
        let (bw, bh, bl) = (self.bill.x, self.bill.y, self.bill.z * if self.hooked { 0.82 } else { 0.96 });
        let first = (b.m.positions.len() / 3) as u32;
        const N: usize = 6;
        const R: usize = 5;
        for j in 0..=N {
            let t = j as f32 / N as f32;
            let w = 0.5 * bw * (1.0 - t).powf(1.0) * 0.96;
            let hgt = bh * 0.34 * (1.0 - t).powf(0.7);
            for k in 0..=R {
                let a = k as f32 / R as f32 * PI - PI / 2.0;
                b.vert(Vec3::new(w * a.sin(), -hgt * a.cos(), -bl * t), [k as f32 / R as f32, t]);
            }
        }
        let row = R as u32 + 1;
        for j in 0..N as u32 {
            for k in 0..R as u32 {
                let a = first + j * row + k;
                b.tri(a, a + row, a + 1, mat(false, BILL));
                b.tri(a + 1, a + row, a + row + 1, mat(false, BILL));
            }
        }
        let c0 = b.vert(Vec3::ZERO, [0.5, 0.0]);
        for j in 0..N as u32 {
            b.tri(c0, first + (j + 1) * row, first + j * row, mat(false, GAPE));
            b.tri(c0, first + j * row + R as u32, first + (j + 1) * row + R as u32, mat(false, GAPE));
        }
        b.finish()
    }

    /// A section of the right wing in its own frame: its joint at the origin, its bone along
    /// +x, its feathers trailing to +z. `side` -1: the left wing's (mirrored).
    fn wing(&self, section: usize, side: f32) -> MeshData {
        let mut b = Build::new(&format!("{:?} wing {section} {side}", self.kind));
        let l = self.len;
        let chord = self.sec.1;
        let bone = [self.hum, self.fore, self.hand][section];
        // the arm itself, under its small feathers: a leading edge with some thickness
        let line: Vec<Vec3> = (0..=4).map(|k| Vec3::new(bone * k as f32 / 4.0, 0.0, 0.0)).collect();
        let thick = [0.05, 0.036, 0.024][section] * l;
        tube(&mut b, &line, |t| thick * (1.0 - 0.25 * t), 8, 50.0, mat(false, COVERT));
        let mut rid = 0u32;
        let mut put = |b: &mut Build, x: f32, angle: f32, len: f32, width: f32, y: f32, m: u8, droop: f32| {
            let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
            rid += 1;
            feather(b, Vec3::new(x, y, 0.0), dir, len, width, -1.0, droop, m, rid + 20 * section as u32);
        };
        let step = 0.00035 * (l / 0.085);
        match section {
            0 => {
                // tertials and scapulars: over the gap between wing and body
                for k in 0..5 {
                    let t = k as f32 / 4.0;
                    put(&mut b, bone * (0.15 + 0.8 * t), (100.0 - 12.0 * t).to_radians(), self.tert * (0.85 + 0.15 * t), self.tert * 0.42, step * k as f32, mat(true, REMEX), 0.06);
                }
                for k in 0..6 {
                    let t = k as f32 / 5.0;
                    put(&mut b, bone * (0.05 + 0.9 * t), (97.0 - 8.0 * t).to_radians(), chord * 0.5, chord * 0.3, 0.004 * l / 0.085 + step * k as f32, mat(true, COVERT), 0.12);
                }
            }
            1 => {
                let n = self.sec.0;
                for k in 0..n {
                    let t = k as f32 / (n - 1) as f32;
                    put(&mut b, bone * (0.04 + 0.96 * t), (93.0 - 6.0 * t).to_radians(), chord * (1.0 - 0.06 * t), chord * 0.34, step * k as f32, mat(true, REMEX), 0.05);
                }
                // two rows of coverts over their bases, above and below
                for (frac, y) in [(0.5, 0.004), (0.3, 0.007), (0.42, -0.004)] {
                    for k in 0..n + 2 {
                        let t = k as f32 / (n + 1) as f32;
                        put(&mut b, bone * t, (92.0 - 5.0 * t).to_radians(), chord * frac, chord * 0.26, y * l / 0.085 + step * k as f32 * y.signum(), mat(true, COVERT), 0.14);
                    }
                }
            }
            _ => {
                // primaries: a fan from the hand, the outermost along it
                let n = self.prim.len();
                for (k, len) in self.prim.iter().enumerate() {
                    let t = k as f32 / (n - 1) as f32;
                    // (the outer ones lie close together: a pointed wing)
                    let angle = (6.0 + 62.0 * (1.0 - t).powf(1.5)).to_radians();
                    put(&mut b, bone * (0.1 + 0.9 * t), angle, *len, self.prim[n - 1] * (0.17 - 0.06 * t), -step * k as f32, mat(true, REMEX), 0.04);
                }
                for (frac, y) in [(0.42, 0.004), (0.36, -0.004)] {
                    for k in 0..n {
                        let t = k as f32 / (n - 1) as f32;
                        put(&mut b, bone * (0.05 + 0.9 * t), (8.0 + 62.0 * (1.0 - t).powf(1.5)).to_radians(), self.prim[k] * frac, self.prim[n - 1] * 0.12, y * l / 0.085, mat(true, COVERT), 0.12);
                    }
                }
                // the alula, at the wrist
                put(&mut b, 0.0, 28f32.to_radians(), self.prim[0] * 0.42, self.prim[0] * 0.1, 0.005 * l / 0.085, mat(true, COVERT), 0.0);
            }
        }
        let mut m = b.finish();
        if side < 0.0 {
            mirror(&mut m);
        }
        m
    }

    /// The right half of the tail: its feathers from the origin towards +z, closed.
    fn tail_half(&self, side: f32) -> MeshData {
        let mut b = Build::new(&format!("{:?} tail {side}", self.kind));
        let n = self.tail.len();
        let step = 0.0003 * (self.len / 0.085);
        for (k, len) in self.tail.iter().enumerate() {
            let t = (k as f32 + 0.5) / n as f32;
            let a = (2.5 + 9.0 * t).to_radians();
            // (a swallow's outermost is a streamer: narrow beyond the others' tips)
            let width = if !self.hooked && k == n - 1 { 0.006 } else { self.len * 0.11 };
            feather(&mut b, Vec3::new(self.len * 0.012 * t, -step * k as f32, 0.0), Vec3::new(a.sin(), 0.0, a.cos()), *len, width, 1.0, 0.03, mat(true, RECTRIX), 90 + k as u32);
        }
        let mut m = b.finish();
        if side < 0.0 {
            mirror(&mut m);
        }
        m
    }

    /// A leg in its own frame: the hip at the origin, the leg hanging down -y, toes forward -z.
    fn leg(&self, side: f32) -> MeshData {
        let mut b = Build::new(&format!("{:?} leg {side}", self.kind));
        let (ta, toe) = (self.tarsus, self.toe);
        // the feathered thigh, then the bare tarsus
        ball(&mut b, &sphere(1), Vec3::new(0.0, -0.3 * ta, 0.0), Vec3::new(0.3, 0.55, 0.35) * ta, mat(false, PLUMAGE));
        let r = ta * if self.hooked { 0.075 } else { 0.05 };
        tube(&mut b, &[Vec3::new(0.0, -0.5 * ta, 0.0), Vec3::new(0.0, -1.1 * ta, 0.0), Vec3::new(0.0, -1.6 * ta, 0.0)], |_| r, 6, 0.0, mat(false, LEG));
        let foot = Vec3::new(0.0, -1.6 * ta, 0.0);
        for (yaw, len) in [(0.0f32, 1.0f32), (0.55, 0.85), (-0.55, 0.85), (PI, 0.75)] {
            let d = Vec3::new(yaw.sin(), 0.0, -yaw.cos());
            // toes curl down to the talon
            let line: Vec<Vec3> = (0..=4).map(|k| k as f32 / 4.0).map(|t| foot + d * (toe * len * t) - Vec3::Y * (toe * len * 0.35 * t * t)).collect();
            tube(&mut b, &line, |t| r * (0.8 - 0.3 * t), 5, 0.0, mat(false, LEG));
            let tip = line[4];
            let claw = toe * if self.hooked { 0.42 } else { 0.22 };
            let cl: Vec<Vec3> = (0..=3).map(|k| k as f32 / 3.0).map(|t| tip + d * (claw * 0.6 * t) - Vec3::Y * (claw * t * t)).collect();
            tube(&mut b, &cl, |t| r * 0.55 * (1.0 - 0.9 * t), 5, 0.0, mat(false, CLAW));
        }
        let mut m = b.finish();
        if side < 0.0 {
            mirror(&mut m);
        }
        m
    }

    fn meshes(&self) -> Vec<MeshData> {
        let mut v = vec![self.body(), self.head_mesh(), self.lower_bill()];
        for section in 0..3 {
            v.push(self.wing(section, 1.0));
            v.push(self.wing(section, -1.0));
        }
        v.extend([self.tail_half(1.0), self.tail_half(-1.0), self.leg(1.0), self.leg(-1.0)]);
        v
    }
}

fn mirror(m: &mut MeshData) {
    for p in m.positions.chunks_exact_mut(3) {
        p[0] = -p[0];
    }
    for n in m.normals.chunks_exact_mut(3) {
        n[0] = -n[0];
    }
    for t in m.indices.chunks_exact_mut(3) {
        t.swap(1, 2);
    }
}

// ---- the fly (millimetres in the builders, scaled to metres at the end)
const MM: f32 = 0.001;
const FLY_NECK: Vec3 = Vec3::new(0.0, 0.1, -1.3);
const FLY_WING: Vec3 = Vec3::new(0.95, 0.72, -0.4);
const FLY_COXA: [Vec3; 3] = [Vec3::new(0.45, -0.85, -0.75), Vec3::new(0.62, -0.9, -0.1), Vec3::new(0.5, -0.85, 0.55)];
const FLY_FEMUR: [f32; 3] = [1.6, 1.9, 2.1];
const FLY_TIBIA: [f32; 3] = [1.6, 1.8, 2.1];
const FLY_TARSUS: [f32; 3] = [1.5, 1.6, 1.9];

fn scale(mut m: MeshData, s: f32) -> MeshData {
    for p in m.positions.iter_mut() {
        *p *= s;
    }
    m
}

fn bristles(b: &mut Build, rng: &mut Rng, n: usize, at: impl Fn(&mut Rng) -> (Vec3, Vec3), len: (f32, f32)) {
    for _ in 0..n {
        let (p, out) = at(rng);
        let l = rng.r(len.0, len.1);
        let lean = (out + Vec3::new(0.0, 0.1, 0.5)).normalize();
        let line = [p, p + out * (0.5 * l) + lean * (0.1 * l), p + out * (0.6 * l) + lean * (0.5 * l)];
        tube(b, &line, |t| 0.012 * (1.0 - 0.9 * t), 3, 0.0, mat(false, BRISTLE));
    }
}

fn fly_body() -> MeshData {
    let mut b = Build::new("fly body");
    let (s2, s1) = (sphere(2), sphere(1));
    let mut rng = Rng(0xF17);
    // thorax, scutellum, abdomen
    ball(&mut b, &s2, Vec3::ZERO, Vec3::new(1.15, 1.05, 1.35), mat(false, CHITIN));
    ball(&mut b, &s1, Vec3::new(0.0, 0.55, 1.2), Vec3::new(0.6, 0.35, 0.45), mat(false, CHITIN));
    ball(&mut b, &s2, Vec3::new(0.0, -0.18, 2.55), Vec3::new(1.25, 1.0, 1.75), mat(false, ABDOMEN));
    // halteres: the knobbed stalks behind the wings
    for side in [-1.0f32, 1.0] {
        let root = Vec3::new(side * 0.85, 0.35, 0.85);
        let tip = root + Vec3::new(side * 0.5, 0.1, 0.35);
        tube(&mut b, &[root, (root + tip) * 0.5, tip], |_| 0.03, 4, 0.0, mat(false, MOUTHPART));
        ball(&mut b, &s1, tip, Vec3::splat(0.09), mat(false, MOUTHPART));
    }
    // the bristles of its back and its abdomen
    bristles(
        &mut b,
        &mut rng,
        70,
        |r| {
            let (a, z) = (r.r(-1.2, 1.2), r.r(-0.9, 1.0));
            let n = Vec3::new(a.sin() * (1.0 - z * z * 0.5).max(0.1).sqrt(), a.cos() * (1.0 - z * z * 0.5).max(0.1).sqrt(), z * 0.7).normalize();
            (n * Vec3::new(1.15, 1.05, 1.35), n)
        },
        (0.3, 0.75),
    );
    bristles(
        &mut b,
        &mut rng,
        60,
        |r| {
            let (a, z) = (r.r(-1.6, 1.6), r.r(-0.6, 1.0));
            let n = Vec3::new(a.sin() * (1.0 - z * z * 0.6).max(0.1).sqrt(), a.cos() * (1.0 - z * z * 0.6).max(0.1).sqrt(), z * 0.75).normalize();
            (Vec3::new(0.0, -0.18, 2.55) + n * Vec3::new(1.25, 1.0, 1.75), n)
        },
        (0.25, 0.6),
    );
    scale(b.finish(), MM)
}

/// The head, in its own frame: its neck at the origin, facing -z.
fn fly_head() -> MeshData {
    let mut b = Build::new("fly head");
    let (s3, s2, s1) = (sphere(3), sphere(2), sphere(1));
    ball(&mut b, &s2, Vec3::new(0.0, 0.0, -0.5), Vec3::new(0.95, 0.85, 0.55), mat(false, CHITIN));
    for side in [-1.0f32, 1.0] {
        // the eyes: most of the head, bulging to the sides
        ball(&mut b, &s3, Vec3::new(side * 0.62, 0.08, -0.6), Vec3::new(0.56, 0.74, 0.6), mat(false, FLY_EYE));
        // antennae, between them
        let root = Vec3::new(side * 0.13, 0.1, -1.02);
        tube(&mut b, &[root, root + Vec3::new(side * 0.02, -0.2, -0.12), root + Vec3::new(side * 0.03, -0.42, -0.1)], |t| 0.06 * (1.0 - 0.3 * t), 5, 0.0, mat(false, MOUTHPART));
        tube(&mut b, &[root + Vec3::new(side * 0.03, -0.25, -0.12), root + Vec3::new(side * 0.25, -0.2, -0.35)], |t| 0.012 * (1.0 - 0.8 * t), 3, 0.0, mat(false, BRISTLE));
    }
    // the proboscis, folded down under the head, its pad at the end
    let line = [Vec3::new(0.0, -0.55, -0.7), Vec3::new(0.0, -0.95, -0.85), Vec3::new(0.0, -1.3, -0.7)];
    tube(&mut b, &line, |t| 0.16 * (1.0 - 0.3 * t), 6, 0.0, mat(false, MOUTHPART));
    ball(&mut b, &s1, Vec3::new(0.0, -1.38, -0.68), Vec3::new(0.28, 0.12, 0.3), mat(false, MOUTHPART));
    let mut rng = Rng(0xF18);
    bristles(
        &mut b,
        &mut rng,
        24,
        |r| {
            let a = r.r(-0.5, 0.5);
            (Vec3::new(a * 0.5, r.r(0.2, 0.8), -0.75 + r.r(0.0, 0.5)), Vec3::new(a, 1.0, -0.2).normalize())
        },
        (0.25, 0.5),
    );
    scale(b.finish(), MM)
}

/// A wing in its own frame: its hinge at the origin, its length along +x, its leading edge -z.
fn fly_wing(side: f32) -> MeshData {
    let mut b = Build::new("fly wing");
    const NX: usize = 14;
    const NZ: usize = 6;
    let (len, chord) = (5.6, 2.3);
    let first = (b.m.positions.len() / 3) as u32;
    for i in 0..=NX {
        let t = i as f32 / NX as f32;
        // the outline: narrow at the hinge, widest past the middle, a round tip
        let w = chord * (0.25 + 0.75 * (t * 2.2).min(1.0)) * (1.0 - t.powf(5.0)).max(0.0).sqrt();
        for k in 0..=NZ {
            let c = k as f32 / NZ as f32;
            // (the leading edge is nearly straight; the membrane is corrugated along its veins)
            let z = -0.18 * w + c * w;
            let y = 0.03 * (c * 9.0).sin() * (1.0 - t);
            b.vert(Vec3::new(len * t, y, z), [c, t]);
        }
    }
    let row = NZ as u32 + 1;
    for i in 0..NX as u32 {
        for k in 0..NZ as u32 {
            let a = first + i * row + k;
            b.tri(a, a + row, a + 1, mat(true, MEMBRANE));
            b.tri(a + 1, a + row, a + row + 1, mat(true, MEMBRANE));
        }
    }
    let mut m = scale(b.finish(), MM);
    if side < 0.0 {
        mirror(&mut m);
    }
    m
}

/// A leg's femur (segment 0) or its tibia and tarsus (1), in its own frame: from the origin
/// along +x; the tarsus bends towards +y (to lie on the ground under a standing fly).
fn fly_leg(pair: usize, segment: usize) -> MeshData {
    let mut b = Build::new("fly leg");
    let mut rng = Rng(0xF20 + pair as u64 * 2 + segment as u64);
    if segment == 0 {
        let l = FLY_FEMUR[pair];
        tube(&mut b, &[Vec3::ZERO, Vec3::new(0.5 * l, 0.03, 0.0), Vec3::new(l, 0.0, 0.0)], |t| 0.13 * (1.0 - 0.35 * (2.0 * t - 1.0).abs()), 6, 0.0, mat(false, BRISTLE));
        bristles(&mut b, &mut rng, 10, |r| (Vec3::new(r.r(0.2, 1.0) * l, 0.0, 0.0), Vec3::new(0.0, r.r(-1.0, 1.0), r.r(-1.0, 1.0)).normalize()), (0.15, 0.3));
    } else {
        let (ti, ta) = (FLY_TIBIA[pair], FLY_TARSUS[pair]);
        tube(&mut b, &[Vec3::ZERO, Vec3::new(ti, 0.0, 0.0)], |t| 0.08 * (1.0 - 0.3 * t), 5, 0.0, mat(false, BRISTLE));
        let bend = 64f32.to_radians();
        let d = Vec3::new(bend.cos(), bend.sin(), 0.0);
        let knee = Vec3::new(ti, 0.0, 0.0);
        // five joints of tarsus, then the claws and their pads
        let line: Vec<Vec3> = (0..=5).map(|k| knee + d * (ta * k as f32 / 5.0)).collect();
        tube(&mut b, &line, |t| 0.045 * (1.0 - 0.25 * t), 5, 0.0, mat(false, BRISTLE));
        let tip = knee + d * ta;
        for s in [-1.0f32, 1.0] {
            tube(&mut b, &[tip, tip + d * 0.12 + Vec3::new(0.0, 0.0, 0.08 * s), tip + d * 0.2 + Vec3::new(-0.05, -0.05, 0.1 * s)], |t| 0.02 * (1.0 - 0.8 * t), 3, 0.0, mat(false, BRISTLE));
            ball(&mut b, &sphere(0), tip + d * 0.08 + Vec3::new(0.0, 0.0, 0.05 * s), Vec3::new(0.06, 0.03, 0.05), mat(false, MOUTHPART));
        }
        bristles(&mut b, &mut rng, 8, |r| (Vec3::new(r.r(0.1, 1.0) * ti, 0.0, 0.0), Vec3::new(0.0, r.r(-1.0, 1.0), r.r(-1.0, 1.0)).normalize()), (0.12, 0.25));
    }
    scale(b.finish(), MM)
}

/// Every animal's meshes: the fly's, the swallow's, the hobby's (Kind::first, Kind::parts).
pub fn meshes() -> Vec<MeshData> {
    let mut v = vec![fly_body(), fly_head()];
    for pair in 0..3 {
        // (right and left legs are the same meshes, placed mirrored)
        for _side in 0..2 {
            v.push(fly_leg(pair, 0));
            v.push(fly_leg(pair, 1));
        }
    }
    v.extend([fly_wing(1.0), fly_wing(-1.0)]);
    assert_eq!(v.len(), FLY_PARTS);
    for bird in [&SWALLOW, &HOBBY] {
        let m = bird.meshes();
        assert_eq!(m.len(), BIRD_PARTS);
        v.extend(m);
    }
    v
}

// ---------------------------------------------------------------- posing

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// East, north and up at a place.
fn enu(pos: DVec3) -> (DVec3, DVec3, DVec3) {
    let up = pos.normalize();
    let east = DVec3::Z.cross(up).normalize_or(DVec3::X);
    (east, up.cross(east), up)
}

/// A place's heading (degrees east of north) and climb angle of a velocity.
pub fn course(pos: DVec3, vel: DVec3) -> (f64, f64) {
    let (e, n, u) = enu(pos);
    let (ve, vn, vu) = (vel.dot(e), vel.dot(n), vel.dot(u));
    (ve.atan2(vn).to_degrees(), vu.atan2((ve * ve + vn * vn).sqrt()).to_degrees())
}

/// The turn of the left side's part for the right side's: mirrored in the body's middle.
fn mirrored(a: Affine3A) -> Affine3A {
    let m = Affine3A::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    m * a * m
}

pub fn pose(m: &Motion) -> Pose {
    let (east, north, up) = enu(m.pos);
    let speed = m.vel.length();
    let (mut heading, climb) = if speed > 0.02 { course(m.pos, m.vel) } else { (m.yaw, 0.0) };
    let fly = 1.0 - m.sit;
    // sitting, it faces as it was put
    if m.sit > 0.0 {
        let d = (m.yaw - heading + 540.0).rem_euclid(360.0) - 180.0;
        heading += d * m.sit;
    }
    // bank: what the turn asks (the sideways part of its acceleration against gravity)
    let fwd_h = north * heading.to_radians().cos() + east * heading.to_radians().sin();
    let right_h = fwd_h.cross(up);
    let bank = (m.acc.dot(right_h)).atan2(9.81 + m.acc.dot(up).max(-6.0)).to_degrees().clamp(-80.0, 80.0) * fly * (1.0 - m.held);
    match m.kind {
        Kind::Fly => {
            // A fly does not turn smoothly: it holds a heading, then turns to the next in three
            // hundredths of a second, rolling into the turn; its head turns later and faster
            // than its body, so its eyes look steadily one way and then steadily another.
            let (mut body_h, mut head_h, mut roll) = (heading, heading, bank * 0.7);
            if let Some((ha, hb, s)) = m.turn {
                let d = (hb - ha + 540.0).rem_euclid(360.0) - 180.0;
                let ease = |x: f64| {
                    let x = x.clamp(0.0, 1.0);
                    x * x * (3.0 - 2.0 * x)
                };
                body_h = ha + d * ease(s);
                head_h = ha + d * ease((s - 0.3) / 0.5);
                roll += (d * 0.5).clamp(-40.0, 40.0) * (std::f64::consts::PI * s).sin();
            } else if m.sit > 0.5 {
                // sitting, it looks about: its head to a new side every half second or so
                let slot = (m.t / 0.55).floor();
                let side = |k: f64| (hash01(k as i64 as u32 ^ 0x77) as f64 - 0.5) * 70.0;
                let s = ((m.t - slot * 0.55) / 0.04).clamp(0.0, 1.0);
                head_h = heading + side(slot - 1.0) + (side(slot) - side(slot - 1.0)) * s;
            }
            pose_fly(m, body_h, head_h, climb, roll, speed)
        }
        _ => pose_bird(Bird::of(m.kind), m, heading, climb, bank, speed, up),
    }
}

fn pose_bird(sp: &Bird, m: &Motion, heading: f64, climb: f64, bank: f64, speed: f64, up: DVec3) -> Pose {
    let fly = (1.0 - m.sit) as f32;
    let held = m.held as f32;
    let power = m.power * (1.0 - held);
    // the body: along its course, nose up a little more the slower it flies
    let cruise = if sp.hooked { 12.0 } else { 9.0 };
    let aoa = 3.0 + 9.0 * (1.0 - speed / cruise).clamp(0.0, 1.0);
    let pitch = climb * 0.9 + aoa * fly as f64 - 60.0 * held as f64;
    let body = crate::cine::attitude(m.pos, heading, pitch, bank);
    // the head: level whatever the body's bank, and turned to what it watches
    let (mut hy, mut hp) = (0.0f64, climb * 0.4);
    if let Some((target, w)) = m.look {
        let (ty, tp) = course(m.pos, target - m.pos);
        let dy = ((ty - heading + 540.0).rem_euclid(360.0) - 180.0).clamp(-85.0, 85.0);
        hy = dy * w;
        hp += (tp.clamp(-50.0, 50.0) - hp) * w;
    }
    let head = crate::cine::attitude(m.pos, heading + hy, hp, bank * 0.15 * (1.0 - fly as f64) + bank * 0.08);
    let rel_head = (body.inverse() * head).as_quat();

    // the wings
    let w = (m.cycles.fract() as f32) * TAU;
    let stoop = smooth(((-m.vel.dot(up)) as f32 - 7.0) / 9.0) * fly;
    let up_stroke = (-w.sin()).max(0.0);
    let amp = if sp.hooked { 0.62 } else { 0.85 };
    // (a glide: wings a little raised and drawn back; a stoop: drawn in; carried or sitting: folded)
    let glide_fold = if sp.hooked { 0.12 } else { 0.2 };
    let rest_fold = lerp(glide_fold, 0.95, (1.0 - fly).max(held));
    let fold = lerp(rest_fold.max(stoop * 0.75), 0.05 + 0.4 * up_stroke, power).clamp(0.0, 1.0);
    let dihedral = lerp(lerp(0.12, -0.1, (1.0 - fly).max(held)), 0.1 + amp * w.cos(), power);
    let twist = power * (-0.14 * w.sin().max(0.0) + 0.4 * up_stroke) + stoop * 0.05;
    let (th, tf, tp) = (lerp(22.0, 78.0, fold).to_radians(), lerp(-16.0, -105.0, fold).to_radians(), lerp(22.0, 82.0, fold).to_radians());
    let sh = Affine3A::from_translation(sp.shoulder()) * Affine3A::from_rotation_z(dihedral) * Affine3A::from_rotation_x(twist);
    let arm = sh * Affine3A::from_rotation_y(-th);
    let elbow = arm.transform_point3(Vec3::new(sp.hum, 0.0, 0.0));
    let forearm = Affine3A::from_translation(elbow) * Affine3A::from_mat3(sh.matrix3.into()) * Affine3A::from_rotation_y(-tf);
    let wrist = forearm.transform_point3(Vec3::new(sp.fore, 0.0, 0.0));
    // (the hand turns a little more on the upstroke: the wing tip trails)
    let hand = Affine3A::from_translation(wrist) * Affine3A::from_mat3(sh.matrix3.into()) * Affine3A::from_rotation_x(0.25 * up_stroke * power) * Affine3A::from_rotation_y(-tp);

    // tail: spread in a turn, slow, and at the strike
    let spread = (0.06 + 0.45 * (bank.abs() as f32 / 60.0).min(1.0) + 0.35 * (1.0 - (speed / cruise) as f32).clamp(0.0, 1.0) * fly + 0.4 * m.strike as f32).min(1.0) * (1.0 - held);
    let tail = Affine3A::from_translation(sp.tail_base()) * Affine3A::from_rotation_x(-0.06 - 0.25 * m.strike as f32 * fly) * Affine3A::from_rotation_y(spread * 0.5);

    // legs: tucked back under the tail in flight; a falcon's thrown forward to strike
    let reach = if sp.hooked { m.strike as f32 } else { 0.0 };
    let leg_angle = lerp(lerp(0.0, 1.75, fly), -0.55, reach);
    let leg = Affine3A::from_translation(sp.hip()) * Affine3A::from_rotation_x(leg_angle);

    // the bill opens for the catch
    let gape = if sp.hooked { 0.12 } else { 0.62 } * m.strike as f32;
    let head_at = Affine3A::from_rotation_translation(rel_head, sp.neck());
    let lower = head_at * Affine3A::from_translation(sp.gape()) * Affine3A::from_rotation_x(-gape);

    let parts = vec![
        (0, Affine3A::IDENTITY, 0, 1.0),
        (1, head_at, PART_HEAD, 1.0),
        (2, lower, PART_HEAD, 1.0),
        (3, arm, 0, 1.0),
        (4, mirrored(arm), 0, 1.0),
        (5, forearm, 0, 1.0),
        (6, mirrored(forearm), 0, 1.0),
        (7, hand, 0, 1.0),
        (8, mirrored(hand), 0, 1.0),
        (9, tail, 0, 1.0),
        (10, mirrored(tail), 0, 1.0),
        (11, leg, 0, 1.0),
        (12, mirrored(leg), 0, 1.0),
    ];
    let at = |p: Vec3| m.pos + body * p.as_dvec3();
    let head_pt = |p: Vec3| at(head_at.transform_point3(p));
    // what it holds: a swallow in its bill; a falcon in its feet, thrown forward
    let grip = if sp.hooked { at(leg.transform_point3(Vec3::new(-sp.hip().x, -1.75 * sp.tarsus, -0.4 * sp.toe))) } else { head_pt(sp.bill_tip() * 0.5 + sp.gape() * 0.5) };
    Pose { pos: m.pos, body, head, eye: head_pt(sp.eye()), grip, parts }
}

fn pose_fly(m: &Motion, heading: f64, head_heading: f64, climb: f64, roll: f64, speed: f64) -> Pose {
    let fly = (1.0 - m.sit) as f32;
    let held = m.held as f32;
    // in the air the body hangs nose up, less the faster it flies
    let pitch = fly as f64 * (38.0 - 26.0 * (speed / 2.0).min(1.0) + 0.3 * climb) * (1.0 - m.held);
    let body = crate::cine::attitude(m.pos, heading, pitch, roll);
    // the head: level against the body's roll, level against most of its pitch
    let head = crate::cine::attitude(m.pos, head_heading, pitch * 0.25, 0.0);
    let rel_head = (body.inverse() * head).as_quat();
    let head_at = Affine3A::from_rotation_translation(rel_head, FLY_NECK * MM);
    let mut parts = vec![(0, Affine3A::IDENTITY, 0, 1.0), (1, head_at, PART_HEAD, 1.0)];

    // legs: standing; in flight drawn up, the hind pair trailing; now and then, sitting, it
    // rubs its front feet together
    let groom = smooth(1.0 - (((m.t.rem_euclid(9.0)) as f32 - 4.2).abs() - 0.9).max(0.0) / 0.4) * m.sit as f32;
    let rub = (m.t as f32 * 8.0 * TAU).sin() * groom;
    for pair in 0..3 {
        let stand_f = [Vec3::new(0.72, 0.18, -0.67), Vec3::new(0.98, 0.22, 0.05), Vec3::new(0.7, 0.16, 0.7)][pair];
        let stand_t = [Vec3::new(0.38, -0.9, -0.2), Vec3::new(0.42, -0.9, 0.02), Vec3::new(0.36, -0.9, 0.24)][pair];
        // (in the air the front pair is folded under the head, clear of the eyes)
        let air_f = [Vec3::new(0.3, -0.8, -0.5), Vec3::new(0.75, -0.6, 0.3), Vec3::new(0.4, -0.35, 0.85)][pair];
        let air_t = [Vec3::new(0.05, -0.25, 0.97), Vec3::new(0.2, -0.3, 0.93), Vec3::new(0.15, -0.35, 0.92)][pair];
        let (mut f, mut t) = (stand_f.lerp(air_f, fly.max(held)).normalize(), stand_t.lerp(air_t, fly.max(held)).normalize());
        if pair == 0 && groom > 0.0 {
            f = f.lerp(Vec3::new(0.28, -0.25, -0.93), groom).normalize();
            t = t.lerp(Vec3::new(-0.3, -0.25 + 0.12 * rub, -0.92), groom).normalize();
        }
        let coxa = FLY_COXA[pair] * MM;
        let femur = Affine3A::from_mat3_translation(frame(f, Vec3::Y), coxa);
        let knee = coxa + f * (FLY_FEMUR[pair] * MM);
        let shank = Affine3A::from_mat3_translation(frame(t, Vec3::Y), knee);
        let i = 2 + pair * 4;
        parts.extend([(i, femur, 0, 1.0), (i + 1, shank, 0, 1.0), (i + 2, mirrored(femur), 0, 1.0), (i + 3, mirrored(shank), 0, 1.0)]);
    }

    // wings: folded back over the abdomen; beating, a fan of the stroke (each copy a share of
    // the wing's time at that place in it: at 60 frames a second a 190 Hz beat is a blur)
    let hinge = FLY_WING * MM;
    if m.power < 0.05 {
        let rest = Affine3A::from_translation(hinge) * Affine3A::from_rotation_y(-1.32) * Affine3A::from_rotation_x(0.12) * Affine3A::from_rotation_z(-0.06);
        parts.extend([(14, rest, 0, 1.0), (15, mirrored(rest), 0, 1.0)]);
    } else {
        const FAN: usize = 7;
        for k in 0..FAN {
            let s = (k as f32 + 0.5) / FAN as f32;
            // (the stroke: fore and aft in a plane tilted back, the wing turned over at each
            // end; a sinusoidal stroke dwells at its ends)
            let stroke = lerp(-1.15, 1.25, 0.5 - 0.5 * (s * PI).cos());
            let turn = if k % 2 == 0 { 0.75 } else { -0.75 };
            let a = Affine3A::from_translation(hinge) * Affine3A::from_rotation_x(-0.45) * Affine3A::from_rotation_y(-stroke) * Affine3A::from_rotation_z(0.12) * Affine3A::from_rotation_x(turn);
            let share = m.power * 1.6 / FAN as f32;
            parts.extend([(14, a, 0, share), (15, mirrored(a), 0, share)]);
        }
    }
    let at = |p: Vec3| m.pos + body * p.as_dvec3();
    let eye = at(head_at.transform_point3(Vec3::new(0.0, 0.08, -0.6) * MM));
    Pose { pos: m.pos, body, head, eye, grip: m.pos, parts }
}

/// The frame of a pose's part in Earth axes: (its origin, its axes as columns).
pub fn part_frame(p: &Pose, part: &Affine3A) -> (DVec3, DMat3) {
    let b = DMat3::from_quat(p.body);
    let m = Mat3::from(part.matrix3);
    let cols = DMat3::from_cols(m.x_axis.as_dvec3(), m.y_axis.as_dvec3(), m.z_axis.as_dvec3());
    (p.pos + b * Vec3::from(part.translation).as_dvec3(), b * cols)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_meshes_are_whole_and_to_scale() {
        let ms = meshes();
        assert_eq!(ms.len(), FLY_PARTS + 2 * BIRD_PARTS);
        for m in &ms {
            let v = m.positions.len() / 3;
            assert!(v > 0 && m.indices.iter().all(|&k| (k as usize) < v), "{}", m.name);
            assert!(m.positions.iter().chain(&m.normals).all(|x| x.is_finite()), "{}", m.name);
            assert!(m.materials.len() >= m.indices.len() / 3 && m.materials.len() % 4 == 0);
        }
        // a fly's body is millimetres, a hobby's wing section decimetres
        let (lo, hi) = ms[0].bounds();
        assert!(hi.z - lo.z > 0.005 && hi.z - lo.z < 0.008, "fly body {}", hi.z - lo.z);
        let (lo, hi) = ms[Kind::Hobby.first() + 7].bounds();
        assert!(hi.x - lo.x > 0.15 && hi.x - lo.x < 0.3, "hobby hand {}", hi.x - lo.x);
    }

    #[test]
    fn wingspans_are_the_species() {
        for (sp, lo, hi) in [(&SWALLOW, 0.27, 0.32), (&HOBBY, 0.66, 0.87)] {
            let m = Motion { kind: sp.kind, t: 0.0, pos: DVec3::new(6.4e6, 0.0, 0.0), vel: DVec3::new(0.0, 0.0, 10.0), acc: DVec3::ZERO, sit: 0.0, yaw: 0.0, cycles: 0.25, power: 1.0, strike: 0.0, held: 0.0, look: None, turn: None };
            let p = pose(&m);
            // the wing tip: the outermost primary's end, in the middle of the downstroke
            let hand = p.parts[7].1;
            let n = sp.prim.len();
            let t = 1.0f32;
            let angle = (6.0 + 62.0 * (1.0 - t).powf(1.5)).to_radians();
            let tip = hand.transform_point3(Vec3::new(sp.hand, 0.0, 0.0) + Vec3::new(angle.cos(), 0.0, angle.sin()) * sp.prim[n - 1]);
            let span = 2.0 * tip.x;
            assert!(span > lo && span < hi, "{:?}: wingspan {span}", sp.kind);
        }
    }

    #[test]
    fn a_turn_banks_into_it() {
        let pos = DVec3::new(6.4e6, 0.0, 0.0);
        // flying north (+z here), accelerating east (+y): a right turn
        let m = Motion { kind: Kind::Swallow, t: 0.0, pos, vel: DVec3::new(0.0, 0.0, 10.0), acc: DVec3::new(0.0, 9.81, 0.0), sit: 0.0, yaw: 0.0, cycles: 0.0, power: 0.0, strike: 0.0, held: 0.0, look: None, turn: None };
        let b = DMat3::from_quat(pose(&m).body);
        // the right wing (the body's x) points down of level
        assert!(b.x_axis.dot(pos.normalize()) < -0.5, "{}", b.x_axis.dot(pos.normalize()));
    }
}
