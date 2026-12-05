//! The ground at an ant's scale (globe mode).
//!
//! From a metre and a half up the ground is a picture: the scans are a millimetre a texel and
//! flat. From five millimetres up it has to be a place: soil is crumbs with pores between them,
//! sand is grains, a dead leaf is a roof, a grass blade a tower. So around the camera, when it
//! is near the ground, the land is laid with squares (`TILE` across) of real geometry:
//!
//! - the soil itself, a surface of packed crumbs or grains (`relief`: the same function gives
//!   the camera its footing), fine close by (`FINE` cells a side, a quarter of a millimetre)
//!   and coarser further out (`COARSE`);
//! - loose crumbs and grains lying on it (close by only);
//! - what lies and grows on it: dead leaves, twigs and moss under trees, tufts of grass and
//!   their thatch in the open, pebbles on bare ground.
//!
//! What a square is (forest floor, grassland, bare ground) comes from the land cover there. The
//! squares stand on the globe's own ground mesh (the triangles of its finest tiles, worked out
//! again here: `Ground::plane`), lifted by `LIFT` so that the soil's hollows stay above it, on a
//! grid of their own that is fixed to the Earth (`Frame`: the tangent plane of a point every
//! ~100 m), so nothing moves when the camera does.
//!
//! The soil takes its colour from the ground under it (main.rgen looks it up: the scan that the
//! land shows from further away, now on real relief); everything else is coloured in tri.rchit
//! from what it is (the material byte) and where on it the hit lies (its uv).

use super::dem::Terrain;
use super::landcover as lc;
use super::tiles::{self, TileId, R_EARTH};
use crate::asset::MeshData;
use glam::{DVec3, Vec3};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::Mutex;

/// A square of micro ground (m).
pub const TILE: f32 = 0.16;
/// Cells a side of the soil close to the camera (0.25 mm) and further out (1 mm).
pub const FINE: usize = 640;
pub const COARSE: usize = 160;
/// What a square can be: forest floor, grassland, bare ground, a dune's sand.
pub const KINDS: usize = 4;
/// A dune's sand has its relief (the wind's ripples, grain by grain) out to here (m): they are
/// a hand apart and a finger high, and seen from standing height for some metres.
pub const SAND_SOIL_REACH: f32 = 4.5;
/// And its grains one by one out to here (the other grounds' FINE_REACH is 0.3 m: there the
/// change from the fine soil to the coarse is hidden under what lies on it; on bare sand it
/// showed as an edge a hand from the eye, so it is put where a grain is a pixel).
pub const SAND_FINE_REACH: f32 = 0.75;
/// A wind ripple's height, trough to crest (m), and how much of its length is the long windward
/// side. One ripple to the square along its diagonal (11.3 cm): globe.rchit draws the same
/// ripples, in step, beyond the squares.
pub const RIPPLE: f32 = 0.006;
pub const RIPPLE_STOSS: f32 = 0.72;
/// Meshes per kind: the soil fine and coarse, the loose crumbs, LAYINGS of what lies on it
/// (each rests on the soil's relief, so they are not turned: there are several instead), and
/// each laying's dew (drops of water on its blades, leaves and pebbles).
pub const PER_KIND: usize = 3 + 2 * LAYINGS;
pub const LAYINGS: usize = 4;
/// How far the squares' zero stands over the globe's ground mesh (m): the relief is within it.
pub const LIFT: f32 = 0.012;
/// What lies and grows on the ground is laid out to here from the point under the camera (m):
/// the blades, the thatch and the litter that a scan of the ground, flat, cannot be from eye
/// height. The soil's own relief only to SOIL_REACH (beyond, it is under a pixel), fine to
/// FINE_REACH.
pub const REACH: f32 = 9.0;
pub const SOIL_REACH: f32 = 2.2;
pub const FINE_REACH: f32 = 0.30;
/// Dew is drawn out to here (m).
pub const DEW_REACH: f32 = 0.9;
/// No squares at all with the camera higher than this over the ground (m).
pub const CEILING: f64 = REACH as f64;

/// Material bytes (tri.rchit, the micro branch): the engine's material in the low two bits
/// (0 solid, 1 a thin leaf that passes light, 2 ground), what it is above them, then a shade.
pub const SOLID: u8 = 0;
pub const THIN: u8 = 1;
pub const GROUND: u8 = 2;
pub const CRUMB: u8 = 0;
pub const STONE: u8 = 1;
pub const TWIG: u8 = 2;
pub const DEAD_LEAF: u8 = 3;
pub const BLADE: u8 = 4;
pub const MOSS: u8 = 5;
pub const STRAW: u8 = 6;
pub const SEED: u8 = 7;
fn byte(mat: u8, what: u8, shade: f32) -> u8 {
    mat | what << 2 | (((shade.clamp(0.0, 0.999) * 8.0) as u8) << 5)
}

static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// `--micro off`: the globe without its ant-scale ground.
pub fn set_enabled(on: bool) {
    ON.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn enabled() -> bool {
    ON.load(std::sync::atomic::Ordering::Relaxed)
}

static DEW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--dew on`: the morning's dew lies on the ground (drops of water: main.rgen refracts them).
pub fn set_dew(on: bool) {
    DEW.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn dew() -> bool {
    DEW.load(std::sync::atomic::Ordering::Relaxed)
}

// ---------------------------------------------------------------- numbers

fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}
fn hash3(x: i32, y: i32, s: u32) -> u32 {
    pcg((x as u32).wrapping_mul(0x9E37_79B9) ^ pcg((y as u32).wrapping_mul(0x85EB_CA6B) ^ pcg(s)))
}
fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    pub(crate) fn u(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub(crate) fn f(&mut self) -> f32 {
        (self.u() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub(crate) fn r(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

/// Value noise that repeats over the square: `n` lattice cells across it; u, v in squares.
fn vnoise(u: f32, v: f32, n: i32, seed: u32) -> f32 {
    let (x, y) = (u * n as f32, v * n as f32);
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let at = |i: i32, j: i32| unit(hash3((ix as i32 + i).rem_euclid(n), (iy as i32 + j).rem_euclid(n), seed));
    let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
    a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy
}

/// Cells that repeat over the square, `n` across it, one point in each: the distance to the
/// nearest point (in cells), that point's random number, and the distance to the second nearest.
fn cells(u: f32, v: f32, n: i32, seed: u32) -> (f32, f32, f32) {
    let (x, y) = (u * n as f32, v * n as f32);
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (mut d1, mut d2, mut r1) = (9.0f32, 9.0f32, 0.0f32);
    for j in -1..=1 {
        for i in -1..=1 {
            let h = hash3((ix + i).rem_euclid(n), (iy + j).rem_euclid(n), seed);
            let (px, py) = ((ix + i) as f32 + unit(h), (iy + j) as f32 + unit(pcg(h)));
            let d = ((px - x) * (px - x) + (py - y) * (py - y)).sqrt();
            if d < d1 {
                d2 = d1;
                d1 = d;
                r1 = unit(pcg(h ^ 0x51ED_270B));
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    (d1, r1, d2)
}

/// A dome over each cell's point: packed crumbs or grains `size` cells in radius at most, as
/// high as `round` of their radius. In cells.
fn domes(u: f32, v: f32, n: i32, seed: u32, size: f32, round: f32) -> f32 {
    let (d, r, _) = cells(u, v, n, seed);
    let rad = size * (0.55 + 0.45 * r);
    (1.0 - (d / rad) * (d / rad)).max(0.0).sqrt() * rad * round
}

/// A dune's sand, laying `variant` of it (u, v across the square, 0..1). The ripples meet the
/// square's edges at the same places whichever laying lies in it and beside it; inside, each
/// laying's ripples bend and swell their own way (the first's run straight). So the lines the
/// wind draws wander from square to square instead of running on as if ruled.
fn sand(variant: u32, u: f32, v: f32) -> f32 {
    let mm = 0.001;
    let inside = ((PI * u).sin() * (PI * v).sin()).powi(2);
    let (bend, swell) = if variant == 0 {
        (0.0, 1.0)
    } else {
        (0.5 * inside * (vnoise(u, v, 3, 60 + variant) - 0.5), 1.0 + 0.9 * inside * (vnoise(u, v, 2, 70 + variant) - 0.5))
    };
    let p = (u + v + 0.035 * (TAU * (u - v)).sin() + bend).rem_euclid(1.0);
    let s = RIPPLE_STOSS;
    let prof = if p < s { 0.5 - 0.5 * (PI * p / s).cos() } else { 0.5 + 0.5 * (PI * (p - s) / (1.0 - s)).cos() };
    // (packed close and low: grains that stand high over deep gaps shade each other, and the
    // sand near the eye, where they are drawn one by one, was darker than the sand beyond)
    let g1 = domes(u, v, 200, 52, 0.86, 0.36) * (TILE / mm / 200.0);
    let (d, r, _) = cells(u, v, 110, 53);
    let g2 = if r > 0.985 - 0.05 * prof { (1.0 - (d / 0.4) * (d / 0.4)).max(0.0).sqrt() * 0.4 } else { 0.0 };
    RIPPLE * swell * (prof - 0.5) + (g1 * 0.7 + g2) * mm
}

/// The soil's surface over the square's zero (m), repeating over the square: `x`, `z` in metres.
pub fn relief(kind: usize, x: f32, z: f32) -> f32 {
    let (u, v) = ((x / TILE).rem_euclid(1.0), (z / TILE).rem_euclid(1.0));
    let mm = 0.001;
    match kind {
        // Forest floor: humus in aggregates of a few millimetres, loosely packed, over
        // hollows and rises a few centimetres across.
        0 => {
            let lie = 5.0 * (vnoise(u, v, 2, 11) - 0.5) + 3.0 * (vnoise(u, v, 5, 12) - 0.5);
            let patch = vnoise(u, v, 7, 13);
            let c1 = domes(u, v, 30, 21, 0.78, 0.62) * (TILE / mm / 30.0) * (0.35 + 0.65 * patch);
            let c2 = domes(u, v, 84, 22, 0.74, 0.6) * (TILE / mm / 84.0);
            let c3 = domes(u, v, 230, 23, 0.7, 0.5) * (TILE / mm / 230.0);
            (lie + c1 + c2 * 0.8 + c3 * 0.6) * mm
        }
        // Grassland: a firmer soil, finer crumbs, worm casts here and there.
        1 => {
            let lie = 4.0 * (vnoise(u, v, 2, 31) - 0.5) + 2.0 * (vnoise(u, v, 6, 32) - 0.5);
            let (d, r, _) = cells(u, v, 9, 33);
            let cast = if r > 0.72 { (1.0 - (d / 0.3) * (d / 0.3)).max(0.0) * 3.0 } else { 0.0 };
            let c1 = domes(u, v, 56, 34, 0.76, 0.55) * (TILE / mm / 56.0);
            let c2 = domes(u, v, 170, 35, 0.72, 0.5) * (TILE / mm / 170.0);
            (lie + cast + c1 * 0.8 + c2 * 0.7) * mm
        }
        // A dune's sand: the wind's ripples, one to the square along its diagonal (so they
        // run on from square to square without end), the windward side long and the lee short
        // and steep; the grains themselves, packed, sorted by the wind to one size, a coarser
        // one lying on the crests.
        3 => sand(0, u, v),
        // Bare ground: sand, its grains packed (0.6 - 1 mm) with a coarser grain among them
        // here and there, in gentle ripples.
        _ => {
            let lie = 3.0 * (vnoise(u, v, 2, 41) - 0.5) + 1.2 * (TAU * (3.0 * u + 0.6 * (TAU * v).sin())).sin() * 0.5;
            let g1 = domes(u, v, 190, 42, 0.8, 0.62) * (TILE / mm / 190.0);
            let (d, r, _) = cells(u, v, 60, 43);
            let g2 = if r > 0.8 { (1.0 - (d / 0.42) * (d / 0.42)).max(0.0).sqrt() * 0.9 } else { 0.0 };
            (lie + g1 + g2) * mm
        }
    }
}

// ---------------------------------------------------------------- meshes

pub(crate) struct Build {
    pub(crate) m: MeshData,
}
impl Build {
    pub(crate) fn new(name: &str) -> Self {
        Build { m: MeshData { name: name.into(), positions: Vec::new(), normals: Vec::new(), uvs: Vec::new(), indices: Vec::new(), materials: Vec::new(), grid: 0 } }
    }
    pub(crate) fn vert(&mut self, p: Vec3, uv: [f32; 2]) -> u32 {
        self.m.positions.extend_from_slice(&p.to_array());
        self.m.normals.extend_from_slice(&[0.0; 3]);
        self.m.uvs.extend_from_slice(&uv);
        (self.m.positions.len() / 3 - 1) as u32
    }
    pub(crate) fn tri(&mut self, a: u32, b: u32, c: u32, mat: u8) {
        self.m.indices.extend_from_slice(&[a, b, c]);
        self.m.materials.push(mat);
    }
    fn pos(&self, i: u32) -> Vec3 {
        Vec3::from_slice(&self.m.positions[i as usize * 3..i as usize * 3 + 3])
    }
    /// Smooth normals (every object has its own vertices), the material bytes padded to words.
    pub(crate) fn finish(mut self) -> MeshData {
        for t in self.m.indices.clone().chunks_exact(3) {
            let (a, b, c) = (self.pos(t[0]), self.pos(t[1]), self.pos(t[2]));
            let n = (b - a).cross(c - a);
            for &k in t {
                for (d, v) in n.to_array().iter().enumerate() {
                    self.m.normals[k as usize * 3 + d] += v;
                }
            }
        }
        for n in self.m.normals.chunks_exact_mut(3) {
            let v = Vec3::from_slice(n).normalize_or(Vec3::Y);
            n.copy_from_slice(&v.to_array());
        }
        while !self.m.materials.len().is_multiple_of(4) {
            self.m.materials.push(0);
        }
        self.m
    }
}

/// The soil of a kind as a grid of n x n cells over the square (a grid mesh: rt.glsl meshTri).
fn soil(kind: usize, n: usize) -> MeshData {
    soil_laid(kind, n, 0)
}

/// `soil`, of a dune's sand laying `variant` (micro.rs sand).
fn soil_laid(kind: usize, n: usize, variant: u32) -> MeshData {
    let v = n + 1;
    let step = TILE / n as f32;
    let mut h = vec![0f32; n * n];
    for j in 0..n {
        for i in 0..n {
            h[j * n + i] = if kind == 3 { sand(variant, i as f32 / n as f32, j as f32 / n as f32) } else { relief(kind, i as f32 * step, j as f32 * step) };
        }
    }
    let at = |i: usize, j: usize| h[(j % n) * n + i % n];
    let mut positions = Vec::with_capacity(v * v * 3);
    let mut normals = Vec::with_capacity(v * v * 3);
    for j in 0..v {
        for i in 0..v {
            positions.extend_from_slice(&[i as f32 * step, at(i, j), j as f32 * step]);
            let (dx, dz) = (at(i + 1, j) - at(i + n - 1, j), at(i, j + 1) - at(i, j + n - 1));
            normals.extend_from_slice(&Vec3::new(-dx, 2.0 * step, -dz).normalize().to_array());
        }
    }
    let mut indices = Vec::with_capacity(n * n * 6);
    for j in 0..n as u32 {
        for i in 0..n as u32 {
            let a = j * v as u32 + i;
            let (b, c, d) = (a + 1, a + v as u32, a + v as u32 + 1);
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    MeshData { name: format!("micro soil {kind} {n}"), positions, normals, uvs: vec![0.0; v * v * 2], indices, materials: Vec::new(), grid: v as u32 }
}

/// A unit sphere of triangles: an icosahedron, each face split `level` times.
pub(crate) fn sphere(level: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let t = (1.0 + 5f32.sqrt()) / 2.0;
    let mut v: Vec<Vec3> = [[-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0], [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t], [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0]]
        .iter()
        .map(|p| Vec3::from_array(*p).normalize())
        .collect();
    let mut f: Vec<[u32; 3]> = vec![[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for _ in 0..level {
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::with_capacity(f.len() * 4);
        for t in &f {
            let mut m = [0u32; 3];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let key = (a.min(b), a.max(b));
                m[k] = *mid.entry(key).or_insert_with(|| {
                    v.push(((v[a as usize] + v[b as usize]) * 0.5).normalize());
                    v.len() as u32 - 1
                });
            }
            next.extend_from_slice(&[[t[0], m[0], m[2]], [t[1], m[1], m[0]], [t[2], m[2], m[1]], m]);
        }
        f = next;
    }
    (v, f)
}

pub(crate) fn noise3(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let s = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let at = |x: i32, y: i32, z: i32| unit(hash3(i.x as i32 + x, i.y as i32 + y, (i.z as i32 + z) as u32 ^ seed.wrapping_mul(0x27D4_EB2F)));
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    l(l(l(at(0, 0, 0), at(1, 0, 0), s.x), l(at(0, 1, 0), at(1, 1, 0), s.x), s.y), l(l(at(0, 0, 1), at(1, 0, 1), s.x), l(at(0, 1, 1), at(1, 1, 1), s.x), s.y), s.z)
}

/// A lump: a sphere pushed out of round, squashed and turned. `rough`: how far from round.
#[allow(clippy::too_many_arguments)]
fn lump(b: &mut Build, ball: &(Vec<Vec3>, Vec<[u32; 3]>), rng: &mut Rng, centre: Vec3, radius: f32, squash: Vec3, rough: f32, mat: u8) {
    let seed = rng.u() as u32;
    let rot = glam::Quat::from_euler(glam::EulerRot::YXZ, rng.r(0.0, TAU), rng.r(-0.5, 0.5), rng.r(-0.5, 0.5));
    let rid = (rng.f() * 128.0).floor();
    let first = (b.m.positions.len() / 3) as u32;
    for v in &ball.0 {
        let r = 1.0 + rough * (noise3(*v * 1.7 + 9.0, seed) - 0.5) * 2.0 + 0.4 * rough * (noise3(*v * 4.3 + 3.0, seed) - 0.5);
        let p = centre + rot * (*v * r * squash) * radius;
        b.vert(p, [0.5 + 2.0 * rid, 0.5 + 0.5 * v.y]);
    }
    for t in &ball.1 {
        b.tri(first + t[0], first + t[1], first + t[2], mat);
    }
}

/// Where on a square something of its laying lies or grows: over the square and a third of
/// its neighbours all round. A laying reaches into the squares beside it and theirs into it
/// (the soil's relief repeats, so it rests on theirs as on its own): moved off its place and
/// turned, as the renderer lays them from standing height, squares overlap and no square has
/// an edge where its tufts end.
fn spot(rng: &mut Rng) -> f32 {
    rng.r(-0.33 * TILE, 1.33 * TILE)
}

/// How high the litter lies over the square by now: what is laid down rests on what is there.
struct Pile {
    n: usize,
    h: Vec<f32>,
    /// where dew has formed on what was laid: a drop's middle and radius
    dew: Vec<(Vec3, f32)>,
}
impl Pile {
    fn new(kind: usize) -> Self {
        let n = 128;
        let mut h = vec![0f32; n * n];
        for j in 0..n {
            for i in 0..n {
                h[j * n + i] = relief(kind, (i as f32 + 0.5) * TILE / n as f32, (j as f32 + 0.5) * TILE / n as f32);
            }
        }
        Pile { n, h, dew: Vec::new() }
    }
    fn cell(&self, x: f32, z: f32) -> (i32, i32) {
        ((x / TILE * self.n as f32).floor() as i32, (z / TILE * self.n as f32).floor() as i32)
    }
    fn at(&self, x: f32, z: f32) -> f32 {
        let (i, j) = self.cell(x, z);
        let n = self.n as i32;
        self.h[(j.rem_euclid(n) * n + i.rem_euclid(n)) as usize]
    }
    fn raise(&mut self, x: f32, z: f32, y: f32, spread: i32) {
        let (i, j) = self.cell(x, z);
        let n = self.n as i32;
        for dj in -spread..=spread {
            for di in -spread..=spread {
                let c = ((j + dj).rem_euclid(n) * n + (i + di).rem_euclid(n)) as usize;
                self.h[c] = self.h[c].max(y);
            }
        }
    }
    /// The pile's height between its cells' middles (no steps).
    fn lin(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = (x / TILE * self.n as f32 - 0.5, z / TILE * self.n as f32 - 0.5);
        let (i, j) = (fx.floor(), fz.floor());
        let (tx, tz) = (fx - i, fz - j);
        let n = self.n as i32;
        let at = |di: i32, dj: i32| self.h[((j as i32 + dj).rem_euclid(n) * n + (i as i32 + di).rem_euclid(n)) as usize];
        (at(0, 0) * (1.0 - tx) + at(1, 0) * tx) * (1.0 - tz) + (at(0, 1) * (1.0 - tx) + at(1, 1) * tx) * tz
    }
    /// The pile's height evened out over a centimetre: what a limp leaf lies along.
    fn smooth(&self, x: f32, z: f32) -> f32 {
        let (i, j) = self.cell(x, z);
        let n = self.n as i32;
        let mut s = 0.0;
        for dj in -3..=3 {
            for di in -3..=3 {
                s += self.h[((j + dj).rem_euclid(n) * n + (i + di).rem_euclid(n)) as usize];
            }
        }
        s / 49.0
    }
    /// Lower a thing given by its points (about its own zero) until it rests on the pile, and
    /// count it into the pile. Returns the height its zero comes to rest at.
    fn rest(&mut self, pts: &[Vec3], at: Vec3, gap: f32, spread: i32) -> f32 {
        let y = pts.iter().map(|p| self.at(at.x + p.x, at.z + p.z) - p.y).fold(f32::MIN, f32::max) + gap;
        for p in pts {
            self.raise(at.x + p.x, at.z + p.z, y + p.y, spread);
        }
        y
    }
}

/// The outline of a leaf: half its width (in lengths) at `t` along the midrib, base 0 to tip 1.
fn leaf_width(shape: u32, t: f32) -> f32 {
    let s = (PI * t).sin().max(0.0);
    match shape {
        // hornbeam, elm: an oval with a point, toothed
        0 => 0.30 * (PI * t.powf(0.8)).sin().max(0.0).powf(0.85) * (1.0 + 0.05 * ((t * 22.0).fract() - 0.5)),
        // oak: lobes
        1 => 0.33 * s.powf(0.6) * (1.0 - 0.42 * (0.5 + 0.5 * (TAU * 4.5 * t + 0.6).cos()).powf(1.4)) * (0.55 + 0.45 * (PI * t.powf(1.5)).sin()),
        // lime: a heart
        2 => 0.44 * t.powf(0.32) * (1.0 - t).powf(0.62) * 1.55 * (1.0 + 0.03 * ((t * 30.0).fract() - 0.5)),
        // aspen, birch: nearly round, with a short point
        _ => 0.46 * (1.0 - (2.0 * t.powf(0.8) - 1.0) * (2.0 * t.powf(0.8) - 1.0)).max(0.0).sqrt() * (1.0 - 0.25 * t * t),
    }
}

/// A dead leaf lying on the pile. An old one is limp and lies along what is under it; this
/// autumn's is dry and stiff, cupped and curled, its edges lifting, and rests on its low points.
/// `scale`: 1 a whole leaf, less a piece of one.
fn dead_leaf(b: &mut Build, rng: &mut Rng, pile: &mut Pile, age: f32, scale: f32) {
    const NT: usize = 26;
    const NS: usize = 8;
    let shape = (rng.f() * 4.0) as u32;
    let len = scale
        * match shape {
            1 => rng.r(0.07, 0.11),
            3 => rng.r(0.035, 0.055),
            _ => rng.r(0.05, 0.085),
        };
    let seed = rng.u() as u32;
    // how it has dried: cupped across, curled along, twisted, wrinkled; old leaves lie flatter
    let dry = 1.0 - 0.6 * age;
    let cup = rng.r(-0.9, 1.6) * dry;
    let curl = rng.r(-5.0, 9.0) * dry;
    let twist = rng.r(-0.9, 0.9) * dry;
    let edge = rng.r(0.0, 0.9) * dry;
    let wmax = (0..=20).map(|k| leaf_width(shape, k as f32 / 20.0)).fold(0.0, f32::max) * len;
    let yaw = rng.r(0.0, TAU);
    let stiff = (0.1 + 0.8 * (1.0 - age) * rng.f()).min(0.85);
    let lean = 0.04 + 0.2 * stiff;
    let tilt = glam::Quat::from_euler(glam::EulerRot::YXZ, yaw, rng.r(-lean, lean), rng.r(-lean, lean) + if rng.f() < 0.4 { PI } else { 0.0 });
    let mut pts = Vec::with_capacity((NT + 1) * (NS + 1));
    let mut uvs = Vec::with_capacity(pts.capacity());
    let mut wrinkle = Vec::with_capacity(pts.capacity());
    for it in 0..=NT {
        let t = it as f32 / NT as f32;
        let w = leaf_width(shape, t) * len;
        let along = (t - 0.4) * len;
        for is in 0..=NS {
            let s = is as f32 / NS as f32 * 2.0 - 1.0;
            let x = s * w;
            let mut y = 0.5 * curl * along * along + cup * x * x / wmax.max(1e-4) * 0.5 + edge * s.abs().powi(3) * w * 0.6;
            // (wrinkles; the midrib stands a little proud of the blade)
            let wr = 0.0016 * dry * (noise3(Vec3::new(s * 2.5, t * 6.0, 0.0), seed) - 0.5) + 0.0007 * (noise3(Vec3::new(s * 7.0, t * 17.0, 3.0), seed) - 0.5) + 0.0003 * (1.0 - (s.abs() * 6.0).min(1.0));
            // (and its margin is crinkled, more so the drier it is)
            let wr = wr + 0.0028 * dry * scale * s * s * (noise3(Vec3::new(t * 9.0, s.signum() * 3.0, 5.0), seed) - 0.5) * 2.0;
            wrinkle.push(wr);
            y += wr;
            let a = twist * (t - 0.5);
            let p = Vec3::new(along, y * a.cos() - x * a.sin(), x * a.cos() + y * a.sin());
            pts.push(tilt * p);
            uvs.push([0.5 + 0.5 * s, t]);
        }
    }
    let at = Vec3::new(spot(rng), 0.0, spot(rng));
    // where it would rest stiff, and where it would lie limp: it comes to lie between the two
    let rigid = pts.iter().map(|p| pile.at(at.x + p.x, at.z + p.z) - p.y).fold(f32::MIN, f32::max) + 0.0004;
    let mut fin: Vec<Vec3> = pts
        .iter()
        .zip(&wrinkle)
        .map(|(p, wr)| {
            let (x, z) = (at.x + p.x, at.z + p.z);
            let limp = pile.smooth(x, z).max(pile.lin(x, z)) + 0.0005;
            Vec3::new(x, limp + stiff * (rigid + p.y - limp) + (1.0 - stiff) * wr, z)
        })
        .collect();
    // (a leaf does not kink: its surface evened out, kept off what is under it)
    let cols = NS + 1;
    for _ in 0..3 {
        let prev: Vec<f32> = fin.iter().map(|p| p.y).collect();
        for it in 0..=NT as i32 {
            for is in 0..=NS as i32 {
                let k = it as usize * cols + is as usize;
                let (mut s, mut n) = (0.0, 0.0);
                for (dt, ds) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let (a, c) = (it + dt, is + ds);
                    if a >= 0 && a <= NT as i32 && c >= 0 && c <= NS as i32 {
                        s += prev[a as usize * cols + c as usize];
                        n += 1.0;
                    }
                }
                fin[k].y = (0.4 * prev[k] + 0.6 * s / n).max(pile.lin(fin[k].x, fin[k].z) + 0.0003);
            }
        }
    }
    for p in &fin {
        pile.raise(p.x, p.z, p.y, 2);
    }
    // (dew: a drop or two beaded on it)
    if scale > 0.6 {
        for _ in 0..(rng.f() * 3.0) as usize {
            let v = fin[(rng.f() * fin.len() as f32) as usize % fin.len()];
            let r = rng.r(0.0005, 0.0016);
            pile.dew.push((v + Vec3::Y * (r * 0.72), r));
        }
    }
    let rid = (rng.f() * 128.0).floor();
    let mat = byte(THIN, DEAD_LEAF, 0.15 + 0.7 * rng.f() * (1.0 - 0.6 * age) + 0.1 * shape as f32 * 0.25);
    let first = (b.m.positions.len() / 3) as u32;
    for (p, uv) in fin.iter().zip(&uvs) {
        b.vert(*p, [uv[0] + 2.0 * rid, uv[1]]);
    }
    let row = NS as u32 + 1;
    for it in 0..NT as u32 {
        for is in 0..NS as u32 {
            let a = first + it * row + is;
            b.tri(a, a + row, a + 1, mat);
            b.tri(a + 1, a + row, a + row + 1, mat);
        }
    }
    // the stalk: a thin strip on from the base
    let stalk = if scale < 0.6 { 0.0 } else { len * rng.r(0.12, 0.3) };
    let base = fin[NS / 2];
    let dir = (fin[NS / 2] - fin[row as usize + NS / 2]).normalize_or(Vec3::X);
    let side = dir.cross(Vec3::Y).normalize_or(Vec3::Z) * 0.0005;
    let f2 = (b.m.positions.len() / 3) as u32;
    for k in 0..=3 {
        let c = base + dir * (stalk * k as f32 / 3.0) + Vec3::Y * (0.004 * stiff * (k as f32 / 3.0).powi(2));
        b.vert(c - side, [2.0 * rid, 0.0]);
        b.vert(c + side, [1.0 + 2.0 * rid, 0.0]);
    }
    for k in 0..3u32 {
        let a = f2 + 2 * k;
        if stalk > 0.0 {
            b.tri(a, a + 2, a + 1, byte(THIN, STRAW, 0.2));
            b.tri(a + 1, a + 2, a + 3, byte(THIN, STRAW, 0.2));
        }
    }
}

/// A tube along a bent line: twigs, stems, needles. `sides` round.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tube(b: &mut Build, line: &[Vec3], radius: impl Fn(f32) -> f32, sides: usize, rid: f32, mat: u8) {
    let first = (b.m.positions.len() / 3) as u32;
    let n = line.len();
    let mut side = Vec3::Y;
    for k in 0..n {
        let dir = (line[(k + 1).min(n - 1)] - line[k.saturating_sub(1)]).normalize_or(Vec3::X);
        if dir.dot(side).abs() > 0.9 {
            side = Vec3::X;
        }
        let u = dir.cross(side).normalize();
        let w = dir.cross(u);
        side = w;
        let t = k as f32 / (n - 1) as f32;
        let r = radius(t);
        for s in 0..sides {
            let a = s as f32 / sides as f32 * TAU;
            b.vert(line[k] + (u * a.cos() + w * a.sin()) * r, [s as f32 / sides as f32 + 2.0 * rid, t]);
        }
    }
    let m = sides as u32;
    for k in 0..n as u32 - 1 {
        for s in 0..m {
            let (a, c) = (first + k * m + s, first + k * m + (s + 1) % m);
            b.tri(a, c, a + m, mat);
            b.tri(c, c + m, a + m, mat);
        }
    }
}

/// A twig fallen on the pile: bent a little, with a side shoot or two.
fn twig(b: &mut Build, rng: &mut Rng, pile: &mut Pile) {
    let len = rng.r(0.04, 0.15);
    let r0 = rng.r(0.0008, 0.0026);
    let yaw = rng.r(0.0, TAU);
    let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
    let across = Vec3::new(-yaw.sin(), 0.0, yaw.cos());
    let (b1, b2) = (rng.r(-0.25, 0.25), rng.r(-0.2, 0.2));
    let line: Vec<Vec3> = (0..=10)
        .map(|k| {
            let t = k as f32 / 10.0;
            dir * (len * (t - 0.5)) + across * (len * (b1 * (t - 0.5) * (t - 0.5) + b2 * (t - 0.5).powi(3) * 2.0)) + Vec3::Y * (len * 0.04 * (PI * t * rng.r(0.9, 1.1)).sin())
        })
        .collect();
    let at = Vec3::new(spot(rng), 0.0, spot(rng));
    let y = pile.rest(&line, at, r0, 1);
    let rid = (rng.f() * 128.0).floor();
    let mat = byte(SOLID, TWIG, rng.f());
    let placed: Vec<Vec3> = line.iter().map(|p| at + *p + Vec3::Y * y).collect();
    tube(b, &placed, |t| r0 * (1.0 - 0.45 * t), 7, rid, mat);
    for _ in 0..(rng.f() * 2.6) as usize {
        let k = 2 + (rng.f() * 6.0) as usize;
        let out = (across * if rng.f() < 0.5 { 1.0 } else { -1.0 } + dir * rng.r(0.3, 1.0) + Vec3::Y * rng.r(0.0, 0.5)).normalize();
        let l2 = len * rng.r(0.12, 0.3);
        let shoot: Vec<Vec3> = (0..=4).map(|q| placed[k] + out * (l2 * q as f32 / 4.0)).collect();
        tube(b, &shoot, |t| r0 * 0.45 * (1.0 - 0.6 * t), 5, rid, mat);
    }
}

/// A cushion of moss: shoots a centimetre tall, each a stem with whorls of pointed leaflets.
fn moss(b: &mut Build, rng: &mut Rng, kind: usize, centre: [f32; 2], radius: f32) {
    let shoots = (radius * radius * PI / 0.0000022) as usize;
    for _ in 0..shoots {
        let (r, a) = (radius * rng.f().sqrt(), rng.r(0.0, TAU));
        let (x, z) = (centre[0] + r * a.cos(), centre[1] + r * a.sin());
        // (the cushion is domed: tall in the middle, short at its rim)
        let tall = rng.r(0.005, 0.012) * (1.0 - 0.6 * (r / radius).powi(2));
        let base = Vec3::new(x, relief(kind, x, z) - 0.0005, z);
        let lean = Vec3::new(rng.r(-0.3, 0.3), 1.0, rng.r(-0.3, 0.3)).normalize();
        let rid = (rng.f() * 128.0).floor();
        let shade = rng.f();
        let mut turn = rng.r(0.0, TAU);
        let levels = 7;
        for l in 0..levels {
            let t = (l as f32 + 0.5) / levels as f32;
            let c = base + lean * (tall * t);
            // (leaflets spread wider low down and close up towards the tip)
            let (reach, rise) = (0.0011 * (1.0 - 0.45 * t), 0.0006 + 0.0009 * t);
            for q in 0..3 {
                let a = turn + q as f32 * TAU / 3.0;
                let out = Vec3::new(a.cos(), 0.0, a.sin());
                let side = Vec3::new(-a.sin(), 0.0, a.cos()) * 0.00028;
                let (v0, v1, v2) = (b.vert(c - side, [0.0 + 2.0 * rid, t]), b.vert(c + side, [1.0 + 2.0 * rid, t]), b.vert(c + out * reach + lean * rise, [0.5 + 2.0 * rid, (t + 0.1).min(1.0)]));
                b.tri(v0, v1, v2, byte(THIN, MOSS, shade));
            }
            turn += 2.4;
        }
    }
}

/// A tuft of grass: blades from one foot, each a folded ribbon (a V across) that arches over.
fn tuft(b: &mut Build, rng: &mut Rng, pile: &mut Pile, kind: usize, height: f32, at: [f32; 2]) {
    let (cx, cz) = (at[0], at[1]);
    let n = 4 + (rng.f() * 9.0) as usize;
    let shade = rng.f();
    for _ in 0..n {
        let (r, a) = (0.006 * rng.f().sqrt(), rng.r(0.0, TAU));
        let (x, z) = (cx + r * a.cos(), cz + r * a.sin());
        let foot = Vec3::new(x, relief(kind, x, z) - 0.001, z);
        let dead = rng.f() < 0.12;
        let len = height * rng.r(0.35, 1.0);
        let width = rng.r(0.0022, 0.0046);
        let bend = rng.r(0.1, 0.9);
        let az = a + rng.r(-0.8, 0.8);
        let lean = Vec3::new(az.cos(), 0.0, az.sin());
        let across0 = Vec3::new(-az.sin(), 0.0, az.cos());
        let twist = rng.r(-1.2, 1.2);
        let rid = (rng.f() * 128.0).floor();
        let mat = if dead { byte(THIN, STRAW, rng.f()) } else { byte(THIN, BLADE, (shade + rng.r(-0.2, 0.2)).clamp(0.0, 1.0)) };
        const SEG: usize = 14;
        let first = (b.m.positions.len() / 3) as u32;
        for s in 0..=SEG {
            let t = s as f32 / SEG as f32;
            let c = foot + lean * (len * bend * t * t) + Vec3::Y * (len * t * (1.0 - 0.3 * bend * t));
            let along = (lean * (2.0 * bend * t) + Vec3::Y * (1.0 - 0.6 * bend * t)).normalize();
            let ac = across0 * (twist * t).cos() + across0.cross(along) * (twist * t).sin();
            let ac = (ac - along * ac.dot(along)).normalize();
            let face = ac.cross(along).normalize();
            let half = 0.5 * width * (1.0 - t.powf(2.2)).max(0.02) * (0.55 + 0.45 * (t * 6.0).min(1.0));
            // (dew: drops beaded along the blade, on the side that faces the sky)
            if !dead && t > 0.15 && rng.f() < 0.26 {
                let r = rng.r(0.0005, 0.0017).min(half * 1.8 + 0.0004);
                pile.dew.push((c + if face.y < 0.0 { -face } else { face } * (r * 0.7), r));
            }
            // (the fold: the midrib sits back of the two edges)
            b.vert(c - ac * half + face * (half * 0.35), [2.0 * rid, t]);
            b.vert(c, [0.5 + 2.0 * rid, t]);
            b.vert(c + ac * half + face * (half * 0.35), [1.0 + 2.0 * rid, t]);
        }
        for s in 0..SEG as u32 {
            let k = first + 3 * s;
            for e in 0..2 {
                b.tri(k + e, k + e + 1, k + e + 3, mat);
                b.tri(k + e + 1, k + e + 4, k + e + 3, mat);
            }
        }
    }
}

/// A dry blade or stalk lying on the ground: thatch between the tufts, straws on bare soil.
fn straw(b: &mut Build, rng: &mut Rng, pile: &mut Pile, len: f32) {
    let yaw = rng.r(0.0, TAU);
    let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
    let across = Vec3::new(-yaw.sin(), 0.0, yaw.cos());
    let bow = rng.r(-0.3, 0.3);
    let width = rng.r(0.0012, 0.003);
    let line: Vec<Vec3> = (0..=8)
        .map(|k| {
            let t = k as f32 / 8.0 - 0.5;
            dir * (len * t) + across * (len * bow * t * t) + Vec3::Y * (len * 0.06 * (0.25 - t * t) * rng.r(0.0, 1.0))
        })
        .collect();
    let at = Vec3::new(spot(rng), 0.0, spot(rng));
    let y = pile.rest(&line, at, 0.0003, 1);
    let rid = (rng.f() * 128.0).floor();
    let mat = byte(THIN, STRAW, rng.f());
    let first = (b.m.positions.len() / 3) as u32;
    let roll = rng.r(-0.6, 0.6);
    for (k, p) in line.iter().enumerate() {
        let t = k as f32 / 8.0;
        let half = 0.5 * width * (1.0 - (2.0 * t - 1.0).powi(4)).max(0.05);
        let s = (across * roll.cos() + Vec3::Y * roll.sin()) * half;
        let c = at + *p + Vec3::Y * y;
        b.vert(c - s, [2.0 * rid, t]);
        b.vert(c + Vec3::Y * (half * 0.3), [0.5 + 2.0 * rid, t]);
        b.vert(c + s, [1.0 + 2.0 * rid, t]);
    }
    for s in 0..8u32 {
        let k = first + 3 * s;
        for e in 0..2 {
            b.tri(k + e, k + e + 1, k + e + 3, mat);
            b.tri(k + e + 1, k + e + 4, k + e + 3, mat);
        }
    }
}

/// The loose crumbs and grains lying on a kind's soil (drawn close to the camera only).
fn crumbs(kind: usize) -> MeshData {
    let mut b = Build::new(&format!("micro crumbs {kind}"));
    let mut rng = Rng(0xC0FF_EE00 + kind as u64);
    let ball = sphere(1);
    let (count, lo, hi, what) = match kind {
        0 => (2600, 0.0004, 0.0021, CRUMB),
        1 => (1700, 0.0003, 0.0016, CRUMB),
        // (dune sand: loose grains of the sand's own colour, a few of them)
        3 => (350, 0.0002, 0.00045, CRUMB),
        _ => (3400, 0.0003, 0.0011, STONE),
    };
    for _ in 0..count {
        let (x, z) = (rng.r(0.0, TILE), rng.r(0.0, TILE));
        // (many small ones, few large)
        let r = lo + (hi - lo) * rng.f().powi(3);
        let squash = Vec3::new(rng.r(0.75, 1.2), rng.r(0.55, 0.95), rng.r(0.75, 1.2));
        let y = relief(kind, x, z) + r * squash.y * 0.55;
        let mat = byte(GROUND, what, rng.f());
        lump(&mut b, &ball, &mut rng, Vec3::new(x, y, z), r, squash, if kind >= 2 { 0.22 } else { 0.42 }, mat);
    }
    b.finish()
}

/// How high the litter of every kind's layings lies (KINDS x LAYINGS): the camera's footing.
static PILES: std::sync::OnceLock<Vec<Pile>> = std::sync::OnceLock::new();
fn piles() -> &'static Vec<Pile> {
    // (nothing lies on a dune's sand: its layings are the sand's own)
    PILES.get_or_init(|| (0..KINDS * LAYINGS).map(|k| if k / LAYINGS == 3 { Pile::new(3) } else { clutter(k / LAYINGS, (k % LAYINGS) as u32).1 }).collect())
}

/// What lies and grows on a kind's soil: laying `variant` of it; how high it lies; its dew.
fn clutter(kind: usize, variant: u32) -> (MeshData, Pile, MeshData) {
    // A dune's sand: its layings are the sand itself (micro.rs sand), coarse and, where the
    // others have their dew, fine.
    if kind == 3 {
        return (soil_laid(kind, COARSE, variant), Pile::new(kind), soil_laid(kind, FINE, variant));
    }
    let mut b = Build::new(&format!("micro clutter {kind} {variant}"));
    let mut rng = Rng(0x5EED_0000 + kind as u64 * 16 + variant as u64);
    let mut pile = Pile::new(kind);
    let (ball1, ball2, ball3) = (sphere(1), sphere(2), sphere(3));
    match kind {
        0 => {
            // Forest floor: the litter of some autumns. The oldest leaves at the bottom, dark
            // and flat; twigs among them; this year's on top, dry and curled.
            // (a seed or two under it all)
            for _ in 0..variant.min(2) {
                let (x, z) = (rng.r(0.0, TILE), rng.r(0.0, TILE));
                let r = rng.r(0.0015, 0.003);
                let y = pile.at(x, z) + r * 0.5;
                let mat = byte(SOLID, SEED, rng.f());
                lump(&mut b, &ball2, &mut rng, Vec3::new(x, y, z), r, Vec3::new(1.0, 0.8, 1.35), 0.12, mat);
            }
            // (the layings differ: a deep drift, a middling cover, a thin one, and nearly bare
            // humus with sticks: LUSH has them from thin to deep)
            let leaves = [24, 11, 36, 4][variant as usize % 4];
            for _ in 0..[0, 3, 1, 6][variant as usize % 4] {
                twig(&mut b, &mut rng, &mut pile);
            }
            for k in 0..leaves {
                dead_leaf(&mut b, &mut rng, &mut pile, 1.0 - k as f32 / leaves as f32, 1.0);
                if k % 4 == 1 {
                    twig(&mut b, &mut rng, &mut pile);
                }
            }
            // (and what the litter breaks down into: pieces of leaves, stalks and bud scales)
            for _ in 0..[16, 12, 22, 8][variant as usize % 4] {
                let (age, scale) = (rng.f(), rng.r(0.12, 0.4));
                dead_leaf(&mut b, &mut rng, &mut pile, age, scale);
            }
            // (stalks, and strips of shed bark a hand long)
            for k in 0..[30, 44, 30, 56][variant as usize % 4] {
                let len = if k % 9 == 0 { rng.r(0.06, 0.14) } else { rng.r(0.005, 0.02) };
                straw(&mut b, &mut rng, &mut pile, len);
            }
            for _ in 0..0 {
                let (x, z) = (rng.r(0.0, TILE), rng.r(0.0, TILE));
                let r = rng.r(0.001, 0.003);
                let y = pile.at(x, z) + r * 0.6;
                let mat = byte(SOLID, SEED, rng.f());
                lump(&mut b, &ball2, &mut rng, Vec3::new(x, y, z), r, Vec3::new(1.0, 0.8, 1.35), 0.12, mat);
            }
            // (every other laying has moss: a cushion where the litter is thin)
            if variant % 2 == 1 {
                let (c, r) = ([rng.r(0.03, 0.13), rng.r(0.03, 0.13)], rng.r(0.018, 0.03));
                moss(&mut b, &mut rng, kind, c, r);
            }
        }
        1 => {
            // Grassland: tufts, last year's blades as thatch between them, a pebble or two.
            for _ in 0..[22, 28, 18, 36][variant as usize % 4] {
                let len = rng.r(0.03, 0.11);
                straw(&mut b, &mut rng, &mut pile, len);
            }
            // (the layings differ: a sward, a thin one, rank grass, and one grazed short: a
            // close turf, not a few seedlings on bare soil)
            let tall = [0.16, 0.11, 0.24, 0.05][variant as usize % 4];
            // (grass stands in clumps of tufts, with bare soil between them: lanes at an ant's scale)
            let clumps: Vec<[f32; 2]> = (0..3).map(|_| [spot(&mut rng), spot(&mut rng)]).collect();
            for k in 0..[15, 10, 26, 34][variant as usize % 4] {
                // (two in three in the clumps, the rest anywhere: no bare lanes in a rank sward;
                // a grazed turf is even)
                let c = if k % 3 == 2 || variant % 4 == 3 { [spot(&mut rng), spot(&mut rng)] } else { clumps[k % 3] };
                let (r, a) = (0.04 * rng.f().sqrt(), rng.r(0.0, TAU));
                let at = [c[0] + r * a.cos(), c[1] + r * a.sin()];
                tuft(&mut b, &mut rng, &mut pile, kind, tall, at);
            }
            for _ in 0..3 {
                let (x, z) = (rng.r(0.0, TILE), rng.r(0.0, TILE));
                let r = rng.r(0.002, 0.007);
                let mat = byte(GROUND, STONE, rng.f());
                lump(&mut b, &ball2, &mut rng, Vec3::new(x, relief(kind, x, z) + r * 0.2, z), r, Vec3::new(1.0, 0.6, 0.85), 0.2, mat);
            }
            if variant % 2 == 1 {
                let (c, r) = ([rng.r(0.03, 0.13), rng.r(0.03, 0.13)], rng.r(0.012, 0.02));
                moss(&mut b, &mut rng, kind, c, r);
            }
        }
        // A dune's sand: nothing lies on it but a coarse grain or two the wind left behind.
        3 => {
            for _ in 0..[2, 1, 4, 1][variant as usize % 4] {
                let (x, z) = (rng.r(0.0, TILE), rng.r(0.0, TILE));
                let r = rng.r(0.0006, 0.0014);
                let mat = byte(GROUND, STONE, rng.f());
                let squash = Vec3::new(1.0, rng.r(0.6, 0.9), rng.r(0.8, 1.1));
                lump(&mut b, &ball1, &mut rng, Vec3::new(x, relief(kind, x, z) + r * 0.3, z), r, squash, 0.25, mat);
            }
        }
        _ => {
            // Bare ground: pebbles from a few millimetres to a few centimetres, half sunk in
            // the sand, coarse grains, a dry straw blown in.
            for _ in 0..[9, 5, 12, 3][variant as usize % 4] {
                let (x, z) = (rng.r(0.0, TILE), rng.r(0.0, TILE));
                let r = 0.004 + 0.018 * rng.f().powi(3);
                let mat = byte(GROUND, STONE, rng.f());
                let squash = Vec3::new(rng.r(0.8, 1.25), rng.r(0.45, 0.75), rng.r(0.8, 1.25));
                lump(&mut b, if r > 0.007 { &ball3 } else { &ball2 }, &mut rng, Vec3::new(x, relief(kind, x, z) + r * 0.15, z), r, squash, 0.16, mat);
                let rd = rng.r(0.0006, 0.0015);
                pile.dew.push((Vec3::new(x, relief(kind, x, z) + r * 0.15 + r * squash.y * 0.9 + rd * 0.6, z), rd));
            }
            for _ in 0..160 {
                let (x, z) = (rng.r(0.0, TILE), rng.r(0.0, TILE));
                let r = rng.r(0.0012, 0.003);
                let mat = byte(GROUND, STONE, rng.f());
                let squash = Vec3::new(1.0, rng.r(0.6, 0.9), rng.r(0.8, 1.1));
                lump(&mut b, &ball1, &mut rng, Vec3::new(x, relief(kind, x, z) + r * 0.35, z), r, squash, 0.25, mat);
            }
            for _ in 0..3 {
                let len = rng.r(0.03, 0.09);
                straw(&mut b, &mut rng, &mut pile, len);
            }
        }
    }
    // the dew: every drop a bead of water, a little flattened where it sits
    let mut d = Build::new(&format!("micro dew {kind} {variant}"));
    if pile.dew.is_empty() {
        pile.dew.push((Vec3::new(0.5 * TILE, -LIFT * 0.9, 0.5 * TILE), 0.0003));
    }
    for (c, r) in &pile.dew {
        let first = (d.m.positions.len() / 3) as u32;
        for v in &ball2.0 {
            d.vert(*c + *v * Vec3::new(*r, 0.86 * *r, *r), [0.0, 0.0]);
        }
        for t in &ball2.1 {
            d.tri(first + t[0], first + t[1], first + t[2], 0);
        }
    }
    (b.finish(), pile, d.finish())
}

/// Every micro mesh, PER_KIND for each kind: soil fine, soil coarse, crumbs, the layings.
pub fn meshes() -> Vec<MeshData> {
    let t = std::time::Instant::now();
    let jobs: Vec<(usize, usize)> = (0..KINDS).flat_map(|k| (0..3 + LAYINGS).map(move |p| (k, p))).collect();
    let made: Vec<Vec<MeshData>> = std::thread::scope(|s| {
        let hs: Vec<_> = jobs
            .iter()
            .map(|&(k, p)| {
                s.spawn(move || match p {
                    0 => vec![soil(k, FINE)],
                    1 => vec![soil(k, COARSE)],
                    2 => vec![crumbs(k)],
                    _ => {
                        let (c, _, d) = clutter(k, p as u32 - 3);
                        vec![c, d]
                    }
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // each kind's: soil fine, soil coarse, crumbs, its layings, their dew
    let mut out = Vec::with_capacity(KINDS * PER_KIND);
    let mut dews = Vec::new();
    for (k, mut v) in made.into_iter().enumerate() {
        if v.len() == 2 {
            dews.push(v.pop().unwrap());
        }
        out.push(v.pop().unwrap());
        if (k + 1) % (3 + LAYINGS) == 0 {
            out.append(&mut dews);
        }
    }
    let tris: usize = out.iter().map(|m| m.indices.len() / 3).sum();
    println!("Micro ground: {} meshes, {:.2}M triangles in {:.2}s", out.len(), tris as f64 / 1e6, t.elapsed().as_secs_f32());
    out
}

// ---------------------------------------------------------------- on the globe

/// Cube face and (u, v) of a direction: the inverse of tiles::face_dir.
fn face_uv(d: DVec3) -> (u8, f64, f64) {
    let a = d.abs();
    let (face, p, q) = if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 { (0, d.y / d.x, d.z / d.x) } else { (1, d.y / d.x, -d.z / d.x) }
    } else if a.y >= a.z {
        if d.y > 0.0 { (2, -d.x / d.y, d.z / d.y) } else { (3, -d.x / d.y, -d.z / d.y) }
    } else if d.z > 0.0 {
        (4, d.y / d.z, -d.x / d.z)
    } else {
        (5, -d.y / d.z, -d.x / d.z)
    };
    (face, p.atan() * 4.0 / std::f64::consts::PI, q.atan() * 4.0 / std::f64::consts::PI)
}

/// The micro grid's frame: the tangent plane at the middle of the ~7 km cell of latitude and
/// longitude a point is in. x east, z north (m), through the Earth's centre onto the ground.
/// (Large cells: a new frame is a new grid, and every square near the camera changes at once:
/// its plants, its pebbles, the run of its ripples. With cells of 100 m that was every few
/// seconds of walking. Over 7 km the plane is off the sphere's own measure by a millionth.)
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Frame {
    pub o: DVec3,
    pub e: DVec3,
    pub n: DVec3,
}
impl Frame {
    pub fn at(p: DVec3) -> Frame {
        const CELL: f64 = 1.0 / 16.0;
        let (lat, lon) = tiles::lat_lon(p);
        let la = ((lat / CELL).floor() + 0.5) * CELL;
        let around = (360.0 / CELL * la.to_radians().cos()).round().max(8.0);
        let lo = (((lon + 180.0) / 360.0 * around).floor() + 0.5) / around * 360.0 - 180.0;
        let o = tiles::dir_from_lat_lon(la, lo);
        let e = DVec3::Z.cross(o).normalize();
        Frame { o, e, n: o.cross(e) }
    }
    pub fn local(&self, p: DVec3) -> (f64, f64) {
        let q = p / p.dot(self.o) - self.o;
        (q.dot(self.e) * R_EARTH, q.dot(self.n) * R_EARTH)
    }
    pub fn dir(&self, x: f64, z: f64) -> DVec3 {
        (self.o + self.e * (x / R_EARTH) + self.n * (z / R_EARTH)).normalize()
    }
}

/// A square of micro ground on the Earth: a point of the square (x, y, z in metres: x and z
/// across it from its corner, y up) is at `origin + x_axis x + up y + z_axis z` (ECEF).
#[derive(Clone, Copy)]
pub struct Tile {
    pub origin: DVec3,
    pub x: DVec3,
    pub up: DVec3,
    pub z: DVec3,
    pub kind: u8,
    pub hash: u32,
    /// which laying of its kind lies on it
    pub lay: u8,
}

/// A smooth field over the squares' grid (0..1): value noise, a lattice cell `cell` squares.
fn field(i: i32, j: i32, cell: f32, seed: u32) -> f32 {
    let (x, y) = (i as f32 / cell, j as f32 / cell);
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let at = |a: i32, b: i32| unit(hash3(ix as i32 + a, iy as i32 + b, seed));
    let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
    a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy
}

/// The layings from thin to rank (clutter's variants: 3 nearly bare, 1 thin, 0 middling, 2 deep).
const LUSH: [u8; LAYINGS] = [3, 1, 0, 2];

/// The micro ground's state: the frame in use, and what has been worked out in it.
pub struct Micro {
    frame: Option<Frame>,
    verts: HashMap<(u8, u8, u32, u32), DVec3>,
    blocks: HashMap<(i32, i32), Option<[f32; 5]>>,
    tiles: HashMap<(i32, i32), Option<Tile>>,
}

static STATE: Mutex<Option<Micro>> = Mutex::new(None);
/// The one micro state (the renderer lays the squares from it, the camera stands on it).
pub fn with<R>(f: impl FnOnce(&mut Micro) -> R) -> R {
    let mut g = STATE.lock().unwrap();
    f(g.get_or_insert_with(|| Micro { frame: None, verts: HashMap::new(), blocks: HashMap::new(), tiles: HashMap::new() }))
}

impl Micro {
    /// A vertex of the globe's ground mesh: number (gx, gy) of a face's grid at a tile level.
    fn vertex(&mut self, terrain: &Terrain, face: u8, level: u8, gx: u32, gy: u32) -> DVec3 {
        *self.verts.entry((face, level, gx, gy)).or_insert_with(|| {
            let cells = (1u64 << level) as f64 * (tiles::GRID - 1) as f64;
            let d = tiles::face_dir(face, -1.0 + gx as f64 * 2.0 / cells, -1.0 + gy as f64 * 2.0 / cells);
            let (lat, lon) = tiles::lat_lon(d);
            let spacing = 0.5 * std::f64::consts::PI * R_EARTH / cells;
            d * (R_EARTH + terrain.height_at(lat, lon, spacing).max(0.0) as f64)
        })
    }

    /// The globe's ground under a direction, as it is drawn close up: the triangle of the
    /// finest tile there (tiles.rs build_tile, index_buffer). A point of its plane (on the line
    /// from the Earth's centre along `d`) and its normal.
    pub fn plane(&mut self, terrain: &Terrain, d: DVec3) -> (DVec3, DVec3) {
        let (face, u, v) = face_uv(d);
        let at = |level: u8, w: f64| ((w + 1.0) * 0.5 * (1u64 << level) as f64).floor().clamp(0.0, ((1u64 << level) - 1) as f64) as u32;
        let fine = tiles::MAX_LEVEL_FINE;
        let level = tiles::max_level(TileId { face, level: fine, x: at(fine, u), y: at(fine, v) }, terrain).min(fine);
        let cells = (1u64 << level) as f64 * (tiles::GRID - 1) as f64;
        let (fu, fv) = ((u + 1.0) * 0.5 * cells, (v + 1.0) * 0.5 * cells);
        let (gx, gy) = (fu.floor().clamp(0.0, cells - 1.0), fv.floor().clamp(0.0, cells - 1.0));
        let (fx, fy) = (fu - gx, fv - gy);
        let (gx, gy) = (gx as u32, gy as u32);
        let (b, c) = (self.vertex(terrain, face, level, gx + 1, gy), self.vertex(terrain, face, level, gx, gy + 1));
        let third = if fx + fy <= 1.0 { self.vertex(terrain, face, level, gx, gy) } else { self.vertex(terrain, face, level, gx + 1, gy + 1) };
        let mut n = (b - third).cross(c - third).normalize();
        if n.dot(d) < 0.0 {
            n = -n;
        }
        (d * (third.dot(n) / d.dot(n)), n)
    }

    fn use_frame(&mut self, p: DVec3) -> Frame {
        let f = Frame::at(p);
        if self.frame != Some(f) {
            self.frame = Some(f);
            self.blocks.clear();
            self.tiles.clear();
            if self.verts.len() > 4096 {
                self.verts.clear();
            }
        }
        f
    }

    /// The land cover of a block of 3 x 3 squares (half a metre): the shares of forest floor,
    /// grassland and bare ground, and how near water it is (0 none .. 1 at the water). None:
    /// water, snow, a town.
    /// (and a fifth: 1 in a desert, 2 in a sand sea)
    fn block(&mut self, terrain: &Terrain, f: &Frame, bi: i32, bj: i32) -> Option<[f32; 5]> {
        if let Some(k) = self.blocks.get(&(bi, bj)) {
            return *k;
        }
        let t = 3.0 * TILE as f64;
        let d = f.dir((bi as f64 + 0.5) * t, (bj as f64 + 0.5) * t);
        let (lat, lon) = tiles::lat_lon(d);
        let kind = (|| {
            // (read where the terrain's own cover is: dem.rs cover_warp)
            let (wlat, wlon) = super::dem::cover_warp(lat, lon);
            let c = terrain.cover.fractions(wlat, wlon, 24.0)?;
            let elev = terrain.height(lat, lon);
            if elev <= 0.0 || c[lc::WATER] > 0.4 || c[lc::BUILT] > 0.5 || c[6] > 0.5 || terrain.glo.flat(lat, lon) {
                return None;
            }
            if super::snow::season().is_some_and(|w| super::snow::cover(lat, lon, elev, w) > 0.25) {
                return None;
            }
            let w = [c[lc::TREE] + 0.5 * c[lc::SHRUB], c[lc::GRASS] + c[lc::CROP] + c[lc::WETLAND] + c[lc::MOSS] + 0.5 * c[lc::SHRUB], c[lc::BARE]];
            let sum = w[0] + w[1] + w[2];
            if sum < 0.2 {
                return None;
            }
            Some([w[0] / sum, w[1] / sum, w[2] / sum, ((c[lc::WATER] - 0.01) / 0.3).clamp(0.0, 1.0), if terrain.biome(lat, lon) != 13 { 0.0 } else if super::dem::sand_sea(lat, lon)[3] > 0.5 { 2.0 } else { 1.0 }])
        })();
        self.blocks.insert((bi, bj), kind);
        kind
    }

    /// Square (i, j) of the frame's grid, standing on the globe's ground.
    fn tile(&mut self, terrain: &Terrain, f: &Frame, i: i32, j: i32) -> Option<Tile> {
        if let Some(t) = self.tiles.get(&(i, j)) {
            return *t;
        }
        let t = TILE as f64;
        let tile = (|| {
            let w = self.block(terrain, f, i.div_euclid(3), j.div_euclid(3))?;
            let hash = hash3(i, j, 0x7135_AB01);
            // Towards water the cover thins out square by square and stops: no mown edge.
            if unit(pcg(hash ^ 0x0055_AA11)) < w[3] {
                return None;
            }
            // What the square is: the covers take the ground up between them in stretches of a
            // metre to a few metres with ragged edges (a smooth field over the squares, and each
            // square's own chance), not in squares.
            let r = ((field(i, j, 24.0, 0xB10C) * 0.65 + field(i, j, 7.0, 0xB10D) * 0.35 - 0.5) * 1.7 + 0.5 + (unit(pcg(hash ^ 0x0099_1234)) - 0.5) * 0.3).clamp(0.0, 0.999);
            // (a sand sea is dune sand, all of it)
            let kind: u8 = if w[4] > 1.5 { 3 } else if r < w[0] { 0 } else if r < w[0] + w[1] { 1 } else { 2 };
            let up = f.dir((i as f64 + 0.5) * t, (j as f64 + 0.5) * t);
            // (a dune's ripples stop short of an oasis's lake: the sand at the water is wet and
            // smooth, pond.rs; they end square by square over a few metres)
            if kind == 3 {
                let (lat, lon) = tiles::lat_lon(up);
                if terrain.pond(lat, lon).is_some_and(|p| p.1 < 20.0) && terrain.pond_shore(lat, lon).map_or(true, |d| d < 3.0 + 3.0 * unit(pcg(hash ^ 0x0077_0D0D))) {
                    return None;
                }
            }
            let (p, n) = self.plane(terrain, up);
            // (no micro ground on a cliff)
            // (nor ripples on a dune's slip face: sand that slides is smooth)
            if n.dot(up) < if kind == 3 { 0.875 } else { 0.6 } {
                return None;
            }
            // the square's sides: level directions, sheared onto the ground's slope
            let slope = |h: DVec3| {
                let h = (h - up * h.dot(up)).normalize();
                h - up * (n.dot(h) / n.dot(up))
            };
            let (x, z) = (slope(f.e), slope(f.n));
            // Which laying: ground cover is not even. Rank or deep in stretches of a metre and
            // of a few metres, thin or bare in others (and thin towards water): a smooth field
            // again, the squares along a stretch's edge either way.
            let rank = ((field(i, j, 9.0, 0x1A7) * 0.5 + field(i, j, 31.0, 0x2B9) * 0.5 - 0.5) * 1.8 + 0.5 + (unit(pcg(hash)) - 0.5) * 0.45 - 0.6 * w[3]).clamp(0.0, 0.999);
            // (a desert's bare ground is sand: a pebble here and there, not a gravel bed)
            let rank = if kind == 2 && w[4] > 0.5 { rank * 0.3 } else { rank };
            // (a dune's sand: any of its layings, square by square)
            let lay = if kind == 3 { ((hash >> 9) & 3) as u8 } else { LUSH[((rank * LAYINGS as f32) as usize).min(LAYINGS - 1)] };
            Some(Tile { origin: p - (x + z) * (0.5 * t) + up * LIFT as f64, x, up, z, kind, hash, lay })
        })();
        self.tiles.insert((i, j), tile);
        tile
    }

    /// The ground's surface under a point (ECEF), soil or litter: its distance from the Earth's centre. None
    /// where there is no micro ground.
    pub fn surface(&mut self, terrain: &Terrain, p: DVec3) -> Option<f64> {
        if !enabled() {
            return None;
        }
        let f = self.use_frame(p);
        let (x, z) = f.local(p);
        let t = TILE as f64;
        let (i, j) = ((x / t).floor() as i32, (z / t).floor() as i32);
        let tile = self.tile(terrain, &f, i, j)?;
        let (lx, lz) = (x - i as f64 * t, z - j as f64 * t);
        // (the soil, or the litter lying on it: an ant walks on the leaves)
        let lay = tile.lay as usize;
        let h = relief(tile.kind as usize, lx as f32, lz as f32).max(piles()[tile.kind as usize * LAYINGS + lay].lin(lx as f32, lz as f32));
        let q = tile.origin + tile.x * lx + tile.z * lz + tile.up * h as f64;
        Some(q.length())
    }

    /// The squares within `reach` of the point under the camera, each with how far its middle
    /// is from that point (m).
    pub fn near(&mut self, terrain: &Terrain, cam: DVec3, reach: f32, mut out: impl FnMut(&Tile, f32)) {
        let f = self.use_frame(cam);
        let (x, z) = f.local(cam);
        let t = TILE as f64;
        let r = reach as f64;
        // (a frame's cache is kept small: the camera wanders, the squares behind it are dropped)
        if self.tiles.len() > 60_000 {
            self.tiles.clear();
        }
        for j in ((z - r) / t).floor() as i32..=((z + r) / t).floor() as i32 {
            for i in ((x - r) / t).floor() as i32..=((x + r) / t).floor() as i32 {
                let (dx, dz) = ((i as f64 + 0.5) * t - x, (j as f64 + 0.5) * t - z);
                let d = (dx * dx + dz * dz).sqrt();
                if d > r {
                    continue;
                }
                if let Some(tile) = self.tile(terrain, &f, i, j) {
                    out(&tile, d as f32);
                }
            }
        }
    }
}

/// Where the camera is on the squares' grid, within a square (m east, m north): globe.rchit
/// draws the dune's ripples beyond the squares in step with them.
/// Where the camera is on the ground: metres east and north in the micro ground's frame, each
/// modulo 1024 (main.rgen groundQ: puddles and the rings of rain are fixed to the ground).
pub fn on_ground(cam: DVec3) -> [f32; 2] {
    let (x, z) = Frame::at(cam).local(cam);
    [x.rem_euclid(1024.0) as f32, z.rem_euclid(1024.0) as f32]
}

pub fn in_square(cam: DVec3) -> [f32; 2] {
    let (x, z) = Frame::at(cam).local(cam);
    [x.rem_euclid(TILE as f64) as f32, z.rem_euclid(TILE as f64) as f32]
}

/// The ground under a point as the camera stands on it (distance from the Earth's centre): the
/// micro soil where there is any, the terrain otherwise.
pub fn footing(terrain: &Terrain, p: DVec3) -> f64 {
    with(|m| m.surface(terrain, p)).unwrap_or_else(|| tiles::ground_radius(terrain, p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faces_invert() {
        for face in 0..6u8 {
            for (u, v) in [(0.0, 0.0), (0.7, -0.3), (-0.95, 0.9), (0.31, 0.99)] {
                let d = tiles::face_dir(face, u, v);
                let (f, a, b) = face_uv(d);
                assert_eq!(f, face);
                assert!((a - u).abs() < 1e-12 && (b - v).abs() < 1e-12, "{face}: {u} {v} -> {a} {b}");
            }
        }
    }

    #[test]
    fn frames_invert() {
        let p = tiles::dir_from_lat_lon(52.7003, 23.8507) * (R_EARTH + 160.0);
        let f = Frame::at(p);
        let (x, z) = f.local(p);
        assert!(x.abs() < 4000.0 && z.abs() < 4000.0, "{x} {z}");
        assert!((f.dir(x, z) - p.normalize()).length() < 1e-14);
        // the same frame a few metres on
        assert_eq!(Frame::at(p + f.e * 3.0), f);
    }

    #[test]
    fn the_relief_repeats_and_stays_under_the_lift() {
        for kind in 0..KINDS {
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for k in 0..4000 {
                let (x, z) = (unit(pcg(k)) * TILE, unit(pcg(k + 9000)) * TILE);
                let h = relief(kind, x, z);
                assert!((h - relief(kind, x + TILE, z - TILE)).abs() < 1e-5);
                lo = lo.min(h);
                hi = hi.max(h);
            }
            assert!(lo > -LIFT * 0.6 && hi < LIFT, "{kind}: {lo} .. {hi}");
            assert!(hi - lo > 0.002, "{kind}: flat");
        }
    }

    #[test]
    fn the_meshes_are_whole() {
        let ms = meshes();
        assert_eq!(ms.len(), KINDS * PER_KIND);
        for (i, m) in ms.iter().enumerate() {
            let v = m.positions.len() / 3;
            assert!(m.indices.iter().all(|&k| (k as usize) < v), "{}", m.name);
            assert_eq!(m.normals.len(), m.positions.len());
            assert_eq!(m.uvs.len(), v * 2);
            assert!(m.positions.iter().all(|p| p.is_finite()) && m.normals.iter().all(|p| p.is_finite()), "{}", m.name);
            // (the soil; and a dune's sand, whose layings are soil too)
            if i % PER_KIND < 2 || (i / PER_KIND == 3 && i % PER_KIND != 2) {
                assert_eq!(m.grid as usize * m.grid as usize, v);
            } else {
                assert!(m.grid == 0 && m.materials.len() >= m.indices.len() / 3 && m.materials.len() % 4 == 0);
                // nothing reaches far out of its square or deep under it
                let (lo, hi) = m.bounds();
                assert!(lo.x > -0.2 && hi.x < TILE + 0.2 && lo.y > -2.0 * LIFT && hi.y < 0.3, "{}: {lo} {hi}", m.name);
            }
        }
    }
}
