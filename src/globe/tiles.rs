//! Cube-sphere quadtree: tile ids, cube -> sphere mapping, per-tile terrain meshes and the
//! per-frame selection of which tiles to draw.
//!
//! Coordinates are Earth-centred (ECEF, float64): +X at latitude 0 / longitude 0, +Y at
//! longitude 90 E, +Z the north pole. Tile meshes are float32 relative to the tile centre.

use super::dem::Terrain;
use glam::DVec3;
use std::f64::consts::PI;

pub const R_EARTH: f64 = 6_371_000.0;
/// Vertices per tile side (32 x 32 cells).
pub const GRID: usize = 33;
/// Finest level over ETOPO only: ~610 m tiles, ~19 m cells (the data is ~1.85 km per sample).
pub const MAX_LEVEL: u8 = 14;
/// Finest level over the 30 m data: ~150 m tiles, ~4.8 m cells.
pub const MAX_LEVEL_FINE: u8 = 16;
/// Split a tile while the camera is closer than this many tile edge lengths.
pub const SPLIT_K: f64 = 5.0;
/// Floats per vertex: position (3), normal (3), elevation (m), land cover (3 words of 4 unorm8:
/// tree shrub grass crop | built bare snow water | wetland moss has-data -), texture
/// coordinates in metres (2).
pub const VSTRIDE: usize = 12;
/// Shoreline field after each tile's vertices: one float (cell size m), the water level grid
/// (LEVEL_GRID x LEVEL_GRID floats, m), then FIELD x FIELD bytes of signed distance to the mapped
/// water (globe.rchit; mirrored there).
pub const FIELD: usize = 64;
/// Water level grid nodes per tile side (every 4th vertex): the height of the water surface,
/// bilinear in globe.rchit, so lakes are flat and rivers step down with the land.
pub const LEVEL_GRID: usize = 9;
/// Level grid values with a meaning of their own: no water near this node; the heights are
/// ETOPO's (lake beds, not surfaces), so the field alone decides where water is.
pub const LEVEL_NONE: f32 = -1.0e7;
pub const LEVEL_UNKNOWN: f32 = 1.0e7;
/// Field cells around the tile that are sampled too, so the distances agree across tile edges.
const APRON: usize = 12;
/// Field encoding: byte = 128 + distance in cells x FIELD_SCALE (so +-16 cells).
const FIELD_SCALE: f64 = 8.0;
/// Floats per tile in the vertex buffer: vertices, then the field.
pub const TILE_FLOATS: usize = (GRID * GRID + 4 * GRID) * VSTRIDE + 1 + LEVEL_GRID * LEVEL_GRID + FIELD * FIELD / 4;
/// Texture coordinates repeat every TEX_PERIOD metres (a multiple of every texture repeat).
pub const TEX_PERIOD: f64 = 131_072.0;

#[derive(Clone, Copy, Hash, Eq, PartialEq, Debug, PartialOrd, Ord)]
pub struct TileId {
    pub face: u8,
    pub level: u8,
    pub x: u32,
    pub y: u32,
}

impl TileId {
    pub fn root(face: u8) -> Self {
        TileId { face, level: 0, x: 0, y: 0 }
    }
    pub fn parent(&self) -> Option<TileId> {
        (self.level > 0).then(|| TileId { face: self.face, level: self.level - 1, x: self.x / 2, y: self.y / 2 })
    }
    pub fn children(&self) -> [TileId; 4] {
        let (l, x, y) = (self.level + 1, self.x * 2, self.y * 2);
        [
            TileId { face: self.face, level: l, x, y },
            TileId { face: self.face, level: l, x: x + 1, y },
            TileId { face: self.face, level: l, x, y: y + 1 },
            TileId { face: self.face, level: l, x: x + 1, y: y + 1 },
        ]
    }
    /// Cube-face coordinates of the tile's corner and its size, in [-1, 1].
    pub fn uv(&self) -> (f64, f64, f64) {
        let s = 2.0 / (1u64 << self.level) as f64;
        (-1.0 + self.x as f64 * s, -1.0 + self.y as f64 * s, s)
    }
    /// Tile edge length on the sphere (m).
    pub fn edge(&self) -> f64 {
        0.5 * PI * R_EARTH / (1u64 << self.level) as f64
    }
    pub fn center_dir(&self) -> DVec3 {
        let (u, v, s) = self.uv();
        face_dir(self.face, u + 0.5 * s, v + 0.5 * s)
    }
}

/// Cube face + (u, v) in [-1, 1] -> unit direction. Equal-angle warp (tan) keeps cells similar in
/// size across the face.
pub fn face_dir(face: u8, u: f64, v: f64) -> DVec3 {
    let (a, b) = ((u * PI / 4.0).tan(), (v * PI / 4.0).tan());
    let p = match face {
        0 => DVec3::new(1.0, a, b),
        1 => DVec3::new(-1.0, -a, b),
        2 => DVec3::new(-a, 1.0, b),
        3 => DVec3::new(a, -1.0, b),
        4 => DVec3::new(-b, a, 1.0),
        _ => DVec3::new(b, a, -1.0),
    };
    p.normalize()
}

pub fn lat_lon(d: DVec3) -> (f64, f64) {
    let d = d.normalize();
    (d.z.clamp(-1.0, 1.0).asin().to_degrees(), d.y.atan2(d.x).to_degrees())
}

pub fn dir_from_lat_lon(lat: f64, lon: f64) -> DVec3 {
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    DVec3::new(la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin())
}

/// Ground radius at a direction: sea level over the oceans, terrain on land.
pub fn ground_radius(terrain: &Terrain, d: DVec3) -> f64 {
    let (lat, lon) = lat_lon(d);
    R_EARTH + terrain.height(lat, lon).max(0.0) as f64
}

/// Deepest level for a tile: finer where the 30 m data is.
pub fn max_level(id: TileId, terrain: &Terrain) -> u8 {
    if id.level < 8 {
        return MAX_LEVEL_FINE; // big tiles: decide further down
    }
    let (u, v, s) = id.uv();
    let mut b = [f64::MAX, f64::MIN, f64::MAX, f64::MIN];
    for (a, c) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)] {
        let (lat, lon) = lat_lon(face_dir(id.face, u + a * s, v + c * s));
        b = [b[0].min(lat), b[1].max(lat), b[2].min(lon), b[3].max(lon)];
    }
    if terrain.fine_in(b[0], b[1], b[2], b[3]) {
        MAX_LEVEL_FINE
    } else {
        MAX_LEVEL
    }
}

/// Squared distance transform of one row (Felzenszwalb & Huttenlocher): d[q] = min_p (q - p)^2 + f[p].
fn edt(f: &mut [f64], tmp: &mut [f64]) {
    let n = f.len();
    let (mut v, mut z) = (vec![0usize; n], vec![0f64; n + 1]);
    let mut k = 0usize;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    let sect = |q: usize, p: usize, f: &[f64]| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64));
    for q in 1..n {
        let mut s = sect(q, v[k], f);
        while s <= z[k] {
            k -= 1;
            s = sect(q, v[k], f);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, out) in tmp.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        *out = (q as f64 - v[k] as f64).powi(2) + f[v[k]];
    }
    f.copy_from_slice(&tmp[..n]);
}

/// The shoreline field and water levels of a tile.
///
/// The mapped water (ESA WorldCover permanent water, or where there is none, ETOPO below sea level)
/// gives the water bodies; the 30 m DSM gives their surface height: the level grid (a low
/// percentile of the ground height over the mapped water around each node, the sea at 0). Water
/// is drawn where the water is mapped and the ground lies below its level, so the field is the
/// signed distance (cells; + land, - water) to the edge of that drawn water: the shoreline
/// follows the terrain, and globe.rchit's shallows fade towards the shore that is seen. Exact
/// Euclidean distance between the cell centres of the other kind, minus half a cell, so the zero
/// line runs between land and water cells and bilinear filtering draws it smooth.
fn water_field(id: TileId, terrain: &Terrain) -> (f32, Vec<f32>, Vec<u8>) {
    let (u0, v0, s) = id.uv();
    let m = FIELD + 2 * APRON;
    let step = s / FIELD as f64;
    let cell_m = id.edge() / FIELD as f64;
    let spacing = id.edge() / (GRID - 1) as f64; // the mesh's: the same height source
    let coarse = spacing > 400.0; // ETOPO heights: lake beds, not surfaces
    let mut mapped = vec![false; m * m];
    // (how far each cell is from a small desert lake's shore, pond.rs: m, NaN where none)
    let mut pond_sd = vec![f32::NAN; m * m];
    let mut ll = vec![(0.0, 0.0); m * m];
    let mut clock = std::time::Instant::now();
    for b in 0..m {
        for a in 0..m {
            let d = face_dir(id.face, u0 + (a as f64 - APRON as f64 + 0.5) * step, v0 + (b as f64 - APRON as f64 + 0.5) * step);
            let (lat, lon) = lat_lon(d);
            ll[b * m + a] = (lat, lon);
            // (and where the heights have the flat of a water body that the land cover maps as
            // land: a reservoir drawn down when the land cover was mapped, full in the heights.
            // Its bed is not in the data: the ground there is the water's surface, so it is water.)
            // (only with mapped water near it: a desert pan or a salt flat is as level as a
            // lake in the heights, and was drawn as blue pools in the sand)
            // (a small desert lake has its own shore, a curve: pond.rs)
            let frac = terrain.cover.water_frac(lat, lon, cell_m);
            // (asked only by tiles fine enough to show its shape: a far tile's cells find some
            // water over half a country, and every one of them had the land round it looked
            // through for lakes)
            if cell_m <= 40.0 && frac.is_some_and(|f| f > 0.03) && terrain.pond(lat, lon).is_some_and(|p| p.1 < 30.0) {
                mapped[b * m + a] = terrain.pond_shape(lat, lon) > 0.5;
                pond_sd[b * m + a] = terrain.pond_shore(lat, lon).unwrap_or(f32::NAN);
                continue;
            }
            mapped[b * m + a] = match frac.map(|f| f > 0.5) {
                // (in a desert the map's small waters are dune shadow and dark rock: only water
                // that the heights have level too, or that is a body of some size (an oasis's
                // lake: dem.rs water_body), is water there. And
                // a tarn among permanent snow is under it.)
                Some(true) if !coarse && terrain.etopo.height(lat, lon) > 1.0 && ((terrain.biome(lat, lon) == 13 && !terrain.glo.flat(lat, lon) && !terrain.water_body(lat, lon) && !(cell_m <= 40.0 && terrain.pond(lat, lon).is_some_and(|p| p.1 < 15.0))) || terrain.cover.share(lat, lon, 80.0, 2, 6) > 0.2) => false,
                Some(w) => w || (!coarse && terrain.glo.flatness(lat, lon) > 0.5 && terrain.cover.share(lat, lon, 900.0, 3, super::landcover::WATER) > 0.03),
                None => terrain.etopo.height(lat, lon) < 0.0,
            };
        }
    }
    lap(0, &mut clock);
    let lg = LEVEL_GRID;
    let any_mapped = mapped.iter().any(|w| *w);
    let (levels, wet) = if !any_mapped {
        (vec![LEVEL_NONE; lg * lg], mapped)
    } else if coarse {
        (vec![LEVEL_UNKNOWN; lg * lg], mapped)
    } else {
        // (a small desert lake is level whatever the heights have under it: pond.rs)
        let h: Vec<f32> = ll
            .iter()
            .zip(&mapped)
            .map(|(&(lat, lon), w)| {
                let h = terrain.height_at(lat, lon, spacing);
                if !*w || h <= 1.0 || cell_m > 40.0 {
                    return h;
                }
                match terrain.pond(lat, lon) {
                    Some((level, d)) if d < 15.0 => level,
                    _ => h,
                }
            })
            .collect();
        // Water does not lie on a slope. The land cover maps a mountain's shadow as water (dark
        // in the satellite's picture, as water is): pools hung on a rock face. Ground that
        // rises more than 1 in 3 over ten metres is not water, whatever the map says.
        let k = ((10.0 / cell_m).round() as usize).clamp(1, APRON.max(1));
        let steep: Vec<bool> = (0..m * m)
            .map(|c| {
                let (a, b) = (c % m, c / m);
                if !mapped[c] || h[c] <= 0.5 {
                    return false;
                }
                let at = |a: usize, b: usize| h[b.min(m - 1) * m + a.min(m - 1)];
                let (dx, dy) = (at(a + k, b) - at(a.saturating_sub(k), b), at(a, b + k) - at(a, b.saturating_sub(k)));
                let run = 2.0 * k as f32 * cell_m as f32;
                (dx * dx + dy * dy).sqrt() / run > 0.33
            })
            .collect();
        for c in 0..m * m {
            if steep[c] {
                mapped[c] = false;
            }
        }
        lap(1, &mut clock);
        let levels = water_levels(&mapped, &h);
        lap(2, &mut clock);
        // the drawn water: mapped, with the ground below the level (bilinear between the nodes)
        let span = (FIELD / (lg - 1)) as f64;
        let level_at = |a: usize, b: usize| -> f32 {
            let f = |c: usize| ((c as f64 - APRON as f64 + 0.5) / span).clamp(0.0, (lg - 1) as f64);
            let (fx, fy) = (f(a), f(b));
            let (i, j) = ((fx.floor() as usize).min(lg - 2), (fy.floor() as usize).min(lg - 2));
            let (tx, ty) = ((fx - i as f64) as f32, (fy - j as f64) as f32);
            let l = |i: usize, j: usize| levels[j * lg + i];
            let (p, q, r, t) = (l(i, j), l(i + 1, j), l(i, j + 1), l(i + 1, j + 1));
            if p.min(q).min(r).min(t) < -1e6 {
                return p.max(q).max(r).max(t);
            }
            let top = p + (q - p) * tx;
            let bot = r + (t - r) * tx;
            top + (bot - top) * ty
        };
        let wet: Vec<bool> = (0..m * m).map(|c| mapped[c] && h[c] < level_at(c % m, c / m) + WATER_TOL).collect();
        (levels, wet)
    };
    let any_wet = wet.iter().any(|w| *w);
    let any_dry = wet.iter().any(|w| !*w);
    clock = std::time::Instant::now();
    let mut out = vec![0u8; FIELD * FIELD];
    if !(any_wet && any_dry) {
        // all land or all water: saturated
        out.fill(if any_wet { 0 } else { 255 });
        return (cell_m as f32, levels, out);
    }
    // squared distance to the nearest cell of the other kind (Felzenszwalb's 1D transforms, once
    // per kind): exact Euclidean on the grid
    let dist = |target: bool| -> Vec<f64> {
        let inf = 1e12;
        let mut f: Vec<f64> = wet.iter().map(|w| if *w == target { 0.0 } else { inf }).collect();
        let mut tmp = vec![0.0; m];
        for y in 0..m {
            edt(&mut f[y * m..(y + 1) * m], &mut tmp);
        }
        let mut col = vec![0.0; m];
        for x in 0..m {
            for y in 0..m {
                col[y] = f[y * m + x];
            }
            edt(&mut col, &mut tmp);
            for y in 0..m {
                f[y * m + x] = col[y];
            }
        }
        f
    };
    let to_water = dist(true);
    let to_land = dist(false);
    for y in 0..FIELD {
        for x in 0..FIELD {
            let c = (y + APRON) * m + x + APRON;
            let mut sd = if wet[c] { -(to_land[c].sqrt() - 0.5) } else { to_water[c].sqrt() - 0.5 };
            // (a small desert lake's shore is a curve, and the distance to it is known exactly
            // near it: counted from the cells that are water and those that are not, the shore
            // ran in facets a few cells long, and stepped where a finer tile met a coarser)
            if pond_sd[c].is_finite() {
                let near = 1.0 - ((pond_sd[c].abs() as f64 - 5.0) / 5.0).clamp(0.0, 1.0);
                sd += (pond_sd[c] as f64 / cell_m - sd) * near;
            }
            out[y * FIELD + x] = (128.0 + sd * FIELD_SCALE).round().clamp(0.0, 255.0) as u8;
        }
    }
    lap(3, &mut clock);
    (cell_m as f32, levels, out)
}

/// Mapped water whose ground lies up to this far above the level is still water (DSM noise).
const WATER_TOL: f32 = 0.3;

/// Thread time by stage of making a terrain tile (ns), for the benchmark's worker line: the
/// field's places and mapped water, its heights, its water levels, its distances; the mesh's
/// heights, its land cover.
pub static STAGE_NS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
fn lap(stage: usize, t: &mut std::time::Instant) {
    STAGE_NS[stage].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *t = std::time::Instant::now();
}

/// Time spent on shoreline fields (ns), for the benchmark's worker line.
pub static FIELD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct TileMesh {
    pub id: TileId,
    pub center: DVec3,
    /// GRID^2 surface vertices then 4 * GRID skirt vertices, VSTRIDE floats each.
    pub verts: Vec<f32>,
}

/// Build a tile: positions from ETOPO (oceans at sea level, flagged as water), normals from the
/// neighbouring samples (one sample beyond the edge, so they match across tiles), and skirts
/// hanging below the edges that hide the cracks between tiles of different levels.
pub fn build_tile(id: TileId, terrain: &Terrain) -> TileMesh {
    let (u0, v0, s) = id.uv();
    let n = GRID;
    let step = s / (n - 1) as f64;
    let m = n + 2; // with a one-sample apron
    let mut pos = vec![DVec3::ZERO; m * m];
    let mut elev = vec![0f32; m * m];
    let mut clock = std::time::Instant::now();
    for j in 0..m {
        for i in 0..m {
            let d = face_dir(id.face, u0 + (i as f64 - 1.0) * step, v0 + (j as f64 - 1.0) * step);
            let (lat, lon) = lat_lon(d);
            let e = terrain.height_at(lat, lon, id.edge() / (n - 1) as f64);
            elev[j * m + i] = e;
            pos[j * m + i] = d * (R_EARTH + e.max(0.0) as f64);
        }
    }
    lap(4, &mut clock);
    let center = id.center_dir() * R_EARTH;
    // land cover per vertex, averaged over the vertex's footprint
    let cell = id.edge() / (n - 1) as f64;
    let pack = |f: &[f32]| u32::from_le_bytes([(f[0] * 255.0 + 0.5) as u8, (f[1] * 255.0 + 0.5) as u8, (f[2] * 255.0 + 0.5) as u8, (f[3] * 255.0 + 0.5) as u8]);
    let mut cover = vec![[0u32; 3]; m * m];
    for j in 1..m - 1 {
        for i in 1..m - 1 {
            let c = j * m + i;
            let (lat, lon) = lat_lon(pos[c]);
            // (over 24 m at the least and over two of the mesh's cells, and read where dem.rs
            // cover_warp has it. One sample of the 10 m squares a vertex drew every edge along
            // the squares' sides, in steps; and cover that changes from one vertex to the next
            // shows the mesh's own triangles as diamonds. This way it changes over a few
            // vertices, and globe.rchit's noise draws the edge inside that.)
            let (wlat, wlon) = super::dem::cover_warp(lat, lon);
            if let Some(f) = terrain.cover.fractions_k(wlat, wlon, (2.2 * cell).max(24.0), 3) {
                // the last byte: the biome number (biomes.rs), picks the ground scans (globe.rchit),
                // and in its upper four bits the sub-biome's lower four (forest.rs SUBS). The byte
                // before it says that there is land cover here at all: its top bit, set; its lower
                // seven bits carry the sub-biome's upper seven, so 2048 sub-biomes fit (globe.rchit
                // reads the flag from each vertex's top bit, as it read the whole byte before).
                let (class, sub) = terrain.region(lat, lon);
                let sub = sub as u32;
                let biome = (class as u32 & 15 | (sub & 15) << 4) as f32 / 255.0;
                let flag = (128 | (sub >> 4).min(127)) as f32 / 255.0;
                cover[c] = [pack(&f[0..4]), pack(&f[4..8]), pack(&[f[8], f[9], flag, biome])];
            }
        }
    }
    lap(5, &mut clock);
    // texture coordinates: arc length along the cube face (m), relative to a multiple of
    // TEX_PERIOD near the tile so they stay small and continuous within the tile
    let arc = std::f64::consts::FRAC_PI_4 * R_EARTH;
    let (bu, bv) = ((u0 * arc / TEX_PERIOD).floor() * TEX_PERIOD, (v0 * arc / TEX_PERIOD).floor() * TEX_PERIOD);
    let tex = |i: usize, j: usize| [((u0 + i as f64 * step) * arc - bu) as f32, ((v0 + j as f64 * step) * arc - bv) as f32];
    let mut verts = Vec::with_capacity((n * n + 4 * n) * VSTRIDE);
    let push = |verts: &mut Vec<f32>, p: DVec3, nrm: DVec3, e: f32, c: [u32; 3], uv: [f32; 2]| {
        let q = p - center;
        verts.extend_from_slice(&[
            q.x as f32,
            q.y as f32,
            q.z as f32,
            nrm.x as f32,
            nrm.y as f32,
            nrm.z as f32,
            e,
            f32::from_bits(c[0]),
            f32::from_bits(c[1]),
            f32::from_bits(c[2]),
            uv[0],
            uv[1],
        ]);
    };
    let mut normals = vec![DVec3::ZERO; n * n];
    for j in 0..n {
        for i in 0..n {
            let c = (j + 1) * m + i + 1;
            let du = pos[c + 1] - pos[c - 1];
            let dv = pos[c + m] - pos[c - m];
            let mut nrm = du.cross(dv).normalize();
            if nrm.dot(pos[c]) < 0.0 {
                nrm = -nrm;
            }
            normals[j * n + i] = nrm;
            push(&mut verts, pos[c], nrm, elev[c], cover[c], tex(i, j));
        }
    }
    // skirts: the edge vertices again, lowered
    let drop = id.edge() * 0.03 + 30.0;
    let edge_vertex = |k: usize, side: usize| -> (usize, usize) {
        match side {
            0 => (k, 0),
            1 => (n - 1, k),
            2 => (n - 1 - k, n - 1),
            _ => (0, n - 1 - k),
        }
    };
    for side in 0..4 {
        for k in 0..n {
            let (i, j) = edge_vertex(k, side);
            let c = (j + 1) * m + i + 1;
            let p = pos[c] - pos[c].normalize() * drop;
            push(&mut verts, p, normals[j * n + i], elev[c], cover[c], tex(i, j));
        }
    }
    // the shoreline field (globe.rchit reads it after the vertices)
    let tf = std::time::Instant::now();
    let (cell_m, levels, field) = water_field(id, terrain);
    FIELD_NS.fetch_add(tf.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    verts.push(cell_m);
    verts.extend(levels);
    verts.extend(field.chunks_exact(4).map(|b| f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))));
    debug_assert_eq!(verts.len(), TILE_FLOATS);
    TileMesh { id, center, verts }
}

/// The water surface height on the LEVEL_GRID nodes from the field cells (with the apron, so
/// neighbouring tiles see the same water at their shared edge): a low percentile of the ground
/// height `h` over the `mapped` water within one node spacing, the sea at 0; nodes without water
/// nearby take their neighbours' level, LEVEL_NONE if there is none.
fn water_levels(mapped: &[bool], h: &[f32]) -> Vec<f32> {
    let lg = LEVEL_GRID;
    let m = FIELD + 2 * APRON;
    let span = FIELD / (lg - 1); // field cells between nodes
    let mut lv = vec![f32::NAN; lg * lg];
    let mut s = Vec::with_capacity((2 * span + 1) * (2 * span + 1));
    for ny in 0..lg {
        for nx in 0..lg {
            s.clear();
            // the node sits on the corner between cells (APRON + n*span - 1) and (APRON + n*span)
            let (cx, cy) = (APRON + nx * span, APRON + ny * span);
            for y in cy - span..(cy + span).min(m) {
                for x in cx - span..(cx + span).min(m) {
                    if mapped[y * m + x] {
                        s.push(h[y * m + x]);
                    }
                }
            }
            if !s.is_empty() {
                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let l = s[s.len() / 4];
                lv[ny * lg + nx] = if l < 1.0 { 0.0 } else { l };
            }
        }
    }
    // fill the nodes without water from their neighbours
    for _ in 0..2 * lg {
        if !lv.iter().any(|v| v.is_nan()) {
            break;
        }
        let prev = lv.clone();
        for ny in 0..lg {
            for nx in 0..lg {
                if !prev[ny * lg + nx].is_nan() {
                    continue;
                }
                let (mut sum, mut k) = (0.0, 0.0);
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (x, y) = (nx as i32 + dx, ny as i32 + dy);
                    if x >= 0 && y >= 0 && (x as usize) < lg && (y as usize) < lg {
                        let v = prev[y as usize * lg + x as usize];
                        if !v.is_nan() {
                            sum += v;
                            k += 1.0;
                        }
                    }
                }
                if k > 0.0 {
                    lv[ny * lg + nx] = sum / k;
                }
            }
        }
    }
    lv.iter().map(|v| if v.is_nan() { LEVEL_NONE } else { *v }).collect()
}

/// Shared index buffer for every tile (same topology): the grid, then the four skirts.
pub fn index_buffer() -> Vec<u32> {
    let n = GRID as u32;
    let mut idx = Vec::new();
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let a = j * n + i;
            let (b, c, d) = (a + 1, a + n, a + n + 1);
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    let surf = |i: u32, j: u32| j * n + i;
    let edge = |k: u32, side: u32| -> u32 {
        match side {
            0 => surf(k, 0),
            1 => surf(n - 1, k),
            2 => surf(n - 1 - k, n - 1),
            _ => surf(0, n - 1 - k),
        }
    };
    for side in 0..4u32 {
        let base = n * n + side * n;
        for k in 0..n - 1 {
            let (a, b) = (edge(k, side), edge(k + 1, side));
            let (sa, sb) = (base + k, base + k + 1);
            idx.extend_from_slice(&[a, sa, b, b, sa, sb]);
        }
    }
    idx
}

/// Tile selection for one frame. `resident(id)` tells whether a tile is on the GPU. Returns the
/// tiles to draw (each covering its area once) and the missing tiles to request, nearest first.
/// And the resident tiles that are passed over as beyond the horizon: they are in use too. A
/// tile is split only while its four are here; where all four lie over the horizon none is
/// drawn, and given up as stale they were asked for and made again every few seconds.
pub fn select(cam: DVec3, resident: &dyn Fn(TileId) -> bool, terrain: &Terrain) -> (Vec<TileId>, Vec<(f64, TileId)>, Vec<TileId>) {
    let mut draw = Vec::new();
    let mut want = Vec::new();
    let mut hidden = Vec::new();
    for f in 0..6 {
        visit(TileId::root(f), cam, resident, terrain, &mut draw, &mut want, &mut hidden);
    }
    want.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    (draw, want, hidden)
}

pub fn tile_distance(id: TileId, cam: DVec3) -> f64 {
    let c = id.center_dir() * R_EARTH;
    let bound = id.edge() * 0.75 + 9_000.0f64.min(id.edge());
    ((cam - c).length() - bound).max(0.0)
}

/// Behind the planet (over the horizon, with room for mountains sticking up beyond it)?
pub fn over_horizon(id: TileId, cam: DVec3) -> bool {
    let r = cam.length();
    if r <= R_EARTH + 100.0 {
        return false;
    }
    let theta = cam.normalize().dot(id.center_dir()).clamp(-1.0, 1.0).acos();
    let alpha = id.edge() * 0.75 / R_EARTH;
    let horizon = ((R_EARTH - 500.0) / r).clamp(-1.0, 1.0).acos() + (R_EARTH / (R_EARTH + 9_000.0)).acos();
    theta - alpha > horizon
}

fn visit(id: TileId, cam: DVec3, resident: &dyn Fn(TileId) -> bool, terrain: &Terrain, draw: &mut Vec<TileId>, want: &mut Vec<(f64, TileId)>, hidden: &mut Vec<TileId>) {
    if id.level > 1 && over_horizon(id, cam) {
        if resident(id) {
            hidden.push(id);
        }
        return;
    }
    let d = tile_distance(id, cam);
    // (finer tiles that are all here stay a tenth further out than they are asked for: at the
    // distance itself a tile and its four changed places with every step back and forth)
    let near = d < SPLIT_K * id.edge();
    let split = d < 1.1 * SPLIT_K * id.edge() && id.level < MAX_LEVEL_FINE && id.level < max_level(id, terrain);
    if split {
        let kids = id.children();
        let missing: Vec<TileId> = kids.iter().copied().filter(|k| !resident(*k)).collect();
        if missing.is_empty() {
            for k in kids {
                visit(k, cam, resident, terrain, draw, want, hidden);
            }
            return;
        }
        if near {
            for k in missing {
                want.push((tile_distance(k, cam), k));
            }
        }
    }
    if resident(id) {
        draw.push(id);
    } else {
        want.push((d, id));
        // The ground is never left out while its tile is made: the finer tiles that are here
        // stand in for it. (Moving off or climbing, a coarser tile is wanted that was given up
        // while its finer ones were drawn, and until it came back there was a hole in the land.)
        below(id, resident, draw, 3);
    }
}

/// The resident tiles under `id`, the coarsest of them, down to `depth` levels.
fn below(id: TileId, resident: &dyn Fn(TileId) -> bool, draw: &mut Vec<TileId>, depth: u32) {
    if id.level >= MAX_LEVEL_FINE {
        return;
    }
    for k in id.children() {
        if resident(k) {
            draw.push(k);
        } else if depth > 1 {
            below(k, resident, draw, depth - 1);
        }
    }
}
