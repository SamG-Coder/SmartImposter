//! Terrain elevation for the globe: Copernicus DEM GLO-30 (1 arc-second, ~30 m) wherever its tiles
//! are in assets/earth/glo30, NOAA ETOPO 2022 (60") everywhere else (open ocean, where GLO-30
//! publishes no tiles, and the seafloor).
//!
//! GLO-30 tiles are 1 x 1 degree, 3600 rows by 3600 columns below 50 degrees latitude, fewer
//! columns towards the poles (2400 / 1800 / 1200 / 720 / 360), pixel-is-point: pixel (i, j) of
//! tile N46 E008 sits at lat 47 - j / 3600, lon 8 + i / w.
//!
//! The whole planet is ~26,000 tiles, so nothing is loaded up front: the published GeoTIFFs are
//! converted once to a compact `.dem` file (half-metre int16, gradient-predicted residuals,
//! deflate: ~4.5x smaller than the GeoTIFF; `--convert-dem`, tools/fetch_earth.py does it while downloading), and tiles are
//! decoded on first use by the workers and kept in an LRU of RESIDENT tiles.

use super::etopo::{decode_tiff_f32, Etopo};
use super::landcover::LandCover;
use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Rows per tile (1 arc-second) at every latitude.
const ROWS: i64 = 3600;
const MAGIC: &[u8; 8] = b"SIDEM2\0\0";
/// Decoded tiles kept in memory (up to 26 MB each).
const RESIDENT: usize = 160;

/// Columns of the GLO-30 tile whose south edge is at `lat`.
pub fn cols_at(lat: i32) -> i64 {
    // the band is set by the tile's latitude nearest the equator
    let a = if lat >= 0 { lat } else { -lat - 1 };
    match a {
        0..=49 => 3600,
        50..=59 => 2400,
        60..=69 => 1800,
        70..=79 => 1200,
        80..=84 => 720,
        _ => 360,
    }
}

fn tile_name_coords(name: &str) -> Option<(i32, i32)> {
    // Copernicus_DSM_COG_10_N46_00_E008_00_DEM.tif
    let p: Vec<&str> = name.split('_').collect();
    let ns = p.iter().position(|s| (s.starts_with('N') || s.starts_with('S')) && s.len() == 3)?;
    let lat: i32 = p[ns][1..].parse().ok()?;
    let lat = if p[ns].starts_with('S') { -lat } else { lat };
    let ew = p.iter().position(|s| (s.starts_with('E') || s.starts_with('W')) && s.len() == 4)?;
    let lon: i32 = p[ew][1..].parse().ok()?;
    let lon = if p[ew].starts_with('W') { -lon } else { lon };
    Some((lat, lon))
}

/// Convert a published GLO-30 GeoTIFF to `.dem` next to it; returns the new path.
pub fn convert_tif(tif: &Path) -> Result<PathBuf> {
    let name = tif.file_name().unwrap_or_default().to_string_lossy().to_string();
    let (lat, lon) = tile_name_coords(&name).with_context(|| format!("not a GLO tile name: {name}"))?;
    let bytes = std::fs::read(tif).with_context(|| format!("reading {}", tif.display()))?;
    let (w, h, v) = decode_tiff_f32(&bytes)?;
    if h as i64 != ROWS || w as i64 != cols_at(lat) {
        bail!("{name}: {w} x {h}, expected {} x {ROWS}", cols_at(lat));
    }
    // half-metre steps, stored as the residual of the gradient predictor left + up - up-left
    // (small numbers deflate well)
    let q: Vec<i16> = v.iter().map(|x| (x * 2.0).round().clamp(-32767.0, 32767.0) as i16).collect();
    let mut deltas = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            deltas.push(q[y * w + x].wrapping_sub(predict(&q, w, x, y)));
        }
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    z.write_all(bytemuck::cast_slice(&deltas))?;
    let body = z.finish()?;
    let mut out = Vec::with_capacity(24 + body.len());
    out.extend_from_slice(MAGIC);
    for v in [w as u32, h as u32, lat as u32, lon as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&body);
    let dem = tif.with_extension("dem");
    let part = tif.with_extension("dem.part");
    std::fs::write(&part, out)?;
    std::fs::rename(&part, &dem)?;
    Ok(dem)
}

/// `--convert-dem a.tif b.tif ...`: convert in parallel and delete each GeoTIFF once its `.dem`
/// is written.
pub fn convert_cli(paths: &[String]) -> Result<()> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let next = AtomicU64::new(0);
    let failed = AtomicU64::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(paths.len().max(1)) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                let Some(p) = paths.get(i) else { break };
                match convert_tif(Path::new(p)) {
                    Ok(_) => {
                        let _ = std::fs::remove_file(p);
                    }
                    Err(e) => {
                        eprintln!("convert {p}: {e:#}");
                        failed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    match failed.into_inner() {
        0 => Ok(()),
        n => bail!("{n} of {} tiles failed", paths.len()),
    }
}

/// Gradient predictor from the already known neighbours (0 outside the tile).
#[inline]
fn predict(q: &[i16], w: usize, x: usize, y: usize) -> i16 {
    let at = |x: usize, y: usize| q[y * w + x] as i32;
    let l = if x > 0 { at(x - 1, y) } else { 0 };
    let u = if y > 0 { at(x, y - 1) } else { 0 };
    let ul = if x > 0 && y > 0 { at(x - 1, y - 1) } else { 0 };
    (l + u - ul) as i16
}

struct Tile {
    w: i64,
    /// half metres, row-major, row 0 at the north edge
    data: Vec<i16>,
}

fn load_dem(path: &Path) -> Result<Tile> {
    let b = std::fs::read(path)?;
    if b.len() < 24 || &b[..8] != MAGIC {
        bail!("not a .dem file");
    }
    let u = |k: usize| u32::from_le_bytes([b[8 + 4 * k], b[9 + 4 * k], b[10 + 4 * k], b[11 + 4 * k]]);
    let (w, h) = (u(0) as usize, u(1) as usize);
    let mut raw = Vec::with_capacity(w * h * 2);
    flate2::read::ZlibDecoder::new(&b[24..]).read_to_end(&mut raw)?;
    if raw.len() != w * h * 2 {
        bail!("truncated");
    }
    let mut data: Vec<i16> = bytemuck::pod_collect_to_vec(&raw);
    for y in 0..h {
        for x in 0..w {
            let p = predict(&data, w, x, y);
            data[y * w + x] = data[y * w + x].wrapping_add(p);
        }
    }
    Ok(Tile { w: w as i64, data })
}

struct Slot {
    tile: OnceLock<Option<Arc<Tile>>>,
    used: AtomicU64,
}

/// A worker's recent tiles by key (a ring, with the next slot to replace).
type RecentTiles = ([((i32, i32), Option<Arc<Tile>>); 4], usize);

thread_local! {
    /// Each worker's recent tiles, held and read in place: a sample touches no shared counter
    /// (13 workers cloning one tile's Arc per sample made the cache line bounce between cores).
    static LAST: std::cell::RefCell<RecentTiles> =
        std::cell::RefCell::new((std::array::from_fn(|_| ((i32::MIN, 0), None)), 0));
}

/// A worker's recent nodes of a lattice field (`Terrain::lattice`): direct-mapped by the node.
type Nodes = Vec<(i64, i64, f32)>;
const NODES: usize = 16384;

thread_local! {
    /// The tree cover and the wetness round the lattice nodes this worker has asked for lately.
    static FIELDS: std::cell::RefCell<[Nodes; 2]> = std::cell::RefCell::new([vec![(i64::MIN, 0, 0.0); NODES], vec![(i64::MIN, 0, 0.0); NODES]]);
}

pub struct Glo30 {
    dir: PathBuf,
    /// tiles on disk
    index: HashSet<(i32, i32)>,
    slots: Mutex<HashMap<(i32, i32), Arc<Slot>>>,
    clock: AtomicU64,
}

impl Glo30 {
    /// Index the `.dem` tiles (GeoTIFFs without one are converted first, and kept).
    pub fn load(dir: &Path) -> Result<Self> {
        let t = std::time::Instant::now();
        let mut index = HashSet::new();
        let mut tifs = Vec::new();
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                let Some(c) = tile_name_coords(&name) else { continue };
                if name.ends_with("_DEM.dem") {
                    index.insert(c);
                } else if name.ends_with("_DEM.tif") && !e.path().with_extension("dem").exists() {
                    tifs.push((c, e.path()));
                }
            }
        }
        if !tifs.is_empty() {
            println!("GLO-30: converting {} GeoTIFFs to .dem ...", tifs.len());
            let done: Vec<Option<(i32, i32)>> = std::thread::scope(|s| {
                let hs: Vec<_> = tifs
                    .iter()
                    .map(|(c, p)| {
                        s.spawn(move || match convert_tif(p) {
                            Ok(_) => Some(*c),
                            Err(e) => {
                                eprintln!("GLO-30 {}: {e:#}", p.display());
                                None
                            }
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            index.extend(done.into_iter().flatten());
        }
        if !index.is_empty() {
            println!("Copernicus GLO-30: {} tiles indexed ({:.1}s)", index.len(), t.elapsed().as_secs_f32());
        }
        Ok(Glo30 { dir: dir.to_path_buf(), index, slots: Mutex::new(HashMap::new()), clock: AtomicU64::new(0) })
    }

    pub fn has(&self, lat: i32, lon: i32) -> bool {
        self.index.contains(&(lat, lon))
    }

    fn path(&self, (lat, lon): (i32, i32)) -> PathBuf {
        let ns = if lat >= 0 { 'N' } else { 'S' };
        let ew = if lon >= 0 { 'E' } else { 'W' };
        self.dir.join(format!("Copernicus_DSM_COG_10_{ns}{:02}_00_{ew}{:03}_00_DEM.dem", lat.abs(), lon.abs()))
    }

    /// The decoded tile, loading it on first use (concurrent callers wait for the same load).
    /// Read from tile `key` (in this worker's cache, or loaded into it).
    fn with_tile<R>(&self, key: (i32, i32), f: impl FnOnce(&Tile) -> R) -> Option<R> {
        let mut f = Some(f);
        let hit = LAST.with(|l| {
            let l = l.borrow();
            l.0.iter().find(|e| e.0 == key).and_then(|e| e.1.as_ref()).map(|t| (f.take().unwrap())(t))
        });
        if hit.is_some() {
            return hit;
        }
        let t = self.tile(key)?;
        let r = (f.take().unwrap())(&t);
        LAST.with(|l| {
            let mut l = l.borrow_mut();
            let i = l.1;
            l.0[i] = (key, Some(t));
            l.1 = (i + 1) % 4;
        });
        Some(r)
    }

    fn tile(&self, key: (i32, i32)) -> Option<Arc<Tile>> {
        if !self.index.contains(&key) {
            return None;
        }
        let slot = {
            let mut m = self.slots.lock().unwrap();
            if !m.contains_key(&key) && m.len() >= RESIDENT {
                // drop the least recently used decoded tile
                if let Some(old) = m.iter().filter(|(_, s)| s.tile.get().is_some()).min_by_key(|(_, s)| s.used.load(Ordering::Relaxed)).map(|(k, _)| *k) {
                    m.remove(&old);
                }
            }
            m.entry(key).or_insert_with(|| Arc::new(Slot { tile: OnceLock::new(), used: AtomicU64::new(0) })).clone()
        };
        slot.used.store(self.clock.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
        let t = slot
            .tile
            .get_or_init(|| match load_dem(&self.path(key)) {
                Ok(t) => Some(Arc::new(t)),
                Err(e) => {
                    eprintln!("GLO-30 {}: {e:#}", self.path(key).display());
                    None
                }
            })
            .clone()?;
        Some(t)
    }

    /// The stored sample nearest a place (half metres); None where its tile is missing.
    fn raw(&self, lat: f64, lon: f64) -> Option<i16> {
        let r = (((90.0 - lat) * ROWS as f64).floor() as i64).clamp(0, 180 * ROWS - 1);
        let tlat = (89 - r.div_euclid(ROWS)) as i32;
        let w = cols_at(tlat);
        let c = (((lon + 180.0) * w as f64).floor() as i64).rem_euclid(360 * w);
        self.with_tile((tlat, (c.div_euclid(w) - 180) as i32), |t| t.data[(r.rem_euclid(ROWS) * t.w + c.rem_euclid(w)) as usize])
    }

    /// Is the ground here the flat of a water body? GLO-30 gives a lake or reservoir one height
    /// all over (the radar gets no echo off still water, and the surface is filled in level);
    /// real ground is never the same to the half metre over 150 m each way. So: land above the
    /// sea whose 5 x 5 stored samples round the place are all one value.
    pub fn flat(&self, lat: f64, lon: f64) -> bool {
        let Some(v) = self.raw(lat, lon) else { return false };
        if v <= 0 {
            return false;
        }
        let step = 1.0 / ROWS as f64;
        let wide = step / lat.to_radians().cos().max(0.2);
        (-2..=2).all(|j| (-2..=2).all(|i| self.raw(lat + j as f64 * step, lon + i as f64 * wide) == Some(v)))
    }

    /// `flat` as a smooth figure (0..1): between the four stored samples round a place, so the
    /// edge of a water body found this way (where it passes 0.5) runs between the samples, not
    /// along their 30 m squares.
    pub fn flatness(&self, lat: f64, lon: f64) -> f32 {
        let step = 1.0 / ROWS as f64;
        let fy = (90.0 - lat) * ROWS as f64 - 0.5;
        let r0 = fy.floor();
        let tlat = (89 - (r0 as i64).div_euclid(ROWS)).clamp(-90, 89) as i32;
        let wide = 1.0 / cols_at(tlat) as f64;
        let fx = (lon + 180.0) / wide - 0.5;
        let c0 = fx.floor();
        let (ty, tx) = ((fy - r0) as f32, (fx - c0) as f32);
        let at = |j: f64, i: f64| self.flat(90.0 - (r0 + j + 0.5) * step, (c0 + i + 0.5) * wide - 180.0) as u32 as f32;
        let (a, b, c, d) = (at(0.0, 0.0), at(0.0, 1.0), at(1.0, 0.0), at(1.0, 1.0));
        if a + b + c + d == 0.0 {
            return 0.0;
        }
        (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty
    }

    /// Elevation (m), bicubic (Catmull-Rom); None where a needed tile is missing. Rows are 1"
    /// apart everywhere; each row is interpolated at its own tile's column spacing, so tiles of
    /// different widths (above 50 degrees) join without seams.
    pub fn height(&self, lat: f64, lon: f64) -> Option<f32> {
        self.height_slope(lat, lon).map(|h| h.0)
    }

    /// `height`, and how steep the ground is there (rise over run): the same curve's slope.
    pub fn height_slope(&self, lat: f64, lon: f64) -> Option<(f32, f32)> {
        let cr = |p0: f32, p1: f32, p2: f32, p3: f32, t: f32| {
            p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
        };
        // (the curve's rate of change, per sample)
        let dcr = |p0: f32, p1: f32, p2: f32, p3: f32, t: f32| 0.5 * (p2 - p0) + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) + 1.5 * t * t * (3.0 * (p1 - p2) + p3 - p0);
        let mut drows = [0f32; 4];
        let fy = (90.0 - lat) * ROWS as f64;
        let y0 = fy.floor();
        let ty = (fy - y0) as f32;
        let y0 = y0 as i64;
        let mut rows = [0f32; 4];
        for (k, dy) in (-1..=2).enumerate() {
            let r = (y0 + dy).clamp(0, 180 * ROWS - 1);
            let tlat = (89 - r.div_euclid(ROWS)) as i32;
            let j = r.rem_euclid(ROWS);
            let w = cols_at(tlat);
            let fx = (lon + 180.0) * w as f64;
            let x0 = fx.floor();
            let tx = (fx - x0) as f32;
            let x0 = x0 as i64;
            let cols = [-1i64, 0, 1, 2].map(|dx| (x0 + dx).rem_euclid(360 * w));
            let key = |c: i64| (tlat, (c.div_euclid(w) - 180) as i32);
            let mut p = [0f32; 4];
            if key(cols[0]) == key(cols[3]) {
                // the usual case: the row's four samples in one tile, one cache lookup
                self.with_tile(key(cols[0]), |t| {
                    for m in 0..4 {
                        p[m] = t.data[(j * t.w + cols[m].rem_euclid(w)) as usize] as f32 * 0.5;
                    }
                })?;
            } else {
                for m in 0..4 {
                    p[m] = self.with_tile(key(cols[m]), |t| t.data[(j * t.w + cols[m].rem_euclid(w)) as usize] as f32 * 0.5)?;
                }
            }
            rows[k] = cr(p[0], p[1], p[2], p[3], tx);
            // (per metre east: a column is 1 / w of a degree of longitude)
            drows[k] = dcr(p[0], p[1], p[2], p[3], tx) * w as f32 / (111_320.0 * (lat.to_radians().cos() as f32).max(0.05));
        }
        let east = cr(drows[0], drows[1], drows[2], drows[3], ty);
        let south = dcr(rows[0], rows[1], rows[2], rows[3], ty) * ROWS as f32 / 111_320.0;
        Some((cr(rows[0], rows[1], rows[2], rows[3], ty), (east * east + south * south).sqrt()))
    }
}

fn hash3(x: i64, y: i64, z: i64) -> f32 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ (z as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// Smooth value noise in space (0..1), one cell a unit.
pub(crate) fn noise3(p: glam::DVec3) -> f32 {
    let c = p.floor();
    let f = (p - c).as_vec3();
    let u = f * f * (glam::Vec3::splat(3.0) - 2.0 * f);
    let (x, y, z) = (c.x as i64, c.y as i64, c.z as i64);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = l(hash3(x, y, z), hash3(x + 1, y, z), u.x);
    let x10 = l(hash3(x, y + 1, z), hash3(x + 1, y + 1, z), u.x);
    let x01 = l(hash3(x, y, z + 1), hash3(x + 1, y, z + 1), u.x);
    let x11 = l(hash3(x, y + 1, z + 1), hash3(x + 1, y + 1, z + 1), u.x);
    l(l(x00, x10, u.y), l(x01, x11, u.y), u.z)
}

/// The relief that 30 m heights do not have (m, about zero): the curve through them is a
/// smooth sheet, and real ground under a slope is cut by gullies, stepped by outcrops and
/// heaped into hummocks. Added to the heights everywhere they are asked for (the mesh, the
/// trees, the camera), fixed to the Earth: creased valleys 150 m and 64 m apart and bumps of
/// 28 m, as strong as the ground is steep (none on a plain or a lake, a few decimetres on
/// rolling pasture, metres on a mountainside). Heights `spacing` metres apart leave out the
/// relief they are too far apart to show.
fn relief(lat: f64, lon: f64, slope: f32, spacing: f64) -> f32 {
    let t = ((slope - 0.012) / 0.32).clamp(0.0, 1.0);
    let steep = t * t * (3.0 - 2.0 * t);
    if steep <= 0.0 {
        return 0.0;
    }
    // (a dune has no gullies or outcrops: the wind keeps its sand a smooth sheet)
    let steep = steep * (1.0 - sand_sea(lat, lon)[3]);
    if steep <= 0.0 {
        return 0.0;
    }
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    let p = glam::DVec3::new(la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()) * super::tiles::R_EARTH;
    let mut h = 0.0;
    for (k, (wave, weight)) in [(150.0f64, 1.0f32), (64.0, 0.5), (28.0, 0.22)].into_iter().enumerate() {
        // (cells a fifth of the wave apart show it; two fifths apart do not)
        let keep = 1.0 - (((spacing / wave) as f32 - 0.2) / 0.2).clamp(0.0, 1.0);
        if keep <= 0.0 {
            continue;
        }
        let v = noise3(p / wave + glam::DVec3::splat(17.3 * k as f64));
        // the two larger: creases along their lows (gullies between rounded spurs)
        let f = if k < 2 { 2.0 * (2.0 * v - 1.0).abs() - 1.0 } else { 2.0 * v - 1.0 };
        h += weight * keep * f;
    }
    2.8 * steep * h
}

/// Where the land cover is read for a place: off it by up to a dozen metres, by a smooth field
/// fixed to the Earth (wanders 46 m and 13 m long). The land cover is 10 m squares: read
/// straight, the edge of every wood, moor, scree and snowfield ran along the squares' sides in
/// steps. Bent this way an edge wanders as it does on the ground.
pub fn cover_warp(lat: f64, lon: f64) -> (f64, f64) {
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    let p = glam::DVec3::new(la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()) * super::tiles::R_EARTH;
    let n = |wave: f64, o: f64| noise3(p / wave + glam::DVec3::splat(o)) as f64 - 0.5;
    let east = 26.0 * n(46.0, 11.3) + 10.0 * n(13.0, 47.1);
    let north = 26.0 * n(46.0, 91.7) + 10.0 * n(13.0, 5.9);
    (lat + north / 111_320.0, lon + east / (111_320.0 * la.cos().max(0.05)))
}

/// The great sand seas: centre (lat, lon), half-extent (degrees of latitude, of longitude), and
/// the colour of their sand (linear albedo: a Munsell 2.5YR 5/8 red sand is 0.50, 0.165, 0.058;
/// figures that look right as screen colours are far too grey as these). The land cover has an erg as "bare", the same as a
/// gravel plain or a rock plateau; where the dunes are is not in the data, so it is listed.
const SAND_SEAS: [([f64; 2], [f64; 2], [f32; 3]); 24] = [
    ([-24.9, 15.3], [2.4, 1.0], [0.50, 0.165, 0.058]),   // Namib Sand Sea: iron-red
    ([20.0, 50.5], [4.6, 6.2], [0.52, 0.235, 0.088]),    // Rub' al Khali
    ([28.3, 41.0], [1.4, 2.6], [0.50, 0.20, 0.078]),    // An Nafud
    ([21.9, 58.8], [0.9, 0.55], [0.50, 0.245, 0.10]),   // Wahiba Sands
    ([31.0, 7.5], [2.0, 2.6], [0.57, 0.35, 0.155]),     // Grand Erg Oriental
    ([30.3, 0.8], [1.4, 2.6], [0.57, 0.34, 0.15]),     // Grand Erg Occidental
    ([26.5, -3.5], [2.0, 3.2], [0.57, 0.35, 0.155]),    // Erg Chech, Erg Iguidi
    ([31.15, -4.0], [0.2, 0.15], [0.55, 0.25, 0.09]),  // Erg Chebbi
    ([27.3, 12.0], [0.9, 2.1], [0.56, 0.31, 0.13]),    // Idehan Ubari
    ([24.8, 13.2], [1.2, 1.4], [0.56, 0.30, 0.125]),    // Idehan Murzuq
    ([26.5, 26.0], [2.6, 1.4], [0.60, 0.41, 0.21]),    // Great Sand Sea
    ([18.5, 12.5], [1.9, 2.6], [0.57, 0.35, 0.16]),    // Tenere, Erg of Bilma
    ([38.9, 82.5], [1.7, 5.2], [0.42, 0.34, 0.22]),    // Taklamakan: pale, grey-yellow
    ([40.0, 102.3], [0.9, 1.3], [0.48, 0.34, 0.19]),   // Badain Jaran
    ([30.0, 59.2], [0.8, 0.6], [0.45, 0.30, 0.16]),    // Rig-e Yalan (Lut)
    ([-25.5, 137.5], [1.6, 1.9], [0.38, 0.09, 0.04]),  // Simpson Desert: red
    ([32.0, -114.2], [0.45, 0.75], [0.50, 0.36, 0.21]), // Gran Desierto de Altar
    ([32.95, -115.1], [0.28, 0.28], [0.50, 0.36, 0.21]), // Algodones Dunes
    ([32.82, -106.28], [0.2, 0.15], [0.72, 0.72, 0.69]), // White Sands: gypsum
    ([37.75, -105.55], [0.07, 0.08], [0.40, 0.31, 0.21]), // Great Sand Dunes
    ([36.6, -117.1], [0.04, 0.05], [0.50, 0.40, 0.26]), // Mesquite Flat (Death Valley)
    ([-2.55, -43.0], [0.25, 0.45], [0.70, 0.68, 0.60]), // Lencois Maranhenses
    ([-14.3, -75.72], [0.55, 0.22], [0.55, 0.41, 0.25]), // Ica (Huacachina)
    ([40.0, 93.2], [0.55, 1.7], [0.50, 0.40, 0.27]),    // Kumtag (Dunhuang, Crescent Lake)
];

/// The sand sea a place lies in: its sand's colour, and how far in (0 outside .. 1).
pub fn sand_sea(lat: f64, lon: f64) -> [f32; 4] {
    let mut best = [0.0f32; 4];
    for (c, r, col) in SAND_SEAS {
        let d = (((lat - c[0]) / r[0]).powi(2) + ((lon - c[1]) / r[1]).powi(2)).sqrt() as f32;
        let k = ((1.0 - d) / 0.15).clamp(0.0, 1.0);
        let k = k * k * (3.0 - 2.0 * k);
        if k > best[3] {
            best = [col[0], col[1], col[2], k];
        }
    }
    best
}

/// All elevation sources.
pub struct Terrain {
    pub etopo: Etopo,
    pub glo: Glo30,
    pub cover: LandCover,
    pub biomes: Option<super::biomes::Biomes>,
    use_sub_biomes: bool,
    /// Small desert lakes found so far (pond.rs).
    pub ponds: super::pond::Ponds,
}

impl Terrain {
    pub fn load(root: &Path) -> Result<Self> {
        Ok(Terrain {
            etopo: Etopo::load(&root.join("etopo"))?,
            glo: Glo30::load(&root.join("glo30"))?,
            cover: LandCover::load(&root.join("worldcover"))?,
            biomes: super::biomes::Biomes::load(&root.join("ecoregions"))?,
            use_sub_biomes: std::env::var_os("SI_NO_SUB").is_none(),
            ponds: Default::default(),
        })
    }

    /// RESOLVE class plus the local vegetation index used by both tiles and plants.
    pub fn region(&self, lat: f64, lon: f64) -> (u8, u8) {
        let Some(map) = &self.biomes else { return (0, 0) };
        let (b, sub) = map.vegetation_region(lat, lon);
        // A small tropical island beyond the map's coastal search radius.
        let b = if b == 0 && lat.abs() < 23.5 { super::biomes::TROPICAL_MOIST } else { b };
        (b, if self.use_sub_biomes { sub } else { 0 })
    }

    pub fn biome(&self, lat: f64, lon: f64) -> u8 {
        // Relief and water classification need the mapped climate even
        // where neighbouring stands overlap in the vegetation layer.
        let Some(map) = &self.biomes else { return 0 };
        let b = map.region(lat, lon).0;
        if b == 0 && lat.abs() < 23.5 { super::biomes::TROPICAL_MOIST } else { b }
    }

    /// Is the sea round a place the clear water of a tropical ocean island (0..1): in the
    /// tropics, with deep ocean (over 1000 m) most of the way round at 20 and 45 km? The lagoon
    /// of an atoll or a high island's reef, not the shelf sea off a continent (Florida Bay, the
    /// Gulf of Carpentaria: green and turbid).
    pub fn clear_sea(&self, lat: f64, lon: f64) -> f32 {
        let s = |e0: f32, e1: f32, x: f32| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let tropic = 1.0 - s(24.0, 31.0, lat.abs() as f32);
        if tropic <= 0.0 {
            return 0.0;
        }
        let mut deep = 0.0;
        for r in [20_000.0f64, 45_000.0] {
            for k in 0..8 {
                let a = k as f64 * std::f64::consts::FRAC_PI_4 + r;
                let (la, lo) = (lat + r * a.cos() / 111_320.0, lon + r * a.sin() / (111_320.0 * lat.to_radians().cos().max(0.2)));
                // Avoid a colour step when a sample crosses the shelf.
                deep += s(700.0, 1300.0, -self.etopo.height(la, lo));
            }
        }
        tropic * s(0.2, 0.55, deep / 16.0)
    }

    /// A land cover figure that changes slowly over the ground, read as a smooth field: its
    /// value at the nodes of a lattice `step` degrees apart (worked out once per node and worker,
    /// kept), bilinear between them. The same for a place whoever asks, at any tile level: tiles
    /// agree along their edges. (Asked for per height sample, the 144 land cover reads of a 120 m
    /// average were most of the time a terrain or tree tile took to make.)
    fn lattice(&self, which: usize, scale: i64, step: f64, lat: f64, lon: f64, node: impl Fn(f64, f64) -> f32) -> f32 {
        let (fy, fx) = (lat / step, lon / step);
        let (y0, x0) = (fy.floor(), fx.floor());
        let (ty, tx) = ((fy - y0) as f32, (fx - x0) as f32);
        let at = |iy: i64, ix: i64| -> f32 {
            // (the lattice's scale is part of a node's name: its row, above the bits a row uses)
            let row = iy + (scale << 40);
            let slot = (((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (ix as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)) >> 50) as usize % NODES;
            if let Some(v) = FIELDS.with(|f| {
                let e = f.borrow()[which][slot];
                (e.0 == row && e.1 == ix).then_some(e.2)
            }) {
                return v;
            }
            let v = node(iy as f64 * step, ix as f64 * step);
            FIELDS.with(|f| f.borrow_mut()[which][slot] = (row, ix, v));
            v
        };
        let (y0, x0) = (y0 as i64, x0 as i64);
        let (a, b, c, d) = (at(y0, x0), at(y0, x0 + 1), at(y0 + 1, x0), at(y0 + 1, x0 + 1));
        (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty
    }

    /// The tree cover round a place (0..1), for heights `spacing` metres apart: over the ~120 m
    /// round it for close samples, over twice as much for every doubling of the spacing past
    /// 40 m (far terrain asks about a wider piece of ground, and reads coarser land cover for
    /// it: the cost of a height stays the same at every distance).
    pub fn canopy(&self, lat: f64, lon: f64, spacing: f64) -> f32 {
        let k = (spacing / 40.0).log2().ceil().clamp(0.0, 5.0) as i64;
        let scale = (1i64 << k) as f64;
        let step = scale * 80.0 / 111_320.0;
        self.lattice(0, k, step, lat, lon, |la, lo| self.cover.share(la, lo, 120.0 * scale, 3, super::landcover::TREE))
    }

    /// How wet the ground is round a place, for places `spacing` metres apart: the share of
    /// water and wetland in the ~60 m round it (twice as much for every doubling of the spacing
    /// past 30 m, as `canopy`).
    pub fn wetness(&self, lat: f64, lon: f64, spacing: f64) -> f32 {
        let k = (spacing / 30.0).log2().ceil().clamp(0.0, 6.0) as i64;
        let scale = (1i64 << k) as f64;
        self.lattice(1, k, scale * 40.0 / 111_320.0, lat, lon, |la, lo| {
            self.cover.share(la, lo, 60.0 * scale, 3, super::landcover::WATER) + self.cover.share(la, lo, 60.0 * scale, 3, 8)
        })
    }

    /// Elevation (m): 30 m data where its tiles exist, ETOPO elsewhere. GLO-30 flattens the sea to
    /// exactly 0; there ETOPO's seafloor is used instead.
    ///
    /// GLO-30 is a surface model: the radar's echo comes off the top of what covers the ground,
    /// and over a forest that is the canopy (the mangroves at Oleta River read 8-13 m on ground
    /// that lies 1-2 m above the bay). The globe grows its own trees, so the 30 m heights are
    /// lowered by the biome's typical canopy excess times the tree cover there (WorldCover): the
    /// trees stand on the ground, a forest is not a raised carpet that slopes into the water under
    /// its trees, and their trunks meet the waterline. Land stays above the water it borders.
    pub fn height(&self, lat: f64, lon: f64) -> f32 {
        self.height_for(lat, lon, 0.0)
    }

    /// `height` for samples `spacing` metres apart (the canopy is taken off over a piece of
    /// ground that fits the spacing).
    fn height_for(&self, lat: f64, lon: f64, spacing: f64) -> f32 {
        let h = self.height_land(lat, lon, spacing);
        // (a small desert lake lies level, and the ground round it eases down to its shore:
        // pond.rs)
        if spacing <= 45.0 && h > 0.0 {
            if let Some((level, d)) = self.pond(lat, lon) {
                let s = ((d - 4.6) / 46.0).clamp(0.0, 1.0);
                return level + (h - level) * s * s * (3.0 - 2.0 * s);
            }
        }
        h
    }

    /// `height_for` as the data have it, before a lake is laid level in it.
    fn height_land(&self, lat: f64, lon: f64, spacing: f64) -> f32 {
        let coarse = self.etopo.height(lat, lon);
        match self.glo.height_slope(lat, lon) {
            Some((fine, slope)) if !(fine == 0.0 && coarse < 0.0) => {
                if fine <= 0.0 {
                    return fine;
                }
                let fine = fine + relief(lat, lon, slope, spacing);
                // (a sand sea's dunes have their crests back: `crest`)
                let fine = if spacing < 90.0 {
                    let sea = sand_sea(lat, lon)[3];
                    if sea > 0.0 { fine + sea * (1.0 - ((spacing as f32 - 60.0) / 30.0).clamp(0.0, 1.0)) * self.crest(lat, lon, fine) } else { fine }
                } else {
                    fine
                };
                // (the cover of the ~120 m around, squared: the radar's 30 m cells only rise to the
                // canopy over closed forest; a clump in a meadow, or a forest's edge, barely shows
                // in them, and taking its full height off dug a pit under it)
                let tree = self.canopy(lat, lon, spacing);
                if tree <= 0.0 {
                    return fine;
                }
                (fine - tree * tree * canopy_excess(self.biome(lat, lon), lat)).max(fine.min(0.5))
            }
            _ => coarse,
        }
    }

    /// How much higher a dune's crest stands than the 30 m heights have it (m). A dune's crest
    /// is an edge: the windward slope runs up to it and the slip face falls from it at the sand's
    /// angle of rest. Heights 30 m apart with a curve through them round that edge off over
    /// 60 m. Either side of the crest the slopes are still there in the data: each is carried on
    /// in a straight line from 55 m off, north and south and east and west, and where both lines
    /// from opposite sides pass over the rounded top, the lower of the two is the dune's own
    /// surface. Only where one of them is steep: on the flats between dunes it leaves the
    /// heights' own noise alone.
    fn crest(&self, lat: f64, lon: f64, h0: f32) -> f32 {
        const R: f64 = 55.0;
        const D: f64 = 20.0;
        let m = 1.0 / 111_320.0;
        let c = lat.to_radians().cos().max(0.05);
        let at = |dn: f64, de: f64| self.glo.height(lat + dn * m, lon + de * m / c);
        let mut lift = 0.0f32;
        for (n, e) in [(1.0, 0.0), (0.0, 1.0)] {
            let side = |s: f64| -> Option<(f32, f32)> {
                let a = at(s * R * n, s * R * e)?;
                let b = at(s * (R + D) * n, s * (R + D) * e)?;
                Some((a + (a - b) * (R / D) as f32, (a - b).abs() / D as f32))
            };
            if let (Some((p, gp)), Some((q, gq))) = (side(1.0), side(-1.0)) {
                let steep = ((gp.max(gq) - 0.2) / 0.25).clamp(0.0, 1.0);
                // (the edge rounded over a few metres: the ground's mesh has a vertex every
                // 5 m, and an edge finer than that it draws as a saw)
                let k = 5.0f32;
                let t = (0.5 + 0.5 * (q - p) / k).clamp(0.0, 1.0);
                let low = q + (p - q) * t - k * t * (1.0 - t);
                lift = lift.max((low - h0) * steep * steep * (3.0 - 2.0 * steep));
            }
        }
        lift.clamp(0.0, 14.0)
    }

    /// Mapped water in a desert: is it a body of water (an oasis's lake, a reservoir), and not
    /// the specks that dune shadow and dark rock leave in the map? The 60 m round it, or
    /// round a place 45 m to any side (so that a lake keeps its shore), is all but all water.
    pub fn water_body(&self, lat: f64, lon: f64) -> bool {
        let m = 45.0 / 111_320.0;
        let c = lat.to_radians().cos().max(0.05);
        [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)].iter().any(|(n, e)| self.cover.share(lat + n * m, lon + e * m / c, 60.0, 3, super::landcover::WATER) > 0.8)
    }

    /// Is this a dune's crest (sand.rs)? How much `crest` lifts it (m), and the way its slip
    /// face falls (unit: north, east): the steepest of eight ways down, if it is steep enough
    /// to be one.
    pub fn crest_point(&self, lat: f64, lon: f64) -> Option<(f32, f64, f64)> {
        if sand_sea(lat, lon)[3] < 0.5 {
            return None;
        }
        let h0 = self.glo.height(lat, lon)?;
        let lift = self.crest(lat, lon, h0);
        if lift < 1.2 {
            return None;
        }
        let m = 1.0 / 111_320.0;
        let c = lat.to_radians().cos().max(0.05);
        let mut best = (0.0f32, 0.0, 0.0);
        for k in 0..8 {
            let a = k as f64 * std::f64::consts::FRAC_PI_4;
            let (n, e) = (a.cos(), a.sin());
            let drop = h0 + lift - self.glo.height(lat + 45.0 * n * m, lon + 45.0 * e * m / c)?;
            if drop > best.0 {
                best = (drop, n, e);
            }
        }
        (best.0 > 0.3 * 45.0).then_some((lift, best.1, best.2))
    }

    /// Elevation for points `spacing` metres apart: the 30 m data only where the points are close
    /// enough to show it; coarser samples (far terrain, the planet-wide tiles) read ETOPO, without
    /// decoding a 26 MB tile for a sample every few kilometres.
    pub fn height_at(&self, lat: f64, lon: f64, spacing: f64) -> f32 {
        if spacing > 400.0 {
            self.etopo.height(lat, lon)
        } else {
            self.height_for(lat, lon, spacing)
        }
    }

    /// Is any of the 30 m data inside this lat / lon box?
    pub fn fine_in(&self, lat0: f64, lat1: f64, lon0: f64, lon1: f64) -> bool {
        if self.glo.index.is_empty() {
            return false;
        }
        let (a0, a1) = (lat0.floor() as i32, (lat1.ceil() as i32 - 1).max(lat0.floor() as i32));
        let (o0, o1) = (lon0.floor() as i32, (lon1.ceil() as i32 - 1).max(lon0.floor() as i32));
        if (a1 - a0 + 1) * (o1 - o0 + 1) > 4096 || o1 - o0 > 180 {
            return true; // huge box (or across the date line): refine and decide further down
        }
        (a0..=a1).any(|a| (o0..=o1).any(|o| self.glo.has(a, o)))
    }
}

/// How far above the ground a surface model (GLO-30, X-band radar) reads over closed forest of a
/// biome (m): about two thirds of the canopy height (the radar enters the crowns a little).
fn canopy_excess(biome: u8, lat: f64) -> f32 {
    use super::biomes as b;
    match biome {
        b::MANGROVES => 8.0,
        b::FLOODED if lat.abs() < 31.0 => 9.0,
        b::FLOODED => 10.0,
        b::TROPICAL_MOIST => 20.0,
        b::TROPICAL_DRY | b::TROPICAL_CONIFER => 13.0,
        b::TEMPERATE_BROADLEAF => 15.0,
        b::TEMPERATE_CONIFER => 18.0,
        b::BOREAL => 11.0,
        b::MONTANE => 9.0,
        b::SAVANNA | b::MEDITERRANEAN | b::TEMPERATE_GRASSLAND => 6.0,
        b::TUNDRA | b::DESERT => 3.0,
        _ => 8.0,
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// `cargo test --release bench_heights -- --ignored --nocapture`: what a height costs, and
    /// each part of it (needs assets/earth).
    #[test]
    #[ignore]
    fn bench_heights() {
        let t = Terrain::load(Path::new("assets/earth")).unwrap();
        let pts: Vec<(f64, f64)> = (0..200_000).map(|k| (-37.05 + 0.02 * ((k * 7919) % 1000) as f64 / 1000.0, 145.90 + 0.02 * ((k * 104729) % 1000) as f64 / 1000.0)).collect();
        let time = |name: &str, f: &dyn Fn(f64, f64) -> f32| {
            let mut s = 0.0f32;
            for &(a, b) in &pts[..2000] {
                s += f(a, b);
            }
            let c = std::time::Instant::now();
            for &(a, b) in &pts {
                s += f(a, b);
            }
            println!("{name:>10}: {:6.0} ns  ({s})", c.elapsed().as_nanos() as f64 / pts.len() as f64);
        };
        time("etopo", &|a, b| t.etopo.height(a, b));
        time("glo", &|a, b| t.glo.height(a, b).unwrap_or(0.0));
        time("canopy", &|a, b| t.canopy(a, b, 0.0));
        time("canopy 150", &|a, b| t.canopy(a, b, 150.0));
        time("height 150", &|a, b| t.height_at(a, b, 150.0));
        time("biome", &|a, b| t.biome(a, b) as f32);
        time("height", &|a, b| t.height(a, b));
        time("water", &|a, b| t.cover.water_frac(a, b, 2.4).unwrap_or(0.0));
        time("frac30", &|a, b| t.cover.fractions(a, b, 30.0).map(|f| f[0]).unwrap_or(0.0));
    }
}
