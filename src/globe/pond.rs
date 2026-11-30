//! Small lakes in a desert: an oasis's lagoon.
//!
//! The 30 m heights give a large lake one height all over, but not a small one: over a lagoon
//! of 200 m the radar's cells take in the palms and houses on its shore, and the "water" in
//! them slopes by several metres. Water was drawn only where that ground lay under the level,
//! so an oval lagoon came out as a crooked channel along its lowest side.
//!
//! Here each small body of mapped water in a desert is found whole (the land cover's 10 m
//! pixels that touch), and given one level: a low one of the heights over it. The ground
//! inside it lies at that level, and the ground round it eases down to the shore over some
//! 50 m (dem.rs `height_for`), as a hollow with a lake in it does. tiles.rs `water_field`
//! draws all of it as water.
//!
//! Its shore is not the pixels' staircase: the pixels are blurred over some 12 m and the
//! shore runs where that passes a half (`pond_shape`), a curve.
//!
//! What is not such a lake: the specks that dune shadow and dark rock leave in the map (too
//! small, or not solid), water that hangs on a slope (its heights differ too much), a river
//! (long and thin), and lakes too large to need it.

use super::dem::Terrain;
use super::landcover::{group, WATER};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, RwLock};

/// The land cover's pixels per degree.
const PX: f64 = 12_000.0;
/// A pixel's side (m, north to south).
const CELL_M: f32 = 111_320.0 / PX as f32;
/// Pixels round a lake that know how far it is.
const RING: i32 = 6;
/// The land is looked through in squares of this many pixels, as it is asked about.
const REGION: i32 = 64;
/// A lake of more pixels than this (1.7 km2) is not looked at: the heights have it level.
const MOST: usize = 20_000;

#[derive(Default)]
pub struct Ponds {
    /// Squares looked through, and whether they are desert.
    regions: RwLock<HashMap<(i32, i32), bool>>,
    /// The pixels of each lake and of the ring round it: its level (m), how far it is (m),
    /// and how much of the pixels round it are the lake's (0..1, blurred: `pond_shape`).
    cells: RwLock<HashMap<(i32, i32), (f32, f32, f32)>>,
    /// One thread looks at a time; the pixels of the water that is no lake.
    scan: Mutex<HashSet<(i32, i32)>>,
}

impl Terrain {
    /// The small desert lake at or near a place: its level (m) and how far the place is from
    /// its water (m, 0 inside it, up to some 55).
    pub fn pond(&self, lat: f64, lon: f64) -> Option<(f32, f32)> {
        let (fy, fx) = ((90.0 - lat) * PX - 0.5, (lon + 180.0) * PX - 0.5);
        let (y0, x0) = (fy.floor() as i32, fx.floor() as i32);
        let region = (y0.div_euclid(REGION), x0.div_euclid(REGION));
        let known = self.ponds.regions.read().unwrap().get(&region).copied();
        let desert = match known {
            Some(d) => d,
            None => self.pond_scan(region),
        };
        if !desert {
            return None;
        }
        let cells = self.ponds.cells.read().unwrap();
        if cells.is_empty() {
            return None;
        }
        let far = (RING as f32 + 1.0) * CELL_M;
        let (ty, tx) = ((fy - y0 as f64) as f32, (fx - x0 as f64) as f32);
        let (mut d, mut best) = (0.0, (far, 0.0));
        for (dy, wy) in [(0, 1.0 - ty), (1, ty)] {
            for (dx, wx) in [(0, 1.0 - tx), (1, tx)] {
                let (level, dist, _) = cells.get(&(y0 + dy, x0 + dx)).copied().unwrap_or((0.0, far, 0.0));
                d += dist * wy * wx;
                if dist < best.0 {
                    best = (dist, level);
                }
            }
        }
        (best.0 < far && d < far - 0.01).then_some((best.1, d))
    }

    /// How much a place is in the lake that `pond` has near it (0..1): over a half is water.
    /// The pixels' blurred shares, on a smooth curve through them (a cubic B-spline), so the
    /// shore has no corners.
    pub fn pond_shape(&self, lat: f64, lon: f64) -> f32 {
        let (fy, fx) = ((90.0 - lat) * PX - 0.5, (lon + 180.0) * PX - 0.5);
        let (y0, x0) = (fy.floor() as i32, fx.floor() as i32);
        let w = |t: f32| [(1.0 - t).powi(3) / 6.0, (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0, (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0, t * t * t / 6.0];
        let (wy, wx) = (w((fy - y0 as f64) as f32), w((fx - x0 as f64) as f32));
        let cells = self.ponds.cells.read().unwrap();
        let mut f = 0.0;
        for (j, wy) in wy.iter().enumerate() {
            for (i, wx) in wx.iter().enumerate() {
                f += wy * wx * cells.get(&(y0 + j as i32 - 1, x0 + i as i32 - 1)).map_or(0.0, |c| c.2);
            }
        }
        f
    }

    /// How far a place is from the shore that is drawn of the lake `pond` has near it (m; under
    /// 0 in the water): from `pond_shape` and how fast it changes there, so it is a smooth
    /// figure with no steps in it, the same whichever tile asks. Only near the shore (some
    /// 10 m either way), where the shape changes; None further off.
    pub fn pond_shore(&self, lat: f64, lon: f64) -> Option<f32> {
        let m = 2.0 / 111_320.0;
        let c = lat.to_radians().cos().max(0.2);
        let f = self.pond_shape(lat, lon);
        let gn = (self.pond_shape(lat + m, lon) - self.pond_shape(lat - m, lon)) / 4.0;
        let ge = (self.pond_shape(lat, lon + m / c) - self.pond_shape(lat, lon - m / c)) / 4.0;
        let g = gn.hypot(ge);
        (g > 0.006).then(|| (0.5 - f) / g)
    }

    /// Look through a square of the land (and a margin round it, so that what is asked of its
    /// edge is whole) for desert lakes. Is it desert?
    fn pond_scan(&self, region: (i32, i32)) -> bool {
        let mut no_lake = self.ponds.scan.lock().unwrap();
        if let Some(d) = self.ponds.regions.read().unwrap().get(&region) {
            return *d;
        }
        let at = |y: i32, x: i32| (90.0 - (y as f64 + 0.5) / PX, (x as f64 + 0.5) / PX - 180.0);
        let (ya, xa) = (region.0 * REGION, region.1 * REGION);
        let desert = [(0, 0), (0, REGION), (REGION, 0), (REGION, REGION), (REGION / 2, REGION / 2)].iter().any(|(dy, dx)| {
            let (la, lo) = at(ya + dy, xa + dx);
            self.biome(la, lo) == super::biomes::DESERT
        });
        // (and has water on the map at all: asked of a coarser picture of it first, a few
        // hundred samples for the square and what lies round it. Looked through pixel by pixel
        // wherever a tile asked, the squares of a whole desert held up every tile being made.)
        let desert = desert && {
            let (la, lo) = at(ya + REGION / 2, xa + REGION / 2);
            self.cover.share(la, lo, (REGION + 2 * (RING + 2) + 32) as f64 * CELL_M as f64, 28, WATER) > 0.0
        };
        if desert {
            let water = |y: i32, x: i32| {
                let (la, lo) = at(y, x);
                group(self.cover.class(la, lo)) == Some(WATER)
            };
            let m = RING + 2;
            for y in ya - m..ya + REGION + m {
                for x in xa - m..xa + REGION + m {
                    if !water(y, x) || no_lake.contains(&(y, x)) || self.ponds.cells.read().unwrap().get(&(y, x)).is_some_and(|c| c.1 == 0.0) {
                        continue;
                    }
                    // the body of water this pixel is of: the pixels that touch
                    let mut body = vec![(y, x)];
                    let mut seen: HashSet<(i32, i32)> = HashSet::from([(y, x)]);
                    let mut k = 0;
                    while k < body.len() && body.len() <= MOST {
                        let (cy, cx) = body[k];
                        k += 1;
                        for (dy, dx) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                            let c = (cy + dy, cx + dx);
                            if !seen.contains(&c) && water(c.0, c.1) {
                                seen.insert(c);
                                body.push(c);
                            }
                        }
                    }
                    match self.pond_level(&body, &seen, &at) {
                        Some(level) => self.pond_store(&body, &seen, level, at(y, x).0),
                        None => no_lake.extend(body),
                    }
                }
            }
        }
        self.ponds.regions.write().unwrap().insert(region, desert);
        desert
    }

    /// Is this body of mapped water a small lake? Its level if so.
    fn pond_level(&self, body: &[(i32, i32)], seen: &HashSet<(i32, i32)>, at: &dyn Fn(i32, i32) -> (f64, f64)) -> Option<f32> {
        if body.len() > MOST || body.len() < 50 {
            return None;
        }
        // (solid somewhere: a pixel with water two pixels to every side. And not long and thin.)
        let solid = body.iter().any(|(y, x)| (-2..=2).all(|dy| (-2..=2).all(|dx| seen.contains(&(y + dy, x + dx)))));
        let (y0, y1) = (body.iter().map(|c| c.0).min()?, body.iter().map(|c| c.0).max()?);
        let (x0, x1) = (body.iter().map(|c| c.1).min()?, body.iter().map(|c| c.1).max()?);
        if !solid || (body.len() as i64) * 5 < (y1 - y0 + 1) as i64 * (x1 - x0 + 1) as i64 {
            return None;
        }
        let mut h: Vec<f32> = body.iter().filter_map(|(y, x)| { let (la, lo) = at(*y, *x); self.glo.height(la, lo) }).collect();
        if h.len() < body.len() / 2 {
            return None;
        }
        h.sort_by(|a, b| a.total_cmp(b));
        let pick = |q: f32| h[((h.len() - 1) as f32 * q) as usize];
        // (a lake does not lie on a slope; and the sea is not one)
        let level = pick(0.2);
        (pick(0.9) - pick(0.1) < 10.0 && level > 1.0).then_some(level)
    }

    /// Keep a lake: its pixels, and those of the ring round it with how far the water is.
    fn pond_store(&self, body: &[(i32, i32)], seen: &HashSet<(i32, i32)>, level: f32, lat: f64) {
        let wide = lat.to_radians().cos().max(0.2) as f32;
        let mut cells = self.ponds.cells.write().unwrap();
        // (the lake's share of the pixels round each: 1 4 6 4 1 each way)
        let share = |c: (i32, i32)| -> f32 {
            const B: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
            let mut s = 0.0;
            for (j, bj) in B.iter().enumerate() {
                for (i, bi) in B.iter().enumerate() {
                    if seen.contains(&(c.0 + j as i32 - 2, c.1 + i as i32 - 2)) {
                        s += bj * bi;
                    }
                }
            }
            s / 256.0
        };
        for c in body {
            cells.insert(*c, (level, 0.0, share(*c)));
        }
        // (from the lake's edge outwards, each pixel taking the nearest water of those before it)
        let mut front: Vec<((i32, i32), (i32, i32))> = body.iter().map(|c| (*c, *c)).collect();
        let mut near: HashMap<(i32, i32), ((i32, i32), f32)> = HashMap::new();
        for _ in 0..RING {
            let mut next = Vec::new();
            for (c, src) in &front {
                for (dy, dx) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                    let n = (c.0 + dy, c.1 + dx);
                    if seen.contains(&n) {
                        continue;
                    }
                    let d = (((n.0 - src.0) as f32).powi(2) + ((n.1 - src.1) as f32 * wide).powi(2)).sqrt() * CELL_M;
                    if near.get(&n).map_or(true, |e| d < e.1) {
                        near.insert(n, (*src, d));
                        next.push((n, *src));
                    }
                }
            }
            front = next;
        }
        let far = (RING as f32 + 1.0) * CELL_M;
        for (n, (_, d)) in near {
            let d = d.min(far);
            if cells.get(&n).map_or(true, |e| d < e.1) {
                cells.insert(n, (level, d, share(n)));
            }
        }
    }
}
