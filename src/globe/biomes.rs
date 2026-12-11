//! Biomes for the globe: RESOLVE Ecoregions 2017 rasterised by tools/bake_biomes.py
//! (assets/earth/ecoregions/eco_grid.bin, ~3.7 km cells, + eco_table.json). The biome picks which
//! species grow (forest.rs BIOME_TREES) and which ground scans cover the land (globe.rchit).
//!
//! Biome numbers (RESOLVE): 1 tropical moist broadleaf, 2 tropical dry broadleaf, 3 tropical
//! conifer, 4 temperate broadleaf and mixed, 5 temperate conifer, 6 boreal / taiga, 7 tropical
//! grassland and savanna, 8 temperate grassland, 9 flooded grassland, 10 montane grassland,
//! 11 tundra, 12 Mediterranean, 13 desert and xeric shrubland, 14 mangroves. 0: none (sea, rock
//! and ice).

use anyhow::{bail, Context, Result};
use std::io::Read;
use std::path::Path;

pub const TROPICAL_MOIST: u8 = 1;
pub const TROPICAL_DRY: u8 = 2;
pub const TROPICAL_CONIFER: u8 = 3;
pub const TEMPERATE_BROADLEAF: u8 = 4;
pub const TEMPERATE_CONIFER: u8 = 5;
pub const BOREAL: u8 = 6;
pub const SAVANNA: u8 = 7;
pub const TEMPERATE_GRASSLAND: u8 = 8;
pub const FLOODED: u8 = 9;
pub const MONTANE: u8 = 10;
pub const TUNDRA: u8 = 11;
pub const MEDITERRANEAN: u8 = 12;
pub const DESERT: u8 = 13;
pub const MANGROVES: u8 = 14;
/// Not a RESOLVE biome: flooded grassland in the subtropics and tropics (the Everglades, the
/// Pantanal, the Okavango, the Sudd), whose trees are tropical hammock, not temperate poplar and
/// willow (forest.rs tree_region).
pub const SUBTROPICAL_FLOODED: u8 = 15;

pub struct Biomes {
    w: usize,
    h: usize,
    /// ECO_ID per cell, row 0 at 90 N
    grid: Vec<u16>,
    /// ECO_ID -> biome number
    biome_of: Vec<u8>,
    /// ECO_ID -> sub-biome (forest.rs SUBS; 0: the biome's own)
    sub_of: Vec<u8>,
}

impl Biomes {
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        let grid_path = dir.join("eco_grid.bin");
        if !grid_path.exists() {
            return Ok(None);
        }
        let b = std::fs::read(&grid_path)?;
        if b.len() < 16 || &b[..8] != b"SIECO1\0\0" {
            bail!("{}: not an ecoregion grid (tools/bake_biomes.py)", grid_path.display());
        }
        let w = u32::from_le_bytes(b[8..12].try_into()?) as usize;
        let h = u32::from_le_bytes(b[12..16].try_into()?) as usize;
        if w == 0 || h == 0 {
            bail!("{}: empty ecoregion grid", grid_path.display());
        }
        let mut raw = Vec::with_capacity(w * h * 2);
        flate2::read::ZlibDecoder::new(&b[16..]).read_to_end(&mut raw)?;
        if raw.len() != w * h * 2 {
            bail!("{}: truncated", grid_path.display());
        }
        let grid: Vec<u16> = bytemuck::pod_collect_to_vec(&raw);
        let table: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("eco_table.json")).context("eco_table.json")?)?;
        let mut biome_of = vec![0u8; 65536];
        let mut sub_of = vec![0u8; 65536];
        let mut subs = std::collections::BTreeMap::<u8, usize>::new();
        if let Some(m) = table.as_object() {
            for (k, v) in m {
                let Ok(id) = k.parse::<u16>().map(usize::from) else { continue };
                biome_of[id] = v.get(0).and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                // (the table's realm and ecoregion name: which of a biome's sub-biomes this is)
                let text = |i: usize| v.get(i).and_then(|x| x.as_str()).unwrap_or("");
                sub_of[id] = super::forest::sub_index(biome_of[id], text(1), text(2));
                if sub_of[id] != 0 {
                    *subs.entry(sub_of[id]).or_default() += 1;
                }
            }
        }
        println!("Biomes: RESOLVE ecoregions {}x{} grid; sub-biomes {}", w, h, subs.iter().map(|(s, n)| format!("{} ({n} ecoregions)", super::forest::SUBS[*s as usize].name)).collect::<Vec<_>>().join(", "));
        Ok(Some(Biomes { w, h, grid, biome_of, sub_of }))
    }

    fn cell(&self, lat: f64, lon: f64) -> (usize, usize) {
        let x = (((lon + 180.0).rem_euclid(360.0)) / 360.0 * self.w as f64) as usize;
        let y = ((90.0 - lat) / 180.0 * self.h as f64) as usize;
        (x.min(self.w - 1), y.min(self.h - 1))
    }

    /// Return the biome and local vegetation together. A coastal cell missing
    /// from the 3.7 km raster inherits both from the same neighbouring region.
    /// Vote by biome on the first occupied ring, then take the closest cell
    /// of the winning biome for its local mix. Longitude wraps, latitude stops.
    pub fn region(&self, lat: f64, lon: f64) -> (u8, u8) {
        let (x, y) = self.cell(lat, lon);
        let id = self.grid[y * self.w + x] as usize;
        if self.biome_of[id] != 0 {
            return (self.biome_of[id], self.sub_of[id]);
        }
        for r in 1..=3i64 {
            let mut count = [0u8; 16];
            let mut nearest = [(u8::MAX, 0u8); 16];
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs() != r && dy.abs() != r {
                        continue; // the ring only
                    }
                    let yy = (y as i64 + dy) as usize;
                    if yy >= self.h {
                        continue;
                    }
                    let xx = (x as i64 + dx).rem_euclid(self.w as i64) as usize;
                    let id = self.grid[yy * self.w + xx] as usize;
                    let nb = self.biome_of[id] as usize;
                    if nb != 0 && nb < 16 {
                        count[nb] += 1;
                        let d2 = (dx * dx + dy * dy) as u8;
                        if d2 < nearest[nb].0 {
                            nearest[nb] = (d2, self.sub_of[id]);
                        }
                    }
                }
            }
            let (best, n) = count.iter().enumerate().max_by_key(|(_, n)| **n).unwrap();
            if *n > 0 {
                return (best as u8, nearest[best].1);
            }
        }
        (0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coastal_lookup_follows_the_winning_region_across_the_dateline() {
        let mut map = Biomes {
            w: 12, h: 9, grid: vec![0; 108],
            biome_of: vec![0, BOREAL, MEDITERRANEAN, MEDITERRANEAN],
            sub_of: vec![0, 6, 12, 21],
        };
        assert_eq!(map.region(0., -180.), (0, 0));
        map.grid[4 * 12 + 1] = 1;
        map.grid[4 * 12 + 11] = 2;
        map.grid[3 * 12 + 11] = 3;
        assert_eq!(map.region(0., 180.), (MEDITERRANEAN, 12));
        assert_eq!(map.region(0., -180.), (MEDITERRANEAN, 12));
        assert_eq!(map.region(0., -149.), (BOREAL, 6));
        assert_eq!(map.region(0., 0.), (0, 0));
    }
}
