//! Trees on the globe: the renderer's plant variants placed per terrain tile wherever ESA
//! WorldCover has tree cover, standing on the Copernicus / ETOPO terrain. Every tree is one AABB
//! of a per-tile cluster BLAS, drawn by impostor.rint / impostor.rchit (scene.rs).

use super::biomes as b;
use super::dem::Terrain;
use super::tiles::{face_dir, lat_lon, TileId, R_EARTH};
use crate::renderer::ImpostorInfo;
use glam::DVec3;

/// Finest tree tiles: this quadtree level (~305 m on a side), every tree.
pub const TREE_LEVEL: u8 = 15;
/// Coarsest tree tiles (~39 km).
pub const TREE_LEVEL_MIN: u8 = 8;
/// Every tree out to this distance (m): beyond it a crown is ~1 pixel.
pub const NEAR: f64 = 6_000.0;
/// Further out a tree tile is used while it is more than SPLIT edges away. A tile `k` levels coarser
/// than TREE_LEVEL keeps 1 / 4^k of the trees (same candidates per tile): the forest thins with
/// distance at a constant density on screen, the trees keep their true size, and the terrain shader
/// adds the canopy of the dropped ones as the pixel average (globe.rchit).
pub const SPLIT: f64 = 8.0;
/// Most trees in one tile (~3000 candidates), and plant records on the GPU in all (the instance
/// custom index addressing them has 24 bits).
pub const MAX_PER_TILE: usize = 4_096;
pub const CAPACITY: u32 = 16_000_000;
/// Candidate spacing (m) on the finest tiles: a closed stand reaches ~300 trees / ha.
const SPACING: f64 = 5.5;

/// How far the trees go: the horizon for the eye height (sqrt(2 R h)) plus the distance at which
/// a 1000 m high ridge still shows above it.
pub fn tree_range(eye_height: f64) -> f64 {
    let h = eye_height.max(1.0);
    ((2.0 * R_EARTH * h + h * h).sqrt() + (2.0 * R_EARTH * 1000.0).sqrt()).min(400_000.0)
}

/// What the tree growth needs from the renderer's catalog: every variant's impostor bounds, and
/// the tree species with their variants (tallest first).
#[derive(Clone, Default)]
pub struct Species {
    pub infos: Vec<ImpostorInfo>,
    pub species: Vec<(String, Vec<usize>)>,
    /// understory variants: grass patches (meadow, dry, wet), ferns, shrubs (heath, other)
    pub grass: Vec<usize>,
    pub dry_grass: Vec<usize>,
    pub wet_grass: Vec<usize>,
    /// per variant: its species' catalog name (what a sub-biome's floor leaves out)
    pub names: Vec<String>,
    pub ferns: Vec<usize>,
    pub heath: Vec<usize>,
    pub shrubs: Vec<usize>,
    /// dry land (desert shrubs, yuccas, cacti: on bare ground too), rocks, deadwood (logs, snags)
    pub dry: Vec<usize>,
    pub rocks: Vec<usize>,
    pub deadwood: Vec<usize>,
    /// per variant: the biomes it grows in (bit = biomes.rs number; bit 0 = no biome data)
    pub biomes: Vec<u16>,
    /// the time of year the plants grow in (snow.rs season: 1 midwinter in the north); None: no
    /// snow, every plant in leaf
    pub winter: Option<f32>,
    /// per species: how many times its scans' size it grows as a tree (1 where there is none:
    /// the palms are scans of young plants a man's height, and stand in for grown ones)
    pub scale: Vec<f32>,
}

/// A foliage look of its own (shared.glsl foliageLook): the grey-green, olive and blue-grey
/// crowns of eucalypt country.
pub const LOOK_EUCALYPT: u32 = 9;

/// Is this Australia's eucalypt country: the mainland and Tasmania, outside its rainforests
/// and deserts? (No eucalypt has been scanned: birch, aspen, oak and poplar stand in for them,
/// white and pale trunked, in a eucalypt's colours.)
pub fn eucalypt(biome: u8, lat: f64, lon: f64) -> bool {
    (-44.5..-10.0).contains(&lat) && (112.5..154.5).contains(&lon) && matches!(biome, b::TROPICAL_DRY | b::TEMPERATE_BROADLEAF | b::TEMPERATE_CONIFER | b::SAVANNA | b::TEMPERATE_GRASSLAND | b::MONTANE | b::MEDITERRANEAN)
}

/// Which of BIOME_TREES' lists grows at a place: the biome's own, eucalypt country's, or
/// (by `r`, a random number of the tree) the palms of a tropical shore and lowland.
fn tree_list(biome: u8, lat: f64, lon: f64, alt: f32, r: f64, oasis: bool) -> usize {
    if eucalypt(biome, lat, lon) {
        return LIST_EUCALYPT;
    }
    // (a desert's oasis: palms round the water, most of its trees)
    if oasis && r < 0.85 {
        return LIST_PALMS;
    }
    let tropical = matches!(biome, b::TROPICAL_MOIST | b::TROPICAL_DRY | b::SUBTROPICAL_FLOODED) && lat.abs() < 26.0;
    // (palms: most of the trees along a tropical shore, fewer and fewer up to ~80 m above it)
    if tropical && r < 0.85 * (1.0 - ((alt as f64 - 8.0) / 70.0).clamp(0.0, 1.0)) {
        return LIST_PALMS;
    }
    biome as usize
}

/// A plant's winter state where snow lies (rt.glsl plantLook; impostor.rchit / impostor.rint):
/// an evergreen in the cold, or a rock or log with snow on it; a broadleaf without its leaves.
pub const LOOK_WINTER: u32 = 7;
pub const LOOK_BARE: u32 = 8;
/// Trees that keep their foliage through the winter.
const EVERGREEN: &[&str] = &["Spruce", "Pine", "Palm", "Bamboo"];

/// A random number in [0, 1) from the generator's state, without drawing from it: what snow
/// decides must not move the plants (the same forest stands there in summer).
fn aside(rng: &Rng, salt: u64) -> f64 {
    (hash(rng.0 ^ salt) >> 11) as f64 / (1u64 << 53) as f64
}

/// Biomes an understory species belongs to (bit per biomes.rs number), by catalog name: desert
/// shrubs stay out of the Alps, bilberry and anemone in temperate and boreal forests. Unknown
/// names grow everywhere.
pub fn understory_biomes(name: &str) -> u16 {
    let bits = |b: &[u8]| b.iter().fold(1u16, |m, x| m | 1 << x);
    let n = name.to_ascii_lowercase();
    if n.contains("cact") {
        bits(&[b::DESERT])
    } else if n.contains("yucca") {
        bits(&[b::TEMPERATE_GRASSLAND, b::MEDITERRANEAN, b::DESERT])
    } else if n.contains("wheat") {
        bits(&[b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER, b::SAVANNA, b::TEMPERATE_GRASSLAND, b::MEDITERRANEAN])
    } else if n.contains("desert_rock") {
        bits(&[b::SAVANNA, b::MEDITERRANEAN, b::DESERT])
    } else if n.contains("dead_shrub") {
        bits(&[b::SAVANNA, b::TEMPERATE_GRASSLAND, b::MEDITERRANEAN, b::DESERT])
    } else if n.contains("palm") || n.contains("xanadu") {
        // (the survey: fan-palm seedlings on a pine forest's or a bushveld's floor were wrong)
        bits(&[b::TROPICAL_MOIST, b::MANGROVES, b::SUBTROPICAL_FLOODED])
    } else if n.contains("leather_fern") {
        bits(&[b::TROPICAL_MOIST, b::TROPICAL_DRY, b::TROPICAL_CONIFER, b::TEMPERATE_BROADLEAF, b::MANGROVES, b::SUBTROPICAL_FLOODED])
    } else if n.contains("tundra_grass") {
        bits(&[b::BOREAL, b::MONTANE, b::TUNDRA])
    } else if n.contains("ribbon") || n.contains("poppy") || n.contains("dandelion") {
        bits(&[b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER, b::TEMPERATE_GRASSLAND, b::MEDITERRANEAN])
    } else if n.contains("marram") {
        bits(&[b::MEDITERRANEAN])
    } else if n.contains("reed") {
        bits(&[b::TROPICAL_MOIST, b::TROPICAL_DRY, b::TROPICAL_CONIFER, b::TEMPERATE_BROADLEAF, b::SAVANNA, b::TEMPERATE_GRASSLAND, b::FLOODED, b::MEDITERRANEAN, b::MANGROVES, b::SUBTROPICAL_FLOODED])
    } else if n.contains("boulder") {
        bits(&[b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER, b::BOREAL, b::MONTANE, b::TUNDRA])
    } else if n.contains("logs") {
        bits(&[b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER, b::BOREAL, b::MONTANE])
    } else if n.contains("snag") {
        bits(&[b::TEMPERATE_CONIFER, b::BOREAL, b::MONTANE, b::TUNDRA])
    } else if n.contains("greasewood") {
        bits(&[b::SAVANNA, b::TEMPERATE_GRASSLAND, b::MEDITERRANEAN, b::DESERT])
    } else if n.contains("bilberry") || n.contains("lingonberry") {
        bits(&[b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER, b::BOREAL, b::MONTANE, b::TUNDRA])
    } else if n.contains("anemone") || n.contains("spindle") {
        bits(&[b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER])
    } else if n.contains("heather") {
        bits(&[b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER, b::BOREAL, b::TEMPERATE_GRASSLAND, b::MONTANE, b::TUNDRA])
    } else if n.contains("huckleberry") {
        bits(&[b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER, b::MEDITERRANEAN])
    } else if n.contains("bracken") || n.contains("fern") {
        bits(&[b::TROPICAL_MOIST, b::TROPICAL_DRY, b::TROPICAL_CONIFER, b::TEMPERATE_BROADLEAF, b::TEMPERATE_CONIFER, b::BOREAL, b::SUBTROPICAL_FLOODED])
    } else if n.contains("cotton") {
        bits(&[b::TEMPERATE_CONIFER, b::BOREAL, b::FLOODED, b::MONTANE, b::TUNDRA])
    } else if n.contains("dry_grass") || n.contains("dry grass") {
        bits(&[b::SAVANNA, b::TEMPERATE_GRASSLAND, b::MONTANE, b::MEDITERRANEAN, b::DESERT])
    } else {
        u16::MAX
    }
}

/// How dry a biome's plants look (0..15; rt.glsl plantDry): desert scrub is dusty grey-olive,
/// Mediterranean, savanna and steppe plants in between, moist biomes keep their colour.
pub fn dryness(biome: u8) -> u32 {
    match biome {
        b::DESERT => 15,
        b::SAVANNA | b::MEDITERRANEAN => 10,
        b::TEMPERATE_GRASSLAND => 7,
        b::TROPICAL_DRY => 5,
        _ => 0,
    }
}

/// The biome for the plants at lat / lon: as Terrain::biome, with flooded grassland between
/// 31 S and 31 N its own (biomes.rs SUBTROPICAL_FLOODED).
pub fn tree_biome(terrain: &Terrain, lat: f64, lon: f64) -> u8 {
    let b = terrain.biome(lat, lon);
    if b == b::FLOODED && lat.abs() < 31.0 { b::SUBTROPICAL_FLOODED } else { b }
}

/// The foliage look of a biome's plants (shared.glsl foliageLook; `--foliage` overrides it):
/// the deep green of the wet tropics, the dark glossy crowns of mangroves, the blue-green taiga.
/// `understory`: shrubs and ferns under mangroves take the tropical green, not the mangrove's.
pub fn look(biome: u8, understory: bool) -> u32 {
    if let Some(l) = crate::world::foliage() {
        return l;
    }
    match biome {
        b::MANGROVES if !understory => 2,
        b::TROPICAL_MOIST | b::TROPICAL_CONIFER | b::MANGROVES | b::SUBTROPICAL_FLOODED => 1,
        b::BOREAL => 3,
        // (the second review: lit foliage went lime everywhere; a summer wood is a deeper green)
        b::TEMPERATE_BROADLEAF | b::TEMPERATE_CONIFER | b::TEMPERATE_GRASSLAND | b::FLOODED | b::MONTANE | b::MEDITERRANEAN | b::SAVANNA | b::TROPICAL_DRY => 11,
        _ => 0,
    }
}

/// Understory tiles: this quadtree level (~76 m), within UNDER_RADIUS of the camera.
pub const UNDER_LEVEL: u8 = 17;
pub const UNDER_RADIUS: f64 = 700.0;
/// Beyond it, out to this, a ring of tiles one level coarser (~153 m) that keep a quarter of
/// the plants, as far trees thin (the same candidates a tile): a marsh's reeds and a
/// meadow's grass do not end at a line 700 m off, they thin out, and globe.rchit gives the
/// ground the colour of those left out.
pub const UNDER_FAR: f64 = 1500.0;

/// Is this an understory tile (finer than any tree tile)?
pub fn is_under(id: TileId) -> bool {
    id.level > TREE_LEVEL
}

/// Understory tiles around the camera (same quadtree, its own level), nearest first.
pub fn under_tiles(cam: DVec3) -> Vec<(f64, TileId)> {
    let d = cam.normalize();
    let ground = d * R_EARTH;
    let (face, u, v) = dir_to_face_uv(d);
    let cells = 1u32 << UNDER_LEVEL;
    let to_cell = |c: f64| (((c + 1.0) * 0.5 * cells as f64).floor() as i64).clamp(0, cells as i64 - 1);
    let (cx, cy) = (to_cell(u), to_cell(v));
    let edge = 0.5 * std::f64::consts::PI * R_EARTH / cells as f64;
    let k = (UNDER_RADIUS / edge).ceil() as i64 + 1;
    let mut out = Vec::new();
    if std::env::var("SI_NO_UNDER").is_ok() {
        return out; // profiling: no understory
    }
    for y in cy - k..=cy + k {
        for x in cx - k..=cx + k {
            if x < 0 || y < 0 || x >= cells as i64 || y >= cells as i64 {
                continue;
            }
            let id = TileId { face, level: UNDER_LEVEL, x: x as u32, y: y as u32 };
            let dist = (id.center_dir() * R_EARTH - ground).length();
            if dist < UNDER_RADIUS {
                out.push((dist, id));
            }
        }
    }
    // the far ring: the coarser tiles that the fine ones do not cover
    let (cells, edge) = (cells / 2, edge * 2.0);
    let (cx, cy) = (cx / 2, cy / 2);
    let k = (UNDER_FAR / edge).ceil() as i64 + 1;
    for y in cy - k..=cy + k {
        for x in cx - k..=cx + k {
            if x < 0 || y < 0 || x >= cells as i64 || y >= cells as i64 {
                continue;
            }
            let id = TileId { face, level: UNDER_LEVEL - 1, x: x as u32, y: y as u32 };
            let dist = (id.center_dir() * R_EARTH - ground).length();
            if dist < UNDER_FAR && !id.children().iter().all(|c| (c.center_dir() * R_EARTH - ground).length() < UNDER_RADIUS) {
                out.push((dist, id));
            }
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    out
}

/// Grass patches, ferns and shrubs of one understory tile from the 20 m land cover, as in the
/// forest scene: meadows and fields get grass (dry on cropland), forest floor gets ferns and a
/// few shrubs, shrubland heather and shrubs, wetland wet grass. Grass patches lie on the slope.
/// A tree tile's own frame: columns east, up, north at its centre (ECEF). Its plant records and
/// boxes are in this frame about the centre; scene.rs places the tile with it.
pub fn tile_basis(center: DVec3) -> glam::DMat3 {
    let up = center.normalize();
    let e = DVec3::Z.cross(up);
    let east = if e.length_squared() > 1e-12 { e.normalize() } else { DVec3::X };
    glam::DMat3::from_cols(east, up, up.cross(east))
}

/// A plant's 3x4 rows (object -> tile, ECEF axes) taken into the tile's frame (tile_basis).
fn to_tile(b: &glam::DMat3, rows: [[f64; 4]; 3]) -> [[f64; 4]; 3] {
    let col = |c: usize| b.transpose() * DVec3::new(rows[0][c], rows[1][c], rows[2][c]);
    let (x, y, z, t) = (col(0), col(1), col(2), col(3));
    [[x.x, y.x, z.x, t.x], [x.y, y.y, z.y, t.y], [x.z, y.z, z.z, t.z]]
}

/// A plant record's rows back from the tile's frame to ECEF axes (what the near meshes use).
pub fn rec_to_ecef(b: &glam::DMat3, r: &[u32; REC_WORDS]) -> [u32; REC_WORDS] {
    let f = |k: usize| f32::from_bits(r[k]) as f64;
    let mut out = *r;
    for c in 0..4 {
        let v = *b * DVec3::new(f(c), f(4 + c), f(8 + c));
        out[c] = (v.x as f32).to_bits();
        out[4 + c] = (v.y as f32).to_bits();
        out[8 + c] = (v.z as f32).to_bits();
    }
    out
}

pub fn grow_understory(id: TileId, terrain: &Terrain, sp: &Species) -> TreeTile {
    let center = id.center_dir() * R_EARTH;
    let basis = tile_basis(center);
    let mut tile = TreeTile { id, center, recs: Vec::new(), aabbs: Vec::new() };
    if terrain.cover.is_empty() {
        return tile;
    }
    let (u0, v0, s) = id.uv();
    let edge = id.edge();
    let mut rng = Rng(hash(0xA5A5 ^ ((id.face as u64) << 56) ^ ((id.x as u64) << 24) ^ id.y as u64));
    // Snow (snow.rs): can any lie on this tile (its centre's climate, 400 m higher)? Then each
    // plant asks for its own place.
    let winter = sp.winter.filter(|w| {
        let (la, lo) = lat_lon(id.center_dir());
        super::snow::cover(la, lo, terrain.height(la, lo) + 400.0, *w) > 0.0
    });
    // (a coral island's beach is bare sand: nothing of the understory within reach of the sea)
    let strand = {
        let (la, lo) = lat_lon(id.center_dir());
        terrain.clear_sea(la, lo) > 0.3
    };
    // The young trees of each tree list (forest.rs BIOME_TREES, SUBS), found once a tile: the two
    // smallest scans of each kind, no palms or bamboo (their scans are not saplings)
    let mut pools: std::collections::HashMap<usize, Vec<(usize, f32)>> = std::collections::HashMap::new();
    let mut pool_of = |key: usize, list: &[(&str, f32)]| -> Vec<(usize, f32)> {
        pools
            .entry(key)
            .or_insert_with(|| {
                let mut out = Vec::new();
                for (n, w) in list {
                    if n.contains("Palm") || n.contains("Bamboo") || n.contains("Dead") {
                        continue;
                    }
                    if let Some((_, v)) = sp.species.iter().find(|s| s.0.contains(n) && !s.0.ends_with("_Snow") && !s.1.is_empty()) {
                        for k in v.iter().rev().take(2) {
                            out.push((*k, *w * 0.5));
                        }
                    }
                }
                out
            })
            .clone()
    };
    let one = vec![0usize];
    // (spacing m, layer): 0 shrubs, 1 ferns, 2 grass, 3 deadwood, 4 rocks, 5 saplings
    // (a far tile, a level coarser: the same candidates over four times the ground, and only
    // its grass and shrubs: ferns, logs and stones are under a pixel there)
    let thin = (1u32 << UNDER_LEVEL.saturating_sub(id.level)) as f64;
    // (a closed sward, a sub-biome's grass over 2: up to twice the grass candidates, the tile's
    // centre deciding; at 2.3 m apart a sawgrass sheet or a prairie stood as tufts on mud)
    // (not a desert's evenly spread tufts, Sub even: their weight is their cover, and doubled
    // the Red Centre's spinifex closed into a lawn)
    let dense = {
        let (la, lo) = lat_lon(id.center_dir());
        let sub = &SUBS[(terrain.sub_biome(la, lo) as usize).min(SUBS.len() - 1)];
        if sub.even { 1.0 } else { (sub.grass as f64 / 2.0).clamp(1.0, 2.0) }
    };
    for (spacing, layer) in [(3.4f64, 0u32), (2.1, 1), (2.3 / dense.sqrt(), 2), (6.0, 3), (5.0, 4), (3.0, 5)] {
        if thin > 1.0 && layer != 0 && layer != 2 {
            continue;
        }
        // (profiling: the understory without its grass, SI_NO_GRASS)
        if layer == 2 && std::env::var("SI_NO_GRASS").is_ok() {
            continue;
        }
        let n = (edge / (spacing * thin)).ceil() as usize;
        for j in 0..n {
            for i in 0..n {
                let (fu, fv) = ((i as f64 + rng.f()) / n as f64, (j as f64 + rng.f()) / n as f64);
                let (r_keep, r_pick, r_size, r_yaw) = (rng.f(), rng.f(), rng.f(), rng.f());
                let r_snow = aside(&rng, 0x5EED_51DE);
                let d = face_dir(id.face, u0 + fu * s, v0 + fv * s);
                let (lat, lon) = lat_lon(d);
                // (the class from a point up to ~7 m away: the land cover's 10 m pixels have
                // straight edges and corners, and plants stopped at them as at a mown line; this
                // way one cover thins out into the next over a few metres)
                let (jn, je) = ((rng.f() - 0.5) * 14.0 / 111_320.0, (rng.f() - 0.5) * 14.0 / (111_320.0 * lat.to_radians().cos().max(0.05)));
                // (and where the ground's own cover is read: dem.rs cover_warp)
                let (wlat, wlon) = super::dem::cover_warp(lat, lon);
                let Some(g) = terrain.cover.class_group(wlat + jn, wlon + je) else { continue };
                // (nothing grows on a water body that the land cover maps as land: tiles.rs water_field)
                if terrain.glo.flat(lat, lon) {
                    continue;
                }
                if strand && layer <= 3 && terrain.cover.share(lat, lon, 50.0, 3, super::landcover::WATER) > 0.04 {
                    continue;
                }
                use super::landcover as lc;
                let biome = tree_biome(terrain, lat, lon);
                let sub = &SUBS[(terrain.sub_biome(lat, lon) as usize).min(SUBS.len() - 1)];
                // Under snow: grass and ferns are buried, of the shrubs only the tallest twigs
                // stand out of it, a share of the rocks and logs show, with snow on them
                let snowed = winter.map(|w| super::snow::cover(lat, lon, terrain.height(lat, lon), w) as f64).unwrap_or(0.0);
                let wintry = snowed > 0.0 && r_snow < snowed;
                if wintry && (layer == 1 || layer == 2 || layer == 5 || (layer == 0 && (r_snow * 977.0).fract() > 0.3) || (layer >= 3 && (r_snow * 977.0).fract() > 0.7)) {
                    continue;
                }
                // deserts and dry scrub: dry grass only, and far fewer plants (mostly bare ground)
                let arid = biome == b::DESERT;
                let dryish = matches!(biome, b::SAVANNA | b::MEDITERRANEAN);
                // (a sand sea is bare: a tuft of dune grass in a hollow, no shrubs, rocks or logs)
                // (but for an oasis: under its trees and in its marsh the ground has its plants)
                // (round an oasis's lake, pond.rs: reeds at the water's edge, grass and low palms
                // back from it under the trees; nothing out in the water)
                let shore = if arid { terrain.pond(lat, lon).map(|p| p.1) } else { None };
                if shore.is_some_and(|d| d < 12.0) && terrain.pond_shape(lat, lon) > if layer == 2 { 0.62 } else { 0.4 } {
                    continue;
                }
                let spread = (sub.scatter > 0.0 || sub.even) && arid; // (a desert with plants all over it)
                let erg = !spread && arid && !matches!(g, lc::TREE | lc::WETLAND) && super::dem::sand_sea(lat, lon)[3] > 0.5 && !shore.is_some_and(|d| d < 38.0);
                if erg && (layer != 2 || r_pick > 0.07) {
                    continue;
                }
                // (the middle layer: young trees under the wood and thick along its edge)
                let sap = if layer == 5 {
                    let share = sub.saplings.unwrap_or(sapling_share(biome)) as f64;
                    if share <= 0.0 && sub.open_saplings <= 0.0 {
                        continue;
                    }
                    let f = terrain.cover.fractions(wlat, wlon, 30.0).map(|f| f[lc::TREE]).unwrap_or(0.0) as f64;
                    let edge = smooth(0.05, 0.35, f) * (1.0 - smooth(0.7, 0.95, f));
                    let open = if matches!(g, lc::GRASS | lc::SHRUB | lc::BARE) { sub.open_saplings as f64 * groves_keep(d, sub.groves) } else { 0.0 };
                    (share * if g == lc::TREE { 1.0 + 1.5 * edge } else { 2.0 * edge }).max(open) * clump_keep(terrain, d, lat, lon, sub.clumps)
                } else {
                    0.0
                };
                let (p, list): (f64, &Vec<usize>) = match (layer, g) {
                    (5, _) => (sap, &one),
                    (2, _) if shore.is_some_and(|d| d < 11.0) => (0.8 * (1.0 - smooth(6.0, 11.0, shore.unwrap_or(0.0) as f64)).max(0.2), &sp.wet_grass),
                    (2, _) if shore.is_some_and(|d| d < 38.0) => (0.3 * (1.0 - smooth(20.0, 38.0, shore.unwrap_or(0.0) as f64)), &sp.dry_grass),
                    (0, _) if shore.is_some_and(|d| d > 8.0 && d < 38.0) => (0.1, &sp.shrubs),
                    (2, lc::GRASS) | (2, lc::SHRUB) | (2, lc::BARE) if arid => (0.12, &sp.dry_grass),
                    (2, lc::GRASS) | (2, lc::SHRUB) if dryish => (if g == lc::GRASS { 0.8 } else { 0.4 }, &sp.dry_grass),
                    (0, lc::SHRUB) if arid => (0.22, if r_pick < 0.5 && !sp.dry.is_empty() { &sp.dry } else { &sp.shrubs }),
                    (0, lc::BARE) if arid => (0.06, &sp.dry),
                    // deadwood on the forest floor (rocks: below, where the ground is rocky)
                    (3, lc::TREE) => (0.09, &sp.deadwood),
                    (3, lc::SHRUB) => (0.03, &sp.deadwood),
                    (4, lc::BARE) | (4, lc::MOSS) => (0.9, &sp.rocks),
                    (4, lc::SHRUB) | (4, lc::GRASS) | (4, lc::TREE) => (0.5, &sp.rocks),
                    // dry land plants: cacti, yuccas, dead shrubs (the biome masks keep them in the
                    // deserts and dry scrub)
                    (0, lc::BARE) => (0.12, &sp.dry),
                    (0, lc::SHRUB) if r_pick < 0.35 && !sp.dry.is_empty() => (0.55, &sp.dry),
                    (2, lc::GRASS) | (2, lc::WETLAND) | (2, lc::SHRUB) if sub.sward == 1 => (0.9, &sp.wet_grass),
                    // (a marsh's sawgrass runs on under and between its tree islands: the open
                    // flats inside a mapped wood were bare tan from the air)
                    (2, lc::TREE) if sub.sward == 1 && matches!(biome, b::FLOODED | b::SUBTROPICAL_FLOODED) => (0.9, &sp.wet_grass),
                    // (under a dry wood its grass is dry too: the Sierra Madre's floor was green)
                    (2, lc::TREE) if sub.sward == 2 => (0.12, &sp.dry_grass),
                    (2, lc::GRASS) | (2, lc::SHRUB) if sub.sward == 2 => (if g == lc::GRASS { 0.85 } else { 0.5 }, &sp.dry_grass),
                    (2, lc::GRASS) => (0.9, &sp.grass),
                    // (a desert's verges, towns, fields and woods: its own dry tufts, not a lawn; the
                    // Red Centre's road verge was a clump of bright green grass)
                    (2, _) if arid => (0.12, &sp.dry_grass),
                    // (towns, until they have their buildings: yards and verges, grass and the odd shrub)
                    (2, lc::BUILT) => (0.6, &sp.grass),
                    (0, lc::BUILT) => (0.04, &sp.shrubs),
                    (2, lc::CROP) => (0.8, &sp.dry_grass),
                    (2, lc::WETLAND) => (0.85, &sp.wet_grass),
                    (2, lc::SHRUB) => (0.5, &sp.grass),
                    (2, lc::BARE) | (2, lc::MOSS) => (0.15, &sp.dry_grass),
                    (2, lc::TREE) => (0.06, &sp.grass),
                    (1, lc::TREE) => (0.45, &sp.ferns),
                    (1, lc::WETLAND) => (0.2, &sp.ferns),
                    (0, lc::SHRUB) => (0.55, if r_pick < 0.6 { &sp.heath } else { &sp.shrubs }),
                    (0, lc::TREE) => (0.12, &sp.shrubs),
                    // (open land: the biome's odd heather, or the shrub cover of its sub-biome)
                    // (the tundra's dwarf shrubs are heath: none of the taller shrubs grows there)
                    (0, lc::GRASS) | (0, lc::MOSS) if sub.open_shrubs > 0.0 => ((sub.open_shrubs / sub.shrubs.max(0.01)) as f64, if r_pick < 0.3 || biome == b::TUNDRA { &sp.heath } else { &sp.shrubs }),
                    (0, lc::GRASS) | (0, lc::MOSS) => (0.05, &sp.heath),
                    _ => continue,
                };
                // Rocks are not strewn evenly: they lie in fields (scree, moraine, rocky knolls) and
                // under steep ground, where the soil is thin
                if layer == 4 {
                    let m = 4.0 / 111_320.0;
                    let c = lat.to_radians().cos().max(0.05);
                    let sx = (terrain.height(lat, lon + m / c) - terrain.height(lat, lon - m / c)) as f64 / 8.0;
                    let sz = (terrain.height(lat + m, lon) - terrain.height(lat - m, lon)) as f64 / 8.0;
                    let steep = smooth(0.25, 0.6, sx.hypot(sz));
                    let p = d * R_EARTH;
                    let field = smooth(0.62, 0.8, vnoise3(p / 220.0) * 0.65 + vnoise3(p / 45.0 + DVec3::splat(7.0)) * 0.35);
                    if rng.f() > (field + steep * 0.7).min(1.0) {
                        continue;
                    }
                }
                // Grass does not stand evenly: thick in clumps and drifts, thin between them
                // (over ~6 m and ~30 m)
                let p = if spread && (layer == 2 || layer == 0) {
                    p * 1.6
                } else if arid && (layer == 2 || layer == 0) {
                    // (a desert's plants stand where there is water under the sand: gathered along
                    // washes and in hollows, stretches of a hundred metres with none between.
                    // One every few metres all over was a screen of dots from the air.)
                    let pk = d * R_EARTH;
                    let clump = vnoise3(pk / 150.0 + DVec3::splat(29.0)) * 0.5 + vnoise3(pk / 34.0 + DVec3::splat(3.0)) * 0.3 + vnoise3(pk / 7.0 + DVec3::splat(11.0)) * 0.2;
                    p * 3.2 * smooth(0.46, 0.7, clump)
                } else if layer == 2 {
                    let pk = d * R_EARTH;
                    let clump = vnoise3(pk / 30.0 + DVec3::splat(3.0)) * 0.55 + vnoise3(pk / 6.0 + DVec3::splat(11.0)) * 0.45;
                    p * (0.3 + 1.0 * smooth(0.3, 0.7, clump))
                } else {
                    p
                };
                let list = if list.is_empty() && layer < 3 && !(layer == 0 && g == lc::BARE) { if layer == 2 { &sp.grass } else { &sp.shrubs } } else { list };
                // (the place's sub-biome: how thick its shrubs, ferns and grass stand)
                let p = p * match layer {
                    0 => sub.shrubs,
                    1 => sub.ferns,
                    2 => sub.grass,
                    _ => 1.0,
                } as f64;
                if list.is_empty() || r_keep > p {
                    continue;
                }
                // (nothing grows on a desert's bare rock: where globe.rchit draws its hills as rock)
                if layer != 4 && aside(&rng, 0x50C4_F1A7) < desert_rock(terrain, lat, lon, biome) {
                    continue;
                }
                // only what belongs in this biome
                let bit = 1u16 << biome.min(15);
                // (and not what its sub-biome's floor leaves out)
                let skipped = |v: usize| sp.names.get(v).is_some_and(|n| sub.skip.iter().any(|k| n.contains(k)));
                let vid = if layer == 5 {
                    // (a young tree of the place's own kinds)
                    let pool = if sub.trees.is_empty() { pool_of(biome as usize, BIOME_TREES[(biome as usize).min(BIOME_TREES.len() - 1)]) } else { pool_of(100 + terrain.sub_biome(lat, lon) as usize, sub.trees) };
                    let total: f32 = pool.iter().map(|x| x.1).sum();
                    if total <= 0.0 {
                        continue;
                    }
                    let mut acc = 0.0;
                    let r = (r_pick * 7.31).fract() as f32 * total;
                    pool.iter().find(|x| {
                        acc += x.1;
                        r <= acc
                    })
                    .unwrap_or(&pool[pool.len() - 1])
                    .0
                } else {
                    let ok: Vec<usize> = list.iter().copied().filter(|v| sp.biomes.get(*v).is_none_or(|m| m & bit != 0) && !skipped(*v)).collect();
                    if ok.is_empty() {
                        continue;
                    }
                    ok[((r_pick * 7.31).fract() * ok.len() as f64) as usize % ok.len()]
                };
                let info = &sp.infos[vid];
                // rocks and logs: big ones are rarer (one 20 m ledge per many boulders), and the
                // big ledges are outcrops: only where the ground slopes
                if layer == 3 || layer == 4 {
                    let foot = ((info.bmax[0] - info.bmin[0]) * (info.bmax[2] - info.bmin[2])).max(0.01) as f64;
                    if rng.f() > (6.0 / foot).min(1.0) {
                        continue;
                    }
                    if foot > 20.0 {
                        let m = 4.0 / 111_320.0;
                        let c = lat.to_radians().cos().max(0.05);
                        let sx = (terrain.height(lat, lon + m / c) - terrain.height(lat, lon - m / c)) as f64 / 8.0;
                        let sz = (terrain.height(lat + m, lon) - terrain.height(lat - m, lon)) as f64 / 8.0;
                        if sx.hypot(sz) < 0.2 {
                            continue;
                        }
                    }
                }
                let h = terrain.height(lat, lon).max(0.0) as f64;
                let up = d;
                let east = DVec3::Z.cross(up).normalize();
                let north = up.cross(east);
                // grass patches, rocks and logs lie on the slope
                let mut y = up;
                if layer == 2 || layer == 3 || layer == 4 {
                    let m = 1.0 / 111_320.0;
                    let dx = (terrain.height(lat, lon + 1.5 * m / lat.to_radians().cos()) - terrain.height(lat, lon - 1.5 * m / lat.to_radians().cos())) as f64 / 3.0;
                    let dz = (terrain.height(lat + 1.5 * m, lon) - terrain.height(lat - 1.5 * m, lon)) as f64 / 3.0;
                    y = (up - east * dx - north * dz).normalize();
                }
                let a = r_yaw * std::f64::consts::TAU;
                let x0 = east * a.cos() + north * a.sin();
                let x = (x0 - y * x0.dot(y)).normalize();
                let z = x.cross(y);
                // (a desert's tufts are of every size, from a seedling to an old tussock)
                let sc = if layer == 5 {
                    // (a sapling 1 to 4.5 m tall, whatever its scan's height)
                    (1.0 + 3.5 * r_size.powf(0.8)) / ((info.bmax[1] - info.bmin[1]) as f64).max(0.5)
                } else if arid && layer == 2 {
                    0.4 + 1.3 * r_size * r_size
                } else {
                    0.7 + 0.6 * r_size
                } * match layer {
                    2 | 1 => sub.grass_size as f64,
                    0 => sub.shrub_size as f64,
                    _ => 1.0,
                };
                let (x, y, z) = (x * sc, y * sc, z * sc);
                // rocks sink into the ground a little (their lowest point is the base)
                let sink = if layer == 5 { 0.2 } else if layer == 4 { 0.08 + 0.2 * (info.bmax[1] - info.bmin[1]) as f64 * sc } else if layer == 3 { 0.03 + 0.1 * (info.bmax[1] - info.bmin[1]) as f64 * sc } else { 0.03 };
                let t = d * (R_EARTH + h - sink) - center;
                let rows = [[x.x, y.x, z.x, t.x], [x.y, y.y, z.y, t.y], [x.z, y.z, z.z, t.z]];
                // (into the tile's own frame, east, up, north at its centre: the hardware's boxes are
                // square to that frame, and a tall narrow plant stands upright in it. In the Earth's
                // fixed axes its box was that of a plant tilted by the latitude and longitude: at
                // Yosemite some four times its volume, and most rays that entered it met only air.)
                let rows = to_tile(&basis, rows);
                let seed = 1 + (rng.f() * 8190.0) as u32;
                // rocks keep their colour
                let dry = if layer == 3 || layer == 4 { 0 } else { sub.dry.unwrap_or(dryness(biome)) };
                let mut rec = [0u32; REC_WORDS];
                for (ri, row) in rows.iter().enumerate() {
                    for (ci, v) in row.iter().enumerate() {
                        rec[ri * 4 + ci] = (*v as f32).to_bits();
                    }
                }
                // (grass: the sward's own duller green, shared.glsl foliageLook 10, unless a look is asked for)
                // (a dry season's leafless share of the bush: Sub bare; not the evergreens)
                let leafless = (layer == 0 || layer == 5) && sub.bare > 0.0 && aside(&rng, 0xBA4E_1EAF) < sub.bare as f64 && !sp.names.get(vid).is_some_and(|n| ["Palm", "Pine", "Spruce", "Heather", "Yucca"].iter().any(|k| n.contains(k)));
                let lk = if wintry { if layer == 0 { LOOK_BARE } else { LOOK_WINTER } } else if leafless {
                    LOOK_BARE
                } else if layer == 5 {
                    if crate::world::foliage().is_none() { sub.look.unwrap_or(look(biome, false)) } else { look(biome, false) }
                } else if layer <= 1 { look(biome, true) } else if layer == 2 && crate::world::foliage().is_none() { sub.grass_look.unwrap_or(10) } else { 0 };
                rec[12] = (vid as u32 & 0x1FF) | ((seed & 0xFFF) << 9) | dry << 21 | lk << 28;
                let (bmin, bmax) = (info.bmin, info.bmax);
                let mut lo = [f32::MAX; 3];
                let mut hi = [f32::MIN; 3];
                for c in 0..8 {
                    let p = [
                        if c & 1 == 0 { bmin[0] } else { bmax[0] } as f64,
                        if c & 2 == 0 { bmin[1] } else { bmax[1] } as f64,
                        if c & 4 == 0 { bmin[2] } else { bmax[2] } as f64,
                    ];
                    for (k, row) in rows.iter().enumerate() {
                        let v = (row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3]) as f32;
                        lo[k] = lo[k].min(v);
                        hi[k] = hi[k].max(v);
                    }
                }
                if tile.recs.len() >= MAX_PER_TILE {
                    return tile;
                }
                tile.recs.push(rec);
                // (the wind bends it: renderer.rs wind_pad)
                {
                    let sc = (rows[0][1] * rows[0][1] + rows[1][1] * rows[1][1] + rows[2][1] * rows[2][1]).sqrt() as f32;
                    let pad = crate::renderer::wind_pad((bmax[1] - bmin[1]) * sc);
                    // (the wind leans a plant along its own ground: across its up, never along it. So the box
                    // grows by the pad along the plant's two level axes as the tile frame sees them, and not
                    // up or down: a box padded upwards and downwards too held a slab of air above every crown
                    // that low rays crossed for nothing (impostor.rint: a hit is only ever reported within its
                    // box as the wind leans it; the boughs' own motion moves where it looks, not that range))
                    let axis = |c: usize| {
                        let l = (rows[0][c] * rows[0][c] + rows[1][c] * rows[1][c] + rows[2][c] * rows[2][c]).sqrt().max(1e-12);
                        [rows[0][c] / l, rows[1][c] / l, rows[2][c] / l]
                    };
                    let (ax, az) = (axis(0), axis(2));
                    for k in 0..3 {
                        let e = pad * (ax[k] * ax[k] + az[k] * az[k]).sqrt() as f32;
                        lo[k] -= e;
                        hi[k] += e;
                    }
                }
                tile.aabbs.push([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]);
            }
        }
    }
    tile
}

/// How much of the ground is bare rock here in a desert sub-biome (13 and 15-23), as
/// globe.rchit groundMaterial draws it: in a desert (biome 13) rock from a slope (1 - cos) of
/// 0.025 to 0.12, about 13 to 28 degrees, its stony-desert rule; elsewhere (the high plateau,
/// the High Arctic) its cliff rule, 0.38 to 0.55, about 52 to 63 degrees; none in a sand sea. The
/// shader's ragging noise is left out: the plants thin over the ramp by chance instead. The slope
/// is the terrain's over 8 m. In the Red Centre (22) a monolith is rock all over (below).
fn desert_rock(terrain: &Terrain, lat: f64, lon: f64, biome: u8) -> f64 {
    let sub = terrain.sub_biome(lat, lon);
    if sub != 13 && !(15..=23).contains(&sub) {
        return 0.0;
    }
    let m = 4.0 / 111_320.0;
    let c = lat.to_radians().cos().max(0.05);
    let sx = (terrain.height(lat, lon + m / c) - terrain.height(lat, lon - m / c)) as f64 / 8.0;
    let sz = (terrain.height(lat + m, lon) - terrain.height(lat - m, lon)) as f64 / 8.0;
    let slope = 1.0 - 1.0 / (1.0 + sx * sx + sz * sz).sqrt();
    let cliff = smooth(0.38, 0.55, slope);
    if biome != b::DESERT {
        return cliff;
    }
    let mut rock = smooth(0.025, 0.12, slope).max(cliff);
    // (the Red Centre's monoliths, Uluru and Kata Tjuta: bare rock all over, their rounded tops
    // too, not only their steep flanks. Ground standing 40-60 m and more above the lowest of the
    // plain 1.2 km round it; the sand ridges are 10-30 m. The owner: "Uluru should have no grass
    // too and trees on it".)
    if sub == 22 && rock < 1.0 {
        let h0 = terrain.height(lat, lon) as f64;
        let r = 1200.0 / 111_320.0;
        let low = (0..8)
            .map(|k| {
                let a = k as f64 * std::f64::consts::FRAC_PI_4;
                terrain.height(lat + r * a.sin(), lon + r * a.cos() / c) as f64
            })
            .fold(f64::MAX, f64::min);
        rock = rock.max(smooth(40.0, 60.0, h0 - low));
    }
    if rock <= 0.0 {
        return 0.0;
    }
    rock * (1.0 - super::dem::sand_sea(lat, lon)[3].clamp(0.0, 1.0) as f64)
}

/// How much of a sub-biome's wood stands here, when its woods stand in clumps and bands (Sub
/// clumps: the share of the ground left open): a smooth field ~90 m across with ~25 m detail,
/// full by the water (a mangrove fringe, a hammock's wet edge).
fn clump_keep(terrain: &Terrain, d: DVec3, lat: f64, lon: f64, open: f32) -> f64 {
    if open <= 0.0 {
        return 1.0;
    }
    let p = d * R_EARTH;
    let f = vnoise3(p / 90.0 + DVec3::splat(41.0)) * 0.7 + vnoise3(p / 25.0 + DVec3::splat(17.0)) * 0.3;
    let wet = terrain.wetness(lat, lon, 20.0) as f64;
    smooth(open as f64 - 0.08, open as f64 + 0.08, f).max(smooth(0.3, 0.7, wet))
}

/// Where a sub-biome's young trees on open land stand in groves (Sub groves: the share of open
/// ground without them): groups of every size from a few trees to a thicket, ~15-60 m, their
/// edges fraying into single trees.
fn groves_keep(d: DVec3, open: f32) -> f64 {
    if open <= 0.0 {
        return 1.0;
    }
    let p = d * R_EARTH;
    let f = vnoise3(p / 55.0 + DVec3::splat(63.0)) * 0.55 + vnoise3(p / 18.0 + DVec3::splat(29.0)) * 0.3 + vnoise3(p / 6.0 + DVec3::splat(5.0)) * 0.15;
    // (1.6x where the field is high: a thicket; a few strays where it is low)
    (1.6 * smooth(open as f64 - 0.06, open as f64 + 0.1, f)).max(0.04)
}

/// The middle layer of a biome's woods where no sub-biome says otherwise (forest.rs Sub
/// saplings): the wet and dry tropics and mangroves are sealed to the ground, a temperate or
/// boreal wood has its young trees mostly along the edges, open country next to none.
fn sapling_share(biome: u8) -> f32 {
    match biome {
        b::TROPICAL_MOIST | b::TROPICAL_DRY => 0.55,
        b::MANGROVES => 0.7,
        b::SUBTROPICAL_FLOODED => 0.4,
        b::MEDITERRANEAN => 0.3,
        b::BOREAL => 0.25,
        b::TEMPERATE_CONIFER => 0.22,
        b::TEMPERATE_BROADLEAF | b::FLOODED => 0.18,
        b::TEMPERATE_GRASSLAND | b::MONTANE | b::TROPICAL_CONIFER => 0.08,
        _ => 0.0,
    }
}

/// Words per plant record (rt.glsl PlantRec: 3x4 rows, variant | seed << 8; 52 bytes).
pub const REC_WORDS: usize = 13;

pub struct TreeTile {
    pub id: TileId,
    pub center: DVec3,
    /// rt.glsl PlantRec: object -> tile 3x4 rows, then variant | seed << 8 and padding (16 x 4 bytes)
    pub recs: Vec<[u32; REC_WORDS]>,
    /// tile-local AABB per tree
    pub aabbs: Vec<[f32; 6]>,
}

/// How strongly the species fields concentrate a species (e^(+-CONTRAST/2) around its mean share).
const CONTRAST: f64 = 2.3;

/// Smooth value noise in 3D (Earth-fixed metres / scale), in [0, 1].
fn smooth(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn vnoise3(p: DVec3) -> f64 {
    let c = p.floor();
    let f = p - c;
    let u = f * f * (DVec3::splat(3.0) - 2.0 * f);
    let h = |x: f64, y: f64, z: f64| {
        let k = hash(((c.x + x) as i64 as u64).wrapping_mul(0x9E37) ^ ((c.y + y) as i64 as u64).wrapping_mul(0x85EB_CA6B) ^ ((c.z + z) as i64 as u64).wrapping_mul(0xC2B2_AE35));
        (k >> 11) as f64 / (1u64 << 53) as f64
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(h(0.0, 0.0, 0.0), h(1.0, 0.0, 0.0), u.x);
    let x10 = lerp(h(0.0, 1.0, 0.0), h(1.0, 1.0, 0.0), u.x);
    let x01 = lerp(h(0.0, 0.0, 1.0), h(1.0, 0.0, 1.0), u.x);
    let x11 = lerp(h(0.0, 1.0, 1.0), h(1.0, 1.0, 1.0), u.x);
    lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z)
}

/// A smooth field (0..1) for `seed` at a point (ECEF, m) with local vertical `up` and altitude
/// `alt`: ~260 m across horizontally but ~70 m vertically, so its highs and lows run as bands
/// along the contours of a slope, not as blobs.
fn contour_field(p: DVec3, up: DVec3, alt: f64, seed: f64) -> f64 {
    let q = p / 260.0 + up * (alt * (1.0 / 70.0 - 1.0 / 260.0)) + DVec3::new(seed * 31.7, seed * 17.3, seed * 7.9);
    0.65 * vnoise3(q) + 0.35 * vnoise3(q * 2.3 + DVec3::splat(5.1))
}

fn hash(a: u64) -> u64 {
    let mut x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 29)
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = hash(self.0.wrapping_add(0x632B_E59B_D9B4_E019));
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Trees of each biome (biomes.rs numbers; index 0: no biome data), as catalog species names
/// (substrings) with weights. Species not downloaded are skipped, so a new Quixel species grows
/// where it belongs as soon as it is in the catalog; where none of a biome's are present, the
/// temperate list stands in. Stand-ins for species Quixel has no scan of follow docs/EARTH_PLAN.md
/// section 5 (e.g. birch for eucalyptus, oak for acacia and teak, poplar crowns for rainforest).
const LIST_EUCALYPT: usize = 16;
const LIST_PALMS: usize = 17;
const BIOME_TREES: [&[(&str, f32)]; 18] = [
    /* 0 none     */ &[("Silver_Birch", 0.5), ("Norway_Spruce", 0.5)],
    // (broad, rounded crowns stand in for the rainforest canopy; no columnar poplars)
    // (the survey: palms and bamboo leading an inland rainforest said "somewhere else"; the
    // shore's palms are LIST_PALMS)
    /* 1 tropical moist */ &[("English_Oak", 0.3), ("European_Beech", 0.18), ("Norway_Maple", 0.14), ("Black_Alder", 0.14), ("European_Hornbeam", 0.12), ("Common_Hazel", 0.07), ("Giant_Bamboo", 0.03), ("Tropical_Palm", 0.02)],
    // (a dry forest is low, crooked and many-stemmed: hornbeam, hazel and willow, no pine or palm)
    /* 2 tropical dry   */ &[("English_Oak", 0.3), ("European_Hornbeam", 0.2), ("Common_Hazel", 0.16), ("Goat_Willow", 0.12), ("Norway_Maple", 0.12), ("Elder", 0.1)],
    /* 3 tropical conifer */ &[("Baltic_Pine", 0.6), ("English_Oak", 0.4)],
    /* 4 temperate broadleaf */ &[("European_Beech", 0.3), ("English_Oak", 0.22), ("Norway_Maple", 0.1), ("European_Hornbeam", 0.06), ("Silver_Birch", 0.08), ("European_Aspen", 0.07), ("Common_Hazel", 0.07), ("Rowan", 0.04), ("Norway_Spruce", 0.04), ("Elder", 0.02)],
    /* 5 temperate conifer */ &[("Norway_Spruce", 0.4), ("Baltic_Pine", 0.2), ("European_Beech", 0.16), ("Silver_Birch", 0.06), ("European_Aspen", 0.06), ("Rowan", 0.05), ("Norway_Maple", 0.04), ("Dead_Pine", 0.03)],
    /* 6 boreal   */ &[("Norway_Spruce", 0.38), ("Baltic_Pine", 0.3), ("Silver_Birch", 0.2), ("European_Aspen", 0.08), ("Rowan", 0.02), ("Dead_Pine", 0.02)],
    // (flat-topped and spreading: oak and the umbrella of the Aleppo pine; no birch, palm, bamboo)
    /* 7 savanna  */ &[("English_Oak", 0.55), ("Aleppo_Pine", 0.25), ("Goat_Willow", 0.12), ("Dead_Pine", 0.08)],
    // (round crowns along the creeks; poplars stood on the prairie like spires)
    /* 8 temperate grassland */ &[("English_Oak", 0.45), ("Norway_Maple", 0.2), ("Goat_Willow", 0.25), ("Silver_Birch", 0.1)],
    /* 9 flooded  */ &[("Goat_Willow", 0.5), ("Black_Alder", 0.4), ("Silver_Birch", 0.1)],
    /* 10 montane */ &[("Baltic_Pine", 0.45), ("Norway_Spruce", 0.3), ("Silver_Birch", 0.15), ("Rowan", 0.1)],
    /* 11 tundra  */ &[("Silver_Birch", 0.5), ("Goat_Willow", 0.3), ("Baltic_Pine", 0.2)],
    /* 12 Mediterranean */ &[("Aleppo_Pine", 0.5), ("English_Oak", 0.35), ("Baltic_Pine", 0.15)],
    // (small shrubby trees along the washes; an oasis has its palms, LIST_PALMS)
    /* 13 desert  */ &[("Goat_Willow", 0.4), ("Common_Hazel", 0.3), ("Aleppo_Pine", 0.2), ("Tropical_Palm", 0.1)],
    // (dense, low, rounded crowns: willow, alder, hazel and elder stand in for red and black
    // mangrove; the mangrove look darkens them to the glossy olive-green of the real thing)
    /* 14 mangroves */ &[("Goat_Willow", 0.34), ("Black_Alder", 0.3), ("Common_Hazel", 0.2), ("Elder", 0.16)],
    // (hammocks in the sawgrass: oak for live oak, the tropical palm for the cabbage palm, alder,
    // willow and hazel for the wet hardwoods)
    /* 15 subtropical flooded */ &[("English_Oak", 0.32), ("Black_Alder", 0.2), ("Goat_Willow", 0.18), ("Tropical_Palm", 0.16), ("Common_Hazel", 0.14)],
    // (eucalypt country: open, spreading, pale-trunked crowns, few of them spires; the pine for
    // cypress-pine and she-oak, the dead pine for the grey stags that stand in every such forest)
    /* 16 eucalypt */ &[("Silver_Birch", 0.3), ("English_Oak", 0.28), ("Norway_Maple", 0.12), ("Black_Alder", 0.1), ("European_Beech", 0.08), ("European_Aspen", 0.05), ("Aleppo_Pine", 0.04), ("Dead_Pine", 0.03)],
    // (a tropical shore: coconut and fan palms, with the odd broad crown and bamboo among them)
    /* 17 palms */ &[("Coconut_Palm", 0.82), ("English_Oak", 0.09), ("Common_Hazel", 0.05), ("Giant_Bamboo", 0.04)],
];
/// Sub-biomes. A biome is a quarter of a continent, and one list of trees for all of it puts
/// the same wood in Costa Rica's cloud forest and the Congo's lowland, in Bavaria's beech and
/// Appalachia's oak. The ecoregion map the biomes come from (biomes.rs: 846 ecoregions) names the
/// place more closely, and an ecoregion can belong to a sub-biome that says what the biome
/// leaves open: which of the library's trees lead and in what shares, how many of the land
/// cover's trees stand, how tall they grow, how dry and what green they are, and how thick the
/// shrubs, ferns and grass under them. Each was set against Street View and the satellite
/// picture of a real place in it (docs/BIOMES.md), with the plants there are: what the library
/// lacks (vines, tree ferns, acacias, saguaros) no setting gives.
pub struct Sub {
    pub name: &'static str,
    /// its trees (as BIOME_TREES; empty: the biome's)
    trees: &'static [(&'static str, f32)],
    /// the share of the land cover's trees that stand (1: all)
    density: f32,
    /// how tall its trees grow, against the scans' own height, and how wide (a thicket is low,
    /// not thin: scaled down whole, its crowns leave the ground between them bare)
    height: f32,
    width: f32,
    /// dryness 0..15 and foliage look (None: the biome's)
    dry: Option<u32>,
    look: Option<u32>,
    /// how thick its shrubs, ferns and grass stand, against the biome's (1)
    shrubs: f32,
    ferns: f32,
    grass: f32,
    /// the share of candidates that grow a tree on open land the land cover has as grass,
    /// shrub or bare (a bushveld's trees stand one every 20 to 50 m all over it; the 10 m land
    /// cover sees its groves and calls the rest grass)
    scatter: f32,
    /// no palms among its trees (the tropical shore's palms do not come inland here)
    no_palms: bool,
    /// plants its floor leaves out, by catalog name (palms and big tropical leaves on a pine
    /// forest's floor; a shrub that carries its autumn fruit in June)
    skip: &'static [&'static str],
    /// the middle layer: the share of candidates (one every 3 m) under its trees that grow a
    /// young tree of its own kinds, 1 to 4.5 m tall, and more of them along a wood's edge where
    /// the saplings make a wall (None: the biome's, sapling_share)
    saplings: Option<f32>,
    /// the share of candidates on open land the cover maps as grass or moss that grow a shrub
    /// (a Cascades ski run is shrub to the waist, not lawn; 0: the biome's own few)
    open_shrubs: f32,
    /// how large its grass tufts grow (a sawgrass sheet, prairie to the thigh)
    grass_size: f32,
    /// which grass its open land carries: 0 the land cover's (a meadow's fresh green), 1 the
    /// wet grasses (sedge, reed), 2 the dry ones (the second review: one lawn-green grass turned
    /// up in every climate, the desert and the dry puna too)
    sward: u8,
    /// young trees on open land too, as a share of the candidates (a bushveld's thorn scrub to
    /// head height, Ronda's evergreen-oak thickets: young oaks and willows stand in for them)
    open_saplings: f32,
    /// woods in clumps and bands with open flats between (0: as the land cover has them): the
    /// share of the ground left open, by a field ~90 m across; the water's edge keeps its fringe
    clumps: f32,
    /// how large its shrubs grow against their scans (a maquis to the waist, a bushveld's thorn
    /// scrub to head height: one shrub every 3-4 m of a scan's size covered a tenth of the ground)
    shrub_size: f32,
    /// its young trees on open land in groups of uneven size with gaps between (the share of
    /// open ground left without them), not an even scatter (0: even)
    groves: f32,
    /// its desert plants spread evenly over the ground, not gathered along the washes (a
    /// gravel plain's tufts, a sagebrush flat)
    even: bool,
    /// the share of its broadleaf trees and shrubs that stand leafless (the bushveld in the June
    /// dry season: grey-brown bush; LOOK_BARE)
    bare: f32,
    /// the look of its grass (shared.glsl foliageLook) where not the sward's green (10): a
    /// desert's tufts are straw and grey-green (6, dusty), not a watered lawn's
    grass_look: Option<u32>,
}

pub const SUBS: &[Sub] = &[
    Sub { name: "the biome's own", trees: &[], density: 1.0, height: 1.0, width: 1.0, dry: None, look: None, shrubs: 1.0, ferns: 1.0, grass: 1.0, scatter: 0.0, no_palms: false, saplings: None, open_shrubs: 0.0, grass_size: 1.0, sward: 0, open_saplings: 0.0, clumps: 0.0, shrub_size: 1.0, groves: 0.0, even: false, bare: 0.0, grass_look: None, skip: &[] },
    // Braulio Carrillo, Costa Rica: a closed wall of broad dark crowns, the floor all fern and
    // big leaf, no ground to be seen. (Palms and bamboo led; the floor was a lawn.)
    Sub {
        name: "wet tropical forest",
        trees: &[("English_Oak", 0.3), ("Black_Alder", 0.2), ("European_Hornbeam", 0.14), ("Norway_Maple", 0.14), ("European_Beech", 0.1), ("Common_Hazel", 0.07), ("Giant_Bamboo", 0.03), ("Tropical_Palm", 0.02)],
        density: 1.0,
        height: 1.25,
        width: 1.45,
        dry: Some(0),
        look: Some(1),
        shrubs: 5.0,
        ferns: 3.0,
        grass: 0.2,
        scatter: 0.0,
        no_palms: false,
        saplings: Some(0.9),
        open_shrubs: 0.6,
        grass_size: 1.5,
        sward: 0,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.4,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Spindle", "Heather", "Bilberry", "Poppy", "Dandelion"],
    },
    // Yucatan: a thicket 6 to 12 m tall, crooked and many-stemmed, closed to the ground, green
    // in June; no palm, pine or bamboo in it. (It was a coconut grove on sand.)
    Sub {
        name: "tropical dry thicket",
        trees: &[("European_Hornbeam", 0.24), ("Common_Hazel", 0.2), ("Goat_Willow", 0.16), ("English_Oak", 0.15), ("Elder", 0.1), ("Rowan", 0.15)],
        density: 1.0,
        height: 0.5,
        width: 1.5,
        dry: Some(2),
        look: Some(1),
        shrubs: 3.0,
        ferns: 0.3,
        grass: 0.5,
        scatter: 0.5,
        no_palms: true,
        saplings: Some(0.75),
        open_shrubs: 0.6,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.5,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Spindle", "Heather", "Bilberry", "Poppy", "Dandelion", "Fern"],
    },
    // Sierra Madre Occidental: open pine on bare gravel and dry bunch grass, a few dark round
    // oaks under it. (Birch saplings, ferns and fan palms stood on its floor.)
    Sub {
        name: "pine and oak of a dry mountain",
        trees: &[("Baltic_Pine", 0.86), ("Aleppo_Pine", 0.08), ("English_Oak", 0.06)],
        density: 0.8,
        height: 1.0,
        width: 1.0,
        dry: Some(6),
        look: Some(3),
        shrubs: 1.0,
        ferns: 0.0,
        grass: 1.0,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Poppy", "Dandelion"],
    },
    // Steigerwald: tall grey-trunked beech under one closed roof, oak and hornbeam among it,
    // little under it. (White birch and aspen trunks led.)
    Sub {
        name: "European beech forest",
        trees: &[("European_Beech", 0.76), ("English_Oak", 0.13), ("European_Hornbeam", 0.05), ("Norway_Maple", 0.03), ("Norway_Spruce", 0.02), ("Silver_Birch", 0.01)],
        density: 1.0,
        height: 1.25,
        width: 1.15,
        dry: None,
        look: Some(11),
        shrubs: 0.5,
        ferns: 0.6,
        grass: 0.5,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.15),
        open_shrubs: 0.0,
        grass_size: 1.0,
        sward: 0,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Yucca", "Cacti", "Spindle"],
    },
    // The Cascades: almost nothing but narrow dark spires, bilberry and fern under them.
    // (Round-crowned pines and lime-green birches stood in front.)
    Sub {
        name: "dark spire forest of the Pacific mountains",
        trees: &[("Norway_Spruce", 0.94), ("Dead_Pine", 0.04), ("European_Aspen", 0.02)],
        density: 1.0,
        height: 1.15,
        width: 1.15,
        dry: None,
        look: Some(3),
        shrubs: 2.2,
        ferns: 1.5,
        grass: 0.3,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.3),
        open_shrubs: 1.0,
        grass_size: 1.0,
        sward: 0,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.5,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Yucca", "Cacti", "Spindle", "Poppy", "Dandelion"],
    },
    // Kainuu, Finland: slim pine and dark spruce two or three metres apart, birch among them
    // and thick at the edges, bilberry and heather under them, everything a cold dark green.
    // (Fat trunks far apart on yellow litter, hardly a birch.)
    Sub {
        name: "pine and spruce taiga",
        trees: &[("Baltic_Pine", 0.44), ("Norway_Spruce", 0.3), ("Silver_Birch", 0.22), ("European_Aspen", 0.02), ("Rowan", 0.01), ("Goat_Willow", 0.01)],
        density: 1.0,
        height: 0.78,
        width: 0.5,
        dry: Some(0),
        look: Some(3),
        shrubs: 2.5,
        ferns: 2.5,
        grass: 0.6,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.3),
        open_shrubs: 0.3,
        grass_size: 1.4,
        sward: 0,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Fern", "Bracken", "Anemone", "Palm", "Xanadu", "Yucca", "Cacti", "Spindle", "Poppy", "Dandelion"],
    },
    // Kruger: thorn scrub to head height over a third of the ground, a low spreading tree
    // every 20 to 50 m everywhere, red earth between. (A grass plain with a few green groves.)
    Sub {
        name: "African bushveld",
        trees: &[("English_Oak", 0.5), ("Aleppo_Pine", 0.3), ("Dead_Pine", 0.1), ("Goat_Willow", 0.1)],
        density: 1.0,
        height: 0.3,
        width: 0.55,
        dry: Some(12),
        look: None,
        shrubs: 3.0,
        ferns: 0.0,
        grass: 1.0,
        scatter: 0.08,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.8,
        grass_size: 1.2,
        sward: 2,
        open_saplings: 0.3,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.6,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Heather", "Bilberry", "Poppy", "Dandelion"],
    },
    // The Flint Hills: closed grass to the thigh, green in June with last year's tan in it;
    // round broadleaf crowns along the creeks and nowhere else. (Sparse tufts on yellow, poppies,
    // columnar poplars like spires.)
    Sub {
        name: "tallgrass prairie",
        trees: &[("English_Oak", 0.5), ("Norway_Maple", 0.25), ("Goat_Willow", 0.25)],
        density: 1.0,
        height: 0.85,
        width: 0.9,
        dry: Some(3),
        look: None,
        shrubs: 0.5,
        ferns: 0.0,
        grass: 4.0,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.35),
        open_shrubs: 0.0,
        grass_size: 1.5,
        sward: 0,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Yucca", "Cacti", "Spindle", "Poppy", "Dandelion", "Heather"],
    },
    // The Everglades: one sheet of fine olive sawgrass to the chest, small dark domes of
    // willow and bay far apart. (Cane like maize, tall bright groves with feather palms.)
    Sub {
        name: "subtropical marsh",
        trees: &[("Goat_Willow", 0.5), ("Black_Alder", 0.4), ("Common_Hazel", 0.06), ("Tropical_Palm", 0.04)],
        density: 1.0,
        height: 0.3,
        width: 0.85,
        dry: Some(4),
        look: Some(2),
        shrubs: 1.0,
        ferns: 0.15,
        grass: 4.0,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.35),
        open_shrubs: 0.0,
        grass_size: 0.55,
        sward: 1,
        open_saplings: 0.0,
        clumps: 0.5,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Cotton", "Spindle", "Heather", "Bilberry", "Poppy", "Dandelion", "Cacti", "Yucca"],
    },
    // The Altiplano: no tree; stiff blond bunchgrass to the knee over most of the ground, tan
    // turf and bare soil between, nothing green in the dry season. (A green hillside.)
    Sub {
        name: "dry puna",
        trees: &[("Dead_Pine", 1.0)],
        density: 0.0,
        height: 1.0,
        width: 1.0,
        dry: Some(15),
        look: None,
        shrubs: 0.5,
        ferns: 0.0,
        grass: 3.0,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 1.25,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Wheat", "Marram", "Tall_Grass", "Wild_Grass", "Ribbon", "Cotton", "Poppy", "Dandelion", "Palm", "Xanadu", "Spindle", "Heather", "Bilberry"],
    },
    // The Arctic foothills, Alaska: no tree; every square metre tussock and dwarf shrub to the
    // knee, willow to the waist along the drainage, olive and tan. (A lawn with a tuft every
    // few metres.)
    Sub {
        name: "tussock tundra",
        trees: &[("Goat_Willow", 1.0)],
        density: 1.0,
        height: 0.06,
        width: 0.12,
        dry: Some(4),
        look: None,
        shrubs: 3.0,
        ferns: 0.0,
        grass: 3.0,
        scatter: 0.02,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 1.0,
        grass_size: 1.3,
        sward: 1,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Tall_Grass", "Wild_Grass", "Ribbon", "Wheat", "Poppy", "Dandelion", "Palm", "Xanadu", "Fern", "Spindle", "Yucca", "Cacti"],
    },
    // The Serrania de Ronda: waist-high olive scrub over nine tenths of the slopes, round and
    // flat-topped pines and dark evergreen oaks 6 to 12 m tall, singly and in stands that fray
    // at their edges. (A tall central European mixed wood on a lawn.)
    Sub {
        name: "Mediterranean scrub and pine",
        trees: &[("Aleppo_Pine", 0.6), ("English_Oak", 0.4)],
        density: 1.0,
        height: 0.45,
        width: 0.75,
        dry: Some(9),
        look: None,
        shrubs: 3.0,
        ferns: 0.0,
        grass: 0.2,
        scatter: 0.02,
        no_palms: true,
        saplings: Some(0.4),
        open_shrubs: 1.0,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.3,
        clumps: 0.0,
        shrub_size: 2.0,
        groves: 0.6,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass"],
    },
    // The Sonoran uplands: a shrub, a cactus or a small tree every few metres over stony tan
    // gravel, a third to a half of the ground covered. (An empty sand plain.)
    Sub {
        name: "Sonoran upland",
        trees: &[("Goat_Willow", 0.6), ("Common_Hazel", 0.4)],
        density: 1.0,
        height: 0.18,
        width: 0.3,
        dry: Some(13),
        look: None,
        shrubs: 3.0,
        ferns: 0.0,
        grass: 1.5,
        scatter: 0.03,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.08,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Cotton", "Ribbon"],
    },
    // Card Sound: a thicket 4 to 7 m tall, leafy to the ground, dark and glossy, no way into
    // it; mud under it. (A park of tall clear-trunked trees on a lawn.)
    Sub {
        name: "mangrove thicket",
        trees: &[("Goat_Willow", 0.34), ("Black_Alder", 0.3), ("Common_Hazel", 0.2), ("Elder", 0.16)],
        density: 1.0,
        height: 0.3,
        width: 0.85,
        dry: Some(0),
        look: Some(2),
        shrubs: 2.5,
        ferns: 0.5,
        grass: 0.2,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.8),
        open_shrubs: 0.5,
        grass_size: 1.0,
        sward: 1,
        open_saplings: 0.0,
        clumps: 0.45,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Spindle", "Heather", "Bilberry", "Poppy", "Dandelion", "Yucca", "Cacti"],
    },
    // 15: the stony Sahara and Arabia (Zagora): bare tan gravel, a low grey dwarf shrub every few metres (5-8%), no grass, no tree
    Sub {
        name: "stony Saharan plain",
        trees: &[],
        density: 0.0,
        height: 1.0,
        width: 1.0,
        dry: Some(15),
        look: None,
        shrubs: 0.6,
        ferns: 0.0,
        grass: 0.05,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 0.5,
        groves: 0.0,
        even: true,
        bare: 0.0,
        grass_look: Some(6),
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Cotton", "Ribbon", "Wheat", "Marram", "Grass_Clumps", "Yucca", "Cacti", "Dead"],
    },
    // 16: Wadi Rum's sand valleys: red sand, a dark shrub every few tens of metres (1%)
    Sub {
        name: "red sand valleys",
        trees: &[],
        density: 0.0,
        height: 1.0,
        width: 1.0,
        dry: Some(15),
        look: None,
        shrubs: 0.12,
        ferns: 0.0,
        grass: 0.0,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 0.7,
        groves: 0.0,
        even: true,
        bare: 0.0,
        grass_look: Some(6),
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Cotton", "Ribbon", "Wheat", "Marram", "Grass_Clumps", "Yucca", "Cacti"],
    },
    // 17: the Atacama: no plant at all to the horizon, pinkish-beige gravel
    Sub {
        name: "hyper-arid desert",
        trees: &[],
        density: 0.0,
        height: 1.0,
        width: 1.0,
        dry: Some(15),
        look: None,
        shrubs: 0.0,
        ferns: 0.0,
        grass: 0.0,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: Some(6),
        skip: &[],
    },
    // 18: the Gobi's gravel steppe: short dry tufts evenly over a quarter of the ground, a dwarf shrub here and there, no tree
    Sub {
        name: "Gobi gravel steppe",
        trees: &[],
        density: 0.0,
        height: 1.0,
        width: 1.0,
        dry: Some(15),
        look: None,
        shrubs: 0.15,
        ferns: 0.0,
        grass: 5.0,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 0.6,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 0.5,
        groves: 0.0,
        even: true,
        bare: 0.0,
        grass_look: Some(6),
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Cotton", "Ribbon", "Wheat", "Marram", "Grass_Clumps", "Yucca", "Cacti"],
    },
    // 19: the Ladakh plateau: tiny tufts and cushions metres apart (5%) on buff scree, sedge turf along the streams
    Sub {
        name: "high cold plateau",
        trees: &[],
        density: 0.0,
        height: 1.0,
        width: 1.0,
        dry: Some(15),
        look: None,
        shrubs: 0.0,
        ferns: 0.0,
        grass: 0.12,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 0.35,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: Some(6),
        skip: &["Palm", "Xanadu", "Fern", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Ribbon", "Wheat", "Marram", "Spindle"],
    },
    // 20: the Great Basin: dark pinyon and juniper on the ranges (Aleppo pine, small and dark, stands in), silver sagebrush over a third of the ground (greasewood), dry bunchgrass; no cactus
    Sub {
        name: "sagebrush and pinyon",
        trees: &[("Aleppo_Pine", 0.8), ("Baltic_Pine", 0.2)],
        density: 1.0,
        height: 0.35,
        width: 0.5,
        dry: Some(13),
        look: Some(3),
        shrubs: 3.0,
        ferns: 0.0,
        grass: 0.6,
        scatter: 0.02,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.9,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: Some(6),
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Cotton", "Ribbon", "Wheat", "Marram", "Grass_Clumps", "Yucca", "Cacti", "Dead", "Huckleberry"],
    },
    // 21: the Mojave: creosote (greasewood) every few metres and yuccas on stony tan ground; no columnar cactus, no tree
    Sub {
        name: "Mojave creosote and yucca",
        trees: &[],
        density: 0.0,
        height: 1.0,
        width: 1.0,
        dry: Some(13),
        look: None,
        shrubs: 2.0,
        ferns: 0.0,
        grass: 0.3,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 1.0,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: true,
        bare: 0.0,
        grass_look: Some(6),
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Cotton", "Ribbon", "Wheat", "Marram", "Grass_Clumps", "Cacti", "Huckleberry"],
    },
    // 22: Australia's Red Centre: red dirt with a tuft here and there (the owner, flying it: "that desert has barely any
    // grass", "faraway = dirt then you have heaps of grass close"; at grass 5 the near ground was a field of tufts)
    // (grass 0.5 x 0.12 x 1.6: one 2.3 m candidate in ten keeps a tuft, 0.7 of the 2.9 m dry-grass patch: ~6% of the ground in outline), grey-green shrubs, small trees in groves in the swales and singly between (stand-in trees: desert oak, mulga and eucalypt are missing; Aleppo pine and birch in the eucalypt look)
    Sub {
        name: "spinifex and desert groves",
        trees: &[("Aleppo_Pine", 0.5), ("Silver_Birch", 0.3), ("English_Oak", 0.2)],
        density: 1.0,
        height: 0.3,
        width: 0.45,
        dry: Some(12),
        look: Some(9),
        shrubs: 1.5,
        ferns: 0.0,
        grass: 0.5,
        scatter: 0.04,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 0.7,
        sward: 2,
        open_saplings: 0.0,
        clumps: 0.7,
        shrub_size: 1.0,
        groves: 0.0,
        even: true,
        bare: 0.0,
        grass_look: Some(6),
        skip: &["Palm", "Xanadu", "Fern", "Spindle", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Cotton", "Ribbon", "Wheat", "Marram", "Grass_Clumps", "Yucca", "Cacti"],
    },
    // 23: the High Arctic (Svalbard): no shrub or tree; moss and a few low tufts on the valley floor, grey-brown scree
    Sub {
        name: "High Arctic",
        trees: &[],
        density: 0.0,
        height: 1.0,
        width: 1.0,
        dry: Some(4),
        look: None,
        shrubs: 0.0,
        ferns: 0.0,
        grass: 0.35,
        scatter: 0.0,
        no_palms: true,
        saplings: Some(0.0),
        open_shrubs: 0.0,
        grass_size: 0.6,
        sward: 1,
        open_saplings: 0.0,
        clumps: 0.0,
        shrub_size: 1.0,
        groves: 0.0,
        even: false,
        bare: 0.0,
        grass_look: None,
        skip: &["Palm", "Xanadu", "Fern", "Bilberry", "Heather", "Poppy", "Dandelion", "Tall_Grass", "Wild_Grass", "Ribbon", "Wheat", "Marram", "Spindle", "Reed"],
    },
];

/// The sub-biome of an ecoregion, from its biome, its realm and its name (biomes.rs).
pub fn sub_index(biome: u8, realm: &str, name: &str) -> u8 {
    let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
    // (the second survey's places first: they name their ecoregions)
    if has(&["Atacama", "Sechura", "Namib Desert"]) {
        return 17;
    }
    if has(&["Red Sea-Arabian Desert"]) {
        return 16;
    }
    if biome == b::DESERT && realm == "Palearctic" && has(&["Sahar", "Arabian desert", "North Arabian desert", "South Arabian plains", "Mesopotamian", "Central Persian", "Red Sea coastal", "Gulf coastal", "Baluchistan", "Tibesti", "montane xeric"]) {
        return 15;
    }
    if has(&["Gobi", "Junggar", "Qaidam"]) {
        return 18;
    }
    if biome == b::MONTANE && has(&["Tibetan Plateau alpine steppe", "Kunlun Mountains alpine desert", "Pamir alpine desert"]) {
        return 19;
    }
    if biome == b::DESERT && has(&["Great Basin", "Wyoming Basin", "Snake-Columbia", "Colorado Plateau"]) {
        return 20;
    }
    if has(&["Mojave"]) {
        return 21;
    }
    if biome == b::DESERT && realm == "Australasia" {
        return 22;
    }
    if has(&["Arctic desert"]) {
        return 23;
    }
    match biome {
        b::TROPICAL_MOIST => 1,
        b::TROPICAL_DRY if matches!(realm, "Neotropic" | "Afrotropic" | "Indomalayan") => 2,
        b::TROPICAL_CONIFER => 3,
        b::TEMPERATE_BROADLEAF
            if realm == "Palearctic"
                && has(&["European", "Atlantic", "Baltic", "Carpathian", "Pannonian", "Balkan", "English", "Celtic", "Sarmatic", "Dinaric", "Alps", "Pyrenees", "Cantabrian", "Po Basin", "Rodope", "Caucasus", "North Sea"]) =>
        {
            4
        }
        // (the wet Pacific coast and the Cascades only, where it was reviewed. Over every
        // Nearctic conifer forest it gave the Sierra Nevada, the Rockies and the Piney Woods its
        // Norway spruce, whose needles are olive (albedo r/g 1.03 lit at Yosemite, against 0.76
        // for the biome's own trees): the owner, over Yosemite, "the colour tinting is breaking
        // this scene")
        b::TEMPERATE_CONIFER if realm == "Nearctic" && has(&["British Columbia coastal", "Central Pacific Northwest coastal", "Central-Southern Cascades", "North Cascades", "Northern Pacific Alaskan coastal", "Puget lowland", "Queen Charlotte", "Northern California coastal"]) => 5,
        b::BOREAL if realm == "Palearctic" => 6,
        b::SAVANNA if realm == "Afrotropic" => 7,
        b::TEMPERATE_GRASSLAND if realm == "Nearctic" => 8,
        b::FLOODED if matches!(realm, "Neotropic" | "Nearctic") => 9,
        b::MONTANE if realm == "Neotropic" => 10,
        b::TUNDRA => 11,
        b::MEDITERRANEAN if realm == "Palearctic" => 12,
        b::DESERT if realm == "Nearctic" => 13,
        b::MANGROVES => 14,
        _ => 0,
    }
}

/// Wet ground (water nearby) favours these, in any biome where they are not out of place.
const WET_TREES: &[(&str, f32)] = &[("Black_Alder", 2.5), ("Goat_Willow", 1.5), ("Black_Poplar", 0.25)];
/// Conifers: they take over with altitude in the temperate and montane biomes (4, 5, 10).
const CONIFERS: &[&str] = &["Spruce", "Pine"];

/// The catalog species of each biome (indices into `Species::species`, weights, conifer?).
pub struct Roles {
    biome: Vec<Vec<(usize, f32, bool)>>,
    /// wet-ground species, weight, temperate only (not in the tropics)
    wet: Vec<(usize, f32, bool)>,
    /// per species: its snow-laden fork (tools/snow_trees.py: the species "<name>_Snow"), if there
    snow_of: Vec<Option<usize>>,
    /// per species: it keeps its foliage through the winter
    evergreen: Vec<bool>,
}

impl Roles {
    pub fn new(im: &Species) -> Self {
        // (the snow-laden forks are not species of their own: a tree becomes one where snow lies)
        let fork = |n: &str| n.ends_with("_Snow");
        let find = |k: &str| im.species.iter().position(|s| s.0.contains(k) && !fork(&s.0) && !s.1.is_empty());
        let resolve = |list: &[(&str, f32)]| -> Vec<(usize, f32, bool)> {
            list.iter().filter_map(|(n, w)| find(n).map(|i| (i, *w, CONIFERS.iter().any(|c| n.contains(c))))).collect()
        };
        // (the biomes' lists, then the sub-biomes': list BIOME_TREES.len() + k is SUBS[k]'s)
        let mut biome: Vec<Vec<(usize, f32, bool)>> = BIOME_TREES.iter().map(|l| resolve(l)).chain(SUBS.iter().map(|s| resolve(s.trees))).collect();
        let temperate = biome[4].clone();
        let any: Vec<(usize, f32, bool)> = (0..im.species.len()).filter(|i| !im.species[*i].1.is_empty() && !fork(&im.species[*i].0)).map(|i| (i, 1.0, false)).collect();
        for b in biome.iter_mut() {
            if b.is_empty() {
                *b = if temperate.is_empty() { any.clone() } else { temperate.clone() };
            }
        }
        let wet = WET_TREES.iter().filter_map(|(n, w)| find(n).map(|i| (i, *w, n.contains("Poplar")))).collect();
        let snow_of = im.species.iter().map(|s| im.species.iter().position(|t| t.0 == format!("{}_Snow", s.0) && !t.1.is_empty())).collect();
        let evergreen = im.species.iter().map(|s| EVERGREEN.iter().any(|e| s.0.contains(e))).collect();
        Roles { biome, wet, snow_of, evergreen }
    }

    fn is_empty(&self) -> bool {
        self.biome.iter().all(|b| b.is_empty())
    }

    /// A species for a tree at this site: the biome's mix, conifers higher up in the temperate
    /// and montane biomes, alders / willows / poplars on wet ground. `r` in [0, 1).
    fn pick(&self, list: usize, biome: u8, alt: f32, wet: f32, cool: f32, field: &dyn Fn(usize) -> f32, r: f32) -> Option<usize> {
        let list = self.biome.get(list).unwrap_or(&self.biome[0]);
        let lowland = 1.0 - ((alt - 800.0) / 700.0).clamp(0.0, 1.0);
        // (eucalypt country has no conifer belt: its mountain forests are eucalypts to the treeline)
        let mountains = matches!(biome, b::TEMPERATE_BROADLEAF | b::TEMPERATE_CONIFER | b::MONTANE) && !std::ptr::eq(list, &self.biome[LIST_EUCALYPT]);
        let mut w: Vec<(usize, f32)> = list
            .iter()
            .map(|&(i, wt, conifer)| {
                let alt_k = if !mountains { 1.0 } else if conifer { 0.35 + 0.65 * (1.0 - lowland) } else { 0.3 + 0.7 * lowland };
                let aspect = if conifer { 1.0 + 0.7 * cool } else { 1.0 - 0.4 * cool };
                (i, wt * alt_k * aspect.max(0.1) * (1.0 - 0.6 * wet) * field(i))
            })
            .collect();
        if wet > 0.0 && biome != b::DESERT && !std::ptr::eq(list, &self.biome[LIST_PALMS]) {
            let tropical = matches!(biome, b::TROPICAL_MOIST | b::TROPICAL_DRY | b::TROPICAL_CONIFER | b::SAVANNA | b::MANGROVES | b::SUBTROPICAL_FLOODED);
            for &(i, wt, temperate) in &self.wet {
                if tropical && temperate {
                    continue;
                }
                w.push((i, wt * wet * if biome == b::BOREAL || biome == b::TUNDRA { 0.5 } else { 1.0 } * field(i)));
            }
        }
        let total: f32 = w.iter().map(|x| x.1).sum();
        if total <= 0.0 {
            return list.first().map(|x| x.0);
        }
        let mut acc = 0.0;
        for (i, wt) in &w {
            acc += wt / total;
            if r <= acc {
                return Some(*i);
            }
        }
        w.last().map(|x| x.0)
    }
}

/// Thread time by stage of growing a tree tile (ns), for the benchmark's worker line: the
/// tile's grid of heights, the candidates' tree cover, the site of each tree kept (height,
/// water, slope, species), its record.
pub static STAGE_NS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Grow the trees of one tree tile: candidates every SPACING m (jittered), kept with the
/// probability of the WorldCover tree fraction around them, species from the site (water nearby,
/// altitude), size class weighted towards mature trees.
pub fn grow_tile(id: TileId, terrain: &Terrain, im: &Species, roles: &Roles) -> TreeTile {
    let center = id.center_dir() * R_EARTH;
    let basis = tile_basis(center);
    let mut tile = TreeTile { id, center, recs: Vec::new(), aabbs: Vec::new() };
    if roles.is_empty() || terrain.cover.is_empty() {
        return tile;
    }
    let t_start = std::time::Instant::now();
    let (u0, v0, s) = id.uv();
    // same number of candidates on every level: coarser tiles keep 1 / 4^k of the trees
    let spacing = SPACING * (1u64 << (TREE_LEVEL - id.level)) as f64;
    let n = (id.edge() / spacing).ceil() as usize;
    let mut rng = Rng(hash(((id.face as u64) << 56) ^ ((id.level as u64) << 48) ^ ((id.x as u64) << 24) ^ id.y as u64));
    // The slope's facing (cool slopes favour conifers) from a coarse grid of heights over the
    // tile: 17 x 17 samples instead of two extra 30 m lookups per tree.
    const G: usize = 17;
    let fine = id.level >= TREE_LEVEL - 1;
    let gdir: Vec<DVec3> = (0..G * G).map(|k| face_dir(id.face, u0 + s * (k % G) as f64 / (G - 1) as f64, v0 + s * (k / G) as f64 / (G - 1) as f64)).collect();
    let grid: Vec<f32> = gdir
        .iter()
        .map(|d| {
            let (la, lo) = lat_lon(*d);
            terrain.height_at(la, lo, spacing)
        })
        .collect();
    let gstep = id.edge() / (G - 1) as f64;
    let mut ns = [t_start.elapsed().as_nanos() as u64, 0, 0, 0];
    // The species and age fields vary over 70-260 m: evaluated on the grid (per species, when a
    // tree first asks for it) and interpolated per tree, not ~20 noise lookups for every tree.
    let fields: std::cell::RefCell<Vec<Option<Vec<f32>>>> = std::cell::RefCell::new(vec![None; im.species.len() + 1]);
    let field_at = |slot: usize, seed: f64, fu: f64, fv: f64| -> f32 {
        let mut f = fields.borrow_mut();
        let g = f[slot].get_or_insert_with(|| {
            gdir.iter().zip(&grid).map(|(d, h)| contour_field(*d * (R_EARTH + *h as f64), *d, *h as f64, seed) as f32).collect()
        });
        let (x, y) = (fu * (G - 1) as f64, fv * (G - 1) as f64);
        let (x0, y0) = ((x as usize).min(G - 2), (y as usize).min(G - 2));
        let (tx, ty) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let at = |i: usize, j: usize| g[j * G + i];
        let a = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * tx;
        let b = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * tx;
        a + (b - a) * ty
    };
    for j in 0..n {
        for i in 0..n {
            let (fu, fv) = ((i as f64 + rng.f()) / n as f64, (j as f64 + rng.f()) / n as f64);
            let r_keep = rng.f();
            let t0 = std::time::Instant::now();
            let d = face_dir(id.face, u0 + fu * s, v0 + fv * s);
            let (lat, lon) = lat_lon(d);
            // (the tree cover of the 30 m round a candidate; a coarser tile's candidates stand for
            // the ground between them, and read land cover of that grain: a far tile does not
            // inflate the 10 m land cover of the whole country it covers)
            // (read where the ground's own cover is, dem.rs cover_warp: a wood's edge wanders
            // with the ground under it, not along the land cover's squares)
            let (wlat, wlon) = super::dem::cover_warp(lat, lon);
            let tree = if spacing <= 30.0 {
                terrain.cover.fractions(wlat, wlon, 30.0).map(|f| f[super::landcover::TREE]).unwrap_or(0.0)
            } else {
                terrain.cover.share(wlat, wlon, spacing, 2, super::landcover::TREE)
            };
            ns[1] += t0.elapsed().as_nanos() as u64;
            // (palms stand round an oasis's lake, close to the water, whatever the map has there)
            // (and none in it)
            let tree = if spacing <= 30.0 {
                match terrain.pond(lat, lon) {
                    Some((_, d)) if d < 14.0 && terrain.pond_shape(lat, lon) > 0.3 => 0.0,
                    Some((_, d)) if d > 6.0 => tree.max(0.6 * (1.0 - ((d - 14.0) / 26.0).clamp(0.0, 1.0))),
                    _ => tree,
                }
            } else {
                tree
            };
            // (a sub-biome whose trees stand scattered over land the cover maps as open: near
            // the camera, where the land cover is read at its own grain)
            let scatter = SUBS[(terrain.sub_biome(lat, lon) as usize).min(SUBS.len() - 1)].scatter;
            // (and far off, where a coarser tile's candidates stand for more ground: the same share
            // of them, so the scatter holds to the horizon at its density on screen)
            let tree = if scatter > 0.0 {
                let open = if spacing <= 30.0 {
                    terrain.cover.fractions(wlat, wlon, 30.0).map(|f| f[super::landcover::GRASS] + f[super::landcover::SHRUB] + f[super::landcover::BARE]).unwrap_or(0.0)
                } else {
                    use super::landcover as lc;
                    [lc::GRASS, lc::SHRUB, lc::BARE].iter().map(|g| terrain.cover.share(wlat, wlon, spacing, 2, *g)).sum::<f32>()
                };
                tree.max(scatter * open)
            } else {
                tree
            };
            if tree <= 0.0 || r_keep > tree as f64 * 0.95 {
                continue;
            }
            let t0 = std::time::Instant::now();
            let h = terrain.height_at(lat, lon, spacing).max(0.0) as f64;
            // site: wet ground near water, altitude
            let wet = terrain.wetness(lat, lon, spacing);
            let alt = h as f32;
            // Where species grow: each has a smooth field that runs along the contours, so a
            // species dominates bands of the slope and gives way gradually to its neighbours
            // (stands merge at their edges); cooler slopes (facing the pole) and steep ones favour
            // conifers. Each tree then draws from those shares.

            let cool = if fine {
                // the grid cell's gradient, in tile axes, turned to north: d(height) / d(north) < 0
                // means the slope faces the pole (in the north; the sign flips in the south)
                let (gx, gy) = (((fu * (G - 1) as f64) as usize).min(G - 2), ((fv * (G - 1) as f64) as usize).min(G - 2));
                let at = |x: usize, y: usize| grid[y * G + x] as f64;
                let du = (at(gx + 1, gy) + at(gx + 1, gy + 1) - at(gx, gy) - at(gx, gy + 1)) / (2.0 * gstep);
                let dv = (at(gx, gy + 1) + at(gx + 1, gy + 1) - at(gx, gy) - at(gx + 1, gy)) / (2.0 * gstep);
                let up = d;
                let east = DVec3::Z.cross(up).normalize();
                let north = up.cross(east);
                let eu = (face_dir(id.face, u0 + (fu + 0.01) * s, v0 + fv * s) - d).normalize();
                let ev = (face_dir(id.face, u0 + fu * s, v0 + (fv + 0.01) * s) - d).normalize();
                // gradient vector on the ground from its components along the tile axes
                let g = eu * du + ev * dv;
                let dn = g.dot(north);
                (-dn * 3.0 * lat.signum()).clamp(-1.0, 1.0) as f32
            } else {
                0.0
            };
            let field = |sp: usize| (CONTRAST as f32 * (field_at(sp, sp as f64, fu, fv) - 0.5)).exp();
            let biome = tree_biome(terrain, lat, lon);
            let oasis = biome == b::DESERT && lat.abs() < 37.0 && terrain.cover.share(lat, lon, 500.0, 3, super::landcover::WATER) > 0.004;
            let list = tree_list(biome, lat, lon, alt, rng.f(), oasis);
            // (the place's sub-biome: its own trees where the biome's would stand, fewer of
            // them where it is open)
            let sub_i = terrain.sub_biome(lat, lon) as usize;
            let sub = &SUBS[sub_i.min(SUBS.len() - 1)];
            let list = if !sub.trees.is_empty() && (list == biome as usize || (sub.no_palms && list == LIST_PALMS)) { BIOME_TREES.len() + sub_i } else { list };
            // (its scattered trees are not thinned again)
            if tree > scatter && r_keep > tree as f64 * 0.95 * sub.density as f64 * clump_keep(terrain, d, lat, lon, sub.clumps) {
                continue;
            }
            // (nor does a tree on a desert's bare rock)
            if aside(&rng, 0x50C4_F1A7) < desert_rock(terrain, lat, lon, biome) {
                continue;
            }
            let Some(sp) = roles.pick(list, biome, alt, wet, cool, &field, rng.f() as f32) else { continue };
            // Where snow lies (snow.rs: the climate here, now) the tree is in its winter state: a
            // conifer loaded with snow (its species' fork), a broadleaf bare. Along the snowline
            // by chance, tree by tree, so the white thins out downhill instead of ending at a line.
            let snowed = im.winter.map(|w| super::snow::cover(lat, lon, alt, w) as f64).unwrap_or(0.0);
            let wintry = snowed > 0.0 && aside(&rng, 0x5EED_51DE) < snowed;
            ns[2] += t0.elapsed().as_nanos() as u64;
            let t0 = std::time::Instant::now();
            let winter_look = if roles.evergreen[sp] { LOOK_WINTER } else { LOOK_BARE };
            // (a dry season's leafless share of its broadleaves: Sub bare)
            let leafless = !wintry && !roles.evergreen[sp] && aside(&rng, 0xBA4E_1EAF) < sub.bare as f64;
            let sp = if wintry { roles.snow_of[sp].unwrap_or(sp) } else { sp };
            let vars = &im.species[sp].1;
            // variants run from old (large) to young: stands of an age, also as smooth bands
            // (a stand has an age, but not one age: old trees stand among young ones)
            let age = (field_at(im.species.len(), 101.0, fu, fv) as f64 * 1.3 - 0.15 + (rng.f() - 0.5) * 0.8).clamp(0.0, 0.999);
            let k = ((age.powf(1.7) * vars.len() as f64) as usize).min(vars.len() - 1); // mostly mature
            let vid = vars[k];
            let info = &im.infos[vid];
            // frame: up = local vertical, random yaw
            let up = d;
            let east = DVec3::Z.cross(up).normalize();
            let north = up.cross(east);
            // No two trees of a variant alike, and no forest one even carpet:
            // - stands: over ~100 m the trees are taller or shorter together (soil, water, the
            //   stand's age), over ~300 m a shade greener, yellower, lighter or darker together;
            //   each tree varies round its stand;
            // - a lean of a few degrees, the odd one more (wind, a neighbour's shade, soft ground).
            // (Earth-fixed noise: the same at every tile level, so a tree keeps its look as the
            // tiles refine.)
            let pk = d * (R_EARTH / 1000.0);
            let stand = vnoise3(pk * 9.0 + DVec3::splat(3.7)) * 0.65 + vnoise3(pk * 31.0 + DVec3::splat(8.1)) * 0.35;
            let tone = vnoise3(pk * 3.3 + DVec3::splat(21.0)) * 0.6 + vnoise3(pk * 14.0 + DVec3::splat(5.0)) * 0.4;
            let shade = vnoise3(pk * 5.1 + DVec3::splat(47.0)) * 0.6 + vnoise3(pk * 19.0 + DVec3::splat(13.0)) * 0.4;
            let a = rng.f() * std::f64::consts::TAU;
            let (lean, lean_to) = (0.11 * rng.f().powi(3) + 0.02 * rng.f(), rng.f() * std::f64::consts::TAU);
            let up = (up + (east * lean_to.cos() + north * lean_to.sin()) * lean.tan()).normalize();
            let x = east * a.cos() + north * a.sin();
            let x = (x - up * x.dot(up)).normalize();
            let z = x.cross(up);
            // (from a half-grown tree to one that overtops the stand)
            let sc = 0.5 + 0.6 * ((stand - 0.5) * 1.8 + 0.5).clamp(0.0, 1.0) + 0.38 * rng.f();
            // (and not one build: drawn up or broad by a tenth or so, so two trees of a variant
            // side by side are not each other's copy)
            let tall = 0.86 + 0.3 * rng.f();
            // (a tree in twenty stands over its neighbours; a species grown from a young scan
            // is as large as the grown tree)
            let sc = sc * if rng.f() < 0.05 { 1.3 } else { 1.0 } * im.scale.get(sp).copied().unwrap_or(1.0) as f64;
            let (x, y, z) = (x * (sc * sub.width as f64), up * (sc * tall * sub.height as f64), z * (sc * sub.width as f64));
            let t = d * (R_EARTH + h - 0.2) - center;
            let rows = [[x.x, y.x, z.x, t.x], [x.y, y.y, z.y, t.y], [x.z, y.z, z.z, t.z]];
            // (into the tile's own frame, east, up, north at its centre: the hardware's boxes are
            // square to that frame, and a tall narrow plant stands upright in it. In the Earth's
            // fixed axes its box was that of a plant tilted by the latitude and longitude: at
            // Yosemite some four times its volume, and most rays that entered it met only air.)
            let rows = to_tile(&basis, rows);
            // the tint's two numbers (shared.glsl treeTint: hue in the low 6 bits, brightness in
            // the 7 above): the stand's, and the tree's own share
            let mixed = |field: f64, r: f64| (((field - 0.5) * 1.7 + 0.5) * 0.6 + r * 0.4).clamp(0.0, 1.0);
            let seed = (((mixed(tone, rng.f()) * 63.0) as u32) | ((mixed(shade, rng.f()) * 127.0) as u32) << 6).max(1);
            let mut rec = [0u32; REC_WORDS];
            for (ri, row) in rows.iter().enumerate() {
                for (ci, v) in row.iter().enumerate() {
                    rec[ri * 4 + ci] = (*v as f32).to_bits();
                }
            }
            // levels coarser than the finest (impostor.rint thins the trees on with distance)
            let k = (TREE_LEVEL - id.level).min(7) as u32;
            let sub_look = if crate::world::foliage().is_none() { sub.look } else { None };
            rec[12] = (vid as u32 & 0x1FF) | ((seed & 0xFFF) << 9) | sub.dry.unwrap_or(dryness(biome)) << 21 | k << 25 | (if wintry { winter_look } else if leafless { LOOK_BARE } else if list == LIST_EUCALYPT && crate::world::foliage().is_none() { LOOK_EUCALYPT } else { sub_look.unwrap_or(look(biome, false)) }) << 28;
            // tile-local bounds of the transformed box
            let (bmin, bmax) = (info.bmin, info.bmax);
            let mut lo = [f32::MAX; 3];
            let mut hi = [f32::MIN; 3];
            for c in 0..8 {
                let p = [
                    if c & 1 == 0 { bmin[0] } else { bmax[0] } as f64,
                    if c & 2 == 0 { bmin[1] } else { bmax[1] } as f64,
                    if c & 4 == 0 { bmin[2] } else { bmax[2] } as f64,
                ];
                for (k, row) in rows.iter().enumerate() {
                    let v = (row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3]) as f32;
                    lo[k] = lo[k].min(v);
                    hi[k] = hi[k].max(v);
                }
            }
            if tile.recs.len() >= MAX_PER_TILE {
                break;
            }
            tile.recs.push(rec);
            // (the wind bends it: renderer.rs wind_pad)
            {
                let sc = (rows[0][1] * rows[0][1] + rows[1][1] * rows[1][1] + rows[2][1] * rows[2][1]).sqrt() as f32;
                let pad = crate::renderer::wind_pad((bmax[1] - bmin[1]) * sc);
                // (the wind leans a plant along its own ground: across its up, never along it. So the box
                // grows by the pad along the plant's two level axes as the tile frame sees them, and not
                // up or down: a box padded upwards and downwards too held a slab of air above every crown
                // that low rays crossed for nothing (impostor.rint: a hit is only ever reported within its
                // box as the wind leans it; the boughs' own motion moves where it looks, not that range))
                let axis = |c: usize| {
                    let l = (rows[0][c] * rows[0][c] + rows[1][c] * rows[1][c] + rows[2][c] * rows[2][c]).sqrt().max(1e-12);
                    [rows[0][c] / l, rows[1][c] / l, rows[2][c] / l]
                };
                let (ax, az) = (axis(0), axis(2));
                for k in 0..3 {
                    let e = pad * (ax[k] * ax[k] + az[k] * az[k]).sqrt() as f32;
                    lo[k] -= e;
                    hi[k] += e;
                }
            }
            tile.aabbs.push([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]);
            ns[3] += t0.elapsed().as_nanos() as u64;
        }
    }
    for (k, v) in ns.iter().enumerate() {
        STAGE_NS[k].fetch_add(*v, std::sync::atomic::Ordering::Relaxed);
    }
    tile
}

/// Tree tiles from the camera to `range` (the horizon), nearest first: TREE_LEVEL within NEAR,
/// then coarser tiles further out (quadtree descent on all six faces, over-the-horizon tiles
/// skipped).
pub fn tiles_near(cam: DVec3, range: f64) -> Vec<(f64, TileId)> {
    fn visit(id: TileId, cam: DVec3, range: f64, out: &mut Vec<(f64, TileId)>) {
        let d = super::tiles::tile_distance(id, cam);
        if d > range || (id.level > 2 && super::tiles::over_horizon(id, cam)) {
            return;
        }
        let split = id.level < TREE_LEVEL && (id.level < TREE_LEVEL_MIN || d < NEAR || d < SPLIT * id.edge());
        if split {
            for k in id.children() {
                visit(k, cam, range, out);
            }
        } else {
            out.push((d, id));
        }
    }
    let mut out = Vec::new();
    for f in 0..6 {
        visit(TileId::root(f), cam, range, &mut out);
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    out
}

/// Inverse of tiles::face_dir.
pub fn dir_to_face_uv(d: DVec3) -> (u8, f64, f64) {
    let (ax, ay, az) = (d.x.abs(), d.y.abs(), d.z.abs());
    let (face, a, b) = if ax >= ay && ax >= az {
        if d.x > 0.0 {
            (0, d.y / d.x, d.z / d.x)
        } else {
            (1, d.y / d.x, -d.z / d.x)
        }
    } else if ay >= az {
        if d.y > 0.0 {
            (2, -d.x / d.y, d.z / d.y)
        } else {
            (3, -d.x / d.y, -d.z / d.y)
        }
    } else if d.z > 0.0 {
        (4, d.y / d.z, -d.x / d.z)
    } else {
        (5, -d.y / d.z, -d.x / d.z)
    };
    let k = 4.0 / std::f64::consts::PI;
    (face, a.atan() * k, b.atan() * k)
}
