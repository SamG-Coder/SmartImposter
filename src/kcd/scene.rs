//! Builds a complete KCD1 (`rataje`) scene directly for the SmartImposter Vulkan RT engine:
//! - Terrain heightmap (`2049x2049` grid) + `4096x4096` surface-type map + 26 KCD1 detail terrain materials
//! - All 339 KCD1 vegetation CGFs as real SmartImposter `TreeAsset` variants (GPU-baked octahedral impostors!)
//!   with all ~1.48M vegetation placements in `World::trees`
//! - All ~168k KCD1 static brushes (buildings, castles, walls, rocks, props), ~14k roads, and 278 water volumes
//!   as compacted triangle BLASes with bindless KCD1 DDS textures

use crate::asset::{MeshData, TreeAsset, TreePack, TreePart};
use crate::catalog::{Catalog, Kind, Species, Variant};
use crate::kcd::cgf::{parse_cgf, CgfModel};
use crate::kcd::dds::{load_dds, DdsTexture};
use crate::kcd::mtl::{parse_mtl, MtlFile, MtlSubMaterial};
use crate::kcd::pak::{norm_path, PakVfs};
use crate::kcd::terrain::{load_level, KcdLevel};
use crate::world::{TreeInstance, World};
use anyhow::Result;
use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Mat3, Vec3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

/// Maximum bindless KCD1 textures bound at binding 39 (`kcdTex[MAX_KCD_TEX]`).
pub const MAX_KCD_TEX: usize = 4096;

pub const KCD_MAT_FLAG_ALPHA_TEST: u32 = 1;
pub const KCD_MAT_FLAG_LEAF: u32 = 2;
pub const KCD_MAT_FLAG_WATER: u32 = 4;
pub const KCD_MAT_FLAG_TERRAIN: u32 = 8;
pub const KCD_MAT_FLAG_NORM_SNORM: u32 = 16;
pub const KCD_MAT_FLAG_DETAIL: u32 = 32;
pub const KCD_MAT_FLAG_GRASS: u32 = 64;
pub const KCD_MAT_FLAG_ROAD: u32 = 128;
pub const KCD_MAT_FLAG_WATERFALL: u32 = 256;
pub const KCD_MAT_FLAG_TRANSLUCENT: u32 = 512;

/// GPU material record (48 bytes, binding 38 `kcdMats[]`).
/// Slots `0..256` are reserved for terrain `SurfaceTypeID`s; `256..` are vegetation/brush/road/water materials.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct KcdMatGpu {
    pub diff_tex: u32,
    pub norm_tex: u32,
    pub alpha_tex: u32,
    pub flags: u32,
    pub tint: [f32; 4], // rgb tint, w = alpha_test cutoff
    pub tile: [f32; 4], // xy = tile_u/tile_v (or terrain detail scale), zw = unused
}

impl Default for KcdMatGpu {
    fn default() -> Self {
        Self {
            diff_tex: 0,
            norm_tex: 1,
            alpha_tex: 0,
            flags: 0,
            tint: [1.0, 1.0, 1.0, 0.5],
            tile: [1.0, 1.0, 0.0, 0.0],
        }
    }
}

pub struct KcdStaticMesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub uvs: Vec<f32>,
    pub indices: Vec<u32>,
}

pub struct KcdStaticInstance {
    pub xform: Affine3A,
    pub blas_idx: usize,
    pub mesh_info_idx: u32,
    pub alpha_tested: bool,
}

pub struct KcdScene {
    pub pack: TreePack,
    pub catalog: Catalog,
    pub world: World,
    pub mats: Vec<KcdMatGpu>,
    pub textures: Vec<DdsTexture>,
    /// 4096x4096 R8 surface type IDs, row 0 = north (`z = -2048`, `y_cry = 4095`), row 4095 = south (`z = +2048`, `y_cry = 0`).
    pub surface_map: Vec<u8>,
    pub static_meshes: Vec<KcdStaticMesh>,
    /// Per `KcdMeshInfoGpu` entry: `(blas_idx, kcd_mat_id)`.
    pub static_mesh_infos: Vec<(usize, u32)>,
    pub static_instances: Vec<KcdStaticInstance>,
}

/// CryEngine (X East, Y North, Z Up, origin 0..4096) -> SmartImposter (X East, Y Up, -Z North, centered ±2048).
#[inline]
pub fn cry_to_si_pos(p: [f32; 3]) -> Vec3 {
    Vec3::new(p[0] - 2048.0, p[2], 2048.0 - p[1])
}

/// CryEngine vector/local position -> SmartImposter vector/local position (`det = +1`, right-handed preserved).
#[inline]
pub fn cry_to_si_vec(v: [f32; 3]) -> Vec3 {
    Vec3::new(v[0], v[2], -v[1])
}

/// Convert a CryEngine 3x3 linear matrix `R_cry` to SmartImposter space: `C * R_cry * C^T`.
#[inline]
fn cry_mat3_to_si(r: Mat3) -> Mat3 {
    let c = Mat3::from_cols(
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    c * r * c.transpose()
}

fn cry_brush_xform_to_si(m: &[f32; 12]) -> Affine3A {
    // Row-major 3x4: row0=(m0,m1,m2,tx), row1=(m4,m5,m6,ty), row2=(m8,m9,m10,tz)
    let r_cry = Mat3::from_cols(
        Vec3::new(m[0], m[4], m[8]),
        Vec3::new(m[1], m[5], m[9]),
        Vec3::new(m[2], m[6], m[10]),
    );
    let r_si = cry_mat3_to_si(r_cry);
    let t_si = cry_to_si_pos([m[3], m[7], m[11]]);
    Affine3A::from_mat3_translation(r_si, t_si)
}

fn cry_veg_xform_to_si(pos: [f32; 3], scale: f32, az: u8, ax: u8, ay: u8) -> Affine3A {
    let k = std::f32::consts::TAU / 255.0;
    let rz = Mat3::from_rotation_z(az as f32 * k);
    let ry = Mat3::from_rotation_y(ay as f32 * k);
    let rx = Mat3::from_rotation_x(ax as f32 * k);
    let r_cry = rz * ry * rx * Mat3::from_diagonal(Vec3::splat(scale));
    let r_si = cry_mat3_to_si(r_cry);
    let t_si = cry_to_si_pos(pos);
    Affine3A::from_mat3_translation(r_si, t_si)
}

fn cry_grass_xform_to_si(pos: [f32; 3], scale: f32, rot: [f32; 4]) -> Affine3A {
    let q = glam::Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
    let r_cry = Mat3::from_quat(q) * Mat3::from_diagonal(Vec3::splat(scale));
    let r_si = cry_mat3_to_si(r_cry);
    let t_si = cry_to_si_pos(pos);
    Affine3A::from_mat3_translation(r_si, t_si)
}

fn solid_rgba_tex(rgba: [u8; 4], srgb: bool) -> DdsTexture {
    DdsTexture {
        width: 1,
        height: 1,
        format: if srgb { vk::Format::R8G8B8A8_SRGB } else { vk::Format::R8G8B8A8_UNORM },
        mips: vec![(1, 1, rgba.to_vec())],
    }
}

struct TexPool {
    /// normalized path -> (srgb, tex_index)
    map: HashMap<(String, bool), u32>,
    requests: Vec<(String, bool)>, // index + 2
}

impl TexPool {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            requests: Vec::new(),
        }
    }

    fn request(&mut self, path: &str, srgb: bool, fallback: u32) -> u32 {
        let key = (norm_path(path), srgb);
        if let Some(&id) = self.map.get(&key) {
            return id;
        }
        if self.requests.len() + 2 >= MAX_KCD_TEX {
            return fallback;
        }
        let id = (self.requests.len() + 2) as u32;
        self.map.insert(key.clone(), id);
        self.requests.push(key);
        id
    }

    fn load_all(&self, vfs: &PakVfs, max_dim: u32) -> Vec<DdsTexture> {
        let mut out = Vec::with_capacity(self.requests.len() + 2);
        out.push(solid_rgba_tex([255, 255, 255, 255], true)); // slot 0: white
        out.push(solid_rgba_tex([128, 128, 255, 255], false)); // slot 1: flat normal
        // Normal / detail / SSS maps look identical at <= 1024px under DLSS-RR while using 4x less VRAM
        let linear_max = max_dim.min(1024);
        let loaded: Vec<DdsTexture> = self
            .requests
            .par_iter()
            .map(|(path, srgb)| {
                let cap = if *srgb { max_dim } else { linear_max };
                load_dds(vfs, path, *srgb, cap).unwrap_or_else(|_| {
                    if *srgb {
                        solid_rgba_tex([160, 155, 145, 255], true)
                    } else {
                        solid_rgba_tex([128, 128, 255, 255], false)
                    }
                })
            })
            .collect();
        out.extend(loaded);
        out
    }
}

fn load_mtl_cached<'a>(
    vfs: &PakVfs,
    cache: &'a mut HashMap<String, MtlFile>,
    path: &str,
) -> Option<&'a MtlFile> {
    let key = norm_path(path);
    let key = if key.ends_with(".mtl") { key } else { format!("{key}.mtl") };
    if !cache.contains_key(&key) {
        let bytes = vfs.read_asset(&key).ok()?;
        let parsed = parse_mtl(&bytes);
        cache.insert(key.clone(), parsed);
    }
    cache.get(&key)
}

fn register_submat(
    sm: &MtlSubMaterial,
    tex_pool: &mut TexPool,
    mats: &mut Vec<KcdMatGpu>,
    is_veg_mesh: bool,
) -> (u32, bool, bool) {
    let diff_tex = sm
        .diffuse_tex
        .as_deref()
        .map(|p| tex_pool.request(p, true, 0))
        .unwrap_or(0);
    let norm_tex = sm
        .normal_tex
        .as_deref()
        .map(|p| tex_pool.request(p, false, 1))
        .unwrap_or(1);
    let mut alpha_tex = sm
        .opacity_tex
        .as_deref()
        .map(|p| tex_pool.request(p, false, 0))
        .unwrap_or(0);
    let mut detail_tile = [0.0f32, 0.0f32];
    let mut has_detail = false;
    if !is_veg_mesh && alpha_tex == 0 {
        if let Some(dp) = sm.detail_tex.as_deref() {
            let dt = tex_pool.request(dp, false, 0);
            if dt > 0 {
                alpha_tex = dt;
                detail_tile = [sm.detail_tile_u, sm.detail_tile_v];
                has_detail = true;
            }
        }
    }

    let shader_low = sm.shader.to_ascii_lowercase();
    let name_low = sm.name.to_ascii_lowercase();
    let is_waterfall = shader_low.contains("waterfall")
        || name_low.contains("waterfall")
        || name_low.contains("rapids")
        || name_low.contains("foam");
    let is_water = !is_waterfall && shader_low.contains("water");
    let is_translucent = !is_veg_mesh && !is_water && (is_waterfall || sm.opacity < 0.95);
    let is_alpha = is_translucent
        || sm.alpha_test > 0.01
        || (is_veg_mesh
            && (name_low.contains("leaf")
                || name_low.contains("leaves")
                || name_low.contains("branch")
                || name_low.contains("foliage")
                || name_low.contains("needle")
                || name_low.contains("bush")
                || name_low.contains("fern")
                || name_low.contains("grass")
                || name_low.contains("twig")
                || sm.diffuse_tex.as_deref().map(|d| d.contains("leaf") || d.contains("branch") || d.contains("foliage")).unwrap_or(false)));
    let is_leaf = is_veg_mesh
        && (is_alpha
            || name_low.contains("leaf")
            || name_low.contains("leaves")
            || name_low.contains("foliage")
            || name_low.contains("needle")
            || name_low.contains("bush")
            || name_low.contains("fern")
            || name_low.contains("grass"));

    let mut flags = 0u32;
    if is_alpha {
        flags |= KCD_MAT_FLAG_ALPHA_TEST;
    }
    if is_leaf {
        flags |= KCD_MAT_FLAG_LEAF;
    }
    if is_water {
        flags |= KCD_MAT_FLAG_WATER;
    }
    if is_waterfall {
        flags |= KCD_MAT_FLAG_WATERFALL;
    }
    if is_translucent {
        flags |= KCD_MAT_FLAG_TRANSLUCENT;
    }
    if has_detail {
        flags |= KCD_MAT_FLAG_DETAIL;
    }
    let cutoff = if is_translucent {
        sm.opacity.clamp(0.05, 0.95)
    } else if sm.alpha_test > 0.01 {
        sm.alpha_test.clamp(0.1, 0.9)
    } else {
        0.45
    };
    let id = mats.len() as u32;
    mats.push(KcdMatGpu {
        diff_tex,
        norm_tex,
        alpha_tex,
        flags,
        tint: [sm.diffuse[0], sm.diffuse[1], sm.diffuse[2], cutoff],
        tile: [sm.tile_u, sm.tile_v, detail_tile[0], detail_tile[1]],
    });
    (id, is_alpha, is_leaf)
}

fn ear_clip_2d(pts: &[[f32; 2]]) -> Vec<[u32; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    // Compute signed area to determine winding (want CCW > 0)
    let mut area2 = 0.0f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area2 += (a[0] as f64) * (b[1] as f64) - (b[0] as f64) * (a[1] as f64);
    }
    let mut idx: Vec<u32> = if area2 >= 0.0 {
        (0..n as u32).collect()
    } else {
        (0..n as u32).rev().collect()
    };
    let cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f32 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let in_tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> bool {
        cross(a, b, p) >= -1e-5 && cross(b, c, p) >= -1e-5 && cross(c, a, p) >= -1e-5
    };
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n * n;
    while idx.len() > 3 && guard > 0 {
        guard -= 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let i0 = idx[(i + m - 1) % m];
            let i1 = idx[i];
            let i2 = idx[(i + 1) % m];
            let (a, b, c) = (pts[i0 as usize], pts[i1 as usize], pts[i2 as usize]);
            if cross(a, b, c) <= 1e-6 {
                continue;
            }
            let mut empty = true;
            for &j in &idx {
                if j == i0 || j == i1 || j == i2 {
                    continue;
                }
                if in_tri(pts[j as usize], a, b, c) {
                    empty = false;
                    break;
                }
            }
            if empty {
                tris.push([i0, i1, i2]);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/self-intersecting fallback: clip sharpest convex or first triple
            tris.push([idx[0], idx[1], idx[2]]);
            idx.remove(1);
        }
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    tris
}

fn lod_for_kcd(height: f32) -> (f32, f32) {
    let lod_scale = (height / 14.0).clamp(0.25, 1.25);
    let cull = if height < 1.5 {
        280.0 + 100.0 * height
    } else if height < 4.5 {
        650.0
    } else {
        0.0
    };
    (lod_scale, cull)
}

pub fn load_kcd_scene(kcd_root: &Path, load_buildings: bool, max_tex_dim: u32, grass_stride: usize, grass_dist: f32) -> Result<KcdScene> {
    let t0 = Instant::now();
    println!("KCD1: indexing PAKs in {} ...", kcd_root.display());
    let vfs = PakVfs::open(kcd_root, "rataje")?;
    let level: KcdLevel = load_level(&vfs)?;
    println!(
        "KCD1: loaded rataje terrain.dat in {:.2}s ({} veg, {} brushes, {} roads, {} water)",
        t0.elapsed().as_secs_f32(),
        level.vegetation.len(),
        level.brushes.len(),
        level.roads.len(),
        level.waters.len()
    );

    let mut tex_pool = TexPool::new();
    let mut mtl_cache: HashMap<String, MtlFile> = HashMap::new();
    // Slots 0..256 reserved for terrain SurfaceTypeIDs
    let mut mats: Vec<KcdMatGpu> = vec![KcdMatGpu::default(); 256];
    // Cache `(mtl_key, submat_idx, is_veg)` -> `(kcd_mat_id, is_alpha, is_leaf, no_draw)`
    let mut mat_lookup: HashMap<(String, u32, bool), (u32, bool, bool, bool)> = HashMap::new();

    // 1. Register terrain surface type detail materials in slots 0..256
    let mut is_grass_surface = [false; 256];
    for (&sid, st) in &level.surface_types {
        if !st.detail_material.is_empty() {
            if let Some(mf) = load_mtl_cached(&vfs, &mut mtl_cache, &st.detail_material) {
                if let Some(sm) = mf.submaterials.first() {
                    let diff_tex = sm.diffuse_tex.as_deref().map(|p| tex_pool.request(p, true, 0)).unwrap_or(0);
                    let norm_tex = sm.normal_tex.as_deref().map(|p| tex_pool.request(p, false, 1)).unwrap_or(1);
                    let detail_tex = sm.detail_tex.as_deref().map(|p| tex_pool.request(p, false, 0)).unwrap_or(0);
                    let mut flags = KCD_MAT_FLAG_TERRAIN;
                    if detail_tex > 0 {
                        flags |= KCD_MAT_FLAG_DETAIL;
                    }
                    let st_low = st.name.to_ascii_lowercase();
                    if st_low.contains("grass") || st_low.contains("meadow") || st_low.contains("pasture") {
                        flags |= KCD_MAT_FLAG_GRASS;
                        is_grass_surface[sid as usize] = true;
                    }
                    let tu = (st.scale_x * sm.tile_u).max(0.05);
                    let tv = (st.scale_y * sm.tile_v).max(0.05);
                    mats[sid as usize] = KcdMatGpu {
                        diff_tex,
                        norm_tex,
                        alpha_tex: detail_tex,
                        flags,
                        tint: [sm.diffuse[0], sm.diffuse[1], sm.diffuse[2], 0.5],
                        tile: [tu, tv, sm.detail_tile_u, sm.detail_tile_v],
                    };
                }
            }
        }
    }

    // Slot 256: default fallback grey material
    mats.push(KcdMatGpu {
        diff_tex: 0,
        norm_tex: 1,
        alpha_tex: 0,
        flags: 0,
        tint: [0.45, 0.43, 0.40, 0.5],
        tile: [1.0, 1.0, 0.0, 0.0],
    });
    // Slot 257: default water material
    let water_mat_id = mats.len() as u32;
    mats.push(KcdMatGpu {
        diff_tex: 0,
        norm_tex: 1,
        alpha_tex: 0,
        flags: KCD_MAT_FLAG_WATER,
        tint: [0.06, 0.14, 0.16, 0.5],
        tile: [1.0, 1.0, 0.0, 0.0],
    });

    // Helper to resolve a material `(mtl_path, sub_id, is_veg)`
    let mut resolve_mat = |mtl_path: Option<&str>, sub_id: u32, is_veg: bool| -> (u32, bool, bool, bool) {
        let Some(mp) = mtl_path else {
            return (256, false, is_veg, false);
        };
        let key = (norm_path(mp), sub_id, is_veg);
        if let Some(&res) = mat_lookup.get(&key) {
            return res;
        }
        let res = if let Some(mf) = load_mtl_cached(&vfs, &mut mtl_cache, mp) {
            let sm = mf
                .submaterials
                .get(sub_id as usize)
                .or_else(|| mf.submaterials.first())
                .cloned()
                .unwrap_or_default();
            if sm.no_draw {
                (256, false, false, true)
            } else {
                let (id, alpha, leaf) = register_submat(&sm, &mut tex_pool, &mut mats, is_veg);
                (id, alpha, leaf, false)
            }
        } else {
            (256, false, is_veg, false)
        };
        mat_lookup.insert(key, res);
        res
    };

    // 2. Parse all used vegetation + merged-grass CGFs in parallel -> SmartImposter TreePack + Catalog!
    let t_veg = Instant::now();
    let max_grass = 60_000_000usize.saturating_sub(level.vegetation.len());
    let (merged_grass, total_grass_seen) =
        crate::kcd::terrain::load_merged_grass(&vfs, level.veg_paths.len(), grass_stride, max_grass)?;
    if !merged_grass.is_empty() {
        println!(
            "KCD1: loaded {} of {} merged-sector grass/herb clumps (stride {}) in {:.2}s",
            merged_grass.len(),
            total_grass_seen,
            grass_stride,
            t_veg.elapsed().as_secs_f32()
        );
    }
    let grass_group_set: HashSet<u16> = merged_grass.iter().map(|g| g.group_idx).collect();
    let used_veg_groups: Vec<u16> = {
        let mut s: HashSet<u16> = level.vegetation.iter().map(|v| v.group_idx).collect();
        s.extend(grass_group_set.iter().copied());
        let mut v: Vec<u16> = s.into_iter().collect();
        v.sort_unstable();
        v
    };
    let parsed_veg: Vec<(u16, Option<CgfModel>)> = used_veg_groups
        .par_iter()
        .map(|&gi| {
            let p = &level.veg_paths[gi as usize];
            let model = vfs.read_asset(p).ok().and_then(|b| parse_cgf(&b, p).ok());
            (gi, model)
        })
        .collect();

    let mut pack_meshes: Vec<MeshData> = Vec::new();
    let mut pack_trees: Vec<TreeAsset> = Vec::new();
    let mut mesh_species: Vec<u32> = Vec::new();
    let mut mesh_alpha: Vec<bool> = Vec::new();
    let mut cat_variants: Vec<Variant> = Vec::new();
    let mut group_to_variant: HashMap<u16, u16> = HashMap::new();

    for (gi, model_opt) in parsed_veg {
        let Some(model) = model_opt else { continue };
        if model.submeshes.is_empty() {
            continue;
        }
        let mut parts = Vec::new();
        let mut bmin = Vec3::splat(f32::MAX);
        let mut bmax = Vec3::splat(f32::MIN);
        let mut has_leaf = false;

        for (si, sub) in model.submeshes.iter().enumerate() {
            let (mat_id, is_alpha, is_leaf, no_draw) = resolve_mat(model.mtl_name.as_deref(), sub.material_id, true);
            if no_draw || sub.positions.is_empty() || sub.indices.len() < 3 {
                continue;
            }
            if pack_meshes.len() >= 2000 {
                break;
            }
            has_leaf |= is_leaf;
            let mut positions = Vec::with_capacity(sub.positions.len() * 3);
            let mut normals = Vec::with_capacity(sub.normals.len() * 3);
            let mut uvs = Vec::with_capacity(sub.uvs.len() * 2);
            for &p in &sub.positions {
                let v = cry_to_si_vec(p);
                bmin = bmin.min(v);
                bmax = bmax.max(v);
                positions.extend_from_slice(&v.to_array());
            }
            for &n in &sub.normals {
                let nv = cry_to_si_vec(n);
                normals.extend_from_slice(&nv.to_array());
            }
            for &uv in &sub.uvs {
                uvs.extend_from_slice(&uv);
            }
            let tri_count = sub.indices.len() / 3;
            let mat_byte: u8 = if is_leaf { 1 } else { 0 }; // MAT_LEAF=1, MAT_BARK=0
            let padded = tri_count.div_ceil(4) * 4;
            let mut materials = vec![0u8; padded];
            for t in 0..tri_count {
                // Pack per-triangle slight variation in high 6 bits
                let leaf_id = ((t.wrapping_mul(37) ^ si) & 0x3F) as u8;
                materials[t] = mat_byte | (leaf_id << 2);
            }
            let mesh_idx = pack_meshes.len() as u32;
            pack_meshes.push(MeshData {
                name: format!("kcd_veg_{gi}_{si}"),
                positions,
                normals,
                uvs,
                indices: sub.indices.clone(),
                materials,
                grid: 0,
            });
            mesh_species.push(mat_id);
            mesh_alpha.push(is_alpha);
            parts.push(TreePart {
                mesh: mesh_idx,
                xform: Affine3A::IDENTITY,
            });
        }
        if parts.is_empty() || !bmin.is_finite() || !bmax.is_finite() {
            continue;
        }
        let vid = pack_trees.len() as u16;
        if vid as usize >= crate::renderer::MAX_VARIANTS - 1 {
            break;
        }
        let height = (bmax.y - bmin.y).max(0.2);
        let is_grass_group = grass_group_set.contains(&gi) && height < 2.2;
        let (lod_scale, cull) = if is_grass_group {
            (0.22f32, grass_dist)
        } else {
            lod_for_kcd(height)
        };
        let kind = if is_grass_group {
            Kind::Grass
        } else if !has_leaf {
            Kind::Rock
        } else if height < 1.2 {
            Kind::Plant
        } else if height < 4.0 {
            Kind::Shrub
        } else {
            Kind::Tree
        };
        pack_trees.push(TreeAsset {
            name: level.veg_paths[gi as usize].clone(),
            bmin,
            bmax,
            parts,
        });
        cat_variants.push(Variant {
            species: 0,
            kind,
            height,
            lod_scale,
            cull,
            texel_scale: if is_grass_group { 2.4 } else if height < 1.5 { 1.8 } else { 1.0 },
        });
        group_to_variant.insert(gi, vid);
    }

    // Build World::trees from all ~1.48M KCD1 vegetation placements + ~5.2M merged grass clumps
    let mut trees = Vec::with_capacity(level.vegetation.len() + merged_grass.len());
    for (idx, vp) in level.vegetation.iter().enumerate() {
        let Some(&vid) = group_to_variant.get(&vp.group_idx) else { continue };
        let asset = &pack_trees[vid as usize];
        let xform = cry_veg_xform_to_si(vp.pos, vp.scale, vp.angle_z, vp.angle_x, vp.angle_y);
        let local_center = (asset.bmin + asset.bmax) * 0.5;
        let center = xform.transform_point3(local_center);
        let seed = ((idx as u32).wrapping_mul(2654435761) >> 20) as u16;
        trees.push(TreeInstance {
            xform,
            center,
            variant: vid,
            seed: seed.max(1),
            dry: 0,
            look: 0,
        });
    }
    let base_idx = trees.len();
    for (idx, gp) in merged_grass.iter().enumerate() {
        let Some(&vid) = group_to_variant.get(&gp.group_idx) else { continue };
        let asset = &pack_trees[vid as usize];
        let xform = cry_grass_xform_to_si(gp.pos, gp.scale, gp.rot);
        let local_center = (asset.bmin + asset.bmax) * 0.5;
        let center = xform.transform_point3(local_center);
        let seed = (((base_idx + idx) as u32).wrapping_mul(2654435761) >> 20) as u16;
        trees.push(TreeInstance {
            xform,
            center,
            variant: vid,
            seed: seed.max(1),
            dry: 0,
            look: 0,
        });
    }
    println!(
        "KCD1: vegetation ready in {:.2}s ({} variants, {} submeshes, {} instances)",
        t_veg.elapsed().as_secs_f32(),
        pack_trees.len(),
        pack_meshes.len(),
        trees.len()
    );

    // 3. Build native 4097x4097 (1 m) terrain grid over -2048..+2048 and 4096x4096 surface map
    let n_grid = level.grid_size + 1; // 4097 (exact 1m resolution matching KCD1 roads & buildings)
    let xs: Vec<f32> = (0..n_grid).map(|i| i as f32 - 2048.0).collect();
    let mut grid_heights = vec![0.0f32; n_grid * n_grid];
    let side = level.grid_size + 1;
    for jz in 0..n_grid {
        let iy = level.grid_size - jz; // z = -2048 -> y_cry = 4096; z = +2048 -> y_cry = 0
        let src_off = iy * side;
        let dst_off = jz * n_grid;
        grid_heights[dst_off..dst_off + n_grid].copy_from_slice(&level.heights[src_off..src_off + n_grid]);
    }
    let mut surface_map = vec![0u8; level.grid_size * level.grid_size];
    for row in 0..level.grid_size {
        let iy = level.grid_size - 1 - row;
        let src_off = iy * level.grid_size;
        let dst_off = row * level.grid_size;
        surface_map[dst_off..dst_off + level.grid_size]
            .copy_from_slice(&level.surface_ids[src_off..src_off + level.grid_size]);
    }
    let mut world = World::from_kcd(xs, grid_heights, trees);
    // Build 2048x2048 KCD1 grass mask for near-camera 3D grass blades (World::grows_lawn)
    let mut kcd_grass = vec![0u8; crate::world::COVER_RES * crate::world::COVER_RES];
    for j in 0..crate::world::COVER_RES {
        let sy = (j * 2).min(level.grid_size - 1);
        for i in 0..crate::world::COVER_RES {
            let sx = (i * 2).min(level.grid_size - 1);
            let sid = surface_map[sy * level.grid_size + sx] as usize;
            if sid < 256 && is_grass_surface[sid] {
                kcd_grass[j * crate::world::COVER_RES + i] = 255;
            }
        }
    }
    world.grass = kcd_grass;

    // 4. Static buildings, castles, rocks, props, roads, and water
    let mut static_meshes: Vec<KcdStaticMesh> = Vec::new();
    let mut static_mesh_infos: Vec<(usize, u32)> = Vec::new();
    let mut static_instances: Vec<KcdStaticInstance> = Vec::new();

    if load_buildings {
        let t_br = Instant::now();
        let used_brush_meshes: Vec<u16> = {
            let s: HashSet<u16> = level.brushes.iter().map(|b| b.mesh_idx).collect();
            let mut v: Vec<u16> = s.into_iter().collect();
            v.sort_unstable();
            v
        };
        let parsed_brushes: Vec<(u16, Option<CgfModel>)> = used_brush_meshes
            .par_iter()
            .map(|&mi| {
                let p = &level.mesh_paths[mi as usize];
                let model = vfs.read_asset(p).ok().and_then(|b| parse_cgf(&b, p).ok());
                (mi, model)
            })
            .collect();

        // Map brush mesh_idx -> list of (blas_idx, submesh_mat_id, default_mtl_path)
        let mut brush_submeshes: HashMap<u16, Vec<(usize, u32, Option<String>)>> = HashMap::new();
        for (mi, model_opt) in parsed_brushes {
            let Some(model) = model_opt else { continue };
            let mut entries = Vec::new();
            for sub in model.submeshes {
                if sub.positions.is_empty() || sub.indices.len() < 3 {
                    continue;
                }
                let mut positions = Vec::with_capacity(sub.positions.len() * 3);
                let mut normals = Vec::with_capacity(sub.normals.len() * 3);
                let mut uvs = Vec::with_capacity(sub.uvs.len() * 2);
                for &p in &sub.positions {
                    positions.extend_from_slice(&cry_to_si_vec(p).to_array());
                }
                for &n in &sub.normals {
                    normals.extend_from_slice(&cry_to_si_vec(n).to_array());
                }
                for &uv in &sub.uvs {
                    uvs.extend_from_slice(&uv);
                }
                let blas_idx = static_meshes.len();
                static_meshes.push(KcdStaticMesh {
                    positions,
                    normals,
                    uvs,
                    indices: sub.indices,
                });
                entries.push((blas_idx, sub.material_id, model.mtl_name.clone()));
            }
            if !entries.is_empty() {
                brush_submeshes.insert(mi, entries);
            }
        }

        // Deduplicate `(blas_idx, kcd_mat_id)` -> `mesh_info_idx`
        let mut info_dedup: HashMap<(usize, u32), u32> = HashMap::new();
        for b in &level.brushes {
            let Some(subs) = brush_submeshes.get(&b.mesh_idx) else { continue };
            let xform = cry_brush_xform_to_si(&b.matrix);
            let override_mtl = if b.material_idx >= 0 && (b.material_idx as usize) < level.material_paths.len() {
                Some(level.material_paths[b.material_idx as usize].as_str())
            } else {
                None
            };
            for (blas_idx, sub_mat_id, def_mtl) in subs {
                let mtl_p = override_mtl.or(def_mtl.as_deref());
                let (kcd_mat_id, is_alpha, _, no_draw) = resolve_mat(mtl_p, *sub_mat_id, false);
                if no_draw {
                    continue;
                }
                let info_idx = *info_dedup.entry((*blas_idx, kcd_mat_id)).or_insert_with(|| {
                    let id = static_mesh_infos.len() as u32;
                    static_mesh_infos.push((*blas_idx, kcd_mat_id));
                    id
                });
                static_instances.push(KcdStaticInstance {
                    xform,
                    blas_idx: *blas_idx,
                    mesh_info_idx: info_idx,
                    alpha_tested: is_alpha,
                });
            }
        }

        // Merge roads by material_idx (lifted +0.06m to avoid z-fighting with terrain)
        let mut road_mat_ids: Vec<u32> = Vec::new();
        let mut roads_by_mat: HashMap<i32, KcdStaticMesh> = HashMap::new();
        for r in &level.roads {
            let entry = roads_by_mat.entry(r.material_idx).or_insert_with(|| KcdStaticMesh {
                positions: Vec::new(),
                normals: Vec::new(),
                uvs: Vec::new(),
                indices: Vec::new(),
            });
            let base = (entry.positions.len() / 3) as u32;
            for &p in &r.positions {
                let mut v = cry_to_si_pos(p);
                v.y += 0.02;
                entry.positions.extend_from_slice(&v.to_array());
                entry.normals.extend_from_slice(&[0.0, 1.0, 0.0]);
            }
            for &uv in &r.uvs {
                entry.uvs.extend_from_slice(&uv);
            }
            for &idx in &r.indices {
                entry.indices.push(base + idx as u32);
            }
        }
        for (mid, mesh) in roads_by_mat {
            if mesh.indices.len() < 3 {
                continue;
            }
            let mtl_p = if mid >= 0 && (mid as usize) < level.material_paths.len() {
                Some(level.material_paths[mid as usize].as_str())
            } else {
                None
            };
            let (kcd_mat_id, _, _, no_draw) = resolve_mat(mtl_p, 0, false);
            if no_draw {
                continue;
            }
            let blas_idx = static_meshes.len();
            static_meshes.push(mesh);
            let info_idx = static_mesh_infos.len() as u32;
            static_mesh_infos.push((blas_idx, kcd_mat_id));
            static_instances.push(KcdStaticInstance {
                xform: Affine3A::IDENTITY,
                blas_idx,
                mesh_info_idx: info_idx,
                alpha_tested: true, // Roads use stochastic alpha-blending in kcd.rahit
            });
            road_mat_ids.push(kcd_mat_id);
        }

        // Merge water volumes into a single water BLAS (fan triangulation per volume)
        let mut water_mesh = KcdStaticMesh {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        };
        for w in &level.waters {
            if w.vertices.len() < 3 {
                continue;
            }
            let base = (water_mesh.positions.len() / 3) as u32;
            for &p in &w.vertices {
                let v = cry_to_si_pos(p);
                water_mesh.positions.extend_from_slice(&v.to_array());
                water_mesh.normals.extend_from_slice(&[0.0, 1.0, 0.0]);
                water_mesh.uvs.extend_from_slice(&[v.x * 0.1, v.z * 0.1]);
            }
            if w.volume_type == 3 && w.vertices.len() == 4 {
                water_mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            } else {
                // Concave 2D ear-clipping in XZ plane for CryEngine river/lake polygons
                let pts2d: Vec<[f32; 2]> = w.vertices.iter().map(|&p| {
                    let v = cry_to_si_pos(p);
                    [v.x, v.z]
                }).collect();
                for [a, b, c] in ear_clip_2d(&pts2d) {
                    water_mesh.indices.extend_from_slice(&[base + a, base + b, base + c]);
                }
            }
        }
        if water_mesh.indices.len() >= 3 {
            let blas_idx = static_meshes.len();
            static_meshes.push(water_mesh);
            let info_idx = static_mesh_infos.len() as u32;
            static_mesh_infos.push((blas_idx, water_mat_id));
            static_instances.push(KcdStaticInstance {
                xform: Affine3A::IDENTITY,
                blas_idx,
                mesh_info_idx: info_idx,
                alpha_tested: false,
            });
        }

        println!(
            "KCD1: static world ready in {:.2}s ({} unique BLAS meshes, {} static instances)",
            t_br.elapsed().as_secs_f32(),
            static_meshes.len(),
            static_instances.len()
        );
        // Drop resolve_mat borrow and tag all road materials with KCD_MAT_FLAG_ROAD
        drop(resolve_mat);
        for mid in road_mat_ids {
            if let Some(m) = mats.get_mut(mid as usize) {
                m.flags |= KCD_MAT_FLAG_ROAD;
            }
        }
    }

    // 5. Load all requested KCD1 DDS textures in parallel (split-mip reassembly!)
    let t_tex = Instant::now();
    let mut textures = tex_pool.load_all(&vfs, max_tex_dim);
    // Attach KCD1 4096x4096 BC1 macro terrain cover map (`terrain/cover.ctc`) into mats[255].diff_tex
    if textures.len() < MAX_KCD_TEX {
        if let Some(cover_tex) = crate::kcd::terrain::load_cover_ctc(&vfs, &level.cover_nodes) {
            let cid = textures.len() as u32;
            textures.push(cover_tex);
            mats[255].diff_tex = cid;
            println!("KCD1: assembled 4096x4096 BC1 macro cover map from terrain/cover.ctc (slot {cid})");
        }
    }
    // Tag materials whose normal map is signed (BC5_SNORM) so shaders skip *2-1
    for m in &mut mats {
        if let Some(t) = textures.get(m.norm_tex as usize) {
            if t.format == vk::Format::BC5_SNORM_BLOCK {
                m.flags |= KCD_MAT_FLAG_NORM_SNORM;
            }
        }
    }
    println!(
        "KCD1: loaded {} DDS textures (max {}px) in {:.2}s ({} materials)",
        textures.len(),
        max_tex_dim,
        t_tex.elapsed().as_secs_f32(),
        mats.len()
    );

    let nv = pack_trees.len();
    let catalog = Catalog {
        species: vec![Species {
            name: "kcd_vegetation".to_string(),
            kind: Kind::Tree,
            textures: [None, None, None, None],
            leaf_tint: [0.5, 0.5, 0.5],
            bark_tint: [0.5, 0.5, 0.5],
            trans_tint: [0.45, 0.55, 0.25],
            variants: 0..nv,
        }],
        variants: cat_variants,
        mesh_species,
        mesh_alpha,
        ground: Vec::new(),
    };

    Ok(KcdScene {
        pack: TreePack {
            meshes: pack_meshes,
            trees: pack_trees,
        },
        catalog,
        world,
        mats,
        textures,
        surface_map,
        static_meshes,
        static_mesh_infos,
        static_instances,
    })
}

/// Named Bohemian landmarks in SmartImposter world coordinates: `(x, z, height_above_ground, yaw_deg, pitch_deg)`.
pub fn landmark(name: &str) -> (f32, f32, f32, f32, f32) {
    match name.to_ascii_lowercase().as_str() {
        "rattay" => (477.0, 1463.0, 35.0, -40.0, -12.0),
        "skalitz" => (-1213.0, -1482.0, 40.0, 35.0, -12.0),
        "talmberg" => (312.0, -762.0, 35.0, -25.0, -12.0),
        "sasau" | "monastery" => (-1118.0, 438.0, 45.0, 20.0, -15.0),
        _ => (0.0, 0.0, 60.0, 0.0, -15.0),
    }
}
