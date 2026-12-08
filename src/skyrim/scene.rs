//! Converts Skyrim Special Edition's `Tamriel` worldspace directly into SmartImposter's
//! `TreePack`, `Catalog`, `World`, and GPU `KcdScene` structures.

use crate::asset::{MeshData, TreeAsset, TreePack, TreePart};
use crate::catalog::{Catalog, Kind, Species, Variant};
use crate::kcd::dds::DdsTexture;
use crate::kcd::scene::{
    KcdMatGpu, KcdScene, KcdStaticInstance, KcdStaticMesh, KCD_MAT_FLAG_ALPHA_TEST,
    KCD_MAT_FLAG_LEAF, KCD_MAT_FLAG_TERRAIN, KCD_MAT_FLAG_WATER, MAX_KCD_TEX,
};
use crate::skyrim::bsa::BsaVfs;
use crate::skyrim::esm::{load_skyrim_esm, BaseKind, LandCell};
use crate::skyrim::nif::{parse_nif, NifModel};
use crate::world::{TreeInstance, World};
use anyhow::{anyhow, Result};
use ash::vk;
use glam::{Affine3A, Mat3, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

/// Skyrim uses 70 game units per meter (1 exterior cell = 4096 units = 58.514 m).
pub const SKYRIM_SCALE: f32 = 1.0 / 70.0;
const CELL_UNITS: f32 = 4096.0;

/// Convert a Skyrim Z-up point `(sx, sy, sz)` to SmartImposter Y-up `(x, y, z)` in meters.
#[inline]
pub fn skyrim_pos_to_si(p: [f32; 3]) -> Vec3 {
    Vec3::new(p[0] * SKYRIM_SCALE, p[2] * SKYRIM_SCALE, -p[1] * SKYRIM_SCALE)
}

#[inline]
fn skyrim_dir_to_si(n: [f32; 3]) -> Vec3 {
    Vec3::new(n[0], n[2], -n[1]).normalize_or_zero()
}

/// Convert Skyrim `REFR` transform (`pos`, Euler `rot` in radians, `scale`) to SmartImposter Y-up `Affine3A`.
fn skyrim_refr_xform(pos: [f32; 3], rot: [f32; 3], scale: f32) -> Affine3A {
    // Creation Engine REFR Euler order: R = Rx(-rx) * Ry(-ry) * Rz(-rz) in Skyrim Z-up
    let rx = Mat3::from_rotation_x(-rot[0]);
    let ry = Mat3::from_rotation_y(-rot[1]);
    let rz = Mat3::from_rotation_z(-rot[2]);
    let r_sky = rx * ry * rz;

    // Basis change C: Skyrim (x, y, z) -> SI (x, z, -y); det(C) = +1
    let c = Mat3::from_cols(
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let r_si = c * r_sky * c.transpose();
    Affine3A::from_mat3_translation(r_si * scale, skyrim_pos_to_si(pos))
}

fn keep_static_object(edid: &str, model: &str) -> bool {
    let e = edid.to_ascii_lowercase();
    let m = model.to_ascii_lowercase();
    for bad in [
        "marker", "trigger", "portal", "collision", "occlud", "fx", "mist", "fog", "cloud",
        "dust", "smoke", "glow", "beam", "shadow", "sound", "embers", "waterfall",
        "rapids", "splash", "ripple", "waterplane", "creek", "pond", "decal", "lod", "dummy",
        "bound", "plane", "invisible",
    ] {
        if e.contains(bad) || m.contains(bad) {
            return false;
        }
    }
    true
}

/// Parse a standard single-file Skyrim SE `.dds` into a Vulkan-ready `DdsTexture` (with mip cap).
pub fn parse_dds_bytes(bytes: &[u8], is_srgb: bool, max_dim: u32) -> Result<DdsTexture> {
    if bytes.len() < 128 || &bytes[0..4] != b"DDS " {
        return Err(anyhow!("not a DDS file"));
    }
    let rd_u32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let height = rd_u32(12);
    let width = rd_u32(16);
    let mip_count = rd_u32(28).max(1);
    let pf_flags = rd_u32(80);
    let fourcc = &bytes[84..88];
    let rgb_bits = rd_u32(88);

    let (mut data_off, format, block_bytes, is_bc) = if (pf_flags & 0x4) != 0 && fourcc == b"DX10" {
        if bytes.len() < 148 {
            return Err(anyhow!("truncated DX10 DDS"));
        }
        let dxgi = rd_u32(128);
        let (fmt, bb, bc) = match dxgi {
            70..=72 => (
                if is_srgb { vk::Format::BC1_RGBA_SRGB_BLOCK } else { vk::Format::BC1_RGBA_UNORM_BLOCK },
                8usize,
                true,
            ),
            73..=75 => (
                if is_srgb { vk::Format::BC2_SRGB_BLOCK } else { vk::Format::BC2_UNORM_BLOCK },
                16,
                true,
            ),
            76..=78 => (
                if is_srgb { vk::Format::BC3_SRGB_BLOCK } else { vk::Format::BC3_UNORM_BLOCK },
                16,
                true,
            ),
            79..=80 => (vk::Format::BC4_UNORM_BLOCK, 8, true),
            81 => (vk::Format::BC4_SNORM_BLOCK, 8, true),
            82..=83 => (vk::Format::BC5_UNORM_BLOCK, 16, true),
            84 => (vk::Format::BC5_SNORM_BLOCK, 16, true),
            97..=99 => (
                if is_srgb { vk::Format::BC7_SRGB_BLOCK } else { vk::Format::BC7_UNORM_BLOCK },
                16,
                true,
            ),
            28 | 29 => (
                if is_srgb { vk::Format::R8G8B8A8_SRGB } else { vk::Format::R8G8B8A8_UNORM },
                4,
                false,
            ),
            87 | 91 => (
                if is_srgb { vk::Format::B8G8R8A8_SRGB } else { vk::Format::B8G8R8A8_UNORM },
                4,
                false,
            ),
            _ => return Err(anyhow!("unsupported DXGI format {dxgi}")),
        };
        (148usize, fmt, bb, bc)
    } else if (pf_flags & 0x4) != 0 {
        let (fmt, bb) = match fourcc {
            b"DXT1" => (
                if is_srgb { vk::Format::BC1_RGBA_SRGB_BLOCK } else { vk::Format::BC1_RGBA_UNORM_BLOCK },
                8usize,
            ),
            b"DXT3" => (
                if is_srgb { vk::Format::BC2_SRGB_BLOCK } else { vk::Format::BC2_UNORM_BLOCK },
                16,
            ),
            b"DXT5" => (
                if is_srgb { vk::Format::BC3_SRGB_BLOCK } else { vk::Format::BC3_UNORM_BLOCK },
                16,
            ),
            b"ATI1" | b"BC4U" => (vk::Format::BC4_UNORM_BLOCK, 8),
            b"ATI2" | b"BC5U" => (vk::Format::BC5_UNORM_BLOCK, 16),
            b"BC5S" => (vk::Format::BC5_SNORM_BLOCK, 16),
            _ => return Err(anyhow!("unsupported DDS FourCC {:?}", String::from_utf8_lossy(fourcc))),
        };
        (128usize, fmt, bb, true)
    } else if rgb_bits == 32 {
        let r_mask = rd_u32(92);
        let fmt = if r_mask == 0x00FF_0000 {
            if is_srgb { vk::Format::B8G8R8A8_SRGB } else { vk::Format::B8G8R8A8_UNORM }
        } else {
            if is_srgb { vk::Format::R8G8B8A8_SRGB } else { vk::Format::R8G8B8A8_UNORM }
        };
        (128usize, fmt, 4, false)
    } else {
        return Err(anyhow!("unsupported uncompressed DDS ({rgb_bits} bpp)"));
    };

    let mut mips = Vec::new();
    let mut mw = width.max(1);
    let mut mh = height.max(1);
    let mut out_w = 0u32;
    let mut out_h = 0u32;
    for _ in 0..mip_count {
        let sz = if is_bc {
            (mw.div_ceil(4) as usize) * (mh.div_ceil(4) as usize) * block_bytes
        } else {
            (mw as usize) * (mh as usize) * block_bytes
        };
        if data_off + sz > bytes.len() {
            break;
        }
        let keep = (mw <= max_dim && mh <= max_dim) || (mw == 1 && mh == 1);
        if keep {
            if out_w == 0 {
                out_w = mw;
                out_h = mh;
            }
            mips.push((mw, mh, bytes[data_off..data_off + sz].to_vec()));
        }
        data_off += sz;
        if mw == 1 && mh == 1 {
            break;
        }
        mw = (mw / 2).max(1);
        mh = (mh / 2).max(1);
    }
    if mips.is_empty() {
        return Err(anyhow!("DDS had no usable mips"));
    }
    Ok(DdsTexture {
        width: out_w,
        height: out_h,
        format,
        mips,
    })
}

fn solid_rgba_tex(rgba: [u8; 4], srgb: bool) -> DdsTexture {
    DdsTexture {
        width: 1,
        height: 1,
        format: if srgb { vk::Format::R8G8B8A8_SRGB } else { vk::Format::R8G8B8A8_UNORM },
        mips: vec![(1, 1, rgba.to_vec())],
    }
}

/// Load Skyrim SE `Tamriel` worldspace into SmartImposter's `KcdScene` GPU structures.
pub fn load_skyrim_scene(
    skyrim_root: &Path,
    load_buildings: bool,
    max_tex_dim: u32,
) -> Result<KcdScene> {
    let t_all = Instant::now();
    println!("Skyrim: indexing BSAs in {} ...", skyrim_root.display());
    let vfs = BsaVfs::open(skyrim_root)?;
    let t_esm = Instant::now();
    let esm = load_skyrim_esm(skyrim_root)?;
    println!(
        "Skyrim: loaded Tamriel ESM in {:.2}s ({} LAND cells, {} REFRs, {} base objects)",
        t_esm.elapsed().as_secs_f32(),
        esm.lands.len(),
        esm.refrs.len(),
        esm.base_objects.len()
    );

    // Texture interning pool (slot 0 = white sRGB, slot 1 = flat normal)
    let mut tex_paths: Vec<(String, bool)> = Vec::new();
    let mut tex_map: HashMap<(String, bool), u32> = HashMap::new();
    let mut intern_tex = |path: &str, srgb: bool| -> u32 {
        let key = (path.trim().replace('\\', "/").to_ascii_lowercase(), srgb);
        if let Some(&id) = tex_map.get(&key) {
            return id;
        }
        if tex_paths.len() + 2 >= MAX_KCD_TEX - 2 {
            return if srgb { 0 } else { 1 };
        }
        let id = (tex_paths.len() + 2) as u32;
        tex_paths.push(key.clone());
        tex_map.insert(key, id);
        id
    };

    // Reserve slots 0..256 for landscape surface types (`LTEX`), slot 254 for terrain bounds, slot 255 for VCLR macro map
    let mut mats: Vec<KcdMatGpu> = vec![
        KcdMatGpu {
            diff_tex: 0,
            norm_tex: 1,
            alpha_tex: 0,
            flags: 0,
            tint: [0.35, 0.35, 0.35, 0.5],
            tile: [1.0, 1.0, 1.0, 1.0],
        };
        256
    ];

    // Map unique LTEX form IDs used in Tamriel to surface IDs 0..250
    let mut ltex_to_sid: HashMap<u32, u8> = HashMap::new();
    let mut next_sid = 1u8;
    for land in &esm.lands {
        for &lt in &land.ltex {
            if lt != 0 && !ltex_to_sid.contains_key(&lt) && next_sid < 250 {
                let sid = next_sid;
                next_sid += 1;
                ltex_to_sid.insert(lt, sid);
                if let Some(&txst_id) = esm.ltex_to_txst.get(&lt) {
                    if let Some(ts) = esm.txst.get(&txst_id) {
                        let diff = ts
                            .diffuse
                            .as_deref()
                            .map(|p| intern_tex(p, true))
                            .unwrap_or(0);
                        let norm = ts
                            .normal
                            .as_deref()
                            .map(|p| intern_tex(p, false))
                            .unwrap_or(1);
                        mats[sid as usize] = KcdMatGpu {
                            diff_tex: diff,
                            norm_tex: norm,
                            alpha_tex: 0,
                            flags: KCD_MAT_FLAG_TERRAIN,
                            tint: [1.0, 1.0, 1.0, 0.5],
                            // Skyrim landscape textures tile every ~4.5 m
                            tile: [0.22, 0.22, 1.0, 1.0],
                        };
                    }
                }
            }
        }
    }
    // Fallback surface 0 = generic tundra/rock
    if let Some(&first_lt) = ltex_to_sid.keys().next() {
        let s = ltex_to_sid[&first_lt] as usize;
        mats[0] = mats[s];
    }

    // 1. Build terrain heightmap, 4096x4096 surface_map, and 1024x1024 VCLR macro map
    let t_ter = Instant::now();
    let land_map: HashMap<(i32, i32), &LandCell> = esm.lands.iter().map(|l| ((l.cx, l.cy), l)).collect();
    let min_x = esm.min_cx as f32 * CELL_UNITS * SKYRIM_SCALE;
    let max_x = (esm.max_cx + 1) as f32 * CELL_UNITS * SKYRIM_SCALE;
    // Skyrim +Y is North -> SmartImposter -Z
    let min_z = -(esm.max_cy + 1) as f32 * CELL_UNITS * SKYRIM_SCALE;
    let max_z = -(esm.min_cy as f32) * CELL_UNITS * SKYRIM_SCALE;
    let span = (max_x - min_x).max(max_z - min_z);
    let cx_m = 0.5 * (min_x + max_x);
    let cz_m = 0.5 * (min_z + max_z);
    let x0 = cx_m - 0.5 * span;
    let z0 = cz_m - 0.5 * span;

    // Store world bounds in mats[254].tile so tri.rchit maps wp.xz -> [0, 1] seamlessly
    mats[254].flags = 1024;
    mats[254].tile = [x0, z0, 1.0 / span, 1.0 / span];

    let sample_land = |wx: f32, wz: f32| -> (f32, u8, [u8; 3]) {
        let sx = wx / SKYRIM_SCALE;
        let sy = -wz / SKYRIM_SCALE;
        let cx = (sx / CELL_UNITS).floor() as i32;
        let cy = (sy / CELL_UNITS).floor() as i32;
        let Some(cell) = land_map.get(&(cx, cy)) else {
            return (esm.water_height * SKYRIM_SCALE - 10.0, 0, [140, 145, 150]);
        };
        let fx = ((sx - cx as f32 * CELL_UNITS) / CELL_UNITS * 32.0).clamp(0.0, 31.999);
        let fy = ((sy - cy as f32 * CELL_UNITS) / CELL_UNITS * 32.0).clamp(0.0, 31.999);
        let ix = fx as usize;
        let iy = fy as usize;
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;
        let h00 = cell.heights[iy * 33 + ix];
        let h10 = cell.heights[iy * 33 + ix + 1];
        let h01 = cell.heights[(iy + 1) * 33 + ix];
        let h11 = cell.heights[(iy + 1) * 33 + ix + 1];
        let h = ((h00 * (1.0 - tx) + h10 * tx) * (1.0 - ty)
            + (h01 * (1.0 - tx) + h11 * tx) * ty)
            * SKYRIM_SCALE;

        let nx = (fx + 0.5).clamp(0.0, 32.0) as usize;
        let ny = (fy + 0.5).clamp(0.0, 32.0) as usize;
        let sid = ltex_to_sid.get(&cell.ltex[ny * 33 + nx]).copied().unwrap_or(0);
        let rgb = if cell.vclr.len() >= (ny * 33 + nx + 1) * 3 {
            let o = (ny * 33 + nx) * 3;
            [cell.vclr[o], cell.vclr[o + 1], cell.vclr[o + 2]]
        } else {
            [200, 200, 200]
        };
        (h, sid, rgb)
    };

    // Build 2049x2049 height grid (~3.5 m spacing across all 7.26 km of Tamriel = 8.39M tris)
    // Symmetric [-half..+half] guarantees xs[i] == zs[i] in World::mesh.
    let n_grid = 2049usize;
    let half = (max_x.abs().max(min_x.abs()).max(max_z.abs()).max(min_z.abs())).ceil();
    let span = half * 2.0;
    let x0 = -half;
    let z0 = -half;
    mats[254].flags = 1024;
    mats[254].tile = [x0, z0, 1.0 / span, 1.0 / span];

    let step = span / (n_grid - 1) as f32;
    let xs: Vec<f32> = (0..n_grid).map(|i| x0 + i as f32 * step).collect();
    let grid_heights: Vec<f32> = (0..n_grid)
        .into_par_iter()
        .flat_map(|jz| {
            let wz = z0 + jz as f32 * step;
            let mut row = vec![0.0f32; n_grid];
            for ix in 0..n_grid {
                let wx = x0 + ix as f32 * step;
                row[ix] = sample_land(wx, wz).0;
            }
            row
        })
        .collect();

    // 4096x4096 surface_map
    let sdim = 4096usize;
    let surface_map: Vec<u8> = (0..sdim)
        .into_par_iter()
        .flat_map(|jz| {
            let wz = z0 + (jz as f32 + 0.5) / sdim as f32 * span;
            let mut row = vec![0u8; sdim];
            for ix in 0..sdim {
                let wx = x0 + (ix as f32 + 0.5) / sdim as f32 * span;
                row[ix] = sample_land(wx, wz).1;
            }
            row
        })
        .collect();

    // 1024x1024 VCLR macro color map (in mats[255].diff_tex)
    let cdim = 1024usize;
    let mut vclr_rgba = vec![255u8; cdim * cdim * 4];
    for jz in 0..cdim {
        let wz = z0 + (jz as f32 + 0.5) / cdim as f32 * span;
        for ix in 0..cdim {
            let wx = x0 + (ix as f32 + 0.5) / cdim as f32 * span;
            let rgb = sample_land(wx, wz).2;
            let o = (jz * cdim + ix) * 4;
            vclr_rgba[o] = rgb[0];
            vclr_rgba[o + 1] = rgb[1];
            vclr_rgba[o + 2] = rgb[2];
            vclr_rgba[o + 3] = 255;
        }
    }
    println!(
        "Skyrim: terrain {}x{} ({:.0} m span, {} LTEX layers) built in {:.2}s",
        n_grid,
        n_grid,
        span,
        ltex_to_sid.len(),
        t_ter.elapsed().as_secs_f32()
    );

    // 2. Partition REFRs into Vegetation (TREE/FLOR/GRAS -> impostor TreePack) and Statics (buildings/rocks/mountains)
    let t_obj = Instant::now();
    let mut veg_counts: HashMap<String, usize> = HashMap::new();
    let mut stat_models_set: HashMap<String, usize> = HashMap::new();
    for r in &esm.refrs {
        let Some(b) = esm.base_objects.get(&r.base_id) else { continue };
        match b.kind {
            BaseKind::Tree | BaseKind::Flora | BaseKind::Grass => {
                *veg_counts.entry(b.model.to_ascii_lowercase()).or_insert(0) += 1;
            }
            BaseKind::Static if load_buildings && keep_static_object(&b.edid, &b.model) => {
                *stat_models_set.entry(b.model.to_ascii_lowercase()).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    // Keep top 510 most-frequent vegetation NIFs as impostor variants
    let mut veg_list: Vec<(String, usize)> = veg_counts.into_iter().collect();
    veg_list.sort_by(|a, b| b.1.cmp(&a.1));
    veg_list.truncate(510);

    let parsed_veg: Vec<(String, Option<NifModel>)> = veg_list
        .par_iter()
        .map(|(m, _)| {
            let nm = vfs.read_asset(m).ok().and_then(|b| parse_nif(&b).ok());
            (m.clone(), nm)
        })
        .collect();

    let mut pack_meshes: Vec<MeshData> = Vec::new();
    let mut pack_trees: Vec<TreeAsset> = Vec::new();
    let mut cat_variants: Vec<Variant> = Vec::new();
    let mut mesh_species: Vec<u32> = Vec::new();
    let mut mesh_alpha: Vec<bool> = Vec::new();
    let mut veg_model_to_vid: HashMap<String, u16> = HashMap::new();

    for (mpath, nm_opt) in parsed_veg {
        let Some(nm) = nm_opt else { continue };
        if nm.submeshes.is_empty() {
            continue;
        }
        let mut parts = Vec::new();
        let mut bmin = Vec3::splat(f32::MAX);
        let mut bmax = Vec3::splat(f32::MIN);

        for sub in nm.submeshes {
            if sub.positions.is_empty() || sub.indices.is_empty() {
                continue;
            }
            let diff = sub.diffuse_tex.as_deref().map(|p| intern_tex(p, true)).unwrap_or(0);
            let norm = sub.normal_tex.as_deref().map(|p| intern_tex(p, false)).unwrap_or(1);
            let mut flags = 0u32;
            if sub.alpha_tested {
                flags |= KCD_MAT_FLAG_ALPHA_TEST;
            }
            if sub.is_leaf {
                flags |= KCD_MAT_FLAG_LEAF;
            }
            let mat_id = mats.len() as u32;
            mats.push(KcdMatGpu {
                diff_tex: diff,
                norm_tex: norm,
                alpha_tex: 0,
                flags,
                tint: [1.0, 1.0, 1.0, sub.alpha_threshold],
                tile: [sub.uv_scale[0], sub.uv_scale[1], 1.0, 1.0],
            });

            let mut positions = Vec::with_capacity(sub.positions.len() * 3);
            let mut normals = Vec::with_capacity(sub.normals.len() * 3);
            let mut uvs = Vec::with_capacity(sub.uvs.len() * 2);
            for (&p, &n) in sub.positions.iter().zip(&sub.normals) {
                let sp = skyrim_pos_to_si(p);
                bmin = bmin.min(sp);
                bmax = bmax.max(sp);
                positions.extend_from_slice(&sp.to_array());
                normals.extend_from_slice(&skyrim_dir_to_si(n).to_array());
            }
            for &uv in &sub.uvs {
                uvs.extend_from_slice(&uv);
            }
            let mat_byte = if sub.is_leaf { 1u8 } else { 0u8 };
            let tri_count = sub.indices.len() / 3;
            let mid = pack_meshes.len() as u32;
            pack_meshes.push(MeshData {
                name: format!("{mpath}#{mid}"),
                positions,
                normals,
                indices: sub.indices,
                materials: vec![mat_byte; tri_count],
                uvs,
                grid: 0,
            });
            mesh_species.push(mat_id);
            mesh_alpha.push(sub.alpha_tested);
            parts.push(TreePart {
                mesh: mid,
                xform: Affine3A::IDENTITY,
            });
        }
        if parts.is_empty() || !bmin.is_finite() {
            continue;
        }
        let vid = pack_trees.len() as u16;
        let height = (bmax.y - bmin.y).max(0.5);
        let is_small = height < 2.2;
        let kind = if is_small { Kind::Shrub } else { Kind::Tree };
        pack_trees.push(TreeAsset {
            name: mpath.clone(),
            bmin,
            bmax,
            parts,
        });
        cat_variants.push(Variant {
            species: 0,
            kind,
            height,
            lod_scale: (height / 14.0).clamp(0.25, 1.2),
            cull: if is_small { 300.0 } else { 0.0 },
            texel_scale: if is_small { 1.8 } else { 1.0 },
        });
        veg_model_to_vid.insert(mpath, vid);
    }

    let mut trees = Vec::new();
    for (idx, r) in esm.refrs.iter().enumerate() {
        let Some(b) = esm.base_objects.get(&r.base_id) else { continue };
        let Some(&vid) = veg_model_to_vid.get(&b.model.to_ascii_lowercase()) else { continue };
        let sp = skyrim_pos_to_si(r.pos);
        if !sp.is_finite() || sp.x.abs() > half || sp.z.abs() > half || sp.y.abs() > 2000.0 {
            continue;
        }
        let xform = skyrim_refr_xform(r.pos, r.rot, r.scale.clamp(0.1, 10.0));
        let asset = &pack_trees[vid as usize];
        let center = xform.transform_point3((asset.bmin + asset.bmax) * 0.5);
        if !center.is_finite() {
            continue;
        }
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

    // 3. Static world geometry (buildings, Whiterun, Solitude, mountains, rocks, ruins, bridges)
    let mut static_meshes: Vec<KcdStaticMesh> = Vec::new();
    let mut static_mesh_infos: Vec<(usize, u32)> = Vec::new();
    let mut static_instances: Vec<KcdStaticInstance> = Vec::new();

    if load_buildings {
        let stat_paths: Vec<String> = stat_models_set.into_keys().collect();
        let parsed_stat: Vec<(String, Option<NifModel>)> = stat_paths
            .par_iter()
            .map(|m| {
                let nm = vfs.read_asset(m).ok().and_then(|b| parse_nif(&b).ok());
                (m.clone(), nm)
            })
            .collect();

        let mut model_to_subs: HashMap<String, Vec<(usize, u32, bool)>> = HashMap::new();
        for (mpath, nm_opt) in parsed_stat {
            let Some(nm) = nm_opt else { continue };
            let mut subs = Vec::new();
            for sub in nm.submeshes {
                if sub.positions.is_empty() || sub.indices.is_empty() {
                    continue;
                }
                let is_water = sub.is_water || (sub.diffuse_tex.is_none() && (mpath.contains("water") || mpath.contains("canal") || mpath.contains("stream") || mpath.contains("pool")));
                let diff = sub.diffuse_tex.as_deref().map(|p| intern_tex(p, true)).unwrap_or(0);
                let norm = sub.normal_tex.as_deref().map(|p| intern_tex(p, false)).unwrap_or(1);
                let flags = if is_water {
                    KCD_MAT_FLAG_WATER
                } else if sub.alpha_tested {
                    KCD_MAT_FLAG_ALPHA_TEST
                } else {
                    0
                };
                let mat_id = mats.len() as u32;
                mats.push(KcdMatGpu {
                    diff_tex: diff,
                    norm_tex: norm,
                    alpha_tex: 0,
                    flags,
                    tint: if is_water { [0.02, 0.06, 0.08, 1.0] } else { [1.0, 1.0, 1.0, sub.alpha_threshold] },
                    tile: [sub.uv_scale[0], sub.uv_scale[1], 1.0, 1.0],
                });

                let mut positions = Vec::with_capacity(sub.positions.len() * 3);
                let mut normals = Vec::with_capacity(sub.normals.len() * 3);
                let mut uvs = Vec::with_capacity(sub.uvs.len() * 2);
                for (&p, &n) in sub.positions.iter().zip(&sub.normals) {
                    let sp = skyrim_pos_to_si(p);
                    let sn = skyrim_dir_to_si(n);
                    positions.extend_from_slice(&sp.to_array());
                    normals.extend_from_slice(&sn.to_array());
                }
                for &uv in &sub.uvs {
                    uvs.extend_from_slice(&uv);
                }
                let blas_idx = static_meshes.len();
                static_meshes.push(KcdStaticMesh {
                    positions,
                    normals,
                    indices: sub.indices,
                    uvs,
                });
                let info_idx = static_mesh_infos.len() as u32;
                static_mesh_infos.push((blas_idx, mat_id));
                subs.push((blas_idx, info_idx, sub.alpha_tested));
            }
            if !subs.is_empty() {
                model_to_subs.insert(mpath, subs);
            }
        }

        for r in &esm.refrs {
            let Some(b) = esm.base_objects.get(&r.base_id) else { continue };
            if b.kind != BaseKind::Static {
                continue;
            }
            let Some(subs) = model_to_subs.get(&b.model.to_ascii_lowercase()) else { continue };
            let sp = skyrim_pos_to_si(r.pos);
            if !sp.is_finite() || sp.x.abs() > half || sp.z.abs() > half || sp.y.abs() > 2000.0 {
                continue;
            }
            let xform = skyrim_refr_xform(r.pos, r.rot, r.scale.clamp(0.1, 15.0));
            for &(blas_idx, info_idx, alpha_tested) in subs {
                static_instances.push(KcdStaticInstance {
                    xform,
                    blas_idx,
                    mesh_info_idx: info_idx,
                    alpha_tested,
                });
            }
        }
    }

    // 4. Add Tamriel water plane (Sea of Ghosts, lakes, rivers) at default water height
    {
        let wy = esm.water_height * SKYRIM_SCALE;
        let wmat_id = mats.len() as u32;
        mats.push(KcdMatGpu {
            diff_tex: 0,
            norm_tex: 1,
            alpha_tex: 0,
            flags: KCD_MAT_FLAG_WATER,
            tint: [0.02, 0.06, 0.08, 1.0],
            tile: [1.0, 1.0, 1.0, 1.0],
        });
        let bidx = static_meshes.len();
        static_meshes.push(KcdStaticMesh {
            positions: vec![
                -half, wy, -half,
                 half, wy, -half,
                 half, wy,  half,
                -half, wy,  half,
            ],
            normals: vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            indices: vec![0, 2, 1, 0, 3, 2],
            uvs: vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        });
        let info_idx = static_mesh_infos.len() as u32;
        static_mesh_infos.push((bidx, wmat_id));
        static_instances.push(KcdStaticInstance {
            xform: Affine3A::IDENTITY,
            blas_idx: bidx,
            mesh_info_idx: info_idx,
            alpha_tested: false,
        });
    }

    println!(
        "Skyrim: geometry ready in {:.2}s ({} veg variants / {} plants, {} static BLASes / {} instances)",
        t_obj.elapsed().as_secs_f32(),
        pack_trees.len(),
        trees.len(),
        static_meshes.len(),
        static_instances.len()
    );

    // 5. Load all unique DDS textures from BSA in parallel
    let t_tex = Instant::now();
    let loaded_dds: Vec<DdsTexture> = tex_paths
        .par_iter()
        .map(|(path, srgb)| {
            let cap = if *srgb { max_tex_dim } else { max_tex_dim.min(1024) };
            vfs.read_asset(path)
                .ok()
                .and_then(|b| parse_dds_bytes(&b, *srgb, cap).ok())
                .unwrap_or_else(|| {
                    if *srgb {
                        solid_rgba_tex([200, 200, 200, 255], true)
                    } else {
                        solid_rgba_tex([128, 128, 255, 255], false)
                    }
                })
        })
        .collect();

    let mut textures = Vec::with_capacity(loaded_dds.len() + 3);
    textures.push(solid_rgba_tex([255, 255, 255, 255], true));
    textures.push(solid_rgba_tex([128, 128, 255, 255], false));
    textures.extend(loaded_dds);

    // Attach 1024x1024 VCLR macro vertex color map into mats[255].diff_tex
    if textures.len() < MAX_KCD_TEX {
        let cid = textures.len() as u32;
        textures.push(DdsTexture {
            width: cdim as u32,
            height: cdim as u32,
            format: vk::Format::R8G8B8A8_SRGB,
            mips: vec![(cdim as u32, cdim as u32, vclr_rgba)],
        });
        mats[255].diff_tex = cid;
    }

    println!(
        "Skyrim: loaded {} DDS textures (max {}px) in {:.2}s (total {:.2}s)",
        textures.len(),
        max_tex_dim,
        t_tex.elapsed().as_secs_f32(),
        t_all.elapsed().as_secs_f32()
    );

    let nv = pack_trees.len();
    let catalog = Catalog {
        species: vec![Species {
            name: "skyrim_vegetation".to_string(),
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
    let world = World::from_kcd(xs, grid_heights, trees);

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

/// Iconic Skyrim landmarks in SmartImposter world coordinates: `(x, z, height_above_ground, yaw_deg, pitch_deg)`.
pub fn landmark(name: &str) -> (f32, f32, f32, f32, f32) {
    match name.to_ascii_lowercase().as_str() {
        // Whiterun & Dragonsreach (cell ~5, -2)
        "whiterun" | "dragonsreach" => (280.0, 120.0, 45.0, 25.0, -14.0),
        // Riverwood & Bleak Falls Barrow (cell ~5, -13)
        "riverwood" => (310.0, 740.0, 30.0, -45.0, -10.0),
        // Solitude Arch & Blue Palace (cell ~-16, 25)
        "solitude" => (-930.0, -1460.0, 55.0, 130.0, -14.0),
        // High Hrothgar & Throat of the World (cell ~14, -14)
        "hrothgar" | "throat" => (820.0, 810.0, 60.0, -30.0, -12.0),
        // Riften & Autumn Rift (cell ~42, -25)
        "riften" => (2440.0, 1440.0, 45.0, -110.0, -14.0),
        _ => (280.0, 120.0, 45.0, 25.0, -14.0),
    }
}
