//! Pure-Rust CryEngine `.cgf` (`0x746`) geometry parser for KCD1.
//!
//! Handles `ChunkType_Node` (0x100b), `ChunkType_Mesh` (0x1000), `ChunkType_DataStream` (0x1016),
//! `ChunkType_MeshSubsets` (0x1017), and `ChunkType_MtlName` (0x1014).

use crate::kcd::pak::norm_path;
use anyhow::{bail, Result};
use glam::{Mat4, Vec3};
use half::f16;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct CgfSubmesh {
    pub material_id: u32,
    /// Positions in CryEngine local space (Z-up, metres).
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct CgfModel {
    pub mtl_name: Option<String>,
    pub submeshes: Vec<CgfSubmesh>,
    pub bmin: Vec3,
    pub bmax: Vec3,
}

#[inline]
fn u16_le(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
#[inline]
fn u32_le(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
#[inline]
fn i32_le(d: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
#[inline]
fn f32_le(d: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

#[derive(Clone, Copy)]
struct ChunkEntry {
    kind: u16,
    #[allow(dead_code)]
    version: u16,
    id: u32,
    size: u32,
    offset: u32,
}

struct NodeChunk {
    name: String,
    mesh_id: i32,
    parent_id: i32,
    material_id: i32,
    local: Mat4,
    flip_winding: bool,
}

struct Subset {
    first_index: u32,
    num_indices: u32,
    material_id: u32,
}

struct RawMesh {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    subsets: Vec<Subset>,
}

pub fn parse_cgf(data: &[u8], cgf_path: &str) -> Result<CgfModel> {
    if data.len() < 16 || &data[0..4] != b"CrCh" {
        bail!("not a CryEngine 0x746 CGF: {cgf_path}");
    }
    let version = u32_le(data, 4);
    if version != 0x746 {
        bail!("unsupported CGF version 0x{version:x} in {cgf_path}");
    }
    let chunk_count = u32_le(data, 8) as usize;
    let table_offset = u32_le(data, 12) as usize;
    if table_offset + chunk_count * 16 > data.len() {
        bail!("truncated CGF chunk table in {cgf_path}");
    }

    let mut chunks = HashMap::with_capacity(chunk_count);
    let mut mtl_names: HashMap<u32, String> = HashMap::new();
    let mut first_mtl: Option<String> = None;
    let mut nodes: HashMap<u32, NodeChunk> = HashMap::new();
    let mut node_order: Vec<u32> = Vec::new();

    for i in 0..chunk_count {
        let o = table_offset + i * 16;
        let ce = ChunkEntry {
            kind: u16_le(data, o),
            version: u16_le(data, o + 2),
            id: u32_le(data, o + 4),
            size: u32_le(data, o + 8),
            offset: u32_le(data, o + 12),
        };
        chunks.insert(ce.id, ce);

        let start = ce.offset as usize;
        let end = (start + ce.size as usize).min(data.len());
        if start >= data.len() {
            continue;
        }
        let slice = &data[start..end];

        match ce.kind {
            0x1014 => {
                // ChunkType_MtlName (0x802): 128-byte null-terminated string at 0x00
                if slice.len() >= 4 {
                    let max_len = slice.len().min(128);
                    let nul = slice[..max_len].iter().position(|&b| b == 0).unwrap_or(max_len);
                    let s = String::from_utf8_lossy(&slice[..nul]).trim().to_string();
                    if !s.is_empty() {
                        let resolved = resolve_mtl_path(&s, cgf_path);
                        if first_mtl.is_none() {
                            first_mtl = Some(resolved.clone());
                        }
                        mtl_names.insert(ce.id, resolved);
                    }
                }
            }
            0x100b => {
                // ChunkType_Node (0x824): >= 204 bytes
                if slice.len() >= 0x54 + 64 {
                    let nul = slice[..64].iter().position(|&b| b == 0).unwrap_or(64);
                    let name = String::from_utf8_lossy(&slice[..nul]).into_owned();
                    let mesh_id = i32_le(slice, 0x40);
                    let parent_id = i32_le(slice, 0x44);
                    let material_id = i32_le(slice, 0x4C);
                    let mut tm = [0.0f32; 16];
                    for k in 0..16 {
                        tm[k] = f32_le(slice, 0x54 + k * 4);
                    }
                    // Stored rows 0..2 are basis columns (transpose), row 3 is translation in cm (* 0.01)
                    let col0 = glam::Vec4::new(tm[0], tm[1], tm[2], 0.0);
                    let col1 = glam::Vec4::new(tm[4], tm[5], tm[6], 0.0);
                    let col2 = glam::Vec4::new(tm[8], tm[9], tm[10], 0.0);
                    let col3 = glam::Vec4::new(tm[12] * 0.01, tm[13] * 0.01, tm[14] * 0.01, 1.0);
                    let local = Mat4::from_cols(col0, col1, col2, col3);
                    let det = glam::Mat3::from_cols(col0.truncate(), col1.truncate(), col2.truncate()).determinant();
                    nodes.insert(
                        ce.id,
                        NodeChunk {
                            name,
                            mesh_id,
                            parent_id,
                            material_id,
                            local,
                            flip_winding: det < 0.0,
                        },
                    );
                    node_order.push(ce.id);
                }
            }
            _ => {}
        }
    }

    // Parse mesh chunks lazily on demand
    let mut parsed_meshes: HashMap<u32, RawMesh> = HashMap::new();
    let mut submeshes_by_mat: HashMap<u32, CgfSubmesh> = HashMap::new();
    let mut chosen_mtl = first_mtl;

    for &nid in &node_order {
        let Some(node) = nodes.get(&nid) else { continue };
        let lower_name = node.name.to_ascii_lowercase();
        if lower_name.starts_with("$physics")
            || lower_name.starts_with("$lod")
            || lower_name.contains("_lod")
            || lower_name.starts_with("lod")
            || lower_name.starts_with("phys")
            || lower_name.contains("proxy")
            || lower_name.contains("occlud")
            || lower_name.contains("collision")
            || lower_name.contains("shadow")
            || lower_name.starts_with("helper")
        {
            continue;
        }
        if node.mesh_id <= 0 {
            continue;
        }
        // Check if any ancestor is a $lod or $physics node, and compose world transform
        let (world, flip, skip) = compose_node_transform(nid, &nodes);
        if skip {
            continue;
        }
        let mesh_id = node.mesh_id as u32;
        if node.material_id > 0 {
            if let Some(m) = mtl_names.get(&(node.material_id as u32)) {
                chosen_mtl = Some(m.clone());
            }
        }
        if !parsed_meshes.contains_key(&mesh_id) {
            if let Some(&mce) = chunks.get(&mesh_id) {
                if mce.kind == 0x1000 {
                    if let Ok(rm) = parse_mesh_chunk(data, mce, &chunks) {
                        parsed_meshes.insert(mesh_id, rm);
                    }
                }
            }
        }
        let Some(rm) = parsed_meshes.get(&mesh_id) else {
            continue;
        };
        if rm.positions.is_empty() || rm.indices.len() < 3 {
            continue;
        }

        let normal_mat = glam::Mat3::from_mat4(world).inverse().transpose();
        let subsets: Vec<Subset> = if rm.subsets.is_empty() {
            vec![Subset {
                first_index: 0,
                num_indices: rm.indices.len() as u32,
                material_id: 0,
            }]
        } else {
            rm.subsets
                .iter()
                .map(|s| Subset {
                    first_index: s.first_index,
                    num_indices: s.num_indices,
                    material_id: s.material_id,
                })
                .collect()
        };

        for sub in subsets {
            let i0 = sub.first_index as usize;
            let i1 = (i0 + sub.num_indices as usize).min(rm.indices.len());
            if i1 <= i0 + 2 {
                continue;
            }
            let entry = submeshes_by_mat.entry(sub.material_id).or_insert_with(|| CgfSubmesh {
                material_id: sub.material_id,
                positions: Vec::new(),
                normals: Vec::new(),
                uvs: Vec::new(),
                indices: Vec::new(),
            });

            // Remap only vertices referenced by this subset
            let mut remap: HashMap<u32, u32> = HashMap::new();
            for tri in rm.indices[i0..i1].chunks_exact(3) {
                let mut tri_idx = [0u32; 3];
                let mut valid = true;
                for (k, &vi) in tri.iter().enumerate() {
                    if vi as usize >= rm.positions.len() {
                        valid = false;
                        break;
                    }
                    let mapped = *remap.entry(vi).or_insert_with(|| {
                        let new_i = entry.positions.len() as u32;
                        let p = world.transform_point3(Vec3::from_array(rm.positions[vi as usize]));
                        let n = if (vi as usize) < rm.normals.len() {
                            let rn = Vec3::from_array(rm.normals[vi as usize]);
                            let tn = normal_mat * rn;
                            if tn.length_squared() > 1e-10 {
                                tn.normalize()
                            } else {
                                Vec3::Z
                            }
                        } else {
                            Vec3::Z
                        };
                        let uv = if (vi as usize) < rm.uvs.len() {
                            rm.uvs[vi as usize]
                        } else {
                            [0.0, 0.0]
                        };
                        entry.positions.push(p.to_array());
                        entry.normals.push(n.to_array());
                        entry.uvs.push(uv);
                        new_i
                    });
                    tri_idx[k] = mapped;
                }
                if !valid {
                    continue;
                }
                if flip {
                    entry.indices.extend_from_slice(&[tri_idx[0], tri_idx[2], tri_idx[1]]);
                } else {
                    entry.indices.extend_from_slice(&tri_idx);
                }
            }
        }
    }

    // Fallback: if no NodeChunk referenced a MeshChunk, load all MeshChunks directly
    if submeshes_by_mat.is_empty() {
        for ce in chunks.values() {
            if ce.kind == 0x1000 {
                if let Ok(rm) = parse_mesh_chunk(data, *ce, &chunks) {
                    if rm.positions.is_empty() || rm.indices.len() < 3 {
                        continue;
                    }
                    let subsets = if rm.subsets.is_empty() {
                        vec![Subset {
                            first_index: 0,
                            num_indices: rm.indices.len() as u32,
                            material_id: 0,
                        }]
                    } else {
                        rm.subsets
                    };
                    for sub in subsets {
                        let i0 = sub.first_index as usize;
                        let i1 = (i0 + sub.num_indices as usize).min(rm.indices.len());
                        if i1 <= i0 + 2 {
                            continue;
                        }
                        let entry = submeshes_by_mat.entry(sub.material_id).or_insert_with(|| CgfSubmesh {
                            material_id: sub.material_id,
                            positions: Vec::new(),
                            normals: Vec::new(),
                            uvs: Vec::new(),
                            indices: Vec::new(),
                        });
                        let base = entry.positions.len() as u32;
                        entry.positions.extend_from_slice(&rm.positions);
                        if rm.normals.len() == rm.positions.len() {
                            entry.normals.extend_from_slice(&rm.normals);
                        } else {
                            entry.normals.resize(entry.positions.len(), [0.0, 0.0, 1.0]);
                        }
                        if rm.uvs.len() == rm.positions.len() {
                            entry.uvs.extend_from_slice(&rm.uvs);
                        } else {
                            entry.uvs.resize(entry.positions.len(), [0.0, 0.0]);
                        }
                        for &idx in &rm.indices[i0..i1] {
                            if (idx as usize) < rm.positions.len() {
                                entry.indices.push(base + idx);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut submeshes: Vec<CgfSubmesh> = submeshes_by_mat
        .into_values()
        .filter(|s| !s.positions.is_empty() && s.indices.len() >= 3)
        .collect();
    submeshes.sort_by_key(|s| s.material_id);

    // Recompute smooth vertex normals if normals are degenerate (all Z or missing)
    let mut bmin = Vec3::splat(f32::MAX);
    let mut bmax = Vec3::splat(f32::MIN);
    for s in &mut submeshes {
        for &p in &s.positions {
            let v = Vec3::from_array(p);
            bmin = bmin.min(v);
            bmax = bmax.max(v);
        }
        let all_default = s.normals.iter().all(|n| n[0] == 0.0 && n[1] == 0.0 && (n[2] - 1.0).abs() < 1e-4);
        if all_default {
            recompute_normals(s);
        }
    }

    Ok(CgfModel {
        mtl_name: chosen_mtl,
        submeshes,
        bmin,
        bmax,
    })
}

fn recompute_normals(s: &mut CgfSubmesh) {
    let mut acc = vec![Vec3::ZERO; s.positions.len()];
    for tri in s.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from_array(s.positions[a]);
        let p1 = Vec3::from_array(s.positions[b]);
        let p2 = Vec3::from_array(s.positions[c]);
        let fnrm = (p1 - p0).cross(p2 - p0);
        acc[a] += fnrm;
        acc[b] += fnrm;
        acc[c] += fnrm;
    }
    for (n, a) in s.normals.iter_mut().zip(acc) {
        *n = if a.length_squared() > 1e-12 {
            a.normalize().to_array()
        } else {
            [0.0, 0.0, 1.0]
        };
    }
}

fn compose_node_transform(mut nid: u32, nodes: &HashMap<u32, NodeChunk>) -> (Mat4, bool, bool) {
    let mut chain = Vec::new();
    let mut depth = 0;
    while depth < 32 {
        let Some(n) = nodes.get(&nid) else { break };
        let lower = n.name.to_ascii_lowercase();
        if lower.starts_with("$physics")
            || lower.starts_with("$lod")
            || lower.contains("_lod")
            || lower.contains("proxy")
            || lower.contains("occlud")
        {
            return (Mat4::IDENTITY, false, true);
        }
        chain.push(nid);
        if n.parent_id <= 0 || n.parent_id as u32 == nid {
            break;
        }
        nid = n.parent_id as u32;
        depth += 1;
    }
    let mut m = Mat4::IDENTITY;
    let mut flip = false;
    for &id in chain.iter().rev() {
        let n = &nodes[&id];
        m = m * n.local;
        flip ^= n.flip_winding;
    }
    (m, flip, false)
}

fn resolve_mtl_path(raw: &str, cgf_path: &str) -> String {
    let cleaned = norm_path(raw);
    let cleaned = cleaned.strip_suffix(".mtl").unwrap_or(&cleaned);
    if cleaned.contains('/') {
        format!("{cleaned}.mtl")
    } else {
        let cgf_norm = norm_path(cgf_path);
        if let Some(dir) = cgf_norm.rsplit_once('/').map(|(d, _)| d) {
            format!("{dir}/{cleaned}.mtl")
        } else {
            format!("{cleaned}.mtl")
        }
    }
}

fn parse_mesh_chunk(data: &[u8], ce: ChunkEntry, chunks: &HashMap<u32, ChunkEntry>) -> Result<RawMesh> {
    let start = ce.offset as usize;
    let end = (start + ce.size as usize).min(data.len());
    let s = &data[start..end];
    if s.len() < 0x1C + 64 {
        bail!("mesh chunk too small");
    }
    let flags = u32_le(s, 0);
    if (flags & 1) != 0 {
        // Empty mesh
        return Ok(RawMesh {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            subsets: Vec::new(),
        });
    }
    let subsets_chunk_id = u32_le(s, 20);
    let mut stream_ids = [0u32; 16];
    for i in 0..16 {
        stream_ids[i] = u32_le(s, 0x1C + i * 4);
    }

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    // Stream 15: P3S_C4B_T2S interleaved (16 bytes/vert)
    if stream_ids[15] != 0 {
        if let Some((count, width, bytes)) = read_data_stream(data, stream_ids[15], chunks) {
            if width == 16 && bytes.len() >= count * 16 {
                positions.reserve(count);
                uvs.reserve(count);
                for i in 0..count {
                    let o = i * 16;
                    let x = f16::from_bits(u16_le(bytes, o)).to_f32();
                    let y = f16::from_bits(u16_le(bytes, o + 2)).to_f32();
                    let z = f16::from_bits(u16_le(bytes, o + 4)).to_f32();
                    let u = f16::from_bits(u16_le(bytes, o + 12)).to_f32();
                    let v = f16::from_bits(u16_le(bytes, o + 14)).to_f32();
                    positions.push([x, y, z]);
                    uvs.push([u, v]);
                }
            }
        }
    }

    // Stream 0: POSITIONS (if not filled by stream 15)
    if positions.is_empty() && stream_ids[0] != 0 {
        if let Some((count, width, bytes)) = read_data_stream(data, stream_ids[0], chunks) {
            positions.reserve(count);
            if width == 12 && bytes.len() >= count * 12 {
                for i in 0..count {
                    let o = i * 12;
                    positions.push([f32_le(bytes, o), f32_le(bytes, o + 4), f32_le(bytes, o + 8)]);
                }
            } else if width == 8 && bytes.len() >= count * 8 {
                for i in 0..count {
                    let o = i * 8;
                    positions.push([
                        f16::from_bits(u16_le(bytes, o)).to_f32(),
                        f16::from_bits(u16_le(bytes, o + 2)).to_f32(),
                        f16::from_bits(u16_le(bytes, o + 4)).to_f32(),
                    ]);
                }
            }
        }
    }

    // Stream 1: NORMALS
    if stream_ids[1] != 0 {
        if let Some((count, width, bytes)) = read_data_stream(data, stream_ids[1], chunks) {
            if width == 12 && bytes.len() >= count * 12 {
                normals.reserve(count);
                for i in 0..count {
                    let o = i * 12;
                    normals.push([f32_le(bytes, o), f32_le(bytes, o + 4), f32_le(bytes, o + 8)]);
                }
            }
        }
    }

    // Stream 2: TEXCOORDS (if not filled by stream 15)
    if uvs.is_empty() && stream_ids[2] != 0 {
        if let Some((count, width, bytes)) = read_data_stream(data, stream_ids[2], chunks) {
            uvs.reserve(count);
            if width == 8 && bytes.len() >= count * 8 {
                for i in 0..count {
                    let o = i * 8;
                    uvs.push([f32_le(bytes, o), f32_le(bytes, o + 4)]);
                }
            } else if width == 4 && bytes.len() >= count * 4 {
                for i in 0..count {
                    let o = i * 4;
                    uvs.push([
                        f16::from_bits(u16_le(bytes, o)).to_f32(),
                        f16::from_bits(u16_le(bytes, o + 2)).to_f32(),
                    ]);
                }
            }
        }
    }

    // Stream 5: INDICES
    if stream_ids[5] != 0 {
        if let Some((count, width, bytes)) = read_data_stream(data, stream_ids[5], chunks) {
            indices.reserve(count);
            if width == 2 && bytes.len() >= count * 2 {
                for i in 0..count {
                    indices.push(u16_le(bytes, i * 2) as u32);
                }
            } else if width == 4 && bytes.len() >= count * 4 {
                for i in 0..count {
                    indices.push(u32_le(bytes, i * 4));
                }
            }
        }
    }

    // Subsets (0x1017)
    let mut subsets = Vec::new();
    if subsets_chunk_id != 0 {
        if let Some(&sce) = chunks.get(&subsets_chunk_id) {
            let ss = sce.offset as usize;
            let se = (ss + sce.size as usize).min(data.len());
            if se >= ss + 16 {
                let sl = &data[ss..se];
                let count = u32_le(sl, 4) as usize;
                for i in 0..count {
                    let o = 16 + i * 36;
                    if o + 20 <= sl.len() {
                        subsets.push(Subset {
                            first_index: u32_le(sl, o),
                            num_indices: u32_le(sl, o + 4),
                            material_id: u32_le(sl, o + 16),
                        });
                    }
                }
            }
        }
    }

    Ok(RawMesh {
        positions,
        normals,
        uvs,
        indices,
        subsets,
    })
}

fn read_data_stream<'a>(
    data: &'a [u8],
    chunk_id: u32,
    chunks: &HashMap<u32, ChunkEntry>,
) -> Option<(usize, usize, &'a [u8])> {
    let ce = chunks.get(&chunk_id)?;
    if ce.kind != 0x1016 {
        return None;
    }
    let start = ce.offset as usize;
    let end = (start + ce.size as usize).min(data.len());
    if end < start + 24 {
        return None;
    }
    let s = &data[start..end];
    let count = u32_le(s, 8) as usize;
    let width = u32_le(s, 12) as usize;
    Some((count, width, &s[24..]))
}
