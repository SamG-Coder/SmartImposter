//! KCD1 (`rataje`) compiled terrain (`terrain/terrain.dat` v28), `leveldata.xml`
//! (`<SurfaceTypes>`, `<Layers>`), and object octree (vegetation, static brushes, roads, water).

use crate::kcd::pak::{norm_path, PakVfs};
use anyhow::{bail, Context, Result};
use half::f16;
use quick_xml::events::Event;
use quick_xml::Reader;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct SurfaceTypeDef {
    pub id: u8,
    pub name: String,
    pub detail_material: String,
    pub project_axis: u8,
    pub scale_x: f32,
    pub scale_y: f32,
}

#[derive(Clone, Debug)]
pub struct VegPlacement {
    pub group_idx: u16,
    /// CryEngine world-space (X East, Y North, Z Up) in metres.
    pub pos: [f32; 3],
    pub scale: f32,
    pub bright: u8,
    pub angle_z: u8,
    pub angle_x: u8,
    pub angle_y: u8,
    pub layer_id: u16,
}

#[derive(Clone, Debug)]
pub struct GrassPlacement {
    pub group_idx: u16,
    /// CryEngine world-space (X East, Y North, Z Up) in metres.
    pub pos: [f32; 3],
    pub scale: f32,
    /// CryEngine-space rotation quaternion `(x, y, z, w)`.
    pub rot: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct BrushPlacement {
    pub mesh_idx: u16,
    pub material_idx: i32,
    /// Row-major 3x4 affine matrix in CryEngine world space (Z-up, metres).
    pub matrix: [f32; 12],
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub layer_id: u16,
    pub rnd_flags: u32,
}

#[derive(Clone, Debug)]
pub struct RoadPlacement {
    pub material_idx: i32,
    /// World-space CryEngine Z-up positions.
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u16>,
    pub layer_id: u16,
}

#[derive(Clone, Debug)]
pub struct WaterPlacement {
    pub material_idx: i32,
    pub volume_type: u16, // 2 = area/river, 3 = box (4 verts)
    /// World-space CryEngine Z-up surface vertices.
    pub vertices: Vec<[f32; 3]>,
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub layer_id: u16,
}

pub struct KcdLevel {
    pub grid_size: usize, // 4096
    /// `(grid_size + 1) x (grid_size + 1)` heights in metres, indexed `[iy * (grid_size + 1) + ix]`.
    pub heights: Vec<f32>,
    /// `grid_size x grid_size` global `SurfaceTypeID` per cell (`255` = hole/undefined), indexed `[iy * grid_size + ix]`.
    pub surface_ids: Vec<u8>,
    pub surface_types: HashMap<u8, SurfaceTypeDef>,
    pub layers: HashMap<u16, String>,
    pub veg_paths: Vec<String>,
    pub mesh_paths: Vec<String>,
    pub material_paths: Vec<String>,
    pub vegetation: Vec<VegPlacement>,
    pub brushes: Vec<BrushPlacement>,
    pub roads: Vec<RoadPlacement>,
    pub waters: Vec<WaterPlacement>,
    pub octree_counts: HashMap<u32, usize>,
    /// Depth-4 terrain quadtree nodes `(node_idx, min_x, min_y)` for assembling `terrain/cover.ctc`.
    pub cover_nodes: Vec<(usize, usize, usize)>,
}

const LANDSCAPE_DESIGNER_MATERIALS: &[&str] = &[
    "objects/nature/rocks/rocks_modular/rock_modular_05",
    "objects/nature/rocks/rocks_modular/rock_modular_16_darker",
    "objects/structures/platforms/tanner_canal_ground",
    "materials/terrain/river/river_bottom_03_for_designer_box",
];

fn is_initial_layer(layer_id: u16, layers: &HashMap<u16, String>) -> bool {
    if layer_id == 0 {
        return true;
    }
    let Some(raw) = layers.get(&layer_id) else {
        return false;
    };
    let base = raw.split('{').next().unwrap_or(raw).trim().to_ascii_lowercase();
    base.ends_with("_state0") || base.ends_with("_state0_prefabs")
}

fn is_initial_water_layer(layer_id: u16, layers: &HashMap<u16, String>) -> bool {
    if layer_id == 0 {
        return true;
    }
    let Some(raw) = layers.get(&layer_id) else {
        return true;
    };
    let lower = raw.to_ascii_lowercase();
    // Exclude layers matching (?:^|_)state([0-9]+)(?=_|\{|$) where state > 0
    let bytes = lower.as_bytes();
    for i in 0..bytes.len() {
        if (i == 0 || bytes[i - 1] == b'_') && lower[i..].starts_with("state") {
            let rest = &lower[i + 5..];
            let digits_end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits_end > 0 {
                let after = rest.as_bytes().get(digits_end).copied();
                if matches!(after, None | Some(b'_') | Some(b'{')) {
                    if let Ok(num) = rest[..digits_end].parse::<u32>() {
                        if num > 0 {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

fn keep_brush(mesh_path: &str, mat_path: Option<&str>) -> bool {
    let mp = norm_path(mesh_path);
    if mp.starts_with("objects/uber/")
        || mp.starts_with("objects/uberlods/")
        || mp.starts_with("objects/effects/")
        || mp.contains("/smoke")
        || mp.contains("smoke_")
        || mp.contains("rain_occlud")
        || mp.contains("fog_volume")
        || mp.contains("lightbeam")
        || mp.contains("particle")
    {
        return false;
    }
    if mp.starts_with("%level%/brush/designer_") {
        if let Some(m) = mat_path {
            let mn = norm_path(m);
            let mn = mn.strip_suffix(".mtl").unwrap_or(&mn);
            return LANDSCAPE_DESIGNER_MATERIALS.contains(&mn);
        }
        return false;
    }
    true
}

#[inline]
fn u16_le(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
#[inline]
fn i16_le(d: &[u8], o: usize) -> i16 {
    i16::from_le_bytes([d[o], d[o + 1]])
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

pub fn parse_leveldata_xml(xml_bytes: &[u8]) -> Result<(HashMap<u8, SurfaceTypeDef>, HashMap<u16, String>)> {
    let mut reader = Reader::from_reader(xml_bytes);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut surface_types = HashMap::new();
    let mut layers = HashMap::new();
    let mut next_st_id = 0u8;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                let tag = e.name();
                if tag.as_ref().eq_ignore_ascii_case(b"SurfaceType") {
                    let mut id: Option<u8> = None;
                    let mut name = String::new();
                    let mut detail_material = String::new();
                    let mut project_axis = 2u8;
                    let mut scale_x = 1.0f32;
                    let mut scale_y = 1.0f32;
                    for attr in e.attributes().flatten() {
                        let k = String::from_utf8_lossy(attr.key.as_ref());
                        let v = String::from_utf8_lossy(&attr.value);
                        if k.eq_ignore_ascii_case("SurfaceTypeID") {
                            id = v.parse().ok();
                        } else if k.eq_ignore_ascii_case("Name") {
                            name = v.into_owned();
                        } else if k.eq_ignore_ascii_case("DetailMaterial") {
                            detail_material = norm_path(&v);
                        } else if k.eq_ignore_ascii_case("ProjectAxis") {
                            project_axis = v.parse().unwrap_or(2);
                        } else if k.eq_ignore_ascii_case("DetailScaleX") {
                            scale_x = v.parse().unwrap_or(1.0);
                        } else if k.eq_ignore_ascii_case("DetailScaleY") {
                            scale_y = v.parse().unwrap_or(1.0);
                        }
                    }
                    let sid = id.unwrap_or(next_st_id);
                    next_st_id = next_st_id.saturating_add(1);
                    surface_types.insert(
                        sid,
                        SurfaceTypeDef {
                            id: sid,
                            name,
                            detail_material,
                            project_axis,
                            scale_x,
                            scale_y,
                        },
                    );
                } else if tag.as_ref().eq_ignore_ascii_case(b"Layer") {
                    let mut id: Option<u16> = None;
                    let mut name = String::new();
                    for attr in e.attributes().flatten() {
                        let k = String::from_utf8_lossy(attr.key.as_ref());
                        let v = String::from_utf8_lossy(&attr.value);
                        if k.eq_ignore_ascii_case("Id") {
                            id = v.parse().ok();
                        } else if k.eq_ignore_ascii_case("Name") {
                            name = v.into_owned();
                        }
                    }
                    if let Some(lid) = id {
                        layers.insert(lid, name);
                    }
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => bail!("XML error in leveldata.xml: {e}"),
            _ => {}
        }
        buf.clear();
    }
    Ok((surface_types, layers))
}

fn read_name_table(data: &[u8], offset: &mut usize, stride: usize) -> Result<Vec<String>> {
    if *offset + 4 > data.len() {
        bail!("truncated resource table count");
    }
    let count = u32_le(data, *offset) as usize;
    *offset += 4;
    if count > 1_000_000 || *offset + count * stride > data.len() {
        bail!("invalid resource table count {count} (stride {stride})");
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let start = *offset + i * stride;
        let slice = &data[start..start + 256.min(stride)];
        let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        out.push(String::from_utf8_lossy(&slice[..nul]).into_owned());
    }
    *offset += count * stride;
    Ok(out)
}

pub fn load_level(vfs: &PakVfs) -> Result<KcdLevel> {
    let leveldata_bytes = vfs.read_level("leveldata.xml").context("reading leveldata.xml")?;
    let (surface_types, layers) = parse_leveldata_xml(&leveldata_bytes)?;

    let data = vfs.read_level("terrain/terrain.dat").context("reading terrain/terrain.dat")?;
    if data.len() < 44 {
        bail!("terrain.dat truncated");
    }
    let version = data[0];
    let flags = data[2];
    let file_len = u32_le(&data, 4) as usize;
    if version != 28 || flags != 6 || file_len != data.len() {
        bail!(
            "unexpected terrain.dat header: version={version}, flags={flags}, len={file_len} vs {}",
            data.len()
        );
    }
    let grid_size = u32_le(&data, 8) as usize;
    let unit_size = i32_le(&data, 12);
    let sector_size = u32_le(&data, 16) as usize;
    let sectors_per_side = u32_le(&data, 20) as usize;
    if (grid_size, unit_size, sector_size, sectors_per_side) != (4096, 1, 64, 64) {
        bail!("unexpected terrain layout: grid={grid_size} unit={unit_size} sector={sector_size}x{sectors_per_side}");
    }

    let mut offset = 32usize;
    let veg_paths = read_name_table(&data, &mut offset, 360)?;
    let mesh_paths = read_name_table(&data, &mut offset, 256)?;
    let material_paths = read_name_table(&data, &mut offset, 256)?;

    // Reconstruct full 4097x4097 heightmap and 4096x4096 surface ID map from depth-6 leaves
    let side_verts = grid_size + 1;
    let mut heights = vec![0.0f32; side_verts * side_verts];
    let mut surface_ids = vec![255u8; grid_size * grid_size];
    let mut node_count = 0usize;
    let mut cover_nodes: Vec<(usize, usize, usize)> = Vec::with_capacity(256);

    #[allow(clippy::too_many_arguments)]
    fn visit_terrain_node(
        data: &[u8],
        offset: &mut usize,
        depth: usize,
        grid_size: usize,
        heights: &mut [f32],
        surface_ids: &mut [u8],
        node_count: &mut usize,
        cover_nodes: &mut Vec<(usize, usize, usize)>,
    ) -> Result<()> {
        if *offset + 44 > data.len() {
            bail!("truncated terrain node at {}", *offset);
        }
        let ver = i16_le(data, *offset);
        let holes = i16_le(data, *offset + 2);
        let min_x = f32_le(data, *offset + 4);
        let min_y = f32_le(data, *offset + 8);
        let max_x = f32_le(data, *offset + 16);
        let max_y = f32_le(data, *offset + 20);
        let height_offset = f32_le(data, *offset + 28);
        let size = i32_le(data, *offset + 36) as usize;
        let surfaces = i32_le(data, *offset + 40) as usize;
        if ver != 7 || !(0..=2).contains(&holes) || surfaces > 127 {
            bail!("unexpected terrain node header at {}: ver={ver} holes={holes} size={size} surf={surfaces}", *offset);
        }
        *offset += 44;
        let samples_off = *offset;
        *offset = (*offset + size * size * 2 + 3) & !3;
        *offset += 24; // 6 LOD error floats
        let palette_off = *offset;
        *offset = (*offset + surfaces + 3) & !3;
        if *offset > data.len() {
            bail!("terrain node exceeds EOF");
        }
        let my_idx = *node_count;
        *node_count += 1;

        if depth == 4 {
            cover_nodes.push((my_idx, min_x.round() as usize, min_y.round() as usize));
        }

        if size >= 2 {
            let origin_z = (height_offset * 20.0).floor() / 20.0;
            let bx0 = (min_x.round() as isize).clamp(0, grid_size as isize) as usize;
            let by0 = (min_y.round() as isize).clamp(0, grid_size as isize) as usize;
            let bx1 = (max_x.round() as isize).clamp(bx0 as isize, grid_size as isize) as usize;
            let by1 = (max_y.round() as isize).clamp(by0 as isize, grid_size as isize) as usize;
            let span_x = (bx1 - bx0).max(1);
            let span_y = (by1 - by0).max(1);

            // Build sparse local tag -> global SurfaceTypeID lookup
            let mut used_tags = [false; 14];
            for ix in 0..(size - 1) {
                for iy in 0..(size - 1) {
                    let val = u16_le(data, samples_off + (ix * size + iy) * 2);
                    let tag = (val & 0xF) as usize;
                    if tag < 14 {
                        used_tags[tag] = true;
                    }
                }
            }
            let mut tag_to_global = [255u8; 16];
            let mut pi = 0usize;
            for tag in 0..14 {
                if used_tags[tag] && pi < surfaces {
                    tag_to_global[tag] = data[palette_off + pi];
                    pi += 1;
                }
            }

            let side = grid_size + 1;
            let sample_z = |ix: usize, iy: usize| -> f32 {
                let val = u16_le(data, samples_off + (ix * size + iy) * 2);
                origin_z + (val >> 4) as f32 * 0.05
            };

            if depth == 6 && size == 65 && span_x == 64 && span_y == 64 {
                // Fast 1:1 path for full-res 65x65 leaf sectors
                for ix in 0..size {
                    let gx = bx0 + ix;
                    if gx >= side { continue; }
                    for iy in 0..size {
                        let gy = by0 + iy;
                        if gy >= side { continue; }
                        let val = u16_le(data, samples_off + (ix * size + iy) * 2);
                        heights[gy * side + gx] = origin_z + (val >> 4) as f32 * 0.05;
                        if ix < size - 1 && iy < size - 1 && gx < grid_size && gy < grid_size {
                            let tag = (val & 0xF) as usize;
                            surface_ids[gy * grid_size + gx] = tag_to_global[tag];
                        }
                    }
                }
            } else {
                // General bilinear fill for simplified leaf sectors (size 2,3,5,9,17,33) & parent fallback
                let max_s = (size - 1) as f32;
                for gx in bx0..=bx1.min(grid_size) {
                    let fx = ((gx - bx0) as f32 / span_x as f32) * max_s;
                    let ix0 = (fx.floor() as usize).min(size - 2);
                    let tx = fx - ix0 as f32;
                    for gy in by0..=by1.min(grid_size) {
                        let fy = ((gy - by0) as f32 / span_y as f32) * max_s;
                        let iy0 = (fy.floor() as usize).min(size - 2);
                        let ty = fy - iy0 as f32;
                        let z00 = sample_z(ix0, iy0);
                        let z10 = sample_z(ix0 + 1, iy0);
                        let z01 = sample_z(ix0, iy0 + 1);
                        let z11 = sample_z(ix0 + 1, iy0 + 1);
                        let z0 = z00 + (z10 - z00) * tx;
                        let z1 = z01 + (z11 - z01) * tx;
                        heights[gy * side + gx] = z0 + (z1 - z0) * ty;
                        if gx < bx1 && gy < by1 && gx < grid_size && gy < grid_size {
                            let val = u16_le(data, samples_off + (ix0 * size + iy0) * 2);
                            let tag = (val & 0xF) as usize;
                            if tag_to_global[tag] != 255 {
                                surface_ids[gy * grid_size + gx] = tag_to_global[tag];
                            }
                        }
                    }
                }
            }
        }

        if depth < 6 {
            for _ in 0..4 {
                visit_terrain_node(data, offset, depth + 1, grid_size, heights, surface_ids, node_count, cover_nodes)?;
            }
        }
        Ok(())
    }

    visit_terrain_node(
        &data,
        &mut offset,
        0,
        grid_size,
        &mut heights,
        &mut surface_ids,
        &mut node_count,
        &mut cover_nodes,
    )?;
    if node_count != 5461 {
        bail!("expected 5461 terrain nodes, got {node_count}");
    }

    // Walk Object Octree
    let mut vegetation = Vec::new();
    let mut brushes = Vec::new();
    let mut roads = Vec::new();
    let mut waters = Vec::new();
    let mut octree_counts: HashMap<u32, usize> = HashMap::new();

    #[allow(clippy::too_many_arguments)]
    fn visit_octree(
        data: &[u8],
        cursor: &mut usize,
        depth: usize,
        layers: &HashMap<u16, String>,
        veg_paths: &[String],
        mesh_paths: &[String],
        material_paths: &[String],
        vegetation: &mut Vec<VegPlacement>,
        brushes: &mut Vec<BrushPlacement>,
        roads: &mut Vec<RoadPlacement>,
        waters: &mut Vec<WaterPlacement>,
        counts: &mut HashMap<u32, usize>,
    ) -> Result<()> {
        if depth > 32 || *cursor + 32 > data.len() {
            bail!("invalid octree node at {}", *cursor);
        }
        let ver = u16_le(data, *cursor);
        let child_mask = data[*cursor + 2];
        let payload_bytes = u32_le(data, *cursor + 28) as usize;
        if ver != 5 {
            bail!("unexpected octree version {ver} at {}", *cursor);
        }
        *cursor += 32;
        let end = *cursor + payload_bytes;
        if end > data.len() {
            bail!("octree payload out of bounds");
        }

        while *cursor < end {
            let kind = u32_le(data, *cursor);
            let layer_id = u16_le(data, *cursor + 28);
            let rnd_flags = u32_le(data, *cursor + 32);
            let size = match kind {
                1 => {
                    // Static Brush (100 bytes)
                    if *cursor + 100 > end {
                        bail!("truncated brush record");
                    }
                    let mesh_idx = u16_le(data, *cursor + 36);
                    let material_idx = i32_le(data, *cursor + 92);
                    let mut matrix = [0.0f32; 12];
                    for i in 0..12 {
                        matrix[i] = f32_le(data, *cursor + 40 + i * 4);
                    }
                    let bbox_min = [
                        f32_le(data, *cursor + 4),
                        f32_le(data, *cursor + 8),
                        f32_le(data, *cursor + 12),
                    ];
                    let bbox_max = [
                        f32_le(data, *cursor + 16),
                        f32_le(data, *cursor + 20),
                        f32_le(data, *cursor + 24),
                    ];
                    if is_initial_layer(layer_id, layers)
                        && (mesh_idx as usize) < mesh_paths.len()
                        && matrix.iter().all(|v| v.is_finite())
                    {
                        let mat_p = if material_idx >= 0 && (material_idx as usize) < material_paths.len() {
                            Some(material_paths[material_idx as usize].as_str())
                        } else {
                            None
                        };
                        if keep_brush(&mesh_paths[mesh_idx as usize], mat_p) {
                            brushes.push(BrushPlacement {
                                mesh_idx,
                                material_idx,
                                matrix,
                                bbox_min,
                                bbox_max,
                                layer_id,
                                rnd_flags,
                            });
                        }
                    }
                    100
                }
                2 => {
                    // Vegetation (64 bytes)
                    if *cursor + 64 > end {
                        bail!("truncated vegetation record");
                    }
                    let group_idx = u16_le(data, *cursor + 36);
                    let px = f32_le(data, *cursor + 40);
                    let py = f32_le(data, *cursor + 44);
                    let pz = f32_le(data, *cursor + 48);
                    let scale = f32_le(data, *cursor + 52);
                    let bright = data[*cursor + 56];
                    let angle_z = data[*cursor + 57];
                    let angle_x = data[*cursor + 58];
                    let angle_y = data[*cursor + 59];
                    if is_initial_layer(layer_id, layers)
                        && (group_idx as usize) < veg_paths.len()
                        && px.is_finite()
                        && py.is_finite()
                        && pz.is_finite()
                        && scale.is_finite()
                        && scale > 0.0
                        && scale < 100.0
                    {
                        vegetation.push(VegPlacement {
                            group_idx,
                            pos: [px, py, pz],
                            scale,
                            bright,
                            angle_z,
                            angle_x,
                            angle_y,
                            layer_id,
                        });
                    }
                    64
                }
                7 => 116, // Decal
                9 => {
                    // WaterVolume
                    if *cursor + 144 > end {
                        bail!("truncated water header");
                    }
                    let bits = u32_le(data, *cursor + 40);
                    let material_idx = i32_le(data, *cursor + 52);
                    let num_verts = u32_le(data, *cursor + 124) as usize;
                    let num_contour = u32_le(data, *cursor + 136) as usize;
                    let aux = (bits >> 24) as usize;
                    let sz = 144 + aux * 4 + (num_verts + num_contour) * 12;
                    if *cursor + sz > end {
                        bail!("truncated water payload");
                    }
                    if is_initial_water_layer(layer_id, layers) && num_verts >= 3 {
                        let geom_off = *cursor + 144 + aux * 4;
                        let mut vertices = Vec::with_capacity(num_verts);
                        for i in 0..num_verts {
                            let o = geom_off + i * 12;
                            vertices.push([f32_le(data, o), f32_le(data, o + 4), f32_le(data, o + 8)]);
                        }
                        let bbox_min = [
                            f32_le(data, *cursor + 4),
                            f32_le(data, *cursor + 8),
                            f32_le(data, *cursor + 12),
                        ];
                        let bbox_max = [
                            f32_le(data, *cursor + 16),
                            f32_le(data, *cursor + 20),
                            f32_le(data, *cursor + 24),
                        ];
                        waters.push(WaterPlacement {
                            material_idx,
                            volume_type: (bits & 0xFFFF) as u16,
                            vertices,
                            bbox_min,
                            bbox_max,
                            layer_id,
                        });
                    }
                    sz
                }
                11 => {
                    // Road
                    if *cursor + 108 > end {
                        bail!("truncated road header");
                    }
                    let v = u32_le(data, *cursor + 80) as usize;
                    let i = u32_le(data, *cursor + 84) as usize;
                    let t = u32_le(data, *cursor + 88) as usize;
                    let p = u32_le(data, *cursor + 92) as usize;
                    let s = u32_le(data, *cursor + 96) as usize;
                    let material_idx = i32_le(data, *cursor + 104);
                    let raw_sz = 108 + v * 12 + i * 2 + t * 8 + p * 40 + s * 12;
                    let sz = (raw_sz + 3) & !3;
                    if *cursor + sz > end {
                        bail!("truncated road payload");
                    }
                    if is_initial_layer(layer_id, layers) && v >= 3 && i >= 3 && i % 3 == 0 {
                        let cx = 0.5 * (f32_le(data, *cursor + 4) + f32_le(data, *cursor + 16));
                        let cy = 0.5 * (f32_le(data, *cursor + 8) + f32_le(data, *cursor + 20));
                        let cz = 0.5 * (f32_le(data, *cursor + 12) + f32_le(data, *cursor + 24));
                        let v_off = *cursor + 108;
                        let mut positions = Vec::with_capacity(v);
                        let mut uvs = Vec::with_capacity(v);
                        for k in 0..v {
                            let o = v_off + k * 12;
                            let rx = f16::from_bits(u16_le(data, o)).to_f32();
                            let ry = f16::from_bits(u16_le(data, o + 2)).to_f32();
                            let rz = f16::from_bits(u16_le(data, o + 4)).to_f32();
                            let u = f16::from_bits(u16_le(data, o + 8)).to_f32();
                            let vv = f16::from_bits(u16_le(data, o + 10)).to_f32();
                            positions.push([cx + rx, cy + ry, cz + rz]);
                            uvs.push([u, vv]);
                        }
                        let i_off = v_off + v * 12;
                        let mut indices = Vec::with_capacity(i);
                        for k in 0..i {
                            indices.push(u16_le(data, i_off + k * 2));
                        }
                        roads.push(RoadPlacement {
                            material_idx,
                            positions,
                            uvs,
                            indices,
                            layer_id,
                        });
                    }
                    sz
                }
                23 => {
                    // MergedMesh
                    if *cursor + 68 > end {
                        bail!("truncated merged mesh record");
                    }
                    let groups = u32_le(data, *cursor + 40) as usize;
                    68 + groups * 8
                }
                other => bail!("unsupported octree object kind {other} at {}", *cursor),
            };
            if *cursor + size > end {
                bail!("octree record kind {kind} exceeds block");
            }
            *counts.entry(kind).or_insert(0) += 1;
            *cursor += size;
        }

        for bit in 0..8 {
            if (child_mask & (1 << bit)) != 0 {
                visit_octree(
                    data,
                    cursor,
                    depth + 1,
                    layers,
                    veg_paths,
                    mesh_paths,
                    material_paths,
                    vegetation,
                    brushes,
                    roads,
                    waters,
                    counts,
                )?;
            }
        }
        Ok(())
    }

    visit_octree(
        &data,
        &mut offset,
        0,
        &layers,
        &veg_paths,
        &mesh_paths,
        &material_paths,
        &mut vegetation,
        &mut brushes,
        &mut roads,
        &mut waters,
        &mut octree_counts,
    )?;
    if offset != data.len() {
        bail!("unconsumed bytes in terrain.dat: {offset} / {}", data.len());
    }

    // Fill any undefined (255) terrain cells from nearest valid neighbor so no raw fallback patches show
    for _pass in 0..8 {
        let mut changed = false;
        let prev = surface_ids.clone();
        for y in 0..grid_size {
            for x in 0..grid_size {
                let idx = y * grid_size + x;
                if prev[idx] == 255 {
                    let mut fill = 255u8;
                    if x > 0 && prev[idx - 1] != 255 {
                        fill = prev[idx - 1];
                    } else if x + 1 < grid_size && prev[idx + 1] != 255 {
                        fill = prev[idx + 1];
                    } else if y > 0 && prev[idx - grid_size] != 255 {
                        fill = prev[idx - grid_size];
                    } else if y + 1 < grid_size && prev[idx + grid_size] != 255 {
                        fill = prev[idx + grid_size];
                    }
                    if fill != 255 {
                        surface_ids[idx] = fill;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    Ok(KcdLevel {
        grid_size,
        heights,
        surface_ids,
        surface_types,
        layers,
        veg_paths,
        mesh_paths,
        material_paths,
        vegetation,
        brushes,
        roads,
        waters,
        octree_counts,
        cover_nodes,
    })
}

/// Decode KCD1 `terrain/cover.ctc` depth-4 macro diffuse tiles (16x16 tiles of 256x256 BC1)
/// directly into a single 4096x4096 `BC1_RGBA_SRGB_BLOCK` GPU texture (8 MB, zero decompression).
pub fn load_cover_ctc(vfs: &PakVfs, cover_nodes: &[(usize, usize, usize)]) -> Option<crate::kcd::dds::DdsTexture> {
    let data = vfs.read_level("terrain/cover.ctc").ok()?;
    if data.len() < 10964 || &data[0..4] != b"CRY\0" {
        return None;
    }
    let idx_count = u16_le(&data, 40) as usize;
    if idx_count != 5461 {
        return None;
    }
    let tiles_off = 42 + idx_count * 2; // 10964
    let tile_stride = 65536usize; // 32768 B layer 0 (BC1 diffuse) + 32768 B layer 1 (normal)

    // 4096x4096 BC1 = 1024x1024 blocks of 8 bytes = 8,388,608 bytes
    let out_blocks = 1024usize;
    let mut bc1 = vec![0u8; out_blocks * out_blocks * 8];
    let tile_blocks = 64usize; // 256 / 4

    for &(node_idx, min_x, min_y) in cover_nodes {
        if node_idx >= idx_count {
            continue;
        }
        let tile_id = u16_le(&data, 42 + node_idx * 2) as usize;
        if tile_id == 0xFFFF {
            continue;
        }
        let src_off = tiles_off + tile_id * tile_stride;
        if src_off + 32768 > data.len() {
            continue;
        }
        let tx = (min_x / 256).min(15);
        let ty = (min_y / 256).min(15);
        // CryEngine cover.ctc tiles are indexed (row = X, col = Y), matching terrain.dat [ix, iy]
        for by in 0..tile_blocks {
            let src_row = src_off + by * tile_blocks * 8;
            let dst_by = tx * tile_blocks + by;
            let dst_row = (dst_by * out_blocks + ty * tile_blocks) * 8;
            bc1[dst_row..dst_row + tile_blocks * 8].copy_from_slice(&data[src_row..src_row + tile_blocks * 8]);
        }
    }

    Some(crate::kcd::dds::DdsTexture {
        width: 4096,
        height: 4096,
        format: ash::vk::Format::BC1_RGBA_SRGB_BLOCK,
        mips: vec![(4096, 4096, bc1)],
    })
}

/// Load KCD1's real ground-cover grass, wildflowers, clover, and herbs from
/// `terrain/merged_meshes_sectors/sector_*.dat` in `level.pak`.
/// `stride` keeps 1 in `stride` instances (0 disables); `max_count` caps total instances.
pub fn load_merged_grass(vfs: &PakVfs, group_limit: usize, stride: usize, max_count: usize) -> Result<(Vec<GrassPlacement>, usize)> {
    if stride == 0 || max_count == 0 {
        return Ok((Vec::new(), 0));
    }
    const MAGIC: u32 = 0xCAFE_BAB6;
    let mut out = Vec::with_capacity(max_count.min(5_500_000));
    let mut seen = 0usize;
    let scale_boost = if stride > 1 { (stride as f32).powf(0.18).min(1.35) } else { 1.0 };

    vfs.for_each_level_prefix("terrain/merged_meshes_sectors/sector_", |data| {
        let mut off = 0usize;
        while off + 24 <= data.len() {
            let magic = u32_le(data, off);
            let cx = u32_le(data, off + 4);
            let cy = u32_le(data, off + 8);
            let cz = u32_le(data, off + 12);
            let group = u32_le(data, off + 16) as usize;
            let count = u32_le(data, off + 20) as usize;
            off += 24;
            let bytes_need = count.saturating_mul(12);
            if magic != MAGIC || off + bytes_need > data.len() {
                break;
            }
            if group < group_limit {
                let ox = cx as f32 * 16.0;
                let oy = cy as f32 * 16.0;
                let oz = cz as f32 * 16.0;
                for k in 0..count {
                    let cur = seen;
                    seen += 1;
                    if cur % stride != 0 || out.len() >= max_count {
                        continue;
                    }
                    let o = off + k * 12;
                    let px = ox + (u16_le(data, o) as f32 / 65535.0) * 16.0;
                    let py = oy + (u16_le(data, o + 2) as f32 / 65535.0) * 16.0;
                    let pz = oz + (u16_le(data, o + 4) as f32 / 65535.0) * 16.0;
                    let sc = (data[o + 6] as f32 / 64.0).clamp(0.15, 4.0) * scale_boost;
                    // SMergedMeshInstanceCompressed: bytes 7..11 are (qx, qy, qz, qw); byte 11 is flags/pad
                    let qx = data[o + 7] as i8 as f32 / 127.0;
                    let qy = data[o + 8] as i8 as f32 / 127.0;
                    let qz = data[o + 9] as i8 as f32 / 127.0;
                    let qw = data[o + 10] as i8 as f32 / 127.0;
                    let len = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
                    let rot = if len > 1e-4 {
                        [qx / len, qy / len, qz / len, qw / len]
                    } else {
                        [0.0, 0.0, 0.0, 1.0]
                    };
                    out.push(GrassPlacement {
                        group_idx: group as u16,
                        pos: [px, py, pz],
                        scale: sc,
                        rot,
                    });
                }
            }
            off += bytes_need;
        }
    })?;

    Ok((out, seen))
}

impl KcdLevel {
    /// Sample terrain height at CryEngine world `(x, y)` (0..4096).
    pub fn height_at_cry(&self, x: f32, y: f32) -> f32 {
        let side = self.grid_size + 1;
        let fx = x.clamp(0.0, self.grid_size as f32);
        let fy = y.clamp(0.0, self.grid_size as f32);
        let ix = (fx.floor() as usize).min(self.grid_size - 1);
        let iy = (fy.floor() as usize).min(self.grid_size - 1);
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;
        let h00 = self.heights[iy * side + ix];
        let h10 = self.heights[iy * side + ix + 1];
        let h01 = self.heights[(iy + 1) * side + ix];
        let h11 = self.heights[(iy + 1) * side + ix + 1];
        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        h0 + (h1 - h0) * ty
    }
}
