//! Pure-Rust Skyrim Special Edition NIF (`20.2.0.7`, user_ver=12, stream_ver=100) mesh parser.
//! Parses `NiNode`/`BSFadeNode`, `BSTriShape`/`BSDynamicTriShape`/`BSSubIndexTriShape`,
//! `BSLightingShaderProperty`, `BSShaderTextureSet`, and `NiAlphaProperty`.

use anyhow::{anyhow, Result};
use glam::{Affine3A, Mat3, Vec3};
use half::f16;

#[derive(Clone, Debug)]
pub struct NifSubmesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub diffuse_tex: Option<String>,
    pub normal_tex: Option<String>,
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
    pub alpha_tested: bool,
    pub alpha_threshold: f32,
    pub double_sided: bool,
    pub is_leaf: bool,
    pub is_water: bool,
}

#[derive(Clone, Debug)]
pub struct NifModel {
    pub submeshes: Vec<NifSubmesh>,
}

struct Cursor<'a> {
    b: &'a [u8],
    o: usize,
}

impl<'a> Cursor<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, o: 0 }
    }
    fn rem(&self) -> usize {
        self.b.len().saturating_sub(self.o)
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        if self.o + n > self.b.len() {
            return Err(anyhow!("EOF in NIF"));
        }
        self.o += n;
        Ok(())
    }
    fn u8(&mut self) -> Result<u8> {
        if self.o + 1 > self.b.len() {
            return Err(anyhow!("EOF"));
        }
        let v = self.b[self.o];
        self.o += 1;
        Ok(v)
    }
    fn u16(&mut self) -> Result<u16> {
        if self.o + 2 > self.b.len() {
            return Err(anyhow!("EOF"));
        }
        let v = u16::from_le_bytes(self.b[self.o..self.o + 2].try_into().unwrap());
        self.o += 2;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32> {
        if self.o + 4 > self.b.len() {
            return Err(anyhow!("EOF"));
        }
        let v = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
        self.o += 4;
        Ok(v)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64> {
        if self.o + 8 > self.b.len() {
            return Err(anyhow!("EOF"));
        }
        let v = u64::from_le_bytes(self.b[self.o..self.o + 8].try_into().unwrap());
        self.o += 8;
        Ok(v)
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f16(&mut self) -> Result<f32> {
        Ok(f16::from_bits(self.u16()?).to_f32())
    }
    fn short_str(&mut self) -> Result<String> {
        let len = self.u8()? as usize;
        if self.o + len > self.b.len() {
            return Err(anyhow!("EOF short_str"));
        }
        let s = String::from_utf8_lossy(&self.b[self.o..self.o + len]).into_owned();
        self.o += len;
        Ok(s)
    }
    fn sized_str(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        if len > 4096 || self.o + len > self.b.len() {
            return Err(anyhow!("EOF sized_str"));
        }
        let s = String::from_utf8_lossy(&self.b[self.o..self.o + len]).into_owned();
        self.o += len;
        Ok(s)
    }
}

struct NodeInfo {
    name_idx: i32,
    flags: u32,
    xform: Affine3A,
    children: Vec<i32>,
}

struct ShapeInfo {
    name_idx: i32,
    flags: u32,
    xform: Affine3A,
    shader_prop: i32,
    alpha_prop: i32,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

struct SkinnedShapeRef {
    name_idx: i32,
    flags: u32,
    xform: Affine3A,
    skin_idx: i32,
    shader_prop: i32,
    alpha_prop: i32,
}

struct ShaderProp {
    tex_set: i32,
    uv_offset: [f32; 2],
    uv_scale: [f32; 2],
    double_sided: bool,
    is_tree_anim: bool,
    is_effect: bool,
    is_water: bool,
}

struct AlphaProp {
    alpha_test: bool,
    alpha_blend: bool,
    threshold: f32,
}

fn read_av_object(c: &mut Cursor) -> Result<(i32, u32, Affine3A)> {
    let name_idx = c.i32()?;
    let num_extra = c.u32()? as usize;
    if num_extra > 1024 {
        return Err(anyhow!("bad num_extra"));
    }
    c.skip(num_extra * 4)?;
    let _controller = c.i32()?;
    let flags = c.u32()?;
    let tx = c.f32()?;
    let ty = c.f32()?;
    let tz = c.f32()?;
    // NIF rotation matrix is stored row-major: [r00, r01, r02, r10, r11, r12, r20, r21, r22]
    let mut m = [0.0f32; 9];
    for v in &mut m {
        *v = c.f32()?;
    }
    let scale = c.f32()?;
    let _collision = c.i32()?;

    let mat = Mat3::from_cols(
        Vec3::new(m[0], m[3], m[6]) * scale,
        Vec3::new(m[1], m[4], m[7]) * scale,
        Vec3::new(m[2], m[5], m[8]) * scale,
    );
    let xform = Affine3A::from_mat3_translation(mat, Vec3::new(tx, ty, tz));
    Ok((name_idx, flags, xform))
}

fn parse_bs_trishape(block: &[u8], is_dynamic: bool) -> Result<(Option<ShapeInfo>, Option<SkinnedShapeRef>)> {
    let mut c = Cursor::new(block);
    let (name_idx, flags, xform) = read_av_object(&mut c)?;
    // Bounding sphere (4 floats)
    c.skip(16)?;
    let skin = c.i32()?;
    let shader_prop = c.i32()?;
    let alpha_prop = c.i32()?;
    let vdesc = c.u64()?;
    let num_tris = c.u16()? as usize;
    let num_verts = c.u16()? as usize;
    let data_size = c.u32()? as usize;

    if data_size == 0 && skin >= 0 {
        return Ok((
            None,
            Some(SkinnedShapeRef {
                name_idx,
                flags,
                xform,
                skin_idx: skin,
                shader_prop,
                alpha_prop,
            }),
        ));
    }

    if num_verts == 0 || num_tris == 0 || data_size == 0 || c.rem() < data_size {
        return Err(anyhow!("empty BSTriShape"));
    }

    let stride = ((vdesc & 0xFF) as usize) * 4;
    let has_vertex = (vdesc & (1u64 << 44)) != 0;
    let has_uvs = (vdesc & (1u64 << 45)) != 0;
    let has_normals = (vdesc & (1u64 << 47)) != 0;
    let _ = is_dynamic;

    if !has_vertex || stride == 0 || num_verts * stride + num_tris * 6 > data_size {
        return Err(anyhow!("invalid BSTriShape vertex desc"));
    }

    let vstart = c.o;
    let (positions, normals, uvs) = decode_sse_vertices(&block[vstart..vstart + num_verts * stride], num_verts, stride, has_uvs, has_normals)?;

    let istart = vstart + num_verts * stride;
    let mut ic = Cursor::new(&block[istart..]);
    let mut indices = Vec::with_capacity(num_tris * 3);
    for _ in 0..num_tris {
        let i0 = ic.u16()? as u32;
        let i1 = ic.u16()? as u32;
        let i2 = ic.u16()? as u32;
        if (i0 as usize) < num_verts && (i1 as usize) < num_verts && (i2 as usize) < num_verts {
            indices.push(i0);
            indices.push(i1);
            indices.push(i2);
        }
    }

    Ok((
        Some(ShapeInfo {
            name_idx,
            flags,
            xform,
            shader_prop,
            alpha_prop,
            positions,
            normals,
            uvs,
            indices,
        }),
        None,
    ))
}

fn decode_sse_vertices(
    vbuf: &[u8],
    num_verts: usize,
    stride: usize,
    has_uvs: bool,
    has_normals: bool,
) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>)> {
    let mut positions = Vec::with_capacity(num_verts);
    let mut normals = Vec::with_capacity(num_verts);
    let mut uvs = Vec::with_capacity(num_verts);
    for vi in 0..num_verts {
        let mut vc = Cursor::new(&vbuf[vi * stride..(vi + 1) * stride]);
        let x = vc.f32()?;
        let y = vc.f32()?;
        let z = vc.f32()?;
        let _w = vc.f32()?;
        let uv = if has_uvs && vc.rem() >= 4 {
            [vc.f16()?, vc.f16()?]
        } else {
            [0.0, 0.0]
        };
        let nrm = if has_normals && vc.rem() >= 4 {
            let nx = (vc.u8()? as f32 / 255.0) * 2.0 - 1.0;
            let ny = (vc.u8()? as f32 / 255.0) * 2.0 - 1.0;
            let nz = (vc.u8()? as f32 / 255.0) * 2.0 - 1.0;
            let _by = vc.u8()?;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            if len > 1e-4 {
                [nx / len, ny / len, nz / len]
            } else {
                [0.0, 0.0, 1.0]
            }
        } else {
            [0.0, 0.0, 1.0]
        };
        positions.push([x, y, z]);
        uvs.push(uv);
        normals.push(nrm);
    }
    Ok((positions, normals, uvs))
}

fn parse_skin_partition(block: &[u8]) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>)> {
    let mut c = Cursor::new(block);
    let num_parts = c.u32()? as usize;
    let data_size = c.u32()? as usize;
    let v_size = c.u32()? as usize;
    let vdesc = c.u64()?;
    if data_size == 0 || v_size == 0 || data_size % v_size != 0 || c.rem() < data_size {
        return Err(anyhow!("invalid SSE NiSkinPartition"));
    }
    let num_verts = data_size / v_size;
    let has_uvs = (vdesc & (1u64 << 45)) != 0;
    let has_normals = (vdesc & (1u64 << 47)) != 0;
    let vstart = c.o;
    let (positions, normals, uvs) = decode_sse_vertices(&block[vstart..vstart + data_size], num_verts, v_size, has_uvs, has_normals)?;
    c.skip(data_size)?;

    let mut indices = Vec::new();
    for _ in 0..num_parts {
        if c.rem() < 10 {
            break;
        }
        let p_verts = c.u16()? as usize;
        let p_tris = c.u16()? as usize;
        let p_bones = c.u16()? as usize;
        let p_strips = c.u16()? as usize;
        let p_weights = c.u16()? as usize;
        c.skip(p_bones * 2)?; // bones
        let has_vmap = c.u8()? != 0;
        let mut vmap = Vec::new();
        if has_vmap {
            vmap.reserve(p_verts);
            for _ in 0..p_verts {
                vmap.push(c.u16()? as u32);
            }
        }
        let has_weights = c.u8()? != 0;
        if has_weights {
            c.skip(p_verts * p_weights * 4)?;
        }
        let mut strip_lens = Vec::with_capacity(p_strips);
        for _ in 0..p_strips {
            strip_lens.push(c.u16()? as usize);
        }
        let has_faces = c.u8()? != 0;
        if has_faces {
            if p_strips == 0 {
                for _ in 0..p_tris {
                    let a = c.u16()? as usize;
                    let b = c.u16()? as usize;
                    let d = c.u16()? as usize;
                    let ia = if has_vmap { *vmap.get(a).unwrap_or(&0) } else { a as u32 };
                    let ib = if has_vmap { *vmap.get(b).unwrap_or(&0) } else { b as u32 };
                    let id = if has_vmap { *vmap.get(d).unwrap_or(&0) } else { d as u32 };
                    if (ia as usize) < num_verts && (ib as usize) < num_verts && (id as usize) < num_verts {
                        indices.push(ia);
                        indices.push(ib);
                        indices.push(id);
                    }
                }
            } else {
                for sl in strip_lens {
                    c.skip(sl * 2)?;
                }
            }
        }
        let has_bone_idx = c.u8()? != 0;
        if has_bone_idx {
            c.skip(p_verts * p_weights)?;
        }
        // SSE trailing partition header (has_true_triangles: u16 + pad: u16 + vertex_desc: u64 + true_tris)
        if c.rem() >= 12 {
            let _lod = c.u16()?;
            let _gvb = c.u8()?;
            let _pad = c.u8()?;
            let _vd2 = c.u64()?;
            if indices.is_empty() && p_tris > 0 && c.rem() >= p_tris * 6 {
                for _ in 0..p_tris {
                    let ia = c.u16()? as u32;
                    let ib = c.u16()? as u32;
                    let id = c.u16()? as u32;
                    if (ia as usize) < num_verts && (ib as usize) < num_verts && (id as usize) < num_verts {
                        indices.push(ia);
                        indices.push(ib);
                        indices.push(id);
                    }
                }
            } else if c.rem() >= p_tris * 6 {
                c.skip(p_tris * 6)?;
            }
        }
    }
    if indices.is_empty() {
        return Err(anyhow!("no indices in NiSkinPartition"));
    }
    Ok((positions, normals, uvs, indices))
}

fn parse_ni_trishape(block: &[u8]) -> Result<(i32, u32, Affine3A, i32, i32, i32)> {
    let mut c = Cursor::new(block);
    let (name_idx, flags, xform) = read_av_object(&mut c)?;
    let data_idx = c.i32()?;
    let _skin = c.i32()?;
    // MaterialData (bs_ver >= 83)
    let num_mats = c.u32()? as usize;
    if num_mats > 256 {
        return Err(anyhow!("bad NiTriShape num_mats"));
    }
    c.skip(num_mats * 8)?; // material_names (i32) + material_extra (i32)
    let _active_mat = c.i32()?;
    let _mat_dirty = c.u8()?;
    let shader_prop = c.i32()?;
    let alpha_prop = c.i32()?;
    Ok((name_idx, flags, xform, data_idx, shader_prop, alpha_prop))
}

fn parse_ni_trishape_data(block: &[u8]) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>)> {
    let mut c = Cursor::new(block);
    let _group_id = c.i32()?;
    let num_verts = c.u16()? as usize;
    let _keep = c.u8()?;
    let _compress = c.u8()?;
    let has_verts = c.u8()? != 0;
    if !has_verts || num_verts == 0 {
        return Err(anyhow!("empty NiTriShapeData"));
    }
    let mut positions = Vec::with_capacity(num_verts);
    for _ in 0..num_verts {
        positions.push([c.f32()?, c.f32()?, c.f32()?]);
    }
    let bs_vec_flags = c.u16()?;
    let _mat_crc = c.u32()?;
    let has_normals = c.u8()? != 0;
    let mut normals = Vec::with_capacity(num_verts);
    if has_normals {
        for _ in 0..num_verts {
            normals.push([c.f32()?, c.f32()?, c.f32()?]);
        }
        if (bs_vec_flags & 0x1000) != 0 {
            // Tangents + bitangents (2 * 3 * f32 per vertex)
            c.skip(num_verts * 24)?;
        }
    } else {
        normals.resize(num_verts, [0.0, 0.0, 1.0]);
    }
    // Bounding sphere (4 floats)
    c.skip(16)?;
    let has_vcolors = c.u8()? != 0;
    if has_vcolors {
        c.skip(num_verts * 16)?;
    }
    let mut uvs = Vec::with_capacity(num_verts);
    if (bs_vec_flags & 1) != 0 {
        for _ in 0..num_verts {
            uvs.push([c.f32()?, c.f32()?]);
        }
    } else {
        uvs.resize(num_verts, [0.0, 0.0]);
    }
    let _consistency = c.u16()?;
    let _additional = c.i32()?;
    let num_tris = c.u16()? as usize;
    let _num_tri_pts = c.u32()?;
    let has_tris = c.u8()? != 0;
    if !has_tris || num_tris == 0 {
        return Err(anyhow!("no tris in NiTriShapeData"));
    }
    let mut indices = Vec::with_capacity(num_tris * 3);
    for _ in 0..num_tris {
        let i0 = c.u16()? as u32;
        let i1 = c.u16()? as u32;
        let i2 = c.u16()? as u32;
        if (i0 as usize) < num_verts && (i1 as usize) < num_verts && (i2 as usize) < num_verts {
            indices.push(i0);
            indices.push(i1);
            indices.push(i2);
        }
    }
    Ok((positions, normals, uvs, indices))
}

fn parse_lighting_shader(block: &[u8]) -> Result<ShaderProp> {
    let mut c = Cursor::new(block);
    let _shader_type = c.u32()?;
    let _name_idx = c.i32()?;
    let num_extra = c.u32()? as usize;
    if num_extra > 1024 {
        return Err(anyhow!("bad extra"));
    }
    c.skip(num_extra * 4)?;
    let _controller = c.i32()?;
    let flags1 = c.u32()?;
    let flags2 = c.u32()?;
    let u_off = c.f32()?;
    let v_off = c.f32()?;
    let u_sc = c.f32()?;
    let v_sc = c.f32()?;
    let tex_set = c.i32()?;

    let uv_scale = [
        if u_sc.is_finite() && u_sc.abs() > 1e-4 { u_sc } else { 1.0 },
        if v_sc.is_finite() && v_sc.abs() > 1e-4 { v_sc } else { 1.0 },
    ];
    Ok(ShaderProp {
        tex_set,
        uv_offset: [u_off, v_off],
        uv_scale,
        double_sided: (flags2 & 0x10) != 0,
        is_tree_anim: (flags1 & 0x2000_0000) != 0 || (flags2 & 0x0400_0000) != 0,
        is_effect: false,
        is_water: false,
    })
}

fn parse_texture_set(block: &[u8]) -> Result<(Option<String>, Option<String>)> {
    let mut c = Cursor::new(block);
    let n = c.u32()? as usize;
    let mut diff = None;
    let mut norm = None;
    for i in 0..n.min(16) {
        let s = c.sized_str()?;
        if !s.is_empty() {
            if i == 0 {
                diff = Some(s);
            } else if i == 1 {
                norm = Some(s);
            }
        }
    }
    Ok((diff, norm))
}

fn parse_alpha_prop(block: &[u8]) -> Result<AlphaProp> {
    let mut c = Cursor::new(block);
    let _name_idx = c.i32()?;
    let num_extra = c.u32()? as usize;
    if num_extra > 1024 {
        return Err(anyhow!("bad extra"));
    }
    c.skip(num_extra * 4)?;
    let _controller = c.i32()?;
    let flags = c.u16()?;
    let threshold = c.u8()? as f32 / 255.0;
    Ok(AlphaProp {
        alpha_blend: (flags & 1) != 0,
        alpha_test: (flags & (1 << 9)) != 0,
        threshold,
    })
}

/// Diagnostic helper to print NIF version and block types.
pub fn debug_dump_types(data: &[u8]) {
    let Some(nl) = data.iter().position(|&b| b == b'\n') else { return };
    let mut c = Cursor::new(&data[nl + 1..]);
    let Ok(ver) = c.u32() else { return };
    let _ = c.u8();
    let Ok(user_ver) = c.u32() else { return };
    let Ok(num_blocks) = c.u32() else { return };
    let bs_ver = if user_ver >= 12 { c.u32().unwrap_or(0) } else { 0 };
    let _ = c.short_str();
    let _ = c.short_str();
    let _ = c.short_str();
    let num_types = c.u16().unwrap_or(0) as usize;
    let mut types = Vec::new();
    for _ in 0..num_types {
        if let Ok(s) = c.sized_str() {
            types.push(s);
        }
    }
    println!("  NIF ver=0x{ver:08x} user={user_ver} bs_ver={bs_ver} blocks={num_blocks} types={types:?}");
}

/// Parse a Skyrim SE `.nif` binary into world-ready submeshes (still in Skyrim Z-up units).
pub fn parse_nif(data: &[u8]) -> Result<NifModel> {
    let nl = data
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| anyhow!("missing NIF header newline"))?;
    let mut c = Cursor::new(&data[nl + 1..]);
    let _version = c.u32()?;
    let _endian = c.u8()?;
    let user_ver = c.u32()?;
    let num_blocks = c.u32()? as usize;
    let bs_ver = if user_ver >= 12 { c.u32()? } else { 0 };
    if bs_ver < 100 {
        // Non-SSE NIF (e.g. old NiTriShape); skip cleanly
        return Ok(NifModel { submeshes: Vec::new() });
    }
    let _author = c.short_str()?;
    let _script1 = c.short_str()?;
    let _script2 = c.short_str()?;

    let num_types = c.u16()? as usize;
    let mut type_names = Vec::with_capacity(num_types);
    for _ in 0..num_types {
        type_names.push(c.sized_str()?);
    }
    let mut block_type_idx = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        block_type_idx.push(c.u16()? as usize);
    }
    let mut block_sizes = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        block_sizes.push(c.u32()? as usize);
    }
    let num_strings = c.u32()? as usize;
    let _max_str_len = c.u32()?;
    let mut strings = Vec::with_capacity(num_strings);
    for _ in 0..num_strings {
        strings.push(c.sized_str()?);
    }
    let num_groups = c.u32()? as usize;
    c.skip(num_groups * 4)?;

    // Slice out each block
    let mut block_slices: Vec<&[u8]> = Vec::with_capacity(num_blocks);
    for &sz in &block_sizes {
        if c.o + sz > c.b.len() {
            return Err(anyhow!("truncated NIF block"));
        }
        block_slices.push(&c.b[c.o..c.o + sz]);
        c.o += sz;
    }

    let mut nodes: Vec<Option<NodeInfo>> = (0..num_blocks).map(|_| None).collect();
    let mut shapes: Vec<Option<ShapeInfo>> = (0..num_blocks).map(|_| None).collect();
    let mut skinned_refs: Vec<Option<SkinnedShapeRef>> = (0..num_blocks).map(|_| None).collect();
    let mut skin_inst_part: Vec<i32> = vec![-1; num_blocks];
    let mut skin_parts: Vec<Option<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>)>> = (0..num_blocks).map(|_| None).collect();
    let mut tri_shapes: Vec<Option<(i32, u32, Affine3A, i32, i32, i32)>> = (0..num_blocks).map(|_| None).collect();
    let mut tri_data: Vec<Option<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>)>> = (0..num_blocks).map(|_| None).collect();
    let mut shaders: Vec<Option<ShaderProp>> = (0..num_blocks).map(|_| None).collect();
    let mut tex_sets: Vec<Option<(Option<String>, Option<String>)>> = (0..num_blocks).map(|_| None).collect();
    let mut alphas: Vec<Option<AlphaProp>> = (0..num_blocks).map(|_| None).collect();

    for i in 0..num_blocks {
        let tname = type_names
            .get(block_type_idx[i])
            .map(String::as_str)
            .unwrap_or("");
        let blk = block_slices[i];
        match tname {
            "NiNode" | "BSFadeNode" | "BSMultiBoundNode" | "BSOrderedNode" | "NiBillboardNode" | "BSLeafAnimNode" | "BSTreeNode" | "BSValueNode" | "NiSwitchNode" => {
                let mut bc = Cursor::new(blk);
                if let Ok((name_idx, flags, xform)) = read_av_object(&mut bc) {
                    if let Ok(nc) = bc.u32() {
                        let limit = (nc as usize).min(256);
                        let mut children = Vec::with_capacity(limit);
                        for _ in 0..limit {
                            if let Ok(ch) = bc.i32() {
                                children.push(ch);
                            }
                        }
                        nodes[i] = Some(NodeInfo {
                            name_idx,
                            flags,
                            xform,
                            children,
                        });
                    }
                }
            }
            "BSTriShape" | "BSSubIndexTriShape" | "BSLODTriShape" => {
                if let Ok((sh, sk)) = parse_bs_trishape(blk, false) {
                    if sh.is_some() {
                        shapes[i] = sh;
                    } else if sk.is_some() {
                        skinned_refs[i] = sk;
                    }
                }
            }
            "BSDynamicTriShape" => {
                if let Ok((sh, sk)) = parse_bs_trishape(blk, true) {
                    if sh.is_some() {
                        shapes[i] = sh;
                    } else if sk.is_some() {
                        skinned_refs[i] = sk;
                    }
                }
            }
            "NiSkinInstance" | "BSDismemberSkinInstance" => {
                let mut bc = Cursor::new(blk);
                if let (Ok(_data), Ok(part)) = (bc.i32(), bc.i32()) {
                    skin_inst_part[i] = part;
                }
            }
            "NiSkinPartition" => {
                if let Ok(sp) = parse_skin_partition(blk) {
                    skin_parts[i] = Some(sp);
                }
            }
            "NiTriShape" => {
                if let Ok(ts) = parse_ni_trishape(blk) {
                    tri_shapes[i] = Some(ts);
                }
            }
            "NiTriShapeData" => {
                if let Ok(td) = parse_ni_trishape_data(blk) {
                    tri_data[i] = Some(td);
                }
            }
            "BSLightingShaderProperty" => {
                if let Ok(sp) = parse_lighting_shader(blk) {
                    shaders[i] = Some(sp);
                }
            }
            "BSEffectShaderProperty" => {
                shaders[i] = Some(ShaderProp {
                    tex_set: -1,
                    uv_offset: [0.0, 0.0],
                    uv_scale: [1.0, 1.0],
                    double_sided: true,
                    is_tree_anim: false,
                    is_effect: true,
                    is_water: false,
                });
            }
            "BSWaterShaderProperty" => {
                shaders[i] = Some(ShaderProp {
                    tex_set: -1,
                    uv_offset: [0.0, 0.0],
                    uv_scale: [1.0, 1.0],
                    double_sided: true,
                    is_tree_anim: false,
                    is_effect: false,
                    is_water: true,
                });
            }
            "BSShaderTextureSet" => {
                if let Ok(ts) = parse_texture_set(blk) {
                    tex_sets[i] = Some(ts);
                }
            }
            "NiAlphaProperty" => {
                if let Ok(ap) = parse_alpha_prop(blk) {
                    alphas[i] = Some(ap);
                }
            }
            _ => {}
        }
    }

    // Resolve skinned BSTriShape -> ShapeInfo via NiSkinInstance -> NiSkinPartition
    for i in 0..num_blocks {
        if let Some(sk) = skinned_refs[i].take() {
            if let Some(&part_idx) = skin_inst_part.get(sk.skin_idx as usize) {
                if part_idx >= 0 {
                    if let Some((positions, normals, uvs, indices)) = skin_parts.get(part_idx as usize).and_then(|o| o.clone()) {
                        shapes[i] = Some(ShapeInfo {
                            name_idx: sk.name_idx,
                            flags: sk.flags,
                            xform: sk.xform,
                            shader_prop: sk.shader_prop,
                            alpha_prop: sk.alpha_prop,
                            positions,
                            normals,
                            uvs,
                            indices,
                        });
                    }
                }
            }
        }
    }

    // Resolve NiTriShape -> ShapeInfo using its NiTriShapeData block
    for i in 0..num_blocks {
        if let Some((name_idx, flags, xform, data_idx, shader_prop, alpha_prop)) = tri_shapes[i] {
            if data_idx >= 0 {
                if let Some((positions, normals, uvs, indices)) = tri_data.get(data_idx as usize).and_then(|o| o.clone()) {
                    shapes[i] = Some(ShapeInfo {
                        name_idx,
                        flags,
                        xform,
                        shader_prop,
                        alpha_prop,
                        positions,
                        normals,
                        uvs,
                        indices,
                    });
                }
            }
        }
    }

    // Walk scene graph from root block 0 to accumulate node transforms
    let mut submeshes = Vec::new();
    let mut stack: Vec<(usize, Affine3A)> = vec![(0, Affine3A::IDENTITY)];
    let mut visited = vec![false; num_blocks];

    while let Some((idx, parent_xf)) = stack.pop() {
        if idx >= num_blocks || visited[idx] {
            continue;
        }
        visited[idx] = true;

        if let Some(node) = &nodes[idx] {
            // Bit 0 of NiAVObject flags = Hidden
            if (node.flags & 1) != 0 {
                continue;
            }
            if let Some(name) = strings.get(node.name_idx as usize) {
                let nl = name.to_ascii_lowercase();
                if nl.contains("editor") || nl.contains("marker") || nl.contains("collision") || nl.contains("shadow") {
                    continue;
                }
            }
            let cur_xf = parent_xf * node.xform;
            for &ch in &node.children {
                if ch >= 0 {
                    stack.push((ch as usize, cur_xf));
                }
            }
        } else if let Some(sh) = &shapes[idx] {
            if (sh.flags & 1) != 0 {
                continue;
            }
            if let Some(name) = strings.get(sh.name_idx as usize) {
                let nl = name.to_ascii_lowercase();
                if nl.contains("editor") || nl.contains("marker") || nl.contains("collision") || nl.contains("shadow") {
                    continue;
                }
            }
            let sp = if sh.shader_prop >= 0 {
                shaders.get(sh.shader_prop as usize).and_then(|o| o.as_ref())
            } else {
                None
            };
            // Skip additive/glow/smoke BSEffectShaderProperty shapes
            if sp.is_some_and(|s| s.is_effect) {
                continue;
            }
            let (diff_tex, norm_tex) = sp
                .and_then(|s| if s.tex_set >= 0 { tex_sets.get(s.tex_set as usize).and_then(|o| o.as_ref()) } else { None })
                .cloned()
                .unwrap_or((None, None));
            let ap = if sh.alpha_prop >= 0 {
                alphas.get(sh.alpha_prop as usize).and_then(|o| o.as_ref())
            } else {
                None
            };

            let xf = parent_xf * sh.xform;
            let det = xf.matrix3.determinant();
            let mut positions = Vec::with_capacity(sh.positions.len());
            let mut normals = Vec::with_capacity(sh.normals.len());
            for (&p, &n) in sh.positions.iter().zip(&sh.normals) {
                let wp = xf.transform_point3(Vec3::from(p));
                let wn = xf.transform_vector3(Vec3::from(n)).normalize_or_zero();
                positions.push(wp.to_array());
                normals.push(if wn.length_squared() > 0.01 { wn.to_array() } else { [0.0, 0.0, 1.0] });
            }
            let mut indices = sh.indices.clone();
            if det < 0.0 {
                for tri in indices.chunks_exact_mut(3) {
                    tri.swap(1, 2);
                }
            }

            let diff_l = diff_tex.as_deref().unwrap_or("").to_ascii_lowercase();
            let is_leaf = sp.is_some_and(|s| s.is_tree_anim)
                || diff_l.contains("leaf")
                || diff_l.contains("leaves")
                || diff_l.contains("branch")
                || diff_l.contains("foliage")
                || diff_l.contains("pine")
                || diff_l.contains("needle")
                || diff_l.contains("shrub")
                || diff_l.contains("fern")
                || diff_l.contains("bush")
                || diff_l.contains("grass")
                || diff_l.contains("ivy")
                || diff_l.contains("vine");

            let alpha_tested = ap.is_some_and(|a| a.alpha_test || a.alpha_blend) || is_leaf;
            let alpha_threshold = ap.map(|a| a.threshold.max(0.35)).unwrap_or(0.45);

            submeshes.push(NifSubmesh {
                positions,
                normals,
                uvs: sh.uvs.clone(),
                indices,
                diffuse_tex: diff_tex,
                normal_tex: norm_tex,
                uv_scale: sp.map(|s| s.uv_scale).unwrap_or([1.0, 1.0]),
                uv_offset: sp.map(|s| s.uv_offset).unwrap_or([0.0, 0.0]),
                alpha_tested,
                alpha_threshold,
                double_sided: sp.is_some_and(|s| s.double_sided) || alpha_tested,
                is_leaf,
                is_water: sp.is_some_and(|s| s.is_water),
            });
        }
    }

    Ok(NifModel { submeshes })
}
