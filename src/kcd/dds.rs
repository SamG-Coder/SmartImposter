//! CryEngine split `.dds` (`.dds` + `.dds.1..N` + optional `.dds.a` / `.dds.1a..Na`) reassembler
//! and direct Vulkan BCn texture loader.

use crate::kcd::pak::PakVfs;
use anyhow::{bail, Result};
use ash::vk;

#[derive(Clone, Debug)]
pub struct DdsTexture {
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    /// Mip levels from largest (after `max_dim` cap) down to smallest, raw GPU bytes.
    pub mips: Vec<(u32, u32, Vec<u8>)>,
}

#[inline]
fn u32_le(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

#[derive(Clone, Copy)]
struct FormatInfo {
    vk_srgb: vk::Format,
    vk_linear: vk::Format,
    block_bytes: u32, // 0 = uncompressed
    bpp: u32,         // bytes per pixel if uncompressed
}

fn parse_format(header: &[u8]) -> Result<(FormatInfo, usize)> {
    let pf_flags = u32_le(header, 80);
    let fourcc = &header[84..88];
    if (pf_flags & 0x4) != 0 {
        // DDPF_FOURCC
        match fourcc {
            b"DXT1" => Ok((
                FormatInfo {
                    vk_srgb: vk::Format::BC1_RGBA_SRGB_BLOCK,
                    vk_linear: vk::Format::BC1_RGBA_UNORM_BLOCK,
                    block_bytes: 8,
                    bpp: 0,
                },
                128,
            )),
            b"DXT3" => Ok((
                FormatInfo {
                    vk_srgb: vk::Format::BC2_SRGB_BLOCK,
                    vk_linear: vk::Format::BC2_UNORM_BLOCK,
                    block_bytes: 16,
                    bpp: 0,
                },
                128,
            )),
            b"DXT5" => Ok((
                FormatInfo {
                    vk_srgb: vk::Format::BC3_SRGB_BLOCK,
                    vk_linear: vk::Format::BC3_UNORM_BLOCK,
                    block_bytes: 16,
                    bpp: 0,
                },
                128,
            )),
            b"ATI1" | b"BC4U" => Ok((
                FormatInfo {
                    vk_srgb: vk::Format::BC4_UNORM_BLOCK,
                    vk_linear: vk::Format::BC4_UNORM_BLOCK,
                    block_bytes: 8,
                    bpp: 0,
                },
                128,
            )),
            b"ATI2" | b"BC5U" | b"3DC " => Ok((
                FormatInfo {
                    vk_srgb: vk::Format::BC5_UNORM_BLOCK,
                    vk_linear: vk::Format::BC5_UNORM_BLOCK,
                    block_bytes: 16,
                    bpp: 0,
                },
                128,
            )),
            b"BC5S" => Ok((
                FormatInfo {
                    vk_srgb: vk::Format::BC5_SNORM_BLOCK,
                    vk_linear: vk::Format::BC5_SNORM_BLOCK,
                    block_bytes: 16,
                    bpp: 0,
                },
                128,
            )),
            b"DX10" => {
                if header.len() < 148 {
                    bail!("DX10 DDS header truncated");
                }
                let dxgi = u32_le(header, 128);
                let fi = match dxgi {
                    70 | 71 | 72 => FormatInfo {
                        vk_srgb: vk::Format::BC1_RGBA_SRGB_BLOCK,
                        vk_linear: vk::Format::BC1_RGBA_UNORM_BLOCK,
                        block_bytes: 8,
                        bpp: 0,
                    },
                    73 | 74 | 75 => FormatInfo {
                        vk_srgb: vk::Format::BC2_SRGB_BLOCK,
                        vk_linear: vk::Format::BC2_UNORM_BLOCK,
                        block_bytes: 16,
                        bpp: 0,
                    },
                    76 | 77 | 78 => FormatInfo {
                        vk_srgb: vk::Format::BC3_SRGB_BLOCK,
                        vk_linear: vk::Format::BC3_UNORM_BLOCK,
                        block_bytes: 16,
                        bpp: 0,
                    },
                    79 | 80 | 81 => FormatInfo {
                        vk_srgb: vk::Format::BC4_UNORM_BLOCK,
                        vk_linear: vk::Format::BC4_UNORM_BLOCK,
                        block_bytes: 8,
                        bpp: 0,
                    },
                    82 | 83 => FormatInfo {
                        vk_srgb: vk::Format::BC5_UNORM_BLOCK,
                        vk_linear: vk::Format::BC5_UNORM_BLOCK,
                        block_bytes: 16,
                        bpp: 0,
                    },
                    84 => FormatInfo {
                        vk_srgb: vk::Format::BC5_SNORM_BLOCK,
                        vk_linear: vk::Format::BC5_SNORM_BLOCK,
                        block_bytes: 16,
                        bpp: 0,
                    },
                    97 | 98 | 99 => FormatInfo {
                        vk_srgb: vk::Format::BC7_SRGB_BLOCK,
                        vk_linear: vk::Format::BC7_UNORM_BLOCK,
                        block_bytes: 16,
                        bpp: 0,
                    },
                    28 | 29 => FormatInfo {
                        vk_srgb: vk::Format::R8G8B8A8_SRGB,
                        vk_linear: vk::Format::R8G8B8A8_UNORM,
                        block_bytes: 0,
                        bpp: 4,
                    },
                    87 | 91 => FormatInfo {
                        vk_srgb: vk::Format::B8G8R8A8_SRGB,
                        vk_linear: vk::Format::B8G8R8A8_UNORM,
                        block_bytes: 0,
                        bpp: 4,
                    },
                    _ => bail!("unsupported DXGI format {dxgi}"),
                };
                Ok((fi, 148))
            }
            other => bail!("unsupported DDS FourCC {:?}", String::from_utf8_lossy(other)),
        }
    } else {
        let rgb_bits = u32_le(header, 88);
        if rgb_bits == 32 {
            let r_mask = u32_le(header, 92);
            let is_bgra = r_mask == 0x00FF_0000;
            Ok((
                FormatInfo {
                    vk_srgb: if is_bgra { vk::Format::B8G8R8A8_SRGB } else { vk::Format::R8G8B8A8_SRGB },
                    vk_linear: if is_bgra { vk::Format::B8G8R8A8_UNORM } else { vk::Format::R8G8B8A8_UNORM },
                    block_bytes: 0,
                    bpp: 4,
                },
                128,
            ))
        } else if rgb_bits == 8 {
            Ok((
                FormatInfo {
                    vk_srgb: vk::Format::R8_UNORM,
                    vk_linear: vk::Format::R8_UNORM,
                    block_bytes: 0,
                    bpp: 1,
                },
                128,
            ))
        } else {
            bail!("unsupported uncompressed DDS bit depth {rgb_bits}");
        }
    }
}

fn mip_byte_size(w: u32, h: u32, fi: FormatInfo) -> usize {
    if fi.block_bytes > 0 {
        let bx = w.div_ceil(4) as usize;
        let by = h.div_ceil(4) as usize;
        bx * by * fi.block_bytes as usize
    } else {
        w as usize * h as usize * fi.bpp as usize
    }
}

/// Load a KCD1 DDS texture (automatically reassembling CryEngine split mips `.dds.1..N`).
/// `max_dim` caps the largest mip loaded (e.g. 512 or 1024) by simply skipping larger split mips!
pub fn load_dds(vfs: &PakVfs, path: &str, srgb: bool, max_dim: u32) -> Result<DdsTexture> {
    let raw = vfs.read_asset(path)?;
    load_dds_with_split(vfs, path, &raw, "", srgb, max_dim)
}

/// Load a KCD1 split-alpha `.dds.a` texture (e.g. `_ddna` gloss or separate alpha).
pub fn load_dds_alpha(vfs: &PakVfs, base_path: &str, max_dim: u32) -> Result<DdsTexture> {
    let alpha_path = format!("{base_path}.a");
    let mut raw = vfs.read_asset(&alpha_path)?;
    if !raw.starts_with(b"DDS ") {
        let mut fixed = Vec::with_capacity(raw.len() + 4);
        fixed.extend_from_slice(b"DDS ");
        fixed.extend_from_slice(&raw);
        raw = fixed;
    }
    load_dds_with_split(vfs, base_path, &raw, "a", false, max_dim)
}

fn load_dds_with_split(
    vfs: &PakVfs,
    base_path: &str,
    raw: &[u8],
    suffix: &str,
    srgb: bool,
    max_dim: u32,
) -> Result<DdsTexture> {
    if raw.len() < 128 || &raw[0..4] != b"DDS " {
        bail!("not a DDS file: {base_path}");
    }
    let height = u32_le(raw, 12);
    let width = u32_le(raw, 16);
    let mip_count = u32_le(raw, 28).max(1);
    let (fi, header_len) = parse_format(raw)?;
    if raw.len() < header_len {
        bail!("DDS header truncated: {base_path}");
    }

    // Strip optional CryEngine trailer `CExtCEnd` (8 bytes) or `CExt...CEnd`
    let mut body_end = raw.len();
    if body_end >= header_len + 8 && &raw[body_end - 4..body_end] == b"CEnd" {
        if let Some(pos) = raw[header_len..body_end].windows(4).rposition(|w| w == b"CExt") {
            body_end = header_len + pos;
        }
    }
    let resident = &raw[header_len..body_end];

    // Compute expected mip dimensions and sizes
    let mut dims = Vec::with_capacity(mip_count as usize);
    let mut sizes = Vec::with_capacity(mip_count as usize);
    let (mut mw, mut mh) = (width, height);
    for _ in 0..mip_count {
        dims.push((mw, mh));
        sizes.push(mip_byte_size(mw, mh, fi));
        mw = (mw / 2).max(1);
        mh = (mh / 2).max(1);
    }

    // Find split index: how many top mips are external (`.1` .. `.{split}`)
    let mut split = 0usize;
    let mut found_split = false;
    for i in 0..sizes.len() {
        let tail_sum: usize = sizes[i..].iter().sum();
        if tail_sum == resident.len() {
            split = i;
            found_split = true;
            break;
        }
    }
    if !found_split {
        // Fallback: check if resident holds only mip 0 or partial tail
        if resident.len() >= sizes[0] {
            split = 0;
        } else {
            // Find largest tail <= resident.len()
            for i in 0..sizes.len() {
                let tail_sum: usize = sizes[i..].iter().sum();
                if tail_sum <= resident.len() {
                    split = i;
                    break;
                }
            }
        }
    }

    // Collect mips starting from the first level <= max_dim
    let mut mips = Vec::new();
    let mut res_off = 0usize;
    for i in 0..dims.len() {
        let (w, h) = dims[i];
        let sz = sizes[i];
        let want = w <= max_dim && h <= max_dim || i + 1 == dims.len();
        if i < split {
            if want {
                let ext_idx = split - i;
                let mip_path = format!("{base_path}.{ext_idx}{suffix}");
                if let Ok(mut mip_bytes) = vfs.read_asset(&mip_path) {
                    if mip_bytes.len() >= sz {
                        mip_bytes.truncate(sz);
                        mips.push((w, h, mip_bytes));
                    }
                }
            }
        } else {
            if res_off + sz <= resident.len() {
                if want {
                    mips.push((w, h, resident[res_off..res_off + sz].to_vec()));
                }
                res_off += sz;
            }
        }
    }

    if mips.is_empty() {
        bail!("no valid mip levels decoded for {base_path}");
    }
    let (out_w, out_h, _) = mips[0];
    Ok(DdsTexture {
        width: out_w,
        height: out_h,
        format: if srgb { fi.vk_srgb } else { fi.vk_linear },
        mips,
    })
}
