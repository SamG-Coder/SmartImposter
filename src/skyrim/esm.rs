//! Pure-Rust Skyrim Special Edition ESM (`TES4`) parser for the `Tamriel` worldspace (`0x0000003C`).
//! Extracts `TXST`, `LTEX`, `TREE`, `STAT`/`MSTT`/`ACTI`/`DOOR`/`FURN`/`CONT`/`FLOR`/`GRAS`,
//! and all `Tamriel` exterior `LAND` heightmaps/vertex-colors/texture-layers + `REFR` placements.

use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

pub const TAMRIEL_FORM_ID: u32 = 0x0000_003C;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseKind {
    Tree,
    Flora,
    Grass,
    Static,
}

#[derive(Clone, Debug)]
pub struct BaseObject {
    pub kind: BaseKind,
    pub edid: String,
    pub model: String,
}

#[derive(Clone, Debug)]
pub struct TextureSet {
    pub diffuse: Option<String>,
    pub normal: Option<String>,
}

#[derive(Clone, Debug)]
pub struct LandCell {
    pub cx: i32,
    pub cy: i32,
    /// 33x33 heights in Skyrim units (row-major: `y * 33 + x`, y=0 is south, x=0 is west).
    pub heights: Vec<f32>,
    /// Optional 33x33 RGB vertex colors (`33 * 33 * 3` bytes).
    pub vclr: Vec<u8>,
    /// Dominant `LTEX` form ID per vertex (`33 * 33`, 0 if none).
    pub ltex: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct RefrPlacement {
    pub base_id: u32,
    pub pos: [f32; 3],
    pub rot: [f32; 3],
    pub scale: f32,
}

pub struct SkyrimWorld {
    pub txst: HashMap<u32, TextureSet>,
    pub ltex_to_txst: HashMap<u32, u32>,
    pub base_objects: HashMap<u32, BaseObject>,
    pub lands: Vec<LandCell>,
    pub refrs: Vec<RefrPlacement>,
    pub water_height: f32,
    pub min_cx: i32,
    pub max_cx: i32,
    pub min_cy: i32,
    pub max_cy: i32,
}

fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_i32(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_f32(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn cstr(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn decompress_record(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 4 {
        return Err(anyhow!("truncated compressed ESM record"));
    }
    let expected = rd_u32(data, 0) as usize;
    let mut dec = flate2::read::ZlibDecoder::new(&data[4..]);
    let mut out = Vec::with_capacity(expected);
    dec.read_to_end(&mut out)?;
    Ok(out)
}

fn iter_subrecords<'a, F: FnMut(&[u8; 4], &'a [u8])>(data: &'a [u8], mut f: F) {
    let mut o = 0usize;
    let mut next_size_override: Option<usize> = None;
    while o + 6 <= data.len() {
        let tag: [u8; 4] = data[o..o + 4].try_into().unwrap();
        let raw_sz = rd_u16(data, o + 4) as usize;
        o += 6;
        let sz = next_size_override.take().unwrap_or(raw_sz);
        if o + sz > data.len() {
            break;
        }
        let payload = &data[o..o + sz];
        o += sz;
        if &tag == b"XXXX" && payload.len() >= 4 {
            next_size_override = Some(rd_u32(payload, 0) as usize);
            continue;
        }
        f(&tag, payload);
    }
}

fn parse_land(data: &[u8], cx: i32, cy: i32) -> Option<LandCell> {
    let mut heights: Option<Vec<f32>> = None;
    let mut vclr: Vec<u8> = Vec::new();
    let mut ltex = vec![0u32; 33 * 33];
    let mut ltex_weight = vec![0.0f32; 33 * 33];
    let mut cur_atxt: Option<(u32, u8)> = None;

    iter_subrecords(data, |tag, p| match tag {
        b"VHGT" if p.len() >= 4 + 33 * 33 => {
            let mut h = vec![0.0f32; 33 * 33];
            let mut row_off = rd_f32(p, 0);
            let grid = &p[4..4 + 33 * 33];
            for y in 0..33 {
                row_off += grid[y * 33] as i8 as f32;
                let mut col_off = row_off;
                h[y * 33] = col_off * 8.0;
                for x in 1..33 {
                    col_off += grid[y * 33 + x] as i8 as f32;
                    h[y * 33 + x] = col_off * 8.0;
                }
            }
            heights = Some(h);
        }
        b"VCLR" if p.len() >= 33 * 33 * 3 => {
            vclr = p[..33 * 33 * 3].to_vec();
        }
        b"BTXT" if p.len() >= 8 => {
            let form_id = rd_u32(p, 0);
            let quad = p[4];
            let qx0 = if (quad & 1) != 0 { 16 } else { 0 };
            let qy0 = if (quad & 2) != 0 { 16 } else { 0 };
            for ly in 0..17 {
                for lx in 0..17 {
                    let idx = (qy0 + ly) * 33 + (qx0 + lx);
                    if ltex[idx] == 0 {
                        ltex[idx] = form_id;
                        ltex_weight[idx] = 0.01;
                    }
                }
            }
        }
        b"ATXT" if p.len() >= 8 => {
            let form_id = rd_u32(p, 0);
            let quad = p[4];
            cur_atxt = Some((form_id, quad));
        }
        b"VTXT" => {
            if let Some((form_id, quad)) = cur_atxt {
                let qx0 = if (quad & 1) != 0 { 16 } else { 0 };
                let qy0 = if (quad & 2) != 0 { 16 } else { 0 };
                let mut k = 0usize;
                while k + 8 <= p.len() {
                    let pos = rd_u16(p, k) as usize;
                    let opacity = rd_f32(p, k + 4);
                    if pos < 17 * 17 {
                        let lx = pos % 17;
                        let ly = pos / 17;
                        let idx = (qy0 + ly) * 33 + (qx0 + lx);
                        if opacity >= ltex_weight[idx] && opacity > 0.25 {
                            ltex[idx] = form_id;
                            ltex_weight[idx] = opacity;
                        }
                    }
                    k += 8;
                }
            }
        }
        _ => {}
    });

    Some(LandCell {
        cx,
        cy,
        heights: heights?,
        vclr,
        ltex,
    })
}

fn parse_refr(data: &[u8]) -> Option<RefrPlacement> {
    let mut base_id = 0u32;
    let mut scale = 1.0f32;
    let mut pos_rot: Option<[f32; 6]> = None;
    iter_subrecords(data, |tag, p| match tag {
        b"NAME" if p.len() >= 4 => base_id = rd_u32(p, 0),
        b"XSCL" if p.len() >= 4 => scale = rd_f32(p, 0),
        b"DATA" if p.len() >= 24 => {
            pos_rot = Some([
                rd_f32(p, 0),
                rd_f32(p, 4),
                rd_f32(p, 8),
                rd_f32(p, 12),
                rd_f32(p, 16),
                rd_f32(p, 20),
            ]);
        }
        _ => {}
    });
    let pr = pos_rot?;
    if base_id == 0 || !scale.is_finite() || scale <= 0.01 {
        return None;
    }
    Some(RefrPlacement {
        base_id,
        pos: [pr[0], pr[1], pr[2]],
        rot: [pr[3], pr[4], pr[5]],
        scale,
    })
}

fn parse_tamriel_group(buf: &[u8], world: &mut SkyrimWorld, cur_cell: &mut Option<(i32, i32)>, load_land: bool) {
    let mut o = 0usize;
    while o + 24 <= buf.len() {
        let tag: [u8; 4] = buf[o..o + 4].try_into().unwrap();
        let size = rd_u32(buf, o + 4) as usize;
        if &tag == b"GRUP" {
            let end = (o + size).min(buf.len());
            if end > o + 24 {
                parse_tamriel_group(&buf[o + 24..end], world, cur_cell, load_land);
            }
            o = end;
            continue;
        }
        let flags = rd_u32(buf, o + 8);
        let rec_end = (o + 24 + size).min(buf.len());
        let raw_payload = &buf[o + 24..rec_end];
        o = rec_end;

        // Skip Deleted (0x20) or Initially Disabled (0x800)
        if (flags & 0x0000_0820) != 0 {
            continue;
        }

        match &tag {
            b"CELL" => {
                let decomp;
                let payload = if (flags & 0x0004_0000) != 0 {
                    match decompress_record(raw_payload) {
                        Ok(d) => {
                            decomp = d;
                            decomp.as_slice()
                        }
                        Err(_) => continue,
                    }
                } else {
                    raw_payload
                };
                let mut cell_xy = None;
                iter_subrecords(payload, |st, p| {
                    if st == b"XCLC" && p.len() >= 8 {
                        cell_xy = Some((rd_i32(p, 0), rd_i32(p, 4)));
                    }
                });
                *cur_cell = cell_xy;
            }
            b"LAND" if load_land => {
                let Some((cx, cy)) = *cur_cell else { continue };
                let decomp;
                let payload = if (flags & 0x0004_0000) != 0 {
                    match decompress_record(raw_payload) {
                        Ok(d) => {
                            decomp = d;
                            decomp.as_slice()
                        }
                        Err(_) => continue,
                    }
                } else {
                    raw_payload
                };
                if let Some(land) = parse_land(payload, cx, cy) {
                    world.min_cx = world.min_cx.min(cx);
                    world.max_cx = world.max_cx.max(cx);
                    world.min_cy = world.min_cy.min(cy);
                    world.max_cy = world.max_cy.max(cy);
                    world.lands.push(land);
                }
            }
            b"REFR" => {
                let decomp;
                let payload = if (flags & 0x0004_0000) != 0 {
                    match decompress_record(raw_payload) {
                        Ok(d) => {
                            decomp = d;
                            decomp.as_slice()
                        }
                        Err(_) => continue,
                    }
                } else {
                    raw_payload
                };
                if let Some(refr) = parse_refr(payload) {
                    world.refrs.push(refr);
                }
            }
            _ => {}
        }
    }
}

/// Load `Skyrim.esm` and extract `Tamriel` (`0x0000003C`).
pub fn load_skyrim_esm(skyrim_root: &Path) -> Result<SkyrimWorld> {
    let esm_path = skyrim_root.join("Data").join("Skyrim.esm");
    if !esm_path.exists() {
        return Err(anyhow!("Skyrim.esm not found at {}", esm_path.display()));
    }
    let data = std::fs::read(&esm_path)?;

    let mut world = SkyrimWorld {
        txst: HashMap::new(),
        ltex_to_txst: HashMap::new(),
        base_objects: HashMap::new(),
        lands: Vec::with_capacity(12_000),
        refrs: Vec::with_capacity(300_000),
        water_height: -14000.0,
        min_cx: i32::MAX,
        max_cx: i32::MIN,
        min_cy: i32::MAX,
        max_cy: i32::MIN,
    };

    // Skip TES4 file header record
    if data.len() < 24 || &data[0..4] != b"TES4" {
        return Err(anyhow!("invalid Skyrim.esm header"));
    }
    let mut o = 24 + rd_u32(&data, 4) as usize;

    while o + 24 <= data.len() {
        let tag: [u8; 4] = data[o..o + 4].try_into().unwrap();
        let size = rd_u32(&data, o + 4) as usize;
        if &tag != b"GRUP" {
            o = (o + 24 + size).min(data.len());
            continue;
        }
        let label: [u8; 4] = data[o + 8..o + 12].try_into().unwrap();
        let end = (o + size).min(data.len());
        let body = &data[o + 24..end];
        o = end;

        match &label {
            b"TXST" => {
                parse_simple_group(body, |form_id, payload| {
                    let mut diffuse = None;
                    let mut normal = None;
                    iter_subrecords(payload, |st, p| match st {
                        b"TX00" => diffuse = Some(cstr(p)),
                        b"TX01" => normal = Some(cstr(p)),
                        _ => {}
                    });
                    world.txst.insert(form_id, TextureSet { diffuse, normal });
                });
            }
            b"LTEX" => {
                parse_simple_group(body, |form_id, payload| {
                    iter_subrecords(payload, |st, p| {
                        if st == b"TNAM" && p.len() >= 4 {
                            world.ltex_to_txst.insert(form_id, rd_u32(p, 0));
                        }
                    });
                });
            }
            b"TREE" | b"STAT" | b"MSTT" | b"ACTI" | b"DOOR" | b"FURN" | b"CONT" | b"FLOR" | b"GRAS" => {
                let kind = match &label {
                    b"TREE" => BaseKind::Tree,
                    b"FLOR" => BaseKind::Flora,
                    b"GRAS" => BaseKind::Grass,
                    _ => BaseKind::Static,
                };
                parse_simple_group(body, |form_id, payload| {
                    let mut edid = String::new();
                    let mut model = String::new();
                    iter_subrecords(payload, |st, p| match st {
                        b"EDID" => edid = cstr(p),
                        b"MODL" => model = cstr(p),
                        _ => {}
                    });
                    if !model.is_empty() {
                        world.base_objects.insert(form_id, BaseObject { kind, edid, model });
                    }
                });
            }
            b"WRLD" => {
                // Load Tamriel (0x0000003C) PLUS the 5 major walled city worldspaces (which share Tamriel's exact world coordinates!)
                let mut wo = 0usize;
                let mut cur_wrld_mode: u8 = 0; // 0 = skip, 1 = Tamriel (LAND+REFR), 2 = Walled city (REFR only)
                while wo + 24 <= body.len() {
                    let wtag: [u8; 4] = body[wo..wo + 4].try_into().unwrap();
                    let wsize = rd_u32(body, wo + 4) as usize;
                    if &wtag == b"WRLD" {
                        let wflags = rd_u32(body, wo + 8);
                        let wfid = rd_u32(body, wo + 12);
                        let wend = (wo + 24 + wsize).min(body.len());
                        let raw = &body[wo + 24..wend];
                        let decomp;
                        let payload = if (wflags & 0x0004_0000) != 0 {
                            decomp = decompress_record(raw).unwrap_or_default();
                            decomp.as_slice()
                        } else {
                            raw
                        };
                        let mut edid = String::new();
                        iter_subrecords(payload, |st, p| match st {
                            b"EDID" => edid = cstr(p),
                            b"DNAM" if wfid == TAMRIEL_FORM_ID && p.len() >= 8 => {
                                world.water_height = rd_f32(p, 4);
                            }
                            _ => {}
                        });
                        if wfid == TAMRIEL_FORM_ID {
                            cur_wrld_mode = 1;
                        } else if matches!(
                            edid.as_str(),
                            "WhiterunWorld" | "SolitudeWorld" | "WindhelmWorld" | "MarkarthWorld" | "RiftenWorld"
                        ) {
                            cur_wrld_mode = 2;
                        } else {
                            cur_wrld_mode = 0;
                        }
                        wo = wend;
                    } else if &wtag == b"GRUP" {
                        let wend = (wo + wsize).min(body.len());
                        if cur_wrld_mode == 1 {
                            let mut cur_cell = None;
                            parse_tamriel_group(&body[wo + 24..wend], &mut world, &mut cur_cell, true);
                        } else if cur_wrld_mode == 2 {
                            let mut cur_cell = None;
                            parse_tamriel_group(&body[wo + 24..wend], &mut world, &mut cur_cell, false);
                        }
                        cur_wrld_mode = 0;
                        wo = wend;
                    } else {
                        wo = (wo + 24 + wsize).min(body.len());
                    }
                }
            }
            _ => {}
        }
    }

    Ok(world)
}

fn parse_simple_group<F: FnMut(u32, &[u8])>(body: &[u8], mut f: F) {
    let mut o = 0usize;
    while o + 24 <= body.len() {
        let tag: [u8; 4] = body[o..o + 4].try_into().unwrap();
        let size = rd_u32(body, o + 4) as usize;
        if &tag == b"GRUP" {
            o = (o + size).min(body.len());
            continue;
        }
        let flags = rd_u32(body, o + 8);
        let form_id = rd_u32(body, o + 12);
        let end = (o + 24 + size).min(body.len());
        let raw = &body[o + 24..end];
        o = end;
        if (flags & 0x0000_0020) != 0 {
            continue;
        }
        if (flags & 0x0004_0000) != 0 {
            if let Ok(decomp) = decompress_record(raw) {
                f(form_id, &decomp);
            }
        } else {
            f(form_id, raw);
        }
    }
}
