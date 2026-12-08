//! Pure-Rust CryEngine `.mtl` XML parser for KCD1.

use crate::kcd::pak::norm_path;
use quick_xml::events::Event;
use quick_xml::Reader;

#[derive(Clone, Debug)]
pub struct MtlSubMaterial {
    pub name: String,
    pub shader: String,
    pub diffuse: [f32; 3],
    pub opacity: f32,
    pub alpha_test: f32,
    pub diffuse_tex: Option<String>,
    pub normal_tex: Option<String>,
    pub opacity_tex: Option<String>,
    pub detail_tex: Option<String>,
    pub tile_u: f32,
    pub tile_v: f32,
    pub detail_tile_u: f32,
    pub detail_tile_v: f32,
    pub no_draw: bool,
}

impl Default for MtlSubMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            shader: String::new(),
            diffuse: [1.0, 1.0, 1.0],
            opacity: 1.0,
            alpha_test: 0.0,
            diffuse_tex: None,
            normal_tex: None,
            opacity_tex: None,
            detail_tex: None,
            tile_u: 1.0,
            tile_v: 1.0,
            detail_tile_u: 1.0,
            detail_tile_v: 1.0,
            no_draw: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MtlFile {
    pub submaterials: Vec<MtlSubMaterial>,
}

fn clean_tex_path(raw: &str) -> Option<String> {
    let s = norm_path(raw);
    if s.is_empty() || s.starts_with('$') || s.contains("nearest_cubemap") {
        return None;
    }
    // Replace .tif / .tga / .png / .bmp with .dds (CryEngine compiled textures are always .dds)
    let dds = if let Some(stem) = s
        .strip_suffix(".tif")
        .or_else(|| s.strip_suffix(".tiff"))
        .or_else(|| s.strip_suffix(".tga"))
        .or_else(|| s.strip_suffix(".png"))
        .or_else(|| s.strip_suffix(".bmp"))
    {
        format!("{stem}.dds")
    } else if s.ends_with(".dds") {
        s
    } else {
        format!("{s}.dds")
    };
    Some(dds)
}

fn parse_rgb(s: &str) -> [f32; 3] {
    let mut it = s.split(',').filter_map(|p| p.trim().parse::<f32>().ok());
    let r = it.next().unwrap_or(1.0);
    let g = it.next().unwrap_or(r);
    let b = it.next().unwrap_or(g);
    [r, g, b]
}

pub fn parse_mtl(xml_bytes: &[u8]) -> MtlFile {
    let mut reader = Reader::from_reader(xml_bytes);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();

    let mut root_mat = MtlSubMaterial::default();
    let mut subs: Vec<MtlSubMaterial> = Vec::new();
    let mut in_submaterials = false;
    let mut cur_mat_depth = 0usize; // 1 = root, 2 = submaterial
    let mut cur_tex_map = String::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                let tag = e.name();
                if tag.as_ref().eq_ignore_ascii_case(b"SubMaterials") {
                    in_submaterials = true;
                } else if tag.as_ref().eq_ignore_ascii_case(b"Material") {
                    cur_mat_depth += 1;
                    let mat = parse_mat_attrs(e);
                    if in_submaterials && cur_mat_depth == 2 {
                        subs.push(mat);
                    } else if cur_mat_depth == 1 {
                        root_mat = mat;
                    }
                } else if tag.as_ref().eq_ignore_ascii_case(b"Texture") {
                    let target = if in_submaterials && cur_mat_depth >= 2 {
                        subs.last_mut()
                    } else {
                        Some(&mut root_mat)
                    };
                    cur_tex_map.clear();
                    if let Some(m) = target {
                        apply_texture_attrs(e, m, &mut cur_tex_map);
                    }
                } else if tag.as_ref().eq_ignore_ascii_case(b"TexMod") {
                    let target = if in_submaterials && cur_mat_depth >= 2 {
                        subs.last_mut()
                    } else {
                        Some(&mut root_mat)
                    };
                    if let Some(m) = target {
                        if cur_tex_map.eq_ignore_ascii_case("Diffuse") {
                            apply_texmod_attrs(e, m, false);
                        } else if cur_tex_map.eq_ignore_ascii_case("Detail") {
                            apply_texmod_attrs(e, m, true);
                        }
                    }
                }
            }
            Ok(Event::Empty(ref e)) => {
                let tag = e.name();
                if tag.as_ref().eq_ignore_ascii_case(b"Material") {
                    let mat = parse_mat_attrs(e);
                    if in_submaterials {
                        subs.push(mat);
                    } else {
                        root_mat = mat;
                    }
                } else if tag.as_ref().eq_ignore_ascii_case(b"Texture") {
                    let target = if in_submaterials && cur_mat_depth >= 2 {
                        subs.last_mut()
                    } else {
                        Some(&mut root_mat)
                    };
                    let mut tmp_map = String::new();
                    if let Some(m) = target {
                        apply_texture_attrs(e, m, &mut tmp_map);
                    }
                } else if tag.as_ref().eq_ignore_ascii_case(b"TexMod") {
                    let target = if in_submaterials && cur_mat_depth >= 2 {
                        subs.last_mut()
                    } else {
                        Some(&mut root_mat)
                    };
                    if let Some(m) = target {
                        if cur_tex_map.eq_ignore_ascii_case("Diffuse") {
                            apply_texmod_attrs(e, m, false);
                        } else if cur_tex_map.eq_ignore_ascii_case("Detail") {
                            apply_texmod_attrs(e, m, true);
                        }
                    }
                }
            }
            Ok(Event::End(ref e)) => {
                let tag = e.name();
                if tag.as_ref().eq_ignore_ascii_case(b"SubMaterials") {
                    in_submaterials = false;
                } else if tag.as_ref().eq_ignore_ascii_case(b"Material") {
                    cur_mat_depth = cur_mat_depth.saturating_sub(1);
                } else if tag.as_ref().eq_ignore_ascii_case(b"Texture") {
                    cur_tex_map.clear();
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    if subs.is_empty() {
        subs.push(root_mat);
    }
    MtlFile { submaterials: subs }
}

fn parse_mat_attrs(e: &quick_xml::events::BytesStart<'_>) -> MtlSubMaterial {
    let mut m = MtlSubMaterial::default();
    for attr in e.attributes().flatten() {
        let k = String::from_utf8_lossy(attr.key.as_ref());
        let v = String::from_utf8_lossy(&attr.value);
        if k.eq_ignore_ascii_case("Name") {
            m.name = v.into_owned();
        } else if k.eq_ignore_ascii_case("Shader") {
            m.shader = v.into_owned();
            let sl = m.shader.to_ascii_lowercase();
            if sl == "nodraw"
                || sl.contains("fogvolume")
                || sl.contains("lightbeam")
                || sl == "beam"
                || sl.contains("occlud")
                || sl.contains("particle")
                || sl.contains("volumeobject")
                || sl.contains("distanceclouds")
                || sl == "rain"
            {
                m.no_draw = true;
            }
        } else if k.eq_ignore_ascii_case("Diffuse") {
            m.diffuse = parse_rgb(&v);
        } else if k.eq_ignore_ascii_case("Opacity") {
            m.opacity = v.parse().unwrap_or(1.0);
        } else if k.eq_ignore_ascii_case("AlphaTest") {
            m.alpha_test = v.parse().unwrap_or(0.0);
        } else if k.eq_ignore_ascii_case("MtlFlags") {
            if let Ok(flags) = v.parse::<u32>() {
                // CryEngine MTL_FLAG_NODRAW = 0x0400 (1024), MTL_FLAG_PURE_SURFACE = 0x1000
                if (flags & 0x0400) != 0 {
                    m.no_draw = true;
                }
            }
        }
    }
    let low = m.name.to_ascii_lowercase();
    if low.contains("proxy")
        || low.contains("nodraw")
        || low.contains("occlud")
        || low.contains("collision")
        || low.contains("phys_")
        || low.ends_with("_phys")
        || low.contains("shadowproxy")
        || low.contains("shadow_proxy")
        || low.contains("ai_cover")
        || low.contains("navmesh")
    {
        m.no_draw = true;
    }
    m
}

fn apply_texture_attrs(e: &quick_xml::events::BytesStart<'_>, m: &mut MtlSubMaterial, cur_map: &mut String) {
    let mut map = String::new();
    let mut file = String::new();
    for attr in e.attributes().flatten() {
        let k = String::from_utf8_lossy(attr.key.as_ref());
        let v = String::from_utf8_lossy(&attr.value);
        if k.eq_ignore_ascii_case("Map") {
            map = v.into_owned();
        } else if k.eq_ignore_ascii_case("File") {
            file = v.into_owned();
        }
    }
    *cur_map = map.clone();
    let Some(path) = clean_tex_path(&file) else {
        return;
    };
    if map.eq_ignore_ascii_case("Diffuse") {
        m.diffuse_tex = Some(path);
    } else if map.eq_ignore_ascii_case("Bumpmap") {
        m.normal_tex = Some(path);
    } else if map.eq_ignore_ascii_case("Opacity") {
        m.opacity_tex = Some(path);
    } else if map.eq_ignore_ascii_case("Detail") {
        m.detail_tex = Some(path);
    }
}

fn apply_texmod_attrs(e: &quick_xml::events::BytesStart<'_>, m: &mut MtlSubMaterial, is_detail: bool) {
    for attr in e.attributes().flatten() {
        let k = String::from_utf8_lossy(attr.key.as_ref());
        let v = String::from_utf8_lossy(&attr.value);
        if k.eq_ignore_ascii_case("TileU") {
            let val = v.parse().unwrap_or(1.0);
            if is_detail { m.detail_tile_u = val; } else { m.tile_u = val; }
        } else if k.eq_ignore_ascii_case("TileV") {
            let val = v.parse().unwrap_or(1.0);
            if is_detail { m.detail_tile_v = val; } else { m.tile_v = val; }
        }
    }
}
