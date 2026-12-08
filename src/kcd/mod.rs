pub mod cgf;
pub mod dds;
pub mod mtl;
pub mod pak;
pub mod scene;
pub mod terrain;

use anyhow::Result;
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

/// Default KCD1 retail installation path (`KCD_DIR` env var, or common Steam library paths).
pub fn default_kcd_dir() -> String {
    if let Ok(v) = std::env::var("KCD_DIR") {
        if !v.is_empty() {
            return v;
        }
    }
    for candidate in [
        "C:/Program Files (x86)/Steam/steamapps/common/KingdomComeDeliverance",
        "D:/SteamLibrary/steamapps/common/KingdomComeDeliverance",
    ] {
        if Path::new(candidate).join("Data/Levels/rataje/level.pak").exists() {
            return candidate.to_string();
        }
    }
    "C:/Program Files (x86)/Steam/steamapps/common/KingdomComeDeliverance".to_string()
}

/// CLI inspection pass (`--kcd-inspect [kcd_root]`) to verify parsing against live KCD1 data.
pub fn inspect(root: &Path) -> Result<()> {
    println!("=== KCD1 Importer Inspection ===");
    println!("Root: {}", root.display());

    let t0 = Instant::now();
    let vfs = pak::PakVfs::open(root, "rataje")?;
    println!(
        "PAK VFS indexed {} archives: {} shared assets, {} level entries ({:.2} s)",
        vfs.pak_count(),
        vfs.asset_count(),
        vfs.level_entry_count(),
        t0.elapsed().as_secs_f32()
    );

    let t1 = Instant::now();
    let level = terrain::load_level(&vfs)?;
    let (mut hmin, mut hmax) = (f32::MAX, f32::MIN);
    for &h in &level.heights {
        if h.is_finite() {
            hmin = hmin.min(h);
            hmax = hmax.max(h);
        }
    }
    println!(
        "terrain.dat v28 loaded in {:.2} s: grid={}x{}, height=[{:.1}..{:.1}] m, {} surface types, {} layers",
        t1.elapsed().as_secs_f32(),
        level.grid_size,
        level.grid_size,
        hmin,
        hmax,
        level.surface_types.len(),
        level.layers.len()
    );
    println!(
        "Tables: {} veg groups, {} meshes, {} materials",
        level.veg_paths.len(),
        level.mesh_paths.len(),
        level.material_paths.len()
    );
    println!("Octree raw record counts: {:?}", level.octree_counts);
    println!(
        "Initial-world kept: {} vegetation, {} brushes, {} roads, {} water volumes",
        level.vegetation.len(),
        level.brushes.len(),
        level.roads.len(),
        level.waters.len()
    );

    // Check unique used vegetation groups and brush meshes
    let used_veg: HashSet<u16> = level.vegetation.iter().map(|v| v.group_idx).collect();
    let used_brushes: HashSet<u16> = level.brushes.iter().map(|b| b.mesh_idx).collect();
    println!(
        "Unique used: {} vegetation CGFs, {} brush CGFs",
        used_veg.len(),
        used_brushes.len()
    );

    // Test parsing all used vegetation CGFs
    let mut veg_ok = 0usize;
    let mut veg_tris = 0usize;
    let mut veg_mtls = HashSet::new();
    for &gi in &used_veg {
        let p = &level.veg_paths[gi as usize];
        if let Ok(bytes) = vfs.read_asset(p) {
            if let Ok(model) = cgf::parse_cgf(&bytes, p) {
                if !model.submeshes.is_empty() {
                    veg_ok += 1;
                    veg_tris += model.submeshes.iter().map(|s| s.indices.len() / 3).sum::<usize>();
                    if let Some(m) = model.mtl_name {
                        veg_mtls.insert(m);
                    }
                }
            }
        }
    }
    println!(
        "Vegetation CGF parse: {veg_ok}/{} succeeded ({veg_tris} unique tris, {} MTLs)",
        used_veg.len(),
        veg_mtls.len()
    );

    // Sample parse 100 brush CGFs + check MTL & DDS loading
    let mut br_ok = 0usize;
    let mut br_tested = 0usize;
    let mut sample_dds = HashSet::new();
    for &mi in used_brushes.iter().take(100) {
        br_tested += 1;
        let p = &level.mesh_paths[mi as usize];
        if let Ok(bytes) = vfs.read_asset(p) {
            if let Ok(model) = cgf::parse_cgf(&bytes, p) {
                if !model.submeshes.is_empty() {
                    br_ok += 1;
                    if let Some(mp) = model.mtl_name {
                        if let Ok(mb) = vfs.read_asset(&mp) {
                            let mf = mtl::parse_mtl(&mb);
                            for sm in mf.submaterials {
                                if let Some(dt) = sm.diffuse_tex {
                                    sample_dds.insert(dt);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!("Sample brush CGF parse: {br_ok}/{br_tested} succeeded");

    // Test loading 50 sample DDS textures (with split mip reassembly)
    let mut dds_ok = 0usize;
    let mut dds_tested = 0usize;
    for dp in sample_dds.iter().take(50) {
        dds_tested += 1;
        if dds::load_dds(&vfs, dp, true, 512).is_ok() {
            dds_ok += 1;
        }
    }
    println!("Sample split-DDS load: {dds_ok}/{dds_tested} succeeded");

    // Inspect cover.ctc header
    if let Ok(ctc) = vfs.read_level("terrain/cover.ctc") {
        let sig = String::from_utf8_lossy(&ctc[0..4]);
        let ftype = ctc[4];
        let ver = u16::from_le_bytes([ctc[6], ctc[7]]);
        let layers = u16::from_le_bytes([ctc[8], ctc[9]]);
        println!(
            "cover.ctc: {} bytes, sig={sig:?}, file_type=0x{ftype:02x}, ver={ver}, layers={layers}",
            ctc.len()
        );
        for l in 0..layers as usize {
            let o = 16 + l * 12;
            let px = u16::from_le_bytes([ctc[o], ctc[o + 1]]);
            let fmt = u32::from_le_bytes(ctc[o + 4..o + 8].try_into().unwrap());
            let sz = u32::from_le_bytes(ctc[o + 8..o + 12].try_into().unwrap());
            println!("  cover.ctc layer {l}: sector_px={px}, eTexFormat={fmt}, sector_bytes={sz}");
        }
    }

    Ok(())
}
