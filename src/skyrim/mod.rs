pub mod bsa;
pub mod esm;
pub mod nif;
pub mod scene;

use anyhow::Result;
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

/// Default Skyrim Special Edition retail installation path (`SKYRIM_DIR` env var, or common Steam library paths).
pub fn default_skyrim_dir() -> String {
    if let Ok(v) = std::env::var("SKYRIM_DIR") {
        if !v.is_empty() {
            return v;
        }
    }
    for candidate in [
        "C:/Program Files (x86)/Steam/steamapps/common/Skyrim Special Edition",
        "D:/SteamLibrary/steamapps/common/Skyrim Special Edition",
    ] {
        if Path::new(candidate).join("Data/Skyrim.esm").exists() {
            return candidate.to_string();
        }
    }
    "C:/Program Files (x86)/Steam/steamapps/common/Skyrim Special Edition".to_string()
}

/// CLI inspection pass (`--skyrim-inspect [skyrim_root]`) to verify BSA, ESM, NIF, and DDS parsing.
pub fn inspect(root: &Path) -> Result<()> {
    println!("=== Skyrim SE Importer Inspection ===");
    println!("Root: {}", root.display());

    let t0 = Instant::now();
    let vfs = bsa::BsaVfs::open(root)?;
    println!(
        "BSA VFS indexed {} archives: {} assets ({:.2} s)",
        vfs.bsa_count(),
        vfs.asset_count(),
        t0.elapsed().as_secs_f32()
    );

    let t1 = Instant::now();
    let world = esm::load_skyrim_esm(root)?;
    println!(
        "Skyrim.esm Tamriel + 5 walled cities loaded in {:.2} s: {} LAND cells (X=[{}..{}], Y=[{}..{}]), {} REFRs, {} base objects, {} LTEX, {} TXST, water={:.1}",
        t1.elapsed().as_secs_f32(),
        world.lands.len(),
        world.min_cx,
        world.max_cx,
        world.min_cy,
        world.max_cy,
        world.refrs.len(),
        world.base_objects.len(),
        world.ltex_to_txst.len(),
        world.txst.len(),
        world.water_height
    );

    let mut tree_models = HashSet::new();
    let mut static_models = HashSet::new();
    let mut tree_refs = 0usize;
    let mut static_refs = 0usize;
    for r in &world.refrs {
        if let Some(b) = world.base_objects.get(&r.base_id) {
            match b.kind {
                esm::BaseKind::Tree | esm::BaseKind::Flora | esm::BaseKind::Grass => {
                    tree_refs += 1;
                    tree_models.insert(b.model.clone());
                }
                esm::BaseKind::Static => {
                    static_refs += 1;
                    static_models.insert(b.model.clone());
                }
            }
        }
    }
    println!(
        "Placements: {} tree/flora refs ({} unique NIFs), {} static refs ({} unique NIFs)",
        tree_refs,
        tree_models.len(),
        static_refs,
        static_models.len()
    );

    let mut tree_ok = 0usize;
    let mut sample_dds = HashSet::new();
    for m in tree_models.iter().take(100) {
        if let Ok(bytes) = vfs.read_asset(m) {
            if let Ok(nm) = nif::parse_nif(&bytes) {
                if !nm.submeshes.is_empty() {
                    tree_ok += 1;
                    for s in nm.submeshes {
                        if let Some(dt) = s.diffuse_tex {
                            sample_dds.insert(dt);
                        }
                    }
                }
            }
        }
    }
    println!("Sample tree NIF parse: {tree_ok}/{} succeeded", tree_models.len().min(100));

    let mut stat_ok = 0usize;
    for m in static_models.iter().take(100) {
        if let Ok(bytes) = vfs.read_asset(m) {
            if let Ok(nm) = nif::parse_nif(&bytes) {
                if !nm.submeshes.is_empty() {
                    stat_ok += 1;
                    for s in nm.submeshes {
                        if let Some(dt) = s.diffuse_tex {
                            sample_dds.insert(dt);
                        }
                    }
                }
            }
        }
    }
    println!("Sample static NIF parse: {stat_ok}/{} succeeded", static_models.len().min(100));

    let mut dds_ok = 0usize;
    for dp in sample_dds.iter().take(50) {
        if let Ok(bytes) = vfs.read_asset(dp) {
            if scene::parse_dds_bytes(&bytes, true, 1024).is_ok() {
                dds_ok += 1;
            }
        }
    }
    println!("Sample DDS parse: {dds_ok}/{} succeeded", sample_dds.len().min(50));

    Ok(())
}
