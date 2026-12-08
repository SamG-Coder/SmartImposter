//! Pure-Rust Skyrim Special Edition BSA v105 (and v104) Virtual File System.
//! Indexes `Skyrim - Meshes*.bsa`, `Skyrim - Textures*.bsa`, etc. and reads files on demand
//! with LZ4-Frame (v105) or zlib (v104) decompression.

use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
struct BsaEntry {
    bsa_idx: usize,
    offset: u64,
    size: u32,
    compressed: bool,
    embed_name: bool,
    version: u32,
}

pub struct BsaVfs {
    bsas: Vec<PathBuf>,
    assets: HashMap<String, BsaEntry>,
}

fn norm_path(p: &str) -> String {
    let mut s = p.trim().replace('\\', "/").to_ascii_lowercase();
    while let Some(stripped) = s.strip_prefix('/') {
        s = stripped.to_string();
    }
    // Strip Bethesda developer build prefixes (e.g. "skyrimhd/build/pc/data/textures/...")
    if let Some(pos) = s.find("textures/") {
        s = s[pos..].to_string();
    } else if let Some(pos) = s.find("meshes/") {
        s = s[pos..].to_string();
    }
    s
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

impl BsaVfs {
    /// Open and index Skyrim SE `.bsa` archives in `skyrim_root/Data`.
    pub fn open(skyrim_root: &Path) -> Result<Self> {
        let data_dir = skyrim_root.join("Data");
        if !data_dir.exists() {
            return Err(anyhow!("Skyrim Data directory not found at {}", data_dir.display()));
        }

        // Load base meshes & textures first, then DLC/Update/CC overrides if present
        let mut bsa_files: Vec<PathBuf> = Vec::new();
        for name in [
            "Skyrim - Meshes0.bsa",
            "Skyrim - Meshes1.bsa",
            "Skyrim - Textures0.bsa",
            "Skyrim - Textures1.bsa",
            "Skyrim - Textures2.bsa",
            "Skyrim - Textures3.bsa",
            "Skyrim - Textures4.bsa",
            "Skyrim - Textures5.bsa",
            "Skyrim - Textures6.bsa",
            "Skyrim - Textures7.bsa",
            "Skyrim - Textures8.bsa",
            "Skyrim - Misc.bsa",
        ] {
            let p = data_dir.join(name);
            if p.exists() {
                bsa_files.push(p);
            }
        }
        if bsa_files.is_empty() {
            return Err(anyhow!("No Skyrim BSA archives found in {}", data_dir.display()));
        }

        let mut vfs = BsaVfs {
            bsas: Vec::new(),
            assets: HashMap::with_capacity(200_000),
        };
        for p in bsa_files {
            let idx = vfs.bsas.len();
            vfs.bsas.push(p.clone());
            vfs.index_bsa(&p, idx)
                .with_context(|| format!("indexing BSA {}", p.display()))?;
        }
        Ok(vfs)
    }

    pub fn bsa_count(&self) -> usize {
        self.bsas.len()
    }

    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }

    fn index_bsa(&mut self, path: &Path, bsa_idx: usize) -> Result<()> {
        let mut f = File::open(path)?;
        let mut hdr = [0u8; 36];
        f.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"BSA\0" {
            return Err(anyhow!("not a BSA archive"));
        }
        let version = rd_u32(&hdr, 4);
        let offset = rd_u32(&hdr, 8);
        let archive_flags = rd_u32(&hdr, 12);
        let folder_count = rd_u32(&hdr, 16) as usize;
        let file_count = rd_u32(&hdr, 20) as usize;
        let total_folder_name_len = rd_u32(&hdr, 24) as usize;
        let total_file_name_len = rd_u32(&hdr, 28) as usize;

        let has_dir_names = (archive_flags & 0x001) != 0;
        let has_file_names = (archive_flags & 0x002) != 0;
        let default_compressed = (archive_flags & 0x004) != 0;
        let embed_name = (archive_flags & 0x100) != 0;

        if !has_dir_names || !has_file_names {
            return Ok(());
        }

        let folder_rec_size = if version >= 105 { 24 } else { 16 };
        let dir_table_size = folder_count * folder_rec_size;
        let file_blocks_size = folder_count + total_folder_name_len + file_count * 16;
        let total_meta = dir_table_size + file_blocks_size + total_file_name_len;

        f.seek(SeekFrom::Start(offset as u64))?;
        let mut meta = vec![0u8; total_meta];
        f.read_exact(&mut meta)?;

        // Parse folder counts
        let mut folder_counts = Vec::with_capacity(folder_count);
        for i in 0..folder_count {
            let base = i * folder_rec_size;
            folder_counts.push(rd_u32(&meta, base + 8) as usize);
        }

        // Parse file record blocks (folder name + N file records)
        let mut cur = dir_table_size;
        let mut folders: Vec<(String, Vec<(u32, u32)>)> = Vec::with_capacity(folder_count);
        for &cnt in &folder_counts {
            let name_len = meta[cur] as usize;
            cur += 1;
            let raw_dir = &meta[cur..cur + name_len];
            let dir_end = raw_dir.iter().position(|&b| b == 0).unwrap_or(raw_dir.len());
            let dir_name = norm_path(&String::from_utf8_lossy(&raw_dir[..dir_end]));
            cur += name_len;

            let mut recs = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                let raw_size = rd_u32(&meta, cur + 8);
                let data_off = rd_u32(&meta, cur + 12);
                recs.push((raw_size, data_off));
                cur += 16;
            }
            folders.push((dir_name, recs));
        }

        // Parse file name block (null-terminated strings in order)
        let names_block = &meta[cur..];
        let mut ncur = 0usize;
        for (dir_name, recs) in folders {
            for (raw_size, data_off) in recs {
                let end = names_block[ncur..]
                    .iter()
                    .position(|&b| b == 0)
                    .map(|p| ncur + p)
                    .unwrap_or(names_block.len());
                let fname = String::from_utf8_lossy(&names_block[ncur..end]).to_ascii_lowercase();
                ncur = (end + 1).min(names_block.len());

                let flip = (raw_size & 0x4000_0000) != 0;
                let size = raw_size & 0x3FFF_FFFF;
                let compressed = default_compressed ^ flip;
                let full_path = if dir_name.is_empty() {
                    fname
                } else {
                    format!("{dir_name}/{fname}")
                };
                self.assets.insert(
                    full_path,
                    BsaEntry {
                        bsa_idx,
                        offset: data_off as u64,
                        size,
                        compressed,
                        embed_name,
                        version,
                    },
                );
            }
        }
        Ok(())
    }

    pub fn read_asset(&self, path: &str) -> Result<Vec<u8>> {
        let key = norm_path(path);
        let entry = self
            .assets
            .get(&key)
            .or_else(|| self.assets.get(&format!("meshes/{key}")))
            .or_else(|| self.assets.get(&format!("textures/{key}")))
            .ok_or_else(|| anyhow!("Skyrim BSA asset not found: {path}"))?;

        let mut f = File::open(&self.bsas[entry.bsa_idx])?;
        f.seek(SeekFrom::Start(entry.offset))?;
        let mut buf = vec![0u8; entry.size as usize];
        f.read_exact(&mut buf)?;

        let mut start = 0usize;
        if entry.embed_name && !buf.is_empty() {
            let nlen = buf[0] as usize;
            start = (1 + nlen).min(buf.len());
        }
        let payload = &buf[start..];

        if !entry.compressed {
            return Ok(payload.to_vec());
        }
        if payload.len() < 4 {
            return Err(anyhow!("truncated compressed BSA entry: {path}"));
        }
        let orig_size = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        let comp = &payload[4..];
        if entry.version >= 105 {
            // Skyrim SE v105 uses LZ4 Frame (magic 0x184D2204)
            if comp.len() >= 4 && comp[0..4] == [0x04, 0x22, 0x4D, 0x18] {
                let mut dec = lz4_flex::frame::FrameDecoder::new(comp);
                let mut out = Vec::with_capacity(orig_size);
                dec.read_to_end(&mut out)?;
                Ok(out)
            } else {
                let out = lz4_flex::block::decompress(comp, orig_size)
                    .map_err(|e| anyhow!("LZ4 block decompress failed for {path}: {e}"))?;
                Ok(out)
            }
        } else {
            // Skyrim LE v104 uses zlib
            let mut dec = flate2::read::ZlibDecoder::new(comp);
            let mut out = Vec::with_capacity(orig_size);
            dec.read_to_end(&mut out)?;
            Ok(out)
        }
    }

    pub fn has_asset(&self, path: &str) -> bool {
        let key = norm_path(path);
        self.assets.contains_key(&key)
            || self.assets.contains_key(&format!("meshes/{key}"))
            || self.assets.contains_key(&format!("textures/{key}"))
    }
}
