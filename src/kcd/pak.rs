//! Direct KCD1 (`rataje`) virtual filesystem over CryEngine `.pak` (ZIP) archives.
//!
//! Reads the ZIP Central Directory directly and decompresses from each entry's local header
//! offset, cleanly avoiding CryEngine's `/` vs `\` header-name mismatch.

use anyhow::{bail, Context, Result};
use flate2::read::DeflateDecoder;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Clone, Debug)]
struct PakEntry {
    pak_idx: usize,
    method: u16,
    comp_size: u64,
    uncomp_size: u64,
    local_header_offset: u64,
}

struct PakArchive {
    path: PathBuf,
    file: Mutex<File>,
}

pub struct PakVfs {
    archives: Vec<PakArchive>,
    /// Normalized lowercase POSIX path -> PakEntry (later archives override earlier ones).
    index: HashMap<String, PakEntry>,
    /// Separate index for `%level%/...` (from `Data/Levels/<level>/level.pak`).
    level_index: HashMap<String, PakEntry>,
}

/// Normalize a CryEngine virtual path: `\` -> `/`, lowercase, strip leading `./` or `/`.
pub fn norm_path(p: &str) -> String {
    let mut s = p.trim().replace('\\', "/").to_ascii_lowercase();
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    while let Some(rest) = s.strip_prefix('/') {
        s = rest.to_string();
    }
    s
}

impl PakVfs {
    /// Open and index all relevant KCD1 `.pak` archives in proper precedence order:
    /// 1. `Engine/*.pak`
    /// 2. Base `Data/*.pak` (GameData, Textures, Objects, Buildings, Characters, Cloth, Heads)
    /// 3. HD overlays (`Data/*_HD*.pak`)
    /// 4. `Data/patch/*.pak` (sorted)
    /// 5. `Data/Levels/<level>/level.pak` (indexed into `level_index` for `%level%/...` AND
    ///    also accessible via `read_level(...)`)
    pub fn open(kcd_root: &Path, level: &str) -> Result<Self> {
        let data_dir = kcd_root.join("Data");
        let engine_dir = kcd_root.join("Engine");
        let patch_dir = data_dir.join("patch");
        let level_pak = data_dir.join("Levels").join(level).join("level.pak");

        if !level_pak.exists() {
            bail!("KCD1 level.pak not found at {}", level_pak.display());
        }

        let mut base_paks = Vec::new();
        let mut hd_paks = Vec::new();
        let mut patch_paks = Vec::new();

        // 1. Engine paks
        if let Ok(rd) = std::fs::read_dir(&engine_dir) {
            let mut eng: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("pak")).unwrap_or(false))
                .collect();
            eng.sort();
            base_paks.extend(eng);
        }

        // 2 & 3. Data paks (base vs _HD)
        let wanted_prefixes = [
            "gamedata",
            "textures",
            "objects",
            "buildings",
            "characters",
            "cloth",
            "heads",
            "ipl_heads",
        ];
        if let Ok(rd) = std::fs::read_dir(&data_dir) {
            let mut entries: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("pak")).unwrap_or(false))
                .collect();
            entries.sort();
            for p in entries {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                if !wanted_prefixes.iter().any(|pref| fname.starts_with(pref)) {
                    continue;
                }
                if fname.contains("_hd") {
                    hd_paks.push(p);
                } else {
                    base_paks.push(p);
                }
            }
        }

        // 4. Patch paks
        if let Ok(rd) = std::fs::read_dir(&patch_dir) {
            let mut patches: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("pak")).unwrap_or(false))
                .collect();
            patches.sort();
            patch_paks.extend(patches);
        }

        let mut vfs = PakVfs {
            archives: Vec::new(),
            index: HashMap::with_capacity(200_000),
            level_index: HashMap::with_capacity(160_000),
        };

        for p in base_paks.into_iter().chain(hd_paks).chain(patch_paks) {
            vfs.mount(&p, false)?;
        }
        vfs.mount(&level_pak, true)?;

        Ok(vfs)
    }

    fn mount(&mut self, path: &Path, is_level: bool) -> Result<()> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let entries = parse_zip_central_directory(&mut file)
            .with_context(|| format!("indexing ZIP central directory of {}", path.display()))?;
        let pak_idx = self.archives.len();
        self.archives.push(PakArchive {
            path: path.to_path_buf(),
            file: Mutex::new(file),
        });
        let map = if is_level { &mut self.level_index } else { &mut self.index };
        for (name, mut e) in entries {
            e.pak_idx = pak_idx;
            map.insert(name, e);
        }
        Ok(())
    }

    pub fn pak_count(&self) -> usize {
        self.archives.len()
    }

    pub fn asset_count(&self) -> usize {
        self.index.len()
    }

    pub fn level_entry_count(&self) -> usize {
        self.level_index.len()
    }

    /// Read a file from `level.pak` by relative path (e.g. `"terrain/terrain.dat"`).
    pub fn read_level(&self, rel: &str) -> Result<Vec<u8>> {
        let key = norm_path(rel);
        let entry = self
            .level_index
            .get(&key)
            .with_context(|| format!("level entry not found: {rel}"))?;
        self.read_entry(entry)
    }

    /// Bulk-read all entries in `level.pak` matching `prefix` in sequential disk-offset order,
    /// invoking `f` with the raw decompressed bytes of each entry.
    pub fn for_each_level_prefix<F>(&self, prefix: &str, mut f: F) -> Result<()>
    where
        F: FnMut(&[u8]),
    {
        let pref = norm_path(prefix);
        let mut entries: Vec<&PakEntry> = self
            .level_index
            .iter()
            .filter(|(k, _)| k.starts_with(&pref))
            .map(|(_, e)| e)
            .collect();
        entries.sort_unstable_by_key(|e| e.local_header_offset);
        if entries.is_empty() {
            return Ok(());
        }
        let arch = &self.archives[entries[0].pak_idx];
        let mut file = arch.file.lock().unwrap();
        let mut raw = Vec::new();
        let mut out = Vec::new();
        let mut lh = [0u8; 30];
        for e in entries {
            if file.seek(SeekFrom::Start(e.local_header_offset)).is_err() {
                continue;
            }
            if file.read_exact(&mut lh).is_err() || &lh[0..4] != b"PK\x03\x04" {
                continue;
            }
            let name_len = u16::from_le_bytes([lh[26], lh[27]]) as u64;
            let extra_len = u16::from_le_bytes([lh[28], lh[29]]) as u64;
            if file.seek(SeekFrom::Start(e.local_header_offset + 30 + name_len + extra_len)).is_err() {
                continue;
            }
            raw.resize(e.comp_size as usize, 0);
            if file.read_exact(&mut raw).is_err() {
                continue;
            }
            match e.method {
                0 => f(&raw),
                8 => {
                    out.clear();
                    out.reserve(e.uncomp_size as usize);
                    let mut dec = DeflateDecoder::new(&raw[..]);
                    if dec.read_to_end(&mut out).is_ok() {
                        f(&out);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Read a game asset by virtual path (supports `%level%/...`, `data/...`, case-insensitive).
    pub fn read_asset(&self, path: &str) -> Result<Vec<u8>> {
        let key = norm_path(path);
        if let Some(rest) = key.strip_prefix("%level%/") {
            if let Some(e) = self.level_index.get(rest) {
                return self.read_entry(e);
            }
        }
        if let Some(e) = self.index.get(&key) {
            return self.read_entry(e);
        }
        if let Some(rest) = key.strip_prefix("data/") {
            if let Some(e) = self.index.get(rest) {
                return self.read_entry(e);
            }
        }
        if let Some(e) = self.level_index.get(&key) {
            return self.read_entry(e);
        }
        bail!("asset not found in PAK VFS: {path}")
    }

    pub fn has_asset(&self, path: &str) -> bool {
        let key = norm_path(path);
        if let Some(rest) = key.strip_prefix("%level%/") {
            return self.level_index.contains_key(rest);
        }
        if self.index.contains_key(&key) {
            return true;
        }
        if let Some(rest) = key.strip_prefix("data/") {
            if self.index.contains_key(rest) {
                return true;
            }
        }
        self.level_index.contains_key(&key)
    }

    fn read_entry(&self, e: &PakEntry) -> Result<Vec<u8>> {
        let arch = &self.archives[e.pak_idx];
        let mut f = arch.file.lock().unwrap();
        f.seek(SeekFrom::Start(e.local_header_offset))?;
        let mut lh = [0u8; 30];
        f.read_exact(&mut lh)?;
        if &lh[0..4] != b"PK\x03\x04" {
            bail!(
                "bad ZIP local header signature in {} at {}",
                arch.path.display(),
                e.local_header_offset
            );
        }
        let name_len = u16::from_le_bytes([lh[26], lh[27]]) as u64;
        let extra_len = u16::from_le_bytes([lh[28], lh[29]]) as u64;
        let data_offset = e.local_header_offset + 30 + name_len + extra_len;
        f.seek(SeekFrom::Start(data_offset))?;

        let mut raw = vec![0u8; e.comp_size as usize];
        f.read_exact(&mut raw)?;
        drop(f);

        match e.method {
            0 => Ok(raw),
            8 => {
                let mut out = Vec::with_capacity(e.uncomp_size as usize);
                let mut dec = DeflateDecoder::new(&raw[..]);
                dec.read_to_end(&mut out)?;
                Ok(out)
            }
            m => bail!("unsupported ZIP compression method {m} in {}", arch.path.display()),
        }
    }
}

fn parse_zip_central_directory(f: &mut File) -> Result<Vec<(String, PakEntry)>> {
    let file_len = f.seek(SeekFrom::End(0))?;
    let search_len = file_len.min(65557) as usize;
    f.seek(SeekFrom::Start(file_len - search_len as u64))?;
    let mut tail = vec![0u8; search_len];
    f.read_exact(&mut tail)?;

    // Locate EOCD (PK\x05\x06) scanning backwards
    let mut eocd_pos = None;
    if tail.len() >= 22 {
        for i in (0..=tail.len() - 22).rev() {
            if &tail[i..i + 4] == b"PK\x05\x06" {
                let comment_len = u16::from_le_bytes([tail[i + 20], tail[i + 21]]) as usize;
                if i + 22 + comment_len == tail.len() {
                    eocd_pos = Some(i);
                    break;
                }
            }
        }
    }
    let eocd_pos = eocd_pos.context("ZIP EOCD not found")?;
    let mut cd_entries = u16::from_le_bytes([tail[eocd_pos + 10], tail[eocd_pos + 11]]) as u64;
    let mut cd_size = u32::from_le_bytes(tail[eocd_pos + 12..eocd_pos + 16].try_into().unwrap()) as u64;
    let mut cd_offset = u32::from_le_bytes(tail[eocd_pos + 16..eocd_pos + 20].try_into().unwrap()) as u64;

    // Handle ZIP64 EOCD locator if present
    if (cd_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF) && eocd_pos >= 20 {
        let loc = eocd_pos - 20;
        if &tail[loc..loc + 4] == b"PK\x06\x07" {
            let z64_off = u64::from_le_bytes(tail[loc + 8..loc + 16].try_into().unwrap());
            f.seek(SeekFrom::Start(z64_off))?;
            let mut z64 = [0u8; 56];
            f.read_exact(&mut z64)?;
            if &z64[0..4] == b"PK\x06\x06" {
                cd_entries = u64::from_le_bytes(z64[32..40].try_into().unwrap());
                cd_size = u64::from_le_bytes(z64[40..48].try_into().unwrap());
                cd_offset = u64::from_le_bytes(z64[48..56].try_into().unwrap());
            }
        }
    }

    f.seek(SeekFrom::Start(cd_offset))?;
    let mut cd = vec![0u8; cd_size as usize];
    f.read_exact(&mut cd)?;

    let mut out = Vec::with_capacity(cd_entries as usize);
    let mut p = 0usize;
    while p + 46 <= cd.len() {
        if &cd[p..p + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16::from_le_bytes([cd[p + 10], cd[p + 11]]);
        let mut comp_size = u32::from_le_bytes(cd[p + 20..p + 24].try_into().unwrap()) as u64;
        let mut uncomp_size = u32::from_le_bytes(cd[p + 24..p + 28].try_into().unwrap()) as u64;
        let name_len = u16::from_le_bytes([cd[p + 28], cd[p + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd[p + 30], cd[p + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd[p + 32], cd[p + 33]]) as usize;
        let mut local_header_offset = u32::from_le_bytes(cd[p + 42..p + 46].try_into().unwrap()) as u64;

        let name_end = p + 46 + name_len;
        let extra_end = name_end + extra_len;
        if extra_end + comment_len > cd.len() {
            break;
        }
        let raw_name = String::from_utf8_lossy(&cd[p + 46..name_end]);

        // Parse ZIP64 extra field if any 32-bit field is saturated
        if comp_size == 0xFFFF_FFFF || uncomp_size == 0xFFFF_FFFF || local_header_offset == 0xFFFF_FFFF {
            let mut ep = name_end;
            while ep + 4 <= extra_end {
                let tag = u16::from_le_bytes([cd[ep], cd[ep + 1]]);
                let sz = u16::from_le_bytes([cd[ep + 2], cd[ep + 3]]) as usize;
                let mut dp = ep + 4;
                if tag == 0x0001 && dp + sz <= extra_end {
                    if uncomp_size == 0xFFFF_FFFF && dp + 8 <= ep + 4 + sz {
                        uncomp_size = u64::from_le_bytes(cd[dp..dp + 8].try_into().unwrap());
                        dp += 8;
                    }
                    if comp_size == 0xFFFF_FFFF && dp + 8 <= ep + 4 + sz {
                        comp_size = u64::from_le_bytes(cd[dp..dp + 8].try_into().unwrap());
                        dp += 8;
                    }
                    if local_header_offset == 0xFFFF_FFFF && dp + 8 <= ep + 4 + sz {
                        local_header_offset = u64::from_le_bytes(cd[dp..dp + 8].try_into().unwrap());
                    }
                    break;
                }
                ep += 4 + sz;
            }
        }

        if !raw_name.ends_with('/') && !raw_name.ends_with('\\') {
            let key = norm_path(&raw_name);
            out.push((
                key,
                PakEntry {
                    pak_idx: 0,
                    method,
                    comp_size,
                    uncomp_size,
                    local_header_offset,
                },
            ));
        }
        p = extra_end + comment_len;
    }
    Ok(out)
}
