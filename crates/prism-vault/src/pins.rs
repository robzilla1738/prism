#![forbid(unsafe_code)]

//! Durable legal holds / snapshot pins (`pins.manifest`).
//!
//! Each pinned snapshot acts as a GC root (along with its ancestry chain),
//! preventing `cleanup_orphans()` from deleting its manifest or any chunk/pack
//! reachable from it even if HEAD no longer descends from it.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::manifest::{escape_bytes, is_hex64, unescape_to_string};
use crate::{write_atomic, Result, SnapshotId, VaultError};

const PINS_HEADER: &str = "PRISM_VAULT_PINS_V1";
const PINS_FILE: &str = "pins.manifest";

/// A durable snapshot pin / legal hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinEntry {
    pub snapshot_id: SnapshotId,
    pub reason: String,
}

fn pins_path(root: &Path) -> std::path::PathBuf {
    root.join(PINS_FILE)
}

fn serialize_pins(map: &BTreeMap<SnapshotId, String>) -> Vec<u8> {
    let mut out = String::new();
    out.push_str(PINS_HEADER);
    out.push('\n');
    for (id, reason) in map {
        let esc = if reason.is_empty() {
            "-".to_string()
        } else {
            escape_bytes(reason.as_bytes())
        };
        out.push_str(&format!("P {} {esc}\n", id.as_str()));
    }
    out.into_bytes()
}

fn parse_pins(bytes: &[u8]) -> Result<BTreeMap<SnapshotId, String>> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| VaultError::InvalidManifest("pins.manifest is not UTF-8".to_string()))?;
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| VaultError::InvalidManifest("empty pins.manifest".to_string()))?;
    if header != PINS_HEADER {
        return Err(VaultError::InvalidManifest(format!(
            "bad pins header: {header:?}"
        )));
    }
    let mut map = BTreeMap::new();
    for line in lines {
        let parts: Vec<&str> = line.split(' ').collect();
        if parts.len() != 3 || parts[0] != "P" || !is_hex64(parts[1]) {
            return Err(VaultError::InvalidManifest(format!(
                "malformed pin line: {line:?}"
            )));
        }
        let id = SnapshotId(parts[1].to_ascii_lowercase());
        let reason = if parts[2] == "-" {
            String::new()
        } else {
            unescape_to_string(parts[2])?
        };
        if map.insert(id, reason).is_some() {
            return Err(VaultError::InvalidManifest(format!(
                "duplicate pin id in pins.manifest: {}",
                parts[1]
            )));
        }
    }
    Ok(map)
}

pub(crate) fn load_pins(root: &Path) -> Result<BTreeMap<SnapshotId, String>> {
    let p = pins_path(root);
    match fs::read(&p) {
        Ok(bytes) => parse_pins(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(e) => Err(e.into()),
    }
}

pub(crate) fn save_pins(root: &Path, map: &BTreeMap<SnapshotId, String>) -> Result<()> {
    let bytes = serialize_pins(map);
    write_atomic(&pins_path(root), &bytes, "pins")
}

pub(crate) fn pins_file_size(root: &Path) -> u64 {
    fs::metadata(pins_path(root)).map(|m| m.len()).unwrap_or(0)
}
