//! Delta storage of edited chunks (`deltas/<target>.<base>` pack entries).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use prism_vault::{SnapshotId, Vault, VaultConfig};

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "prism_vault_delta_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

/// Deterministic prose-like text: compressible, but no long exact repeats.
fn prose(seed: u64, words: usize) -> Vec<u8> {
    const W: &[&str] = &[
        "archive", "revision", "paragraph", "budget", "quarter", "report", "the", "of", "and",
        "delta", "chunk", "a", "we", "measured", "storage", "history", "byte", "exact", "file",
        "with", "every", "saved", "version", "document", "table", "figure", "result", "plan",
    ];
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(words * 7);
    for i in 0..words {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.extend_from_slice(W[(s % W.len() as u64) as usize].as_bytes());
        out.push(if i % 17 == 16 { b'\n' } else { b' ' });
        if s % 11 == 0 {
            out.extend_from_slice(format!("{} ", s % 100_000).as_bytes());
        }
    }
    out
}

fn tree(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut m = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy().replace('\\', "/");
                m.insert(rel, fs::read(&p).unwrap());
            }
        }
    }
    m
}

fn restore_eq(vault: &Vault, id: &SnapshotId, expect: &BTreeMap<String, Vec<u8>>, scratch: &Path) {
    let dest = scratch.join(format!("restore_{}", &id.as_str()[..12]));
    let _ = fs::remove_dir_all(&dest);
    vault.restore(id, &dest).unwrap();
    assert_eq!(&tree(&dest), expect, "restored tree differs for {id}");
    vault.verify_snapshot(id).unwrap();
}

#[test]
fn edited_files_are_stored_as_small_deltas_and_restore_exactly() {
    let root = tmpdir("edit");
    let src = root.join("src");
    fs::create_dir_all(src.join("docs")).unwrap();
    let mut book = prose(7, 120_000); // ~800 KB, several CDC chunks
    let notes = prose(9, 9_000);
    fs::write(src.join("docs/book.txt"), &book).unwrap();
    fs::write(src.join("notes.md"), &notes).unwrap();

    let vault = Vault::init(&root.join("vault")).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();
    assert_eq!(s1.delta_chunks, 0, "nothing to delta against in the first snapshot");
    let t1 = tree(&src);

    let mut history = vec![(v1, t1)];
    let mut later_pack_bytes = Vec::new();
    // Twelve revisions: more than MAX_DELTA_DEPTH, so chains must reset.
    for r in 0..12u64 {
        let at = (book.len() / 13) * (r as usize + 1);
        let ins = format!(" an inserted sentence for revision {r} with new words ");
        book.splice(at..at, ins.bytes());
        book[at / 2] ^= 0x20;
        fs::write(src.join("docs/book.txt"), &book).unwrap();
        let mut n = notes.clone();
        n.extend_from_slice(format!("\nrevision {r}\n").as_bytes());
        fs::write(src.join("notes.md"), &n).unwrap();

        let (id, st) = vault.create_snapshot_with_stats(&src, &format!("r{r}")).unwrap();
        assert!(st.delta_chunks >= 1, "revision {r} stored no deltas: {st:?}");
        later_pack_bytes.push(st.pack_bytes);
        history.push((id, tree(&src)));
    }
    // Each edited revision must cost far less than the first snapshot.
    let first = vault.list().unwrap()[0].pack_bytes;
    for (i, b) in later_pack_bytes.iter().enumerate() {
        assert!(*b * 8 < first, "revision {i} pack {b} B vs first {first} B");
    }

    for (id, t) in &history {
        restore_eq(&vault, id, t, &root);
    }

    // The chunk index is derived data: delete it, rebuild from packs, and
    // every revision must still restore.
    fs::remove_file(root.join("vault/index/chunks.idx")).unwrap();
    vault.rebuild_index().unwrap();
    for (id, t) in &history {
        restore_eq(&vault, id, t, &root);
    }

    // GC must not consider any pack holding a delta base an orphan.
    let gc = vault.gc_dry_run().unwrap();
    assert!(gc.orphan_packs.is_empty(), "unexpected orphans: {:?}", gc.orphan_packs);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn delta_can_be_disabled() {
    let root = tmpdir("off");
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    let mut a = prose(3, 60_000);
    fs::write(src.join("a.txt"), &a).unwrap();
    let vault = Vault::init_with_config(
        &root.join("vault"),
        VaultConfig {
            enable_delta: false,
            ..VaultConfig::default()
        },
    )
    .unwrap();
    vault.create_snapshot(&src, "v1").unwrap();
    a.splice(1000..1000, b"edit ".iter().copied());
    fs::write(src.join("a.txt"), &a).unwrap();
    let (id, st) = vault.create_snapshot_with_stats(&src, "v2").unwrap();
    assert_eq!(st.delta_chunks, 0);
    restore_eq(&vault, &id, &tree(&src), &root);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn unrelated_rewrite_is_stored_whole() {
    let root = tmpdir("rewrite");
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("a.bin"), prose(1, 30_000)).unwrap();
    let vault = Vault::init(&root.join("vault")).unwrap();
    vault.create_snapshot(&src, "v1").unwrap();
    // Same path, unrelated content (different seed): no useful base.
    let mut other = Vec::new();
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..200_000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        other.push(s as u8);
    }
    fs::write(src.join("a.bin"), &other).unwrap();
    let (id, st) = vault.create_snapshot_with_stats(&src, "v2").unwrap();
    assert_eq!(st.delta_chunks, 0);
    restore_eq(&vault, &id, &tree(&src), &root);
    let _ = fs::remove_dir_all(&root);
}
