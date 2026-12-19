#![forbid(unsafe_code)]

//! Adversarial tests for prism-vault (X3 hardening wave).
//!
//! Each test attacks a property the MVP claims: deleted files must not
//! resurrect, file<->directory swaps must round-trip, rename-only must pack
//! nothing, snapshot must be self-consistent under concurrent source
//! mutation, corrupt manifests/packs must yield clear errors without
//! partial restores, hand-crafted traversal manifests and symlinked
//! restore destinations must never write outside the destination.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use prism_archive::StreamArchiveReader;
use prism_isa::{hex_sha256, sha256};
use prism_vault::{SnapshotId, Vault};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "prism-vault-attack-{}-{tag}-{n}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_file(base: &Path, rel: &str, bytes: &[u8]) {
    let p = base.join(rel);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(&p, bytes).unwrap();
}

fn tree_map(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for ent in fs::read_dir(dir).unwrap() {
            let p = ent.unwrap().path();
            if p.is_dir() && !p.is_symlink() {
                walk(base, &p, out);
            } else {
                let rel = p
                    .strip_prefix(base)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, fs::read(&p).unwrap());
            }
        }
    }
    let mut m = BTreeMap::new();
    if dir.exists() {
        walk(dir, dir, &mut m);
    }
    m
}

fn content(tag: &str, len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while out.len() < len {
        out.extend_from_slice(tag.as_bytes());
        out.push(b'\n');
    }
    out.truncate(len);
    out
}

fn pack_index_paths(vault_root: &Path, pack_id: &str) -> Vec<String> {
    let r = StreamArchiveReader::open(&vault_root.join("packs").join(format!("{pack_id}.pzm")))
        .unwrap();
    let mut paths: Vec<String> = r.index.files.iter().map(|f| f.path.clone()).collect();
    paths.sort();
    paths
}

// ---------------------------------------------------------------------------
// 1a: deleted file must not resurrect
// ---------------------------------------------------------------------------
#[test]
fn deleted_file_not_resurrected() {
    let tmp = TempDir::new("deleted");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "a.txt", &content("alpha-v1", 500));
    write_file(&src, "b.txt", &content("bravo-v1", 500));
    write_file(&src, "c.txt", &content("charlie-v1", 500));

    let vault = Vault::init(&tmp.path().join("vault")).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();

    // Delete b.txt, modify a.txt.
    fs::remove_file(src.join("b.txt")).unwrap();
    write_file(&src, "a.txt", &content("alpha-v2", 500));
    let v2 = vault.create_snapshot(&src, "v2").unwrap();

    let dest2 = tmp.path().join("restore-v2");
    assert_eq!(vault.restore(&v2, &dest2).unwrap(), 2);
    let tree2 = tree_map(&dest2);
    assert!(
        !tree2.contains_key("b.txt"),
        "deleted file resurrected in v2"
    );
    assert_eq!(tree2["a.txt"], content("alpha-v2", 500));
    assert_eq!(tree2["c.txt"], content("charlie-v1", 500));

    // v1 still has b.txt (immutability).
    let dest1 = tmp.path().join("restore-v1");
    vault.restore(&v1, &dest1).unwrap();
    assert_eq!(tree_map(&dest1).len(), 3);
}

// ---------------------------------------------------------------------------
// 1b: file replaced by directory (and vice versa), across snapshots
// ---------------------------------------------------------------------------
#[test]
fn file_replaced_by_directory_and_vice_versa() {
    let tmp = TempDir::new("fileswap");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "thing", &content("thing-as-file", 400));
    write_file(&src, "keep.txt", &content("keep", 400));

    let vdir = tmp.path().join("vault");
    let vault = Vault::init(&vdir).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();

    // file "thing" -> directory "thing/inner.txt"
    fs::remove_file(src.join("thing")).unwrap();
    write_file(&src, "thing/inner.txt", &content("thing-inner", 400));
    let v2 = vault.create_snapshot(&src, "v2").unwrap();
    let tree_v2 = tree_map(&src);
    let dest2 = tmp.path().join("restore-v2");
    vault.restore(&v2, &dest2).unwrap();
    assert_eq!(
        tree_map(&dest2),
        tree_v2,
        "v2 (dir where file was) mismatch"
    );

    // directory "thing/" -> file "thing" again (different bytes)
    fs::remove_dir_all(src.join("thing")).unwrap();
    write_file(&src, "thing", &content("thing-as-file-v3", 400));
    let v3 = vault.create_snapshot(&src, "v3").unwrap();
    let tree_v3 = tree_map(&src);
    let dest3 = tmp.path().join("restore-v3");
    vault.restore(&v3, &dest3).unwrap();
    assert_eq!(
        tree_map(&dest3),
        tree_v3,
        "v3 (file where dir was) mismatch"
    );
    assert!(dest3.join("thing").is_file());

    // v1 still restores as a file.
    let dest1 = tmp.path().join("restore-v1");
    vault.restore(&v1, &dest1).unwrap();
    assert!(dest1.join("thing").is_file());
    assert_eq!(
        fs::read(dest1.join("thing")).unwrap(),
        content("thing-as-file", 400)
    );
}

// ---------------------------------------------------------------------------
// 1c: rename-only change must pack nothing (no renamed bytes in new pack)
// ---------------------------------------------------------------------------
#[test]
fn rename_only_change_packs_nothing() {
    let tmp = TempDir::new("renameonly");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "old/name.txt", &content("renamed-content", 4000));
    write_file(&src, "other.txt", &content("other", 4000));

    let vdir = tmp.path().join("vault");
    let vault = Vault::init(&vdir).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();
    let infos = vault.list().unwrap();
    let v1_pack = infos[0].pack_id.clone();

    fs::create_dir_all(src.join("new")).unwrap();
    fs::rename(src.join("old/name.txt"), src.join("new/moved.txt")).unwrap();
    let v2 = vault.create_snapshot(&src, "v2").unwrap();

    let infos = vault.list().unwrap();
    let info2 = infos.iter().find(|i| i.id == v2).unwrap();
    assert_eq!(
        info2.packed_files, 0,
        "rename-only snapshot must pack zero files"
    );
    assert_eq!(
        pack_index_paths(&vdir, &info2.pack_id),
        Vec::<String>::new(),
        "v2 pack index must be empty: renamed bytes must not be re-packed"
    );
    let m2 = vault.load_manifest(&v2).unwrap();
    let moved = m2
        .entries
        .iter()
        .find(|e| e.path == "new/moved.txt")
        .unwrap();
    assert_eq!(
        moved.pack_id, v1_pack,
        "renamed entry must reference ancestor pack"
    );
    assert_eq!(moved.pack_path, "old/name.txt");

    let dest = tmp.path().join("restore");
    vault.restore(&v2, &dest).unwrap();
    assert_eq!(tree_map(&dest), tree_map(&src));
    let _ = v1;
}

// ---------------------------------------------------------------------------
// 1d: empty tree -> files -> empty tree chain
// ---------------------------------------------------------------------------
#[test]
fn empty_tree_chain() {
    let tmp = TempDir::new("emptychain");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    let vault = Vault::init(&tmp.path().join("vault")).unwrap();

    let e1 = vault.create_snapshot(&src, "empty1").unwrap();
    let d1 = tmp.path().join("r-empty1");
    assert_eq!(vault.restore(&e1, &d1).unwrap(), 0);
    assert!(d1.is_dir() && tree_map(&d1).is_empty());

    write_file(&src, "x/y.txt", &content("xy", 300));
    let s2 = vault.create_snapshot(&src, "full").unwrap();
    let d2 = tmp.path().join("r-full");
    vault.restore(&s2, &d2).unwrap();
    assert_eq!(tree_map(&d2).len(), 1);

    fs::remove_file(src.join("x/y.txt")).unwrap();
    let e3 = vault.create_snapshot(&src, "empty2").unwrap();
    let infos = vault.list().unwrap();
    assert_eq!(infos.len(), 3);
    assert_eq!(infos[2].file_count, 0);
    assert_eq!(infos[2].packed_files, 0);
    let d3 = tmp.path().join("r-empty2");
    assert_eq!(vault.restore(&e3, &d3).unwrap(), 0);
    assert!(
        tree_map(&d3).is_empty(),
        "all-deleted snapshot must restore empty"
    );

    // Export of the second empty snapshot: standalone, zero files.
    let exp = tmp.path().join("empty.pzm");
    vault.export_pzm(&e3, &exp).unwrap();
    let r = StreamArchiveReader::open(&exp).unwrap();
    assert_eq!(r.index.files.len(), 0);
}

// ---------------------------------------------------------------------------
// 1e: deeply nested paths, unicode names, spaces, %, tab, newline
// ---------------------------------------------------------------------------
#[test]
fn deeply_nested_unicode_and_special_names() {
    let tmp = TempDir::new("deepuni");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();

    let mut deep = String::new();
    for i in 0..25 {
        deep.push_str(&format!("lvl{i:02}/"));
    }
    let rel_deep = format!("{deep}café ☃ leaf.txt");
    let rel_space = "dir with spaces/file name %.txt".to_string();
    let rel_tab = "tab\tname.txt".to_string();
    let rel_unicode = "ünïçødé/文件-☃.txt".to_string();

    write_file(&src, &rel_deep, &content("deep", 1000));
    write_file(&src, &rel_space, &content("space", 1000));
    write_file(&src, &rel_tab, &content("tab", 1000));
    write_file(&src, &rel_unicode, &content("uni", 1000));

    let vault = Vault::init(&tmp.path().join("vault")).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();

    // Rename the deep file (still deep), then snapshot again.
    let deep2 = format!("{deep}renamed leaf.txt");
    fs::rename(src.join(&rel_deep), src.join(&deep2)).unwrap();
    let v2 = vault.create_snapshot(&src, "v2").unwrap();

    let dest = tmp.path().join("restore");
    vault.restore(&v2, &dest).unwrap();
    assert_eq!(tree_map(&dest), tree_map(&src));

    let dest1 = tmp.path().join("restore1");
    vault.restore(&v1, &dest1).unwrap();
    assert!(
        dest1.join(&rel_deep).is_file(),
        "v1 deep path missing after restore"
    );
}

// ---------------------------------------------------------------------------
// 1f: source mutation DURING snapshot ---------------------------------------------------------------------------
// Mutator thread flips the first-sorted file between two same-size contents
// while the snapshot scans many filler files. Property under attack:
// the snapshot must be SELF-CONSISTENT — either create_snapshot fails
// (and HEAD is unchanged), or it succeeds and every manifest hash matches
// the bytes restore extracts. A published HEAD whose manifest hashes do
// not match its packs is the bug.
// ---------------------------------------------------------------------------
#[test]
fn mutation_during_snapshot_must_stay_self_consistent() {
    let tmp = TempDir::new("mutate");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    let content_a = content("version-AAAA", 64 * 1024);
    let content_b = content("version-BBBB", 64 * 1024);
    assert_ne!(content_a, content_b);
    assert_eq!(content_a.len(), content_b.len());
    write_file(&src, "aaa.bin", &content_a);
    // Filler files make the scan phase long enough that the pack-read of
    // aaa.bin (which happens after the full scan) races with the mutator.
    for i in 0..1500 {
        write_file(
            &src,
            &format!("filler/f{i:04}.bin"),
            &content("filler", 8192),
        );
    }

    let vault = Vault::init(&tmp.path().join("vault")).unwrap();
    // Baseline snapshot so HEAD is defined; mutate only during the attack.
    let baseline_src = tmp.path().join("baseline");
    fs::create_dir_all(&baseline_src).unwrap();
    write_file(&baseline_src, "keep.txt", &content("keep", 100));
    let v0 = vault.create_snapshot(&baseline_src, "v0").unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let aaa = src.join("aaa.bin");
    let stop_m = stop.clone();
    let (ca, cb) = (content_a.clone(), content_b.clone());
    let handle = std::thread::spawn(move || {
        let mut flip = false;
        while !stop_m.load(Ordering::SeqCst) {
            flip = !flip;
            let _ = fs::write(&aaa, if flip { &cb } else { &ca });
        }
    });

    let result = vault.create_snapshot(&src, "attack");
    stop.store(true, Ordering::SeqCst);
    handle.join().unwrap();

    match result {
        Err(_) => {
            // Snapshot aborted: HEAD must be untouched.
            assert_eq!(
                vault.head().unwrap(),
                Some(v0),
                "failed snapshot must not move HEAD"
            );
        }
        Ok(id) => {
            // Snapshot succeeded: it MUST be self-consistent. Restore and
            // check every file against the manifest hash.
            let dest = tmp.path().join("restore-attack");
            let n = vault
                .restore(&id, &dest)
                .expect("published snapshot is not self-consistent: restore failed");
            assert_eq!(n, 1501);
            // Self-consistency is the property: restored bytes must be
            // exactly what the manifest describes. (aaa.bin may be an
            // intermediate state if the snapshot caught the mutator
            // mid-rewrite — e.g. truncated — but it can never be a
            // manifest/pack mismatch, which is the pre-fix bug.)
            let restored = fs::read(dest.join("aaa.bin")).unwrap();
            let m = vault.load_manifest(&id).unwrap();
            let entry = m.entries.iter().find(|e| e.path == "aaa.bin").unwrap();
            assert_eq!(restored.len() as u64, entry.size);
            assert_eq!(
                hex_sha256(&sha256(&restored)),
                entry.sha256,
                "restored aaa.bin does not match its manifest hash"
            );
            assert!(vault.verify_snapshot(&id).is_ok());
            assert_eq!(vault.head().unwrap(), Some(id));
        }
    }
}

// ---------------------------------------------------------------------------
// 1g: duplicate snapshot of identical tree — documented behaviour
// Same vault: new id (parent differs), zero packed files.
// Fresh vault, same parent(None)+label+tree: identical id (deterministic).
// ---------------------------------------------------------------------------
#[test]
fn duplicate_snapshot_semantics() {
    let tmp = TempDir::new("dup");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "f.txt", &content("dup-content", 2000));
    let vdir = tmp.path().join("vault");
    let vault = Vault::init(&vdir).unwrap();

    let v1 = vault.create_snapshot(&src, "same-label").unwrap();
    let v1_again = vault.create_snapshot(&src, "same-label").unwrap();
    assert_ne!(
        v1, v1_again,
        "second snapshot has v1 as parent, so must be a new id"
    );
    let infos = vault.list().unwrap();
    assert_eq!(infos.len(), 2);
    assert_eq!(infos[1].parent, Some(v1.clone()));
    assert_eq!(infos[1].packed_files, 0, "identical tree must pack nothing");
    assert_eq!(infos[1].file_count, 1);

    // Fresh vault, same tree + label (parent None): deterministic same id.
    let vault2 = Vault::init(&tmp.path().join("vault2")).unwrap();
    let fresh = vault2.create_snapshot(&src, "same-label").unwrap();
    assert_eq!(
        fresh, v1,
        "same parent+label+tree must be deterministic across vaults"
    );

    // Different label in a fresh vault: different id.
    let vault3 = Vault::init(&tmp.path().join("vault3")).unwrap();
    let other_label = vault3.create_snapshot(&src, "other-label").unwrap();
    assert_ne!(other_label, v1);
}

// list() order: oldest first, seq ascending, parent chain consistent.
#[test]
fn list_order_is_deterministic_chain_order() {
    let tmp = TempDir::new("listorder");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    let vault = Vault::init(&tmp.path().join("vault")).unwrap();
    let mut ids = Vec::new();
    for i in 0..4 {
        write_file(&src, "f.txt", &content(&format!("ver{i}"), 500));
        ids.push(vault.create_snapshot(&src, &format!("s{i}")).unwrap());
    }
    let infos = vault.list().unwrap();
    assert_eq!(infos.len(), 4);
    for (idx, info) in infos.iter().enumerate() {
        assert_eq!(info.id, ids[idx]);
        assert_eq!(info.seq, idx as u64);
        if idx == 0 {
            assert_eq!(info.parent, None);
        } else {
            assert_eq!(info.parent, Some(ids[idx - 1].clone()));
        }
        assert_eq!(info.file_count, 1);
        assert!(info.pack_bytes > 0);
    }
}

// ---------------------------------------------------------------------------
// 2: corrupt manifest -> clear Err, no panic; no silent HEAD fallback
// ---------------------------------------------------------------------------
#[test]
fn corrupt_manifest_is_clear_error_not_panic() {
    let tmp = TempDir::new("corruptmanifest");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "f.txt", &content("data", 1000));
    let vdir = tmp.path().join("vault");
    let vault = Vault::init(&vdir).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();
    write_file(&src, "f.txt", &content("data-v2", 1000));
    let _v2 = vault.create_snapshot(&src, "v2").unwrap();

    let head = vault.head().unwrap().unwrap();
    let mpath = vdir
        .join("manifests")
        .join(format!("{}.manifest", head.as_str()));
    let good = fs::read(&mpath).unwrap();
    // Manifests are stored compressed (`PVZ\x01` wrapper); readers also accept
    // the plain text form, which is what the text-level tampering below edits.
    assert_eq!(&good[..4], b"PVZ\x01", "manifest should be stored compressed");
    let plain = prism_vm::execute_cluster_frame(&good[12..]).unwrap();
    fs::write(&mpath, &plain).unwrap();
    assert!(vault.load_manifest(&head).is_ok(), "plain-text manifest must stay readable");

    // Variant 0: flip bytes inside the compressed frame -> never a panic, and
    // never a different manifest. A flip can land on a bit the entropy decoder
    // never reads (for example spare bits of the final coder state), in which
    // case the frame still decodes to the identical text and the snapshot id
    // check rightly passes. Any flip that changes the decoded text must fail.
    let mut changed = 0;
    for i in (12..good.len()).step_by(41) {
        let mut f = good.clone();
        f[i] ^= 0x20;
        fs::write(&mpath, &f).unwrap();
        let decodes_identically = prism_vm::execute_cluster_frame(&f[12..])
            .map(|d| d == plain)
            .unwrap_or(false);
        let loaded = vault.load_manifest(&head);
        if decodes_identically {
            continue;
        }
        changed += 1;
        assert!(loaded.is_err(), "flipped compressed byte {i} changes the manifest and must be rejected");
    }
    assert!(changed > 0, "at least one flip must change the decoded manifest");

    // Variant A: flip a byte in the pack line (still parses, id check fails).
    let mut bad = plain.clone();
    // Locate "pack " and flip the following hex digit.
    let idx = bad.windows(5).position(|w| w == b"pack ").unwrap() + 5;
    bad[idx] = if bad[idx] == b'a' { b'b' } else { b'a' };
    fs::write(&mpath, &bad).unwrap();
    assert!(
        vault.load_manifest(&head).is_err(),
        "tampered manifest must be rejected"
    );
    assert!(vault.restore(&head, &tmp.path().join("r1")).is_err());
    assert!(
        vault.list().is_err(),
        "corrupt HEAD manifest: list must Err, not silently fall back"
    );

    // Variant B: truncated manifest.
    fs::write(&mpath, &good[..good.len() / 2]).unwrap();
    assert!(vault.load_manifest(&head).is_err());
    assert!(
        vault.restore(&v1, &tmp.path().join("r2")).is_ok(),
        "ancestor snapshot v1 must remain readable when only HEAD manifest is corrupt"
    );

    // Restore the good bytes: everything works again.
    fs::write(&mpath, &good).unwrap();
    assert!(vault.load_manifest(&head).is_ok());
    assert_eq!(vault.list().unwrap().len(), 2);
}

// ---------------------------------------------------------------------------
// 2: corrupt pack (v2 pack) -> restore Err, NO partial tree in dest
// ---------------------------------------------------------------------------
#[test]
fn corrupt_pack_restore_leaves_no_partial_tree() {
    let tmp = TempDir::new("corruptpack");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "a.txt", &content("alpha", 4000));
    write_file(&src, "b.txt", &content("bravo", 4000));
    write_file(&src, "z_last.txt", &content("zulu-v1", 4000));

    let vdir = tmp.path().join("vault");
    let vault = Vault::init(&vdir).unwrap();
    let _v1 = vault.create_snapshot(&src, "v1").unwrap();

    // v2 changes only z_last.txt -> z bytes live alone in the v2 pack and
    // sort last in the manifest. Use incompressible xorshift bytes for z
    // so its payload dominates the pack (a mid-pack byte flip then hits
    // file data, not just the index, so the pack still OPENS but
    // extraction/checksum of z fails part-way through restore).
    let z_v2: Vec<u8> = {
        let mut s: u64 = 0x9E3779B97F4A7C15;
        (0..8192)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect()
    };
    write_file(&src, "z_last.txt", &z_v2);
    let v2 = vault.create_snapshot(&src, "v2").unwrap();
    let infos = vault.list().unwrap();
    let v2_pack_id = infos[1].pack_id.clone();
    let pack_path = vdir.join("packs").join(format!("{v2_pack_id}.pzm"));
    let mut pack = fs::read(&pack_path).unwrap();
    assert!(
        pack.len() > 1000,
        "incompressible payload pack should be large, got {}",
        pack.len()
    );
    // Flip bytes well inside the payload region (40% offset: past header,
    // before the trailing index).
    let mid = pack.len() * 2 / 5;
    for i in 0..16 {
        pack[mid + i] ^= 0xFF;
    }
    fs::write(&pack_path, &pack).unwrap();

    // Destination with pre-existing unrelated sentinel + a stale file at a
    // path that IS in the snapshot.
    let dest = tmp.path().join("restore-corrupt");
    fs::create_dir_all(&dest).unwrap();
    write_file(&dest, "sentinel.txt", b"do not touch");
    write_file(&dest, "z_last.txt", b"stale previous content");

    let res = vault.restore(&v2, &dest);
    assert!(res.is_err(), "corrupt pack must fail restore, got {res:?}");

    // No partial snapshot files may appear: a.txt/b.txt must NOT have been
    // written before the failure was detected.
    assert!(
        !dest.join("a.txt").exists(),
        "partial restore: a.txt written despite failure"
    );
    assert!(
        !dest.join("b.txt").exists(),
        "partial restore: b.txt written despite failure"
    );
    // Sentinel and stale file untouched.
    assert_eq!(
        fs::read(dest.join("sentinel.txt")).unwrap(),
        b"do not touch"
    );
    assert_eq!(
        fs::read(dest.join("z_last.txt")).unwrap(),
        b"stale previous content"
    );
}

// ---------------------------------------------------------------------------
// 2: orphan (valid) pack -> gc lists it, HEAD still restores previous
// ---------------------------------------------------------------------------
#[test]
fn orphan_valid_pack_is_gc_listed_and_head_intact() {
    let tmp = TempDir::new("orphanvalid");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "f.txt", &content("data", 1000));
    let vdir = tmp.path().join("vault");
    let vault = Vault::init(&vdir).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();
    let infos = vault.list().unwrap();
    let real_pack = vdir.join("packs").join(format!("{}.pzm", infos[0].pack_id));
    let orphan = vdir.join("packs").join(format!("{}.pzm", "f".repeat(64)));
    fs::copy(&real_pack, &orphan).unwrap();

    // HEAD restore unaffected by the orphan.
    let dest = tmp.path().join("restore");
    vault.restore(&v1, &dest).unwrap();
    assert_eq!(tree_map(&dest)["f.txt"], content("data", 1000));

    let report = vault.gc_dry_run().unwrap();
    assert_eq!(report.orphan_packs, vec![orphan.clone()]);
    assert_eq!(report.retained_packs.len(), 1);
    vault.cleanup_orphans().unwrap();
    assert!(!orphan.exists());
    let dest2 = tmp.path().join("restore2");
    vault.restore(&v1, &dest2).unwrap();
    assert_eq!(tree_map(&dest2)["f.txt"], content("data", 1000));
}

// ---------------------------------------------------------------------------
// 3: hand-crafted traversal manifest must be rejected, nothing written out
// ---------------------------------------------------------------------------
fn craft_manifest(vdir: &Path, path_field: &str, pack_path_field: &str, label: &str) -> SnapshotId {
    let pack_id = "a".repeat(64);
    let sha = hex_sha256(&sha256(b"evil-content"));
    let text = format!(
        "PRISM_VAULT_MANIFEST_V1\nparent -\nlabel {label}\npack {pack_id}\nfiles 1\npacked_files 0\nF {sha} 420 12 0 {pack_id} {pack_path_field} {path_field}\n"
    );
    let bytes = text.into_bytes();
    let mut v = vec![0u8; 32];
    v.extend_from_slice(&bytes);
    let id_str = hex_sha256(&sha256(&v));
    fs::write(
        vdir.join("manifests").join(format!("{id_str}.manifest")),
        &bytes,
    )
    .unwrap();
    id_str.parse().unwrap()
}

#[test]
fn handcrafted_traversal_manifest_rejected() {
    let tmp = TempDir::new("traversal");
    let vdir = tmp.path().join("vault");
    let vault = Vault::init(&vdir).unwrap();
    let pack_ok = "a".repeat(64);

    let cases: Vec<(&str, &str)> = vec![
        ("../evil.txt", "ok.txt"),        // dotdot in logical path
        ("a/../../evil.txt", "ok.txt"),   // nested traversal
        ("/abs/evil.txt", "ok.txt"),      // absolute path
        ("good.txt", "../evil_pack.txt"), // traversal in pack_path
        ("good.txt", "/abs/pack.txt"),    // absolute pack_path
        ("a//b.txt", "ok.txt"),           // empty segment
        ("./evil.txt", "ok.txt"),         // dot segment
    ];
    for (i, (path_field, pack_field)) in cases.iter().enumerate() {
        let id = craft_manifest(
            &vdir,
            path_field,
            &pack_field.replace(&pack_ok, &pack_ok),
            &format!("evil{i}"),
        );
        let dest = tmp.path().join(format!("restore{i}"));
        let res = vault.restore(&id, &dest);
        assert!(
            res.is_err(),
            "traversal manifest {path_field:?}/{pack_field:?} must be rejected"
        );
        // Nothing may have been written outside dest, nor inside it.
        assert!(
            !tmp.path().join("evil.txt").exists(),
            "traversal wrote outside dest"
        );
        assert!(!tmp.path().join("evil_pack.txt").exists());
        if dest.exists() {
            assert!(
                tree_map(&dest).is_empty(),
                "rejected manifest left files in dest"
            );
        }
        assert!(vault
            .export_pzm(&id, &tmp.path().join(format!("exp{i}.pzm")))
            .is_err());
    }
}

// ---------------------------------------------------------------------------
// 3b: symlinked destination components must not redirect writes outside
// ---------------------------------------------------------------------------
#[test]
#[cfg(unix)]
fn restore_refuses_symlink_ancestor_in_dest() {
    let tmp = TempDir::new("symlinkancestor");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "link/pwned.txt", &content("pwned", 200));
    let vault = Vault::init(&tmp.path().join("vault")).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();

    let outside = tmp.path().join("outside");
    fs::create_dir_all(&outside).unwrap();
    let dest = tmp.path().join("restore");
    fs::create_dir_all(&dest).unwrap();
    std::os::unix::fs::symlink(&outside, dest.join("link")).unwrap();

    let res = vault.restore(&v1, &dest);
    assert!(
        res.is_err(),
        "restore through symlinked ancestor must be refused"
    );
    assert!(
        !outside.join("pwned.txt").exists(),
        "restore wrote outside dest via symlink"
    );
}

#[test]
#[cfg(unix)]
fn restore_does_not_follow_final_symlink() {
    let tmp = TempDir::new("symlinkfinal");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "entry.txt", &content("snapshot-bytes", 300));
    let vault = Vault::init(&tmp.path().join("vault")).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();

    let victim = tmp.path().join("victim.txt");
    fs::write(&victim, b"original victim").unwrap();
    let dest = tmp.path().join("restore");
    fs::create_dir_all(&dest).unwrap();
    std::os::unix::fs::symlink(&victim, dest.join("entry.txt")).unwrap();

    vault.restore(&v1, &dest).unwrap();
    assert_eq!(
        fs::read(&victim).unwrap(),
        b"original victim",
        "restore followed final symlink and overwrote file outside dest"
    );
    assert!(
        !dest.join("entry.txt").is_symlink(),
        "dest entry should be a regular file after restore"
    );
    assert_eq!(
        fs::read(dest.join("entry.txt")).unwrap(),
        content("snapshot-bytes", 300)
    );
}

// Backslash in a Unix filename must be rejected loudly, not silently
// mangled into a subdirectory path.
#[test]
#[cfg(unix)]
fn backslash_filename_rejected_not_mangled() {
    let tmp = TempDir::new("backslash");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "back\\slash.txt", &content("bs", 200));
    let vault = Vault::init(&tmp.path().join("vault")).unwrap();
    let res = vault.create_snapshot(&src, "bs");
    assert!(
        res.is_err(),
        "filename containing backslash must be rejected, not mangled (got {res:?})"
    );
    let msg = format!("{}", res.unwrap_err());
    assert!(
        msg.contains("backslash"),
        "rejection must name the cause (backslash), got: {msg}"
    );
    assert!(
        vault.head().unwrap().is_none(),
        "rejected snapshot must not move HEAD"
    );
}

// ---------------------------------------------------------------------------
// 4: verify_snapshot — self-consistency API
// ---------------------------------------------------------------------------
#[test]
fn verify_snapshot_checks_pack_contents_against_manifest() {
    let tmp = TempDir::new("verify");
    let src = tmp.path().join("project");
    fs::create_dir_all(&src).unwrap();
    write_file(&src, "a.txt", &content("alpha", 3000));
    write_file(&src, "d/b.txt", &content("bravo", 3000));
    let vdir = tmp.path().join("vault");
    let vault = Vault::init(&vdir).unwrap();
    let v1 = vault.create_snapshot(&src, "v1").unwrap();

    // v2 changes one file: verification must span both packs.
    write_file(&src, "d/b.txt", &content("bravo-v2", 3000));
    let v2 = vault.create_snapshot(&src, "v2").unwrap();

    let report = vault.verify_snapshot(&v2).unwrap();
    assert_eq!(report.snapshot_id, v2);
    assert_eq!(report.files_checked, 2);
    assert_eq!(
        report.packs_checked, 2,
        "v2 manifest references v1+v2 packs"
    );
    assert_eq!(report.logical_bytes, 6000);

    let report1 = vault.verify_snapshot(&v1).unwrap();
    assert_eq!(report1.files_checked, 2);
    assert_eq!(report1.packs_checked, 1);

    // Empty snapshot verifies too (own empty pack must exist).
    let empty_src = tmp.path().join("empty-src");
    fs::create_dir_all(&empty_src).unwrap();
    let evault = Vault::init(&tmp.path().join("vault-empty")).unwrap();
    let eid = evault.create_snapshot(&empty_src, "empty").unwrap();
    let ereport = evault.verify_snapshot(&eid).unwrap();
    assert_eq!(ereport.files_checked, 0);
    assert_eq!(ereport.packs_checked, 1);

    // Truncated v2 pack -> verify must fail (not silently pass).
    let infos = vault.list().unwrap();
    let v2_pack = vdir.join("packs").join(format!("{}.pzm", infos[1].pack_id));
    let good = fs::read(&v2_pack).unwrap();
    fs::write(&v2_pack, &good[..good.len() / 2]).unwrap();
    assert!(
        vault.verify_snapshot(&v2).is_err(),
        "truncated pack must fail verification"
    );
    // v1 does not reference the v2 pack and still verifies.
    assert!(vault.verify_snapshot(&v1).is_ok());

    // Missing pack -> MissingPack-style clear error.
    fs::write(&v2_pack, &good).unwrap();
    fs::remove_file(&v2_pack).unwrap();
    let err = vault.verify_snapshot(&v2).unwrap_err();
    assert!(format!("{err}").contains("pack not found"), "got: {err}");

    // Unknown snapshot id -> error, not panic.
    let bogus: SnapshotId = "1".repeat(64).parse().unwrap();
    assert!(vault.verify_snapshot(&bogus).is_err());
}

// SnapshotId parsing sanity used by traversal test helper.
#[test]
fn snapshot_id_roundtrip() {
    let id: SnapshotId = "AB".repeat(32).parse().unwrap();
    assert_eq!(id.as_str(), "ab".repeat(32));
}
