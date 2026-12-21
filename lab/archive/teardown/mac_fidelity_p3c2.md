# Prism Mac Safety & Metadata Fidelity Matrix

- **Date (UTC):** `2026-12-21T18:37:08Z`
- **Prism binary:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/release/prism` (`prism 1.1.0 (PZM v1)`)
- **Git HEAD:** `4f38933`
- **Fixture root:** `/tmp/prism-mac-fidelity-p3c2` (disposable, source moved aside during unpack verification)
- **Filesystem:** macOS APFS (default case-insensitive, checked empirically)

## Summary Matrix

| Feature | Pack | Verify | Unpack | Verdict | Key Diffs / Evidence |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `01_regular_and_names` | PASS | PASS | PASS | **SUPPORTED_EXACT** | Spaces, parens, emoji, zero-byte file, nested dirs |
| `02_empty_dirs` | PASS | PASS | PASS | **SUPPORTED_EXACT** | Empty dir preservation, mode 0700, mtime 1650000000 |
| `03_resource_fork` | PASS | PASS | PASS | **SUPPORTED_EXACT** | macOS com.apple.ResourceFork (1408 B) |
| `04_xattrs` | PASS | PASS | PASS | **SUPPORTED_EXACT** | Custom user.prism.note + com.apple.quarantine xattrs |
| `05_finder_tags` | PASS | PASS | PASS | **SUPPORTED_EXACT** | Binary plist Finder tags xattr |
| `06_modes_and_exec` | PASS | PASS | PASS | **SUPPORTED_EXACT** | 0755 exec, 0444 ro, 0600 private, non-empty dir 0700 |
| `07_timestamps` | PASS | PASS | PASS | **SUPPORTED_EXACT** | Sub-second mtime_ns, pre-1970 negative mtime, non-empty dir mtime |
| `08_acls` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'acl': 1} |
| `09_symlinks` | PASS | PASS | PASS | **SUPPORTED_EXACT** | Relative, directory, and dangling symlinks |
| `10_hardlinks` | PASS | PASS | PASS | **SUPPORTED_EXACT** | 3 hardlinks sharing one inode (9216 B logical) |
| `11_sparse_file` | PASS | PASS | PASS | **SUPPORTED_EXACT** | 16 MiB logical sparse file with 16 MiB hole |
| `12_app_bundle` | PASS | PASS | PASS | **SUPPORTED_EXACT** | .app bundle with exec Mach-O stub, framework symlinks, bundle xattr |
| `13_unicode_nfd_nfc` | PASS | PASS | PASS | **SUPPORTED_EXACT** | Separate NFD and NFC filenames preserved verbatim |
| `14_apfs_case_collision` | PASS | PASS | FAIL | **REJECTED_OR_BOTH_KEPT** | on_disk=[] content=None warn=True |
| `15_special_fifo` | FAIL | FAIL | FAIL | **PACK_FAILED** | Named pipe (FIFO) alongside regular file |

## Findings on Silent Drops & Lossy Paths

- **Non-empty directory modes and mtimes:** `collect_paths_sorted` only emits `EmptyDir` entries; parent dirs are recreated with default umask and current time.
- **Extended attributes (`xattr`), Finder tags (`_kMDItemUserTags`), and Resource Forks (`com.apple.ResourceFork`):** Completely omitted during pack and unpack.
- **macOS ACLs & BSD flags (`chflags`):** Completely omitted.
- **Hardlinks:** Flattened into independent regular files; inode sharing is lost (also costs extra archive/restore bytes if un-deduped).
- **Sparse files:** Tested empirically below (`st_blocks * 512` vs `st_size`). `prism` reads logical bytes with `fs::read` / buffered `Read`, never probes `SEEK_HOLE`/`SEEK_DATA`, and writes dense files via `fs::write` (no hole punching). Note: APFS itself may allocate or deallocate holes depending on `ftruncate` vs `seek+write`.
- **Timestamps:** Sub-second `mtime_ns` is truncated to integer seconds; pre-1970 negative mtimes are clamped to `0` (left at current time on restore); symlink mtimes are never restored.
- **Special files (FIFO/socket/device):** Silently skipped during `collect_paths_sorted` with exit code 0.
- **Case-insensitive APFS collisions:** Check case `14_apfs_case_collision` above — unpack writes both entries into one inode and emits a warning on stderr (exit code 0) rather than failing or renaming cleanly.
- **Export paths (`.tar`/`.zip`):** `export_archive_to_tar` / `export_archive_to_zip` also omit xattrs, Finder tags, resource forks, ACLs, hardlinks, and non-empty directory metadata because `.pzm` v1 does not store them.
