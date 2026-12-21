# Prism Mac Safety & Metadata Fidelity Matrix

- **Date (UTC):** `2026-12-21T15:49:48Z`
- **Prism binary:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/release/prism` (`prism 1.1.0 (PZM v1)`)
- **Git HEAD:** `7449e62`
- **Fixture root:** `/tmp/prism-mac-fidelity-postfix` (disposable, source moved aside during unpack verification)
- **Filesystem:** macOS APFS (default case-insensitive, checked empirically)

## Summary Matrix

| Feature | Pack | Verify | Unpack | Verdict | Key Diffs / Evidence |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `01_regular_and_names` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 3} |
| `02_empty_dirs` | PASS | PASS | PASS | **SUPPORTED_EXACT** | Empty dir preservation, mode 0700, mtime 1650000000 |
| `03_resource_fork` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 1, 'resource_fork': 1} |
| `04_xattrs` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 1, 'xattr': 2} |
| `05_finder_tags` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 1, 'finder_tags': 1} |
| `06_modes_and_exec` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'non_empty_dir_mode': 1, 'file_mtime_ns': 4} |
| `07_timestamps` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'non_empty_dir_mtime_sec': 1, 'file_mtime_ns': 2, 'symlink_mtime_sec': 1, 'file_mtime_sec': 1} |
| `08_acls` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 1, 'acl': 1} |
| `09_symlinks` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 2} |
| `10_hardlinks` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 3, 'hardlink_group': 1} |
| `11_sparse_file` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 1, 'sparse_deallocated': 1} |
| `12_app_bundle` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'xattr': 1, 'file_mtime_ns': 3} |
| `13_unicode_nfd_nfc` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'file_mtime_ns': 2} |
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
