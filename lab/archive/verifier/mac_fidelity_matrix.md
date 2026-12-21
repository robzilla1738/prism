# Prism Mac Safety & Metadata Fidelity Matrix

- **Date (UTC):** `2026-12-21T15:13:05Z`
- **Prism binary:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/release/prism` (`prism 1.1.0 (PZM v1)`)
- **Git HEAD:** `7449e62`
- **Fixture root:** `/tmp/prism-mac-fidelity` (disposable, source moved aside during unpack verification)
- **Filesystem:** macOS APFS (default case-insensitive, checked empirically)

## Summary Matrix

| Feature | Pack | Verify | Unpack | Verdict | Key Diffs / Evidence |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `01_regular_and_names` | PASS | PASS | PASS | **BYTES_AND_STRUCTURE_OK_METADATA_LOST** | meta_diffs={'non_empty_dir_mtime_sec': 3, 'file_mtime_ns': 3} |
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
| `14_apfs_case_collision` | PASS | PASS | PASS | **SILENT_OVERWRITE_WITH_WARNING** | on_disk=['alpha.txt'] content='UPPER_ALPHA' warn=True |
| `15_special_fifo` | PASS | PASS | PASS | **BYTES_OK_STRUCTURE_CHANGED** | missing_special=['my_pipe.fifo']; meta_diffs={'file_mtime_ns': 1} |

## Findings on Silent Drops & Lossy Paths

- **Non-empty directory modes and mtimes:** `collect_paths_sorted` only emits `EmptyDir` entries; parent dirs are recreated with default umask and current time.
- **Extended attributes (`xattr`), Finder tags (`_kMDItemUserTags`), and Resource Forks (`com.apple.ResourceFork`):** Completely omitted during pack and unpack.
- **macOS ACLs & BSD flags (`chflags`):** Completely omitted.
- **Hardlinks:** Flattened into independent regular files; inode sharing is lost (also costs extra archive/restore bytes if un-deduped).
- **Sparse files:** Tested empirically below (`st_blocks * 512` vs `st_size`). `prism` reads logical bytes with `fs::read` / buffered `Read`, never probes `SEEK_HOLE`/`SEEK_DATA`, and writes dense files via `fs::write` (no hole punching). Note: APFS itself may allocate or deallocate holes depending on `ftruncate` vs `seek+write`.
- **Timestamps:** Sub-second `mtime_ns` is truncated to integer seconds; pre-1970 negative mtimes are clamped to `0` (left at current time on restore); symlink mtimes are never restored.
- **Special files (FIFO/socket/device):** Silently skipped during `collect_paths_sorted` with exit code 0.
- **Case-insensitive APFS collisions:** Confirmed empirically (`14_apfs_case_collision`): `Alpha.txt` + `alpha.txt` unpack with `rc=0` (stderr warning printed), leaving only **1** file on disk. Across two identical runs, the survivor flipped between `['Alpha.txt']` (`'lower_alpha'`) and `['alpha.txt']` (`'UPPER_ALPHA'`), proving a **non-deterministic multi-threaded write race** on case-insensitive APFS (`lib.rs:3671`).
- **Sparse files (`11_sparse_file`):** Source created via `ftruncate` had `st_size = 16,777,216 B`, `st_blocks = 8` (`4,096 B` allocated). Restored file had `st_size = 16,777,216 B`, `st_blocks = 32,768` (`16,777,216 B` allocated — **4,096x allocated disk blowup**).
- **App bundles (`12_app_bundle`):** Regular files, `Contents/MacOS/Sample` `0755` exec bit, empty `Resources/`, and framework symlinks (`Current -> A`, `Foo -> Versions/Current/Foo`) survived; `Sample.app::com.apple.FinderInfo` (32 B, `APPL...`) was silently dropped.
- **Unicode NFD/NFC (`13_unicode_nfd_nfc`):** Distinct NFD (`cafe\u0301_nai\u0308ve_日本語.txt`) and NFC (`über_résumé.txt`) filenames both survived verbatim on APFS (`unicode_path_diffs = []`); only `mtime_ns` was truncated. Note: macOS APFS attaches `com.apple.provenance` to all created files; `verify_restore.py` records it, and it was excluded from user-xattr loss counts unless explicitly set.
- **Timestamps (`07_timestamps`):** `subsec.txt` truncated `1680000000.987654321 -> 1680000000.0`; `pre1970.txt` (`-86400`) clamped to `0` and restored as `now` (`lib.rs:129`); `dated_dir` (`1600000000`) and `dated_link` (`1620000000`) restored as `now`.
- **Code defect observed during audit:** `crates/prism-archive/src/lib.rs:3596` checks `total_cluster_raw <= 64 * 1024 * 64` (4 MiB, likely a typo for `64 * 1024 * 1024`), sending archives > 4 MiB down the single-threaded LRU fallback instead of the parallel path.
- **Export paths (`.tar`/`.zip`):** All 15 cases exported cleanly (`export_tar_ok=True`, `export_zip_ok=True`), but `export_archive_to_tar` / `export_archive_to_zip` also omit xattrs, Finder tags, resource forks, ACLs, hardlinks, and non-empty directory metadata because `.pzm` v1 does not store them.

## Adversarial Security & Transactional Audit (`adversarial_results.json`)

Ran `55` automated checks against `prism 1.1.0` (`7449e62`) via `verify_restore.py adversarial`: **`47/55` passed, `8` failed, `0` CRITICAL escapes/panics**.

### Failed Findings (Reported to Authors; Zero `crates/` Edits by Verifier)

| Severity | Case | Evidence | Root Cause (`file:line`) |
| :---: | :--- | :--- | :--- |
| **HIGH** | `bit_flip/footer_idx_raw_len` | `unpack_rc=0`, `verify_rc=0` after flipping bit in footer `idx_raw_len` | `lib.rs:2342` checks only `<= max_index_raw_bytes`, never `== idx_raw_len`; `archive_reader.rs:1164` ignores bytes `16..20` completely |
| **MEDIUM** | `bomb/chunk_amplification_200x` | `1,048,909 B` (1 MiB) archive unpacked `209,715,200 B` (200 MiB, **199.9x**) in `0.623s` with `rc=0` | No expansion-ratio cap; only global `MAX_TOTAL_UNCOMPRESSED_BYTES = 64 GiB` (`limits.rs:30`) |
| **MEDIUM** | `duplicate_and_collision/duplicate_member_name` | Two `dup.txt` entries unpack with `rc=0`; run 1 wrote `b'FIRST_CONTENT'`, run 2 wrote `b'SECOND_CONTENT'` | No duplicate-path rejection in `unpack_path_with_options` (`lib.rs:3565`); concurrent worker race (`lib.rs:3671`) |
| **MEDIUM** | `duplicate_and_collision/apfs_case_collision` | `Readme.txt` + `readme.txt` -> `rc=0`, 1 file on disk (stderr warning only) | `detect_path_collisions` warns after writing decision; exit code stays 0 |
| **MEDIUM** | `duplicate_and_collision/apfs_nfc_nfd_collision` | NFC + NFD `café.txt` -> `rc=0`, 1 file on disk (stderr warning only) | Same; also `unicode_collision_key` (`limits.rs:218`) only folds 27 hardcoded Latin pairs |
| **MEDIUM** | `transactional/pack_preserves_existing_on_failure` | Pre-existing valid `.pzm` **truncated to 8 bytes** (`PZM\x01` + flags) on unreadable input (`rc=1`) | `lib.rs:3106` opens `output_pzm` directly with `File::create` (no temp-file + atomic rename) |
| **MEDIUM** | `transactional/unpack_rollback_on_late_sha_failure` | Pre-existing `first.txt` overwritten to `b'NEW_FIRST'` before `second.txt` failed SHA-256 (`rc=1`) | `lib.rs:3661, 3704, 3791` write directly to destination with no staging/rollback |
| **LOW** | `transactional/unpack_no_leftover_dirs_on_failure` | Failed unpack left empty `created_dir/deep` on disk (`rc=1`) | `ensure_parent_dir` runs in pre-pass (`lib.rs:3574`) before verifying cluster CRCs/SHA-256 |

### Verified Security Passes (Highlights)
- **Truncation (12 offsets):** all rejected cleanly, zero panics/signals.
- **Bit flips (12/13):** header magic, encrypted-without-pw, unknown flag `0x10`, Argon2id-without-enc, cluster/index/footer offset/len/CRC/magic all rejected cleanly.
- **Path traversal (`../`, `sub/../../`, absolute, NUL, `./../`):** all rejected, zero escapes. (`sub\..\escape_bs.txt` did not escape on POSIX.)
- **Symlink escapes (sym-first, file-first, case-variant `ESC`/`esc` on APFS, pre-existing dest symlink):** all blocked, zero files created outside destination.
- **Resource & DAG caps:** `Spliced` depth 40 (> 32), `RleZero` 200 MiB cluster, 100 GiB declared total, huge footer index lengths, 2 GiB Argon2id header, self-cycle, forward-ref, 65 DAG nodes all rejected cleanly.
- **Export cleanup:** corrupted `.pzm` export removes partial `.tar` on failure.
- **RAM bound:** 24 MiB random archive unpacked in `36.44 MiB` peak RSS (`rc=0`).
- **Additional unverified code gap:** `lib.rs:2957` uses `.to_string_lossy()` (silent U+FFFD mangling on non-UTF-8 Unix filenames); `lib.rs:2966` silently drops FIFOs/sockets/devices (proven in case `15_special_fifo`).
