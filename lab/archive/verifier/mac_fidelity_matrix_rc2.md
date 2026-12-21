# Prism Mac Safety & Metadata Fidelity Matrix

- **Date (UTC):** `2026-12-21T19:41:18Z`
- **Prism binary:** `target/release/prism` (`prism 1.1.0 (PZM v1)`)
- **Git HEAD:** `b338510`
- **Fixture root:** `/tmp/prism-mac-fidelity-rc2-fixed` (disposable, source moved aside during unpack verification)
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

## Empirical Findings Summary (Generated Dynamically from Results)

- **Exact round-trip (`SUPPORTED_EXACT`):** **`12/15`** cases passed byte, structure, and metadata verification identically.
- **Bytes/structure OK with metadata gap:** `['08_acls']`.
- **Non-empty dir modes/mtimes (`06_modes_and_exec`, `07_timestamps`):** `SUPPORTED_EXACT` / `SUPPORTED_EXACT`.
- **Extended attributes, Finder tags, Resource Forks (`03_resource_fork`, `04_xattrs`, `05_finder_tags`):** `SUPPORTED_EXACT` / `SUPPORTED_EXACT` / `SUPPORTED_EXACT` (transient OS `com.apple.provenance` ignored on APFS).
- **Hardlinks (`10_hardlinks`) & Sparse files (`11_sparse_file`):** `SUPPORTED_EXACT` / `SUPPORTED_EXACT`.
- **macOS ACLs (`08_acls`):** `BYTES_AND_STRUCTURE_OK_METADATA_LOST` (ACLs are not stored in `.pzm` `PMX1`; `--strict-mac-meta` rejects ACL-bearing trees loudly with exit code `1`).
- **Case-insensitive APFS collisions (`14_apfs_case_collision`):** `REJECTED_OR_BOTH_KEPT` (default unpack refuses collision rather than silently overwriting).
- **Special files / FIFOs (`15_special_fifo`):** `PACK_FAILED` (rejected loudly on pack rather than silently skipped).
- **Note on `.tar`/`.zip` export:** `export_archive_to_tar` / `export_archive_to_zip` are separate portable paths and should be verified independently if macOS extended metadata preservation is required during export.
