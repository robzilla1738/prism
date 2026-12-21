# Releasing the Prism developer preview

The preview is for experimentation, benchmark replication, and interoperability
work. It is not a production backup or security certification. The source is public. A tagged release is a separate step.

## Before publishing a release

1. **Confirm release authority.** Obtain the rights holder's approval to
   distribute the imported source and subsequent contributions under
   Apache-2.0. Keep applicable attribution and notices. A `LICENSE` file
   and Cargo package declarations do not establish who owns the code.
2. **Use the public history.** This project was published from a reviewed
   source snapshot, which includes the [synthetic demo](../samples/README.md)
   but not the original private Git history. Build releases from the public
   history. Removing or replacing a file in a later commit does not remove
   it from earlier commits.
3. **Set up private disclosure.** Confirm that the [private advisory channel](https://github.com/robzilla1738/prism/security/advisories/new) remains enabled.
   Verify that reports reach the maintainer. Keep [SECURITY.md](../SECURITY.md) current.
4. **Verify the candidate.** Run `bash lab/verify.sh` on Linux and run the
   README quick start from the exact source you intend to distribute. The
   [Verify workflow](../.github/workflows/verify.yml) runs conformance on
   Ubuntu and a separate ARM64 subset for the LZX library and CLI stream tests.
   Check both jobs on the release commit.
5. **Verify performance claims separately.** Record the source revision,
   corpus hashes, codec versions and settings, raw measurements and byte-for-byte
   round trips. Include any losses. The [cross-arch benchmark](../.github/workflows/bench_v7.yml),
   [rain](../.github/workflows/rain.yml), and [speed](../.github/workflows/speed.yml)
   workflows require manual runs.
   Use a checkout with history for the speed comparison against a prior commit.

## Prepare a source snapshot

From a clean checkout of the reviewed commit:

```bash
git archive --format=tar.gz --prefix=prism-preview/ \
  --output=../prism-preview.tar.gz HEAD
tar -tzf ../prism-preview.tar.gz
```

Inspect the resulting file list (including fixtures and generated data such as
the [conformance vectors](conformance-vectors.json)), and run the release checks
from an extracted copy. The archive includes the tracked tree at `HEAD`, not
its history. It is not a substitute for checking the files in that tree.

## Release notes

Record the commit and package versions separately from format versions.
The CLI package is 1.1.0, while `prism-lzx` and `prism-search` are 0.1.0. The [archive specification](../SPEC.md)
includes frozen 1.2 additions. Call out features older readers reject,
including Argon2id encrypted archives, `DctAdaptive` and `Spliced`.
Describe [PZS streams](STREAMS.md) separately, including their version,
resource requirements and checksum coverage. [Archive v2](V2-SPEC.md)
remains a draft. **Living Weights** MLX/Metal research lives on separate
suspended branches and is excluded from `main` releases (see
[RESEARCH-INDEX.md](RESEARCH-INDEX.md)).

Link the [security policy](../SECURITY.md) and [web reader limits](../web/MATRIX.md).
Prism is a source preview with no prebuilt signed binaries and no independent
security audit. Optional Vault `PVAE\x01` encryption (`--key-file`, requiring
`--v7` or `--ultra`) seals packs, manifests, and `.prism/search/` sidecars,
while auxiliary metadata (`stat_cache`, `chunks.idx`/`chunks.wal`, `sim.idx`,
`commit.wal` `index_entries` paths, `pins.manifest`, `HEAD`, `cdc.conf`,
`vault.keymeta`), `PrismDrive` hot files, and `vault export` `.pzm` output
remain unencrypted (see [SECURITY.md](../SECURITY.md)).
Distinguish synthetic fixtures from public data, identify shared schemas and
limit benchmark conclusions to the tested workloads and settings.
Confirm `.github/workflows/verify.yml` runs offline with zero AI model-weight
downloads; manual workflows (`bench_v7.yml`, `rain.yml`, `speed.yml`) fetch
only public non-model datasets.
