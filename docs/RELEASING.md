# Releasing the Prism developer preview

The preview is for experimentation, benchmark replication, and interoperability
work. It is not a production backup or security certification. A push to a
private repository does not publish the preview.

## Before making anything public

1. **Confirm release authority.** Obtain the rights holder's approval to
   distribute the imported source and subsequent contributions under
   Apache-2.0. Keep applicable attribution and notices. A `LICENSE` file
   and Cargo package declarations do not establish who owns the code.
2. **Use the public history.** This project was published from a reviewed
   source snapshot, which includes the [synthetic demo](../samples/README.md)
   but not the original private Git history. Build releases from the public
   history. Removing or replacing a file in a later commit does not remove
   it from earlier commits.
3. **Set up private disclosure.** Enable a private advisory channel on the
   public forge or publish a maintainer-approved private reporting address.
   Verify that reports can be submitted and that someone will receive them;
   update [SECURITY.md](../SECURITY.md) with the working route.
4. **Verify the candidate.** Run `bash lab/verify.sh` on Linux and run the
   README quick start from the exact source you intend to distribute. The
   [Verify workflow](../.github/workflows/verify.yml) runs the full checks
   on GitHub. Keep benchmark claims tied to a measured corpus and commit.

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

In the release notes, distinguish the v1.1.0 software from the [v1 `.pzm` wire
format](../SPEC.md) and the [draft v2 format](V2-SPEC.md). Keep the known
limits explicit: no independent security audit or unaffiliated decoder,
no Vault encryption at rest, and no claim of general compression superiority
from the current synthetic results.
