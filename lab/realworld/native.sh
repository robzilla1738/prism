#!/usr/bin/env bash
# GitHub Actions only. Export the pinned comparison libraries to later steps.
set -euo pipefail
prefix="$RUNNER_TEMP/native"
cd "$RUNNER_TEMP"
curl -fsSL --retry 3 https://codeload.github.com/google/brotli/tar.gz/refs/tags/v1.2.1 -o br.tgz
curl -fsSL --retry 3 https://codeload.github.com/facebook/zstd/tar.gz/refs/tags/v1.6.0 -o zs.tgz
echo "98d35d11a78dc453aebb7d10c3748f3f73ff78c8267c0dc697b8631f67bf7e8f  br.tgz" | sha256sum -c -
echo "289bb207935e5b4f241239f9832e665fa6b9636c3f87f479e125371e13842b8e  zs.tgz" | sha256sum -c -
tar xzf br.tgz
tar xzf zs.tgz
cmake -S brotli-1.2.1 -B br -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib -DBROTLI_BUILD_TOOLS=OFF
cmake --build br --parallel 4 --target install
make -C zstd-1.6.0/lib -j4 PREFIX="$prefix" install
{
  echo "PKG_CONFIG_PATH=$prefix/lib/pkgconfig"
  echo "LD_LIBRARY_PATH=$prefix/lib"
} >> "$GITHUB_ENV"
