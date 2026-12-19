#!/usr/bin/env python3
"""Zero-dependency Python 3 ctypes wrapper and runnable demo for libprism_ffi."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

PRISM_OK = 0
PRISM_ERR_ARG = 1
PRISM_ERR_IO = 2
PRISM_ERR_CORRUPT = 3
PRISM_ERR_AUTH = 4
PRISM_ERR_LIMIT = 5
PRISM_ERR_RANGE_UNSUPPORTED = 6
PRISM_ERR_NOT_FOUND = 7
PRISM_ERR_PANIC = 8

PRISM_RANGE_PARTIAL = 1
PRISM_RANGE_FULL_RECONSTRUCTION = 2

PRISM_PROFILE_FAST = 0
PRISM_PROFILE_BALANCED = 1
PRISM_PROFILE_DENSE = 2
PRISM_PROFILE_SEEKABLE = 3


class PrismError(RuntimeError):
    """Raised when a libprism_ffi call returns a non-zero status code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"PrismError({code}): {message}")
        self.code = code
        self.message = message


class _PrismBuffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
    ]


class PrismLimits(ctypes.Structure):
    _fields_ = [
        ("max_index_frame_bytes", ctypes.c_uint64),
        ("max_index_raw_bytes", ctypes.c_uint64),
        ("max_files", ctypes.c_uint64),
        ("max_path_bytes", ctypes.c_uint64),
        ("max_symlink_target_bytes", ctypes.c_uint64),
        ("max_cluster_comp_bytes", ctypes.c_uint64),
        ("max_cluster_uncomp_bytes", ctypes.c_uint64),
        ("max_parity_stripe_bytes", ctypes.c_uint64),
        ("max_total_uncompressed_bytes", ctypes.c_uint64),
    ]


def _default_lib_path() -> Path:
    if env := os.environ.get("PRISM_FFI_LIB"):
        return Path(env)
    repo_root = Path(__file__).resolve().parents[3]
    names = {
        "darwin": "libprism_ffi.dylib",
        "win32": "prism_ffi.dll",
    }
    lib_name = names.get(sys.platform, "libprism_ffi.so")
    for profile in ("release", "debug"):
        candidate = repo_root / "target" / profile / lib_name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {lib_name}; build with `cargo build --release -p prism-ffi` "
        "or set PRISM_FFI_LIB."
    )


class PrismLib:
    """Thin ctypes binding around libprism_ffi."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        path = Path(lib_path) if lib_path else _default_lib_path()
        self._lib = ctypes.CDLL(str(path))
        self._bind()

    def _bind(self) -> None:
        lib = self._lib
        lib.prism_ffi_version.argtypes = []
        lib.prism_ffi_version.restype = ctypes.c_char_p

        lib.prism_last_error.argtypes = []
        lib.prism_last_error.restype = ctypes.c_char_p

        lib.prism_default_limits.argtypes = [ctypes.POINTER(PrismLimits)]
        lib.prism_default_limits.restype = ctypes.c_int32

        lib.prism_open_file.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(PrismLimits),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.prism_open_file.restype = ctypes.c_int32

        lib.prism_open_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.POINTER(PrismLimits),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.prism_open_memory.restype = ctypes.c_int32

        lib.prism_close.argtypes = [ctypes.c_void_p]
        lib.prism_close.restype = None

        lib.prism_file_count.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.prism_file_count.restype = ctypes.c_int32

        lib.prism_inspect_json.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PrismBuffer)]
        lib.prism_inspect_json.restype = ctypes.c_int32

        lib.prism_extract_file.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(_PrismBuffer),
        ]
        lib.prism_extract_file.restype = ctypes.c_int32

        lib.prism_extract_by_path.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(_PrismBuffer),
        ]
        lib.prism_extract_by_path.restype = ctypes.c_int32

        lib.prism_read_range.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(_PrismBuffer),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.prism_read_range.restype = ctypes.c_int32

        lib.prism_verify_all.argtypes = [ctypes.c_void_p]
        lib.prism_verify_all.restype = ctypes.c_int32

        lib.prism_pack_path.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        lib.prism_pack_path.restype = ctypes.c_int32

        lib.prism_buf_free.argtypes = [ctypes.POINTER(_PrismBuffer)]
        lib.prism_buf_free.restype = None

    def _check(self, code: int) -> None:
        if code != PRISM_OK:
            msg = (self._lib.prism_last_error() or b"").decode("utf-8", errors="replace")
            raise PrismError(code, msg)

    def _take_buffer(self, buf: _PrismBuffer) -> bytes:
        try:
            if not buf.data or buf.len == 0:
                return b""
            return ctypes.string_at(buf.data, buf.len)
        finally:
            self._lib.prism_buf_free(ctypes.byref(buf))

    def version(self) -> str:
        return self._lib.prism_ffi_version().decode("utf-8")

    def default_limits(self) -> PrismLimits:
        lim = PrismLimits()
        self._check(self._lib.prism_default_limits(ctypes.byref(lim)))
        return lim

    def pack_path(
        self,
        input_path: str | os.PathLike[str],
        output_path: str | os.PathLike[str],
        profile: int = PRISM_PROFILE_BALANCED,
        passphrase: Optional[str] = None,
        parity: bool = False,
    ) -> None:
        c_pass = passphrase.encode("utf-8") if passphrase is not None else None
        self._check(
            self._lib.prism_pack_path(
                os.fspath(input_path).encode("utf-8"),
                os.fspath(output_path).encode("utf-8"),
                profile,
                c_pass,
                1 if parity else 0,
            )
        )

    def open_file(
        self,
        path: str | os.PathLike[str],
        passphrase: Optional[str] = None,
        limits: Optional[PrismLimits] = None,
    ) -> "PrismArchive":
        handle = ctypes.c_void_p()
        c_pass = passphrase.encode("utf-8") if passphrase is not None else None
        c_lim = ctypes.byref(limits) if limits is not None else None
        self._check(
            self._lib.prism_open_file(
                os.fspath(path).encode("utf-8"),
                c_pass,
                c_lim,
                ctypes.byref(handle),
            )
        )
        return PrismArchive(self, handle)

    def open_memory(
        self,
        data: bytes,
        passphrase: Optional[str] = None,
        limits: Optional[PrismLimits] = None,
    ) -> "PrismArchive":
        handle = ctypes.c_void_p()
        c_pass = passphrase.encode("utf-8") if passphrase is not None else None
        c_lim = ctypes.byref(limits) if limits is not None else None
        raw = ctypes.create_string_buffer(data, len(data)) if data else None
        ptr = ctypes.cast(raw, ctypes.c_void_p) if raw is not None else None
        self._check(
            self._lib.prism_open_memory(
                ptr,
                len(data),
                c_pass,
                c_lim,
                ctypes.byref(handle),
            )
        )
        return PrismArchive(self, handle)


class PrismArchive:
    """Context-managed handle to an opened Prism archive."""

    def __init__(self, binding: PrismLib, handle: ctypes.c_void_p) -> None:
        self._binding = binding
        self._handle = handle

    def close(self) -> None:
        if self._handle and self._handle.value:
            self._binding._lib.prism_close(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "PrismArchive":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def file_count(self) -> int:
        count = ctypes.c_size_t()
        self._binding._check(
            self._binding._lib.prism_file_count(self._handle, ctypes.byref(count))
        )
        return int(count.value)

    def inspect(self) -> dict[str, Any]:
        buf = _PrismBuffer()
        self._binding._check(
            self._binding._lib.prism_inspect_json(self._handle, ctypes.byref(buf))
        )
        raw = self._binding._take_buffer(buf)
        return json.loads(raw.decode("utf-8"))

    def extract_file(self, index: int) -> bytes:
        buf = _PrismBuffer()
        self._binding._check(
            self._binding._lib.prism_extract_file(self._handle, index, ctypes.byref(buf))
        )
        return self._binding._take_buffer(buf)

    def extract_by_path(self, path: str) -> bytes:
        buf = _PrismBuffer()
        self._binding._check(
            self._binding._lib.prism_extract_by_path(
                self._handle, path.encode("utf-8"), ctypes.byref(buf)
            )
        )
        return self._binding._take_buffer(buf)

    def read_range(
        self, index: int, start: int, length: int, strict: bool = False
    ) -> tuple[bytes, int]:
        buf = _PrismBuffer()
        mode = ctypes.c_uint32()
        self._binding._check(
            self._binding._lib.prism_read_range(
                self._handle,
                index,
                start,
                length,
                1 if strict else 0,
                ctypes.byref(buf),
                ctypes.byref(mode),
            )
        )
        return self._binding._take_buffer(buf), int(mode.value)

    def verify_all(self) -> None:
        self._binding._check(self._binding._lib.prism_verify_all(self._handle))


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    sample = Path(sys.argv[1]) if len(sys.argv) > 1 else repo_root / "samples" / "demo_showcase.pzm"

    prism = PrismLib()
    print(f"libprism_ffi version: {prism.version()}")
    print(f"opening: {sample}")

    with prism.open_file(sample) as arc:
        info = arc.inspect()
        arc.verify_all()
        print(
            f"archive: {info['archive_bytes']} B -> {info['original_bytes']} B raw "
            f"({info['file_count']} files, {len(info['clusters'])} clusters, "
            f"encrypted={info['encrypted']}, parity={info['has_parity']})"
        )
        for entry in info["files"]:
            data = arc.extract_by_path(entry["path"])
            assert len(data) == entry["size"], f"size mismatch for {entry['path']}"
            assert hashlib.sha256(data).hexdigest() == entry["sha256"], f"SHA-256 mismatch for {entry['path']}"
            preview, mode = arc.read_range(entry["index"], 0, min(16, entry["size"]), strict=False)
            assert preview == data[:16]
            mode_name = "partial" if mode == PRISM_RANGE_PARTIAL else "full-reconstruction"
            print(
                f"  [{entry['index']}] {entry['path']} ({entry['size']} B, "
                f"{entry['formula']}, range={mode_name}) OK"
            )
        print("all entries verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
