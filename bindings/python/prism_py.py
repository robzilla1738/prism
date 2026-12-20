#!/usr/bin/env python3
"""Zero-dependency Python 3 ctypes bindings for Prism PZS v7 (libprism_ffi)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from pathlib import Path
from typing import Optional

PRISM_OK = 0
PRISM_ERR_ARG = 1
PRISM_ERR_IO = 2
PRISM_ERR_CORRUPT = 3
PRISM_ERR_AUTH = 4
PRISM_ERR_LIMIT = 5
PRISM_ERR_RANGE_UNSUPPORTED = 6
PRISM_ERR_NOT_FOUND = 7
PRISM_ERR_PANIC = 8


class PrismError(RuntimeError):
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


def _default_lib_path() -> Path:
    if env := os.environ.get("PRISM_FFI_LIB"):
        return Path(env)
    repo_root = Path(__file__).resolve().parents[2]
    names = {"darwin": "libprism_ffi.dylib", "win32": "prism_ffi.dll"}
    lib_name = names.get(sys.platform, "libprism_ffi.so")
    for candidate in (
        repo_root / "target" / "release" / lib_name,
        repo_root / "target" / "w-research" / "release" / lib_name,
        repo_root / "target" / "debug" / lib_name,
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {lib_name}; build `cargo build --release -p prism-ffi` "
        "or set PRISM_FFI_LIB."
    )


class PrismV7:
    """Thin ctypes wrapper for libprism_ffi PZS v7 one-shot and streaming APIs."""

    def __init__(self, lib_path: Optional[Path | str] = None) -> None:
        path = Path(lib_path) if lib_path else _default_lib_path()
        self._lib = ctypes.CDLL(str(path))
        self._bind()

    def _bind(self) -> None:
        lib = self._lib
        lib.prism_last_error.argtypes = []
        lib.prism_last_error.restype = ctypes.c_char_p

        lib.prism_buf_free.argtypes = [ctypes.POINTER(_PrismBuffer)]
        lib.prism_buf_free.restype = None

        lib.prism_v7_version.argtypes = []
        lib.prism_v7_version.restype = ctypes.c_char_p

        lib.prism_v7_abi_version.argtypes = []
        lib.prism_v7_abi_version.restype = ctypes.c_uint32

        lib.prism_v7_compress_bound.argtypes = [ctypes.c_size_t]
        lib.prism_v7_compress_bound.restype = ctypes.c_size_t

        lib.prism_v7_decompress_bound.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.prism_v7_decompress_bound.restype = ctypes.c_int32

        lib.prism_v7_compress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.prism_v7_compress.restype = ctypes.c_int32

        lib.prism_v7_decompress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.prism_v7_decompress.restype = ctypes.c_int32

        lib.prism_v7_encoder_new.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        lib.prism_v7_encoder_new.restype = ctypes.c_int32
        lib.prism_v7_encoder_push.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(_PrismBuffer),
        ]
        lib.prism_v7_encoder_push.restype = ctypes.c_int32
        lib.prism_v7_encoder_finish.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PrismBuffer)]
        lib.prism_v7_encoder_finish.restype = ctypes.c_int32
        lib.prism_v7_encoder_free.argtypes = [ctypes.c_void_p]
        lib.prism_v7_encoder_free.restype = None

        lib.prism_v7_decoder_new.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        lib.prism_v7_decoder_new.restype = ctypes.c_int32
        lib.prism_v7_decoder_push.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(_PrismBuffer),
        ]
        lib.prism_v7_decoder_push.restype = ctypes.c_int32
        lib.prism_v7_decoder_finish.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PrismBuffer)]
        lib.prism_v7_decoder_finish.restype = ctypes.c_int32
        lib.prism_v7_decoder_free.argtypes = [ctypes.c_void_p]
        lib.prism_v7_decoder_free.restype = None

    def _check(self, code: int) -> None:
        if code != PRISM_OK:
            msg = (self._lib.prism_last_error() or b"").decode("utf-8", errors="replace")
            raise PrismError(code, msg)

    def _take_buf(self, buf: _PrismBuffer) -> bytes:
        try:
            if not buf.data or buf.len == 0:
                return b""
            return ctypes.string_at(buf.data, buf.len)
        finally:
            self._lib.prism_buf_free(ctypes.byref(buf))

    def version(self) -> str:
        return self._lib.prism_v7_version().decode("utf-8")

    def abi_version(self) -> int:
        return int(self._lib.prism_v7_abi_version())

    def decompress_bound(self, frame: bytes) -> Optional[int]:
        out_len = ctypes.c_size_t()
        raw = ctypes.create_string_buffer(frame, len(frame)) if frame else None
        rc = self._lib.prism_v7_decompress_bound(
            ctypes.cast(raw, ctypes.c_void_p) if raw is not None else None,
            len(frame),
            ctypes.byref(out_len),
        )
        if rc == PRISM_ERR_NOT_FOUND:
            return None
        self._check(rc)
        return int(out_len.value)

    def compress(self, data: bytes, level: int = 3) -> bytes:
        bound = int(self._lib.prism_v7_compress_bound(len(data)))
        out = ctypes.create_string_buffer(bound)
        out_len = ctypes.c_size_t()
        raw = ctypes.create_string_buffer(data, len(data)) if data else None
        self._check(
            self._lib.prism_v7_compress(
                ctypes.cast(raw, ctypes.c_void_p) if raw is not None else None,
                len(data),
                level,
                ctypes.cast(out, ctypes.c_void_p),
                bound,
                ctypes.byref(out_len),
            )
        )
        return out.raw[: out_len.value]

    def decompress(self, frame: bytes, max_output: Optional[int] = None) -> bytes:
        cap = max_output if max_output is not None else self.decompress_bound(frame)
        if cap is None:
            with self.streaming_decoder() as dec:
                return dec.push(frame) + dec.finish()
        out = ctypes.create_string_buffer(max(1, cap))
        out_len = ctypes.c_size_t()
        raw = ctypes.create_string_buffer(frame, len(frame)) if frame else None
        self._check(
            self._lib.prism_v7_decompress(
                ctypes.cast(raw, ctypes.c_void_p) if raw is not None else None,
                len(frame),
                ctypes.cast(out, ctypes.c_void_p),
                cap,
                ctypes.byref(out_len),
            )
        )
        return out.raw[: out_len.value]

    def streaming_encoder(self, level: int = 3) -> "_StreamEncoder":
        return _StreamEncoder(self, level)

    def streaming_decoder(self, max_output: int = 0) -> "_StreamDecoder":
        return _StreamDecoder(self, max_output)


class _StreamEncoder:
    def __init__(self, binding: PrismV7, level: int) -> None:
        self._b = binding
        self._h = ctypes.c_void_p()
        binding._check(binding._lib.prism_v7_encoder_new(level, ctypes.byref(self._h)))

    def push(self, chunk: bytes) -> bytes:
        buf = _PrismBuffer()
        raw = ctypes.create_string_buffer(chunk, len(chunk)) if chunk else None
        self._b._check(
            self._b._lib.prism_v7_encoder_push(
                self._h,
                ctypes.cast(raw, ctypes.c_void_p) if raw is not None else None,
                len(chunk),
                ctypes.byref(buf),
            )
        )
        return self._b._take_buf(buf)

    def finish(self) -> bytes:
        buf = _PrismBuffer()
        self._b._check(self._b._lib.prism_v7_encoder_finish(self._h, ctypes.byref(buf)))
        return self._b._take_buf(buf)

    def close(self) -> None:
        if self._h and self._h.value:
            self._b._lib.prism_v7_encoder_free(self._h)
            self._h = ctypes.c_void_p()

    def __enter__(self) -> "_StreamEncoder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class _StreamDecoder:
    def __init__(self, binding: PrismV7, max_output: int) -> None:
        self._b = binding
        self._h = ctypes.c_void_p()
        binding._check(binding._lib.prism_v7_decoder_new(max_output, ctypes.byref(self._h)))

    def push(self, chunk: bytes) -> bytes:
        buf = _PrismBuffer()
        raw = ctypes.create_string_buffer(chunk, len(chunk)) if chunk else None
        self._b._check(
            self._b._lib.prism_v7_decoder_push(
                self._h,
                ctypes.cast(raw, ctypes.c_void_p) if raw is not None else None,
                len(chunk),
                ctypes.byref(buf),
            )
        )
        return self._b._take_buf(buf)

    def finish(self) -> bytes:
        buf = _PrismBuffer()
        self._b._check(self._b._lib.prism_v7_decoder_finish(self._h, ctypes.byref(buf)))
        return self._b._take_buf(buf)

    def close(self) -> None:
        if self._h and self._h.value:
            self._b._lib.prism_v7_decoder_free(self._h)
            self._h = ctypes.c_void_p()

    def __enter__(self) -> "_StreamDecoder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def self_test() -> int:
    prism = PrismV7()
    print(f"prism_v7 version={prism.version()} abi={prism.abi_version()}")

    payload = (b'{"event":"metric","host":"node-01","cpu":0.42,"ok":true}\n' * 12_000)
    digest = hashlib.sha256(payload).hexdigest()

    packed = prism.compress(payload, level=3)
    assert prism.decompress_bound(packed) == len(payload)
    assert hashlib.sha256(prism.decompress(packed)).hexdigest() == digest

    assert prism.decompress(prism.compress(b"", level=3)) == b""

    corrupt = bytearray(packed)
    corrupt[-1] ^= 0xFF
    try:
        prism.decompress(bytes(corrupt))
        raise AssertionError("expected PrismError on corrupt CRC32C")
    except PrismError as exc:
        assert exc.code == PRISM_ERR_CORRUPT

    wire = bytearray()
    with prism.streaming_encoder(level=3) as enc:
        for i in range(0, len(payload), 15_432):
            wire.extend(enc.push(payload[i : i + 15_432]))
        wire.extend(enc.finish())

    assert prism.decompress_bound(bytes(wire)) is None
    restored = bytearray()
    with prism.streaming_decoder() as dec:
        for i in range(0, len(wire), 251):
            restored.extend(dec.push(bytes(wire[i : i + 251])))
        restored.extend(dec.finish())
    assert hashlib.sha256(restored).hexdigest() == digest

    print(
        f"Python PZS v7 self-test PASSED: raw={len(payload):,} B -> "
        f"one-shot={len(packed):,} B, stream={len(wire):,} B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(self_test())
