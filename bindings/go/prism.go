// Package prism provides cgo bindings to libprism_ffi's stable PZS v7 C ABI.
package prism

/*
#cgo CFLAGS: -I${SRCDIR}/../../crates/prism-ffi/include
#cgo darwin LDFLAGS: -L${SRCDIR}/../../target/release -L${SRCDIR}/../../target/w-research/release -lprism_ffi -Wl,-rpath,${SRCDIR}/../../target/release -Wl,-rpath,${SRCDIR}/../../target/w-research/release
#cgo linux LDFLAGS: -L${SRCDIR}/../../target/release -L${SRCDIR}/../../target/w-research/release -lprism_ffi -Wl,-rpath,${SRCDIR}/../../target/release -Wl,-rpath,${SRCDIR}/../../target/w-research/release
#include "prism.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"unsafe"
)

// ErrUnknownSize is returned by DecompressBound for streaming frames without content_size.
var ErrUnknownSize = errors.New("prism: frame omits content_size")

func lastError(code C.int32_t, op string) error {
	msg := C.GoString(C.prism_last_error())
	if msg == "" {
		return fmt.Errorf("prism %s: status %d", op, int(code))
	}
	return fmt.Errorf("prism %s (status %d): %s", op, int(code), msg)
}

func bytePtr(b []byte) *C.uint8_t {
	if len(b) == 0 {
		return nil
	}
	return (*C.uint8_t)(unsafe.Pointer(&b[0]))
}

func takeBuffer(buf *C.PrismBuffer) []byte {
	defer C.prism_buf_free(buf)
	if buf.data == nil || buf.len == 0 {
		return nil
	}
	return C.GoBytes(unsafe.Pointer(buf.data), C.int(buf.len))
}

// Version returns the PZS format version string (e.g. "7.0.0").
func Version() string {
	return C.GoString(C.prism_v7_version())
}

// ABIVersion returns the numeric ABI revision for prism_v7_* symbols.
func ABIVersion() uint32 {
	return uint32(C.prism_v7_abi_version())
}

// Compress encodes src at level (1..=22) into a single checksummed PZS v7 frame.
func Compress(src []byte, level int) ([]byte, error) {
	if level < 1 || level > 22 {
		return nil, fmt.Errorf("prism compress: invalid level %d (expected 1..=22)", level)
	}
	bound := int(C.prism_v7_compress_bound(C.size_t(len(src))))
	out := make([]byte, bound)
	var outLen C.size_t
	rc := C.prism_v7_compress(
		bytePtr(src),
		C.size_t(len(src)),
		C.uint32_t(level),
		bytePtr(out),
		C.size_t(bound),
		&outLen,
	)
	if rc != C.PRISM_OK {
		return nil, lastError(rc, "compress")
	}
	return out[:int(outLen)], nil
}

// DecompressBound reads the declared raw size from a PZS v7 frame header.
func DecompressBound(frame []byte) (int, error) {
	var outLen C.size_t
	rc := C.prism_v7_decompress_bound(bytePtr(frame), C.size_t(len(frame)), &outLen)
	if rc == C.PRISM_ERR_NOT_FOUND {
		return 0, ErrUnknownSize
	}
	if rc != C.PRISM_OK {
		return 0, lastError(rc, "decompress_bound")
	}
	return int(outLen), nil
}

// Decompress decodes a complete PZS v7 frame bounded to maxOutput bytes (0 uses declared size).
func Decompress(frame []byte, maxOutput int) ([]byte, error) {
	capBytes := maxOutput
	if capBytes == 0 {
		n, err := DecompressBound(frame)
		if errors.Is(err, ErrUnknownSize) {
			return decompressStream(frame, 0)
		}
		if err != nil {
			return nil, err
		}
		capBytes = n
	}
	out := make([]byte, max(1, capBytes))
	var outLen C.size_t
	rc := C.prism_v7_decompress(
		bytePtr(frame),
		C.size_t(len(frame)),
		bytePtr(out),
		C.size_t(capBytes),
		&outLen,
	)
	if rc != C.PRISM_OK {
		return nil, lastError(rc, "decompress")
	}
	return out[:int(outLen)], nil
}

func decompressStream(frame []byte, maxOutput int) ([]byte, error) {
	var dec *C.PrismV7Decoder
	rc := C.prism_v7_decoder_new(C.size_t(maxOutput), &dec)
	if rc != C.PRISM_OK {
		return nil, lastError(rc, "decoder_new")
	}
	defer C.prism_v7_decoder_free(dec)

	var buf C.PrismBuffer
	rc = C.prism_v7_decoder_push(dec, bytePtr(frame), C.size_t(len(frame)), &buf)
	if rc != C.PRISM_OK {
		C.prism_buf_free(&buf)
		return nil, lastError(rc, "decoder_push")
	}
	out := takeBuffer(&buf)

	rc = C.prism_v7_decoder_finish(dec, &buf)
	if rc != C.PRISM_OK {
		C.prism_buf_free(&buf)
		return nil, lastError(rc, "decoder_finish")
	}
	return append(out, takeBuffer(&buf)...), nil
}

// StreamCompress encodes src through the streaming C ABI handle in fixed chunks.
func StreamCompress(src []byte, level int, chunkSize int) ([]byte, error) {
	if chunkSize <= 0 {
		chunkSize = 64 * 1024
	}
	var enc *C.PrismV7Encoder
	rc := C.prism_v7_encoder_new(C.uint32_t(level), &enc)
	if rc != C.PRISM_OK {
		return nil, lastError(rc, "encoder_new")
	}
	defer C.prism_v7_encoder_free(enc)

	var wire []byte
	for off := 0; off < len(src); off += chunkSize {
		end := min(off+chunkSize, len(src))
		var buf C.PrismBuffer
		rc = C.prism_v7_encoder_push(enc, bytePtr(src[off:end]), C.size_t(end-off), &buf)
		if rc != C.PRISM_OK {
			C.prism_buf_free(&buf)
			return nil, lastError(rc, "encoder_push")
		}
		wire = append(wire, takeBuffer(&buf)...)
	}
	var tail C.PrismBuffer
	rc = C.prism_v7_encoder_finish(enc, &tail)
	if rc != C.PRISM_OK {
		C.prism_buf_free(&tail)
		return nil, lastError(rc, "encoder_finish")
	}
	return append(wire, takeBuffer(&tail)...), nil
}
