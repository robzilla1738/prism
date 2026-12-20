package prism

import (
	"bytes"
	"errors"
	"testing"
)

func TestRoundtrip(t *testing.T) {
	if got := Version(); got != "7.0.0" {
		t.Fatalf("Version() = %q, want 7.0.0", got)
	}
	if got := ABIVersion(); got != 1 {
		t.Fatalf("ABIVersion() = %d, want 1", got)
	}

	line := []byte("{\"service\":\"prism\",\"ok\":true,\"seq\":123456}\n")
	raw := bytes.Repeat(line, 12000)

	t.Run("one-shot", func(t *testing.T) {
		wire, err := Compress(raw, 3)
		if err != nil {
			t.Fatalf("Compress: %v", err)
		}
		n, err := DecompressBound(wire)
		if err != nil || n != len(raw) {
			t.Fatalf("DecompressBound = (%d, %v), want (%d, nil)", n, err, len(raw))
		}
		got, err := Decompress(wire, 0)
		if err != nil {
			t.Fatalf("Decompress: %v", err)
		}
		if !bytes.Equal(got, raw) {
			t.Fatalf("roundtrip mismatch: got %d B, want %d B", len(got), len(raw))
		}

		bad := append([]byte(nil), wire...)
		bad[len(bad)-1] ^= 0x01
		if _, err := Decompress(bad, 0); err == nil {
			t.Fatalf("expected error on corrupted CRC32C")
		}
	})

	t.Run("streaming", func(t *testing.T) {
		wire, err := StreamCompress(raw, 3, 19997)
		if err != nil {
			t.Fatalf("StreamCompress: %v", err)
		}
		if _, err := DecompressBound(wire); !errors.Is(err, ErrUnknownSize) {
			t.Fatalf("expected ErrUnknownSize on streaming frame, got %v", err)
		}
		got, err := Decompress(wire, 0)
		if err != nil {
			t.Fatalf("Decompress stream: %v", err)
		}
		if !bytes.Equal(got, raw) {
			t.Fatalf("stream roundtrip mismatch: got %d B, want %d B", len(got), len(raw))
		}
	})
}
