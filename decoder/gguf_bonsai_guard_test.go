package decoder

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// A GGUF that carries llama.cpp's prism.hadamard.* metadata has its weights in a Hadamard-rotated basis that needs a matching activation
// transform on every forward pass; a correct dequant of such a file still generates garbage, in whatever tensor type it is stored.
// The loader declines it by name, through buildGGUFWeights and PreflightSidecarLoad, before any tensor is read or typed; a file without
// the key is not declined by the guard.
func TestGGUF_hadamardRotatedWeightsDeclinedByName(t *testing.T) {
	// unreadBonsaiTensor uses ggml type 39 (an unread low-bit packing), as released Bonsai files do: the Hadamard
	// decline must still fire ahead of the tensor-type check on both load and sidecar preflight.
	const unreadGGMLType = 39
	rawBytes := func(tensorType uint32, extra ...ggufKV) []byte {
		kvs := append([]ggufKV{
			kvStr("general.architecture", "qwen35"),
			kvU32("qwen35.embedding_length", 8),
			kvU32("qwen35.block_count", 1),
		}, extra...)
		// Pad 1024 bytes of tensor payload (8*32*4) so extent checks pass and only the tensor type or metadata decides.
		return append(buildGGUF(kvs, []ggufTensorDecl{{"token_embd.weight", []uint64{8, 32}, tensorType}}), make([]byte, 1024)...)
	}
	openMem := func(tensorType uint32, extra ...ggufKV) *gguf.GGUFFile {
		g, err := gguf.OpenGGUFBytes(rawBytes(tensorType, extra...))
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		t.Cleanup(func() { g.Close() })
		return g
	}
	writeDisk := func(name string, tensorType uint32, extra ...ggufKV) string {
		p := filepath.Join(t.TempDir(), name)
		if err := os.WriteFile(p, rawBytes(tensorType, extra...), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		return p
	}
	checkDecline := func(where, key string, err error) {
		t.Helper()
		if !errors.Is(err, ErrUnsupportedModel) {
			t.Fatalf("%s (%s): err = %v, want ErrUnsupportedModel", where, key, err)
		}
		for _, want := range []string{"Hadamard", key} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("%s (%s): the decline %q does not name %q", where, key, err, want)
			}
		}
	}
	for _, key := range []string{"prism.hadamard.version", "prism.hadamard.block_size"} {
		for _, typ := range []uint32{0, unreadGGMLType} {
			_, err := buildGGUFWeights(openMem(typ, kvU32(key, 1)), quantNone, false, true, false, false, false, false, nil, nil, false, false)
			checkDecline("buildGGUFWeights", key, err)

			pre := PreflightSidecarLoad(writeDisk("rotated.gguf", typ, kvU32(key, 1)), Options{Backend: "cpu", Quant: "int4"})
			checkDecline("PreflightSidecarLoad", key, pre.HeaderErr)
		}
	}
	// The control: the same file without the key fails (it is not a complete model), but not as a rotated file.
	if _, err := buildGGUFWeights(openMem(0), quantNone, false, true, false, false, false, false, nil, nil, false, false); err != nil && strings.Contains(err.Error(), "Hadamard") {
		t.Errorf("an unrotated file was declined as rotated: %v", err)
	}
	if pre := PreflightSidecarLoad(writeDisk("plain.gguf", unreadGGMLType), Options{Backend: "cpu", Quant: "int4"}); pre.HeaderErr == nil || strings.Contains(pre.HeaderErr.Error(), "Hadamard") {
		t.Errorf("an unrotated unread-type file gave HeaderErr = %v, want non-Hadamard error", pre.HeaderErr)
	}
}
