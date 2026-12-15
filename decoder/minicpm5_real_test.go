//go:build realckpt

// REAL-WEIGHT check for MiniCPM5-15B-A2.5B (openbmb/MiniCPM5-15B-A2.5B-GGUF Q4_K_M, 9.12 GB):
// loads the full 28-layer model at int4 on CPU (no bypass flags), verifies architecture and MoE
// geometry, and runs a greedy factual prompt checking coherent output.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestMiniCPM5Real -v -timeout 10m
package decoder

import (
	"errors"
	"io/fs"
	"os"
	"strings"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

func TestMiniCPM5Real_Q4KM_coherence(t *testing.T) {
	testgate.RequireHeavy(t)
	const ckpt = "testdata/minicpm5-15b-a2.5b-gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
	if _, err := os.Stat(ckpt); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no released GGUF at %s (untracked symlink to ~/models/minicpm5-15b-a2.5b-gguf)", ckpt)
	}

	tk, err := tokenizer.LoadGGUF(ckpt)
	if err != nil {
		t.Fatalf("tokenizer.LoadGGUF: %v", err)
	}
	if decl := tk.PreTokenizerDecline(); decl != "" {
		t.Errorf("unexpected pre-tokenizer decline: %s", decl)
	}

	m, err := Load(ckpt, Options{Backend: "cpu", Quant: "int4", DirectLoad: true, ResidentContext: 2048})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	a := m.w.Arch
	if a.Name != "minicpm5_moe" || a.NumLayers != 28 || a.AttnGate != darch.GateSigmoid || a.FirstKDense != 1 {
		t.Fatalf("arch = %q layers=%d attnGate=%v firstKDense=%d", a.Name, a.NumLayers, a.AttnGate, a.FirstKDense)
	}
	if a.MoE == nil || a.MoE.NumExperts != 160 || a.MoE.TopK != 16 || !a.MoE.RouterSigmoid || !a.MoE.SharedUngated {
		t.Fatalf("unexpected MoE config: %+v", a.MoE)
	}

	prompt := "The capital of France is"
	ids, err := tk.Encode(prompt, true)
	if err != nil {
		t.Fatalf("tk.Encode: %v", err)
	}
	c := m.NewCache(len(ids) + 16)
	var logits []float32
	for _, id := range ids {
		if logits, err = m.forward(id, c); err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
	}
	var gen []int
	for range 12 {
		nxt := sampling.Argmax(logits)
		gen = append(gen, nxt)
		if logits, err = m.forward(nxt, c); err != nil {
			t.Fatalf("decode(%d): %v", nxt, err)
		}
	}
	out, err := tk.Decode(gen)
	if err != nil {
		t.Fatalf("tk.Decode: %v", err)
	}
	t.Logf("MiniCPM5-15B-A2.5B Q4_K_M greedy continuation for %q: %q (ids=%v)", prompt, out, gen)
	if !strings.Contains(strings.ToLower(out), "paris") {
		t.Errorf("expected %q to contain 'paris'", out)
	}
}
