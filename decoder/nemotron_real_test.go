//go:build realckpt

// Real-model gate for Nemotron-Nano-9B-v2 (nemotron_h GGUF, ~9B) — the GGUF loader +
// single-op-block forward on actual released weights. Fits resident at int8 (~9.5 GB)
// so no streaming. Verifies the seams on the real model (per-layer kind from the
// head_count_kv / feed_forward_length arrays, the grouped gated norm with n_groups=8,
// NoPE attention, relu² MLP) and coherent generation. The llama.cpp-convert GGUF also
// confirms the ssm_* conventions reused from granite.
//
//	GOINFER_NEMOTRON_GGUF=~/models/nemotron/nvidia_NVIDIA-Nemotron-Nano-9B-v2-Q8_0.gguf \
//	  go test -tags realckpt ./decoder/ -run TestNemotronReal -v -timeout 30m
package decoder

import (
	"context"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/tokenizer"

	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

func TestNemotronReal_gate(t *testing.T) {
	testgate.RequireHeavy(t)
	gguf := assetPath(t, "GOINFER_NEMOTRON_GGUF")

	m, err := Load(gguf, Options{Quant: "int8int8"})
	if err != nil {
		t.Fatalf("Load(%s): %v", gguf, err)
	}
	defer m.Close()

	a := m.w.Arch
	if a.Name != "nemotron_h" || a.Nemotron == nil {
		t.Fatalf("arch = %q (nemotron=%v), want nemotron_h", a.Name, a.Nemotron != nil)
	}
	mamba, attn, mlp := 0, 0, 0
	for _, k := range a.Nemotron.BlockKind {
		switch k {
		case archparts.NemoMamba:
			mamba++
		case archparts.NemoAttn:
			attn++
		case archparts.NemoMLP:
			mlp++
		}
	}
	t.Logf("nemotron-nano-9b: %d layers (%d mamba, %d attn, %d mlp), n_groups=%d", len(a.Nemotron.BlockKind), mamba, attn, mlp, a.Nemotron.NGroups)
	if mamba == 0 || attn == 0 || mlp == 0 {
		t.Fatalf("expected all three block kinds, got mamba=%d attn=%d mlp=%d", mamba, attn, mlp)
	}
	if a.Nemotron.NGroups < 2 {
		t.Errorf("expected grouped mamba (n_groups≥2), got %d", a.Nemotron.NGroups)
	}

	tk, err := tokenizer.LoadGGUF(gguf)
	if err != nil {
		t.Fatalf("LoadGGUF tokenizer: %v", err)
	}
	// OPEN: this is a raw completion prompt on an instruction-tuned checkpoint, gated only by the
	// distinct<3 floor below, which measures "did the forward avoid TOTAL collapse", not coherence. When this gate is next
	// revalidated, adopt TestGemma4_26B_gate's pattern (the family chat template + a distinctTrigramRatio floor).
	// Reason and history: docs/code-notes/decoder.md#TestNemotronReal_gate.audit.
	prompt := "The capital of France is"
	ids, err := tk.Encode(prompt, true)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	out, _ := m.Generate(context.Background(), ids, 24, SamplingParams{})
	gen := make([]int, 0, 24)
	for id := range out {
		gen = append(gen, id)
	}
	if len(gen) == 0 {
		t.Fatal("no tokens generated")
	}
	distinct := map[int]bool{}
	for _, id := range gen {
		distinct[id] = true
	}
	if len(distinct) < 3 {
		t.Errorf("degenerate output: %d distinct in %d", len(distinct), len(gen))
	}
	text, _ := tk.Decode(gen)
	if strings.TrimSpace(text) == "" {
		t.Error("decoded continuation empty")
	}
	t.Logf("nemotron real gate OK.\n  prompt: %q\n  cont:   %q", prompt, text)
}

// TestNemotronReal_oracle is the T3 row: the released bf16 safetensors loaded at int8 and
// matched against an HF bf16 forward of the SAME weights (argmax + cosine + greedy
// continuation). The GGUF gate above is a coherence gate on a different artifact (a
// llama.cpp Q8_0 convert) and cannot produce a cosine, which is why nemotron_h sat at
// `pending` in the manifest while having a passing "real gate" — coherent-generation is not
// a T3 method. Structural assertions stay above; this covers the numerics.
//
// Fixture: the go:generate lines in refforward_goldens_realckpt_test.go.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestNemotronReal_oracle -v -timeout 60m
func TestNemotronReal_oracle(t *testing.T) {
	testgate.RequireHeavy(t)
	ckpt := assetPath(t, "GOINFER_NEMOTRON_HF")
	realLogitOracle(t, ckpt, "../testdata/nemotron_real_golden.json.gz", "nemotron_h", "nemotron_h",
		"refforward float64 (NVIDIA-Nemotron-Nano-9B-v2; int8 resident)")
}
