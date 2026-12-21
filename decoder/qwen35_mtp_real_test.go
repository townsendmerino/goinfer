//go:build realckpt

package decoder

import (
	"context"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/mtp"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestQwen35MTP_realCheckpoint verifies Qwen3.5's built-in MTP draft head on a real checkpoint
// (e.g. Qwen/Qwen3.5-0.8B) via GOINFER_QWEN35_MTP_DIR: exact bit-identical greedy tokens and
// non-trivial draft acceptance rate.
func TestQwen35MTP_realCheckpoint(t *testing.T) {
	dir := os.Getenv("GOINFER_QWEN35_MTP_DIR")
	if dir == "" {
		t.Skip("set GOINFER_QWEN35_MTP_DIR to a Qwen3.5 safetensors checkpoint with mtp.* tensors")
	}
	m, err := Load(dir, Options{Quant: "int8int8"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	w, err := mtp.LoadQwen35Safetensors(dir, m.w.Arch)
	if err != nil {
		t.Fatalf("LoadQwen35Safetensors: %v", err)
	}
	defer w.Close()

	ctx := context.Background()
	tk, err := tokenizer.Load(dir)
	if err != nil {
		t.Fatalf("tokenizer.Load: %v", err)
	}
	prompt, err := tk.Encode("Explain in two sentences why speculative decoding accelerates autoregressive language models:", true)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("Encode: %v", err)
	}
	const maxTok = 32
	sp := SamplingParams{Temperature: 0}

	baseCh, baseGen := m.Generate(ctx, prompt, maxTok, sp)
	var want []int
	for tok := range baseCh {
		want = append(want, tok)
	}
	if err := baseGen.Err(); err != nil {
		t.Fatalf("plain Generate: %v", err)
	}

	for _, K := range []int{1, 3} {
		cache := m.NewCache(len(prompt) + maxTok + K + 8)
		tgt := &qwen35MTPTestTarget{m: m, cache: cache, cc: m.cpuCache(cache), postNorm: true}
		var got []int
		stats, err := mtp.RunSpecLoop(ctx, tgt, w, prompt, maxTok, K,
			func(tok int) bool { return m.isStop(tok, sp) },
			func(tok int) bool { got = append(got, tok); return true },
		)
		if err != nil {
			t.Fatalf("RunSpecLoop(K=%d): %v", K, err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("RunSpecLoop(K=%d) mismatch:\n got  %v\n want %v", K, got, want)
		}
		rate := float64(stats.Accepted) / float64(max(1, stats.Drafted))
		t.Logf("K=%d: rounds=%d drafted=%d accepted=%d accept_rate=%.1f%%",
			K, stats.Rounds, stats.Drafted, stats.Accepted, rate*100)
		if K == 1 && rate < 0.50 {
			t.Fatalf("K=1 acceptance rate %.1f%% < 50%%", rate*100)
		}
	}
}
