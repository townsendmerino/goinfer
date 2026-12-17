//go:build realckpt

// REAL-WEIGHT check for Nanbeige4.3-3B: the released Q8_0 GGUF (Nanbeige/Nanbeige4.3-3B-GGUF) dequantized to f32 against
// the HF safetensors (Nanbeige/Nanbeige4.3-3B) loaded at bf16, teacher-forced over the same ~300 tokens. It holds about
// 24 GB at its peak (the f32 GGUF load), so it runs on a box with the RAM for it. Run:
//
//	GOINFER_NANBEIGE_GGUF=<dir>/Nanbeige4.3-3B-Q8_0.gguf GOINFER_NANBEIGE_HF=<dir>/Nanbeige4.3-3B \
//	  go test -tags realckpt ./decoder/ -run TestNanbeigeReal -v -timeout 30m
//
// GOINFER_NANBEIGE_GGUF_Q4 optionally names the Q4_K_M file, whose agreement is logged but not gated.
package decoder

import (
	"context"
	"math"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/tokenizer"
)

// nanbeigeRealText is the teacher-forced input: plain prose long enough (about 300 tokens) that RoPE turns most of the
// head's rotary pairs through a visible angle at rope_theta 1.2e8.
const nanbeigeRealText = `The lighthouse stood at the end of a long breakwater, and for most of the year its keeper saw more gulls than people. ` +
	`Every evening he climbed the spiral stairs, trimmed the wick, polished the brass and the great glass lens, and wrote the ` +
	`weather into a ledger that had been kept without a break for ninety years. The entries were short: wind from the west, ` +
	`a heavy swell, two fishing boats in before dark, fog after midnight. Read together they told the story of the harbour ` +
	`better than any history, because nothing in them had been written to be read. In the winter the storms came in from the ` +
	`north and the spray reached the gallery rail, a hundred feet above the rocks. The keeper would stand inside the lantern ` +
	`room and watch the beam sweep across the water, counting the seconds between flashes to be sure the clockwork had not ` +
	`slowed. When the railway reached the town, visitors began to walk out along the breakwater on summer afternoons. They ` +
	`asked how far the light could be seen, whether he was lonely, and what he did when the lamp went out. Twenty miles on a ` +
	`clear night, he told them; no more than anyone else; and it never had. In the spring of the last year before the light ` +
	`was automated, a surveyor came to measure the tower for the new equipment. He stayed three days, ate with the keeper in ` +
	`the small kitchen below the stairs, and on the last evening asked to read the ledger. He turned the pages for an hour ` +
	`without speaking, and when he closed it he said that he had never understood before how much of the sea was routine.`

// The bar: over every teacher-forced position, the final logits' argmax agrees on at least 95% of positions and their mean
// cosine is at least 0.99. The GGUF is loaded at f32 so the comparison sees only Q8_0's own rounding: goinfer's per-row int8
// re-quantization moves the safetensors load against itself by as much as the bar allows, so an int8 load cannot isolate
// the GGUF layout.
const (
	nanbeigeRealMinTop1     = 0.95
	nanbeigeRealMinMeanCos  = 0.99
	nanbeigeRealMinPrompted = 250 // positions; fewer means the tokenizer or the text changed, not the model
)

func TestNanbeigeReal_GGUFMatchesSafetensors(t *testing.T) {
	ggufPath := os.Getenv("GOINFER_NANBEIGE_GGUF")
	hfDir := os.Getenv("GOINFER_NANBEIGE_HF")
	if ggufPath == "" || hfDir == "" {
		t.Skip("set GOINFER_NANBEIGE_GGUF (the Q8_0 .gguf) and GOINFER_NANBEIGE_HF (the safetensors directory)")
	}
	for _, p := range []string{ggufPath, hfDir} {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("Nanbeige4.3-3B checkpoint not present: %v", err)
		}
	}

	tok, err := tokenizer.LoadGGUF(ggufPath)
	if err != nil {
		t.Fatalf("LoadGGUF tokenizer(%s): %v", ggufPath, err)
	}
	if dec := tok.PreTokenizerDecline(); dec != "" {
		t.Fatalf("unexpected PreTokenizerDecline: %s", dec)
	}
	ids, err := tok.Encode(nanbeigeRealText, true)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	if len(ids) < nanbeigeRealMinPrompted {
		t.Fatalf("text encodes to %d tokens, want at least %d", len(ids), nanbeigeRealMinPrompted)
	}

	want := nanbeigeRealLogits(t, hfDir, "bf16", ids)
	top1, meanCos, minCos := nanbeigeAgreement(nanbeigeRealLogits(t, ggufPath, "", ids), want)
	t.Logf("Nanbeige4.3-3B Q8_0 GGUF vs safetensors over %d positions: top-1 %.4f, mean cosine %.6f, min cosine %.6f",
		len(ids), top1, meanCos, minCos)
	if top1 < nanbeigeRealMinTop1 || meanCos < nanbeigeRealMinMeanCos {
		t.Errorf("below the bar (top-1 >= %.2f, mean cosine >= %.2f)", nanbeigeRealMinTop1, nanbeigeRealMinMeanCos)
	}

	if q4 := os.Getenv("GOINFER_NANBEIGE_GGUF_Q4"); q4 != "" {
		top1, meanCos, minCos := nanbeigeAgreement(nanbeigeRealLogits(t, q4, "int4", ids), want)
		t.Logf("Nanbeige4.3-3B Q4_K_M GGUF (int4) vs safetensors, not gated: top-1 %.4f, mean cosine %.6f, min cosine %.6f",
			top1, meanCos, minCos)
	}
}

// nanbeigeRealLogits loads path on the CPU at quant and returns the final logits at every position of ids, then closes it.
func nanbeigeRealLogits(t *testing.T, path, quant string, ids []int) [][]float32 {
	t.Helper()
	m, err := Load(path, Options{Backend: "cpu", Quant: quant})
	if err != nil {
		t.Fatalf("Load(%s, %s): %v", path, quant, err)
	}
	defer m.Close()
	if a := m.w.Arch; a.Name != "nanbeige" || a.Loop == nil || a.Loop.PhysLayers != 22 || a.NumLayers != 44 {
		t.Fatalf("%s: arch %q Loop=%+v NumLayers=%d, want nanbeige, 22 physical layers and 44", path, a.Name, a.Loop, a.NumLayers)
	}
	rows, err := m.forwardN(context.Background(), ids, m.NewCache(0))
	if err != nil {
		t.Fatalf("%s: ForwardN: %v", path, err)
	}
	return rows
}

func nanbeigeAgreement(got, want [][]float32) (top1, meanCos, minCos float64) {
	minCos = math.Inf(1)
	for i := range want {
		if argmaxF32(got[i]) == argmaxF32(want[i]) {
			top1++
		}
		c := cosine(got[i], want[i])
		meanCos += c
		minCos = min(minCos, c)
	}
	n := float64(len(want))
	return top1 / n, meanCos / n, minCos
}
