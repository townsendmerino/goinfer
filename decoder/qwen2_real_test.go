//go:build realckpt

// Real-model gate for Qwen2.5-0.5B (qwen2, dense): the safetensors loader + qwen2 forward on actual released weights. 0.5B
// fits an f32 forward in RAM, so Options{} ⇒ quantNone and the gate is a TIGHT cosine vs the reference golden (argmax + greedy
// continuation + cosine ≥ 0.9999), not the int8-vs-bf16 of the larger families. The golden comes from refforward, a
// float64 reference forward that shares no code with goinfer and is anchored to HF transformers. Verifies the qwen2 axis on real weights:
// GQA + QKV-bias + full rotary. Fixture: the go:generate directive below. This is the real-oracle emit gate that moves qwen2
// pending → validated in the parity manifest (batched-prefill coverage: qwen2 is canBatchN-batchable).
//
//	go test -tags realckpt ./decoder/ -run TestQwen2Real -v -timeout 20m
package decoder

// testdata/qwen2_real_golden.json.gz comes from refforward at a pinned version, which gives the same
// bits on every CPU architecture, so the golden changes only when the checkpoint or the pin changes.
// Regenerate it (needs ~/models/qwen2.5-0.5b-instruct as safetensors; about 10 s) with
//
//	GOWORK=off go generate -tags realckpt -run refforward ./decoder/
//
// The prompt ids are "The capital of France is" under the Qwen2.5 tokenizer.
//
//go:generate go run github.com/townsendmerino/refforward/cmd/refforward@v0.2.0 -ckpt $HOME/models/qwen2.5-0.5b-instruct -prompt-ids 785,6722,315,9625,374 -n-new 6 -gz -out ../testdata/qwen2_real_golden.json.gz -note "Qwen2.5-0.5B-Instruct, prompt \"The capital of France is\"; refforward v0.2.0 float64"

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

func TestQwen2Real_gate(t *testing.T) {
	testgate.RequireHeavy(t)
	home, _ := os.UserHomeDir()
	ckpt := os.Getenv("GOINFER_QWEN3_REAL")
	if ckpt == "" {
		ckpt = filepath.Join(home, "models", "qwen2.5-0.5b-instruct")
	}
	if _, err := os.Stat(ckpt); err != nil {
		t.Skipf("no Qwen2.5-0.5B at %s: %v", ckpt, err)
	}
	const golden = "../testdata/qwen2_real_golden.json.gz"
	raw, err := readGolden(golden)
	if err != nil {
		t.Skipf("no golden (%v) — run go generate -tags realckpt -run refforward ./decoder/", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load(ckpt, Options{}) // f32 resident → tight cosine
	if err != nil {
		t.Fatalf("Load(%s): %v", ckpt, err)
	}
	defer m.Close()
	a := m.w.Arch
	if a.Name != "qwen2" {
		t.Fatalf("arch = %q, want qwen2", a.Name)
	}
	t.Logf("qwen2-0.5B: %d layers, H=%d kv=%d headDim=%d inter=%d qkvBias tied=%v",
		a.NumLayers, a.NumHeads, a.NumKVHeads, a.HeadDim, a.IntermediateDim, a.TiedLMHead)

	cache := m.NewCache(len(g.PromptIDs) + g.NNew)
	var logits []float32
	for _, id := range g.PromptIDs {
		if logits, err = m.forward(id, cache); err != nil {
			t.Fatalf("forward: %v", err)
		}
	}
	gotArg := sampling.Argmax(logits)
	cos := logitCosine(logits, g.LastLogits)
	t.Logf("qwen2-0.5B parity: argmax got=%d want=%d | logit cosine=%.6f", gotArg, g.Argmax, cos)
	if gotArg != g.Argmax {
		t.Errorf("last argmax = %d, want %d", gotArg, g.Argmax)
	}
	if cos < 0.9999 { // f32 vs f32 — tight
		t.Errorf("last-logit cosine %.6f < 0.9999", cos)
	}

	got := make([]int, 0, g.NNew)
	for range g.NNew {
		id := sampling.Argmax(logits)
		got = append(got, id)
		if logits, err = m.forward(id, cache); err != nil {
			t.Fatalf("continuation forward: %v", err)
		}
	}
	t.Logf("qwen2-0.5B continuation got=%v want=%v", got, g.ContinuationIDs)
	for i := range g.ContinuationIDs {
		if got[i] != g.ContinuationIDs[i] {
			t.Errorf("continuation[%d] = %d, want %d", i, got[i], g.ContinuationIDs[i])
			break
		}
	}
	// Record the validated metrics (no-op unless GOINFER_MANIFEST_EMIT; skipped if any check
	// above failed). f32 vs f32 → the tightest oracle; argmax + continuation exact when green.
	emitParityRow(t, "qwen2", "full-forward-oracle", "refforward v0.2.0 f64, anchored to HF f32 (Qwen2.5-0.5B)", 100.0, float64(cos), float64(cos))
}
