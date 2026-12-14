//go:build realckpt

// REAL-WEIGHT layer-slice oracle for Qwen4-MoE (Qwen/Qwen4-35B-A3B, released bf16 weights), against transformers'
// own Qwen4MoeForCausalLM in float32 on the same slice.
//
// WHY A SLICE. The released checkpoint is 114 GB in bf16, a third of it the PLE n-gram table; a co-resident float32
// reference does not fit a 62 GB machine. Layers [0,4) are the coverage floor: layer_types is 3 Gated DeltaNet then 1
// QSA attention layer, the PLE sits on layer index 1 (ple_layer_ids [2] is 1-indexed), and every layer carries the two
// 4-stream gated residuals. The slice needs 16 of the 33 shards (58.8 GB) and is 49.8 GB itself.
//
// WHAT THIS COVERS THAT THE TINY GOLDEN CANNOT: the released config (nested text_config, model_type qwen4_moe, the QSA
// layers spelled full_attention), the released tensor layout (the model.language_model. prefix, the n-gram table in
// 128 ngram_embedding.shard_<k> blocks, disk-paged), and trained weights with real routing and real state magnitudes.
// It does not exercise QSA's block selection: the prompt is far under indexer_budget, so every block is selected.
//
// The slice and the golden come from docs/measurements/pt9a-qwen4-slice-2026-12-13 (cut_slice.py, ref_slice.py); the
// checkpoint directory is not tracked, only the golden is.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestQwen4Slice -v
package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

func TestQwen4Slice_realWeightOracle(t *testing.T) {
	testgate.RequireHeavy(t)
	const golden = "testdata/qwen4_moe_slice_golden.json.gz"
	const ckpt = "testdata/qwen4-moe-slice"

	raw, err := readGolden(golden)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden at %s", golden)
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if _, err := os.Stat(filepath.Join(ckpt, "model.safetensors")); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no slice checkpoint at %s (49.8 GB, untracked): cut it with docs/measurements/pt9a-qwen4-slice-2026-12-13/cut_slice.py", ckpt)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
		NLayers         int       `json:"n_layers"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load(ckpt, Options{Backend: "cpu"}) // f32 weights: the numeric gate, no quantization
	if err != nil {
		t.Fatalf("Load(%s): %v", ckpt, err)
	}
	defer m.Close()

	a := m.w.Arch
	if a.Name != "qwen4_moe" || a.NumLayers != g.NLayers || a.Qwen4 == nil || a.Qwen4Head == nil {
		t.Fatalf("arch = %q with %d layers (qwen4 params %v, head %v), want qwen4_moe with %d",
			a.Name, a.NumLayers, a.Qwen4 != nil, a.Qwen4Head != nil, g.NLayers)
	}
	// The coverage claim, asserted: 3 DeltaNet then 1 QSA layer (its indexer loaded), the PLE on layer index 1 only,
	// paged from the released table's 128 blocks.
	for i, wantLinear := range []bool{true, true, true, false} {
		if got := a.IsLinearLayer(i); got != wantLinear {
			t.Fatalf("IsLinearLayer(%d) = %v, want %v", i, got, wantLinear)
		}
	}
	if a.Qwen4Head.Layers[3].Indexer == nil {
		t.Error("layer 3 has no QSA indexer")
	}
	for i, ql := range a.Qwen4Head.Layers {
		if (ql.PLE != nil) != (i == 1) {
			t.Errorf("layer %d PLE loaded = %v, want only layer 1", i, ql.PLE != nil)
		}
	}
	if ple := a.Qwen4Head.Layers[1].PLE; ple != nil && (len(ple.DiskShards) != 128 || ple.NgramTable != nil) {
		t.Errorf("PLE n-gram table: %d disk shards, in memory %v; want the released 128 blocks paged from disk",
			len(ple.DiskShards), ple.NgramTable != nil)
	}
	if a.MoE == nil || a.MoE.NumExperts != 256 || a.MoE.TopK != 8 || a.Qwen4.HCCount != 4 || a.HiddenDim != 2048 {
		t.Errorf("MoE %v, hc_count %d, hidden %d; want 256 experts top-8, 4 streams, 2048", a.MoE, a.Qwen4.HCCount, a.HiddenDim)
	}

	cache := m.NewCache(len(g.PromptIDs) + g.NNew)
	var logits []float32
	for _, id := range g.PromptIDs {
		if logits, err = m.forward(id, cache); err != nil {
			t.Fatalf("forward: %v", err)
		}
	}
	gotArg := sampling.Argmax(logits)
	cos := logitCosine(logits, g.LastLogits)
	t.Logf("qwen4_moe slice (released weights, 3 DeltaNet + 1 QSA, PLE on layer 1): argmax got=%d want=%d | cosine=%.8f",
		gotArg, g.Argmax, cos)
	if gotArg != g.Argmax {
		t.Errorf("last argmax = %d, want %d", gotArg, g.Argmax)
	}
	if cos < 0.9999 {
		t.Errorf("last-logit cosine %.8f < 0.9999 on released weights", cos)
	}

	// Greedy continuation, each step recomputed from the prompt: recurrent DeltaNet state and the n-gram/conv history
	// drift as they accumulate, which a single-position compare misses.
	cur := append([]int(nil), g.PromptIDs...)
	for i := range g.NNew {
		c2 := m.NewCache(len(cur) + 1)
		var lg []float32
		for _, id := range cur {
			if lg, err = m.forward(id, c2); err != nil {
				t.Fatalf("forward: %v", err)
			}
		}
		nxt := sampling.Argmax(lg)
		if i < len(g.ContinuationIDs) && nxt != g.ContinuationIDs[i] {
			t.Errorf("continuation[%d] = %d, want %d", i, nxt, g.ContinuationIDs[i])
			break
		}
		cur = append(cur, nxt)
	}
}
