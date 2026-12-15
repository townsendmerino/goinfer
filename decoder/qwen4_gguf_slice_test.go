//go:build realckpt

// REAL-WEIGHT 4-layer slice check for Qwen4-MoE loaded from a released Q4_K_M GGUF
// (ggml-org/Qwen4-35B-A3B-GGUF, 3-shard split GGUF), against the bf16->f32 4-layer slice golden
// (decoder/testdata/qwen4_moe_slice_golden.json.gz) from transformers 5.27.1.
//
// Pre-stated quantization tolerance (before running): last-logit cosine >= 0.985 against the
// bf16->f32 golden (Q8_0/BF16 attention/GDN/embeddings, Q4_K routed experts, IQ4_NL paged PLE).
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestQwen4GGUFSlice -v
package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

func TestQwen4GGUFSlice_realWeightOracle(t *testing.T) {
	testgate.RequireHeavy(t)
	const golden = "testdata/qwen4_moe_slice_golden.json.gz"
	const ckpt = "testdata/qwen4-35b-a3b-q4_k_m-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"

	raw, err := readGolden(golden)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden at %s", golden)
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if _, err := os.Stat(ckpt); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no Q4_K_M GGUF at %s (untracked symlink to ~/models/qwen4-35b-a3b-q4_k_m-gguf)", ckpt)
	}

	var gold struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
		NLayers         int       `json:"n_layers"`
	}
	if err := json.Unmarshal(raw, &gold); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	g, err := OpenGGUFMmap(ckpt)
	if err != nil {
		t.Fatalf("OpenGGUFMmap: %v", err)
	}
	cfg, err := ggufConfig(g)
	if err != nil {
		g.Close()
		t.Fatalf("ggufConfig: %v", err)
	}
	if cfg.NumLayers < gold.NLayers {
		g.Close()
		t.Fatalf("GGUF has %d layers, slice wants %d", cfg.NumLayers, gold.NLayers)
	}
	cfg.NumLayers = gold.NLayers
	cfg.LayerTypes = cfg.LayerTypes[:gold.NLayers]
	arch, _, err := resolveArchitecture(cfg)
	if err != nil {
		g.Close()
		t.Fatalf("resolveArchitecture: %v", err)
	}
	w, err := wbuild.BuildWeightsFromGGUF(cfg, arch, g, quantNone, false, true, false, false, nil, "", nil, wbuildHooks(nil))
	if err != nil {
		g.Close()
		t.Fatalf("BuildWeightsFromGGUF: %v", err)
	}
	w.GGUF = g
	be, _ := NewBackend("")
	m := &Model{w: w, be: be, eosIDs: w.Cfg.EOSIDs()}
	defer m.Close()

	a := m.w.Arch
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
	if ple := a.Qwen4Head.Layers[1].PLE; ple == nil || len(ple.DiskShards) != 1 || ple.DiskShards[0].RowInto == nil || ple.NgramTable != nil {
		t.Fatalf("PLE n-gram table must be demand-paged via RowDequantizer (NgramTable nil, 1 DiskShard with RowInto)")
	}
	if a.MoE == nil || a.MoE.NumExperts != 256 || a.MoE.TopK != 8 || a.Qwen4.HCCount != 4 || a.HiddenDim != 2048 {
		t.Errorf("MoE %v, hc_count %d, hidden %d; want 256 experts top-8, 4 streams, 2048", a.MoE, a.Qwen4.HCCount, a.HiddenDim)
	}

	cache := m.NewCache(len(gold.PromptIDs) + gold.NNew)
	var logits []float32
	for _, id := range gold.PromptIDs {
		if logits, err = m.forward(id, cache); err != nil {
			t.Fatalf("forward: %v", err)
		}
	}
	gotArg := sampling.Argmax(logits)
	cos := logitCosine(logits, gold.LastLogits)
	t.Logf("qwen4exp Q4_K_M GGUF 4-layer slice vs bf16->f32 golden: argmax got=%d want=%d | cosine=%.8f",
		gotArg, gold.Argmax, cos)
	const minCosine = 0.985
	if cos < minCosine {
		t.Errorf("last-logit cosine %.8f < %.3f (pre-stated Q4_K_M tolerance)", cos, minCosine)
	}
}
