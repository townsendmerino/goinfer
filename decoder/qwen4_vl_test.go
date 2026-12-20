package decoder

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// makeQwen4VLTinyDir copies testdata/qwen4-moe-tiny into a temp dir and adds
// mrope_section [2,1,1] + mrope_interleaved: true (matching rotary_dim/2 = 4).
func makeQwen4VLTinyDir(t *testing.T) string {
	t.Helper()
	src := "testdata/qwen4-moe-tiny"
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatalf("unmarshal config: %v", err)
	}
	rp := cfg["rope_parameters"].(map[string]any)
	rp["mrope_section"] = []int{2, 1, 1}
	rp["mrope_interleaved"] = true
	cfg["model_type"] = "qwen4_moe"

	out, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("marshal config: %v", err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), out, 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}
	weights, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Fatalf("read weights: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), weights, 0o644); err != nil {
		t.Fatalf("write weights: %v", err)
	}
	return dir
}

// TestQwen4VL_mropeAndPLE verifies Qwen4-MoE multimodal prefill + decode:
//   - image features are spliced into the residual stream,
//   - 3D m-RoPE rotates QSA attention and indexer keys differently from scalar positions,
//   - PLE receives the prompt's token IDs (including image_token_id at image positions),
//   - GenerateQwenVL streams tokens end-to-end with mropeDelta applied on decode.
func TestQwen4VL_mropeAndPLE(t *testing.T) {
	dir := makeQwen4VLTinyDir(t)
	m, err := Load(dir, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	const (
		imgTok  = 42
		imgPos  = 2
		imgLen  = 4 // 1x4x4 grid with merge=2 -> 4 merged tokens
		merge   = 2
		otherID = 43
	)
	hidden := m.Config().HiddenDim
	ids := []int{5, 11, imgTok, imgTok, imgTok, imgTok, 19, 23}
	grid := [][3]int{{1, 4, 4}}
	mropePos, err := rope.MRoPEPositions(ids, imgTok, grid, merge)
	if err != nil {
		t.Fatalf("MRoPEPositions: %v", err)
	}
	feats := make([]float32, imgLen*hidden)
	for i := range feats {
		feats[i] = float32(((i*17+3)%29)-14) * 0.05
	}

	ctx := context.Background()
	cacheBase := m.NewCache(32)
	baseLogits, err := m.prefillLogitsQwenVL(ctx, ids, feats, imgPos, imgLen, mropePos, cacheBase)
	if err != nil {
		t.Fatalf("prefillLogitsQwenVL: %v", err)
	}
	for i, v := range baseLogits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite logit[%d] = %v", i, v)
		}
	}

	// 1. Spliced image features must change logits vs zero features.
	zeroFeats := make([]float32, len(feats))
	zeroLogits, err := m.prefillLogitsQwenVL(ctx, ids, zeroFeats, imgPos, imgLen, mropePos, m.NewCache(32))
	if err != nil {
		t.Fatalf("zero features prefill: %v", err)
	}
	if maxAbsDiff(baseLogits, zeroLogits) < 1e-4 {
		t.Fatalf("image features had no effect on Qwen4 VL logits (maxAbs=%g)", maxAbsDiff(baseLogits, zeroLogits))
	}

	// 2. 3D m-RoPE must change QSA logits vs flat scalar [i, i, i] positions.
	scalarPos := make([][3]int, len(ids))
	for i := range scalarPos {
		scalarPos[i] = [3]int{i, i, i}
	}
	scalarLogits, err := m.prefillLogitsQwenVL(ctx, ids, feats, imgPos, imgLen, scalarPos, m.NewCache(32))
	if err != nil {
		t.Fatalf("scalar pos prefill: %v", err)
	}
	if maxAbsDiff(baseLogits, scalarLogits) < 1e-4 {
		t.Fatalf("3D m-RoPE had no effect on Qwen4 VL logits vs scalar positions (maxAbs=%g)", maxAbsDiff(baseLogits, scalarLogits))
	}

	// 3. PLE receives ids[i] (including image_token_id at image positions): changing the
	// placeholder token ID while keeping feats and mropePos identical must change logits.
	idsAlt := append([]int(nil), ids...)
	for i := imgPos; i < imgPos+imgLen; i++ {
		idsAlt[i] = otherID
	}
	altLogits, err := m.prefillLogitsQwenVL(ctx, idsAlt, feats, imgPos, imgLen, mropePos, m.NewCache(32))
	if err != nil {
		t.Fatalf("alt PLE id prefill: %v", err)
	}
	if maxAbsDiff(baseLogits, altLogits) < 1e-5 {
		t.Fatalf("PLE token ID at image positions had no effect on Qwen4 VL logits (maxAbs=%g)", maxAbsDiff(baseLogits, altLogits))
	}

	// 4. End-to-end GenerateQwenVL streams greedy tokens and matches manual decode with mropeDelta.
	ch, gen := m.GenerateQwenVL(ctx, ids, imgPos, imgLen, 0, func() ([]float32, error) {
		return feats, nil
	}, grid, merge, imgTok, 4, SamplingParams{Temperature: 0})
	var streamed []int
	for tok := range ch {
		streamed = append(streamed, tok)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("GenerateQwenVL err: %v", err)
	}
	if len(streamed) != 4 {
		t.Fatalf("GenerateQwenVL produced %d tokens, want 4", len(streamed))
	}
	// Verify first token matches argmax(baseLogits) and subsequent tokens match manual decode.
	curLogits := baseLogits
	for step, gotTok := range streamed {
		wantTok := sampling.Argmax(curLogits)
		if gotTok != wantTok {
			t.Fatalf("step %d: GenerateQwenVL tok=%d, want %d", step, gotTok, wantTok)
		}
		if step+1 < len(streamed) {
			curLogits, err = m.forward(gotTok, cacheBase)
			if err != nil {
				t.Fatalf("manual forward step %d: %v", step, err)
			}
		}
	}
}
