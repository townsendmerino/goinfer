package decoder

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/vision"
)

// TestQwen25VL_e2eChain runs the REAL goinfer pipeline end-to-end: the aikit ViT
// encoder (Forward on the golden pixel_values) → the decoder image prefill (inject
// + m-RoPE) → logits, matched against HF. Unlike TestQwen25VL_imageParity (which
// feeds the GOLDEN image_features to isolate the decoder), this chains the two
// stages goinfer actually wires, so it catches an encoder↔decoder seam mismatch.
func TestQwen25VL_e2eChain(t *testing.T) {
	const golden = "../testdata/qwen25vl_tiny_image_golden.json"
	const ckpt = "../testdata/qwen25vl-tiny"
	raw, err := os.ReadFile(golden)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden — run go generate -run refforward ./decoder/")
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if _, err := os.Stat(ckpt); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no checkpoint — restore the committed fixture (built by its pin script; refforward's docs/anchors.md names it)")
	}
	var g struct {
		InputIDs     []int     `json:"input_ids"`
		ImageToken   int       `json:"image_token_id"`
		ImageStart   int       `json:"image_token_start"`
		NImageTokens int       `json:"n_image_tokens"`
		GridTHW      [][3]int  `json:"grid_thw"`
		PixelValues  []float32 `json:"pixel_values"`
		Argmax       int       `json:"argmax"`
		LastLogits   []float32 `json:"last_logits"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	const merge = 2

	enc, err := vision.LoadQwenVisionEncoder(ckpt, false)
	if err != nil {
		t.Fatalf("LoadQwenVisionEncoder: %v", err)
	}
	feats, err := enc.Forward(g.PixelValues, g.GridTHW) // ViT + merger → merged features
	if err != nil {
		t.Fatalf("encoder Forward: %v", err)
	}

	m, err := Load(ckpt, Options{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	mropePos, err := rope.MRoPEPositions(g.InputIDs, g.ImageToken, g.GridTHW, merge)
	if err != nil {
		t.Fatalf("mropePositions: %v", err)
	}
	cache := m.NewCache(len(g.InputIDs))
	logits, err := m.prefillLogitsQwenVL(context.Background(), g.InputIDs, feats, g.ImageStart, g.NImageTokens, mropePos, cache)
	if err != nil {
		t.Fatalf("prefillLogitsQwenVL: %v", err)
	}
	gotArg := sampling.Argmax(logits)
	cos := logitCosine(logits, g.LastLogits)
	t.Logf("qwen2.5-VL e2e (encoder→decoder): argmax got=%d want=%d | cosine=%.6f", gotArg, g.Argmax, cos)
	if gotArg != g.Argmax {
		t.Errorf("e2e argmax = %d, want %d", gotArg, g.Argmax)
	}
	// Relative L2, not cosine: a wrong position layout moves these logits well under 1% and still reads a cosine near 1.
	rel := relL2(logits, g.LastLogits)
	t.Logf("e2e relative L2 %.3g", rel)
	if rel > 1e-5 {
		t.Errorf("e2e last-logit relative L2 %.3g > 1e-5", rel)
	}
	// tiny-golden: goinfer's full vision-encoder→text-decoder pass vs the HF forward of the seeded
	// qwen2.5-VL-tiny fixture.
	emitParityRow(t, "qwen2_5_vl", "tiny-golden", "HF (qwen2.5-VL-tiny seeded fixture, e2e encoder→decoder)", 100.0, float64(cos), float64(cos))
}

// TestQwen25VL_imageParity is the P5 end-to-end decoder gate: inject the (HF
// golden) merged image features at the <image> run + thread m-RoPE 3D positions
// through the prefill, and match HF's last-position logits. Decoupled from the ViT
// (uses the pinned image_features, like the Gemma 3 image gate) so this isolates
// the decoder-side image path — feature injection, causal (not bidirectional)
// attention over the image tokens, and m-RoPE.
func TestQwen25VL_imageParity(t *testing.T) {
	const golden = "../testdata/qwen25vl_tiny_image_golden.json"
	const ckpt = "../testdata/qwen25vl-tiny"
	raw, err := os.ReadFile(golden)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden — run go generate -run refforward ./decoder/")
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if _, err := os.Stat(ckpt); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no checkpoint — restore the committed fixture (built by its pin script; refforward's docs/anchors.md names it)")
	}
	var g struct {
		InputIDs      []int     `json:"input_ids"`
		ImageToken    int       `json:"image_token_id"`
		ImageStart    int       `json:"image_token_start"`
		NImageTokens  int       `json:"n_image_tokens"`
		GridTHW       [][3]int  `json:"grid_thw"`
		ImageFeatures []float32 `json:"image_features"`
		Argmax        int       `json:"argmax"`
		LastLogits    []float32 `json:"last_logits"`
		Continuation  []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	const merge = 2 // testdata/qwen25vl-tiny spatial_merge_size

	m, err := Load(ckpt, Options{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	mropePos, err := rope.MRoPEPositions(g.InputIDs, g.ImageToken, g.GridTHW, merge)
	if err != nil {
		t.Fatalf("mropePositions: %v", err)
	}
	cache := m.NewCache(len(g.InputIDs) + len(g.Continuation))
	logits, err := m.prefillLogitsQwenVL(context.Background(), g.InputIDs, g.ImageFeatures, g.ImageStart, g.NImageTokens, mropePos, cache)
	if err != nil {
		t.Fatalf("prefillLogitsQwenVL: %v", err)
	}
	gotArg := sampling.Argmax(logits)
	cos := logitCosine(logits, g.LastLogits)
	t.Logf("qwen2.5-VL image parity: argmax got=%d want=%d | logit cosine=%.6f", gotArg, g.Argmax, cos)
	if gotArg != g.Argmax {
		t.Errorf("image-path argmax = %d, want %d", gotArg, g.Argmax)
	}
	rel := relL2(logits, g.LastLogits)
	t.Logf("image-path relative L2 %.3g", rel)
	if rel > 1e-5 {
		t.Errorf("image-path last-logit relative L2 %.3g > 1e-5", rel)
	}

	// Decode past the image prompt — gates decode-time m-RoPE (positions resume at
	// seqPos+rope.MRoPEDelta). The cache carries mropePos+rope.MRoPEDelta from the prefill.
	got := make([]int, 0, len(g.Continuation))
	for range g.Continuation {
		id := sampling.Argmax(logits)
		got = append(got, id)
		if logits, err = m.forward(id, cache); err != nil {
			t.Fatalf("continuation forward: %v", err)
		}
	}
	t.Logf("qwen2.5-VL decode continuation: got=%v want=%v", got, g.Continuation)
	for i := range g.Continuation {
		if got[i] != g.Continuation[i] {
			t.Errorf("continuation[%d] = %d, want %d", i, got[i], g.Continuation[i])
			break
		}
	}
}

// TestQwen25VL_generate gates the GenerateQwenVL streaming entry (the API serve
// calls): greedy generation from the image prompt must match HF's pinned greedy
// continuation token-for-token — exercising prefill (inject + m-RoPE) and decode
// (m-RoPE delta) through the public generation loop.
func TestQwen25VL_generate(t *testing.T) {
	const golden = "../testdata/qwen25vl_tiny_image_golden.json"
	const ckpt = "../testdata/qwen25vl-tiny"
	raw, err := os.ReadFile(golden)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden — run go generate -run refforward ./decoder/")
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if _, err := os.Stat(ckpt); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no checkpoint")
	}
	var g struct {
		InputIDs      []int     `json:"input_ids"`
		ImageToken    int       `json:"image_token_id"`
		ImageStart    int       `json:"image_token_start"`
		NImageTokens  int       `json:"n_image_tokens"`
		GridTHW       [][3]int  `json:"grid_thw"`
		ImageFeatures []float32 `json:"image_features"`
		Continuation  []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	m, err := Load(ckpt, Options{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	features := func() ([]float32, error) { return g.ImageFeatures, nil }
	ch, gen := m.GenerateQwenVL(context.Background(), g.InputIDs, g.ImageStart, g.NImageTokens, 0, features,
		g.GridTHW, 2, g.ImageToken, len(g.Continuation), SamplingParams{})
	var got []int
	for id := range ch {
		got = append(got, id)
	}
	if gen.Err() != nil {
		t.Fatalf("GenerateQwenVL: %v", gen.Err())
	}
	t.Logf("GenerateQwenVL greedy: got=%v want=%v", got, g.Continuation)
	if len(got) != len(g.Continuation) {
		t.Fatalf("generated %d tokens, want %d", len(got), len(g.Continuation))
	}
	for i := range g.Continuation {
		if got[i] != g.Continuation[i] {
			t.Errorf("token[%d] = %d, want %d", i, got[i], g.Continuation[i])
			break
		}
	}
}

// TestQwen25VL_textParity loads the tiny Qwen2.5-VL checkpoint (scripts/
// the qwen25vl_tiny pin script (refforward's docs/anchors.md)) through goinfer's loader + forward and asserts the
// TEXT-ONLY path matches the HF golden — the P5 invariant: a Qwen2.5-VL
// checkpoint's text decoder (vision tower / merger ignored) loads and runs exactly
// like a Qwen2, since m-RoPE degenerates to scalar RoPE when the 3 position
// components are equal (all text tokens). This is the prerequisite before the
// image seam (m-RoPE 3D positions + the ViT) in later increments.
func TestQwen25VL_textParity(t *testing.T) {
	textParity{
		golden: "../testdata/qwen25vl_tiny_text_golden.json", ckpt: "../testdata/qwen25vl-tiny", pin: "the qwen25vl_tiny pin script (refforward's docs/anchors.md)",
		label: "qwen2.5-VL text parity",
	}.run(t)
}
