//go:build realckpt

package decoder

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestGemma4VideoReal is G-S15a, G-S15b and G-S15c on Gemma 4 E2B, on the 8-frame clip scripts/s15_video_hf_reference.py
// real writes, at 2 fps, against its gemma4real mode's transformers run:
//   - G-S15a: the PNG frames through Gemma4VideoPreprocess, each frame's patches within one 8-bit level of
//     transformers' and its positions equal; the prompt with goinfer's video block (Gemma4VideoBlock) tokenizes to
//     transformers' ids.
//   - G-S15b: goinfer's tower on goinfer's patches, frame by frame, every token at cosine >= 0.9999.
//   - G-S15c: the last position at cosine >= 0.9999 with an equal argmax; an equal argmax at every position after the
//     video (a prefill to the first, then decode steps); and the 24-token greedy continuation equal to transformers'
//     through its own forward.
//
// The planted defect, the per-frame "MM:SS" dropped from the prompt, must miss the last-position bar.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestGemma4VideoReal -v -timeout 60m
func TestGemma4VideoReal(t *testing.T) {
	testgate.RequireHeavy(t)
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_GEMMA4_E2B")
	if dir == "" {
		dir = filepath.Join(home, "models", "gemma-4-E2B-unq")
	}
	if strings.HasPrefix(dir, "/Volumes/") || strings.HasPrefix(dir, "/srv/models") {
		t.Fatalf("%s is the archive; benchmark and gate from ~/models", dir)
	}
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("no Gemma 4 E2B at %s", dir)
	}
	art := filepath.Join(home, "goinfer-logs", "is-c2", "real")
	var frames [][]byte
	for f := 0; ; f++ {
		b, err := os.ReadFile(filepath.Join(art, "frames", fmt.Sprintf("%02d.png", f)))
		if err != nil {
			break
		}
		frames = append(frames, b)
	}
	raw, err := readTwoImageGolden(filepath.Join(art, "gemma4-e2b.json.gz"))
	if len(frames) != 8 || err != nil {
		t.Skipf("%d frames, artifacts %v (scripts/s15_video_hf_reference.py real, then gemma4real)", len(frames), err)
	}
	var g struct {
		Meta struct {
			Text string `json:"text"`
		} `json:"meta"`
		FPS         float64    `json:"fps"`
		InputIDs    []int      `json:"input_ids"`
		PixelValues []string   `json:"pixel_values"`
		Positions   [][][2]int `json:"positions"`
		Features    string     `json:"features"`
		LogitsLast  string     `json:"logits_last"`
		Argmax      []int      `json:"argmax"`
		ContForward []int      `json:"continuation_forward"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}

	// G-S15a.
	fr, err := multimodal.Gemma4VideoPreprocess(frames)
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for f := range frames {
		hf := goldenF32(t, g.PixelValues[f])
		if len(fr.Patches[f]) != len(hf) || !slices.Equal(fr.Positions[f], g.Positions[f]) {
			t.Fatalf("G-S15a frame %d: %d values, positions equal %v; transformers %d values", f, len(fr.Patches[f]), slices.Equal(fr.Positions[f], g.Positions[f]), len(hf))
		}
		for i := range hf {
			worst = math.Max(worst, math.Abs(float64(fr.Patches[f][i]-hf[i])))
		}
	}
	t.Logf("G-S15a: %d frames, %d soft tokens a frame, max |diff| %.3g (one level %.3g)", len(frames), fr.Soft, worst, 1/255.0)
	if worst > 1/255.0+1e-6 {
		t.Errorf("G-S15a: max |diff| %.4g past one 8-bit level", worst)
	}
	times := make([]float64, len(frames))
	for i := range times {
		times[i] = float64(i) / g.FPS
	}
	tk, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(g.Meta.Text, multimodal.Gemma4VideoSoftToken) != 1 {
		t.Fatalf("transformers' template text holds %d video markers, want 1", strings.Count(g.Meta.Text, multimodal.Gemma4VideoSoftToken))
	}
	encode := func(block string) []int {
		ids, err := tk.Encode(strings.Replace(g.Meta.Text, multimodal.Gemma4VideoSoftToken, block, 1), false)
		if err != nil {
			t.Fatal(err)
		}
		return ids
	}
	ids := encode(multimodal.Gemma4VideoBlock(fr.Soft, times))
	if !slices.Equal(ids, g.InputIDs) {
		t.Fatalf("G-S15a: goinfer's prompt is %d ids, transformers' %d; first difference at %d", len(ids), len(g.InputIDs), firstDiff(ids, g.InputIDs))
	}
	t.Logf("G-S15a: the prompt with goinfer's video block equals transformers' %d ids", len(ids))

	// G-S15b.
	enc, err := vision.LoadGemma4Encoder(dir, false)
	if err != nil {
		t.Fatal(err)
	}
	var feats []float32
	for f := range frames {
		o, err := multimodal.Gemma4TowerFeatures(enc, nil, fr.Patches[f], fr.Positions[f])
		if err != nil {
			t.Fatal(err)
		}
		feats = append(feats, o...)
	}
	enc.Close()
	m, err := Load(dir, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	hidden := m.w.Arch.HiddenDim
	hf := goldenF32(t, g.Features)
	if len(feats) != len(hf) {
		t.Fatalf("G-S15b: %d features, transformers %d", len(feats), len(hf))
	}
	tw, _ := rowCosines(feats, hf, hidden)
	t.Logf("G-S15b: tower over %d frames (%d tokens), worst token cosine %.7f", len(frames), len(feats)/hidden, tw)
	if tw < 0.9999 {
		t.Errorf("G-S15b: worst token cosine %.7f < 0.9999", tw)
	}

	// G-S15c.
	videoTok, ok := tk.TokenID(multimodal.Gemma4VideoSoftToken)
	if !ok {
		t.Fatalf("the tokenizer has no %q", multimodal.Gemma4VideoSoftToken)
	}
	spansOf := func(ids []int) []ImageSpan {
		var spans []ImageSpan
		for _, r := range multimodal.FindImageRuns(ids, videoTok) {
			spans = append(spans, ImageSpan{Pos: r[0], Len: r[1]})
		}
		return spans
	}
	spans := spansOf(ids)
	if len(spans) != len(frames) {
		t.Fatalf("%d video runs, want %d frames", len(spans), len(frames))
	}
	ctx := context.Background()
	prefill := func(ids []int, spans []ImageSpan, c *KVCache) []float32 {
		lg, err := m.prefillLogitsGemma4VLSpans(ctx, ids, feats, spans, c)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(lg)
	}
	want := goldenF32(t, g.LogitsLast)
	c := m.NewCache(len(ids) + len(g.ContForward) + 1)
	last := prefill(ids, spans, c)
	cos := logitCosine(last, want)
	var cont []int
	lg := last
	for range g.ContForward {
		cont = append(cont, sampling.Argmax(lg))
		if lg, err = m.forward(cont[len(cont)-1], c); err != nil {
			t.Fatal(err)
		}
	}
	// The positions after the video, read as serve reads them: a prefill to the first, then decode steps on its cache.
	end := spans[len(spans)-1].Pos + spans[len(spans)-1].Len
	c2 := m.NewCache(len(ids) + 1)
	at := prefill(ids[:end+1], spans, c2)
	agree := 0
	for i := end; i < len(ids); i++ {
		if i > end {
			if at, err = m.forward(ids[i], c2); err != nil {
				t.Fatal(err)
			}
		}
		if sampling.Argmax(at) == g.Argmax[i] {
			agree++
		}
	}
	t.Logf("G-S15c: last cosine %.7f, argmax %d (transformers %d), argmax equal at %d of %d positions after the video", cos, sampling.Argmax(last), g.Argmax[len(ids)-1], agree, len(ids)-end)
	if cos < 0.9999 || sampling.Argmax(last) != g.Argmax[len(ids)-1] || agree != len(ids)-end {
		t.Errorf("G-S15c: misses the bar")
	}
	t.Logf("greedy continuation\n goinfer              %v\n transformers forward %v", cont, g.ContForward)
	if !slices.Equal(cont, g.ContForward) {
		t.Errorf("the greedy continuation differs from transformers' forward with its KV cache")
	}

	// The planted defect: each frame's block without its "MM:SS ".
	parts := make([]string, len(frames))
	for i := range parts {
		parts[i] = multimodal.Gemma4ImageBlockStart + strings.Repeat(multimodal.Gemma4VideoSoftToken, fr.Soft) + multimodal.Gemma4ImageBlockEnd
	}
	bare := encode(strings.Join(parts, " "))
	d := prefill(bare, spansOf(bare), m.NewCache(len(bare)))
	dc := logitCosine(d, want)
	t.Logf("planted defect, MM:SS dropped: last cosine %.7f, argmax %d (transformers %d)", dc, sampling.Argmax(d), g.Argmax[len(ids)-1])
	if dc >= 0.9999 && sampling.Argmax(d) == g.Argmax[len(ids)-1] {
		t.Errorf("BLIND: the dropped timestamps still clear the bar")
	}
}
