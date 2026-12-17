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
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestQwen3VideoReal is G-S15a, G-S15b and G-S15c on Qwen3-VL-2B and Qwen3.5-0.8B, end to end in goinfer, on the
// 8-frame clip scripts/s15_video_hf_reference.py real writes, at 2 fps, against its qwen3real mode's transformers run:
//   - G-S15a: the PNG frames through QwenVideoPreprocess with the checkpoint's video config: grid equal, pixels within
//     one 8-bit level; the prompt with goinfer's video block (Qwen3VideoBlock) tokenizes to transformers' ids.
//   - G-S15b: goinfer's tower on goinfer's pixels, every token (and DeepStack token) at cosine >= 0.9999.
//   - G-S15c: positions equal; the last position at cosine >= 0.9999 with an equal argmax; an equal argmax at every
//     position after the video; and the 24-token greedy continuation equal to transformers' through its own forward.
//
// Planted defects, each must miss the last-position bar: the timestamps dropped from the prompt (both), and Qwen3-VL's
// DeepStack sets not added to the video rows.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestQwen3VideoReal -v -timeout 60m
func TestQwen3VideoReal(t *testing.T) {
	testgate.RequireHeavy(t)
	home, _ := os.UserHomeDir()
	art := filepath.Join(home, "goinfer-logs", "is-c2", "real")
	var frames [][]byte
	for f := 0; ; f++ {
		b, err := os.ReadFile(filepath.Join(art, "frames", fmt.Sprintf("%02d.png", f)))
		if err != nil {
			break
		}
		frames = append(frames, b)
	}
	if len(frames) != 8 {
		t.Skipf("%d frames under %s (scripts/s15_video_hf_reference.py real)", len(frames), art)
	}
	for _, c := range []struct{ name, env, golden string }{
		{"Qwen3-VL-2B", "GOINFER_QWEN3VL_2B", "qwen3vl-2b.json.gz"},
		{"Qwen3.5-0.8B", "GOINFER_QWEN35VL_08B", "qwen3.5-0.8b.json.gz"},
	} {
		t.Run(c.name, func(t *testing.T) {
			ckpt := assetPath(t, c.env)
			raw, err := readTwoImageGolden(filepath.Join(art, c.golden))
			if err != nil {
				t.Skipf("no artifacts (scripts/s15_video_hf_reference.py qwen3real): %v", err)
			}
			qwen3VideoReal(t, ckpt, frames, raw)
		})
	}
}

func qwen3VideoReal(t *testing.T, ckpt string, frames [][]byte, raw []byte) {
	var g struct {
		Meta struct {
			Text string `json:"text"`
		} `json:"meta"`
		FPS         float64  `json:"fps"`
		InputIDs    []int    `json:"input_ids"`
		Grid        [3]int   `json:"grid"`
		PixelValues string   `json:"pixel_values"`
		Features    string   `json:"features"`
		Deepstack   []string `json:"deepstack"`
		PositionIDs [][]int  `json:"position_ids"`
		RopeDelta   int      `json:"rope_delta"`
		LogitsLast  string   `json:"logits_last"`
		Argmax      []int    `json:"argmax"`
		ContForward []int    `json:"continuation_forward"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	vpp, err := multimodal.LoadQwen3VideoPreprocessConfig(ckpt)
	if err != nil {
		t.Fatal(err)
	}

	// G-S15a: pixels, then the prompt's ids with goinfer's block in place of the template's video marker.
	pv, grid, err := multimodal.QwenVideoPreprocess(frames, vpp)
	if err != nil {
		t.Fatal(err)
	}
	hfPV := goldenF32(t, g.PixelValues)
	if grid != g.Grid || len(pv) != len(hfPV) {
		t.Fatalf("G-S15a: grid %v (%d values), transformers %v (%d)", grid, len(pv), g.Grid, len(hfPV))
	}
	worst := 0.0
	for i := range pv {
		worst = math.Max(worst, math.Abs(float64(pv[i]-hfPV[i])))
	}
	level := 1 / 255.0 / float64(vpp.Std[0])
	t.Logf("G-S15a: %d frames -> grid %v, max |diff| %.4g (one level %.4g)", len(frames), grid, worst, level)
	if worst > level+1e-5 {
		t.Errorf("G-S15a: max |diff| %.4g past one 8-bit level", worst)
	}
	times := make([]float64, len(frames))
	for i := range times {
		times[i] = float64(i) / g.FPS
	}
	perGroup := multimodal.QwenMergedTokens([3]int{1, grid[1], grid[2]}, vpp.MergeSize)
	block := multimodal.Qwen3VideoBlock(perGroup, multimodal.Qwen3VideoPairTimes(times, vpp.TemporalPatchSize))
	marker := multimodal.QwenVisionStart + multimodal.QwenVideoPad + multimodal.QwenVisionEnd
	if strings.Count(g.Meta.Text, marker) != 1 {
		t.Fatalf("transformers' template text holds %d video markers, want 1", strings.Count(g.Meta.Text, marker))
	}
	tk, err := tokenizer.Load(filepath.Join(ckpt, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tk.Encode(strings.Replace(g.Meta.Text, marker, block, 1), false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, g.InputIDs) {
		t.Fatalf("G-S15a: goinfer's prompt is %d ids, transformers' %d; they differ (first at %d)", len(ids), len(g.InputIDs), firstDiff(ids, g.InputIDs))
	}
	t.Logf("G-S15a: the prompt with goinfer's video block equals transformers' %d ids", len(ids))

	// G-S15b: goinfer's tower on goinfer's pixels.
	enc, err := vision.LoadQwen3VisionEncoder(ckpt, false)
	if err != nil {
		t.Fatal(err)
	}
	merged, deep, err := enc.ForwardDeepstack(pv, [][3]int{grid})
	enc.Close()
	if err != nil {
		t.Fatal(err)
	}
	if len(deep) != len(g.Deepstack) {
		t.Fatalf("G-S15b: %d DeepStack sets, transformers %d", len(deep), len(g.Deepstack))
	}
	m, err := Load(ckpt, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	hidden := m.w.Arch.HiddenDim
	tw, _ := rowCosines(merged, goldenF32(t, g.Features), hidden)
	for k := range deep {
		w, _ := rowCosines(deep[k], goldenF32(t, g.Deepstack[k]), hidden)
		tw = min(tw, w)
	}
	t.Logf("G-S15b: tower over %d tokens and %d DeepStack sets, worst token cosine %.7f", len(merged)/hidden, len(deep), tw)
	if tw < 0.9999 {
		t.Errorf("G-S15b: worst token cosine %.7f < 0.9999", tw)
	}

	// G-S15c.
	videoTok, ok := tk.TokenID(multimodal.QwenVideoPad)
	if !ok {
		t.Fatalf("the tokenizer has no %q", multimodal.QwenVideoPad)
	}
	spansOf := func(ids []int) ([]ImageSpan, [][3]int) {
		var spans []ImageSpan
		var grids [][3]int
		for i := 0; i < len(ids); i++ {
			if ids[i] != videoTok || (i > 0 && ids[i-1] == videoTok) {
				continue
			}
			n := 0
			for i+n < len(ids) && ids[i+n] == videoTok {
				n++
			}
			spans = append(spans, ImageSpan{Pos: i, Len: n, Video: true})
			grids = append(grids, [3]int{1, grid[1], grid[2]})
		}
		return spans, grids
	}
	spans, grids := spansOf(ids)
	if len(spans) != grid[0] {
		t.Fatalf("%d video runs, want %d frame groups", len(spans), grid[0])
	}
	pos, err := vlprep.MRoPEPositions(ids, spans, grids, vpp.MergeSize, -1)
	if err != nil {
		t.Fatal(err)
	}
	samePos := len(pos) == len(g.PositionIDs[0])
	for i := 0; samePos && i < len(pos); i++ {
		for a := range 3 {
			samePos = samePos && pos[i][a] == g.PositionIDs[a][i]
		}
	}
	if !samePos || rope.MRoPEDelta(pos, len(ids)) != g.RopeDelta {
		t.Errorf("G-S15c: positions (or delta %d, transformers %d) differ", rope.MRoPEDelta(pos, len(ids)), g.RopeDelta)
	}
	ctx := context.Background()
	prefill := func(ids []int, spans []ImageSpan, pos [][3]int, deep [][]float32, c *KVCache) []float32 {
		if len(deep) > 0 {
			c.c.Deepstack = &deepstackRows{Spans: spans, Rows: deep}
		}
		lg, err := m.prefillLogitsQwenVLSpans(ctx, ids, spans, merged, pos, c)
		if err != nil {
			t.Fatal(err)
		}
		return lg
	}
	want := goldenF32(t, g.LogitsLast)
	c := m.NewCache(len(ids) + len(g.ContForward) + 1)
	last := slices.Clone(prefill(ids, spans, pos, deep, c)) // the hybrid's decode step reuses the returned buffer
	cos := logitCosine(last, want)
	var cont []int
	lg := last
	for range g.ContForward {
		cont = append(cont, sampling.Argmax(lg))
		if lg, err = m.forward(cont[len(cont)-1], c); err != nil {
			t.Fatal(err)
		}
	}
	end, t0 := spans[len(spans)-1].Pos+spans[len(spans)-1].Len, time.Now()
	agree := 0
	for i := end; i < len(ids); i++ {
		fmt.Fprintf(os.Stderr, "[G-S15c] prefix %d of %d after the video (%d tokens), %s elapsed\n", i-end+1, len(ids)-end, i+1, time.Since(t0).Round(time.Second)) // each position after the video, by its own prefix
		if sampling.Argmax(prefill(ids[:i+1], spans, pos[:i+1], deep, m.NewCache(i+1))) == g.Argmax[i] {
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

	// Planted defects.
	red := func(what string, last []float32) {
		c := logitCosine(last, want)
		t.Logf("planted defect, %s: last cosine %.7f, argmax %d (transformers %d)", what, c, sampling.Argmax(last), g.Argmax[len(ids)-1])
		if c >= 0.9999 && sampling.Argmax(last) == g.Argmax[len(ids)-1] {
			t.Errorf("BLIND: %s still clears the bar", what)
		}
	}
	group := multimodal.QwenVisionStart + strings.Repeat(multimodal.QwenVideoPad, perGroup) + multimodal.QwenVisionEnd
	noStamps := multimodal.QwenVisionStart + strings.Repeat(group, grid[0]) + multimodal.QwenVisionEnd
	bare, err := tk.Encode(strings.Replace(g.Meta.Text, marker, noStamps, 1), false)
	if err != nil {
		t.Fatal(err)
	}
	bs, bg := spansOf(bare)
	bp, err := vlprep.MRoPEPositions(bare, bs, bg, vpp.MergeSize, -1)
	if err != nil {
		t.Fatal(err)
	}
	red("timestamps dropped", prefill(bare, bs, bp, deep, m.NewCache(len(bare))))
	if len(deep) > 0 {
		red("DeepStack not added to the video rows", prefill(ids, spans, pos, nil, m.NewCache(len(ids))))
	}
}

func firstDiff(a, b []int) int {
	for i := range min(len(a), len(b)) {
		if a[i] != b[i] {
			return i
		}
	}
	return min(len(a), len(b))
}
