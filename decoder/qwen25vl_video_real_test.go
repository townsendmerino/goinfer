//go:build realckpt

package decoder

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestQwen25VLVideoReal is G-S15a and G-S15c on Qwen2.5-VL-3B, end to end in goinfer: the clip's PNG frames through
// QwenVideoPreprocess (grid equal, pixels within one 8-bit level of transformers'), goinfer's tower, and the decoder
// on transformers' prompt ids at 2 fps. The bar, as registered: positions equal, the last position at cosine >= 0.9999
// with an equal argmax, an equal argmax at every position after the video. The planted defect, which must miss it: the
// video's time step ignored. Past the bar, the greedy continuation must equal transformers' greedy through its own
// forward with the KV cache; transformers' generate() is reported beside it (on this clip it leaves its own forward's
// path at token 8, where the forward prefers the other token by 0.92 nats). Artifacts:
// scripts/s15_video_hf_reference.py real (~/goinfer-logs/is-c2/real).
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestQwen25VLVideoReal -v -timeout 30m
func TestQwen25VLVideoReal(t *testing.T) {
	testgate.RequireHeavy(t)
	ckpt := assetPath(t, "GOINFER_QWEN25VL_3B")
	home, _ := os.UserHomeDir()
	art := filepath.Join(home, "goinfer-logs", "is-c2", "real")
	raw, err := readTwoImageGolden(filepath.Join(art, "golden.json.gz"))
	if err != nil {
		t.Skipf("no artifacts (scripts/s15_video_hf_reference.py real): %v", err)
	}
	var g struct {
		FPS          float64 `json:"fps"`
		InputIDs     []int   `json:"input_ids"`
		Grid         [3]int  `json:"grid"`
		PixelValues  string  `json:"pixel_values"`
		Features     string  `json:"features"`
		PositionIDs  [][]int `json:"position_ids"`
		RopeDelta    int     `json:"rope_delta"`
		LogitsLast   string  `json:"logits_last"`
		Argmax       []int   `json:"argmax"`
		Continuation []int   `json:"continuation"`
		ContForward  []int   `json:"continuation_forward"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	pp, err := multimodal.LoadQwenPreprocessConfig(ckpt)
	if err != nil {
		t.Fatal(err)
	}
	var frames [][]byte
	for f := 0; ; f++ {
		b, err := os.ReadFile(filepath.Join(art, "frames", fmtFrame(f)))
		if err != nil {
			break
		}
		frames = append(frames, b)
	}
	pv, grid, err := multimodal.QwenVideoPreprocess(frames, pp)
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
	level := 1 / 255.0 / float64(min(pp.Std[0], pp.Std[1], pp.Std[2]))
	t.Logf("G-S15a: %d frames -> grid %v, max |diff| %.4g (one level %.4g)", len(frames), grid, worst, level)
	if worst > level+1e-5 {
		t.Errorf("G-S15a: pixels past one 8-bit level (%.4g)", worst)
	}

	enc, err := vision.LoadQwenVisionEncoder(ckpt, false)
	if err != nil {
		t.Fatal(err)
	}
	feats, err := enc.Forward(pv, [][3]int{grid})
	enc.Close()
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load(ckpt, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	hidden := m.w.Arch.HiddenDim
	fcos := logitCosine(feats, goldenF32(t, g.Features))
	t.Logf("tower on goinfer's pixels against transformers' features: cosine %.7f over %d tokens", fcos, len(feats)/hidden)

	const videoToken, merge, tokensPerSecond = 151656, 2, 2
	runs := multimodal.FindImageRuns(g.InputIDs, videoToken)
	if len(runs) != 1 {
		t.Fatalf("%d video runs in transformers' prompt, want 1", len(runs))
	}
	step := multimodal.QwenVideoTimeStep(tokensPerSecond, 2, g.FPS)
	spans := []ImageSpan{{Pos: runs[0][0], Len: runs[0][1], Video: true, TimeStep: step}}
	pos, err := vlprep.MRoPEPositions(g.InputIDs, spans, [][3]int{grid}, merge, 151655)
	if err != nil {
		t.Fatal(err)
	}
	for i := range pos {
		for a := range 3 {
			if pos[i][a] != g.PositionIDs[a][i] {
				t.Fatalf("position %d axis %d: %d, transformers %d", i, a, pos[i][a], g.PositionIDs[a][i])
			}
		}
	}
	if d := rope.MRoPEDelta(pos, len(g.InputIDs)); d != g.RopeDelta {
		t.Fatalf("rope delta %d, transformers %d", d, g.RopeDelta)
	}
	ctx := context.Background()
	videoEnd := spans[0].Pos + spans[0].Len
	want := goldenF32(t, g.LogitsLast)
	grade := func(what string, p [][3]int) bool {
		c := m.NewCache(len(g.InputIDs))
		cc := m.cpuCache(c)
		cc.MRopePos, cc.MRopeDelta = p, rope.MRoPEDelta(p, len(g.InputIDs))
		e := m.cpuEngine()
		hN, err := vlprep.PrefillSpliced(ctx, &e, g.InputIDs, spans, feats, cc, false)
		if err != nil {
			t.Fatal(err)
		}
		n := len(g.InputIDs)
		last := m.lmHeadN(hN[(n-1)*hidden:], 1)
		cos := logitCosine(last, want)
		agree, total := 0, 0
		for i := videoEnd; i < n; i++ {
			total++
			if sampling.Argmax(m.lmHeadN(hN[i*hidden:(i+1)*hidden], 1)) == g.Argmax[i] {
				agree++
			}
		}
		pass := cos >= 0.9999 && sampling.Argmax(last) == g.Argmax[n-1] && agree == total
		t.Logf("%s: last cosine %.7f, argmax %d (transformers %d), argmax equal at %d of %d positions after the video, pass %v", what, cos, sampling.Argmax(last), g.Argmax[n-1], agree, total, pass)
		return pass
	}
	if !grade("G-S15c", pos) {
		t.Error("G-S15c: misses the bar")
	}
	flat := slices.Clone(spans)
	flat[0].TimeStep = 1
	bad, _ := vlprep.MRoPEPositions(g.InputIDs, flat, [][3]int{grid}, merge, 151655)
	if grade("planted defect, time step ignored", bad) {
		t.Error("BLIND: the video's time step ignored still clears the bar")
	}

	c := m.NewCache(len(g.InputIDs) + len(g.ContForward))
	lg, err := m.prefillLogitsQwenVLSpans(ctx, g.InputIDs, spans, feats, pos, c)
	if err != nil {
		t.Fatal(err)
	}
	var cont []int
	for range g.ContForward {
		next := sampling.Argmax(lg)
		cont = append(cont, next)
		if lg, err = m.forward(next, c); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("greedy continuation, %d tokens\n goinfer                %v\n transformers forward   %v\n transformers generate  %v", len(cont), cont, g.ContForward, g.Continuation)
	if len(g.ContForward) == 0 || !slices.Equal(cont, g.ContForward) {
		t.Error("the greedy continuation differs from transformers' forward with its KV cache")
	}
}

func fmtFrame(f int) string { return string(rune('0'+f/10)) + string(rune('0'+f%10)) + ".png" }
