//go:build realckpt

package decoder

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/internal/vision"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestSessionQwenVLReal_resend is IS-B1's tier-1 gate on the real Qwen3.5-0.8B (CPU, f32): the committed test image through
// goinfer's own preprocessing and tower, a prompt of text around it, then on one session a cold turn and a byte-identical
// resend, with and without Keep. Bars: the resend's first logits bit-identical to the cold turn's, its reuse and restore
// counted, no tower call, the same greedy tokens. It logs the prefill time of the whole-prompt path (the tower's rows given,
// as serve's feature cache gives them on a resend) and of the session's resend: one exploratory pair, not a benchmark row.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestSessionQwenVLReal_resend -v -timeout 30m
func TestSessionQwenVLReal_resend(t *testing.T) {
	testgate.RequireHeavy(t)
	ckpt := assetPath(t, "GOINFER_QWEN35VL_08B")
	pp, err := multimodal.LoadQwen3PreprocessConfig(ckpt)
	if err != nil {
		t.Fatal(err)
	}
	png, err := os.ReadFile("../testdata/qwen35vl_preprocess_image.png")
	if err != nil {
		t.Fatal(err)
	}
	pv, grid, err := multimodal.QwenPreprocess(png, pp)
	if err != nil {
		t.Fatal(err)
	}
	enc, err := vision.LoadQwen3VisionEncoder(ckpt, false)
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	feats, err := enc.Forward(pv, [][3]int{grid})
	if err != nil {
		t.Fatal(err)
	}
	towerDur := time.Since(t0)
	var cfg struct {
		ImageToken int `json:"image_token_id"`
	}
	raw, err := os.ReadFile(filepath.Join(ckpt, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil || cfg.ImageToken == 0 {
		t.Fatalf("image_token_id: %v (%d)", err, cfg.ImageToken)
	}
	m, err := Load(ckpt, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	hidden := m.w.Arch.HiddenDim
	nImg := len(feats) / hidden
	text := func(n, base int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = base + i
		}
		return ids
	}
	pre, post := text(24, 1000), text(40, 2000)
	ids := slices.Concat(pre, slices.Repeat([]int{cfg.ImageToken}, nImg), post)
	spans := []ImageSpan{{Pos: len(pre), Len: nImg, Hash: 0xfeed}}
	f := vlFixture{m: m, ids: ids, imgPos: len(pre), feats: feats, grid: grid, imageToken: cfg.ImageToken}
	t.Logf("prompt %d tokens, image %d rows (grid %v), tower %v", len(ids), nImg, grid, towerDur.Round(time.Millisecond))
	if pp.MergeSize != qwen35VLMerge {
		t.Fatalf("merge size %d, the fixture helper assumes %d", pp.MergeSize, qwen35VLMerge)
	}

	for _, tc := range []struct {
		name string
		keep int
	}{{"no keep", 0}, {"keep", len(ids) - 5}} {
		t.Run(tc.name, func(t *testing.T) {
			scope := KVScope{Keep: tc.keep}
			t0 := time.Now()
			whole := f.run(t, nil, scope, ids, spans, 1)
			wholeDur := time.Since(t0)
			s := m.NewSession(0)
			cold := f.run(t, s, scope, ids, spans, 8)
			t0 = time.Now()
			resend1 := f.run(t, s, scope, ids, spans, 1)
			resendDur := time.Since(t0)
			resend := f.run(t, s, scope, ids, spans, 8)
			ttft := func(s *Session) time.Duration { // the prefill alone: start to the first logits decode samples from
				t0 := time.Now()
				var d time.Duration
				sp := SamplingParams{LogitProcessor: func(prev []int, _ []float32) {
					if len(prev) == 0 {
						d = time.Since(t0)
					}
				}}
				var st <-chan int
				var g *Generation
				features := func() ([]float32, [][]float32, error) { return feats, nil, nil }
				ctx := WithKVScope(context.Background(), scope)
				if s == nil {
					st, g = m.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, [][3]int{grid}, qwen35VLMerge, cfg.ImageToken, 1, sp)
				} else {
					st, g = s.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, [][3]int{grid}, qwen35VLMerge, cfg.ImageToken, 1, sp)
				}
				for range st {
				}
				if err := g.Err(); err != nil {
					t.Fatal(err)
				}
				return d
			}
			t.Logf("exploratory, one pair: to the first logits, whole-prompt path %v (tower rows given), session resend %v",
				ttft(nil).Round(time.Millisecond), ttft(s).Round(time.Millisecond))
			want := len(ids)
			if tc.keep > 0 {
				want = tc.keep
			}
			checkReuse(t, "resend", resend, want, want, 0)
			checkReuse(t, "resend (timed, one token)", resend1, want, want, 0)
			checkBitEqual(t, "resend against the cold turn", resend.logits, cold.logits)
			if !slices.Equal(resend.tokens, cold.tokens) {
				t.Errorf("resend streamed %v, the cold turn %v", resend.tokens, cold.tokens)
			}
			if tc.keep == 0 {
				checkBitEqual(t, "the cold session turn against the whole-prompt path", cold.logits, whole.logits)
			}
			t.Logf("exploratory, one pair: whole-prompt prefill + 1 token %v (tower rows given); session resend + 1 token %v; checkpoint %d host bytes",
				wholeDur.Round(time.Millisecond), resendDur.Round(time.Millisecond), s.vl.ckpt.bytes())
		})
	}
}
