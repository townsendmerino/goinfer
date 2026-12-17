package engine

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/cost"
)

// mediaCall is one generator call a fakeMedia saw.
type mediaCall struct {
	name       string
	ids        []int
	spans      []decoder.ImageSpan
	pos, n     int
	grids      [][3]int
	merge, tok int
	max        int
	temp       float64
	rows       []float32
	deep       [][]float32
}

type fakeMedia struct {
	hidden  int
	calls   []mediaCall
	sawCtx  bool          // GenerateGemma4VLSpans was called
	counter *cost.Counter // the cost counter its context carried
}

func (f *fakeMedia) Config() *decoder.Config { return &decoder.Config{HiddenDim: f.hidden} }

func (f *fakeMedia) record(c mediaCall, features func() ([]float32, error)) (<-chan int, *decoder.Generation) {
	if features != nil {
		c.rows, _ = features()
	}
	f.calls = append(f.calls, c)
	ch := make(chan int)
	close(ch)
	return ch, &decoder.Generation{}
}

func (f *fakeMedia) GenerateAudio(_ context.Context, ids []int, pos, n int, feat func() ([]float32, error), max int, sp decoder.SamplingParams) (<-chan int, *decoder.Generation) {
	return f.record(mediaCall{name: "audio", ids: ids, pos: pos, n: n, max: max, temp: sp.Temperature}, feat)
}

func (f *fakeMedia) GenerateGemma4VLSpans(ctx context.Context, ids []int, spans []decoder.ImageSpan, feat func() ([]float32, error), max int, sp decoder.SamplingParams) (<-chan int, *decoder.Generation) {
	f.sawCtx, f.counter = true, cost.FromContext(ctx)
	return f.record(mediaCall{name: "gemma4", ids: ids, spans: spans, max: max, temp: sp.Temperature}, feat)
}

func (f *fakeMedia) GenerateQwenVLDeepstackSpans(_ context.Context, ids []int, spans []decoder.ImageSpan, feat func() ([]float32, [][]float32, error), grids [][3]int, merge, tok, max int, sp decoder.SamplingParams) (<-chan int, *decoder.Generation) {
	rows, deep, _ := feat()
	c := mediaCall{name: "qwen", ids: ids, spans: spans, grids: grids, merge: merge, tok: tok, max: max, temp: sp.Temperature, deep: deep}
	ch, g := f.record(c, nil)
	f.calls[len(f.calls)-1].rows = rows
	return ch, g
}

func (f *fakeMedia) GenerateVLCausalSpans(_ context.Context, ids []int, spans []decoder.ImageSpan, feat func() ([]float32, error), max int, sp decoder.SamplingParams) (<-chan int, *decoder.Generation) {
	return f.record(mediaCall{name: "causal", ids: ids, spans: spans, max: max, temp: sp.Temperature}, feat)
}

func (f *fakeMedia) GenerateVLSpans(_ context.Context, ids []int, spans []decoder.ImageSpan, feat func() ([]float32, error), max int, sp decoder.SamplingParams) (<-chan int, *decoder.Generation) {
	return f.record(mediaCall{name: "vl", ids: ids, spans: spans, max: max, temp: sp.Temperature}, feat)
}

func TestMedia_eachKindTakesItsGenerator(t *testing.T) {
	ids := []int{1, 2, 3, 4, 5, 6}
	spans := []decoder.ImageSpan{{Pos: 1, Len: 2, Hash: 9}, {Pos: 4, Len: 1, Hash: 8}}
	rows := []float32{1, 2, 3, 4, 5, 6}
	feat := func() ([]float32, error) { return rows, nil }
	grids := [][3]int{{1, 2, 2}, {1, 1, 2}}
	for _, c := range []struct {
		md   Media
		want mediaCall
	}{
		{Media{Kind: MediaImage, Spans: spans, Features: feat}, mediaCall{name: "vl", spans: spans}},
		{Media{Kind: MediaImageCausal, Spans: spans, Features: feat}, mediaCall{name: "causal", spans: spans}},
		{Media{Kind: MediaGemma4, Spans: spans, Features: feat}, mediaCall{name: "gemma4", spans: spans}},
		{Media{Kind: MediaAudio, Spans: spans[:1], Features: feat}, mediaCall{name: "audio", pos: 1, n: 2}},
		{Media{Kind: MediaQwen, Spans: spans, Features: feat, Grids: grids, Merge: 2, ImageToken: 77}, mediaCall{name: "qwen", spans: spans, grids: grids, merge: 2, tok: 77}},
	} {
		f := &fakeMedia{hidden: 2}
		tokens, _ := generateMedia(context.Background(), f, Request{PromptIDs: ids, MaxTokens: 11, Sampling: decoder.SamplingParams{Temperature: 0.5}, Media: &c.md})
		for range tokens {
		}
		want := c.want
		want.ids, want.max, want.temp, want.rows = ids, 11, 0.5, rows
		if len(f.calls) != 1 || !reflect.DeepEqual(f.calls[0], want) {
			t.Errorf("kind %d: calls %+v, want one %+v", c.md.Kind, f.calls, want)
		}
	}
}

func TestMedia_deepStackSplitsByHiddenDim(t *testing.T) {
	// two spans of 1 and 2 rows, HiddenDim 2: 6 merged values, then two DeepStack sets of 6 each
	flat := make([]float32, 18)
	for i := range flat {
		flat[i] = float32(i)
	}
	f := &fakeMedia{hidden: 2}
	md := &Media{Kind: MediaQwen, Spans: []decoder.ImageSpan{{Pos: 0, Len: 1}, {Pos: 3, Len: 2}}, DeepSets: 2,
		Features: func() ([]float32, error) { return flat, nil }}
	generateMedia(context.Background(), f, Request{Media: md})
	if len(f.calls) != 1 {
		t.Fatalf("%d calls, want 1", len(f.calls))
	}
	c := f.calls[0]
	if !slices.Equal(c.rows, flat[:6]) || len(c.deep) != 2 || !slices.Equal(c.deep[0], flat[6:12]) || !slices.Equal(c.deep[1], flat[12:18]) {
		t.Errorf("rows %v, deep %v; want %v then %v and %v", c.rows, c.deep, flat[:6], flat[6:12], flat[12:18])
	}
}

// TestMedia_localTakesTheMediaPathFirst: Local.Start sends a Media request to its generator before any text path; the
// speculative flag is set and there is no Pool, so a request that reached the session path would panic.
func TestMedia_localTakesTheMediaPathFirst(t *testing.T) {
	f := &fakeMedia{hidden: 2}
	md := &Media{Kind: MediaGemma4, Spans: []decoder.ImageSpan{{Pos: 0, Len: 1}}, Features: func() ([]float32, error) { return nil, nil }}
	st := Local{Speculative: true, media: f}.Start(context.Background(), Request{PromptIDs: []int{1}, MaxTokens: 2, Media: md})
	for range st.Tokens() {
	}
	st.Close()
	if len(f.calls) != 1 || f.calls[0].name != "gemma4" {
		t.Errorf("calls %+v, want one gemma4 call", f.calls)
	}
}

// TestMedia_qwenFeatureErrorReachesTheGenerator: both Qwen feature wrappers, with and without DeepStack sets, return
// the features' error and no rows.
func TestMedia_qwenFeatureErrorReachesTheGenerator(t *testing.T) {
	boom := errors.New("tower failed")
	for _, sets := range []int{0, 2} {
		var gotErr error
		f := &qwenErrFake{hidden: 2, err: &gotErr}
		md := &Media{Kind: MediaQwen, Spans: []decoder.ImageSpan{{Pos: 0, Len: 1}}, DeepSets: sets, Features: func() ([]float32, error) { return nil, boom }}
		generateMedia(context.Background(), f, Request{Media: md})
		if !errors.Is(gotErr, boom) {
			t.Errorf("DeepSets %d: the generator's features returned %v, want %v", sets, gotErr, boom)
		}
	}
}

// qwenErrFake records the error its Qwen generator's features return.
type qwenErrFake struct {
	fakeMedia
	err *error
}

func (f *qwenErrFake) GenerateQwenVLDeepstackSpans(_ context.Context, _ []int, _ []decoder.ImageSpan, feat func() ([]float32, [][]float32, error), _ [][3]int, _, _, _ int, _ decoder.SamplingParams) (<-chan int, *decoder.Generation) {
	rows, deep, err := feat()
	if rows != nil || deep != nil {
		err = errors.New("rows returned beside an error")
	}
	*f.err = err
	ch := make(chan int)
	close(ch)
	return ch, &decoder.Generation{}
}

func TestReport_carriesTheImageFields(t *testing.T) {
	r := reportOf(&decoder.Generation{ImgPrefillResident: true, ImgPrefillDecline: "no slot", DecodeResident: true})
	if !r.ImgPrefillResident || r.ImgPrefillDecline != "no slot" || !r.DecodeResident {
		t.Errorf("reportOf = %+v, want the three image fields copied", r)
	}
}

// onePoolCounting hands out one session and counts its checkouts and check-ins.
type onePoolCounting struct {
	s           *decoder.Session
	out, checks int
}

func (p *onePoolCounting) Acquire([]int) *decoder.Session { p.out++; return p.s }
func (p *onePoolCounting) Checkin(*decoder.Session)       { p.checks++ }

// TestLocal_cpuQwenImageTurnTakesASession: with no resident, a Qwen image turn runs on a pool session, so a resend reuses the
// first turn's rows (on the hybrid fixture, its whole prompt from the checkpoint) and runs no tower; the session goes back to
// the pool at Close.
func TestLocal_cpuQwenImageTurnTakesASession(t *testing.T) {
	raw, err := os.ReadFile("../testdata/qwen35vl_tiny_image_golden.json")
	if err != nil {
		t.Skipf("no golden: %v", err)
	}
	var g struct {
		InputIDs      []int     `json:"input_ids"`
		ImageToken    int       `json:"image_token_id"`
		ImageStart    int       `json:"image_token_start"`
		NImageTokens  int       `json:"n_image_tokens"`
		GridTHW       [][3]int  `json:"grid_thw"`
		ImageFeatures []float32 `json:"image_features"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	m, err := decoder.Load("../testdata/qwen35vl-tiny", decoder.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	pool := &onePoolCounting{s: m.NewSession(0)}
	towers := 0
	md := &Media{Kind: MediaQwen, Spans: []decoder.ImageSpan{{Pos: g.ImageStart, Len: g.NImageTokens, Hash: 0xfeed}},
		Features: func() ([]float32, error) { towers++; return g.ImageFeatures, nil }, Grids: g.GridTHW, Merge: 2, ImageToken: g.ImageToken}
	turn := func() *Report {
		st := Local{Model: m, Pool: pool}.Start(context.Background(), Request{PromptIDs: g.InputIDs, MaxTokens: 3, Media: md})
		for range st.Tokens() {
		}
		r := st.Report()
		st.Close()
		if r == nil || r.Err != nil {
			t.Fatalf("image turn: report %+v", r)
		}
		return r
	}
	if r := turn(); r.PrefillReused != 0 || !r.CheckpointSaved {
		t.Fatalf("first turn: reused %d, saved %v; want 0 and a saved checkpoint", r.PrefillReused, r.CheckpointSaved)
	}
	if r := turn(); r.PrefillReused != len(g.InputIDs) || r.CheckpointRestored != len(g.InputIDs) {
		t.Fatalf("resend: reused %d, restored at %d; want %d", r.PrefillReused, r.CheckpointRestored, len(g.InputIDs))
	}
	if towers != 1 || pool.out != 2 || pool.checks != 2 {
		t.Errorf("%d tower calls, %d checkouts, %d check-ins; want 1, 2, 2", towers, pool.out, pool.checks)
	}
}

// TestLocal_cpuImageTurnTakesASession: with no resident, a MediaImage turn (Gemma 3's bidirectional blocks) runs on a pool
// session too, so a resend reuses all but the prompt's last row and runs no tower.
func TestLocal_cpuImageTurnTakesASession(t *testing.T) {
	m, err := decoder.Load("../testdata/gemma3-vl-tiny", decoder.Options{})
	if err != nil {
		t.Fatalf("load the committed fixture: %v", err)
	}
	defer m.Close()
	ids := []int{2, 5, 6, 7, 30, 30, 30, 30, 8, 9, 10, 11}
	feats := make([]float32, 4*m.Config().HiddenDim)
	for i := range feats {
		feats[i] = float32(i%7) * 0.1
	}
	pool := &onePoolCounting{s: m.NewSession(0)}
	towers := 0
	md := &Media{Kind: MediaImage, Spans: []decoder.ImageSpan{{Pos: 4, Len: 4, Hash: 0xfeed}},
		Features: func() ([]float32, error) { towers++; return feats, nil }}
	var reused []int
	for range 2 {
		st := Local{Model: m, Pool: pool}.Start(context.Background(), Request{PromptIDs: ids, MaxTokens: 3, Media: md})
		for range st.Tokens() {
		}
		r := st.Report()
		st.Close()
		if r == nil || r.Err != nil {
			t.Fatalf("image turn: report %+v", r)
		}
		reused = append(reused, r.PrefillReused)
	}
	if reused[0] != 0 || reused[1] != len(ids)-1 || towers != 1 || pool.out != 2 || pool.checks != 2 {
		t.Errorf("reused %v, %d tower calls, %d checkouts, %d check-ins; want [0 %d], 1, 2, 2", reused, towers, pool.out, pool.checks, len(ids)-1)
	}
}

// TestLocal_cpuGemma4ImageTurnTakesASession: with no resident, a MediaGemma4 turn runs on a pool session too (it is checked
// out and back in). The fixture is not Gemma 4, so the turn itself is refused; the routing is what is under test.
func TestLocal_cpuGemma4ImageTurnTakesASession(t *testing.T) {
	m, err := decoder.Load("../testdata/gemma3-vl-tiny", decoder.Options{})
	if err != nil {
		t.Fatalf("load the committed fixture: %v", err)
	}
	defer m.Close()
	pool := &onePoolCounting{s: m.NewSession(0)}
	md := &Media{Kind: MediaGemma4, Spans: []decoder.ImageSpan{{Pos: 1, Len: 1, Hash: 1}},
		Features: func() ([]float32, error) { return make([]float32, m.Config().HiddenDim), nil }}
	st := Local{Model: m, Pool: pool}.Start(context.Background(), Request{PromptIDs: []int{2, 30, 3}, MaxTokens: 1, Media: md})
	for range st.Tokens() {
	}
	r := st.Report()
	st.Close()
	if r == nil || r.Err == nil {
		t.Errorf("a Gemma 4 image turn on a Gemma 3 model: report %+v, want an error", r)
	}
	if pool.out != 1 || pool.checks != 1 {
		t.Errorf("%d checkouts, %d check-ins; want 1, 1", pool.out, pool.checks)
	}
}
