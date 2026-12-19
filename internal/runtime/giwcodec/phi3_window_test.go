package giwcodec

import (
	"encoding/json"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
)

// TestReadHead_phi3Window: a bundle's head read gives a Phi-3 4k GGUF's window back when the bundle records none, and leaves alone a
// bundle that records one, one that records that there is none, one built from a config.json, and another family's.
func TestReadHead_phi3Window(t *testing.T) {
	mini := config.Config{ModelType: "phi3", MaxPositions: 4096, NumLayers: 32, HiddenDim: 3072, NumHeads: 32, NumKVHeads: 32,
		IntermediateDim: 8192, VocabSize: 32064, RMSNormEps: 1e-5, RoPEGlobalBase: 10000}
	with := func(edit func(*config.Config)) config.Config { c := mini; edit(&c); return c }
	for _, tc := range []struct {
		name, id  string
		cfg       config.Config
		want      int
		defaulted bool
	}{
		{"written before the reader had the window", "Phi-3-mini-4k-instruct-q4.gguf", mini, 2047, true},
		{"records the window", "m.gguf", with(func(c *config.Config) { c.SlidingWindow = 2047 }), 2047, false},
		{"records another window", "m.gguf", with(func(c *config.Config) { c.SlidingWindow = 1000 }), 1000, false},
		{"records that there is none", "m.gguf", with(func(c *config.Config) { c.SlidingWindow = config.WindowNone }), config.WindowNone, false},
		{"built from a config.json without one", "phi3-mini-4k", mini, 0, false},
		{"the 128k release", "m.gguf", with(func(c *config.Config) { c.MaxPositions = 131072 }), 0, false},
		{"another family", "m.gguf", with(func(c *config.Config) { c.ModelType = "llama" }), 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wr := &Writer{Arch: &darch.Architecture{}}
			if err := wr.WriteHeadGlobals(&darch.Weights{Cfg: tc.cfg}, tc.id); err != nil {
				t.Fatal(err)
			}
			r, cfgJSON, _, err := ReadHeadReader(wr.Buf)
			if err != nil {
				t.Fatal(err)
			}
			var got config.Config
			if err := json.Unmarshal(cfgJSON, &got); err != nil {
				t.Fatal(err)
			}
			if got.SlidingWindow != tc.want || r.Phi3WindowDefaulted != tc.defaulted {
				t.Errorf("window %d, defaulted %v; want %d, %v", got.SlidingWindow, r.Phi3WindowDefaulted, tc.want, tc.defaulted)
			}
			got.SlidingWindow = tc.cfg.SlidingWindow
			if a, _ := json.Marshal(got); string(a) != mustJSON(t, tc.cfg) {
				t.Errorf("the read changed more than the window:\n got %s\nwant %s", a, mustJSON(t, tc.cfg))
			}
		})
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
