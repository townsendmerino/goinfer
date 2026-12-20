package families

import (
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"

	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/ggufconfig"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// phi3Release is one released config.json of the phi3 model type, read from the publisher's repositories
// (huggingface.co/microsoft/<name>, config.json).
type phi3Release struct {
	name                           string
	ctx, layers, hidden, heads, kv uint32
	ffn, ropeDim                   uint32
	released                       uint32 // sliding_window; 0 stands for null
	wantDeclared, wantUndeclared   int    // the window the model runs, with the released key and with none
}

var phi3Releases = []phi3Release{
	{name: "Phi-3-mini-4k-instruct", ctx: 4096, layers: 32, hidden: 3072, heads: 32, kv: 32, ffn: 8192, ropeDim: 96, released: 2047, wantDeclared: 2047, wantUndeclared: 2047},
	{name: "Phi-3-medium-4k-instruct", ctx: 4096, layers: 40, hidden: 5120, heads: 40, kv: 10, ffn: 17920, ropeDim: 128, released: 2047, wantDeclared: 2047, wantUndeclared: 2047},
	{name: "Phi-3-mini-128k-instruct", ctx: 131072, layers: 32, hidden: 3072, heads: 32, kv: 32, ffn: 8192, ropeDim: 96, released: 262144},
	{name: "Phi-3-medium-128k-instruct", ctx: 131072, layers: 40, hidden: 5120, heads: 40, kv: 10, ffn: 17920, ropeDim: 128, released: 131072},
	{name: "Phi-3.5-mini-instruct", ctx: 131072, layers: 32, hidden: 3072, heads: 32, kv: 32, ffn: 8192, ropeDim: 96, released: 262144},
	{name: "phi-4", ctx: 16384, layers: 40, hidden: 5120, heads: 40, kv: 10, ffn: 17920, ropeDim: 128, released: 0},
	{name: "Phi-4-reasoning", ctx: 32768, layers: 40, hidden: 5120, heads: 40, kv: 10, ffn: 17920, ropeDim: 128, released: 0},
	{name: "Phi-4-mini-instruct", ctx: 131072, layers: 32, hidden: 3072, heads: 24, kv: 8, ffn: 8192, ropeDim: 96, released: 262144},
}

func (m phi3Release) config(t *testing.T, window *uint32) *Config {
	t.Helper()
	md := map[string]any{
		"general.architecture": "phi3",
		"phi3.context_length":  m.ctx, "phi3.block_count": m.layers,
		"phi3.embedding_length": m.hidden, "phi3.feed_forward_length": m.ffn,
		"phi3.attention.head_count": m.heads, "phi3.attention.head_count_kv": m.kv,
		"phi3.rope.dimension_count": m.ropeDim, "phi3.attention.layer_norm_rms_epsilon": float32(1e-5),
		"tokenizer.ggml.tokens": []any{"a", "b"},
	}
	if window != nil {
		md["phi3.attention.sliding_window"] = *window
	}
	g := &gguf.GGUFFile{Metadata: md}
	cfg, err := ggufconfig.Read(g)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// runWindow is the window the decoder runs cfg with, and whether its layers are local.
func runWindow(t *testing.T, cfg *Config) (int, bool) {
	t.Helper()
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return a.SlidingWindow, !a.IsGlobalLayer(0)
}

// TestPhi3Window_releases: each released phi3 config, as a GGUF that carries its window and as one that lost the key, runs the window
// the release was trained with, and a release without one runs full attention either way.
func TestPhi3Window_releases(t *testing.T) {
	for _, m := range phi3Releases {
		declared := &m.released
		if m.released == 0 {
			declared = nil // null in the release: a converter has nothing to write
		}
		for _, c := range []struct {
			name   string
			window *uint32
			want   int
		}{{"declared", declared, m.wantDeclared}, {"undeclared", nil, m.wantUndeclared}} {
			t.Run(m.name+"/"+c.name, func(t *testing.T) {
				got, local := runWindow(t, m.config(t, c.window))
				if got != c.want || local != (c.want > 0) {
					t.Errorf("window %d, local layers %v; want %d, %v", got, local, c.want, c.want > 0)
				}
			})
		}
	}
}

// TestPhi3Window_declarationWins: on the 4k shape the default never replaces a key the file carries, an explicit 0 included, and
// a window the file declares below its context is the one it runs.
func TestPhi3Window_declarationWins(t *testing.T) {
	for declared, want := range map[uint32]int{0: 0, 1000: 1000, 2047: 2047, 4096: 0, 262144: 0} {
		cfg := phi3Releases[0].config(t, &declared)
		if got, _ := runWindow(t, cfg); got != want {
			t.Errorf("declared %d: runs window %d, want %d", declared, got, want)
		}
		if config.DefaultPhi3Window(cfg) {
			t.Errorf("declared %d: the default was applied over the declaration", declared)
		}
	}
}

// TestPhi3Window_otherShapes: a 4,096-token phi3 file that is neither released 4k model keeps full attention.
func TestPhi3Window_otherShapes(t *testing.T) {
	for name, edit := range map[string]func(*phi3Release){
		"layers": func(m *phi3Release) { m.layers = 24 }, "hidden": func(m *phi3Release) { m.hidden = 2048 },
		"kv heads": func(m *phi3Release) { m.kv = 8 }, "ffn": func(m *phi3Release) { m.ffn = 4096 },
		"context": func(m *phi3Release) { m.ctx = 8192 },
	} {
		m := phi3Releases[0]
		edit(&m)
		if got, _ := runWindow(t, m.config(t, nil)); got != 0 {
			t.Errorf("%s changed: window %d, want full attention", name, got)
		}
	}
}

// TestPhi3Window_cudaAutoKV: of the released phi3 configs, read as GGUFs through the family's adapter, CUDA's --kv auto is f16 for
// Phi-3-mini-4k, with the window declared or filled in, and for those without a window; the others, Phi-3-medium-4k too, keep f32.
func TestPhi3Window_cudaAutoKV(t *testing.T) {
	for _, m := range phi3Releases {
		windows := map[string]*uint32{"undeclared": nil}
		if m.released != 0 {
			windows["declared"] = &m.released
		}
		for name, w := range windows {
			a, _, err := Resolve(m.config(t, w))
			if err != nil {
				t.Fatalf("%s/%s: %v", m.name, name, err)
			}
			f16 := memprice.CUDAF16AutoDecline(a.KVFacts()) == ""
			if want := m.name == "Phi-3-mini-4k-instruct" || a.SlidingWindow == 0; f16 != want {
				t.Errorf("%s/%s: auto f16 %v, want %v (window %d, %d positions)", m.name, name, f16, want, a.SlidingWindow, m.ctx)
			}
		}
	}
}
