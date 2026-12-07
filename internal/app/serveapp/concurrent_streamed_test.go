package serveapp

import (
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/giw"
)

// buildStreamableGIW writes a synthetic Llama (experts 0) or Mixtral checkpoint whose int8 projections are 64 KB, so a
// --stream-weights load of it builds a pager, and returns it as a .giw.
func buildStreamableGIW(t *testing.T, layers, experts int) string {
	t.Helper()
	const hidden, heads, headDim, inter, vocab = 128, 4, 32, 512, 64
	q := heads * headDim
	dir := t.TempDir()
	arch, moe := `"model_type":"llama"`, ""
	if experts > 0 {
		arch = `"model_type":"mixtral"`
		moe = fmt.Sprintf(`"num_local_experts":%d,"num_experts_per_tok":2,`, experts)
	}
	cfg := fmt.Sprintf(`{%s,%s"vocab_size":%d,"hidden_size":%d,"num_hidden_layers":%d,"num_attention_heads":%d,
		"num_key_value_heads":%d,"head_dim":%d,"intermediate_size":%d,"max_position_embeddings":128,"rms_norm_eps":1e-6,
		"rope_theta":10000}`, arch, moe, vocab, hidden, layers, heads, heads, headDim, inter)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	ts, shapes := map[string][]float32{}, map[string][]int{}
	seed := 0
	add := func(name string, shape ...int) {
		seed++
		d := make([]float32, prod(shape))
		for i := range d {
			h := uint32((i+1)*2654435761 + seed*40503)
			d[i] = float32(int32(h)) / float32(1<<31) * 0.1
		}
		ts[name], shapes[name] = d, shape
	}
	add("model.embed_tokens.weight", vocab, hidden)
	add("model.norm.weight", hidden)
	add("lm_head.weight", vocab, hidden)
	for l := range layers {
		p := fmt.Sprintf("model.layers.%d", l)
		add(p+".self_attn.q_proj.weight", q, hidden)
		add(p+".self_attn.k_proj.weight", q, hidden)
		add(p+".self_attn.v_proj.weight", q, hidden)
		add(p+".self_attn.o_proj.weight", hidden, q)
		add(p+".input_layernorm.weight", hidden)
		add(p+".post_attention_layernorm.weight", hidden)
		if experts == 0 {
			add(p+".mlp.gate_proj.weight", inter, hidden)
			add(p+".mlp.up_proj.weight", inter, hidden)
			add(p+".mlp.down_proj.weight", hidden, inter)
			continue
		}
		add(p+".block_sparse_moe.gate.weight", experts, hidden)
		for e := range experts {
			ep := fmt.Sprintf("%s.block_sparse_moe.experts.%d.", p, e)
			add(ep+"w1.weight", inter, hidden)
			add(ep+"w3.weight", inter, hidden)
			add(ep+"w2.weight", hidden, inter)
		}
	}
	writeST(t, filepath.Join(dir, "model.safetensors"), ts, shapes)
	m, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int8"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	blob, err := decoder.SerializeWeightsForTarget(m.Weights(), "streamed-concurrency", decoder.GIWTargetForBackend("cpu"))
	m.Close()
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "model.giw")
	if err := os.WriteFile(out, giw.Write(blob, nil), 0o644); err != nil {
		t.Fatal(err)
	}
	return out
}

// TestSetConcurrency_streamedModels: serve runs -max-concurrent generations, capped by -kv-sessions, of a model that
// streams its weights through either expert pager mode or the dense layer pager.
func TestSetConcurrency_streamedModels(t *testing.T) {
	moe, dense := buildStreamableGIW(t, 2, 4), buildStreamableGIW(t, 8, 0)
	for _, c := range []struct {
		name  string
		path  string
		opts  decoder.Options
		want  int
		pager string // what the load logs when it builds the pager
	}{
		{"expert pager mmap", moe, decoder.Options{MoEPager: "mmap"}, 4, "expert paging (mmap)"},
		{"expert pager pool", moe, decoder.Options{MoEPager: "pool"}, 4, "expert paging (pread)"},
		{"layer pager", dense, decoder.Options{}, 4, "dense weight streaming"},
	} {
		t.Run(c.name, func(t *testing.T) {
			opts := c.opts
			opts.Backend, opts.StreamWeights, opts.WeightCacheBytes, opts.AcceptSlowMoE = "cpu", true, 1, true
			var log strings.Builder
			decoder.SetLogger(slog.New(slog.NewTextHandler(&log, nil)))
			m, err := decoder.Load(c.path, opts)
			decoder.SetLogger(nil)
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			if !strings.Contains(log.String(), c.pager) || m.ResidentActive() {
				t.Fatalf("the load built no %q pager on the CPU; it logged:\n%s", c.pager, log.String())
			}
			lm := &loadedModel{modelIdentity: modelIdentity{model: m, name: "m", fp: "fp"},
				modelConcurrency: modelConcurrency{sessions: newSessionLRU(m, 4, 0, "fp")}}
			line := lm.setConcurrency(config{maxConcurrent: 4, kvSessions: 4})
			if lm.concurrent != c.want {
				t.Fatalf("setConcurrency decided %d, want %d (line %q)", lm.concurrent, c.want, line)
			}
			if !strings.Contains(line, fmt.Sprintf("%d generations at once", c.want)) {
				t.Errorf("concurrency line %q does not report %d generations", line, c.want)
			}
			if line := lm.setConcurrency(config{maxConcurrent: 4, kvSessions: 2}); lm.concurrent != 2 {
				t.Errorf("-kv-sessions 2: decided %d, want 2 (line %q)", lm.concurrent, line)
			}
		})
	}
}
