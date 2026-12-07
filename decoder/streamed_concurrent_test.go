package decoder

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// scShape is a synthetic Llama- or Mixtral-shaped checkpoint whose streamed weights are large enough to page: every int8
// projection is at least 64 KB, so its page-aligned interior is non-empty on 4 KB and 16 KB pages alike.
type scShape struct {
	layers, experts, topK int // experts 0: a dense Llama
	hidden, inter         int
}

// scFixture writes s as a safetensors checkpoint and returns its .giw at int8.
func scFixture(t *testing.T, s scShape) string {
	t.Helper()
	const heads, headDim, vocab = 4, 32, 256
	dir := t.TempDir()
	arch, moe := `"architectures":["LlamaForCausalLM"],"model_type":"llama"`, ""
	if s.experts > 0 {
		arch = `"architectures":["MixtralForCausalLM"],"model_type":"mixtral"`
		moe = fmt.Sprintf(`"num_local_experts":%d,"num_experts_per_tok":%d,`, s.experts, s.topK)
	}
	cfg := fmt.Sprintf(`{%s,"hidden_size":%d,"intermediate_size":%d,"num_hidden_layers":%d,"num_attention_heads":%d,
		"num_key_value_heads":%d,"head_dim":%d,%s"vocab_size":%d,"max_position_embeddings":512,"rms_norm_eps":1e-6,
		"rope_theta":10000,"tie_word_embeddings":false,"bos_token_id":1,"eos_token_id":2}`,
		arch, s.hidden, s.inter, s.layers, heads, heads, headDim, moe, vocab)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	seed := uint32(7)
	r := func(n int, scale float32) []float32 { seed++; return ogRand(n, seed, scale) }
	ones := func(n int) []float32 {
		d := make([]float32, n)
		for i := range d {
			d[i] = 1
		}
		return d
	}
	h, q, f := s.hidden, heads*headDim, s.inter
	ts := map[string]stTensor{
		"model.embed_tokens.weight": {[]int{vocab, h}, r(vocab*h, 1)},
		"model.norm.weight":         {[]int{h}, ones(h)},
		"lm_head.weight":            {[]int{vocab, h}, r(vocab*h, 0.2)},
	}
	for l := range s.layers {
		p := func(n string) string { return fmt.Sprintf("model.layers.%d%s", l, n) }
		ts[p(".self_attn.q_proj.weight")] = stTensor{[]int{q, h}, r(q*h, 0.1)}
		ts[p(".self_attn.k_proj.weight")] = stTensor{[]int{q, h}, r(q*h, 0.1)}
		ts[p(".self_attn.v_proj.weight")] = stTensor{[]int{q, h}, r(q*h, 0.1)}
		ts[p(".self_attn.o_proj.weight")] = stTensor{[]int{h, q}, r(h*q, 0.1)}
		ts[p(".input_layernorm.weight")] = stTensor{[]int{h}, ones(h)}
		ts[p(".post_attention_layernorm.weight")] = stTensor{[]int{h}, ones(h)}
		if s.experts == 0 {
			ts[p(".mlp.gate_proj.weight")] = stTensor{[]int{f, h}, r(f*h, 0.1)}
			ts[p(".mlp.up_proj.weight")] = stTensor{[]int{f, h}, r(f*h, 0.1)}
			ts[p(".mlp.down_proj.weight")] = stTensor{[]int{h, f}, r(h*f, 0.1)}
			continue
		}
		ts[p(".block_sparse_moe.gate.weight")] = stTensor{[]int{s.experts, h}, r(s.experts*h, 0.5)}
		for e := range s.experts {
			ep := func(n string) string { return p(fmt.Sprintf(".block_sparse_moe.experts.%d.%s.weight", e, n)) }
			ts[ep("w1")] = stTensor{[]int{f, h}, r(f*h, 0.1)}
			ts[ep("w3")] = stTensor{[]int{f, h}, r(f*h, 0.1)}
			ts[ep("w2")] = stTensor{[]int{h, f}, r(h*f, 0.1)}
		}
	}
	writeSafetensors(t, filepath.Join(dir, "model.safetensors"), ts)
	return ogGIW(t, dir, "int8")
}

// scCase is one way a model streams its weights.
type scCase struct {
	name  string
	shape scShape
	opts  Options
	// concurrent is what CPUConcurrentSafe must answer for the load.
	concurrent bool
}

// scCases are the three streaming configurations, each at a 1-byte weight cache, which clamps the pager to its floor (one
// expert, or the minimum layer window) so every stream evicts what the others are about to read.
func scCases() []scCase {
	moe := scShape{layers: 2, experts: 8, topK: 2, hidden: 128, inter: 512}
	dense := scShape{layers: 8, hidden: 128, inter: 512}
	return []scCase{
		{"expert pager mmap", moe, Options{StreamWeights: true, WeightCacheBytes: 1, MoEPager: "mmap", AcceptSlowMoE: true}, true},
		{"expert pager pool", moe, Options{StreamWeights: true, WeightCacheBytes: 1, MoEPager: "pool", AcceptSlowMoE: true}, true},
		{"layer pager", dense, Options{StreamWeights: true, WeightCacheBytes: 1}, true},
	}
}

// scRun generates maxTok greedy tokens for each prompt on its own session of m, all at once when concurrent, else one
// after another, and returns each prompt's tokens.
func scRun(t *testing.T, m *Model, prompts [][]int, maxTok int, concurrent bool) [][]int {
	t.Helper()
	out := make([][]int, len(prompts))
	one := func(c int) {
		s := m.NewSession(0)
		ch, g := s.Generate(context.Background(), prompts[c], maxTok, SamplingParams{})
		for id := range ch {
			out[c] = append(out[c], id)
		}
		if err := g.Err(); err != nil {
			t.Errorf("stream %d: %v", c, err)
		}
	}
	if !concurrent {
		for c := range prompts {
			one(c)
		}
		return out
	}
	var wg sync.WaitGroup
	start := make(chan struct{})
	for c := range prompts {
		wg.Go(func() {
			<-start
			one(c)
		})
	}
	close(start)
	wg.Wait()
	return out
}

func scPrompts(n int) [][]int {
	p := make([][]int, n)
	for c := range p {
		p[c] = []int{1, (c*37 + 11) % 256, (c*53 + 7) % 256, (c*71 + 3) % 256, 9}
	}
	return p
}

// TestStreamedConcurrent_matchAlone: several generations at once on a model that streams its weights, each at a 1-byte
// weight cache so one stream's touch evicts what another is reading, emit exactly the tokens each emits alone on the
// same .giw fully resident; the pager did evict; and CPUConcurrentSafe answers what the server relies on for that
// pager and mode. Run it under -race.
func TestStreamedConcurrent_matchAlone(t *testing.T) {
	for _, c := range scCases() {
		t.Run(c.name, func(t *testing.T) {
			giwPath := scFixture(t, c.shape)
			ref, err := Load(giwPath, Options{})
			if err != nil {
				t.Fatal(err)
			}
			defer ref.Close()
			m, err := Load(giwPath, c.opts)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if m.pager == nil && m.layerPager == nil {
				t.Fatal("the streamed load built no pager")
			}
			if c.opts.MoEPager != "" && m.pager.PoolMode() != (c.opts.MoEPager == "pool") {
				t.Fatalf("MoEPager %q built PoolMode %v", c.opts.MoEPager, m.pager.PoolMode())
			}
			const nConv, maxTok = 4, 24
			prompts := scPrompts(nConv)
			want := scRun(t, ref, prompts, maxTok, false)
			got := scRun(t, m, prompts, maxTok, true)
			for cv := range nConv {
				if len(want[cv]) == 0 {
					t.Fatalf("stream %d generated nothing", cv)
				}
				if !slices.Equal(got[cv], want[cv]) {
					t.Errorf("stream %d: concurrent on the streamed model %v, alone resident %v", cv, got[cv], want[cv])
				}
			}
			var evictions int64
			if m.pager != nil {
				_, _, evictions = m.pager.Stats()
			} else {
				_, evictions = m.layerPager.Stats()
			}
			if evictions == 0 {
				t.Error("the pager evicted nothing: the streams never contended")
			}
			if got := m.CPUConcurrentSafe(); got != c.concurrent {
				t.Errorf("CPUConcurrentSafe = %v, want %v", got, c.concurrent)
			}
		})
	}
}

// scPagedSpans is every span the model's pager pages: each routed expert's (the span the decode kernel reads, as the
// expert pager registers it) or each streamed layer's.
func scPagedSpans(m *Model) [][]byte {
	if m.layerPager != nil {
		var out [][]byte
		for _, l := range m.layerPager.Spans() {
			out = append(out, l...)
		}
		return out
	}
	if len(m.mmap) == 0 {
		return nil
	}
	base := uintptr(unsafe.Pointer(&m.mmap[0]))
	end := base + uintptr(len(m.mmap))
	var out [][]byte
	for li := range m.w.Layers {
		for ei := range m.w.Layers[li].Experts {
			ex := &m.w.Layers[li].Experts[ei]
			for _, wm := range [...]*linalg.WeightMat{&ex.Gate, &ex.Up, &ex.Down} {
				s := wm.MappedSpanRow4(base, end)
				if len(s) == 0 {
					s = wm.MappedSpan(base, end)
				}
				if len(s) > 0 {
					out = append(out, s)
				}
			}
		}
	}
	return out
}
