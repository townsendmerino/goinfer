// Package audioturntest is the backends' shared check that a speech model's audio turn runs on their resident decoder.
package audioturntest

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/engine"
)

// turn is one request through engine.Local, the served path's engine: an audio turn over rows feats at pos when feats is
// non-nil, else a text turn over ids.
type turn struct {
	ids   []int
	pos   int
	feats []float32
	hash  uint64
	max   int
	force []int       // greedy ids to steer by, so two models' rows are compared on the same prefix; nil: free greedy
	stop  int         // cancel the request after this many tokens; 0: run to the end
	rows  [][]float32 // out: every step's logits, when force is set
}

func (a *turn) run(t *testing.T, m *decoder.Model) ([]int, *engine.Report) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req := engine.Request{PromptIDs: a.ids, MaxTokens: a.max}
	if a.force != nil {
		a.rows = nil
		req.Sampling.LogitProcessor = func(generated []int, logits []float32) {
			a.rows = append(a.rows, slices.Clone(logits))
			logits[a.force[len(generated)]] = 1e30
		}
	}
	if a.feats != nil {
		n := len(a.feats) / m.Config().HiddenDim
		req.Media = &engine.Media{Kind: engine.MediaAudio, Spans: []decoder.ImageSpan{{Pos: a.pos, Len: n, Hash: a.hash}},
			Features: func() ([]float32, error) { return a.feats, nil }}
	}
	st := engine.Local{Model: m}.Start(ctx, req)
	defer st.Close()
	var out []int
	for id := range st.Tokens() {
		if out = append(out, id); len(out) == a.stop {
			cancel()
		}
	}
	rep := st.Report()
	if rep.Err != nil && !(a.stop > 0 && errors.Is(rep.Err, context.Canceled)) {
		t.Fatalf("turn: %v", rep.Err)
	}
	return out, rep
}

func cosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / math.Sqrt(na*nb)
}

// The speech decoders' shapes: every width a multiple of 32, which the GPU backends' int4 kernels need, and Voxtral's head
// dim not hidden/heads.
const (
	hidden, ffn, layers, vocab, kvHeads = 64, 128, 2, 160, 1
	heads                               = 2
)

func textConfig(modelType string, headDim int) map[string]any {
	return map[string]any{"model_type": modelType, "vocab_size": vocab, "hidden_size": hidden, "intermediate_size": ffn,
		"num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kvHeads, "head_dim": headDim,
		"hidden_act": "silu", "max_position_embeddings": 1024, "rms_norm_eps": 1e-5, "tie_word_embeddings": false,
		"rope_parameters": map[string]any{"rope_type": "default", "rope_theta": 1e6}}
}

// fixtures are the two speech families' decoder checkpoints, without an audio tower.
var fixtures = []struct {
	name, prefix string
	headDim      int
	qkNorm       bool
	config       map[string]any
}{
	{"qwen3_asr", "thinker.", 32, true, map[string]any{"model_type": "qwen3_asr", "architectures": []string{"Qwen3ASRForConditionalGeneration"},
		"thinker_config": map[string]any{"model_type": "qwen3_asr_thinker", "audio_token_id": 150, "text_config": textConfig("qwen3", 32)}}},
	{"voxtral", "language_model.", 64, false, map[string]any{"model_type": "voxtral", "architectures": []string{"VoxtralForConditionalGeneration"},
		"audio_token_id": 24, "hidden_size": hidden, "text_config": textConfig("llama", 64)}},
}

// write puts fixture i's config.json and random float32 model.safetensors in a new directory.
func write(t *testing.T, i int) string {
	t.Helper()
	f := fixtures[i]
	shapes := map[string][]int{"lm_head.weight": {vocab, hidden}, "model.embed_tokens.weight": {vocab, hidden}, "model.norm.weight": {hidden}}
	for l := range layers {
		p := fmt.Sprintf("model.layers.%d.", l)
		shapes[p+"input_layernorm.weight"], shapes[p+"post_attention_layernorm.weight"] = []int{hidden}, []int{hidden}
		shapes[p+"mlp.gate_proj.weight"], shapes[p+"mlp.up_proj.weight"], shapes[p+"mlp.down_proj.weight"] = []int{ffn, hidden}, []int{ffn, hidden}, []int{hidden, ffn}
		shapes[p+"self_attn.q_proj.weight"], shapes[p+"self_attn.o_proj.weight"] = []int{heads * f.headDim, hidden}, []int{hidden, heads * f.headDim}
		shapes[p+"self_attn.k_proj.weight"], shapes[p+"self_attn.v_proj.weight"] = []int{kvHeads * f.headDim, hidden}, []int{kvHeads * f.headDim, hidden}
		if f.qkNorm {
			shapes[p+"self_attn.q_norm.weight"], shapes[p+"self_attn.k_norm.weight"] = []int{f.headDim}, []int{f.headDim}
		}
	}
	r := rand.New(rand.NewPCG(uint64(i), 49))
	header, data := map[string]any{}, []byte{}
	for _, name := range slices.Sorted(maps.Keys(shapes)) {
		shape, start, n := shapes[name], len(data), 1
		for _, d := range shape {
			n *= d
		}
		for range n {
			v := float32(1) // a norm
			if len(shape) == 2 {
				v = float32(r.NormFloat64() / math.Sqrt(float64(shape[1])))
			}
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
		}
		header[f.prefix+name] = map[string]any{"dtype": "F32", "shape": shape, "data_offsets": []int{start, len(data)}}
	}
	h, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := json.Marshal(f.config)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	for name, b := range map[string][]byte{"config.json": cfg, "model.safetensors": slices.Concat(binary.LittleEndian.AppendUint64(nil, uint64(len(h))), h, data)} {
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// Run checks, at quant on tiny Qwen3-ASR and Voxtral decoders and through the served path's engine, that an audio turn prefills and
// decodes on backend's resident; that every step's logits reach cosine minCos of the CPU's; that two clips, a text turn over the
// same ids and the first clip again on one model give what fresh models give; that a clip sent twice in a row is read from the
// KV; and that a turn cancelled mid-decode leaves the resident free for the next. A model that does not go resident fails.
func Run(t *testing.T, backend, quant string, minCos float64) {
	const pos, clipRows, n, steps = 10, 30, 60, 12
	for i, f := range fixtures {
		t.Run(f.name, func(t *testing.T) {
			dir := write(t, i)
			load := func(be string) *decoder.Model {
				m, err := decoder.Load(dir, decoder.Options{Backend: be, Quant: quant})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { m.Close() })
				if be != "cpu" && !m.ResidentActive() {
					t.Fatalf("not resident: %s", m.DecodePath())
				}
				return m
			}
			ids := make([]int, n)
			for i := range ids {
				ids[i] = (i*37 + 11) % vocab
			}
			clip := func(seed uint64) *turn {
				r := rand.New(rand.NewPCG(seed, 7))
				f := make([]float32, clipRows*hidden)
				for i := range f {
					f[i] = float32(r.NormFloat64()) * 0.5
				}
				return &turn{ids: ids, pos: pos, feats: f, hash: seed, max: steps}
			}
			a, b, text := clip(1), clip(2), &turn{ids: ids, max: steps}

			onCPU := *a
			onCPU.force = make([]int, steps)
			for i := range onCPU.force {
				onCPU.force[i] = (i*53 + 7) % vocab
			}
			onGPU := onCPU
			if _, rep := onCPU.run(t, load("cpu")); rep.DecodeResident || rep.ImgPrefillResident {
				t.Fatal("the CPU model reports a resident path")
			}
			if _, rep := onGPU.run(t, load(backend)); !rep.ImgPrefillResident || !rep.DecodeResident {
				t.Errorf("prefill resident %v (%s), decode resident %v, want both", rep.ImgPrefillResident, rep.ImgPrefillDecline, rep.DecodeResident)
			}
			if len(onCPU.rows) != steps || len(onGPU.rows) != steps {
				t.Fatalf("%d and %d rows of logits, want %d", len(onCPU.rows), len(onGPU.rows), steps)
			}
			worst := 1.0
			for i := range onCPU.rows {
				worst = min(worst, cosine(onCPU.rows[i], onGPU.rows[i]))
			}
			t.Logf("%d rows of logits, %s against the CPU: worst cosine %.9f", steps, backend, worst)
			if !(worst >= minCos) {
				t.Errorf("worst cosine %.6f, want %v", worst, minCos)
			}

			wantA, _ := a.run(t, load(backend))
			wantB, _ := b.run(t, load(backend))
			wantText, _ := text.run(t, load(backend))
			one := load(backend)
			for i, c := range []struct {
				turn *turn
				want []int
				hit  bool
			}{{a, wantA, false}, {b, wantB, false}, {b, wantB, true}, {text, wantText, false}, {a, wantA, false}} {
				got, rep := c.turn.run(t, one)
				if !slices.Equal(got, c.want) {
					t.Errorf("turn %d on one model: %v, a fresh model gives %v", i, got, c.want)
				}
				if c.turn != text && (!rep.DecodeResident || (rep.PrefillReused >= pos+clipRows) != c.hit) {
					t.Errorf("turn %d: decode resident %v, %d rows reused, want the clip reused: %v", i, rep.DecodeResident, rep.PrefillReused, c.hit)
				}
			}

			cut := *b
			cut.max, cut.stop = 200, 3
			if got, rep := cut.run(t, one); !errors.Is(rep.Err, context.Canceled) || len(got) > 4 {
				t.Errorf("cancelled after 3 tokens: %d tokens, err %v", len(got), rep.Err)
			}
			if got, rep := b.run(t, one); !rep.DecodeResident || rep.PrefillReused != 0 || !slices.Equal(got, wantB) {
				t.Errorf("after the cancel: decode resident %v, %d rows reused, tokens %v, want %v", rep.DecodeResident, rep.PrefillReused, got, wantB)
			}
		})
	}
}
