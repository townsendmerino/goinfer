package blockdraft

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// stTensor is one tensor for writeTestST: F32 values or I64 values, with a shape.
type stTensor struct {
	shape []int
	f32   []float32
	i64   []int64
}

// writeTestST writes a minimal safetensors file holding the given tensors.
func writeTestST(t *testing.T, path string, tensors map[string]stTensor) {
	t.Helper()
	type entry struct {
		Dtype   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets []int  `json:"data_offsets"`
	}
	header := map[string]entry{}
	var data []byte
	for name, tt := range tensors {
		start := len(data)
		dtype := "F32"
		if tt.i64 != nil {
			dtype = "I64"
			for _, v := range tt.i64 {
				data = binary.LittleEndian.AppendUint64(data, uint64(v))
			}
		} else {
			for _, v := range tt.f32 {
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
			}
		}
		header[name] = entry{Dtype: dtype, Shape: tt.shape, Offsets: []int{start, len(data)}}
	}
	hb, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var out []byte
	out = binary.LittleEndian.AppendUint64(out, uint64(len(hb)))
	out = append(out, hb...)
	out = append(out, data...)
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
}

func ones(n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = 1
	}
	return v
}

// tinyDFlashDir writes a one-layer DFlash drafter (hidden 4, one head of 4, intermediate 4, one tap) with an own head of
// draftVocab rows, an own embedding of vocab rows, the given d2t, and the given config.json.
func tinyDFlashDir(t *testing.T, cfg string, draftVocab, vocab int, d2t []int64) string {
	t.Helper()
	const h, hd, inter = 4, 4, 4
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	m := func(r, c int) stTensor { return stTensor{shape: []int{r, c}, f32: make([]float32, r*c)} }
	v := func(n int) stTensor { return stTensor{shape: []int{n}, f32: ones(n)} }
	ts := map[string]stTensor{
		"fc.weight":           m(h, h),
		"hidden_norm.weight":  v(h),
		"norm.weight":         v(h),
		"lm_head.weight":      m(draftVocab, h),
		"embed_tokens.weight": m(vocab, h),
		"d2t":                 {shape: []int{len(d2t)}, i64: d2t},
	}
	p := "layers.0."
	for name, tt := range map[string]stTensor{
		"self_attn.q_proj.weight":         m(hd, h),
		"self_attn.k_proj.weight":         m(hd, h),
		"self_attn.v_proj.weight":         m(hd, h),
		"self_attn.o_proj.weight":         m(h, hd),
		"mlp.gate_proj.weight":            m(inter, h),
		"mlp.up_proj.weight":              m(inter, h),
		"mlp.down_proj.weight":            m(h, inter),
		"self_attn.q_norm.weight":         v(hd),
		"self_attn.k_norm.weight":         v(hd),
		"input_layernorm.weight":          v(h),
		"post_attention_layernorm.weight": v(h),
	} {
		ts[p+name] = tt
	}
	writeTestST(t, filepath.Join(dir, "model.safetensors"), ts)
	return dir
}

// loadRecovering runs load and turns a panic into an error, so one crashing loader does not end the test binary.
func loadRecovering(load func() error) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("PANIC: %v", r)
		}
	}()
	return load()
}

// A drafter config.json without num_attention_heads (and without head_dim) is refused with the loader's "bad dims" error:
// head_dim is defaulted from hidden_size / num_attention_heads only after that check, so it cannot divide by zero.
func TestDrafterLoaders_zeroHeadsIsBadDimsNotAPanic(t *testing.T) {
	for _, tc := range []struct {
		name, cfg string
		load      func(string) error
	}{
		{"dflash", `{"hidden_size":8,"num_hidden_layers":1,"block_size":4,"dflash_config":{"target_layer_ids":[0]},"rope_theta":10000}`,
			func(dir string) error { _, err := LoadDFlash(dir); return err }},
		{"dflash speculators", `{"transformer_layer_config":{"hidden_size":8,"num_hidden_layers":1},"block_size":4,"aux_hidden_state_layer_ids":[0],"rope_theta":10000}`,
			func(dir string) error { _, err := LoadDFlash(dir); return err }},
		{"dspark", `{"hidden_size":8,"num_hidden_layers":1,"block_size":4,"target_layer_ids":[0],"rope_theta":10000}`,
			func(dir string) error { _, err := LoadDSpark(dir); return err }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tc.cfg), 0o644); err != nil {
				t.Fatal(err)
			}
			err := loadRecovering(func() error { return tc.load(dir) })
			if err == nil || !strings.Contains(err.Error(), "bad dims") {
				t.Fatalf("got %v, want the \"bad dims\" error", err)
			}
		})
	}
}

// ownHeadConfig is a one-layer own-head DFlash config with a two-row draft head; vocab is the vocab_size JSON member,
// empty for none.
func ownHeadConfig(vocab string) string {
	return `{"hidden_size":4,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":4,` +
		`"intermediate_size":4,"rms_norm_eps":1e-6,"rope_theta":10000,"block_size":2,"draft_vocab_size":2,` + vocab +
		`"dflash_config":{"target_layer_ids":[0]}}`
}

// An own-head DFlash drafter maps its draft ids into the target vocabulary through d2t; a mapping outside [0, vocab_size)
// would hand the verify an out-of-range token id. The range check needs vocab_size, so a drafter without it is refused,
// and a negative mapping is refused whatever vocab_size says.
func TestLoadDFlash_ownHeadD2TIsRangeChecked(t *testing.T) {
	for _, tc := range []struct {
		name, vocab string
		d2t         []int64
		want        string
	}{
		{"no vocab_size", "", []int64{0, 0}, "no vocab_size"},
		{"negative mapping", `"vocab_size":8,`, []int64{-5, 0}, "d2t[0]"},
		{"past the vocabulary", `"vocab_size":8,`, []int64{0, 7}, "d2t[1]"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := LoadDFlash(tinyDFlashDir(t, ownHeadConfig(tc.vocab), 2, 8, tc.d2t))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want a refusal naming %q", err, tc.want)
			}
		})
	}
	d, err := LoadDFlash(tinyDFlashDir(t, ownHeadConfig(`"vocab_size":8,`), 2, 8, []int64{3, 5}))
	if err != nil {
		t.Fatalf("a valid own-head drafter is refused: %v", err)
	}
	defer d.Close()
	if id := d.DraftTokenID(naiveBackend{}, make([]float32, 4)); id != 3 { // zero head: argmax is draft id 0, mapped to 0+3
		t.Errorf("DraftTokenID = %d, want 3", id)
	}
}

// naiveBackend is a plain-Go cpuengine.Backend: dst[M,N] = a[M,K] * b[N,K]^T.
type naiveBackend struct{}

func (naiveBackend) MatmulBT(a, b, dst []float32, M, K, N int) {
	for m := range M {
		for n := range N {
			var s float32
			for k := range K {
				s += a[m*K+k] * b[n*K+k]
			}
			dst[m*N+n] = s
		}
	}
}
