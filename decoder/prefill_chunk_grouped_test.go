package decoder

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// regroupedFixture copies the committed F32 fixture src into a temp dir with its attention re-shaped to nH query heads over
// nKV kv heads (head_dim kept), and its position limit raised to maxPos. The re-shaped projections get fresh deterministic
// values; every other tensor is copied. qMul is q_proj's width in heads per query head: 2 for a gated q_proj that emits
// [query ‖ gate], 1 otherwise.
func regroupedFixture(t *testing.T, src string, nH, nKV, qMul, maxPos int) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatalf("the committed fixture %s is missing: %v", src, err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	text := cfg // a multimodal config nests the decoder's fields under text_config
	if tc, ok := cfg["text_config"].(map[string]any); ok {
		text = tc
	}
	text["num_attention_heads"], text["num_key_value_heads"], text["max_position_embeddings"] = nH, nKV, maxPos
	hd, hidden := int(text["head_dim"].(float64)), int(text["hidden_size"].(float64))
	dir := t.TempDir()
	out, _ := json.Marshal(cfg)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	if g, err := os.ReadFile(filepath.Join(src, "generation_config.json")); err == nil {
		if err := os.WriteFile(filepath.Join(dir, "generation_config.json"), g, 0o644); err != nil {
			t.Fatal(err)
		}
	}

	st, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	n := binary.LittleEndian.Uint64(st[:8])
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(st[8:8+n], &hdr); err != nil {
		t.Fatal(err)
	}
	blob := st[8+n:]
	tensors := map[string]stTensor{}
	salt := 0
	fresh := func(shape ...int) stTensor {
		salt++
		d := make([]float32, shape[0]*shape[1])
		for i := range d {
			d[i] = 0.05 * float32(math.Sin(float64(salt)*1.7+float64(i)*0.37+0.3))
		}
		return stTensor{shape: shape, data: d}
	}
	for name, m := range hdr {
		if name == "__metadata__" {
			continue
		}
		var meta struct {
			DType   string `json:"dtype"`
			Shape   []int  `json:"shape"`
			Offsets [2]int `json:"data_offsets"`
		}
		if err := json.Unmarshal(m, &meta); err != nil {
			t.Fatal(err)
		}
		switch {
		case strings.HasSuffix(name, "self_attn.q_proj.weight"):
			tensors[name] = fresh(qMul*nH*hd, hidden)
		case strings.HasSuffix(name, "self_attn.k_proj.weight"), strings.HasSuffix(name, "self_attn.v_proj.weight"):
			tensors[name] = fresh(nKV*hd, hidden)
		case strings.HasSuffix(name, "self_attn.o_proj.weight"):
			tensors[name] = fresh(hidden, nH*hd)
		default:
			if meta.DType != "F32" {
				t.Fatalf("%s: %s is %s; regroupedFixture copies F32 only", src, name, meta.DType)
			}
			b := blob[meta.Offsets[0]:meta.Offsets[1]]
			d := make([]float32, len(b)/4)
			for i := range d {
				d[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
			}
			tensors[name] = stTensor{shape: meta.Shape, data: d}
		}
	}
	writeSafetensors(t, filepath.Join(dir, "model.safetensors"), tensors)
	return dir
}

// oneRowVLPrompt is an n-token image prompt for the Qwen3.5 m-RoPE prefill: one 3x4 image at position 5, text elsewhere on
// the m-RoPE diagonal.
func oneRowVLPrompt(m *Model, n int) (ids []int, spans []ImageSpan, feats []float32, mrope [][3]int) {
	_, _, _, _, _, _, vocab := m.Dims()
	hidden := m.w.Arch.HiddenDim
	ids = chunkPrompt(n, vocab, 9)
	spans = []ImageSpan{{Pos: 5, Len: 12, Hash: 1}}
	feats = make([]float32, 12*hidden)
	for i := range feats {
		feats[i] = 0.5 * float32(math.Sin(float64(i)*0.61+0.2))
	}
	mrope = make([][3]int, n)
	next := 0
	for i := 0; i < n; {
		if i == 5 {
			for y := range 3 {
				for x := range 4 {
					mrope[i] = [3]int{next, next + y, next + x}
					i++
				}
			}
			next += 4
			continue
		}
		mrope[i] = [3]int{next, next, next}
		next++
		i++
	}
	return ids, spans, feats, mrope
}

// TestPrefillChunked_oneRowExactPassGrouped: a chunked prefill whose last pass is one row, run with exact attention, over a
// model whose query heads come 2, 4, 6, 7 or 8 to a kv head, equals the single pass bit for bit. That last pass is the only batched
// pass that can be K == 1, and with exact attention and 128 or more keys it is eligible for the grouped attention kernels,
// whose scratch the batched forward's pool must carry.
//
// Qwen3.5's gated attention is exact whatever the options say, so its image prefill (the Qwen3.5 caller that chunks) runs
// on default options; 24/4 = 6 is the Qwen3.5-27B shape. The dense text cells need Options.ExactPrefill. The chunk size is
// cut to 256 rows to keep the test in seconds: a 2,049-row prompt at the production 2,048 has the same last pass.
func TestPrefillChunked_oneRowExactPassGrouped(t *testing.T) {
	const C, n = 256, 257 // two passes, the second one row over 257 keys (AttnGroupedMinKeys is 128)
	cells := []struct {
		name, src   string
		nH, nKV, qM int
		opts        Options
		image       bool
	}{
		{"qwen3.5-image-group6-default-options", "qwen35vl-tiny", 12, 2, 2, Options{}, true},
		{"llama-group6-exact", "llama-tiny", 12, 2, 1, Options{ExactPrefill: true}, false},
		{"llama-group7-exact", "llama-tiny", 14, 2, 1, Options{ExactPrefill: true}, false},
		{"llama-group2-exact", "llama-tiny", 4, 2, 1, Options{ExactPrefill: true}, false},
		{"llama-group4-exact", "llama-tiny", 8, 2, 1, Options{ExactPrefill: true}, false},
		{"llama-group8-exact", "llama-tiny", 16, 2, 1, Options{ExactPrefill: true}, false},
	}
	for _, c := range cells {
		t.Run(c.name, func(t *testing.T) {
			m, err := Load(regroupedFixture(t, filepath.Join("..", "testdata", c.src), c.nH, c.nKV, c.qM, 4096), c.opts)
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			_, _, _, _, _, _, vocab := m.Dims()
			prefill := func(chunk int) ([]float32, *KVCache) {
				if !c.image {
					return prefillChunkArm(t, m, nil, chunkPrompt(n, vocab, 5), chunk)
				}
				testgate.SetForTest(t, &cpuengine.PrefillChunkRows, chunk)
				ids, spans, feats, mrope := oneRowVLPrompt(m, n)
				cache := m.NewCache(n + 8)
				lg, err := m.prefillLogitsQwenVLSpans(context.Background(), ids, spans, feats, mrope, cache)
				if err != nil {
					t.Fatalf("image prefill: %v", err)
				}
				return slices.Clone(lg), cache
			}
			lw, cw := prefill(1 << 30)
			p0, g0 := atomic.LoadInt64(&cpuengine.PrefillPasses), atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
			lc, cc := prefill(C)
			passes, grouped := atomic.LoadInt64(&cpuengine.PrefillPasses)-p0, atomic.LoadInt64(&cpuengine.AttnGroupedRuns)-g0
			if passes != 2 {
				t.Fatalf("the chunked arm ran %d batched passes, want 2 (the second one row)", passes)
			}
			// The grouped kernels take group 6 or 7 on arm64 and amd64, and 2, 4 and 8 on amd64: a zero count where they apply
			// means the one-row pass never reached them.
			group := c.nH / c.nKV
			amd64 := runtime.GOARCH == "amd64"
			takes := group == 6 || (group == 7 && (amd64 || runtime.GOARCH == "arm64")) || (amd64 && (group == 2 || group == 4 || group == 8))
			if cpuengine.AttnGroupedKernels && takes && grouped == 0 {
				t.Errorf("group %d on %s: the one-row exact pass took no grouped kernel", group, runtime.GOARCH)
			}
			kd, first := kvDiff(cw, cc)
			if ld := logitDiff(lw, lc); ld != 0 || kd != 0 {
				t.Errorf("%d logits and %d K/V elements differ from the single pass (first: %s)", ld, kd, first)
			}
		})
	}
}
