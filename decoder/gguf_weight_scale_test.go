package decoder

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/embed"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
)

// A GGUF weight scale is an F32 tensor beside a weight, by llama.cpp's name "<base>.scale" for "<base>.weight": {1} for a
// 2-D weight, {n_expert} for a 3-D expert tensor, multiplied into the matmul output (llama_model's w_scales). These gates load
// tiny files through ggufConfig -> resolveArchitecture -> buildWeightsFromGGUF and check that every such scale is applied
// once, or the load refuses: a scale the loader does not find leaves the weight unscaled, and the model loads quietly and
// is wrong.

// tinyScaledMoeGGUF writes a 1-layer qwen3moe (hidden 8, 4 experts of width 4) with distinct f32 weights. With scaled set,
// blk.0.ffn_down_exps carries a per-expert scale and blk.0.attn_output a {1} scale, both under llama.cpp's names. extra
// tensors are appended as given. Returns the file, the stored down and o weights, and the scales.
func tinyScaledMoeGGUF(scaled bool, extra ...ggufDataTensor) (raw []byte, down, o, downScale []float32, oScale float32) {
	const hidden, heads, kvHeads, hd, nE, topK, inter, vocab = 8, 2, 1, 4, 4, 2, 4, 16
	qDim, kvDim := heads*hd, kvHeads*hd
	kvs := []ggufKV{
		kvStr("general.architecture", "qwen3moe"),
		kvU32("qwen3moe.context_length", 64), kvU32("qwen3moe.embedding_length", hidden),
		kvU32("qwen3moe.block_count", 1), kvU32("qwen3moe.attention.head_count", heads),
		kvU32("qwen3moe.attention.head_count_kv", kvHeads), kvU32("qwen3moe.attention.key_length", hd),
		kvU32("qwen3moe.feed_forward_length", 16), kvU32("qwen3moe.expert_feed_forward_length", inter),
		kvU32("qwen3moe.expert_count", nE), kvU32("qwen3moe.expert_used_count", topK),
		kvF32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6), kvF32("qwen3moe.rope.freq_base", 10000),
	}
	ones := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = 1
		}
		return v
	}
	down, o = distinct(nE*hidden*inter, 9), distinct(hidden*qDim, 6)
	// Powers of two, so a scale folded into f32 weights is exact and the comparison below can be bitwise.
	downScale, oScale = []float32{0.5, 2, 0.25, 4}, 8
	ts := []ggufDataTensor{
		{"token_embd.weight", []uint64{hidden, vocab}, distinct(vocab*hidden, 4)},
		{"output_norm.weight", []uint64{hidden}, ones(hidden)},
		{"output.weight", []uint64{hidden, vocab}, distinct(vocab*hidden, 5)},
		{"blk.0.attn_norm.weight", []uint64{hidden}, ones(hidden)},
		{"blk.0.attn_q.weight", []uint64{hidden, uint64(qDim)}, distinct(qDim*hidden, 1)},
		{"blk.0.attn_k.weight", []uint64{hidden, uint64(kvDim)}, distinct(kvDim*hidden, 2)},
		{"blk.0.attn_v.weight", []uint64{hidden, uint64(kvDim)}, distinct(kvDim*hidden, 3)},
		{"blk.0.attn_q_norm.weight", []uint64{hd}, ones(hd)},
		{"blk.0.attn_k_norm.weight", []uint64{hd}, ones(hd)},
		{"blk.0.attn_output.weight", []uint64{uint64(qDim), hidden}, o},
		{"blk.0.ffn_norm.weight", []uint64{hidden}, ones(hidden)},
		{"blk.0.ffn_gate_inp.weight", []uint64{hidden, nE}, distinct(nE*hidden, 10)},
		{"blk.0.ffn_gate_exps.weight", []uint64{hidden, inter, nE}, distinct(nE*inter*hidden, 7)},
		{"blk.0.ffn_up_exps.weight", []uint64{hidden, inter, nE}, distinct(nE*inter*hidden, 8)},
		{"blk.0.ffn_down_exps.weight", []uint64{inter, hidden, nE}, down},
	}
	if scaled {
		ts = append(ts,
			ggufDataTensor{"blk.0.ffn_down_exps.scale", []uint64{nE}, downScale},
			ggufDataTensor{"blk.0.attn_output.scale", []uint64{1}, []float32{oScale}})
	}
	return buildGGUFData(kvs, append(ts, extra...)), down, o, downScale, oScale
}

// buildTinyGGUF is loadTinyGGUFWeights returning the build's error instead of failing on it.
func buildTinyGGUF(t *testing.T, raw []byte) (*darch.Weights, error) {
	t.Helper()
	g, err := embed.OpenGGUFBytes(raw)
	if err != nil {
		t.Fatalf("OpenGGUFBytes: %v", err)
	}
	cfg, err := ggufConfig(g)
	if err != nil {
		t.Fatalf("ggufConfig: %v", err)
	}
	arch, _, err := resolveArchitecture(cfg)
	if err != nil {
		t.Fatalf("resolveArchitecture: %v", err)
	}
	return buildWeightsFromGGUF(cfg, arch, g, quantNone, false, true, false, nil, "", nil)
}

// TestGGUFWeightScale_llamaCppNamesApplied: a per-expert {n_expert} scale on a 3-D expert tensor and a {1} scale on a 2-D
// weight, both named as llama.cpp names them, load as the stored weights times their scales, bit for bit.
func TestGGUFWeightScale_llamaCppNamesApplied(t *testing.T) {
	raw, down, o, downScale, oScale := tinyScaledMoeGGUF(true)
	w, err := buildTinyGGUF(t, raw)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	l := w.Layers[0]
	if len(l.Experts) != len(downScale) {
		t.Fatalf("%d experts, want %d", len(l.Experts), len(downScale))
	}
	per := len(down) / len(downScale)
	for e, s := range downScale {
		want := make([]float32, per)
		for i := range want {
			want[i] = down[e*per+i] * s
		}
		assertScaled(t, "expert down", e, &l.Experts[e].Down, want)
	}
	want := make([]float32, len(o))
	for i := range o {
		want[i] = o[i] * oScale
	}
	assertScaled(t, "attn_output", 0, &l.OProj, want)
}

func assertScaled(t *testing.T, what string, e int, got interface{ F32() ([]float32, bool) }, want []float32) {
	t.Helper()
	f, ok := got.F32()
	if !ok {
		t.Fatalf("%s %d: not f32 (quantNone load)", what, e)
	}
	if len(f) != len(want) {
		t.Fatalf("%s %d: %d elements, want %d", what, e, len(f), len(want))
	}
	for i := range f {
		if f[i] != want[i] {
			t.Fatalf("%s %d: element %d = %v, want %v", what, e, i, f[i], want[i])
		}
	}
}

// TestGGUFWeightScale_unconsumedRefused: a weight scale that no reader applies fails the load, naming the scale, rather
// than leaving its weight unscaled.
func TestGGUFWeightScale_unconsumedRefused(t *testing.T) {
	raw, _, _, _, _ := tinyScaledMoeGGUF(false,
		ggufDataTensor{"blk.0.unread.weight", []uint64{8, 4}, distinct(32, 11)},
		ggufDataTensor{"blk.0.unread.scale", []uint64{1}, []float32{2}})
	_, err := buildTinyGGUF(t, raw)
	if err == nil || !strings.Contains(err.Error(), `"blk.0.unread.scale"`) {
		t.Fatalf("build err = %v, want a refusal naming blk.0.unread.scale", err)
	}
}

// TestGGUFWeightScale_twoNamesRefused: a weight with a scale under both names is refused: which one the file means cannot
// be told.
func TestGGUFWeightScale_twoNamesRefused(t *testing.T) {
	raw, _, _, _, _ := tinyScaledMoeGGUF(true,
		ggufDataTensor{"blk.0.attn_output.weight.scale", []uint64{1}, []float32{2}})
	_, err := buildTinyGGUF(t, raw)
	if err == nil || !strings.Contains(err.Error(), "two scales") {
		t.Fatalf("build err = %v, want a refusal for two scales on blk.0.attn_output.weight", err)
	}
}

// TestGGUFWeightScale_gemma4PerExpertScaleOnce: Gemma 4's ffn_down_exps.scale has a weight scale's name and shape, and its
// forward applies it (Gemma4MoEWeights.PerExpertScale). The load must hand it to the forward and leave the expert weights
// unscaled, so it is applied once; its {hidden} ffn_gate_inp.scale is not a weight scale and stays the router's.
func TestGGUFWeightScale_gemma4PerExpertScaleOnce(t *testing.T) {
	raw := tinyGemma4GGUF(gemma4Variants[0])
	g, err := embed.OpenGGUFBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	_, scale, err := g.Tensor("blk.0.ffn_down_exps.scale")
	if err != nil {
		t.Fatal(err)
	}
	dims, stored, err := g.Tensor("blk.0.ffn_down_exps.weight")
	if err != nil {
		t.Fatal(err)
	}
	w := loadTinyGGUFWeights(t, raw, "gemma4")
	mo := w.Layers[0].Gemma4MoE
	if mo == nil {
		t.Fatal("layer 0 has no Gemma 4 MoE block")
	}
	if len(mo.PerExpertScale) != len(scale) {
		t.Fatalf("PerExpertScale has %d values, want %d", len(mo.PerExpertScale), len(scale))
	}
	for e := range scale {
		if mo.PerExpertScale[e] != scale[e] {
			t.Fatalf("PerExpertScale[%d] = %v, want the file's %v", e, mo.PerExpertScale[e], scale[e])
		}
	}
	per := dims[0] * dims[1]
	for e := range scale {
		assertScaled(t, "gemma4 expert down (unscaled)", e, &mo.ExpertsDown[e], stored[e*per:(e+1)*per])
	}
}

// TestGGUFAppliedWeightScales_fromTheHeader: the sidecar cache's list of applied scales (sidecar.AppliedWeightScales) names the
// scales a load multiplies into weights and leaves out the ones a family claims and the non-weight-scale ".scale" tensors.
func TestGGUFAppliedWeightScales_fromTheHeader(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, raw []byte) string {
		p := dir + "/" + name
		if err := os.WriteFile(p, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	scaled, _, _, _, _ := tinyScaledMoeGGUF(true)
	plain, _, _, _, _ := tinyScaledMoeGGUF(false)
	for _, c := range []struct {
		name string
		raw  []byte
		want []string
	}{
		{"scaled.gguf", scaled, []string{"blk.0.attn_output.scale", "blk.0.ffn_down_exps.scale"}},
		{"plain.gguf", plain, nil},
		{"gemma4.gguf", tinyGemma4GGUF(gemma4Variants[0]), nil}, // per-expert scale claimed; router scale is not a weight scale
	} {
		got, err := sidecar.AppliedWeightScales(sidecarOps(), write(c.name, c.raw))
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if !slices.Equal(got, c.want) {
			t.Errorf("%s: applied scales %q, want %q", c.name, got, c.want)
		}
	}
}
