package decoder

//go:generate go run github.com/townsendmerino/refforward/cmd/refforward@v0.26.0 decode -ckpt testdata/minicpm5-moe-tiny -inputs testdata/minicpm5_moe_tiny_text_inputs.json -out testdata/minicpm5_moe_tiny_text_golden.json -emit argmax=argmax,last_logits=last_logits,n_new=n_new,continuation_ids=continuation_ids -n-new 6

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// TestMiniCPM5MoeTiny_textParity verifies CPU forward parity on the tiny MiniCPM5-MoE fixture
// (leading dense layer + DeepSeek/GLM-4-style sigmoid-routed MoE with e_score_correction_bias
// and ungated shared expert + per-element sigmoid attention output gate fused in q_proj)
// against the refforward v0.26.0 float64 golden.
func TestMiniCPM5MoeTiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/minicpm5_moe_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load("testdata/minicpm5-moe-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	a := m.w.Arch
	if a.Name != "minicpm5_moe" || a.AttnGate != darch.GateSigmoid || a.FirstKDense != 1 || a.MoE == nil || !a.MoE.RouterSigmoid || !a.MoE.SharedUngated {
		t.Fatalf("unexpected arch: name=%q attnGate=%v firstKDense=%d moe=%+v", a.Name, a.AttnGate, a.FirstKDense, a.MoE)
	}

	c := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, c)
		if err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
	}

	gotArgmax := argmaxF32(logits)
	cos := cosine32(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - g.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("minicpm5_moe text parity: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, g.Argmax, cos, maxAbs)
	if gotArgmax != g.Argmax {
		t.Fatalf("argmax got=%d want=%d (cosine=%.8f maxAbs=%.3e)", gotArgmax, g.Argmax, cos, maxAbs)
	}
	if cos < 0.99999 {
		t.Fatalf("cosine=%.8f < 0.99999", cos)
	}
	if maxAbs > 1e-5 {
		t.Fatalf("maxAbs=%.3e > 1e-5", maxAbs)
	}

	cont := []int{gotArgmax}
	cur := gotArgmax
	for len(cont) < len(g.ContinuationIDs) {
		logits, err = m.forward(cur, c)
		if err != nil {
			t.Fatalf("decode(%d): %v", cur, err)
		}
		cur = argmaxF32(logits)
		cont = append(cont, cur)
	}
	for i := range g.ContinuationIDs {
		if cont[i] != g.ContinuationIDs[i] {
			t.Fatalf("continuation mismatch at %d: got %v want %v", i, cont, g.ContinuationIDs)
		}
	}
}

// TestMiniCPM5MoeGGUF_tinyParity round-trips the tiny MiniCPM5-MoE safetensors fixture
// through llama.cpp's minicpm5_moe GGUF layout (separate attn_q and attn_gate, stacked
// experts, exp_probs_b.bias, leading dense layer) and verifies parity against the golden.
func TestMiniCPM5MoeGGUF_tinyParity(t *testing.T) {
	rawGold, err := os.ReadFile("testdata/minicpm5_moe_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var gold struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(rawGold, &gold); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	ref, err := Load("testdata/minicpm5-moe-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load safetensors ref: %v", err)
	}
	defer ref.Close()

	a := ref.w.Arch
	hd := a.HiddenDim
	qDim := a.NumHeads * a.HeadDim
	kvDim := a.NumKVHeads * a.HeadDim

	kvs := []ggufKV{
		kvStr("general.architecture", "minicpm5_moe"),
		kvU32("minicpm5_moe.block_count", uint32(a.NumLayers)),
		kvU32("minicpm5_moe.context_length", uint32(ref.w.Cfg.MaxPositions)),
		kvU32("minicpm5_moe.embedding_length", uint32(hd)),
		kvU32("minicpm5_moe.feed_forward_length", uint32(a.IntermediateDim)),
		kvU32("minicpm5_moe.attention.head_count", uint32(a.NumHeads)),
		kvU32("minicpm5_moe.attention.head_count_kv", uint32(a.NumKVHeads)),
		kvU32("minicpm5_moe.attention.key_length", uint32(a.HeadDim)),
		kvU32("minicpm5_moe.attention.value_length", uint32(a.HeadDim)),
		kvF32("minicpm5_moe.attention.layer_norm_rms_epsilon", float32(a.NormEps)),
		kvF32("minicpm5_moe.rope.freq_base", float32(a.RoPEGlobalBase)),
		kvU32("minicpm5_moe.rope.dimension_count", uint32(a.HeadDim)),
		kvU32("minicpm5_moe.expert_count", uint32(a.MoE.NumExperts)),
		kvU32("minicpm5_moe.expert_used_count", uint32(a.MoE.TopK)),
		kvU32("minicpm5_moe.expert_feed_forward_length", uint32(a.MoE.IntermediateDim)),
		kvU32("minicpm5_moe.expert_shared_count", uint32(a.MoE.SharedIntermediateDim/a.MoE.IntermediateDim)),
		kvU32("minicpm5_moe.leading_dense_block_count", uint32(a.FirstKDense)),
		kvF32("minicpm5_moe.expert_weights_scale", float32(a.MoE.RoutedScale)),
		{key: "minicpm5_moe.expert_weights_norm", typ: 7, val: []byte{1}},
	}

	u := func(ds ...int) []uint64 {
		out := make([]uint64, len(ds))
		for i, d := range ds {
			out[i] = uint64(d)
		}
		return out
	}
	f32 := func(wm interface{ F32() ([]float32, bool) }) []float32 {
		v, _ := wm.F32()
		return append([]float32(nil), v...)
	}

	ts := []ggufDataTensor{
		{"token_embd.weight", u(hd, a.VocabSize), f32(&ref.w.Embed)},
		{"output_norm.weight", u(hd), ref.w.FinalNorm},
		{"output.weight", u(hd, a.VocabSize), f32(&ref.w.LMHead)},
	}
	for i := range a.NumLayers {
		l := &ref.w.Layers[i]
		p := "blk." + string(rune('0'+i)) + "."
		ts = append(ts,
			ggufDataTensor{p + "attn_norm.weight", u(hd), l.PreAttnNorm},
			ggufDataTensor{p + "attn_q.weight", u(hd, qDim), f32(&l.QProj)},
			ggufDataTensor{p + "attn_gate.weight", u(hd, qDim), f32(&l.GProj)},
			ggufDataTensor{p + "attn_k.weight", u(hd, kvDim), f32(&l.KProj)},
			ggufDataTensor{p + "attn_v.weight", u(hd, kvDim), f32(&l.VProj)},
			ggufDataTensor{p + "attn_output.weight", u(qDim, hd), f32(&l.OProj)},
			ggufDataTensor{p + "ffn_norm.weight", u(hd), l.PreMLPNorm},
		)
		if i < a.FirstKDense {
			ts = append(ts,
				ggufDataTensor{p + "ffn_gate.weight", u(hd, a.IntermediateDim), f32(&l.GateProj)},
				ggufDataTensor{p + "ffn_up.weight", u(hd, a.IntermediateDim), f32(&l.UpProj)},
				ggufDataTensor{p + "ffn_down.weight", u(a.IntermediateDim, hd), f32(&l.DownProj)},
			)
		} else {
			nExp := a.MoE.NumExperts
			expInter := a.MoE.IntermediateDim
			var gStack, uStack, dStack []float32
			for ei := range nExp {
				gStack = append(gStack, f32(&l.Experts[ei].Gate)...)
				uStack = append(uStack, f32(&l.Experts[ei].Up)...)
				dStack = append(dStack, f32(&l.Experts[ei].Down)...)
			}
			ts = append(ts,
				ggufDataTensor{p + "ffn_gate_inp.weight", u(hd, nExp), f32(&l.Router)},
				ggufDataTensor{p + "exp_probs_b.bias", u(nExp), l.RouterBias},
				ggufDataTensor{p + "ffn_gate_exps.weight", u(hd, expInter, nExp), gStack},
				ggufDataTensor{p + "ffn_up_exps.weight", u(hd, expInter, nExp), uStack},
				ggufDataTensor{p + "ffn_down_exps.weight", u(expInter, hd, nExp), dStack},
				ggufDataTensor{p + "ffn_gate_shexp.weight", u(hd, a.MoE.SharedIntermediateDim), f32(&l.SharedExpert.Gate)},
				ggufDataTensor{p + "ffn_up_shexp.weight", u(hd, a.MoE.SharedIntermediateDim), f32(&l.SharedExpert.Up)},
				ggufDataTensor{p + "ffn_down_shexp.weight", u(a.MoE.SharedIntermediateDim, hd), f32(&l.SharedExpert.Down)},
			)
		}
	}

	rawGGUF := buildGGUFData(kvs, ts)
	m, err := LoadGGUFBytes(rawGGUF, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("LoadGGUFBytes(minicpm5_moe): %v", err)
	}
	defer m.Close()

	c := m.NewCache(0)
	var logits []float32
	for _, id := range gold.PromptIDs {
		logits, err = m.forward(id, c)
		if err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
	}
	gotArgmax := argmaxF32(logits)
	cos := cosine32(logits, gold.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - gold.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("minicpm5_moe GGUF tiny parity: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, gold.Argmax, cos, maxAbs)
	if gotArgmax != gold.Argmax || cos < 0.999999 || maxAbs > 1e-5 {
		t.Fatalf("GGUF parity drift: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, gold.Argmax, cos, maxAbs)
	}
}
