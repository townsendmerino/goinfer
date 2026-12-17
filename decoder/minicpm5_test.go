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

// minicpm5GroupedRefLogits is HF's float64 last-position logits for the tiny fixture's prompt with n_group 3 and topk_group 1
// (transformers 5.27.1 MiniCPM5MoeForCausalLM, eager experts, torch 2.14.0): only the best of three 2-expert groups is
// eligible, which moves the argmax from 78 to 61.
var minicpm5GroupedRefLogits = []float64{
	-0.4405967139278902, 0.45422540075962575, -0.30841184526024656, -0.2916742957869281,
	-0.5171616267394472, -0.02344987771128694, 0.8646196842229393, -0.4034945771179222,
	-0.08199466940884813, -0.13266348449000448, -0.44400721620627953, -0.11394315636061451,
	-0.7501723486255945, -0.14864696915260817, -0.18587324224936022, 0.47409293985733225,
	-0.18861425901514847, 0.29533742883768527, -0.469023074212278, -0.18293705794173953,
	-0.5903864324763946, 0.29661300764784154, 0.5252982856873029, -0.6592078418300396,
	0.5238519863881272, -0.2570248639857277, 0.4101185471414755, 0.01966064720426796,
	-0.18215456326735074, -0.30055595605354246, -0.9998462366704194, 0.530386671871543,
	-0.8329988056283145, -0.4263647874125975, -0.07829047005854882, 0.5205905647468454,
	0.5969279883850239, -0.3668149742232536, -0.1887600230444202, 0.44348850917500116,
	-0.9275001885240732, -0.002422933453837993, 0.0200358890015492, -0.6427708245000957,
	0.41214938084350644, -0.3361142502744319, -0.6137187158205262, 1.0492545428652678,
	-0.0545768412504603, 0.8923053073033405, -0.5354791637047601, -0.6206698981980208,
	-0.15985485141757833, 0.2318657810298309, 0.32540614134849116, -0.7946337131721413,
	0.017047129037416297, -0.008767783566107369, 0.382106183191076, -0.2685752840641079,
	-0.34850728488424143, 1.309087742915057, 0.10162522134573221, -0.4135622452349599,
	-0.39958310633670874, -1.0378260910692, 0.22483936077194866, 1.0926342377296339,
	-0.04305387569339512, 0.9727653505513663, -0.4345743994586187, -0.13154694003765657,
	0.07524749207713251, -0.5664335345710917, -0.2575606370329995, 0.6386982483879312,
	0.6055159996754772, 0.12405555825560241, 1.1800297869288896, 0.5200187978158886,
	0.054919257432630944, -0.5783300174788364, 0.3880567772837041, 0.11203042043726046,
	-0.0183603563811988, 0.1446431313641772, -0.05025903101559905, -0.4322274807881111,
	0.28185441468173383, 0.13205086031621577, -0.4296466226252718, -0.254537593847513,
	0.31136159587447065, 0.05481686289589163, 0.23772474472992206, 0.3627542350525083,
	0.4960369950004188, -0.09411914246994436, 0.2189460162053216, 0.30774946577714773,
	-0.2812342835468173, -0.3000946035994203, 0.4883821477863286, 0.4340693378173893,
	-0.08746557963510986, 0.44923130415174556, 0.45379430382589525, 0.11127891692459248,
	1.1283576189637496, -0.34921036099288427, -0.3536146258657426, -0.6870713714411836,
	0.20133016557818162, -0.03762182534076903, 0.12909525660493593, -0.2800670040616584,
	0.37500127893212093, 0.037015072659637965, 0.2944649175622196, -0.5909134587653124,
	0.6294458126063069, 0.6147664704347039, -0.07640882149321246, 0.33888910991179727,
	-0.39851329278573694, -0.12218616359826404, 0.9295366228488616, 0.20360890746793803,
}

// TestMiniCPM5MoeTiny_groupRoutingParity: the tiny fixture with n_group 3 and topk_group 1 written into its config.json
// matches HF's grouped top-k forward (minicpm5GroupedRefLogits) through the CPU path: config, descriptor and router.
func TestMiniCPM5MoeTiny_groupRoutingParity(t *testing.T) {
	const src = "testdata/minicpm5-moe-tiny"
	raw, err := os.ReadFile(src + "/config.json")
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["n_group"], cfg["topk_group"] = 3, 1
	dir := t.TempDir()
	out, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dir+"/config.json", out, 0o644); err != nil {
		t.Fatal(err)
	}
	weights, err := os.ReadFile(src + "/model.safetensors")
	if err != nil {
		t.Fatalf("read weights: %v", err)
	}
	if err := os.WriteFile(dir+"/model.safetensors", weights, 0o644); err != nil {
		t.Fatal(err)
	}
	var in struct {
		Meta struct {
			PromptIDs []int `json:"prompt_ids"`
		} `json:"meta"`
	}
	raw, err = os.ReadFile("testdata/minicpm5_moe_tiny_text_inputs.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		t.Fatal(err)
	}

	m, err := Load(dir, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	if moe := m.w.Arch.MoE; moe.NGroup != 3 || moe.TopkGroup != 1 {
		t.Fatalf("MoE NGroup %d TopkGroup %d, want 3, 1 from config.json", moe.NGroup, moe.TopkGroup)
	}
	c := m.NewCache(0)
	var logits []float32
	for _, id := range in.Meta.PromptIDs {
		if logits, err = m.forward(id, c); err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
	}
	var maxAbs float64
	for i, want := range minicpm5GroupedRefLogits {
		maxAbs = max(maxAbs, math.Abs(float64(logits[i])-want))
	}
	t.Logf("minicpm5_moe grouped routing parity: argmax=%d (want 61) maxAbs=%.3e", argmaxF32(logits), maxAbs)
	if argmaxF32(logits) != 61 || maxAbs > 1e-5 {
		t.Fatalf("grouped routing drift: argmax=%d (want 61) maxAbs=%.3e", argmaxF32(logits), maxAbs)
	}
}
