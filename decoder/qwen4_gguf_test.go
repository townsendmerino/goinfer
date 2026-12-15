package decoder

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

func kvU64Arr(k string, vs []int64) ggufKV {
	b := make([]byte, 0, 12+8*len(vs))
	b = binary.LittleEndian.AppendUint32(b, 10) // GGUF_TYPE_UINT64
	b = binary.LittleEndian.AppendUint64(b, uint64(len(vs)))
	for _, v := range vs {
		b = binary.LittleEndian.AppendUint64(b, uint64(v))
	}
	return ggufKV{k, 9, b}
}

func addOne(src []float32) []float32 {
	out := make([]float32, len(src))
	for i, v := range src {
		out[i] = v + 1
	}
	return out
}

func wmF32(m linalg.WeightMat) []float32 {
	f, _ := m.F32()
	return append([]float32(nil), f...)
}

// TestQwen4GGUF_tinyParity round-trips the tiny Qwen4-MoE safetensors fixture through
// llama.cpp's qwen4exp GGUF layout (V-head tiling, (1+w) norm bake, merged HC down+inject,
// merged GDN qkv+gate and beta+alpha, split indexer q/k, 0-indexed PLE layer ids, and
// metadata hash tables) and checks forward parity against the HF f32 golden.
func TestQwen4GGUF_tinyParity(t *testing.T) {
	rawGold, err := os.ReadFile("testdata/qwen4_moe_tiny_text_golden.json")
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

	ref, err := Load("testdata/qwen4-moe-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load safetensors ref: %v", err)
	}
	defer ref.Close()

	a := ref.w.Arch
	q35 := a.Qwen35
	q4 := a.Qwen4
	qh := a.Qwen4Head
	hd := a.HiddenDim
	hcDim := q4.HCCount * hd
	numK, numV := q35.NumKeyHeads, q35.NumValueHeads
	vpk := numV / numK
	hkd, hvd := q35.KeyHeadDim, q35.ValueHeadDim
	keyDim, valueDim := hkd*numK, hvd*numV
	convDim := 2*keyDim + valueDim

	recr := make([]bool, a.NumLayers)
	compress := make([]uint32, a.NumLayers)
	for i := range a.NumLayers {
		recr[i] = a.IsLinearLayer(i)
		if !recr[i] {
			compress[i] = uint32(q4.IndexerCompressRatio)
		}
	}
	pleLayers0 := make([]uint32, len(q4.PLELayerIDs))
	for i, id := range q4.PLELayerIDs {
		pleLayers0[i] = uint32(id - 1)
	}
	var ple0 *struct {
		mult, off, vocab []int64
		headDim          int
		rows             int
		table            []float32
	}
	for i, ql := range qh.Layers {
		if ql.PLE != nil {
			ple0 = &struct {
				mult, off, vocab []int64
				headDim          int
				rows             int
				table            []float32
			}{ql.PLE.LayerMultipliers, ql.PLE.HeadOffsets, ql.PLE.HeadVocabSizes, ql.PLE.HeadDim, ql.PLE.NgramRows, ql.PLE.NgramTable}
			_ = i
			break
		}
	}

	kvs := []ggufKV{
		kvStr("general.architecture", "qwen4exp"),
		kvU32("qwen4exp.block_count", uint32(a.NumLayers)),
		kvU32("qwen4exp.context_length", uint32(ref.w.Cfg.MaxPositions)),
		kvU32("qwen4exp.embedding_length", uint32(hd)),
		kvU32("qwen4exp.attention.head_count", uint32(a.NumHeads)),
		kvU32("qwen4exp.attention.head_count_kv", uint32(a.NumKVHeads)),
		kvU32("qwen4exp.attention.key_length", uint32(a.HeadDim)),
		kvU32("qwen4exp.attention.value_length", uint32(a.HeadDim)),
		kvF32("qwen4exp.attention.layer_norm_rms_epsilon", float32(a.NormEps)),
		kvF32("qwen4exp.rope.freq_base", float32(a.RoPEGlobalBase)),
		kvU32("qwen4exp.rope.dimension_count", uint32(a.RotaryDim)),
		kvU32("qwen4exp.expert_count", uint32(a.MoE.NumExperts)),
		kvU32("qwen4exp.expert_used_count", uint32(a.MoE.TopK)),
		kvU32("qwen4exp.expert_feed_forward_length", uint32(a.MoE.IntermediateDim)),
		kvU32("qwen4exp.expert_shared_feed_forward_length", uint32(a.MoE.SharedIntermediateDim)),
		kvU32("qwen4exp.ssm.conv_kernel", uint32(q35.ConvKernel)),
		kvU32("qwen4exp.ssm.state_size", uint32(hkd)),
		kvU32("qwen4exp.ssm.group_count", uint32(numK)),
		kvU32("qwen4exp.ssm.time_step_rank", uint32(numV)),
		kvU32("qwen4exp.ssm.inner_size", uint32(valueDim)),
		kvBoolArr("qwen4exp.attention.recurrent_layers", recr),
		kvU32("qwen4exp.hyper_connection.count", uint32(q4.HCCount)),
		kvU32("qwen4exp.hyper_connection.low_rank", uint32(q4.HCLowrank)),
		kvU32("qwen4exp.attention.indexer.head_count", uint32(q4.IndexerNHeads)),
		kvU32("qwen4exp.attention.indexer.key_length", uint32(q4.IndexerHeadDim)),
		kvU32("qwen4exp.attention.indexer.top_k", uint32(q4.IndexerBudget)),
		kvU32Arr("qwen4exp.attention.compress_ratios", compress),
		kvU32("tokenizer.ggml.eos_token_id", uint32(q4.EOSTokenID)),
	}
	if ple0 != nil {
		kvs = append(kvs,
			kvU32Arr("qwen4exp.ple.layers", pleLayers0),
			kvU32("qwen4exp.ple.ngram_size", uint32(q4.NgramSize)),
			kvU32("qwen4exp.ple.heads_per_ngram", uint32(q4.HeadsPerNgram)),
			kvU32("qwen4exp.ple.conv_kernel", uint32(q4.PLEConvKernelSize)),
			kvU32("qwen4exp.ple.eos_token_id", uint32(q4.EOSTokenID)),
			kvU32("qwen4exp.embedding_length_per_layer_input", uint32(ple0.headDim)),
			kvU64Arr("qwen4exp.ple.layer_multipliers", ple0.mult),
			kvU64Arr("qwen4exp.ple.head_offsets", ple0.off),
			kvU64Arr("qwen4exp.ple.head_vocab_sizes", ple0.vocab),
		)
	}

	u := func(ds ...int) []uint64 {
		out := make([]uint64, len(ds))
		for i, d := range ds {
			out[i] = uint64(d)
		}
		return out
	}

	var ts []ggufDataTensor
	ts = append(ts,
		ggufDataTensor{"token_embd.weight", u(hd, a.VocabSize), wmF32(ref.w.Embed)},
		ggufDataTensor{"output_hc_norm.weight", u(hcDim), addOne(qh.FinalMixer.HCNorm)},
		ggufDataTensor{"output_hc_down.weight", u(hcDim, q4.HCLowrank), wmF32(qh.FinalMixer.InputMixDown)},
		ggufDataTensor{"output_hc_up.weight", u(q4.HCLowrank, hcDim), wmF32(qh.FinalMixer.InputMixUp)},
	)
	if !a.TiedLMHead {
		ts = append(ts, ggufDataTensor{"output.weight", u(hd, a.VocabSize), wmF32(ref.w.LMHead)})
	}
	if ple0 != nil {
		ts = append(ts, ggufDataTensor{"per_layer_token_embd.weight", u(ple0.headDim, ple0.rows), ple0.table})
	}

	for i := range a.NumLayers {
		l := &ref.w.Layers[i]
		ql := qh.Layers[i]
		p := "blk." + string(rune('0'+i)) + "."

		// Merged HC down+inject for attn and ffn.
		attnDI := append(wmF32(ql.AttnHC.InputMixDown), wmF32(ql.AttnHC.BlockInject)...)
		ffnDI := append(wmF32(ql.MLPHC.InputMixDown), wmF32(ql.MLPHC.BlockInject)...)
		ts = append(ts,
			ggufDataTensor{p + "hc_attn_norm.weight", u(hcDim), addOne(ql.AttnHC.HCNorm)},
			ggufDataTensor{p + "hc_attn_down_inject.weight", u(hcDim, q4.HCLowrank+q4.HCCount), attnDI},
			ggufDataTensor{p + "hc_attn_up.weight", u(q4.HCLowrank, hcDim), wmF32(ql.AttnHC.InputMixUp)},
			ggufDataTensor{p + "hc_ffn_norm.weight", u(hcDim), addOne(ql.MLPHC.HCNorm)},
			ggufDataTensor{p + "hc_ffn_down_inject.weight", u(hcDim, q4.HCLowrank+q4.HCCount), ffnDI},
			ggufDataTensor{p + "hc_ffn_up.weight", u(q4.HCLowrank, hcDim), wmF32(ql.MLPHC.InputMixUp)},
		)

		if a.IsLinearLayer(i) {
			d := l.Delta
			qkv := wmF32(d.InProjQKV)
			vOff := 2 * keyDim * hd
			copy(qkv[vOff:], wbuild.ReorderVHeads(qkv[vOff:], 1, numK, vpk, hvd, hd))
			z := wbuild.ReorderVHeads(wmF32(d.InProjZ), 1, numK, vpk, hvd, hd)
			qkvGate := append(qkv, z...)

			beta := wbuild.ReorderVHeads(d.InProjB, 1, numK, vpk, 1, hd)
			alpha := wbuild.ReorderVHeads(d.InProjA, 1, numK, vpk, 1, hd)
			ba := append(beta, alpha...)

			cw := append([]float32(nil), d.ConvW...)
			vOffC := 2 * keyDim * q35.ConvKernel
			copy(cw[vOffC:], wbuild.ReorderVHeads(cw[vOffC:], 1, numK, vpk, hvd, q35.ConvKernel))

			av := wbuild.ReorderVHeads(d.NegExpA, 1, numK, vpk, 1, 1)
			dt := wbuild.ReorderVHeads(d.DtBias, 1, numK, vpk, 1, 1)
			op := wbuild.ReorderVHeads(wmF32(d.OutProj), hd, numK, vpk, hvd, 1)

			ts = append(ts,
				ggufDataTensor{p + "attn_qkv_gate.weight", u(hd, convDim+valueDim), qkvGate},
				ggufDataTensor{p + "ssm_beta_alpha.weight", u(hd, 2*numV), ba},
				ggufDataTensor{p + "ssm_conv1d.weight", u(q35.ConvKernel, convDim), cw},
				ggufDataTensor{p + "ssm_a", u(numV), av},
				ggufDataTensor{p + "ssm_dt.bias", u(numV), dt},
				ggufDataTensor{p + "ssm_norm.weight", u(hvd), d.NormW},
				ggufDataTensor{p + "ssm_out.weight", u(valueDim, hd), op},
			)
		} else {
			qa := l.QAttn
			shd := a.HeadDim
			kvDim := a.NumKVHeads * shd
			idx := ql.Indexer
			qk := wmF32(idx.IndexQKProj)
			qRows := q4.IndexerNHeads * q4.IndexerHeadDim
			kRows := q4.IndexerKVHeads * q4.IndexerHeadDim
			ts = append(ts,
				ggufDataTensor{p + "attn_q.weight", u(hd, a.NumHeads*shd*2), wmF32(qa.QProj)},
				ggufDataTensor{p + "attn_k.weight", u(hd, kvDim), wmF32(qa.KProj)},
				ggufDataTensor{p + "attn_v.weight", u(hd, kvDim), wmF32(qa.VProj)},
				ggufDataTensor{p + "attn_output.weight", u(a.NumHeads*shd, hd), wmF32(qa.OProj)},
				ggufDataTensor{p + "attn_q_norm.weight", u(shd), addOne(qa.QNorm)},
				ggufDataTensor{p + "attn_k_norm.weight", u(shd), addOne(qa.KNorm)},
				ggufDataTensor{p + "indexer.q_proj.weight", u(hd, qRows), qk[:qRows*hd]},
				ggufDataTensor{p + "indexer.k_proj.weight", u(hd, kRows), qk[qRows*hd:]},
				ggufDataTensor{p + "indexer.q_norm.weight", u(q4.IndexerHeadDim), addOne(idx.QLayerNorm)},
				ggufDataTensor{p + "indexer.k_norm.weight", u(q4.IndexerHeadDim), addOne(idx.KLayerNorm)},
			)
		}

		// MoE experts stacked [in, out, nExp].
		expInter := a.MoE.IntermediateDim
		nExp := a.MoE.NumExperts
		var gStack, uStack, dStack []float32
		for ei := range nExp {
			gStack = append(gStack, wmF32(l.Experts[ei].Gate)...)
			uStack = append(uStack, wmF32(l.Experts[ei].Up)...)
			dStack = append(dStack, wmF32(l.Experts[ei].Down)...)
		}
		ts = append(ts,
			ggufDataTensor{p + "ffn_gate_inp.weight", u(hd, nExp), wmF32(l.Router)},
			ggufDataTensor{p + "ffn_gate_exps.weight", u(hd, expInter, nExp), gStack},
			ggufDataTensor{p + "ffn_up_exps.weight", u(hd, expInter, nExp), uStack},
			ggufDataTensor{p + "ffn_down_exps.weight", u(expInter, hd, nExp), dStack},
			ggufDataTensor{p + "ffn_gate_shexp.weight", u(hd, a.MoE.SharedIntermediateDim), wmF32(l.SharedExpert.Gate)},
			ggufDataTensor{p + "ffn_up_shexp.weight", u(hd, a.MoE.SharedIntermediateDim), wmF32(l.SharedExpert.Up)},
			ggufDataTensor{p + "ffn_down_shexp.weight", u(a.MoE.SharedIntermediateDim, hd), wmF32(l.SharedExpert.Down)},
			ggufDataTensor{p + "ffn_gate_inp_shexp.weight", u(hd), wmF32(l.SharedGate)},
		)

		if ql.PLE != nil {
			ple := ql.PLE
			ts = append(ts,
				ggufDataTensor{p + "ple_key.weight", u(q4.PLEEmbedDim, hcDim), wmF32(ple.KeyProj)},
				ggufDataTensor{p + "ple_value.weight", u(q4.PLEEmbedDim, hd), wmF32(ple.ValueProj)},
				ggufDataTensor{p + "ple_norm_key.weight", u(hcDim), addOne(ple.NormKey)},
				ggufDataTensor{p + "ple_norm_query.weight", u(hcDim), addOne(ple.NormQuery)},
				ggufDataTensor{p + "ple_norm_conv.weight", u(hcDim), addOne(ple.NormConv)},
				ggufDataTensor{p + "ple_conv1d.weight", u(q4.PLEConvKernelSize, hcDim), ple.Conv1D},
			)
		}
	}

	rawGGUF := buildGGUFData(kvs, ts)
	m, err := LoadGGUFBytes(rawGGUF, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("LoadGGUFBytes(qwen4exp): %v", err)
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
	t.Logf("qwen4exp GGUF tiny parity: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", gotArgmax, gold.Argmax, cos, maxAbs)
	if gotArgmax != gold.Argmax {
		t.Fatalf("argmax got=%d want=%d (cosine=%.8f maxAbs=%.3e)", gotArgmax, gold.Argmax, cos, maxAbs)
	}
	if cos < 0.999999 || maxAbs > 1e-5 {
		t.Fatalf("parity drift: cosine=%.8f maxAbs=%.3e", cos, maxAbs)
	}
	cont := []int{gotArgmax}
	cur := gotArgmax
	for len(cont) < len(gold.ContinuationIDs) {
		logits, err = m.forward(cur, c)
		if err != nil {
			t.Fatalf("decode(%d): %v", cur, err)
		}
		cur = argmaxF32(logits)
		cont = append(cont, cur)
	}
	for i := range gold.ContinuationIDs {
		if cont[i] != gold.ContinuationIDs[i] {
			t.Fatalf("continuation mismatch at %d: got %v want %v", i, cont, gold.ContinuationIDs)
		}
	}
}

// TestQwen4GGUF_fitPricingExcludesPagedNgram pins that a qwen4exp GGUF's paged
// per_layer_token_embd.weight is priced at 0 resident bytes and excluded from
// ggufInFlightSourceBytes, while gemma4's per_layer_token_embd.weight is still priced.
func TestQwen4GGUF_fitPricingExcludesPagedNgram(t *testing.T) {
	if !wbuild.Qwen4NgramPaged("per_layer_token_embd.weight", []int{128, 160003584}) {
		t.Fatal("Qwen4NgramPaged returned false for released per_layer_token_embd.weight shape")
	}
	if wbuild.Qwen4NgramPaged("per_layer_token_embd.weight", []int{4, 128}) {
		t.Fatal("Qwen4NgramPaged returned true for tiny in-memory per_layer_token_embd.weight shape")
	}

	makeFile := func(arch string) string {
		// Header-only GGUF with a 128x100000 per_layer_token_embd.weight (12.8M elems > 4M limit)
		// plus a small 64x64 token_embd.weight.
		raw := buildGGUF([]ggufKV{kvStr("general.architecture", arch)}, []ggufTensorDecl{
			{"token_embd.weight", []uint64{64, 64}, 0},
			{"per_layer_token_embd.weight", []uint64{128, 100000}, 0},
		})
		raw = append(raw, make([]byte, 64*64*4)...)
		p := filepath.Join(t.TempDir(), arch+".gguf")
		if err := os.WriteFile(p, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}

	q4Path := makeFile("qwen4exp")
	q4Total, _ := estimateGGUFWeightBreakdown(q4Path, quantNone)
	wantSmall := int64(64 * 64 * 4)
	if q4Total != wantSmall {
		t.Errorf("qwen4exp estimateGGUFWeightBreakdown = %d, want %d (paged PLE table must be priced at 0)", q4Total, wantSmall)
	}
	g4, err := gguf.OpenGGUF(q4Path)
	if err != nil {
		t.Fatal(err)
	}
	defer g4.Close()
	if inFlight := ggufInFlightSourceBytes(g4, 2); inFlight != 2*wantSmall {
		t.Errorf("qwen4exp ggufInFlightSourceBytes = %d, want %d (paged PLE table must be excluded)", inFlight, 2*wantSmall)
	}

	gemmaPath := makeFile("gemma4")
	gemmaTotal, _ := estimateGGUFWeightBreakdown(gemmaPath, quantNone)
	if gemmaTotal <= wantSmall {
		t.Errorf("gemma4 estimateGGUFWeightBreakdown = %d, want > %d (gemma4 per_layer_token_embd is resident)", gemmaTotal, wantSmall)
	}
}
