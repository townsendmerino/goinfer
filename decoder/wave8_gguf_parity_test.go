package decoder

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

// TestWave8GGUF_matchesSafetensors converts each Wave 1/2/4/7 tiny safetensors
// fixture into an exact llama.cpp-convention GGUF file and verifies the GGUF
// loader matches the safetensors forward pass to f32 precision (cosine >= 0.999999
// and identical argmax) across all 11 newly supported GGUF architectures.
func TestWave8GGUF_matchesSafetensors(t *testing.T) {
	cases := []struct {
		dir      string
		ggufArch string
	}{
		{"testdata/glm4-tiny", "glm4"},
		{"testdata/olmo2-tiny", "olmo2"},
		{"testdata/exaone4-tiny", "exaone4"},
		{"testdata/starcoder2-tiny", "starcoder2"},
		{"testdata/granitemoe-tiny", "granitemoe"},
		{"testdata/arcee-tiny", "arcee"},
		{"testdata/seed-oss-tiny", "seed_oss"},
		{"testdata/ernie4-5-tiny", "ernie4_5"},
		{"testdata/stablelm-tiny", "stablelm"},
		{"testdata/olmo-tiny", "olmo"},
		{"testdata/hunyuan-dense-tiny", "hunyuan-dense"},
	}

	prompt := []int{1, 2, 3, 4, 5}
	for _, tc := range cases {
		t.Run(tc.ggufArch, func(t *testing.T) {
			mST, err := Load(tc.dir, Options{Quant: "f32"})
			if err != nil {
				t.Fatalf("load safetensors %s: %v", tc.dir, err)
			}
			defer mST.Close()

			ggufPath := filepath.Join(t.TempDir(), tc.ggufArch+".gguf")
			raw := safetensorsFixtureToGGUF(t, tc.dir, tc.ggufArch, mST)
			if err := os.WriteFile(ggufPath, raw, 0o644); err != nil {
				t.Fatalf("write gguf: %v", err)
			}

			mGG, err := Load(ggufPath, Options{Quant: "f32"})
			if err != nil {
				t.Fatalf("load gguf %s: %v", tc.ggufArch, err)
			}
			defer mGG.Close()

			cacheST := mST.NewCache(32)
			cacheGG := mGG.NewCache(32)
			var logitsST, logitsGG []float32
			for _, tok := range prompt {
				if logitsST, err = mST.forward(tok, cacheST); err != nil {
					t.Fatalf("forward st: %v", err)
				}
				if logitsGG, err = mGG.forward(tok, cacheGG); err != nil {
					t.Fatalf("forward gguf: %v", err)
				}
			}
			if len(logitsST) != len(logitsGG) {
				t.Fatalf("vocab len mismatch: st=%d gguf=%d", len(logitsST), len(logitsGG))
			}
			cos := cosineSim32(logitsST, logitsGG)
			maxAbs := float32(0)
			argST, argGG := 0, 0
			for i := range logitsST {
				if d := float32(math.Abs(float64(logitsST[i] - logitsGG[i]))); d > maxAbs {
					maxAbs = d
				}
				if logitsST[i] > logitsST[argST] {
					argST = i
				}
				if logitsGG[i] > logitsGG[argGG] {
					argGG = i
				}
			}
			t.Logf("%s: cos=%.8f maxAbs=%.3e argmax st=%d gguf=%d", tc.ggufArch, cos, maxAbs, argST, argGG)
			if cos < 0.999999 {
				t.Errorf("%s: cosine %.8f < 0.999999 (maxAbs=%.3e)", tc.ggufArch, cos, maxAbs)
			}
			if argST != argGG {
				t.Errorf("%s: argmax mismatch st=%d gguf=%d", tc.ggufArch, argST, argGG)
			}
		})
	}
}

func cosineSim32(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func matF32(t *testing.T, m *linalg.WeightMat) []float32 {
	t.Helper()
	f32, ok := m.F32()
	if !ok {
		t.Fatalf("expected f32 WeightMat, got %q", m.Kind())
	}
	out := make([]float32, len(f32))
	copy(out, f32)
	return out
}

// safetensorsFixtureToGGUF serializes an already-loaded f32 safetensors Model
// into an exact llama.cpp-convention GGUF byte slice for ggufArch.
func safetensorsFixtureToGGUF(t *testing.T, dir, ggufArch string, m *Model) []byte {
	t.Helper()
	cfg := m.w.Cfg
	arch := m.w.Arch
	p := ggufArch + "."
	hd := arch.HeadDim
	hidden := arch.HiddenDim
	qDim := arch.NumHeads * hd
	kvDim := arch.NumKVHeads * hd

	kvs := []ggufKV{
		kvStr("general.architecture", ggufArch),
		kvU32(p+"context_length", uint32(max(cfg.MaxPositions, 64))),
		kvU32(p+"embedding_length", uint32(hidden)),
		kvU32(p+"block_count", uint32(arch.NumLayers)),
		kvU32(p+"attention.head_count", uint32(arch.NumHeads)),
		kvU32(p+"attention.head_count_kv", uint32(arch.NumKVHeads)),
		kvU32(p+"attention.key_length", uint32(hd)),
		kvU32(p+"feed_forward_length", uint32(arch.IntermediateDim)),
		kvF32(p+"rope.freq_base", float32(arch.RoPEBase(0))),
	}
	if arch.Norm == NormLayer {
		kvs = append(kvs, kvF32(p+"attention.layer_norm_epsilon", float32(arch.NormEps)))
	} else {
		kvs = append(kvs, kvF32(p+"attention.layer_norm_rms_epsilon", float32(arch.NormEps)))
	}
	if arch.RotaryDim > 0 && arch.RotaryDim < hd {
		kvs = append(kvs, kvU32(p+"rope.dimension_count", uint32(arch.RotaryDim)))
	}
	if cfg.SlidingWindow > 0 {
		kvs = append(kvs, kvU32(p+"attention.sliding_window", uint32(cfg.SlidingWindow)))
	}
	if ggufArch == "exaone4" && len(cfg.LayerTypes) > 0 {
		pat := make([]bool, len(cfg.LayerTypes))
		for i, lt := range cfg.LayerTypes {
			pat[i] = lt == "sliding_attention"
		}
		kvs = append(kvs, kvBoolArr(p+"attention.sliding_window_pattern", pat))
	}
	if ggufArch == "granitemoe" {
		kvs = append(kvs,
			kvU32(p+"expert_count", uint32(arch.MoE.NumExperts)),
			kvU32(p+"expert_used_count", uint32(arch.MoE.TopK)),
			kvU32(p+"expert_feed_forward_length", uint32(arch.MoE.IntermediateDim)),
			kvF32(p+"attention.scale", float32(arch.AttnScale)),
			kvF32(p+"embedding_scale", arch.Granite.EmbMul),
			kvF32(p+"logit_scale", float32(arch.LogitScale)),
			kvF32(p+"residual_scale", arch.Granite.ResidMul),
		)
	}

	ts := []ggufDataTensor{
		{"token_embd.weight", []uint64{uint64(hidden), uint64(cfg.VocabSize)}, matF32(t, &m.w.Embed)},
	}
	if ggufArch != "olmo" {
		ts = append(ts, ggufDataTensor{"output_norm.weight", []uint64{uint64(hidden)}, m.w.FinalNorm})
		if len(m.w.FinalNormBias) > 0 {
			ts = append(ts, ggufDataTensor{"output_norm.bias", []uint64{uint64(hidden)}, m.w.FinalNormBias})
		}
	}
	if !arch.TiedLMHead {
		ts = append(ts, ggufDataTensor{"output.weight", []uint64{uint64(hidden), uint64(cfg.VocabSize)}, matF32(t, &m.w.LMHead)})
	}

	permuteQK := wbuild.GGUFQKPermuted(arch.Name)

	for i := range arch.NumLayers {
		l := &m.w.Layers[i]
		bp := fmt.Sprintf("blk.%d.", i)

		if len(l.PreAttnNorm) > 0 && ggufArch != "olmo" {
			ts = append(ts, ggufDataTensor{bp + "attn_norm.weight", []uint64{uint64(hidden)}, l.PreAttnNorm})
			if len(l.PreAttnNormBias) > 0 {
				ts = append(ts, ggufDataTensor{bp + "attn_norm.bias", []uint64{uint64(hidden)}, l.PreAttnNormBias})
			}
		}

		qw := matF32(t, &l.QProj)
		kw := matF32(t, &l.KProj)
		if permuteQK {
			qw = llamaCppPermute(qw, qDim, hidden, arch.NumHeads)
			kw = llamaCppPermute(kw, kvDim, hidden, arch.NumKVHeads)
		}
		ts = append(ts,
			ggufDataTensor{bp + "attn_q.weight", []uint64{uint64(hidden), uint64(qDim)}, qw},
			ggufDataTensor{bp + "attn_k.weight", []uint64{uint64(hidden), uint64(kvDim)}, kw},
			ggufDataTensor{bp + "attn_v.weight", []uint64{uint64(hidden), uint64(kvDim)}, matF32(t, &l.VProj)},
			ggufDataTensor{bp + "attn_output.weight", []uint64{uint64(qDim), uint64(hidden)}, matF32(t, &l.OProj)},
		)
		if len(l.QBias) > 0 {
			qb, kb := l.QBias, l.KBias
			if permuteQK {
				qb = llamaCppPermute(qb, qDim, 1, arch.NumHeads)
				kb = llamaCppPermute(kb, kvDim, 1, arch.NumKVHeads)
			}
			ts = append(ts,
				ggufDataTensor{bp + "attn_q.bias", []uint64{uint64(qDim)}, qb},
				ggufDataTensor{bp + "attn_k.bias", []uint64{uint64(kvDim)}, kb},
				ggufDataTensor{bp + "attn_v.bias", []uint64{uint64(kvDim)}, l.VBias},
			)
		}
		if len(l.OBias) > 0 {
			ts = append(ts, ggufDataTensor{bp + "attn_output.bias", []uint64{uint64(hidden)}, l.OBias})
		}
		if len(l.QNorm) > 0 {
			ts = append(ts,
				ggufDataTensor{bp + "attn_q_norm.weight", []uint64{uint64(len(l.QNorm))}, l.QNorm},
				ggufDataTensor{bp + "attn_k_norm.weight", []uint64{uint64(len(l.KNorm))}, l.KNorm},
			)
		}

		if len(l.PreMLPNorm) > 0 && ggufArch != "olmo" {
			name := "ffn_norm.weight"
			if ggufArch == "seed_oss" {
				name = "post_attention_norm.weight"
			}
			ts = append(ts, ggufDataTensor{bp + name, []uint64{uint64(hidden)}, l.PreMLPNorm})
			if len(l.PreMLPNormBias) > 0 {
				ts = append(ts, ggufDataTensor{bp + "ffn_norm.bias", []uint64{uint64(hidden)}, l.PreMLPNormBias})
			}
		}
		if len(l.PostAttnNorm) > 0 {
			ts = append(ts,
				ggufDataTensor{bp + "post_attention_norm.weight", []uint64{uint64(hidden)}, l.PostAttnNorm},
				ggufDataTensor{bp + "post_ffw_norm.weight", []uint64{uint64(hidden)}, l.PostMLPNorm},
			)
		}

		if arch.MoE != nil {
			nE := arch.MoE.NumExperts
			eInter := arch.MoE.IntermediateDim
			ts = append(ts, ggufDataTensor{bp + "ffn_gate_inp.weight", []uint64{uint64(hidden), uint64(nE)}, matF32(t, &l.Router)})
			var gateAll, upAll, downAll []float32
			for e := range nE {
				gateAll = append(gateAll, matF32(t, &l.Experts[e].Gate)...)
				upAll = append(upAll, matF32(t, &l.Experts[e].Up)...)
				downAll = append(downAll, matF32(t, &l.Experts[e].Down)...)
			}
			ts = append(ts,
				ggufDataTensor{bp + "ffn_gate_exps.weight", []uint64{uint64(hidden), uint64(eInter), uint64(nE)}, gateAll},
				ggufDataTensor{bp + "ffn_up_exps.weight", []uint64{uint64(hidden), uint64(eInter), uint64(nE)}, upAll},
				ggufDataTensor{bp + "ffn_down_exps.weight", []uint64{uint64(eInter), uint64(hidden), uint64(nE)}, downAll},
			)
		} else if arch.NonGatedMLP {
			inter := arch.IntermediateDim
			ts = append(ts,
				ggufDataTensor{bp + "ffn_up.weight", []uint64{uint64(hidden), uint64(inter)}, matF32(t, &l.UpProj)},
				ggufDataTensor{bp + "ffn_down.weight", []uint64{uint64(inter), uint64(hidden)}, matF32(t, &l.DownProj)},
			)
			if len(l.UpBias) > 0 {
				ts = append(ts,
					ggufDataTensor{bp + "ffn_up.bias", []uint64{uint64(inter)}, l.UpBias},
					ggufDataTensor{bp + "ffn_down.bias", []uint64{uint64(hidden)}, l.DownBias},
				)
			}
		} else if ggufArch == "glm4" {
			// llama.cpp stores GLM-4's fused gate_up_proj under ffn_up.weight [hidden, 2*inter].
			inter := arch.IntermediateDim
			gu := append(matF32(t, &l.GateProj), matF32(t, &l.UpProj)...)
			ts = append(ts,
				ggufDataTensor{bp + "ffn_up.weight", []uint64{uint64(hidden), uint64(2 * inter)}, gu},
				ggufDataTensor{bp + "ffn_down.weight", []uint64{uint64(inter), uint64(hidden)}, matF32(t, &l.DownProj)},
			)
		} else {
			inter := arch.IntermediateDim
			ts = append(ts,
				ggufDataTensor{bp + "ffn_gate.weight", []uint64{uint64(hidden), uint64(inter)}, matF32(t, &l.GateProj)},
				ggufDataTensor{bp + "ffn_up.weight", []uint64{uint64(hidden), uint64(inter)}, matF32(t, &l.UpProj)},
				ggufDataTensor{bp + "ffn_down.weight", []uint64{uint64(inter), uint64(hidden)}, matF32(t, &l.DownProj)},
			)
		}
	}
	return buildGGUFData(kvs, ts)
}
