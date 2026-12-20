package qwen4

import (
	"math"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

func makeTinyMTPArch() *darch.Architecture {
	return &darch.Architecture{
		Name:           "qwen4_moe",
		HiddenDim:      8,
		NumLayers:      2,
		NumHeads:       2,
		NumKVHeads:     1,
		HeadDim:        4,
		VocabSize:      16,
		NormEps:        1e-6,
		RoPELocalBase:  10000,
		RoPEGlobalBase: 10000,
		LayerIsGlobal:  func(i int) bool { return i == 1 },
		LayerIsLinear:  func(i int) bool { return i == 0 },
		MoE: &darch.MoEConfig{
			NumExperts:            2,
			TopK:                  1,
			NormTopKProb:          true,
			IntermediateDim:       8,
			SharedIntermediateDim: 8,
		},
		Qwen35: &archparts.Qwen35Params{
			ConvKernel:    2,
			KeyHeadDim:    4,
			ValueHeadDim:  4,
			NumKeyHeads:   1,
			NumValueHeads: 2,
		},
		Qwen4: &archparts.Qwen4Params{
			HCCount:              2,
			HCLowrank:            4,
			IndexerNHeads:        2,
			IndexerKVHeads:       1,
			IndexerHeadDim:       4,
			IndexerBudget:        8,
			IndexerCompressRatio: 2,
			OutputGateSigmoid:    true,
			EOSTokenID:           2,
		},
	}
}

func detF32(n int, seed int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(((i*31+seed*17)%23)-11) * 0.05
	}
	return out
}

func makeTinyMTPWeights(a *darch.Architecture) *archparts.Qwen4MTPWeights {
	hd := a.HiddenDim
	q4 := a.Qwen4
	hcDim := q4.HCCount * hd
	shd := a.HeadDim
	kvDim := a.NumKVHeads * shd
	mkMat := func(rows, cols, seed int) linalg.WeightMat {
		return linalg.WrapF32(detF32(rows*cols, seed), rows, cols)
	}
	mkHC := func(seed int, combine bool) archparts.Qwen4GatedResidualWeights {
		hc := archparts.Qwen4GatedResidualWeights{
			HCNorm:       detF32(hcDim, seed),
			InputMixDown: mkMat(q4.HCLowrank, hcDim, seed+1),
			InputMixUp:   mkMat(hcDim, q4.HCLowrank, seed+2),
		}
		if combine {
			hc.BlockInject = mkMat(q4.HCCount, hcDim, seed+3)
		}
		return hc
	}
	experts := make([]archparts.ExpertWeights, a.MoE.NumExperts)
	for e := range experts {
		experts[e] = archparts.ExpertWeights{
			Gate: mkMat(a.MoE.IntermediateDim, hd, 100+e*10),
			Up:   mkMat(a.MoE.IntermediateDim, hd, 101+e*10),
			Down: mkMat(hd, a.MoE.IntermediateDim, 102+e*10),
		}
	}
	return &archparts.Qwen4MTPWeights{
		PreFCNormEmbed:  detF32(hd, 1),
		PreFCNormHidden: detF32(hcDim, 2),
		FCEmbed:         mkMat(hd, hd, 3),
		FCHidden:        mkMat(hd, hd, 4),
		AttnHC:          mkHC(10, true),
		MLPHC:           mkHC(20, true),
		QAttn: &archparts.QwenAttnWeights{
			QProj: mkMat(a.NumHeads*shd*2, hd, 30),
			KProj: mkMat(kvDim, hd, 31),
			VProj: mkMat(kvDim, hd, 32),
			OProj: mkMat(hd, a.NumHeads*shd, 33),
			QNorm: detF32(shd, 34),
			KNorm: detF32(shd, 35),
		},
		Indexer: &archparts.Qwen4QSAIndexerWeights{
			IndexQKProj: mkMat((q4.IndexerNHeads+q4.IndexerKVHeads)*q4.IndexerHeadDim, hd, 40),
			QLayerNorm:  detF32(q4.IndexerHeadDim, 41),
			KLayerNorm:  detF32(q4.IndexerHeadDim, 42),
		},
		Router:  mkMat(a.MoE.NumExperts, hd, 50),
		Experts: experts,
		SharedExpert: archparts.ExpertWeights{
			Gate: mkMat(a.MoE.SharedIntermediateDim, hd, 60),
			Up:   mkMat(a.MoE.SharedIntermediateDim, hd, 61),
			Down: mkMat(hd, a.MoE.SharedIntermediateDim, 62),
		},
		SharedGate: mkMat(1, hd, 63),
		FinalMixer: mkHC(70, false),
	}
}

func TestRunMTPStep_andSnapshot(t *testing.T) {
	a := makeTinyMTPArch()
	mtp := makeTinyMTPWeights(a)
	ms := NewMTPState(a)

	emb0 := detF32(a.HiddenDim, 200)
	hyp0 := detF32(a.Qwen4.HCCount*a.HiddenDim, 201)
	out0, nextH0 := RunMTPStep(emb0, hyp0, 0, a, mtp, ms)
	for i, v := range out0 {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite out0[%d] = %v", i, v)
		}
	}

	// Snapshot at pos 1, advance 2 more steps, restore, and verify re-running step 1 is bit-exact.
	snap := ms.Snapshot()
	emb1 := detF32(a.HiddenDim, 202)
	out1a, nextH1a := RunMTPStep(emb1, nextH0, 1, a, mtp, ms)
	RunMTPStep(detF32(a.HiddenDim, 203), nextH1a, 2, a, mtp, ms)

	ms.Restore(snap)
	out1b, nextH1b := RunMTPStep(emb1, nextH0, 1, a, mtp, ms)
	for i := range out1a {
		if out1a[i] != out1b[i] {
			t.Fatalf("MTP restore mismatch out[%d]: %v vs %v", i, out1a[i], out1b[i])
		}
	}
	for i := range nextH1a {
		if nextH1a[i] != nextH1b[i] {
			t.Fatalf("MTP restore mismatch nextHyper[%d]: %v vs %v", i, nextH1a[i], nextH1b[i])
		}
	}
}
