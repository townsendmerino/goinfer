package cpuengine

import (
	"math"
	"slices"
	"testing"
)

// TestSeerAttention_denseThresholdMatchesFullAttention verifies that with Threshold=0 (all blocks kept),
// AttendSeerSparse equals exact causal dense attention.
func TestSeerAttention_denseThresholdMatchesFullAttention(t *testing.T) {
	t.Parallel()
	cfg := SeerGateConfig{
		BlockSize:      4,
		HeadDim:        8,
		GateHiddenDim:  8,
		NumQHeads:      4,
		NumKHeads:      2,
		Threshold:      0.0,
		LastBlockDense: true,
	}
	const seqLen = 10
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))

	q := make([]float32, seqLen*cfg.NumQHeads*cfg.HeadDim)
	k := make([]float32, seqLen*cfg.NumKHeads*cfg.HeadDim)
	v := make([]float32, seqLen*cfg.NumKHeads*cfg.HeadDim)
	for i := range q {
		q[i] = float32(math.Sin(float64(i)*0.31 + 0.2))
	}
	for i := range k {
		k[i] = float32(math.Cos(float64(i)*0.27 - 0.1))
		v[i] = float32(math.Sin(float64(i)*0.17 + 0.4))
	}
	// Single-linear mode (MaskLinearQ == nil, MaskLinearK has NumQHeads).
	wK := make([]float32, cfg.NumQHeads*3*cfg.HeadDim*cfg.GateHiddenDim)
	for i := range wK {
		wK[i] = float32(math.Sin(float64(i)*0.13) * 0.1)
	}
	w := SeerGateWeights{MaskLinearK: wK, KLinearHeads: cfg.NumQHeads}

	got := make([]float32, seqLen*cfg.NumQHeads*cfg.HeadDim)
	scout := NewSeerBlockScout(2)
	AttendSeerSparse(cfg, w, q, k, v, seqLen, scale, got, 0, scout)

	// Reference dense causal attention.
	groupSize := cfg.NumQHeads / cfg.NumKHeads
	kvStride := cfg.NumKHeads * cfg.HeadDim
	for tPos := range seqLen {
		for h := range cfg.NumQHeads {
			kv := h / groupSize
			qh := q[(tPos*cfg.NumQHeads+h)*cfg.HeadDim : (tPos*cfg.NumQHeads+h+1)*cfg.HeadDim]
			toks := make([]int, tPos+1)
			for p := range toks {
				toks[p] = p
			}
			want := make([]float32, cfg.HeadDim)
			nsaAttendTokens(qh, k, v, kvStride, kv, cfg.HeadDim, scale, 1.0, toks, want)
			for d := range cfg.HeadDim {
				gVal := got[(tPos*cfg.NumQHeads+h)*cfg.HeadDim+d]
				if diff := math.Abs(float64(gVal - want[d])); diff > 1e-5 {
					t.Fatalf("t=%d h=%d d=%d: got %v, want %v (diff %v)", tPos, h, d, gVal, want[d], diff)
				}
			}
		}
	}
	// 10 tokens with block_size=4 -> 3 blocks [0, 1, 2].
	if sb := scout.ScoutBlocks(0, 1); !slices.Equal(sb, []int32{0, 1, 2}) {
		t.Fatalf("ScoutBlocks = %v, want [0 1 2]", sb)
	}
}

// TestSeerAttention_topKSelectsAlignedBlockAndDiagonal verifies that TopK=2 with LastBlockDense=true
// selects the strongly aligned past block plus the diagonal block, and records them in SeerBlockScout.
func TestSeerAttention_topKSelectsAlignedBlockAndDiagonal(t *testing.T) {
	t.Parallel()
	cfg := SeerGateConfig{
		BlockSize:      4,
		HeadDim:        4,
		GateHiddenDim:  4,
		NumQHeads:      2,
		NumKHeads:      1,
		TopK:           2,
		LastBlockDense: true,
	}
	const seqLen = 16 // 4 blocks: 0, 1, 2, 3
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))

	q := make([]float32, seqLen*cfg.NumQHeads*cfg.HeadDim)
	k := make([]float32, seqLen*cfg.NumKHeads*cfg.HeadDim)
	v := make([]float32, seqLen*cfg.NumKHeads*cfg.HeadDim)
	for tPos := range seqLen {
		for h := range cfg.NumQHeads {
			q[(tPos*cfg.NumQHeads+h)*cfg.HeadDim] = 1.0
		}
		b := tPos / cfg.BlockSize
		if b == 1 {
			k[tPos*cfg.HeadDim] = 8.0 // block 1 strongly aligned on dim 0
			v[tPos*cfg.HeadDim+1] = 3.0
		} else {
			k[tPos*cfg.HeadDim] = -2.0
			v[tPos*cfg.HeadDim+1] = 0.5
		}
	}
	// Identity projection on the avg portion of Kmaxminavg (offset 2*HeadDim..3*HeadDim).
	wK := make([]float32, cfg.NumQHeads*3*cfg.HeadDim*cfg.GateHiddenDim)
	for h := range cfg.NumQHeads {
		for d := range cfg.HeadDim {
			inIdx := 2*cfg.HeadDim + d
			wK[h*(3*cfg.HeadDim*cfg.GateHiddenDim)+inIdx*cfg.GateHiddenDim+d] = 1.0
		}
	}
	w := SeerGateWeights{MaskLinearK: wK, KLinearHeads: cfg.NumQHeads}

	got := make([]float32, seqLen*cfg.NumQHeads*cfg.HeadDim)
	scout := NewSeerBlockScout(1)
	AttendSeerSparse(cfg, w, q, k, v, seqLen, scale, got, 0, scout)

	// Last query block is 3; top-2 must be block 1 (aligned) and block 3 (diagonal).
	if sb := scout.ScoutBlocks(0, 1); !slices.Equal(sb, []int32{1, 3}) {
		t.Fatalf("ScoutBlocks = %v, want [1 3]", sb)
	}
}
