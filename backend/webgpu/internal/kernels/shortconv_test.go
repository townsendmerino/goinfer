//go:build gpu

package kernels

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// shortConvStepRef is the CPU reference for one step of LFM2/LFM3's gated depthwise causal short convolution.
// proj is [3*convDim] = [B | C | x]; convW is [convDim, convK]; win is [(convK-1)*convDim] (oldest first), updated in place.
func shortConvStepRef(proj, convW, win []float32, convDim, convK int) []float32 {
	out := make([]float32, convDim)
	for c := range convDim {
		B := proj[c]
		C := proj[convDim+c]
		x := proj[2*convDim+c]
		bx := B * x
		var acc float32
		wbase := c * convK
		for j := 0; j+1 < convK; j++ {
			acc += win[j*convDim+c] * convW[wbase+j]
		}
		acc += bx * convW[wbase+(convK-1)]
		if convK > 1 {
			for j := 0; j+2 < convK; j++ {
				win[j*convDim+c] = win[(j+1)*convDim+c]
			}
			win[(convK-2)*convDim+c] = bx
		}
		out[c] = C * acc
	}
	return out
}

// TestShortConvStep_cpuParity verifies ShortConvStepShaderWGSL over multiple sequential steps
// (filling and shifting the rolling window) for K=1, K=3 (LFM2), and K=4, including a non-64-aligned
// channel width. Both the per-step outputs and the final rolling window must match shortConvStepRef.
func TestShortConvStep_cpuParity(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()
	if err := c.ensureShortConv(); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		convDim, convK, steps int
	}{
		{64, 3, 8},
		{80, 4, 8},
		{64, 1, 4},
	} {
		t.Run(fmt.Sprintf("dim=%d_K=%d", tc.convDim, tc.convK), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(uint64(tc.convDim), uint64(tc.convK)+17))
			convW := make([]float32, tc.convDim*tc.convK)
			for i := range convW {
				convW[i] = float32(rng.NormFloat64()) * 0.5
			}
			winLen := max((tc.convK-1)*tc.convDim, 1)
			winRef := make([]float32, winLen)

			convWB := c.sbuf(convW)
			winB := c.zbuf(winLen)
			outB := c.zbuf(tc.convDim)
			uniB := c.ubuf([]uint32{uint32(tc.convDim), uint32(tc.convK), 0, 0})

			gx := uint32(tc.convDim+63) / 64
			for step := range tc.steps {
				proj := make([]float32, 3*tc.convDim)
				for i := range proj {
					proj[i] = float32(rng.NormFloat64())
				}
				projB := c.sbuf(proj)
				if err := c.dispatchI8(c.shortConvPipeline, c.shortConvLayout, int(gx), []*wgpu.Buffer{projB, convWB, winB, outB}, uniB); err != nil {
					t.Fatalf("step %d dispatch: %v", step, err)
				}
				got := c.readF(outB, tc.convDim)
				want := shortConvStepRef(proj, convW, winRef, tc.convDim, tc.convK)
				cos, maxAbs := cosSim(want, got)
				if cos < 0.99999 || maxAbs > 1e-4 {
					t.Errorf("step %d: cosine=%.8f maxAbs=%.3g (want cos>=0.99999 maxAbs<=1e-4)", step, cos, maxAbs)
				}
			}
			if tc.convK > 1 {
				gotWin := c.readF(winB, winLen)
				var maxWin float64
				for i := range winRef {
					maxWin = max(maxWin, math.Abs(float64(gotWin[i]-winRef[i])))
				}
				if maxWin > 1e-5 {
					t.Errorf("final window maxAbs=%.3g (want <= 1e-5)", maxWin)
				}
			}
		})
	}
}

// TestShortConv_decodeAndPrefillGuards verifies validateDecodeModel and RunModelToPrefill
// refuse unsupported ShortConv combinations (invalid geometry, LayerNorm, Parallel, ActG32,
// and batched prefill).
func TestShortConv_decodeAndPrefillGuards(t *testing.T) {
	validSC := &ShortConvRunParams{ConvDim: 64, ConvK: 3}
	if err := validateDecodeModel(RunModel{ShortConv: validSC}, 32); err != nil {
		t.Fatalf("valid ShortConv rejected: %v", err)
	}
	for _, tc := range []struct {
		name string
		rm   RunModel
	}{
		{"zero_dim", RunModel{ShortConv: &ShortConvRunParams{ConvDim: 0, ConvK: 3}}},
		{"zero_K", RunModel{ShortConv: &ShortConvRunParams{ConvDim: 64, ConvK: 0}}},
		{"layernorm", RunModel{ShortConv: validSC, LayerNorm: true}},
		{"parallel", RunModel{ShortConv: validSC, Parallel: true}},
		{"act_g32", RunModel{ShortConv: validSC, ActG32: true}},
	} {
		t.Run("validate/"+tc.name, func(t *testing.T) {
			if err := validateDecodeModel(tc.rm, 32); err == nil {
				t.Errorf("validateDecodeModel accepted %s, want error", tc.name)
			}
		})
	}

	// Baseline plain dense RunModel must be accepted by RunModelToPrefill, proving the
	// ShortConv / IsShortConv declines below are caused by the guards rather than missing weights.
	dummyW := &ResidentW8A8{}
	baseLayer := RunLayer{Q: dummyW, K: dummyW, V: dummyW, O: dummyW, Gate: dummyW, Up: dummyW, Down: dummyW}
	if _, _, ok := RunModelToPrefill(&RunModel{LmHead: dummyW, Layers: []RunLayer{baseLayer}}, 32); !ok {
		t.Fatal("baseline dense RunModel declined by RunModelToPrefill; guard checks below would be vacuous")
	}
	if _, _, ok := RunModelToPrefill(&RunModel{LmHead: dummyW, ShortConv: validSC, Layers: []RunLayer{baseLayer}}, 32); ok {
		t.Error("RunModelToPrefill accepted ShortConv model, want decline")
	}
	scLayer := baseLayer
	scLayer.IsShortConv = true
	if _, _, ok := RunModelToPrefill(&RunModel{LmHead: dummyW, Layers: []RunLayer{scLayer}}, 32); ok {
		t.Error("RunModelToPrefill accepted IsShortConv layer, want decline")
	}
}
