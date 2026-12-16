//go:build gpu && goinfer_testhooks

package webgpu

import (
	"context"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestAttnOutputGateResidentParityWebGPU gates FeatAttnOutputGateSigmoid on WebGPU for both
// MiniCPM5-MoE (gated GQA + sparse MoE + dense prefix) and Olmicro (Gated-DeltaNet + NoPE gated
// full attention + sandwich norms + embed norm). Each fixture loads resident on WebGPU with a
// populated AttnGate projection and is compared against CPU at the same quant over 24 tokens
// (positions 0..23), plus Reset replay invariance and batched-prefill decline.
func TestAttnOutputGateResidentParityWebGPU(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}

	const n = 24
	cases := []struct {
		name      string
		dir       string
		quant     string
		cosBar    float64
		medCosBar float64
		relBar    float64 // 0 = no worst-position relL2 cap (sparse MoE single-token router tie)
	}{
		// minicpm5-moe-tiny has an f32 router quantized to int8 on WebGPU; a single near-tie token
		// can flip one routed expert (routed_scaling_factor=3.66), so int8int8 uses the established
		// 0.95 MoE resident floor (nemotron_moe_resident_test.go) paired with median >= 0.995.
		{"minicpm5_moe/int8int8", "../../decoder/testdata/minicpm5-moe-tiny", "int8int8", 0.95, 0.995, 0},
		{"minicpm5_moe/int4", "../../decoder/testdata/minicpm5-moe-tiny", "int4", 0.995, 0.995, 0.15},
		{"olmicro/int8int8", "../../decoder/testdata/olmicro-tiny", "int8int8", 0.99, 0.99, 0.15},
		{"olmicro/int4", "../../decoder/testdata/olmicro-tiny", "int4", 0.99, 0.99, 0.15},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ckpt := filepath.Clean(tc.dir)
			cpu, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: tc.quant})
			if err != nil {
				t.Fatalf("load cpu: %v", err)
			}
			defer cpu.Close()

			m, err := decoder.Load(ckpt, decoder.Options{Backend: "webgpu", Quant: tc.quant})
			if err != nil {
				t.Fatalf("load webgpu: %v", err)
			}
			defer m.Close()

			rd, ok := m.ResidentForwardForTest().(*residentDecoder)
			if !ok || rd == nil {
				t.Fatalf("did not load resident on webgpu: %s", m.ResidentDecline())
			}
			hasGate := false
			for _, l := range rd.rm.Layers {
				if l.AttnGate != nil {
					hasGate = true
					break
				}
			}
			if !hasGate {
				t.Fatalf("resident model has no AttnGate projection bound (layers=%d)", len(rd.rm.Layers))
			}

			_, _, _, _, _, _, vocab := cpu.Dims()
			toks := make([]int, n)
			for i := range toks {
				toks[i] = (i*37 + 3) % vocab
			}

			cache := cpu.NewCache(n)
			want := make([][]float32, n)
			for i, tok := range toks {
				l, err := cpu.ForwardForTest(tok, cache)
				if err != nil {
					t.Fatalf("cpu forward[%d]: %v", i, err)
				}
				want[i] = slices.Clone(l)
			}

			rd.Reset()
			embs := make([][]float32, n)
			firstRun := make([][]float32, n)
			cosines := make([]float64, n)
			worstCos, worstRel := 1.0, 0.0
			for i, tok := range toks {
				embs[i] = m.EmbedResidentForTest(tok)
				got, err := rd.Forward(embs[i], i)
				if err != nil {
					t.Fatalf("webgpu forward[%d]: %v", i, err)
				}
				firstRun[i] = slices.Clone(got)
				c, r := logitCosRelL2(got, want[i])
				cosines[i] = c
				if c < worstCos {
					worstCos = c
				}
				if r > worstRel {
					worstRel = r
				}
			}
			slices.Sort(cosines)
			medCos := cosines[len(cosines)/2]
			t.Logf("%s: path=%s worstCos=%.6f medCos=%.6f worstRelL2=%.4g (bars: cos>=%.3f med>=%.3f relL2<=%.3g)",
				tc.name, m.DecodePath(), worstCos, medCos, worstRel, tc.cosBar, tc.medCosBar, tc.relBar)
			if worstCos < tc.cosBar {
				t.Errorf("worst cosine %.6f < %.3f", worstCos, tc.cosBar)
			}
			if medCos < tc.medCosBar {
				t.Errorf("median cosine %.6f < %.3f", medCos, tc.medCosBar)
			}
			if tc.relBar > 0 && worstRel > tc.relBar {
				t.Errorf("worst relL2 %.4g > %.3g", worstRel, tc.relBar)
			}

			// Replay invariance after Reset (catches un-reset KV or DeltaNet state).
			rd.Reset()
			worstReplay := 1.0
			for i := range toks {
				got, err := rd.Forward(embs[i], i)
				if err != nil {
					t.Fatalf("webgpu replay[%d]: %v", i, err)
				}
				c, _ := logitCosRelL2(got, firstRun[i])
				if c < worstReplay {
					worstReplay = c
				}
			}
			if worstReplay < 0.9999999 {
				t.Errorf("replay after Reset drifted: worst self-cosine %.9f < 0.9999999", worstReplay)
			}

			// Batched prefill must decline rather than dropping AttnGate.
			rd.Reset()
			if _, err := rd.PrefillLast(context.Background(), embs[:4], 0); err == nil {
				t.Error("PrefillLast succeeded on a model with AttnGate; want decline")
			}
		})
	}
}

func logitCosRelL2(got, want []float32) (cos, relL2 float64) {
	if len(got) != len(want) || len(want) == 0 {
		return -2, math.Inf(1)
	}
	var ab, aa, bb, dd float64
	for i := range got {
		g, r := float64(got[i]), float64(want[i])
		ab += g * r
		aa += g * g
		bb += r * r
		dd += (g - r) * (g - r)
	}
	cos = ab / math.Sqrt(aa*bb)
	relL2 = math.Sqrt(dd / bb)
	if math.IsNaN(cos) || math.IsNaN(relL2) {
		return -2, math.Inf(1)
	}
	return cos, relL2
}
