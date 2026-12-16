//go:build gpu && goinfer_testhooks

package webgpu

import (
	"context"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestSpark25ResidentParityWebGPU checks that Spark-X2.5 loads resident on WebGPU (mixed local/global
// RoPE table lengths, head-wise sigmoid attention output gate, and exact-erf gated GELU) and matches
// CPU forward logits across multiple positions (including pos > 0 and beyond the sliding window of 8),
// at int8int8, int4, and int8int8/g32, plus Reset replay invariance and batched-prefill decline.
func TestSpark25ResidentParityWebGPU(t *testing.T) {
	if c, err := kernels.New(); err != nil {
		t.Skipf("no WebGPU adapter: %v", err)
	} else {
		c.Close()
	}

	const fixture = "../../decoder/testdata/spark2-5-tiny"
	const n = 12 // > sliding_window (8) so both local windowed and global partial-RoPE layers are exercised

	cases := []struct {
		name      string
		quant     string
		actGroup  int
		cosBar    float64
		medCosBar float64
		relBar    float64
	}{
		{"int8int8", "int8int8", 0, 0.9998, 0.99985, 0.020},
		{"int4", "int4", 0, 0.9998, 0.99985, 0.020},
		{"int8int8_g32", "int8int8", 32, 0.9998, 0.99985, 0.020},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cpuOpts := decoder.Options{Quant: tc.quant, ActQuantGroup: tc.actGroup, Backend: "cpu"}
			cpu, err := decoder.Load(fixture, cpuOpts)
			if err != nil {
				t.Fatalf("load CPU (%s): %v", tc.name, err)
			}
			defer cpu.Close()

			gpuOpts := decoder.Options{Quant: tc.quant, ActQuantGroup: tc.actGroup, Backend: "webgpu"}
			m, err := decoder.Load(fixture, gpuOpts)
			if err != nil {
				t.Fatalf("load WebGPU (%s): %v", tc.name, err)
			}
			defer m.Close()

			rd, ok := m.ResidentForwardForTest().(*residentDecoder)
			if !ok || rd == nil {
				t.Fatalf("spark2-5-tiny (%s) did not load resident on webgpu: %s", tc.name, m.ResidentDecline())
			}
			if !rd.rm.GatedGELUErf || rd.rm.GatedGELU {
				t.Fatalf("unexpected gated GELU flags: GatedGELUErf=%v GatedGELU=%v", rd.rm.GatedGELUErf, rd.rm.GatedGELU)
			}
			var hasLocalFull, hasGlobalPartial, hasGate bool
			for _, l := range rd.rm.Layers {
				if l.AttnGate != nil {
					hasGate = true
				}
				if l.IsLocal && l.Ghd == 0 && rd.rm.RopeHalf == 16 {
					hasLocalFull = true
				}
				if !l.IsLocal && l.Ghd == 32 && l.Ghalf == 4 {
					hasGlobalPartial = true
				}
			}
			if !hasGate || !hasLocalFull || !hasGlobalPartial {
				t.Fatalf("unexpected Spark-X2.5 resident layout: hasGate=%v hasLocalFull=%v hasGlobalPartial=%v ropeHalf=%d",
					hasGate, hasLocalFull, hasGlobalPartial, rd.rm.RopeHalf)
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
			t.Logf("%s: path=%s worstCos=%.6f medCos=%.6f worstRelL2=%.4g (bars: cos>=%.4f med>=%.4f relL2<=%.3g)",
				tc.name, m.DecodePath(), worstCos, medCos, worstRel, tc.cosBar, tc.medCosBar, tc.relBar)
			if worstCos < tc.cosBar {
				t.Errorf("worst cosine %.6f < %.4f", worstCos, tc.cosBar)
			}
			if medCos < tc.medCosBar {
				t.Errorf("median cosine %.6f < %.4f", medCos, tc.medCosBar)
			}
			if worstRel > tc.relBar {
				t.Errorf("worst relL2 %.4g > %.3g", worstRel, tc.relBar)
			}

			// Replay invariance after Reset.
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

			// Batched prefill declines on Spark-X2.5 (GatedGELUErf + AttnGate + partial RoPE).
			rd.Reset()
			if _, err := rd.PrefillLast(context.Background(), embs[:4], 0); err == nil {
				t.Error("PrefillLast succeeded on Spark-X2.5; want decline")
			}
		})
	}
}
