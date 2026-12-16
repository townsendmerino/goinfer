//go:build gpu && goinfer_testhooks

package webgpu

import (
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestLFM2ResidentParityWebGPU gates LFM2.5's gated short-convolution hybrid (FeatShortConv)
// on the resident WebGPU runner against the CPU reference at the same quant, over a multi-token
// sequence that crosses the conv_L_cache rolling window and exercises both short-conv and
// full-attention layers, followed by a Reset + replay check.
func TestLFM2ResidentParityWebGPU(t *testing.T) {
	if _, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	}
	const ckpt = "../../testdata/lfm2-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("no lfm2-tiny fixture at %s: %v", ckpt, err)
	}

	for _, quant := range []string{"int8int8", "int4"} {
		t.Run(quant, func(t *testing.T) {
			cpu, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
			if err != nil {
				t.Fatalf("cpu load: %v", err)
			}
			defer cpu.Close()

			gpuM, err := decoder.Load(ckpt, decoder.Options{Backend: "webgpu", Quant: quant})
			if err != nil {
				t.Fatalf("webgpu load: %v", err)
			}
			defer gpuM.Close()

			rd, ok := gpuM.ResidentForwardForTest().(*residentDecoder)
			if !ok {
				t.Fatalf("lfm2-tiny (%s) did not load resident on webgpu: %s", quant, gpuM.ResidentDecline())
			}
			if rd.rm.ShortConv == nil {
				t.Fatal("resident RunModel.ShortConv is nil on lfm2-tiny")
			}

			_, _, _, _, _, _, vocab := gpuM.Dims()
			const nTok = 24
			toks := make([]int, nTok)
			for i := range toks {
				toks[i] = (i*17 + 5) % vocab
			}

			cache := cpu.NewCache(nTok)
			cpuLogits := make([][]float32, nTok)
			for i, tok := range toks {
				l, err := cpu.ForwardForTest(tok, cache)
				if err != nil {
					t.Fatalf("cpu forward pos %d: %v", i, err)
				}
				cpuLogits[i] = slices.Clone(l)
			}

			rd.Reset()
			firstCos := 1.0
			worst := pwWorst{cos: 1}
			gpuFirst := make([][]float32, nTok)
			for i, tok := range toks {
				l, err := rd.Forward(gpuM.EmbedResidentForTest(tok), i)
				if err != nil {
					t.Fatalf("webgpu forward pos %d: %v", i, err)
				}
				gpuFirst[i] = slices.Clone(l)
				var step pwWorst
				step.cos = 1
				step.add(l, cpuLogits[i])
				if i == 0 {
					firstCos = step.cos
				}
				worst.add(l, cpuLogits[i])
			}

			// Replay after Reset must reproduce the first run bit-for-bit (or to f32 noise),
			// proving Reset zeroes every short-conv layer's rolling window.
			const replay = 8
			rd.Reset()
			worstReplay := 1.0
			for i := range replay {
				l, err := rd.Forward(gpuM.EmbedResidentForTest(toks[i]), i)
				if err != nil {
					t.Fatalf("webgpu replay pos %d: %v", i, err)
				}
				cos, _ := cosSim(l, gpuFirst[i])
				if cos < worstReplay {
					worstReplay = cos
				}
			}

			// ForwardN (K > 1) must decline on a recurrent short-conv model.
			embs := [][]float32{gpuM.EmbedResidentForTest(toks[0]), gpuM.EmbedResidentForTest(toks[1])}
			if _, err := rd.ForwardN(embs, 0); err == nil {
				t.Error("ForwardN(K=2) succeeded on a recurrent short-conv model; want decline")
			}

			t.Logf("LFM2 (%s): %d positions, first cos=%.6f worst cos=%.6f worst relL2=%.4f replay=%.9f",
				quant, nTok, firstCos, worst.cos, worst.rel, worstReplay)

			if firstCos-worst.cos > 0.02 {
				t.Errorf("cosine drifts over the run: pos0 %.6f -> worst %.6f (delta %.4f)", firstCos, worst.cos, firstCos-worst.cos)
			}
			if !(worst.cos >= 0.9999 && worst.rel <= 0.015) {
				t.Errorf("LFM2 (%s) diverges from CPU: worst cos=%.6f (want >= 0.9999), worst relL2=%.4f (want <= 0.015)",
					quant, worst.cos, worst.rel)
			}
			if worstReplay < 0.9999999 {
				t.Errorf("replay after Reset drifted: worst self-cosine %.9f (want >= 0.9999999)", worstReplay)
			}
		})
	}
}
