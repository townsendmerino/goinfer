//go:build gpu && goinfer_testhooks

package webgpu

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestHunyuanResidentParityWebGPU holds both post-RoPE QK-norm families (Hunyuan-V1 Dense and Hunyuan-V1 MoE)
// resident on WebGPU against the CPU at the same quant across multiple positions (including pos > 0), KV precisions,
// multi-slot KV caches, and (for dense) batched multi-token prefill plus subsequent decode.
func TestHunyuanResidentParityWebGPU(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}

	type cell struct {
		name string
		o    decoder.Options
	}
	baseCells := []cell{
		{"int4", decoder.Options{Quant: "int4"}},
		{"int8int8", decoder.Options{Quant: "int8int8"}},
		{"int4 kv f16", decoder.Options{Quant: "int4", KVPrecision: "f16"}},
		{"int4 kv i8", decoder.Options{Quant: "int4", KVPrecision: "i8"}},
		{"int4 on two slots", decoder.Options{Quant: "int4", ResidentKVSlots: 2}},
	}
	denseCells := append([]cell{{"f32", decoder.Options{Quant: "f32"}}}, baseCells...)

	for _, fam := range []struct {
		name           string
		dir            string
		cells          []cell
		batchedPrefill bool
	}{
		{"hunyuan-dense-tiny", filepath.Join("..", "..", "decoder", "testdata", "hunyuan-dense-tiny"), denseCells, true},
		{"hunyuan-moe-tiny", filepath.Join("..", "..", "decoder", "testdata", "hunyuan-moe-tiny"), baseCells, false},
	} {
		t.Run(fam.name, func(t *testing.T) {
			if _, err := os.Stat(filepath.Join(fam.dir, "model.safetensors")); err != nil {
				t.Skipf("no %s weights: %v", fam.name, err)
			}

			// Verify resident placement and QKNormPostRoPE flag on WebGPU.
			mRes, err := decoder.Load(fam.dir, decoder.Options{Backend: "webgpu", Quant: "int4"})
			if err != nil {
				t.Fatalf("load webgpu: %v", err)
			}
			rd, ok := mRes.ResidentForwardForTest().(*residentDecoder)
			if !ok || !rd.rm.QKNormPostRoPE {
				mRes.Close()
				t.Fatalf("%s did not go resident with QKNormPostRoPE (decodePath=%q, decline=%s)",
					fam.name, mRes.DecodePath(), mRes.ResidentDecline())
			}
			t.Logf("%s resident decode path: %s", fam.name, mRes.DecodePath())
			mRes.Close()

			for _, cl := range fam.cells {
				t.Run(cl.name, func(t *testing.T) {
					p := residentParityWebGPU(t, fam.dir, cl.o)
					t.Logf("%s %s: worst %.9f, drift %.4f, replay %.9f", fam.name, cl.name, p.worst, p.first-p.worst, p.replay)
					// 0.995 matches TestCohereResidentParityWebGPU and catches a pre-RoPE QK-norm defect on both fixtures.
					if p.worst < 0.995 || p.first-p.worst > 0.01 || p.replay < 0.9999999 {
						t.Errorf("%s at %s is outside the bar: worst %.6f (want >= 0.995), drift %.4f (want <= 0.01), replay %.9f",
							fam.name, cl.name, p.worst, p.first-p.worst, p.replay)
					}
				})
			}

			// Multi-token prompt (>1 token) followed by decode at pos > 0, testing batched prefill on dense and
			// verifying batched prefill matches both sequential resident decode and CPU.
			t.Run("prefill-and-decode", func(t *testing.T) {
				for _, po := range []cell{
					{"int4", decoder.Options{Quant: "int4"}},
					{"int8int8", decoder.Options{Quant: "int8int8"}},
					{"int4 kv f16", decoder.Options{Quant: "int4", KVPrecision: "f16"}},
				} {
					t.Run(po.name, func(t *testing.T) {
						wo := po.o
						wo.Backend = "webgpu"
						mW, err := decoder.Load(fam.dir, wo)
						if err != nil {
							t.Fatalf("load webgpu: %v", err)
						}
						defer mW.Close()
						rd, ok := mW.ResidentForwardForTest().(*residentDecoder)
						if !ok {
							t.Fatalf("not resident: %s", mW.ResidentDecline())
						}

						co := po.o
						co.Backend = "cpu"
						mC, err := decoder.Load(fam.dir, co)
						if err != nil {
							t.Fatalf("load cpu: %v", err)
						}
						defer mC.Close()

						_, _, _, _, _, _, vocab := mC.Dims()
						const (
							nPrompt = 12
							nDecode = 8
						)
						toks := make([]int, nPrompt+nDecode)
						for i := range toks {
							toks[i] = (i*37 + 5) % vocab
						}
						embs := make([][]float32, len(toks))
						for i, tok := range toks {
							embs[i] = mW.EmbedResidentForTest(tok)
						}

						// CPU reference over prompt + decode.
						cache := mC.NewCache(len(toks) + 1)
						cpuLogits := make([][]float32, len(toks))
						for i, tok := range toks {
							l, err := mC.ForwardForTest(tok, cache)
							if err != nil {
								t.Fatalf("cpu forward[%d]: %v", i, err)
							}
							cpuLogits[i] = slices.Clone(l)
						}

						// Sequential resident decode over prompt + decode.
						rd.Reset()
						seqLogits := make([][]float32, len(toks))
						for i := range toks {
							l, err := rd.Forward(embs[i], i)
							if err != nil {
								t.Fatalf("resident forward[%d]: %v", i, err)
							}
							seqLogits[i] = slices.Clone(l)
						}

						rd.Reset()
						gotPrefill, err := rd.PrefillLast(context.Background(), embs[:nPrompt], 0)
						if !fam.batchedPrefill {
							if err == nil {
								t.Fatal("expected batched prefill to decline on MoE")
							}
							return
						}
						if err != nil {
							t.Fatalf("PrefillLast: %v", err)
						}
						cosSeq, _ := cosSim(seqLogits[nPrompt-1], gotPrefill)
						cosCPU, _ := cosSim(cpuLogits[nPrompt-1], gotPrefill)
						t.Logf("prefill last (pos %d): cos vs seq=%.9f, cos vs cpu=%.6f", nPrompt-1, cosSeq, cosCPU)
						if cosSeq < 0.9999 {
							t.Errorf("PrefillLast diverges from sequential decode: cosine %.9f < 0.9999", cosSeq)
						}
						if cosCPU < 0.995 {
							t.Errorf("PrefillLast diverges from CPU: cosine %.6f < 0.995", cosCPU)
						}

						// Continue decoding after batched prefill to verify cached K/V from prefill.
						worstSeq, worstCPU := 1.0, 1.0
						for k := range nDecode {
							pos := nPrompt + k
							l, err := rd.Forward(embs[pos], pos)
							if err != nil {
								t.Fatalf("post-prefill forward[%d]: %v", pos, err)
							}
							if c, _ := cosSim(seqLogits[pos], l); c < worstSeq {
								worstSeq = c
							}
							if c, _ := cosSim(cpuLogits[pos], l); c < worstCPU {
								worstCPU = c
							}
						}
						t.Logf("post-prefill decode (%d tokens): worst cos vs seq=%.9f, vs cpu=%.6f", nDecode, worstSeq, worstCPU)
						if worstSeq < 0.9999 {
							t.Errorf("post-prefill decode diverges from sequential decode: worst cosine %.9f < 0.9999", worstSeq)
						}
						if worstCPU < 0.995 {
							t.Errorf("post-prefill decode diverges from CPU: worst cosine %.6f < 0.995", worstCPU)
						}
					})
				}
			})
		})
	}
}
