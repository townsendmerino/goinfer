//go:build cuda && goinfer_testhooks

package cuda

import (
	"bytes"
	"context"
	"regexp"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/resident"
)

// H2: the resident self-test on a real device. A green probe on healthy code, and the same probe going RED when the resident's inputs are
// wrong, which is what makes the green mean something.

func TestResidentSelfTest_passesOnHealthyCUDA(t *testing.T) {
	skipWithoutCUDA(t)
	// A model holding the context, as the real model does when the probe runs after its resident is built.
	hold, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Close()
	for _, quant := range []string{"int4", "int8int8", "native"} { // native: an unquantized load, probed at the fixtures' f32
		t0 := time.Now()
		r := decoder.ProbeBackendForTest("cuda", quant)
		t.Logf("%s: %s (wall %v)", quant, r.Summary(), time.Since(t0))
		if r.Status != decoder.SelfTestPass {
			t.Errorf("%s: status %s on healthy code: %s", quant, r.Status, r.Summary())
		}
	}
}

// Each mutation changes ONE input the resident consumes, on the GPU copy only. If the probe stays green for any of them, it checks less than it claims.
func TestResidentSelfTest_goesRedOnWrongResidentInputs(t *testing.T) {
	skipWithoutCUDA(t)
	muts := []struct{ name, re, to string }{
		{"rms epsilon", `"rms_norm_eps":\s*[0-9.eE+-]+`, `"rms_norm_eps": 0.5`},
		{"rope base", `"rope_theta":\s*[0-9.eE+-]+`, `"rope_theta": 3.0`},
	}
	for _, mu := range muts {
		t.Run(mu.name, func(t *testing.T) {
			re := regexp.MustCompile(mu.re)
			changed := 0
			restore := decoder.SetProbeGPUConfigMutatorForTest(func(fixture string, cfg []byte) []byte {
				if fixture != "qwen35vl-tiny" {
					return cfg
				}
				out := re.ReplaceAll(cfg, []byte(mu.to))
				if !bytes.Equal(out, cfg) {
					changed++
				}
				return out
			})
			defer restore()
			r := decoder.ProbeBackendForTest("cuda", "int4")
			t.Logf("%s", r.Summary())
			if changed == 0 {
				t.Fatalf("the mutation %q matched nothing in the fixture's config, so this proves nothing", mu.name)
			}
			if r.Status != decoder.SelfTestDeclined {
				t.Errorf("a wrong %s on the GPU copy left the probe at %s; it must decline", mu.name, r.Status)
			}
		})
	}
}

func skipWithoutCUDA(t *testing.T) {
	t.Helper()
	m, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, ok := m.ResidentForwardForTest().(*cudaResident); !ok {
		t.Skip("no CUDA device, or the tiny model did not go resident here")
	}
}

// TestResidentSelfTest_q4kIsProbedOnCUDA: a q4k load's probe runs its Q4_K fixture on the device and compares it. The
// summary carries the margins against the bars. A skip (the fixture did not go resident) is a failure here: it would
// mean q4k is unchecked on this backend.
func TestResidentSelfTest_q4kIsProbedOnCUDA(t *testing.T) {
	skipWithoutCUDA(t)
	hold, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Close()
	r := decoder.ProbeBackendForTest("cuda", "q4k")
	t.Logf("q4k: %s", r.Summary())
	if r.Status != decoder.SelfTestPass {
		t.Errorf("q4k: status %s on healthy code: %s", r.Status, r.Summary())
	}
}

// TestResidentSelfTest_longProbeTakesTheFastKernels: the self-test's llama-fastprefill-tiny probe, loaded and prefilled
// as probeFixture does (int4, its context plus 16, one KV slot, PrefillLast from position 0 over the floor's length),
// launches both fast prefill kernels, fused attention and the tensor-core GEMM. Without them the probe would check the
// exact kernels only, which a real prompt above the floor does not run.
func TestResidentSelfTest_longProbeTakesTheFastKernels(t *testing.T) {
	skipWithoutCUDA(t)
	n := resident.CUDAFastPrefillFloor
	dir := t.TempDir()
	if err := decoder.WriteSelfTestFixtureForTest(dir, "llama-fastprefill-tiny"); err != nil {
		t.Fatal(err)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: n + 16, ResidentKVSlots: 1, DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("llama-fastprefill-tiny did not go resident on CUDA: %s", m.DecodePath())
	}
	if !r.fastAttn || !r.fastGemm {
		t.Skip("a fast prefill lever is off on this resident (GOINFER_CUDA_FAST_PREFILL or --exact-prefill): nothing to count")
	}
	rows := make([][]float32, n)
	for i := range rows {
		rows[i] = m.EmbedResidentForTest((i*37 + 3) % m.Shape().Vocab)
	}
	r.Reset()
	attn0, gemm0 := r.fastAttnLaunches, r.fastGemmLaunches
	if _, err := r.PrefillLast(context.Background(), rows, 0); err != nil {
		t.Fatalf("PrefillLast: %v", err)
	}
	attn, gemm := r.fastAttnLaunches-attn0, r.fastGemmLaunches-gemm0
	t.Logf("%d rows: %d fused-attention and %d tensor-core GEMM launches", n, attn, gemm)
	if attn == 0 || gemm == 0 {
		t.Errorf("the self-test's long probe launched %d fused-attention and %d tensor-core GEMM kernels; it must launch both", attn, gemm)
	}
}
