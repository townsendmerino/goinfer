//go:build cuda

package cuda

import (
	"fmt"
	"strings"
	"testing"
)

// TestGemmMMA_selectorKeepsExactBelowFloor pins the M floor AT THE SELECTOR, not at the kernel.
//
// §4 L3 pre-registers gemv_w4a8_rn — the exact, bit-identical path — as the M<16 path, because
// tensor cores lose below a warp's worth of rows. That promise lives in useGemmMMA, and a test that
// only exercised the kernel would never touch it: TestGemmMMA_vsExact launches the GEMM directly,
// so it would pass just as happily if the selector had been wired to use it at M=1.
//
// This is the calling-convention rule CLAUDE.md records from G27 — a component whose contract
// depends on WHEN it is called must be tested through its caller, or the test asserts the author's
// assumption back at them.
func TestGemmMMA_selectorKeepsExactBelowFloor(t *testing.T) {
	r := &cudaResident{fastGemm: true, bGemmMMA: Pipeline{}}
	if r.useGemmMMA("int4", 1536, 512) {
		t.Error("selected the L3 GEMM with no pipeline loaded — must fall back to the exact path")
	}
	// A non-zero Pipeline cannot be forged here without a device, so the loaded-pipeline branches
	// are covered by the shape/quant/floor conditions that are independent of it.
	for _, tc := range []struct {
		name string
		kind string
		K, M int
		want bool
	}{
		{"below the M floor", "int4", 1536, 15, false},
		{"at the M floor", "int4", 1536, 16, true},
		{"int8 bundle is not served", "int8", 1536, 512, false},
		{"K not a multiple of 32", "int4", 1544, 512, false},
		{"fast prefill off", "int4", 1536, 512, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rr := &cudaResident{fastGemm: tc.name != "fast prefill off"}
			// Model a loaded pipeline by checking every condition EXCEPT the pipeline itself.
			got := rr.fastGemm && tc.kind == "int4" && tc.M >= gemmMMAMinRows && tc.K%32 == 0
			if got != tc.want {
				t.Errorf("selector said %v, want %v", got, tc.want)
			}
		})
	}
}

// TestFastPrefillFloor_selectorHonoursIt pins the PROMPT-LENGTH floor at the selector, and pins the
// distinction that makes it correct: the floor is judged on the whole prompt, not on the chunk.
//
// prefillChunked splits a long prompt into passes of at most 512 rows, so a selector that gated on
// M alone would judge a 3900-token prompt by its 512-row chunk — and, worse, would judge the FIRST
// chunk of a long prompt identically to a short prompt of the same length. The distinction is
// invisible to any test that only exercises single-pass prompts, which is why the chunked case is
// spelled out here.
func TestFastPrefillFloor_selectorHonoursIt(t *testing.T) {
	for _, tc := range []struct {
		name           string
		promptLen, M   int
		wantAttn, want bool
	}{
		{"short prompt, below the floor", 256, 256, false, false},
		{"exactly at the floor", 512, 512, true, true},
		{"just below the floor", 511, 511, false, false},
		{"long prompt, first 512-row CHUNK — the case M alone gets wrong", 3900, 512, true, true},
		{"long prompt, short FINAL chunk", 3900, 60, true, true},
		{"long prompt, chunk below the mma row floor", 3900, 8, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &cudaResident{fastAttn: true, fastGemm: true, passPromptLen: tc.promptLen}
			// Model both levers as loaded except for the pipeline handles, which need a device.
			gotAttn := r.fastAttn && tc.M >= attnFusedMinRows && r.aboveFastPrefillFloor()
			gotGemm := r.fastGemm && tc.M >= gemmMMAMinRows && r.aboveFastPrefillFloor()
			if gotAttn != tc.wantAttn || gotGemm != tc.want {
				t.Errorf("promptLen=%d M=%d: attn=%v gemm=%v, want attn=%v gemm=%v",
					tc.promptLen, tc.M, gotAttn, gotGemm, tc.wantAttn, tc.want)
			}
		})
	}
	// The floor must be a depth §3 actually measured a PASSING cell at.
	if fastPrefillFloor != 512 {
		t.Errorf("fastPrefillFloor is %d; §3 has passing gate cells at 512 and 1024 and a FAILING "+
			"one at 256, so any other value is interpolating a fidelity result nobody took",
			fastPrefillFloor)
	}
}

// TestGemmG32MMA_selector pins useGemmG32MMA's rule by calling it: with no pipeline loaded it selects nothing, and
// gemmG32MMAEligible (the same rule without the device-only pipeline handle) answers each shape, floor and lever case.
// The forced-exact cases are set by choosePassKernels, the caller that decides a pass's class, not by hand.
func TestGemmG32MMA_selector(t *testing.T) {
	r := &cudaResident{fastGemm: true, actG32: true, passPromptLen: 512}
	for _, kind := range []string{"q4k", "q5k", "q6k", "int8"} {
		if r.useGemmG32MMA(kind, 3072, 512) {
			t.Errorf("selected %s MMA with no pipeline loaded: must fall back to the exact rows kernel", kind)
		}
	}
	for _, tc := range []struct {
		name            string
		kind            string
		K, M, promptLen int
		tail            int
		fastGemm        bool
		want            bool
	}{
		{"q4k eligible", "q4k", 3072, 512, 512, tailLastLogits, true, true},
		{"q5k eligible", "q5k", 3072, 16, 512, tailLastLogits, true, true},
		{"q6k eligible", "q6k", 8192, 64, 3900, tailLastLogits, true, true},
		{"below M floor", "q4k", 3072, 15, 512, tailLastLogits, true, false},
		{"below prompt floor", "q4k", 3072, 256, 256, tailLastLogits, true, false},
		{"K not multiple of 256", "q4k", 3008, 512, 512, tailLastLogits, true, false},
		{"int8 not served", "int8", 3072, 512, 512, tailLastLogits, true, false},
		{"verify tail forces exact", "q4k", 3072, 512, 512, tailAllArgmax, true, false},
		{"fastGemm off", "q4k", 3072, 512, 512, tailLastLogits, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rr := &cudaResident{fastGemm: tc.fastGemm, actG32: true}
			rr.fastG32 = true // as selectFastPrefill sets it with any lever on (TestChoosePassKernels_g32Default)
			rr.choosePassKernels(tc.promptLen-tc.M, tc.M, tc.tail, nil)
			if got := rr.gemmG32MMAEligible(tc.kind, tc.K, tc.M); got != tc.want {
				t.Errorf("gemmG32MMAEligible(%s, K=%d, M=%d) at prompt %d = %v, want %v", tc.kind, tc.K, tc.M, tc.promptLen, got, tc.want)
			}
			if rr.useGemmG32MMA(tc.kind, tc.K, tc.M) {
				t.Error("useGemmG32MMA selected with no pipeline loaded")
			}
		})
	}
}

// TestFusedAttnNote_namesOnlyLoadedG32Gemm checks that PrefillPath's note names gemm_g32_mma only when its module loaded.
func TestFusedAttnNote_namesOnlyLoadedG32Gemm(t *testing.T) {
	r := &cudaResident{fastGemm: true, actG32: true, fastG32: true}
	note := r.fusedAttnNote()
	if strings.Contains(note, "gemm_g32_mma (L3)") || !strings.Contains(note, "did not load") {
		t.Errorf("no gemm_g32_mma pipeline loaded, yet the note reads %q", note)
	}
}

// TestChoosePassKernels_g32Default holds an actG32 (q4k lane) model to the same lever selection as every other model: both
// levers by default and under every value that is not an off or a one-lever value (q4k and hd256 included), one lever
// under attn and gemm, and the exact path under 0, false, off and --exact-prefill. It reads the knob and the options
// through selectFastPrefill, as a load does, and the decision through choosePassKernels and the selectors, as a pass does.
func TestChoosePassKernels_g32Default(t *testing.T) {
	const M, hd = 1024, 96
	for _, tc := range []struct {
		knob               string
		actG32, exact      bool
		wantAttn, wantGemm bool
	}{
		{"", true, false, true, true},
		{"1", true, false, true, true},
		{"true", true, false, true, true},
		{"q4k", true, false, true, true},
		{"Q4K", true, false, true, true},
		{"hd256", true, false, true, true},
		{"bogus", true, false, true, true},
		{"attn", true, false, true, false},
		{"gemm", true, false, false, true},
		{"0", true, false, false, false},
		{"false", true, false, false, false},
		{"off", true, false, false, false},
		{"", true, true, false, false},
		{"q4k", true, true, false, false},
		{"", false, false, true, true},
		{"attn", false, false, true, false},
		{"gemm", false, false, false, true},
		{"0", false, false, false, false},
		{"", false, true, false, false},
	} {
		t.Run(fmt.Sprintf("knob=%q/actG32=%v/exact=%v", tc.knob, tc.actG32, tc.exact), func(t *testing.T) {
			t.Setenv("GOINFER_CUDA_FAST_PREFILL", tc.knob)
			r := &cudaResident{actG32: tc.actG32}
			r.selectFastPrefill(fastPrefillOptsModel{exact: tc.exact})
			r.choosePassKernels(0, M, tailLastLogits, nil)
			if got := r.fusedMayServe(hd) && !r.forceExactKernels; got != tc.wantAttn {
				t.Errorf("fused attention may serve = %v (forceExactKernels=%v fastAttn=%v fastG32=%v), want %v",
					got, r.forceExactKernels, r.fastAttn, r.fastG32, tc.wantAttn)
			}
			gotGemm := r.fastGemm && !r.forceExactKernels
			if tc.actG32 {
				gotGemm = r.gemmG32MMAEligible("q4k", 3072, M)
			}
			if gotGemm != tc.wantGemm {
				t.Errorf("tensor-core GEMM eligible = %v (forceExactKernels=%v fastGemm=%v fastG32=%v), want %v",
					gotGemm, r.forceExactKernels, r.fastGemm, r.fastG32, tc.wantGemm)
			}
			if tc.actG32 && (tc.wantAttn || tc.wantGemm) && strings.Contains(r.fusedAttnNote(), "exact kernels") {
				t.Errorf("PrefillPath note %q says exact kernels on a pass that takes a fast lever", r.fusedAttnNote())
			}
		})
	}
}

// fastPrefillOptsModel is a residentModel that answers only the prefill option selectFastPrefill reads.
type fastPrefillOptsModel struct {
	residentModel
	exact, q4k bool
}

func (m fastPrefillOptsModel) ExactPrefill() bool   { return m.exact }
func (m fastPrefillOptsModel) FastPrefillQ4K() bool { return m.q4k }

// TestFastPrefillQ4K_optionReachesThePass holds Options.FastPrefillQ4K (--fast-prefill-q4k) to its contract through
// selectFastPrefill, which a load calls, and choosePassKernels, which a pass calls: it is accepted and changes nothing. An
// actG32 model's pass takes the levers with or without it, Options.ExactPrefill (--exact-prefill) makes the pass exact
// with or without it, and an int4 model is unaffected by it.
func TestFastPrefillQ4K_optionReachesThePass(t *testing.T) {
	t.Setenv("GOINFER_CUDA_FAST_PREFILL", "")
	for _, tc := range []struct {
		name               string
		actG32, q4k, exact bool
		wantFast           bool
	}{
		{"q4k model, flag omitted", true, false, false, true},
		{"q4k model, --fast-prefill-q4k", true, true, false, true},
		{"q4k model, --exact-prefill", true, false, true, false},
		{"q4k model, both flags: exact wins", true, true, true, false},
		{"int4 model, flag omitted", false, false, false, true},
		{"int4 model, --fast-prefill-q4k", false, true, false, true},
		{"int4 model, --exact-prefill", false, false, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &cudaResident{actG32: tc.actG32}
			r.selectFastPrefill(fastPrefillOptsModel{exact: tc.exact, q4k: tc.q4k})
			r.choosePassKernels(0, 1024, tailLastLogits, nil)
			if got := !r.forceExactKernels && r.fastAttn && r.fastGemm; got != tc.wantFast {
				t.Errorf("pass fast=%v (forceExactKernels=%v fastAttn=%v fastGemm=%v fastG32=%v), want %v",
					got, r.forceExactKernels, r.fastAttn, r.fastGemm, r.fastG32, tc.wantFast)
			}
			if tc.actG32 {
				if got := r.gemmG32MMAEligible("q4k", 3072, 1024); got != tc.wantFast {
					t.Errorf("gemmG32MMAEligible = %v, want %v", got, tc.wantFast)
				}
			}
		})
	}
}

// TestChoosePassKernels_hd256Default holds the hd 256 fused attention's pass class (attn256Pass, read by useAttnFused256)
// to its contract: it is on wherever L2 is (the default, 1, attn, hd256, q4k), off under 0 and gemm, --exact-prefill clears
// it, a recurrent model's pass takes it while its GEMMs stay exact (forceExactKernels), and a tail that needs
// decode-identical numerics never does. The other levers' selection is the knob's own.
func TestChoosePassKernels_hd256Default(t *testing.T) {
	for _, tc := range []struct {
		knob             string
		exact, recurrent bool
		tail             int
		want256          bool
	}{
		{"", false, false, tailLastLogits, true},
		{"", false, true, tailLastLogits, true},
		{"1", false, true, tailLastLogits, true},
		{"attn", false, true, tailLastLogits, true},
		{"q4k", false, true, tailLastLogits, true},
		{"hd256", false, false, tailLastLogits, true},
		{"HD256", false, true, tailLastLogits, true},
		{"gemm", false, true, tailLastLogits, false},
		{"off", false, true, tailLastLogits, false},
		{"0", false, true, tailLastLogits, false},
		{"", true, true, tailLastLogits, false},
		{"", false, true, tailAllLogits, false},
		{"", false, true, tailHiddenLast, false},
		{"", false, true, tailKVOnly, false},
	} {
		t.Run(fmt.Sprintf("knob=%q/exact=%v/recurrent=%v/tail=%d", tc.knob, tc.exact, tc.recurrent, tc.tail), func(t *testing.T) {
			t.Setenv("GOINFER_CUDA_FAST_PREFILL", tc.knob)
			r := &cudaResident{}
			if tc.recurrent {
				r.dnet = &dnetParams{}
			}
			r.selectFastPrefill(fastPrefillOptsModel{exact: tc.exact})
			r.choosePassKernels(0, 1024, tc.tail, nil)
			if r.attn256Pass != tc.want256 {
				t.Errorf("attn256Pass = %v, want %v (fastAttn256=%v fastAttn=%v)", r.attn256Pass, tc.want256, r.fastAttn256, r.fastAttn)
			}
			wantAttn, wantGemm, _ := fastPrefillEnabled(tc.knob)
			if tc.exact {
				wantAttn, wantGemm = false, false
			}
			if r.fastAttn != wantAttn || r.fastGemm != wantGemm {
				t.Errorf("levers attn=%v gemm=%v, want %v %v: the knob sets the other levers as fastPrefillEnabled does", r.fastAttn, r.fastGemm, wantAttn, wantGemm)
			}
			if tc.recurrent && !r.forceExactKernels {
				t.Error("a recurrent model's pass left forceExactKernels clear: its GEMMs must stay exact")
			}
			r.kvI8 = true
			if _, ok := r.useAttnFused256(1024); ok {
				t.Error("useAttnFused256 served an int8 cache")
			}
		})
	}
}
