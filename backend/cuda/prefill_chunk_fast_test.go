//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestPrefillChunked_fastKernelsOnEveryChunk pins that a prompt longer than one chunk (512 rows) runs the fast kernels on every pass (docs/measurements/prefill-chunk-demotion-2026-09-21.md): every pass but the last runs tailKVOnly, which forceExactKernels (tail != tailLastLogits) must not send to the slow exact GEMM and attention.
// It counts attn_fused / gemm_w4a8_mma launches directly instead of inferring them from timing:
//
//   - PrefillLast over a 1300-row prompt (3 chunks: 512+512+276): the fast attention runs on ALL of them (layers x 3) and the fast GEMM likewise (counts equal those of a single-pass prompt scaled by
//     chunk count is not asserted; what is asserted is that the chunked counts are >= 3x the per-pass layer count and equal the count with the chunk raised to one pass, per layer);
//
//   - HiddenLast (an embedding request, tailHiddenLast: its contract is decode-identical numerics) runs on NEITHER fast kernel in ANY chunk — the protection M-09/M-10/M-11 meant to keep.
//
//     GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' ./cuda/ -run TestPrefillChunked_fastKernelsOnEveryChunk -v
func TestPrefillChunked_fastKernelsOnEveryChunk(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads a 1.5B model)")
	}
	path := modelPath("qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	rf, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok || (rf.bAttnFused128 == (Pipeline{}) && rf.bAttnFused64 == (Pipeline{})) || (rf.bGemmMMA == (Pipeline{}) && rf.bGemmTC64 == (Pipeline{})) {
		t.Skip("resident path declined or the fast prefill kernels are not loaded")
	}
	_, _, _, _, _, _, vocab := m.Dims()
	const M = 1300
	embs := make([][]float32, M)
	var s uint32 = 12345
	for i := range embs {
		s = s*1664525 + 1013904223
		embs[i] = slices.Clone(m.EmbedResidentForTest(int(s>>8) % (vocab - 1)))
	}
	layers := len(rf.layers)

	count := func(chunk string, hidden bool) (attn, gemm int) {
		decoder.SetKnobEnvForTest(t, m, "GOINFER_PREFILL_CHUNK", chunk)
		rf.fastAttnLaunches, rf.fastGemmLaunches = 0, 0
		var e error
		if hidden {
			_, e = rf.HiddenLast(context.Background(), embs, 0)
		} else {
			_, e = rf.PrefillLast(context.Background(), embs, 0)
		}
		if e != nil {
			t.Fatalf("prefill (chunk=%s hidden=%v): %v", chunk, hidden, e)
		}
		return rf.fastAttnLaunches, rf.fastGemmLaunches
	}
	count("4096", false) // warm
	singleAttn, singleGemm := count("4096", false)
	chunkAttn, chunkGemm := count("512", false)
	if singleAttn != layers {
		t.Fatalf("single pass: attn_fused launched %d times, want one per layer (%d) — the fast path is not engaging at all", singleAttn, layers)
	}
	if chunkAttn != 3*layers {
		t.Errorf("CHUNKED prefill (1300 rows = 3 passes): attn_fused launched %d times, want %d (= 3 x %d layers): non-final chunks are still demoted to the exact kernel", chunkAttn, 3*layers, layers)
	}
	if chunkGemm != 3*singleGemm {
		t.Errorf("CHUNKED prefill: gemm_w4a8_mma launched %d times, want %d (3 x the single pass's %d)", chunkGemm, 3*singleGemm, singleGemm)
	}
	// The protection M-09/M-10/M-11 exist for: an embedding (HiddenLast) prefill stays exact in EVERY chunk.
	hAttn, hGemm := count("512", true)
	if hAttn != 0 || hGemm != 0 {
		t.Errorf("HiddenLast (tailHiddenLast) launched fast kernels (attn_fused %d, gemm_w4a8_mma %d): its decode-identical contract requires the exact path in every chunk", hAttn, hGemm)
	}
	t.Logf("layers=%d: single pass attn=%d gemm=%d | 3 chunks attn=%d gemm=%d | HiddenLast 3 chunks attn=%d gemm=%d", layers, singleAttn, singleGemm, chunkAttn, chunkGemm, hAttn, hGemm)
}

// TestGemmTC80_dispatchThroughPrefill reaches gemm_w4a8_tc80 through its caller, a batched prefill, at prompt widths that pick each
// of its four token tiles (16, 32, 48, 64 rows, ragged and several tiles wide), on a model whose K leaves the kernel's k-tile partly
// filled. Each prefill runs twice: with the tiles bound, and with them cleared and gemm_w4a8_mma bound in their place, the fallback
// an older device takes. Both must launch the fast GEMM the same number of times and give the same logits bit for bit, since the two
// kernels compute the same bits: a width sent to a tile whose grid does not cover it, or no fast GEMM at all, would differ. On a
// device that binds the tiles, gemm_w4a8_mma, which they replace, must not be bound beside them. Skipped below sm_80.
func TestGemmTC80_dispatchThroughPrefill(t *testing.T) {
	requireCUDADevice(t)
	path := filepath.Join("../../testdata/llama-tiny")
	if _, err := os.Stat(filepath.Join(path, "config.json")); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	knobs := decoder.Knobs{"GOINFER_CUDA_FAST_PREFILL_FLOOR": "0"}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", Knobs: &knobs})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	rf, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Skipf("not CUDA-resident (%T)", m.ResidentForwardForTest())
	}
	if !rf.computeAtLeast(8, 0) {
		t.Skip("gemm_w4a8_tc80 targets compute_80; this device is older")
	}
	if rf.bGemmTC64 == (Pipeline{}) { // from 8.0 the tiles must bind: a failure is a broken module, not a device that cannot take it
		t.Fatalf("gemm_w4a8_tc80 is not bound on a compute 8.0+ device (fast GEMM %v)", rf.fastGemm)
	}
	if rf.bGemmMMA != (Pipeline{}) {
		t.Error("gemm_w4a8_mma is bound beside gemm_w4a8_tc80, which replaces it")
	}
	mmod, err := rf.dev.CompileLibrary(gemmMMAPTX)
	if err != nil {
		t.Fatal(err)
	}
	mma, err := rf.dev.NewComputePipeline(mmod, "gemm_w4a8_mma")
	if err != nil {
		t.Fatal(err)
	}
	tiles := [4]Pipeline{rf.bGemmTC16, rf.bGemmTC32, rf.bGemmTC48, rf.bGemmTC64}
	setTiles := func(p [4]Pipeline) { rf.bGemmTC16, rf.bGemmTC32, rf.bGemmTC48, rf.bGemmTC64 = p[0], p[1], p[2], p[3] }
	defer func() { setTiles(tiles); rf.bGemmMMA = Pipeline{} }()

	_, _, _, _, _, _, vocab := m.Dims()
	for _, n := range []int{16, 17, 32, 48, 49, 64, 100, 130} {
		embs := make([][]float32, n)
		for i := range embs {
			embs[i] = slices.Clone(m.EmbedResidentForTest((i*31 + 7) % vocab))
		}
		run := func() ([]float32, int) {
			t.Helper()
			rf.fastGemmLaunches = 0
			lg, e := rf.PrefillLast(context.Background(), embs, 0)
			if e != nil {
				t.Fatalf("prefill of %d rows: %v", n, e)
			}
			return slices.Clone(lg), rf.fastGemmLaunches
		}
		setTiles(tiles)
		rf.bGemmMMA = Pipeline{}
		got, nTC := run()
		setTiles([4]Pipeline{})
		rf.bGemmMMA = mma
		want, nMMA := run()
		if nTC == 0 || nTC != nMMA {
			t.Errorf("%d rows: %d fast GEMM launches with the tiles, %d with gemm_w4a8_mma; want the same, and some", n, nTC, nMMA)
		}
		if !slices.Equal(got, want) {
			t.Errorf("%d rows: the logits through gemm_w4a8_tc80's tile differ from gemm_w4a8_mma's", n)
		}
	}
}

// TestExactGemm_passMatchesSequential: an int8 model's prefill pass of gemmMMAMinRows rows or more runs gemm_w8a8_mma and an int4
// model's of gemmW4ExactMinRows or more gemm_w4a8_exact, below the prompt floor, a shorter one does not, and the pass's last logits and
// the decode steps after it (which read the KV it wrote) equal the per-token path's bit for bit.
func TestExactGemm_passMatchesSequential(t *testing.T) {
	for _, tc := range []struct {
		quant   string
		minRows int
	}{{"int8int8", gemmMMAMinRows}, {"int4", gemmW4ExactMinRows}} {
		t.Run(tc.quant, func(t *testing.T) { checkExactGemmPass(t, tc.quant, tc.minRows) })
	}
}

func checkExactGemmPass(t *testing.T, quant string, minRows int) {
	t.Helper()
	m, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	rf, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Skipf("no CUDA resident: %s", m.ResidentDecline())
	}
	_, _, _, _, _, _, vocab := m.Dims()
	emb := func(i int) []float32 { return slices.Clone(m.EmbedResidentForTest((i*37 + 11) % vocab)) }
	for _, n := range []int{minRows - 1, minRows, 65, 100} {
		var arms [2][][]float32
		for arm := range arms {
			rf.Reset()
			var logits []float32
			before := rf.exactGemmLaunches
			if arm == 0 {
				for i := range n {
					if logits, err = rf.Forward(emb(i), i); err != nil {
						t.Fatal(err)
					}
				}
			} else {
				rows := make([][]float32, n)
				for i := range rows {
					rows[i] = emb(i)
				}
				if logits, err = rf.PrefillLast(context.Background(), rows, 0); err != nil {
					t.Fatal(err)
				}
			}
			if ran := rf.exactGemmLaunches > before; ran != (arm == 1 && n >= minRows) {
				t.Errorf("n=%d arm %d: the exact GEMM ran = %v", n, arm, ran)
			}
			arms[arm] = append(arms[arm], slices.Clone(logits))
			for s := range 4 {
				if logits, err = rf.Forward(emb(500+s), n+s); err != nil {
					t.Fatal(err)
				}
				arms[arm] = append(arms[arm], slices.Clone(logits))
			}
		}
		for s := range arms[0] {
			if i := sameBits32(arms[0][s], arms[1][s]); i >= 0 {
				t.Errorf("n=%d step %d: logit %d is %v per token, %v batched", n, s, i, arms[0][s][i], arms[1][s][i])
			}
		}
	}
}
