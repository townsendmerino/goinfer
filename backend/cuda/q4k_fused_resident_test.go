//go:build cuda && goinfer_testhooks

package cuda

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// TestQ4K_fusedG32ResidentBitIdentical: on a model the fused per-32 kernels serve (qwen2.5-coder-1.5b,
// H=1536 ≤ fusedG32MaxHidden), q4k resident logits with fused_rms_qkv_g32 / fused_rms_gu_g32 equal the
// unfused per-32 chain's (GOINFER_CUDA_NO_FUSE) EXACTLY over 40 positions, and each load really took the
// path it names. GOINFER_QWEN15_GGUF overrides the default ~/models path; skips without the model.
func TestQ4K_fusedG32ResidentBitIdentical(t *testing.T) {
	path := os.Getenv("GOINFER_QWEN15_GGUF")
	if path == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			t.Skipf("no home directory: %v", err)
		}
		path = filepath.Join(home, "models", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	run := func(noFuse bool) [][]float32 {
		opts := decoder.Options{Backend: "cuda", Quant: "q4k", ResidentContext: 256}
		if noFuse {
			opts.Knobs = &decoder.Knobs{"GOINFER_CUDA_NO_FUSE": "1"}
		}
		m, err := decoder.Load(path, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		rf := m.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("resident did not engage: %s", m.ResidentDecline())
		}
		r := rf.(*cudaResident)
		if r.fuseG32 == noFuse {
			t.Fatalf("noFuse=%v but fuseG32=%v", noFuse, r.fuseG32)
		}
		var out [][]float32
		for p := range 40 {
			lg, err := rf.Forward(m.EmbedResidentForTest(100+37*p%5000), p)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
		}
		return out
	}
	fused, plain := run(false), run(true)
	for p := range fused {
		for i := range fused[p] {
			if math.Float32bits(fused[p][i]) != math.Float32bits(plain[p][i]) {
				t.Fatalf("pos %d logit %d: fused %v, unfused %v — not bit-identical", p, i, fused[p][i], plain[p][i])
			}
		}
	}
	t.Logf("40 positions × %d logits bit-identical, fused vs unfused", len(fused[0]))
}

// TestGGUFPagesDroppedAfterResidentUpload: a direct q4k load of a .gguf on CUDA, whose weights alias the file's mapping,
// leaves that mapping's quantized pages out of the process's resident set once the resident build has uploaded them, keeps
// the mapping valid for the CPU path (its logits re-read the dropped pages), and changes neither the resident's logits nor
// the CPU's against a load that keeps the pages (decoder.SetKeepGGUFPagesForTest). Runs on the synthetic two-layer Q4_K
// llama, and on Qwen2.5-Coder-1.5B Q4_K_M when GOINFER_QWEN15_GGUF or the default local path names it.
func TestGGUFPagesDroppedAfterResidentUpload(t *testing.T) {
	requireCUDADevice(t)
	tiny := filepath.Join(t.TempDir(), "testdata/llama-q4k-tiny.gguf") // a written fixture, in the small heavy group
	if err := os.MkdirAll(filepath.Dir(tiny), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := decoder.WriteLlamaQ4KTinyGGUFForTest(tiny); err != nil {
		t.Fatal(err)
	}
	t.Run("tiny", func(t *testing.T) { checkGGUFPagesDropped(t, tiny, 1, 24) })
	t.Run("qwen15", func(t *testing.T) {
		path := os.Getenv("GOINFER_QWEN15_GGUF")
		if path == "" {
			home, _ := os.UserHomeDir()
			path = filepath.Join(home, "models", "qwen15", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
		}
		if _, err := os.Stat(path); err != nil {
			t.Skipf("no model at %s", path)
		}
		checkGGUFPagesDropped(t, path, 100, 16)
	})
}

func checkGGUFPagesDropped(t *testing.T, path string, firstID, positions int) {
	type arm struct {
		rssKiB     int64
		resident   [][]float32
		cpu        []float32
		decodePath string
	}
	run := func(keep bool) arm {
		opts := decoder.Options{Backend: "cuda", Quant: "q4k", DirectLoad: true, ResidentContext: positions + 8}
		decoder.SetKeepGGUFPagesForTest(&opts, keep)
		m, err := decoder.Load(path, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		rss, ok := probe.MappedFileRSS(path)
		if !ok {
			t.Skip("no /proc/self/smaps")
		}
		a := arm{rssKiB: rss >> 10, decodePath: m.DecodePath()}
		rf := m.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("resident did not engage: %s", m.ResidentDecline())
		}
		for p := range positions {
			lg, err := rf.Forward(m.EmbedResidentForTest((firstID+7*p)%m.Shape().Vocab), p)
			if err != nil {
				t.Fatal(err)
			}
			a.resident = append(a.resident, slices.Clone(lg))
		}
		cache := m.NewCache(positions + 8)
		lg, err := m.ForwardForTest(firstID, cache) // the CPU path reads the weights through the mapping
		if err != nil {
			t.Fatal(err)
		}
		a.cpu = slices.Clone(lg)
		return a
	}
	kept, dropped := run(true), run(false)
	t.Logf("%s: decode path %q; GGUF mapping resident %d KiB kept, %d KiB after the drop", filepath.Base(path), dropped.decodePath, kept.rssKiB, dropped.rssKiB)
	if kept.rssKiB == 0 {
		t.Fatal("a kept load holds none of the file resident: its weights do not alias the mapping, and the test proves nothing")
	}
	if dropped.rssKiB*4 > kept.rssKiB {
		t.Fatalf("GGUF mapping resident %d KiB after the drop, want under a quarter of the %d KiB a kept load holds", dropped.rssKiB, kept.rssKiB)
	}
	same := func(what string, a, b []float32) {
		for i := range a {
			if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
				t.Fatalf("%s logit %d: kept %v, dropped %v — not bit-identical", what, i, a[i], b[i])
			}
		}
	}
	for p := range kept.resident {
		same(fmt.Sprintf("resident pos %d", p), kept.resident[p], dropped.resident[p])
	}
	same("cpu", kept.cpu, dropped.cpu)
	t.Logf("%d resident positions and one CPU forward bit-identical, kept vs dropped", len(kept.resident))
}
