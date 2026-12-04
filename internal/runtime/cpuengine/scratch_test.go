package cpuengine

import (
	"os"
	"runtime"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// The tile must bound scratch rather than track prompt length: that is the whole
// point, and it is what lets the G16 pool keep its workers on a long prompt.
func TestAttnRowTileBoundsScratch(t *testing.T) {
	os.Unsetenv("GOINFER_ATTN_ROW_TILE")
	os.Unsetenv("GOINFER_PREFILL_ATTN_WORKERS")
	const hd, nH = 128, 12
	prevBytes := 0
	for _, K := range []int{512, 1520, 3020, 8192, 32768} {
		tile := AttnRowTile(K, K)
		scoreBytes := 4 * tile * K
		if scoreBytes > AttnScoreTileBytes {
			t.Errorf("K=%d: score tile is %d bytes, over the %d budget", K, scoreBytes, AttnScoreTileBytes)
		}
		w := PrefillAttnWorkers(K, K, hd, nH)
		t.Logf("K=%-6d tile=%-5d scores=%4.1f MB  workers=%d", K, tile, float64(scoreBytes)/(1<<20), w)
		prevBytes = scoreBytes
	}
	_ = prevBytes
	// The case G20 exists for: at 8k the untiled slot was 272 MB and forced the
	// pool to a single worker. Tiled, it must afford the full fan-out.
	if w, want := PrefillAttnWorkers(8192, 8192, hd, nH), min(PrefillAttnWorkerCap(), nH); w < want {
		t.Errorf("K=8192: workers = %d, want %d — tiling was supposed to make long prompts affordable", w, want)
	}
}

// TestDecodeScratch_headWorkerPool_skipsKhVtUnderAcc64: the acc64 kernels (MatmulQKAcc64/MatmulAVAcc64) read keys/vals
// directly with strided addressing, so kh/vt are unused whenever useAcc64 is true, and attention.go's decode path always
// sets acc64 := true, making that the only case headWorkerPool's one caller reaches. Both states are checked directly
// (kh/vt nil under acc64, still allocated under !acc64), so a caller that genuinely needs kh/vt is not left with nothing.
func TestDecodeScratch_headWorkerPool_skipsKhVtUnderAcc64(t *testing.T) {
	arch := &darch.Architecture{HiddenDim: 8, NumHeads: 2, NumKVHeads: 2, HeadDim: 4, IntermediateDim: 8, VocabSize: 8}
	const nH, K, nKeys, hd = 2, 1, 64, 4

	accScr := NewDecodeScratch(arch, nil)
	accPool := accScr.HeadWorkerPool(nH, K, nKeys, hd, false, true)
	if accPool[0].KH != nil {
		t.Errorf("kh allocated (%d floats) under useAcc64=true — the elimination did not happen", len(accPool[0].KH))
	}
	if accPool[0].VT != nil {
		t.Errorf("vt allocated (%d floats) under useAcc64=true — the elimination did not happen", len(accPool[0].VT))
	}
	if len(accPool[0].Scores) != K*nKeys {
		t.Errorf("scores = %d floats, want %d — acc64 still needs it (MatmulQKAcc64 writes into it)", len(accPool[0].Scores), K*nKeys)
	}

	matScr := NewDecodeScratch(arch, nil)
	matPool := matScr.HeadWorkerPool(nH, K, nKeys, hd, false, false)
	if len(matPool[0].KH) != nKeys*hd {
		t.Errorf("kh = %d floats, want %d — the materialized (non-acc64) path needs it", len(matPool[0].KH), nKeys*hd)
	}
	if len(matPool[0].VT) != nKeys*hd {
		t.Errorf("vt = %d floats, want %d — the materialized (non-acc64) path needs it", len(matPool[0].VT), nKeys*hd)
	}
}

// Prefill's head fan-out cap is the architecture's, held between MaxAttnWorkers and GOMAXPROCS, and a pool never exceeds it.
func TestPrefillAttnWorkerCap(t *testing.T) {
	prev := runtime.GOMAXPROCS(0)
	t.Cleanup(func() { runtime.GOMAXPROCS(prev) })
	for _, procs := range []int{1, 8, 64} {
		runtime.GOMAXPROCS(procs)
		want := max(min(procs, prefillAttnWorkersMax), MaxAttnWorkers)
		if got := PrefillAttnWorkerCap(); got != want {
			t.Errorf("GOMAXPROCS %d: cap %d, want %d", procs, got, want)
		}
		if n := len(NewHeadWorkerPool(1000, 8, 8, 4, false)); n != want {
			t.Errorf("GOMAXPROCS %d: a pool of 1,000 has %d slots, want %d", procs, n, want)
		}
	}
}

// Decode's head fan-out follows decodeAttnWorkerCap: one worker per head up to GOMAXPROCS where DecodeAttnOneHeadPerWorker is
// on, MaxAttnWorkers where it is off, and a test override when one is set. The grouped scratch exists only where the grouped
// kernels run.
func TestDecodeScratch_headWorkerPool_decodeCap(t *testing.T) {
	const nH, nKeys, hd = 14, 100, 64
	want := MaxAttnWorkers
	if DecodeAttnOneHeadPerWorker {
		want = min(nH, max(runtime.GOMAXPROCS(0), attnWorkerCap))
	}
	var s DecodeScratch
	pool := s.HeadWorkerPool(nH, 1, nKeys, hd, false, true)
	if len(pool) != want {
		t.Fatalf("HeadWorkerPool(%d heads) = %d slots, want %d (DecodeAttnOneHeadPerWorker=%v, GOMAXPROCS=%d)",
			nH, len(pool), want, DecodeAttnOneHeadPerWorker, runtime.GOMAXPROCS(0))
	}
	for i, p := range pool {
		if (p.GroupScores != nil) != AttnGroupedKernels {
			t.Fatalf("slot %d: GroupScores allocated=%v with AttnGroupedKernels=%v", i, p.GroupScores != nil, AttnGroupedKernels)
		}
	}
	decodeAttnCapOverride.Store(3)
	t.Cleanup(func() { decodeAttnCapOverride.Store(0) })
	if n := len(s.HeadWorkerPool(nH, 1, nKeys, hd, false, true)); n != 3 {
		t.Fatalf("with the override at 3: %d slots", n)
	}
}
