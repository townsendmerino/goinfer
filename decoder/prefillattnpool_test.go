package decoder

import (
	"context"
	"fmt"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

// G16 gate: prefill attention's head-parallel fan-out must be BIT-IDENTICAL to the serial path it replaces. A1's
// constraint ("Parallelism may only split independent outputs across workers/registers — heads, ...") is the only reason
// the fan-out is allowed: splitting heads across workers cannot change any value, only who computes it. This test makes
// that a fact: same prompt, same cache, pool len 1 vs the budgeted count, compared float-for-float. Exact equality, not a
// tolerance: a tolerance would silently accept the reassociation A1 exists to prevent.
func TestPrefillAttnPoolInvariance(t *testing.T) {
	slowTest(t)
	m, err := loadBenchModel()
	if err != nil {
		t.Skipf("no model (%v); set GOINFER_PREQUANT_GGUF", err)
	}
	for _, K := range []int{64, 512, 1200} {
		if !m.canBatchN(K) {
			t.Skipf("model has no batched prefill at K=%d", K)
		}
		ids := make([]int, K)
		for i := range ids {
			ids[i] = 700 + i%64 // varied ids: a degenerate prompt can hide a reassociation
		}

		// Both attention paths: the float64 one and the float32 fused one a long prompt takes.
		for _, fast := range []bool{false, true} {
			run := func(workers string) []float32 {
				t.Helper()
				setKnob(t, m, knobPrefillWorkers, workers)
				out, err := m.forwardLayersN(context.Background(), ids, m.NewCache(K+8), fast)
				if err != nil {
					t.Fatalf("K=%d workers=%s: %v", K, workers, err)
				}
				return out
			}
			serial := run("1")
			for _, workers := range []string{"6", "16"} {
				parallel := run(workers)
				if len(serial) != len(parallel) {
					t.Fatalf("K=%d: length %d vs %d", K, len(serial), len(parallel))
				}
				diffs, firstAt := 0, -1
				for i := range serial {
					if serial[i] != parallel[i] {
						diffs++
						if firstAt < 0 {
							firstAt = i
						}
					}
				}
				if diffs != 0 {
					t.Errorf("K=%d fast=%v workers=%s: head-parallel prefill is NOT bit-identical — %d/%d floats differ, first at %d (%v vs %v)",
						K, fast, workers, diffs, len(serial), firstAt, serial[firstAt], parallel[firstAt])
				} else {
					t.Logf("K=%d fast=%v: %d floats bit-identical, serial vs %s workers", K, fast, len(serial), workers)
				}
			}
		}
	}
}

// The worker count must stay inside its caps and honor its override. The property pinned is that per-slot growth stays
// bounded: a slot is one row tile wide (attnScoreTileBytes), not K*nKeys floats, which is what lets the pool keep its
// workers on a long prompt. TestAttnRowTileBoundsScratch asserts the tiled size directly.
func TestPrefillAttnWorkerBudget(t *testing.T) {
	os.Unsetenv("GOINFER_PREFILL_ATTN_WORKERS")
	os.Unsetenv("GOINFER_ATTN_ROW_TILE")
	const hd, nH = 128, 12

	for _, K := range []int{64, 512, 1520, 3020, 8192, 32768} {
		got := prefillAttnWorkers(K, K, hd, nH)
		if got < 1 {
			t.Errorf("K=%d: workers = %d, must never be below 1", K, got)
		}
		// The pool hands out (head, row tile) units, so the head count binds only on a sweep of one row tile: a longer one
		// has that many tiles a head for the workers to claim.
		tile := attnRowTile(K, K)
		units := nH * ((K + tile - 1) / tile)
		if limit := cpuengine.PrefillAttnWorkerCap(); got > limit || got > units {
			t.Errorf("K=%d: workers = %d exceeds the worker cap (%d) or the sweep's %d (head, row tile) units", K, got, limit, units)
		}
		perSlot := 4 * (tile*K + 2*K*hd + 2*tile*hd)
		t.Logf("K=%-6d tile=%-5d workers=%d  per-slot %.1f MB, total %.1f MB",
			K, tile, got, float64(perSlot)/(1<<20), float64(perSlot*got)/(1<<20))
	}

	// A head count below the pool size binds before the worker cap does.
	if got := prefillAttnWorkers(512, 512, hd, 2); got != 2 {
		t.Errorf("nH=2: workers = %d, want 2 — the head count must cap the pool", got)
	}
	// The escape hatch restores the exact pre-G16 serial path.
	t.Setenv("GOINFER_PREFILL_ATTN_WORKERS", "1")
	if got := prefillAttnWorkers(64, 64, hd, nH); got != 1 {
		t.Errorf("override to 1: got %d, want 1", got)
	}
}

// G20 gate — query-row tiling must be BIT-IDENTICAL to the untiled path.
//
// Tiling splits independent outputs (each query row's attention is its own
// reduction over keys), which is what A1 permits. The hazard is not the matmuls
// but the POSITION MAPPING: the softmax uses startPos+row, treeRowPos[row] and
// treeMask[row], all indexed by the GLOBAL row, while the buffers are indexed
// within the tile. An off-by-tile there is a silent attention-mask bug that
// produces plausible output — exactly the kind of defect a tolerance-based
// comparison would wave through, so this compares float-for-float.
func TestPrefillAttnRowTileInvariance(t *testing.T) {
	slowTest(t)
	m, err := loadBenchModel()
	if err != nil {
		t.Skipf("no model (%v); set GOINFER_PREQUANT_GGUF", err)
	}
	ctx := deadlineCtx(t)
	prog := newProgress(t, t.Name(), 3*5).Uneven() // 3 context lengths x (untiled + 4 tiles); cost grows with K
	for _, K := range []int{64, 512, 1200} {
		prog.Phase(fmt.Sprintf("K=%d", K))
		if !m.canBatchN(K) {
			t.Skipf("model has no batched prefill at K=%d", K)
		}
		ids := make([]int, K)
		for i := range ids {
			ids[i] = 700 + i%64
		}
		run := func(tile string) []float32 {
			t.Helper()
			setKnob(t, m, knobAttnRowTile, tile)
			setKnob(t, m, knobPrefillWorkers, "1") // isolate tiling from fan-out
			out, err := m.forwardLayersN(ctx, ids, m.NewCache(K+8), false)
			if err != nil {
				t.Fatalf("K=%d tile=%s: %v", K, tile, err)
			}
			return out
		}
		// A tile equal to K is the untiled shape: one pass, exactly as before G20.
		untiled := run(fmt.Sprint(K))
		prog.Step(1)
		for _, tile := range []string{"1", "7", "64", "333"} {
			got := run(tile)
			prog.Step(1)
			if len(got) != len(untiled) {
				t.Fatalf("K=%d tile=%s: length %d vs %d", K, tile, len(got), len(untiled))
			}
			diffs, firstAt := 0, -1
			for i := range untiled {
				if untiled[i] != got[i] {
					diffs++
					if firstAt < 0 {
						firstAt = i
					}
				}
			}
			if diffs != 0 {
				t.Errorf("K=%d tile=%s: NOT bit-identical to untiled — %d/%d floats differ, first at %d (%v vs %v)",
					K, tile, diffs, len(untiled), firstAt, untiled[firstAt], got[firstAt])
			}
		}
		t.Logf("K=%d: tiles 1/7/64/333 all bit-identical to untiled (%d floats)", K, len(untiled))
	}
}

// TestPrefillAttnWorkerBudget_countsFusedScratch pins that prefillAttnWorkers' budget bounds what newHeadWorkerPool
// ACTUALLY allocates. newHeadWorkerPool allocates a fusedScratch (sBlk+tmp+acc+mRun+lRun+vBlk) ALONGSIDE the materialized
// shape (scores/kh/vt/qh/ch) whenever GOINFER_FUSED_ATTENTION is enabled ("both exist while fusion is a flag"), so the real
// per-slot footprint is the materialized shape PLUS fusedScratch; a budget that counts only the materialized shape
// oversubscribes prefillAttnScratchBudget.
func TestPrefillAttnWorkerBudget_countsFusedScratch(t *testing.T) {
	os.Unsetenv("GOINFER_PREFILL_ATTN_WORKERS")
	os.Unsetenv("GOINFER_ATTN_ROW_TILE")
	t.Setenv("GOINFER_FUSED_ATTENTION", "1") // the default; explicit so this test does not depend on it
	// hd=128, K up to 65536: large enough that the BUDGET binds below the worker cap — at
	// smaller shapes (e.g. hd=64, K=8192) the worker cap binds first and the budget fix is never
	// exercised, so a bug here would pass silently.
	const hd, nH = 128, 16

	for _, K := range []int{512, 3020, 8192, 65536} {
		n := prefillAttnWorkers(K, K, hd, nH)
		tile := attnRowTile(K, K)
		// The REAL per-slot footprint newHeadWorkerPool allocates: materialized (scores+kh+vt+qh+ch)
		// plus fusedScratch (sBlk+tmp+acc+mRun+lRun+vBlk) — an independent recomputation of both
		// pieces, not a re-read of prefillAttnWorkers' own formula.
		materialized := 4 * (tile*K + 2*K*hd + 2*tile*hd)
		fused := 4 * (tile*fusedKeyBlock + 2*tile*hd + 2*tile + hd*K)
		real := materialized + fused
		total := real * n
		t.Logf("K=%-6d tile=%-5d workers=%d  real per-slot %.2f MB, total %.2f MB (budget %.0f MB)",
			K, tile, n, float64(real)/(1<<20), float64(total)/(1<<20), float64(prefillAttnScratchBudget)/(1<<20))
		if total > prefillAttnScratchBudget && n > 1 {
			t.Errorf("K=%d: %d workers x %.2f MB real per-slot = %.2f MB, exceeds the %.0f MB budget — "+
				"the budget did not count fusedScratch", K, n, float64(real)/(1<<20), float64(total)/(1<<20),
				float64(prefillAttnScratchBudget)/(1<<20))
		}
	}
}

// TestNewHeadWorkerPool_skipsMaterializedWhenFused pins the elimination of memory allocated and never touched: vt is unused
// when fusion is ACTIVE, and scores is unused whenever fusion is active regardless of useAcc64. A caller that can promise
// fusedOK stays true for the pool's lifetime (wantFused=true) gets NIL vt/scores when fusion is enabled, and the ordinary
// fully-allocated pool otherwise: this proves both the win and that no caller silently loses a buffer it needs (the
// nil-slice-access risk). That the paths it feeds still compute the right answer is gated by
// TestFusedAttention_matchesMaterialized and TestAttendF32Fanout_bitIdentical.
func TestNewHeadWorkerPool_skipsMaterializedWhenFused(t *testing.T) {
	const K, nKeys, hd = 128, 8192, 64

	t.Run("wantFused_true_fusionOn_skips", func(t *testing.T) {
		t.Setenv("GOINFER_FUSED_ATTENTION", "1")
		pool := newHeadWorkerPool(1, K, nKeys, hd, true)
		if pool[0].VT != nil {
			t.Errorf("vt allocated (%d floats) despite wantFused=true and fusion enabled — the elimination did not happen", len(pool[0].VT))
		}
		if pool[0].Scores != nil {
			t.Errorf("scores allocated (%d floats) despite wantFused=true and fusion enabled — the elimination did not happen", len(pool[0].Scores))
		}
		if pool[0].Fused == nil {
			t.Fatal("TAUTOLOGY GUARD: fused scratch is nil with fusion enabled — skipping vt/scores would be a correctness bug here, not a savings, if this ever fired")
		}
		if pool[0].KH == nil {
			t.Error("kh must stay allocated — the fused path still reads it (attn.AttendTileFused's kh argument; only V moves to vBlk)")
		}
	})

	t.Run("wantFused_true_fusionOff_stillAllocates", func(t *testing.T) {
		t.Setenv("GOINFER_FUSED_ATTENTION", "0")
		pool := newHeadWorkerPool(1, K, nKeys, hd, true)
		if len(pool[0].VT) != nKeys*hd {
			t.Errorf("vt = %d floats, want %d — GOINFER_FUSED_ATTENTION=0 must fall back to materialized scratch even though the caller promised wantFused", len(pool[0].VT), nKeys*hd)
		}
		if want := attnRowTile(K, nKeys) * nKeys; len(pool[0].Scores) != want {
			t.Errorf("scores = %d floats, want %d", len(pool[0].Scores), want)
		}
	})

	t.Run("wantFused_false_alwaysAllocates", func(t *testing.T) {
		t.Setenv("GOINFER_FUSED_ATTENTION", "1")
		pool := newHeadWorkerPool(1, K, nKeys, hd, false)
		if len(pool[0].VT) != nKeys*hd {
			t.Errorf("vt = %d floats, want %d — a caller that does not hold the wantFused promise (e.g. mixes useAcc64 states across calls) must always get vt/scores", len(pool[0].VT), nKeys*hd)
		}
		if want := attnRowTile(K, nKeys) * nKeys; len(pool[0].Scores) != want {
			t.Errorf("scores = %d floats, want %d", len(pool[0].Scores), want)
		}
	})
}
