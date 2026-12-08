//go:build darwin

package metal

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
)

// kv2Embs is n deterministic prompt embeddings, distinct per seed.
func kv2Embs(r *resident, n int, seed uint32) [][]float32 {
	out := make([][]float32, n)
	for i := range out {
		seed ^= seed << 13
		seed ^= seed >> 17
		seed ^= seed << 5
		out[i] = mc3Emb(r, int(seed%20000))
	}
	return out
}

// kv2Slot is every byte of slot s's K, V and (int8) scale rows [0, rows), layer by layer, gathered block by block through the
// slot's table, so it reads a sequence's rows whatever blocks hold them.
func kv2Slot(t *testing.T, r *resident, s, rows int) [][]byte {
	t.Helper()
	var out [][]byte
	tab := r.kvTab.U32s()
	gather := func(base Buffer, rowBytes int) []byte {
		block := decoder.KVBlockRows * rowBytes
		h := make([]byte, 0, kvBlocksFor(rows)*block)
		for b := range kvBlocksFor(rows) {
			part := make([]byte, block)
			if err := gpu.Download(base.At(int(tab[s*r.kvTabBlocks+b])*block), part); err != nil {
				t.Fatal(err)
			}
			h = append(h, part...)
		}
		return h[:rows*rowBytes]
	}
	elem := 2
	if r.kvI8 {
		elem = 1
	}
	for l := range r.layers {
		L := &r.layers[l]
		if L.kvShared || L.geom == nil || r.kvSlotBytes[l] == 0 {
			continue
		}
		row := L.geom.kvDim * elem
		out = append(out, gather(r.kc[l], row), gather(r.vc[l], row))
		if r.kvI8 {
			out = append(out, gather(r.ks[l], L.geom.nKV*4), gather(r.vs[l], L.geom.nKV*4))
		}
	}
	return out
}

// kv2RowsEqual reports the first buffer and row where a and b differ inside [lo, hi) (rowBytes per buffer), or -1.
func kv2RowsEqual(a, b [][]byte, rowBytes []int, lo, hi int) (buf, row int) {
	for i := range a {
		rb := rowBytes[i]
		for p := lo; p < hi; p++ {
			if !slices.Equal(a[i][p*rb:(p+1)*rb], b[i][p*rb:(p+1)*rb]) {
				return i, p
			}
		}
	}
	return -1, -1
}

func kv2RowBytes(r *resident) []int {
	elem := 2
	if r.kvI8 {
		elem = 1
	}
	var out []int
	for l := range r.layers {
		L := &r.layers[l]
		if L.kvShared || L.geom == nil || r.kvSlotBytes[l] == 0 {
			continue
		}
		out = append(out, L.geom.kvDim*elem, L.geom.kvDim*elem)
		if r.kvI8 {
			out = append(out, L.geom.nKV*4, L.geom.nKV*4)
		}
	}
	return out
}

// kv2Resident is the MC3 fixture's resident with three KV slots, at f16 KV or int8 KV.
func kv2Resident(t *testing.T, i8 bool) (*metalResident, *resident) {
	t.Helper()
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	o := decoder.Options{Quant: mc3TestQuant, ResidentContext: 2048, ResidentKVSlots: 3}
	if i8 {
		o.KVPrecision = "i8"
	}
	m, err := decoder.Load(mc3FixtureWriter(t, 4096), o)
	if err != nil {
		t.Fatalf("load the MC3 fixture: %v", err)
	}
	r, err := buildResident(m, metalCtxPlan{})
	if err != nil {
		m.Close()
		t.Fatalf("build the resident: %v", err)
	}
	t.Cleanup(func() { r.Close(); m.Close(); debug.FreeOSMemory() })
	if len(r.kvSlotBufs) != 3 || r.kvI8 != i8 {
		t.Skipf("the fixture built %d slots, int8 KV %v; the test needs 3, int8 %v", len(r.kvSlotBufs), r.kvI8, i8)
	}
	return &metalResident{r: r, hidden: r.H}, r
}

// TestKV2_copyKVExact is G2 on Metal (docs/measurements/kv2-2026-10-14.md): after CopyKV(src, dst, start, end) dst's
// rows in the range equal src's byte for byte, its rows below the range and every other slot are unchanged, and its sequence ends where
// src's does, so it holds no row past the range: a copy that ends a longer destination gives its blocks there back (they read as block
// 0, zero). A range past the cache is declined with nothing written. Each slot's rows are read through its table, and the scrambled arm hands blocks
// out reversed and interleaved across slots, so the copy must move a sequence's blocks, not a slot's byte range.
func TestKV2_copyKVExact(t *testing.T) {
	for _, c := range []struct {
		i8, scramble bool
	}{{false, false}, {true, false}, {false, true}, {true, true}} {
		i8 := c.i8
		name := map[bool]string{false: "f16", true: "i8"}[i8] + map[bool]string{false: "", true: "/scrambled"}[c.scramble]
		t.Run(name, func(t *testing.T) {
			kvScrambleForTest = c.scramble
			a, r := kv2Resident(t, i8)
			kvScrambleForTest = false
			const rows = 1024
			for s, n := range []int{1000, 1000, 300} {
				if err := r.useKVSlot(s); err != nil {
					t.Fatal(err)
				}
				embs := kv2Embs(r, n, uint32(100+s))
				if _, err := a.PrefillLast(context.Background(), embs, 0); err != nil {
					// int8 KV has no batched prefill (it writes f16 K/V): fill the slot as decode does
					for p, e := range embs {
						if _, err := a.Forward(e, p); err != nil {
							t.Fatalf("slot %d position %d: %v", s, p, err)
						}
					}
				}
			}
			rb := kv2RowBytes(r)
			for _, tc := range []struct{ src, dst, start, end int }{{0, 1, 0, 64}, {0, 1, 0, 1024}, {1, 2, 256, 1024}} {
				before := [][][]byte{kv2Slot(t, r, 0, rows), kv2Slot(t, r, 1, rows), kv2Slot(t, r, 2, rows)}
				if err := a.CopyKV(tc.src, tc.dst, tc.start, tc.end); err != nil {
					t.Fatalf("CopyKV%v: %v", tc, err)
				}
				after := [][][]byte{kv2Slot(t, r, 0, rows), kv2Slot(t, r, 1, rows), kv2Slot(t, r, 2, rows)}
				if b, p := kv2RowsEqual(after[tc.dst], before[tc.src], rb, tc.start, tc.end); b >= 0 {
					t.Errorf("CopyKV%v: dst buffer %d row %d is not src's", tc, b, p)
				}
				if b, p := kv2RowsEqual(after[tc.dst], before[tc.dst], rb, 0, tc.start); b >= 0 {
					t.Errorf("CopyKV%v: dst buffer %d row %d below the range changed", tc, b, p)
				}
				zero := make([][]byte, len(before[tc.dst]))
				for i := range zero {
					zero[i] = make([]byte, len(before[tc.dst][i]))
				}
				if b, p := kv2RowsEqual(after[tc.dst], zero, rb, tc.end, rows); b >= 0 {
					t.Errorf("CopyKV%v: dst buffer %d row %d above the range is not released (zero)", tc, b, p)
				}
				for s := range 3 {
					if s != tc.dst {
						if b, p := kv2RowsEqual(after[s], before[s], rb, 0, rows); b >= 0 {
							t.Errorf("CopyKV%v: slot %d buffer %d row %d changed", tc, s, b, p)
						}
					}
				}
			}
			// A copy hands dst the source's sequence, no further: slot 0 wrote 1,000 rows, so 1,024 rows of whole blocks reach 1,000.
			if got, past := a.ReusableKVSlot(2, 1000), a.ReusableKVSlot(2, 1001); got != 1000 || past != 0 {
				t.Errorf("after the copies slot 2 answers %d for 1,000 rows and %d for 1,001; want 1000 and 0", got, past)
			}
			before := kv2Slot(t, r, 2, rows)
			err := a.CopyKV(0, 2, 0, 4096)
			if _, ok := errors.AsType[*decoder.KVCopyDecline](err); !ok {
				t.Errorf("a range past the cache: %v, want a KVCopyDecline", err)
			}
			if b, p := kv2RowsEqual(kv2Slot(t, r, 2, rows), before, rb, 0, rows); b >= 0 {
				t.Errorf("a declined copy wrote buffer %d row %d", b, p)
			}
		})
	}
}

// TestKV2_copyThenSuffixEqualsWhole is G0's split arm and G3's device check on Metal: a prompt's first 960 rows copied
// from a slot that prefilled a longer prompt sharing them, then the rest prefilled from 960, gives the KV and the last
// logits of the prompt prefilled whole, bit for bit, both for a 40-row suffix and for a 5-row one (Metal's short
// continuation is exact, PrefillTailExact). The control changes one token before the split and must differ.
// chainSkipLogged keeps TestKVPages_shareByReference's note that the chain did not run to one line.
var chainSkipLogged bool

// TestKVPages_shareByReference is KV5-5's G3b and G1a's second slot on Metal: slot 0 prefills a 640-row preamble and slots 1 and 2
// take it by CopyKV, by reference, so the pool holds it once (its own count, kvBlocksInUse, is the preamble's 10 blocks after the
// copies, against 30 when each slot prefills it).
// Each slot then prefills its own suffix from 640 and decodes. Then slots 0 and 1 rewind into blocks the others still share, by every
// writer in turn (a prefill, the step, ForwardBatch, the verify, UploadKV, the greedy chain across a block edge, a decode), each a copy
// on write. Every logit, and every slot's K/V over its own history read through its table after each write, equals the reference: a
// fresh resident where each slot prefilled the preamble itself, at f16 and int8 KV, on in-order and scrambled tables. With the copy
// on write planted off, a rewind lands in a shared block and another slot's K/V moves.
func TestKVPages_shareByReference(t *testing.T) {
	const pre, suffix = 640, 70
	for _, c := range []struct{ i8, scramble bool }{{false, false}, {true, false}, {false, true}, {true, true}} {
		t.Run(map[bool]string{false: "f16", true: "i8"}[c.i8]+map[bool]string{false: "", true: "/scrambled"}[c.scramble], func(t *testing.T) {
			run := func(share, plant bool) ([][]float32, [][][]byte, int) {
				kvScrambleForTest, kvOwnOffForTest = c.scramble, plant
				defer func() { kvScrambleForTest, kvOwnOffForTest = false, false }()
				a, r := kv2Resident(t, c.i8)
				var out [][]float32
				add := func(l []float32, err error) {
					t.Helper()
					if err != nil {
						t.Fatal(err)
					}
					out = append(out, slices.Clone(l))
				}
				bind := func(s int) {
					t.Helper()
					if err := r.useKVSlot(s); err != nil {
						t.Fatal(err)
					}
				}
				preamble := kv2Embs(r, pre, 7)
				before := r.kvBlocksInUse()
				for s := range 3 {
					bind(s)
					if s == 0 || !share {
						add(a.PrefillLast(context.Background(), preamble, 0))
					} else {
						if err := a.CopyKV(0, s, 0, pre); err != nil {
							t.Fatal(err)
						}
					}
				}
				held := r.kvBlocksInUse() - before
				for s := range 3 {
					bind(s)
					add(a.PrefillLast(context.Background(), kv2Embs(r, suffix, uint32(20+s)), pre))
					add(a.Forward(kv2Embs(r, 1, uint32(30+s))[0], pre+suffix))
				}
				// Rewinds: a write at p ends a sequence at p (a copy on write keeps the rows below it), so each slot that writes again
				// does so further back, and decodes right after its last write. Each write lands in a block the other slots still share.
				// After each, every slot's K/V over its valid history so far (n), gathered through its table, is kept: a write into a
				// block another slot still shares changes that slot's rows whether or not its attention weighs them.
				n := []int{pre + suffix + 1, pre + suffix + 1, pre + suffix + 1}
				var kv [][][]byte
				snap := func(s, to int) {
					n[s] = to
					for q := range 3 {
						kv = append(kv, kv2Slot(t, r, q, n[q]))
					}
				}
				bind(0) // slot 0, the source: a prefill from 600 (block 9), the step at 500 (block 7), ForwardBatch at 400 (block 6)
				add(a.PrefillLast(context.Background(), kv2Embs(r, 50, 41), 600))
				snap(0, 650)
				rows, _, err := r.forwardMulti([]batchSeq{{slot: 0, pos: 500, emb: kv2Embs(r, 1, 61)[0]}})
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, slices.Clone(rows[0]))
				snap(0, 501)
				br, err := r.ForwardBatch(kv2Embs(r, 2, 63), 400)
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, slices.Clone(br[1]))
				snap(0, 402)
				add(a.Forward(kv2Embs(r, 1, 64)[0], 402))
				snap(0, 403)
				bind(1) // slot 1: the verify at 340 (block 5), then an upload pass of rows [0, 281) (blocks 0 to 4)
				vr, err := a.ForwardN(kv2Embs(r, 4, 62), 340)
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, slices.Clone(vr[3]))
				snap(1, 344)
				if err := a.BeginKVUpload(); err != nil {
					t.Fatal(err)
				}
				for l := range r.layers {
					if g := r.layers[l].geom; g != nil && !r.layers[l].kvShared {
						up := make([]float32, 281*g.kvDim)
						for i := range up {
							up[i] = float32(i%7) * 0.25
						}
						if err := a.UploadKV(l, 0, up, up); err != nil {
							t.Fatal(err)
						}
					}
				}
				if err := a.EndKVUpload(false); err != nil {
					t.Fatal(err)
				}
				snap(1, 281)
				add(a.Forward(kv2Embs(r, 1, 65)[0], 281))
				snap(1, 282)
				// slot 2: the greedy chain from 190, where the build has one: it runs past position 192, out of block 2 into block 3,
				// both still shared by all three slots, so it must own a block it has not reached when it opens. Then a decode at 100
				// (block 1, still shared).
				bind(2)
				if why := r.greedyChainWhyNot(); why == "" {
					if err := r.chainStart(5, 190); err != nil {
						t.Fatal(err)
					}
					for range 4 {
						if _, err := r.chainNext(); err != nil {
							t.Fatal(err)
						}
					}
					r.stopChain()
					snap(2, 191) // the chain's first forward wrote position 190; how far it ran past it is not this check's
				} else if !chainSkipLogged {
					chainSkipLogged = true
					t.Logf("no greedy chain on this resident (%s): its write site is not exercised here", why)
				}
				add(a.Forward(kv2Embs(r, 1, 66)[0], 100))
				snap(2, 101)
				return out, kv, held
			}
			differ := func(a, b [][]float32) int {
				n := 0
				for i := range a {
					for j := range a[i] {
						if math.Float32bits(a[i][j]) != math.Float32bits(b[i][j]) {
							n++
						}
					}
				}
				return n
			}
			kvDiffer := func(a, b [][][]byte) int {
				n := 0
				for s := range a {
					for i := range a[s] {
						if !slices.Equal(a[s][i], b[s][i]) {
							n++
						}
					}
				}
				return n
			}
			ref, refKV, refHeld := run(false, false)
			got, gotKV, held := run(true, false)
			if want := pre / decoder.KVBlockRows; held != want || refHeld != 3*want {
				t.Errorf("the preamble takes %d blocks shared (%d unshared); want %d, held once (%d)", held, refHeld, want, 3*want)
			}
			// The reference prefilled the preamble on slots 1 and 2 as well, so its rows are the shared run's minus those two prefills.
			ref = append(ref[:1], ref[3:]...)
			if n := differ(ref, got); n != 0 {
				t.Errorf("%d logits differ between the shared preamble and each slot's own", n)
			}
			if n := kvDiffer(refKV, gotKV); n != 0 {
				t.Errorf("%d per-layer K/V buffers differ, over each slot's own history, between the shared preamble and each slot's own", n)
			}
			// The K/V check is the one a missing copy on write must trip: this fixture's attention is too peaked for every leaked row
			// to move a logit.
			if _, plantedKV, _ := run(true, true); kvDiffer(refKV, plantedKV) == 0 {
				t.Error("with the copy on write off, the rewinds into shared blocks moved no other slot's K/V: the test cannot see a missing copy on write")
			}
		})
	}
}

// TestKVPages_G3bRealPreamble is KV5-5's G3b on a real checkpoint (GOINFER_METAL_MC3=1, the 1.5B by default; tier 1, under the
// exclusive lock): four conversations share a 16,384-token preamble, prefilled once and taken by CopyKV, by reference. The pool holds it
// once (its own count, kvBlocksInUse, stays at the preamble's 256 blocks across the three copies, and each conversation then takes only
// the blocks its own tail writes), and each conversation's 16 greedy tokens after
// its own 64-token suffix equal that conversation run alone on a slot of its own, token for token. Both arms prefill in the same
// 1,024-row passes, so the comparison is of sharing alone.
func TestKVPages_G3bRealPreamble(t *testing.T) {
	const pre, suffix, gen, pass = 16384, 64, 16, 1024
	start := time.Now()
	progress := func(what string) {
		fmt.Fprintf(os.Stderr, "[G3b] %s (elapsed %s)\n", what, time.Since(start).Round(time.Second))
	}
	_, r := mc3LoadCheckpoint(t, 4, pre+suffix+gen+64)
	a := &metalResident{r: r, hidden: r.H}
	prefill := func(embs [][]float32, at int) []float32 {
		t.Helper()
		var l []float32
		for c := 0; c < len(embs); c += pass {
			var err error
			if l, err = a.PrefillLast(context.Background(), embs[c:min(c+pass, len(embs))], at+c); err != nil {
				t.Fatal(err)
			}
		}
		return slices.Clone(l)
	}
	greedy := func(l []float32, at int) []int {
		t.Helper()
		var toks []int
		for i := range gen {
			tok := argmaxF32(l)
			toks = append(toks, tok)
			var err error
			if l, err = a.Forward(mc3Emb(r, tok), at+i); err != nil {
				t.Fatal(err)
			}
		}
		return toks
	}
	bind := func(s int) {
		t.Helper()
		if err := r.useKVSlot(s); err != nil {
			t.Fatal(err)
		}
	}
	preamble := kv2Embs(r, pre, 7)
	suffixes := make([][][]float32, 4)
	for s := range suffixes {
		suffixes[s] = kv2Embs(r, suffix, uint32(100+s))
	}
	// Each conversation alone, on slot 0 (a fresh sequence each time: the prefill starts at position 0).
	alone := make([][]int, 4)
	for s := range 4 {
		bind(0)
		prefill(preamble, 0)
		alone[s] = greedy(prefill(suffixes[s], pre), pre+suffix)
		progress(fmt.Sprintf("conversation %d alone", s))
	}
	// The four together: slot 0 prefills the preamble, slots 1 to 3 take it by reference.
	bind(0)
	prefill(preamble, 0)
	before := r.kvBlocksInUse()
	for s := 1; s < 4; s++ {
		if err := a.CopyKV(0, s, 0, pre); err != nil {
			t.Fatal(err)
		}
	}
	shared := r.kvBlocksInUse()
	progress(fmt.Sprintf("preamble shared: %d blocks in use before the copies, %d after", before, shared))
	for s := range 4 {
		bind(s)
		got := greedy(prefill(suffixes[s], pre), pre+suffix)
		if !slices.Equal(got, alone[s]) {
			t.Errorf("conversation %d: %v with the preamble shared, %v alone", s, got, alone[s])
		}
	}
	tail := kvBlocksFor(pre+suffix+gen) - pre/decoder.KVBlockRows
	if want, end := pre/decoder.KVBlockRows, r.kvBlocksInUse(); before != want || shared != want || end != want+4*tail {
		t.Errorf("blocks in use: %d before the copies, %d after, %d at the end; want %d, %d, %d: the preamble is not held once",
			before, shared, end, want, want, want+4*tail)
	}
	progress("done")
}

func TestKV2_copyThenSuffixEqualsWhole(t *testing.T) {
	a := mc3PrefillResident(t, 2, 2048)
	r := a.r
	if len(r.kvSlotBufs) < 2 {
		t.Skip("needs two slots")
	}
	shared := kv2Embs(r, 990, 7)
	src := append(slices.Clone(shared), kv2Embs(r, 10, 99)...) // a longer prompt that holds the shared rows
	for _, n := range []int{1000, 965} {
		prompt := append(slices.Clone(shared[:960]), kv2Embs(r, n-960, 31)...)
		if err := r.useKVSlot(1); err != nil {
			t.Fatal(err)
		}
		whole, err := a.PrefillLast(context.Background(), prompt, 0)
		if err != nil {
			t.Fatal(err)
		}
		whole = slices.Clone(whole)
		want := kv2Slot(t, r, 1, n)
		if err := r.useKVSlot(0); err != nil {
			t.Fatal(err)
		}
		if _, err := a.PrefillLast(context.Background(), src, 0); err != nil {
			t.Fatal(err)
		}
		if err := a.CopyKV(0, 1, 0, 960); err != nil {
			t.Fatal(err)
		}
		if err := r.useKVSlot(1); err != nil {
			t.Fatal(err)
		}
		got, err := a.PrefillLast(context.Background(), prompt[960:], 960)
		if err != nil {
			t.Fatal(err)
		}
		if b, p := kv2RowsEqual(kv2Slot(t, r, 1, n), want, kv2RowBytes(r), 0, n); b >= 0 {
			t.Errorf("%d tokens: copied + suffix KV differs from whole at buffer %d row %d", n, b, p)
		}
		for i := range whole {
			if math.Float32bits(whole[i]) != math.Float32bits(got[i]) {
				t.Errorf("%d tokens: last logits differ at %d (%g vs %g)", n, i, got[i], whole[i])
				break
			}
		}
	}
	// Control: the source holds a different token at row 500, so the copied rows are not the prompt's, and the result
	// must differ from that row on.
	pert := slices.Clone(src)
	pert[500] = mc3Emb(r, 4321)
	prompt := append(slices.Clone(shared[:960]), kv2Embs(r, 40, 31)...)
	if err := r.useKVSlot(1); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), prompt, 0); err != nil {
		t.Fatal(err)
	}
	want := kv2Slot(t, r, 1, 1000)
	if err := r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), pert, 0); err != nil {
		t.Fatal(err)
	}
	if err := a.CopyKV(0, 1, 0, 960); err != nil {
		t.Fatal(err)
	}
	if err := r.useKVSlot(1); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), prompt[960:], 960); err != nil {
		t.Fatal(err)
	}
	if b, p := kv2RowsEqual(kv2Slot(t, r, 1, 1000), want, kv2RowBytes(r), 0, 1000); b < 0 || p != 500 {
		t.Errorf("control: first difference at buffer %d row %d, want row 500", b, p)
	}
}

// TestKV2_copyCost is G7's in-process copy cost on Metal (reported, not graded): CopyKV of 18,176 rows (a header-off
// Claude Code preamble's whole blocks) between two slots of a real checkpoint, five times, the median printed. The
// checkpoint is GOINFER_METAL_MC3_MODEL (default the 1.5B).
//
//	GOINFER_METAL_MC3=1 go test -run TestKV2_copyCost -v ./metal/
func TestKV2_copyCost(t *testing.T) {
	_, r := mc3LoadCheckpoint(t, 2, 18432)
	if len(r.kvSlotBufs) < 2 {
		t.Skip("one slot")
	}
	a := &metalResident{r: r, hidden: r.H}
	const rows = 18176
	var ms []float64
	for range 5 {
		t0 := time.Now()
		if err := a.CopyKV(0, 1, 0, rows); err != nil {
			t.Fatal(err)
		}
		ms = append(ms, float64(time.Since(t0).Microseconds())/1000)
	}
	slices.Sort(ms)
	var bytes int
	for _, b := range kv2RowBytes(r) {
		bytes += b * rows
	}
	fmt.Fprintf(os.Stderr, "[kv2-g7 metal] CopyKV of %d rows (%.0f MB): median %.2f ms of %v\n", rows, float64(bytes)/1e6, ms[2], ms)
}

// TestKVPages_chainReopensAfterAFailedTake: a greedy chain whose look-ahead finds no block (every take refused, nothing to release) still
// answers the token in flight, and a chain opened again once blocks can be had runs: a failed take ends that opening (each runs its own
// chainLoop), not the resident's chain. The stop gives the look-ahead's block back: it lies past the last token taken.
func TestKVPages_chainReopensAfterAFailedTake(t *testing.T) {
	a, r := kv2Resident(t, false)
	if why := r.greedyChainWhyNot(); why != "" {
		t.Skipf("no greedy chain on this resident: %s", why)
	}
	if err := r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 63, 7), 0); err != nil {
		t.Fatal(err)
	}
	run := func(refuse bool) (id, during int) {
		t.Helper()
		if err := r.chainStart(5, 63); err != nil {
			t.Fatal(err)
		}
		defer r.stopChain()
		kvTakeFailForTest = refuse // the look-ahead at 64 opens block 1
		defer func() { kvTakeFailForTest = false }()
		id, err := r.chainNext()
		if err != nil {
			t.Fatalf("the token in flight at 63 (takes refused: %v): %v", refuse, err)
		}
		return id, r.kvHeld(0)
	}
	first, _ := run(true)
	if held := r.kvHeld(0); held != 1 {
		t.Fatalf("slot 0 holds %d blocks after the refused look-ahead; want 1: the take was not refused, and the test reads nothing", held)
	}
	got, during := run(false)
	if got != first {
		t.Errorf("the chain opened again answers %d at 63, the first opening %d", got, first)
	}
	if during != 2 {
		t.Errorf("slot 0 holds %d blocks while the second opening's look-ahead is in flight; want 2", during)
	}
	if held, st := r.kvHeld(0), &r.kvSlotSt[0]; held != 1 || st.valid != 64 {
		t.Errorf("slot 0 holds %d blocks and %d rows after the chain stopped; want 1 and 64: the look-ahead at 64 is past the last token taken", held, st.valid)
	}
}

// TestKVPages_chainRetriesAFailedLookAhead: a look-ahead that found no block ends that speculation, not the chain: the next token asks for
// the block again, and gets it once one can be had, the token a chain that never failed gives there.
func TestKVPages_chainRetriesAFailedLookAhead(t *testing.T) {
	a, r := kv2Resident(t, false)
	if why := r.greedyChainWhyNot(); why != "" {
		t.Skipf("no greedy chain on this resident: %s", why)
	}
	if err := r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 63, 7), 0); err != nil {
		t.Fatal(err)
	}
	two := func(refuse bool) [2]int {
		t.Helper()
		if err := r.chainStart(5, 63); err != nil {
			t.Fatal(err)
		}
		defer r.stopChain()
		kvTakeFailForTest = refuse // the look-ahead at 64 opens block 1
		var out [2]int
		var err error
		out[0], err = r.chainNext()
		kvTakeFailForTest = false
		if err != nil {
			t.Fatalf("the token at 63 (takes refused: %v): %v", refuse, err)
		}
		if out[1], err = r.chainNext(); err != nil {
			t.Fatalf("the token at 64, a block free again (the look-ahead refused: %v): %v", refuse, err)
		}
		return out
	}
	want := two(false)
	if got := two(true); got != want {
		t.Errorf("after a refused look-ahead the chain answers %v at 63 and 64, a chain that was not refused %v", got, want)
	}
}

// TestKVPages_refusedChainOpenLeavesTheSlot: a chain whose first write finds no block has written nothing, so while it is open and after it
// stops the slot is as it was: its sequence, its table and its blocks' references. The open rewinds into a block another slot shares, so the
// write needs a copy, and every take is refused (the sharing slot is busy, so nothing is released to make room). The same open with a
// block to be had, stopped before a token is taken, ends the slot at its start.
func TestKVPages_refusedChainOpenLeavesTheSlot(t *testing.T) {
	a, r := kv2Resident(t, false)
	if why := r.greedyChainWhyNot(); why != "" {
		t.Skipf("no greedy chain on this resident: %s", why)
	}
	if err := r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 128, 7), 0); err != nil {
		t.Fatal(err)
	}
	if err := r.useKVSlot(1); err != nil {
		t.Fatal(err)
	}
	if err := a.CopyKV(0, 1, 0, 128); err != nil {
		t.Fatal(err)
	}
	for _, s := range []int{0, 1} {
		a.SetKVSlotBusy(s, true)
		defer a.SetKVSlotBusy(s, false)
	}
	tab := [2]uint32{*r.kvRow(1, 0), *r.kvRow(1, 1)}
	refs, used := [2]int32{r.kvRefs[tab[0]], r.kvRefs[tab[1]]}, r.kvBlocksInUse()
	if tab[0] == 0 || tab[1] == 0 || refs != [2]int32{2, 2} {
		t.Fatalf("slot 1's table %v with references %v after the copy; want two blocks shared with slot 0", tab, refs)
	}
	kvTakeFailForTest = true
	defer func() { kvTakeFailForTest = false }()
	if err := r.chainStart(5, 60); err != nil {
		t.Fatal(err)
	}
	_, err := r.chainNext()
	if !errors.Is(err, decoder.ErrKVPoolFull) {
		r.stopChain()
		t.Fatalf("the token at 60, its block's copy refused: got %v, want ErrKVPoolFull (the test reads nothing)", err)
	}
	if got := r.kvReusable(1, 128); got != 128 {
		t.Errorf("while the refused chain is open ReusableKV(128) on its slot answers %d; want 128, the slot's sequence", got)
	}
	r.stopChain()
	st := &r.kvSlotSt[1]
	if gotTab := [2]uint32{*r.kvRow(1, 0), *r.kvRow(1, 1)}; st.valid != 128 || gotTab != tab {
		t.Errorf("after the refused chain stopped slot 1 holds %d rows in %v; want 128 in %v", st.valid, gotTab, tab)
	}
	if got := [2]int32{r.kvRefs[tab[0]], r.kvRefs[tab[1]]}; got != refs || r.kvBlocksInUse() != used {
		t.Errorf("after the refused chain stopped the blocks' references are %v with %d in use; want %v with %d", got, r.kvBlocksInUse(), refs, used)
	}
	// The same open with blocks to be had writes at 60, so a stop before any token is taken ends the slot at 60: that row is look-ahead.
	kvTakeFailForTest = false
	if err := r.chainStart(5, 60); err != nil {
		t.Fatal(err)
	}
	r.stopChain()
	if st.valid != 60 {
		t.Errorf("a chain opened at 60 and stopped before a token leaves slot 1 with %d rows; want 60", st.valid)
	}
}

// TestKVPages_chainStartsOnce: an open chain's loop refuses a second start, which would begin from the old run's speculation state (a
// refused look-ahead's error, where the slot's sequence ends), and carries on as it was. chainOpen never sends one: it stops the old chain,
// whose stop ends the slot, and opens a fresh loop.
func TestKVPages_chainStartsOnce(t *testing.T) {
	a, r := kv2Resident(t, false)
	if why := r.greedyChainWhyNot(); why != "" {
		t.Skipf("no greedy chain on this resident: %s", why)
	}
	if err := r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 63, 7), 0); err != nil {
		t.Fatal(err)
	}
	if err := r.chainStart(5, 63); err != nil {
		t.Fatal(err)
	}
	defer r.stopChain()
	if _, err := r.chainAsk(chainReq{op: chainOpStart, id: 5, pos: 63}); err == nil {
		t.Error("a second start on the open chain was accepted")
	}
	if _, err := r.chainNext(); err != nil {
		t.Errorf("the token at 63 after the refused second start: %v", err)
	}
}

// TestKVPages_entryEndsTheChainFirst: while a chain is open only the chain touches its slot's KV state. A decode entry point ends it
// before it reads or writes the slot, so it judges the caller's sequence, not the look-ahead's: a forward one past it is refused rather
// than reaching setPos, and one whose block cannot be had leaves no chain open. ReusableKV answers the caller's sequence too.
func TestKVPages_entryEndsTheChainFirst(t *testing.T) {
	a, r := kv2Resident(t, false)
	if why := r.greedyChainWhyNot(); why != "" {
		t.Skipf("no greedy chain on this resident: %s", why)
	}
	if err := r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 63, 7), 0); err != nil {
		t.Fatal(err)
	}
	open := func() {
		t.Helper()
		if err := r.chainStart(5, 63); err != nil {
			t.Fatal(err)
		}
		if _, err := r.chainNext(); err != nil { // the caller's sequence ends at 64; the look-ahead at 64 maps block 1
			t.Fatal(err)
		}
	}
	open()
	if got, past := a.ReusableKV(64), a.ReusableKV(65); got != 64 || past != 0 {
		t.Errorf("with the chain open ReusableKV answers %d for 64 rows and %d for 65; want 64 and 0 (the look-ahead's row is not the caller's)", got, past)
	}
	func() {
		defer func() {
			if p := recover(); p != nil {
				t.Errorf("a forward at 65, one past the caller's sequence, reached setPos and panicked: %v", p)
			}
		}()
		if _, err := a.Forward(kv2Embs(r, 1, 9)[0], 65); err == nil {
			t.Error("a forward at 65, one past the caller's sequence, was accepted")
		}
	}()
	if r.chainReq != nil {
		t.Error("the chain is still open after the refused forward")
	}
	r.stopChain()
	if err := r.chainStart(5, 63); err != nil {
		t.Fatal(err)
	}
	kvTakeFailForTest = true // the look-ahead at 64 finds no block, and neither does the forward at 64
	_, err := r.chainNext()
	if err == nil {
		_, err = a.Forward(kv2Embs(r, 1, 9)[0], 64)
	}
	kvTakeFailForTest = false
	if err == nil {
		t.Error("a forward at 64 with no block to be had was accepted")
	}
	if r.chainReq != nil {
		t.Error("a forward refused for its block left the chain open")
		r.stopChain()
	}
}

// TestKVPages_copyJudgesTheSourceAfterTheChainStops: CopyKV stops an open chain before it reads either slot, so it judges src by the
// sequence the stop leaves. With a turn's look-ahead at 64 in flight, block 1 is mapped until the chain stops and gives it back, so a copy of
// rows [0, 128) declines, and no table entry names the null block.
func TestKVPages_copyJudgesTheSourceAfterTheChainStops(t *testing.T) {
	a, r := kv2Resident(t, false)
	if why := r.greedyChainWhyNot(); why != "" {
		t.Skipf("no greedy chain on this resident: %s", why)
	}
	if err := r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 63, 7), 0); err != nil {
		t.Fatal(err)
	}
	if err := r.chainStart(5, 63); err != nil {
		t.Fatal(err)
	}
	defer r.stopChain()
	if _, err := r.chainNext(); err != nil {
		t.Fatal(err)
	}
	if held := r.kvHeld(0); held != 2 {
		t.Fatalf("slot 0 holds %d blocks with the look-ahead at 64 in flight; want 2, or the test reads nothing", held)
	}
	err := a.CopyKV(0, 1, 0, 128)
	if _, ok := errors.AsType[*decoder.KVCopyDecline](err); !ok {
		t.Errorf("CopyKV of rows [0, 128) with the chain open returned %v; want a decline: once the chain stops slot 0 holds rows to 64", err)
	}
	if r.chainReq != nil {
		t.Error("the chain is still open after CopyKV")
	}
	if n := r.kvRefs[0]; n != 0 {
		t.Errorf("the null block counts %d references; a table entry copied it as a block", n)
	}
}

// TestKVPages_rewindQuiesces: a write that gives blocks back (a rewind past a pipelined forward's block) first stops the executor, whose
// last command buffer may still be in flight writing there; a write that appends does not. Read by the executor's identity: after 70
// pipelined positions, a decode at 70 keeps it, a decode at 10 and a prefill of 40 rows from 10 stop it.
func TestKVPages_rewindQuiesces(t *testing.T) {
	a, r := kv2Resident(t, false)
	if err := r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	embs := kv2Embs(r, 72, 11)
	pipe := func() {
		t.Helper()
		for p := range 70 {
			if err := a.ForwardNoLogits(embs[p], p); err != nil {
				t.Fatal(err)
			}
		}
		if r.execReq == nil {
			t.Fatal("ForwardNoLogits did not run on the executor: the test reads nothing")
		}
	}
	pipe()
	done := r.execDone
	if _, err := a.Forward(embs[70], 70); err != nil {
		t.Fatal(err)
	}
	if r.execDone != done {
		t.Error("a decode that appends stopped the executor")
	}
	pipe()
	done = r.execDone
	if _, err := a.Forward(embs[71], 10); err != nil {
		t.Fatal(err)
	}
	if r.execDone == done {
		t.Error("a decode at 10, after 70 pipelined positions across a block edge, did not stop the executor first")
	}
	pipe()
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 40, 12), 10); err != nil {
		t.Fatal(err)
	}
	if r.execReq != nil {
		t.Error("a prefill of 40 rows from 10, after 70 pipelined positions across a block edge, did not stop the executor first")
	}
}

// TestKVPages_prefillAndUploadStopTheExecutor: a prefill and an upload stop the executor before they write, whatever their range: they
// run beside it, not on it, and a pipelined forward's buffer may still be in flight reading the table or the K/V they change. Slot 0
// takes block 0 from slot 1 by CopyKV and pipelines positions 64 to 69; a prefill from 10 to 70 (a copy on write into block 0, nothing
// past its end) stops it; so does an upload pass after more pipelined positions.
func TestKVPages_prefillAndUploadStopTheExecutor(t *testing.T) {
	a, r := kv2Resident(t, false)
	bind := func(s int) {
		t.Helper()
		if err := r.useKVSlot(s); err != nil {
			t.Fatal(err)
		}
	}
	pipe := func(from, to int) {
		t.Helper()
		embs := kv2Embs(r, to, 11)
		for p := from; p < to; p++ {
			if err := a.ForwardNoLogits(embs[p], p); err != nil {
				t.Fatal(err)
			}
		}
		if r.execReq == nil {
			t.Fatal("ForwardNoLogits did not run on the executor: the test reads nothing")
		}
	}
	bind(1)
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 64, 1), 0); err != nil {
		t.Fatal(err)
	}
	if err := a.CopyKV(1, 0, 0, 64); err != nil {
		t.Fatal(err)
	}
	bind(0)
	pipe(64, 70)
	if _, err := a.PrefillLast(context.Background(), kv2Embs(r, 60, 12), 10); err != nil {
		t.Fatal(err)
	}
	if r.execReq != nil {
		t.Error("a prefill from 10 to 70 into a shared block, after pipelined positions 64 to 69, did not stop the executor first")
	}
	pipe(70, 75)
	if err := a.BeginKVUpload(); err != nil {
		t.Fatal(err)
	}
	for l := range r.layers {
		if g := r.layers[l].geom; g != nil && !r.layers[l].kvShared {
			if err := a.UploadKV(l, 0, make([]float32, 76*g.kvDim), make([]float32, 76*g.kvDim)); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := a.EndKVUpload(false); err != nil {
		t.Fatal(err)
	}
	if r.execReq != nil {
		t.Error("an upload pass of 76 rows, after pipelined positions 70 to 74, did not stop the executor first")
	}
}

func TestKVSnap_MetalRoundTripAndDiskSpill(t *testing.T) {
	// 1. Direct SnapshotKV -> Marshal -> Unmarshal -> RestoreKV bit-identicality (f16 and i8 KV).
	for _, i8 := range []bool{false, true} {
		name := "f16"
		if i8 {
			name = "i8"
		}
		t.Run("direct/"+name, func(t *testing.T) {
			a, r := kv2Resident(t, i8)
			const pre, suf = 128, 12
			preamble := kv2Embs(r, pre, 77)
			suffix := kv2Embs(r, suf, 88)
			other := kv2Embs(r, pre, 99)

			if err := r.useKVSlot(0); err != nil {
				t.Fatal(err)
			}
			if _, err := a.PrefillLast(context.Background(), preamble, 0); err != nil {
				t.Fatal(err)
			}
			wantKV := kv2Slot(t, r, 0, pre)
			wantLogits, err := a.PrefillLast(context.Background(), suffix, pre)
			if err != nil {
				t.Fatal(err)
			}
			wantLogits = slices.Clone(wantLogits)

			snap, err := a.SnapshotKV(0, pre)
			if err != nil {
				t.Fatalf("SnapshotKV: %v", err)
			}
			if snap.Rows() != pre || snap.Bytes() != a.KVSnapshotBytes(pre) {
				t.Fatalf("snap rows=%d bytes=%d, want %d / %d", snap.Rows(), snap.Bytes(), pre, a.KVSnapshotBytes(pre))
			}

			var wire bytes.Buffer
			if err := a.MarshalKVSnapshot(snap, &wire); err != nil {
				t.Fatalf("MarshalKVSnapshot: %v", err)
			}
			snap.Release()

			rebuilt, err := a.UnmarshalKVSnapshot(&wire)
			if err != nil {
				t.Fatalf("UnmarshalKVSnapshot: %v", err)
			}
			defer rebuilt.Release()

			// Overwrite slot 0 with a different prompt so restore must actually repopulate KV.
			if _, err := a.PrefillLast(context.Background(), other, 0); err != nil {
				t.Fatal(err)
			}
			if err := a.RestoreKV(rebuilt, 0, pre); err != nil {
				t.Fatalf("RestoreKV: %v", err)
			}
			if b, p := kv2RowsEqual(kv2Slot(t, r, 0, pre), wantKV, kv2RowBytes(r), 0, pre); b >= 0 {
				t.Fatalf("restored KV differs from original at buffer %d row %d", b, p)
			}
			gotLogits, err := a.PrefillLast(context.Background(), suffix, pre)
			if err != nil {
				t.Fatal(err)
			}
			for i := range wantLogits {
				if math.Float32bits(wantLogits[i]) != math.Float32bits(gotLogits[i]) {
					t.Fatalf("logit %d differs after snapshot restore: got %g want %g", i, gotLogits[i], wantLogits[i])
				}
			}
		})
	}

	// 2. End-to-end decoder.Load with KVHostBytes + KVDiskBytes + KVDiskDir on 1-slot Metal.
	t.Run("e2e/disk_spill_and_promote", func(t *testing.T) {
		const (
			fx        = "../../testdata/llama-attnfa-tiny"
			promptLen = 2112
			prefixLen = 2048
		)
		mkPrompt := func(seed int) []int {
			p := make([]int, promptLen)
			for i := range p {
				p[i] = 10 + (seed*97+i*31)%200
			}
			return p
		}
		promptA := mkPrompt(1)
		promptB := mkPrompt(2)
		promptA2 := append(slices.Clone(promptA[:prefixLen]), mkPrompt(3)[:40]...)

		runGreedy := func(m *decoder.Model, prompt []int, n int) []int {
			t.Helper()
			ch, gen := m.Generate(context.Background(), prompt, n, decoder.SamplingParams{Temperature: 0})
			var toks []int
			for tok := range ch {
				toks = append(toks, tok)
			}
			if err := gen.Err(); err != nil {
				t.Fatalf("generate: %v", err)
			}
			return toks
		}

		// Reference: cold run of promptA2 with snapshots disabled.
		refM, err := decoder.Load(fx, decoder.Options{
			Backend:         "metal",
			Quant:           "int4",
			ResidentContext: 4096,
			ResidentKVSlots: 1,
		})
		if err != nil {
			t.Fatalf("load ref: %v", err)
		}
		defer refM.Close()
		wantToks := runGreedy(refM, promptA2, 4)

		// Measure one snapshot size so KVHostBytes holds 1 snapshot and spills the 2nd.
		probeM, err := decoder.Load(fx, decoder.Options{
			Backend:         "metal",
			Quant:           "int4",
			ResidentContext: 4096,
			ResidentKVSlots: 1,
			KVHostBytes:     1 << 28,
		})
		if err != nil {
			t.Fatalf("load probe: %v", err)
		}
		runGreedy(probeM, promptA, 1)
		probeSt, ok := probeM.KVSnapshotStats()
		probeM.Close()
		if !ok || probeSt.Used <= 0 {
			t.Fatalf("probe snapshot not taken: ok=%v stats=%+v", ok, probeSt)
		}
		oneSnap := probeSt.Used

		// Budget holds one snapshot in RAM and spills older ones to disk.
		m, err := decoder.Load(fx, decoder.Options{
			Backend:         "metal",
			Quant:           "int4",
			ResidentContext: 4096,
			ResidentKVSlots: 1,
			KVHostBytes:     oneSnap + oneSnap/2,
			KVDiskBytes:     64 << 20,
			KVDiskDir:       t.TempDir(),
		})
		if err != nil {
			t.Fatalf("load spill: %v", err)
		}
		defer m.Close()

		runGreedy(m, promptA, 1)
		runGreedy(m, promptB, 1)
		stMid, _ := m.KVSnapshotStats()
		if stMid.Spilled < 1 || stMid.DiskHeld < 1 {
			t.Fatalf("expected promptA snapshot to spill to disk after promptB: stats=%+v", stMid)
		}

		gotToks := runGreedy(m, promptA2, 4)
		stEnd, _ := m.KVSnapshotStats()
		if stEnd.DiskPromoted < 1 || stEnd.Restored < 1 {
			t.Fatalf("expected promptA snapshot to promote from disk and restore: stats=%+v", stEnd)
		}
		if !slices.Equal(gotToks, wantToks) {
			t.Fatalf("tokens after disk-promoted restore = %v, want %v", gotToks, wantToks)
		}
	})

	// 3. Sliding-window model (Gemma 2) with non-zero window base: spill to disk and promote back.
	t.Run("e2e/windowed_gemma2_disk_spill", func(t *testing.T) {
		dir := t.TempDir()
		srcDir := "../../testdata/gemma2-tiny"
		entries, err := os.ReadDir(srcDir)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			b, err := os.ReadFile(filepath.Join(srcDir, e.Name()))
			if err != nil {
				t.Fatal(err)
			}
			if e.Name() == "config.json" {
				var cfg map[string]any
				if err := json.Unmarshal(b, &cfg); err != nil {
					t.Fatal(err)
				}
				cfg["max_position_embeddings"] = 4096
				cfg["sliding_window"] = 512
				b, err = json.Marshal(cfg)
				if err != nil {
					t.Fatal(err)
				}
			}
			if err := os.WriteFile(filepath.Join(dir, e.Name()), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}

		const (
			promptLen = 2112
			prefixLen = 2048
		)
		mkPrompt := func(seed int) []int {
			p := make([]int, promptLen)
			for i := range p {
				p[i] = 10 + (seed*97+i*31)%200
			}
			return p
		}
		promptA := mkPrompt(11)
		promptB := mkPrompt(22)
		promptA2 := append(slices.Clone(promptA[:prefixLen]), mkPrompt(33)[:40]...)

		runGreedy := func(m *decoder.Model, prompt []int, n int) []int {
			t.Helper()
			ch, gen := m.Generate(context.Background(), prompt, n, decoder.SamplingParams{Temperature: 0})
			var toks []int
			for tok := range ch {
				toks = append(toks, tok)
			}
			if err := gen.Err(); err != nil {
				t.Fatalf("generate: %v", err)
			}
			return toks
		}

		refM, err := decoder.Load(dir, decoder.Options{
			Backend:         "metal",
			Quant:           "int4",
			ResidentContext: 4096,
			ResidentKVSlots: 1,
		})
		if err != nil {
			t.Fatalf("load ref: %v", err)
		}
		defer refM.Close()
		wantToks := runGreedy(refM, promptA2, 4)

		probeM, err := decoder.Load(dir, decoder.Options{
			Backend:         "metal",
			Quant:           "int4",
			ResidentContext: 4096,
			ResidentKVSlots: 1,
			KVHostBytes:     1 << 28,
		})
		if err != nil {
			t.Fatalf("load probe: %v", err)
		}
		runGreedy(probeM, promptA, 1)
		probeSt, ok := probeM.KVSnapshotStats()
		probeM.Close()
		if !ok || probeSt.Used <= 0 {
			t.Fatalf("windowed probe snapshot not taken: ok=%v stats=%+v", ok, probeSt)
		}
		oneSnap := probeSt.Used

		m, err := decoder.Load(dir, decoder.Options{
			Backend:         "metal",
			Quant:           "int4",
			ResidentContext: 4096,
			ResidentKVSlots: 1,
			KVHostBytes:     oneSnap + oneSnap/2,
			KVDiskBytes:     64 << 20,
			KVDiskDir:       t.TempDir(),
		})
		if err != nil {
			t.Fatalf("load spill: %v", err)
		}
		defer m.Close()

		runGreedy(m, promptA, 1)
		runGreedy(m, promptB, 1)
		stMid, _ := m.KVSnapshotStats()
		if stMid.Spilled < 1 || stMid.DiskHeld < 1 {
			t.Fatalf("expected windowed snapshot to spill to disk: stats=%+v", stMid)
		}
		gotToks := runGreedy(m, promptA2, 4)
		stEnd, _ := m.KVSnapshotStats()
		if stEnd.DiskPromoted < 1 || stEnd.Restored < 1 {
			t.Fatalf("expected windowed snapshot to promote from disk and restore: stats=%+v", stEnd)
		}
		if !slices.Equal(gotToks, wantToks) {
			t.Fatalf("windowed tokens after disk-promoted restore = %v, want %v", gotToks, wantToks)
		}
	})
}
