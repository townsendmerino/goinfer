//go:build darwin && goinfer_testhooks

package metal

import (
	"bytes"
	"context"
	"errors"
	"math"
	"path/filepath"
	"slices"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
)

// KV8a's Metal gates M1, M2(a) and M4(a) (docs/measurements/kv8a-metal-2026-10/README.md), on qwen3next-tiny (Gated-DeltaNet) and
// nemotron-tiny (Mamba-2).

var kv8aFixtures = []string{"qwen3next-tiny", "nemotron-tiny"}

func kv8aLoad(t *testing.T, fixture string) (*decoder.Model, *metalResident) {
	t.Helper()
	m, err := decoder.Load(filepath.Join("../../testdata", fixture), decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatalf("load %s: %v", fixture, err)
	}
	t.Cleanup(func() { m.Close() })
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("%s not Metal-resident: %s", fixture, m.ResidentDecline())
	}
	if a.RecurrentCheckpointBytes() == 0 {
		t.Fatalf("%s kept no recurrent checkpoint: %s", fixture, a.r.ckptDeclined)
	}
	return m, a
}

func kv8aIDs(seed, n, vocab int) []int {
	o := make([]int, n)
	for i := range o {
		o[i] = (i*131 + seed*977 + (i/7)*13 + 5) % (vocab - 1)
	}
	return o
}

// kv8aPrefill prefills ids from start as the decoder does: one PrefillLast, or a forward per token where the resident declines it
// (Mamba-2 has no Metal prefill kernel). It returns the last row's logits.
func kv8aPrefill(t *testing.T, m *decoder.Model, a *metalResident, ids []int, start int) []float32 {
	t.Helper()
	rows := make([][]float32, len(ids))
	for i, x := range ids {
		rows[i] = m.EmbedResidentForTest(x)
	}
	if lg, err := a.PrefillLast(context.Background(), rows, start); err == nil {
		return lg
	}
	var lg []float32
	var err error
	for i, r := range rows {
		if lg, err = a.Forward(r, start+i); err != nil {
			t.Fatal(err)
		}
	}
	return lg
}

// kv8aRec reads every recurrent buffer the checkpoint covers, in its order (conv window, then state, per layer), after the work in
// flight.
func kv8aRec(a *metalResident) [][]float32 {
	a.r.stopExec()
	out := make([][]float32, len(a.r.ckptSave))
	for i, c := range a.r.ckptSave {
		out[i] = slices.Clone(c.Src.Floats())
	}
	return out
}

// kv8aCkpt reads the checkpoint copies themselves.
func kv8aCkpt(a *metalResident) [][]float32 {
	a.r.stopExec()
	out := make([][]float32, len(a.r.ckptSave))
	for i, c := range a.r.ckptSave {
		out[i] = slices.Clone(c.Dst.Floats())
	}
	return out
}

// kv8aKV reads the first n positions of every attention layer's own K and V rows as bits (f16 or f32 caches).
func kv8aKV(a *metalResident, n int) [][]float32 {
	a.r.stopExec()
	var out [][]float32
	for l := range a.r.layers {
		L := &a.r.layers[l]
		if L.geom == nil || L.kvShared || a.r.kvI8 {
			continue
		}
		for _, b := range []Buffer{a.r.kc[l], a.r.vc[l]} {
			if a.r.kvF32 {
				out = append(out, slices.Clone(b.Floats()[:n*L.geom.kvDim]))
				continue
			}
			h := b.U16s()[:n*L.geom.kvDim]
			v := make([]float32, len(h))
			for i, x := range h {
				v[i] = math.Float32frombits(uint32(x))
			}
			out = append(out, v)
		}
	}
	return out
}

func kv8aSame(a, b [][]float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if len(a[i]) != len(b[i]) {
			return false
		}
		for j := range a[i] {
			if math.Float32bits(a[i][j]) != math.Float32bits(b[i][j]) {
				return false
			}
		}
	}
	return true
}

// kv8aDecode runs n decode steps from pos on fixed ids: they move the live state and write rows past pos.
func kv8aDecode(t *testing.T, m *decoder.Model, a *metalResident, pos, n, vocab int) {
	t.Helper()
	for i := range n {
		if _, err := a.Forward(m.EmbedResidentForTest((i*29+3)%(vocab-1)), pos+i); err != nil {
			t.Fatalf("decode step at %d: %v", pos+i, err)
		}
	}
}

// statesOnly is the restore without the conv windows (odd entries are the states): the plant.
func statesOnly(a *metalResident) []gpu.DeviceCopy {
	var c []gpu.DeviceCopy
	for i := 1; i < len(a.r.ckptRestore); i += 2 {
		c = append(c, a.r.ckptRestore[i])
	}
	return c
}

// M1: the restored state equals the saved state byte for byte, every recurrent layer, conv windows included; a restore that skips
// the conv windows (the plant) must differ.
func TestKV8aMetal_checkpointBitExact(t *testing.T) {
	requireMetal(t)
	for _, fx := range kv8aFixtures {
		t.Run(fx, func(t *testing.T) {
			m, a := kv8aLoad(t, fx)
			_, _, _, _, _, _, vocab := m.Dims()
			const n = 300
			kv8aPrefill(t, m, a, kv8aIDs(1, n, vocab), 0)
			saved := kv8aRec(a)
			if err := a.SaveRecurrentCheckpoint(); err != nil {
				t.Fatal(err)
			}
			kv8aDecode(t, m, a, n, 8, vocab)
			if kv8aSame(kv8aRec(a), saved) {
				t.Fatal("8 decode steps left the state as saved: the case cannot see a restore")
			}
			if err := a.RestoreRecurrentCheckpoint(); err != nil {
				t.Fatal(err)
			}
			ok := kv8aSame(kv8aRec(a), saved)
			t.Logf("%s: checkpoint %d bytes (%.2f MiB) in %d buffers; restored == saved: %v", fx, a.RecurrentCheckpointBytes(), mib(a.RecurrentCheckpointBytes()), len(a.r.ckptSave), ok)
			if !ok {
				t.Fatal("the restored state differs from the saved one")
			}
			kv8aDecode(t, m, a, n, 8, vocab)
			if err := a.r.copyCheckpoint(statesOnly(a)); err != nil {
				t.Fatal(err)
			}
			if kv8aSame(kv8aRec(a), saved) {
				t.Error("a restore without the conv windows matched the saved state: the comparison cannot see a window")
			}
		})
	}
}

// M2(a): turn 1 prefilled and saved at c, 8 decode steps, then turn 2 (turn 1's prompt, a reply that differs from the decoded one,
// and a new message) restored at c and prefilled from there equals a cold prefill of turn 2: the last row's logits, every recurrent
// buffer, and the attention K/V rows, bit for bit. Both turns under Metal's fast-prefill floor, and both over it; under the 16-row
// floor the reply and the message are 4 tokens each. Plants: a restore without the conv windows, and a prefill from c-1 after the
// restore; both must differ.
func TestKV8aMetal_restoreEqualsColdPrefill(t *testing.T) {
	requireMetal(t)
	sizes := []struct {
		name               string
		n1, reply, message int
	}{{"under the fast floor", 6, 4, 4}, {"over the fast floor", 300, 15, 45}}
	for _, fx := range kv8aFixtures {
		for _, sz := range sizes {
			t.Run(fx+"/"+sz.name, func(t *testing.T) {
				mc, rc := kv8aLoad(t, fx)
				_, _, _, _, _, _, vocab := mc.Dims()
				a := kv8aIDs(1, sz.n1, vocab)
				b := append(append(slices.Clone(a), kv8aIDs(2, sz.reply, vocab)...), kv8aIDs(3, sz.message, vocab)...)
				n1, n2 := len(a), len(b)
				if (n1 < metalFastPrefillFloor) != (n2 < metalFastPrefillFloor) {
					t.Fatalf("turns of %d and %d straddle the fast-prefill floor %d", n1, n2, metalFastPrefillFloor)
				}
				lc := kv8aPrefill(t, mc, rc, b, 0)
				cold := append([][]float32{slices.Clone(lc)}, append(kv8aRec(rc), kv8aKV(rc, n2)...)...)

				warm := func(plant string) [][]float32 {
					m, r := kv8aLoad(t, fx)
					kv8aPrefill(t, m, r, a, 0)
					if err := r.SaveRecurrentCheckpoint(); err != nil {
						t.Fatal(err)
					}
					kv8aDecode(t, m, r, n1, 8, vocab)
					from := n1
					var err error
					switch plant {
					case "no conv window":
						err = r.r.copyCheckpoint(statesOnly(r))
					case "from c-1":
						err, from = r.RestoreRecurrentCheckpoint(), n1-1
					default:
						err = r.RestoreRecurrentCheckpoint()
					}
					if err != nil {
						t.Fatal(err)
					}
					lw := kv8aPrefill(t, m, r, b[from:], from)
					return append([][]float32{slices.Clone(lw)}, append(kv8aRec(r), kv8aKV(r, n2)...)...)
				}
				for _, plant := range []string{"", "no conv window", "from c-1"} {
					same := kv8aSame(warm(plant), cold)
					t.Logf("%s n1=%d n2=%d plant=%q: restore then suffix bit-identical to a cold prefill: %v", fx, n1, n2, plant, same)
					switch {
					case plant == "" && !same:
						t.Errorf("the restored turn 2 differs from a cold prefill of it")
					case plant != "" && same:
						t.Errorf("plant %q matched a cold prefill: the comparison cannot see it", plant)
					}
				}
			})
		}
	}
}

// M4(a), through the caller: after a generation, the checkpoint holds the state a cold prefill of the prompt leaves, not a state
// decode has moved, so the save ran after the prefill and before the first decode step. Plant: the same comparison against the live
// state after the generation (which decode moved) must differ.
func TestKV8aMetal_saveRunsBeforeDecode(t *testing.T) {
	requireMetal(t)
	for _, fx := range kv8aFixtures {
		t.Run(fx, func(t *testing.T) {
			m, a := kv8aLoad(t, fx)
			_, _, _, _, _, _, vocab := m.Dims()
			prompt := kv8aIDs(4, 120, vocab)
			ch, g := m.Generate(context.Background(), prompt, 8, decoder.SamplingParams{Temperature: 0})
			for range ch {
			}
			if err := g.Err(); err != nil {
				t.Fatal(err)
			}
			if !g.CheckpointSaved {
				t.Fatal("the generation saved no checkpoint")
			}
			ckpt, live := kv8aCkpt(a), kv8aRec(a)
			mc, rc := kv8aLoad(t, fx)
			kv8aPrefill(t, mc, rc, prompt, 0)
			cold := kv8aRec(rc)
			t.Logf("%s: checkpoint == cold prefill state: %v; live state after decode == cold: %v", fx, kv8aSame(ckpt, cold), kv8aSame(live, cold))
			if !kv8aSame(ckpt, cold) {
				t.Error("the checkpoint is not the state a cold prefill of the prompt leaves: the save did not run between prefill and decode")
			}
			if kv8aSame(live, cold) {
				t.Error("the live state after 8 decode steps equals the prefill's: the comparison cannot see a late save")
			}
		})
	}
}

// A load the memory guard cannot also fit the checkpoint into keeps none and says why, and the model still loads resident.
func TestKV8aMetal_noRoomKeepsNone(t *testing.T) {
	requireMetal(t)
	saved := ckptFits
	ckptFits = func(residentModel, metalCtxPlan, int64, ckptRoom) (bool, string) { return false, "no room (test)" }
	defer func() { ckptFits = saved }()
	m, err := decoder.Load(filepath.Join("../../testdata/qwen3next-tiny"), decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	if a.RecurrentCheckpointBytes() != 0 || a.r.ckptDeclined == "" || len(a.r.ckptSave) != 0 {
		t.Fatalf("%d bytes kept, declined %q: want none kept and a reason", a.RecurrentCheckpointBytes(), a.r.ckptDeclined)
	}
	if err := a.SaveRecurrentCheckpoint(); err == nil {
		t.Error("a save with no checkpoint kept reported success")
	}
}

func TestResetRecurrentSlot_clearsCheckpoint(t *testing.T) {
	a := &metalResident{
		r: &resident{
			recurrentCkpt: recurrentCkpt{
				ckptBufs: []Buffer{{}},
				ckptSlot: 1,
			},
		},
	}
	if !a.RecurrentCheckpointHeld(1) {
		t.Fatal("precondition: checkpoint should be held for slot 1")
	}
	a.r.resetRecurrentSlot(1)
	if a.RecurrentCheckpointHeld(1) {
		t.Fatalf("resetRecurrentSlot(1) left checkpoint held for slot 1")
	}
}

func TestKVWrite_invalidStandingDoesNotRetireWindow(t *testing.T) {
	prev := kvActivityForTest
	kvActivityForTest = func() (int64, int64) { return 0, 0 }
	defer func() { kvActivityForTest = prev }()

	const blockRows = 64
	tab := make([]uint32, 8)
	tab[0], tab[1] = 1, 2
	g := &kvGroup{
		win:         blockRows,
		kvTabBlocks: 8,
		kvBase:      []int{0},
		kvRefs:      []int32{0, 1, 1, 0},
		kvTabU32:    tab,
	}
	r := &resident{
		kvRefs:   g.kvRefs,
		kvGs:     []*kvGroup{g},
		kvSlotSt: []kvSlotState{{valid: 2 * blockRows}},
	}

	err := r.kvWrite(0, 8*blockRows, 9*blockRows)
	if err == nil {
		t.Fatal("expected error for lo > valid")
	}
	if g.kvBase[0] != 0 {
		t.Errorf("kvBase[0] mutated on refused write: got %d, want 0", g.kvBase[0])
	}
	if tab[0] != 1 || tab[1] != 2 {
		t.Errorf("window blocks retired on refused write: tab[:2]=%v, want [1 2]", tab[:2])
	}
}

func TestForwardBatch_badEmbLenDoesNotAdvanceKV(t *testing.T) {
	prev := kvActivityForTest
	kvActivityForTest = func() (int64, int64) { return 0, 0 }
	defer func() { kvActivityForTest = prev }()

	tab := make([]uint32, 4)
	tab[0] = 1
	g := &kvGroup{
		kvTabBlocks: 4,
		kvBase:      []int{0},
		kvRefs:      []int32{0, 1, 0},
		kvTabU32:    tab,
	}
	r := &resident{
		H:        8,
		kvRefs:   g.kvRefs,
		kvGs:     []*kvGroup{g},
		kvSlotSt: []kvSlotState{{valid: 1}},
	}

	_, err := r.ForwardBatch([][]float32{make([]float32, 4)}, 1)
	if err == nil {
		t.Fatal("expected error for wrong embedding length")
	}
	if r.kvSlotSt[0].valid != 1 {
		t.Errorf("kvSlotSt[0].valid advanced to %d on invalid embedding length, want 1", r.kvSlotSt[0].valid)
	}
}

func TestHiddenLastAndResidualAll_refuseStoppedSlotWithoutPanic(t *testing.T) {
	prev := kvActivityForTest
	kvActivityForTest = func() (int64, int64) { return 0, 0 }
	defer func() { kvActivityForTest = prev }()

	g := &kvGroup{
		kvTabBlocks: 4,
		kvBase:      []int{0},
		kvRefs:      []int32{0, 1},
		kvTabU32:    make([]uint32, 4),
	}
	a := &metalResident{
		hidden: 4,
		r: &resident{
			H:        4,
			ctxCap:   64,
			kvRefs:   g.kvRefs,
			kvGs:     []*kvGroup{g},
			kvSlotSt: []kvSlotState{{valid: 2, stopped: true}},
		},
	}

	embs := [][]float32{make([]float32, 4)}
	if _, err := a.HiddenLast(context.Background(), embs, 2); !errors.Is(err, decoder.ErrKVPoolFull) {
		t.Errorf("HiddenLast on stopped slot: got %v, want ErrKVPoolFull", err)
	}
	if _, err := a.ResidualAll(context.Background(), embs, 2); !errors.Is(err, decoder.ErrKVPoolFull) {
		t.Errorf("ResidualAll on stopped slot: got %v, want ErrKVPoolFull", err)
	}
}

// TestKVSnap_MetalRecurrent verifies that Metal KVSnapshotter and KVSnapshotSpiller carry
// recurrent conv windows and states (Gated-DeltaNet on qwen3next-tiny and Mamba-2 on
// nemotron-tiny), producing bit-identical continuation logits after marshal/unmarshal/restore.
func TestKVSnap_MetalRecurrent(t *testing.T) {
	requireMetal(t)
	for _, fx := range kv8aFixtures {
		t.Run(fx, func(t *testing.T) {
			m, a := kv8aLoad(t, fx)
			defer m.Close()
			if !a.KVSnapshotRecurrent() {
				t.Fatalf("%s: KVSnapshotRecurrent() = false, want true", fx)
			}
			_, _, _, _, _, _, vocab := m.Dims()
			const pre = 128
			runSeq := func(seed, start, n int) []float32 {
				var logits []float32
				for i := range n {
					tok := 2 + (seed*97+(start+i)*31)%(vocab-4)
					var err error
					logits, err = a.Forward(m.EmbedResidentForTest(tok), start+i)
					if err != nil {
						t.Fatal(err)
					}
				}
				return slices.Clone(logits)
			}
			a.Reset()
			runSeq(3, 0, pre)
			snap, err := a.SnapshotKV(0, pre)
			if err != nil {
				t.Fatalf("SnapshotKV: %v", err)
			}
			if !snap.Serves(pre) || snap.Serves(pre-64) {
				t.Fatalf("Serves(%d)=%v Serves(%d)=%v, want true/false for recurrent snapshot", pre, snap.Serves(pre), pre-64, snap.Serves(pre-64))
			}
			if snap.Bytes() != a.KVSnapshotBytes(pre) {
				t.Fatalf("snap bytes=%d, want %d", snap.Bytes(), a.KVSnapshotBytes(pre))
			}
			wantLogits := runSeq(9, pre, 4)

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

			// Clobber KV and recurrent state with a different sequence, then restore.
			a.Reset()
			runSeq(4, 0, pre)
			if err := a.RestoreKV(rebuilt, 0, pre); err != nil {
				t.Fatalf("RestoreKV: %v", err)
			}
			gotLogits := runSeq(9, pre, 4)
			for i := range wantLogits {
				if math.Float32bits(wantLogits[i]) != math.Float32bits(gotLogits[i]) {
					t.Fatalf("%s: logit %d differs after recurrent snapshot restore: got %g want %g", fx, i, gotLogits[i], wantLogits[i])
				}
			}
		})
	}
}

// kv8ShortConvFixtures are the short-conv models the snapshot gates run on: LFM2 (short-conv and full attention) and LFM3 (short-conv,
// full and sliding-window attention, a head-wise output gate).
var kv8ShortConvFixtures = []string{"lfm2-tiny", "../decoder/testdata/lfm3-tiny"}

// kv8ShortConvLoad loads a short-conv fixture with a prefix-snapshot store and the default context: an asked-for context is bounded by
// the fixture's own window, 64 or 128 positions, too short for a snapshot block and a suffix.
func kv8ShortConvLoad(t *testing.T, fixture string) (*decoder.Model, *metalResident) {
	t.Helper()
	m, err := decoder.Load(filepath.Join("../../testdata", fixture), decoder.Options{Backend: "metal", Quant: "int4", KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load %s: %v", fixture, err)
	}
	t.Cleanup(func() { m.Close() })
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("%s not Metal-resident: %s", fixture, m.ResidentDecline())
	}
	if a.r.ctxCap < 2560 {
		t.Fatalf("%s: a %d-position cache, under the 2,560 these gates use", fixture, a.r.ctxCap)
	}
	return m, a
}

// kv8ShortConvLive copies every short-conv layer's live conv window, the bound slot's, after the work in flight.
func kv8ShortConvLive(t *testing.T, a *metalResident) [][]float32 {
	t.Helper()
	a.r.stopExec()
	var out [][]float32
	for l := range a.r.layers {
		if S := a.r.layers[l].sconv; S != nil {
			out = append(out, slices.Clone(S.win.Floats()))
		}
	}
	if len(out) == 0 {
		t.Fatal("compared no short-conv window: the fixture must have short-conv layers")
	}
	return out
}

// kv8ShortConvKV is every attention layer's K and V rows of the bound slot up to n, read through the slot's block table: from row 0,
// or for a sliding-window layer from the first row position n attends to.
func kv8ShortConvKV(t *testing.T, a *metalResident, n int) [][]byte {
	t.Helper()
	r := a.r
	r.stopExec()
	if r.kvI8 {
		t.Fatal("this reader takes float K/V caches")
	}
	var out [][]byte
	for l := range r.layers {
		L := &r.layers[l]
		if L.geom == nil || L.kvShared || r.kvSlotBytes[l] == 0 {
			continue
		}
		g := r.kvGroupOf(l)
		lo := 0
		if g.win > 0 {
			lo = max(0, n-(g.win-1))
		}
		row := L.geom.kvDim * r.kvElemBytes()
		for _, base := range []Buffer{r.kc[l], r.vc[l]} {
			var rows []byte
			block := make([]byte, r.kvNullBytes[l])
			for b := lo / decoder.KVBlockRows; b*decoder.KVBlockRows < n; b++ {
				id := int(*g.kvRow(r.kvSlot, b))
				if id == 0 {
					t.Fatalf("layer %d: slot %d holds no block for row %d", l, r.kvSlot, b*decoder.KVBlockRows)
				}
				if err := gpu.Download(base.At(id*len(block)), block); err != nil {
					t.Fatal(err)
				}
				first, end := max(lo-b*decoder.KVBlockRows, 0), min(n-b*decoder.KVBlockRows, decoder.KVBlockRows)
				rows = append(rows, block[first*row:end*row]...)
			}
			out = append(out, rows)
		}
	}
	if len(out) == 0 {
		t.Fatal("compared no attention K/V rows: the fixture must have attention layers")
	}
	return out
}

func kv8ShortConvSameKV(a, b [][]byte) bool { return slices.EqualFunc(a, b, bytes.Equal) }

// TestKV8ShortConv_snapshotRestoreEqualsColdAndPlantsAreRed: on a short-conv model a snapshot taken between two calls of the prefill,
// restored after another prompt has taken the slot, leaves the logits, every short-conv window and the attention K/V rows bit-identical
// to a cold prefill's. The snapshot's bytes are the store's price, and a restore with the conv windows zeroed, and one that leaves the
// windows as the other prompt left them (a snapshot with no recurrent state), each differ.
func TestKV8ShortConv_snapshotRestoreEqualsColdAndPlantsAreRed(t *testing.T) {
	requireMetal(t)
	for _, fixture := range kv8ShortConvFixtures {
		t.Run(filepath.Base(fixture), func(t *testing.T) {
			const nA, mark, n2, shared = 192, 128, 200, 136
			load := func() (*decoder.Model, *metalResident) {
				m, a := kv8ShortConvLoad(t, fixture)
				if !a.KVSnapshotRecurrent() {
					t.Fatalf("%s: snapshots do not carry the short-conv windows", fixture)
				}
				return m, a
			}
			m0, _ := load()
			_, _, _, _, _, _, vocab := m0.Dims()
			ids := kv8aIDs(1, nA, vocab)
			b := append(slices.Clone(ids[:shared]), kv8aIDs(2, n2-shared, vocab)...)
			other := kv8aIDs(3, 150, vocab)
			type out struct {
				logits []float32
				win    [][]float32
				kv     [][]byte
			}
			read := func(a *metalResident, lg []float32) out {
				logits := slices.Clone(lg)
				return out{logits, kv8ShortConvLive(t, a), kv8ShortConvKV(t, a, n2)}
			}
			same := func(x, y out) bool {
				return kv8aSame([][]float32{x.logits}, [][]float32{y.logits}) && kv8aSame(x.win, y.win) && kv8ShortConvSameKV(x.kv, y.kv)
			}
			cm, ca := load()
			cold := read(ca, kv8aPrefill(t, cm, ca, b, 0))
			for _, plant := range []string{"", "the conv windows zeroed", "no recurrent state"} {
				m, a := load()
				kv8aPrefill(t, m, a, ids[:mark], 0)
				snap, err := a.SnapshotKV(0, mark)
				if err != nil {
					t.Fatalf("SnapshotKV(0, %d): %v", mark, err)
				}
				if want := a.KVSnapshotBytes(mark); snap.Bytes() != want {
					t.Fatalf("the snapshot holds %d bytes, KVSnapshotBytes(%d) prices %d", snap.Bytes(), mark, want)
				}
				live := kv8ShortConvLive(t, a)
				if n := len(a.r.recurrentSlotBufs(0)); n != len(live) {
					t.Fatalf("the snapshot copies %d recurrent buffers, the model has %d short-conv windows", n, len(live))
				}
				winBytes := 0
				for _, w := range live {
					winBytes += 4 * len(w)
				}
				kv8aPrefill(t, m, a, ids[mark:], mark)
				kv8aPrefill(t, m, a, other, 0) // another conversation takes the slot
				if plant == "the conv windows zeroed" {
					data := *snap.(*metalKVSnapshot).data.Load()
					clear(data[len(data)-winBytes:])
				}
				left := kv8ShortConvLive(t, a)
				if err := a.RestoreKV(snap, 0, mark); err != nil {
					t.Fatalf("RestoreKV(%d): %v", mark, err)
				}
				if plant == "no recurrent state" {
					for i, b := range a.r.recurrentSlotBufs(0) {
						copy(b.Floats(), left[i])
					}
				}
				got := read(a, kv8aPrefill(t, m, a, b[mark:], mark))
				snap.Release()
				switch ok := same(cold, got); {
				case plant == "" && !ok:
					t.Errorf("the restore at %d then the suffix differs from a cold prefill (logits, short-conv windows or K/V rows)", mark)
				case plant != "" && ok:
					t.Errorf("plant %q: a restore with %s equals a cold prefill, so the comparison cannot see it", plant, plant)
				}
			}
		})
	}
}

// TestKV8ShortConv_servedSlotsKeepTheirConversations is the served path on a short-conv model: through Generate, two conversations on
// two KV slots, and the first one's next turn reuses its own rows and replies as a cold prefill of that turn does, with every short-conv
// window and K/V row bit-identical. The load keeps no snapshot store, so the reuse is the slot's own.
func TestKV8ShortConv_servedSlotsKeepTheirConversations(t *testing.T) {
	requireMetal(t)
	const n1, reply, message = 192, 8, 12
	gen := func(t *testing.T, m *decoder.Model, prompt []int) ([]int, *decoder.Generation) {
		t.Helper()
		ch, g := m.Generate(context.Background(), prompt, reply, decoder.SamplingParams{})
		var ids []int
		for id := range ch {
			ids = append(ids, id)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("generate: %v", err)
		}
		return ids, g
	}
	for _, fixture := range kv8ShortConvFixtures {
		t.Run(filepath.Base(fixture), func(t *testing.T) {
			load := func() (*decoder.Model, *metalResident) {
				m, err := decoder.Load(filepath.Join("../../testdata", fixture), decoder.Options{Backend: "metal", Quant: "int4", ResidentKVSlots: 2})
				if err != nil {
					t.Fatalf("load %s: %v", fixture, err)
				}
				t.Cleanup(func() { m.Close() })
				a, ok := m.ResidentForwardForTest().(*metalResident)
				if !ok {
					t.Fatalf("%s not Metal-resident: %s", fixture, m.ResidentDecline())
				}
				return m, a
			}
			m, a := load()
			if n := m.ResidentKVSlots(); n != 2 {
				t.Fatalf("%d KV slots on a short-conv model that asked for 2", n)
			}
			_, _, _, _, _, _, vocab := m.Dims()
			first := kv8aIDs(1, n1, vocab)
			out, g := gen(t, m, first)
			if g.PrefillReused != 0 || len(out) != reply {
				t.Fatalf("turn 1 reused %d rows and replied %d tokens, want a cold %d", g.PrefillReused, len(out), reply)
			}
			gen(t, m, kv8aIDs(2, n1, vocab)) // another conversation, on the other slot
			second := append(append(slices.Clone(first), out...), kv8aIDs(3, message, vocab)...)
			got, g := gen(t, m, second)
			if want := n1 + reply; g.PrefillReused != want { // turn 1's prompt and its whole reply
				t.Fatalf("turn 2 reused %d rows, want its own slot's %d", g.PrefillReused, want)
			}
			warmWin, warmKV := kv8ShortConvLive(t, a), kv8ShortConvKV(t, a, len(second))
			cm, ca := load()
			want, cg := gen(t, cm, second)
			if cg.PrefillReused != 0 {
				t.Fatalf("the cold arm reused %d rows", cg.PrefillReused)
			}
			if !slices.Equal(got, want) {
				t.Fatalf("reply on the reused slot %v, cold %v", got, want)
			}
			if !kv8aSame(warmWin, kv8ShortConvLive(t, ca)) {
				t.Error("the short-conv windows after the reused turn differ from a cold prefill's")
			}
			if !kv8ShortConvSameKV(warmKV, kv8ShortConvKV(t, ca, len(second))) {
				t.Error("the attention K/V rows after the reused turn differ from a cold prefill's")
			}
		})
	}
}

// The served path of a recurrent model's prefix snapshots: Generate takes them between the segments of a cold prefill (Metal offers
// marks to these models only), and a later turn restores one and equals a cold prefill of that turn.

// kv8ServedFixtures are the recurrent models: Gated-DeltaNet, Mamba-2 and the two short-conv shapes.
var kv8ServedFixtures = append(slices.Clone(kv8aFixtures), kv8ShortConvFixtures...)

// kv8ServedLoad loads fixture with a prefix-snapshot store and the default context, which holds the prompts past the store's
// 2,048-token floor that these tests use.
func kv8ServedLoad(t *testing.T, fixture string) (*decoder.Model, *metalResident) {
	t.Helper()
	m, err := decoder.Load(filepath.Join("../../testdata", fixture), decoder.Options{Backend: "metal", Quant: "int4", KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load %s: %v", fixture, err)
	}
	t.Cleanup(func() { m.Close() })
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("%s not Metal-resident: %s", fixture, m.ResidentDecline())
	}
	if a.r.ctxCap < 2560 {
		t.Fatalf("%s: a %d-position cache, under the 2,560 these gates use", fixture, a.r.ctxCap)
	}
	return m, a
}

// kv8ServedGen generates eight tokens for prompt under sc.
func kv8ServedGen(t *testing.T, m *decoder.Model, prompt []int, sc decoder.KVScope) ([]int, *decoder.Generation) {
	t.Helper()
	ch, gen := m.Generate(decoder.WithKVScope(context.Background(), sc), prompt, 8, decoder.SamplingParams{})
	var ids []int
	for id := range ch {
		ids = append(ids, id)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("generate: %v", err)
	}
	return ids, gen
}

// kv8ServedState is what a turn leaves: its reply, every live recurrent buffer, and the attention K/V rows of its prompt.
type kv8ServedState struct {
	reply []int
	rec   [][]float32
	kv    [][]byte
}

func kv8ServedRead(t *testing.T, a *metalResident, reply []int, n int) kv8ServedState {
	t.Helper()
	a.r.stopExec()
	var rec [][]float32
	for _, b := range a.r.recurrentSlotBufs(-1) {
		rec = append(rec, slices.Clone(b.Floats()))
	}
	if len(rec) == 0 {
		t.Fatal("compared no recurrent state: the fixture must have recurrent layers")
	}
	return kv8ServedState{reply: reply, rec: rec, kv: kv8ShortConvKV(t, a, n)}
}

func kv8ServedEqual(t *testing.T, what string, got, want kv8ServedState) {
	t.Helper()
	if !slices.Equal(got.reply, want.reply) {
		t.Errorf("%s: reply %v, cold %v", what, got.reply, want.reply)
	}
	if !kv8aSame(got.rec, want.rec) {
		t.Errorf("%s: the recurrent state differs from a cold prefill's", what)
	}
	if !kv8ShortConvSameKV(got.kv, want.kv) {
		t.Errorf("%s: the attention K/V rows differ from a cold prefill's", what)
	}
}

// kv8ServedCold is prompt on a fresh model with no snapshot point asked for, so its prefill is not cut.
func kv8ServedCold(t *testing.T, fixture string, prompt []int) kv8ServedState {
	t.Helper()
	m, a := kv8ServedLoad(t, fixture)
	reply, g := kv8ServedGen(t, m, prompt, decoder.KVScope{})
	if g.PrefillReused != 0 {
		t.Fatalf("the cold arm reused %d rows", g.PrefillReused)
	}
	if st, _ := m.KVSnapshotStats(); len(st.Snapshots) != 0 {
		t.Fatalf("the cold arm took %d snapshots, want an uncut prefill", len(st.Snapshots))
	}
	return kv8ServedRead(t, a, reply, len(prompt))
}

func kv8ServedHeld(m *decoder.Model) []int {
	st, _ := m.KVSnapshotStats()
	var held []int
	for _, s := range st.Snapshots {
		held = append(held, s.Rows)
	}
	slices.Sort(held)
	return held
}

// TestKV8Served_metalRestoreAtKeepEqualsCold: turn 1 leaves a snapshot at Keep, taken between the two segments its prefill was cut
// into, and turn 2, which shares the rows under it, restores it. Both turns equal an uncut cold prefill of the same prompt in reply,
// recurrent state and K/V rows.
func TestKV8Served_metalRestoreAtKeepEqualsCold(t *testing.T) {
	requireMetal(t)
	for _, fixture := range kv8ServedFixtures {
		t.Run(filepath.Base(fixture), func(t *testing.T) {
			m, a := kv8ServedLoad(t, fixture)
			if !m.KeepsRecurrentSnapshots() {
				t.Fatalf("%s: snapshots do not carry the recurrent state", fixture)
			}
			_, _, _, _, _, _, vocab := m.Dims()
			const nA, nB, shared = 2400, 2500, 2397
			keepQ := (nA - 4) / 64 * 64
			first := kv8aIDs(1, nA, vocab)
			second := append(slices.Clone(first[:shared]), kv8aIDs(2, nB-shared, vocab)...)

			reply, g := kv8ServedGen(t, m, first, decoder.KVScope{Keep: nA - 4})
			if g.PrefillReused != 0 {
				t.Fatalf("turn 1 reused %d rows, want a cold prefill", g.PrefillReused)
			}
			if held, want := kv8ServedHeld(m), []int{keepQ}; !slices.Equal(held, want) {
				t.Fatalf("turn 1 left snapshots of %v rows, want %v", held, want)
			}
			kv8ServedEqual(t, "turn 1, cut at Keep", kv8ServedRead(t, a, reply, nA), kv8ServedCold(t, fixture, first))

			reply, g = kv8ServedGen(t, m, second, decoder.KVScope{Keep: nB - 4})
			if g.PrefillReused != keepQ || g.KVSnapRestored != keepQ {
				t.Fatalf("turn 2 reused %d rows, snapshot restored %d: want Keep's %d", g.PrefillReused, g.KVSnapRestored, keepQ)
			}
			kv8ServedEqual(t, "turn 2, restored", kv8ServedRead(t, a, reply, nB), kv8ServedCold(t, fixture, second))
		})
	}
}

// TestKV8Served_metalRestoreAtPreambleAndMessageEqualsCold: one cold prefill takes the preamble's, the last message's and Keep's
// snapshots in turn, and a later request that parts after the preamble, or after the message's start, restores that one and equals a
// cold prefill of its own prompt. The marks are the host's and the same for every recurrent family, so this runs on the two quick
// fixtures; TestKV8Served_metalRestoreAtKeepEqualsCold holds the cut and restore on all four.
func TestKV8Served_metalRestoreAtPreambleAndMessageEqualsCold(t *testing.T) {
	requireMetal(t)
	for _, fixture := range kv8aFixtures {
		t.Run(filepath.Base(fixture), func(t *testing.T) {
			const nA, nB, preamble, msg = 2400, 2500, 700, 1500
			preQ, msgQ, keepQ := preamble/64*64, msg/64*64, (nA-4)/64*64
			for _, c := range []struct {
				name           string
				shared, wantAt int
			}{{"preamble", preamble + 3, preQ}, {"message", msg + 3, msgQ}} {
				t.Run(c.name, func(t *testing.T) {
					m, a := kv8ServedLoad(t, fixture)
					_, _, _, _, _, _, vocab := m.Dims()
					first := kv8aIDs(1, nA, vocab)
					second := append(slices.Clone(first[:c.shared]), kv8aIDs(2, nB-c.shared, vocab)...)
					kv8ServedGen(t, m, first, decoder.KVScope{Keep: nA - 4, MsgBoundary: msg, Boundary: preamble})
					if held, want := kv8ServedHeld(m), []int{preQ, msgQ, keepQ}; !slices.Equal(held, want) {
						t.Fatalf("turn 1 left snapshots of %v rows, want %v", held, want)
					}
					reply, g := kv8ServedGen(t, m, second, decoder.KVScope{Keep: nB - 4, MsgBoundary: 1700, Boundary: preamble})
					if g.PrefillReused != c.wantAt || g.KVSnapRestored != c.wantAt {
						t.Fatalf("turn 2 reused %d rows, snapshot restored %d: want %d", g.PrefillReused, g.KVSnapRestored, c.wantAt)
					}
					kv8ServedEqual(t, "turn 2, restored", kv8ServedRead(t, a, reply, nB), kv8ServedCold(t, fixture, second))
				})
			}
		})
	}
}

// TestKV8Served_metalOffersMarksToRecurrentModelsOnly: a model with no recurrent state keeps its prefill uncut, so its snapshot
// stays the one taken at the prompt's end.
func TestKV8Served_metalOffersMarksToRecurrentModelsOnly(t *testing.T) {
	requireMetal(t)
	m, a := kv8ServedLoad(t, "llama-tiny")
	if a.ResidentSubsystems().Prefill.PrefillMarkedAvailable() {
		t.Error("llama-tiny: a resident with no recurrent state offers marked prefill")
	}
	_, _, _, _, _, _, vocab := m.Dims()
	const n = 2400
	kv8ServedGen(t, m, kv8aIDs(1, n, vocab), decoder.KVScope{Boundary: 700, Keep: n - 4})
	if held, want := kv8ServedHeld(m), []int{n / 64 * 64}; !slices.Equal(held, want) {
		t.Fatalf("snapshots of %v rows, want the end-of-prompt one, %v", held, want)
	}
}

// liveMachine makes the live reading what is free before anything is allocated, less drop once this process holds more on the GPU
// than it does now: a machine whose reading falls by the weights a build writes.
func liveMachine(t *testing.T, free, drop int64) {
	t.Helper()
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(d.ReleaseObjects)
	prev, before := metalLiveAvailable, d.CurrentAllocatedSize()
	metalLiveAvailable = func() int64 {
		if d.CurrentAllocatedSize() > before {
			return free - drop
		}
		return free
	}
	t.Cleanup(func() { metalLiveAvailable = prev })
}

func loadRecurrent(t *testing.T, fx string, o decoder.Options) (*metalResident, *decoder.Model) {
	t.Helper()
	o.Backend, o.Quant, o.ResidentContext = "metal", "int4", 4096
	m, err := decoder.Load(filepath.Join("../../testdata", fx), o)
	if err != nil {
		t.Fatal(err)
	}
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	return a, m
}

// TestCkptFits_liveMemoryCountsTheWeightsOnce: a load that fits with its checkpoint what is free, to the byte, keeps the checkpoint,
// though the weights have left the live reading by the time it is judged. With one byte less, or with the memory taken by something
// else during the load, it keeps none. Through decoder.Load, on each recurrent family's fixture.
func TestCkptFits_liveMemoryCountsTheWeightsOnce(t *testing.T) {
	requireMetal(t)
	for _, fx := range kv8aFixtures {
		t.Run(fx, func(t *testing.T) {
			a, m := loadRecurrent(t, fx, decoder.Options{})
			plan, ckpt, weights := a.r.ctxPlan(), metalRecurrentSlotBytes(m), a.r.credit.written
			free := residentNeedBytes(m, plan) + metalRaisedTableBytes(m, plan, 1) + ckpt
			if a.r.kvSlotCount() != 1 || a.r.batch != nil || weights <= 1 || ckpt <= 0 {
				t.Fatalf("VOID: %d slots, step %v, %d bytes of weights, %d of checkpoint", a.r.kvSlotCount(), a.r.batch != nil, weights, ckpt)
			}
			unwritten := residentKVBytes(m, plan)
			m.Close()
			for _, c := range []struct {
				name       string
				free, drop int64
				keeps      bool
			}{
				{"fits to the byte", free, weights, true},
				{"one byte short", free - 1, weights, false},
				{"taken during the load", free, free - (unwritten + ckpt - 1), false},
			} {
				liveMachine(t, c.free, c.drop)
				a, m := loadRecurrent(t, fx, decoder.Options{})
				if kept := a.RecurrentCheckpointBytes() > 0; kept != c.keeps {
					t.Errorf("%s: kept %v (%s)", c.name, kept, a.r.ckptDeclined)
				}
				m.Close()
			}
		})
	}
}

// TestCkptRoom_countsSlotsAndStep: the room a build hands the checkpoint is what was free before it, less the load with every KV slot,
// and it names the batched step's scratch and the KV still to be written.
func TestCkptRoom_countsSlotsAndStep(t *testing.T) {
	requireMetal(t)
	var got ckptRoom
	saved := ckptFits
	ckptFits = func(_ residentModel, _ metalCtxPlan, _ int64, room ckptRoom) (bool, string) {
		got = room
		return true, ""
	}
	defer func() { ckptFits = saved }()
	const free = int64(1 << 30)
	liveMachine(t, free, 1<<20)
	for _, fx := range kv8aFixtures {
		a, m := loadRecurrent(t, fx, decoder.Options{ResidentKVSlots: 2, ResidentMoEStep: true, ResidentRecurrentStep: true})
		plan, slot := a.r.ctxPlan(), metalSlotBytes(m, a.r.ctxPlan())
		want := ckptRoom{before: free - residentNeedBytes(m, plan) - metalRaisedTableBytes(m, plan, 2) - slot,
			step: a.r.stepScratchBytes(), unwritten: residentKVBytes(m, plan) + slot}
		if a.r.kvSlotCount() != 2 || a.r.batch == nil || slot <= 0 {
			t.Fatalf("VOID: %s has %d slots, step %v, %d bytes a slot", fx, a.r.kvSlotCount(), a.r.batch != nil, slot)
		}
		if got != want {
			t.Errorf("%s: the checkpoint is judged on %+v, want %+v", fx, got, want)
		}
		m.Close()
	}
}

// TestCkptRoom_holds: the checkpoint and the step fit the room before the build, and with the unwritten KV the reading now, each to
// the byte; an unknown reading leaves the first alone.
func TestCkptRoom_holds(t *testing.T) {
	const bytes, step, unwritten = 10, 20, 40
	for _, c := range []struct {
		before, live int64
		want         bool
	}{{30, 70, true}, {29, 70, false}, {30, 69, false}, {30, 0, true}, {29, 0, false}, {0, 0, false}, {-1, 1 << 40, false}} {
		if got := (ckptRoom{before: c.before, step: step, unwritten: unwritten}).holds(bytes, c.live); got != c.want {
			t.Errorf("before %d, live %d: %v, want %v", c.before, c.live, got, c.want)
		}
	}
}
