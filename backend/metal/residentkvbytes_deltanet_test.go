//go:build darwin

package metal

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/fit"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// TestResidentKVBytes_excludesDeltaNetLayers gates N-36 (docs/audit-metal-2026-09-12.md): residentKVBytes must not charge every
// layer the model's default kvDim, because Gated-DeltaNet (linear-attention) layers allocate NO KV cache (metal/model.go's
// layer-build loop leaves r.kc[l]/r.vc[l] zero-value for them). testdata/qwen35-tiny is a real 3:1 hybrid (3 linear_attention
// layers, 1 full_attention), a fixture where the bug and the fix give distinctly different answers (4x vs 1x one layer's KV
// bytes).
func TestResidentKVBytes_excludesDeltaNetLayers(t *testing.T) {
	m, err := decoder.Load("../../testdata/qwen35-tiny", decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()

	_, dnetOK := m.BackendView().Qwen35()
	if !dnetOK {
		t.Fatal("test setup: qwen35-tiny did not resolve to a DeltaNet-hybrid model")
	}
	_, nLayers, _, _, _, _, _ := m.Dims()
	var wantAttnLayers, wantLinearLayers int
	for l := range nLayers {
		if m.BackendView().Layer(l).Qwen35Linear() {
			wantLinearLayers++
		} else {
			wantAttnLayers++
		}
	}
	if wantLinearLayers == 0 {
		t.Fatal("test setup: qwen35-tiny has no linear-attention layers — fixture changed, this test no longer discriminates")
	}
	if wantAttnLayers == 0 {
		t.Fatal("test setup: qwen35-tiny has no full-attention layers to charge KV for")
	}
	t.Logf("qwen35-tiny: %d layers, %d linear-attention (no KV), %d full-attention (KV)",
		nLayers, wantLinearLayers, wantAttnLayers)

	ctxCap, err := resolveMetalCtxCap(m, metalCtxPlan{})
	if err != nil {
		t.Fatalf("resolveMetalCtxCap: %v", err)
	}

	// Hand-compute the expected total from ONLY the attention layers, using the exact same
	// per-layer accessors residentKVBytes itself reads — this is the independent oracle, not a
	// re-implementation of the function under test.
	const bytesPerElem = 2
	var want int64
	for l := range nLayers {
		if m.BackendView().Layer(l).Qwen35Linear() {
			continue
		}
		kvDim := int64(m.BackendView().Layer(l).KVHeads()) * int64(m.BackendView().Layer(l).HeadDim())
		want += 2 * (int64(kvBlocksFor(ctxCap)) + 1) * decoder.KVBlockRows * kvDim * bytesPerElem // the layer's blocks, and its pool's null block
	}
	want += 4 * int64(kvBlocksFor(ctxCap)) // the slot's table
	if want <= 0 {
		t.Fatal("test setup: expected KV bytes computed as 0 — oracle itself is degenerate")
	}

	got := residentKVBytes(m, metalCtxPlan{})
	if got != want {
		// The pre-fix behavior charged every layer, including the linear-attention ones — if the
		// fix regresses, this is what it would look like: got > want by roughly the linear
		// layers' own share.
		t.Errorf("residentKVBytes = %d, want %d (excluding %d DeltaNet layer(s)' KV) — "+
			"got/want ratio %.2f suggests %s",
			got, want, wantLinearLayers, float64(got)/float64(want),
			map[bool]string{true: "DeltaNet layers are still being charged (N-36 regressed)", false: "an unrelated discrepancy"}[got > want])
	}
}

// deltaNetSlotFixtures are the tracked Gated-DeltaNet checkpoints the per-slot state is checked on.
var deltaNetSlotFixtures = []string{"../../testdata/qwen35-tiny", "../../testdata/qwen3next-tiny"}

// mambaSlotFixture is the tracked Mamba-2 hybrid (Nemotron-H) the per-slot state is checked on (OP4m-d6a).
const mambaSlotFixture = "../../testdata/nemotron-tiny"

// recurrentSlotFixtures is every tracked fixture whose recurrent state Metal keeps per KV slot.
var recurrentSlotFixtures = append(slices.Clone(deltaNetSlotFixtures), mambaSlotFixture)

// shortConvSlotFixtures are the tracked short-conv models (LFM2, LFM3), whose conv window is per-slot state with no checkpoint.
var shortConvSlotFixtures = []string{"../../testdata/lfm2-tiny", "../../decoder/testdata/lfm3-tiny"}

// slotStateFixtures are recurrentSlotFixtures and the short-conv models: the gates on the slots' own state run on them, the
// checkpoint's gates do not.
var slotStateFixtures = append(slices.Clone(recurrentSlotFixtures), shortConvSlotFixtures...)

// slotPlantFixtures are one Gated-DeltaNet, the Mamba-2 and the short-conv models.
var slotPlantFixtures = append([]string{deltaNetSlotFixtures[0], mambaSlotFixture}, shortConvSlotFixtures...)

// slotState is KV slot s's own conv window and state for every recurrent layer, Gated-DeltaNet's and Mamba-2's, and its conv window for every
// short-conv layer, in layer order.
func slotState(r *resident, s int) []Buffer {
	var out []Buffer
	for l := range r.layers {
		if D := r.layers[l].delta; D != nil {
			out = append(out, D.slotWin[s], D.slotState[s])
		}
		if M := r.layers[l].mamba; M != nil {
			out = append(out, M.slotWin[s], M.slotSSM[s])
		}
		if S := r.layers[l].sconv; S != nil {
			out = append(out, S.slotWin[s])
		}
	}
	return out
}

// recurrentSlotsLoad loads dir at int4 with opts' slot request.
func recurrentSlotsLoad(t *testing.T, dir string, opts decoder.Options) *decoder.Model {
	t.Helper()
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	opts.Quant, opts.ResidentContext = "int4", 256
	m, err := decoder.Load(dir, opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// recurrentSlotsBuild builds m's Metal resident.
func recurrentSlotsBuild(t *testing.T, m *decoder.Model) *metalResident {
	t.Helper()
	rf, ok, err := (&metalBackend{}).BuildResident(m)
	if err != nil || !ok {
		t.Fatalf("build: %v", err)
	}
	a := rf.(*metalResident)
	t.Cleanup(func() { a.r.Close() })
	return a
}

// recurrentSlotsResident builds dir's resident with `slots` KV slots asked for explicitly (not the caller's default).
func recurrentSlotsResident(t *testing.T, dir string, slots int) *metalResident {
	t.Helper()
	return recurrentSlotsBuild(t, recurrentSlotsLoad(t, dir, decoder.Options{ResidentKVSlots: slots}))
}

// recurrentSeqs is two sequences of n embeddings each, from fixed token ids.
func recurrentSeqs(r *resident, n int) (a, b [][]float32) {
	seed := uint32(86420)
	rnd := func() int {
		seed ^= seed << 13
		seed ^= seed >> 17
		seed ^= seed << 5
		return int(seed % uint32(min(20000, r.V)))
	}
	for range n {
		a, b = append(a, mc3Emb(r, rnd())), append(b, mc3Emb(r, rnd()))
	}
	return a, b
}

// recurrentSolo decodes embs as one fresh sequence on the bound slot and returns each position's logits.
func recurrentSolo(a *metalResident, embs [][]float32) [][]float32 {
	a.Reset()
	out := make([][]float32, len(embs))
	for i, e := range embs {
		out[i] = slices.Clone(a.r.ForwardEmb(e, i))
	}
	return out
}

// recurrentInterleaved decodes A on slot 0 and B on slot 1 one token each in turn, and counts the logits that differ from
// refA and refB bit for bit.
func recurrentInterleaved(t *testing.T, a *metalResident, A, B, refA, refB [][]float32) int {
	t.Helper()
	bind := func(s int) {
		if err := a.r.useKVSlot(s); err != nil {
			t.Fatal(err)
		}
	}
	bind(0)
	a.Reset()
	bind(1)
	a.Reset()
	differ := 0
	count := func(got, want []float32) {
		for j := range want {
			if j >= len(got) || math.Float32bits(got[j]) != math.Float32bits(want[j]) {
				differ++
			}
		}
	}
	for i := range A {
		bind(0)
		count(a.r.ForwardEmb(A[i], i), refA[i])
		bind(1)
		count(a.r.ForwardEmb(B[i], i), refB[i])
	}
	return differ
}

// TestRecurrentSlots_sequencesKeepTheirOwnState is OP4m-d4a's D4a-1 and D4a-2, and OP4m-d6a's D6a-1 and D6a-2: on a
// Gated-DeltaNet or Mamba-2 model that asked for two KV slots, the resident has two, and two sequences decoded one token each
// in turn on slots 0 and 1 each equal the same sequence decoded alone on a one-slot resident, every logit of every position.
func TestRecurrentSlots_sequencesKeepTheirOwnState(t *testing.T) {
	for _, dir := range slotStateFixtures {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			two := recurrentSlotsResident(t, dir, 2)
			if n := two.r.kvSlotCount(); n != 2 {
				t.Fatalf("%d KV slots on a recurrent model that asked for 2", n)
			}
			one := recurrentSlotsResident(t, dir, 1)
			A, B := recurrentSeqs(one.r, 12)
			refA, refB := recurrentSolo(one, A), recurrentSolo(one, B)
			if d := recurrentInterleaved(t, two, A, B, refA, refB); d != 0 {
				t.Errorf("interleaved on two slots: %d logits differ from each sequence's solo run", d)
			}
		})
	}
}

// TestRecurrentSlots_sharedStateGoesRed is D4a-2's and D6a-2's plant: both slots bound to slot 0's window and state, as one
// shared state would be, and the interleaved sequences no longer equal their solo runs.
func TestRecurrentSlots_sharedStateGoesRed(t *testing.T) {
	for _, dir := range slotPlantFixtures {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			two := recurrentSlotsResident(t, dir, 2)
			if n := two.r.kvSlotCount(); n != 2 {
				t.Fatalf("%d KV slots on a recurrent model that asked for 2", n)
			}
			for l := range two.r.layers {
				if D := two.r.layers[l].delta; D != nil {
					D.slotWin[1], D.slotState[1] = D.slotWin[0], D.slotState[0]
				}
				if M := two.r.layers[l].mamba; M != nil {
					M.slotWin[1], M.slotSSM[1] = M.slotWin[0], M.slotSSM[0]
				}
				if S := two.r.layers[l].sconv; S != nil {
					S.slotWin[1] = S.slotWin[0]
				}
			}
			one := recurrentSlotsResident(t, dir, 1)
			A, B := recurrentSeqs(one.r, 12)
			refA, refB := recurrentSolo(one, A), recurrentSolo(one, B)
			d := recurrentInterleaved(t, two, A, B, refA, refB)
			t.Logf("planted: %d logits differ", d)
			if d == 0 {
				t.Error("with one state shared by both slots, the interleaved sequences still equal their solo runs: the check does not see a shared state")
			}
		})
	}
}

// TestRecurrentSlots_keepsOneSlotAtTheDefaultRequest is D4a-4 and D6a-4 on Metal: a Gated-DeltaNet or Mamba-2 model whose
// request is only the caller's default keeps one KV slot. A recurrent kind Metal's table does not list (KDA) is
// TestSupport_recurrentSlotsCover's alone, since no tracked fixture resident on Metal has one; a backend whose table lists
// none (WebGPU) is TestResidentKVSlotsRequestFor_recurrentSlotsByTable's.
func TestRecurrentSlots_keepsOneSlotAtTheDefaultRequest(t *testing.T) {
	for _, dir := range slotPlantFixtures {
		def := recurrentSlotsBuild(t, recurrentSlotsLoad(t, dir, decoder.Options{ResidentKVSlots: 4, ResidentKVSlotsDefault: true}))
		if n := def.r.kvSlotCount(); n != 1 {
			t.Errorf("%s at the caller's default request has %d KV slots; want 1", dir, n)
		}
	}
}

// TestRecurrentSlots_eachSlotPricesItsState is D4a-5 and D6a-5. A build of two or more slots prices every slot's recurrent
// state: slot 0's in the need (decoder.Model.ResidentNeedBytes), and each further slot's beside its KV (metalSlotBytes). The
// state's price equals the buffers allocRecurrentSlots allocates. At a ceiling one byte short of the second slot's price,
// slot 0's state included, the build keeps one slot.
func TestRecurrentSlots_eachSlotPricesItsState(t *testing.T) {
	for _, dir := range slotPlantFixtures {
		t.Run(filepath.Base(dir), func(t *testing.T) { recurrentSlotPrice(t, dir) })
	}
}

func recurrentSlotPrice(t *testing.T, dir string) {
	t.Cleanup(func() { metalMemoryCeilingForTest = 0 })
	m := recurrentSlotsLoad(t, dir, decoder.Options{ResidentKVSlots: 2})
	state := metalRecurrentSlotBytes(m)
	ctxCap, err := resolveMetalCtxCap(m, metalCtxPlan{})
	if err != nil {
		t.Fatal(err)
	}
	if state <= 0 || metalSlotBytes(m, metalCtxPlan{}) != m.MetalKVSlotBytes(ctxCap)+state {
		t.Fatalf("per-slot price %d with a recurrent state of %d and KV of %d", metalSlotBytes(m, metalCtxPlan{}), state, m.MetalKVSlotBytes(ctxCap))
	}
	if plan := m.Plan("metal", 1<<50, fit.PlanRequest{Ctx: 64, CtxPinned: true}).StateBytes; plan != state {
		t.Errorf("Plan prices one slot's state at %d bytes; metalRecurrentSlotBytes prices %d", plan, state)
	}
	metalMemoryCeilingForTest = residentNeedBytes(m, metalCtxPlan{}) + metalSlotBytes(m, metalCtxPlan{})
	if n := metalKVSlots(m, metalCtxPlan{}); n != 2 {
		t.Fatalf("a ceiling of the need and one further slot's price: %d slots; want 2", n)
	}
	two := recurrentSlotsBuild(t, m)
	var got int64
	for _, b := range slotState(two.r, 1) {
		got += 4 * int64(b.Len())
	}
	if got != state {
		t.Errorf("slot 1's recurrent buffers are %d bytes; metalRecurrentSlotBytes prices %d", got, state)
	}
	m2 := recurrentSlotsLoad(t, dir, decoder.Options{ResidentKVSlots: 2})
	metalMemoryCeilingForTest = residentNeedBytes(m2, metalCtxPlan{}) + metalSlotBytes(m2, metalCtxPlan{}) - 1
	if n := metalKVSlots(m2, metalCtxPlan{}); n != 1 {
		t.Errorf("a ceiling one byte short of a second slot's price: %d slots; want 1", n)
	}
}

// TestRecurrentState_everyBufferReadsTheList: slot 0, every further slot and the checkpoint are all sized from the one list. Moving
// every one of its entries moves every buffer of each copy, and the state line then holds exactly those copies: three, or two for a
// short-conv model, which keeps no checkpoint.
func TestRecurrentState_everyBufferReadsTheList(t *testing.T) {
	const extra = 8
	stateSpecsOf = func(m residentModel, l int) []decoder.StateSpec {
		specs := slices.Clone(m.StateSpecs(l))
		for i := range specs {
			specs[i].Floats += extra * (i + 1) // unequal, so a window sized as a state would show
		}
		return specs
	}
	t.Cleanup(func() { stateSpecsOf = residentModel.StateSpecs })
	for _, dir := range slotPlantFixtures {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			m := recurrentSlotsLoad(t, dir, decoder.Options{ResidentKVSlots: 2})
			a := recurrentSlotsBuild(t, m)
			ckpt := !slices.Contains(shortConvSlotFixtures, dir)
			if a.r.kvSlotCount() != 2 || (a.r.ckptBytes != 0) != ckpt {
				t.Fatalf("checkpoint %d bytes on %d slots; this case needs two slots, and a checkpoint only where the model keeps one (%v)", a.r.ckptBytes, a.r.kvSlotCount(), ckpt)
			}
			var want []int
			for l := range a.r.layers {
				if a.r.layers[l].delta != nil || a.r.layers[l].mamba != nil || a.r.layers[l].sconv != nil {
					for _, spec := range stateSpecsOf(m, l) {
						want = append(want, spec.Floats)
					}
				}
			}
			lens := func(bufs []Buffer) []int {
				var out []int
				for _, b := range bufs {
					out = append(out, b.Len())
				}
				return out
			}
			copies := map[string][]Buffer{"slot 0": slotState(a.r, 0), "slot 1": slotState(a.r, 1)}
			if ckpt {
				copies["the checkpoint"] = a.r.ckptBufs
			}
			for name, bufs := range copies {
				if got := lens(bufs); !slices.Equal(got, want) {
					t.Errorf("%s's buffers are %v floats; the moved list holds %v", name, got, want)
				}
			}
			var leased int64
			for _, le := range metalLedgerOf(a.r.d).OpenLeases() {
				if le.Line == mem.LineState {
					leased += le.Requested
				}
			}
			if want := int64(len(copies)) * metalRecurrentSlotBytes(m); leased != want {
				t.Errorf("the state line leased %d bytes; %d copies of the moved list are %d", leased, len(copies), want)
			}
			if ckpt {
				return
			}
			// A short-conv model's reset zeroes the whole of each of the bound slot's windows, not the first floats of it.
			for _, b := range slotState(a.r, 0) {
				for i := range b.Floats() {
					b.Floats()[i] = 1
				}
			}
			a.Reset()
			for _, b := range slotState(a.r, 0) {
				if i := slices.IndexFunc(b.Floats(), func(v float32) bool { return v != 0 }); i >= 0 {
					t.Fatalf("a reset left element %d of a %d-float buffer set", i, b.Len())
				}
			}
		})
	}
}

// TestRecurrentSlots_decoderChoosesAmongSlots: through decoder.Load on Metal, a Gated-DeltaNet model that asked for two slots
// reports two to the decoder's slot choice (Model.ResidentKVSlots, residentSlotCount), and so do a Mamba-2 hybrid (OP4m-d6a) and a
// short-conv model.
func TestRecurrentSlots_decoderChoosesAmongSlots(t *testing.T) {
	for _, c := range []struct {
		dir  string
		want int
	}{{deltaNetSlotFixtures[0], 2}, {deltaNetSlotFixtures[1], 2}, {mambaSlotFixture, 2}, {shortConvSlotFixtures[0], 2}, {shortConvSlotFixtures[1], 2}} {
		m := recurrentSlotsLoad(t, c.dir, decoder.Options{Backend: "metal", ResidentKVSlots: 2})
		if !m.ResidentActive() {
			t.Fatalf("%s: not resident (%s)", c.dir, m.ResidentDecline())
		}
		if got := m.ResidentKVSlots(); got != c.want {
			t.Errorf("%s: the decoder chooses among %d slots; want %d", c.dir, got, c.want)
		}
	}
}

// TestRecurrentSlots_resetZeroesTheBoundSlot: after a sequence leaves slot 1's recurrent windows and states non-zero, a reset
// with slot 1 bound zeroes them, and leaves slot 0's, dirtied by its own sequence, as they were.
func TestRecurrentSlots_resetZeroesTheBoundSlot(t *testing.T) {
	for _, dir := range slotPlantFixtures {
		t.Run(filepath.Base(dir), func(t *testing.T) { recurrentSlotReset(t, dir) })
	}
}

func recurrentSlotReset(t *testing.T, dir string) {
	two := recurrentSlotsResident(t, dir, 2)
	A, B := recurrentSeqs(two.r, 6)
	bind := func(s int) {
		if err := two.r.useKVSlot(s); err != nil {
			t.Fatal(err)
		}
	}
	bind(0)
	recurrentSolo(two, A)
	bind(1)
	recurrentSolo(two, B)
	nonZero := func(bufs []Buffer) int {
		n := 0
		for _, b := range bufs {
			for _, v := range b.Floats() {
				if v != 0 {
					n++
				}
			}
		}
		return n
	}
	slot := func(s int) []Buffer { return slotState(two.r, s) }
	before0 := nonZero(slot(0))
	if before0 == 0 || nonZero(slot(1)) == 0 {
		t.Fatalf("after their sequences, slot 0 has %d and slot 1 %d non-zero state elements; want both dirty", before0, nonZero(slot(1)))
	}
	two.Reset() // slot 1 is bound
	if n := nonZero(slot(1)); n != 0 {
		t.Errorf("after a reset with slot 1 bound, %d of its state elements are non-zero", n)
	}
	if n := nonZero(slot(0)); n != before0 {
		t.Errorf("a reset with slot 1 bound changed slot 0's state: %d non-zero elements, %d before", n, before0)
	}
}

// TestRecurrentSlots_checkpointStaysWithItsSlot: the recurrent checkpoint is one copy, saved from the bound slot. Restoring it
// before any save, or with another slot bound, is refused, and restoring it on its own slot brings back that slot's state.
func TestRecurrentSlots_checkpointStaysWithItsSlot(t *testing.T) {
	for _, dir := range []string{deltaNetSlotFixtures[0], mambaSlotFixture} {
		t.Run(filepath.Base(dir), func(t *testing.T) { recurrentSlotCheckpoint(t, dir) })
	}
}

func recurrentSlotCheckpoint(t *testing.T, dir string) {
	two := recurrentSlotsResident(t, dir, 2)
	if two.RecurrentCheckpointBytes() <= 0 {
		t.Skipf("the load kept no recurrent checkpoint: %s", two.r.ckptDeclined)
	}
	A, B := recurrentSeqs(two.r, 6)
	if err := two.RestoreRecurrentCheckpoint(); err == nil { // slot 0 is bound, and nothing has been saved
		t.Error("restoring a checkpoint before any save was not refused")
	}
	if err := two.r.useKVSlot(1); err != nil {
		t.Fatal(err)
	}
	recurrentSolo(two, A)
	if err := two.SaveRecurrentCheckpoint(); err != nil {
		t.Fatal(err)
	}
	saved := slices.Clone(two.r.ckptBufs[1].Floats()) // the first layer's state
	for i, e := range B {                             // slot 1's state moves on, with no reset, which would free the checkpoint
		two.r.ForwardEmb(e, len(A)+i)
	}
	if err := two.r.useKVSlot(0); err != nil {
		t.Fatal(err)
	}
	if err := two.RestoreRecurrentCheckpoint(); err == nil {
		t.Error("restoring slot 1's checkpoint with slot 0 bound was not refused")
	}
	if err := two.r.useKVSlot(1); err != nil {
		t.Fatal(err)
	}
	if err := two.RestoreRecurrentCheckpoint(); err != nil {
		t.Fatalf("restoring the checkpoint on its own slot: %v", err)
	}
	live := two.r.recurrentLive()[1].Floats()
	for i := range saved {
		if math.Float32bits(live[i]) != math.Float32bits(saved[i]) {
			t.Fatalf("after the restore, slot 1's state differs from the saved checkpoint at element %d", i)
		}
	}
	if two.RecurrentCheckpointHeld(-1) {
		t.Error("no slot, -1, holds a checkpoint")
	}
	if !two.RecurrentCheckpointHeld(1) || two.RecurrentCheckpointHeld(0) {
		t.Errorf("held: slot 0 %v, slot 1 %v; want slot 1 alone", two.RecurrentCheckpointHeld(0), two.RecurrentCheckpointHeld(1))
	}
	two.Reset() // slot 1 is bound: a new sequence, so its checkpoint is no request's
	if two.RecurrentCheckpointHeld(1) {
		t.Error("a reset left the slot holding its checkpoint")
	}
	if err := two.RestoreRecurrentCheckpoint(); err == nil {
		t.Error("restoring a checkpoint after the slot's reset was not refused")
	}
}

// TestRecurrentSlots_snapshotHoldsTheSlotItNames: a snapshot taken, and restored, with another slot bound holds and writes the slot it
// names, so that slot's sequence continues as if never moved and the bound slot's state is untouched.
func TestRecurrentSlots_snapshotHoldsTheSlotItNames(t *testing.T) {
	for _, dir := range slotPlantFixtures {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			// The default context: an asked-for one is bounded to a fixture's own 64 positions, under a snapshot block and a suffix.
			if _, err := CreateSystemDefaultDevice(); err != nil {
				t.Skipf("no metal device: %v", err)
			}
			m, err := decoder.Load(dir, decoder.Options{Quant: "int4", ResidentKVSlots: 2})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { m.Close() })
			two := recurrentSlotsBuild(t, m)
			const pre, suf = 64, 4
			A, B := recurrentSeqs(two.r, pre+suf)
			bind := func(s int) {
				if err := two.r.useKVSlot(s); err != nil {
					t.Fatal(err)
				}
			}
			run := func(embs [][]float32, from int) []float32 { // Forward, which maps the slot's blocks and resets at position 0
				var lg []float32
				for i, e := range embs {
					var err error
					if lg, err = two.Forward(e, from+i); err != nil {
						t.Fatal(err)
					}
				}
				return slices.Clone(lg)
			}
			same := func(x, y [][]float32) bool {
				return slices.EqualFunc(x, y, func(a, b []float32) bool {
					return slices.EqualFunc(a, b, func(u, v float32) bool { return math.Float32bits(u) == math.Float32bits(v) })
				})
			}
			state := func(s int) [][]float32 {
				two.r.stopExec()
				var out [][]float32
				for _, b := range slotState(two.r, s) {
					out = append(out, slices.Clone(b.Floats()))
				}
				return out
			}
			bind(1)
			run(A[:pre], 0)
			saved := state(1)
			bind(0)
			run(B[:pre], 0)
			snap, err := two.SnapshotKV(1, pre) // slot 0 is bound
			if err != nil {
				t.Fatalf("SnapshotKV(1, %d): %v", pre, err)
			}
			defer snap.Release()
			bind(1)
			want := run(A[pre:], pre)
			run(B[:pre], 0) // another conversation takes slot 1
			bind(0)
			left := state(0)
			if same(state(1), saved) {
				t.Fatal("slot 1's state is as saved before the restore: the case cannot see one")
			}
			if err := two.RestoreKV(snap, 1, pre); err != nil { // slot 0 is bound
				t.Fatalf("RestoreKV(1, %d): %v", pre, err)
			}
			if !same(state(1), saved) {
				t.Error("slot 1's state after the restore differs from the state the snapshot was taken at")
			}
			if !same(state(0), left) {
				t.Error("a restore into slot 1 changed the bound slot 0's state")
			}
			bind(1)
			if got := run(A[pre:], pre); !same([][]float32{got}, [][]float32{want}) {
				t.Error("slot 1's sequence after the restore differs from the one that continued without it")
			}
		})
	}
}
