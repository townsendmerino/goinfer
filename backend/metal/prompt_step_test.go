//go:build darwin

package metal

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
)

// TestPrefillLast_stepRouteBitIdentical is E-P01's gate (docs/audit-metal-2026-09-30.md, Phase 3 item 1 of
// ), run through PrefillLast, the entry point the decoder calls, rather than the
// step it routes to. On a resident with the batched step (the default-run fixture; the 1.5B under GOINFER_METAL_MC3=1),
// a prompt ending below the step bound (the larger of the fast-prefill floor and metalStepPrefillCeiling, A-P02) runs as decode rows on the step kernels. Each case prefills on slot 1 and the sequential loop runs on slot 0 from the same
// embeddings; every K/V element of every position and every logit of the last row must match bit for bit. The batched
// f16-MMA pass would not: it is not bit-identical to decode (a mutation forcing it on prompts ending at 72, 81 and 132 keys
// differed in every logit), so a match also shows the route was taken. Prompts that reach the bound take the pass,
// whatever their length: a short suffix there is also a chunked prefill's tail (promptStepOK).
func TestPrefillLast_stepRouteBitIdentical(t *testing.T) {
	a := mc3PrefillResident(t, 2, 1024)
	r := a.r
	if a.VerifyCost() == nil {
		t.Fatalf("the resident has no step kernels (batchIneligible: %q)", r.batchIneligible())
	}
	floor := metalFastPrefillFloorFor(r.knobValue("GOINFER_METAL_FAST_PREFILL_FLOOR"))
	if floor != 16 || metalStepPrefillCeiling != 24 {
		t.Fatalf("fast-prefill floor %d, step bound %d; the cases below are laid out for 16 and 24", floor, metalStepPrefillCeiling)
	}
	seed := uint32(24680)
	rnd := func() int { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return int(seed % 20000) }
	kv := func(slot, n int) [][]uint16 { // per layer: K rows then V rows, positions 0..n-1
		if err := r.useKVSlot(slot); err != nil {
			t.Fatal(err)
		}
		var out [][]uint16
		for l := range r.layers {
			d := r.layers[l].geom.kvDim
			o := r.kvHostOff(l, 2)
			out = append(out, slices.Clone(r.kc[l].U16s()[o:o+n*d]), slices.Clone(r.vc[l].U16s()[o:o+n*d]))
		}
		return out
	}
	cases := []struct {
		start, n int
		step     bool
	}{
		{0, 8, true}, {0, 9, true}, {0, 15, true}, {0, 20, true}, {0, 23, true}, {10, 13, true}, // ends below the step bound
		{0, 24, false}, {0, 31, false}, {0, 32, false}, {0, 63, false}, {16, 8, false}, {56, 8, false}, {100, 32, false}, // reaches it: the pass
	}
	for _, c := range cases {
		if got := a.promptStepOK(c.n, c.start, floor); got != c.step {
			t.Errorf("start %d, %d tokens: promptStepOK = %v, want %v", c.start, c.n, got, c.step)
		}
		if !c.step {
			continue
		}
		total := c.start + c.n
		embs := make([][]float32, total)
		for i := range embs {
			embs[i] = mc3Emb(r, rnd())
		}
		if err := r.useKVSlot(0); err != nil {
			t.Fatal(err)
		}
		var ref []float32
		for i, e := range embs {
			ref = append(ref[:0], r.ForwardEmb(e, i)...)
		}
		refKV := kv(0, total)
		if err := r.useKVSlot(1); err != nil {
			t.Fatal(err)
		}
		for i := range c.start {
			r.ForwardEmb(embs[i], i)
		}
		got, err := a.PrefillLast(context.Background(), embs[c.start:], c.start)
		if err != nil {
			t.Fatalf("start %d, %d tokens: PrefillLast: %v", c.start, c.n, err)
		}
		gotKV := kv(1, total)
		lg, kd := 0, 0
		for j := range ref {
			if math.Float32bits(got[j]) != math.Float32bits(ref[j]) {
				lg++
			}
		}
		for i := range refKV {
			for j := range refKV[i] {
				if refKV[i][j] != gotKV[i][j] {
					kd++
				}
			}
		}
		fmt.Fprintf(os.Stderr, "[prompt-step] start %d, %d tokens: %d of %d last-row logits and %d K/V elements differ from the sequential loop\n",
			c.start, c.n, lg, len(ref), kd)
		if len(got) != len(ref) || lg != 0 || kd != 0 {
			t.Errorf("start %d, %d tokens: %d logits and %d K/V elements differ from the sequential loop", c.start, c.n, lg, kd)
		}
	}
	r.promptStepOff = true
	if a.promptStepOK(8, 0, floor) {
		t.Error("promptStepOff did not keep PrefillLast off the step route")
	}
	r.promptStepOff = false
}

// TestPrefillLast_stepRouteCancels: the step route checks the context between pieces, so a cancelled request stops
// rather than running the whole prompt (the batched pass can only check at entry; A-D02).
func TestPrefillLast_stepRouteCancels(t *testing.T) {
	a := mc3PrefillResident(t, 2, 1024)
	if a.VerifyCost() == nil {
		t.Fatal("the resident has no step kernels")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	embs := make([][]float32, 20)
	for i := range embs {
		embs[i] = mc3Emb(a.r, i+1)
	}
	if _, err := a.PrefillLast(ctx, embs, 0); err == nil {
		t.Fatal("PrefillLast on a cancelled context returned no error")
	}
}

// TestPrefillLast_stepRouteNoHead is R-19's gate: the step route runs no head on
// its pieces before the last (multiNoHead) and copies out only the last row of the last piece (multiLastRow). For
// prompts of 9, 16, 20 and 23 tokens the last-row logits and every K/V element equal the route with every head run
// (stepPrefillAllHeads), and the head-less pieces were taken: ceil(n/8)-1 of them per prompt.
func TestPrefillLast_stepRouteNoHead(t *testing.T) {
	a := mc3PrefillResident(t, 2, 1024)
	r := a.r
	if a.VerifyCost() == nil {
		t.Fatalf("the resident has no step kernels (batchIneligible: %q)", r.batchIneligible())
	}
	defer func() { stepPrefillAllHeads = false }()
	seed := uint32(13579)
	rnd := func() int { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return int(seed % 20000) }
	for _, n := range []int{9, 16, 20, metalStepPrefillCeiling - 1} {
		embs := make([][]float32, n)
		for i := range embs {
			embs[i] = mc3Emb(r, rnd())
		}
		var lg [2][]float32
		var kvs [2][][]uint16
		var noHead [2]int
		for arm, all := range []bool{true, false} {
			stepPrefillAllHeads = all
			if err := r.useKVSlot(arm); err != nil {
				t.Fatal(err)
			}
			h0 := r.batch.noHeadSteps
			got, err := a.PrefillLast(context.Background(), embs, 0)
			if err != nil {
				t.Fatalf("%d tokens: %v", n, err)
			}
			noHead[arm] = r.batch.noHeadSteps - h0
			lg[arm] = slices.Clone(got)
			for l := range r.layers {
				d := r.layers[l].geom.kvDim
				o := r.kvHostOff(l, 2)
				kvs[arm] = append(kvs[arm], slices.Clone(r.kc[l].U16s()[o:o+n*d]), slices.Clone(r.vc[l].U16s()[o:o+n*d]))
			}
		}
		if want := (n+batchMaxSeqs-1)/batchMaxSeqs - 1; noHead[0] != 0 || noHead[1] != want {
			t.Fatalf("%d tokens: head-less pieces %d with every head run, %d without; want 0 and %d", n, noHead[0], noHead[1], want)
		}
		for j := range lg[0] {
			if math.Float32bits(lg[0][j]) != math.Float32bits(lg[1][j]) {
				t.Fatalf("%d tokens: last-row logit %d is %v without the heads, %v with them", n, j, lg[1][j], lg[0][j])
			}
		}
		for i := range kvs[0] {
			for j := range kvs[0][i] {
				if kvs[0][i][j] != kvs[1][i][j] {
					t.Fatalf("%d tokens: K/V buffer %d element %d differs", n, i, j)
				}
			}
		}
		t.Logf("%d tokens: %d head-less pieces; logits and K/V bit-identical to every head run", n, noHead[1])
	}
}

// TestStepPrefillBound_byLane: the length from which a prompt takes the batched pass, on each lane with the step: the pass's
// floor on native int8, 24 on int4, 32 on q4k and int4mix. A model with MoE blocks takes the floor on every lane.
func TestStepPrefillBound_byLane(t *testing.T) {
	for _, c := range []struct {
		name string
		r    *resident
		want int
	}{
		{"int4", &resident{}, 24},
		{"int8", &resident{w8: true}, 16},
		{"q4k", &resident{q4kLane: true}, 32},
		{"int4mix", &resident{w8Attn: true}, 32},
		{"MoE q4k", &resident{q4kLane: true, moe: &moeResident{}}, 16},
	} {
		a := &metalResident{r: c.r}
		if got := a.stepPrefillBound(metalFastPrefillFloor); got != c.want {
			t.Errorf("%s: the step keeps prompts under %d tokens, want %d", c.name, got, c.want)
		}
		if got := a.stepPrefillBound(48); got != 48 {
			t.Errorf("%s: with the floor raised to 48 the bound is %d", c.name, got)
		}
	}
}

// TestPrefillLast_int8TakesThePassFromTheFloor: on a native int8 resident with the step, a prompt under the floor runs on the step
// and one of 16 tokens or more on the batched pass, whole or as the short tail of a cached prefix. Both routes' logits are
// computed directly and must differ, or the comparison would show nothing. A repeat that prefills only a prompt's last 1, 2 or 7
// tokens gives the first run's logits bit for bit.
func TestPrefillLast_int8TakesThePassFromTheFloor(t *testing.T) {
	prevQ, prevN := mc3TestQuant, nativeInt8
	mc3TestQuant, nativeInt8 = "int8int8", true
	defer func() { mc3TestQuant, nativeInt8 = prevQ, prevN }()
	a := mc3PrefillResident(t, 2, 1024)
	r := a.r
	if !r.w8 || !r.prefillOK || !a.stepPrefill() {
		t.Fatalf("native int8 %v, pass %v, step %v: not a resident with both routes", r.w8, r.prefillOK, a.stepPrefill())
	}
	if got := a.PrefillKernelFloor(); got != metalFastPrefillFloor {
		t.Errorf("PrefillKernelFloor = %d, want %d", got, metalFastPrefillFloor)
	}
	r.ensurePrefill()
	same := func(x, y []float32) bool {
		return slices.EqualFunc(x, y, func(p, q float32) bool { return math.Float32bits(p) == math.Float32bits(q) })
	}
	for _, c := range []struct {
		start, n int
		pass     bool
	}{{0, 8, false}, {0, 15, false}, {0, 16, true}, {0, 17, true}, {0, 23, true}, {0, 31, true}, {14, 3, true}, {0, 32, true}} {
		embs := make([][]float32, c.start+c.n)
		for i := range embs {
			embs[i] = mc3Emb(r, 7919*(i+1)%20000)
		}
		run := func(f func(tail [][]float32) ([]float32, error)) []float32 {
			for i := range c.start {
				r.ForwardEmb(embs[i], i)
			}
			lg, err := f(embs[c.start:])
			if err != nil {
				t.Fatalf("start %d, %d tokens: %v", c.start, c.n, err)
			}
			return slices.Clone(lg)
		}
		step := run(func(tail [][]float32) ([]float32, error) { return a.prefillByStep(context.Background(), tail, c.start) })
		pass := run(func(tail [][]float32) ([]float32, error) { return r.PrefillLast(tail, c.start), nil })
		got := run(func(tail [][]float32) ([]float32, error) { return a.PrefillLast(context.Background(), tail, c.start) })
		if same(step, pass) {
			t.Fatalf("start %d, %d tokens: the two routes agree in every bit, so the route cannot be told", c.start, c.n)
		}
		if want := map[bool][]float32{false: step, true: pass}[c.pass]; !same(got, want) {
			t.Errorf("start %d, %d tokens: PrefillLast did not take the route wanted (pass %v); it matches the step %v, the pass %v",
				c.start, c.n, c.pass, same(got, step), same(got, pass))
		}
		if !c.pass || c.start > 0 {
			continue
		}
		for _, tail := range []int{1, 2, 7} { // a repeated prompt offers only its last tokens, over the K/V the pass left
			from := c.n - tail
			lg, err := a.PrefillLast(context.Background(), embs[from:], from)
			if err != nil {
				t.Fatalf("%d tokens, tail %d: %v", c.n, tail, err)
			}
			if !same(lg, pass) {
				t.Errorf("%d tokens, tail %d: a repeated prompt's logits differ from the first run's", c.n, tail)
			}
		}
	}
}
