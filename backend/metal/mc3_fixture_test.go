//go:build darwin

package metal

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// The MC3 identity fixture (E-G01 and F-G02, docs/audit-metal-2026-09-30.md): a generated qwen2 with Qwen2.5-1.5B's
// attention geometry (12 query heads of 128 over 2 KV heads, so attention_fa's G=6 block kernel and the steel prefill
// kernel engage) and small everything else, written as f32 safetensors and loaded at int4. It lets the batched-step,
// chunked-prefill and spec-verify identity checks run on any Mac with no checkpoint; with GOINFER_METAL_MC3=1 they
// run on the real model as before. The vocabulary covers the token ids those tests draw (below 20000).
const (
	mfHidden, mfHeads, mfKVHeads, mfHeadDim = 256, 12, 2, 128
	mfLayers, mfInter, mfVocab              = 2, 512, 20480
)

// writeMC3Fixture writes the fixture into a fresh directory with a maxPositions-token window and returns it.
func writeMC3Fixture(t *testing.T, maxPositions int) string {
	t.Helper()
	return writeMC3FixtureTied(t, maxPositions, false)
}

// writeMC3FixtureTied is writeMC3Fixture with the choice of a tied LM head (no lm_head.weight, tie_word_embeddings):
// the greedy chain (C-B01) gathers each next token's embedding from the LM-head table, which it can only do when the two
// are one table. Untied, it writes exactly writeMC3Fixture's tensors (the same random draws in the same order).
func writeMC3FixtureTied(t *testing.T, maxPositions int, tied bool) string {
	t.Helper()
	dir := t.TempDir()
	rng := rand.New(rand.NewSource(20261001))
	rnd := func(n int, s float32) []float32 {
		d := make([]float32, n)
		for i := range d {
			d[i] = (rng.Float32()*2 - 1) * s
		}
		return d
	}
	ones := func(n int) []float32 {
		d := make([]float32, n)
		for i := range d {
			d[i] = 1 + (rng.Float32()*2-1)*0.05
		}
		return d
	}
	qDim, kvDim := mfHeads*mfHeadDim, mfKVHeads*mfHeadDim
	writeConfig(t, dir, fmt.Sprintf(`{"model_type":"qwen2","vocab_size":%d,"hidden_size":%d,
		"num_hidden_layers":%d,"num_attention_heads":%d,"num_key_value_heads":%d,"head_dim":%d,
		"intermediate_size":%d,"max_position_embeddings":%d,"rms_norm_eps":1e-6,"rope_theta":1000000,"tie_word_embeddings":%v}`,
		mfVocab, mfHidden, mfLayers, mfHeads, mfKVHeads, mfHeadDim, mfInter, maxPositions, tied))
	ts := map[string]stf32{
		"model.embed_tokens.weight": {[]int{mfVocab, mfHidden}, rnd(mfVocab*mfHidden, 0.4)},
		"model.norm.weight":         {[]int{mfHidden}, ones(mfHidden)},
	}
	if lm := rnd(mfVocab*mfHidden, 0.4); !tied { // drawn either way, so the layers below get the same weights
		ts["lm_head.weight"] = stf32{[]int{mfVocab, mfHidden}, lm}
	}
	for l := range mfLayers {
		p := fmt.Sprintf("model.layers.%d.", l)
		ts[p+"self_attn.q_proj.weight"] = stf32{[]int{qDim, mfHidden}, rnd(qDim*mfHidden, 0.3)}
		ts[p+"self_attn.q_proj.bias"] = stf32{[]int{qDim}, rnd(qDim, 0.1)}
		ts[p+"self_attn.k_proj.weight"] = stf32{[]int{kvDim, mfHidden}, rnd(kvDim*mfHidden, 0.3)}
		ts[p+"self_attn.k_proj.bias"] = stf32{[]int{kvDim}, rnd(kvDim, 0.1)}
		ts[p+"self_attn.v_proj.weight"] = stf32{[]int{kvDim, mfHidden}, rnd(kvDim*mfHidden, 0.3)}
		ts[p+"self_attn.v_proj.bias"] = stf32{[]int{kvDim}, rnd(kvDim, 0.1)}
		ts[p+"self_attn.o_proj.weight"] = stf32{[]int{mfHidden, qDim}, rnd(mfHidden*qDim, 0.1)}
		ts[p+"input_layernorm.weight"] = stf32{[]int{mfHidden}, ones(mfHidden)}
		ts[p+"post_attention_layernorm.weight"] = stf32{[]int{mfHidden}, ones(mfHidden)}
		ts[p+"mlp.gate_proj.weight"] = stf32{[]int{mfInter, mfHidden}, rnd(mfInter*mfHidden, 0.3)}
		ts[p+"mlp.up_proj.weight"] = stf32{[]int{mfInter, mfHidden}, rnd(mfInter*mfHidden, 0.3)}
		ts[p+"mlp.down_proj.weight"] = stf32{[]int{mfHidden, mfInter}, rnd(mfHidden*mfInter, 0.3)}
	}
	writeSTF32(t, filepath.Join(dir, "model.safetensors"), ts)
	return dir
}

// mc3FixtureWriter writes the fixture mc3FixtureResident loads: the qwen2 one, or (a test swaps it) writeMC3FixtureQwen3.
var mc3FixtureWriter = writeMC3Fixture

// writeMC3FixtureQwen3 is the fixture as a qwen3 (E-P07): the same geometry with no q/k/v biases and a per-head Q and K
// RMSNorm (self_attn.q_norm / k_norm, head_dim wide), so the batched step's qk_norm rows run.
func writeMC3FixtureQwen3(t *testing.T, maxPositions int) string {
	t.Helper()
	dir := t.TempDir()
	rng := rand.New(rand.NewSource(20261004))
	rnd := func(n int, s float32) []float32 {
		d := make([]float32, n)
		for i := range d {
			d[i] = (rng.Float32()*2 - 1) * s
		}
		return d
	}
	ones := func(n int) []float32 {
		d := make([]float32, n)
		for i := range d {
			d[i] = 1 + (rng.Float32()*2-1)*0.05
		}
		return d
	}
	qDim, kvDim := mfHeads*mfHeadDim, mfKVHeads*mfHeadDim
	writeConfig(t, dir, fmt.Sprintf(`{"model_type":"qwen3","vocab_size":%d,"hidden_size":%d,
		"num_hidden_layers":%d,"num_attention_heads":%d,"num_key_value_heads":%d,"head_dim":%d,
		"intermediate_size":%d,"max_position_embeddings":%d,"rms_norm_eps":1e-6,"rope_theta":1000000,"tie_word_embeddings":false}`,
		mfVocab, mfHidden, mfLayers, mfHeads, mfKVHeads, mfHeadDim, mfInter, maxPositions))
	ts := map[string]stf32{
		"model.embed_tokens.weight": {[]int{mfVocab, mfHidden}, rnd(mfVocab*mfHidden, 0.4)},
		"model.norm.weight":         {[]int{mfHidden}, ones(mfHidden)},
		"lm_head.weight":            {[]int{mfVocab, mfHidden}, rnd(mfVocab*mfHidden, 0.4)},
	}
	for l := range mfLayers {
		p := fmt.Sprintf("model.layers.%d.", l)
		ts[p+"self_attn.q_proj.weight"] = stf32{[]int{qDim, mfHidden}, rnd(qDim*mfHidden, 0.3)}
		ts[p+"self_attn.k_proj.weight"] = stf32{[]int{kvDim, mfHidden}, rnd(kvDim*mfHidden, 0.3)}
		ts[p+"self_attn.v_proj.weight"] = stf32{[]int{kvDim, mfHidden}, rnd(kvDim*mfHidden, 0.3)}
		ts[p+"self_attn.o_proj.weight"] = stf32{[]int{mfHidden, qDim}, rnd(mfHidden*qDim, 0.1)}
		ts[p+"self_attn.q_norm.weight"] = stf32{[]int{mfHeadDim}, ones(mfHeadDim)}
		ts[p+"self_attn.k_norm.weight"] = stf32{[]int{mfHeadDim}, ones(mfHeadDim)}
		ts[p+"input_layernorm.weight"] = stf32{[]int{mfHidden}, ones(mfHidden)}
		ts[p+"post_attention_layernorm.weight"] = stf32{[]int{mfHidden}, ones(mfHidden)}
		ts[p+"mlp.gate_proj.weight"] = stf32{[]int{mfInter, mfHidden}, rnd(mfInter*mfHidden, 0.3)}
		ts[p+"mlp.up_proj.weight"] = stf32{[]int{mfInter, mfHidden}, rnd(mfInter*mfHidden, 0.3)}
		ts[p+"mlp.down_proj.weight"] = stf32{[]int{mfHidden, mfInter}, rnd(mfHidden*mfInter, 0.3)}
	}
	writeSTF32(t, filepath.Join(dir, "model.safetensors"), ts)
	return dir
}

// mc3FixtureResident loads the fixture at int4 with `slots` resident KV slots and a ctx-token resident context, and
// builds its Metal resident as the backend does. Both are closed when the test ends.
func mc3FixtureResident(t *testing.T, slots, ctx int) (*decoder.Model, *resident) {
	t.Helper()
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	m, err := decoder.Load(mc3FixtureWriter(t, max(ctx, 4096)), decoder.Options{Quant: mc3TestQuant, KVPrecision: mc3TestKV, ResidentContext: ctx, ResidentKVSlots: slots, FlashDecodeHD96: mc3TestHD96, FlashDecodeHD96Default: mc3TestHD96Default})
	if err != nil {
		t.Fatalf("load the MC3 fixture: %v", err)
	}
	r, err := buildResident(m, metalCtxPlan{})
	if err != nil {
		m.Close()
		t.Fatalf("build the MC3 fixture's resident: %v", err)
	}
	t.Cleanup(func() {
		r.Close()
		m.Close()
		debug.FreeOSMemory()
	})
	return m, r
}

// TestMC3Fixture_isTheBatchedPath: the fixture builds the resident the identity checks need. A fixture that silently
// stopped qualifying would turn every one of them into a skip or a check of the wrong path.
func TestMC3Fixture_isTheBatchedPath(t *testing.T) {
	_, r := mc3FixtureResident(t, 2, 4096)
	if why := r.batchIneligible(); why != "" || r.batch == nil {
		t.Fatalf("the fixture builds no batched step: %q", why)
	}
	g := r.layers[0].geom
	if g.hd != 128 || r.nH/g.nKV != 6 || len(r.kvSlotBufs) < 2 {
		t.Fatalf("fixture geometry: hd %d, G %d, %d KV slots; want 128, 6, 2", g.hd, r.nH/g.nKV, len(r.kvSlotBufs))
	}
	if !r.prefillOK {
		t.Fatal("the fixture's resident does not admit batched prefill")
	}
	if _, steel := r.prefillAttnKernels(); !steel {
		t.Fatal("the fixture's prefill does not run attention_prefill_steel")
	}
	if r.attnFANKV == 0 || r.attnFABlkSplit == 0 {
		t.Fatalf("attention_fa's block kernel is not selected (attnFANKV %d, attnFABlkSplit %d)", r.attnFANKV, r.attnFABlkSplit)
	}
}

// TestSteelHeadDim_kernelTheBatchedPassRuns: PrefillLast at each head dim the steel kernel is built at launches that head dim's
// own instance on every layer, and nothing else; at 80, built but not admitted, it launches attention_prefill_fused. An admitted
// head dim that steelFor or steelName maps to another instance goes red here, as does one that is not admitted.
func TestSteelHeadDim_kernelTheBatchedPassRuns(t *testing.T) {
	for _, c := range []struct {
		hd     int
		kernel string
	}{
		{64, "attention_prefill_steel_hd64"},
		{80, "attention_prefill_fused"},
		{96, "attention_prefill_steel_hd96"},
		{128, "attention_prefill_steel"},
	} {
		t.Run(c.kernel, func(t *testing.T) {
			prev := mc3FixtureWriter
			defer func() { mc3FixtureWriter = prev }()
			mc3FixtureWriter = func(t *testing.T, maxPositions int) string { return writeMC3FixtureGeom(t, maxPositions, 4, 4, c.hd) }
			_, r := mc3FixtureResident(t, 2, 512)
			if g := r.layers[0].geom; g.hd != c.hd {
				t.Fatalf("fixture head dim %d, want %d", g.hd, c.hd)
			}
			embs := make([][]float32, 100)
			for i := range embs {
				embs[i] = mc3Emb(r, i*7+3)
			}
			prefillAttnRanForTest = map[string]int{}
			defer func() { prefillAttnRanForTest = nil }()
			a := &metalResident{r: r, hidden: r.H}
			if _, err := a.PrefillLast(context.Background(), embs, 0); err != nil {
				t.Fatalf("PrefillLast: %v", err)
			}
			if len(prefillAttnRanForTest) != 1 || prefillAttnRanForTest[c.kernel] != r.nL {
				t.Errorf("head dim %d: attention launches %v, want %s once on each of %d layers", c.hd, prefillAttnRanForTest, c.kernel, r.nL)
			}
			want := map[int]Pipeline{64: r.pf.pAttnSteel64, 96: r.pf.pAttnSteel96, 128: r.pf.pAttnSteel}
			if p, ok := want[c.hd]; ok && (p == (Pipeline{}) || r.pf.steelFor(c.hd) != p) {
				t.Errorf("head dim %d: steelFor does not return its own pipeline", c.hd)
			}
		})
	}
}

// mc3PrefillResident is the resident the chunked-prefill and spec-verify identity checks run on: the GOINFER_METAL_MC3
// checkpoint when that is set, otherwise the fixture; either with `slots` KV slots at a ctx-token context, wrapped as
// the backend wraps it. It skips a resident without 2 contiguous f16 KV slots, which both checks compare across.
func mc3PrefillResident(t *testing.T, slots, ctx int) *metalResident {
	t.Helper()
	var r *resident
	if os.Getenv("GOINFER_METAL_MC3") == "1" {
		_, r = mc3LoadCheckpoint(t, slots, ctx)
	} else {
		_, r = mc3FixtureResident(t, slots, ctx)
	}
	if len(r.kvSlotBufs) < 2 || !r.kvContig || r.kvF32 {
		t.Skip("needs a Metal resident with 2 contiguous f16 KV slots")
	}
	return &metalResident{r: r, hidden: r.H}
}

// TestAttnFAFloorOverride_stepsPlanAlike: attnFAFloorOverride
// moves the key count where attention_fa takes over for the single-token plan, canUseAttnFA and the batched step
// together. A step whose sequences straddle the lowered floor stays bit-identical to production's single-token
// forward, which it would not if one of the three read the constant.
func TestAttnFAFloorOverride_stepsPlanAlike(t *testing.T) {
	_, r := mc3FixtureResident(t, 2, 4096)
	if r.attnFAFloor() != attnFADepthFloor || r.attnPlanFor(300).fa || r.canUseAttnFAAt(0, 300) {
		t.Fatal("with no override, attention_fa runs below attnFADepthFloor")
	}
	r.attnFAFloorOverride = 256
	r.curNKeys = 300
	if !r.attnPlanFor(300).fa || !r.canUseAttnFAAt(0, 300) || !r.canUseAttnFA(0) {
		t.Errorf("with the floor at 256, a 300-key plan does not take attention_fa (plan %v, step %v, layer %v)",
			r.attnPlanFor(300).fa, r.canUseAttnFAAt(0, 300), r.canUseAttnFA(0))
	}
	r.curNKeys = 200
	if r.attnPlanFor(200).fa || r.canUseAttnFAAt(0, 200) || r.canUseAttnFA(0) {
		t.Error("with the floor at 256, a 200-key plan takes attention_fa")
	}
	r.curNKeys = 0
	mc3IdentityWith(t, []int{200, 250, 300, 40}, 1024, func(r *resident) { r.attnFAFloorOverride = 256 })
}

// shallowFixture is the MC3 fixture's model at another attention geometry, on `slots` KV slots.
func shallowFixture(t *testing.T, heads, kvHeads, hd, slots int) *resident {
	t.Helper()
	prev := mc3FixtureWriter
	defer func() { mc3FixtureWriter = prev }()
	mc3FixtureWriter = func(t *testing.T, maxPositions int) string {
		return writeMC3FixtureGeom(t, maxPositions, heads, kvHeads, hd)
	}
	_, r := mc3FixtureResident(t, slots, 2048)
	return r
}

// TestAttnShallow_selection: attention_shallow serves every depth below the attention_fa floor at head dims 64 and 128, whatever the
// group size; not a depth of 0 (unknown), the floor itself, another head dim, an opted-out resident, or a GPU without the kernel's
// group shape. The exact-attention scope leaves it on. The executor's plan tells the two sides of the floor apart even on a model that
// never takes attention_fa.
func TestAttnShallow_selection(t *testing.T) {
	for _, c := range []struct {
		heads, kvHeads, hd int
		want, fa           bool
	}{
		{12, 2, 128, true, true}, {4, 4, 128, true, true}, {8, 2, 64, true, false}, {4, 4, 96, false, false},
	} {
		t.Run(fmt.Sprintf("hd%d-G%d", c.hd, c.heads/c.kvHeads), func(t *testing.T) {
			r := shallowFixture(t, c.heads, c.kvHeads, c.hd, 2)
			at := func(n int) bool { return r.canUseAttnShallowAt(0, n) }
			if at(1) != c.want || at(attnFADepthFloor-1) != c.want {
				t.Fatalf("at 1 and %d keys: %v and %v, want %v", attnFADepthFloor-1, at(1), at(attnFADepthFloor-1), c.want)
			}
			if at(0) || at(attnFADepthFloor) {
				t.Errorf("at 0 and %d keys: %v and %v, want neither", attnFADepthFloor, at(0), at(attnFADepthFloor))
			}
			if got := r.canUseAttnFAAt(0, attnFADepthFloor); got != c.fa {
				t.Errorf("attention_fa at the floor: %v, want %v", got, c.fa)
			}
			if below, above := r.attnPlanFor(attnFADepthFloor-1), r.attnPlanFor(attnFADepthFloor); below == above {
				t.Errorf("one plan %+v on both sides of the floor", below)
			}
			leave := (&metalResident{r: r}).EnterExactAttention()
			if at(100) != c.want {
				t.Error("the exact-attention scope changes attention_shallow's selection")
			}
			leave()
			r.decodeAttnFA = false
			if at(100) || r.attnPlanFor(100).shallow {
				t.Error("an opted-out resident selects attention_shallow")
			}
			r.decodeAttnFA = true
			if !c.want {
				return
			}
			i := attnShallowIndex(c.hd)
			p := r.pAttnShallow[i]
			r.pAttnShallow[i] = Pipeline{}
			if at(100) {
				t.Error("selected with no pipeline bound")
			}
			r.pAttnShallow[i] = p
		})
	}
}

// TestAttnShallow_pathsAgree: twelve positions across the floor score bit for bit the same through every path that can run one: the
// synchronous forward, the pipelined executor, the batched step, ForwardN, and forwardVerifyArgmax (read through the K/V it leaves, by
// the next position's logits). Inside the exact-attention scope that holds at every depth, which is what makes a speculative
// generation agree with itself; outside it ForwardN and forwardVerifyArgmax stay off attention_fa, so they are held to it below the
// floor, where the scope must also change nothing.
func TestAttnShallow_pathsAgree(t *testing.T) {
	const steps, before = 12, 6
	start := attnFADepthFloor - 1 - before // the first `before` positions run below the floor
	for _, c := range []struct{ heads, kvHeads, hd int }{{12, 2, 128}, {8, 2, 64}} {
		t.Run(fmt.Sprintf("hd%d-G%d", c.hd, c.heads/c.kvHeads), func(t *testing.T) {
			r := shallowFixture(t, c.heads, c.kvHeads, c.hd, 5)
			a := &metalResident{r: r, hidden: r.H}
			ids := make([]int, start+steps+1)
			for i := range ids {
				ids[i] = (i*7919 + 13) % 20000
			}
			embs := make([][]float32, 0, steps)
			for _, id := range ids[start : start+steps] {
				embs = append(embs, mc3Emb(r, id))
			}
			bind := func(slot int) {
				t.Helper()
				mc3Fill(t, r, slot, ids[:start])
				if err := r.useKVSlot(slot); err != nil {
					t.Fatal(err)
				}
			}
			next := func() []float32 { return slices.Clone(r.ForwardEmb(mc3Emb(r, ids[start+steps]), start+steps)) }
			decode := func(slot int) (rows [][]float32, after []float32) {
				bind(slot)
				for i, e := range embs {
					rows = append(rows, slices.Clone(r.ForwardEmb(e, start+i)))
				}
				return rows, next()
			}
			same := func(what string, got, want [][]float32) {
				t.Helper()
				for i := range got {
					if n := diffBits(got[i], want[i]); n != 0 {
						t.Errorf("%s: %d of %d logits differ from the synchronous forward at %d keys", what, n, r.V, start+i+1)
					}
				}
			}
			run := func(scope string, n int, want [][]float32, after []float32) {
				t.Helper()
				bind(1)
				var got [][]float32
				for i, e := range embs {
					lg, err := a.Forward(e, start+i)
					if err != nil {
						t.Fatal(err)
					}
					got = append(got, slices.Clone(lg))
				}
				r.stopExec()
				same(scope+": executor", got, want)
				bind(2)
				got = nil
				for i, e := range embs {
					got = append(got, mc3Step(t, r, []batchSeq{{slot: 2, pos: start + i, emb: e}})[0])
				}
				same(scope+": batched step", got, want)
				bind(3)
				got, err := a.ForwardN(embs[:n], start)
				if err != nil {
					t.Fatal(err)
				}
				same(scope+": ForwardN", got, want[:n])
				bind(4)
				if _, err := r.forwardVerifyArgmax(embs[:n], start, false, false); err != nil {
					t.Fatal(err)
				}
				for i := n; i < steps; i++ {
					r.ForwardEmb(embs[i], start+i)
				}
				same(scope+": after forwardVerifyArgmax", [][]float32{next()}, [][]float32{after})
			}
			plain, after := decode(0)
			run("plain", before, plain, after)
			leave := a.EnterExactAttention()
			exact, exactAfter := decode(0)
			same("the scope below the floor", exact[:before], plain[:before])
			run("exact scope", steps, exact, exactAfter)
			leave()

			r.decodeAttnFA = false
			old, _ := decode(0)
			r.decodeAttnFA = true
			if diffBits(old[0], plain[0]) == 0 {
				t.Error("the opted-out resident scores the same bits below the floor, so this test cannot see which kernel ran")
			}
		})
	}
}

// diffBits counts the elements of a and b whose bits differ.
func diffBits(a, b []float32) (n int) {
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			n++
		}
	}
	return n
}
