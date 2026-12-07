//go:build cuda && goinfer_testhooks

package kernels

import (
	"math"
	"math/rand"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
	"github.com/townsendmerino/goinfer/internal/runtime/inkling2"
)

// The Inkling 2 decode kernels (inkling2.cu) against the CPU reference's own functions (internal/runtime/inkling2), one kernel at a
// time on random inputs. The reference works in float64, so the comparison is by relative tolerance, not bits.

var (
	adInk2     = adMod{"inkling2", inkling2PTX}
	adInk2KV16 = adMod{"inkling2_kv16", inkling2KV16PTX}
)

func ink2Rand(rng *rand.Rand, n int, scale float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = (rng.Float32()*2 - 1) * scale
	}
	return v
}

// ink2Close fails t unless every got[i] is within tol of want[i], relative to the larger of |want[i]| and 1.
func ink2Close(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	worst, at := 0.0, -1
	for i := range got {
		d := math.Abs(float64(got[i])-float64(want[i])) / math.Max(math.Abs(float64(want[i])), 1)
		if d > worst || math.IsNaN(d) {
			worst, at = d, i
		}
	}
	if worst > tol || math.IsNaN(worst) {
		t.Errorf("%s: element %d is %g, want %g (relative error %.3g, tolerance %.3g)", what, at, got[at], want[at], worst, tol)
	}
}

func ink2I32(r *adRig, vals []int32) *gc.Buffer[int32] {
	r.t.Helper()
	b := mustAlloc[int32](r.t, r.cx, max(len(vals), 1))
	r.free = append(r.free, func() { b.Close() })
	if err := copyHtoD(r.bg, b, vals); err != nil {
		r.t.Fatalf("H2D: %v", err)
	}
	return b
}

func ink2F(v float32) gc.KernelArg { return gc.ArgValue(v) }

func TestInkling2Kernels_unitRMSAndMix(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(1))
	const H, rows = 96, 5
	src := ink2Rand(rng, rows*H, 3)
	dst := r.zeros(rows * H)
	r.launch(adInk2, "ink2_unit_rms_rows", adCfg(rows, 1, 1, 256, 0), gc.Arg(r.f32(src)), gc.Arg(dst), adI(H), ink2F(1e-6))
	want := make([]float32, rows*H)
	for i := range rows {
		inkling2.UnitRMS(want[i*H:(i+1)*H], src[i*H:(i+1)*H], 1e-6)
	}
	ink2Close(t, "unit_rms_rows", r.read(dst, rows*H), want, 1e-5)

	for _, nStates := range []int{1, 3, 17} {
		normed := make([][]float32, nStates)
		flat := make([]float32, 0, nStates*H)
		for j := range normed {
			normed[j] = make([]float32, H)
			inkling2.UnitRMS(normed[j], ink2Rand(rng, H, 2), 1e-6)
			flat = append(flat, normed[j]...)
		}
		for _, nq := range []int{1, 3} {
			queries := ink2Rand(rng, nq*H, 1)
			out := r.zeros(3 * H)
			rep := 0
			if nq == 1 {
				rep = 1
			}
			r.launch(adInk2, "ink2_depth_mix", adCfg(nq, 1, 1, 256, 0), gc.Arg(r.f32(queries)), gc.Arg(r.f32(flat)), gc.Arg(out), adI(H), adI(nStates),
				ink2F(float32(1/math.Sqrt(H))), adI(rep))
			want := make([]float32, nq*H)
			inkling2.Mix(want, queries, nq, normed, H)
			got := r.read(out, 3*H)
			ink2Close(t, "depth_mix", got[:nq*H], want, 1e-5)
			if rep == 1 {
				ink2Close(t, "depth_mix rep3 row 1", got[H:2*H], want, 1e-5)
				ink2Close(t, "depth_mix rep3 row 2", got[2*H:3*H], want, 1e-5)
			}
		}
	}
}

func TestInkling2Kernels_control(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(2))
	const H, rank = 64, 8
	x, m := ink2Rand(rng, H, 2), ink2Rand(rng, H, 2)
	down, gain, forget := ink2Rand(rng, rank*2*H, 0.2), ink2Rand(rng, H*rank, 0.5), ink2Rand(rng, H*rank, 0.5)
	want := append([]float32(nil), x...)
	inkling2.Control(want, m, down, gain, forget, rank, 1e-6)
	xb := r.f32(x)
	r.launch(adInk2, "ink2_control", adCfg(1, 1, 1, 256, 0), gc.Arg(xb), gc.Arg(r.f32(m)), gc.Arg(r.f32(down)), gc.Arg(r.f32(gain)), gc.Arg(r.f32(forget)), adI(H), adI(rank))
	ink2Close(t, "control", r.read(xb, H), want, 1e-4)

	// Split multi-SM path (ink2_control_down + ink2_control_apply).
	xb2 := r.f32(x)
	gb := r.zeros(rank)
	r.launch(adInk2, "ink2_control_down", adCfg(rank, 1, 1, 256, 0), gc.Arg(xb2), gc.Arg(r.f32(m)), gc.Arg(r.f32(down)), gc.Arg(gb), adI(H))
	r.launch(adInk2, "ink2_control_apply", adCfg((H+7)/8, 1, 1, 256, 0), gc.Arg(xb2), gc.Arg(r.f32(m)), gc.Arg(r.f32(gain)), gc.Arg(r.f32(forget)), gc.Arg(gb), adI(H), adI(rank))
	ink2Close(t, "control_split", r.read(xb2, H), want, 1e-4)
}

func TestInkling2Kernels_situBatchAndWSum(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(11))
	const topK, I, H = 4, 48, 64
	src := ink2Rand(rng, topK*2*I, 3)
	dst := r.zeros(topK * I)
	r.launch(adInk2, "ink2_situ_f32_batch", adCfg((I+255)/256, topK, 1, 256, 0), gc.Arg(r.f32(src)), gc.Arg(dst), adI(I), ink2F(2.5), ink2F(1.5), gc.ArgValue(uint32(0x3210)))
	wantAct := make([]float32, topK*I)
	for j := range topK {
		g := append([]float32(nil), src[j*2*I:j*2*I+I]...)
		u := src[j*2*I+I : j*2*I+2*I]
		inkling2.Situ(g, u, 2.5, 1.5)
		copy(wantAct[j*I:], g)
	}
	ink2Close(t, "situ_f32_batch", r.read(dst, topK*I), wantAct, 1e-5)

	parts := ink2Rand(rng, topK*H, 2)
	sumOut := r.zeros(H)
	r.launch(adInk2, "ink2_wsum", adCfg((H+255)/256, 1, 1, 256, 0), gc.Arg(r.f32(parts)), gc.Arg(sumOut), adI(H), adI(topK))
	wantSum := make([]float32, H)
	for j := range topK {
		for i := range H {
			wantSum[i] += parts[j*H+i]
		}
	}
	ink2Close(t, "wsum", r.read(sumOut, H), wantSum, 1e-6)
}

func TestInkling2Kernels_clipScale(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(3))
	const rows, d = 4, 16
	for _, c := range []struct {
		name     string
		hasScale bool
		tau      bool
		pos      int
		thr      float64
	}{{"plain", false, false, 0, 1}, {"scaled", true, false, 0, 1}, {"loose", true, false, 0, 1e6}, {"tau before the floor", false, true, 2, 1}, {"tau past the floor", true, true, 40, 2}} {
		x, sc := ink2Rand(rng, rows*d, 3), ink2Rand(rng, rows*d, 1.5)
		want := append([]float32(nil), x...)
		var scArg []float32
		if c.hasScale {
			scArg = sc
		}
		inkling2.Clip(want, scArg, d, c.thr)
		if c.tau {
			tau := float32(inkling2.LogScale(c.pos, 4, 0.7))
			for i := range want {
				want[i] *= tau
			}
		}
		xb := r.f32(x)
		has, tau := 0, 0
		if c.hasScale {
			has = 1
		}
		if c.tau {
			tau = 1
		}
		r.launch(adInk2, "ink2_clip_scale", adCfg(rows, 1, 1, 32, 0), gc.Arg(xb), gc.Arg(r.f32(sc)), adI(d), adI(has), ink2F(float32(c.thr)), adI(tau), adI(c.pos), ink2F(4), ink2F(0.7))
		ink2Close(t, "clip_scale "+c.name, r.read(xb, rows*d), want, 1e-5)
	}
}

func TestInkling2Kernels_convStep(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(4))
	for _, c := range []struct {
		name         string
		ch, k, heads int
		dyn          bool
	}{{"static", 24, 4, 0, false}, {"dynamic", 24, 4, 3, true}, {"k2", 8, 2, 2, true}} {
		taps := ink2Rand(rng, c.ch*c.k, 0.6)
		var dynVals []float32
		if c.dyn {
			dynVals = ink2Rand(rng, c.heads*c.k, 0.6)
		}
		var ref [][]float32
		win := r.zeros(max((c.k-1)*c.ch, 1))
		tapsB, dynB := r.f32(taps), r.f32(append(dynVals, 0))
		hw, has := max(c.ch/max(c.heads, 1), 1), 0
		div := float32(1 / math.Sqrt(float64(c.k+1)))
		if c.dyn {
			has, div = 1, float32(1/math.Sqrt(float64(2*c.k+1)))
		}
		for step := range 9 {
			x := ink2Rand(rng, c.ch, 2)
			want := append([]float32(nil), x...)
			inkling2.Conv(want, taps, c.k, dynVals, &ref)
			xb := r.f32(x)
			r.launch(adInk2, "ink2_conv_step", adCfg((c.ch+63)/64, 1, 1, 64, 0), gc.Arg(xb), gc.Arg(tapsB), gc.Arg(dynB), gc.Arg(win), adI(c.ch), adI(c.k), adI(hw), adI(has), ink2F(div))
			ink2Close(t, "conv_step "+c.name+" step "+itoa(step), r.read(xb, c.ch), want, 1e-5)
		}
	}
}

// ink2AttendCase runs ink2_kv_store for every key of a random sequence, then ink2_attend on the last position, and compares with
// inkling2.Attend over the same rows.
func ink2AttendCase(t *testing.T, name string, nH, nKV, hd, dRel, extent, window, nKeys int) {
	t.Helper()
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(int64(nKeys*131 + hd)))
	kvDim := nKV * hd
	keys, vals := ink2Rand(rng, nKeys*kvDim, 1), ink2Rand(rng, nKeys*kvDim, 1)
	q, gate := ink2Rand(rng, nH*hd, 1), ink2Rand(rng, nH*hd, 2)
	rel, sinks := ink2Rand(rng, nH*dRel, 1), ink2Rand(rng, nH, 1)
	relBias := ink2Rand(rng, extent*dRel, 1)
	scale := float32(1 / math.Sqrt(float64(hd)))

	blocks := (nKeys + 63) / 64
	table := make([]int32, blocks)
	for i := range table { // block i lives in pool block blocks-i: out of order, and never block 0, the null block
		table[i] = int32(blocks - i)
	}
	kc, vc := r.zeros((blocks+1)*64*kvDim), r.zeros((blocks+1)*64*kvDim)
	tb := ink2I32(r, table)
	for p := range nKeys {
		r.launch(adInk2, "ink2_kv_store", adCfg((kvDim+63)/64, 1, 1, 64, 0), gc.Arg(r.f32(keys[p*kvDim:(p+1)*kvDim])), gc.Arg(r.f32(vals[p*kvDim:(p+1)*kvDim])),
			gc.Arg(kc), gc.Arg(vc), gc.Arg(tb), adI(kvDim), adI(p))
	}
	out := r.zeros(nH * hd)
	r.launch(adInk2, "ink2_attend", adCfg(nH, 1, 1, 128, 0), gc.Arg(r.f32(q)), gc.Arg(kc), gc.Arg(vc), gc.Arg(r.f32(rel)), gc.Arg(r.f32(relBias)), gc.Arg(r.f32(sinks)),
		gc.Arg(r.f32(gate)), gc.Arg(out), adI(nH), adI(nKV), adI(hd), adI(dRel), adI(extent), adI(window), adI(nKeys), ink2F(scale), gc.Arg(tb))

	want := make([]float32, nH*hd)
	inkling2.Attend(inkling2.AttendParams{Heads: nH, KVHeads: nKV, HeadDim: hd, DRel: dRel, Extent: extent, Window: window, Scale: float64(scale)},
		want, q, keys, vals, kvDim, nKeys, 0, nKeys-1, rel, relBias, sinks)
	for i := range want {
		want[i] *= inkling2.Sigmoid(gate[i])
	}
	ink2Close(t, "attend "+name, r.read(out, nH*hd), want, 2e-4)
}

func TestInkling2Kernels_attend(t *testing.T) {
	ink2AttendCase(t, "one key", 4, 2, 16, 4, 8, 0, 1)
	ink2AttendCase(t, "short, full", 4, 2, 16, 4, 8, 0, 12)
	ink2AttendCase(t, "windowed, extent over window", 4, 2, 16, 4, 8, 4, 40)
	ink2AttendCase(t, "past a block boundary", 6, 3, 32, 8, 16, 0, 70)
	ink2AttendCase(t, "windowed across blocks", 6, 3, 32, 8, 16, 33, 130)
	ink2AttendCase(t, "past one score tile", 2, 1, 8, 4, 8, 0, 4200)
}

func TestInkling2Kernels_situQuant(t *testing.T) {
	r, _ := newAdRig(t)
	defer r.release()
	rng := rand.New(rand.NewSource(5))
	for _, n := range []int{16, 32, 300} {
		g, u := ink2Rand(rng, n, 6), ink2Rand(rng, n, 6)
		act := append([]float32(nil), g...)
		inkling2.Situ(act, u, 2.5, 1.5)
		var mx float32
		for _, v := range act {
			mx = max(mx, float32(math.Abs(float64(v))))
		}
		wantSc := mx / 127
		dq := mustAlloc[int8](t, r.cx, n)
		defer dq.Close()
		ds := r.zeros(1)
		r.launch(adInk2, "ink2_situ_quant", adCfg(1, 1, 1, 256, 0), gc.Arg(r.f32(g)), gc.Arg(r.f32(u)), gc.Arg(dq), gc.Arg(ds), adI(n), ink2F(2.5), ink2F(1.5))
		gotSc := r.read(ds, 1)[0]
		ink2Close(t, "situ scale", []float32{gotSc}, []float32{wantSc}, 1e-5)
		codes := make([]int8, n)
		if err := gc.CopyDtoH(r.bg, codes, dq); err != nil {
			t.Fatal(err)
		}
		for i, c := range codes {
			if d := math.Abs(float64(c) - math.Round(float64(act[i]/wantSc))); d > 1 {
				t.Errorf("situ code %d is %d, want %v (within one step)", i, c, act[i]/wantSc)
			}
		}
	}
}

// ink2AttendKV runs ink2_kv_store then ink2_attend from module m over keys and vals (a scrambled block table, the cache in m's element
// type) and returns the gated context.
func ink2AttendKV(t *testing.T, m adMod, half bool, nH, nKV, hd, dRel, extent, window, nKeys int, keys, vals, q, gate, rel, relBias, sinks []float32) []float32 {
	t.Helper()
	r, _ := newAdRig(t)
	defer r.release()
	kvDim := nKV * hd
	blocks := (nKeys + 63) / 64
	table := make([]int32, blocks)
	for i := range table {
		table[i] = int32(blocks - i)
	}
	var kc, vc gc.KernelArg
	if half {
		kb, vb := mustAlloc[uint16](t, r.cx, (blocks+1)*64*kvDim), mustAlloc[uint16](t, r.cx, (blocks+1)*64*kvDim)
		defer kb.Close()
		defer vb.Close()
		kc, vc = gc.Arg(kb), gc.Arg(vb)
	} else {
		kc, vc = gc.Arg(r.zeros((blocks+1)*64*kvDim)), gc.Arg(r.zeros((blocks+1)*64*kvDim))
	}
	tb := ink2I32(r, table)
	for p := range nKeys {
		r.launch(m, "ink2_kv_store", adCfg((kvDim+63)/64, 1, 1, 64, 0), gc.Arg(r.f32(keys[p*kvDim:(p+1)*kvDim])), gc.Arg(r.f32(vals[p*kvDim:(p+1)*kvDim])),
			kc, vc, gc.Arg(tb), adI(kvDim), adI(p))
	}
	out := r.zeros(nH * hd)
	r.launch(m, "ink2_attend", adCfg(nH, 1, 1, 128, 0), gc.Arg(r.f32(q)), kc, vc, gc.Arg(r.f32(rel)), gc.Arg(r.f32(relBias)), gc.Arg(r.f32(sinks)),
		gc.Arg(r.f32(gate)), gc.Arg(out), adI(nH), adI(nKV), adI(hd), adI(dRel), adI(extent), adI(window), adI(nKeys), ink2F(float32(1/math.Sqrt(float64(hd)))), gc.Arg(tb))
	return r.read(out, nH*hd)
}

// TestInkling2Kernels_kv16ExactInputIdentity: on K and V values that f16 holds exactly, the kv16 module's store and attention give the f32
// module's context bit for bit, at full and windowed attention, across blocks and past one score tile. The plant feeds the f32 module the
// unrounded values, which must differ, so the identity is not met by a kernel that ignores the cache.
func TestInkling2Kernels_kv16ExactInputIdentity(t *testing.T) {
	for _, c := range []struct {
		name                                     string
		nH, nKV, hd, dRel, extent, window, nKeys int
	}{
		{"one key", 4, 2, 16, 4, 8, 0, 1},
		{"past a block boundary", 6, 3, 32, 8, 16, 0, 70},
		{"windowed across blocks", 6, 3, 32, 8, 16, 33, 130},
		{"head dim 128", 8, 2, 128, 16, 64, 0, 300},
		{"past one score tile", 2, 1, 8, 4, 8, 0, 4200},
	} {
		rng := rand.New(rand.NewSource(int64(c.nKeys*7 + c.hd)))
		kvDim := c.nKV * c.hd
		raw, rawV := ink2Rand(rng, c.nKeys*kvDim, 1), ink2Rand(rng, c.nKeys*kvDim, 1)
		keys, vals := make([]float32, len(raw)), make([]float32, len(rawV))
		for i := range raw {
			keys[i], vals[i] = linalg.F16ToF32(wpack.F32ToF16(raw[i])), linalg.F16ToF32(wpack.F32ToF16(rawV[i]))
		}
		q, gate := ink2Rand(rng, c.nH*c.hd, 1), ink2Rand(rng, c.nH*c.hd, 2)
		rel, sinks := ink2Rand(rng, c.nH*c.dRel, 1), ink2Rand(rng, c.nH, 1)
		relBias := ink2Rand(rng, c.extent*c.dRel, 1)
		f32 := ink2AttendKV(t, adInk2, false, c.nH, c.nKV, c.hd, c.dRel, c.extent, c.window, c.nKeys, keys, vals, q, gate, rel, relBias, sinks)
		f16 := ink2AttendKV(t, adInk2KV16, true, c.nH, c.nKV, c.hd, c.dRel, c.extent, c.window, c.nKeys, keys, vals, q, gate, rel, relBias, sinks)
		nz, diff := 0, 0
		for i := range f32 {
			if f32[i] != 0 {
				nz++
			}
			if math.Float32bits(f32[i]) != math.Float32bits(f16[i]) {
				diff++
			}
		}
		if nz == 0 {
			t.Errorf("%s: the f32 context is all zero, the comparison is vacuous", c.name)
		}
		if diff != 0 {
			t.Errorf("%s: %d/%d context elements differ between the kv16 module and the f32 one on f16-exact K and V", c.name, diff, len(f32))
		}
		plant := ink2AttendKV(t, adInk2, false, c.nH, c.nKV, c.hd, c.dRel, c.extent, c.window, c.nKeys, raw, rawV, q, gate, rel, relBias, sinks)
		same := true
		for i := range plant {
			same = same && math.Float32bits(plant[i]) == math.Float32bits(f16[i])
		}
		if same {
			t.Errorf("%s: plant: the f32 module on unrounded K and V matched the kv16 context bit for bit, so the identity proves nothing", c.name)
		}
	}
}
