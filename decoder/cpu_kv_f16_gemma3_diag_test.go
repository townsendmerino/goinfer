//go:build goinfer_testhooks

package decoder

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestCPUKVF16Gemma3Diag is a mechanism search for the CPU f16 KV cache's mean-KL miss on Gemma 3 4B
// (docs/measurements/cpu-kv-f16-more-families-2026-12-12/README.md): one load, the f32-cache and f16-cache arms as shallow
// copies of it (the F1 gate's f1Arms), one prompt of held-out set B at K = 3,900. It prints, per scored position, each arm's
// KL against the reference; per layer, the residual's relative difference between the arms at the prompt and scored
// positions; per layer and KV head, the f32 cache's K/V magnitudes against f16's range; and the KL of the f32 arm decoded from
// its own post-prefill cache with chosen subsets of the stored rows rounded to f16. Nothing here is a gate: it asserts only
// that the arms reproduce the registered run's prompt KLs.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_PREFILL_GATE_PROMPTS=b go test -tags goinfer_testhooks -run '^TestCPUKVF16Gemma3Diag$' -v -timeout 3h ./decoder/
func TestCPUKVF16Gemma3Diag(t *testing.T) {
	testgate.RequireHeavy(t)
	label, promptFiles := PrefillGatePromptSet()
	if label != "b" {
		t.Fatalf("runs on held-out set B; GOINFER_PREFILL_GATE_PROMPTS selects set %q", label)
	}
	pi, _ := strconv.Atoi(cmpOrEnv("PT3B_PROMPT", "0"))
	const K = 3900
	home, _ := os.UserHomeDir()
	path := filepath.Join(home, "models", "gemma-3-4b-it")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no checkpoint at %s", path)
	}
	_, refTokens, refLogits, err := ReadPrefillReferenceForTest(filepath.Join(home, "goinfer-logs", "prefill-ref-b", fmt.Sprintf("G34B-K%d-p%d.bin", K, pi)))
	if err != nil {
		t.Fatal(err)
	}
	tk, err := loadRefTokenizer(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ids := PrefillGateProseIDsForTest(t, tk, promptFiles[pi], K)[:K]
	a32, a16 := *m, *m
	a32.kvH, a16.kvH = false, true
	nL, hidden := m.w.Arch.NumLayers, m.w.Arch.HiddenDim

	type arm struct {
		rows   [][]float32   // [scored pos][vocab]
		prompt [][]float32   // [layer][K*hidden], residual after the layer
		out    [][][]float32 // [scored pos][layer][hidden], residual after the layer
		ctx    [][][]float32 // [scored pos][layer][qDim], attention context
		cache  *KVCache
		snap   *KVCache // the cache right after prefill
		meanKL float64
		posKL  []float64
	}
	run := func(mm *Model, keepSnap bool) *arm {
		a := &arm{}
		cache := mm.NewCache(len(ids) + len(refTokens) + 8)
		all := make([]int, nL)
		for l := range all {
			all[l] = l
		}
		cache.SetCaptureLayersForTest(all)
		seed, err := mm.PrefillLogitsForTest(context.Background(), ids, cache)
		if err != nil {
			t.Fatalf("prefill: %v", err)
		}
		a.prompt = cache.CapturedForTest()
		cache.SetCaptureLayersForTest(nil)
		if keepSnap {
			a.snap = pt3bCloneCache(cache)
		}
		a.rows = [][]float32{slices.Clone(seed)}
		a.out, a.ctx = make([][][]float32, len(refTokens)), make([][][]float32, len(refTokens))
		for i := 1; i < len(refTokens); i++ {
			lg, c, err := mm.ForwardLayerCaptureLogitsForTest(refTokens[i-1], cache)
			if err != nil {
				t.Fatal(err)
			}
			a.rows = append(a.rows, lg)
			a.out[i], a.ctx[i] = c.Out, c.Ctx
		}
		a.cache = cache
		a.posKL = make([]float64, len(a.rows))
		for i := range a.rows {
			a.posKL[i] = KLDivergenceForTest(refLogits[i], a.rows[i])
			a.meanKL += a.posKL[i]
		}
		a.meanKL /= float64(len(a.rows))
		return a
	}
	e := run(&a32, true)
	fmt.Printf("[pt3b] f32 arm: meanKL=%.5f quant=%v pos=%d\n", e.meanKL, e.cache.c.Quant, e.cache.c.PosN)
	h := run(&a16, false)
	fmt.Printf("[pt3b] f16 arm: meanKL=%.5f quant=%v pos=%d\n", h.meanKL, h.cache.c.Quant, h.cache.c.PosN)
	if e.cache.c.Quant != kvqF32 || h.cache.c.Quant != kvqF16 {
		t.Fatalf("arms hold %v and %v; want f32 and f16", e.cache.c.Quant, h.cache.c.Quant)
	}

	// 1. Per scored position.
	fmt.Printf("[pt3b] per position: i ref_tok f32KL f16KL dKL KL(f32||f16) top1_f32 top1_f16\n")
	type pk struct {
		i int
		d float64
	}
	var byD []pk
	for i := range e.rows {
		d := h.posKL[i] - e.posKL[i]
		byD = append(byD, pk{i, d})
		fmt.Printf("[pt3b] pos %2d tok=%6d %.5f %.5f %+.5f %.5f %6d %6d\n", i, refTokens[i], e.posKL[i], h.posKL[i], d,
			KLDivergenceForTest(e.rows[i], h.rows[i]), argmaxF32(e.rows[i]), argmaxF32(h.rows[i]))
	}
	sort.Slice(byD, func(a, b int) bool { return byD[a].d > byD[b].d })
	var tot float64
	for _, p := range byD {
		tot += p.d
	}
	fmt.Printf("[pt3b] sum dKL=%.5f; top positions:", tot)
	for _, p := range byD[:8] {
		fmt.Printf(" %d(%+.4f)", p.i, p.d)
	}
	fmt.Println()

	// 2. Per layer: the residual's relative difference between the arms.
	isGlobal := func(l int) bool { return e.cache.c.Rings[l] == nil }
	bins := []int{0, 512, 1024, 2048, 3072, K}
	fmt.Printf("[pt3b] per layer residual rel diff ||h16-h32||/||h32||: layer type prompt[bins %v] scored(mean,max) ctx_scored(mean) top3pos\n", bins)
	top := []int{byD[0].i, byD[1].i, byD[2].i}
	for l := range nL {
		typ := "S"
		if isGlobal(l) {
			typ = "G"
		}
		var pb []string
		for b := 0; b+1 < len(bins); b++ {
			var num, den float64
			for p := bins[b]; p < bins[b+1]; p++ {
				n, d := diffNorm(h.prompt[l][p*hidden:(p+1)*hidden], e.prompt[l][p*hidden:(p+1)*hidden])
				num, den = num+n, den+d
			}
			pb = append(pb, fmt.Sprintf("%.2e", math.Sqrt(num/den)))
		}
		var sm, mx, cm float64
		var cnt int
		for i := 1; i < len(e.rows); i++ {
			n, d := diffNorm(h.out[i][l], e.out[i][l])
			r := math.Sqrt(n / d)
			sm, mx = sm+r, max(mx, r)
			n, d = diffNorm(h.ctx[i][l], e.ctx[i][l])
			cm += math.Sqrt(n / d)
			cnt++
		}
		var tp []string
		for _, i := range top {
			if i == 0 {
				continue
			}
			n, d := diffNorm(h.out[i][l], e.out[i][l])
			n2, d2 := diffNorm(h.ctx[i][l], e.ctx[i][l])
			tp = append(tp, fmt.Sprintf("%d:%.2e/%.2e", i, math.Sqrt(n/d), math.Sqrt(n2/d2)))
		}
		fmt.Printf("[pt3b] L%02d %s prompt %v scored %.2e %.2e ctx %.2e top %v\n", l, typ, pb, sm/float64(cnt), mx, cm/float64(cnt), tp)
	}

	// 3. The f32 cache's K/V against f16's range, per layer and KV head (global: every stored row; sliding: the ring's window).
	kvDim, hd := e.cache.c.KVDim, m.w.Arch.HeadDim
	nKV := kvDim / hd
	fmt.Printf("[pt3b] KV stats per layer/head: maxK maxV rmsK rmsV subnormK subnormV relRoundK relRoundV (stored f16 vs f32 rel diff K V)\n")
	for l := range nL {
		k, v, rows := pt3bRows(e.cache, l)
		for hh := range nKV {
			var mk, mv, sk, sv, rk, rv float64
			var subK, subV, n int
			for p := range rows {
				for j := hh * hd; j < (hh+1)*hd; j++ {
					x, y := float64(k[p*kvDim+j]), float64(v[p*kvDim+j])
					mk, mv = max(mk, math.Abs(x)), max(mv, math.Abs(y))
					sk, sv = sk+x*x, sv+y*y
					if x != 0 && math.Abs(x) < 6.103515625e-05 {
						subK++
					}
					if y != 0 && math.Abs(y) < 6.103515625e-05 {
						subV++
					}
					dx := float64(linalg.F16ToF32(linalg.F32ToF16(float32(x)))) - x
					dy := float64(linalg.F16ToF32(linalg.F32ToF16(float32(y)))) - y
					rk, rv = rk+dx*dx, rv+dy*dy
					n++
				}
			}
			fmt.Printf("[pt3b] KV L%02d h%d rows=%d maxK=%.3g maxV=%.3g rmsK=%.3g rmsV=%.3g subK=%d subV=%d relRoundK=%.2e relRoundV=%.2e\n",
				l, hh, rows, mk, mv, math.Sqrt(sk/float64(n)), math.Sqrt(sv/float64(n)), subK, subV, math.Sqrt(rk/sk), math.Sqrt(rv/sv))
		}
		k16, v16, _ := pt3bRows(h.cache, l)
		nk, dk := diffNorm(k16, k)
		nv, dv := diffNorm(v16, v)
		fmt.Printf("[pt3b] KV L%02d stored f16 vs f32: relK=%.2e relV=%.2e\n", l, math.Sqrt(nk/dk), math.Sqrt(nv/dv))
	}

	// 4. The f32 arm decoded from its post-prefill cache with a subset of the stored rows rounded to f16 (decode's own new rows
	// stay f32), against the reference and against the unrounded f32 arm.
	globals, slidings := []int{}, []int{}
	for l := range nL {
		if isGlobal(l) {
			globals = append(globals, l)
		} else {
			slidings = append(slidings, l)
		}
	}
	type variant struct {
		name   string
		layers []int
		k, v   bool
		lo, hi int // positions rounded, [lo, hi)
	}
	allL := append(slices.Clone(globals), slidings...)
	vs := []variant{
		{"none", nil, true, true, 0, K},
		{"all", allL, true, true, 0, K},
		{"global", globals, true, true, 0, K},
		{"sliding", slidings, true, true, 0, K},
		{"allK", allL, true, false, 0, K},
		{"allV", allL, false, true, 0, K},
		{"globalK", globals, true, false, 0, K},
		{"globalV", globals, false, true, 0, K},
		{"global_pos<2876", globals, true, true, 0, K - 1024},
		{"global_pos>=2876", globals, true, true, K - 1024, K},
	}
	for _, g := range globals {
		vs = append(vs, variant{fmt.Sprintf("L%d", g), []int{g}, true, true, 0, K})
	}
	for _, vr := range vs {
		c := pt3bCloneCache(e.snap)
		for _, l := range vr.layers {
			pt3bRoundRows(c, l, vr.k, vr.v, vr.lo, vr.hi)
		}
		var kl, klE float64
		var perPos []string
		for i := range refTokens {
			var lg []float32
			if i == 0 {
				lg = e.rows[0]
			} else {
				lg, err = a32.forward(refTokens[i-1], c)
				if err != nil {
					t.Fatal(err)
				}
			}
			k := KLDivergenceForTest(refLogits[i], lg)
			kl += k
			klE += KLDivergenceForTest(e.rows[i], lg)
			if slices.Contains(top, i) {
				perPos = append(perPos, fmt.Sprintf("%d:%.4f", i, k))
			}
		}
		n := float64(len(refTokens))
		fmt.Printf("[pt3b] variant %-18s meanKL(ref)=%.5f ratio_vs_f32=%.4f meanKL(f32||v)=%.6f top %v\n", vr.name, kl/n, kl/n/e.meanKL, klE/n, perPos)
	}
	// The registered run's prompt-1 KLs: the arms here must be those arms.
	if pi == 0 && (math.Abs(e.meanKL-0.05487) > 5e-6 || math.Abs(h.meanKL-0.31638) > 5e-6) {
		t.Errorf("arms do not reproduce the registered prompt-1 KLs: f32 %.5f (want 0.05487), f16 %.5f (want 0.31638)", e.meanKL, h.meanKL)
	}
}

func cmpOrEnv(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

// diffNorm returns ||a-b||² and ||b||².
func diffNorm(a, b []float32) (num, den float64) {
	for i := range b {
		d := float64(a[i]) - float64(b[i])
		num += d * d
		den += float64(b[i]) * float64(b[i])
	}
	return num, den
}

// pt3bRows returns layer l's stored K and V rows as f32, compact, and how many: every row of a global layer, the window of a
// ring (in slot order).
func pt3bRows(c *KVCache, l int) (k, v []float32, rows int) {
	cc := &c.c
	if r := cc.Rings[l]; r != nil {
		rows = min(r.Count, r.W)
		n := rows * r.Stride
		if r.KH != nil {
			k, v = make([]float32, n), make([]float32, n)
			linalg.F16ToF32Slice(k, r.KH[:n])
			linalg.F16ToF32Slice(v, r.VH[:n])
			return k, v, rows
		}
		return r.K[:n], r.V[:n], rows
	}
	st := cc.Stride[l]
	if cc.Quant == kvqF16 {
		rows = len(cc.KeysH[l]) / st
		k, v = make([]float32, rows*cc.KVDim), make([]float32, rows*cc.KVDim)
		for p := range rows {
			linalg.F16ToF32Slice(k[p*cc.KVDim:(p+1)*cc.KVDim], cc.KeysH[l][p*st:p*st+cc.KVDim])
			linalg.F16ToF32Slice(v[p*cc.KVDim:(p+1)*cc.KVDim], cc.ValsH[l][p*st:p*st+cc.KVDim])
		}
		return k, v, rows
	}
	rows = len(cc.KeysBuf[l]) / st
	if st == cc.KVDim {
		return cc.KeysBuf[l][:rows*st], cc.ValsBuf[l][:rows*st], rows
	}
	k, v = make([]float32, rows*cc.KVDim), make([]float32, rows*cc.KVDim)
	for p := range rows {
		copy(k[p*cc.KVDim:], cc.KeysBuf[l][p*st:p*st+cc.KVDim])
		copy(v[p*cc.KVDim:], cc.ValsBuf[l][p*st:p*st+cc.KVDim])
	}
	return k, v, rows
}

// pt3bCloneCache deep-copies an f32 or f16 cache's attention rows (global layers and rings); scratch is shared.
func pt3bCloneCache(c *KVCache) *KVCache {
	n := *c
	cc := &n.c
	cc.KeysBuf, cc.ValsBuf = make([][]float32, len(c.c.KeysBuf)), make([][]float32, len(c.c.ValsBuf))
	for l := range c.c.KeysBuf {
		cc.KeysBuf[l] = slices.Grow(slices.Clone(c.c.KeysBuf[l]), 128*c.c.KVDim)
		cc.ValsBuf[l] = slices.Grow(slices.Clone(c.c.ValsBuf[l]), 128*c.c.KVDim)
	}
	if c.c.KeysH != nil {
		cc.KeysH, cc.ValsH = make([][]uint16, len(c.c.KeysH)), make([][]uint16, len(c.c.ValsH))
		for l := range c.c.KeysH {
			cc.KeysH[l] = slices.Grow(slices.Clone(c.c.KeysH[l]), 128*c.c.KVDim)
			cc.ValsH[l] = slices.Grow(slices.Clone(c.c.ValsH[l]), 128*c.c.KVDim)
		}
	}
	cc.Stride = slices.Clone(c.c.Stride)
	cc.Rings = make([]*cpuengine.Ring, len(c.c.Rings))
	for l, r := range c.c.Rings {
		if r == nil {
			continue
		}
		nr := *r
		nr.K, nr.V, nr.KH, nr.VH = slices.Clone(r.K), slices.Clone(r.V), slices.Clone(r.KH), slices.Clone(r.VH)
		cc.Rings[l] = &nr
	}
	return &n
}

// pt3bRoundRows rounds layer l's stored f32 rows of absolute positions [lo, hi) to f16 in place: K, V or both. A ring rounds
// the positions it still holds, in both its copies.
func pt3bRoundRows(c *KVCache, l int, doK, doV bool, lo, hi int) {
	cc := &c.c
	round := func(x []float32) {
		for i, f := range x {
			x[i] = linalg.F16ToF32(linalg.F32ToF16(f))
		}
	}
	if r := cc.Rings[l]; r != nil {
		for p := max(lo, r.Count-r.W); p < min(hi, r.Count); p++ {
			for _, base := range []int{0, r.W} {
				o := (base + p%r.W) * r.Stride
				if o+r.Stride > len(r.K) {
					continue
				}
				if doK {
					round(r.K[o : o+r.Stride])
				}
				if doV {
					round(r.V[o : o+r.Stride])
				}
			}
		}
		return
	}
	st := cc.Stride[l]
	for p := lo; p < min(hi, len(cc.KeysBuf[l])/st); p++ {
		if doK {
			round(cc.KeysBuf[l][p*st : p*st+cc.KVDim])
		}
		if doV {
			round(cc.ValsBuf[l][p*st : p*st+cc.KVDim])
		}
	}
}

// TestCPUKVF16Gemma3NoiseControl is the control for TestCPUKVF16Gemma3Diag: the same prompt's f32-cache and f16-cache arms,
// loaded once without and once per seed with GOINFER_NORM_ULP_NOISE (a ±1 f32 ULP nudge to every norm vector, far below f16's
// rounding), printing each arm's mean KL and, at the rows past the reference's first <end_of_turn>, the KL and the
// probabilities the reference and the arm give its three candidate tokens.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_PREFILL_GATE_PROMPTS=b go test -tags goinfer_testhooks -run '^TestCPUKVF16Gemma3NoiseControl$' -v -timeout 3h ./decoder/
func TestCPUKVF16Gemma3NoiseControl(t *testing.T) {
	testgate.RequireHeavy(t)
	label, promptFiles := PrefillGatePromptSet()
	if label != "b" {
		t.Fatalf("runs on held-out set B; GOINFER_PREFILL_GATE_PROMPTS selects set %q", label)
	}
	pi, _ := strconv.Atoi(cmpOrEnv("PT3B_PROMPT", "0"))
	const K = 3900
	home, _ := os.UserHomeDir()
	path := filepath.Join(home, "models", "gemma-3-4b-it")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no checkpoint at %s", path)
	}
	_, refTokens, refLogits, err := ReadPrefillReferenceForTest(filepath.Join(home, "goinfer-logs", "prefill-ref-b", fmt.Sprintf("G34B-K%d-p%d.bin", K, pi)))
	if err != nil {
		t.Fatal(err)
	}
	tk, err := loadRefTokenizer(path)
	if err != nil {
		t.Fatal(err)
	}
	ids := PrefillGateProseIDsForTest(t, tk, promptFiles[pi], K)[:K]
	cands := []int{106, 107, 108} // <end_of_turn>, "\n", "\n\n"
	watch := []int{32, 33, 34, 35, 36}
	probs := func(lg []float32) []float64 {
		mx := lg[0]
		for _, x := range lg {
			mx = max(mx, x)
		}
		var z float64
		for _, x := range lg {
			z += math.Exp(float64(x - mx))
		}
		out := make([]float64, len(cands))
		for j, c := range cands {
			out[j] = math.Exp(float64(lg[c]-mx)) / z
		}
		return out
	}
	for _, i := range watch {
		fmt.Printf("[pt3b-ctl] ref row %d tok=%d p(106,107,108)=%.4g\n", i, refTokens[i], probs(refLogits[i]))
	}
	for seed := range strings.SplitSeq(cmpOrEnv("PT3B_SEEDS", "none,1,2,3,4"), ",") {
		if seed == "none" {
			os.Unsetenv("GOINFER_NORM_ULP_NOISE")
		} else {
			t.Setenv("GOINFER_NORM_ULP_NOISE", seed)
		}
		m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
		if err != nil {
			t.Fatal(err)
		}
		a32, a16 := *m, *m
		a32.kvH, a16.kvH = false, true
		for _, arm := range []struct {
			name string
			mm   *Model
		}{{"f32", &a32}, {"f16", &a16}} {
			rows, cache := cpuKVArm(t, arm.mm, ids, refTokens)
			var kl float64
			pos := make([]float64, len(rows))
			for i := range rows {
				pos[i] = KLDivergenceForTest(refLogits[i], rows[i])
				kl += pos[i]
			}
			agree, _ := TeacherForcedTop1AgreementForTest(rows, refTokens)
			fmt.Printf("[pt3b-ctl] seed=%s %s quant=%v meanKL=%.5f meanKL_without_rows35_36=%.5f agree=%.1f%%\n", seed, arm.name, cache.c.Quant,
				kl/float64(len(rows)), (kl-pos[35]-pos[36])/float64(len(rows)-2), agree*100)
			for _, i := range watch {
				fmt.Printf("[pt3b-ctl] seed=%s %s row %d KL=%.5f top1=%d p(106,107,108)=%.4g\n", seed, arm.name, i, pos[i], argmaxF32(rows[i]), probs(rows[i]))
			}
		}
		m.Close()
	}
}
