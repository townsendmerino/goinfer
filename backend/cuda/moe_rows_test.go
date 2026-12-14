//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/decoder"
)

// The grouped expert kernels' gates (moe_rows.cu): every output is the per-pair kernels' value bit for bit.
//
//	go test -count=1 -timeout 10m -tags 'cuda goinfer_testhooks' -run '^TestMoERows_' -v ./cuda/

// TestMoERows_kernelsEqualPerPair: gemv_w4a8_moe_rows and glu_quant_rows against gemv_w4a8_moe and glu_quant, one launch per pair, at the geometry of
// Mellum2.1's experts (gate||up 1792 x 2304, down 2304 x 896: 288 and 112 words, so both the 64-word main loop and a ragged tail run), a tiny K that
// is only the tail, pair counts around the tile (1, 7, 8, 9, 37), permuted activation rows and a permuted output index.
func TestMoERows_kernelsEqualPerPair(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	cx, err := dev.Primary()
	if err != nil {
		t.Skipf("primary ctx: %v", err)
	}
	defer cx.Close()
	bg := context.Background()
	moeMod, err := cx.LoadModule(moePTX)
	if err != nil {
		t.Fatal(err)
	}
	fnOld, err := moeMod.Function("gemv_w4a8_moe")
	if err != nil {
		t.Fatal(err)
	}
	glueMod, err := cx.LoadModule(gluePTX)
	if err != nil {
		t.Fatal(err)
	}
	fnGluOld, err := glueMod.Function("glu_quant")
	if err != nil {
		t.Fatal(err)
	}
	rowsMod, err := cx.LoadModule(moeRowsPTX)
	if err != nil {
		t.Fatal(err)
	}
	fnRows, err := rowsMod.Function("gemv_w4a8_moe_rows")
	if err != nil {
		t.Fatal(err)
	}
	fnGluRows, err := rowsMod.Function("glu_quant_rows")
	if err != nil {
		t.Fatal(err)
	}
	stream := mustStream(t, cx)
	var rng uint32 = 20261019
	next := func() uint32 { rng = rng*1664525 + 1013904223; return rng }
	sync := func() {
		t.Helper()
		if e := stream.Synchronize(bg); e != nil {
			t.Fatal(e)
		}
	}

	checked := 0
	for _, g := range []struct{ N, K int }{{1792, 2304}, {2304, 896}, {40, 96}, {37, 2048}, {130, 512}} {
		const nSlots, slot = 3, 1
		kw, kg := g.K/8, g.K/32
		mats := make([]linalg.WeightMat, nSlots)
		ptrs := make([]*linalg.WeightMat, nSlots)
		for e := range mats {
			f := make([]float32, g.N*g.K)
			for i := range f {
				f[i] = float32(int32(next()>>8)%2000-1000) / 700
			}
			mats[e] = linalg.QuantizeInt4(f, g.N, g.K, 32)
			ptrs[e] = &mats[e]
		}
		stack, err := packWeightStack(ptrs...)
		if err != nil {
			t.Fatal(err)
		}
		// the stack has nSlots*N rows; the kernels index slot*N + row
		dW, dGs := mustAlloc[uint32](t, cx, len(stack.wpk)), mustAlloc[uint16](t, cx, len(stack.ws16))
		dSlot := mustAlloc[uint32](t, cx, 1)
		for _, e := range []error{gc.CopyHtoD(bg, dW, stack.wpk), gc.CopyHtoD(bg, dGs, stack.ws16), gc.CopyHtoD(bg, dSlot, []uint32{slot})} {
			if e != nil {
				t.Fatal(e)
			}
		}
		const nRows = 50
		aWords := 2 * kw
		act := make([]int32, nRows*aWords)
		for i := range act {
			var p int32
			for b := range 4 {
				p |= (int32(int8(next()>>24)) & 0xff) << (8 * uint(b))
			}
			act[i] = p
		}
		scale := make([]float32, nRows)
		for i := range scale {
			scale[i] = float32(next()>>10%1000+1) / 40000
		}
		dA, dSc := mustAlloc[int32](t, cx, len(act)), mustAlloc[float32](t, cx, nRows)
		for _, e := range []error{gc.CopyHtoD(bg, dA, act), gc.CopyHtoD(bg, dSc, scale)} {
			if e != nil {
				t.Fatal(e)
			}
		}
		// per-row copies for the reference launches (the old kernel takes whole buffers)
		rowA := make([]*gc.Buffer[int32], nRows)
		rowS := make([]*gc.Buffer[float32], nRows)
		for r := range nRows {
			rowA[r], rowS[r] = mustAlloc[int32](t, cx, aWords), mustAlloc[float32](t, cx, 1)
			if e := gc.CopyHtoD(bg, rowA[r], act[r*aWords:(r+1)*aWords]); e != nil {
				t.Fatal(e)
			}
			if e := gc.CopyHtoD(bg, rowS[r], scale[r:r+1]); e != nil {
				t.Fatal(e)
			}
		}
		for _, nP := range []int{1, 7, 8, 9, 37} {
			aIdx, dIdx := make([]uint32, nP), make([]uint32, nP)
			perm := make([]uint32, nP)
			for i := range perm {
				perm[i] = uint32(i)
			}
			for i := nP - 1; i > 0; i-- {
				j := int(next() % uint32(i+1))
				perm[i], perm[j] = perm[j], perm[i]
			}
			for p := range nP {
				aIdx[p] = next() % nRows // repeats allowed: two pairs may share an activation row
				dIdx[p] = perm[p]
			}
			dAIdx, dDIdx := mustAlloc[uint32](t, cx, nP), mustAlloc[uint32](t, cx, nP)
			dOut := mustAlloc[float32](t, cx, nP*g.N)
			for _, e := range []error{gc.CopyHtoD(bg, dAIdx, aIdx), gc.CopyHtoD(bg, dDIdx, dIdx)} {
				if e != nil {
					t.Fatal(e)
				}
			}
			if e := cx.Synchronize(bg); e != nil {
				t.Fatal(e)
			}
			if e := fnRows.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32((g.N + 8*moeRowsWR - 1) / (8 * moeRowsWR)), GridY: uint32((nP + moeRowsTile - 1) / moeRowsTile), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				gc.Arg(dW), gc.Arg(dA), gc.Arg(dGs), gc.Arg(dSc), gc.Arg(dSlot), gc.ArgValue(int32(g.N)), gc.ArgValue(int32(kw)), gc.ArgValue(int32(kg)),
				gc.Arg(dAIdx), gc.Arg(dDIdx), gc.ArgValue(int32(nP)), gc.Arg(dOut)); e != nil {
				t.Fatal(e)
			}
			sync()
			got := make([]float32, nP*g.N)
			if e := gc.CopyDtoH(bg, got, dOut); e != nil {
				t.Fatal(e)
			}
			distinct := map[uint32]bool{}
			for p := range nP {
				dRef := mustAlloc[float32](t, cx, g.N)
				if e := fnOld.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32((g.N + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
					gc.Arg(dW), gc.Arg(rowA[aIdx[p]]), gc.Arg(dGs), gc.Arg(rowS[aIdx[p]]), gc.Arg(dSlot), gc.ArgValue(int32(0)), gc.ArgValue(int32(g.N)),
					gc.ArgValue(int32(g.N)), gc.ArgValue(int32(kw)), gc.ArgValue(int32(kg)), gc.Arg(dRef)); e != nil {
					t.Fatal(e)
				}
				sync()
				want := make([]float32, g.N)
				if e := gc.CopyDtoH(bg, want, dRef); e != nil {
					t.Fatal(e)
				}
				dRef.Close()
				for i, w := range want {
					distinct[math.Float32bits(w)] = true
					if gv := got[int(dIdx[p])*g.N+i]; math.Float32bits(gv) != math.Float32bits(w) {
						t.Fatalf("N=%d K=%d pairs=%d pair %d row %d: grouped %v, per-pair %v", g.N, g.K, nP, p, i, gv, w)
					}
				}
				checked++
			}
			if len(distinct) < g.N/2 {
				t.Fatalf("VOID: N=%d K=%d: the reference holds only %d distinct values, the comparison proves nothing", g.N, g.K, len(distinct))
			}
			dAIdx.Close()
			dDIdx.Close()
			dOut.Close()
		}

		// glu_quant_rows against glu_quant, per row, for both activations
		if g.K == 2304 {
			inter := 896
			gu := 2 * inter
			for _, act := range []int32{0, 1} {
				const nP = 21
				buf := make([]float32, nP*gu)
				for i := range buf {
					buf[i] = float32(int32(next()>>8)%4000-2000) / 300
				}
				dBuf := mustAlloc[float32](t, cx, len(buf))
				dQ, dS, dScr := mustAlloc[int32](t, cx, nP*inter/4), mustAlloc[float32](t, cx, nP), mustAlloc[float32](t, cx, nP*inter)
				if e := gc.CopyHtoD(bg, dBuf, buf); e != nil {
					t.Fatal(e)
				}
				if e := cx.Synchronize(bg); e != nil {
					t.Fatal(e)
				}
				if e := fnGluRows.LaunchOn(bg, stream, gc.LaunchConfig{GridX: nP, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 32 * 4},
					gc.Arg(dBuf), gc.ArgValue(int32(gu)), gc.ArgValue(int32(0)), gc.ArgValue(int32(inter)), gc.ArgValue(int32(inter)), gc.ArgValue(act),
					gc.Arg(dQ), gc.Arg(dS), gc.Arg(dScr)); e != nil {
					t.Fatal(e)
				}
				sync()
				gotQ, gotS := make([]int32, nP*inter/4), make([]float32, nP)
				if e := gc.CopyDtoH(bg, gotQ, dQ); e != nil {
					t.Fatal(e)
				}
				if e := gc.CopyDtoH(bg, gotS, dS); e != nil {
					t.Fatal(e)
				}
				for p := range nP {
					rowBuf := mustAlloc[float32](t, cx, gu)
					rq, rs, rscr := mustAlloc[int32](t, cx, inter/4), mustAlloc[float32](t, cx, 1), mustAlloc[float32](t, cx, inter)
					if e := gc.CopyHtoD(bg, rowBuf, buf[p*gu:(p+1)*gu]); e != nil {
						t.Fatal(e)
					}
					if e := cx.Synchronize(bg); e != nil {
						t.Fatal(e)
					}
					if e := fnGluOld.LaunchOn(bg, stream, gc.LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: uint32(glueQuantThreads), BlockY: 1, BlockZ: 1, SharedMemBytes: uint32(glueQuantThreads * 4)},
						gc.Arg(rowBuf), gc.Arg(rowBuf), gc.ArgValue(int32(0)), gc.ArgValue(int32(inter)), gc.ArgValue(int32(inter)), gc.ArgValue(act),
						gc.Arg(rq), gc.Arg(rs), gc.Arg(rscr)); e != nil {
						t.Fatal(e)
					}
					sync()
					wantQ, wantS := make([]int32, inter/4), make([]float32, 1)
					if e := gc.CopyDtoH(bg, wantQ, rq); e != nil {
						t.Fatal(e)
					}
					if e := gc.CopyDtoH(bg, wantS, rs); e != nil {
						t.Fatal(e)
					}
					if math.Float32bits(gotS[p]) != math.Float32bits(wantS[0]) {
						t.Fatalf("act %d row %d: glu_quant_rows scale %v, glu_quant %v", act, p, gotS[p], wantS[0])
					}
					for i, w := range wantQ {
						if gotQ[p*inter/4+i] != w {
							t.Fatalf("act %d row %d word %d: glu_quant_rows %#x, glu_quant %#x", act, p, i, gotQ[p*inter/4+i], w)
						}
					}
					rowBuf.Close()
					rq.Close()
					rs.Close()
					rscr.Close()
					checked++
				}
				dBuf.Close()
				dQ.Close()
				dS.Close()
				dScr.Close()
			}
		}
		for r := range nRows {
			rowA[r].Close()
			rowS[r].Close()
		}
		dW.Close()
		dGs.Close()
		dSlot.Close()
		dA.Close()
		dSc.Close()
	}
	t.Logf("%d (pair or row) outputs sets bit-identical to the per-pair kernels", checked)
}

// moeRowsResidual loads dir with C' staging on 3 slots (fewer than the experts, so the cache evicts), runs the expert-major prefill and returns every prompt
// row's f32 residual. grouped picks the grouped kernels or the per-pair launches; it reports how many layers took the grouped path.
func moeRowsResidual(t *testing.T, dir string, grouped bool, M int) ([][]float32, int64) {
	t.Helper()
	t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "1")
	t.Setenv("GOINFER_MOE_CACHE_SLOTS", "3")
	t.Setenv("GOINFER_CUDA_MOE_EXPERT_MAJOR", "1")
	mc, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Skipf("cuda load: %v", err)
	}
	defer mc.Close()
	r, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok || !r.cacheExperts {
		t.Skip("the C' resident did not engage")
	}
	if batched, why := r.PrefillPath(); !batched {
		t.Skipf("batched prefill declined: %s", why)
	}
	r.moeRowsOff = !grouped
	_, _, _, _, _, _, vocab := mc.Dims()
	embs := make([][]float32, M)
	var s uint32 = 4242
	for i := range embs {
		s = s*1664525 + 1013904223
		embs[i] = slices.Clone(mc.EmbedResidentForTest(int(s>>8) % (vocab - 1)))
	}
	before := cudaMoeRowsRuns
	rows, err := r.ResidualAll(context.Background(), embs, 0)
	if err != nil {
		t.Fatalf("ResidualAll: %v", err)
	}
	return rows, cudaMoeRowsRuns - before
}

func residualDiff(a, b [][]float32) (diff, total int) {
	for m := range a {
		for i := range a[m] {
			total++
			if math.Float32bits(a[m][i]) != math.Float32bits(b[m][i]) {
				diff++
			}
		}
	}
	return
}

// TestMoERows_residualIdenticalToPerPair: with the cache evicting, every prompt row's residual after the last layer is the same bits whether the experts run
// as grouped launches or as per-pair launches, at prompt lengths around the 8-pair tile (the pairs per expert are about M*topK/8). The per-pair path is held
// to the per-row path and to the fully resident build by TestMoEExpertMajorCUDA_residualIdentical.
func TestMoERows_residualIdenticalToPerPair(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	for _, dir := range []string{"../../testdata/qwen3moe-tiny", "../../testdata/qwen3moe-tiny-k3"} {
		for _, M := range []int{5, 40, 133} {
			if _, err := os.Stat(dir); err != nil {
				t.Skipf("no fixture at %s", dir)
			}
			per, ranPer := moeRowsResidual(t, dir, false, M)
			grp, ranGrp := moeRowsResidual(t, dir, true, M)
			if ranPer != 0 || ranGrp == 0 {
				t.Fatalf("%s M=%d: grouped layers: %d with the grouped path off, %d with it on: the arms are not the ones named", dir, M, ranPer, ranGrp)
			}
			if len(per) != len(grp) || len(per) == 0 {
				t.Fatalf("%s M=%d: rows %d vs %d", dir, M, len(per), len(grp))
			}
			if d, n := residualDiff(per, grp); d != 0 {
				t.Errorf("%s M=%d: grouped differs from per-pair on %d of %d residual elements", dir, M, d, n)
			} else {
				t.Logf("%s M=%d: grouped == per-pair on all %d residual elements (%d grouped layers)", dir, M, n, ranGrp)
			}
		}
	}
}

// TestMoERows_plantedRankSwapIsCaught: the identity gate above must be able to go red. With each pair's output filed under the wrong rank the residuals
// must differ from the per-pair path's; if they did not, TestMoERows_residualIdenticalToPerPair would pass on a grouped path with broken indexing.
func TestMoERows_plantedRankSwapIsCaught(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	const dir = "../../testdata/qwen3moe-tiny-k3"
	if _, err := os.Stat(dir); err != nil {
		t.Skipf("no fixture at %s", dir)
	}
	per, _ := moeRowsResidual(t, dir, false, 40)
	moeRowsPlantRankSwapForTest = true
	defer func() { moeRowsPlantRankSwapForTest = false }()
	bad, ran := moeRowsResidual(t, dir, true, 40)
	if ran == 0 {
		t.Fatal("VOID: the grouped path never ran")
	}
	if d, n := residualDiff(per, bad); d == 0 {
		t.Errorf("VOID: with every pair filed under the wrong rank the residuals still equal the per-pair path's (%d elements), so the identity gate cannot see an indexing fault", n)
	} else {
		t.Logf("planted rank swap: %d of %d residual elements differ, as they must", d, n)
	}
}

// TestMoERows_routerEqualsPerRow: gemv_f32_a8_rows and moe_route_rows against gemv_f32_a8 and moe_route (moe.ptx), one launch a
// row: every logit, routed expert id and routing weight, bit for bit, for softmax and sigmoid scoring, a selection bias,
// renormalized and scaled weights and group-limited routing, at expert counts on and off the block width.
func TestMoERows_routerEqualsPerRow(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	cx, err := dev.Primary()
	if err != nil {
		t.Skipf("primary ctx: %v", err)
	}
	defer cx.Close()
	bg := context.Background()
	fn := func(ptx []byte, name string) *gc.Function {
		t.Helper()
		mod, err := cx.LoadModule(ptx)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { mod.Close() })
		f, err := mod.Function(name)
		if err != nil {
			t.Fatal(err)
		}
		return f
	}
	fnGemv, fnRoute := fn(moePTX, "gemv_f32_a8"), fn(moePTX, "moe_route")
	fnGemvRows, fnRouteRows := fn(moeRowsPTX, "gemv_f32_a8_rows"), fn(moeRowsPTX, "moe_route_rows")
	stream := mustStream(t, cx)
	var rng uint32 = 20261209
	next := func() uint32 { rng = rng*1664525 + 1013904223; return rng }
	must := func(e error) {
		t.Helper()
		if e != nil {
			t.Fatal(e)
		}
	}
	sync := func() { t.Helper(); must(stream.Synchronize(bg)); must(cx.Synchronize(bg)) }

	const M = 37
	type routeCfg struct {
		k, sigmoid, norm int32
		scale            float32
		nGroup, topkG    int32
		bias             bool
	}
	logitsChecked, routesChecked := 0, 0
	for _, g := range []struct{ nE, K int }{{256, 2048}, {128, 896}, {60, 96}} {
		w := make([]float32, g.nE*g.K)
		for i := range w {
			w[i] = float32(int32(next()>>8)%2000-1000) / 9000
		}
		aWords := g.K / 4
		act := make([]int32, M*aWords)
		for i := range act {
			var p int32
			for b := range 4 {
				p |= (int32(int8(next()>>24)) & 0xff) << (8 * uint(b))
			}
			act[i] = p
		}
		scale := make([]float32, M)
		for i := range scale {
			scale[i] = float32(next()>>10%1000+1) / 40000
		}
		dW, dA, dSc := mustAlloc[float32](t, cx, len(w)), mustAlloc[int32](t, cx, len(act)), mustAlloc[float32](t, cx, M)
		must(gc.CopyHtoD(bg, dW, w))
		must(gc.CopyHtoD(bg, dA, act))
		must(gc.CopyHtoD(bg, dSc, scale))
		dLogits := mustAlloc[float32](t, cx, M*g.nE)
		sync()
		must(fnGemvRows.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32(g.nE), GridY: M, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			gc.Arg(dW), gc.Arg(dA), gc.Arg(dSc), gc.ArgValue(int32(g.nE)), gc.ArgValue(int32(g.K)), gc.Arg(dLogits)))
		sync()
		got := make([]float32, M*g.nE)
		must(gc.CopyDtoH(bg, got, dLogits))
		// The per-row reference logits, kept on the device row by row for the route reference below.
		rowLogits := make([]*gc.Buffer[float32], M)
		distinct := map[uint32]bool{}
		for m := range M {
			rA, rS := mustAlloc[int32](t, cx, aWords), mustAlloc[float32](t, cx, 1)
			rowLogits[m] = mustAlloc[float32](t, cx, g.nE)
			must(gc.CopyHtoD(bg, rA, act[m*aWords:(m+1)*aWords]))
			must(gc.CopyHtoD(bg, rS, scale[m:m+1]))
			sync()
			must(fnGemv.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32(g.nE), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
				gc.Arg(dW), gc.Arg(rA), gc.Arg(rS), gc.ArgValue(int32(g.nE)), gc.ArgValue(int32(g.K)), gc.Arg(rowLogits[m])))
			sync()
			want := make([]float32, g.nE)
			must(gc.CopyDtoH(bg, want, rowLogits[m]))
			for n, wv := range want {
				distinct[math.Float32bits(wv)] = true
				if gv := got[m*g.nE+n]; math.Float32bits(gv) != math.Float32bits(wv) {
					t.Fatalf("nE=%d K=%d row %d expert %d: batched logit %v, per-row %v", g.nE, g.K, m, n, gv, wv)
				}
				logitsChecked++
			}
			rA.Close()
			rS.Close()
		}
		if len(distinct) < M*g.nE/2 {
			t.Fatalf("VOID: nE=%d K=%d: the reference logits hold only %d distinct values", g.nE, g.K, len(distinct))
		}

		cfgs := []routeCfg{{k: 8}, {k: 8, norm: 1, bias: true}, {k: 6, sigmoid: 1, norm: 1, scale: 2.5}, {k: 3, sigmoid: 1, bias: true}}
		if g.nE%4 == 0 {
			cfgs = append(cfgs, routeCfg{k: 4, sigmoid: 1, norm: 1, scale: 2.5, nGroup: 4, topkG: 2, bias: true})
		}
		for _, c := range cfgs {
			bias := make([]float32, g.nE)
			if c.bias {
				for i := range bias {
					bias[i] = float32(int32(next()>>8)%2000-1000) / 20000
				}
			}
			dBias := mustAlloc[float32](t, cx, g.nE)
			must(gc.CopyHtoD(bg, dBias, bias))
			k := int(c.k)
			dIdx, dWgt := mustAlloc[uint32](t, cx, M*k), mustAlloc[float32](t, cx, M*k)
			sync()
			must(fnRouteRows.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32((M + moeRouteRowsBlock - 1) / moeRouteRowsBlock), GridY: 1, GridZ: 1, BlockX: moeRouteRowsBlock, BlockY: 1, BlockZ: 1},
				gc.Arg(dLogits), gc.Arg(dBias), gc.Arg(dIdx), gc.Arg(dWgt), gc.ArgValue(int32(g.nE)), gc.ArgValue(c.k), gc.ArgValue(c.sigmoid), gc.ArgValue(c.norm),
				gc.ArgValue(c.scale), gc.ArgValue(c.nGroup), gc.ArgValue(c.topkG), gc.ArgValue(int32(M))))
			sync()
			gotIdx, gotWgt := make([]uint32, M*k), make([]float32, M*k)
			must(gc.CopyDtoH(bg, gotIdx, dIdx))
			must(gc.CopyDtoH(bg, gotWgt, dWgt))
			experts := map[uint32]bool{}
			for m := range M {
				rIdx, rWgt := mustAlloc[uint32](t, cx, k), mustAlloc[float32](t, cx, k)
				must(fnRoute.LaunchOn(bg, stream, gc.LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: 1, BlockY: 1, BlockZ: 1},
					gc.Arg(rowLogits[m]), gc.Arg(dBias), gc.Arg(rIdx), gc.Arg(rWgt), gc.ArgValue(int32(g.nE)), gc.ArgValue(c.k), gc.ArgValue(c.sigmoid), gc.ArgValue(c.norm),
					gc.ArgValue(c.scale), gc.ArgValue(c.nGroup), gc.ArgValue(c.topkG)))
				sync()
				wantIdx, wantWgt := make([]uint32, k), make([]float32, k)
				must(gc.CopyDtoH(bg, wantIdx, rIdx))
				must(gc.CopyDtoH(bg, wantWgt, rWgt))
				for j := range k {
					experts[wantIdx[j]] = true
					if gotIdx[m*k+j] != wantIdx[j] || math.Float32bits(gotWgt[m*k+j]) != math.Float32bits(wantWgt[j]) {
						t.Fatalf("nE=%d %+v row %d rank %d: batched (%d, %v), per-row (%d, %v)", g.nE, c, m, j, gotIdx[m*k+j], gotWgt[m*k+j], wantIdx[j], wantWgt[j])
					}
					routesChecked++
				}
				rIdx.Close()
				rWgt.Close()
			}
			if len(experts) < 8 {
				t.Fatalf("VOID: nE=%d %+v: the rows route to only %d distinct experts", g.nE, c, len(experts))
			}
			dBias.Close()
			dIdx.Close()
			dWgt.Close()
		}
		for _, b := range rowLogits {
			b.Close()
		}
		dW.Close()
		dA.Close()
		dSc.Close()
		dLogits.Close()
	}
	t.Logf("batched router equals the per-row kernels on %d logits and %d routed (expert, weight) pairs", logitsChecked, routesChecked)
}

// TestMoERows_gemma4RouterEqualsPerRow holds Gemma 4's batched pure-f32 router kernels (rmsnorm_nw_rows,
// gemv_f32_f32_rows, moe_route_rows, and flat scale_wgt_by_expert) to the per-row kernels (rmsnorm_nw, gemv_f32_f32,
// moe_route, and per-row scale_wgt_by_expert), bit for bit.
func TestMoERows_gemma4RouterEqualsPerRow(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	cx, err := dev.Primary()
	if err != nil {
		t.Skipf("primary ctx: %v", err)
	}
	// A cleanup, not a defer: the modules below close in t.Cleanup, which runs after deferred calls, so the context must outlive them.
	t.Cleanup(func() { cx.Close() })
	bg := context.Background()
	fn := func(ptx []byte, name string) *gc.Function {
		t.Helper()
		mod, err := cx.LoadModule(ptx)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { mod.Close() })
		f, err := mod.Function(name)
		if err != nil {
			t.Fatal(err)
		}
		return f
	}
	fnRmsNW, fnGemv, fnScale := fn(routerF32PTX, "rmsnorm_nw"), fn(routerF32PTX, "gemv_f32_f32"), fn(routerF32PTX, "scale_wgt_by_expert")
	fnRoute := fn(moePTX, "moe_route")
	fnRmsNWRows, fnGemvRows, fnRouteRows := fn(moeRowsPTX, "rmsnorm_nw_rows"), fn(moeRowsPTX, "gemv_f32_f32_rows"), fn(moeRowsPTX, "moe_route_rows")
	stream := mustStream(t, cx)
	var rng uint32 = 20261214
	next := func() uint32 { rng = rng*1664525 + 1013904223; return rng }
	must := func(e error) {
		t.Helper()
		if e != nil {
			t.Fatal(e)
		}
	}
	sync := func() { t.Helper(); must(stream.Synchronize(bg)); must(cx.Synchronize(bg)) }

	const M = 37
	const eps = float32(1e-6)
	rnChecked, logitsChecked, routesChecked := 0, 0, 0
	for _, g := range []struct{ nE, K, topK int }{{128, 2816, 8}, {16, 200, 3}} {
		x := make([]float32, M*g.K)
		for i := range x {
			x[i] = float32(int32(next()>>8)%4000-2000) / 1000
		}
		w := make([]float32, g.nE*g.K)
		for i := range w {
			w[i] = float32(int32(next()>>8)%2000-1000) / 9000
		}
		bias := make([]float32, g.nE)
		for i := range bias {
			bias[i] = float32(int32(next()>>10)%200-100) / 10000
		}
		perExpScale := make([]float32, g.nE)
		for i := range perExpScale {
			perExpScale[i] = float32(next()>>10%1500+500) / 1000
		}
		dX := mustAlloc[float32](t, cx, len(x))
		dW := mustAlloc[float32](t, cx, len(w))
		dBias := mustAlloc[float32](t, cx, g.nE)
		dScale := mustAlloc[float32](t, cx, g.nE)
		must(gc.CopyHtoD(bg, dX, x))
		must(gc.CopyHtoD(bg, dW, w))
		must(gc.CopyHtoD(bg, dBias, bias))
		must(gc.CopyHtoD(bg, dScale, perExpScale))

		dRN := mustAlloc[float32](t, cx, M*g.K)
		dLogits := mustAlloc[float32](t, cx, M*g.nE)
		dIdx := mustAlloc[uint32](t, cx, M*g.topK)
		dWgt := mustAlloc[float32](t, cx, M*g.topK)
		sync()

		must(fnRmsNWRows.LaunchOn(bg, stream, gc.LaunchConfig{GridX: M, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			gc.Arg(dX), gc.Arg(dRN), gc.ArgValue(int32(g.K)), gc.ArgValue(eps)))
		must(fnGemvRows.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32(g.nE), GridY: M, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			gc.Arg(dW), gc.Arg(dRN), gc.ArgValue(int32(g.nE)), gc.ArgValue(int32(g.K)), gc.Arg(dLogits)))
		must(fnRouteRows.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32((M + moeRouteRowsBlock - 1) / moeRouteRowsBlock), GridY: 1, GridZ: 1, BlockX: moeRouteRowsBlock, BlockY: 1, BlockZ: 1},
			gc.Arg(dLogits), gc.Arg(dBias), gc.Arg(dIdx), gc.Arg(dWgt),
			gc.ArgValue(int32(g.nE)), gc.ArgValue(int32(g.topK)), gc.ArgValue(int32(0)), gc.ArgValue(int32(1)),
			gc.ArgValue(float32(1)), gc.ArgValue(int32(1)), gc.ArgValue(int32(1)), gc.ArgValue(int32(M))))
		must(fnScale.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32((M*g.topK + 255) / 256), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			gc.Arg(dWgt), gc.Arg(dIdx), gc.Arg(dScale), gc.ArgValue(int32(M*g.topK))))
		sync()

		gotRN := make([]float32, M*g.K)
		gotLogits := make([]float32, M*g.nE)
		gotIdx := make([]uint32, M*g.topK)
		gotWgt := make([]float32, M*g.topK)
		must(gc.CopyDtoH(bg, gotRN, dRN))
		must(gc.CopyDtoH(bg, gotLogits, dLogits))
		must(gc.CopyDtoH(bg, gotIdx, dIdx))
		must(gc.CopyDtoH(bg, gotWgt, dWgt))

		experts := map[uint32]bool{}
		for m := range M {
			rX := mustAlloc[float32](t, cx, g.K)
			rRN := mustAlloc[float32](t, cx, g.K)
			rLogits := mustAlloc[float32](t, cx, g.nE)
			rIdx := mustAlloc[uint32](t, cx, g.topK)
			rWgt := mustAlloc[float32](t, cx, g.topK)
			must(gc.CopyHtoD(bg, rX, x[m*g.K:(m+1)*g.K]))
			sync()
			must(fnRmsNW.LaunchOn(bg, stream, gc.LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
				gc.Arg(rX), gc.Arg(rRN), gc.ArgValue(int32(g.K)), gc.ArgValue(eps)))
			must(fnGemv.LaunchOn(bg, stream, gc.LaunchConfig{GridX: uint32(g.nE), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
				gc.Arg(dW), gc.Arg(rRN), gc.ArgValue(int32(g.nE)), gc.ArgValue(int32(g.K)), gc.Arg(rLogits)))
			must(fnRoute.LaunchOn(bg, stream, gc.LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: 1, BlockY: 1, BlockZ: 1},
				gc.Arg(rLogits), gc.Arg(dBias), gc.Arg(rIdx), gc.Arg(rWgt),
				gc.ArgValue(int32(g.nE)), gc.ArgValue(int32(g.topK)), gc.ArgValue(int32(0)), gc.ArgValue(int32(1)),
				gc.ArgValue(float32(1)), gc.ArgValue(int32(1)), gc.ArgValue(int32(1))))
			must(fnScale.LaunchOn(bg, stream, gc.LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: uint32(g.topK), BlockY: 1, BlockZ: 1},
				gc.Arg(rWgt), gc.Arg(rIdx), gc.Arg(dScale), gc.ArgValue(int32(g.topK))))
			sync()

			wantRN := make([]float32, g.K)
			wantLogits := make([]float32, g.nE)
			wantIdx := make([]uint32, g.topK)
			wantWgt := make([]float32, g.topK)
			must(gc.CopyDtoH(bg, wantRN, rRN))
			must(gc.CopyDtoH(bg, wantLogits, rLogits))
			must(gc.CopyDtoH(bg, wantIdx, rIdx))
			must(gc.CopyDtoH(bg, wantWgt, rWgt))
			for k := range g.K {
				if math.Float32bits(gotRN[m*g.K+k]) != math.Float32bits(wantRN[k]) {
					t.Fatalf("nE=%d K=%d row %d col %d: batched rn %v, per-row %v", g.nE, g.K, m, k, gotRN[m*g.K+k], wantRN[k])
				}
				rnChecked++
			}
			for n := range g.nE {
				if math.Float32bits(gotLogits[m*g.nE+n]) != math.Float32bits(wantLogits[n]) {
					t.Fatalf("nE=%d K=%d row %d expert %d: batched logit %v, per-row %v", g.nE, g.K, m, n, gotLogits[m*g.nE+n], wantLogits[n])
				}
				logitsChecked++
			}
			for j := range g.topK {
				experts[wantIdx[j]] = true
				if gotIdx[m*g.topK+j] != wantIdx[j] || math.Float32bits(gotWgt[m*g.topK+j]) != math.Float32bits(wantWgt[j]) {
					t.Fatalf("nE=%d K=%d row %d rank %d: batched (%d, %v), per-row (%d, %v)", g.nE, g.K, m, j, gotIdx[m*g.topK+j], gotWgt[m*g.topK+j], wantIdx[j], wantWgt[j])
				}
				routesChecked++
			}
			rX.Close()
			rRN.Close()
			rLogits.Close()
			rIdx.Close()
			rWgt.Close()
		}
		if len(experts) < 8 {
			t.Fatalf("VOID: nE=%d K=%d: rows routed to only %d distinct experts", g.nE, g.K, len(experts))
		}
		dX.Close()
		dW.Close()
		dBias.Close()
		dScale.Close()
		dRN.Close()
		dLogits.Close()
		dIdx.Close()
		dWgt.Close()
	}
	t.Logf("gemma4 batched router equals per-row kernels on %d rn values, %d logits, and %d routed (expert, weight) pairs", rnChecked, logitsChecked, routesChecked)
}
